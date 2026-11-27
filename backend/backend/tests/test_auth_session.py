from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from jose import jwt
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.auth import (
    ALGORITHM,
    SECRET_KEY,
    create_access_token,
    hash_password,
    read_auth_version_claim,
)
from gateway.database import Base
from gateway.interpreter_router import (
    InterpreterAuthenticationError,
    InterpreterTokenAuthenticator,
)
from gateway.models import User
from gateway.password_reset import PasswordResetService
from gateway.rate_limit import RateLimitDecision


class AllowingRateLimiter:
    def check(self, *, action, rules):
        return RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )


class AuthenticationSessionTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def tearDown(self):
        self.engine.dispose()

    def add_user(
        self,
        *,
        email="patient@example.com",
        auth_version=0,
        password="unused-password-hash",
    ):
        database = self.Session()
        database.add(
            User(
                email=email,
                name="Patient",
                password=password,
                email_verified=True,
                auth_version=auth_version,
            )
        )
        database.commit()
        database.close()

    def token(self, *, email, auth_version_marker=True, version=0):
        payload = {"sub": email}
        if auth_version_marker:
            payload["av"] = version
        return create_access_token(payload)

    def test_claim_reader_accepts_only_non_negative_integers(self):
        self.assertEqual(
            read_auth_version_claim({}),
            0,
        )
        self.assertEqual(
            read_auth_version_claim({"av": 7}),
            7,
        )

        for invalid in (True, False, -1, "0", 1.0, None):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    read_auth_version_claim({"av": invalid})

    def test_http_accepts_current_version(self):
        from gateway.main import get_current_user

        self.add_user(auth_version=3)
        database = self.Session()

        try:
            user = get_current_user(
                self.token(
                    email="patient@example.com",
                    version=3,
                ),
                db=database,
            )
            self.assertEqual(user.email, "patient@example.com")
        finally:
            database.close()

    def test_http_rejects_stale_and_malformed_versions(self):
        from gateway.main import get_current_user

        self.add_user(auth_version=4)
        database = self.Session()

        try:
            for token in (
                self.token(
                    email="patient@example.com",
                    version=3,
                ),
                jwt.encode(
                    {
                        "sub": "patient@example.com",
                        "av": "4",
                    },
                    SECRET_KEY,
                    algorithm=ALGORITHM,
                ),
            ):
                with self.subTest(token=token):
                    with self.assertRaises(
                        HTTPException
                    ) as raised:
                        get_current_user(
                            token,
                            db=database,
                        )

                    self.assertEqual(
                        raised.exception.status_code,
                        401,
                    )
                    self.assertEqual(
                        raised.exception.detail,
                        "Invalid token",
                    )
        finally:
            database.close()

    def test_legacy_token_is_only_version_zero(self):
        from gateway.main import get_current_user

        self.add_user(
            email="legacy-zero@example.com",
            auth_version=0,
        )
        self.add_user(
            email="legacy-revoked@example.com",
            auth_version=1,
        )
        database = self.Session()

        try:
            accepted = get_current_user(
                self.token(
                    email="legacy-zero@example.com",
                    auth_version_marker=False,
                ),
                db=database,
            )
            self.assertEqual(
                accepted.email,
                "legacy-zero@example.com",
            )

            with self.assertRaises(HTTPException) as raised:
                get_current_user(
                    self.token(
                        email="legacy-revoked@example.com",
                        auth_version_marker=False,
                    ),
                    db=database,
                )

            self.assertEqual(
                raised.exception.status_code,
                401,
            )
        finally:
            database.close()

    def test_login_token_contains_current_auth_version(self):
        from gateway.main import login

        password = "correct horse battery staple"
        self.add_user(
            auth_version=6,
            password=hash_password(password),
        )
        database = self.Session()
        request = SimpleNamespace(
            client=SimpleNamespace(host="198.51.100.20")
        )

        try:
            with patch(
                "gateway.main.auth_rate_limiter",
                AllowingRateLimiter(),
            ):
                result = login(
                    request=request,
                    form_data=SimpleNamespace(
                        username="patient@example.com",
                        password=password,
                    ),
                    db=database,
                )

            payload = jwt.decode(
                result["access_token"],
                SECRET_KEY,
                algorithms=[ALGORITHM],
            )
            self.assertEqual(payload["av"], 6)
        finally:
            database.close()

    async def test_logout_revokes_every_existing_account_token(
        self,
    ):
        from gateway.main import (
            get_current_user,
            logout,
        )

        self.add_user(auth_version=2)
        first_token = self.token(
            email="patient@example.com",
            version=2,
        )
        second_token = self.token(
            email="patient@example.com",
            version=2,
        )

        database = self.Session()
        try:
            current_user = get_current_user(
                first_token,
                db=database,
            )

            registry = AsyncMock()
            with patch(
                "gateway.main.active_websocket_sessions",
                registry,
            ):
                result = await logout(
                    current_user=current_user,
                    db=database,
                )

            registry.revoke_before.assert_awaited_once_with(
                user_id=int(current_user.id),
                minimum_auth_version=3,
            )
            self.assertEqual(
                result,
                {"message": "Logged out"},
            )

            database.expire_all()
            stored = database.query(User).one()
            self.assertEqual(stored.auth_version, 3)

            for stale_token in (
                first_token,
                second_token,
            ):
                with self.subTest(token=stale_token):
                    with self.assertRaises(
                        HTTPException
                    ) as raised:
                        get_current_user(
                            stale_token,
                            db=database,
                        )

                    self.assertEqual(
                        raised.exception.status_code,
                        401,
                    )
                    self.assertEqual(
                        raised.exception.detail,
                        "Invalid token",
                    )
        finally:
            database.close()

    async def test_failed_logout_rolls_back_and_reports_unavailable(
        self,
    ):
        from gateway.main import logout

        self.add_user(auth_version=0)
        database = self.Session()

        try:
            current_user = database.query(User).one()

            with patch.object(
                database,
                "commit",
                side_effect=RuntimeError(
                    "database unavailable"
                ),
            ):
                with self.assertRaises(
                    HTTPException
                ) as raised:
                    await logout(
                        current_user=current_user,
                        db=database,
                    )

            self.assertEqual(
                raised.exception.status_code,
                503,
            )
            self.assertEqual(
                raised.exception.detail,
                "Logout temporarily unavailable",
            )

            database.expire_all()
            stored = database.query(User).one()
            self.assertEqual(stored.auth_version, 0)
        finally:
            database.close()

    def test_password_reset_revokes_existing_http_token(self):
        from gateway.main import get_current_user

        self.add_user(auth_version=0)
        old_token = self.token(
            email="patient@example.com",
            version=0,
        )

        service = PasswordResetService(
            session_factory=self.Session,
            token_secret=(
                "auth-session-reset-test-secret-"
                "with-more-than-thirty-two-bytes"
            ),
            ttl_seconds=1800,
            clock_ms=lambda: 1_900_000_000_000.0,
        )
        issued = service.issue_for_email(
            "patient@example.com"
        )
        identity = service.reset_password(
            issued.token,
            password_hash_factory=lambda: (
                "replacement-password-hash"
            ),
        )
        self.assertEqual(
            identity,
            "patient@example.com",
        )

        database = self.Session()
        try:
            user = database.query(User).one()
            self.assertEqual(user.auth_version, 1)
            self.assertEqual(
                user.password,
                "replacement-password-hash",
            )

            with self.assertRaises(
                HTTPException
            ) as raised:
                get_current_user(
                    old_token,
                    db=database,
                )

            self.assertEqual(
                raised.exception.status_code,
                401,
            )
            self.assertEqual(
                raised.exception.detail,
                "Invalid token",
            )
        finally:
            database.close()

    def test_websocket_accepts_current_and_rejects_stale(self):
        self.add_user(auth_version=2)
        authenticator = InterpreterTokenAuthenticator(
            session_factory=self.Session,
        )

        accepted = authenticator._authenticate_sync(
            self.token(
                email="patient@example.com",
                version=2,
            )
        )
        self.assertEqual(
            accepted,
            "patient@example.com",
        )

        with self.assertRaises(
            InterpreterAuthenticationError
        ):
            authenticator._authenticate_sync(
                self.token(
                    email="patient@example.com",
                    version=1,
                )
            )


if __name__ == "__main__":
    unittest.main()
