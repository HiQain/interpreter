from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.auth import hash_password
from gateway.database import Base
from gateway.models import User
from gateway.rate_limit import RateLimitDecision


class RecordingAudit:
    def __init__(self):
        self.entries = []

    def record(self, **entry):
        self.entries.append(entry)
        return True


class AllowingLimiter:
    def check(self, *, action, rules):
        return RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )


class AuthenticationSecurityAuditTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        from gateway import main

        self.main = main
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.audit = RecordingAudit()
        self.request = SimpleNamespace(
            client=SimpleNamespace(
                host="198.51.100.77",
            ),
            headers={},
        )

        self.patches = [
            patch.object(
                main,
                "security_audit_log",
                self.audit,
            ),
            patch.object(
                main,
                "auth_rate_limiter",
                AllowingLimiter(),
            ),
        ]

        for active_patch in self.patches:
            active_patch.start()

    def tearDown(self):
        for active_patch in reversed(self.patches):
            active_patch.stop()

        self.engine.dispose()

    def create_user(
        self,
        *,
        email="patient@example.com",
        verified=True,
    ):
        database = self.Session()

        try:
            user = User(
                email=email,
                name="Patient",
                password=hash_password(
                    "Original secure passphrase 123"
                ),
                email_verified=verified,
                email_verified_at_ms=(
                    1_800_000_000_000.0
                    if verified
                    else None
                ),
            )
            database.add(user)
            database.commit()
            database.refresh(user)
            return int(user.id)
        finally:
            database.close()

    def login(self, *, email, password):
        database = self.Session()

        try:
            return self.main.login(
                request=self.request,
                form_data=SimpleNamespace(
                    username=email,
                    password=password,
                ),
                db=database,
            )
        finally:
            database.close()

    def test_successful_login_records_bounded_event(self):
        self.create_user()

        result = self.login(
            email="patient@example.com",
            password="Original secure passphrase 123",
        )

        self.assertTrue(result["access_token"])
        self.assertEqual(
            self.audit.entries,
            [
                {
                    "action": "authentication.login",
                    "outcome": "success",
                    "actor_identity": (
                        "patient@example.com"
                    ),
                    "resource_type": "account",
                    "resource_identity": None,
                    "reason_code": "credentials_valid",
                    "network_identity": "198.51.100.77",
                }
            ],
        )

    def test_unknown_and_bad_password_share_audit_reason(self):
        self.create_user()

        for email, password in (
            (
                "missing@example.com",
                "Incorrect secure passphrase 123",
            ),
            (
                "patient@example.com",
                "Incorrect secure passphrase 123",
            ),
        ):
            with self.subTest(email=email):
                with self.assertRaises(HTTPException) as raised:
                    self.login(
                        email=email,
                        password=password,
                    )

                self.assertEqual(
                    raised.exception.status_code,
                    401,
                )

        self.assertEqual(
            [
                entry["reason_code"]
                for entry in self.audit.entries
            ],
            [
                "invalid_credentials",
                "invalid_credentials",
            ],
        )
        self.assertEqual(
            {
                entry["network_identity"]
                for entry in self.audit.entries
            },
            {"198.51.100.77"},
        )

    def test_unverified_login_is_recorded_without_password(self):
        self.create_user(verified=False)

        with self.assertRaises(HTTPException) as raised:
            self.login(
                email="patient@example.com",
                password="Original secure passphrase 123",
            )

        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(
            self.audit.entries[0]["reason_code"],
            "email_unverified",
        )

        serialized = str(self.audit.entries).lower()
        self.assertNotIn(
            "original secure passphrase",
            serialized,
        )
        self.assertNotIn("access_token", serialized)

    def test_new_and_duplicate_signup_are_audited_safely(
        self,
    ):
        settings = SimpleNamespace(
            enabled=False,
            development_auto_verify=True,
        )
        database = self.Session()

        try:
            with patch.object(
                self.main,
                "EMAIL_VERIFICATION_SETTINGS",
                settings,
            ):
                first = self.main.signup(
                    self.main.SignupSchema(
                        email="patient@example.com",
                        name="Patient Name",
                        password=(
                            "Original secure passphrase 123"
                        ),
                    ),
                    request=self.request,
                    db=database,
                )
                second = self.main.signup(
                    self.main.SignupSchema(
                        email="patient@example.com",
                        name="Patient Name",
                        password=(
                            "Original secure passphrase 123"
                        ),
                    ),
                    request=self.request,
                    db=database,
                )
        finally:
            database.close()

        self.assertEqual(
            first["message"],
            self.main.EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        self.assertEqual(
            second["message"],
            self.main.EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        self.assertEqual(
            [
                entry["reason_code"]
                for entry in self.audit.entries
            ],
            [
                "account_created",
                "request_accepted",
            ],
        )
        self.assertEqual(
            {
                entry["actor_identity"]
                for entry in self.audit.entries
            },
            {"patient@example.com"},
        )

        serialized = str(self.audit.entries).lower()
        self.assertNotIn(
            "original secure passphrase",
            serialized,
        )

    def test_unknown_verification_resend_is_neutral(self):
        settings = SimpleNamespace(enabled=False)
        database = self.Session()

        try:
            with patch.object(
                self.main,
                "EMAIL_VERIFICATION_SETTINGS",
                settings,
            ):
                result = (
                    self.main.resend_email_verification(
                        self.main
                        .EmailVerificationResendSchema(
                            email="missing@example.com",
                        ),
                        request=self.request,
                        db=database,
                    )
                )
        finally:
            database.close()

        self.assertEqual(
            result["message"],
            self.main.EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        self.assertEqual(
            self.audit.entries,
            [
                {
                    "action": (
                        "email_verification.resend"
                    ),
                    "outcome": "success",
                    "actor_identity": (
                        "missing@example.com"
                    ),
                    "resource_type": "account",
                    "resource_identity": None,
                    "reason_code": "request_accepted",
                    "network_identity": "198.51.100.77",
                }
            ],
        )

    async def test_logout_records_session_revocation(self):
        user_id = self.create_user()
        database = self.Session()
        current_user = (
            database.query(User)
            .filter(User.id == user_id)
            .one()
        )

        socket_registry = AsyncMock()

        try:
            with patch.object(
                self.main,
                "active_websocket_sessions",
                socket_registry,
            ):
                result = await self.main.logout(
                    current_user=current_user,
                    db=database,
                )
        finally:
            database.close()

        self.assertEqual(result, {"message": "Logged out"})
        self.assertEqual(
            self.audit.entries,
            [
                {
                    "action": "authentication.logout",
                    "outcome": "success",
                    "actor_identity": (
                        "patient@example.com"
                    ),
                    "resource_type": "account",
                    "resource_identity": None,
                    "reason_code": "sessions_revoked",
                    "network_identity": None,
                }
            ],
        )
        socket_registry.revoke_before.assert_awaited_once()

    async def test_logout_failure_records_sanitized_error(self):
        user_id = self.create_user()
        database = self.Session()
        current_user = (
            database.query(User)
            .filter(User.id == user_id)
            .one()
        )
        database.commit = unittest.mock.MagicMock(
            side_effect=RuntimeError(
                "database password=private host=internal"
            )
        )

        try:
            with self.assertRaises(HTTPException) as raised:
                await self.main.logout(
                    current_user=current_user,
                    db=database,
                )
        finally:
            database.close()

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(
            self.audit.entries[0]["reason_code"],
            "revocation_unavailable",
        )

        serialized = str(self.audit.entries).lower()
        self.assertNotIn("private", serialized)
        self.assertNotIn("internal", serialized)


if __name__ == "__main__":
    unittest.main()
