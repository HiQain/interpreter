import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.email_verification import (
    EmailVerificationService,
)
from gateway.models import User
from gateway.rate_limit import RateLimitDecision


SECRET = (
    "route-verification-secret-"
    "containing-more-than-thirty-two-bytes"
)


class AllowingLimiter:
    def check(self, *, action, rules):
        return RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )


class RecordingSender:
    def __init__(self):
        self.sent = []

    def send(
        self,
        *,
        recipient,
        recipient_name,
        token,
    ):
        self.sent.append({
            "recipient": recipient,
            "recipient_name": recipient_name,
            "token": token,
        })


class EmailVerificationRouteTests(
    unittest.TestCase
):
    def setUp(self):
        from gateway import main

        self.main = main
        self.engine = create_engine(
            "sqlite://",
            connect_args={
                "check_same_thread": False,
            },
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.sender = RecordingSender()
        self.service = EmailVerificationService(
            session_factory=self.Session,
            token_secret=SECRET,
            ttl_seconds=86400,
            clock_ms=lambda: 1_800_000_000_000.0,
        )
        self.request = SimpleNamespace(
            client=SimpleNamespace(
                host="198.51.100.44"
            )
        )

        self.patches = [
            patch.object(
                main,
                "EMAIL_VERIFICATION_SETTINGS",
                SimpleNamespace(
                    enabled=True,
                    development_auto_verify=False,
                ),
            ),
            patch.object(
                main,
                "email_verification_service",
                self.service,
            ),
            patch.object(
                main,
                "email_verification_sender",
                self.sender,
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

    def signup(self, email="patient@example.com"):
        database = self.Session()
        try:
            return self.main.signup(
                self.main.SignupSchema(
                    email=email,
                    name="Patient",
                    password=(
                        "correct horse battery staple"
                    ),
                ),
                request=self.request,
                db=database,
            )
        finally:
            database.close()

    def test_disabled_delivery_does_not_verify_by_default(
        self,
    ):
        with patch.object(
            self.main,
            "EMAIL_VERIFICATION_SETTINGS",
            SimpleNamespace(
                enabled=False,
                development_auto_verify=False,
            ),
        ):
            with self.assertRaises(HTTPException) as blocked:
                self.signup("blocked@example.com")

        self.assertEqual(
            blocked.exception.status_code,
            503,
        )
        self.assertEqual(
            blocked.exception.detail,
            "Email verification service is not configured",
        )
        database = self.Session()
        try:
            self.assertEqual(
                database.query(User).count(),
                0,
            )
        finally:
            database.close()
        self.assertEqual(self.sender.sent, [])

    def test_explicit_development_bypass_verifies(
        self,
    ):
        with patch.object(
            self.main,
            "EMAIL_VERIFICATION_SETTINGS",
            SimpleNamespace(
                enabled=False,
                development_auto_verify=True,
            ),
        ):
            result = self.signup("dev@example.com")

        self.assertEqual(
            result["message"],
            self.main
            .EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        database = self.Session()
        try:
            user = database.query(User).one()
            self.assertTrue(user.email_verified)
            self.assertIsNotNone(
                user.email_verified_at_ms
            )
        finally:
            database.close()
        self.assertEqual(self.sender.sent, [])

    def test_signup_sends_token_without_verifying(self):
        result = self.signup()

        self.assertEqual(
            result["message"],
            self.main
            .EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        self.assertEqual(len(self.sender.sent), 1)
        self.assertEqual(
            self.sender.sent[0]["recipient"],
            "patient@example.com",
        )

        database = self.Session()
        user = database.query(User).one()
        self.assertFalse(user.email_verified)
        database.close()

    def test_verified_owner_replaces_attacker_known_password(self):
        self.signup()
        raw_token = self.sender.sent[0]["token"]

        database = self.Session()
        try:
            with self.assertRaises(
                HTTPException
            ) as blocked:
                self.main.login(
                    request=self.request,
                    form_data=SimpleNamespace(
                        username=(
                            "patient@example.com"
                        ),
                        password=(
                            "correct horse "
                            "battery staple"
                        ),
                    ),
                    db=database,
                )
            self.assertEqual(
                blocked.exception.status_code,
                403,
            )
        finally:
            database.close()

        confirmed = (
            self.main.confirm_email_verification(
                self.main
                .EmailVerificationConfirmSchema(
                    token=raw_token,
                    new_password=(
                        "verified owner chooses this passphrase"
                    ),
                )
            )
        )
        self.assertEqual(
            confirmed["email"],
            "patient@example.com",
        )

        database = self.Session()
        try:
            with self.assertRaises(HTTPException) as old_password:
                self.main.login(
                    request=self.request,
                    form_data=SimpleNamespace(
                        username="patient@example.com",
                        password=(
                            "correct horse battery staple"
                        ),
                    ),
                    db=database,
                )
            self.assertEqual(
                old_password.exception.status_code,
                401,
            )

            login_result = self.main.login(
                request=self.request,
                form_data=SimpleNamespace(
                    username="patient@example.com",
                    password=(
                        "verified owner chooses this passphrase"
                    ),
                ),
                db=database,
            )
            self.assertEqual(
                login_result["token_type"],
                "bearer",
            )
        finally:
            database.close()

    def test_duplicate_signup_is_neutral(self):
        first = self.signup()
        second = self.signup(
            " PATIENT@EXAMPLE.COM "
        )

        self.assertEqual(first, second)
        self.assertEqual(len(self.sender.sent), 1)

    def test_resend_is_neutral_for_missing_account(self):
        database = self.Session()
        try:
            result = (
                self.main
                .resend_email_verification(
                    self.main
                    .EmailVerificationResendSchema(
                        email="missing@example.com"
                    ),
                    request=self.request,
                    db=database,
                )
            )
        finally:
            database.close()

        self.assertEqual(
            result["message"],
            self.main
            .EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        self.assertEqual(self.sender.sent, [])


    def test_token_capacity_is_neutral_and_sends_nothing(self):
        self.signup()
        initial_sent = len(self.sender.sent)

        for _ in range(5):
            self.service.issue_for_email(
                "patient@example.com"
            )

        database = self.Session()
        try:
            result = self.main.resend_email_verification(
                self.main.EmailVerificationResendSchema(
                    email="patient@example.com"
                ),
                request=self.request,
                db=database,
            )
        finally:
            database.close()

        self.assertEqual(
            result["message"],
            self.main.EMAIL_VERIFICATION_NEUTRAL_MESSAGE,
        )
        self.assertEqual(
            len(self.sender.sent),
            initial_sent,
        )

    def test_resend_preserves_previous_valid_token(self):
        self.signup()
        first_token = self.sender.sent[-1]["token"]

        database = self.Session()
        try:
            self.main.resend_email_verification(
                self.main
                .EmailVerificationResendSchema(
                    email="patient@example.com"
                ),
                request=self.request,
                db=database,
            )
        finally:
            database.close()

        second_token = self.sender.sent[-1]["token"]
        self.assertNotEqual(
            first_token,
            second_token,
        )

        confirmed = (
            self.main.confirm_email_verification(
                self.main
                .EmailVerificationConfirmSchema(
                    token=first_token,
                    new_password=(
                        "verified owner password one"
                    ),
                )
            )
        )
        self.assertEqual(
            confirmed["email"],
            "patient@example.com",
        )

        # Once ownership is proven, every other link is invalid.
        with self.assertRaises(HTTPException):
            (
                self.main
                .confirm_email_verification(
                    self.main
                    .EmailVerificationConfirmSchema(
                        token=second_token,
                        new_password=(
                            "verified owner password two"
                        ),
                    )
                )
            )


if __name__ == "__main__":
    unittest.main()
