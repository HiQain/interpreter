import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.email_verification import (
    EmailVerificationService,
    VerificationConfigurationError,
    VerificationTokenCapacityReached,
    VerificationTokenExpired,
    VerificationTokenInvalid,
)
from gateway.models import EmailVerificationToken, User


TEST_SECRET = (
    "email-verification-test-secret-"
    "with-more-than-thirty-two-bytes"
)


class EmailVerificationServiceTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={
                "check_same_thread": False,
            },
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.now_ms = 1_800_000_000_000.0

        database = self.Session()
        database.add(
            User(
                email="patient@example.com",
                name="Patient",
                password="hashed",
            )
        )
        database.commit()
        database.close()

        self.service = EmailVerificationService(
            session_factory=self.Session,
            token_secret=TEST_SECRET,
            ttl_seconds=3600,
            clock_ms=lambda: self.now_ms,
        )

    def tearDown(self):
        self.engine.dispose()

    def test_issued_token_is_hashed_not_stored_raw(self):
        issued = self.service.issue_for_email(
            " Patient@Example.com "
        )

        database = self.Session()
        record = database.query(
            EmailVerificationToken
        ).one()
        user = database.query(User).one()

        self.assertNotEqual(
            record.token_digest,
            issued.token,
        )
        self.assertNotIn(
            issued.token,
            record.token_digest,
        )
        self.assertEqual(len(record.token_digest), 64)
        self.assertFalse(user.email_verified)
        self.assertEqual(
            issued.expires_at_ms,
            self.now_ms + 3_600_000,
        )
        database.close()

    def test_valid_token_verifies_account_once(self):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )

        verified_email = self.service.verify(
            issued.token,
            password_hash_factory=lambda: "replacement-hash",
        )
        self.assertEqual(
            verified_email,
            "patient@example.com",
        )

        database = self.Session()
        user = database.query(User).one()
        record = database.query(
            EmailVerificationToken
        ).one()

        self.assertTrue(user.email_verified)
        self.assertEqual(
            user.email_verified_at_ms,
            self.now_ms,
        )
        self.assertEqual(
            record.consumed_at_ms,
            self.now_ms,
        )
        database.close()

        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.verify(
                issued.token,
                password_hash_factory=lambda: "unused-hash",
            )

    def test_atomic_claim_rejects_token_consumed_during_hashing(
        self,
    ):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )

        def consume_from_competing_session():
            competing = self.Session()
            try:
                record = competing.query(
                    EmailVerificationToken
                ).one()
                record.consumed_at_ms = self.now_ms
                competing.commit()
            finally:
                competing.close()

            return "must-not-replace-password"

        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.verify(
                issued.token,
                password_hash_factory=(
                    consume_from_competing_session
                ),
            )

        database = self.Session()
        try:
            user = database.query(User).one()
            record = database.query(
                EmailVerificationToken
            ).one()

            self.assertFalse(user.email_verified)
            self.assertIsNone(
                user.email_verified_at_ms
            )
            self.assertEqual(
                user.password,
                "hashed",
            )
            self.assertEqual(
                record.consumed_at_ms,
                self.now_ms,
            )
        finally:
            database.close()

    def test_verification_replaces_the_untrusted_signup_password(
        self,
    ):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )

        calls = []

        self.service.verify(
            issued.token,
            password_hash_factory=lambda: (
                calls.append("hashed")
                or "verified-owner-password-hash"
            ),
        )

        database = self.Session()
        user = database.query(User).one()
        self.assertEqual(
            user.password,
            "verified-owner-password-hash",
        )
        self.assertTrue(user.email_verified)
        database.close()
        self.assertEqual(calls, ["hashed"])

    def test_invalid_token_does_not_run_password_hashing(self):
        calls = []

        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.verify(
                "unknown-token",
                password_hash_factory=lambda: (
                    calls.append("hashed")
                    or "must-not-be-used"
                ),
            )

        self.assertEqual(calls, [])

    def test_failed_password_hash_rolls_back_verification(self):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )

        with self.assertRaises(RuntimeError):
            self.service.verify(
                issued.token,
                password_hash_factory=lambda: (
                    (_ for _ in ()).throw(
                        RuntimeError("hashing failed")
                    )
                ),
            )

        database = self.Session()
        user = database.query(User).one()
        record = database.query(
            EmailVerificationToken
        ).one()
        self.assertFalse(user.email_verified)
        self.assertEqual(user.password, "hashed")
        self.assertIsNone(record.consumed_at_ms)
        database.close()

    def test_resend_keeps_previous_token_until_one_is_used(self):
        first = self.service.issue_for_email(
            "patient@example.com"
        )
        second = self.service.issue_for_email(
            "patient@example.com"
        )

        self.assertNotEqual(first.token, second.token)

        self.assertEqual(
            self.service.verify(
                first.token,
                password_hash_factory=lambda: "replacement-hash",
            ),
            "patient@example.com",
        )

        # Successful ownership proof invalidates every other link.
        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.verify(
                second.token,
                password_hash_factory=lambda: "unused-hash",
            )

    def test_issue_cleans_expired_and_consumed_records(self):
        expired = self.service.issue_for_email(
            "patient@example.com"
        )
        self.now_ms = expired.expires_at_ms

        replacement = self.service.issue_for_email(
            "patient@example.com"
        )

        database = self.Session()
        records = (
            database.query(EmailVerificationToken)
            .order_by(EmailVerificationToken.id)
            .all()
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0].token_digest,
            self.service._digest(replacement.token),
        )
        database.close()

        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.verify(
                expired.token,
                password_hash_factory=lambda: "unused-hash",
            )

    def test_hard_cap_preserves_existing_valid_tokens(self):
        service = EmailVerificationService(
            session_factory=self.Session,
            token_secret=TEST_SECRET,
            ttl_seconds=3600,
            max_outstanding_tokens=2,
            clock_ms=lambda: self.now_ms,
        )
        first = service.issue_for_email(
            "patient@example.com"
        )
        service.issue_for_email(
            "patient@example.com"
        )

        with self.assertRaises(
            VerificationTokenCapacityReached
        ):
            service.issue_for_email(
                "patient@example.com"
            )

        database = self.Session()
        self.assertEqual(
            database.query(EmailVerificationToken).count(),
            2,
        )
        database.close()

        self.assertEqual(
            service.verify(
                first.token,
                password_hash_factory=lambda: "replacement-hash",
            ),
            "patient@example.com",
        )

    def test_expired_token_is_rejected(self):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )
        self.now_ms = issued.expires_at_ms

        with self.assertRaises(
            VerificationTokenExpired
        ):
            self.service.verify(
                issued.token,
                password_hash_factory=lambda: "unused-hash",
            )

        database = self.Session()
        user = database.query(User).one()
        self.assertFalse(user.email_verified)
        database.close()

    def test_unknown_token_and_account_are_rejected(self):
        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.verify(
                "unknown-token",
                password_hash_factory=lambda: "unused-hash",
            )

        with self.assertRaises(
            VerificationTokenInvalid
        ):
            self.service.issue_for_email(
                "missing@example.com"
            )

    def test_configuration_requires_secret_and_safe_ttl(self):
        for secret in ("", "too-short"):
            with self.subTest(secret=secret):
                with self.assertRaises(
                    VerificationConfigurationError
                ):
                    EmailVerificationService(
                        session_factory=self.Session,
                        token_secret=secret,
                    )

        for ttl in (0, -1, 604801):
            with self.subTest(ttl=ttl):
                with self.assertRaises(
                    VerificationConfigurationError
                ):
                    EmailVerificationService(
                        session_factory=self.Session,
                        token_secret=TEST_SECRET,
                        ttl_seconds=ttl,
                    )

        for limit in (True, 0, 1, 21, "6"):
            with self.subTest(limit=limit):
                with self.assertRaises(
                    VerificationConfigurationError
                ):
                    EmailVerificationService(
                        session_factory=self.Session,
                        token_secret=TEST_SECRET,
                        max_outstanding_tokens=limit,
                    )


if __name__ == "__main__":
    unittest.main()
