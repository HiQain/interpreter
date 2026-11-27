import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import PasswordResetToken, User
from gateway.password_reset import (
    PasswordResetConfigurationError,
    PasswordResetService,
    PasswordResetTokenCapacityReached,
    PasswordResetTokenExpired,
    PasswordResetTokenInvalid,
)


TEST_SECRET = (
    "password-reset-test-secret-"
    "with-more-than-thirty-two-bytes"
)


class PasswordResetServiceTests(unittest.TestCase):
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
        self.now_ms = 1_900_000_000_000.0

        database = self.Session()
        database.add(
            User(
                email="patient@example.com",
                name="Patient",
                password="original-hash",
                email_verified=True,
                email_verified_at_ms=self.now_ms,
            )
        )
        database.commit()
        database.close()

        self.service = PasswordResetService(
            session_factory=self.Session,
            token_secret=TEST_SECRET,
            ttl_seconds=1800,
            clock_ms=lambda: self.now_ms,
        )

    def tearDown(self):
        self.engine.dispose()

    def test_issue_stores_digest_not_raw_token(self):
        issued = self.service.issue_for_email(
            " Patient@Example.com "
        )

        database = self.Session()
        record = database.query(
            PasswordResetToken
        ).one()

        self.assertNotEqual(
            record.token_digest,
            issued.token,
        )
        self.assertNotIn(
            issued.token,
            record.token_digest,
        )
        self.assertEqual(len(record.token_digest), 64)
        self.assertEqual(
            issued.expires_at_ms,
            self.now_ms + 1_800_000,
        )
        database.close()

    def test_valid_token_replaces_password_once(self):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )

        identity = self.service.reset_password(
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
        user = database.query(User).one()
        record = database.query(
            PasswordResetToken
        ).one()

        self.assertEqual(
            user.password,
            "replacement-password-hash",
        )
        self.assertEqual(
            user.auth_version,
            1,
        )
        self.assertEqual(
            record.consumed_at_ms,
            self.now_ms,
        )
        database.close()

        with self.assertRaises(
            PasswordResetTokenInvalid
        ):
            self.service.reset_password(
                issued.token,
                password_hash_factory=lambda: "unused",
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
                    PasswordResetToken
                ).one()
                record.consumed_at_ms = self.now_ms
                competing.commit()
            finally:
                competing.close()

            return "must-not-replace-password"

        with self.assertRaises(
            PasswordResetTokenInvalid
        ):
            self.service.reset_password(
                issued.token,
                password_hash_factory=(
                    consume_from_competing_session
                ),
            )

        database = self.Session()
        try:
            user = database.query(User).one()
            record = database.query(
                PasswordResetToken
            ).one()

            self.assertEqual(
                user.password,
                "original-hash",
            )
            self.assertEqual(
                record.consumed_at_ms,
                self.now_ms,
            )
        finally:
            database.close()

    def test_success_invalidates_other_reset_links(self):
        first = self.service.issue_for_email(
            "patient@example.com"
        )
        second = self.service.issue_for_email(
            "patient@example.com"
        )

        self.service.reset_password(
            first.token,
            password_hash_factory=lambda: "new-hash",
        )

        with self.assertRaises(
            PasswordResetTokenInvalid
        ):
            self.service.reset_password(
                second.token,
                password_hash_factory=lambda: "unused",
            )

    def test_expired_token_is_rejected(self):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )
        self.now_ms += 1_800_001

        with self.assertRaises(
            PasswordResetTokenExpired
        ):
            self.service.reset_password(
                issued.token,
                password_hash_factory=lambda: "unused",
            )

    def test_invalid_token_skips_password_hashing(self):
        calls = []

        with self.assertRaises(
            PasswordResetTokenInvalid
        ):
            self.service.reset_password(
                "unknown-token",
                password_hash_factory=lambda: (
                    calls.append("hash")
                    or "must-not-be-used"
                ),
            )

        self.assertEqual(calls, [])

    def test_hash_failure_rolls_back_token_and_password(self):
        issued = self.service.issue_for_email(
            "patient@example.com"
        )

        with self.assertRaises(RuntimeError):
            self.service.reset_password(
                issued.token,
                password_hash_factory=lambda: (
                    (_ for _ in ()).throw(
                        RuntimeError("hash failed")
                    )
                ),
            )

        database = self.Session()
        user = database.query(User).one()
        record = database.query(
            PasswordResetToken
        ).one()

        self.assertEqual(
            user.password,
            "original-hash",
        )
        self.assertIsNone(record.consumed_at_ms)
        database.close()

    def test_unverified_and_unknown_accounts_are_rejected(self):
        database = self.Session()
        user = database.query(User).one()
        user.email_verified = False
        database.commit()
        database.close()

        for identity in (
            "patient@example.com",
            "missing@example.com",
        ):
            with self.subTest(identity=identity):
                with self.assertRaises(
                    PasswordResetTokenInvalid
                ):
                    self.service.issue_for_email(identity)

    def test_capacity_preserves_existing_tokens(self):
        service = PasswordResetService(
            session_factory=self.Session,
            token_secret=TEST_SECRET,
            ttl_seconds=1800,
            max_outstanding_tokens=2,
            clock_ms=lambda: self.now_ms,
        )

        first = service.issue_for_email(
            "patient@example.com"
        )
        second = service.issue_for_email(
            "patient@example.com"
        )

        with self.assertRaises(
            PasswordResetTokenCapacityReached
        ):
            service.issue_for_email(
                "patient@example.com"
            )

        self.assertEqual(
            service.reset_password(
                first.token,
                password_hash_factory=lambda: "new-hash",
            ),
            "patient@example.com",
        )
        self.assertNotEqual(first.token, second.token)

    def test_configuration_rejects_unsafe_values(self):
        for secret in ("", "short"):
            with self.subTest(secret=secret):
                with self.assertRaises(
                    PasswordResetConfigurationError
                ):
                    PasswordResetService(
                        session_factory=self.Session,
                        token_secret=secret,
                    )

        for ttl in (0, 59, 86401, True):
            with self.subTest(ttl=ttl):
                with self.assertRaises(
                    PasswordResetConfigurationError
                ):
                    PasswordResetService(
                        session_factory=self.Session,
                        token_secret=TEST_SECRET,
                        ttl_seconds=ttl,
                    )

        for limit in (0, 11, True):
            with self.subTest(limit=limit):
                with self.assertRaises(
                    PasswordResetConfigurationError
                ):
                    PasswordResetService(
                        session_factory=self.Session,
                        token_secret=TEST_SECRET,
                        max_outstanding_tokens=limit,
                    )


if __name__ == "__main__":
    unittest.main()
