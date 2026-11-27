import json
import logging
from unittest.mock import MagicMock
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import SecurityAuditEvent
from gateway.security_audit import (
    DurableSecurityAuditLog,
    SecurityAuditConfigurationError,
    SecurityAuditSettings,
)


SECRET = (
    "security-audit-test-secret-"
    "with-more-than-thirty-two-bytes"
)


class SecurityAuditSettingsTests(unittest.TestCase):
    def test_production_requires_independent_secret(self):
        with self.assertRaises(
            SecurityAuditConfigurationError
        ):
            SecurityAuditSettings.from_env(
                {
                    "MEDUNO_ENV": "production",
                },
                fallback_secret="j" * 48,
            )

        with self.assertRaises(
            SecurityAuditConfigurationError
        ):
            SecurityAuditSettings.from_env(
                {
                    "MEDUNO_ENV": "production",
                    "MEDUNO_AUDIT_SECRET": "j" * 48,
                },
                fallback_secret="j" * 48,
            )

        settings = SecurityAuditSettings.from_env(
            {
                "MEDUNO_ENV": "production",
                "MEDUNO_AUDIT_SECRET": "a" * 48,
            },
            fallback_secret="j" * 48,
        )

        self.assertEqual(
            settings.environment,
            "production",
        )
        self.assertEqual(
            settings.digest_secret,
            "a" * 48,
        )

    def test_short_configured_secret_is_rejected(self):
        with self.assertRaises(
            SecurityAuditConfigurationError
        ):
            SecurityAuditSettings.from_env(
                {
                    "MEDUNO_ENV": "development",
                    "MEDUNO_AUDIT_SECRET": "short",
                },
                fallback_secret="j" * 48,
            )

    def test_development_derives_stable_separate_secret(self):
        first = SecurityAuditSettings.from_env(
            {
                "MEDUNO_ENV": "development",
            },
            fallback_secret="j" * 48,
        )
        second = SecurityAuditSettings.from_env(
            {
                "MEDUNO_ENV": "development",
            },
            fallback_secret="j" * 48,
        )
        changed = SecurityAuditSettings.from_env(
            {
                "MEDUNO_ENV": "development",
            },
            fallback_secret="k" * 48,
        )

        self.assertEqual(
            first.digest_secret,
            second.digest_secret,
        )
        self.assertNotEqual(
            first.digest_secret,
            "j" * 48,
        )
        self.assertNotEqual(
            first.digest_secret,
            changed.digest_secret,
        )
        self.assertEqual(
            len(first.digest_secret),
            64,
        )

    def test_development_requires_fallback_when_unconfigured(
        self,
    ):
        with self.assertRaises(
            SecurityAuditConfigurationError
        ):
            SecurityAuditSettings.from_env(
                {
                    "MEDUNO_ENV": "development",
                },
                fallback_secret=None,
            )


class SecurityAuditWriterTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.writer = DurableSecurityAuditLog(
            session_factory=self.Session,
            digest_secret=SECRET,
            clock_ms=lambda: 1_800_000_000_000.0,
        )

    def tearDown(self):
        self.engine.dispose()

    def read_events(self):
        database = self.Session()
        try:
            return (
                database.query(SecurityAuditEvent)
                .order_by(SecurityAuditEvent.id)
                .all()
            )
        finally:
            database.close()

    def test_writes_only_bounded_codes_and_keyed_digests(self):
        raw_actor = "Patient@Example.com"
        raw_resource = "consultation-private-123"
        raw_network = "203.0.113.44"

        written = self.writer.record(
            action="authentication.login",
            outcome="allowed",
            actor_identity=raw_actor,
            resource_type="account",
            resource_identity=raw_resource,
            reason_code="credentials_valid",
            request_id="request-123",
            network_identity=raw_network,
        )

        self.assertTrue(written)

        events = self.read_events()
        self.assertEqual(len(events), 1)

        event = events[0]

        self.assertEqual(
            event.occurred_at_ms,
            1_800_000_000_000.0,
        )
        self.assertEqual(
            event.action,
            "authentication.login",
        )
        self.assertEqual(event.outcome, "allowed")
        self.assertEqual(event.resource_type, "account")
        self.assertEqual(
            event.reason_code,
            "credentials_valid",
        )
        self.assertEqual(event.request_id, "request-123")

        for digest in (
            event.actor_digest,
            event.resource_digest,
            event.network_digest,
        ):
            self.assertEqual(len(digest), 64)
            int(digest, 16)

        self.assertNotEqual(
            event.actor_digest,
            event.resource_digest,
        )

        serialized = json.dumps(
            {
                column.name: getattr(event, column.name)
                for column in SecurityAuditEvent.__table__.columns
            }
        )

        for raw_secret in (
            raw_actor,
            raw_resource,
            raw_network,
            "password",
            "token",
        ):
            self.assertNotIn(raw_secret, serialized)

    def test_same_identity_is_stable_and_domains_are_separate(self):
        self.assertTrue(
            self.writer.record(
                action="authentication.login",
                outcome="denied",
                actor_identity="patient@example.com",
                resource_type="account",
                resource_identity="patient@example.com",
                reason_code="invalid_credentials",
            )
        )
        self.assertTrue(
            self.writer.record(
                action="authentication.logout",
                outcome="success",
                actor_identity="patient@example.com",
                resource_type="account",
                reason_code="sessions_revoked",
            )
        )

        first, second = self.read_events()

        self.assertEqual(
            first.actor_digest,
            second.actor_digest,
        )
        self.assertNotEqual(
            first.actor_digest,
            first.resource_digest,
        )

    def test_rejects_free_text_invalid_codes_and_oversized_ids(self):
        invalid_events = (
            {
                "action": "login\npassword=private",
                "outcome": "denied",
                "resource_type": "account",
            },
            {
                "action": "authentication.login",
                "outcome": "maybe",
                "resource_type": "account",
            },
            {
                "action": "authentication.login",
                "outcome": "allowed",
                "resource_type": "account details",
            },
            {
                "action": "authentication.login",
                "outcome": "denied",
                "resource_type": "account",
                "reason_code": "database password=private",
            },
            {
                "action": "authentication.login",
                "outcome": "denied",
                "resource_type": "account",
                "request_id": "x" * 65,
            },
            {
                "action": "authentication.login",
                "outcome": "denied",
                "resource_type": "account",
                "actor_identity": "x" * 513,
            },
        )

        for event in invalid_events:
            with self.subTest(event=event):
                self.assertFalse(
                    self.writer.record(**event)
                )

        self.assertEqual(self.read_events(), [])

    def test_configuration_requires_strong_secret_and_factory(self):
        with self.assertRaises(
            SecurityAuditConfigurationError
        ):
            DurableSecurityAuditLog(
                session_factory=self.Session,
                digest_secret="too-short",
            )

        with self.assertRaises(
            SecurityAuditConfigurationError
        ):
            DurableSecurityAuditLog(
                session_factory=None,
                digest_secret=SECRET,
            )

    def test_database_failure_rolls_back_closes_and_is_sanitized(
        self,
    ):
        database = MagicMock()
        database.commit.side_effect = RuntimeError(
            "postgres password=private host=internal"
        )

        logger = MagicMock()

        writer = DurableSecurityAuditLog(
            session_factory=lambda: database,
            digest_secret=SECRET,
            logger=logger,
        )

        result = writer.record(
            action="authentication.login",
            outcome="error",
            actor_identity="patient@example.com",
            resource_type="account",
            reason_code="audit_storage_unavailable",
        )

        self.assertFalse(result)
        database.rollback.assert_called_once_with()
        database.close.assert_called_once_with()

        logger.warning.assert_called_once_with(
            "Security audit event could not be persisted"
        )

        logged = " ".join(
            str(value)
            for value in logger.method_calls
        ).lower()

        self.assertNotIn("private", logged)
        self.assertNotIn("internal", logged)
        self.assertNotIn("patient@example.com", logged)


class SecurityAuditRuntimeContractTests(unittest.TestCase):
    def test_runtime_uses_shared_database_factory(self):
        from gateway.database import SessionLocal
        from gateway.security_audit_runtime import (
            SECURITY_AUDIT_SETTINGS,
            security_audit_log,
        )

        self.assertIs(
            security_audit_log.session_factory,
            SessionLocal,
        )
        self.assertEqual(
            security_audit_log.digest_secret,
            SECURITY_AUDIT_SETTINGS
            .digest_secret.encode("utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
