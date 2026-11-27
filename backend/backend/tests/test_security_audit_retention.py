from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import SecurityAuditEvent
from gateway.security_audit import (
    DurableSecurityAuditLog,
    SecurityAuditConfigurationError,
    SecurityAuditMaintenanceError,
    SecurityAuditSettings,
)


SECRET = (
    "security-audit-retention-test-secret-"
    "with-more-than-thirty-two-bytes"
)
NOW_MS = 1_800_000_000_000.0
DAY_MS = 86_400_000


class SecurityAuditRetentionTests(unittest.TestCase):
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
        self.writer = DurableSecurityAuditLog(
            session_factory=self.Session,
            digest_secret=SECRET,
            clock_ms=lambda: NOW_MS,
        )

    def tearDown(self):
        self.engine.dispose()

    def add_event(self, *, age_days):
        database = self.Session()
        try:
            database.add(
                SecurityAuditEvent(
                    occurred_at_ms=(
                        NOW_MS - age_days * DAY_MS
                    ),
                    action="authentication.login",
                    outcome="success",
                    actor_digest=None,
                    resource_type="account",
                    resource_digest=None,
                    reason_code="credentials_valid",
                    request_id=None,
                    network_digest=None,
                )
            )
            database.commit()
        finally:
            database.close()

    def event_ages(self):
        database = self.Session()
        try:
            rows = (
                database.query(SecurityAuditEvent)
                .order_by(
                    SecurityAuditEvent.occurred_at_ms
                )
                .all()
            )
            return [
                round(
                    (
                        NOW_MS - row.occurred_at_ms
                    ) / DAY_MS
                )
                for row in rows
            ]
        finally:
            database.close()

    def test_settings_default_and_configured_retention(self):
        default = SecurityAuditSettings.from_env(
            {},
            fallback_secret=SECRET,
        )
        configured = SecurityAuditSettings.from_env(
            {
                "MEDUNO_AUDIT_RETENTION_DAYS": "730",
            },
            fallback_secret=SECRET,
        )

        padded = SecurityAuditSettings.from_env(
            {
                "MEDUNO_AUDIT_RETENTION_DAYS": (
                    " 365 "
                ),
            },
            fallback_secret=SECRET,
        )

        self.assertEqual(default.retention_days, 365)
        self.assertEqual(
            configured.retention_days,
            730,
        )
        self.assertEqual(padded.retention_days, 365)

    def test_invalid_retention_values_are_rejected(self):
        for value in (
            "29",
            "2556",
            "0",
            "-1",
            "30.0",
            "+365",
            "0365",
            "days",
        ):
            with self.subTest(value=value):
                with self.assertRaises(
                    SecurityAuditConfigurationError
                ):
                    SecurityAuditSettings.from_env(
                        {
                            "MEDUNO_AUDIT_RETENTION_DAYS": (
                                value
                            ),
                        },
                        fallback_secret=SECRET,
                    )

    def test_cleanup_deletes_only_strictly_expired_events(self):
        self.add_event(age_days=366)
        self.add_event(age_days=365)
        self.add_event(age_days=364)
        self.add_event(age_days=1)

        deleted = self.writer.purge_expired(
            retention_days=365,
        )

        self.assertEqual(deleted, 1)
        self.assertEqual(
            self.event_ages(),
            [365, 364, 1],
        )

    def test_cleanup_rejects_unsafe_runtime_values(self):
        for value in (
            True,
            0,
            29,
            2556,
            "365",
            None,
        ):
            with self.subTest(value=value):
                with self.assertRaises(
                    SecurityAuditConfigurationError
                ):
                    self.writer.purge_expired(
                        retention_days=value,
                    )

    def test_cleanup_failure_is_sanitized_and_rolls_back(self):
        database = MagicMock()
        database.query.side_effect = RuntimeError(
            "postgres password=private host=internal"
        )
        logger = MagicMock()

        writer = DurableSecurityAuditLog(
            session_factory=lambda: database,
            digest_secret=SECRET,
            clock_ms=lambda: NOW_MS,
            logger=logger,
        )

        with self.assertRaises(
            SecurityAuditMaintenanceError
        ) as raised:
            writer.purge_expired(
                retention_days=365,
            )

        self.assertEqual(
            str(raised.exception),
            "Security audit retention cleanup failed",
        )
        database.rollback.assert_called_once()
        database.close.assert_called_once()
        logger.error.assert_called_once_with(
            "Security audit retention cleanup failed"
        )

        visible = (
            str(raised.exception)
            + " "
            + str(logger.mock_calls)
        ).lower()

        self.assertNotIn("password=private", visible)
        self.assertNotIn("host=internal", visible)

    def test_operator_command_uses_configured_retention(self):
        from gateway import security_audit_maintenance

        service = MagicMock()
        service.purge_expired.return_value = 7
        settings = SimpleNamespace(
            retention_days=730,
        )

        original_service = (
            security_audit_maintenance
            .security_audit_log
        )
        original_settings = (
            security_audit_maintenance
            .SECURITY_AUDIT_SETTINGS
        )

        try:
            (
                security_audit_maintenance
                .security_audit_log
            ) = service
            (
                security_audit_maintenance
                .SECURITY_AUDIT_SETTINGS
            ) = settings

            result = (
                security_audit_maintenance.main()
            )
        finally:
            (
                security_audit_maintenance
                .security_audit_log
            ) = original_service
            (
                security_audit_maintenance
                .SECURITY_AUDIT_SETTINGS
            ) = original_settings

        self.assertEqual(result, 0)
        service.purge_expired.assert_called_once_with(
            retention_days=730,
        )


if __name__ == "__main__":
    unittest.main()
