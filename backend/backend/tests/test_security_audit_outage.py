
from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from gateway.security_audit import DurableSecurityAuditLog


SECRET = "meduno-outage-monitoring-secret-0123456789"


def event(writer, *, action="phi.transcript.read"):
    return writer.record(
        action=action,
        outcome="success",
        resource_type="consultation",
        actor_identity="doctor@example.com",
        resource_identity="private-consultation",
        reason_code="access_allowed",
    )


class AuditOutageTests(unittest.TestCase):

    def writer(self, factory, logger=None):
        return DurableSecurityAuditLog(
            session_factory=factory,
            digest_secret=SECRET,
            logger=logger or MagicMock(),
        )

    def test_invalid_input_is_not_a_database_outage(self):
        logger = MagicMock()
        factory = MagicMock()
        writer = self.writer(factory, logger)

        self.assertFalse(
            event(writer, action="invalid action")
        )

        factory.assert_not_called()
        self.assertEqual(
            writer.persistence_status(),
            {
                "unavailable": False,
                "persistence_failure_total": 0,
            },
        )
        logger.error.assert_not_called()
        self.assertEqual(
            writer.write_metrics()["failure_total"], 1
        )

    def test_database_outage_emits_one_transition(self):
        logger = MagicMock()
        database = MagicMock()
        database.commit.side_effect = OSError(
            "postgres password=PRIVATE host=internal"
        )

        writer = self.writer(lambda: database, logger)

        self.assertFalse(event(writer))
        self.assertFalse(event(writer))

        self.assertEqual(
            writer.persistence_status(),
            {
                "unavailable": True,
                "persistence_failure_total": 2,
            },
        )

        logger.error.assert_called_once_with(
            "AUDIT_PERSISTENCE_UNAVAILABLE"
        )

        messages = str(logger.mock_calls)
        for secret in (
            "PRIVATE",
            "internal",
            "doctor@example.com",
            "private-consultation",
        ):
            self.assertNotIn(secret, messages)

    def test_session_factory_failure_is_counted(self):
        logger = MagicMock()

        def fail():
            raise ConnectionError(
                "private database connection"
            )

        writer = self.writer(fail, logger)

        self.assertFalse(event(writer))
        self.assertTrue(
            writer.persistence_status()["unavailable"]
        )
        logger.error.assert_called_once_with(
            "AUDIT_PERSISTENCE_UNAVAILABLE"
        )

    def test_success_after_outage_emits_recovery(self):
        logger = MagicMock()
        failing = MagicMock()
        failing.commit.side_effect = OSError(
            "database unavailable"
        )
        healthy = MagicMock()

        sessions = iter([failing, healthy])
        writer = self.writer(
            lambda: next(sessions),
            logger
        )

        self.assertFalse(event(writer))
        self.assertTrue(event(writer))

        self.assertEqual(
            writer.persistence_status(),
            {
                "unavailable": False,
                "persistence_failure_total": 1,
            },
        )

        logger.info.assert_called_once_with(
            "AUDIT_PERSISTENCE_RECOVERED"
        )
        self.assertEqual(
            writer.write_metrics(),
            {
                "success_total": 1,
                "failure_total": 1,
            },
        )

    def test_repeated_healthy_writes_do_not_emit_recovery(self):
        logger = MagicMock()
        writer = self.writer(lambda: MagicMock(), logger)

        self.assertTrue(event(writer))
        self.assertTrue(event(writer))

        logger.error.assert_not_called()
        logger.info.assert_not_called()


if __name__ == "__main__":
    unittest.main()
