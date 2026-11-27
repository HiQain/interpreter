
from __future__ import annotations

import concurrent.futures
import logging
import threading
import unittest
from unittest.mock import MagicMock

from gateway.security_audit import DurableSecurityAuditLog


SECRET = "meduno-audit-observability-secret-1234567890"


def new_writer(session_factory, logger=None):
    return DurableSecurityAuditLog(
        session_factory=session_factory,
        digest_secret=SECRET,
        logger=logger or logging.getLogger(
            "meduno.test.audit.observability"
        ),
    )


def write_event(writer):
    return writer.record(
        action="phi.transcript.read",
        outcome="success",
        actor_identity="doctor@example.com",
        resource_type="consultation",
        resource_identity="private-consultation",
        reason_code="access_allowed",
    )


class AuditObservabilityTests(unittest.TestCase):

    def test_success_counter(self):
        database = MagicMock()
        writer = new_writer(lambda: database)

        self.assertEqual(
            writer.write_metrics(),
            {"success_total": 0, "failure_total": 0},
        )

        self.assertTrue(write_event(writer))
        self.assertTrue(write_event(writer))

        self.assertEqual(
            writer.write_metrics(),
            {"success_total": 2, "failure_total": 0},
        )

        self.assertEqual(database.commit.call_count, 2)

    def test_failure_counter_and_sanitization(self):
        database = MagicMock()
        database.commit.side_effect = RuntimeError(
            "postgres password=PRIVATE host=internal"
        )
        logger = MagicMock()

        writer = new_writer(
            lambda: database,
            logger=logger,
        )

        self.assertFalse(write_event(writer))
        self.assertFalse(write_event(writer))

        self.assertEqual(
            writer.write_metrics(),
            {"success_total": 0, "failure_total": 2},
        )

        self.assertEqual(database.rollback.call_count, 2)
        self.assertEqual(database.close.call_count, 2)

        messages = str(logger.mock_calls)
        self.assertNotIn("PRIVATE", messages)
        self.assertNotIn("internal", messages)
        self.assertNotIn("doctor@example.com", messages)
        self.assertNotIn("private-consultation", messages)

    def test_mixed_success_and_failure(self):
        success = MagicMock()
        failure = MagicMock()
        failure.commit.side_effect = OSError(
            "private connection string"
        )

        sessions = iter([success, failure, success])

        writer = new_writer(lambda: next(sessions))

        with self.assertLogs(
            "meduno.test.audit.observability",
            level="WARNING",
        ):
            self.assertTrue(write_event(writer))
            self.assertFalse(write_event(writer))
            self.assertTrue(write_event(writer))

        self.assertEqual(
            writer.write_metrics(),
            {"success_total": 2, "failure_total": 1},
        )

    def test_concurrent_failure_count_is_exact(self):
        database_count = 40
        logger = MagicMock()

        def factory():
            database = MagicMock()
            database.commit.side_effect = OSError(
                "unavailable"
            )
            return database

        writer = new_writer(factory, logger=logger)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=8
        ) as executor:
            results = list(
                executor.map(
                    lambda _: write_event(writer),
                    range(database_count),
                )
            )

        self.assertTrue(all(value is False for value in results))
        self.assertEqual(
            writer.write_metrics(),
            {
                "success_total": 0,
                "failure_total": database_count,
            },
        )


if __name__ == "__main__":
    unittest.main()
