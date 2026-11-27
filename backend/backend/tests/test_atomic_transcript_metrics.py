
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import (
    ConsultationAccess,
    ConsultationTranscript,
    SecurityAuditEvent,
)
from gateway.security_audit import DurableSecurityAuditLog
from gateway.transcript_archive import (
    TranscriptArchive,
    TranscriptAccessDenied,
)


SECRET = "meduno-atomic-metrics-test-secret-123456789"


class AtomicMetricsTests(unittest.IsolatedAsyncioTestCase):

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
            logger=MagicMock(),
        )

        self.archive = TranscriptArchive(
            session_factory=self.Session,
            retain=True,
        )

        db = self.Session()
        try:
            db.add(
                ConsultationAccess(
                    consultation_id="consultation-1",
                    patient_email="patient@example.com",
                    doctor_email="doctor@example.com",
                )
            )
            db.add(
                ConsultationTranscript(
                    consultation_id="consultation-1",
                    sequence=1,
                    direction="doctor-to-patient",
                    speaker_id="doctor@example.com",
                    source_text="PRIVATE CLINICAL TEXT",
                    translated_text="PRIVATE TRANSLATION",
                    source_language="en",
                    target_language="ur",
                    created_at_ms=1800000000000.0,
                )
            )
            db.commit()
        finally:
            db.close()

    def tearDown(self):
        self.engine.dispose()

    async def erase(self, who="doctor@example.com"):
        return await self.archive.erase_audited(
            consultation_id="consultation-1",
            participant_id=who,
            audit_writer=self.writer,
        )

    def counts(self):
        db = self.Session()
        try:
            return (
                db.query(ConsultationTranscript).count(),
                db.query(SecurityAuditEvent).count(),
            )
        finally:
            db.close()

    async def test_committed_delete_increments_success(self):
        self.assertEqual(await self.erase(), 1)
        self.assertEqual(self.counts(), (0, 1))
        self.assertEqual(
            self.writer.write_metrics(),
            {
                "success_total": 1,
                "failure_total": 0,
            },
        )

    async def test_audit_insert_failure_increments_outage(self):
        def reject_audit(
            connection, cursor, statement,
            parameters, context, executemany,
        ):
            if "INSERT INTO security_audit_events" in statement:
                raise RuntimeError(
                    "PRIVATE database connection detail"
                )

        event.listen(
            self.engine,
            "before_cursor_execute",
            reject_audit,
        )

        try:
            with self.assertRaises(RuntimeError):
                await self.erase()
        finally:
            event.remove(
                self.engine,
                "before_cursor_execute",
                reject_audit,
            )

        self.assertEqual(self.counts(), (1, 0))
        self.assertEqual(
            self.writer.write_metrics(),
            {
                "success_total": 0,
                "failure_total": 1,
            },
        )
        self.assertEqual(
            self.writer.persistence_status(),
            {
                "unavailable": True,
                "persistence_failure_total": 1,
            },
        )

        logs = str(self.writer.logger.mock_calls)
        self.assertNotIn("PRIVATE", logs)

    async def test_recovery_after_atomic_failure(self):
        self.writer.note_atomic_persistence_failure()

        self.assertEqual(await self.erase(), 1)

        self.assertEqual(
            self.writer.persistence_status(),
            {
                "unavailable": False,
                "persistence_failure_total": 1,
            },
        )
        self.writer.logger.info.assert_called_once_with(
            "AUDIT_PERSISTENCE_RECOVERED"
        )

    async def test_invalid_audit_event_not_outage(self):
        with patch.object(
            self.writer,
            "prepare_event",
            side_effect=ValueError("invalid event"),
        ):
            with self.assertRaises(ValueError):
                await self.erase()

        self.assertEqual(self.counts(), (1, 0))
        self.assertEqual(
            self.writer.persistence_status(),
            {
                "unavailable": False,
                "persistence_failure_total": 0,
            },
        )

    async def test_unauthorized_not_counted_as_outage(self):
        with self.assertRaises(TranscriptAccessDenied):
            await self.erase("outsider@example.com")

        self.assertEqual(self.counts(), (1, 0))
        self.assertEqual(
            self.writer.write_metrics(),
            {
                "success_total": 0,
                "failure_total": 0,
            },
        )

    async def test_monitoring_exception_after_commit_is_safe(self):
        with patch.object(
            self.writer,
            "note_atomic_commit",
            side_effect=RuntimeError(
                "PRIVATE monitoring failure"
            ),
        ):
            removed = await self.erase()

        # Commit already happened; return success, never 503.
        self.assertEqual(removed, 1)
        self.assertEqual(self.counts(), (0, 1))

    async def test_zero_row_delete_is_audited_and_counted(self):
        self.assertEqual(await self.erase(), 1)
        self.assertEqual(await self.erase(), 0)

        self.assertEqual(self.counts(), (0, 2))
        self.assertEqual(
            self.writer.write_metrics()["success_total"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
