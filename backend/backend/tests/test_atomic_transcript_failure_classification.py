
from __future__ import annotations

import unittest
from unittest.mock import MagicMock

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
from gateway.transcript_archive import TranscriptArchive


SECRET = (
    "meduno-atomic-classification-"
    "test-secret-1234567890"
)


class AtomicFailureClassificationTests(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={
                "check_same_thread": False,
            },
            poolclass=StaticPool,
        )

        Base.metadata.create_all(self.engine)

        self.Session = sessionmaker(
            bind=self.engine
        )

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
                    source_text="SYNTHETIC CLINICAL TEXT",
                    translated_text="SYNTHETIC TRANSLATION",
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

    async def erase(self):
        return await self.archive.erase_audited(
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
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

    async def test_transcript_delete_sql_failure_is_not_audit_outage(
        self,
    ):
        observed_delete = []

        def reject_delete(
            connection,
            cursor,
            statement,
            parameters,
            context,
            executemany,
        ):
            normalized = statement.upper().strip()

            if normalized.startswith(
                "DELETE FROM CONSULTATION_TRANSCRIPTS"
            ):
                observed_delete.append(True)
                raise RuntimeError(
                    "SYNTHETIC TRANSCRIPT SQL FAILURE"
                )

        event.listen(
            self.engine,
            "before_cursor_execute",
            reject_delete,
        )

        try:
            with self.assertRaises(RuntimeError):
                await self.erase()
        finally:
            event.remove(
                self.engine,
                "before_cursor_execute",
                reject_delete,
            )

        self.assertEqual(observed_delete, [True])
        self.assertEqual(self.counts(), (1, 0))

        self.assertEqual(
            self.writer.persistence_status(),
            {
                "unavailable": False,
                "persistence_failure_total": 0,
            },
        )
        self.assertEqual(
            self.writer.write_metrics()["failure_total"],
            0,
        )

    async def test_audit_insert_failure_is_counted(
        self,
    ):
        observed_insert = []

        def reject_insert(
            connection,
            cursor,
            statement,
            parameters,
            context,
            executemany,
        ):
            if statement.upper().strip().startswith(
                "INSERT INTO SECURITY_AUDIT_EVENTS"
            ):
                observed_insert.append(True)
                raise RuntimeError(
                    "SYNTHETIC AUDIT SQL FAILURE"
                )

        event.listen(
            self.engine,
            "before_cursor_execute",
            reject_insert,
        )

        try:
            with self.assertRaises(RuntimeError):
                await self.erase()
        finally:
            event.remove(
                self.engine,
                "before_cursor_execute",
                reject_insert,
            )

        self.assertEqual(observed_insert, [True])
        self.assertEqual(self.counts(), (1, 0))
        self.assertEqual(
            self.writer.persistence_status(),
            {
                "unavailable": True,
                "persistence_failure_total": 1,
            },
        )

    async def test_success_clears_previous_audit_outage(
        self,
    ):
        self.writer.note_atomic_persistence_failure()

        self.assertEqual(await self.erase(), 1)
        self.assertEqual(self.counts(), (0, 1))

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


if __name__ == "__main__":
    unittest.main()
