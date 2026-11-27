
from __future__ import annotations

import unittest

from sqlalchemy import create_engine, event, func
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


SECRET = "meduno-atomic-transcript-audit-secret-123456"


class AtomicTranscriptEraseTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

        self.archive = TranscriptArchive(
            session_factory=self.Session,
            retain=True,
        )

        self.audit = DurableSecurityAuditLog(
            session_factory=self.Session,
            digest_secret=SECRET,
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
                    source_text="PRIVATE CLINICAL CONTENT",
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

    def counts(self):
        db = self.Session()
        try:
            return (
                db.query(ConsultationTranscript).count(),
                db.query(SecurityAuditEvent).count(),
            )
        finally:
            db.close()

    async def erase(self, participant="doctor@example.com"):
        return await self.archive.erase_audited(
            consultation_id="consultation-1",
            participant_id=participant,
            audit_writer=self.audit,
        )

    async def test_deletion_and_audit_commit_together(self):
        removed = await self.erase()

        self.assertEqual(removed, 1)
        self.assertEqual(self.counts(), (0, 1))

        db = self.Session()
        try:
            audit_row = db.query(SecurityAuditEvent).one()
            self.assertEqual(
                audit_row.action, "phi.transcript.erase"
            )
            self.assertEqual(
                audit_row.outcome, "success"
            )
            self.assertNotEqual(
                audit_row.actor_digest,
                "doctor@example.com"
            )
            self.assertEqual(
                len(audit_row.resource_digest), 64
            )
        finally:
            db.close()

    async def test_audit_insert_failure_rolls_back_deletion(self):
        def fail_audit_insert(
            connection,
            cursor,
            statement,
            parameters,
            context,
            executemany,
        ):
            if (
                "INSERT INTO security_audit_events"
                in statement
            ):
                raise RuntimeError(
                    "audit insert intentionally rejected"
                )

        event.listen(
            self.engine,
            "before_cursor_execute",
            fail_audit_insert,
        )
        try:
            with self.assertRaises(RuntimeError):
                await self.erase()
        finally:
            event.remove(
                self.engine,
                "before_cursor_execute",
                fail_audit_insert,
            )

        # The transcript is still available after rollback.
        self.assertEqual(self.counts(), (1, 0))

    async def test_unauthorized_deletion_changes_nothing(self):
        with self.assertRaises(TranscriptAccessDenied):
            await self.erase("intruder@example.com")

        self.assertEqual(self.counts(), (1, 0))

    async def test_invalid_audit_preparation_changes_nothing(self):
        original = self.audit.prepare_event

        def reject(**kwargs):
            raise ValueError("invalid audit event")

        self.audit.prepare_event = reject
        try:
            with self.assertRaises(ValueError):
                await self.erase()
        finally:
            self.audit.prepare_event = original

        self.assertEqual(self.counts(), (1, 0))

    async def test_repeated_authorized_deletion_is_audited(self):
        self.assertEqual(await self.erase(), 1)
        self.assertEqual(await self.erase(), 0)

        self.assertEqual(self.counts(), (0, 2))


if __name__ == "__main__":
    unittest.main()
