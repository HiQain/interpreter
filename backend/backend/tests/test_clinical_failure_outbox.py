from __future__ import annotations
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from gateway.database import Base
from gateway.models import ClinicalFailureOutbox
from gateway.clinical_failure_outbox import ClinicalFailureOutboxStore


class ClinicalFailureOutboxTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine=create_engine("sqlite://",connect_args={"check_same_thread":False},poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.Factory=sessionmaker(bind=self.engine)
        self.store=ClinicalFailureOutboxStore(session_factory=self.Factory,clock_ms=lambda:1000.0)

    def tearDown(self):
        self.engine.dispose()

    def arguments(self):
        return dict(event_id="event-synthetic-1",consultation_id="consultation-synthetic",
                    recipient_id="recipient-synthetic",reason_code="clinical_input_expired",
                    expires_at_ms=60000.0)

    async def test_record_and_idempotent_retry(self):
        args=self.arguments()
        self.assertTrue(await self.store.record(**args))
        self.assertFalse(await self.store.record(**args))
        with self.Factory() as db:
            self.assertEqual(db.query(ClinicalFailureOutbox).count(),1)

    async def test_rejects_sensitive_arbitrary_reason(self):
        args=self.arguments();args["reason_code"]="patient had chest pain"
        with self.assertRaises(ValueError):
            await self.store.record(**args)

    async def test_rejects_unbounded_deadline(self):
        args=self.arguments();args["expires_at_ms"]=1000.0 + 90000000
        with self.assertRaises(ValueError):
            await self.store.record(**args)

    async def test_conflicting_duplicate_not_silently_accepted(self):
        args=self.arguments()
        await self.store.record(**args)
        args["consultation_id"]="different-consultation"
        from sqlalchemy.exc import IntegrityError
        with self.assertRaises(IntegrityError):
            await self.store.record(**args)

    async def test_pending_is_scoped_and_does_not_ack(self):
        await self.store.record(**self.arguments())
        args = self.arguments()
        args.update(event_id="event-synthetic-2", recipient_id="other-recipient")
        await self.store.record(**args)
        own = await self.store.pending_for(
            consultation_id="consultation-synthetic",
            recipient_id="recipient-synthetic")
        self.assertEqual(own, [{"event_id": "event-synthetic-1",
                                "reason_code": "clinical_input_expired"}])
        self.assertEqual(await self.store.pending_for(
            consultation_id="wrong-room",
            recipient_id="recipient-synthetic"), [])
        with self.Factory() as db:
            self.assertIsNone(db.query(ClinicalFailureOutbox).filter_by(
                event_id="event-synthetic-1").one().delivered_at_ms)

    async def test_client_ack_scoped_and_idempotent(self):
        await self.store.record(**self.arguments())
        self.assertFalse(await self.store.acknowledge(
            consultation_id="wrong-room", recipient_id="recipient-synthetic",
            event_id="event-synthetic-1"))
        self.assertFalse(await self.store.acknowledge(
            consultation_id="consultation-synthetic", recipient_id="wrong-recipient",
            event_id="event-synthetic-1"))
        args = dict(consultation_id="consultation-synthetic",
                    recipient_id="recipient-synthetic", event_id="event-synthetic-1")
        self.assertTrue(await self.store.acknowledge(**args))
        self.assertFalse(await self.store.acknowledge(**args))
        self.assertEqual(await self.store.pending_for(
            consultation_id=args["consultation_id"],
            recipient_id=args["recipient_id"]), [])

    async def test_expired_records_are_not_replayed_or_acknowledged(self):
        clock = [1000.0]
        self.store.clock_ms = lambda: clock[0]
        await self.store.record(**self.arguments())
        clock[0] = 60000.0
        self.assertEqual(await self.store.pending_for(
            consultation_id="consultation-synthetic",
            recipient_id="recipient-synthetic"), [])
        self.assertFalse(await self.store.acknowledge(
            consultation_id="consultation-synthetic",
            recipient_id="recipient-synthetic", event_id="event-synthetic-1"))
        self.assertEqual(await self.store.purge_expired(), 1)
        self.assertEqual(await self.store.purge_expired(), 0)

    async def test_pending_limit_validation(self):
        for limit in (0, 101, True, 1.2):
            with self.assertRaises(ValueError):
                await self.store.pending_for(
                    consultation_id="consultation-synthetic",
                    recipient_id="recipient-synthetic", limit=limit)

    def test_outbox_schema_contains_no_raw_clinical_content_fields(self):
        names={col.name for col in ClinicalFailureOutbox.__table__.columns}
        self.assertFalse(names & {"audio", "audio_b64", "transcript", "payload", "error_detail", "source_text", "translated_text"})
