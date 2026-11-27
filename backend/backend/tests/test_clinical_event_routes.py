from __future__ import annotations
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.exc import IntegrityError
from gateway.database import Base
from gateway.models import ClinicalEventRoute
from gateway.clinical_event_routes import ClinicalEventRouteStore


class ClinicalEventRouteStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 1000.0
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.Factory = sessionmaker(bind=self.engine)
        self.store = ClinicalEventRouteStore(session_factory=self.Factory, clock_ms=lambda: self.now)
        self.stream = "meduno:interpreter.audio.input"
        self.ref = self.stream + ":payload:" + "a" * 32

    def tearDown(self):
        self.engine.dispose()

    def kwargs(self):
        return dict(payload_ref=self.ref, stream_key=self.stream,
                    event_id="synthetic-event", consultation_id="synthetic-consultation",
                    recipient_id="synthetic-doctor", payload_deadline_ms=4000.0,
                    route_expires_at_ms=20000.0)

    async def test_register_and_identical_retry(self):
        args = self.kwargs()
        self.assertTrue(await self.store.register(**args))
        self.assertFalse(await self.store.register(**args))
        with self.Factory() as db:
            self.assertEqual(db.query(ClinicalEventRoute).count(), 1)

    async def test_conflicting_route_rejected(self):
        args = self.kwargs()
        await self.store.register(**args)
        args["recipient_id"] = "different-recipient"
        with self.assertRaises(IntegrityError):
            await self.store.register(**args)

    async def test_expiry_and_completion(self):
        args = self.kwargs()
        await self.store.register(**args)
        self.assertIsNone(await self.store.expired_route(payload_ref=self.ref, stream_key=self.stream))
        self.now = 4001.0
        item = await self.store.expired_route(payload_ref=self.ref, stream_key=self.stream)
        self.assertEqual(item["recipient_id"], "synthetic-doctor")
        self.assertIsNone(await self.store.expired_route(payload_ref=self.ref, stream_key="another:stream"))
        self.assertTrue(await self.store.mark_completed(payload_ref=self.ref, stream_key=self.stream))
        self.assertFalse(await self.store.mark_completed(payload_ref=self.ref, stream_key=self.stream))
        self.assertIsNone(await self.store.expired_route(payload_ref=self.ref, stream_key=self.stream))

    async def test_does_not_purge_unresolved_routes(self):
        await self.store.register(**self.kwargs())
        self.now = 21000.0
        self.assertEqual(await self.store.purge_completed_expired(), 0)
        with self.Factory() as db:
            self.assertEqual(db.query(ClinicalEventRoute).count(), 1)
        self.assertTrue(await self.store.mark_completed(payload_ref=self.ref, stream_key=self.stream))
        self.assertEqual(await self.store.purge_completed_expired(), 1)

    async def test_invalid_reference_and_deadline_rejected(self):
        args = self.kwargs()
        args["payload_ref"] = "other:payload:" + "a" * 32
        with self.assertRaises(ValueError):
            await self.store.register(**args)
        args = self.kwargs()
        args["payload_deadline_ms"] = 9999999999.0
        with self.assertRaises(ValueError):
            await self.store.register(**args)

    def test_schema_has_no_clinical_payload(self):
        cols = {col.name for col in ClinicalEventRoute.__table__.columns}
        self.assertFalse(cols & {"audio", "audio_b64", "transcript", "payload", "source_text", "translated_text", "error_detail"})
