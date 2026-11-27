"""Isolated F4 tests: SQLite proves DB checks; fake Redis proves no premature call."""
from __future__ import annotations
import unittest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from gateway.database import Base
from gateway.models import ClinicalEventRoute, ClinicalFailureOutbox
from gateway.clinical_event_routes import ClinicalEventRouteStore
from gateway.clinical_failure_outbox import ClinicalFailureOutboxStore
from gateway.clinical_expiry_cleanup import ClinicalExpiryCleanup, _CLEANUP_SCRIPT

class CleanupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now=1000.0
        self.engine=create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.Factory=sessionmaker(bind=self.engine)
        self.routes=ClinicalEventRouteStore(session_factory=self.Factory,clock_ms=lambda:self.now)
        self.outbox=ClinicalFailureOutboxStore(session_factory=self.Factory,clock_ms=lambda:self.now)
        self.stream='meduno:f4:synthetic'
        self.ref=self.stream+':payload:'+'a'*32
        self.redis=MagicMock()
        self.redis.eval.return_value='CLEANED'
        self.cleanup=ClinicalExpiryCleanup(route_store=self.routes,failure_outbox_store=self.outbox,
                                           redis_client=self.redis,consumer_group='f4-group')
    def tearDown(self): self.engine.dispose()
    async def route(self,ref=None,event_id='event-one'):
        ref=ref or self.ref
        self.now=1000.0
        await self.routes.register(payload_ref=ref,stream_key=self.stream,event_id=event_id,
                                   consultation_id='consultation',recipient_id='doctor',
                                   payload_deadline_ms=4000,route_expires_at_ms=20000)
        self.now=5000.0
    async def notify(self):
        await self.outbox.record(event_id='event-one',consultation_id='consultation',
                                 recipient_id='doctor',reason_code='clinical_retention_expired',
                                 expires_at_ms=10000)
    async def test_no_outbox_never_mutates_redis(self):
        await self.route()
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertEqual(result.status,'OUTBOX_NOT_DURABLE')
        self.redis.eval.assert_not_called()
    async def test_successful_cleanup_and_completed_journal(self):
        await self.route();await self.notify()
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertEqual(result.status,'CLEANED')
        self.assertTrue(result.route_completed)
        self.redis.eval.assert_called_once()
        self.assertIsNone(await self.routes.expired_route(payload_ref=self.ref,stream_key=self.stream))
    async def test_redis_network_failure_preserves_route(self):
        await self.route();await self.notify()
        self.redis.eval.side_effect=ConnectionError('synthetic Redis down')
        with self.assertRaises(ConnectionError):
            await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertIsNotNone(await self.routes.expired_route(payload_ref=self.ref,stream_key=self.stream))
    async def test_ambiguous_stream_keeps_route(self):
        await self.route();await self.notify()
        self.redis.eval.return_value='GROUP_AMBIGUOUS'
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertEqual(result.status,'GROUP_AMBIGUOUS')
        self.assertFalse(result.route_completed)
    async def test_restarted_cleanup_uses_cleaned_marker(self):
        await self.route();await self.notify()
        self.redis.eval.return_value='ALREADY_CLEANED'
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertTrue(result.route_completed)
    async def test_sibling_retry_blocks_cleanup(self):
        await self.route();await self.notify()
        await self.route(ref=self.stream+':payload:'+'b'*32)
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertEqual(result.status,'SIBLING_AMBIGUOUS')
        self.redis.eval.assert_not_called()
    async def test_invalid_reference_rejected(self):
        with self.assertRaises(ValueError):
            await self.cleanup.cleanup_one(payload_ref='other:payload:'+'a'*32,stream_key=self.stream)
    async def test_no_matching_expired_route(self):
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertEqual(result.status,'NOT_ELIGIBLE')
    async def test_expired_outbox_not_authority(self):
        await self.route();await self.notify()
        self.now=11000
        result=await self.cleanup.cleanup_one(payload_ref=self.ref,stream_key=self.stream)
        self.assertEqual(result.status,'OUTBOX_NOT_DURABLE')
    def test_lua_checks_all_guards_before_mutations(self):
        for guard in ('FENCE_MISSING','ACKED','PAYLOAD_PRESENT','GROUP_AMBIGUOUS'):
            self.assertIn(guard,_CLEANUP_SCRIPT)
        first_mutation=min(_CLEANUP_SCRIPT.index("redis.call('XACK'"),_CLEANUP_SCRIPT.index("redis.call('XDEL'"))
        for guard in ('FENCE_MISSING','ACKED','PAYLOAD_PRESENT','GROUP_AMBIGUOUS'):
            self.assertLess(_CLEANUP_SCRIPT.index(guard),first_mutation)
