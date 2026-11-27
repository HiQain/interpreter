"""06K-C1BT-E synthetic SQLite + fake Redis receipt unit tests."""
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from gateway.database import Base
from gateway.clinical_event_routes import ClinicalEventRouteStore
from gateway.clinical_ack_reconciler import ClinicalAckReconciler
from gateway.models import ClinicalEventRoute


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.error = None
        self.calls = []
    def get(self, key):
        self.calls.append(key)
        if self.error:
            raise self.error
        return self.data.get(key)


class TestClinicalAckReconciler(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.Factory = sessionmaker(bind=self.engine)
        self.clock = 1000.0
        self.routes = ClinicalEventRouteStore(session_factory=self.Factory, clock_ms=lambda: self.clock)
        self.redis = FakeRedis()
        self.reconciler = ClinicalAckReconciler(route_store=self.routes, redis_client=self.redis)
        self.stream = 'synthetic:interpreter.audio.input'
    def tearDown(self):
        self.engine.dispose()
    async def register(self, digit='a'):
        ref = self.stream + ':payload:' + digit * 32
        await self.routes.register(payload_ref=ref, stream_key=self.stream, event_id='event-'+digit,
                                   consultation_id='synthetic-session', recipient_id='synthetic-doctor',
                                   payload_deadline_ms=3000.0, route_expires_at_ms=25000.0)
        return ref
    def state(self, ref):
        with self.Factory() as db:
            row = db.query(ClinicalEventRoute).filter_by(payload_ref=ref).one()
            return row.completed_at_ms
    async def test_present_receipt_marks_completed(self):
        ref = await self.register()
        self.redis.data[ref+':acked'] = '1'
        result = await self.reconciler.reconcile_once()
        self.assertEqual((result.examined, result.completed, result.without_receipt), (1,1,0))
        self.assertIsNotNone(self.state(ref))
    async def test_absent_receipt_never_marks_complete(self):
        ref = await self.register()
        result = await self.reconciler.reconcile_once()
        self.assertEqual((result.examined, result.completed, result.without_receipt), (1,0,1))
        self.assertIsNone(self.state(ref))
    async def test_redis_outage_fails_closed(self):
        ref = await self.register()
        self.redis.error = ConnectionError('isolated Redis outage')
        with self.assertRaises(ConnectionError):
            await self.reconciler.reconcile_once()
        self.assertIsNone(self.state(ref))
    async def test_database_failure_keeps_route_open(self):
        ref = await self.register()
        self.redis.data[ref+':acked'] = '1'
        original = self.routes.mark_completed
        async def failure(**kwargs):
            raise RuntimeError('database unavailable')
        self.routes.mark_completed = failure
        try:
            with self.assertRaisesRegex(RuntimeError, 'database unavailable'):
                await self.reconciler.reconcile_once()
        finally:
            self.routes.mark_completed = original
        self.assertIsNone(self.state(ref))
    async def test_second_pass_idempotent(self):
        ref = await self.register()
        self.redis.data[ref+':acked'] = b'1'
        self.assertEqual((await self.reconciler.reconcile_once()).completed, 1)
        self.assertEqual((await self.reconciler.reconcile_once()).examined, 0)
    async def test_mixed_batch_never_marks_missing(self):
        a = await self.register('a')
        b = await self.register('b')
        self.redis.data[b+':acked'] = '1'
        result = await self.reconciler.reconcile_once(limit=2)
        self.assertEqual((result.examined,result.completed,result.without_receipt),(2,1,1))
        self.assertIsNone(self.state(a))
        self.assertIsNotNone(self.state(b))
    async def test_corrupt_receipt_fails_closed(self):
        ref = await self.register()
        self.redis.data[ref+':acked'] = 'garbled'
        with self.assertRaisesRegex(RuntimeError, 'Invalid clinical ACK receipt'):
            await self.reconciler.reconcile_once()
        self.assertIsNone(self.state(ref))
    async def test_batch_limit_is_enforced(self):
        await self.register('a')
        await self.register('b')
        result = await self.reconciler.reconcile_once(limit=1)
        self.assertEqual(result.examined, 1)
        with self.assertRaises(ValueError):
            await self.reconciler.reconcile_once(limit=0)
        with self.assertRaises(ValueError):
            await self.routes.list_unresolved_for_ack(limit=True)
    async def test_cursor_rotates_past_missing_receipts(self):
        a = await self.register('a')
        b = await self.register('b')
        self.redis.data[b+':acked'] = '1'
        first = await self.reconciler.reconcile_once(limit=1)
        self.assertEqual((first.completed, first.without_receipt), (0,1))
        second = await self.reconciler.reconcile_once(limit=1)
        self.assertEqual(second.completed, 1)
        self.assertIsNone(self.state(a))
        self.assertIsNotNone(self.state(b))
    async def test_no_clinical_content_in_result(self):
        ref = await self.register()
        self.redis.data[ref+':acked'] = '1'
        result = await self.reconciler.reconcile_once()
        self.assertEqual(set(vars(result)), {'examined','completed','without_receipt','already_completed'})
