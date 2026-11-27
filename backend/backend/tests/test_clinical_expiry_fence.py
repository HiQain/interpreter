"""06K-C1BT-F2 synthetic fence/outbox sequencing tests, no live Redis."""
import unittest
from gateway.clinical_expiry_fence import ClinicalExpiryFenceCoordinator

STREAM='meduno:f2:interpreter.audio.input'
REF=STREAM + ':payload:' + 'a'*32
ROUTE=dict(payload_ref=REF, event_id='synthetic-event',
           consultation_id='synthetic-consultation', recipient_id='synthetic-doctor')

class Routes:
    def __init__(self):
        self.row=dict(ROUTE)
        self.error=None
        self.calls=[]
    async def expired_route(self, *, payload_ref, stream_key):
        self.calls.append('route')
        if self.error: raise self.error
        assert payload_ref==REF and stream_key==STREAM
        return self.row

class Redis:
    def __init__(self):
        self.state='FENCED'
        self.error=None
        self.calls=[]
    def eval(self, script, nkeys, stream, ref):
        self.calls.append('fence')
        assert nkeys==2 and stream==STREAM and ref==REF
        assert 'XRANGE' in script and "'ACKED'" in script
        assert 'SET' in script and "'NX'" in script
        if self.error: raise self.error
        return self.state

class Outbox:
    def __init__(self):
        self.calls=[]
        self.error=None
        self.created=True
    async def record(self, **kwargs):
        self.calls.append(kwargs)
        if self.error: raise self.error
        return self.created

class TestExpiryFence(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.routes=Routes()
        self.redis=Redis()
        self.outbox=Outbox()
        self.co=ClinicalExpiryFenceCoordinator(route_store=self.routes,
            redis_client=self.redis, failure_outbox_store=self.outbox,
            clock_ms=lambda: 1_000_000)
    async def run_co(self):
        return await self.co.fence_and_record(candidate=dict(ROUTE, stream_key=STREAM))
    async def test_success_outbox_only_after_fence(self):
        result=await self.run_co()
        self.assertEqual(result.status,'OUTBOX_DURABLE')
        self.assertTrue(result.outbox_recorded)
        self.assertEqual(self.outbox.calls[0]['reason_code'],'clinical_retention_expired')
        self.assertEqual(self.outbox.calls[0]['expires_at_ms'],4_600_000)
        self.assertEqual(self.routes.calls,['route'])
        self.assertEqual(self.redis.calls,['fence'])
    async def test_ack_receipt_prevents_notification(self):
        self.redis.state='ACKED'
        self.assertEqual((await self.run_co()).status,'ACKED')
        self.assertFalse(self.outbox.calls)
    async def test_payload_present_prevents_notification(self):
        self.redis.state='PAYLOAD_PRESENT'
        self.assertEqual((await self.run_co()).status,'PAYLOAD_PRESENT')
        self.assertFalse(self.outbox.calls)
    async def test_ambiguous_state_prevents_notification(self):
        self.redis.state='AMBIGUOUS'
        self.assertEqual((await self.run_co()).status,'AMBIGUOUS')
        self.assertFalse(self.outbox.calls)
    async def test_stale_sql_candidate_prevents_fence(self):
        self.routes.row=None
        self.assertEqual((await self.run_co()).status,'NOT_ELIGIBLE')
        self.assertFalse(self.redis.calls)
    async def test_redis_outage_fails_closed(self):
        self.redis.error=ConnectionError('synthetic outage')
        with self.assertRaises(ConnectionError): await self.run_co()
        self.assertFalse(self.outbox.calls)
    async def test_outbox_outage_propagates_after_fence(self):
        self.outbox.error=RuntimeError('synthetic DB outage')
        with self.assertRaises(RuntimeError): await self.run_co()
        self.assertEqual(self.redis.calls,['fence'])
    async def test_idempotent_existing_outbox(self):
        self.outbox.created=False
        result=await self.run_co()
        self.assertEqual(result.status,'OUTBOX_DURABLE')
        self.assertFalse(result.outbox_recorded)
    async def test_bad_reference_rejected(self):
        with self.assertRaises(ValueError):
            await self.co.fence_and_record(candidate={'stream_key':STREAM,'payload_ref':'evil'})
        self.assertFalse(self.redis.calls)
    async def test_bad_redis_status_fails_closed(self):
        self.redis.state='UNEXPECTED'
        with self.assertRaises(RuntimeError): await self.run_co()
        self.assertFalse(self.outbox.calls)
