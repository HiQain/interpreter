"""C1BT-F1 read-only expiry candidate scanner unit tests."""
import unittest
from gateway.clinical_expired_reference_scanner import ClinicalExpiredReferenceScanner


class Routes:
    def __init__(self, rows):
        self.rows = rows
    async def list_expired_unresolved_for_recovery(self, *, limit, after_id):
        return [row for row in self.rows if row['id'] > after_id][:limit]


class Redis:
    def __init__(self):
        self.data = {}
        self.rows = {}
        self.calls = []
        self.error = None
    def get(self, key):
        self.calls.append(('get', key))
        if self.error:
            raise self.error
        return self.data.get(key)
    def xrange(self, stream, *, min, max, count):
        self.calls.append(('xrange', stream, count))
        if self.error:
            raise self.error
        return self.rows.get(stream, [])[:count]


class TestExpiryScanner(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stream = 'synthetic:interpreter.audio.input'
        self.ref = self.stream + ':payload:' + 'a'*32
        self.row = dict(id=1, stream_key=self.stream, payload_ref=self.ref,
                        event_id='synthetic-event', consultation_id='synthetic-consultation',
                        recipient_id='synthetic-recipient')
        self.redis = Redis()
        self.redis.rows[self.stream] = [('1-0', {'ref': self.ref})]
        self.routes = Routes([self.row])
        self.scanner = ClinicalExpiredReferenceScanner(route_store=self.routes, redis_client=self.redis)
    async def test_candidate_only_with_present_stream_and_no_payload(self):
        r = await self.scanner.scan_once()
        self.assertEqual((r.examined,len(r.candidates)),(1,1))
        self.assertEqual(r.candidates[0]['event_id'], 'synthetic-event')
        self.assertNotIn('delete', [c[0] for c in self.redis.calls])
    async def test_ack_receipt_prevents_candidate(self):
        self.redis.data[self.ref+':acked'] = '1'
        r = await self.scanner.scan_once()
        self.assertEqual((r.with_ack_receipt,len(r.candidates)),(1,0))
    async def test_live_payload_prevents_candidate(self):
        self.redis.data[self.ref] = 'SYNTHETIC_ONLY'
        r = await self.scanner.scan_once()
        self.assertEqual((r.payload_present,len(r.candidates)),(1,0))
    async def test_missing_stream_entry_is_ambiguous(self):
        self.redis.rows[self.stream] = []
        r = await self.scanner.scan_once()
        self.assertEqual((r.ambiguous,len(r.candidates)),(1,0))
    async def test_duplicate_stream_entry_is_ambiguous(self):
        self.redis.rows[self.stream].append(('2-0', {'ref': self.ref}))
        r = await self.scanner.scan_once()
        self.assertEqual((r.ambiguous,len(r.candidates)),(1,0))
    async def test_redis_outage_propagates(self):
        self.redis.error = ConnectionError('synthetic Redis outage')
        with self.assertRaises(ConnectionError):
            await self.scanner.scan_once()
    async def test_invalid_namespace_rejected(self):
        self.row['payload_ref'] = 'invalid:key'
        with self.assertRaises(ValueError):
            await self.scanner.scan_once()
    async def test_corrupt_ack_receipt_rejected(self):
        self.redis.data[self.ref+':acked'] = 'not-an-ack'
        with self.assertRaises(RuntimeError):
            await self.scanner.scan_once()
    async def test_bounded_scan_and_cursor(self):
        ref2 = self.stream + ':payload:' + 'b'*32
        self.routes.rows.append(dict(self.row,id=2,payload_ref=ref2))
        self.redis.rows[self.stream].append(('2-0',{'ref':ref2}))
        a = await self.scanner.scan_once(limit=1)
        b = await self.scanner.scan_once(limit=1)
        self.assertEqual([r['id'] for r in a.candidates], [1])
        self.assertEqual([r['id'] for r in b.candidates], [2])
    async def test_unbounded_response_fails(self):
        class BadRoutes:
            async def list_expired_unresolved_for_recovery(self, **kwargs):
                return [self_row,self_row]
        self_row = self.row
        bad = ClinicalExpiredReferenceScanner(route_store=BadRoutes(),redis_client=self.redis)
        with self.assertRaises(RuntimeError):
            await bad.scan_once(limit=1)
