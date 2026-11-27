"""Synthetic tests for journalled ACK receipt and completion ordering."""
import unittest
from dataclasses import dataclass
from interpreter.events import StreamName
from interpreter.transports.redis_stream import RedisStreamTransport

@dataclass
class Delivery:
    stream: StreamName = StreamName.AUDIO_INPUT
    consumer_group: str = "synthetic-group"
    message_id: str = "1-0"

class Redis:
    def __init__(self, log, result=None, error=None):
        self.log = log
        self.result = result
        self.error = error
    def eval(self, script, numkeys, *args):
        self.log.append(("redis_ack", script, numkeys, args))
        if self.error:
            raise self.error
        if self.result is not None:
            return self.result
        return args[0] + ":payload:" + "a" * 32

class Journal:
    def __init__(self, log, result=True, error=None):
        self.log = log
        self.result = result
        self.error = error
    async def register(self, **kwargs):
        return True
    async def mark_completed(self, **kwargs):
        self.log.append(("db_complete", kwargs))
        if self.error:
            raise self.error
        return self.result

class TestJournalledAck(unittest.IsolatedAsyncioTestCase):
    def transport(self, log, *, redis_error=None, db_error=None, db_result=True, redis_result=None):
        journal = Journal(log, result=db_result, error=db_error)
        client = Redis(log, result=redis_result, error=redis_error)
        return RedisStreamTransport(client, stream_prefix="synthetic", clinical_reference_mode=True,
                                   clinical_route_store=journal)

    async def test_redis_receipt_before_postgresql_complete(self):
        log=[]
        await self.transport(log).acknowledge(Delivery())
        self.assertEqual([r[0] for r in log], ["redis_ack", "db_complete"])
        self.assertEqual(log[0][2], 1)
        self.assertIn("MEDUNO_ACK_NOT_PENDING", log[0][1])
        self.assertEqual(log[1][1]["stream_key"], "synthetic:"+StreamName.AUDIO_INPUT.value)
        self.assertEqual(log[1][1]["payload_ref"], log[0][3][0]+":payload:"+"a"*32)

    async def test_redis_ack_failure_does_not_complete_route(self):
        log=[]
        with self.assertRaisesRegex(RuntimeError,"Redis unavailable"):
            await self.transport(log,redis_error=RuntimeError("Redis unavailable")).acknowledge(Delivery())
        self.assertEqual([r[0] for r in log], ["redis_ack"])

    async def test_database_failure_propagates_after_receipt(self):
        log=[]
        with self.assertRaisesRegex(RuntimeError,"database unavailable"):
            await self.transport(log,db_error=RuntimeError("database unavailable")).acknowledge(Delivery())
        self.assertEqual([r[0] for r in log], ["redis_ack","db_complete"])

    async def test_missing_database_row_not_silently_accepted(self):
        log=[]
        with self.assertRaisesRegex(RuntimeError,"journal completion missing"):
            await self.transport(log,db_result=False).acknowledge(Delivery())

    async def test_default_reference_mode_does_not_write_receipts(self):
        log=[]
        client=Redis(log,result=1)
        transport=RedisStreamTransport(client,stream_prefix="synthetic",clinical_reference_mode=True)
        await transport.acknowledge(Delivery())
        self.assertEqual(len(log),1)
        self.assertNotIn("MEDUNO_ACK_NOT_PENDING",log[0][1])

    async def test_legacy_inline_mode_unchanged(self):
        log=[]
        client=Redis(log,result=1)
        await RedisStreamTransport(client,stream_prefix="synthetic").acknowledge(Delivery())
        self.assertEqual(len(log),1)
        self.assertNotIn("MEDUNO_ACK_NOT_PENDING",log[0][1])

    async def test_dead_letter_does_not_use_route_journal(self):
        log=[]
        transport=self.transport(log,redis_result=1)
        await transport.acknowledge(Delivery(stream=StreamName.DEAD_LETTER))
        self.assertEqual([r[0] for r in log],["redis_ack"])
