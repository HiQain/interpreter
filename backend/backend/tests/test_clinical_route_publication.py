"""C1BT-B: publication must be preceded by durable route registration."""
from __future__ import annotations
import time
import unittest
from interpreter.events import EventType, InterpreterEvent, StreamName
from interpreter.transports.redis_stream import RedisStreamTransport


class RecordingRedis:
    def __init__(self, actions):
        self.actions = actions
    def eval(self, script, numkeys, *args):
        self.actions.append(("redis_publish", args))
        return "1-0"


class RecordingJournal:
    def __init__(self, actions, fail=False):
        self.actions = actions
        self.fail = fail
    async def register(self, **route):
        self.actions.append(("journal_register", route))
        if self.fail:
            raise RuntimeError("synthetic database unavailable")
        return True


def sample(*, recipient="doctor-synthetic"):
    return InterpreterEvent(
        event_type=EventType.AUDIO_RECEIVED,
        session_id="consultation-synthetic",
        sender_id="patient-synthetic", recipient_id=recipient,
        direction="patient-to-doctor", sequence=1,
        trace_id="trace-synthetic", payload={"audio_b64":"SYNTHETIC_ONLY"},
        created_at=time.time(),
    )


class RoutePublicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_journal_commits_before_redis_publish(self):
        actions=[]
        transport=RedisStreamTransport(
            RecordingRedis(actions), stream_prefix="c1bt-synthetic",
            clinical_reference_mode=True, clinical_route_store=RecordingJournal(actions))
        await transport.publish(StreamName.AUDIO_INPUT, sample())
        self.assertEqual([name for name,_ in actions], ["journal_register", "redis_publish"])
        route=actions[0][1]
        self.assertEqual(route["recipient_id"], "doctor-synthetic")
        self.assertEqual(route["event_id"].__class__, str)
        self.assertTrue(route["payload_ref"].startswith(route["stream_key"]+":payload:"))
        self.assertGreater(route["route_expires_at_ms"], route["payload_deadline_ms"])

    async def test_database_failure_prevents_redis_publication(self):
        actions=[]
        transport=RedisStreamTransport(
            RecordingRedis(actions), clinical_reference_mode=True,
            clinical_route_store=RecordingJournal(actions, fail=True))
        with self.assertRaisesRegex(RuntimeError, "database unavailable"):
            await transport.publish(StreamName.AUDIO_INPUT, sample())
        self.assertEqual([name for name,_ in actions], ["journal_register"])

    async def test_missing_recipient_fails_before_any_write(self):
        actions=[]
        transport=RedisStreamTransport(
            RecordingRedis(actions), clinical_reference_mode=True,
            clinical_route_store=RecordingJournal(actions))
        with self.assertRaisesRegex(ValueError, "notification recipient"):
            await transport.publish(StreamName.AUDIO_INPUT, sample(recipient=None))
        self.assertEqual(actions, [])

    async def test_legacy_mode_remains_unmodified(self):
        transport=RedisStreamTransport(RecordingRedis([]))
        self.assertFalse(transport.clinical_reference_mode)
        self.assertIsNone(transport.clinical_route_store)

    async def test_route_store_without_reference_mode_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires reference mode"):
            RedisStreamTransport(RecordingRedis([]),clinical_route_store=RecordingJournal([]))

    async def test_ambiguous_redis_failure_preserves_journal_for_reconciliation(self):
        actions=[]
        class FailingRedis(RecordingRedis):
            def eval(self, script, numkeys, *args):
                self.actions.append(("redis_publish", args))
                raise ConnectionError("synthetic Redis outage")
        transport=RedisStreamTransport(
            FailingRedis(actions), clinical_reference_mode=True,
            clinical_route_store=RecordingJournal(actions))
        with self.assertRaises(ConnectionError):
            await transport.publish(StreamName.AUDIO_INPUT, sample())
        self.assertEqual([name for name,_ in actions], ["journal_register", "redis_publish"])
