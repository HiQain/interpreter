from __future__ import annotations

import unittest

from interpreter.events import EventType, InterpreterEvent, StreamName
from interpreter.transports import RedisStreamTransport


def make_event(*, attempt=0):
    return InterpreterEvent(
        event_id="event-1",
        event_type=EventType.VOICE_READY,
        session_id="session-1",
        sender_id="patient-1",
        recipient_id="doctor-1",
        direction="patient-to-doctor",
        sequence=1,
        trace_id="trace-1",
        created_at=1000.0,
        attempt=attempt,
        payload={"text": "Hello"},
    )


class FakeRedis:
    def __init__(self):
        self.groups = set()
        self.messages = {}
        self.pending_for_claim = []
        self.acknowledged = []
        self.deleted = []
        self.expiry = {}
        self.counter = 0

    def xgroup_create(self, stream, group, id, mkstream):
        key = (stream, group)
        if key in self.groups:
            raise RuntimeError("BUSYGROUP Consumer Group exists")
        self.groups.add(key)
        self.messages.setdefault(stream, [])

    def xadd(self, stream, fields, *, maxlen=None, approximate=True):
        self.counter += 1
        message_id = f"{self.counter}-0"
        self.messages.setdefault(stream, []).append((message_id, fields))
        if maxlen is not None:
            self.messages[stream] = self.messages[stream][-maxlen:]
        return message_id

    def expire(self, stream, seconds):
        self.expiry[stream] = seconds
        return True

    def pipeline(self, transaction=True):
        return FakePipeline(self)

    def xdel(self, stream, message_id):
        previous = len(self.messages.get(stream, []))
        self.messages[stream] = [
            msg for msg in self.messages.get(stream, [])
            if msg[0] != message_id
        ]
        self.deleted.append((stream, message_id))
        return previous - len(self.messages[stream])

    def eval(self, script, numkeys, stream, *args):
        assert numkeys == 1
        if "MEDUNO_STREAM_BACKLOG_FULL" in script:
            limit, payload = args
            if len(self.messages.get(stream, [])) >= int(limit):
                raise RuntimeError("MEDUNO_STREAM_BACKLOG_FULL")
            return self.xadd(stream, {"data": payload})
        group, message_id = args
        acked = self.xack(stream, group, message_id)
        if acked == 1:
            self.xdel(stream, message_id)
        return acked

    def xreadgroup(
        self,
        group,
        consumer,
        streams,
        *,
        count,
        block,
    ):
        stream = next(iter(streams))
        messages = self.messages.get(stream, [])[:count]
        self.messages[stream] = self.messages.get(stream, [])[count:]
        return [(stream, messages)] if messages else []

    def xack(self, stream, group, message_id):
        self.acknowledged.append((stream, group, message_id))
        return 1

    def xautoclaim(
        self,
        stream,
        group,
        consumer,
        minimum_idle_ms,
        start_id,
        *,
        count,
    ):
        claimed = self.pending_for_claim[:count]
        self.pending_for_claim = self.pending_for_claim[count:]
        return ("0-0", claimed, [])


class FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.operations = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def xadd(self, *args, **kwargs):
        self.operations.append(("xadd", args, kwargs))
        return self

    def expire(self, *args, **kwargs):
        self.operations.append(("expire", args, kwargs))
        return self

    def execute(self):
        return [
            getattr(self.redis, method)(*args, **kwargs)
            for method, args, kwargs in self.operations
        ]


class RedisTransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.redis = FakeRedis()
        self.transport = RedisStreamTransport(
            self.redis,
            stream_prefix="test-meduno",
            max_attempts=3,
        )

    async def test_non_retryable_failure_goes_to_dead_letter_before_ack(self):
        from dataclasses import replace
        from unittest.mock import patch
        from interpreter.handlers import PartialStreamFailure

        event = replace(
            make_event(),
            event_type=EventType.AUDIO_RECEIVED,
        )
        await self.transport.publish(StreamName.AUDIO_INPUT, event)
        delivery = (await self.transport.read(
            stream=StreamName.AUDIO_INPUT,
            group="pipeline",
            consumer="pipeline-1",
        ))[0]

        actions = []
        original_xadd = self.redis.xadd
        original_xack = self.redis.xack

        def record_xadd(stream, fields, **kwargs):
            result = original_xadd(stream, fields, **kwargs)
            actions.append(("publish", stream))
            return result

        def record_xack(stream, group, message_id):
            actions.append(("ack", stream))
            return original_xack(stream, group, message_id)

        with patch.object(self.redis, "xadd", side_effect=record_xadd), patch.object(
            self.redis, "xack", side_effect=record_xack
        ):
            await self.transport.fail(
                delivery,
                PartialStreamFailure("stream failed after publication"),
            )

        input_key = "test-meduno:interpreter.audio.input"
        dead_key = "test-meduno:interpreter.dead-letter"
        self.assertEqual(
            actions,
            [("publish", dead_key), ("ack", input_key)],
        )
        self.assertEqual(self.redis.messages.get(input_key, []), [])
        dead_messages = self.redis.messages.get(dead_key, [])
        self.assertEqual(len(dead_messages), 1)
        recorded = InterpreterEvent.from_json(dead_messages[0][1]["data"])
        self.assertEqual(recorded.event_id, "redacted")
        self.assertEqual(recorded.session_id, "redacted")
        self.assertEqual(recorded.sender_id, "redacted")
        self.assertIsNone(recorded.recipient_id)
        self.assertEqual(recorded.sequence, 0)
        self.assertEqual(recorded.attempt, 1)
        self.assertEqual(
            recorded.payload,
            {"error_type": "PartialStreamFailure"},
        )

    async def test_publish_uses_versioned_stream_name(self):
        message_id = await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            make_event(),
        )

        self.assertEqual(message_id, "1-0")
        self.assertIn(
            "test-meduno:interpreter.voice.output",
            self.redis.messages,
        )

    async def test_read_creates_group_and_decodes_event(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            make_event(),
        )

        deliveries = await self.transport.read(
            stream=StreamName.VOICE_OUTPUT,
            group="gateway",
            consumer="gateway-1",
        )

        self.assertEqual(len(deliveries), 1)
        self.assertEqual(
            deliveries[0].event.recipient_id,
            "doctor-1",
        )
        self.assertEqual(deliveries[0].message_id, "1-0")

    async def test_acknowledge_uses_delivery_identity(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            make_event(),
        )
        delivery = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
            )
        )[0]

        await self.transport.acknowledge(delivery)

        self.assertEqual(
            self.redis.acknowledged,
            [
                (
                    "test-meduno:interpreter.voice.output",
                    "gateway",
                    "1-0",
                )
            ],
        )
        self.assertEqual(
            self.redis.deleted,
            [("test-meduno:interpreter.voice.output", "1-0")],
        )

    async def test_failure_republishes_before_ack(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            make_event(),
        )
        delivery = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
            )
        )[0]

        await self.transport.fail(
            delivery,
            RuntimeError("temporary playback failure"),
        )

        retried = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
            )
        )[0]

        self.assertEqual(retried.event.event_id, "event-1")
        self.assertEqual(retried.event.attempt, 1)
        self.assertEqual(
            retried.event.payload["_delivery_error"]["type"],
            "RuntimeError",
        )
        self.assertEqual(len(self.redis.acknowledged), 1)

    async def test_max_attempts_moves_event_to_dead_letter(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            make_event(attempt=2),
        )
        delivery = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
            )
        )[0]

        await self.transport.fail(
            delivery,
            RuntimeError("permanent failure"),
        )

        dead_letter_key = (
            "test-meduno:interpreter.dead-letter"
        )
        self.assertEqual(
            len(self.redis.messages[dead_letter_key]),
            1,
        )

    async def test_ack_failure_preserves_data(self):
        from unittest.mock import patch
        await self.transport.publish(StreamName.VOICE_OUTPUT, make_event())
        delivery = (await self.transport.read(
            stream=StreamName.VOICE_OUTPUT,
            group="gateway",
            consumer="gateway-1",
        ))[0]
        with patch.object(self.redis, "xack", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "not pending"):
                await self.transport.acknowledge(delivery)
        self.assertEqual(self.redis.deleted, [])

    async def test_dead_letter_is_bounded_and_expiring(self):
        for _ in range(105):
            await self.transport.publish(StreamName.DEAD_LETTER, make_event())
        key = "test-meduno:interpreter.dead-letter"
        self.assertEqual(len(self.redis.messages[key]), 100)
        self.assertEqual(self.redis.expiry[key], 3600)

    async def test_dead_letter_redacts_clinical_content_and_identity(self):
        from dataclasses import replace
        from interpreter.events import InterpreterEvent

        original = replace(
            make_event(),
            session_id="private-consultation-123",
            sender_id="patient@example.invalid",
            recipient_id="doctor@example.invalid",
            trace_id="sensitive-trace-789",
            payload={
                "audio_b64": "sensitive-audio-123",
                "transcript": "sensitive-medical-text-456",
                "_delivery_error": {
                    "type": "RuntimeError",
                    "detail": "sensitive-error-description-789",
                },
            },
        )
        await self.transport.publish(StreamName.DEAD_LETTER, original)
        key = "test-meduno:interpreter.dead-letter"
        raw = self.redis.messages[key][-1][1]["data"]
        for private_value in (
            "private-consultation-123",
            "patient@example.invalid",
            "doctor@example.invalid",
            "sensitive-trace-789",
            "sensitive-audio-123",
            "sensitive-medical-text-456",
            "sensitive-error-description-789",
        ):
            self.assertNotIn(private_value, raw)
        stored = InterpreterEvent.from_json(raw)
        self.assertEqual(stored.payload, {"error_type": "RuntimeError"})

    async def test_atomic_backlog_limit_rejects_without_trimming(self):
        from interpreter.transports.redis_stream import StreamBackpressureError

        bounded = RedisStreamTransport(
            self.redis, stream_prefix="bounded", max_stream_messages=2
        )
        await bounded.publish(StreamName.AUDIO_INPUT, make_event())
        await bounded.publish(StreamName.AUDIO_INPUT, make_event())
        stream = "bounded:interpreter.audio.input"
        original = list(self.redis.messages[stream])
        with self.assertRaises(StreamBackpressureError):
            await bounded.publish(StreamName.AUDIO_INPUT, make_event())
        self.assertEqual(self.redis.messages[stream], original)

        # After an ACK+XDEL frees room, publication resumes.
        delivered = (await bounded.read(
            stream=StreamName.AUDIO_INPUT,
            group="pipeline", consumer="worker", block_ms=1, count=1,
        ))[0]
        await bounded.acknowledge(delivered)
        await bounded.publish(StreamName.AUDIO_INPUT, make_event())
        self.assertEqual(len(self.redis.messages[stream]), 2)

    async def test_backlog_limit_applies_to_output_stream(self):
        from interpreter.transports.redis_stream import StreamBackpressureError

        bounded = RedisStreamTransport(
            self.redis, stream_prefix="bounded-output", max_stream_messages=1
        )
        await bounded.publish(StreamName.VOICE_OUTPUT, make_event())
        with self.assertRaises(StreamBackpressureError):
            await bounded.publish(StreamName.VOICE_OUTPUT, make_event())
        self.assertEqual(
            len(self.redis.messages["bounded-output:interpreter.voice.output"]), 1
        )

    async def test_backlog_limit_config_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "max_stream_messages"):
            RedisStreamTransport(self.redis, max_stream_messages=0)

    async def test_stale_pending_messages_are_recovered(self):
        event = make_event()
        self.redis.pending_for_claim = [
            (
                b"99-0",
                {b"data": event.to_json().encode("utf-8")},
            )
        ]

        recovered = await self.transport.recover_stale(
            stream=StreamName.VOICE_OUTPUT,
            group="gateway",
            consumer="gateway-recovery-1",
            minimum_idle_ms=30000,
        )

        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].message_id, "99-0")
        self.assertEqual(recovered[0].event.event_id, "event-1")


if __name__ == "__main__":
    unittest.main()
