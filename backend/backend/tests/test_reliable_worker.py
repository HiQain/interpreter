from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch
from redis.exceptions import ConnectionError as RedisConnectionError

from interpreter.events import (
    EventDelivery,
    EventType,
    InterpreterEvent,
    StreamName,
)
from interpreter.worker import ReliableEventWorker


def event(event_id):
    return InterpreterEvent(
        event_id=event_id,
        event_type=EventType.AUDIO_RECEIVED,
        session_id="session-1",
        sender_id="patient-1",
        recipient_id="doctor-1",
        direction="patient-to-doctor",
        sequence=1,
        trace_id=f"trace-{event_id}",
        payload={"audio_reference": event_id},
    )


def delivery(event_id, message_id=None):
    return EventDelivery(
        stream=StreamName.AUDIO_INPUT,
        message_id=message_id or event_id,
        event=event(event_id),
        consumer_group="asr-workers",
        consumer_name="asr-1",
    )


class FakeTransport:
    def __init__(self, *, recovered=None, fresh=None):
        self.recovered = list(recovered or [])
        self.fresh = list(fresh or [])
        self.actions = []

    async def recover_stale(self, **kwargs):
        self.actions.append(("recover", kwargs["count"]))
        return self.recovered

    async def read(self, **kwargs):
        self.actions.append(("read", kwargs["count"]))
        return self.fresh[:kwargs["count"]]

    async def acknowledge(self, item):
        self.actions.append(("ack", item.message_id))

    async def fail(self, item, error):
        self.actions.append(
            ("fail", item.message_id, type(error).__name__)
        )

    async def publish(self, stream, item):
        self.actions.append(("publish", stream.value))
        return "1-0"


def worker(transport, handler, *, batch_size=10):
    return ReliableEventWorker(
        transport=transport,
        input_stream=StreamName.AUDIO_INPUT,
        consumer_group="asr-workers",
        consumer_name="asr-1",
        handler=handler,
        batch_size=batch_size,
        block_ms=0,
    )


class ReliableWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_redis_failure_recovers(self):
        stop = asyncio.Event()
        attempts = []
        class FlakyTransport(FakeTransport):
            async def recover_stale(self, **kwargs):
                attempts.append(1)
                if len(attempts) <= 2:
                    raise RedisConnectionError("sensitive-redis-message")
                stop.set()
                return []
        target = ReliableEventWorker(
            transport=FlakyTransport(), input_stream=StreamName.AUDIO_INPUT,
            consumer_group="asr-workers", consumer_name="asr-1",
            handler=lambda e: asyncio.sleep(0), block_ms=0,
            redis_retry_initial_seconds=0.001,
            redis_retry_max_seconds=0.002,
        )
        with patch("interpreter.worker.random.uniform", return_value=1.0):
            await asyncio.wait_for(target.run_forever(stop_event=stop), 2)
        self.assertEqual(len(attempts), 3)

    async def test_redis_backoff_interrupts_on_stop(self):
        stop = asyncio.Event()
        entered = asyncio.Event()
        class OutageTransport(FakeTransport):
            async def recover_stale(self, **kwargs):
                entered.set()
                raise RedisConnectionError("sensitive")
        target = ReliableEventWorker(
            transport=OutageTransport(), input_stream=StreamName.AUDIO_INPUT,
            consumer_group="asr-workers", consumer_name="asr-1",
            handler=lambda e: asyncio.sleep(0), block_ms=0,
            redis_retry_initial_seconds=1.0,
            redis_retry_max_seconds=2.0,
        )
        task = asyncio.create_task(target.run_forever(stop_event=stop))
        await asyncio.wait_for(entered.wait(), 2)
        stop.set()
        await asyncio.wait_for(task, 2)

    async def test_programming_error_propagates(self):
        class BadTransport(FakeTransport):
            async def recover_stale(self, **kwargs):
                raise ValueError("invalid stream format")
        target = worker(BadTransport(), lambda e: asyncio.sleep(0))
        with self.assertRaisesRegex(ValueError, "invalid stream format"):
            await target.run_forever(stop_event=asyncio.Event())

    async def test_success_is_acknowledged_after_handler(self):
        transport = FakeTransport(
            fresh=[delivery("event-1")]
        )

        async def handler(item):
            transport.actions.append(("handled", item.event_id))

        result = await worker(transport, handler).run_once()

        self.assertEqual(
            transport.actions[-2:],
            [("handled", "event-1"), ("ack", "event-1")],
        )
        self.assertEqual(result.succeeded, 1)
        self.assertEqual(result.failed, 0)

    async def test_failure_uses_retry_without_success_ack(self):
        transport = FakeTransport(
            fresh=[delivery("event-2")]
        )

        async def handler(item):
            raise RuntimeError("model failed")

        result = await worker(transport, handler).run_once()

        self.assertIn(
            ("fail", "event-2", "RuntimeError"),
            transport.actions,
        )
        self.assertNotIn(("ack", "event-2"), transport.actions)
        self.assertEqual(result.failed, 1)

    async def test_output_publish_completes_before_input_ack(self):
        transport = FakeTransport(
            fresh=[delivery("event-3")]
        )

        async def handler(item):
            await transport.publish(
                StreamName.SPEECH,
                event("speech-output"),
            )

        await worker(transport, handler).run_once()

        publish_index = transport.actions.index(
            ("publish", "interpreter.speech")
        )
        ack_index = transport.actions.index(("ack", "event-3"))
        self.assertLess(publish_index, ack_index)

    async def test_stale_messages_are_processed_before_fresh(self):
        transport = FakeTransport(
            recovered=[delivery("stale")],
            fresh=[delivery("fresh")],
        )
        handled = []

        async def handler(item):
            handled.append(item.event_id)

        result = await worker(
            transport,
            handler,
            batch_size=2,
        ).run_once()

        self.assertEqual(handled, ["stale", "fresh"])
        self.assertEqual(result.recovered, 1)
        self.assertEqual(result.received, 2)

    async def test_cancellation_leaves_delivery_pending(self):
        transport = FakeTransport(
            fresh=[delivery("event-4")]
        )

        async def handler(item):
            raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await worker(transport, handler).run_once()

        self.assertNotIn(("ack", "event-4"), transport.actions)
        self.assertFalse(
            any(action[0] == "fail" for action in transport.actions)
        )


if __name__ == "__main__":
    unittest.main()
