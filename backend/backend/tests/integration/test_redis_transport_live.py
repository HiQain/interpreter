from __future__ import annotations

import asyncio
import os
import unittest

from interpreter.events import (
    EventType,
    InterpreterEvent,
    StreamName,
)
from interpreter.transports import RedisStreamTransport


REDIS_URL = os.getenv("MEDUNO_REDIS_TEST_URL")


def event(*, event_id="live-event", attempt=0):
    return InterpreterEvent(
        event_id=event_id,
        event_type=EventType.VOICE_READY,
        session_id="live-session",
        sender_id="patient-live",
        recipient_id="doctor-live",
        direction="patient-to-doctor",
        sequence=1,
        trace_id=f"trace-{event_id}",
        attempt=attempt,
        payload={"text": "Live Redis test"},
    )


@unittest.skipUnless(
    REDIS_URL,
    "MEDUNO_REDIS_TEST_URL is not configured",
)
class LiveRedisTransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import redis

        self.client = redis.Redis.from_url(
            REDIS_URL,
            decode_responses=True,
        )
        await asyncio.to_thread(self.client.flushdb)
        self.transport = RedisStreamTransport(
            self.client,
            stream_prefix="meduno-live-test",
            max_attempts=3,
        )

    async def asyncTearDown(self):
        await asyncio.to_thread(self.client.flushdb)
        await asyncio.to_thread(self.client.close)

    async def test_publish_read_and_ack(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            event(),
        )

        delivery = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
                block_ms=50,
            )
        )[0]

        self.assertEqual(
            delivery.event.recipient_id,
            "doctor-live",
        )

        await self.transport.acknowledge(delivery)

        pending = await asyncio.to_thread(
            self.client.xpending,
            "meduno-live-test:interpreter.voice.output",
            "gateway",
        )
        self.assertEqual(pending["pending"], 0)

    async def test_failure_retries_then_acknowledges_original(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            event(event_id="retry-event"),
        )

        original = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
                block_ms=50,
            )
        )[0]

        await self.transport.fail(
            original,
            RuntimeError("temporary"),
        )

        retried = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
                block_ms=50,
            )
        )[0]

        self.assertEqual(retried.event.event_id, "retry-event")
        self.assertEqual(retried.event.attempt, 1)

    async def test_max_attempts_uses_dead_letter_stream(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            event(event_id="dead-event", attempt=2),
        )

        delivery = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="gateway-1",
                block_ms=50,
            )
        )[0]

        await self.transport.fail(
            delivery,
            RuntimeError("permanent"),
        )

        length = await asyncio.to_thread(
            self.client.xlen,
            "meduno-live-test:interpreter.dead-letter",
        )
        self.assertEqual(length, 1)

    async def test_stale_pending_delivery_is_recovered(self):
        await self.transport.publish(
            StreamName.VOICE_OUTPUT,
            event(event_id="stale-event"),
        )

        first_delivery = (
            await self.transport.read(
                stream=StreamName.VOICE_OUTPUT,
                group="gateway",
                consumer="dead-consumer",
                block_ms=50,
            )
        )[0]
        self.assertEqual(
            first_delivery.event.event_id,
            "stale-event",
        )

        await asyncio.sleep(0.05)

        recovered = await self.transport.recover_stale(
            stream=StreamName.VOICE_OUTPUT,
            group="gateway",
            consumer="recovery-consumer",
            minimum_idle_ms=10,
        )

        self.assertEqual(len(recovered), 1)
        self.assertEqual(
            recovered[0].event.event_id,
            "stale-event",
        )


if __name__ == "__main__":
    unittest.main()
