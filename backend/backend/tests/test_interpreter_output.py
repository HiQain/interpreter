from __future__ import annotations

import unittest
import time
from dataclasses import replace

from gateway.interpreter_output import (
    GatewayVoiceWorker,
)
from interpreter.events import (
    EventDelivery,
    EventType,
    InterpreterEvent,
    StreamName,
)


def event(event_type=EventType.VOICE_READY):
    return InterpreterEvent(
        event_type=event_type,
        session_id="consultation-1",
        sender_id="patient-1",
        recipient_id="doctor-1",
        direction="patient-to-doctor",
        sequence=1,
        trace_id="trace-1",
        payload={"audio_b64": "d2F2"},
    )


class FakeTransport:
    def __init__(self, events=None):
        self.events = list(events or [])
        self.acked = []
        self.failed = []
        self.recovered = []

    async def publish(self, stream, event):
        raise AssertionError("Output worker must not publish")

    async def read(
        self,
        *,
        stream,
        group,
        consumer,
        count=10,
        block_ms=1000,
    ):
        selected = self.events[:count]
        del self.events[:count]

        return [
            EventDelivery(
                stream=stream,
                message_id=f"{index}-0",
                event=item,
                consumer_group=group,
                consumer_name=consumer,
            )
            for index, item in enumerate(selected, 1)
        ]

    async def recover_stale(self, **kwargs):
        recovered = list(self.recovered)
        self.recovered.clear()
        return recovered

    async def acknowledge(self, delivery):
        self.acked.append(delivery)

    async def fail(self, delivery, error):
        self.failed.append((delivery, error))


class FakeAdapter:
    def __init__(
        self,
        *,
        delivered=True,
        error=None,
    ):
        self.delivered = delivered
        self.error = error
        self.events = []

    async def deliver_voice(self, item):
        self.events.append(item)
        if self.error is not None:
            raise self.error
        return self.delivered


class VoiceOutputWorkerTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_expired_audio_sends_only_failure_notification(self):
        old = replace(event(), created_at=time.time() - 600)
        transport = FakeTransport([old])
        adapter = FakeAdapter()
        worker = GatewayVoiceWorker(
            transport=transport, adapter=adapter, block_ms=0
        )
        result = await worker.run_once()
        self.assertEqual(result.succeeded, 1)
        self.assertEqual(len(transport.acked), 1)
        self.assertEqual(len(adapter.events), 1)
        failure = adapter.events[0]
        self.assertEqual(failure.event_type, EventType.PIPELINE_FAILED)
        self.assertEqual(failure.payload["code"], "clinical_output_expired")
        self.assertNotIn("audio_b64", failure.payload)

    async def test_expired_transcript_not_archived(self):
        old = replace(
            event(EventType.TRANSCRIPT),
            created_at=time.time() - 600,
            payload={"source_text": "synthetic test text"},
        )
        class Archive:
            def __init__(self):
                self.calls = 0
            async def record(self, **kwargs):
                self.calls += 1
        archive = Archive()
        adapter = FakeAdapter()
        worker = GatewayVoiceWorker(
            transport=FakeTransport([old]), adapter=adapter,
            archive=archive, block_ms=0
        )
        await worker.run_once()
        self.assertEqual(archive.calls, 0)
        self.assertEqual(adapter.events[0].event_type, EventType.PIPELINE_FAILED)

    async def test_expired_delivery_failure_is_not_acknowledged(self):
        old = replace(event(), created_at=time.time() - 600)
        transport = FakeTransport([old])
        adapter = FakeAdapter(delivered=False)
        worker = GatewayVoiceWorker(
            transport=transport, adapter=adapter, block_ms=0
        )
        result = await worker.run_once()
        self.assertEqual(result.failed, 1)
        self.assertEqual(transport.acked, [])
        self.assertEqual(len(transport.failed), 1)
        self.assertEqual(adapter.events[0].event_type, EventType.PIPELINE_FAILED)

    async def test_old_failure_notification_is_still_forwarded(self):
        old = replace(
            event(EventType.PIPELINE_FAILED),
            created_at=time.time() - 600,
            payload={"code": "clinical_input_expired"},
        )
        adapter = FakeAdapter()
        worker = GatewayVoiceWorker(
            transport=FakeTransport([old]), adapter=adapter, block_ms=0
        )
        await worker.run_once()
        self.assertEqual(adapter.events[0], old)

    async def test_pipeline_failure_notification_is_forwarded_and_acknowledged(self):
        from dataclasses import replace

        failure = replace(
            event(EventType.PIPELINE_FAILED),
            payload={
                "code": "voice_stream_incomplete",
                "detail": "Translated speech was interrupted.",
                "input_event_id": "input-1",
                "retryable": False,
            },
        )
        transport = FakeTransport([failure])
        adapter = FakeAdapter(delivered=True)
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.succeeded, 1)
        self.assertEqual(result.failed, 0)
        self.assertEqual(transport.failed, [])
        self.assertEqual(adapter.events, [failure])
        self.assertEqual(len(transport.acked), 1)
        self.assertEqual(transport.acked[0].event.event_id, failure.event_id)
        self.assertTrue(worker.handler.last_result.delivered)

    async def test_undelivered_pipeline_failure_is_not_successfully_acked(self):
        from dataclasses import replace

        failure = replace(
            event(EventType.PIPELINE_FAILED),
            payload={
                "code": "clinical_input_expired",
                "retryable": False,
            },
        )
        transport = FakeTransport([failure])
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=FakeAdapter(delivered=False),
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.succeeded, 0)
        self.assertEqual(result.failed, 1)
        self.assertEqual(transport.acked, [])
        self.assertEqual(len(transport.failed), 1)
        self.assertIsInstance(
            transport.failed[0][1],
            ConnectionError,
        )

    async def test_failure_notification_is_persisted_before_socket_delivery(self):
        from dataclasses import replace
        from gateway.interpreter_output import VoiceOutputHandler

        calls = []

        class Outbox:
            async def record(self, **kwargs):
                calls.append(("persist", kwargs))
                return True

        class Adapter:
            async def deliver_voice(self, item):
                calls.append(("deliver", item))
                return True

        failure = replace(
            event(EventType.PIPELINE_FAILED),
            payload={"code": "clinical_input_expired", "retryable": False},
        )
        handler = VoiceOutputHandler(adapter=Adapter(), failure_outbox=Outbox())
        await handler(failure)
        self.assertEqual([entry[0] for entry in calls], ["persist", "deliver"])
        self.assertEqual(calls[0][1]["event_id"], failure.event_id)
        self.assertEqual(calls[0][1]["reason_code"], "clinical_input_expired")
        self.assertEqual(calls[0][1]["recipient_id"], failure.recipient_id)

    async def test_outbox_database_failure_prevents_successful_ack(self):
        from dataclasses import replace

        class FailingOutbox:
            async def record(self, **kwargs):
                raise ConnectionError("database unavailable")

        failure = replace(
            event(EventType.PIPELINE_FAILED),
            payload={"code": "clinical_input_expired", "retryable": False},
        )
        adapter = FakeAdapter(delivered=True)
        transport = FakeTransport([failure])
        worker = GatewayVoiceWorker(
            transport=transport, adapter=adapter,
            failure_outbox=FailingOutbox(), block_ms=0,
        )
        result = await worker.run_once()
        self.assertEqual(result.succeeded, 0)
        self.assertEqual(result.failed, 1)
        self.assertEqual(transport.acked, [])
        self.assertEqual(adapter.events, [])

    async def test_outbox_does_not_record_ordinary_voice(self):
        class FailingOutbox:
            async def record(self, **kwargs):
                raise AssertionError("voice must not enter failure outbox")

        transport = FakeTransport([event(EventType.VOICE_READY)])
        worker = GatewayVoiceWorker(
            transport=transport, adapter=FakeAdapter(),
            failure_outbox=FailingOutbox(), block_ms=0,
        )
        result = await worker.run_once()
        self.assertEqual(result.succeeded, 1)
        self.assertEqual(len(transport.acked), 1)

    async def test_successful_remote_delivery_is_acknowledged(self):
        transport = FakeTransport([event()])
        adapter = FakeAdapter(delivered=True)
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.succeeded, 1)
        self.assertEqual(result.failed, 0)
        self.assertEqual(len(transport.acked), 1)
        self.assertEqual(transport.failed, [])
        self.assertEqual(len(adapter.events), 1)
        self.assertTrue(worker.handler.last_result.delivered)

    async def test_voice_chunk_is_delivered_and_acknowledged(self):
        transport = FakeTransport([
            event(EventType.VOICE_CHUNK)
        ])
        adapter = FakeAdapter(delivered=True)
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.succeeded, 1)
        self.assertEqual(result.failed, 0)
        self.assertEqual(len(transport.acked), 1)
        self.assertEqual(transport.failed, [])
        self.assertEqual(len(adapter.events), 1)
        self.assertEqual(
            adapter.events[0].event_type,
            EventType.VOICE_CHUNK,
        )

    async def test_disconnected_recipient_is_safely_dropped(self):
        transport = FakeTransport([event()])
        adapter = FakeAdapter(delivered=False)
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.succeeded, 1)
        self.assertEqual(len(transport.acked), 1)
        self.assertFalse(worker.handler.last_result.delivered)

    async def test_socket_failure_uses_transport_retry(self):
        transport = FakeTransport([event()])
        adapter = FakeAdapter(
            error=ConnectionError("socket closed")
        )
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.failed, 1)
        self.assertEqual(transport.acked, [])
        self.assertEqual(len(transport.failed), 1)
        self.assertIsInstance(
            transport.failed[0][1],
            ConnectionError,
        )

    async def test_invalid_event_is_failed_not_acknowledged(self):
        transport = FakeTransport([
            event(EventType.AUDIO_RECEIVED)
        ])
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=FakeAdapter(),
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.failed, 1)
        self.assertEqual(transport.acked, [])
        self.assertEqual(len(transport.failed), 1)

    async def test_stale_output_is_recovered_before_fresh(self):
        transport = FakeTransport([event()])
        stale_event = event()
        transport.recovered = [
            EventDelivery(
                stream=StreamName.VOICE_OUTPUT,
                message_id="stale-1",
                event=stale_event,
                consumer_group="gateway-voice-delivery",
                consumer_name="old-worker",
            )
        ]
        adapter = FakeAdapter()
        worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            batch_size=1,
            block_ms=0,
        )

        result = await worker.run_once()

        self.assertEqual(result.recovered, 1)
        self.assertEqual(result.received, 1)
        self.assertEqual(
            transport.acked[0].message_id,
            "stale-1",
        )
        self.assertEqual(len(transport.events), 1)


if __name__ == "__main__":
    unittest.main()
