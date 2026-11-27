from __future__ import annotations

import unittest

from interpreter.events import (
    EventDelivery,
    EventTransport,
    EventType,
    InterpreterEvent,
    StreamName,
)


def event(**changes):
    values = {
        "event_id": "event-1",
        "event_type": EventType.VOICE_READY,
        "session_id": "session-1",
        "sender_id": "patient-1",
        "recipient_id": "doctor-1",
        "direction": "patient-to-doctor",
        "sequence": 4,
        "trace_id": "trace-1",
        "created_at": 1234.5,
        "attempt": 0,
        "payload": {
            "text": "Example test phrase",
            "audio_reference": "object://fixtures/event-1",
        },
    }
    values.update(changes)
    return InterpreterEvent(**values)


class EventContractTests(unittest.TestCase):
    def test_json_round_trip_preserves_routing(self):
        original = event()
        restored = InterpreterEvent.from_json(original.to_json())

        self.assertEqual(restored, original)
        self.assertEqual(restored.recipient_id, "doctor-1")
        self.assertEqual(
            restored.direction,
            "patient-to-doctor",
        )

    def test_retry_preserves_identity_and_increments_attempt(self):
        original = event()
        retried = original.retried()

        self.assertEqual(retried.event_id, original.event_id)
        self.assertEqual(retried.trace_id, original.trace_id)
        self.assertEqual(retried.attempt, 1)
        self.assertEqual(original.attempt, 0)

    def test_voice_chunk_event_type_is_available(self):
        self.assertEqual(
            EventType.VOICE_CHUNK.value,
            "voice.chunk",
        )

    def test_invalid_schema_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported event schema",
        ):
            event(schema_version=99)

    def test_negative_sequence_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Sequence cannot be negative",
        ):
            event(sequence=-1)

    def test_delivery_keeps_consumer_identity(self):
        delivery = EventDelivery(
            stream=StreamName.VOICE_OUTPUT,
            message_id="1000-1",
            event=event(),
            consumer_group="gateway-delivery",
            consumer_name="gateway-worker-1",
        )

        self.assertEqual(delivery.event.recipient_id, "doctor-1")
        self.assertEqual(
            delivery.consumer_group,
            "gateway-delivery",
        )
        self.assertTrue(
            isinstance(object(), EventTransport) is False
        )


if __name__ == "__main__":
    unittest.main()
