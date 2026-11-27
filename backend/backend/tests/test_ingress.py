from __future__ import annotations

import base64
import unittest

from interpreter.events import EventType, StreamName
from interpreter.ingress import AudioIngressController
from interpreter.segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationConfig,
)
from interpreter.session import (
    Participant,
    ParticipantRole,
    SessionRegistry,
)


SAMPLE_RATE = 1000
FRAME_MS = 100


def frame(amplitude):
    sample = int(amplitude).to_bytes(
        2,
        byteorder="little",
        signed=True,
    )
    return sample * FRAME_MS


class RecordingTransport:
    def __init__(self):
        self.published = []

    async def publish(self, stream, event):
        self.published.append((stream, event))
        return f"{len(self.published)}-0"


async def make_ingress():
    sessions = SessionRegistry()
    await sessions.create(
        session_id="consultation-1",
        patient=Participant(
            participant_id="patient-1",
            role=ParticipantRole.PATIENT,
            language="ur",
        ),
        doctor=Participant(
            participant_id="doctor-1",
            role=ParticipantRole.DOCTOR,
            language="en",
        ),
    )

    segmenter = AdaptiveEnergySegmenter(
        SegmentationConfig(
            absolute_start_rms=0.02,
            absolute_stop_rms=0.01,
            start_noise_multiplier=2.0,
            stop_noise_multiplier=1.2,
            initial_noise_floor=0.002,
            pre_roll_ms=100,
            hangover_ms=200,
            minimum_speech_ms=200,
            maximum_utterance_ms=1000,
        )
    )
    transport = RecordingTransport()

    return (
        AudioIngressController(
            sessions=sessions,
            segmenter=segmenter,
            transport=transport,
        ),
        transport,
    )


class IngressTests(unittest.IsolatedAsyncioTestCase):
    async def test_silence_does_not_publish(self):
        ingress, transport = await make_ingress()

        for _ in range(5):
            result = await ingress.push_frame(
                session_id="consultation-1",
                speaker_id="patient-1",
                pcm=frame(100),
                sample_rate=SAMPLE_RATE,
            )

        self.assertEqual(result.utterances_published, 0)
        self.assertEqual(transport.published, [])

    async def test_patient_utterance_routes_to_doctor(self):
        ingress, transport = await make_ingress()

        for amplitude in (100, 3000, 3000, 0, 0):
            result = await ingress.push_frame(
                session_id="consultation-1",
                speaker_id="patient-1",
                pcm=frame(amplitude),
                sample_rate=SAMPLE_RATE,
                metadata={"device": "patient-headset"},
            )

        self.assertEqual(result.utterances_published, 1)
        stream, event = transport.published[0]

        self.assertEqual(stream, StreamName.AUDIO_INPUT)
        self.assertEqual(
            event.event_type,
            EventType.AUDIO_RECEIVED,
        )
        self.assertEqual(event.sender_id, "patient-1")
        self.assertEqual(event.recipient_id, "doctor-1")
        self.assertEqual(
            event.direction,
            "patient-to-doctor",
        )
        self.assertEqual(event.sequence, 1)
        self.assertTrue(
            base64.b64decode(event.payload["audio_b64"])
        )
        self.assertEqual(
            event.payload["ingress_metadata"]["device"],
            "patient-headset",
        )

    async def test_doctor_utterance_routes_to_patient(self):
        ingress, transport = await make_ingress()

        for amplitude in (3000, 3000, 0, 0):
            await ingress.push_frame(
                session_id="consultation-1",
                speaker_id="doctor-1",
                pcm=frame(amplitude),
                sample_rate=SAMPLE_RATE,
            )

        _stream, event = transport.published[0]
        self.assertEqual(event.sender_id, "doctor-1")
        self.assertEqual(event.recipient_id, "patient-1")
        self.assertEqual(
            event.direction,
            "doctor-to-patient",
        )

    async def test_sequence_increments_per_completed_utterance(self):
        ingress, transport = await make_ingress()

        for _ in range(2):
            for amplitude in (3000, 3000, 0, 0):
                await ingress.push_frame(
                    session_id="consultation-1",
                    speaker_id="patient-1",
                    pcm=frame(amplitude),
                    sample_rate=SAMPLE_RATE,
                )

        sequences = [
            event.sequence
            for _stream, event in transport.published
        ]
        self.assertEqual(sequences, [1, 2])

    async def test_manual_flush_publishes_valid_speech(self):
        ingress, transport = await make_ingress()

        for _ in range(2):
            await ingress.push_frame(
                session_id="consultation-1",
                speaker_id="patient-1",
                pcm=frame(3000),
                sample_rate=SAMPLE_RATE,
            )

        event_id = await ingress.flush_participant(
            session_id="consultation-1",
            speaker_id="patient-1",
            metadata={"reason": "client-stop"},
        )

        self.assertIsNotNone(event_id)
        self.assertEqual(len(transport.published), 1)
        self.assertEqual(
            transport.published[0][1].payload[
                "segment_end_reason"
            ],
            "manual_flush",
        )

    async def test_reset_discards_buffered_audio(self):
        ingress, transport = await make_ingress()

        for _ in range(2):
            await ingress.push_frame(
                session_id="consultation-1",
                speaker_id="patient-1",
                pcm=frame(3000),
                sample_rate=SAMPLE_RATE,
            )

        await ingress.reset_participant(
            session_id="consultation-1",
            speaker_id="patient-1",
        )
        event_id = await ingress.flush_participant(
            session_id="consultation-1",
            speaker_id="patient-1",
        )

        self.assertIsNone(event_id)
        self.assertEqual(transport.published, [])


if __name__ == "__main__":
    unittest.main()
