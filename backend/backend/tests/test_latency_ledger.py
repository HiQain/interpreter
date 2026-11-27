from __future__ import annotations

import json
import struct
import unittest

from interpreter.segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationConfig,
    SegmentationKey,
)

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000


def frame(amplitude: float) -> bytes:
    value = int(amplitude * 32767)
    return struct.pack("<h", value) * FRAME_SAMPLES


LOUD = frame(0.3)
QUIET = frame(0.0005)


def config(**overrides) -> SegmentationConfig:
    defaults = dict(
        pre_roll_ms=0,
        hangover_ms=200,
        minimum_speech_ms=40,
        maximum_utterance_ms=8000,
    )
    defaults.update(overrides)
    return SegmentationConfig(**defaults)


def key() -> SegmentationKey:
    return SegmentationKey(
        session_id="consultation-1",
        participant_id="doctor@example.com",
        direction="doctor_to_patient",
    )


class TrailingSilenceTests(unittest.TestCase):
    def push(self, segmenter, pcm):
        return segmenter.push(
            key=key(),
            pcm=pcm,
            sample_rate=SAMPLE_RATE,
            channels=1,
        )

    def test_segment_reports_the_endpointing_wait(self):
        """The hangover is dead time the listener waits through."""
        segmenter = AdaptiveEnergySegmenter(config(hangover_ms=200))

        for _ in range(10):
            self.assertEqual(self.push(segmenter, LOUD), [])

        segments = []
        for _ in range(20):
            segments = self.push(segmenter, QUIET)
            if segments:
                break

        self.assertEqual(len(segments), 1)
        segment = segments[0]

        # Speech ended, then we waited the full hangover before cutting.
        self.assertGreaterEqual(segment.trailing_silence_ms, 200)
        self.assertLess(segment.trailing_silence_ms, 260)

    def test_longer_hangover_costs_proportionally_more(self):
        short = AdaptiveEnergySegmenter(config(hangover_ms=200))
        long = AdaptiveEnergySegmenter(config(hangover_ms=600))

        results = []
        for segmenter in (short, long):
            for _ in range(10):
                segmenter.push(
                    key=key(),
                    pcm=LOUD,
                    sample_rate=SAMPLE_RATE,
                    channels=1,
                )

            segment = None
            for _ in range(60):
                produced = segmenter.push(
                    key=key(),
                    pcm=QUIET,
                    sample_rate=SAMPLE_RATE,
                    channels=1,
                )
                if produced:
                    segment = produced[0]
                    break
            results.append(segment)

        self.assertIsNotNone(results[0])
        self.assertIsNotNone(results[1])
        self.assertGreater(
            results[1].trailing_silence_ms,
            results[0].trailing_silence_ms + 300,
        )

    def test_max_duration_cut_has_no_endpointing_wait(self):
        segmenter = AdaptiveEnergySegmenter(
            config(maximum_utterance_ms=100, hangover_ms=200)
        )

        segments = []
        for _ in range(10):
            segments = self.push(segmenter, LOUD)
            if segments:
                break

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].trailing_silence_ms, 0)

    def test_segment_records_when_it_was_cut(self):
        import time

        segmenter = AdaptiveEnergySegmenter(config(hangover_ms=200))
        before = time.time() * 1000

        for _ in range(10):
            self.push(segmenter, LOUD)

        segment = None
        for _ in range(20):
            produced = self.push(segmenter, QUIET)
            if produced:
                segment = produced[0]
                break

        after = time.time() * 1000

        self.assertIsNotNone(segment)
        self.assertGreaterEqual(segment.cut_at_ms, before)
        self.assertLessEqual(segment.cut_at_ms, after)


if __name__ == "__main__":
    unittest.main()


class IngressLatencyMarksTests(unittest.IsolatedAsyncioTestCase):
    async def build(self):
        from interpreter.ingress import AudioIngressController
        from interpreter.session import (
            Participant,
            ParticipantRole,
            SessionRegistry,
        )
        from tests.test_ingress import RecordingTransport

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

        transport = RecordingTransport()
        ingress = AudioIngressController(
            sessions=sessions,
            segmenter=AdaptiveEnergySegmenter(
                config(hangover_ms=200, minimum_speech_ms=40)
            ),
            transport=transport,
        )
        return ingress, transport

    async def test_published_audio_carries_the_latency_marks(self):
        ingress, transport = await self.build()

        async def push(pcm):
            return await ingress.push_frame(
                session_id="consultation-1",
                speaker_id="doctor-1",
                pcm=pcm,
                sample_rate=SAMPLE_RATE,
                channels=1,
            )

        for _ in range(10):
            await push(LOUD)

        for _ in range(20):
            result = await push(QUIET)
            if result.published_event_ids:
                break

        self.assertTrue(transport.published)
        payload = transport.published[-1][1].payload

        self.assertIn("latency", payload)
        marks = payload["latency"]

        self.assertGreaterEqual(marks["trailing_silence_ms"], 200)
        self.assertGreater(marks["segment_cut_at_ms"], 0)
        # The moment the speaker actually stopped talking: everything
        # after this is latency the listener perceives.
        self.assertAlmostEqual(
            marks["speech_ended_at_ms"],
            marks["segment_cut_at_ms"]
            - marks["trailing_silence_ms"],
            places=3,
        )


class VoiceChunkLatencyTests(unittest.TestCase):
    def test_chunk_payload_carries_marks_and_publish_time(self):
        import asyncio
        import time

        from interpreter.contracts import VoiceChunk
        from interpreter.events import (
            EventType,
            InterpreterEvent,
            StreamName,
        )
        from interpreter.handlers import PipelineEventHandler
        from interpreter.orchestrator import VoiceChunkEnvelope

        published = []

        class Transport:
            async def publish(self, stream, event):
                published.append(event)
                return "1-0"

        handler = PipelineEventHandler(
            orchestrator=object(),
            transport=Transport(),
        )

        speech_ended = time.time() * 1000 - 900
        input_event = InterpreterEvent(
            event_type=EventType.AUDIO_RECEIVED,
            session_id="consultation-1",
            sender_id="doctor-1",
            recipient_id="patient-1",
            direction="doctor_to_patient",
            sequence=1,
            trace_id="trace-1",
            payload={
                "latency": {
                    "speech_ended_at_ms": speech_ended,
                    "segment_cut_at_ms": speech_ended + 900,
                    "trailing_silence_ms": 900,
                },
            },
        )

        envelope = VoiceChunkEnvelope(
            session_id="consultation-1",
            sender_id="doctor-1",
            recipient_id="patient-1",
            direction="doctor_to_patient",
            sequence=1,
            trace_id="trace-1",
            chunk=VoiceChunk(
                provider="local_parler",
                audio=b"\x00\x00",
                sample_rate=16000,
                channels=1,
                chunk_index=0,
            ),
        )

        asyncio.run(
            handler._publish_voice_chunk(input_event, envelope)
        )

        self.assertEqual(len(published), 1)
        marks = published[0].payload["latency"]

        self.assertEqual(marks["trailing_silence_ms"], 900)
        self.assertEqual(
            marks["speech_ended_at_ms"], speech_ended
        )
        self.assertGreaterEqual(
            marks["chunk_published_at_ms"],
            marks["segment_cut_at_ms"],
        )


class PongCarriesServerClockTests(unittest.IsolatedAsyncioTestCase):
    async def test_pong_reports_server_time_for_offset_estimation(self):
        import time

        from gateway.interpreter_protocol import (
            InterpreterWebSocketProtocol,
        )

        sent = []

        class Connection:
            async def send_json(self, message):
                sent.append(message)

        class State:
            def __init__(self):
                self.connection = Connection()
                self.consultation_id = "consultation-1"
                self.participant_id = "doctor-1"

        protocol = InterpreterWebSocketProtocol(adapter=object())

        before = time.time() * 1000
        handled = await protocol._handle_text(
            State(),
            json.dumps({"type": "ping", "client_time_ms": 123.0}),
        )
        after = time.time() * 1000

        self.assertTrue(handled)
        self.assertEqual(sent[-1]["type"], "pong")
        # Round trip anchors: the client pairs its own send and receive
        # times with this to estimate the server clock offset.
        self.assertEqual(sent[-1]["client_time_ms"], 123.0)
        self.assertGreaterEqual(sent[-1]["server_time_ms"], before)
        self.assertLessEqual(sent[-1]["server_time_ms"], after)
