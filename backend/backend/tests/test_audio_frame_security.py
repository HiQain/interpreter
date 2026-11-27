from __future__ import annotations

import unittest
from types import SimpleNamespace

from interpreter.audio_limits import (
    MAX_PCM16_FRAME_BYTES,
    validate_pcm16_frame,
)
from interpreter.segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationKey,
)
from interpreter.ingress import AudioIngressController
from gateway.interpreter_protocol import (
    InterpreterProtocolError,
    InterpreterWebSocketProtocol,
)


class AudioFrameValidationTests(unittest.TestCase):
    def test_valid_48khz_mono_20ms(self):
        validate_pcm16_frame(bytes(1920), 48000, 1)

    def test_valid_48khz_mono_exactly_one_second(self):
        validate_pcm16_frame(bytes(96000), 48000, 1)

    def test_valid_48khz_stereo_exactly_one_second(self):
        validate_pcm16_frame(bytes(192000), 48000, 2)

    def test_reject_above_one_second(self):
        with self.assertRaisesRegex(ValueError, "duration limit"):
            validate_pcm16_frame(bytes(96002), 48000, 1)

    def test_reject_oversized_bytes(self):
        with self.assertRaisesRegex(ValueError, "byte limit"):
            validate_pcm16_frame(
                bytes(MAX_PCM16_FRAME_BYTES + 2), 192000, 1,
            )

    def test_reject_incomplete_stereo_sample(self):
        with self.assertRaisesRegex(
            ValueError, "complete channel samples"
        ):
            validate_pcm16_frame(bytes(2), 48000, 2)

    def test_reject_bad_sample_rate(self):
        with self.assertRaisesRegex(ValueError, "sample_rate"):
            validate_pcm16_frame(bytes(2), 0, 1)

    def test_reject_invalid_pcm_type(self):
        with self.assertRaisesRegex(ValueError, "contain bytes"):
            validate_pcm16_frame("not-pcm", 48000, 1)

    def test_segmenter_rejects_before_state_mutation(self):
        segmenter = AdaptiveEnergySegmenter()
        key = SegmentationKey(
            session_id="consultation-1",
            participant_id="doctor-1",
            direction="en-to-ur",
        )
        with self.assertRaises(ValueError):
            segmenter.push(
                key=key,
                pcm=bytes(96002),
                sample_rate=48000,
                channels=1,
            )
        self.assertNotIn(key, segmenter._states)


class FakeAdapter:
    def __init__(self):
        self.frames = []

    async def push_audio(self, **kwargs):
        self.frames.append(kwargs)


class AudioProtocolSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_websocket_audio_rejected(self):
        adapter = FakeAdapter()
        protocol = InterpreterWebSocketProtocol(adapter=adapter)
        state = SimpleNamespace(
            consultation_id="consultation-1",
            participant_id="doctor-1",
            connection=object(),
            role=SimpleNamespace(value="doctor"),
            audio=SimpleNamespace(sample_rate=48000, channels=1),
        )
        with self.assertRaisesRegex(
            InterpreterProtocolError, "duration limit",
        ):
            await protocol.handle_message(state, {"bytes": bytes(96002)})
        self.assertEqual(adapter.frames, [])


class AudioIngressSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def test_ingress_rejects_before_session_lookup(self):
        class Sessions:
            async def get(self, session_id):
                raise AssertionError("Session lookup must not occur")
        controller = AudioIngressController(
            sessions=Sessions(),
            segmenter=AdaptiveEnergySegmenter(),
            transport=object(),
        )
        with self.assertRaisesRegex(ValueError, "duration limit"):
            await controller.push_frame(
                session_id="consultation-1",
                speaker_id="doctor-1",
                pcm=bytes(96002),
                sample_rate=48000,
                channels=1,
            )
