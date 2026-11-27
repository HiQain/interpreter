"""Bounded base64 Redis audio ingress regression checks."""

import base64
import unittest
from unittest.mock import patch

from interpreter.audio_limits import (
    MAX_AUDIO_EVENT_BYTES,
    MAX_AUDIO_EVENT_BASE64_CHARS,
)
from interpreter.handlers import InvalidAudioEvent, PipelineEventHandler


class AudioEventSizeSecurityTests(unittest.TestCase):
    def test_normal_accumulated_utterance_is_allowed(self):
        # 8 seconds of 48 kHz 16-bit mono PCM exceeds the 1s frame limit.
        original = bytes(8 * 48000 * 2)
        actual = PipelineEventHandler._decode_audio(
            {"audio_b64": base64.b64encode(original).decode("ascii")}
        )
        self.assertEqual(actual, original)

    def test_predecode_rejects_oversized_base64(self):
        raw = "A" * (MAX_AUDIO_EVENT_BASE64_CHARS + 1)
        with patch("interpreter.handlers.base64.b64decode") as decoder:
            with self.assertRaisesRegex(InvalidAudioEvent, "encoded audio event limit"):
                PipelineEventHandler._decode_audio({"audio_b64": raw})
            decoder.assert_not_called()

    def test_exact_four_mib_decoded_payload_is_accepted(self):
        pcm = bytes(MAX_AUDIO_EVENT_BYTES)
        actual = PipelineEventHandler._decode_audio(
            {"audio_b64": base64.b64encode(pcm).decode("ascii")}
        )
        self.assertEqual(len(actual), MAX_AUDIO_EVENT_BYTES)

    def test_decoded_payload_exceeding_limit_is_rejected(self):
        pcm = bytes(MAX_AUDIO_EVENT_BYTES + 1)
        with self.assertRaisesRegex(InvalidAudioEvent, "Decoded audio exceeds"):
            PipelineEventHandler._decode_audio(
                {"audio_b64": base64.b64encode(pcm).decode("ascii")}
            )

    def test_malformed_base64_is_rejected(self):
        with self.assertRaisesRegex(InvalidAudioEvent, "not valid base64"):
            PipelineEventHandler._decode_audio({"audio_b64": "!?x"})

    def test_empty_audio_is_rejected(self):
        with self.assertRaises(InvalidAudioEvent):
            PipelineEventHandler._decode_audio({"audio_b64": ""})
