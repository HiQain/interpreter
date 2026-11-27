from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from interpreter.segmentation import SegmentationConfig


class SegmentationConfigFromEnvTests(unittest.TestCase):
    def test_defaults_suit_natural_conversational_speech(self):
        with patch.dict(os.environ, {}, clear=True):
            config = SegmentationConfig.from_env()

        # A natural mid-sentence thinking pause runs past 650ms, which
        # used to split one sentence into separate translated fragments.
        self.assertGreaterEqual(config.hangover_ms, 900)
        # Backend now sees true pre-speech audio, so a longer pre-roll
        # protects soft sentence onsets from being clipped.
        self.assertGreaterEqual(config.pre_roll_ms, 300)
        self.assertEqual(config.maximum_utterance_ms, 8000)
        self.assertEqual(config.minimum_speech_ms, 350)

    def test_every_field_can_be_tuned_from_environment(self):
        environment = {
            "MEDUNO_VAD_ABSOLUTE_START_RMS": "0.02",
            "MEDUNO_VAD_ABSOLUTE_STOP_RMS": "0.011",
            "MEDUNO_VAD_START_NOISE_MULTIPLIER": "3.0",
            "MEDUNO_VAD_STOP_NOISE_MULTIPLIER": "1.8",
            "MEDUNO_VAD_NOISE_SMOOTHING": "0.9",
            "MEDUNO_VAD_INITIAL_NOISE_FLOOR": "0.004",
            "MEDUNO_VAD_PRE_ROLL_MS": "250",
            "MEDUNO_VAD_HANGOVER_MS": "1100",
            "MEDUNO_VAD_MINIMUM_SPEECH_MS": "400",
            "MEDUNO_VAD_MAXIMUM_UTTERANCE_MS": "12000",
        }

        with patch.dict(os.environ, environment, clear=True):
            config = SegmentationConfig.from_env()

        self.assertAlmostEqual(config.absolute_start_rms, 0.02)
        self.assertAlmostEqual(config.absolute_stop_rms, 0.011)
        self.assertAlmostEqual(config.start_noise_multiplier, 3.0)
        self.assertAlmostEqual(config.stop_noise_multiplier, 1.8)
        self.assertAlmostEqual(config.noise_smoothing, 0.9)
        self.assertAlmostEqual(config.initial_noise_floor, 0.004)
        self.assertEqual(config.pre_roll_ms, 250)
        self.assertEqual(config.hangover_ms, 1100)
        self.assertEqual(config.minimum_speech_ms, 400)
        self.assertEqual(config.maximum_utterance_ms, 12000)

    def test_invalid_value_is_rejected(self):
        with patch.dict(
            os.environ,
            {"MEDUNO_VAD_HANGOVER_MS": "not-a-number"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                SegmentationConfig.from_env()

    def test_existing_validation_still_applies(self):
        with patch.dict(
            os.environ,
            {"MEDUNO_VAD_HANGOVER_MS": "0"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                SegmentationConfig.from_env()


class GatewayUsesConfiguredSegmentationTests(unittest.TestCase):
    def test_bootstrap_reads_segmentation_from_environment(self):
        from gateway.interpreter_bootstrap import (
            build_gateway_application,
        )
        from tests.test_interpreter_bootstrap import (
            FakeTransport,
            catalog,
            settings,
        )

        with patch.dict(
            os.environ,
            {"MEDUNO_VAD_HANGOVER_MS": "1234"},
            clear=True,
        ):
            application = build_gateway_application(
                settings=settings(),
                catalog=catalog(),
                transport=FakeTransport(),
            )

        self.assertEqual(
            application.runtime.segmenter.config.hangover_ms,
            1234,
        )


if __name__ == "__main__":
    unittest.main()
