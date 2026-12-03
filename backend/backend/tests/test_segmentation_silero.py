from __future__ import annotations

import unittest

from interpreter.segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationConfig,
    SegmentationKey,
    SegmentEndReason,
)


SAMPLE_RATE = 1000
FRAME_MS = 100


def frame(amplitude: int = 1000) -> bytes:
    sample = int(amplitude).to_bytes(
        2,
        byteorder="little",
        signed=True,
    )
    return sample * FRAME_MS


def key(participant="patient-1"):
    return SegmentationKey(
        session_id="session-1",
        participant_id=participant,
        direction="patient-to-doctor",
    )


class ScriptedDetector:
    """Returns the probabilities a script dictates, then its last one."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.calls = []

    def probability(self, pcm, sample_rate, channels=1):
        self.calls.append((len(pcm), sample_rate, channels))
        if self.probabilities:
            return self.probabilities.pop(0)
        return 0.0


def silero_config(**overrides):
    defaults = {
        "vad_engine": "silero",
        "silero_model_path": "/models/silero_vad.onnx",
        "silero_start_probability": 0.5,
        "silero_stop_probability": 0.35,
        # Short hangover is the whole point of neural detection.
        "hangover_ms": 200,
        "pre_roll_ms": 100,
        "minimum_speech_ms": 100,
        "maximum_utterance_ms": 2000,
    }
    defaults.update(overrides)
    return SegmentationConfig(**defaults)


class SileroSegmentationTests(unittest.TestCase):
    def _segmenter(self, probabilities, **overrides):
        detector = ScriptedDetector(probabilities)
        segmenter = AdaptiveEnergySegmenter(
            silero_config(**overrides),
            detector_factory=lambda: detector,
        )
        return segmenter, detector

    def test_speech_probability_opens_and_closes_a_turn(self):
        segmenter, _ = self._segmenter(
            # quiet, speech, speech, then below the stop threshold
            [0.01, 0.9, 0.8, 0.02, 0.02],
        )
        produced = []

        for _ in range(5):
            produced.extend(
                segmenter.push(
                    key=key(),
                    pcm=frame(),
                    sample_rate=SAMPLE_RATE,
                )
            )

        self.assertEqual(len(produced), 1)
        segment = produced[0]
        self.assertEqual(
            segment.end_reason,
            SegmentEndReason.SILENCE,
        )
        # Pre-roll carries the frame before speech was detected.
        self.assertGreaterEqual(segment.audio_ms, 300)
        # The short hangover is what Silero buys.
        self.assertEqual(segment.trailing_silence_ms, 200)

    def test_loudness_alone_does_not_start_a_turn(self):
        """The reason to use Silero: a fan is loud but is not speech."""
        segmenter, _ = self._segmenter([0.02] * 6)
        produced = []

        for _ in range(6):
            produced.extend(
                segmenter.push(
                    key=key(),
                    # Full-scale noise that energy VAD would open on.
                    pcm=frame(30000),
                    sample_rate=SAMPLE_RATE,
                )
            )

        self.assertEqual(produced, [])

    def test_probability_between_thresholds_sustains_a_turn(self):
        """Hysteresis: 0.4 is too low to start but enough to continue."""
        segmenter, _ = self._segmenter(
            [0.9, 0.4, 0.4, 0.4, 0.4],
        )
        produced = []

        for _ in range(5):
            produced.extend(
                segmenter.push(
                    key=key(),
                    pcm=frame(),
                    sample_rate=SAMPLE_RATE,
                )
            )

        self.assertEqual(produced, [])

    def test_detector_receives_the_frame_unchanged(self):
        segmenter, detector = self._segmenter([0.9])

        segmenter.push(
            key=key(),
            pcm=frame(),
            sample_rate=SAMPLE_RATE,
            channels=1,
        )

        self.assertEqual(
            detector.calls,
            [(FRAME_MS * 2, SAMPLE_RATE, 1)],
        )

    def test_each_stream_gets_its_own_detector(self):
        """Silero is stateful, so streams must not share state."""
        created = []

        def factory():
            detector = ScriptedDetector([0.9, 0.9, 0.9])
            created.append(detector)
            return detector

        segmenter = AdaptiveEnergySegmenter(
            silero_config(),
            detector_factory=factory,
        )

        for participant in ("patient-1", "doctor-1"):
            segmenter.push(
                key=key(participant),
                pcm=frame(),
                sample_rate=SAMPLE_RATE,
            )

        self.assertEqual(len(created), 2)

    def test_reset_discards_detector_state(self):
        created = []

        def factory():
            detector = ScriptedDetector([0.9] * 4)
            created.append(detector)
            return detector

        segmenter = AdaptiveEnergySegmenter(
            silero_config(),
            detector_factory=factory,
        )

        segmenter.push(
            key=key(),
            pcm=frame(),
            sample_rate=SAMPLE_RATE,
        )
        segmenter.reset(key())
        segmenter.push(
            key=key(),
            pcm=frame(),
            sample_rate=SAMPLE_RATE,
        )

        self.assertEqual(len(created), 2)


class SileroConfigurationTests(unittest.TestCase):
    def test_silero_requires_a_model_path(self):
        with self.assertRaises(ValueError):
            SegmentationConfig(vad_engine="silero")

    def test_unknown_engine_is_rejected(self):
        with self.assertRaises(ValueError):
            SegmentationConfig(vad_engine="webrtc")

    def test_stop_probability_cannot_exceed_start(self):
        with self.assertRaises(ValueError):
            SegmentationConfig(
                vad_engine="silero",
                silero_model_path="/models/silero_vad.onnx",
                silero_start_probability=0.4,
                silero_stop_probability=0.6,
            )

    def test_probabilities_must_be_within_range(self):
        for start, stop in ((1.5, 0.3), (0.5, 0.0)):
            with self.subTest(start=start, stop=stop):
                with self.assertRaises(ValueError):
                    SegmentationConfig(
                        vad_engine="silero",
                        silero_model_path="/m.onnx",
                        silero_start_probability=start,
                        silero_stop_probability=stop,
                    )

    def test_energy_remains_the_default(self):
        self.assertEqual(
            SegmentationConfig().vad_engine,
            "energy",
        )


if __name__ == "__main__":
    unittest.main()
