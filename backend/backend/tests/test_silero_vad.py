from __future__ import annotations

import unittest

import numpy as np

from interpreter.silero_vad import (
    SILERO_CONTEXT_SAMPLES,
    SILERO_SAMPLE_RATE,
    SILERO_WINDOW_SAMPLES,
    SileroConfigurationError,
    SileroDetectorFactory,
)


class FakeInput:
    def __init__(self, name):
        self.name = name


class FakeSession:
    """Returns scripted probabilities and a state that counts calls."""

    def __init__(self, probabilities=None, inputs=None):
        self.probabilities = list(probabilities or [0.9])
        self.feeds = []
        self._inputs = [
            FakeInput(name)
            for name in (inputs or ("input", "state", "sr"))
        ]

    def get_inputs(self):
        return self._inputs

    def run(self, _outputs, feed):
        self.feeds.append(feed)
        value = (
            self.probabilities.pop(0)
            if self.probabilities
            else 0.0
        )
        carried = feed["state"]
        return [
            np.array([[value]], dtype=np.float32),
            carried + 1.0,
        ]


def pcm_frame(samples: int, amplitude: int = 8000) -> bytes:
    data = np.full(samples, amplitude, dtype="<i2")
    return data.tobytes()


class SileroDetectorTests(unittest.TestCase):
    def _factory(self, session):
        return SileroDetectorFactory(
            "/models/silero_vad.onnx",
            session_loader=lambda path: session,
        )

    def test_frame_is_resampled_to_the_models_window(self):
        session = FakeSession([0.8])
        detector = self._factory(session)()

        # 1536 samples at 48kHz resample to 512 at 16kHz: one window.
        probability = detector.probability(
            pcm_frame(1536),
            48000,
            1,
        )

        self.assertAlmostEqual(probability, 0.8, places=6)
        self.assertEqual(len(session.feeds), 1)
        feed = session.feeds[0]
        self.assertEqual(
            feed["input"].shape,
            (1, SILERO_CONTEXT_SAMPLES + SILERO_WINDOW_SAMPLES),
        )
        self.assertEqual(
            int(feed["sr"]),
            SILERO_SAMPLE_RATE,
        )

    def test_short_frames_are_buffered_until_a_window_fills(self):
        session = FakeSession([0.7])
        detector = self._factory(session)()

        # 480 samples at 48kHz is 160 at 16kHz: not yet a window.
        first = detector.probability(pcm_frame(480), 48000, 1)

        self.assertEqual(len(session.feeds), 0)
        self.assertEqual(first, 0.0)

        # 160 resampled samples per frame, so the fourth fills 512.
        for _ in range(3):
            detector.probability(pcm_frame(480), 48000, 1)

        self.assertEqual(len(session.feeds), 1)

    def test_recurrent_state_carries_between_windows(self):
        session = FakeSession([0.9, 0.9])
        detector = self._factory(session)()

        for _ in range(2):
            detector.probability(
                pcm_frame(SILERO_WINDOW_SAMPLES),
                SILERO_SAMPLE_RATE,
                1,
            )

        self.assertEqual(len(session.feeds), 2)
        # The fake adds one per call, so a carried state is visible.
        self.assertEqual(float(session.feeds[0]["state"].max()), 0.0)
        self.assertEqual(float(session.feeds[1]["state"].max()), 1.0)

    def test_previous_window_tail_precedes_the_next_window(self):
        session = FakeSession([0.9, 0.9])
        detector = self._factory(session)()
        samples = np.arange(SILERO_WINDOW_SAMPLES * 2, dtype="<i2")

        detector.probability(
            samples.tobytes(),
            SILERO_SAMPLE_RATE,
            1,
        )

        first, second = (feed["input"][0] for feed in session.feeds)
        context = SILERO_CONTEXT_SAMPLES
        self.assertEqual(float(np.abs(first[:context]).max()), 0.0)
        np.testing.assert_array_equal(
            second[:context],
            first[-context:],
        )

    def test_loudest_window_in_a_frame_decides_it(self):
        session = FakeSession([0.05, 0.95])
        detector = self._factory(session)()

        # Two windows in one frame; speech onset in the second must
        # still open the turn.
        probability = detector.probability(
            pcm_frame(SILERO_WINDOW_SAMPLES * 2),
            SILERO_SAMPLE_RATE,
            1,
        )

        self.assertEqual(len(session.feeds), 2)
        self.assertAlmostEqual(probability, 0.95, places=6)

    def test_stereo_is_downmixed(self):
        session = FakeSession([0.6])
        detector = self._factory(session)()

        detector.probability(
            pcm_frame(SILERO_WINDOW_SAMPLES * 2),
            SILERO_SAMPLE_RATE,
            2,
        )

        self.assertEqual(len(session.feeds), 1)

    def test_each_stream_has_independent_state(self):
        session = FakeSession([0.9] * 4)
        factory = self._factory(session)

        first = factory()
        second = factory()

        first.probability(
            pcm_frame(SILERO_WINDOW_SAMPLES),
            SILERO_SAMPLE_RATE,
            1,
        )
        second.probability(
            pcm_frame(SILERO_WINDOW_SAMPLES),
            SILERO_SAMPLE_RATE,
            1,
        )

        # Neither stream inherited the other's carried state.
        self.assertEqual(float(session.feeds[0]["state"].max()), 0.0)
        self.assertEqual(float(session.feeds[1]["state"].max()), 0.0)

    def test_session_is_loaded_once_and_shared(self):
        session = FakeSession([0.9] * 4)
        loads = []

        factory = SileroDetectorFactory(
            "/models/silero_vad.onnx",
            session_loader=lambda path: (
                loads.append(path) or session
            ),
        )

        factory()
        factory()

        self.assertEqual(loads, ["/models/silero_vad.onnx"])

    def test_wrong_model_signature_is_reported_clearly(self):
        session = FakeSession(inputs=("input", "h", "c", "sr"))
        factory = SileroDetectorFactory(
            "/models/silero_vad.onnx",
            session_loader=lambda path: session,
        )

        with self.assertRaises(SileroConfigurationError) as caught:
            factory()

        self.assertIn("state", str(caught.exception))

    def test_empty_model_path_is_rejected(self):
        with self.assertRaises(SileroConfigurationError):
            SileroDetectorFactory("   ")


if __name__ == "__main__":
    unittest.main()
