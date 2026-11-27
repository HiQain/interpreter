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


def frame(amplitude: int) -> bytes:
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
        direction=(
            "patient-to-doctor"
            if participant == "patient-1"
            else "doctor-to-patient"
        ),
    )


def segmenter(**changes):
    values = {
        "absolute_start_rms": 0.02,
        "absolute_stop_rms": 0.01,
        "start_noise_multiplier": 2.0,
        "stop_noise_multiplier": 1.2,
        "initial_noise_floor": 0.002,
        "pre_roll_ms": 200,
        "hangover_ms": 300,
        "minimum_speech_ms": 200,
        "maximum_utterance_ms": 1000,
    }
    values.update(changes)
    return AdaptiveEnergySegmenter(
        SegmentationConfig(**values)
    )


class SegmentationTests(unittest.TestCase):
    def test_silence_does_not_create_segment(self):
        vad = segmenter()

        outputs = []
        for _ in range(10):
            outputs.extend(
                vad.push(
                    key=key(),
                    pcm=frame(100),
                    sample_rate=SAMPLE_RATE,
                )
            )

        self.assertEqual(outputs, [])

    def test_speech_ends_after_configured_silence(self):
        vad = segmenter()
        outputs = []

        for amplitude in (100, 100, 3000, 3000, 3000, 0, 0, 0):
            outputs.extend(
                vad.push(
                    key=key(),
                    pcm=frame(amplitude),
                    sample_rate=SAMPLE_RATE,
                )
            )

        self.assertEqual(len(outputs), 1)
        self.assertEqual(
            outputs[0].end_reason,
            SegmentEndReason.SILENCE,
        )
        self.assertGreaterEqual(outputs[0].voiced_ms, 300)

    def test_pre_roll_is_included_before_speech(self):
        vad = segmenter(pre_roll_ms=200)

        vad.push(
            key=key(),
            pcm=frame(100),
            sample_rate=SAMPLE_RATE,
        )
        vad.push(
            key=key(),
            pcm=frame(200),
            sample_rate=SAMPLE_RATE,
        )
        vad.push(
            key=key(),
            pcm=frame(3000),
            sample_rate=SAMPLE_RATE,
        )
        vad.push(
            key=key(),
            pcm=frame(3000),
            sample_rate=SAMPLE_RATE,
        )

        segment = vad.flush(key())

        self.assertIsNotNone(segment)
        self.assertEqual(segment.audio_ms, 400)
        self.assertEqual(segment.voiced_ms, 200)
        self.assertEqual(segment.pcm[:2], frame(100)[:2])

    def test_short_noise_is_discarded(self):
        vad = segmenter(minimum_speech_ms=300)

        vad.push(
            key=key(),
            pcm=frame(3000),
            sample_rate=SAMPLE_RATE,
        )
        for _ in range(3):
            result = vad.push(
                key=key(),
                pcm=frame(0),
                sample_rate=SAMPLE_RATE,
            )

        self.assertEqual(result, [])

    def test_maximum_duration_forces_segment(self):
        vad = segmenter(
            pre_roll_ms=0,
            maximum_utterance_ms=500,
        )
        outputs = []

        for _ in range(5):
            outputs.extend(
                vad.push(
                    key=key(),
                    pcm=frame(3000),
                    sample_rate=SAMPLE_RATE,
                )
            )

        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].audio_ms, 500)
        self.assertEqual(
            outputs[0].end_reason,
            SegmentEndReason.MAX_DURATION,
        )

    def test_participant_buffers_are_isolated(self):
        vad = segmenter(pre_roll_ms=0)

        for _ in range(2):
            vad.push(
                key=key("patient-1"),
                pcm=frame(3000),
                sample_rate=SAMPLE_RATE,
            )

        self.assertIsNone(vad.flush(key("doctor-1")))

        patient_segment = vad.flush(key("patient-1"))
        self.assertIsNotNone(patient_segment)
        self.assertEqual(patient_segment.voiced_ms, 200)


if __name__ == "__main__":
    unittest.main()
