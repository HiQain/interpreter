from __future__ import annotations

import asyncio
import unittest

from interpreter.contracts import RequestContext, TextRequest
from interpreter.providers.request_aware import RoutedVoiceEngine


class RecordingVoiceBackend:
    def __init__(self, name: str):
        self.name = name
        self.calls = []

    def __call__(self, text: str):
        self.calls.append(text)
        from interpreter.providers.model_backends import BackendAudio

        return BackendAudio(
            audio=b"\x00\x00",
            sample_rate=16000,
            channels=1,
            encoding="wav",
            duration_ms=10,
        )


def request(*, target_language="ur", speaker_role=None):
    metadata = {}
    if speaker_role is not None:
        metadata["speaker_role"] = speaker_role

    return TextRequest(
        context=RequestContext(
            session_id="consultation-1",
            participant_id="doctor-1",
            sequence=1,
            source_language="en",
            target_language=target_language,
            trace_id="trace-1",
            metadata=metadata,
        ),
        text="mujhe bukhar hai",
    )


class SpeakerVoiceRoutingTests(unittest.TestCase):
    def test_each_speaker_role_can_have_its_own_voice(self):
        doctor = RecordingVoiceBackend("doctor-voice")
        patient = RecordingVoiceBackend("patient-voice")

        engine = RoutedVoiceEngine(
            "local_parler",
            {
                "ur:doctor": doctor,
                "ur:patient": patient,
            },
        )

        asyncio.run(
            engine.synthesize(request(speaker_role="doctor"))
        )
        asyncio.run(
            engine.synthesize(request(speaker_role="patient"))
        )

        self.assertEqual(len(doctor.calls), 1)
        self.assertEqual(len(patient.calls), 1)

    def test_falls_back_to_the_language_voice(self):
        shared = RecordingVoiceBackend("shared")

        engine = RoutedVoiceEngine("local_parler", {"ur": shared})

        asyncio.run(
            engine.synthesize(request(speaker_role="doctor"))
        )

        self.assertEqual(len(shared.calls), 1)

    def test_role_voice_wins_over_the_language_voice(self):
        shared = RecordingVoiceBackend("shared")
        doctor = RecordingVoiceBackend("doctor-voice")

        engine = RoutedVoiceEngine(
            "local_parler",
            {"ur": shared, "ur:doctor": doctor},
        )

        asyncio.run(
            engine.synthesize(request(speaker_role="doctor"))
        )

        self.assertEqual(len(doctor.calls), 1)
        self.assertEqual(shared.calls, [])

    def test_unknown_role_uses_the_language_voice(self):
        shared = RecordingVoiceBackend("shared")
        doctor = RecordingVoiceBackend("doctor-voice")

        engine = RoutedVoiceEngine(
            "local_parler",
            {"ur": shared, "ur:doctor": doctor},
        )

        asyncio.run(
            engine.synthesize(request(speaker_role="nurse"))
        )

        self.assertEqual(len(shared.calls), 1)
        self.assertEqual(doctor.calls, [])

    def test_missing_role_uses_the_language_voice(self):
        shared = RecordingVoiceBackend("shared")

        engine = RoutedVoiceEngine(
            "local_parler",
            {"ur": shared, "ur:doctor": RecordingVoiceBackend("d")},
        )

        asyncio.run(engine.synthesize(request()))

        self.assertEqual(len(shared.calls), 1)

    def test_role_only_configuration_still_reports_unsupported(self):
        from interpreter.languages import UnsupportedLanguage

        engine = RoutedVoiceEngine(
            "local_parler",
            {"ur:doctor": RecordingVoiceBackend("d")},
        )

        with self.assertRaises(UnsupportedLanguage):
            asyncio.run(
                engine.synthesize(request(speaker_role="patient"))
            )


class ParlerVoiceSettingsTests(unittest.TestCase):
    def test_role_scoped_voices_are_parsed(self):
        import json

        from interpreter.providers.local_catalog import (
            LocalModelSettings,
        )

        voices = {
            "ur:doctor": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": "/venv/bin/python",
                "description": "Divjot voice",
                "seed": 7,
                "response_timeout_seconds": 12.5,
            },
            "ur:patient": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": "/venv/bin/python",
                "description": "Gurpreet voice",
            },
        }

        settings = LocalModelSettings.from_env(
            {
                "MEDUNO_PARLER_VOICES_JSON": json.dumps(voices),
                "MEDUNO_PIPER_VOICES_JSON": json.dumps({
                    "en": {
                        "model": "/models/en.onnx",
                        "config": "/models/en.onnx.json",
                    }
                }),
                "MEDUNO_LOCAL_WHISPER_MODEL": "medium",
                "MEDUNO_LOCAL_TRANSLATION_MODEL": "m",
            }
        )

        by_language = {
            voice.language: voice
            for voice in settings.parler_voices
        }

        self.assertEqual(
            set(by_language), {"ur:doctor", "ur:patient"}
        )
        self.assertEqual(by_language["ur:doctor"].seed, 7)
        self.assertEqual(
            by_language["ur:doctor"].response_timeout_seconds,
            12.5,
        )
        # A stable default seed keeps the voice from drifting between
        # turns, which is what made the same speaker sound different.
        self.assertIsNotNone(by_language["ur:patient"].seed)
        self.assertEqual(
            by_language["ur:patient"].response_timeout_seconds,
            30.0,
        )

    def test_parler_response_timeout_must_be_positive(self):
        import json

        from interpreter.providers.local_catalog import (
            LocalModelConfigurationError,
            LocalModelSettings,
        )

        voices = {
            "ur": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": "/venv/bin/python",
                "response_timeout_seconds": 0,
            },
        }

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "response_timeout_seconds must be positive",
        ):
            LocalModelSettings.from_env({
                "MEDUNO_PARLER_VOICES_JSON": json.dumps(voices),
                "PIPER_MODEL": "/models/en.onnx",
            })


class PiperRoleVoiceTests(unittest.TestCase):
    def test_role_scoped_piper_voices_reach_the_catalog(self):
        import json

        from interpreter.providers.local_catalog import (
            LocalModelSettings,
        )

        settings = LocalModelSettings.from_env(
            {
                "MEDUNO_PIPER_VOICES_JSON": json.dumps({
                    "en:doctor": {
                        "model": "/models/en-doctor.onnx",
                        "config": "/models/en-doctor.onnx.json",
                    },
                    "en:patient": {
                        "model": "/models/en-patient.onnx",
                        "config": "/models/en-patient.onnx.json",
                    },
                }),
                "MEDUNO_LOCAL_WHISPER_MODEL": "medium",
                "MEDUNO_LOCAL_TRANSLATION_MODEL": "m",
            }
        )

        self.assertEqual(
            {voice.language for voice in settings.voices},
            {"en:doctor", "en:patient"},
        )


if __name__ == "__main__":
    unittest.main()
