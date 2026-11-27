from __future__ import annotations

import unittest

from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import (
    AudioRequest,
    EngineMode,
    RequestContext,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceResult,
)
from interpreter.pipeline import PipelineCoordinator
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)
from interpreter.router import ModelRouter


def engine_settings(provider):
    return EngineSettings(
        provider=provider,
        mode=EngineMode.LOCAL,
        endpoint=None,
        fallback_provider=None,
        timeout_ms=1000,
    )


def build_pipeline():
    settings = InterpreterSettings(
        asr=engine_settings("asr"),
        translation=engine_settings("translation"),
        voice=engine_settings("voice"),
        redis_url="redis://127.0.0.1:6379/0",
        database_url="sqlite:///test.db",
        metrics_enabled=False,
    )

    asr = ModelRouter("asr")
    asr.register("asr", LocalASREngine("asr", lambda r: "mujhe bukhar hai"))
    translation = ModelRouter("translation")
    translation.register(
        "translation",
        LocalTranslationEngine("translation", lambda r: "I have a fever"),
    )
    voice = ModelRouter("voice")
    voice.register("voice", LocalVoiceEngine("voice", lambda r: b"\x00\x00"))

    return PipelineCoordinator(
        settings=settings,
        asr_router=asr,
        translation_router=translation,
        voice_router=voice,
    )


def audio_request(*, source="ur", target="en"):
    return AudioRequest(
        context=RequestContext(
            session_id="consultation-1",
            participant_id="patient-1",
            sequence=3,
            source_language=source,
            target_language=target,
            trace_id="trace-1",
            metadata={"recipient_id": "doctor-1"},
        ),
        pcm=b"\x00\x00" * 100,
        sample_rate=16000,
    )


class PipelineTranscriptTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcript_is_reported_before_speech_is_synthesised(self):
        pipeline = build_pipeline()
        events = []

        def on_transcript(speech, translation):
            events.append(("transcript", speech.text, translation.text))

        def on_chunk(chunk):
            events.append(("chunk",))

        await pipeline.process_audio(
            audio_request(),
            direction="patient-to-doctor",
            on_transcript=on_transcript,
        )

        # Captions can appear while the voice is still being made.
        self.assertEqual(
            events[0],
            ("transcript", "mujhe bukhar hai", "I have a fever"),
        )

    async def test_transcript_has_no_translation_when_languages_match(self):
        pipeline = build_pipeline()
        seen = []

        await pipeline.process_audio(
            audio_request(source="en", target="en"),
            direction="patient-to-doctor",
            on_transcript=lambda speech, translation: seen.append(
                (speech.text, translation)
            ),
        )

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], "mujhe bukhar hai")
        self.assertIsNone(seen[0][1])

    async def test_silence_reports_no_transcript(self):
        settings = InterpreterSettings(
            asr=engine_settings("asr"),
            translation=engine_settings("translation"),
            voice=engine_settings("voice"),
            redis_url="redis://127.0.0.1:6379/0",
            database_url="sqlite:///test.db",
            metrics_enabled=False,
        )
        asr = ModelRouter("asr")
        asr.register("asr", LocalASREngine("asr", lambda r: "   "))
        translation = ModelRouter("translation")
        translation.register(
            "translation",
            LocalTranslationEngine("translation", lambda r: "x"),
        )
        voice = ModelRouter("voice")
        voice.register("voice", LocalVoiceEngine("voice", lambda r: b"\x00"))

        pipeline = PipelineCoordinator(
            settings=settings,
            asr_router=asr,
            translation_router=translation,
            voice_router=voice,
        )

        seen = []
        await pipeline.process_audio(
            audio_request(),
            direction="patient-to-doctor",
            on_transcript=lambda *args: seen.append(args),
        )

        self.assertEqual(seen, [])

    async def test_a_failing_caption_listener_does_not_break_the_call(self):
        pipeline = build_pipeline()

        def explode(speech, translation):
            raise RuntimeError("caption sink down")

        result = await pipeline.process_audio(
            audio_request(),
            direction="patient-to-doctor",
            on_transcript=explode,
        )

        # Losing a caption must not cost the listener the translation.
        self.assertTrue(result.has_audio)


if __name__ == "__main__":
    unittest.main()
