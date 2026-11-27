from __future__ import annotations

import asyncio

import pytest
import unittest

from interpreter.cancellation import (
    CancellationToken,
    PipelineCancelled,
    PipelineKey,
)
from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import (
    AudioRequest,
    EngineMode,
    RequestContext,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceChunk,
    VoiceResult,
)
from interpreter.pipeline import PipelineCoordinator
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)
from interpreter.router import ModelRouter
from interpreter.model_registry import (
    CommercialUseStatus,
    ModelDescriptor,
    ModelRegistry,
    ModelTask,
    TranslationRouteSelector,
)


def engine_settings(
    provider: str,
    fallback: str | None = None,
) -> EngineSettings:
    return EngineSettings(
        provider=provider,
        mode=EngineMode.LOCAL,
        endpoint=None,
        fallback_provider=fallback,
        timeout_ms=1000,
    )


def settings(
    *,
    asr_provider: str = "asr",
    asr_fallback: str | None = None,
) -> InterpreterSettings:
    return InterpreterSettings(
        asr=engine_settings(asr_provider, asr_fallback),
        translation=engine_settings("translation"),
        voice=engine_settings("voice"),
        redis_url="redis://127.0.0.1:6379/0",
        database_url="sqlite:///test.db",
        metrics_enabled=True,
    )


def context(
    sequence: int = 1,
    source: str = "ur",
    target: str = "en",
) -> RequestContext:
    return RequestContext(
        session_id="session-1",
        participant_id="patient-1",
        sequence=sequence,
        source_language=source,
        target_language=target,
        trace_id=f"trace-{sequence}",
    )


def audio_request(
    sequence: int = 1,
    source: str = "ur",
    target: str = "en",
) -> AudioRequest:
    return AudioRequest(
        context=context(sequence, source, target),
        pcm=b"audio",
        sample_rate=16000,
    )


def coordinator(
    *,
    asr=None,
    translator=None,
    voice=None,
    interpreter_settings=None,
    fallback_asr=None,
) -> PipelineCoordinator:
    asr_router = ModelRouter("asr")
    asr_router.register(
        "asr",
        asr or LocalASREngine(
            "asr",
            lambda request: "mera naam Shoaib hai",
        ),
    )

    if fallback_asr is not None:
        asr_router.register("fallback-asr", fallback_asr)

    translation_router = ModelRouter("translation")
    translation_router.register(
        "translation",
        translator or LocalTranslationEngine(
            "translation",
            lambda request: "My name is Shoaib",
        ),
    )

    voice_router = ModelRouter("voice")
    voice_router.register(
        "voice",
        voice or LocalVoiceEngine(
            "voice",
            lambda request: b"translated-wav",
        ),
    )

    return PipelineCoordinator(
        settings=interpreter_settings or settings(),
        asr_router=asr_router,
        translation_router=translation_router,
        voice_router=voice_router,
    )


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_production_translation_routing_uses_selected_provider(self):
        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="production-model",
                model_name="Production Translation",
                provider="production-translation",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("ur", "en"),
                verified_languages=("ur", "en"),
                license="MIT",
                commercial_use_status=CommercialUseStatus.APPROVED,
                fallback_priority=10,
            )
        )

        selector = TranslationRouteSelector(registry)

        translation_router = ModelRouter("translation")
        translation_router.register(
            "configured-translation",
            LocalTranslationEngine(
                "configured-translation",
                lambda request: "WRONG-CONFIGURED-ROUTE",
            ),
        )
        translation_router.register(
            "production-translation",
            LocalTranslationEngine(
                "production-translation",
                lambda request: "PRODUCTION-ROUTE",
            ),
        )

        pipeline_settings = settings()
        pipeline = PipelineCoordinator(
            settings=pipeline_settings,
            asr_router=ModelRouter("asr"),
            translation_router=translation_router,
            voice_router=ModelRouter("voice"),
            translation_route_selector=selector,
            translation_routing_mode="production",
        )

        pipeline.asr_router.register(
            "asr",
            LocalASREngine(
                "asr",
                lambda request: "mera naam Shoaib hai",
            ),
        )
        pipeline.voice_router.register(
            "voice",
            LocalVoiceEngine(
                "voice",
                lambda request: b"voice",
            ),
        )

        result = await pipeline.process_audio(
            audio_request(),
            direction="patient-to-doctor",
        )

        self.assertEqual(
            result.output_text,
            "PRODUCTION-ROUTE",
        )
        self.assertEqual(
            result.translation.provider,
            "production-translation",
        )


    async def test_complete_pipeline(self):
        result = await coordinator().process_audio(
            audio_request(),
            direction="patient-to-doctor",
        )

        self.assertEqual(result.speech.text, "mera naam Shoaib hai")
        self.assertEqual(result.output_text, "My name is Shoaib")
        self.assertEqual(result.voice.audio, b"translated-wav")
        self.assertTrue(result.has_audio)
        self.assertEqual(result.translation.provider, "translation")
        self.assertEqual(
            set(result.stage_elapsed_ms),
            {"asr", "translation", "voice"},
        )

    async def test_pipeline_emits_streaming_voice_chunks(self):
        emitted = []

        class StreamingVoice:
            provider_name = "voice"

            async def synthesize(self, request):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            async def synthesize_streaming(
                self,
                request,
                emit_chunk,
            ):
                emit_chunk(
                    VoiceChunk(
                        provider="voice",
                        audio=b"pcm-one",
                        sample_rate=44100,
                        encoding="pcm_s16le",
                        chunk_index=0,
                    )
                )
                emit_chunk(
                    VoiceChunk(
                        provider="voice",
                        audio=b"pcm-two",
                        sample_rate=44100,
                        encoding="pcm_s16le",
                        chunk_index=1,
                    )
                )
                return VoiceResult(
                    provider="voice",
                    elapsed_ms=10,
                    audio=b"final-wav",
                    sample_rate=44100,
                    encoding="wav",
                    duration_ms=200,
                )

            async def health(self):
                raise NotImplementedError

        result = await coordinator(
            voice=StreamingVoice(),
        ).process_audio(
            audio_request(),
            direction="patient-to-doctor",
            on_voice_chunk=emitted.append,
        )

        self.assertEqual(
            [chunk.audio for chunk in emitted],
            [b"pcm-one", b"pcm-two"],
        )
        self.assertEqual(
            [chunk.chunk_index for chunk in emitted],
            [0, 1],
        )
        self.assertEqual(result.voice.audio, b"final-wav")

    async def test_streaming_voice_falls_back_before_first_chunk(self):
        emitted = []
        fallback_calls = []

        class BrokenStreamingVoice:
            provider_name = "voice"

            async def synthesize(self, request):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            async def synthesize_streaming(
                self,
                request,
                emit_chunk,
            ):
                raise RuntimeError("primary failed before audio")

            async def health(self):
                raise NotImplementedError

        class FallbackStreamingVoice:
            provider_name = "fallback-voice"

            async def synthesize(self, request):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            async def synthesize_streaming(
                self,
                request,
                emit_chunk,
            ):
                fallback_calls.append(request.text)
                emit_chunk(
                    VoiceChunk(
                        provider="fallback-voice",
                        audio=b"fallback-pcm",
                        sample_rate=44100,
                        encoding="pcm_s16le",
                        chunk_index=0,
                    )
                )
                return VoiceResult(
                    provider="fallback-voice",
                    elapsed_ms=5,
                    audio=b"fallback-wav",
                    sample_rate=44100,
                    encoding="wav",
                    duration_ms=100,
                )

            async def health(self):
                raise NotImplementedError

        custom_settings = InterpreterSettings(
            asr=engine_settings("asr"),
            translation=engine_settings("translation"),
            voice=engine_settings(
                "voice",
                "fallback-voice",
            ),
            redis_url="redis://127.0.0.1:6379/0",
            database_url="sqlite:///test.db",
            metrics_enabled=True,
        )

        pipeline = coordinator(
            voice=BrokenStreamingVoice(),
            interpreter_settings=custom_settings,
        )
        pipeline.voice_router.register(
            "fallback-voice",
            FallbackStreamingVoice(),
        )

        result = await pipeline.process_audio(
            audio_request(),
            direction="patient-to-doctor",
            on_voice_chunk=emitted.append,
        )

        self.assertEqual(
            fallback_calls,
            ["My name is Shoaib"],
        )
        self.assertEqual(
            [chunk.audio for chunk in emitted],
            [b"fallback-pcm"],
        )
        self.assertEqual(
            result.voice.audio,
            b"fallback-wav",
        )
        self.assertEqual(
            result.voice.provider,
            "fallback-voice",
        )

    async def test_streaming_voice_does_not_fallback_after_first_chunk(self):
        emitted = []
        fallback_calls = []

        class PartialThenBrokenVoice:
            provider_name = "voice"

            async def synthesize(self, request):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            async def synthesize_streaming(
                self,
                request,
                emit_chunk,
            ):
                emit_chunk(
                    VoiceChunk(
                        provider="voice",
                        audio=b"primary-pcm",
                        sample_rate=44100,
                        encoding="pcm_s16le",
                        chunk_index=0,
                    )
                )
                raise RuntimeError(
                    "primary failed after audio started"
                )

            async def health(self):
                raise NotImplementedError

        class FallbackStreamingVoice:
            provider_name = "fallback-voice"

            async def synthesize(self, request):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            async def synthesize_streaming(
                self,
                request,
                emit_chunk,
            ):
                fallback_calls.append(request.text)
                return VoiceResult(
                    provider="fallback-voice",
                    elapsed_ms=5,
                    audio=b"fallback-wav",
                    sample_rate=44100,
                    encoding="wav",
                    duration_ms=100,
                )

            async def health(self):
                raise NotImplementedError

        custom_settings = InterpreterSettings(
            asr=engine_settings("asr"),
            translation=engine_settings("translation"),
            voice=engine_settings(
                "voice",
                "fallback-voice",
            ),
            redis_url="redis://127.0.0.1:6379/0",
            database_url="sqlite:///test.db",
            metrics_enabled=True,
        )

        pipeline = coordinator(
            voice=PartialThenBrokenVoice(),
            interpreter_settings=custom_settings,
        )
        pipeline.voice_router.register(
            "fallback-voice",
            FallbackStreamingVoice(),
        )

        with self.assertRaises(Exception):
            await pipeline.process_audio(
                audio_request(),
                direction="patient-to-doctor",
                on_voice_chunk=emitted.append,
            )

        self.assertEqual(
            [chunk.audio for chunk in emitted],
            [b"primary-pcm"],
        )
        self.assertEqual(fallback_calls, [])

    async def test_same_language_skips_translation(self):
        seen = []

        pipeline = coordinator(
            translator=LocalTranslationEngine(
                "translation",
                lambda request: seen.append(request.text) or "wrong",
            ),
            voice=LocalVoiceEngine(
                "voice",
                lambda request: request.text.encode(),
            ),
        )

        result = await pipeline.process_audio(
            audio_request(source="en", target="en"),
            direction="doctor-to-doctor",
        )

        self.assertIsNone(result.translation)
        self.assertEqual(result.output_text, "mera naam Shoaib hai")
        self.assertEqual(result.voice.audio, b"mera naam Shoaib hai")
        self.assertEqual(seen, [])

    async def test_empty_asr_stops_before_translation_and_voice(self):
        result = await coordinator(
            asr=LocalASREngine("asr", lambda request: "   "),
        ).process_audio(
            audio_request(),
            direction="patient-to-doctor",
        )

        self.assertEqual(result.speech.text, "")
        self.assertIsNone(result.translation)
        self.assertIsNone(result.voice)
        self.assertFalse(result.has_audio)

    async def test_asr_fallback_is_used(self):
        class BrokenASR:
            provider_name = "asr"

            async def recognize(self, request):
                raise RuntimeError("primary unavailable")

        fallback = LocalASREngine(
            "fallback-asr",
            lambda request: "fallback speech",
        )
        custom_settings = settings(
            asr_provider="asr",
            asr_fallback="fallback-asr",
        )

        result = await coordinator(
            asr=BrokenASR(),
            fallback_asr=fallback,
            interpreter_settings=custom_settings,
        ).process_audio(
            audio_request(),
            direction="patient-to-doctor",
        )

        self.assertEqual(result.speech.provider, "fallback-asr")
        self.assertEqual(result.speech.text, "fallback speech")

    async def test_new_generation_cancels_stale_pipeline(self):
        class ControlledASR:
            provider_name = "asr"

            def __init__(self):
                self.first_started = asyncio.Event()
                self.release_first = asyncio.Event()

            async def recognize(self, request):
                if request.context.sequence == 1:
                    self.first_started.set()
                    await self.release_first.wait()

                return SpeechResult(
                    provider="asr",
                    elapsed_ms=1,
                    text=f"speech-{request.context.sequence}",
                )

        asr = ControlledASR()
        pipeline = coordinator(
            asr=asr,
            translator=LocalTranslationEngine(
                "translation",
                lambda request: f"translated-{request.text}",
            ),
            voice=LocalVoiceEngine(
                "voice",
                lambda request: request.text.encode(),
            ),
        )

        first = asyncio.create_task(
            pipeline.process_audio(
                audio_request(sequence=1),
                direction="patient-to-doctor",
            )
        )
        await asr.first_started.wait()

        second = await pipeline.process_audio(
            audio_request(sequence=2),
            direction="patient-to-doctor",
        )

        with self.assertRaises(PipelineCancelled):
            await first

        self.assertEqual(second.speech.text, "speech-2")
        self.assertEqual(
            second.voice.audio,
            b"translated-speech-2",
        )


if __name__ == "__main__":
    unittest.main()


@pytest.mark.asyncio
async def test_translation_route_selector_uses_provider_chain():
    from interpreter.model_registry import (
        LanguagePairRoute,
        ModelDescriptor,
        ModelRegistry,
        ModelTask,
        TranslationRouteSelector,
    )

    calls = []

    class TranslationEngineStub:
        def __init__(self, provider_name, should_fail):
            self._provider_name = provider_name
            self.should_fail = should_fail

        @property
        def provider_name(self):
            return self._provider_name

        async def translate(self, request):
            calls.append(self.provider_name)

            if self.should_fail:
                raise RuntimeError(
                    f"{self.provider_name} failed"
                )

            return TranslationResult(
                provider=self.provider_name,
                elapsed_ms=1,
                text="Hello",
                source_language=(
                    request.context.source_language
                ),
                target_language=(
                    request.context.target_language
                ),
            )

        async def health(self):
            raise NotImplementedError

    registry = ModelRegistry()

    for model_id, provider in (
        ("indictrans2", "local_indictrans2"),
        ("qwen", "local_qwen"),
        ("nllb", "local_nllb"),
    ):
        registry.register(
            ModelDescriptor(
                model_id=model_id,
                model_name=model_id,
                provider=provider,
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )

    registry.register_translation_route(
        LanguagePairRoute(
            source_language="ur",
            target_language="en",
            primary="indictrans2",
            secondary="qwen",
            fallback="nllb",
        )
    )

    router = ModelRouter("translation")
    router.register(
        "local_indictrans2",
        TranslationEngineStub(
            "local_indictrans2",
            True,
        ),
    )
    router.register(
        "local_qwen",
        TranslationEngineStub(
            "local_qwen",
            True,
        ),
    )
    router.register(
        "local_nllb",
        TranslationEngineStub(
            "local_nllb",
            False,
        ),
    )

    test_asr_router = ModelRouter("asr")
    test_asr_router.register(
        "asr",
        LocalASREngine(
            "asr",
            lambda request: "speech",
        ),
    )

    test_voice_router = ModelRouter("voice")
    test_voice_router.register(
        "voice",
        LocalVoiceEngine(
            "voice",
            lambda request: b"audio",
        ),
    )

    pipeline = PipelineCoordinator(
        settings=settings(),
        asr_router=test_asr_router,
        translation_router=router,
        voice_router=test_voice_router,
        translation_route_selector=(
            TranslationRouteSelector(registry)
        ),
    )

    result = await pipeline._translate(
        TextRequest(
            context=RequestContext(
                session_id="session-1",
                participant_id="participant-1",
                sequence=1,
                source_language="ur",
                target_language="en",
                trace_id="trace-1",
            ),
            text="السلام علیکم",
        ),
        CancellationToken(
            PipelineKey(
                session_id="session-1",
                participant_id="patient-1",
                direction="patient-to-doctor",
            ),
            1,
        ),
    )

    assert result.text == "Hello"
    assert result.provider == "local_nllb"
    assert calls == [
        "local_indictrans2",
        "local_qwen",
        "local_nllb",
    ]


@pytest.mark.asyncio
async def test_production_translation_routing_uses_ranked_models():
    from interpreter.model_registry import (
        CommercialUseStatus,
        ModelDescriptor,
        ModelRegistry,
        ModelTask,
        TranslationRouteSelector,
    )

    calls = []

    class TranslationEngineStub:
        def __init__(self, provider_name, should_fail):
            self._provider_name = provider_name
            self.should_fail = should_fail

        @property
        def provider_name(self):
            return self._provider_name

        async def translate(self, request):
            calls.append(self.provider_name)

            if self.should_fail:
                raise RuntimeError(
                    f"{self.provider_name} failed"
                )

            return TranslationResult(
                provider=self.provider_name,
                elapsed_ms=1,
                text="Hello",
                source_language=request.context.source_language,
                target_language=request.context.target_language,
            )

        async def health(self):
            raise NotImplementedError

    registry = ModelRegistry()

    for model_id, provider, priority in (
        ("primary", "production_primary", 10),
        ("secondary", "production_secondary", 20),
        ("fallback", "production_fallback", 30),
    ):
        registry.register(
            ModelDescriptor(
                model_id=model_id,
                model_name=model_id,
                provider=provider,
                model_version="test",
                task=ModelTask.TRANSLATION,
                supported_languages=("ur", "en"),
                verified_languages=("ur", "en"),
                commercial_use_status=CommercialUseStatus.APPROVED,
                fallback_priority=priority,
            )
        )

    router = ModelRouter("translation")

    for provider, should_fail in (
        ("production_primary", True),
        ("production_secondary", True),
        ("production_fallback", False),
    ):
        router.register(
            provider,
            TranslationEngineStub(provider, should_fail),
        )

    pipeline = PipelineCoordinator(
        settings=settings(),
        asr_router=ModelRouter("asr"),
        translation_router=router,
        voice_router=ModelRouter("voice"),
        translation_route_selector=TranslationRouteSelector(registry),
        translation_routing_mode="production",
    )

    result = await pipeline._translate(
        TextRequest(
            context=context(),
            text="السلام علیکم",
        ),
        CancellationToken(
            PipelineKey(
                session_id="session-1",
                participant_id="patient-1",
                direction="patient-to-doctor",
            ),
            1,
        ),
    )

    assert result.provider == "production_fallback"
    assert calls == [
        "production_primary",
        "production_secondary",
        "production_fallback",
    ]
