from __future__ import annotations

import json
import unittest

from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import AudioRequest, EngineMode, RequestContext
from interpreter.factory import (
    ProviderCatalog,
    RuntimeConfigurationError,
    build_pipeline,
)
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
    RemoteASREngine,
)


def engine(
    provider,
    *,
    mode=EngineMode.LOCAL,
    endpoint=None,
    fallback=None,
):
    return EngineSettings(
        provider=provider,
        mode=mode,
        endpoint=endpoint,
        fallback_provider=fallback,
        timeout_ms=1000,
    )


def settings(
    *,
    asr=None,
    translation=None,
    voice=None,
):
    return InterpreterSettings(
        asr=asr or engine("local-asr"),
        translation=translation or engine("local-translation"),
        voice=voice or engine("local-voice"),
        redis_url="redis://127.0.0.1:6379/0",
        database_url="sqlite:///test.db",
        metrics_enabled=True,
    )


def complete_catalog():
    catalog = ProviderCatalog()
    catalog.register_asr(
        LocalASREngine("local-asr", lambda request: "Urdu speech")
    )
    catalog.register_translation(
        LocalTranslationEngine(
            "local-translation",
            lambda request: "English speech",
        )
    )
    catalog.register_voice(
        LocalVoiceEngine(
            "local-voice",
            lambda request: b"wav-audio",
        )
    )
    return catalog


class FactoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_pipeline_is_assembled(self):
        pipeline = build_pipeline(
            settings(),
            catalog=complete_catalog(),
        )

        result = await pipeline.process_audio(
            AudioRequest(
                context=RequestContext(
                    session_id="session",
                    participant_id="patient",
                    sequence=1,
                    source_language="ur",
                    target_language="en",
                    trace_id="trace",
                ),
                pcm=b"pcm",
                sample_rate=16000,
            ),
            direction="patient-to-doctor",
        )

        self.assertEqual(result.output_text, "English speech")
        self.assertEqual(result.voice.audio, b"wav-audio")

    async def test_remote_primary_is_created(self):
        pipeline = build_pipeline(
            settings(
                asr=engine(
                    "runpod-whisper",
                    mode=EngineMode.REMOTE,
                    endpoint="https://gpu.example/asr",
                )
            ),
            catalog=complete_catalog(),
            api_keys={"asr": "secret"},
        )

        remote = pipeline.asr_router.get("runpod-whisper")
        self.assertIsInstance(remote, RemoteASREngine)
        self.assertEqual(remote.endpoint, "https://gpu.example/asr")
        self.assertEqual(remote.api_key, "secret")

    async def test_missing_local_provider_fails_at_startup(self):
        with self.assertRaisesRegex(
            RuntimeConfigurationError,
            "Local ASR provider is not registered",
        ):
            build_pipeline(settings(), catalog=ProviderCatalog())

    async def test_registered_fallback_is_available(self):
        catalog = complete_catalog()
        catalog.register_asr(
            LocalASREngine(
                "backup-asr",
                lambda request: "backup",
            )
        )

        pipeline = build_pipeline(
            settings(
                asr=engine(
                    "local-asr",
                    fallback="backup-asr",
                )
            ),
            catalog=catalog,
        )

        self.assertEqual(
            pipeline.asr_router.get("backup-asr").provider_name,
            "backup-asr",
        )

    async def test_missing_fallback_fails_at_startup(self):
        with self.assertRaisesRegex(
            RuntimeConfigurationError,
            "Fallback ASR provider is not registered",
        ):
            build_pipeline(
                settings(
                    asr=engine(
                        "local-asr",
                        fallback="missing-asr",
                    )
                ),
                catalog=complete_catalog(),
            )


if __name__ == "__main__":
    unittest.main()


class FactoryMultilingualRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_factory_wires_translation_route_selector(self):
        from interpreter.model_registry import (
            LanguagePairRoute,
            ModelDescriptor,
            ModelRegistry,
            ModelTask,
            TranslationRouteSelector,
        )

        calls = []

        class FailingTranslation:
            def __init__(self, provider_name):
                self.provider_name = provider_name

            async def translate(self, request):
                calls.append(self.provider_name)
                raise RuntimeError(f"{self.provider_name} failed")

            async def health(self):
                raise NotImplementedError

        catalog = complete_catalog()

        catalog.register_translation(
            FailingTranslation("local-indictrans2")
        )
        catalog.register_translation(
            FailingTranslation("local-qwen")
        )
        catalog.register_translation(
            LocalTranslationEngine(
                "local-nllb",
                lambda request: (
                    calls.append("local-nllb")
                    or "Hello from routed translation"
                ),
            )
        )

        registry = ModelRegistry()

        for model_id, provider in (
            ("indictrans2", "local-indictrans2"),
            ("qwen", "local-qwen"),
            ("nllb", "local-nllb"),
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

        pipeline = build_pipeline(
            settings(),
            catalog=catalog,
            translation_route_selector=(
                TranslationRouteSelector(registry)
            ),
        )

        result = await pipeline.process_audio(
            AudioRequest(
                context=RequestContext(
                    session_id="session",
                    participant_id="patient",
                    sequence=1,
                    source_language="ur",
                    target_language="en",
                    trace_id="trace",
                ),
                pcm=b"pcm",
                sample_rate=16000,
            ),
            direction="patient-to-doctor",
        )

        self.assertEqual(
            result.output_text,
            "Hello from routed translation",
        )
        self.assertEqual(
            calls,
            [
                "local-indictrans2",
                "local-qwen",
                "local-nllb",
            ],
        )
        self.assertEqual(
            result.translation.provider,
            "local-nllb",
        )

    async def test_local_catalog_routes_urdu_to_indictrans2(self):
        from interpreter.model_registry import (
            LanguagePairRoute,
            ModelDescriptor,
            ModelRegistry,
            ModelTask,
            TranslationRouteSelector,
        )
        from interpreter.providers.local_catalog import (
            LocalModelSettings,
            build_local_model_catalog,
        )

        raw = json.dumps([
            {
                "provider": "local_indictrans2_indic_en",
                "model": "ai4bharat/indictrans2-indic-en-test",
                "language_provider": "indictrans2",
                "device": "cpu",
            },
            {
                "provider": "local_nllb",
                "model": "facebook/nllb-test",
                "language_provider": "nllb",
                "device": "cpu",
            },
        ])

        local_settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        catalog = build_local_model_catalog(
            local_settings,
            validate_files=False,
        )

        calls = []

        def indictrans2_backend(
            *,
            text,
            source_language,
            target_language,
        ):
            calls.append(
                (
                    "local_indictrans2_indic_en",
                    source_language,
                    target_language,
                )
            )
            return "Hello from IndicTrans2"

        def nllb_backend(
            *,
            text,
            source_language,
            target_language,
        ):
            calls.append(
                (
                    "local_nllb",
                    source_language,
                    target_language,
                )
            )
            return "Hello from NLLB"

        catalog.translation[
            "local_indictrans2_indic_en"
        ].backend = indictrans2_backend

        catalog.translation[
            "local_nllb"
        ].backend = nllb_backend

        base = complete_catalog()
        catalog.register_asr(base.asr["local-asr"])
        catalog.register_voice(base.voice["local-voice"])

        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="indictrans2_indic_en",
                model_name="indictrans2-indic-en-test",
                provider="local_indictrans2_indic_en",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )
        registry.register(
            ModelDescriptor(
                model_id="nllb",
                model_name="nllb-test",
                provider="local_nllb",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )

        registry.register_translation_route(
            LanguagePairRoute(
                source_language="ur",
                target_language="en",
                primary="indictrans2_indic_en",
                fallback="nllb",
            )
        )

        pipeline = build_pipeline(
            settings(
                translation=engine(
                    "local_indictrans2_indic_en"
                )
            ),
            catalog=catalog,
            translation_route_selector=(
                TranslationRouteSelector(registry)
            ),
        )

        result = await pipeline.process_audio(
            AudioRequest(
                context=RequestContext(
                    session_id="session",
                    participant_id="patient",
                    sequence=1,
                    source_language="ur",
                    target_language="en",
                    trace_id="trace",
                ),
                pcm=b"pcm",
                sample_rate=16000,
            ),
            direction="patient-to-doctor",
        )

        self.assertEqual(
            result.output_text,
            "Hello from IndicTrans2",
        )
        self.assertEqual(
            calls,
            [
                (
                    "local_indictrans2_indic_en",
                    "urd_Arab",
                    "eng_Latn",
                )
            ],
        )


    async def test_local_catalog_routes_english_to_urdu_indictrans2(self):
        from interpreter.model_registry import (
            LanguagePairRoute,
            ModelDescriptor,
            ModelRegistry,
            ModelTask,
            TranslationRouteSelector,
        )
        from interpreter.providers.local_catalog import (
            LocalModelSettings,
            build_local_model_catalog,
        )

        raw = json.dumps([
            {
                "provider": "local_indictrans2_indic_en",
                "model": "ai4bharat/indictrans2-indic-en-test",
                "language_provider": "indictrans2",
                "device": "cpu",
            },
            {
                "provider": "local_indictrans2_en_indic",
                "model": "ai4bharat/indictrans2-en-indic-test",
                "language_provider": "indictrans2",
                "device": "cpu",
            },
            {
                "provider": "local_nllb",
                "model": "facebook/nllb-test",
                "language_provider": "nllb",
                "device": "cpu",
            },
        ])

        local_settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        catalog = build_local_model_catalog(
            local_settings,
            validate_files=False,
        )

        calls = []

        def indic_en_backend(
            *,
            text,
            source_language,
            target_language,
        ):
            calls.append(
                (
                    "local_indictrans2_indic_en",
                    source_language,
                    target_language,
                )
            )
            return "Hello"

        def en_indic_backend(
            *,
            text,
            source_language,
            target_language,
        ):
            calls.append(
                (
                    "local_indictrans2_en_indic",
                    source_language,
                    target_language,
                )
            )
            return "میرا نام شعیب ہے"

        def nllb_backend(
            *,
            text,
            source_language,
            target_language,
        ):
            calls.append(
                (
                    "local_nllb",
                    source_language,
                    target_language,
                )
            )
            return "NLLB fallback"

        catalog.translation[
            "local_indictrans2_indic_en"
        ].backend = indic_en_backend

        catalog.translation[
            "local_indictrans2_en_indic"
        ].backend = en_indic_backend

        catalog.translation[
            "local_nllb"
        ].backend = nllb_backend

        base = complete_catalog()
        catalog.register_asr(base.asr["local-asr"])
        catalog.register_voice(base.voice["local-voice"])

        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="indictrans2_indic_en",
                model_name="indictrans2-indic-en-test",
                provider="local_indictrans2_indic_en",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )
        registry.register(
            ModelDescriptor(
                model_id="indictrans2_en_indic",
                model_name="indictrans2-en-indic-test",
                provider="local_indictrans2_en_indic",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )
        registry.register(
            ModelDescriptor(
                model_id="nllb",
                model_name="nllb-test",
                provider="local_nllb",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )

        registry.register_translation_route(
            LanguagePairRoute(
                source_language="en",
                target_language="ur",
                primary="indictrans2_en_indic",
                fallback="nllb",
            )
        )

        pipeline = build_pipeline(
            settings(
                translation=engine(
                    "local_indictrans2_en_indic"
                )
            ),
            catalog=catalog,
            translation_route_selector=(
                TranslationRouteSelector(registry)
            ),
        )

        result = await pipeline.process_audio(
            AudioRequest(
                context=RequestContext(
                    session_id="session",
                    participant_id="doctor",
                    sequence=1,
                    source_language="en",
                    target_language="ur",
                    trace_id="trace",
                ),
                pcm=b"pcm",
                sample_rate=16000,
            ),
            direction="doctor-to-patient",
        )

        self.assertEqual(
            result.output_text,
            "میرا نام شعیب ہے",
        )
        self.assertEqual(
            calls,
            [
                (
                    "local_indictrans2_en_indic",
                    "eng_Latn",
                    "urd_Arab",
                )
            ],
        )

    async def test_factory_forwards_production_translation_routing_mode(self):
        pipeline = build_pipeline(
            settings(),
            catalog=complete_catalog(),
            translation_routing_mode="production",
        )

        self.assertEqual(
            pipeline.translation_routing_mode,
            "production",
        )
