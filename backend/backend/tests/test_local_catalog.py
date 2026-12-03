from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from interpreter.model_registry import (
    CommercialUseStatus,
    ModelRegistry,
    ModelTask,
    TranslationRouteSelector,
)
from interpreter.providers.model_backends import (
    LazyFasterWhisperBackend,
    LazyWhisperBackend,
    ParlerSubprocessSynthesizer,
)
from interpreter.providers.local_catalog import (
    LocalModelConfigurationError,
    LocalModelSettings,
    TranslationModelSettings,
    build_local_model_catalog,
    build_translation_model_registry,
    validate_local_model_files,
)


class LocalCatalogTests(unittest.TestCase):
    def test_legacy_single_voice_environment(self):
        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "PIPER_CONFIG": "/models/en.json",
            "TTS_LENGTH_SCALE": "1.25",
        })

        self.assertEqual(len(settings.voices), 1)
        self.assertEqual(
            settings.voices[0].language,
            "en",
        )
        self.assertEqual(
            settings.whisper_model,
            "large-v3",
        )

    def test_multilingual_voice_json(self):
        raw = json.dumps({
            "en": {
                "model": "/models/en.onnx",
                "length_scale": 1.2,
            },
            "ur": {
                "model": "/models/ur.onnx",
                "use_cuda": False,
            },
        })

        settings = LocalModelSettings.from_env({
            "MEDUNO_PIPER_VOICES_JSON": raw,
        })

        self.assertEqual(
            {voice.language for voice in settings.voices},
            {"en", "ur"},
        )

    def test_parler_voice_environment_is_parsed_alongside_piper(self):
        raw = json.dumps({
            "ur": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": (
                    "/home/meduno/venvs/meduno-parler-tts/bin/python"
                ),
                "description": "Synthetic Pakistani Urdu test voice",
            },
        })

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_PARLER_VOICES_JSON": raw,
        })

        self.assertEqual(len(settings.parler_voices), 1)

        voice = settings.parler_voices[0]
        self.assertEqual(voice.language, "ur")
        self.assertEqual(
            voice.model_name,
            "ai4bharat/indic-parler-tts",
        )
        self.assertEqual(
            voice.python_executable,
            "/home/meduno/venvs/meduno-parler-tts/bin/python",
        )

    def test_invalid_voice_json_is_rejected(self):
        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "invalid JSON",
        ):
            LocalModelSettings.from_env({
                "MEDUNO_PIPER_VOICES_JSON": "{bad",
            })

    def test_missing_voice_configuration_is_rejected(self):
        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "Local voice mode",
        ):
            LocalModelSettings.from_env({})

    def test_missing_model_file_is_reported(self):
        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/missing/en.onnx",
        })

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "Missing Piper files",
        ):
            validate_local_model_files(settings)

    def test_existing_voice_files_pass_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "voice.onnx"
            config = Path(folder) / "voice.onnx.json"
            model.write_bytes(b"model")
            config.write_text("{}")

            settings = LocalModelSettings.from_env({
                "PIPER_MODEL": str(model),
                "PIPER_CONFIG": str(config),
            })

            validate_local_model_files(settings)

    def test_parler_voice_device_defaults_to_cpu_and_can_be_configured(self):
        default_raw = json.dumps({
            "ur": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": "/venvs/parler/bin/python",
            },
        })

        default_settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_PARLER_VOICES_JSON": default_raw,
        })

        self.assertEqual(
            default_settings.parler_voices[0].device,
            "cpu",
        )

        cuda_raw = json.dumps({
            "ur": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": "/venvs/parler/bin/python",
                "device": "cuda",
            },
        })

        cuda_settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_PARLER_VOICES_JSON": cuda_raw,
        })

        self.assertEqual(
            cuda_settings.parler_voices[0].device,
            "cuda",
        )

    def test_catalog_build_registers_parler_voice_alongside_piper(self):
        parler_raw = json.dumps({
            "ur": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": (
                    "/home/meduno/venvs/meduno-parler-tts/bin/python"
                ),
                "description": "Synthetic Pakistani Urdu test voice",
            },
        })

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_PARLER_VOICES_JSON": parler_raw,
        })

        catalog = build_local_model_catalog(
            settings,
            validate_files=False,
        )

        voice = catalog.voice["local_piper"]

        self.assertEqual(
            set(voice.voices),
            {"en", "ur"},
        )
        self.assertFalse(voice.voices["en"].loaded)
        self.assertFalse(voice.voices["ur"].loaded)

    def test_catalog_wires_parler_subprocess_synthesizer(self):
        parler_raw = json.dumps({
            "ur": {
                "model": "ai4bharat/indic-parler-tts",
                "python_executable": "/venvs/parler/bin/python",
                "description": "Natural Pakistani Urdu voice",
                "device": "cuda",
                "response_timeout_seconds": 45,
            },
        })

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_PARLER_VOICES_JSON": parler_raw,
        })

        catalog = build_local_model_catalog(
            settings,
            validate_files=False,
        )

        backend = catalog.voice["local_piper"].voices["ur"]
        synthesizer = backend.synthesizer.get()

        self.assertIsInstance(
            synthesizer,
            ParlerSubprocessSynthesizer,
        )
        self.assertEqual(
            synthesizer.python_executable,
            "/venvs/parler/bin/python",
        )
        self.assertEqual(
            synthesizer.description,
            "Natural Pakistani Urdu voice",
        )
        self.assertEqual(
            synthesizer.device,
            "cuda",
        )
        self.assertEqual(
            synthesizer.response_timeout_seconds,
            45.0,
        )

    def test_catalog_build_does_not_load_heavy_models(self):
        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
        })

        catalog = build_local_model_catalog(
            settings,
            validate_files=False,
        )

        asr = catalog.asr["local_whisper"]
        translation = catalog.translation[
            "local_nllb"
        ]
        voice = catalog.voice["local_piper"]

        self.assertFalse(asr.backend.loaded)
        self.assertFalse(translation.backend.loaded)
        self.assertFalse(
            voice.voices["en"].loaded
        )

    def test_invalid_translation_tuning_is_rejected(self):
        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "MAX_NEW_TOKENS",
        ):
            LocalModelSettings.from_env({
                "PIPER_MODEL": "/models/en.onnx",
                "MEDUNO_LOCAL_TRANSLATION_MAX_NEW_TOKENS": "0",
            })


if __name__ == "__main__":
    unittest.main()


_PIPER_VOICES_JSON = json.dumps(
    {"ur": {"model": "/models/ur.onnx"}},
)


class LocalAsrProviderSelectionTests(unittest.TestCase):
    """The two engines run the same weights, so only the runtime moves."""

    def _settings(self, **overrides):
        return LocalModelSettings(
            whisper_model="large-v3",
            whisper_device="cuda",
            whisper_cache=None,
            translation_model="facebook/nllb-200-distilled-600M",
            translation_device="cuda",
            translation_max_new_tokens=64,
            translation_num_beams=1,
            voices=(),
            translation_models=(
                TranslationModelSettings(
                    provider="local_nllb",
                    model=(
                        "facebook/nllb-200-distilled-600M"
                    ),
                    language_provider="nllb",
                    device="cuda",
                    max_new_tokens=64,
                    num_beams=1,
                ),
            ),
            **overrides,
        )

    def test_default_provider_keeps_the_pytorch_engine(self):
        catalog = build_local_model_catalog(
            self._settings(),
            validate_files=False,
        )

        self.assertIn("local_whisper", catalog.asr)
        self.assertIsInstance(
            catalog.asr["local_whisper"].backend,
            LazyWhisperBackend,
        )

    def test_faster_whisper_provider_selects_ctranslate2(self):
        catalog = build_local_model_catalog(
            self._settings(
                asr_provider="local_faster_whisper",
                whisper_compute_type="int8_float16",
            ),
            validate_files=False,
        )

        self.assertIn("local_faster_whisper", catalog.asr)
        backend = catalog.asr["local_faster_whisper"].backend
        self.assertIsInstance(
            backend,
            LazyFasterWhisperBackend,
        )
        # Same weights, same device: only the runtime differs.
        self.assertEqual(backend.model_name, "large-v3")
        self.assertEqual(backend.device, "cuda")
        self.assertEqual(
            backend.compute_type,
            "int8_float16",
        )

    def test_unknown_asr_provider_is_rejected(self):
        with self.assertRaises(LocalModelConfigurationError):
            LocalModelSettings.from_env(
                {
                    "MEDUNO_ASR_PROVIDER": "local_vosk",
                    "MEDUNO_PIPER_VOICES_JSON": _PIPER_VOICES_JSON,
                },
            )

    def test_provider_and_compute_type_read_from_environment(self):
        settings = LocalModelSettings.from_env(
            {
                "MEDUNO_ASR_PROVIDER": "local_faster_whisper",
                "MEDUNO_LOCAL_WHISPER_COMPUTE_TYPE": "float16",
                "MEDUNO_PIPER_VOICES_JSON": _PIPER_VOICES_JSON,
            },
        )

        self.assertEqual(
            settings.asr_provider,
            "local_faster_whisper",
        )
        self.assertEqual(
            settings.whisper_compute_type,
            "float16",
        )


class LocalTranslationModelConfigTests(unittest.TestCase):
    def test_multilingual_translation_models_json(self):
        raw = json.dumps([
            {
                "provider": "local_nllb",
                "model": "facebook/nllb-200-distilled-600M",
                "language_provider": "nllb",
                "device": "cpu",
            },
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "language_provider": "indictrans2",
                "device": "cuda",
                "max_new_tokens": 96,
                "num_beams": 2,
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        self.assertEqual(
            len(settings.translation_models),
            2,
        )

        nllb, indic = settings.translation_models

        self.assertEqual(
            nllb.provider,
            "local_nllb",
        )
        self.assertEqual(
            nllb.language_provider,
            "nllb",
        )

        self.assertEqual(
            indic.provider,
            "local_indictrans2",
        )
        self.assertEqual(
            indic.language_provider,
            "indictrans2",
        )
        self.assertEqual(
            indic.device,
            "cuda",
        )
        self.assertEqual(
            indic.max_new_tokens,
            96,
        )
        self.assertEqual(
            indic.num_beams,
            2,
        )

    def test_translation_model_routing_metadata_is_loaded(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "model_version": "test-v1",
                "language_provider": "indictrans2",
                "supported_languages": ["ur", "en"],
                "verified_languages": ["ur", "en"],
                "license": "MIT",
                "commercial_use_status": "approved",
                "fallback_priority": 10,
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        model = settings.translation_models[0]

        self.assertEqual(model.model_version, "test-v1")
        self.assertEqual(
            model.supported_languages,
            ("ur", "en"),
        )
        self.assertEqual(
            model.verified_languages,
            ("ur", "en"),
        )
        self.assertEqual(model.license, "MIT")
        self.assertEqual(
            model.commercial_use_status,
            "approved",
        )
        self.assertEqual(model.fallback_priority, 10)

    def test_translation_model_directional_pairs_are_loaded(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2_en_indic",
                "model": "ai4bharat/indictrans2-en-indic-test",
                "language_provider": "indictrans2",
                "supported_languages": ["en", "ur"],
                "supported_language_pairs": [["en", "ur"]],
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        model = settings.translation_models[0]

        self.assertEqual(
            model.supported_language_pairs,
            (("en", "ur"),),
        )

    def test_invalid_commercial_use_status_is_rejected(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "language_provider": "indictrans2",
                "commercial_use_status": "aproved",
            },
        ])

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "commercial_use_status",
        ):
            LocalModelSettings.from_env({
                "PIPER_MODEL": "/models/en.onnx",
                "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
            })

    def test_invalid_fallback_priority_is_rejected(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "language_provider": "indictrans2",
                "fallback_priority": "high",
            },
        ])

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "fallback_priority",
        ):
            LocalModelSettings.from_env({
                "PIPER_MODEL": "/models/en.onnx",
                "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
            })

    def test_invalid_supported_languages_is_rejected(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "language_provider": "indictrans2",
                "supported_languages": "ur",
            },
        ])

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "supported_languages",
        ):
            LocalModelSettings.from_env({
                "PIPER_MODEL": "/models/en.onnx",
                "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
            })

    def test_invalid_verified_languages_is_rejected(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "language_provider": "indictrans2",
                "verified_languages": "ur",
            },
        ])

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "verified_languages",
        ):
            LocalModelSettings.from_env({
                "PIPER_MODEL": "/models/en.onnx",
                "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
            })

    def test_duplicate_translation_provider_is_rejected(self):
        raw = json.dumps([
            {
                "provider": "local_nllb",
                "model": "model-a",
                "language_provider": "nllb",
            },
            {
                "provider": "local_nllb",
                "model": "model-b",
                "language_provider": "nllb",
            },
        ])

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "Duplicate translation provider",
        ):
            LocalModelSettings.from_env({
                "PIPER_MODEL": "/models/en.onnx",
                "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
            })


class TranslationModelRegistryBuilderTests(unittest.TestCase):
    def test_local_translation_models_build_registry(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "model_version": "test-v1",
                "language_provider": "indictrans2",
                "supported_languages": ["ur", "en"],
                "verified_languages": ["ur", "en"],
                "license": "MIT",
                "commercial_use_status": "approved",
                "fallback_priority": 10,
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        registry = build_translation_model_registry(settings)

        models = registry.translation_models_for_pair("ur", "en")

        self.assertEqual(len(models), 1)
        self.assertEqual(
            models[0].provider,
            "local_indictrans2",
        )
        self.assertEqual(
            models[0].model_version,
            "test-v1",
        )
        self.assertEqual(
            models[0].task,
            ModelTask.TRANSLATION,
        )
        self.assertEqual(
            models[0].commercial_use_status,
            CommercialUseStatus.APPROVED,
        )


    def test_registry_preserves_directional_language_pairs(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2_en_indic",
                "model": "ai4bharat/indictrans2-en-indic-test",
                "language_provider": "indictrans2",
                "supported_languages": ["en", "ur"],
                "supported_language_pairs": [["en", "ur"]],
                "verified_languages": ["en", "ur"],
                "commercial_use_status": "approved",
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        registry = build_translation_model_registry(settings)

        en_to_ur = registry.translation_models_for_pair("en", "ur")
        ur_to_en = registry.translation_models_for_pair("ur", "en")

        self.assertEqual(len(en_to_ur), 1)
        self.assertEqual(
            en_to_ur[0].supported_language_pairs,
            (("en", "ur"),),
        )
        self.assertEqual(ur_to_en, ())

    def test_registry_builds_configured_routes_from_directional_pairs(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2_indic_en",
                "model": "ai4bharat/indictrans2-indic-en-test",
                "language_provider": "indictrans2",
                "supported_languages": ["ur", "en"],
                "supported_language_pairs": [["ur", "en"]],
                "commercial_use_status": "review_required",
                "fallback_priority": 10,
            },
            {
                "provider": "local_indictrans2_en_indic",
                "model": "ai4bharat/indictrans2-en-indic-test",
                "language_provider": "indictrans2",
                "supported_languages": ["en", "ur"],
                "supported_language_pairs": [["en", "ur"]],
                "commercial_use_status": "review_required",
                "fallback_priority": 10,
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        registry = build_translation_model_registry(settings)
        selector = TranslationRouteSelector(registry)

        self.assertEqual(
            selector.select("ur", "en").primary,
            "local_indictrans2_indic_en",
        )
        self.assertEqual(
            selector.select("en", "ur").primary,
            "local_indictrans2_en_indic",
        )

    def test_registry_build_supports_production_selection(self):
        raw = json.dumps([
            {
                "provider": "local_nllb",
                "model": "facebook/nllb-200-distilled-600M",
                "model_version": "600m",
                "language_provider": "nllb",
                "supported_languages": ["ur", "en"],
                "verified_languages": [],
                "license": "MIT",
                "commercial_use_status": "approved",
                "fallback_priority": 30,
            },
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "model_version": "test-v1",
                "language_provider": "indictrans2",
                "supported_languages": ["ur", "en"],
                "verified_languages": ["ur", "en"],
                "license": "MIT",
                "commercial_use_status": "approved",
                "fallback_priority": 10,
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        registry = build_translation_model_registry(settings)

        selector = TranslationRouteSelector(registry)
        selection = selector.select_production("ur", "en")

        self.assertEqual(
            selection.primary,
            "local_indictrans2",
        )
        self.assertEqual(
            selection.secondary,
            "local_nllb",
        )
        self.assertIsNone(selection.fallback)


class LocalTranslationBackendSupportTests(unittest.TestCase):
    def test_indictrans2_backend_is_registered_lazily(self):
        raw = json.dumps([
            {
                "provider": "local_indictrans2",
                "model": "ai4bharat/indictrans2-test",
                "language_provider": "indictrans2",
                "device": "cpu",
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        catalog = build_local_model_catalog(
            settings,
            validate_files=False,
        )

        translation = catalog.translation[
            "local_indictrans2"
        ]

        self.assertEqual(
            translation.language_provider,
            "indictrans2",
        )
        self.assertFalse(translation.backend.loaded)

    def test_unknown_translation_backend_is_rejected(self):
        raw = json.dumps([
            {
                "provider": "local_qwen",
                "model": "qwen-test",
                "language_provider": "qwen",
                "device": "cpu",
            },
        ])

        settings = LocalModelSettings.from_env({
            "PIPER_MODEL": "/models/en.onnx",
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON": raw,
        })

        with self.assertRaisesRegex(
            LocalModelConfigurationError,
            "unsupported language provider qwen",
        ):
            build_local_model_catalog(
                settings,
                validate_files=False,
            )
