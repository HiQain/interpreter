from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from interpreter.contracts import (
    AudioRequest,
    EngineHealth,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceResult,
)
from interpreter.factory import ProviderCatalog
from interpreter.warmup import (
    WarmupCoordinator,
    WarmupLanguagePair,
)


class RecordingASREngine:
    def __init__(self, provider: str = "local_whisper", error=None):
        self._provider = provider
        self.error = error
        self.requests: list[AudioRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider

    async def recognize(self, request: AudioRequest) -> SpeechResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return SpeechResult(
            provider=self._provider,
            elapsed_ms=1,
            text="",
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(provider=self._provider, available=True)


class RecordingTranslationEngine:
    def __init__(self, provider: str = "local_nllb", error=None):
        self._provider = provider
        self.error = error
        self.requests: list[TextRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider

    async def translate(self, request: TextRequest) -> TranslationResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return TranslationResult(
            provider=self._provider,
            elapsed_ms=1,
            text="ok",
            source_language=request.context.source_language,
            target_language=request.context.target_language,
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(provider=self._provider, available=True)


class RecordingVoiceEngine:
    def __init__(self, provider: str = "local_piper", error=None):
        self._provider = provider
        self.error = error
        self.requests: list[TextRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider

    async def synthesize(self, request: TextRequest) -> VoiceResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return VoiceResult(
            provider=self._provider,
            elapsed_ms=1,
            audio=b"\x00\x00",
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(provider=self._provider, available=True)


def build_catalog(asr=None, translation=None, voice=None):
    catalog = ProviderCatalog()
    catalog.register_asr(asr or RecordingASREngine())
    catalog.register_translation(
        translation or RecordingTranslationEngine()
    )
    catalog.register_voice(voice or RecordingVoiceEngine())
    return catalog


class WarmupCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_warms_every_stage_for_each_language_pair(self):
        asr = RecordingASREngine()
        translation = RecordingTranslationEngine()
        voice = RecordingVoiceEngine()
        coordinator = WarmupCoordinator(
            catalog=build_catalog(asr, translation, voice),
            pairs=(
                WarmupLanguagePair(source="ur", target="en"),
                WarmupLanguagePair(source="en", target="ur"),
            ),
        )

        report = await coordinator.run()

        self.assertTrue(report.ok)
        self.assertTrue(coordinator.completed)

        # ASR is language-directed, so it warms once per source language.
        self.assertEqual(
            [
                request.context.source_language
                for request in asr.requests
            ],
            ["ur", "en"],
        )
        self.assertEqual(
            [
                (
                    request.context.source_language,
                    request.context.target_language,
                )
                for request in translation.requests
            ],
            [("ur", "en"), ("en", "ur")],
        )
        # Voice is target-directed, so it warms once per target language.
        self.assertEqual(
            [
                request.context.target_language
                for request in voice.requests
            ],
            ["en", "ur"],
        )

    async def test_warmup_sends_real_audio_to_asr(self):
        asr = RecordingASREngine()
        coordinator = WarmupCoordinator(
            catalog=build_catalog(asr=asr),
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        await coordinator.run()

        request = asr.requests[0]
        self.assertGreater(len(request.pcm), 0)
        self.assertEqual(request.encoding, "pcm_s16le")
        self.assertEqual(request.sample_rate, 16000)
        self.assertEqual(request.channels, 1)
        self.assertEqual(len(request.pcm) % 2, 0)

    async def test_warmup_sends_non_empty_text_to_translation_and_voice(self):
        translation = RecordingTranslationEngine()
        voice = RecordingVoiceEngine()
        coordinator = WarmupCoordinator(
            catalog=build_catalog(
                translation=translation,
                voice=voice,
            ),
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        await coordinator.run()

        self.assertTrue(translation.requests[0].text.strip())
        self.assertTrue(voice.requests[0].text.strip())

    async def test_stage_failure_is_reported_without_raising(self):
        voice = RecordingVoiceEngine(
            error=RuntimeError("no voice model")
        )
        coordinator = WarmupCoordinator(
            catalog=build_catalog(voice=voice),
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        report = await coordinator.run()

        self.assertFalse(report.ok)
        self.assertTrue(coordinator.completed)

        failures = [
            result for result in report.results if not result.ok
        ]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].stage, "voice")
        self.assertIn("no voice model", failures[0].detail)

    async def test_one_stage_failure_does_not_block_other_stages(self):
        asr = RecordingASREngine(error=RuntimeError("asr down"))
        translation = RecordingTranslationEngine()
        voice = RecordingVoiceEngine()
        coordinator = WarmupCoordinator(
            catalog=build_catalog(asr, translation, voice),
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        report = await coordinator.run()

        self.assertFalse(report.ok)
        self.assertEqual(len(translation.requests), 1)
        self.assertEqual(len(voice.requests), 1)

    async def test_run_is_idempotent(self):
        asr = RecordingASREngine()
        coordinator = WarmupCoordinator(
            catalog=build_catalog(asr=asr),
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        first = await coordinator.run()
        second = await coordinator.run()

        self.assertEqual(len(asr.requests), 1)
        self.assertIs(first, second)

    async def test_report_records_stage_provider_and_timing(self):
        coordinator = WarmupCoordinator(
            catalog=build_catalog(),
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        report = await coordinator.run()

        stages = {result.stage for result in report.results}
        self.assertEqual(stages, {"asr", "translation", "voice"})
        for result in report.results:
            self.assertGreaterEqual(result.elapsed_ms, 0)
            self.assertTrue(result.provider)
        self.assertGreaterEqual(report.elapsed_ms, 0)

    async def test_missing_stage_provider_is_reported_not_raised(self):
        catalog = ProviderCatalog()
        catalog.register_asr(RecordingASREngine())
        coordinator = WarmupCoordinator(
            catalog=catalog,
            pairs=(WarmupLanguagePair(source="ur", target="en"),),
        )

        report = await coordinator.run()

        self.assertFalse(report.ok)
        missing = {
            result.stage
            for result in report.results
            if not result.ok
        }
        self.assertEqual(missing, {"translation", "voice"})

    async def test_language_pair_rejects_blank_codes(self):
        with self.assertRaises(ValueError):
            WarmupLanguagePair(source=" ", target="en")
        with self.assertRaises(ValueError):
            WarmupLanguagePair(source="ur", target="")

    async def test_pairs_are_required(self):
        with self.assertRaises(ValueError):
            WarmupCoordinator(catalog=build_catalog(), pairs=())


if __name__ == "__main__":
    unittest.main()


class WarmupSettingsTests(unittest.TestCase):
    def test_defaults_to_both_urdu_english_directions(self):
        from interpreter.config import InterpreterSettings

        with patch.dict(os.environ, {}, clear=True):
            settings = InterpreterSettings.from_env()

        self.assertTrue(settings.warmup_enabled)
        self.assertFalse(settings.warmup_blocking)
        self.assertEqual(
            settings.warmup_language_pairs,
            (
                WarmupLanguagePair(source="ur", target="en"),
                WarmupLanguagePair(source="en", target="ur"),
            ),
        )

    def test_pairs_can_be_configured(self):
        from interpreter.config import InterpreterSettings

        with patch.dict(
            os.environ,
            {"MEDUNO_WARMUP_LANGUAGE_PAIRS": "ur:en, en:ar"},
            clear=True,
        ):
            settings = InterpreterSettings.from_env()

        self.assertEqual(
            settings.warmup_language_pairs,
            (
                WarmupLanguagePair(source="ur", target="en"),
                WarmupLanguagePair(source="en", target="ar"),
            ),
        )

    def test_warmup_can_be_disabled(self):
        from interpreter.config import InterpreterSettings

        with patch.dict(
            os.environ,
            {"MEDUNO_WARMUP_ENABLED": "0"},
            clear=True,
        ):
            settings = InterpreterSettings.from_env()

        self.assertFalse(settings.warmup_enabled)

    def test_warmup_can_block_startup(self):
        from interpreter.config import InterpreterSettings

        with patch.dict(
            os.environ,
            {"MEDUNO_WARMUP_BLOCKING": "1"},
            clear=True,
        ):
            settings = InterpreterSettings.from_env()

        self.assertTrue(settings.warmup_blocking)

    def test_malformed_pair_is_rejected(self):
        from interpreter.config import InterpreterSettings

        with patch.dict(
            os.environ,
            {"MEDUNO_WARMUP_LANGUAGE_PAIRS": "ur-en"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                InterpreterSettings.from_env()
