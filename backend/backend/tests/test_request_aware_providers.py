from __future__ import annotations

import unittest

from interpreter.contracts import (
    AudioRequest,
    RequestContext,
    TextRequest,
)
from interpreter.languages import UnsupportedLanguage
from interpreter.providers.request_aware import (
    BackendAudio,
    BackendSpeech,
    InferenceBackendError,
    RequestAwareASREngine,
    RequestAwareTranslationEngine,
    RoutedVoiceEngine,
    build_asr_initial_prompt,
    build_request_aware_catalog,
)


def context(source="ur", target="en"):
    return RequestContext(
        session_id="consultation-1",
        participant_id="patient-1",
        sequence=1,
        source_language=source,
        target_language=target,
        trace_id="trace-1",
    )


class RequestAwareProviderTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_asr_uses_request_source_language(self):
        calls = []

        def backend(**kwargs):
            calls.append(kwargs)
            return BackendSpeech(
                text="میرا نام شعیب ہے",
                detected_language="ur",
                confidence=0.9,
            )

        engine = RequestAwareASREngine(
            "local_whisper",
            backend,
        )
        result = await engine.recognize(
            AudioRequest(
                context=context(),
                pcm=b"\x01\x00",
                sample_rate=48000,
            )
        )

        self.assertEqual(calls[0]["language"], "ur")
        self.assertEqual(result.detected_language, "ur")
        self.assertEqual(result.confidence, 0.9)
        self.assertIsNone(calls[0]["initial_prompt"])
        self.assertFalse(result.metadata["asr_prompted"])

    def test_routed_voice_closes_each_backend_once(self):
        class CloseableBackend:
            def __init__(self):
                self.closed = 0

            def close(self):
                self.closed += 1

        shared = CloseableBackend()
        other = CloseableBackend()

        engine = RoutedVoiceEngine(
            "voice",
            {
                "en": shared,
                "en:doctor": shared,
                "ur": other,
            },
        )

        engine.close()

        self.assertEqual(shared.closed, 1)
        self.assertEqual(other.closed, 1)

    async def test_asr_forwards_sanitized_urdu_vocabulary(self):
        calls = []

        def backend(**kwargs):
            calls.append(kwargs)
            return BackendSpeech(text="میرا نام شعیب ہے")

        base_context = context()
        request_context = RequestContext(
            session_id=base_context.session_id,
            participant_id=base_context.participant_id,
            sequence=base_context.sequence,
            source_language=base_context.source_language,
            target_language=base_context.target_language,
            trace_id=base_context.trace_id,
            metadata={
                "asr_vocabulary": [
                    "  شعیب   احمد  ",
                    "شعیب احمد",
                    "",
                ],
            },
        )

        engine = RequestAwareASREngine(
            "local_whisper",
            backend,
        )
        result = await engine.recognize(
            AudioRequest(
                context=request_context,
                pcm=b"\x01\x00",
                sample_rate=16000,
            )
        )

        self.assertEqual(
            calls[0]["initial_prompt"],
            "طبی مشاورت۔ اہم نام اور اصطلاحات: شعیب احمد",
        )
        self.assertTrue(result.metadata["asr_prompted"])

    def test_asr_prompt_drops_invalid_and_control_input(self):
        prompt = build_asr_initial_prompt(
            {
                "asr_vocabulary": [
                    123,
                    "",
                    "safe\x00hidden",
                    "x" * 65,
                    "سر درد",
                ],
            },
            language="ur",
        )

        self.assertEqual(
            prompt,
            "طبی مشاورت۔ اہم نام اور اصطلاحات: سر درد",
        )

    def test_asr_prompt_preserves_safe_joiners(self):
        zwnj_term = "میڈونو\u200cہیلتھ"
        zwj_term = "میڈونو\u200dہیلتھ"

        prompt = build_asr_initial_prompt(
            {
                "asr_vocabulary": [
                    zwnj_term,
                    zwj_term,
                    "unsafe\u2060term",
                ],
            },
            language="ur",
        )

        self.assertIsNotNone(prompt)
        self.assertIn(zwnj_term, prompt)
        self.assertIn(zwj_term, prompt)
        self.assertNotIn("unsafe", prompt)

    def test_asr_prompt_is_bounded(self):
        prompt = build_asr_initial_prompt(
            {
                "asr_vocabulary": [
                    f"term-{index}"
                    for index in range(100)
                ],
            },
            language="en",
        )

        self.assertIsNotNone(prompt)
        self.assertLessEqual(len(prompt), 384)
        self.assertNotIn("term-16", prompt)

    async def test_urdu_to_english_uses_nllb_codes(self):
        calls = []

        def backend(**kwargs):
            calls.append(kwargs)
            return "My name is Shoaib"

        engine = RequestAwareTranslationEngine(
            "local_nllb",
            backend,
        )
        result = await engine.translate(
            TextRequest(
                context=context("ur", "en"),
                text="میرا نام شعیب ہے",
            )
        )

        self.assertEqual(
            calls[0]["source_language"],
            "urd_Arab",
        )
        self.assertEqual(
            calls[0]["target_language"],
            "eng_Latn",
        )
        self.assertEqual(
            result.text,
            "My name is Shoaib",
        )

    async def test_urdu_to_english_can_use_indictrans2_codes(self):
        calls = []

        def backend(
            *,
            text,
            source_language,
            target_language,
        ):
            calls.append(
                (
                    text,
                    source_language,
                    target_language,
                )
            )
            return "Hello"

        engine = RequestAwareTranslationEngine(
            "local_indictrans2",
            backend,
            language_provider="indictrans2",
        )

        context = RequestContext(
            session_id="session-1",
            participant_id="participant-1",
            sequence=1,
            source_language="ur",
            target_language="en",
            trace_id="trace-1",
        )

        result = await engine.translate(
            TextRequest(
                context=context,
                text="السلام علیکم",
            )
        )

        self.assertEqual(
            calls,
            [
                (
                    "السلام علیکم",
                    "urd_Arab",
                    "eng_Latn",
                )
            ],
        )
        self.assertEqual(result.text, "Hello")
        self.assertEqual(
            result.provider,
            "local_indictrans2",
        )


    async def test_reverse_direction_is_independent(self):
        calls = []

        def backend(**kwargs):
            calls.append(kwargs)
            return "آپ کیسے ہیں؟"

        engine = RequestAwareTranslationEngine(
            "local_nllb",
            backend,
        )
        await engine.translate(
            TextRequest(
                context=context("en", "ur"),
                text="How are you?",
            )
        )

        self.assertEqual(
            calls[0]["source_language"],
            "eng_Latn",
        )
        self.assertEqual(
            calls[0]["target_language"],
            "urd_Arab",
        )

    async def test_voice_is_selected_by_target_language(self):
        used = []

        engine = RoutedVoiceEngine(
            "local_piper",
            {
                "en": lambda text: (
                    used.append(("en", text))
                    or BackendAudio(b"english-wav", 22050)
                ),
                "ur": lambda text: (
                    used.append(("ur", text))
                    or BackendAudio(b"urdu-wav", 24000)
                ),
            },
        )

        result = await engine.synthesize(
            TextRequest(
                context=context("en", "ur"),
                text="آپ کیسے ہیں؟",
            )
        )

        self.assertEqual(used, [("ur", "آپ کیسے ہیں؟")])
        self.assertEqual(result.audio, b"urdu-wav")
        self.assertEqual(result.sample_rate, 24000)

    async def test_voice_streaming_emits_typed_chunks_and_returns_final_result(self):
        emitted = []

        class StreamingBackend:
            def __call__(self, text):
                raise AssertionError(
                    "non-streaming synthesis should not be used"
                )

            def stream(self, text, emit_chunk):
                emit_chunk(
                    BackendAudio(
                        audio=b"pcm-one",
                        sample_rate=44100,
                        channels=1,
                        encoding="pcm_s16le",
                    ),
                    0,
                )
                emit_chunk(
                    BackendAudio(
                        audio=b"pcm-two",
                        sample_rate=44100,
                        channels=1,
                        encoding="pcm_s16le",
                    ),
                    1,
                )
                return BackendAudio(
                    audio=b"final-wav",
                    sample_rate=44100,
                    channels=1,
                    encoding="wav",
                    duration_ms=200,
                )

        engine = RoutedVoiceEngine(
            "local_piper",
            {"ur": StreamingBackend()},
        )

        result = await engine.synthesize_streaming(
            TextRequest(
                context=context("en", "ur"),
                text="میرا نام شعیب ہے",
            ),
            emitted.append,
        )

        self.assertEqual(len(emitted), 2)
        self.assertEqual(emitted[0].audio, b"pcm-one")
        self.assertEqual(emitted[0].chunk_index, 0)
        self.assertEqual(emitted[0].encoding, "pcm_s16le")
        self.assertEqual(emitted[0].provider, "local_piper")
        self.assertEqual(emitted[1].chunk_index, 1)

        self.assertEqual(result.audio, b"final-wav")
        self.assertEqual(result.sample_rate, 44100)
        self.assertEqual(result.encoding, "wav")
        self.assertEqual(result.duration_ms, 200)

    async def test_missing_target_voice_is_rejected(self):
        engine = RoutedVoiceEngine(
            "local_piper",
            {"en": lambda text: b"wav"},
        )

        with self.assertRaisesRegex(
            UnsupportedLanguage,
            "voice",
        ):
            await engine.synthesize(
                TextRequest(
                    context=context("en", "ur"),
                    text="test",
                )
            )

    async def test_empty_voice_audio_is_rejected(self):
        engine = RoutedVoiceEngine(
            "local_piper",
            {"en": lambda text: b""},
        )

        with self.assertRaises(
            InferenceBackendError
        ):
            await engine.synthesize(
                TextRequest(
                    context=context("ur", "en"),
                    text="test",
                )
            )

    async def test_voice_health_lists_languages(self):
        engine = RoutedVoiceEngine(
            "local_piper",
            {
                "ur": lambda text: b"ur",
                "en": lambda text: b"en",
            },
        )

        health = await engine.health()

        self.assertTrue(health.available)
        self.assertIn("en,ur", health.detail)

    async def test_catalog_uses_default_provider_names(self):
        catalog = build_request_aware_catalog(
            asr_backend=lambda **kwargs: "speech",
            translation_backend=lambda **kwargs: "text",
            voice_backends={"en": lambda text: b"wav"},
        )

        self.assertIn("local_whisper", catalog.asr)
        self.assertIn(
            "local_nllb",
            catalog.translation,
        )
        self.assertIn("local_piper", catalog.voice)


if __name__ == "__main__":
    unittest.main()


class TranslationBackendRegistrationTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_registers_multiple_translation_backends(self):
        from interpreter.providers.request_aware import (
            register_translation_backends,
        )

        catalog = build_request_aware_catalog(
            asr_backend=lambda **kwargs: "speech",
            translation_backend=lambda **kwargs: "nllb",
            voice_backends={"en": lambda text: b"wav"},
        )

        calls = []

        def indic_backend(**kwargs):
            calls.append(
                (
                    "indic",
                    kwargs["source_language"],
                    kwargs["target_language"],
                )
            )
            return "indic-result"

        def nllb_two_backend(**kwargs):
            calls.append(
                (
                    "nllb-two",
                    kwargs["source_language"],
                    kwargs["target_language"],
                )
            )
            return "nllb-result"

        register_translation_backends(
            catalog,
            {
                "local_indictrans2": (
                    indic_backend,
                    "indictrans2",
                ),
                "local_nllb_secondary": (
                    nllb_two_backend,
                    "nllb",
                ),
            },
        )

        self.assertIn(
            "local_indictrans2",
            catalog.translation,
        )
        self.assertIn(
            "local_nllb_secondary",
            catalog.translation,
        )

        indic_result = await catalog.translation[
            "local_indictrans2"
        ].translate(
            TextRequest(
                context=context("ur", "en"),
                text="السلام علیکم",
            )
        )

        nllb_result = await catalog.translation[
            "local_nllb_secondary"
        ].translate(
            TextRequest(
                context=context("ur", "en"),
                text="السلام علیکم",
            )
        )

        self.assertEqual(
            calls,
            [
                ("indic", "urd_Arab", "eng_Latn"),
                ("nllb-two", "urd_Arab", "eng_Latn"),
            ],
        )
        self.assertEqual(
            indic_result.provider,
            "local_indictrans2",
        )
        self.assertEqual(
            nllb_result.provider,
            "local_nllb_secondary",
        )
