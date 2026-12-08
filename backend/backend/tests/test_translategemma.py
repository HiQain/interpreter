from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import EngineMode, RequestContext, TextRequest
from interpreter.factory import build_pipeline
from interpreter.handlers import PipelineEventHandler
from interpreter.languages import (
    UnsupportedLanguage,
    default_language_registry,
)
from interpreter.providers.local_catalog import (
    LocalModelSettings,
    build_local_model_catalog,
)
from interpreter.providers.model_backends import (
    LazyNLLBBackend,
    LazyTranslateGemmaBackend,
    ModelInferenceError,
)


class FakeTensor(list):
    """A one-row batch that reports its shape like a tensor."""

    @property
    def shape(self):
        return (len(self), len(self[0]))


class FakeBatch(dict):
    def __init__(self, ids):
        super().__init__(input_ids=FakeTensor([ids]))
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


class FakeTokenizer:
    def __call__(self, text):
        # One token per word is enough to check the budget follows
        # the text and not the chat template around it.
        return {"input_ids": list(range(len(text.split())))}


class FakeProcessor:
    def __init__(self, prompt_length=40):
        self.prompt_length = prompt_length
        self.messages = []
        self.decoded = []
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, **options):
        self.messages.append((messages, options))
        return FakeBatch(list(range(self.prompt_length)))

    def decode(self, tokens, skip_special_tokens=False):
        self.decoded.append((list(tokens), skip_special_tokens))
        return "  My name is Shoaib  "


class FakeModel:
    def __init__(self, new_tokens=(901, 902, 903)):
        self.new_tokens = list(new_tokens)
        self.calls = []

    def generate(self, **options):
        self.calls.append(options)
        prompt = list(options["input_ids"][0])
        return [prompt + self.new_tokens]


class FakeTorch:
    inference_mode = staticmethod(lambda: _NullContext())


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def gemma_backend(processor=None, model=None, loads=None):
    processor = processor or FakeProcessor()
    model = model or FakeModel()

    def loader(*args):
        if loads is not None:
            loads.append(args)
        return FakeTorch, processor, model

    backend = LazyTranslateGemmaBackend(
        model_name="google/translategemma-4b-it",
        device="cuda",
        runtime_loader=loader,
    )
    return backend, processor, model


class TranslateGemmaBackendTests(unittest.TestCase):
    def test_language_pair_goes_through_the_chat_template(self):
        backend, processor, _model = gemma_backend()

        backend(
            text="میرا نام شعیب ہے",
            source_language="ur",
            target_language="en",
        )

        messages, options = processor.messages[0]
        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": "ur",
                            "target_lang_code": "en",
                            "text": "میرا نام شعیب ہے",
                        }
                    ],
                }
            ],
        )
        self.assertTrue(options["add_generation_prompt"])
        self.assertTrue(options["return_dict"])

    def test_only_generated_tokens_are_decoded(self):
        backend, processor, _model = gemma_backend()

        result = backend(
            text="میرا نام شعیب ہے",
            source_language="ur",
            target_language="en",
        )

        self.assertEqual(result, "My name is Shoaib")
        tokens, skip_special = processor.decoded[0]
        # The prompt must not be echoed back as part of the answer.
        self.assertEqual(tokens, [901, 902, 903])
        self.assertTrue(skip_special)

    def test_generation_is_greedy_and_on_the_configured_device(self):
        processor = FakeProcessor()
        backend, _processor, model = gemma_backend(processor=processor)

        backend(text="hello", source_language="en", target_language="ur")

        self.assertFalse(model.calls[0]["do_sample"])
        self.assertEqual(model.calls[0]["num_beams"], 1)

    def test_budget_follows_the_text_not_the_template(self):
        # A 300-token template must not make a two-word turn
        # eligible for a 300-token answer.
        processor = FakeProcessor(prompt_length=300)
        backend, _processor, model = gemma_backend(processor=processor)

        backend(text="hello doctor", source_language="en", target_language="ur")

        self.assertEqual(model.calls[0]["max_new_tokens"], 64)

    def test_empty_answer_is_a_failure_so_the_fallback_runs(self):
        processor = FakeProcessor()
        processor.decode = lambda tokens, skip_special_tokens=False: "   "
        backend, _processor, _model = gemma_backend(processor=processor)

        with self.assertRaises(ModelInferenceError):
            backend(text="hello", source_language="en", target_language="ur")

    def test_empty_input_does_not_load_the_model(self):
        loads = []
        backend, _processor, _model = gemma_backend(loads=loads)

        self.assertEqual(
            backend(text="   ", source_language="en", target_language="ur"),
            "",
        )
        self.assertEqual(loads, [])
        self.assertFalse(backend.loaded)

    def test_model_is_loaded_once(self):
        loads = []
        backend, _processor, _model = gemma_backend(loads=loads)

        for _ in range(3):
            backend(text="hello", source_language="en", target_language="ur")

        self.assertEqual(
            loads,
            [("google/translategemma-4b-it", "cuda")],
        )

    def test_empty_model_name_is_rejected(self):
        with self.assertRaises(ValueError):
            LazyTranslateGemmaBackend(model_name="  ")


class TranslateGemmaLanguageTests(unittest.TestCase):
    def test_urdu_and_english_use_iso_codes(self):
        registry = default_language_registry

        self.assertEqual(
            registry.provider_code("translategemma", "ur"),
            "ur",
        )
        self.assertEqual(
            registry.provider_code("translategemma", "en"),
            "en",
        )

    def test_other_languages_are_refused_so_nllb_handles_them(self):
        with self.assertRaises(UnsupportedLanguage):
            default_language_registry.provider_code(
                "translategemma",
                "es",
            )


BASE_ENVIRONMENT = {
    "PIPER_MODEL": "/models/en.onnx",
    "MEDUNO_LOCAL_TRANSLATION_DEVICE": "cuda",
}


class TranslateGemmaCatalogTests(unittest.TestCase):
    def test_without_the_variable_only_nllb_is_registered(self):
        catalog = build_local_model_catalog(
            LocalModelSettings.from_env(dict(BASE_ENVIRONMENT)),
            validate_files=False,
        )

        self.assertEqual(sorted(catalog.translation), ["local_nllb"])

    def test_variable_registers_gemma_beside_nllb(self):
        settings = LocalModelSettings.from_env({
            **BASE_ENVIRONMENT,
            "MEDUNO_LOCAL_TRANSLATEGEMMA_MODEL": "/models/tg-4b",
        })
        catalog = build_local_model_catalog(
            settings,
            validate_files=False,
        )

        self.assertEqual(
            sorted(catalog.translation),
            ["local_nllb", "local_translategemma"],
        )

        gemma = catalog.translation["local_translategemma"]
        self.assertIsInstance(gemma.backend, LazyTranslateGemmaBackend)
        self.assertEqual(gemma.backend.model_name, "/models/tg-4b")
        self.assertEqual(gemma.backend.device, "cuda")
        self.assertEqual(gemma.language_provider, "translategemma")
        # Building the catalog must not pull 8 GB onto the GPU.
        self.assertFalse(gemma.backend.loaded)

        nllb = catalog.translation["local_nllb"]
        self.assertIsInstance(nllb.backend, LazyNLLBBackend)
        self.assertFalse(nllb.backend.loaded)

    def test_gemma_device_can_differ_from_nllb(self):
        settings = LocalModelSettings.from_env({
            **BASE_ENVIRONMENT,
            "MEDUNO_LOCAL_TRANSLATEGEMMA_MODEL": "/models/tg-4b",
            "MEDUNO_LOCAL_TRANSLATEGEMMA_DEVICE": "cuda:1",
        })

        self.assertEqual(
            [model.device for model in settings.translation_models],
            ["cuda:1", "cuda"],
        )


def interpreter_settings(*, translation_provider, fallback):
    def engine(provider, fallback_provider=None):
        return EngineSettings(
            provider=provider,
            mode=EngineMode.LOCAL,
            endpoint=None,
            fallback_provider=fallback_provider,
            timeout_ms=1000,
        )

    return InterpreterSettings(
        asr=engine("local_whisper"),
        translation=engine(translation_provider, fallback),
        voice=engine("local_piper"),
        redis_url="redis://localhost:6379/0",
        database_url="sqlite://",
        metrics_enabled=False,
    )


def text_request(source="ur", target="en", text="میرا نام شعیب ہے"):
    return TextRequest(
        context=RequestContext(
            session_id="session",
            participant_id="patient",
            sequence=1,
            source_language=source,
            target_language=target,
            trace_id="trace",
        ),
        text=text,
    )


class TranslateGemmaFallbackTests(unittest.IsolatedAsyncioTestCase):
    def _pipeline(self, gemma, nllb):
        catalog = build_local_model_catalog(
            LocalModelSettings.from_env({
                **BASE_ENVIRONMENT,
                "MEDUNO_LOCAL_TRANSLATEGEMMA_MODEL": "/models/tg-4b",
            }),
            validate_files=False,
        )
        catalog.translation["local_translategemma"].backend = gemma
        catalog.translation["local_nllb"].backend = nllb

        return build_pipeline(
            interpreter_settings(
                translation_provider="local_translategemma",
                fallback="local_nllb",
            ),
            catalog=catalog,
        )

    async def _translate(self, pipeline, request):
        settings = pipeline.settings.translation
        return await pipeline.translation_router.execute(
            primary=settings.provider,
            fallback=settings.fallback_provider,
            timeout_ms=settings.timeout_ms,
            operation=lambda engine: engine.translate(request),
        )

    async def test_gemma_translates_when_it_works(self):
        calls = []

        def gemma(**request):
            calls.append(("gemma", request))
            return "My name is Shoaib"

        def nllb(**request):
            calls.append(("nllb", request))
            return "unused"

        pipeline = self._pipeline(gemma, nllb)
        result = await self._translate(pipeline, text_request())

        self.assertEqual(result.provider, "local_translategemma")
        self.assertEqual(result.text, "My name is Shoaib")
        self.assertEqual(
            calls,
            [(
                "gemma",
                {
                    "text": "میرا نام شعیب ہے",
                    "source_language": "ur",
                    "target_language": "en",
                },
            )],
        )

    async def test_nllb_takes_over_when_gemma_fails(self):
        def gemma(**request):
            raise ModelInferenceError("out of memory")

        def nllb(**request):
            return f"nllb:{request['source_language']}->{request['target_language']}"

        pipeline = self._pipeline(gemma, nllb)

        with self.assertLogs("interpreter.router", "WARNING") as logs:
            result = await self._translate(pipeline, text_request())

        self.assertEqual(result.provider, "local_nllb")
        # NLLB gets its own language codes, not Gemma's.
        self.assertEqual(result.text, "nllb:urd_Arab->eng_Latn")
        self.assertIn("falling back to local_nllb", logs.output[0])

    async def test_unsupported_pair_falls_back_to_nllb(self):
        def gemma(**request):
            raise AssertionError("Gemma must not see an unmapped language")

        def nllb(**request):
            return "hola"

        pipeline = self._pipeline(gemma, nllb)
        result = await self._translate(
            pipeline,
            text_request(source="en", target="es", text="hello"),
        )

        self.assertEqual(result.provider, "local_nllb")


def pipeline_log_inputs(translation_provider="local_translategemma"):
    event = SimpleNamespace(direction="patient-to-doctor", sequence=7)
    pipeline = SimpleNamespace(
        stage_elapsed_ms={"asr": 200, "translation": 400, "voice": 250},
        total_elapsed_ms=850,
        speech=SimpleNamespace(text="میرا نام شعیب ہے"),
        translation=SimpleNamespace(
            provider=translation_provider,
            text="My name is Shoaib",
        ),
    )
    envelope = SimpleNamespace(pipeline=pipeline, deliverable=True)
    return event, envelope


class TranscriptLoggingTests(unittest.TestCase):
    def test_timing_line_names_the_model_that_translated(self):
        event, envelope = pipeline_log_inputs("local_nllb")

        with mock.patch.dict(os.environ, {"MEDUNO_LOG_TRANSCRIPTS": ""}):
            with self.assertLogs("interpreter.handlers", "INFO") as logs:
                PipelineEventHandler._log_stage_timings(event, envelope)

        self.assertEqual(len(logs.output), 1)
        self.assertIn("translator=local_nllb", logs.output[0])
        self.assertIn("total=850ms", logs.output[0])

    def test_text_stays_out_of_the_log_unless_switched_on(self):
        event, envelope = pipeline_log_inputs()

        with mock.patch.dict(os.environ, {"MEDUNO_LOG_TRANSCRIPTS": "0"}):
            with self.assertLogs("interpreter.handlers", "INFO") as logs:
                PipelineEventHandler._log_stage_timings(event, envelope)

        joined = "\n".join(logs.output)
        self.assertNotIn("شعیب", joined)
        self.assertNotIn("Shoaib", joined)

    def test_heard_and_translated_are_logged_side_by_side(self):
        event, envelope = pipeline_log_inputs()

        with mock.patch.dict(os.environ, {"MEDUNO_LOG_TRANSCRIPTS": "1"}):
            with self.assertLogs("interpreter.handlers", "INFO") as logs:
                PipelineEventHandler._log_stage_timings(event, envelope)

        transcript = logs.output[1]
        self.assertIn("transcript patient-to-doctor seq=7", transcript)
        self.assertIn("heard='میرا نام شعیب ہے'", transcript)
        self.assertIn("translated='My name is Shoaib'", transcript)

    def test_turn_with_no_translation_is_still_logged(self):
        event, envelope = pipeline_log_inputs()
        envelope.pipeline.translation = None

        with mock.patch.dict(os.environ, {"MEDUNO_LOG_TRANSCRIPTS": "1"}):
            with self.assertLogs("interpreter.handlers", "INFO") as logs:
                PipelineEventHandler._log_stage_timings(event, envelope)

        self.assertIn("translator=None", logs.output[0])
        self.assertIn("translated=None", logs.output[1])


if __name__ == "__main__":
    unittest.main()
