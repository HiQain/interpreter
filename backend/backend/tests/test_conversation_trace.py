from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
except ImportError:  # pragma: no cover - optional dependency
    TracerProvider = None

from interpreter import conversation_trace
from interpreter.conversation_trace import (
    INSTRUMENTATION_SCOPE,
    ConversationTracer,
)


FINISHED_AT_MS = 1_000_000.0


def turn(
    *,
    translator="local_translategemma",
    deliverable=True,
    voice=True,
    latency=True,
    translated="I have chest pain",
):
    """A turn whose speech ended 1.5 s before the voice finished."""
    event = SimpleNamespace(
        session_id="demo",
        direction="patient-to-doctor",
        sequence=4,
        payload={
            "audio_ms": 2100,
            "voiced_ms": 1700,
            "segment_end_reason": "silence",
            "latency": (
                {
                    "speech_ended_at_ms": FINISHED_AT_MS - 1500,
                    "segment_cut_at_ms": FINISHED_AT_MS - 1150,
                }
                if latency
                else {}
            ),
        },
    )
    pipeline = SimpleNamespace(
        context=SimpleNamespace(
            source_language="ur",
            target_language="en",
        ),
        stage_elapsed_ms={"asr": 220, "translation": 410, "voice": 250},
        total_elapsed_ms=1000,
        speech=SimpleNamespace(
            provider="local_faster_whisper",
            text="مجھے سینے میں درد ہے",
            metadata={"asr_prompted": False},
        ),
        translation=(
            None
            if translator is None
            else SimpleNamespace(
                provider=translator,
                text=translated,
                source_language="ur",
                target_language="en",
            )
        ),
        voice=(
            SimpleNamespace(
                provider="local_piper",
                duration_ms=1800,
                sample_rate=22050,
            )
            if voice
            else None
        ),
    )
    return event, SimpleNamespace(
        pipeline=pipeline,
        deliverable=deliverable,
    )


@unittest.skipIf(TracerProvider is None, "opentelemetry not installed")
class ConversationTracerTests(unittest.TestCase):
    def setUp(self):
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = ConversationTracer(
            tracer=provider.get_tracer(INSTRUMENTATION_SCOPE),
            configured_translation_provider="local_translategemma",
        )

    def record(self, *args, **kwargs):
        event, envelope = turn(*args, **kwargs)
        self.tracer.record_turn(
            event,
            envelope,
            finished_at_ms=FINISHED_AT_MS,
        )
        return {
            span.name: span
            for span in self.exporter.get_finished_spans()
        }

    def test_turn_has_one_step_per_stage_under_one_root(self):
        spans = self.record()

        self.assertEqual(
            sorted(spans),
            sorted([
                "turn patient-to-doctor",
                "pause wait (VAD)",
                "queue",
                "asr",
                "translation",
                "voice",
            ]),
        )
        root = spans["turn patient-to-doctor"]
        self.assertIsNone(root.parent)
        for name, span in spans.items():
            if span is root:
                continue
            self.assertEqual(
                span.parent.span_id,
                root.context.span_id,
                name,
            )
            self.assertEqual(
                span.context.trace_id,
                root.context.trace_id,
            )

    def test_steps_follow_each_other_on_the_real_timeline(self):
        spans = self.record()
        ms = 1_000_000

        def window(name):
            span = spans[name]
            return span.start_time // ms, span.end_time // ms

        # Speech ended 1500 ms before the end; the cut came 350 ms
        # later; the pipeline ran for the last 1000 ms.
        self.assertEqual(
            window("turn patient-to-doctor"),
            (FINISHED_AT_MS - 1500, FINISHED_AT_MS),
        )
        self.assertEqual(
            window("pause wait (VAD)"),
            (FINISHED_AT_MS - 1500, FINISHED_AT_MS - 1150),
        )
        self.assertEqual(
            window("queue"),
            (FINISHED_AT_MS - 1150, FINISHED_AT_MS - 1000),
        )
        self.assertEqual(
            window("asr"),
            (FINISHED_AT_MS - 1000, FINISHED_AT_MS - 780),
        )
        self.assertEqual(
            window("translation"),
            (FINISHED_AT_MS - 780, FINISHED_AT_MS - 370),
        )
        self.assertEqual(
            window("voice"),
            (FINISHED_AT_MS - 370, FINISHED_AT_MS - 120),
        )

    def test_each_model_shows_what_it_produced(self):
        spans = self.record()

        asr = spans["asr"].attributes
        self.assertEqual(
            asr["langfuse.observation.output"],
            "مجھے سینے میں درد ہے",
        )
        self.assertEqual(
            asr["langfuse.observation.model.name"],
            "local_faster_whisper",
        )

        translation = spans["translation"].attributes
        self.assertEqual(
            translation["langfuse.observation.input"],
            "مجھے سینے میں درد ہے",
        )
        self.assertEqual(
            translation["langfuse.observation.output"],
            "I have chest pain",
        )
        self.assertEqual(
            translation["langfuse.observation.model.name"],
            "local_translategemma",
        )
        self.assertNotIn("langfuse.observation.level", translation)

        voice = json.loads(
            spans["voice"].attributes["langfuse.observation.output"]
        )
        self.assertEqual(voice["audio_duration_ms"], 1800)

    def test_turns_of_one_call_share_a_session(self):
        root = self.record()["turn patient-to-doctor"].attributes

        self.assertEqual(root["session.id"], "demo")
        self.assertEqual(
            list(root["langfuse.trace.tags"]),
            ["patient-to-doctor", "local_translategemma"],
        )
        self.assertEqual(
            root["langfuse.trace.input"],
            "مجھے سینے میں درد ہے",
        )
        self.assertEqual(
            root["langfuse.trace.output"],
            "I have chest pain",
        )
        metadata = json.loads(root["langfuse.trace.metadata"])
        self.assertEqual(metadata["pause_wait_ms"], 350)
        self.assertEqual(metadata["queue_ms"], 150)
        self.assertEqual(metadata["speech_end_to_voice_ms"], 1500)

    def test_every_step_carries_the_session_and_tags(self):
        spans = self.record()

        for name, span in spans.items():
            self.assertEqual(span.attributes["session.id"], "demo", name)
            self.assertIn(
                "patient-to-doctor",
                span.attributes["langfuse.trace.tags"],
                name,
            )

    def test_fallback_is_flagged_on_the_translation_step(self):
        spans = self.record(translator="local_nllb")

        translation = spans["translation"].attributes
        self.assertEqual(
            translation["langfuse.observation.level"],
            "WARNING",
        )
        self.assertIn(
            "local_nllb translated instead",
            translation["langfuse.observation.status_message"],
        )
        self.assertIn(
            "fallback",
            spans["turn patient-to-doctor"].attributes[
                "langfuse.trace.tags"
            ],
        )

    def test_undelivered_turn_is_flagged(self):
        spans = self.record(deliverable=False, voice=False, translated="")

        root = spans["turn patient-to-doctor"].attributes
        self.assertEqual(root["langfuse.observation.level"], "WARNING")
        self.assertIn("not-delivered", root["langfuse.trace.tags"])
        self.assertNotIn("voice", spans)

    def test_turn_without_translation_still_traces_asr(self):
        spans = self.record(translator=None, voice=False)

        self.assertIn("asr", spans)
        self.assertNotIn("translation", spans)

    def test_missing_latency_marks_start_the_turn_at_the_pipeline(self):
        spans = self.record(latency=False)
        ms = 1_000_000

        root = spans["turn patient-to-doctor"]
        self.assertEqual(
            root.start_time // ms,
            FINISHED_AT_MS - 1000,
        )
        self.assertEqual(
            spans["pause wait (VAD)"].end_time,
            spans["pause wait (VAD)"].start_time,
        )

    def test_turn_without_timings_is_ignored(self):
        event, _envelope = turn()

        self.tracer.record_turn(event, SimpleNamespace(pipeline=None))

        self.assertEqual(self.exporter.get_finished_spans(), ())


class ConversationTracerSetupTests(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(ConversationTracer.from_env({}))

    def test_missing_keys_disable_it_with_a_warning(self):
        with self.assertLogs(conversation_trace.LOGGER, "WARNING") as logs:
            tracer = ConversationTracer.from_env({
                "MEDUNO_LANGFUSE_ENABLED": "1",
                "LANGFUSE_HOST": "https://example.trycloudflare.com",
            })

        self.assertIsNone(tracer)
        self.assertIn("LANGFUSE_PUBLIC_KEY", logs.output[0])
        self.assertNotIn("LANGFUSE_BASE_URL", logs.output[0])
        self.assertIn("LANGFUSE_SECRET_KEY", logs.output[0])

    @unittest.skipIf(TracerProvider is None, "opentelemetry not installed")
    def test_base_url_and_quoted_values_are_accepted(self):
        tracer = ConversationTracer.from_env({
            "MEDUNO_LANGFUSE_ENABLED": "1",
            "LANGFUSE_BASE_URL": '"http://localhost:3000"',
            "LANGFUSE_PUBLIC_KEY": '"pk-lf-test"',
            "LANGFUSE_SECRET_KEY": "'sk-lf-test'",
        })

        try:
            self.assertIsNotNone(tracer)
        finally:
            tracer.shutdown()

    @unittest.skipIf(TracerProvider is None, "opentelemetry not installed")
    def test_complete_settings_build_a_tracer(self):
        tracer = ConversationTracer.from_env({
            "MEDUNO_LANGFUSE_ENABLED": "1",
            "LANGFUSE_HOST": "https://example.trycloudflare.com/",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "MEDUNO_TRANSLATION_PROVIDER": "local_translategemma",
        })

        try:
            self.assertIsNotNone(tracer)
            self.assertEqual(
                tracer.configured_translation_provider,
                "local_translategemma",
            )
        finally:
            tracer.shutdown()


class SharedRecorderTests(unittest.TestCase):
    def tearDown(self):
        conversation_trace._tracer = conversation_trace._UNSET

    def test_tracing_errors_never_reach_the_turn(self):
        broken = mock.Mock()
        broken.record_turn.side_effect = RuntimeError("Langfuse down")
        conversation_trace._tracer = broken

        with self.assertLogs(conversation_trace.LOGGER, "ERROR"):
            conversation_trace.record_turn(*turn())

        broken.record_turn.assert_called_once()

    def test_disabled_tracing_does_nothing(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            conversation_trace.record_turn(*turn())

        self.assertIsNone(conversation_trace._tracer)
