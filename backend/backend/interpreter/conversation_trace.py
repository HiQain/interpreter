"""Sends each interpreted turn to Langfuse as a trace.

A turn becomes one trace with a step per stage: the pause the segmenter
waited out, the queue before the pipeline, then ASR, translation and
voice, each with what it produced and how long it took. Turns from the
same consultation share a Langfuse session, so a call reads as a
conversation.

It speaks OpenTelemetry to Langfuse's OTLP endpoint rather than going
through the Langfuse SDK, because stage start and end times are only
known once the turn is over and the SDK cannot backdate a span. Spans
are exported from a background thread: a slow or unreachable Langfuse
delays nothing and fails no turn.

Everything sent is the conversation itself, so this is off unless
MEDUNO_LANGFUSE_ENABLED is set, and should stay off for real patients
unless Langfuse runs somewhere cleared to hold their data.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from typing import Any, Mapping


LOGGER = logging.getLogger(__name__)

# The attribute names Langfuse reads from an OpenTelemetry span. They are
# Langfuse's public ingestion contract, the same names its SDK writes.
OBSERVATION_TYPE = "langfuse.observation.type"
OBSERVATION_INPUT = "langfuse.observation.input"
OBSERVATION_OUTPUT = "langfuse.observation.output"
OBSERVATION_METADATA = "langfuse.observation.metadata"
OBSERVATION_MODEL = "langfuse.observation.model.name"
OBSERVATION_LEVEL = "langfuse.observation.level"
OBSERVATION_STATUS_MESSAGE = "langfuse.observation.status_message"
TRACE_NAME = "langfuse.trace.name"
TRACE_INPUT = "langfuse.trace.input"
TRACE_OUTPUT = "langfuse.trace.output"
TRACE_METADATA = "langfuse.trace.metadata"
TRACE_TAGS = "langfuse.trace.tags"
TRACE_SESSION_ID = "session.id"
ENVIRONMENT = "langfuse.environment"

# The Langfuse SDK's own scope name. Langfuse treats spans from it as
# first-class observations rather than third-party instrumentation.
INSTRUMENTATION_SCOPE = "langfuse-sdk"

_TRUE = {"1", "true", "yes", "on"}


def _enabled(environment: Mapping[str, str]) -> bool:
    return (
        str(environment.get("MEDUNO_LANGFUSE_ENABLED", ""))
        .strip()
        .lower()
        in _TRUE
    )


def _setting(environment: Mapping[str, str], name: str) -> str:
    # Values copied into a .env file often keep their quotes, which a
    # shell strips but a process environment set another way may not.
    value = str(environment.get(name, "") or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def _ns(milliseconds: float) -> int:
    return int(milliseconds * 1_000_000)


def _ms(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def _json(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


class ConversationTracer:
    """Turns pipeline results into Langfuse traces."""

    def __init__(
        self,
        *,
        tracer,
        configured_translation_provider: str,
        environment_name: str = "default",
        provider=None,
    ):
        self._tracer = tracer
        self._provider = provider
        self.configured_translation_provider = (
            configured_translation_provider
        )
        self.environment_name = environment_name

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "ConversationTracer | None":
        environment = (
            os.environ if environment is None else environment
        )
        if not _enabled(environment):
            return None

        # LANGFUSE_BASE_URL is the current Langfuse name for the
        # address; LANGFUSE_HOST is the older one, still accepted.
        host = _setting(environment, "LANGFUSE_BASE_URL") or _setting(
            environment,
            "LANGFUSE_HOST",
        )
        public_key = _setting(environment, "LANGFUSE_PUBLIC_KEY")
        secret_key = _setting(environment, "LANGFUSE_SECRET_KEY")

        missing = [
            name
            for name, value in (
                ("LANGFUSE_BASE_URL", host),
                ("LANGFUSE_PUBLIC_KEY", public_key),
                ("LANGFUSE_SECRET_KEY", secret_key),
            )
            if not value
        ]
        if missing:
            LOGGER.warning(
                "Langfuse tracing is enabled but %s is not set; "
                "turns will not be traced",
                ", ".join(missing),
            )
            return None

        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import (
                BatchSpanProcessor,
            )
        except ImportError:
            LOGGER.warning(
                "Langfuse tracing is enabled but the OpenTelemetry "
                "packages are not installed; run "
                "pip install opentelemetry-sdk "
                "opentelemetry-exporter-otlp-proto-http"
            )
            return None

        credentials = base64.b64encode(
            f"{public_key}:{secret_key}".encode("utf-8")
        ).decode("ascii")

        exporter = OTLPSpanExporter(
            endpoint=(
                host.rstrip("/") + "/api/public/otel/v1/traces"
            ),
            headers={"Authorization": f"Basic {credentials}"},
            timeout=10,
        )

        # A private provider, not the global one, so nothing else in
        # the process starts exporting to Langfuse by accident.
        provider = TracerProvider(
            resource=Resource.create(
                {"service.name": "meduno-interpreter"}
            ),
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))

        LOGGER.info("Langfuse tracing enabled, sending to %s", host)

        return cls(
            tracer=provider.get_tracer(INSTRUMENTATION_SCOPE),
            configured_translation_provider=str(
                environment.get(
                    "MEDUNO_TRANSLATION_PROVIDER",
                    "local_nllb",
                )
            ).strip()
            or "local_nllb",
            environment_name=str(
                environment.get("LANGFUSE_TRACING_ENVIRONMENT", "")
            ).strip()
            or "default",
            provider=provider,
        )

    def record_turn(
        self,
        event: Any,
        envelope: Any,
        *,
        finished_at_ms: float | None = None,
    ) -> None:
        pipeline = getattr(envelope, "pipeline", None)
        stages = getattr(pipeline, "stage_elapsed_ms", None)
        if not isinstance(stages, Mapping):
            return

        end_ms = (
            time.time() * 1000
            if finished_at_ms is None
            else finished_at_ms
        )
        total_ms = _ms(getattr(pipeline, "total_elapsed_ms", 0))
        pipeline_started_ms = end_ms - total_ms

        payload = getattr(event, "payload", None)
        payload = payload if isinstance(payload, Mapping) else {}
        latency = payload.get("latency")
        latency = latency if isinstance(latency, Mapping) else {}

        cut_ms = _ms(latency.get("segment_cut_at_ms"))
        speech_ended_ms = _ms(latency.get("speech_ended_at_ms"))

        # Older events, or clocks that disagree, fall back to starting
        # the turn where the pipeline did rather than drawing a span
        # that ends before it begins.
        if not cut_ms or cut_ms > pipeline_started_ms:
            cut_ms = pipeline_started_ms
        if not speech_ended_ms or speech_ended_ms > cut_ms:
            speech_ended_ms = cut_ms

        speech = getattr(pipeline, "speech", None)
        translation = getattr(pipeline, "translation", None)
        voice = getattr(pipeline, "voice", None)
        context = getattr(pipeline, "context", None)

        heard = getattr(speech, "text", None)
        translated = getattr(translation, "text", None)
        translator = getattr(translation, "provider", None)
        direction = str(getattr(event, "direction", "") or "unknown")
        delivered = bool(getattr(envelope, "deliverable", False))
        fell_back = bool(
            translator
            and translator != self.configured_translation_provider
        )

        tags = [direction]
        if translator:
            tags.append(translator)
        if fell_back:
            tags.append("fallback")
        if not delivered:
            tags.append("not-delivered")

        timings = {
            "pause_wait_ms": round(cut_ms - speech_ended_ms),
            "queue_ms": round(pipeline_started_ms - cut_ms),
            "asr_ms": stages.get("asr"),
            "translation_ms": stages.get("translation"),
            "voice_ms": stages.get("voice"),
            "pipeline_ms": round(total_ms),
            "speech_end_to_voice_ms": round(end_ms - speech_ended_ms),
        }

        # Langfuse v4 builds session and tag filters from individual
        # observations, so every step carries them, as the Langfuse SDK
        # does when it propagates trace attributes.
        shared = {
            TRACE_NAME: f"turn {direction}",
            TRACE_SESSION_ID: str(
                getattr(event, "session_id", "") or "unknown"
            ),
            TRACE_TAGS: tags,
            ENVIRONMENT: self.environment_name,
        }

        root = self._tracer.start_span(
            f"turn {direction}",
            start_time=_ns(speech_ended_ms),
            attributes={
                **shared,
                OBSERVATION_TYPE: "span",
                TRACE_INPUT: heard or "",
                TRACE_OUTPUT: translated or "",
                TRACE_METADATA: _json({
                    "sequence": getattr(event, "sequence", None),
                    "delivered": delivered,
                    "translator": translator,
                    **timings,
                }),
                OBSERVATION_INPUT: heard or "",
                OBSERVATION_OUTPUT: translated or "",
            },
        )

        from opentelemetry import trace as otel_trace

        parent = otel_trace.set_span_in_context(root)

        def step(
            name,
            start_ms,
            duration_ms,
            *,
            kind="span",
            model=None,
            input=None,
            output=None,
            metadata=None,
            warning=None,
        ):
            attributes = {
                **shared,
                OBSERVATION_TYPE: kind,
            }
            if model:
                attributes[OBSERVATION_MODEL] = model
            if input is not None:
                attributes[OBSERVATION_INPUT] = _json(input)
            if output is not None:
                attributes[OBSERVATION_OUTPUT] = _json(output)
            if metadata:
                attributes[OBSERVATION_METADATA] = _json(metadata)
            if warning:
                attributes[OBSERVATION_LEVEL] = "WARNING"
                attributes[OBSERVATION_STATUS_MESSAGE] = warning

            span = self._tracer.start_span(
                name,
                context=parent,
                start_time=_ns(start_ms),
                attributes=attributes,
            )
            span.end(end_time=_ns(start_ms + duration_ms))
            return start_ms + duration_ms

        step(
            "pause wait (VAD)",
            speech_ended_ms,
            cut_ms - speech_ended_ms,
            metadata={
                "end_reason": payload.get("segment_end_reason"),
                "audio_ms": payload.get("audio_ms"),
                "voiced_ms": payload.get("voiced_ms"),
            },
        )
        step("queue", cut_ms, pipeline_started_ms - cut_ms)

        cursor = step(
            "asr",
            pipeline_started_ms,
            _ms(stages.get("asr")),
            kind="generation",
            model=getattr(speech, "provider", None),
            input={
                "audio_ms": payload.get("audio_ms"),
                "language": getattr(context, "source_language", None),
            },
            output=heard,
            metadata=getattr(speech, "metadata", None),
        )

        if translation is not None:
            cursor = step(
                "translation",
                cursor,
                _ms(stages.get("translation")),
                kind="generation",
                model=translator,
                input=heard,
                output=translated,
                metadata={
                    "source_language": getattr(
                        translation, "source_language", None
                    ),
                    "target_language": getattr(
                        translation, "target_language", None
                    ),
                },
                warning=(
                    f"{self.configured_translation_provider} did not "
                    f"answer; {translator} translated instead"
                    if fell_back
                    else None
                ),
            )

        if voice is not None:
            step(
                "voice",
                cursor,
                _ms(stages.get("voice")),
                kind="generation",
                model=getattr(voice, "provider", None),
                input=translated if translated is not None else heard,
                output={
                    "audio_duration_ms": getattr(
                        voice, "duration_ms", None
                    ),
                    "sample_rate": getattr(voice, "sample_rate", None),
                },
            )

        if not delivered:
            root.set_attribute(OBSERVATION_LEVEL, "WARNING")
            root.set_attribute(
                OBSERVATION_STATUS_MESSAGE,
                "Nothing was spoken to the listener for this turn",
            )

        root.end(end_time=_ns(end_ms))

    def shutdown(self) -> None:
        if self._provider is not None:
            self._provider.shutdown()


_UNSET = object()
_tracer: Any = _UNSET
_lock = threading.Lock()


def _shared_tracer() -> ConversationTracer | None:
    global _tracer

    if _tracer is _UNSET:
        with _lock:
            if _tracer is _UNSET:
                try:
                    _tracer = ConversationTracer.from_env()
                except Exception:
                    LOGGER.exception(
                        "Langfuse tracing could not start; "
                        "turns will not be traced"
                    )
                    _tracer = None
    return _tracer


def record_turn(event: Any, envelope: Any) -> None:
    """Traces one turn. Never raises: tracing must not fail a turn."""
    try:
        tracer = _shared_tracer()
        if tracer is not None:
            tracer.record_turn(event, envelope)
    except Exception:
        LOGGER.exception("Could not trace a turn to Langfuse")
