from __future__ import annotations

import hashlib
import hmac
import logging
import time
from dataclasses import dataclass
from typing import Mapping, Protocol, runtime_checkable

from .events import EventType, InterpreterEvent
from .orchestrator import DeliveryEnvelope


LOGGER = logging.getLogger(__name__)


class ConsentRequired(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class PrivacyPolicy:
    metrics_enabled: bool = True
    learning_enabled: bool = False
    retain_transcripts: bool = False
    retain_audio: bool = False


@dataclass(frozen=True, slots=True)
class LearningConsent:
    granted: bool
    policy_version: str
    granted_at: float
    participant_id: str

    def __post_init__(self):
        if not self.policy_version.strip():
            raise ValueError("Consent policy version cannot be empty")
        if not self.participant_id.strip():
            raise ValueError(
                "Consent participant ID cannot be empty"
            )


@dataclass(frozen=True, slots=True)
class PipelineMetric:
    session_key: str
    participant_key: str
    direction: str
    sequence: int
    source_language: str
    target_language: str
    asr_provider: str
    translation_provider: str | None
    voice_provider: str | None
    asr_elapsed_ms: int
    translation_elapsed_ms: int
    voice_elapsed_ms: int
    total_elapsed_ms: int
    audio_delivered: bool
    recorded_at: float


@runtime_checkable
class MetricsSink(Protocol):
    async def record(self, metric: PipelineMetric) -> None: ...


class InMemoryMetricsSink:
    def __init__(self):
        self.records: list[PipelineMetric] = []

    async def record(self, metric: PipelineMetric) -> None:
        self.records.append(metric)


class TelemetryRecorder:
    def __init__(
        self,
        *,
        sink: MetricsSink,
        pseudonym_secret: str,
        policy: PrivacyPolicy | None = None,
    ):
        if not pseudonym_secret:
            raise ValueError("Pseudonym secret cannot be empty")

        self.sink = sink
        self.secret = pseudonym_secret.encode("utf-8")
        self.policy = policy or PrivacyPolicy()

    async def record_delivery(
        self,
        envelope: DeliveryEnvelope,
    ) -> PipelineMetric | None:
        if not self.policy.metrics_enabled:
            return None

        result = envelope.pipeline
        context = result.context
        translation = result.translation
        voice = result.voice

        metric = PipelineMetric(
            session_key=self._pseudonym(envelope.session_id),
            participant_key=self._pseudonym(envelope.sender_id),
            direction=envelope.direction,
            sequence=envelope.sequence,
            source_language=context.source_language,
            target_language=context.target_language,
            asr_provider=result.speech.provider,
            translation_provider=(
                translation.provider
                if translation is not None
                else None
            ),
            voice_provider=(
                voice.provider if voice is not None else None
            ),
            asr_elapsed_ms=result.stage_elapsed_ms["asr"],
            translation_elapsed_ms=(
                result.stage_elapsed_ms["translation"]
            ),
            voice_elapsed_ms=result.stage_elapsed_ms["voice"],
            total_elapsed_ms=result.total_elapsed_ms,
            audio_delivered=envelope.deliverable,
            recorded_at=time.time(),
        )

        await self.sink.record(metric)
        # Stage timings only. Raw session and participant identifiers
        # never reach operational logs, so the pseudonyms are omitted
        # rather than logged alongside the durations.
        LOGGER.info(
            "pipeline %s seq=%d %s->%s "
            "asr=%dms translation=%dms voice=%dms total=%dms "
            "delivered=%s providers=%s/%s/%s",
            metric.direction,
            metric.sequence,
            metric.source_language,
            metric.target_language,
            metric.asr_elapsed_ms,
            metric.translation_elapsed_ms,
            metric.voice_elapsed_ms,
            metric.total_elapsed_ms,
            metric.audio_delivered,
            metric.asr_provider,
            metric.translation_provider,
            metric.voice_provider,
        )
        return metric

    def _pseudonym(self, value: str) -> str:
        return hmac.new(
            self.secret,
            value.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()


class LearningEventFactory:
    def __init__(self, *, policy: PrivacyPolicy):
        self.policy = policy

    def correction(
        self,
        *,
        consent: LearningConsent,
        session_id: str,
        participant_id: str,
        direction: str,
        sequence: int,
        trace_id: str,
        source_language: str,
        target_language: str,
        original_text: str,
        corrected_text: str,
        metadata: Mapping | None = None,
    ) -> InterpreterEvent:
        if not self.policy.learning_enabled:
            raise ConsentRequired(
                "Learning capture is disabled by privacy policy"
            )
        if not consent.granted:
            raise ConsentRequired(
                "Explicit participant learning consent is required"
            )
        if consent.participant_id != participant_id:
            raise ConsentRequired(
                "Consent does not belong to this participant"
            )
        if not original_text.strip():
            raise ValueError("Original text cannot be empty")
        if not corrected_text.strip():
            raise ValueError("Corrected text cannot be empty")

        return InterpreterEvent(
            event_type=EventType.LEARNING_CORRECTION,
            session_id=session_id,
            sender_id=participant_id,
            recipient_id=None,
            direction=direction,
            sequence=sequence,
            trace_id=trace_id,
            payload={
                "source_language": source_language,
                "target_language": target_language,
                "original_text": original_text.strip(),
                "corrected_text": corrected_text.strip(),
                "consent": {
                    "policy_version": consent.policy_version,
                    "granted_at": consent.granted_at,
                },
                "metadata": dict(metadata or {}),
            },
        )
