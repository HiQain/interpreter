from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace

from interpreter.events import (
    EventType,
    InterpreterEvent,
    StreamName,
)
from interpreter.worker import (
    ReliableEventWorker,
    WorkerBatchResult,
)

from .interpreter_adapter import InterpreterGatewayAdapter


MAX_CLINICAL_OUTPUT_AGE_SECONDS = 120.0


class UnexpectedOutputEvent(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class VoiceDeliveryResult:
    delivered: bool
    event_id: str
    recipient_id: str | None


class VoiceOutputHandler:
    def __init__(
        self,
        *,
        adapter: InterpreterGatewayAdapter,
        archive=None,
        failure_outbox=None,
    ):
        self.adapter = adapter
        self.archive = archive
        self.failure_outbox = failure_outbox
        self.last_result: VoiceDeliveryResult | None = None

    async def __call__(self, event: InterpreterEvent) -> None:
        if event.event_type not in {
            EventType.VOICE_READY,
            EventType.VOICE_CHUNK,
            EventType.TRANSCRIPT,
            EventType.PIPELINE_FAILED,
        }:
            raise UnexpectedOutputEvent(
                "Voice output stream accepts only voice output or pipeline failure events"
            )

        outgoing = event
        if (
            event.event_type is not EventType.PIPELINE_FAILED
            and time.time() - event.created_at > MAX_CLINICAL_OUTPUT_AGE_SECONDS
        ):
            # Never send old synthesized audio or archive old captions.
            outgoing = replace(
                event,
                event_type=EventType.PIPELINE_FAILED,
                payload={
                    "code": "clinical_output_expired",
                    "detail": "Translated speech expired before delivery.",
                    "input_event_id": event.payload.get("input_event_id"),
                    "retryable": False,
                },
            )

        if outgoing.event_type is EventType.TRANSCRIPT:
            await self._archive(outgoing)

        if (
            outgoing.event_type is EventType.PIPELINE_FAILED
            and self.failure_outbox is not None
        ):
            # Persist before attempting an unreliable socket send. A DB error
            # propagates: the Redis worker must NOT ACK this event as handled.
            if not outgoing.recipient_id:
                raise ValueError("Clinical failure notification requires recipient")
            reason = outgoing.payload.get("code")
            await self.failure_outbox.record(
                event_id=outgoing.event_id,
                consultation_id=outgoing.session_id,
                recipient_id=outgoing.recipient_id,
                reason_code=reason,
                expires_at_ms=time.time() * 1000 + 3_600_000,
            )

        delivered = await self.adapter.deliver_voice(outgoing)
        if not delivered and (
            outgoing is not event
            or outgoing.event_type is EventType.PIPELINE_FAILED
        ):
            raise ConnectionError(
                "Expired voice notification recipient unavailable"
            )
        self.last_result = VoiceDeliveryResult(
            delivered=delivered,
            event_id=event.event_id,
            recipient_id=event.recipient_id,
        )

    async def _archive(self, event: InterpreterEvent) -> None:
        """Keeps the turn, where the deployment retains transcripts.

        Failing to keep a record must never cost the listener their
        captions, so this cannot interrupt delivery.
        """
        if self.archive is None:
            return

        payload = event.payload if isinstance(event.payload, dict) else {}

        try:
            await self.archive.record(
                consultation_id=event.session_id,
                sequence=event.sequence,
                direction=event.direction,
                speaker_id=event.sender_id,
                source_text=payload.get("source_text", ""),
                translated_text=payload.get("translated_text", ""),
                source_language=payload.get("source_language", ""),
                target_language=payload.get("target_language", ""),
            )
        except Exception:
            pass


class GatewayVoiceWorker:
    def __init__(
        self,
        *,
        transport,
        adapter: InterpreterGatewayAdapter,
        consumer_group: str = "gateway-voice-delivery",
        consumer_name: str = "gateway-voice-1",
        stale_after_ms: int = 30000,
        batch_size: int = 10,
        block_ms: int = 1000,
        archive=None,
        failure_outbox=None,
    ):
        self.handler = VoiceOutputHandler(
            adapter=adapter,
            archive=archive,
            failure_outbox=failure_outbox,
        )
        self.worker = ReliableEventWorker(
            transport=transport,
            input_stream=StreamName.VOICE_OUTPUT,
            consumer_group=consumer_group,
            consumer_name=consumer_name,
            handler=self.handler,
            stale_after_ms=stale_after_ms,
            batch_size=batch_size,
            block_ms=block_ms,
        )

    async def run_once(self) -> WorkerBatchResult:
        return await self.worker.run_once()

    async def run_forever(
        self,
        *,
        stop_event: asyncio.Event,
    ):
        await self.worker.run_forever(
            stop_event=stop_event
        )
