from __future__ import annotations

import asyncio
from weakref import WeakValueDictionary
import base64
from dataclasses import dataclass
from typing import Any, Mapping

from .events import (
    EventTransport,
    EventType,
    InterpreterEvent,
    StreamName,
)
from .audio_limits import validate_pcm16_frame
from .segmentation import (
    AdaptiveEnergySegmenter,
    SegmentationKey,
    UtteranceSegment,
)
from .session import SessionRegistry


@dataclass(frozen=True, slots=True)
class IngressResult:
    accepted_frame_bytes: int
    published_event_ids: tuple[str, ...]

    @property
    def utterances_published(self) -> int:
        return len(self.published_event_ids)


class AudioIngressController:
    def __init__(
        self,
        *,
        sessions: SessionRegistry,
        segmenter: AdaptiveEnergySegmenter,
        transport: EventTransport,
        output_stream: StreamName = StreamName.AUDIO_INPUT,
    ):
        self.sessions = sessions
        self.segmenter = segmenter
        self.transport = transport
        self.output_stream = output_stream
        self._session_locks: WeakValueDictionary[
            str, asyncio.Lock
        ] = WeakValueDictionary()

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        # No await occurs during lookup/creation. Active tasks retain
        # a strong reference; idle locks can be garbage collected.
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    async def push_frame(
        self,
        *,
        session_id: str,
        speaker_id: str,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
        metadata: Mapping[str, Any] | None = None,
    ) -> IngressResult:
        validate_pcm16_frame(pcm, sample_rate, channels)
        session = await self.sessions.get(session_id)
        direction = session.direction_for(speaker_id)
        key = SegmentationKey(
            session_id=session_id,
            participant_id=speaker_id,
            direction=direction,
        )

        async with self._session_lock(session_id):
            segments = self.segmenter.push(
                key=key,
                pcm=pcm,
                sample_rate=sample_rate,
                channels=channels,
            )

            event_ids = []
            for segment in segments:
                event_ids.append(
                    await self._publish_segment(
                        segment,
                        metadata=metadata,
                    )
                )

        return IngressResult(
            accepted_frame_bytes=len(pcm),
            published_event_ids=tuple(event_ids),
        )

    async def flush_participant(
        self,
        *,
        session_id: str,
        speaker_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> str | None:
        session = await self.sessions.get(session_id)
        direction = session.direction_for(speaker_id)
        key = SegmentationKey(
            session_id=session_id,
            participant_id=speaker_id,
            direction=direction,
        )

        async with self._session_lock(session_id):
            segment = self.segmenter.flush(key)
            if segment is None:
                return None
            return await self._publish_segment(
                segment,
                metadata=metadata,
            )

    async def reset_participant(
        self,
        *,
        session_id: str,
        speaker_id: str,
    ):
        session = await self.sessions.get(session_id)
        key = SegmentationKey(
            session_id=session_id,
            participant_id=speaker_id,
            direction=session.direction_for(speaker_id),
        )

        async with self._session_lock(session_id):
            self.segmenter.reset(key)

    async def reset_session(self, session_id: str):
        async with self._session_lock(session_id):
            self.segmenter.reset_session(session_id)

    async def _publish_segment(
        self,
        segment: UtteranceSegment,
        *,
        metadata: Mapping[str, Any] | None,
    ) -> str:
        context, direction = await self.sessions.next_context(
            session_id=segment.key.session_id,
            speaker_id=segment.key.participant_id,
            metadata=dict(metadata or {}),
        )

        event = InterpreterEvent(
            event_type=EventType.AUDIO_RECEIVED,
            session_id=context.session_id,
            sender_id=context.participant_id,
            recipient_id=str(
                context.metadata["recipient_id"]
            ),
            direction=direction,
            sequence=context.sequence,
            trace_id=context.trace_id,
            payload={
                "request_context": {
                    "source_language": context.source_language,
                    "target_language": context.target_language,
                    "metadata": dict(context.metadata),
                },
                "audio_b64": base64.b64encode(
                    segment.pcm
                ).decode("ascii"),
                "sample_rate": segment.sample_rate,
                "channels": segment.channels,
                "encoding": segment.encoding,
                "audio_ms": segment.audio_ms,
                "voiced_ms": segment.voiced_ms,
                "segment_end_reason": (
                    segment.end_reason.value
                ),
                # Anchors every later stage to the moment the speaker
                # actually stopped, which is where perceived latency
                # starts counting.
                "latency": {
                    "speech_ended_at_ms": (
                        segment.cut_at_ms
                        - segment.trailing_silence_ms
                    ),
                    "segment_cut_at_ms": segment.cut_at_ms,
                    "trailing_silence_ms": (
                        segment.trailing_silence_ms
                    ),
                },
                "ingress_metadata": dict(metadata or {}),
            },
        )

        await self.transport.publish(self.output_stream, event)
        return event.event_id
