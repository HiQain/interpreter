from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Mapping

from .audio_limits import MAX_AUDIO_EVENT_BYTES, MAX_AUDIO_EVENT_BASE64_CHARS
from .contracts import RequestContext, VoiceChunk
from .conversation_trace import record_turn
from .events import (
    EventTransport,
    EventType,
    InterpreterEvent,
    StreamName,
)
from .orchestrator import (
    InterpreterOrchestrator,
    TranscriptEnvelope,
    VoiceChunkEnvelope,
)


LOGGER = logging.getLogger(__name__)

MAX_CLINICAL_INPUT_AGE_SECONDS = 120.0


class InvalidAudioEvent(ValueError):
    pass


class PartialStreamFailure(RuntimeError):
    retryable = False


@dataclass(slots=True)
class PipelineEventHandler:
    orchestrator: InterpreterOrchestrator
    transport: EventTransport
    output_stream: StreamName = StreamName.VOICE_OUTPUT
    voice_streaming_enabled: bool = False

    async def __call__(self, event: InterpreterEvent) -> None:
        if event.event_type is not EventType.AUDIO_RECEIVED:
            raise InvalidAudioEvent(
                f"Expected {EventType.AUDIO_RECEIVED.value}, "
                f"received {event.event_type.value}"
            )

        # The original timestamp survives retries. Expired clinical
        # instructions must not reach ASR, translation or TTS.
        if time.time() - event.created_at > MAX_CLINICAL_INPUT_AGE_SECONDS:
            notification = InterpreterEvent(
                event_type=EventType.PIPELINE_FAILED,
                session_id=event.session_id,
                sender_id=event.sender_id,
                recipient_id=event.recipient_id,
                direction=event.direction,
                sequence=event.sequence,
                trace_id=event.trace_id,
                payload={
                    "code": "clinical_input_expired",
                    "detail": "Speech processing expired before completion.",
                    "input_event_id": event.event_id,
                    "retryable": False,
                },
            )
            # A failed notification publish propagates; the original
            # message must not be ACKed as successfully handled.
            await self.transport.publish(self.output_stream, notification)
            return

        pcm = self._decode_audio(event.payload)
        sample_rate = self._positive_int(
            event.payload,
            "sample_rate",
        )
        channels = self._positive_int(
            event.payload,
            "channels",
            default=1,
        )
        encoding = str(
            event.payload.get("encoding") or "pcm_s16le"
        )

        loop = asyncio.get_running_loop()
        chunk_publish_futures = []
        streamed_chunks = False
        last_chunk_envelope = None

        def on_voice_chunk(
            chunk_envelope: VoiceChunkEnvelope,
        ) -> None:
            nonlocal streamed_chunks
            nonlocal last_chunk_envelope

            streamed_chunks = True
            last_chunk_envelope = chunk_envelope

            future = asyncio.run_coroutine_threadsafe(
                self._publish_voice_chunk(
                    event,
                    chunk_envelope,
                ),
                loop,
            )
            chunk_publish_futures.append(future)

        def on_transcript(
            transcript: TranscriptEnvelope,
        ) -> None:
            # Captions leave ahead of the audio, so the listener reads
            # the turn while the voice is still being synthesised.
            asyncio.run_coroutine_threadsafe(
                self._publish_transcript(event, transcript),
                loop,
            )

        try:
            persisted = event.payload.get("request_context")
            if isinstance(persisted, dict):
                source_language = str(
                    persisted.get("source_language") or ""
                ).strip()
                target_language = str(
                    persisted.get("target_language") or ""
                ).strip()
                if not source_language or not target_language:
                    raise InvalidAudioEvent(
                        "Persisted request context requires languages"
                    )

                persisted_metadata = persisted.get("metadata")
                if persisted_metadata is None:
                    context_metadata = {}
                elif isinstance(persisted_metadata, dict):
                    context_metadata = dict(persisted_metadata)
                else:
                    raise InvalidAudioEvent(
                        "Persisted request metadata must be an object"
                    )

                context_metadata["recipient_id"] = event.recipient_id
                context_metadata["input_event_id"] = event.event_id
                context_metadata["input_attempt"] = event.attempt

                envelope = await self.orchestrator.process_context_audio(
                    context=RequestContext(
                        session_id=event.session_id,
                        participant_id=event.sender_id,
                        sequence=event.sequence,
                        source_language=source_language,
                        target_language=target_language,
                        trace_id=event.trace_id,
                        metadata=context_metadata,
                    ),
                    direction=event.direction,
                    pcm=pcm,
                    sample_rate=sample_rate,
                    channels=channels,
                    encoding=encoding,
                    on_transcript=on_transcript,
                    on_voice_chunk=(
                        on_voice_chunk
                        if self.voice_streaming_enabled
                        else None
                    ),
                )
            else:
                envelope = await self.orchestrator.process_audio(
                    session_id=event.session_id,
                    speaker_id=event.sender_id,
                    pcm=pcm,
                    sample_rate=sample_rate,
                    channels=channels,
                    encoding=encoding,
                    sequence=event.sequence,
                    trace_id=event.trace_id,
                    metadata={
                        "input_event_id": event.event_id,
                        "input_attempt": event.attempt,
                    },
                    on_voice_chunk=(
                        on_voice_chunk
                        if self.voice_streaming_enabled
                        else None
                    ),
                )

            for future in chunk_publish_futures:
                await asyncio.wrap_future(future)

            # Both delivery paths pass through here, so this is the one
            # place every turn's stage timings exist. Identifiers are
            # left out: durations are not clinical content, but session
            # and participant ids are.
            self._log_stage_timings(event, envelope)
            # Off unless MEDUNO_LANGFUSE_ENABLED is set; exports from a
            # background thread and never raises into the turn.
            record_turn(event, envelope)

            if streamed_chunks:
                if last_chunk_envelope is None:
                    raise RuntimeError(
                        "Streaming completed without chunk metadata"
                    )

                last_chunk = last_chunk_envelope.chunk

                await self._publish_voice_chunk(
                    event,
                    VoiceChunkEnvelope(
                        session_id=last_chunk_envelope.session_id,
                        sender_id=last_chunk_envelope.sender_id,
                        recipient_id=last_chunk_envelope.recipient_id,
                        direction=last_chunk_envelope.direction,
                        sequence=last_chunk_envelope.sequence,
                        trace_id=last_chunk_envelope.trace_id,
                        chunk=VoiceChunk(
                            provider=last_chunk.provider,
                            audio=b"",
                            sample_rate=last_chunk.sample_rate,
                            channels=last_chunk.channels,
                            encoding=last_chunk.encoding,
                            chunk_index=last_chunk.chunk_index + 1,
                            is_final=True,
                            metadata=last_chunk.metadata,
                        ),
                    ),
                )
                return

            if not envelope.deliverable:
                return

            voice = envelope.pipeline.voice
            speech = envelope.pipeline.speech
            translation = envelope.pipeline.translation

            output = InterpreterEvent(
                event_type=EventType.VOICE_READY,
                session_id=envelope.session_id,
                sender_id=envelope.sender_id,
                recipient_id=envelope.recipient_id,
                direction=envelope.direction,
                sequence=envelope.sequence,
                trace_id=envelope.trace_id,
                created_at=event.created_at,
                payload={
                    "audio_b64": base64.b64encode(
                        envelope.audio
                    ).decode("ascii"),
                    "encoding": voice.encoding,
                    "sample_rate": voice.sample_rate,
                    "channels": voice.channels,
                    "duration_ms": voice.duration_ms,
                    "source_text": speech.text,
                    "translated_text": envelope.translated_text,
                    "detected_language": speech.detected_language,
                    "providers": {
                        "asr": speech.provider,
                        "translation": (
                            translation.provider
                            if translation is not None
                            else None
                        ),
                        "voice": voice.provider,
                    },
                    "stage_elapsed_ms": dict(
                        envelope.pipeline.stage_elapsed_ms
                    ),
                    "total_elapsed_ms": (
                        envelope.pipeline.total_elapsed_ms
                    ),
                    "input_event_id": event.event_id,
                },
            )

            # ReliableEventWorker ACKs the input only after this
            # downstream publish returns successfully.
            await self.transport.publish(self.output_stream, output)

        except Exception as error:
            if not streamed_chunks:
                raise

            # Settle scheduled publishes before reporting partial failure.
            # A failed publish may still have reached Redis.
            await asyncio.gather(
                *(
                    asyncio.wrap_future(future)
                    for future in chunk_publish_futures
                ),
                return_exceptions=True,
            )
            if last_chunk_envelope is not None:
                failure = InterpreterEvent(
                    event_type=EventType.PIPELINE_FAILED,
                    session_id=last_chunk_envelope.session_id,
                    sender_id=last_chunk_envelope.sender_id,
                    recipient_id=last_chunk_envelope.recipient_id,
                    direction=last_chunk_envelope.direction,
                    sequence=last_chunk_envelope.sequence,
                    trace_id=last_chunk_envelope.trace_id,
                    payload={
                        "code": "voice_stream_incomplete",
                        "detail": "Translated speech was interrupted.",
                        "input_event_id": event.event_id,
                        "retryable": False,
                    },
                )
                try:
                    await self.transport.publish(self.output_stream, failure)
                except Exception as notification_error:
                    raise PartialStreamFailure(
                        "Failure notification could not be confirmed; "
                        "automatic input replay is unsafe"
                    ) from notification_error

            raise PartialStreamFailure(
                "Voice stream failed after publication started; "
                "automatic input replay is unsafe"
            ) from error

    async def _publish_voice_chunk(
        self,
        input_event: InterpreterEvent,
        envelope: VoiceChunkEnvelope,
    ) -> None:
        chunk = envelope.chunk

        output = InterpreterEvent(
            event_type=EventType.VOICE_CHUNK,
            session_id=envelope.session_id,
            sender_id=envelope.sender_id,
            recipient_id=envelope.recipient_id,
            direction=envelope.direction,
            sequence=envelope.sequence,
            trace_id=envelope.trace_id,
            created_at=input_event.created_at,
            payload={
                "audio_b64": base64.b64encode(
                    chunk.audio
                ).decode("ascii"),
                "encoding": chunk.encoding,
                "sample_rate": chunk.sample_rate,
                "channels": chunk.channels,
                "chunk_index": chunk.chunk_index,
                "is_final": chunk.is_final,
                "provider": chunk.provider,
                "input_event_id": input_event.event_id,
                "latency": self._latency_marks(input_event),
            },
        )

        await self.transport.publish(
            self.output_stream,
            output,
        )

    async def _publish_transcript(
        self,
        input_event: InterpreterEvent,
        transcript: TranscriptEnvelope,
    ) -> None:
        output = InterpreterEvent(
            event_type=EventType.TRANSCRIPT,
            session_id=transcript.session_id,
            sender_id=transcript.sender_id,
            recipient_id=transcript.recipient_id,
            direction=transcript.direction,
            sequence=transcript.sequence,
            trace_id=transcript.trace_id,
            created_at=input_event.created_at,
            payload={
                "source_text": transcript.source_text,
                "translated_text": transcript.translated_text,
                "source_language": transcript.source_language,
                "target_language": transcript.target_language,
                "input_event_id": input_event.event_id,
                "latency": self._latency_marks(input_event),
            },
        )

        await self.transport.publish(self.output_stream, output)

    @staticmethod
    def _log_stage_timings(
        event: InterpreterEvent,
        envelope: Any,
    ) -> None:
        pipeline = getattr(envelope, "pipeline", None)
        stages = getattr(pipeline, "stage_elapsed_ms", None)
        if not isinstance(stages, Mapping):
            return

        speech = getattr(pipeline, "speech", None)
        translation = getattr(pipeline, "translation", None)

        LOGGER.info(
            "pipeline %s seq=%s asr=%sms translation=%sms "
            "voice=%sms total=%sms delivered=%s translator=%s",
            event.direction,
            event.sequence,
            stages.get("asr"),
            stages.get("translation"),
            stages.get("voice"),
            getattr(pipeline, "total_elapsed_ms", None),
            getattr(envelope, "deliverable", None),
            getattr(translation, "provider", None),
        )

        # What was said is patient health information, so it is only
        # written to the log when explicitly switched on. It is what
        # tells an ASR mistake apart from a translation mistake.
        if os.getenv("MEDUNO_LOG_TRANSCRIPTS", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            LOGGER.info(
                "transcript %s seq=%s heard=%r translated=%r",
                event.direction,
                event.sequence,
                getattr(speech, "text", None),
                getattr(translation, "text", None),
            )

    @staticmethod
    def _latency_marks(
        input_event: InterpreterEvent,
    ) -> dict[str, Any]:
        """Carries the speech-end anchor through to the listener.

        The client can then measure the whole path, from the moment the
        speaker stopped to the moment sound actually leaves its speaker.
        """
        payload = input_event.payload
        marks = (
            payload.get("latency")
            if isinstance(payload, dict)
            else None
        )
        marks = dict(marks) if isinstance(marks, dict) else {}
        marks["chunk_published_at_ms"] = time.time() * 1000
        return marks

    @staticmethod
    def _decode_audio(payload: dict[str, Any] | Any) -> bytes:
        raw = payload.get("audio_b64")
        if not isinstance(raw, str) or not raw.strip():
            raise InvalidAudioEvent(
                "Audio event requires non-empty audio_b64"
            )

        # The stream carries complete utterances, not single PCM frames.
        # Reject oversized encoded data before allocating decoded bytes.
        if len(raw) > MAX_AUDIO_EVENT_BASE64_CHARS:
            raise InvalidAudioEvent(
                "audio_b64 exceeds encoded audio event limit"
            )

        try:
            audio = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError) as error:
            raise InvalidAudioEvent(
                "audio_b64 is not valid base64"
            ) from error

        if len(audio) > MAX_AUDIO_EVENT_BYTES:
            raise InvalidAudioEvent(
                "Decoded audio exceeds audio event limit"
            )
        if not audio:
            raise InvalidAudioEvent(
                "Decoded audio cannot be empty"
            )
        return audio

    @staticmethod
    def _positive_int(
        payload,
        name: str,
        *,
        default=None,
    ) -> int:
        raw = payload.get(name, default)

        try:
            value = int(raw)
        except (TypeError, ValueError) as error:
            raise InvalidAudioEvent(
                f"{name} must be an integer"
            ) from error

        if value <= 0:
            raise InvalidAudioEvent(
                f"{name} must be greater than zero"
            )
        return value
