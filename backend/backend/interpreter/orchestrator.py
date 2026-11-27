from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .contracts import AudioRequest, RequestContext, VoiceChunk
from .pipeline import PipelineCoordinator, PipelineResult
from .session import (
    InterpreterSession,
    Participant,
    SessionRegistry,
)


@dataclass(frozen=True, slots=True)
class VoiceChunkEnvelope:
    session_id: str
    sender_id: str
    recipient_id: str
    direction: str
    sequence: int
    trace_id: str
    chunk: VoiceChunk


@dataclass(frozen=True, slots=True)
class TranscriptEnvelope:
    session_id: str
    sender_id: str
    recipient_id: str
    direction: str
    sequence: int
    trace_id: str
    source_language: str
    target_language: str
    source_text: str
    translated_text: str


@dataclass(frozen=True, slots=True)
class DeliveryEnvelope:
    session_id: str
    sender_id: str
    recipient_id: str
    direction: str
    sequence: int
    trace_id: str
    pipeline: PipelineResult

    @property
    def deliverable(self) -> bool:
        return self.pipeline.has_audio

    @property
    def audio(self) -> bytes:
        if self.pipeline.voice is None:
            return b""
        return self.pipeline.voice.audio

    @property
    def translated_text(self) -> str:
        return self.pipeline.output_text


class InterpreterOrchestrator:
    def __init__(
        self,
        *,
        sessions: SessionRegistry,
        pipeline: PipelineCoordinator,
    ):
        self.sessions = sessions
        self.pipeline = pipeline

    async def create_session(
        self,
        *,
        patient: Participant,
        doctor: Participant,
        session_id: str | None = None,
    ) -> InterpreterSession:
        return await self.sessions.create(
            patient=patient,
            doctor=doctor,
            session_id=session_id,
        )

    async def process_audio(
        self,
        *,
        session_id: str,
        speaker_id: str,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
        encoding: str = "pcm_s16le",
        sequence: int | None = None,
        trace_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_voice_chunk: Callable[
            [VoiceChunkEnvelope],
            None,
        ] | None = None,
    ) -> DeliveryEnvelope:
        context, direction = await self.sessions.next_context(
            session_id=session_id,
            speaker_id=speaker_id,
            trace_id=trace_id,
            metadata=dict(metadata or {}),
            sequence=sequence,
        )

        return await self.process_context_audio(
            context=context,
            direction=direction,
            pcm=pcm,
            sample_rate=sample_rate,
            channels=channels,
            encoding=encoding,
            on_voice_chunk=on_voice_chunk,
        )

    async def process_context_audio(
        self,
        *,
        context: RequestContext,
        direction: str,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
        encoding: str = "pcm_s16le",
        on_voice_chunk: Callable[
            [VoiceChunkEnvelope],
            None,
        ] | None = None,
        on_transcript: Callable[
            [TranscriptEnvelope],
            None,
        ] | None = None,
    ) -> DeliveryEnvelope:
        recipient_id = str(
            context.metadata.get("recipient_id") or ""
        ).strip()
        if not recipient_id:
            raise ValueError(
                "Request context requires recipient_id metadata"
            )

        def forward_transcript(speech, translation) -> None:
            if on_transcript is None:
                return

            on_transcript(
                TranscriptEnvelope(
                    session_id=context.session_id,
                    sender_id=context.participant_id,
                    recipient_id=recipient_id,
                    direction=direction,
                    sequence=context.sequence,
                    trace_id=context.trace_id,
                    source_language=context.source_language,
                    target_language=context.target_language,
                    source_text=speech.text,
                    translated_text=(
                        translation.text
                        if translation is not None
                        else speech.text
                    ),
                )
            )

        def forward_chunk(chunk: VoiceChunk) -> None:
            if on_voice_chunk is None:
                return

            on_voice_chunk(
                VoiceChunkEnvelope(
                    session_id=context.session_id,
                    sender_id=context.participant_id,
                    recipient_id=recipient_id,
                    direction=direction,
                    sequence=context.sequence,
                    trace_id=context.trace_id,
                    chunk=chunk,
                )
            )

        result = await self.pipeline.process_audio(
            AudioRequest(
                context=context,
                pcm=pcm,
                sample_rate=sample_rate,
                channels=channels,
                encoding=encoding,
            ),
            direction=direction,
            on_transcript=(
                forward_transcript
                if on_transcript is not None
                else None
            ),
            on_voice_chunk=(
                forward_chunk
                if on_voice_chunk is not None
                else None
            ),
        )

        return DeliveryEnvelope(
            session_id=context.session_id,
            sender_id=context.participant_id,
            recipient_id=recipient_id,
            direction=direction,
            sequence=context.sequence,
            trace_id=context.trace_id,
            pipeline=result,
        )

    async def disconnect(
        self,
        *,
        session_id: str,
        participant_id: str,
    ) -> bool:
        session = await self.sessions.get(session_id)
        ended = await self.sessions.disconnect(
            session_id=session_id,
            participant_id=participant_id,
        )
        if ended:
            self._cancel_session(session)
        return ended

    async def end_session(
        self,
        session_id: str,
    ) -> InterpreterSession:
        session = await self.sessions.get(session_id)
        self._cancel_session(session)
        return await self.sessions.end(session_id)

    async def cancel_for_listener(
        self,
        *,
        session_id: str,
        listener_id: str,
    ) -> bool:
        """Stops the translation currently being spoken to a listener.

        Used when they talk over it: the work to abandon belongs to the
        other participant, whose speech is being translated for them.
        """
        session = await self.sessions.get(session_id)
        speaker = session.recipient(listener_id)

        return self.pipeline.cancel(
            session_id=session.session_id,
            participant_id=speaker.participant_id,
            direction=session.direction_for(
                speaker.participant_id
            ),
        )

    def _cancel_session(self, session: InterpreterSession):
        self.pipeline.cancel(
            session_id=session.session_id,
            participant_id=session.patient.participant_id,
            direction="patient-to-doctor",
        )
        self.pipeline.cancel(
            session_id=session.session_id,
            participant_id=session.doctor.participant_id,
            direction="doctor-to-patient",
        )
