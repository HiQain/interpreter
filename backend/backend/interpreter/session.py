from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from .contracts import RequestContext


class ParticipantRole(str, Enum):
    PATIENT = "patient"
    DOCTOR = "doctor"


class SessionState(str, Enum):
    ACTIVE = "active"
    ENDED = "ended"
    EXPIRED = "expired"


class SessionError(RuntimeError):
    pass


class SessionNotFound(SessionError):
    pass


class SessionNotActive(SessionError):
    pass


class ParticipantNotFound(SessionError):
    pass


@dataclass(frozen=True, slots=True)
class Participant:
    participant_id: str
    role: ParticipantRole
    language: str

    def __post_init__(self):
        if not self.participant_id.strip():
            raise ValueError("Participant ID cannot be empty")
        if not self.language.strip():
            raise ValueError("Participant language cannot be empty")


@dataclass(slots=True)
class InterpreterSession:
    session_id: str
    patient: Participant
    doctor: Participant
    state: SessionState
    created_at: float
    last_activity: float
    connected_participants: set[str] = field(default_factory=set)
    direction_sequences: dict[str, int] = field(default_factory=dict)

    def participant(self, participant_id: str) -> Participant:
        if self.patient.participant_id == participant_id:
            return self.patient
        if self.doctor.participant_id == participant_id:
            return self.doctor
        raise ParticipantNotFound(
            f"Participant is not part of session: {participant_id}"
        )

    def recipient(self, participant_id: str) -> Participant:
        speaker = self.participant(participant_id)
        if speaker.role is ParticipantRole.PATIENT:
            return self.doctor
        return self.patient

    def direction_for(self, participant_id: str) -> str:
        speaker = self.participant(participant_id)
        recipient = self.recipient(participant_id)
        return f"{speaker.role.value}-to-{recipient.role.value}"


class SessionRegistry:
    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        clock: Callable[[], float] = time.monotonic,
    ):
        if ttl_seconds <= 0:
            raise ValueError("Session TTL must be greater than zero")

        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._sessions: dict[str, InterpreterSession] = {}
        self._lock = asyncio.Lock()

    async def create(
        self,
        *,
        patient: Participant,
        doctor: Participant,
        session_id: str | None = None,
    ) -> InterpreterSession:
        self._validate_pair(patient, doctor)

        identifier = session_id or str(uuid.uuid4())
        now = self._clock()

        async with self._lock:
            if identifier in self._sessions:
                raise SessionError(
                    f"Session already exists: {identifier}"
                )

            session = InterpreterSession(
                session_id=identifier,
                patient=patient,
                doctor=doctor,
                state=SessionState.ACTIVE,
                created_at=now,
                last_activity=now,
                connected_participants={
                    patient.participant_id,
                    doctor.participant_id,
                },
            )
            self._sessions[identifier] = session
            return session

    async def get(self, session_id: str) -> InterpreterSession:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFound(
                    f"Session not found: {session_id}"
                )
            return session

    async def next_context(
        self,
        *,
        session_id: str,
        speaker_id: str,
        trace_id: str | None = None,
        metadata: dict | None = None,
        sequence: int | None = None,
    ) -> tuple[RequestContext, str]:
        async with self._lock:
            session = self._require_active(session_id)
            speaker = session.participant(speaker_id)
            recipient = session.recipient(speaker_id)
            direction = session.direction_for(speaker_id)

            current_sequence = session.direction_sequences.get(direction, 0)
            if sequence is None:
                sequence = current_sequence + 1
            elif (
                isinstance(sequence, bool)
                or not isinstance(sequence, int)
                or sequence < 0
            ):
                raise ValueError("sequence must be a non-negative integer")

            session.direction_sequences[direction] = max(
                current_sequence, sequence
            )
            session.last_activity = self._clock()

            context_metadata = {
                "speaker_role": speaker.role.value,
                "recipient_id": recipient.participant_id,
                "recipient_role": recipient.role.value,
            }
            if metadata:
                context_metadata.update(metadata)

            context = RequestContext(
                session_id=session.session_id,
                participant_id=speaker.participant_id,
                sequence=sequence,
                source_language=speaker.language,
                target_language=recipient.language,
                trace_id=trace_id or str(uuid.uuid4()),
                metadata=context_metadata,
            )
            return context, direction

    async def touch(self, session_id: str):
        async with self._lock:
            session = self._require_active(session_id)
            session.last_activity = self._clock()

    async def disconnect(
        self,
        *,
        session_id: str,
        participant_id: str,
    ) -> bool:
        async with self._lock:
            session = self._require_active(session_id)
            session.participant(participant_id)
            session.connected_participants.discard(participant_id)
            session.last_activity = self._clock()

            if not session.connected_participants:
                session.state = SessionState.ENDED
                self._sessions.pop(session_id, None)
                return True
            return False

    async def reconnect(
        self,
        *,
        session_id: str,
        participant_id: str,
    ):
        async with self._lock:
            session = self._require_active(session_id)
            session.participant(participant_id)
            session.connected_participants.add(participant_id)
            session.last_activity = self._clock()

    async def end(self, session_id: str) -> InterpreterSession:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFound(
                    f"Session not found: {session_id}"
                )

            session.state = SessionState.ENDED
            session.connected_participants.clear()
            session.last_activity = self._clock()
            return session

    async def purge_expired(self) -> tuple[str, ...]:
        now = self._clock()
        expired = []

        async with self._lock:
            for session_id, session in list(self._sessions.items()):
                if (
                    session.state is SessionState.ACTIVE
                    and now - session.last_activity >= self.ttl_seconds
                ):
                    session.state = SessionState.EXPIRED
                    expired.append(session_id)
                    del self._sessions[session_id]

        return tuple(expired)

    def _require_active(
        self,
        session_id: str,
    ) -> InterpreterSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFound(
                f"Session not found: {session_id}"
            )
        if session.state is not SessionState.ACTIVE:
            raise SessionNotActive(
                f"Session is not active: {session_id}"
            )
        return session

    @staticmethod
    def _validate_pair(
        patient: Participant,
        doctor: Participant,
    ):
        if patient.role is not ParticipantRole.PATIENT:
            raise ValueError("Patient participant must have patient role")
        if doctor.role is not ParticipantRole.DOCTOR:
            raise ValueError("Doctor participant must have doctor role")
        if patient.participant_id == doctor.participant_id:
            raise ValueError(
                "Patient and doctor must have different participant IDs"
            )
