from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable

from interpreter.session import ParticipantRole


class ConnectionRegistryError(RuntimeError):
    pass


class AuthenticationMismatch(ConnectionRegistryError):
    pass


class RoleOccupied(ConnectionRegistryError):
    pass


class ConsultationNotReady(ConnectionRegistryError):
    pass


class ConnectionNotFound(ConnectionRegistryError):
    pass


@dataclass(frozen=True, slots=True)
class ConnectionHello:
    consultation_id: str
    participant_id: str
    role: ParticipantRole
    language: str

    def __post_init__(self):
        if not self.consultation_id.strip():
            raise ValueError("Consultation ID cannot be empty")
        if not self.participant_id.strip():
            raise ValueError("Participant ID cannot be empty")
        if not self.language.strip():
            raise ValueError("Language cannot be empty")


@dataclass(frozen=True, slots=True)
class ConnectionRecord:
    hello: ConnectionHello
    connection: Any
    connected_at: float


@dataclass(frozen=True, slots=True)
class JoinResult:
    consultation_id: str
    participant: ConnectionRecord
    peer: ConnectionRecord | None
    ready: bool
    replaced_existing: bool


@dataclass(slots=True)
class _ConsultationRoom:
    patient: ConnectionRecord | None = None
    doctor: ConnectionRecord | None = None

    def record_for_role(
        self,
        role: ParticipantRole,
    ) -> ConnectionRecord | None:
        if role is ParticipantRole.PATIENT:
            return self.patient
        return self.doctor

    def set_for_role(
        self,
        role: ParticipantRole,
        record: ConnectionRecord,
    ):
        if role is ParticipantRole.PATIENT:
            self.patient = record
        else:
            self.doctor = record

    def remove_for_role(self, role: ParticipantRole):
        if role is ParticipantRole.PATIENT:
            self.patient = None
        else:
            self.doctor = None

    @property
    def ready(self) -> bool:
        return self.patient is not None and self.doctor is not None

    @property
    def empty(self) -> bool:
        return self.patient is None and self.doctor is None


class InterpreterConnectionRegistry:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._clock = clock
        self._rooms: dict[str, _ConsultationRoom] = {}
        self._lock = asyncio.Lock()

    async def join(
        self,
        *,
        authenticated_participant_id: str,
        hello: ConnectionHello,
        connection: Any,
    ) -> JoinResult:
        if authenticated_participant_id != hello.participant_id:
            raise AuthenticationMismatch(
                "Authenticated identity does not match participant"
            )

        async with self._lock:
            room = self._rooms.setdefault(
                hello.consultation_id,
                _ConsultationRoom(),
            )

            opposite = (
                room.doctor
                if hello.role is ParticipantRole.PATIENT
                else room.patient
            )
            if (
                opposite is not None
                and opposite.hello.participant_id
                == hello.participant_id
            ):
                raise AuthenticationMismatch(
                    "One account cannot occupy both consultation roles"
                )

            existing = room.record_for_role(hello.role)
            replaced = False

            if existing is not None:
                if (
                    existing.hello.participant_id
                    != hello.participant_id
                ):
                    raise RoleOccupied(
                        f"{hello.role.value} role is already occupied"
                    )
                replaced = True

            record = ConnectionRecord(
                hello=hello,
                connection=connection,
                connected_at=self._clock(),
            )
            room.set_for_role(hello.role, record)

            peer = (
                room.doctor
                if hello.role is ParticipantRole.PATIENT
                else room.patient
            )

            return JoinResult(
                consultation_id=hello.consultation_id,
                participant=record,
                peer=peer,
                ready=room.ready,
                replaced_existing=replaced,
            )

    async def recipient(
        self,
        *,
        consultation_id: str,
        sender_id: str,
    ) -> ConnectionRecord:
        async with self._lock:
            room = self._rooms.get(consultation_id)
            if room is None:
                raise ConnectionNotFound(
                    f"Consultation not found: {consultation_id}"
                )
            if not room.ready:
                raise ConsultationNotReady(
                    f"Consultation is waiting for peer: "
                    f"{consultation_id}"
                )

            if room.patient.hello.participant_id == sender_id:
                return room.doctor
            if room.doctor.hello.participant_id == sender_id:
                return room.patient

            raise ConnectionNotFound(
                f"Sender is not connected: {sender_id}"
            )

    async def get(
        self,
        *,
        consultation_id: str,
        participant_id: str,
    ) -> ConnectionRecord:
        async with self._lock:
            room = self._rooms.get(consultation_id)
            if room is None:
                raise ConnectionNotFound(
                    f"Consultation not found: {consultation_id}"
                )

            for record in (room.patient, room.doctor):
                if (
                    record is not None
                    and record.hello.participant_id
                    == participant_id
                ):
                    return record

            raise ConnectionNotFound(
                f"Participant is not connected: {participant_id}"
            )

    async def leave(
        self,
        *,
        consultation_id: str,
        participant_id: str,
        connection: Any,
    ) -> bool:
        async with self._lock:
            room = self._rooms.get(consultation_id)
            if room is None:
                return False

            removed = False
            for role, record in (
                (ParticipantRole.PATIENT, room.patient),
                (ParticipantRole.DOCTOR, room.doctor),
            ):
                if (
                    record is not None
                    and record.hello.participant_id
                    == participant_id
                    and record.connection is connection
                ):
                    room.remove_for_role(role)
                    removed = True
                    break

            if room.empty:
                self._rooms.pop(consultation_id, None)

            return removed

    async def detach_consultation(
        self,
        consultation_id: str,
    ) -> tuple[ConnectionRecord, ...]:
        async with self._lock:
            room = self._rooms.pop(consultation_id, None)
            if room is None:
                return ()

            return tuple(
                record
                for record in (room.patient, room.doctor)
                if record is not None
            )

    async def is_ready(self, consultation_id: str) -> bool:
        async with self._lock:
            room = self._rooms.get(consultation_id)
            return bool(room and room.ready)
