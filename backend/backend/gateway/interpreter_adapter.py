from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from interpreter.events import EventType, InterpreterEvent
from interpreter.session import (
    Participant,
    ParticipantRole,
    SessionNotActive,
    SessionNotFound,
)

from .interpreter_connections import (
    ConnectionHello,
    ConnectionNotFound,
    InterpreterConnectionRegistry,
)


class GatewayProtocolError(RuntimeError):
    pass


class StaleConnection(GatewayProtocolError):
    pass


class InvalidVoiceEvent(GatewayProtocolError):
    pass


@dataclass(frozen=True, slots=True)
class GatewayJoinStatus:
    consultation_id: str
    participant_id: str
    ready: bool
    waiting_for_peer: bool
    replaced_existing: bool


class InterpreterGatewayAdapter:
    def __init__(
        self,
        *,
        runtime,
        connections: InterpreterConnectionRegistry | None = None,
    ):
        self.runtime = runtime
        self.connections = (
            connections or InterpreterConnectionRegistry()
        )
        self._session_lock = asyncio.Lock()
        self._voice_delivery_lock = asyncio.Lock()
        self._delivered_voice_events = OrderedDict()
        self._delivered_voice_limit = 10000
        self._lifecycle_lock = asyncio.Lock()
        self._terminated_consultations: set[str] = set()

    async def join(
        self,
        *,
        authenticated_participant_id: str,
        consultation_id: str,
        role: ParticipantRole,
        language: str,
        connection: Any,
    ) -> GatewayJoinStatus:
        async with self._lifecycle_lock:
            if consultation_id in self._terminated_consultations:
                raise GatewayProtocolError(
                    "Consultation access has been terminated"
                )
            return await self._join(
                authenticated_participant_id=authenticated_participant_id,
                consultation_id=consultation_id,
                role=role,
                language=language,
                connection=connection,
            )

    async def _join(
        self,
        *,
        authenticated_participant_id: str,
        consultation_id: str,
        role: ParticipantRole,
        language: str,
        connection: Any,
    ) -> GatewayJoinStatus:
        hello = ConnectionHello(
            consultation_id=consultation_id,
            participant_id=authenticated_participant_id,
            role=role,
            language=language,
        )

        joined = await self.connections.join(
            authenticated_participant_id=(
                authenticated_participant_id
            ),
            hello=hello,
            connection=connection,
        )

        if joined.ready:
            await self._activate_session(joined)

        return GatewayJoinStatus(
            consultation_id=consultation_id,
            participant_id=authenticated_participant_id,
            ready=joined.ready,
            waiting_for_peer=not joined.ready,
            replaced_existing=joined.replaced_existing,
        )

    async def _activate_session(self, joined):
        async with self._session_lock:
            try:
                session = await self.runtime.sessions.get(
                    joined.consultation_id
                )
            except SessionNotFound:
                records = (
                    joined.participant,
                    joined.peer,
                )
                patient_record = next(
                    record
                    for record in records
                    if record.hello.role
                    is ParticipantRole.PATIENT
                )
                doctor_record = next(
                    record
                    for record in records
                    if record.hello.role
                    is ParticipantRole.DOCTOR
                )

                await self.runtime.orchestrator.create_session(
                    session_id=joined.consultation_id,
                    patient=Participant(
                        participant_id=(
                            patient_record.hello.participant_id
                        ),
                        role=ParticipantRole.PATIENT,
                        language=patient_record.hello.language,
                    ),
                    doctor=Participant(
                        participant_id=(
                            doctor_record.hello.participant_id
                        ),
                        role=ParticipantRole.DOCTOR,
                        language=doctor_record.hello.language,
                    ),
                )
                return

            expected = {
                session.patient.participant_id:
                    session.patient.language,
                session.doctor.participant_id:
                    session.doctor.language,
            }
            current_id = joined.participant.hello.participant_id

            if expected.get(current_id) != (
                joined.participant.hello.language
            ):
                raise GatewayProtocolError(
                    "Participant or language does not match "
                    "the active consultation session"
                )

            await self.runtime.sessions.reconnect(
                session_id=joined.consultation_id,
                participant_id=current_id,
            )

    async def push_audio(
        self,
        *,
        consultation_id: str,
        participant_id: str,
        connection: Any,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
        metadata: dict | None = None,
    ):
        if not pcm:
            raise GatewayProtocolError(
                "Audio frame cannot be empty"
            )
        if sample_rate <= 0:
            raise GatewayProtocolError(
                "sample_rate must be positive"
            )
        if channels <= 0:
            raise GatewayProtocolError(
                "channels must be positive"
            )

        await self._require_current_connection(
            consultation_id=consultation_id,
            participant_id=participant_id,
            connection=connection,
        )

        if not await self.connections.is_ready(consultation_id):
            raise GatewayProtocolError(
                "Consultation is waiting for peer"
            )

        return await self.runtime.ingress.push_frame(
            session_id=consultation_id,
            speaker_id=participant_id,
            pcm=pcm,
            sample_rate=sample_rate,
            channels=channels,
            metadata=metadata,
        )

    async def flush_audio(
        self,
        *,
        consultation_id: str,
        participant_id: str,
        connection: Any,
        metadata: dict | None = None,
    ):
        await self._require_current_connection(
            consultation_id=consultation_id,
            participant_id=participant_id,
            connection=connection,
        )

        return await self.runtime.ingress.flush_participant(
            session_id=consultation_id,
            speaker_id=participant_id,
            metadata=metadata,
        )

    async def cancel_playback(
        self,
        *,
        consultation_id: str,
        participant_id: str,
    ) -> bool:
        """Abandons the translation being spoken to this participant.

        Called when they talk over it, so the pipeline stops synthesising
        speech nobody is listening to any more.
        """
        return await self.runtime.orchestrator.cancel_for_listener(
            session_id=consultation_id,
            listener_id=participant_id,
        )

    async def deliver_voice(
        self,
        event: InterpreterEvent,
    ) -> bool:
        key = (
            event.session_id,
            event.sender_id,
            event.recipient_id,
            event.direction,
            event.event_type,
            event.event_id,
        )
        async with self._voice_delivery_lock:
            if key in self._delivered_voice_events:
                self._delivered_voice_events.move_to_end(key)
                return True

            delivered = await self._deliver_voice(event)
            if delivered:
                self._delivered_voice_events[key] = None
                while len(self._delivered_voice_events) > self._delivered_voice_limit:
                    self._delivered_voice_events.popitem(last=False)
            return delivered

    async def _deliver_voice(
        self,
        event: InterpreterEvent,
    ) -> bool:
        if event.event_type not in {
            EventType.VOICE_READY,
            EventType.VOICE_CHUNK,
            EventType.TRANSCRIPT,
            EventType.PIPELINE_FAILED,
        }:
            raise InvalidVoiceEvent(
                "Gateway accepts only voice output or pipeline failure events"
            )
        if not event.recipient_id:
            raise InvalidVoiceEvent(
                "Voice event requires recipient_id"
            )

        try:
            recipient = await self.connections.get(
                consultation_id=event.session_id,
                participant_id=event.recipient_id,
            )
        except ConnectionNotFound:
            return False

        if (
            recipient.hello.participant_id
            == event.sender_id
        ):
            raise InvalidVoiceEvent(
                "Translated voice cannot route back to sender"
            )

        await recipient.connection.send_json({
            "type": event.event_type.value,
            "schema_version": event.schema_version,
            "event_id": event.event_id,
            "session_id": event.session_id,
            "sender_id": event.sender_id,
            "recipient_id": event.recipient_id,
            "direction": event.direction,
            "sequence": event.sequence,
            "trace_id": event.trace_id,
            **dict(event.payload),
        })
        return True

    async def terminate_consultation(
        self,
        consultation_id: str,
    ) -> None:
        async with self._lifecycle_lock:
            self._terminated_consultations.add(consultation_id)
            records = await self.connections.detach_consultation(
                consultation_id
            )

        async def close_socket(record):
            await asyncio.wait_for(
                record.connection.close(code=1008),
                timeout=5.0,
            )

        try:
            try:
                await self.runtime.orchestrator.end_session(
                    consultation_id
                )
            except SessionNotFound:
                # A waiting consultation may have no runtime session.
                pass
        finally:
            try:
                await self.runtime.ingress.reset_session(
                    consultation_id
                )
            finally:
                results = await asyncio.gather(
                    *(close_socket(record) for record in records),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise RuntimeError(
                            "Consultation socket cleanup failed"
                        ) from result

    async def leave(
        self,
        *,
        consultation_id: str,
        participant_id: str,
        connection: Any,
    ) -> bool:
        removed = await self.connections.leave(
            consultation_id=consultation_id,
            participant_id=participant_id,
            connection=connection,
        )
        if not removed:
            return False

        try:
            await self.runtime.ingress.flush_participant(
                session_id=consultation_id,
                speaker_id=participant_id,
                metadata={"reason": "disconnect"},
            )
            await self.runtime.ingress.reset_participant(
                session_id=consultation_id,
                speaker_id=participant_id,
            )
            await self.runtime.orchestrator.disconnect(
                session_id=consultation_id,
                participant_id=participant_id,
            )
        except (SessionNotFound, SessionNotActive):
            pass

        return True

    async def _require_current_connection(
        self,
        *,
        consultation_id: str,
        participant_id: str,
        connection: Any,
    ):
        try:
            record = await self.connections.get(
                consultation_id=consultation_id,
                participant_id=participant_id,
            )
        except ConnectionNotFound as error:
            raise StaleConnection(
                "Participant connection is not registered"
            ) from error

        if record.connection is not connection:
            raise StaleConnection(
                "Connection has been replaced by a newer socket"
            )
