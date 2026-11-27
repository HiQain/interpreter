from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from interpreter.audio_limits import validate_pcm16_frame
from interpreter.audio_rate_limit import AudioFrameBudget, AudioTrafficExceeded
from interpreter.session import ParticipantRole

from .interpreter_adapter import (
    GatewayJoinStatus,
    InterpreterGatewayAdapter,
)


class InterpreterProtocolError(ValueError):
    pass


@dataclass(slots=True)
class AudioMetadata:
    sample_rate: int = 48000
    channels: int = 1
    encoding: str = "pcm_s16le"
    chunk_samples: int | None = None
    client: str | None = None
    asr_vocabulary: tuple[str, ...] = ()
    asr_vocabulary_rejected_count: int = 0
    asr_vocabulary_source: str = "client"

    def apply_trusted_asr_vocabulary(
        self,
        vocabulary: tuple[str, ...],
    ) -> None:
        accepted, _ = self._sanitize_asr_vocabulary(
            list(vocabulary)
        )
        self.asr_vocabulary = accepted
        self.asr_vocabulary_rejected_count = 0
        self.asr_vocabulary_source = "server"

    @staticmethod
    def _sanitize_asr_vocabulary(
        raw: Any,
    ) -> tuple[tuple[str, ...], int]:
        """Keep safe optional hints without failing the audio session."""
        if raw is None:
            return (), 0

        if not isinstance(raw, list):
            return (), 1

        vocabulary = []
        seen = set()
        rejected_count = 0

        for value in raw:
            if not isinstance(value, str):
                rejected_count += 1
                continue

            term = unicodedata.normalize("NFKC", value).strip()

            has_unsafe_control = any(
                unicodedata.category(character) in {"Cc", "Cs"}
                or (
                    unicodedata.category(character) == "Cf"
                    and character not in {"\u200c", "\u200d"}
                )
                for character in term
            )

            if (
                not term
                or len(term) > 64
                or has_unsafe_control
                or term in seen
                or len(vocabulary) >= 16
            ):
                rejected_count += 1
                continue

            vocabulary.append(term)
            seen.add(term)

        return tuple(vocabulary), rejected_count

    def update(self, message: dict[str, Any]):
        sample_rate = int(
            message.get("sample_rate") or self.sample_rate
        )
        channels = int(
            message.get("channels") or self.channels
        )
        encoding = str(
            message.get("format")
            or message.get("encoding")
            or self.encoding
        )

        if sample_rate <= 0:
            raise InterpreterProtocolError(
                "sample_rate must be positive"
            )
        if channels <= 0:
            raise InterpreterProtocolError(
                "channels must be positive"
            )
        if sample_rate > 192000:
            raise InterpreterProtocolError(
                "sample_rate exceeds supported maximum"
            )
        if channels > 2:
            raise InterpreterProtocolError(
                "channels exceeds supported maximum"
            )
        if encoding != "pcm_s16le":
            raise InterpreterProtocolError(
                "Only pcm_s16le input is supported"
            )

        chunk_samples = message.get("chunk_samples")
        if chunk_samples is not None:
            chunk_samples = int(chunk_samples)
            if chunk_samples <= 0:
                raise InterpreterProtocolError(
                    "chunk_samples must be positive"
                )

        asr_vocabulary = self.asr_vocabulary
        rejected_count = self.asr_vocabulary_rejected_count
        if "asr_vocabulary" in message:
            raw_vocabulary = message["asr_vocabulary"]

            if self.asr_vocabulary_source == "server":
                # Client hints are never allowed to replace trusted
                # server-side names or consultation terminology.
                if isinstance(raw_vocabulary, list):
                    rejected_count = len(raw_vocabulary)
                elif raw_vocabulary is None:
                    rejected_count = 0
                else:
                    rejected_count = 1
            else:
                (
                    asr_vocabulary,
                    rejected_count,
                ) = self._sanitize_asr_vocabulary(
                    raw_vocabulary
                )

        self.sample_rate = sample_rate
        self.channels = channels
        self.encoding = encoding
        self.chunk_samples = chunk_samples
        self.client = (
            str(message["client"])
            if message.get("client")
            else self.client
        )
        self.asr_vocabulary = asr_vocabulary
        self.asr_vocabulary_rejected_count = rejected_count

    def request_metadata(
        self,
        *,
        role: ParticipantRole,
        reason: str | None = None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "encoding": self.encoding,
            "chunk_samples": self.chunk_samples,
            "client": self.client,
            "role": role.value,
        }

        if self.asr_vocabulary:
            metadata["asr_vocabulary"] = list(
                self.asr_vocabulary
            )

        if reason is not None:
            metadata["reason"] = reason

        return metadata


@dataclass(slots=True)
class InterpreterSocketState:
    consultation_id: str
    participant_id: str
    role: ParticipantRole
    language: str
    connection: Any
    audio: AudioMetadata = field(
        default_factory=AudioMetadata
    )
    connected: bool = True
    audio_budget: AudioFrameBudget = field(default_factory=AudioFrameBudget)


class InterpreterWebSocketProtocol:
    def __init__(
        self,
        *,
        adapter: InterpreterGatewayAdapter,
        failure_outbox=None,
    ):
        self.adapter = adapter
        # Opt-in only: production must upgrade its outbox schema first.
        self.failure_outbox = failure_outbox

    async def connect(
        self,
        *,
        websocket,
        authenticated_participant_id: str,
        consultation_id: str,
        role: str | ParticipantRole,
        language: str,
        trusted_asr_vocabulary: tuple[str, ...] | None = None,
    ) -> InterpreterSocketState:
        try:
            parsed_role = (
                role
                if isinstance(role, ParticipantRole)
                else ParticipantRole(str(role).lower())
            )
        except ValueError as error:
            raise InterpreterProtocolError(
                "role must be patient or doctor"
            ) from error

        consultation_id = consultation_id.strip()
        participant_id = authenticated_participant_id.strip()
        language = language.strip().lower()

        if not consultation_id:
            raise InterpreterProtocolError(
                "consultation_id cannot be empty"
            )
        if not participant_id:
            raise InterpreterProtocolError(
                "Authenticated participant cannot be empty"
            )
        if not language:
            raise InterpreterProtocolError(
                "language cannot be empty"
            )

        await websocket.accept()

        joined = await self.adapter.join(
            authenticated_participant_id=participant_id,
            consultation_id=consultation_id,
            role=parsed_role,
            language=language,
            connection=websocket,
        )

        state = InterpreterSocketState(
            consultation_id=consultation_id,
            participant_id=participant_id,
            role=parsed_role,
            language=language,
            connection=websocket,
        )

        if trusted_asr_vocabulary is not None:
            state.audio.apply_trusted_asr_vocabulary(
                trusted_asr_vocabulary
            )

        await self._send_join_status(
            websocket,
            joined,
        )

        if joined.ready:
            await self._notify_peer_ready(state)

        if self.failure_outbox is not None:
            # The caller (InterpreterWebSocketEndpoint) has already checked
            # ticket identity, role, and consultation membership. Never
            # accept consultation/recipient references from a client payload.
            await self._replay_failures(state)

        return state

    async def _replay_failures(self, state: InterpreterSocketState) -> None:
        pending = await self.failure_outbox.pending_for(
            consultation_id=state.consultation_id,
            recipient_id=state.participant_id,
            limit=50,
        )
        for row in pending:
            await state.connection.send_json({
                "type": "pipeline.failed",
                "event_id": row["event_id"],
                "code": row["reason_code"],
                "consultation_id": state.consultation_id,
                "ack_required": True,
            })

    async def _ack_failure(self, state: InterpreterSocketState,
                           event_id: object) -> None:
        if (not isinstance(event_id, str)
                or not 0 < len(event_id) <= 64):
            raise InterpreterProtocolError("Invalid failure acknowledgement")
        # A replaced/terminated socket must not confirm notification receipt.
        try:
            current = await self.adapter.connections.get(
                consultation_id=state.consultation_id,
                participant_id=state.participant_id,
            )
        except Exception as error:
            raise InterpreterProtocolError(
                "Inactive failure acknowledgement connection"
            ) from error
        if current.connection is not state.connection:
            raise InterpreterProtocolError(
                "Stale failure acknowledgement connection"
            )
        acknowledged = await self.failure_outbox.acknowledge(
            consultation_id=state.consultation_id,
            recipient_id=state.participant_id,
            event_id=event_id,
        )
        await state.connection.send_json({
            "type": "clinical.failure.acknowledged",
            "event_id": event_id,
            "acknowledged": acknowledged,
        })

    async def _send_join_status(
        self,
        websocket,
        joined: GatewayJoinStatus,
    ):
        await websocket.send_json({
            "type": (
                "interpreter.ready"
                if joined.ready
                else "interpreter.waiting"
            ),
            "consultation_id": joined.consultation_id,
            "participant_id": joined.participant_id,
            "ready": joined.ready,
            "waiting_for_peer": joined.waiting_for_peer,
            "reconnected": joined.replaced_existing,
        })

    async def _notify_peer_ready(
        self,
        state: InterpreterSocketState,
    ):
        peer = await self.adapter.connections.recipient(
            consultation_id=state.consultation_id,
            sender_id=state.participant_id,
        )
        await peer.connection.send_json({
            "type": "interpreter.ready",
            "consultation_id": state.consultation_id,
            "participant_id": (
                peer.hello.participant_id
            ),
            "ready": True,
            "waiting_for_peer": False,
            "reconnected": False,
        })

    async def handle_message(
        self,
        state: InterpreterSocketState,
        message: dict[str, Any],
    ) -> bool:
        if message.get("type") == "websocket.disconnect":
            return False

        text = message.get("text")
        if text is not None:
            return await self._handle_text(state, text)

        audio = message.get("bytes")
        if audio:
            try:
                validate_pcm16_frame(
                    audio,
                    state.audio.sample_rate,
                    state.audio.channels,
                )
            except ValueError as error:
                raise InterpreterProtocolError(
                    str(error)
                ) from error
            # Each real socket state gets a separate monotonic traffic budget.
            # Reject overload explicitly, never silently discard speech.
            budget = getattr(state, "audio_budget", None)
            if budget is not None:
                try:
                    budget.consume(
                        byte_count=len(audio),
                        sample_rate=state.audio.sample_rate,
                        channels=state.audio.channels,
                    )
                except AudioTrafficExceeded as error:
                    raise InterpreterProtocolError(str(error)) from error
            await self.adapter.push_audio(
                consultation_id=state.consultation_id,
                participant_id=state.participant_id,
                connection=state.connection,
                pcm=audio,
                sample_rate=state.audio.sample_rate,
                channels=state.audio.channels,
                metadata=state.audio.request_metadata(
                    role=state.role,
                ),
            )

        return True

    async def _handle_text(
        self,
        state: InterpreterSocketState,
        raw: str,
    ) -> bool:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as error:
            raise InterpreterProtocolError(
                "Text message must contain valid JSON"
            ) from error

        if not isinstance(message, dict):
            raise InterpreterProtocolError(
                "WebSocket message must be an object"
            )

        message_type = message.get("type")

        if (message_type == "clinical.failure.ack"
                and self.failure_outbox is not None):
            await self._ack_failure(state, message.get("event_id"))
            return True

        if message_type == "audio_meta":
            state.audio.update(message)
            await state.connection.send_json({
                "type": "audio_meta.accepted",
                "sample_rate": state.audio.sample_rate,
                "channels": state.audio.channels,
                "encoding": state.audio.encoding,
                "asr_vocabulary_count": len(
                    state.audio.asr_vocabulary
                ),
                "asr_vocabulary_rejected_count": (
                    state.audio.asr_vocabulary_rejected_count
                ),
                "asr_vocabulary_source": (
                    state.audio.asr_vocabulary_source
                ),
            })
            return True

        if message_type in {"stop", "close"}:
            await self.adapter.flush_audio(
                consultation_id=state.consultation_id,
                participant_id=state.participant_id,
                connection=state.connection,
                metadata=state.audio.request_metadata(
                    role=state.role,
                    reason=message_type,
                ),
            )
            return False

        if message_type == "flush":
            event_id = await self.adapter.flush_audio(
                consultation_id=state.consultation_id,
                participant_id=state.participant_id,
                connection=state.connection,
                metadata=state.audio.request_metadata(
                    role=state.role,
                    reason="client-flush",
                ),
            )
            await state.connection.send_json({
                "type": "interpreter.flushed",
                "event_id": event_id,
            })
            return True

        if message_type == "cancel":
            # The listener spoke over the translation, so the work
            # still in flight for them is abandoned and the new turn
            # gets the hardware.
            cancelled = await self.adapter.cancel_playback(
                consultation_id=state.consultation_id,
                participant_id=state.participant_id,
            )
            await state.connection.send_json({
                "type": "interpreter.cancelled",
                "cancelled": bool(cancelled),
            })
            return True

        if message_type in {"ping", "keepalive"}:
            # Echoing the client's own send time alongside the server
            # clock lets the client estimate the offset between the two,
            # which is the only way the network hop in the latency
            # ledger can be read across two devices.
            pong = {
                "type": "pong",
                "server_time_ms": time.time() * 1000,
            }
            client_time = message.get("client_time_ms")
            if isinstance(client_time, (int, float)):
                pong["client_time_ms"] = float(client_time)

            await state.connection.send_json(pong)
            return True

        raise InterpreterProtocolError(
            f"Unsupported message type: {message_type}"
        )

    async def disconnect(
        self,
        state: InterpreterSocketState,
    ) -> bool:
        if not state.connected:
            return False

        state.connected = False
        return await self.adapter.leave(
            consultation_id=state.consultation_id,
            participant_id=state.participant_id,
            connection=state.connection,
        )

    async def serve(
        self,
        *,
        websocket,
        authenticated_participant_id: str,
        consultation_id: str,
        role: str | ParticipantRole,
        language: str,
        trusted_asr_vocabulary: tuple[str, ...] | None = None,
    ):
        state = await self.connect(
            websocket=websocket,
            authenticated_participant_id=(
                authenticated_participant_id
            ),
            consultation_id=consultation_id,
            role=role,
            language=language,
            trusted_asr_vocabulary=trusted_asr_vocabulary,
        )

        try:
            while True:
                message = await websocket.receive()
                if not await self.handle_message(
                    state,
                    message,
                ):
                    break
        finally:
            await self.disconnect(state)
