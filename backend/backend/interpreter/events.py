from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Mapping, Protocol, runtime_checkable


class EventType(str, Enum):
    AUDIO_RECEIVED = "audio.received"
    SPEECH_RECOGNIZED = "speech.recognized"
    TRANSLATION_READY = "translation.ready"
    VOICE_READY = "voice.ready"
    VOICE_CHUNK = "voice.chunk"
    # Captions, released as soon as the words are known and before the
    # voice has been synthesised.
    TRANSCRIPT = "transcript.ready"
    PLAYBACK_CANCEL = "playback.cancel"
    PIPELINE_FAILED = "pipeline.failed"
    SESSION_CREATED = "session.created"
    SESSION_ENDED = "session.ended"
    LEARNING_CORRECTION = "learning.correction"


class StreamName(str, Enum):
    AUDIO_INPUT = "interpreter.audio.input"
    SPEECH = "interpreter.speech"
    TRANSLATION = "interpreter.translation"
    VOICE_OUTPUT = "interpreter.voice.output"
    CONTROL = "interpreter.control"
    SESSION = "interpreter.session"
    DEAD_LETTER = "interpreter.dead-letter"
    LEARNING = "interpreter.learning"


@dataclass(frozen=True, slots=True)
class InterpreterEvent:
    event_type: EventType
    session_id: str
    sender_id: str
    recipient_id: str | None
    direction: str
    sequence: int
    trace_id: str
    payload: Mapping[str, Any]
    event_id: str = field(
        default_factory=lambda: str(uuid.uuid4())
    )
    created_at: float = field(default_factory=time.time)
    attempt: int = 0
    schema_version: int = 1

    def __post_init__(self):
        if not self.session_id.strip():
            raise ValueError("Session ID cannot be empty")
        if not self.sender_id.strip():
            raise ValueError("Sender ID cannot be empty")
        if self.sequence < 0:
            raise ValueError("Sequence cannot be negative")
        if self.attempt < 0:
            raise ValueError("Attempt cannot be negative")
        if self.schema_version != 1:
            raise ValueError(
                f"Unsupported event schema: {self.schema_version}"
            )

    def retried(self) -> InterpreterEvent:
        return replace(self, attempt=self.attempt + 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "session_id": self.session_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "direction": self.direction,
            "sequence": self.sequence,
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "attempt": self.attempt,
            "payload": dict(self.payload),
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]):
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            event_id=str(data["event_id"]),
            event_type=EventType(data["event_type"]),
            session_id=str(data["session_id"]),
            sender_id=str(data["sender_id"]),
            recipient_id=(
                str(data["recipient_id"])
                if data.get("recipient_id") is not None
                else None
            ),
            direction=str(data["direction"]),
            sequence=int(data["sequence"]),
            trace_id=str(data["trace_id"]),
            created_at=float(data["created_at"]),
            attempt=int(data.get("attempt", 0)),
            payload=dict(data.get("payload") or {}),
        )

    @classmethod
    def from_json(cls, raw: str | bytes):
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        decoded = json.loads(raw)
        if not isinstance(decoded, dict):
            raise ValueError("Event JSON must contain an object")
        return cls.from_dict(decoded)


@dataclass(frozen=True, slots=True)
class EventDelivery:
    stream: StreamName
    message_id: str
    event: InterpreterEvent
    consumer_group: str
    consumer_name: str


@runtime_checkable
class EventTransport(Protocol):
    async def publish(
        self,
        stream: StreamName,
        event: InterpreterEvent,
    ) -> str: ...

    async def read(
        self,
        *,
        stream: StreamName,
        group: str,
        consumer: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[EventDelivery]: ...

    async def acknowledge(
        self,
        delivery: EventDelivery,
    ) -> None: ...

    async def fail(
        self,
        delivery: EventDelivery,
        error: Exception,
    ) -> None: ...

    async def recover_stale(
        self,
        *,
        stream: StreamName,
        group: str,
        consumer: str,
        minimum_idle_ms: int,
        count: int = 10,
    ) -> list[EventDelivery]: ...
