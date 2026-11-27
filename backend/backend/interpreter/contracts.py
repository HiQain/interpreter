from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class EngineMode(str, Enum):
    LOCAL = "local"
    REMOTE = "remote"


@dataclass(frozen=True, slots=True)
class RequestContext:
    session_id: str
    participant_id: str
    sequence: int
    source_language: str
    target_language: str
    trace_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AudioRequest:
    context: RequestContext
    pcm: bytes
    sample_rate: int
    channels: int = 1
    encoding: str = "pcm_s16le"


@dataclass(frozen=True, slots=True)
class TextRequest:
    context: RequestContext
    text: str


@dataclass(frozen=True, slots=True)
class EngineResult:
    provider: str
    elapsed_ms: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SpeechResult(EngineResult):
    text: str = ""
    detected_language: str | None = None
    confidence: float | None = None
    is_final: bool = True


@dataclass(frozen=True, slots=True)
class TranslationResult(EngineResult):
    text: str = ""
    source_language: str = ""
    target_language: str = ""


@dataclass(frozen=True, slots=True)
class VoiceChunk:
    provider: str
    audio: bytes
    sample_rate: int
    channels: int = 1
    encoding: str = "pcm_s16le"
    chunk_index: int = 0
    is_final: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VoiceResult(EngineResult):
    audio: bytes = b""
    sample_rate: int = 22050
    channels: int = 1
    encoding: str = "wav"
    duration_ms: int | None = None


@dataclass(frozen=True, slots=True)
class EngineHealth:
    provider: str
    available: bool
    detail: str = ""
    latency_ms: int | None = None
