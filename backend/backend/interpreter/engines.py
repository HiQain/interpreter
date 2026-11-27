from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from .contracts import (
    AudioRequest,
    EngineHealth,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceChunk,
    VoiceResult,
)


@runtime_checkable
class ASREngine(Protocol):
    @property
    def provider_name(self) -> str: ...

    async def recognize(self, request: AudioRequest) -> SpeechResult: ...

    async def health(self) -> EngineHealth: ...


@runtime_checkable
class TranslationEngine(Protocol):
    @property
    def provider_name(self) -> str: ...

    async def translate(
        self,
        request: TextRequest,
    ) -> TranslationResult: ...

    async def health(self) -> EngineHealth: ...


@runtime_checkable
class VoiceEngine(Protocol):
    @property
    def provider_name(self) -> str: ...

    async def synthesize(self, request: TextRequest) -> VoiceResult: ...

    async def health(self) -> EngineHealth: ...



@runtime_checkable
class StreamingVoiceEngine(VoiceEngine, Protocol):
    async def synthesize_streaming(
        self,
        request: TextRequest,
        emit_chunk: Callable[[VoiceChunk], None],
    ) -> VoiceResult: ...
