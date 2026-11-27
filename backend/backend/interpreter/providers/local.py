from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from ..contracts import (
    AudioRequest,
    EngineHealth,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceResult,
)


class LocalASREngine:
    def __init__(
        self,
        provider_name: str,
        recognizer: Callable[[AudioRequest], str | SpeechResult],
    ):
        self._provider_name = provider_name
        self._recognizer = recognizer

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def recognize(self, request: AudioRequest) -> SpeechResult:
        started = time.perf_counter()
        output = await asyncio.to_thread(
            self._recognizer,
            request,
        )

        if isinstance(output, SpeechResult):
            return output

        return SpeechResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            text=str(output).strip(),
            detected_language=request.context.source_language,
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=True,
            detail="local callable ready",
        )


class LocalTranslationEngine:
    def __init__(
        self,
        provider_name: str,
        translator: Callable[
            [TextRequest],
            str | TranslationResult,
        ],
    ):
        self._provider_name = provider_name
        self._translator = translator

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def translate(
        self,
        request: TextRequest,
    ) -> TranslationResult:
        started = time.perf_counter()
        output = await asyncio.to_thread(
            self._translator,
            request,
        )

        if isinstance(output, TranslationResult):
            return output

        return TranslationResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            text=str(output).strip(),
            source_language=request.context.source_language,
            target_language=request.context.target_language,
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=True,
            detail="local callable ready",
        )


class LocalVoiceEngine:
    def __init__(
        self,
        provider_name: str,
        synthesizer: Callable[[TextRequest], bytes | VoiceResult],
        *,
        sample_rate: int = 22050,
        encoding: str = "wav",
    ):
        self._provider_name = provider_name
        self._synthesizer = synthesizer
        self._sample_rate = sample_rate
        self._encoding = encoding

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def synthesize(self, request: TextRequest) -> VoiceResult:
        started = time.perf_counter()
        output = await asyncio.to_thread(
            self._synthesizer,
            request,
        )

        if isinstance(output, VoiceResult):
            return output

        return VoiceResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            audio=bytes(output),
            sample_rate=self._sample_rate,
            encoding=self._encoding,
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=True,
            detail="local callable ready",
        )
