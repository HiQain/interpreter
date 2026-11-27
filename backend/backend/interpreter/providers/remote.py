from __future__ import annotations

import asyncio
import base64
import json
import time
import urllib.error
import urllib.request
from typing import Any

from ..contracts import (
    AudioRequest,
    EngineHealth,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceResult,
)


class RemoteProviderError(RuntimeError):
    pass


class _RemoteJSONProvider:
    def __init__(
        self,
        provider_name: str,
        endpoint: str,
        *,
        api_key: str | None = None,
        request_timeout_ms: int = 15000,
    ):
        self._provider_name = provider_name
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.request_timeout_ms = request_timeout_ms

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.request_timeout_ms / 1000,
            ) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(
                "utf-8",
                errors="replace",
            )
            raise RemoteProviderError(
                f"HTTP {error.code}: {detail[:500]}"
            ) from error
        except urllib.error.URLError as error:
            raise RemoteProviderError(
                f"Remote provider unavailable: {error.reason}"
            ) from error

        try:
            decoded = json.loads(body)
        except json.JSONDecodeError as error:
            raise RemoteProviderError(
                "Remote provider returned invalid JSON"
            ) from error

        if not isinstance(decoded, dict):
            raise RemoteProviderError(
                "Remote provider response must be an object"
            )

        return decoded

    async def _request(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], int]:
        started = time.perf_counter()
        response = await asyncio.to_thread(
            self._post,
            payload,
        )
        elapsed_ms = int(
            (time.perf_counter() - started) * 1000
        )
        return response, elapsed_ms

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=True,
            detail=f"configured remote endpoint: {self.endpoint}",
        )


def _context_payload(request) -> dict[str, Any]:
    context = request.context
    return {
        "session_id": context.session_id,
        "participant_id": context.participant_id,
        "sequence": context.sequence,
        "source_language": context.source_language,
        "target_language": context.target_language,
        "trace_id": context.trace_id,
        "metadata": dict(context.metadata),
    }


class RemoteASREngine(_RemoteJSONProvider):
    async def recognize(self, request: AudioRequest) -> SpeechResult:
        response, elapsed_ms = await self._request(
            {
                "context": _context_payload(request),
                "audio_b64": base64.b64encode(
                    request.pcm
                ).decode("ascii"),
                "sample_rate": request.sample_rate,
                "channels": request.channels,
                "encoding": request.encoding,
            }
        )

        return SpeechResult(
            provider=self.provider_name,
            elapsed_ms=elapsed_ms,
            text=str(response.get("text", "")).strip(),
            detected_language=response.get(
                "detected_language"
            ),
            confidence=response.get("confidence"),
            is_final=bool(response.get("is_final", True)),
            metadata=response.get("metadata") or {},
        )


class RemoteTranslationEngine(_RemoteJSONProvider):
    async def translate(
        self,
        request: TextRequest,
    ) -> TranslationResult:
        response, elapsed_ms = await self._request(
            {
                "context": _context_payload(request),
                "text": request.text,
            }
        )

        return TranslationResult(
            provider=self.provider_name,
            elapsed_ms=elapsed_ms,
            text=str(response.get("text", "")).strip(),
            source_language=request.context.source_language,
            target_language=request.context.target_language,
            metadata=response.get("metadata") or {},
        )


class RemoteVoiceEngine(_RemoteJSONProvider):
    async def synthesize(self, request: TextRequest) -> VoiceResult:
        response, elapsed_ms = await self._request(
            {
                "context": _context_payload(request),
                "text": request.text,
            }
        )

        encoded_audio = response.get("audio_b64")
        if not encoded_audio:
            raise RemoteProviderError(
                "Remote voice response is missing audio_b64"
            )

        try:
            audio = base64.b64decode(
                encoded_audio,
                validate=True,
            )
        except Exception as error:
            raise RemoteProviderError(
                "Remote voice returned invalid audio_b64"
            ) from error

        return VoiceResult(
            provider=self.provider_name,
            elapsed_ms=elapsed_ms,
            audio=audio,
            sample_rate=int(
                response.get("sample_rate", 22050)
            ),
            channels=int(response.get("channels", 1)),
            encoding=str(response.get("encoding", "wav")),
            duration_ms=response.get("duration_ms"),
            metadata=response.get("metadata") or {},
        )
