from __future__ import annotations

import asyncio
import math
import struct
import time
import uuid
from dataclasses import dataclass
from typing import Protocol

from .contracts import AudioRequest, RequestContext, TextRequest


class CatalogLike(Protocol):
    # Structural, not the concrete ProviderCatalog, so that config can
    # import this module without a config -> warmup -> factory cycle.
    asr: dict
    translation: dict
    voice: dict

WARMUP_SAMPLE_RATE = 16000
WARMUP_AUDIO_MS = 300
WARMUP_TONE_HZ = 220.0
WARMUP_TONE_AMPLITUDE = 0.05

# Probe text stays short so a cold model still returns quickly, and
# carries no terminal Urdu full stop, which makes Parler hallucinate
# a trailing sound.
_PROBE_TEXT = {
    "ur": "یہ ایک مختصر جانچ ہے",
    "en": "This is a short warm up check",
}
_DEFAULT_PROBE_TEXT = "warm up"


@dataclass(frozen=True, slots=True)
class WarmupLanguagePair:
    source: str
    target: str

    def __post_init__(self):
        if not self.source.strip():
            raise ValueError("Warmup source language cannot be empty")
        if not self.target.strip():
            raise ValueError("Warmup target language cannot be empty")


@dataclass(frozen=True, slots=True)
class WarmupStageResult:
    stage: str
    provider: str
    elapsed_ms: int
    ok: bool
    detail: str = ""


@dataclass(frozen=True, slots=True)
class WarmupReport:
    results: tuple[WarmupStageResult, ...]
    elapsed_ms: int

    @property
    def ok(self) -> bool:
        return all(result.ok for result in self.results)

    @property
    def failures(self) -> tuple[WarmupStageResult, ...]:
        return tuple(
            result for result in self.results if not result.ok
        )


def probe_audio(
    *,
    sample_rate: int = WARMUP_SAMPLE_RATE,
    duration_ms: int = WARMUP_AUDIO_MS,
) -> bytes:
    """Faint tone rather than silence, so ASR runs its full decode path."""
    frames = int(sample_rate * duration_ms / 1000)
    samples = bytearray()

    for index in range(frames):
        value = WARMUP_TONE_AMPLITUDE * math.sin(
            2 * math.pi * WARMUP_TONE_HZ * index / sample_rate
        )
        samples += struct.pack("<h", int(value * 32767))

    return bytes(samples)


def probe_text(language: str) -> str:
    return _PROBE_TEXT.get(
        language.strip().lower(),
        _DEFAULT_PROBE_TEXT,
    )


class WarmupCoordinator:
    """Forces every configured model to load and run once at startup.

    Every backend in this codebase loads lazily on first use, so without
    this the first real utterance of a consultation pays for model load,
    CUDA kernel setup and the Parler subprocess spawn.
    """

    def __init__(
        self,
        *,
        catalog: CatalogLike,
        pairs: tuple[WarmupLanguagePair, ...],
    ):
        if not pairs:
            raise ValueError(
                "Warmup requires at least one language pair"
            )

        self.catalog = catalog
        self.pairs = tuple(pairs)
        self._report: WarmupReport | None = None
        self._lock = asyncio.Lock()

    @property
    def completed(self) -> bool:
        return self._report is not None

    @property
    def report(self) -> WarmupReport | None:
        return self._report

    async def run(self) -> WarmupReport:
        async with self._lock:
            if self._report is not None:
                return self._report

            started = time.perf_counter()
            results: list[WarmupStageResult] = []

            results.extend(await self._warm_asr())
            results.extend(await self._warm_translation())
            results.extend(await self._warm_voice())

            self._report = WarmupReport(
                results=tuple(results),
                elapsed_ms=int(
                    (time.perf_counter() - started) * 1000
                ),
            )
            return self._report

    async def _warm_asr(self) -> list[WarmupStageResult]:
        if not self.catalog.asr:
            return [_missing("asr")]

        pcm = probe_audio()
        results = []

        # ASR is directed by the spoken language, so one probe per
        # distinct source language is enough.
        for language in self._unique(
            pair.source for pair in self.pairs
        ):
            for provider, engine in self.catalog.asr.items():
                results.append(
                    await _timed(
                        "asr",
                        provider,
                        lambda engine=engine, language=language: (
                            engine.recognize(
                                AudioRequest(
                                    context=self._context(
                                        language,
                                        language,
                                    ),
                                    pcm=pcm,
                                    sample_rate=WARMUP_SAMPLE_RATE,
                                    channels=1,
                                )
                            )
                        ),
                    )
                )

        return results

    async def _warm_translation(self) -> list[WarmupStageResult]:
        if not self.catalog.translation:
            return [_missing("translation")]

        results = []

        # Translation models are directional, so every pair is warmed.
        for pair in self.pairs:
            for provider, engine in self.catalog.translation.items():
                results.append(
                    await _timed(
                        "translation",
                        provider,
                        lambda engine=engine, pair=pair: (
                            engine.translate(
                                TextRequest(
                                    context=self._context(
                                        pair.source,
                                        pair.target,
                                    ),
                                    text=probe_text(pair.source),
                                )
                            )
                        ),
                    )
                )

        return results

    async def _warm_voice(self) -> list[WarmupStageResult]:
        if not self.catalog.voice:
            return [_missing("voice")]

        results = []

        # Voices are selected by target language, so one probe each.
        for language in self._unique(
            pair.target for pair in self.pairs
        ):
            for provider, engine in self.catalog.voice.items():
                results.append(
                    await _timed(
                        "voice",
                        provider,
                        lambda engine=engine, language=language: (
                            engine.synthesize(
                                TextRequest(
                                    context=self._context(
                                        language,
                                        language,
                                    ),
                                    text=probe_text(language),
                                )
                            )
                        ),
                    )
                )

        return results

    @staticmethod
    def _unique(values) -> list[str]:
        seen = []
        for value in values:
            if value not in seen:
                seen.append(value)
        return seen

    @staticmethod
    def _context(
        source_language: str,
        target_language: str,
    ) -> RequestContext:
        return RequestContext(
            session_id="meduno-warmup",
            participant_id="meduno-warmup",
            sequence=0,
            source_language=source_language,
            target_language=target_language,
            trace_id=str(uuid.uuid4()),
            metadata={"warmup": True},
        )


def _missing(stage: str) -> WarmupStageResult:
    return WarmupStageResult(
        stage=stage,
        provider="none",
        elapsed_ms=0,
        ok=False,
        detail=f"No {stage} provider registered",
    )


async def _timed(stage: str, provider: str, operation):
    started = time.perf_counter()
    try:
        await operation()
    except Exception as error:  # Warmup must never block startup.
        return WarmupStageResult(
            stage=stage,
            provider=provider,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            ok=False,
            detail=f"{type(error).__name__}: {error}",
        )

    return WarmupStageResult(
        stage=stage,
        provider=provider,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        ok=True,
    )
