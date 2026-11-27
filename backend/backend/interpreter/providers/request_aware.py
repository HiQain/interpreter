from __future__ import annotations

import asyncio
import time
import unicodedata
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from ..contracts import (
    AudioRequest,
    EngineHealth,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceChunk,
    VoiceResult,
)
from ..languages import (
    LanguageRegistry,
    UnsupportedLanguage,
    default_language_registry,
)


class InferenceBackendError(RuntimeError):
    pass


MAX_ASR_VOCABULARY_ITEMS = 16
MAX_ASR_VOCABULARY_ITEM_CHARS = 64
MAX_ASR_INITIAL_PROMPT_CHARS = 384


def build_asr_initial_prompt(
    metadata: Mapping[str, object],
    *,
    language: str,
) -> str | None:
    """Build a bounded Whisper prompt from trusted request metadata."""
    raw = metadata.get("asr_vocabulary")
    if not isinstance(raw, (list, tuple)):
        return None

    terms = []
    seen = set()
    urdu = str(language).lower().startswith("ur")
    prefix = (
        "طبی مشاورت۔ اہم نام اور اصطلاحات: "
        if urdu
        else "Medical consultation. Important names and terms: "
    )
    separator = "، " if urdu else ", "

    for value in raw[:MAX_ASR_VOCABULARY_ITEMS]:
        if not isinstance(value, str):
            continue

        term = unicodedata.normalize("NFKC", value)
        term = " ".join(term.split()).strip()

        if (
            not term
            or len(term) > MAX_ASR_VOCABULARY_ITEM_CHARS
            or term in seen
            or any(
                unicodedata.category(character) in {"Cc", "Cs"}
                or (
                    unicodedata.category(character) == "Cf"
                    and character not in {"\u200c", "\u200d"}
                )
                for character in term
            )
        ):
            continue

        candidate = prefix + separator.join(
            [*terms, term]
        )
        if len(candidate) > MAX_ASR_INITIAL_PROMPT_CHARS:
            break

        seen.add(term)
        terms.append(term)

    if not terms:
        return None

    return prefix + separator.join(terms)


@dataclass(frozen=True, slots=True)
class BackendSpeech:
    text: str
    detected_language: str | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class BackendAudio:
    audio: bytes
    sample_rate: int
    channels: int = 1
    encoding: str = "wav"
    duration_ms: int | None = None

    def __post_init__(self):
        if not self.audio:
            raise InferenceBackendError(
                "Voice backend returned empty audio"
            )
        if self.sample_rate <= 0:
            raise InferenceBackendError(
                "Voice sample rate must be positive"
            )
        if self.channels <= 0:
            raise InferenceBackendError(
                "Voice channels must be positive"
            )


class SpeechBackend(Protocol):
    def __call__(
        self,
        *,
        pcm: bytes,
        sample_rate: int,
        channels: int,
        language: str,
        initial_prompt: str | None = None,
    ) -> str | BackendSpeech: ...


class TranslationBackend(Protocol):
    def __call__(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
    ) -> str: ...


VoiceBackend = Callable[
    [str],
    bytes | BackendAudio,
]


class RequestAwareASREngine:
    def __init__(
        self,
        provider_name: str,
        backend: SpeechBackend,
        *,
        language_provider: str = "whisper",
        languages: LanguageRegistry = (
            default_language_registry
        ),
    ):
        self._provider_name = provider_name
        self.backend = backend
        self.language_provider = language_provider
        self.languages = languages

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def recognize(
        self,
        request: AudioRequest,
    ) -> SpeechResult:
        language = self.languages.provider_code(
            self.language_provider,
            request.context.source_language,
        )
        initial_prompt = build_asr_initial_prompt(
            request.context.metadata,
            language=language,
        )
        started = time.perf_counter()

        output = await asyncio.to_thread(
            self.backend,
            pcm=request.pcm,
            sample_rate=request.sample_rate,
            channels=request.channels,
            language=language,
            initial_prompt=initial_prompt,
        )

        if isinstance(output, BackendSpeech):
            text = output.text
            detected = (
                output.detected_language or language
            )
            confidence = output.confidence
        else:
            text = str(output)
            detected = language
            confidence = None

        return SpeechResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            text=text.strip(),
            detected_language=detected,
            confidence=confidence,
            metadata={
                "requested_language": (
                    request.context.source_language
                ),
                "provider_language": language,
                "asr_prompted": initial_prompt is not None,
            },
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=True,
            detail="request-aware ASR backend configured",
        )


class RequestAwareTranslationEngine:
    def __init__(
        self,
        provider_name: str,
        backend: TranslationBackend,
        *,
        language_provider: str = "nllb",
        languages: LanguageRegistry = (
            default_language_registry
        ),
    ):
        self._provider_name = provider_name
        self.backend = backend
        self.language_provider = language_provider
        self.languages = languages

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def translate(
        self,
        request: TextRequest,
    ) -> TranslationResult:
        source = self.languages.provider_code(
            self.language_provider,
            request.context.source_language,
        )
        target = self.languages.provider_code(
            self.language_provider,
            request.context.target_language,
        )
        started = time.perf_counter()

        output = await asyncio.to_thread(
            self.backend,
            text=request.text,
            source_language=source,
            target_language=target,
        )

        return TranslationResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            text=str(output).strip(),
            source_language=(
                request.context.source_language
            ),
            target_language=(
                request.context.target_language
            ),
            metadata={
                "provider_source_language": source,
                "provider_target_language": target,
            },
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=True,
            detail=(
                "request-aware translation backend configured"
            ),
        )


class RoutedVoiceEngine:
    def __init__(
        self,
        provider_name: str,
        voices: dict[str, VoiceBackend],
        *,
        languages: LanguageRegistry = (
            default_language_registry
        ),
        default_sample_rate: int = 22050,
    ):
        if default_sample_rate <= 0:
            raise ValueError(
                "default_sample_rate must be positive"
            )

        self._provider_name = provider_name
        self.languages = languages
        self.default_sample_rate = default_sample_rate
        # Keys are either "ur" or "ur:doctor". A role-scoped voice lets
        # each speaker keep a distinct voice in the listener's language,
        # instead of every turn being spoken by one shared voice.
        self.voices = {}
        for key, backend in voices.items():
            language, separator, role = str(key).partition(":")
            resolved = self.languages.resolve(language).code
            role = role.strip().lower()
            self.voices[
                f"{resolved}:{role}" if separator and role else resolved
            ] = backend

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def _select(self, request: TextRequest):
        language = self.languages.resolve(
            request.context.target_language
        )

        role = str(
            request.context.metadata.get("speaker_role") or ""
        ).strip().lower()

        if role:
            backend = self.voices.get(f"{language.code}:{role}")
            if backend is not None:
                return backend, language

        backend = self.voices.get(language.code)
        if backend is None:
            raise UnsupportedLanguage(
                f"No voice configured for: {language.code}"
            )

        return backend, language

    async def synthesize(
        self,
        request: TextRequest,
    ) -> VoiceResult:
        backend, language = self._select(request)

        started = time.perf_counter()
        output = await asyncio.to_thread(
            backend,
            request.text,
        )

        if isinstance(output, BackendAudio):
            audio = output.audio
            sample_rate = output.sample_rate
            channels = output.channels
            encoding = output.encoding
            duration_ms = output.duration_ms
        else:
            audio = bytes(output)
            if not audio:
                raise InferenceBackendError(
                    "Voice backend returned empty audio"
                )
            sample_rate = self.default_sample_rate
            channels = 1
            encoding = "wav"
            duration_ms = None

        return VoiceResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            audio=audio,
            sample_rate=sample_rate,
            channels=channels,
            encoding=encoding,
            duration_ms=duration_ms,
            metadata={
                "voice_language": language.code,
            },
        )

    async def synthesize_streaming(
        self,
        request: TextRequest,
        emit_chunk: Callable[[VoiceChunk], None],
    ) -> VoiceResult:
        backend, language = self._select(request)

        stream_backend = getattr(
            backend,
            "stream",
            None,
        )

        if not callable(stream_backend):
            raise InferenceBackendError(
                "Voice backend does not support streaming"
            )

        started = time.perf_counter()

        def forward_chunk(
            output: BackendAudio,
            chunk_index: int,
        ) -> None:
            if not isinstance(output, BackendAudio):
                raise InferenceBackendError(
                    "Streaming voice backend must emit BackendAudio"
                )

            emit_chunk(
                VoiceChunk(
                    provider=self.provider_name,
                    audio=output.audio,
                    sample_rate=output.sample_rate,
                    channels=output.channels,
                    encoding=output.encoding,
                    chunk_index=chunk_index,
                    is_final=False,
                    metadata={
                        "voice_language": language.code,
                    },
                )
            )

        output = await asyncio.to_thread(
            stream_backend,
            request.text,
            forward_chunk,
        )

        if not isinstance(output, BackendAudio):
            raise InferenceBackendError(
                "Streaming voice backend must return BackendAudio"
            )

        return VoiceResult(
            provider=self.provider_name,
            elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            audio=output.audio,
            sample_rate=output.sample_rate,
            channels=output.channels,
            encoding=output.encoding,
            duration_ms=output.duration_ms,
            metadata={
                "voice_language": language.code,
            },
        )

    async def health(self) -> EngineHealth:
        return EngineHealth(
            provider=self.provider_name,
            available=bool(self.voices),
            detail=(
                "configured voice languages: "
                + ",".join(sorted(self.voices))
            ),
        )

    def close(self):
        closed = set()

        for backend in self.voices.values():
            identity = id(backend)
            if identity in closed:
                continue

            closed.add(identity)
            close = getattr(backend, "close", None)

            if callable(close):
                close()


def register_translation_backends(
    catalog,
    backends: dict[str, tuple[TranslationBackend, str]],
    *,
    languages: LanguageRegistry = default_language_registry,
):
    for provider_name, (
        backend,
        language_provider,
    ) in backends.items():
        catalog.register_translation(
            RequestAwareTranslationEngine(
                provider_name,
                backend,
                language_provider=language_provider,
                languages=languages,
            )
        )
    return catalog


def build_request_aware_catalog(
    *,
    asr_backend: SpeechBackend,
    translation_backend: TranslationBackend,
    voice_backends: dict[str, VoiceBackend],
    asr_provider: str = "local_whisper",
    translation_provider: str = "local_nllb",
    translation_language_provider: str = "nllb",
    voice_provider: str = "local_piper",
    languages: LanguageRegistry = default_language_registry,
):
    # Lazy import avoids:
    # factory -> providers -> request_aware -> factory
    from ..factory import ProviderCatalog

    catalog = ProviderCatalog()
    catalog.register_asr(
        RequestAwareASREngine(
            asr_provider,
            asr_backend,
            languages=languages,
        )
    )
    catalog.register_translation(
        RequestAwareTranslationEngine(
            translation_provider,
            translation_backend,
            language_provider=translation_language_provider,
            languages=languages,
        )
    )
    catalog.register_voice(
        RoutedVoiceEngine(
            voice_provider,
            voice_backends,
            languages=languages,
        )
    )
    return catalog
