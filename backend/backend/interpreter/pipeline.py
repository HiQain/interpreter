from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping

from .cancellation import (
    CancellationRegistry,
    CancellationToken,
    PipelineCancelled,
    PipelineKey,
)
from .config import InterpreterSettings
from .contracts import (
    AudioRequest,
    RequestContext,
    SpeechResult,
    TextRequest,
    TranslationResult,
    VoiceChunk,
    VoiceResult,
)
from .engines import (
    ASREngine,
    StreamingVoiceEngine,
    TranslationEngine,
    VoiceEngine,
)
from .model_registry import TranslationRouteSelector
from .router import ModelRouter


@dataclass(frozen=True, slots=True)
class PipelineResult:
    context: RequestContext
    speech: SpeechResult
    translation: TranslationResult | None
    voice: VoiceResult | None
    total_elapsed_ms: int
    stage_elapsed_ms: Mapping[str, int]

    @property
    def output_text(self) -> str:
        if self.translation is not None:
            return self.translation.text
        return self.speech.text

    @property
    def has_audio(self) -> bool:
        return bool(self.voice and self.voice.audio)


class PipelineCoordinator:
    def __init__(
        self,
        *,
        settings: InterpreterSettings,
        asr_router: ModelRouter[ASREngine],
        translation_router: ModelRouter[TranslationEngine],
        voice_router: ModelRouter[VoiceEngine],
        cancellation_registry: CancellationRegistry | None = None,
        translation_route_selector: TranslationRouteSelector | None = None,
        translation_routing_mode: str = "configured",
    ):
        if translation_routing_mode not in {"configured", "production"}:
            raise ValueError(
                "translation_routing_mode must be "
                "'configured' or 'production'"
            )

        self.settings = settings
        self.asr_router = asr_router
        self.translation_router = translation_router
        self.voice_router = voice_router
        self.translation_route_selector = translation_route_selector
        self.translation_routing_mode = translation_routing_mode
        self.cancellations = (
            cancellation_registry or CancellationRegistry()
        )

    async def process_audio(
        self,
        request: AudioRequest,
        *,
        direction: str,
        on_voice_chunk: Callable[[VoiceChunk], None] | None = None,
        on_transcript: Callable[
            [SpeechResult, "TranslationResult | None"],
            None,
        ] | None = None,
    ) -> PipelineResult:
        started = time.perf_counter()
        key = PipelineKey(
            session_id=request.context.session_id,
            participant_id=request.context.participant_id,
            direction=direction,
        )
        token = self.cancellations.begin(key)

        try:
            speech = await self._recognize(request, token)
            token.raise_if_cancelled()

            speech_text = speech.text.strip()
            if not speech_text:
                return self._result(
                    request.context,
                    speech,
                    translation=None,
                    voice=None,
                    started=started,
                )

            translation = None
            output_text = speech_text

            if (
                request.context.source_language
                != request.context.target_language
            ):
                translation = await self._translate(
                    TextRequest(
                        context=request.context,
                        text=speech_text,
                    ),
                    token,
                )
                token.raise_if_cancelled()
                output_text = translation.text.strip()

                if not output_text:
                    return self._result(
                        request.context,
                        speech,
                        translation=translation,
                        voice=None,
                        started=started,
                    )

            # Captions are released before synthesis, so the listener
            # can read the turn while the voice is still being made.
            if on_transcript is not None:
                try:
                    on_transcript(speech, translation)
                except Exception:
                    # A caption is worth less than the translation it
                    # describes; never fail the turn over one.
                    pass

            voice_request = TextRequest(
                context=request.context,
                text=output_text,
            )

            if on_voice_chunk is None:
                voice = await self._synthesize(
                    voice_request,
                    token,
                )
            else:
                voice = await self._synthesize_streaming(
                    voice_request,
                    token,
                    on_voice_chunk,
                )
            token.raise_if_cancelled()

            return self._result(
                request.context,
                speech,
                translation=translation,
                voice=voice,
                started=started,
            )
        finally:
            self.cancellations.complete(token)

    def cancel(
        self,
        *,
        session_id: str,
        participant_id: str,
        direction: str,
    ) -> bool:
        return self.cancellations.cancel(
            PipelineKey(
                session_id=session_id,
                participant_id=participant_id,
                direction=direction,
            )
        )

    async def _recognize(
        self,
        request: AudioRequest,
        token: CancellationToken,
    ) -> SpeechResult:
        config = self.settings.asr
        return await self.asr_router.execute(
            primary=config.provider,
            fallback=config.fallback_provider,
            timeout_ms=config.timeout_ms,
            operation=lambda engine: engine.recognize(request),
            cancellation=token,
        )

    async def _translate(
        self,
        request: TextRequest,
        token: CancellationToken,
    ) -> TranslationResult:
        config = self.settings.translation

        if self.translation_route_selector is None:
            return await self.translation_router.execute(
                primary=config.provider,
                fallback=config.fallback_provider,
                timeout_ms=config.timeout_ms,
                operation=lambda engine: engine.translate(request),
                cancellation=token,
            )

        if self.translation_routing_mode == "production":
            selection = self.translation_route_selector.select_production(
                request.context.source_language,
                request.context.target_language,
            )
        else:
            selection = self.translation_route_selector.select(
                request.context.source_language,
                request.context.target_language,
            )

        return await self.translation_router.execute_chain(
            providers=(
                selection.primary,
                selection.secondary,
                selection.fallback,
            ),
            timeout_ms=config.timeout_ms,
            operation=lambda engine: engine.translate(request),
            cancellation=token,
        )

    async def _synthesize(
        self,
        request: TextRequest,
        token: CancellationToken,
    ) -> VoiceResult:
        config = self.settings.voice
        return await self.voice_router.execute(
            primary=config.provider,
            fallback=config.fallback_provider,
            timeout_ms=config.timeout_ms,
            operation=lambda engine: engine.synthesize(request),
            cancellation=token,
        )

    async def _synthesize_streaming(
        self,
        request: TextRequest,
        token: CancellationToken,
        emit_chunk: Callable[[VoiceChunk], None],
    ) -> VoiceResult:
        config = self.settings.voice
        emitted_audio = False

        def guarded_emit(chunk: VoiceChunk) -> None:
            nonlocal emitted_audio
            token.raise_if_cancelled()
            emitted_audio = True
            emit_chunk(chunk)

        async def synthesize(engine: VoiceEngine) -> VoiceResult:
            if not isinstance(engine, StreamingVoiceEngine):
                raise TypeError(
                    "Voice provider does not support streaming"
                )

            return await engine.synthesize_streaming(
                request,
                guarded_emit,
            )

        try:
            return await self.voice_router.execute(
                primary=config.provider,
                fallback=None,
                timeout_ms=config.timeout_ms,
                operation=synthesize,
                cancellation=token,
            )
        except PipelineCancelled:
            raise
        except Exception:
            fallback = config.fallback_provider

            if (
                emitted_audio
                or not fallback
                or fallback == config.provider
            ):
                raise

            token.raise_if_cancelled()

            return await self.voice_router.execute(
                primary=fallback,
                fallback=None,
                timeout_ms=config.timeout_ms,
                operation=synthesize,
                cancellation=token,
            )

    @staticmethod
    def _result(
        context: RequestContext,
        speech: SpeechResult,
        *,
        translation: TranslationResult | None,
        voice: VoiceResult | None,
        started: float,
    ) -> PipelineResult:
        stage_times = {
            "asr": speech.elapsed_ms,
            "translation": (
                translation.elapsed_ms if translation else 0
            ),
            "voice": voice.elapsed_ms if voice else 0,
        }

        return PipelineResult(
            context=context,
            speech=speech,
            translation=translation,
            voice=voice,
            total_elapsed_ms=int(
                (time.perf_counter() - started) * 1000
            ),
            stage_elapsed_ms=stage_times,
        )
