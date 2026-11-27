from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

from .config import EngineSettings, InterpreterSettings
from .contracts import EngineMode
from .engines import ASREngine, TranslationEngine, VoiceEngine
from .model_registry import TranslationRouteSelector
from .pipeline import PipelineCoordinator
from .providers import (
    RemoteASREngine,
    RemoteTranslationEngine,
    RemoteVoiceEngine,
)
from .router import ModelRouter


class RuntimeConfigurationError(RuntimeError):
    pass


@dataclass(slots=True)
class ProviderCatalog:
    asr: dict[str, ASREngine] = field(default_factory=dict)
    translation: dict[str, TranslationEngine] = field(
        default_factory=dict
    )
    voice: dict[str, VoiceEngine] = field(default_factory=dict)

    def register_asr(self, engine: ASREngine):
        self._register(self.asr, engine.provider_name, engine, "ASR")

    def register_translation(self, engine: TranslationEngine):
        self._register(
            self.translation,
            engine.provider_name,
            engine,
            "translation",
        )

    def register_voice(self, engine: VoiceEngine):
        self._register(
            self.voice,
            engine.provider_name,
            engine,
            "voice",
        )

    @staticmethod
    def _register(target, name, engine, stage):
        if not name or not name.strip():
            raise RuntimeConfigurationError(
                f"{stage} provider name cannot be empty"
            )
        if name in target:
            raise RuntimeConfigurationError(
                f"Duplicate {stage} provider: {name}"
            )
        target[name] = engine

    def close(self):
        closed = set()

        for providers in (
            self.asr,
            self.translation,
            self.voice,
        ):
            for engine in providers.values():
                identity = id(engine)
                if identity in closed:
                    continue

                closed.add(identity)
                close = getattr(engine, "close", None)

                if callable(close):
                    close()


def build_pipeline(
    settings: InterpreterSettings,
    *,
    catalog: ProviderCatalog | None = None,
    api_keys: Mapping[str, str] | None = None,
    translation_route_selector: TranslationRouteSelector | None = None,
    translation_routing_mode: str = "configured",
) -> PipelineCoordinator:
    catalog = catalog or ProviderCatalog()
    api_keys = api_keys or {}

    asr_router = ModelRouter[ASREngine]("asr")
    translation_router = ModelRouter[TranslationEngine]("translation")
    voice_router = ModelRouter[VoiceEngine]("voice")

    asr_primary = _resolve_asr(
        settings.asr,
        catalog,
        api_keys,
    )
    translation_primary = _resolve_translation(
        settings.translation,
        catalog,
        api_keys,
    )
    voice_primary = _resolve_voice(
        settings.voice,
        catalog,
        api_keys,
    )

    asr_router.register(asr_primary.provider_name, asr_primary)
    translation_router.register(
        translation_primary.provider_name,
        translation_primary,
    )

    if translation_route_selector is not None:
        for provider_name, translation_engine in catalog.translation.items():
            if translation_router.has_provider(provider_name):
                continue
            translation_router.register(
                provider_name,
                translation_engine,
            )

    voice_router.register(
        voice_primary.provider_name,
        voice_primary,
    )

    _register_fallback(
        router=asr_router,
        fallback=settings.asr.fallback_provider,
        providers=catalog.asr,
        stage="ASR",
    )
    _register_fallback(
        router=translation_router,
        fallback=settings.translation.fallback_provider,
        providers=catalog.translation,
        stage="translation",
    )
    _register_fallback(
        router=voice_router,
        fallback=settings.voice.fallback_provider,
        providers=catalog.voice,
        stage="voice",
    )

    return PipelineCoordinator(
        settings=settings,
        asr_router=asr_router,
        translation_router=translation_router,
        voice_router=voice_router,
        translation_route_selector=translation_route_selector,
        translation_routing_mode=translation_routing_mode,
    )


def api_keys_from_env() -> dict[str, str]:
    result = {}

    for stage in ("ASR", "TRANSLATION", "VOICE"):
        value = os.getenv(f"MEDUNO_{stage}_API_KEY")
        if value and value.strip():
            result[stage.lower()] = value.strip()

    return result


def _resolve_asr(
    config: EngineSettings,
    catalog: ProviderCatalog,
    api_keys: Mapping[str, str],
) -> ASREngine:
    if config.mode is EngineMode.REMOTE:
        return RemoteASREngine(
            config.provider,
            _required_endpoint(config, "ASR"),
            api_key=api_keys.get("asr"),
            request_timeout_ms=config.timeout_ms,
        )
    return _required_local(catalog.asr, config.provider, "ASR")


def _resolve_translation(
    config: EngineSettings,
    catalog: ProviderCatalog,
    api_keys: Mapping[str, str],
) -> TranslationEngine:
    if config.mode is EngineMode.REMOTE:
        return RemoteTranslationEngine(
            config.provider,
            _required_endpoint(config, "translation"),
            api_key=api_keys.get("translation"),
            request_timeout_ms=config.timeout_ms,
        )
    return _required_local(
        catalog.translation,
        config.provider,
        "translation",
    )


def _resolve_voice(
    config: EngineSettings,
    catalog: ProviderCatalog,
    api_keys: Mapping[str, str],
) -> VoiceEngine:
    if config.mode is EngineMode.REMOTE:
        return RemoteVoiceEngine(
            config.provider,
            _required_endpoint(config, "voice"),
            api_key=api_keys.get("voice"),
            request_timeout_ms=config.timeout_ms,
        )
    return _required_local(catalog.voice, config.provider, "voice")


def _required_endpoint(
    config: EngineSettings,
    stage: str,
) -> str:
    if not config.endpoint:
        raise RuntimeConfigurationError(
            f"Remote {stage} provider requires an endpoint"
        )
    return config.endpoint


def _required_local(providers, provider: str, stage: str):
    try:
        return providers[provider]
    except KeyError as error:
        raise RuntimeConfigurationError(
            f"Local {stage} provider is not registered: {provider}"
        ) from error


def _register_fallback(
    *,
    router,
    fallback: str | None,
    providers,
    stage: str,
):
    if not fallback:
        return

    if fallback in router._engines:
        return

    try:
        engine = providers[fallback]
    except KeyError as error:
        raise RuntimeConfigurationError(
            f"Fallback {stage} provider is not registered: {fallback}"
        ) from error

    router.register(fallback, engine)
