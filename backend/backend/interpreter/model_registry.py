from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ModelTask(str, Enum):
    ASR = "asr"
    TRANSLATION = "translation"
    VOICE = "voice"
    LIP_SYNC = "lip_sync"


class CommercialUseStatus(str, Enum):
    APPROVED = "approved"
    REVIEW_REQUIRED = "review_required"
    EXPERIMENTAL_ONLY = "experimental_only"


class ModelRegistryError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ModelDescriptor:
    model_id: str
    model_name: str
    provider: str
    model_version: str
    task: ModelTask
    supported_languages: tuple[str, ...] = ()
    supported_language_pairs: tuple[tuple[str, str], ...] = ()
    verified_languages: tuple[str, ...] = ()
    license: str | None = None
    commercial_use_status: CommercialUseStatus = (
        CommercialUseStatus.REVIEW_REQUIRED
    )
    vram_requirement_mb: int | None = None
    average_latency_ms: int | None = None
    benchmark_score: float | None = None
    enabled: bool = True
    fallback_priority: int = 100
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        for field_name, value in (
            ("model_id", self.model_id),
            ("model_name", self.model_name),
            ("provider", self.provider),
            ("model_version", self.model_version),
        ):
            if not value.strip():
                raise ModelRegistryError(
                    f"{field_name} cannot be empty"
                )

        if (
            self.vram_requirement_mb is not None
            and self.vram_requirement_mb < 0
        ):
            raise ModelRegistryError(
                "vram_requirement_mb cannot be negative"
            )

        if (
            self.average_latency_ms is not None
            and self.average_latency_ms < 0
        ):
            raise ModelRegistryError(
                "average_latency_ms cannot be negative"
            )


@dataclass(frozen=True, slots=True)
class LanguagePairRoute:
    source_language: str
    target_language: str
    primary: str
    secondary: str | None = None
    fallback: str | None = None

    def __post_init__(self):
        if not self.source_language.strip():
            raise ModelRegistryError(
                "source_language cannot be empty"
            )
        if not self.target_language.strip():
            raise ModelRegistryError(
                "target_language cannot be empty"
            )
        if not self.primary.strip():
            raise ModelRegistryError(
                "primary model cannot be empty"
            )


class ModelRegistry:
    def __init__(self):
        self._models: dict[str, ModelDescriptor] = {}
        self._translation_routes: dict[
            tuple[str, str],
            LanguagePairRoute,
        ] = {}

    def register(self, model: ModelDescriptor) -> None:
        if model.model_id in self._models:
            raise ModelRegistryError(
                f"Duplicate model_id: {model.model_id}"
            )
        self._models[model.model_id] = model

    def get(self, model_id: str) -> ModelDescriptor:
        try:
            return self._models[model_id]
        except KeyError as error:
            raise ModelRegistryError(
                f"Unknown model_id: {model_id}"
            ) from error

    def translation_models_for_pair(
        self,
        source_language: str,
        target_language: str,
    ) -> tuple[ModelDescriptor, ...]:
        source = self._language_key(source_language)
        target = self._language_key(target_language)

        eligible = []

        for model in self._models.values():
            if model.task is not ModelTask.TRANSLATION:
                continue
            if not model.enabled:
                continue

            if model.supported_language_pairs:
                supported_pairs = {
                    (
                        self._language_key(pair_source),
                        self._language_key(pair_target),
                    )
                    for pair_source, pair_target
                    in model.supported_language_pairs
                }

                if (source, target) not in supported_pairs:
                    continue
            else:
                supported = {
                    self._language_key(language)
                    for language in model.supported_languages
                }

                if source not in supported or target not in supported:
                    continue

            eligible.append(model)

        return tuple(eligible)

    def production_translation_models_for_pair(
        self,
        source_language: str,
        target_language: str,
    ) -> tuple[ModelDescriptor, ...]:
        source = self._language_key(source_language)
        target = self._language_key(target_language)

        approved = [
            model
            for model in self.translation_models_for_pair(
                source_language,
                target_language,
            )
            if model.commercial_use_status
            is CommercialUseStatus.APPROVED
        ]

        return tuple(
            sorted(
                approved,
                key=lambda model: (
                    not self._is_verified_for_pair(
                        model,
                        source,
                        target,
                    ),
                    model.fallback_priority,
                ),
            )
        )

    def register_translation_route(
        self,
        route: LanguagePairRoute,
    ) -> None:
        key = self._pair_key(
            route.source_language,
            route.target_language,
        )

        if key in self._translation_routes:
            raise ModelRegistryError(
                "Duplicate translation route: "
                f"{route.source_language} -> "
                f"{route.target_language}"
            )

        for model_id in (
            route.primary,
            route.secondary,
            route.fallback,
        ):
            if model_id is None:
                continue

            model = self.get(model_id)
            if model.task is not ModelTask.TRANSLATION:
                raise ModelRegistryError(
                    f"Model is not a translation model: "
                    f"{model_id}"
                )

        self._translation_routes[key] = route

    def translation_route(
        self,
        source_language: str,
        target_language: str,
    ) -> LanguagePairRoute:
        key = self._pair_key(
            source_language,
            target_language,
        )

        try:
            return self._translation_routes[key]
        except KeyError as error:
            raise ModelRegistryError(
                "No translation route configured for: "
                f"{source_language} -> {target_language}"
            ) from error

    @property
    def models(self) -> tuple[ModelDescriptor, ...]:
        return tuple(self._models.values())

    @classmethod
    def _is_verified_for_pair(
        cls,
        model: ModelDescriptor,
        source_language: str,
        target_language: str,
    ) -> bool:
        verified = {
            cls._language_key(language)
            for language in model.verified_languages
        }
        return (
            source_language in verified
            and target_language in verified
        )

    @staticmethod
    def _language_key(language: str) -> str:
        return language.strip().lower().replace("_", "-")

    @classmethod
    def _pair_key(
        cls,
        source_language: str,
        target_language: str,
    ) -> tuple[str, str]:
        return (
            cls._language_key(source_language),
            cls._language_key(target_language),
        )


@dataclass(frozen=True, slots=True)
class TranslationRouteSelection:
    primary: str
    secondary: str | None = None
    fallback: str | None = None


class TranslationRouteSelector:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def select(
        self,
        source_language: str,
        target_language: str,
    ) -> TranslationRouteSelection:
        route = self.registry.translation_route(
            source_language,
            target_language,
        )

        return TranslationRouteSelection(
            primary=self._provider(route.primary),
            secondary=self._optional_provider(
                route.secondary
            ),
            fallback=self._optional_provider(
                route.fallback
            ),
        )

    def select_production(
        self,
        source_language: str,
        target_language: str,
    ) -> TranslationRouteSelection:
        models = self.registry.production_translation_models_for_pair(
            source_language,
            target_language,
        )

        if not models:
            raise ModelRegistryError(
                "No production translation model available for: "
                f"{source_language} -> {target_language}"
            )

        providers = tuple(model.provider for model in models[:3])

        return TranslationRouteSelection(
            primary=providers[0],
            secondary=(
                providers[1]
                if len(providers) > 1
                else None
            ),
            fallback=(
                providers[2]
                if len(providers) > 2
                else None
            ),
        )

    def _provider(self, model_id: str) -> str:
        model = self.registry.get(model_id)

        if not model.enabled:
            raise ModelRegistryError(
                f"Model is disabled: {model_id}"
            )

        return model.provider

    def _optional_provider(
        self,
        model_id: str | None,
    ) -> str | None:
        if model_id is None:
            return None
        return self._provider(model_id)
