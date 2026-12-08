from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from interpreter.model_registry import (
    CommercialUseStatus,
    LanguagePairRoute,
    ModelDescriptor,
    ModelRegistry,
    ModelTask,
)

from .model_backends import (
    LazyIndicTrans2Backend,
    LazyFasterWhisperBackend,
    LazyNLLBBackend,
    LazyTranslateGemmaBackend,
    LazyParlerVoiceBackend,
    LazyPiperVoiceBackend,
    ParlerSubprocessSynthesizer,
    LazyWhisperBackend,
)
from .request_aware import (
    build_request_aware_catalog,
    register_translation_backends,
)


class LocalModelConfigurationError(ValueError):
    pass


def _value(
    environment: Mapping[str, str],
    name: str,
    default: str = "",
) -> str:
    raw = environment.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip()


def _positive_int(
    environment: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    try:
        value = int(_value(environment, name, str(default)))
    except ValueError as error:
        raise LocalModelConfigurationError(
            f"{name} must be an integer"
        ) from error

    if value <= 0:
        raise LocalModelConfigurationError(
            f"{name} must be positive"
        )
    return value


def _positive_float(
    value,
    *,
    name: str,
    default: float,
) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise LocalModelConfigurationError(
            f"{name} must be numeric"
        ) from error

    if parsed <= 0:
        raise LocalModelConfigurationError(
            f"{name} must be positive"
        )
    return parsed


def _boolean(value, default=False) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in {
        "1", "true", "yes", "on",
    }


@dataclass(frozen=True, slots=True)
class TranslationModelSettings:
    provider: str
    model: str
    model_version: str = "configured"
    language_provider: str = ""
    device: str = "cpu"
    max_new_tokens: int = 64
    num_beams: int = 1
    supported_languages: tuple[str, ...] = ()
    supported_language_pairs: tuple[tuple[str, str], ...] = ()
    verified_languages: tuple[str, ...] = ()
    license: str | None = None
    commercial_use_status: str = "review_required"
    fallback_priority: int = 100
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class PiperVoiceSettings:
    language: str
    model_path: str
    config_path: str | None = None
    use_cuda: bool = False
    length_scale: float = 1.0
    volume: float = 1.0


# Parler samples while generating, so without a fixed seed the same
# speaker came out sounding different from one turn to the next.
DEFAULT_PARLER_SEED = 0

# Both run the same Whisper weights; they differ only in the runtime
# that executes them, so a deployment switches engines without changing
# what the model is asked to transcribe.
_LOCAL_ASR_PROVIDERS = frozenset(
    {"local_whisper", "local_faster_whisper"}
)


@dataclass(frozen=True, slots=True)
class ParlerVoiceSettings:
    # Either a language ("ur") or a language and speaker role
    # ("ur:doctor"), so each speaker keeps a distinct voice.
    language: str
    model_name: str
    python_executable: str
    description: str = ""
    device: str = "cpu"
    seed: int = DEFAULT_PARLER_SEED
    response_timeout_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class LocalModelSettings:
    whisper_model: str
    whisper_device: str
    whisper_cache: str | None
    translation_model: str
    translation_device: str
    translation_max_new_tokens: int
    translation_num_beams: int
    voices: tuple[PiperVoiceSettings, ...]
    translation_models: tuple[TranslationModelSettings, ...] = ()
    parler_voices: tuple[ParlerVoiceSettings, ...] = ()
    asr_provider: str = "local_whisper"
    whisper_compute_type: str = "float16"

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ):
        environment = environment or os.environ

        translation_model = _value(
            environment,
            "MEDUNO_LOCAL_TRANSLATION_MODEL",
            _value(
                environment,
                "MT_MODEL",
                "facebook/nllb-200-distilled-600M",
            ),
        )
        translation_device = _value(
            environment,
            "MEDUNO_LOCAL_TRANSLATION_DEVICE",
            "cpu",
        )
        translation_max_new_tokens = _positive_int(
            environment,
            "MEDUNO_LOCAL_TRANSLATION_MAX_NEW_TOKENS",
            64,
        )
        translation_num_beams = _positive_int(
            environment,
            "MEDUNO_LOCAL_TRANSLATION_NUM_BEAMS",
            1,
        )
        asr_provider = _value(
            environment,
            "MEDUNO_ASR_PROVIDER",
            "local_whisper",
        )
        if asr_provider not in _LOCAL_ASR_PROVIDERS:
            raise LocalModelConfigurationError(
                "MEDUNO_ASR_PROVIDER must be one of "
                + ", ".join(sorted(_LOCAL_ASR_PROVIDERS))
            )
        whisper_compute_type = _value(
            environment,
            "MEDUNO_LOCAL_WHISPER_COMPUTE_TYPE",
            "float16",
        )

        return cls(
            asr_provider=asr_provider,
            whisper_compute_type=whisper_compute_type,
            whisper_model=_value(
                environment,
                "MEDUNO_LOCAL_WHISPER_MODEL",
                _value(environment, "ASR_MODEL", "large-v3"),
            ),
            whisper_device=_value(
                environment,
                "MEDUNO_LOCAL_WHISPER_DEVICE",
                _value(environment, "ASR_DEVICE", "cpu"),
            ),
            whisper_cache=(
                _value(
                    environment,
                    "MEDUNO_LOCAL_WHISPER_CACHE",
                )
                or None
            ),
            translation_model=translation_model,
            translation_device=translation_device,
            translation_max_new_tokens=translation_max_new_tokens,
            translation_num_beams=translation_num_beams,
            voices=_parse_voices(environment),
            parler_voices=_parse_parler_voices(environment),
            translation_models=_parse_translation_models(
                environment,
                legacy_model=translation_model,
                legacy_device=translation_device,
                legacy_max_new_tokens=translation_max_new_tokens,
                legacy_num_beams=translation_num_beams,
            ),
        )


def _parse_parler_voices(
    environment: Mapping[str, str],
) -> tuple[ParlerVoiceSettings, ...]:
    raw = _value(
        environment,
        "MEDUNO_PARLER_VOICES_JSON",
    )

    if not raw:
        return ()

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as error:
        raise LocalModelConfigurationError(
            "MEDUNO_PARLER_VOICES_JSON is invalid JSON"
        ) from error

    if not isinstance(decoded, dict) or not decoded:
        raise LocalModelConfigurationError(
            "MEDUNO_PARLER_VOICES_JSON must be a non-empty object"
        )

    voices = []

    for language, config in decoded.items():
        if not isinstance(config, dict):
            raise LocalModelConfigurationError(
                f"Parler voice {language} must be an object"
            )

        model_name = str(
            config.get("model")
            or config.get("model_name")
            or ""
        ).strip()
        python_executable = str(
            config.get("python_executable")
            or ""
        ).strip()

        if not model_name:
            raise LocalModelConfigurationError(
                f"Parler voice {language} requires model"
            )
        if not python_executable:
            raise LocalModelConfigurationError(
                f"Parler voice {language} requires python_executable"
            )

        voices.append(
            ParlerVoiceSettings(
                language=str(language).strip(),
                model_name=model_name,
                python_executable=python_executable,
                description=str(
                    config.get("description") or ""
                ).strip(),
                device=str(
                    config.get("device") or "cpu"
                ).strip().lower(),
                seed=_parler_seed(language, config),
                response_timeout_seconds=_positive_float(
                    config.get("response_timeout_seconds"),
                    name=(
                        f"Parler voice {language} "
                        "response_timeout_seconds"
                    ),
                    default=30.0,
                ),
            )
        )

    return tuple(voices)


def _parler_seed(language: str, config: Mapping[str, object]) -> int:
    raw = config.get("seed")
    if raw is None:
        return DEFAULT_PARLER_SEED

    try:
        return int(raw)
    except (TypeError, ValueError) as error:
        raise LocalModelConfigurationError(
            f"Parler voice {language} seed must be an integer"
        ) from error


def _parse_translation_models(
    environment: Mapping[str, str],
    *,
    legacy_model: str,
    legacy_device: str,
    legacy_max_new_tokens: int,
    legacy_num_beams: int,
) -> tuple[TranslationModelSettings, ...]:
    raw = _value(
        environment,
        "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON",
    )

    if not raw:
        nllb = TranslationModelSettings(
            provider="local_nllb",
            model=legacy_model,
            language_provider="nllb",
            device=legacy_device,
            max_new_tokens=legacy_max_new_tokens,
            num_beams=legacy_num_beams,
        )

        # A plain variable rather than the JSON list, so TranslateGemma
        # can be switched on with one line. NLLB stays registered next
        # to it, which is what lets it act as the fallback.
        gemma_model = _value(
            environment,
            "MEDUNO_LOCAL_TRANSLATEGEMMA_MODEL",
        )
        if not gemma_model:
            return (nllb,)

        gemma = TranslationModelSettings(
            provider="local_translategemma",
            model=gemma_model,
            language_provider="translategemma",
            device=_value(
                environment,
                "MEDUNO_LOCAL_TRANSLATEGEMMA_DEVICE",
                legacy_device,
            ),
            max_new_tokens=legacy_max_new_tokens,
            num_beams=legacy_num_beams,
            license="gemma",
        )
        return (gemma, nllb)

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as error:
        raise LocalModelConfigurationError(
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON is invalid JSON"
        ) from error

    if not isinstance(decoded, list) or not decoded:
        raise LocalModelConfigurationError(
            "MEDUNO_LOCAL_TRANSLATION_MODELS_JSON must be "
            "a non-empty array"
        )

    models = []
    providers = set()

    for index, config in enumerate(decoded):
        if not isinstance(config, dict):
            raise LocalModelConfigurationError(
                f"Translation model #{index + 1} must be an object"
            )

        provider = str(
            config.get("provider") or ""
        ).strip()
        model = str(
            config.get("model") or ""
        ).strip()
        model_version = str(
            config.get("model_version") or "configured"
        ).strip()
        enabled = _boolean(
            config.get("enabled"),
            True,
        )
        language_provider = str(
            config.get("language_provider") or ""
        ).strip()

        if not provider:
            raise LocalModelConfigurationError(
                f"Translation model #{index + 1} requires provider"
            )
        if provider in providers:
            raise LocalModelConfigurationError(
                f"Duplicate translation provider: {provider}"
            )
        if not model:
            raise LocalModelConfigurationError(
                f"Translation model {provider} requires model"
            )
        if not language_provider:
            raise LocalModelConfigurationError(
                f"Translation model {provider} requires "
                "language_provider"
            )

        providers.add(provider)

        supported_languages = config.get(
            "supported_languages",
            [],
        )
        supported_language_pairs = config.get(
            "supported_language_pairs",
            [],
        )
        verified_languages = config.get(
            "verified_languages",
            [],
        )

        if not isinstance(supported_languages, list):
            raise LocalModelConfigurationError(
                f"Translation model {provider} "
                "supported_languages must be an array"
            )

        if not isinstance(supported_language_pairs, list):
            raise LocalModelConfigurationError(
                f"Translation model {provider} "
                "supported_language_pairs must be an array"
            )

        normalized_pairs = []
        for pair in supported_language_pairs:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
            ):
                raise LocalModelConfigurationError(
                    f"Translation model {provider} "
                    "supported_language_pairs entries must be "
                    "[source, target] pairs"
                )

            source_language = str(pair[0]).strip()
            target_language = str(pair[1]).strip()

            if not source_language or not target_language:
                raise LocalModelConfigurationError(
                    f"Translation model {provider} "
                    "supported_language_pairs cannot contain "
                    "empty languages"
                )

            normalized_pairs.append(
                (source_language, target_language)
            )

        if not isinstance(verified_languages, list):
            raise LocalModelConfigurationError(
                f"Translation model {provider} "
                "verified_languages must be an array"
            )

        commercial_use_status = str(
            config.get(
                "commercial_use_status",
                "review_required",
            )
        ).strip().lower()

        if commercial_use_status not in {
            "approved",
            "review_required",
            "experimental_only",
        }:
            raise LocalModelConfigurationError(
                f"Translation model {provider} "
                "commercial_use_status must be "
                "approved, review_required, or experimental_only"
            )

        try:
            max_new_tokens = int(
                config.get(
                    "max_new_tokens",
                    legacy_max_new_tokens,
                )
            )
            num_beams = int(
                config.get(
                    "num_beams",
                    legacy_num_beams,
                )
            )
            fallback_priority = int(
                config.get(
                    "fallback_priority",
                    100,
                )
            )
        except (TypeError, ValueError) as error:
            raise LocalModelConfigurationError(
                f"Translation model {provider} fallback_priority "
                "and tuning values must be integers"
            ) from error

        if max_new_tokens <= 0:
            raise LocalModelConfigurationError(
                f"Translation model {provider} "
                "max_new_tokens must be positive"
            )
        if num_beams <= 0:
            raise LocalModelConfigurationError(
                f"Translation model {provider} "
                "num_beams must be positive"
            )

        models.append(
            TranslationModelSettings(
                provider=provider,
                model=model,
                model_version=model_version,
                language_provider=language_provider,
                device=str(
                    config.get("device")
                    or legacy_device
                ).strip(),
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                supported_languages=tuple(
                    str(value).strip()
                    for value in supported_languages
                    if str(value).strip()
                ),
                supported_language_pairs=tuple(
                    normalized_pairs
                ),
                verified_languages=tuple(
                    str(value).strip()
                    for value in verified_languages
                    if str(value).strip()
                ),
                license=(
                    str(config.get("license")).strip()
                    if config.get("license") is not None
                    else None
                ),
                commercial_use_status=commercial_use_status,
                fallback_priority=fallback_priority,
                enabled=enabled,
            )
        )

    return tuple(models)


def _parse_voices(
    environment: Mapping[str, str],
) -> tuple[PiperVoiceSettings, ...]:
    raw = _value(
        environment,
        "MEDUNO_PIPER_VOICES_JSON",
    )

    if raw:
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as error:
            raise LocalModelConfigurationError(
                "MEDUNO_PIPER_VOICES_JSON is invalid JSON"
            ) from error

        if not isinstance(decoded, dict) or not decoded:
            raise LocalModelConfigurationError(
                "MEDUNO_PIPER_VOICES_JSON must be "
                "a non-empty object"
            )

        voices = []
        for language, config in decoded.items():
            if not isinstance(config, dict):
                raise LocalModelConfigurationError(
                    f"Piper voice {language} must be an object"
                )

            model_path = str(
                config.get("model")
                or config.get("model_path")
                or ""
            ).strip()
            if not model_path:
                raise LocalModelConfigurationError(
                    f"Piper voice {language} requires model"
                )

            config_path = str(
                config.get("config")
                or config.get("config_path")
                or ""
            ).strip() or None

            voices.append(
                PiperVoiceSettings(
                    language=str(language).strip(),
                    model_path=model_path,
                    config_path=config_path,
                    use_cuda=_boolean(
                        config.get("use_cuda"),
                        False,
                    ),
                    length_scale=_positive_float(
                        config.get("length_scale"),
                        name=(
                            f"{language}.length_scale"
                        ),
                        default=1.0,
                    ),
                    volume=_positive_float(
                        config.get("volume"),
                        name=f"{language}.volume",
                        default=1.0,
                    ),
                )
            )

        return tuple(voices)

    legacy_model = _value(environment, "PIPER_MODEL")
    if not legacy_model:
        raise LocalModelConfigurationError(
            "Local voice mode requires "
            "MEDUNO_PIPER_VOICES_JSON or PIPER_MODEL"
        )

    return (
        PiperVoiceSettings(
            language=_value(
                environment,
                "MEDUNO_PIPER_LANGUAGE",
                "en",
            ),
            model_path=legacy_model,
            config_path=(
                _value(environment, "PIPER_CONFIG")
                or None
            ),
            use_cuda=_boolean(
                environment.get("PIPER_USE_CUDA"),
                False,
            ),
            length_scale=_positive_float(
                environment.get("TTS_LENGTH_SCALE"),
                name="TTS_LENGTH_SCALE",
                default=1.0,
            ),
            volume=_positive_float(
                environment.get("TTS_VOLUME"),
                name="TTS_VOLUME",
                default=1.0,
            ),
        ),
    )


def validate_local_model_files(
    settings: LocalModelSettings,
):
    missing = []

    for voice in settings.voices:
        if not Path(voice.model_path).is_file():
            missing.append(
                f"{voice.language} model: {voice.model_path}"
            )
        if (
            voice.config_path
            and not Path(voice.config_path).is_file()
        ):
            missing.append(
                f"{voice.language} config: "
                f"{voice.config_path}"
            )

    if missing:
        raise LocalModelConfigurationError(
            "Missing Piper files: " + "; ".join(missing)
        )



def _build_translation_backend(
    settings: TranslationModelSettings,
):
    if settings.language_provider == "nllb":
        return LazyNLLBBackend(
            model_name=settings.model,
            device=settings.device,
            max_new_tokens=settings.max_new_tokens,
            num_beams=settings.num_beams,
        )

    if settings.language_provider == "indictrans2":
        return LazyIndicTrans2Backend(
            model_name=settings.model,
            device=settings.device,
            max_new_tokens=settings.max_new_tokens,
            num_beams=settings.num_beams,
        )

    if settings.language_provider == "translategemma":
        return LazyTranslateGemmaBackend(
            model_name=settings.model,
            device=settings.device,
            max_new_tokens=settings.max_new_tokens,
            num_beams=settings.num_beams,
        )

    raise LocalModelConfigurationError(
        f"Local translation backend {settings.provider} uses "
        f"unsupported language provider "
        f"{settings.language_provider}"
    )


def build_translation_model_registry(
    settings: LocalModelSettings,
) -> ModelRegistry:
    registry = ModelRegistry()

    for model in settings.translation_models:
        try:
            commercial_use_status = CommercialUseStatus(
                model.commercial_use_status
            )
        except ValueError as error:
            raise LocalModelConfigurationError(
                f"Translation model {model.provider} has invalid "
                "commercial_use_status"
            ) from error

        descriptor = ModelDescriptor(
            model_id=model.provider,
            model_name=model.model,
            provider=model.provider,
            model_version=model.model_version,
            task=ModelTask.TRANSLATION,
            supported_languages=model.supported_languages,
            supported_language_pairs=(
                model.supported_language_pairs
            ),
            verified_languages=model.verified_languages,
            license=model.license,
            commercial_use_status=commercial_use_status,
            enabled=model.enabled,
            fallback_priority=model.fallback_priority,
            metadata={
                "language_provider": model.language_provider,
                "model": model.model,
                "device": model.device,
                "max_new_tokens": model.max_new_tokens,
                "num_beams": model.num_beams,
            },
        )

        registry.register(descriptor)

    directional_models = {}

    for model in settings.translation_models:
        if not model.enabled:
            continue

        for source_language, target_language in (
            model.supported_language_pairs
        ):
            key = (source_language, target_language)
            directional_models.setdefault(key, []).append(model)

    for (
        source_language,
        target_language,
    ), models in directional_models.items():
        ranked = sorted(
            models,
            key=lambda model: model.fallback_priority,
        )
        model_ids = [
            model.provider
            for model in ranked[:3]
        ]

        registry.register_translation_route(
            LanguagePairRoute(
                source_language=source_language,
                target_language=target_language,
                primary=model_ids[0],
                secondary=(
                    model_ids[1]
                    if len(model_ids) > 1
                    else None
                ),
                fallback=(
                    model_ids[2]
                    if len(model_ids) > 2
                    else None
                ),
            )
        )

    return registry


def build_local_model_catalog(
    settings: LocalModelSettings,
    *,
    validate_files: bool = True,
):
    if validate_files:
        validate_local_model_files(settings)

    if settings.asr_provider == "local_faster_whisper":
        asr = LazyFasterWhisperBackend(
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            download_root=settings.whisper_cache,
            compute_type=settings.whisper_compute_type,
        )
    else:
        asr = LazyWhisperBackend(
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            download_root=settings.whisper_cache,
        )
    if not settings.translation_models:
        raise LocalModelConfigurationError(
            "At least one translation model is required"
        )

    primary_translation = settings.translation_models[0]

    translation = _build_translation_backend(
        primary_translation
    )
    voices = {
        voice.language: LazyPiperVoiceBackend(
            model_path=voice.model_path,
            config_path=voice.config_path,
            use_cuda=voice.use_cuda,
            length_scale=voice.length_scale,
            volume=voice.volume,
        )
        for voice in settings.voices
    }

    for voice in settings.parler_voices:
        voices[voice.language] = LazyParlerVoiceBackend(
            model_name=voice.model_name,
            synthesizer_loader=(
                lambda model_name,
                python_executable=voice.python_executable,
                description=voice.description,
                device=voice.device,
                seed=voice.seed,
                response_timeout_seconds=(
                    voice.response_timeout_seconds
                ): (
                    ParlerSubprocessSynthesizer(
                        python_executable=python_executable,
                        model_name=model_name,
                        description=description,
                        device=device,
                        seed=seed,
                        response_timeout_seconds=(
                            response_timeout_seconds
                        ),
                    )
                )
            ),
        )

    catalog = build_request_aware_catalog(
        asr_backend=asr,
        asr_provider=settings.asr_provider,
        translation_backend=translation,
        voice_backends=voices,
        translation_provider=primary_translation.provider,
        translation_language_provider=(
            primary_translation.language_provider
        ),
    )

    additional_translation_backends = {}

    for model in settings.translation_models[1:]:
        backend = _build_translation_backend(model)

        additional_translation_backends[model.provider] = (
            backend,
            model.language_provider,
        )

    register_translation_backends(
        catalog,
        additional_translation_backends,
    )

    return catalog


def build_local_model_catalog_from_env(
    environment: Mapping[str, str] | None = None,
    *,
    validate_files: bool = True,
):
    return build_local_model_catalog(
        LocalModelSettings.from_env(environment),
        validate_files=validate_files,
    )
