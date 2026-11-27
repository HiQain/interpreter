from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from urllib.parse import urlsplit

from .contracts import EngineMode
from .warmup import WarmupLanguagePair

_BOOLEAN_TRUE = {"1", "true", "yes", "on"}
_BOOLEAN_FALSE = {"0", "false", "no", "off"}

DEFAULT_WARMUP_LANGUAGE_PAIRS = "ur:en,en:ur"


def _redis_destination(value: str, name: str) -> tuple[str, str, int, int]:
    # Do not log URL: it may include Redis credentials.
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname:
            raise ValueError()
        hostname = parsed.hostname.lower()
        if hostname == "localhost":
            hostname = "127.0.0.1"
        else:
            try:
                ip = ipaddress.ip_address(hostname)
                if ip.is_loopback:
                    hostname = "127.0.0.1"
            except ValueError:
                pass
        port = parsed.port or 6379
        database = int(parsed.path.strip("/") or "0")
        if not (0 <= database <= 15) or parsed.path.count("/") > 1:
            raise ValueError()
        return parsed.scheme, hostname, port, database
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} must be a valid redis:// or rediss:// URL") from error


def _clinical_redis_url() -> str:
    operational = _env("MEDUNO_REDIS_URL", "redis://127.0.0.1:6379/0")
    operational_destination = _redis_destination(operational, "MEDUNO_REDIS_URL")
    clinical = os.getenv("MEDUNO_CLINICAL_REDIS_URL", "").strip()
    production = _env("MEDUNO_ENV", "development").lower() in {
        "production", "prod",
    }
    if production and not clinical:
        raise ValueError(
            "Production requires MEDUNO_CLINICAL_REDIS_URL (separate clinical Redis)"
        )
    if not clinical:
        # Only for legacy development and tests. Never allow this fallback
        # when MEDUNO_ENV indicates production.
        return operational
    clinical_destination = _redis_destination(
        clinical, "MEDUNO_CLINICAL_REDIS_URL"
    )
    if clinical_destination == operational_destination:
        raise ValueError(
            "MEDUNO_CLINICAL_REDIS_URL must use an independent Redis instance"
        )
    # Same host + port but different DB is still one Redis process: unsafe.
    if clinical_destination[1:3] == operational_destination[1:3]:
        raise ValueError(
            "MEDUNO_CLINICAL_REDIS_URL must use a different Redis server/port"
        )
    return clinical


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _boolean(name: str, default: str) -> bool:
    raw = _env(name, default).lower()
    if raw not in _BOOLEAN_TRUE | _BOOLEAN_FALSE:
        raise ValueError(f"{name} must be a boolean")
    return raw in _BOOLEAN_TRUE


def _warmup_language_pairs(name: str) -> tuple[WarmupLanguagePair, ...]:
    raw = _env(name, DEFAULT_WARMUP_LANGUAGE_PAIRS)
    pairs = []

    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue

        source, separator, target = entry.partition(":")
        if not separator:
            raise ValueError(
                f"{name} entries must be 'source:target', got {entry!r}"
            )

        pairs.append(
            WarmupLanguagePair(
                source=source.strip().lower(),
                target=target.strip().lower(),
            )
        )

    return tuple(pairs)


def _positive_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class EngineSettings:
    provider: str
    mode: EngineMode
    endpoint: str | None
    fallback_provider: str | None
    timeout_ms: int

    @classmethod
    def from_env(cls, stage: str, default_provider: str):
        prefix = f"MEDUNO_{stage.upper()}"
        mode = EngineMode(_env(f"{prefix}_MODE", "local").lower())
        endpoint = os.getenv(f"{prefix}_ENDPOINT")
        endpoint = endpoint.strip() if endpoint and endpoint.strip() else None

        if mode is EngineMode.REMOTE and not endpoint:
            raise ValueError(
                f"{prefix}_ENDPOINT is required when {prefix}_MODE=remote"
            )

        fallback = os.getenv(
            f"{prefix}_FALLBACK_PROVIDER"
        )
        fallback = (
            fallback.strip()
            if fallback and fallback.strip()
            else None
        )

        return cls(
            provider=_env(f"{prefix}_PROVIDER", default_provider),
            mode=mode,
            endpoint=endpoint,
            fallback_provider=fallback,
            timeout_ms=_positive_int(
                f"{prefix}_TIMEOUT_MS",
                15000,
            ),
        )


@dataclass(frozen=True, slots=True)
class InterpreterSettings:
    asr: EngineSettings
    translation: EngineSettings
    voice: EngineSettings
    redis_url: str
    database_url: str
    metrics_enabled: bool
    translation_routing_mode: str = "configured"
    voice_streaming_enabled: bool = False
    warmup_enabled: bool = True
    warmup_blocking: bool = False
    warmup_language_pairs: tuple[WarmupLanguagePair, ...] = ()

    @classmethod
    def from_env(cls):
        translation_routing_mode = _env(
            "MEDUNO_TRANSLATION_ROUTING_MODE",
            "configured",
        ).lower()
        if translation_routing_mode not in {"configured", "production"}:
            raise ValueError(
                "MEDUNO_TRANSLATION_ROUTING_MODE must be "
                "'configured' or 'production'"
            )

        streaming = _env(
            "MEDUNO_VOICE_STREAMING_ENABLED", "0",
        ).lower()
        if streaming not in {
            "1", "true", "yes", "on", "0", "false", "no", "off",
        }:
            raise ValueError(
                "MEDUNO_VOICE_STREAMING_ENABLED must be a boolean"
            )

        return cls(
            asr=EngineSettings.from_env("asr", "local_whisper"),
            translation=EngineSettings.from_env(
                "translation",
                "local_nllb",
            ),
            voice=EngineSettings.from_env("voice", "local_piper"),
            redis_url=_clinical_redis_url(),
            database_url=_env(
                "MEDUNO_DATABASE_URL",
                "sqlite:///./meduno_gateway.db",
            ),
            metrics_enabled=_env(
                "MEDUNO_METRICS_ENABLED",
                "1",
            ).lower() in {"1", "true", "yes", "on"},
            translation_routing_mode=translation_routing_mode,
            voice_streaming_enabled=streaming in {"1", "true", "yes", "on"},
            warmup_enabled=_boolean("MEDUNO_WARMUP_ENABLED", "1"),
            warmup_blocking=_boolean(
                "MEDUNO_WARMUP_BLOCKING",
                "0",
            ),
            warmup_language_pairs=_warmup_language_pairs(
                "MEDUNO_WARMUP_LANGUAGE_PAIRS"
            ),
        )
