from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse


class GatewayConfigurationError(RuntimeError):
    pass


DEFAULT_DEVELOPMENT_ORIGINS = (
    "https://staging.websfocus.com",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)


def _default_database_url() -> str:
    path = (
        Path(__file__).resolve().parents[1]
        / "meduno_gateway.db"
    )
    return f"sqlite:///{path.as_posix()}"


def _value(
    environment: Mapping[str, str],
    name: str,
    default: str = "",
) -> str:
    value = environment.get(name)
    if value is None or not str(value).strip():
        return default
    return str(value).strip()


def _origins(
    environment: Mapping[str, str],
    mode: str,
) -> tuple[str, ...]:
    raw = _value(
        environment,
        "MEDUNO_CORS_ORIGINS",
    )

    if raw:
        values = tuple(
            item.strip().rstrip("/")
            for item in raw.split(",")
            if item.strip()
        )
    elif mode in {"production", "prod"}:
        raise GatewayConfigurationError(
            "Production requires MEDUNO_CORS_ORIGINS"
        )
    else:
        values = DEFAULT_DEVELOPMENT_ORIGINS

    if not values:
        raise GatewayConfigurationError(
            "At least one CORS origin is required"
        )

    production = mode in {"production", "prod"}

    for origin in values:
        parsed = urlparse(origin)
        if (
            origin == "*"
            or parsed.scheme not in {"http", "https"}
            or not parsed.netloc
        ):
            raise GatewayConfigurationError(
                f"Invalid CORS origin: {origin}"
            )

        # Consultations carry the access token and the microphone
        # stream, and a browser will not grant a microphone to a page
        # served over plain HTTP anyway.
        if production and parsed.scheme != "https":
            raise GatewayConfigurationError(
                f"Production CORS origins must use https: {origin}"
            )

    return tuple(dict.fromkeys(values))


@dataclass(frozen=True, slots=True)
class GatewaySettings:
    environment: str
    redis_url: str
    database_url: str
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ):
        environment = environment or os.environ

        mode = _value(
            environment,
            "MEDUNO_ENV",
            "development",
        ).lower()

        redis_url = _value(
            environment,
            "MEDUNO_REDIS_URL",
            "redis://127.0.0.1:6379/0",
        )
        database_url = _value(
            environment,
            "MEDUNO_DATABASE_URL",
            _value(
                environment,
                "DATABASE_URL",
                _default_database_url(),
            ),
        )

        parsed_redis = urlparse(redis_url)
        if (
            parsed_redis.scheme not in {
                "redis", "rediss",
            }
            or not parsed_redis.hostname
        ):
            raise GatewayConfigurationError(
                "MEDUNO_REDIS_URL must be a valid "
                "redis:// or rediss:// URL"
            )

        if "://" not in database_url:
            raise GatewayConfigurationError(
                "MEDUNO_DATABASE_URL must be a valid "
                "SQLAlchemy database URL"
            )

        # Resolved first so a missing or plaintext origin is reported
        # before anything else: it is the setting most often wrong.
        origins = _origins(environment, mode)

        production = mode in {"production", "prod"}
        allow_sqlite = _value(
            environment,
            "MEDUNO_ALLOW_SQLITE",
        ).lower() in {"1", "true", "yes", "on"}

        # Consultations run concurrently against this database, and on a
        # pod the file disappears with the container. Deliberate
        # single-box deployments can still opt in.
        if (
            production
            and database_url.startswith("sqlite:")
            and not allow_sqlite
        ):
            raise GatewayConfigurationError(
                "Production must not use sqlite. Set "
                "MEDUNO_DATABASE_URL to PostgreSQL, or set "
                "MEDUNO_ALLOW_SQLITE=1 to accept the risk."
            )

        return cls(
            environment=mode,
            redis_url=redis_url,
            database_url=database_url,
            cors_origins=origins,
        )

    @property
    def is_production(self) -> bool:
        return self.environment in {"production", "prod"}

    @property
    def redis_host(self) -> str:
        return str(urlparse(self.redis_url).hostname)

    @property
    def redis_port(self) -> int:
        parsed = urlparse(self.redis_url)
        return parsed.port or (
            6380
            if parsed.scheme == "rediss"
            else 6379
        )


GATEWAY_SETTINGS = GatewaySettings.from_env()
