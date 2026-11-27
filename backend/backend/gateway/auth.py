from __future__ import annotations

import os
import secrets
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Mapping

from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error
import jwt


class AuthenticationConfigurationError(RuntimeError):
    pass


class PasswordPolicyError(ValueError):
    pass


MINIMUM_PASSWORD_LENGTH = 15
MAXIMUM_PASSWORD_LENGTH = 128


def validate_new_password(password: object) -> str:
    """Validate a newly selected password without composition rules.

    Existing hashes remain valid at login. The policy applies only when
    choosing a new password, so strengthening signup cannot lock out an
    existing account.
    """
    if not isinstance(password, str):
        raise PasswordPolicyError("Password is required")

    if len(password) < MINIMUM_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            "Password must be at least "
            f"{MINIMUM_PASSWORD_LENGTH} characters"
        )

    if len(password) > MAXIMUM_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            "Password must be at most "
            f"{MAXIMUM_PASSWORD_LENGTH} characters"
        )

    if any(
        unicodedata.category(character).startswith("C")
        for character in password
    ):
        raise PasswordPolicyError(
            "Password contains unsupported control characters"
        )

    return password


def _positive_int(
    environment: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    raw = str(environment.get(name) or default).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise AuthenticationConfigurationError(
            f"{name} must be an integer"
        ) from error

    if value <= 0:
        raise AuthenticationConfigurationError(
            f"{name} must be positive"
        )
    return value


@dataclass(frozen=True, slots=True)
class AuthenticationSettings:
    environment: str
    secret_key: str
    algorithm: str
    access_token_expire_minutes: int

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ):
        environment = environment or os.environ

        mode = str(
            environment.get("MEDUNO_ENV")
            or "development"
        ).strip().lower()

        configured_secret = environment.get(
            "MEDUNO_JWT_SECRET"
        )
        if (
            mode in {"production", "prod"}
            and not str(configured_secret or "").strip()
        ):
            raise AuthenticationConfigurationError(
                "Production requires MEDUNO_JWT_SECRET "
                "with at least 32 characters"
            )

        secret = str(
            configured_secret or secrets.token_urlsafe(32)
        ).strip()

        algorithm = str(
            environment.get("MEDUNO_JWT_ALGORITHM")
            or "HS256"
        ).strip()

        expiry = _positive_int(
            environment,
            "MEDUNO_ACCESS_TOKEN_EXPIRE_MINUTES",
            60,
        )

        if mode in {"production", "prod"}:
            if len(secret) < 32:
                raise AuthenticationConfigurationError(
                    "Production requires MEDUNO_JWT_SECRET "
                    "with at least 32 characters"
                )

        if not secret:
            raise AuthenticationConfigurationError(
                "JWT secret cannot be empty"
            )
        if algorithm != "HS256":
            raise AuthenticationConfigurationError(
                "Only HS256 is currently supported"
            )

        return cls(
            environment=mode,
            secret_key=secret,
            algorithm=algorithm,
            access_token_expire_minutes=expiry,
        )


AUTH_SETTINGS = AuthenticationSettings.from_env()

SECRET_KEY = AUTH_SETTINGS.secret_key
ALGORITHM = AUTH_SETTINGS.algorithm
ACCESS_TOKEN_EXPIRE_MINUTES = (
    AUTH_SETTINGS.access_token_expire_minutes
)

# argon2-cffi directly rather than through passlib, which imports the
# `crypt` module removed in Python 3.13. Cost parameters match what
# passlib was configured with, so login cost is unchanged and existing
# hashes keep verifying.
_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
)


def hash_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """False for a wrong or unreadable hash, never an exception.

    A corrupted or truncated hash in the database should fail the login
    like any other bad credential, not turn it into a server error.
    """
    if not hashed_password:
        return False

    try:
        return _PASSWORD_HASHER.verify(
            hashed_password,
            plain_password,
        )
    except (Argon2Error, TypeError, ValueError):
        return False


def read_auth_version_claim(
    payload: Mapping,
) -> int:
    """Return a validated account authentication version.

    Tokens issued before this claim existed are version zero. They stop
    working as soon as a credential change or logout increments the
    account version.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Invalid authentication token")

    value = payload.get("av", 0)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        raise ValueError("Invalid authentication token")

    return value


def create_access_token(
    data: dict,
    *,
    expires_delta: timedelta | None = None,
):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta
        if expires_delta is not None
        else timedelta(
            minutes=ACCESS_TOKEN_EXPIRE_MINUTES
        )
    )
    to_encode.update({"exp": expire})

    return jwt.encode(
        to_encode,
        SECRET_KEY,
        algorithm=ALGORITHM,
    )
