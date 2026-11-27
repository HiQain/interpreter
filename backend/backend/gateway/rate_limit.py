from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from redis.exceptions import RedisError


class RateLimitConfigurationError(ValueError):
    pass


class RateLimitUnavailable(RuntimeError):
    pass


_SAFE_KEY_PART = re.compile(r"^[a-z0-9_-]+$")

_ATOMIC_FIXED_WINDOW_SCRIPT = """
local allowed = 1
local retry_after = 0
local minimum_remaining = nil

for index, key in ipairs(KEYS) do
    local argument_index = ((index - 1) * 2) + 1
    local limit = tonumber(ARGV[argument_index])
    local window_seconds = tonumber(ARGV[argument_index + 1])

    local current = redis.call("INCR", key)
    if current == 1 then
        redis.call("EXPIRE", key, window_seconds)
    end

    local ttl = redis.call("TTL", key)
    if ttl < 0 then
        redis.call("EXPIRE", key, window_seconds)
        ttl = window_seconds
    end

    local remaining = limit - current
    if remaining < 0 then
        remaining = 0
    end

    if minimum_remaining == nil or remaining < minimum_remaining then
        minimum_remaining = remaining
    end

    if current > limit then
        allowed = 0
        if ttl > retry_after then
            retry_after = ttl
        end
    end
end

if minimum_remaining == nil then
    minimum_remaining = 0
end

return {allowed, retry_after, minimum_remaining}
"""


class RedisScriptClient(Protocol):
    def eval(
        self,
        script: str,
        number_of_keys: int,
        *values: object,
    ) -> Sequence[object]:
        ...


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    dimension: str
    subject: str
    limit: int
    window_seconds: int

    def __post_init__(self):
        if not _SAFE_KEY_PART.fullmatch(self.dimension):
            raise RateLimitConfigurationError(
                "Rate-limit dimension must contain only "
                "lowercase letters, numbers, underscores or hyphens"
            )
        if not isinstance(self.subject, str) or not self.subject:
            raise RateLimitConfigurationError(
                "Rate-limit subject cannot be empty"
            )
        if self.limit <= 0:
            raise RateLimitConfigurationError(
                "Rate-limit count must be positive"
            )
        if self.window_seconds <= 0:
            raise RateLimitConfigurationError(
                "Rate-limit window must be positive"
            )


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    allowed: bool
    retry_after_seconds: int
    remaining: int



def _positive_environment_integer(
    environment: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    raw = str(environment.get(name) or default).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise RateLimitConfigurationError(
            f"{name} must be an integer"
        ) from error

    if value <= 0:
        raise RateLimitConfigurationError(
            f"{name} must be positive"
        )
    return value


def _positive_environment_float(
    environment: Mapping[str, str],
    name: str,
    default: float,
) -> float:
    raw = str(environment.get(name) or default).strip()
    try:
        value = float(raw)
    except ValueError as error:
        raise RateLimitConfigurationError(
            f"{name} must be a number"
        ) from error

    if value <= 0:
        raise RateLimitConfigurationError(
            f"{name} must be positive"
        )
    return value


@dataclass(frozen=True, slots=True)
class AuthenticationRateLimitSettings:
    signup_identity_limit: int
    signup_network_limit: int
    signup_window_seconds: int
    login_identity_network_limit: int
    login_network_limit: int
    login_window_seconds: int
    resend_cooldown_seconds: int
    resend_identity_daily_limit: int
    resend_network_daily_limit: int
    resend_daily_window_seconds: int
    password_reset_cooldown_seconds: int
    password_reset_identity_daily_limit: int
    password_reset_network_daily_limit: int
    password_reset_daily_window_seconds: int
    redis_timeout_seconds: float

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ):
        environment = environment or os.environ
        return cls(
            signup_identity_limit=_positive_environment_integer(
                environment,
                "MEDUNO_SIGNUP_IDENTITY_LIMIT",
                3,
            ),
            signup_network_limit=_positive_environment_integer(
                environment,
                "MEDUNO_SIGNUP_NETWORK_LIMIT",
                20,
            ),
            signup_window_seconds=_positive_environment_integer(
                environment,
                "MEDUNO_SIGNUP_RATE_WINDOW_SECONDS",
                3600,
            ),
            login_identity_network_limit=(
                _positive_environment_integer(
                    environment,
                    "MEDUNO_LOGIN_IDENTITY_NETWORK_LIMIT",
                    10,
                )
            ),
            login_network_limit=_positive_environment_integer(
                environment,
                "MEDUNO_LOGIN_NETWORK_LIMIT",
                100,
            ),
            login_window_seconds=_positive_environment_integer(
                environment,
                "MEDUNO_LOGIN_RATE_WINDOW_SECONDS",
                300,
            ),
            resend_cooldown_seconds=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                        "COOLDOWN_SECONDS"
                    ),
                    60,
                )
            ),
            resend_identity_daily_limit=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                        "IDENTITY_DAILY_LIMIT"
                    ),
                    5,
                )
            ),
            resend_network_daily_limit=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                        "NETWORK_DAILY_LIMIT"
                    ),
                    50,
                )
            ),
            resend_daily_window_seconds=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                        "DAILY_WINDOW_SECONDS"
                    ),
                    86400,
                )
            ),
            password_reset_cooldown_seconds=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_PASSWORD_RESET_REQUEST_"
                        "COOLDOWN_SECONDS"
                    ),
                    60,
                )
            ),
            password_reset_identity_daily_limit=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_PASSWORD_RESET_REQUEST_"
                        "IDENTITY_DAILY_LIMIT"
                    ),
                    5,
                )
            ),
            password_reset_network_daily_limit=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_PASSWORD_RESET_REQUEST_"
                        "NETWORK_DAILY_LIMIT"
                    ),
                    50,
                )
            ),
            password_reset_daily_window_seconds=(
                _positive_environment_integer(
                    environment,
                    (
                        "MEDUNO_PASSWORD_RESET_REQUEST_"
                        "DAILY_WINDOW_SECONDS"
                    ),
                    86400,
                )
            ),
            redis_timeout_seconds=_positive_environment_float(
                environment,
                "MEDUNO_AUTH_REDIS_TIMEOUT_SECONDS",
                1.0,
            ),
        )


class RedisRateLimiter:
    """Atomic fixed-window limits without exposing identities in Redis.

    Every supplied rule is incremented by one Lua execution, so an
    identity limit and a broader network limit cannot race each other.
    Subjects are HMACed before becoming Redis keys; email addresses and
    client addresses are never stored in plaintext.
    """

    def __init__(
        self,
        *,
        client: RedisScriptClient,
        key_secret: str | bytes,
        namespace: str = "meduno:auth-limit",
    ):
        if not isinstance(namespace, str) or not namespace.strip():
            raise RateLimitConfigurationError(
                "Rate-limit namespace cannot be empty"
            )

        if isinstance(key_secret, str):
            secret = key_secret.encode("utf-8")
        elif isinstance(key_secret, bytes):
            secret = key_secret
        else:
            secret = b""

        if not secret:
            raise RateLimitConfigurationError(
                "Rate-limit key secret cannot be empty"
            )

        self.client = client
        self.key_secret = secret
        self.namespace = namespace.strip().rstrip(":")

    def _subject_digest(self, subject: str) -> str:
        return hmac.new(
            self.key_secret,
            subject.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _key(
        self,
        *,
        action: str,
        rule: RateLimitRule,
    ) -> str:
        return (
            f"{self.namespace}:{action}:{rule.dimension}:"
            f"{self._subject_digest(rule.subject)}"
        )

    def check(
        self,
        *,
        action: str,
        rules: Sequence[RateLimitRule],
    ) -> RateLimitDecision:
        if not _SAFE_KEY_PART.fullmatch(action):
            raise RateLimitConfigurationError(
                "Rate-limit action must contain only lowercase "
                "letters, numbers, underscores or hyphens"
            )
        if not rules:
            raise RateLimitConfigurationError(
                "At least one rate-limit rule is required"
            )

        keys = [
            self._key(action=action, rule=rule)
            for rule in rules
        ]
        arguments: list[int] = []
        for rule in rules:
            arguments.extend([
                rule.limit,
                rule.window_seconds,
            ])

        try:
            raw = self.client.eval(
                _ATOMIC_FIXED_WINDOW_SCRIPT,
                len(keys),
                *keys,
                *arguments,
            )
        except (RedisError, OSError, TimeoutError) as error:
            raise RateLimitUnavailable(
                "Authentication rate limiter is unavailable"
            ) from error

        try:
            allowed, retry_after, remaining = (
                int(raw[0]),
                int(raw[1]),
                int(raw[2]),
            )
        except (IndexError, TypeError, ValueError) as error:
            raise RateLimitUnavailable(
                "Authentication rate limiter returned "
                "an invalid response"
            ) from error

        return RateLimitDecision(
            allowed=bool(allowed),
            retry_after_seconds=max(0, retry_after),
            remaining=max(0, remaining),
        )
