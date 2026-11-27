
"""Per-account and per-network WebSocket ticket limits."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from .rate_limit import (
    RateLimitRule,
    RateLimitConfigurationError,
)


def positive_int(environment, name, default):
    raw = str(environment.get(name, default)).strip()
    try:
        value = int(raw)
    except (ValueError, TypeError) as error:
        raise RateLimitConfigurationError(
            f"{name} must be a positive integer"
        ) from error

    if value <= 0:
        raise RateLimitConfigurationError(
            f"{name} must be a positive integer"
        )
    return value


@dataclass(frozen=True)
class WebSocketTicketRateLimitSettings:
    account_limit: int
    network_limit: int
    window_seconds: int

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None):
        env = os.environ if environment is None else environment
        return cls(
            account_limit=positive_int(
                env, "MEDUNO_WS_TICKET_ACCOUNT_LIMIT", 30
            ),
            network_limit=positive_int(
                env, "MEDUNO_WS_TICKET_NETWORK_LIMIT", 120
            ),
            window_seconds=positive_int(
                env, "MEDUNO_WS_TICKET_WINDOW_SECONDS", 60
            ),
        )

    def rules(self, *, account, network):
        return (
            RateLimitRule(
                dimension="account",
                subject=str(account),
                limit=self.account_limit,
                window_seconds=self.window_seconds,
            ),
            RateLimitRule(
                dimension="network",
                subject=str(network),
                limit=self.network_limit,
                window_seconds=self.window_seconds,
            ),
        )
