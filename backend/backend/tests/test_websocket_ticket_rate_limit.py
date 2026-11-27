
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from gateway import main
from gateway.rate_limit import (
    RateLimitDecision,
    RateLimitUnavailable,
    RateLimitConfigurationError,
)
from gateway.websocket_ticket_rate_limit import (
    WebSocketTicketRateLimitSettings,
)


class RecordingLimiter:
    def __init__(self, *, allowed=True, error=None):
        self.allowed = allowed
        self.error = error
        self.calls = []

    def check(self, *, action, rules):
        self.calls.append((action, rules))
        if self.error:
            raise self.error
        return RateLimitDecision(
            allowed=self.allowed,
            retry_after_seconds=25,
            remaining=0 if not self.allowed else 1,
        )


class TicketRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.request = SimpleNamespace(
            client=SimpleNamespace(host="198.51.100.25"),
            headers={"x-forwarded-for": "203.0.113.99"},
        )

    def check(self, limiter, request=None):
        with patch.object(
            main, "auth_rate_limiter", limiter
        ):
            main._enforce_websocket_ticket_rate_limit(
                account_identity="doctor@example.com",
                request=self.request if request is None else request,
            )

    def test_settings_defaults(self):
        settings = WebSocketTicketRateLimitSettings.from_env({})
        self.assertEqual(settings.account_limit, 30)
        self.assertEqual(settings.network_limit, 120)
        self.assertEqual(settings.window_seconds, 60)

    def test_invalid_settings_rejected(self):
        with self.assertRaises(RateLimitConfigurationError):
            WebSocketTicketRateLimitSettings.from_env({
                "MEDUNO_WS_TICKET_ACCOUNT_LIMIT": "0"
            })

    def test_account_and_direct_network_rules(self):
        limiter = RecordingLimiter()
        self.check(limiter)
        action, rules = limiter.calls[0]
        self.assertEqual(action, "websocket_ticket")
        self.assertEqual(rules[0].subject, "doctor@example.com")
        self.assertEqual(rules[1].subject, "198.51.100.25")
        self.assertNotEqual(rules[1].subject, "203.0.113.99")
        self.assertEqual(rules[0].limit, 30)
        self.assertEqual(rules[1].limit, 120)

    def test_denied_request_returns_429_retry_after(self):
        limiter = RecordingLimiter(allowed=False)
        with patch.object(
            main, "_security_audit_event"
        ) as audit:
            with self.assertRaises(HTTPException) as raised:
                self.check(limiter)

        self.assertEqual(raised.exception.status_code, 429)
        self.assertEqual(
            raised.exception.headers, {"Retry-After": "25"}
        )
        self.assertEqual(
            audit.call_args.kwargs["outcome"], "denied"
        )

    def test_redis_failure_returns_sanitized_503(self):
        limiter = RecordingLimiter(
            error=RateLimitUnavailable("secret redis address")
        )
        with (
            patch.object(main, "_security_audit_event"),
            self.assertLogs("gateway.main", level="ERROR") as logs,
        ):
            with self.assertRaises(HTTPException) as raised:
                self.check(limiter)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertNotIn("secret", str(raised.exception.detail))
        self.assertNotIn("secret", str(logs.output))

    def test_missing_client_address_fails_closed(self):
        limiter = RecordingLimiter()
        with (
            patch.object(main, "_security_audit_event"),
            self.assertLogs("gateway.main", level="ERROR"),
        ):
            with self.assertRaises(HTTPException) as raised:
                self.check(
                    limiter,
                    request=SimpleNamespace(client=None),
                )

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(limiter.calls, [])


if __name__ == "__main__":
    unittest.main()
