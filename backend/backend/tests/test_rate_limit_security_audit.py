from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gateway.rate_limit import (
    RateLimitDecision,
    RateLimitUnavailable,
)


class RecordingAudit:
    def __init__(self):
        self.entries = []

    def record(self, **entry):
        self.entries.append(entry)
        return True


class FixedLimiter:
    def __init__(self, *, decision=None, error=None):
        self.decision = decision
        self.error = error

    def check(self, *, action, rules):
        if self.error is not None:
            raise self.error
        return self.decision


class RateLimitSecurityAuditTests(unittest.TestCase):
    def setUp(self):
        from gateway import main

        self.main = main
        self.audit = RecordingAudit()
        self.request = SimpleNamespace(
            client=SimpleNamespace(
                host="198.51.100.25",
            ),
            headers={
                "x-forwarded-for": "203.0.113.250",
            },
        )

    def test_each_blocked_policy_records_bounded_event(self):
        for action in (
            "signup",
            "login",
            "verification_resend",
            "password_reset_request",
        ):
            with self.subTest(action=action):
                self.audit.entries.clear()
                limiter = FixedLimiter(
                    decision=RateLimitDecision(
                        allowed=False,
                        retry_after_seconds=287,
                        remaining=0,
                    )
                )

                with patch.object(
                    self.main,
                    "auth_rate_limiter",
                    limiter,
                ), patch.object(
                    self.main,
                    "security_audit_log",
                    self.audit,
                ):
                    with self.assertRaises(
                        HTTPException
                    ) as raised:
                        (
                            self.main
                            ._enforce_authentication_rate_limit(
                                action=action,
                                identity=(
                                    "patient@example.com"
                                ),
                                request=self.request,
                            )
                        )

                self.assertEqual(
                    raised.exception.status_code,
                    429,
                )
                self.assertEqual(
                    raised.exception.headers[
                        "Retry-After"
                    ],
                    "287",
                )
                self.assertEqual(
                    self.audit.entries,
                    [
                        {
                            "action": (
                                f"rate_limit.{action}"
                            ),
                            "outcome": "denied",
                            "actor_identity": (
                                "patient@example.com"
                            ),
                            "resource_type": (
                                "authentication"
                            ),
                            "resource_identity": None,
                            "reason_code": (
                                "limit_exceeded"
                            ),
                            "network_identity": (
                                "198.51.100.25"
                            ),
                        }
                    ],
                )

    def test_limiter_outage_is_sanitized_and_audited(self):
        limiter = FixedLimiter(
            error=RateLimitUnavailable(
                "redis://secret@internal-host:6379"
            )
        )

        with patch.object(
            self.main,
            "auth_rate_limiter",
            limiter,
        ), patch.object(
            self.main,
            "security_audit_log",
            self.audit,
        ), self.assertLogs(
            "gateway.main",
            level="ERROR",
        ) as logs:
            with self.assertRaises(
                HTTPException
            ) as raised:
                (
                    self.main
                    ._enforce_authentication_rate_limit(
                        action="login",
                        identity="patient@example.com",
                        request=self.request,
                    )
                )

        self.assertEqual(
            raised.exception.status_code,
            503,
        )
        self.assertEqual(
            self.audit.entries,
            [
                {
                    "action": "rate_limit.login",
                    "outcome": "error",
                    "actor_identity": (
                        "patient@example.com"
                    ),
                    "resource_type": "authentication",
                    "resource_identity": None,
                    "reason_code": (
                        "limiter_unavailable"
                    ),
                    "network_identity": (
                        "198.51.100.25"
                    ),
                }
            ],
        )

        visible = (
            str(raised.exception.detail)
            + " "
            + " ".join(logs.output)
            + " "
            + str(self.audit.entries)
        ).lower()

        self.assertNotIn("secret@", visible)
        self.assertNotIn("internal-host", visible)
        self.assertNotIn("redis://", visible)

    def test_missing_client_address_is_audited_without_ip(self):
        request = SimpleNamespace(
            client=None,
            headers={},
        )

        with patch.object(
            self.main,
            "security_audit_log",
            self.audit,
        ), self.assertLogs(
            "gateway.main",
            level="ERROR",
        ):
            with self.assertRaises(
                HTTPException
            ) as raised:
                (
                    self.main
                    ._enforce_authentication_rate_limit(
                        action="login",
                        identity="patient@example.com",
                        request=request,
                    )
                )

        self.assertEqual(
            raised.exception.status_code,
            503,
        )
        self.assertIsNone(
            self.audit.entries[0][
                "network_identity"
            ]
        )
        self.assertEqual(
            self.audit.entries[0]["reason_code"],
            "limiter_unavailable",
        )

    def test_sensitive_failures_never_request_tracebacks(self):
        source = (
            Path(self.main.__file__)
            .read_text(encoding="utf-8")
        )

        logout_marker = (
            '"Authentication session revocation failed"'
        )
        ticket_marker = (
            '"WebSocket ticket authorization failed"'
        )

        self.assertIn(logout_marker, source)
        self.assertIn(ticket_marker, source)

        logout_prefix = source[
            max(0, source.index(logout_marker) - 80):
            source.index(logout_marker)
        ]
        ticket_prefix = source[
            max(0, source.index(ticket_marker) - 80):
            source.index(ticket_marker)
        ]

        self.assertNotIn(
            "exception(",
            logout_prefix,
        )
        self.assertNotIn(
            "exception(",
            ticket_prefix,
        )


if __name__ == "__main__":
    unittest.main()
