from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gateway.rate_limit import (
    AuthenticationRateLimitSettings,
    RateLimitDecision,
    RateLimitUnavailable,
)


class RecordingLimiter:
    def __init__(self, decision=None, error=None):
        self.decision = decision or RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )
        self.error = error
        self.calls = []

    def check(self, *, action, rules):
        self.calls.append((action, rules))
        if self.error is not None:
            raise self.error
        return self.decision


class DatabaseMustNotBeUsed:
    def query(self, *args, **kwargs):
        raise AssertionError(
            "Database was reached before rate limiting"
        )


class AuthenticationRouteRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.request = SimpleNamespace(
            client=SimpleNamespace(host="198.51.100.25"),
            headers={
                "x-forwarded-for": "203.0.113.250",
            },
        )
        self.settings = (
            AuthenticationRateLimitSettings.from_env({})
        )

    def test_login_uses_identity_and_direct_network_limits(self):
        from gateway import main

        limiter = RecordingLimiter()
        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ):
            main._enforce_authentication_rate_limit(
                action="login",
                identity="patient@example.com",
                request=self.request,
            )

        self.assertEqual(len(limiter.calls), 1)
        action, rules = limiter.calls[0]
        self.assertEqual(action, "login")
        self.assertEqual(len(rules), 2)

        identity_rule, network_rule = rules
        self.assertEqual(
            identity_rule.dimension,
            "identity_network",
        )
        self.assertEqual(
            identity_rule.subject,
            "patient@example.com\x00198.51.100.25",
        )
        self.assertEqual(
            identity_rule.limit,
            self.settings.login_identity_network_limit,
        )
        self.assertEqual(
            identity_rule.window_seconds,
            self.settings.login_window_seconds,
        )

        self.assertEqual(
            network_rule.dimension,
            "network",
        )
        self.assertEqual(
            network_rule.subject,
            "198.51.100.25",
        )
        self.assertNotEqual(
            network_rule.subject,
            "203.0.113.250",
        )
        self.assertEqual(
            network_rule.limit,
            self.settings.login_network_limit,
        )

    def test_signup_uses_its_stricter_policy(self):
        from gateway import main

        limiter = RecordingLimiter()
        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ):
            main._enforce_authentication_rate_limit(
                action="signup",
                identity="new@example.com",
                request=self.request,
            )

        _, rules = limiter.calls[0]
        identity_rule, network_rule = rules
        self.assertEqual(
            identity_rule.limit,
            self.settings.signup_identity_limit,
        )
        self.assertEqual(
            network_rule.limit,
            self.settings.signup_network_limit,
        )
        self.assertEqual(
            identity_rule.window_seconds,
            self.settings.signup_window_seconds,
        )

    def test_limit_exceeded_returns_429_and_retry_after(self):
        from gateway import main

        limiter = RecordingLimiter(
            decision=RateLimitDecision(
                allowed=False,
                retry_after_seconds=287,
                remaining=0,
            )
        )

        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ):
            with self.assertRaises(HTTPException) as raised:
                main._enforce_authentication_rate_limit(
                    action="login",
                    identity="patient@example.com",
                    request=self.request,
                )

        self.assertEqual(
            raised.exception.status_code,
            429,
        )
        self.assertEqual(
            raised.exception.detail,
            "Too many authentication attempts",
        )
        self.assertEqual(
            raised.exception.headers,
            {"Retry-After": "287"},
        )

    def test_signup_is_blocked_before_database_and_hashing(self):
        from gateway import main

        limiter = RecordingLimiter(
            decision=RateLimitDecision(
                allowed=False,
                retry_after_seconds=900,
                remaining=0,
            )
        )

        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ), patch.object(
            main,
            "hash_password",
            side_effect=AssertionError(
                "Password hashing was reached"
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                main.signup(
                    user=main.SignupSchema(
                        email="new@example.com",
                        name="New Patient",
                        password=(
                            "a sufficiently long signup password"
                        ),
                    ),
                    request=self.request,
                    db=DatabaseMustNotBeUsed(),
                )

        self.assertEqual(
            raised.exception.status_code,
            429,
        )

    def test_login_is_blocked_before_database_and_argon2(self):
        from gateway import main

        limiter = RecordingLimiter(
            decision=RateLimitDecision(
                allowed=False,
                retry_after_seconds=120,
                remaining=0,
            )
        )

        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ), patch.object(
            main,
            "verify_password",
            side_effect=AssertionError(
                "Argon2 verification was reached"
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                main.login(
                    request=self.request,
                    form_data=SimpleNamespace(
                        username="PATIENT@EXAMPLE.COM",
                        password="wrong password",
                    ),
                    db=DatabaseMustNotBeUsed(),
                )

        self.assertEqual(
            raised.exception.status_code,
            429,
        )
        _, rules = limiter.calls[0]
        self.assertEqual(
            rules[0].subject,
            "patient@example.com\x00198.51.100.25",
        )


    def test_unknown_account_still_runs_argon2(self):
        from gateway import main

        class EmptyQuery:
            def filter(self, *args, **kwargs):
                return self

            def first(self):
                return None

        class EmptyDatabase:
            def query(self, *args, **kwargs):
                return EmptyQuery()

        limiter = RecordingLimiter()
        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ), patch.object(
            main,
            "verify_password",
            return_value=False,
        ) as verify:
            with self.assertRaises(HTTPException) as raised:
                main.login(
                    request=self.request,
                    form_data=SimpleNamespace(
                        username="missing@example.com",
                        password="attempted password",
                    ),
                    db=EmptyDatabase(),
                )

        self.assertEqual(raised.exception.status_code, 401)
        verify.assert_called_once_with(
            "attempted password",
            main._DUMMY_PASSWORD_HASH,
        )

    def test_auth_redis_uses_a_separate_bounded_pool(self):
        from gateway import main

        self.assertIsNot(
            main.auth_rate_limit_client,
            main.redis_health_client,
        )

        auth_options = (
            main.auth_rate_limit_client
            .connection_pool.connection_kwargs
        )
        self.assertEqual(
            auth_options["socket_connect_timeout"],
            self.settings.redis_timeout_seconds,
        )
        self.assertEqual(
            auth_options["socket_timeout"],
            self.settings.redis_timeout_seconds,
        )



    def test_resend_limits_are_documented_for_deployment(self):
        root = Path(__file__).resolve().parents[2]
        general = (
            root / "backend/.env.example"
        ).read_text(encoding="utf-8")
        runpod = (
            root / "backend/deploy/runpod.env.example"
        ).read_text(encoding="utf-8")
        deploy = (
            root / "backend/deploy/DEPLOY_RUNPOD.md"
        ).read_text(encoding="utf-8")

        variables = (
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "COOLDOWN_SECONDS"
            ),
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "IDENTITY_DAILY_LIMIT"
            ),
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "NETWORK_DAILY_LIMIT"
            ),
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "DAILY_WINDOW_SECONDS"
            ),
        )
        for variable in variables:
            with self.subTest(variable=variable):
                self.assertIn(variable + "=", general)
                self.assertIn(variable + "=", runpod)

        self.assertIn(
            "one request per identity per",
            deploy,
        )
        self.assertIn(
            "without invalidating an earlier",
            deploy,
        )

    def test_runpod_requires_explicit_trusted_proxy_boundary(self):
        root = Path(__file__).resolve().parents[2]
        deploy = (
            root / "backend/deploy/DEPLOY_RUNPOD.md"
        ).read_text(encoding="utf-8")
        environment = (
            root / "backend/deploy/runpod.env.example"
        ).read_text(encoding="utf-8")

        self.assertIn("--proxy-headers", deploy)
        self.assertIn(
            '--forwarded-allow-ips "$FORWARDED_ALLOW_IPS"',
            deploy,
        )
        self.assertIn("FORWARDED_ALLOW_IPS=", environment)
        self.assertNotIn("FORWARDED_ALLOW_IPS=*", environment)


    def test_resend_uses_cooldown_identity_and_network_caps(self):
        from gateway import main

        limiter = RecordingLimiter()
        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ):
            main._enforce_authentication_rate_limit(
                action="verification_resend",
                identity="patient@example.com",
                request=self.request,
            )

        self.assertEqual(len(limiter.calls), 1)
        action, rules = limiter.calls[0]
        self.assertEqual(action, "verification_resend")
        self.assertEqual(len(rules), 3)

        cooldown, identity_daily, network_daily = rules

        self.assertEqual(
            cooldown.dimension,
            "identity_cooldown",
        )
        self.assertEqual(
            cooldown.subject,
            "patient@example.com",
        )
        self.assertEqual(cooldown.limit, 1)
        self.assertEqual(
            cooldown.window_seconds,
            self.settings.resend_cooldown_seconds,
        )

        self.assertEqual(
            identity_daily.dimension,
            "identity_daily",
        )
        self.assertEqual(
            identity_daily.subject,
            "patient@example.com",
        )
        self.assertEqual(
            identity_daily.limit,
            self.settings.resend_identity_daily_limit,
        )
        self.assertEqual(
            identity_daily.window_seconds,
            self.settings.resend_daily_window_seconds,
        )

        self.assertEqual(
            network_daily.dimension,
            "network_daily",
        )
        self.assertEqual(
            network_daily.subject,
            "198.51.100.25",
        )
        self.assertNotEqual(
            network_daily.subject,
            "203.0.113.250",
        )
        self.assertEqual(
            network_daily.limit,
            self.settings.resend_network_daily_limit,
        )

    def test_resend_is_blocked_before_database_and_delivery(self):
        from gateway import main

        limiter = RecordingLimiter(
            decision=RateLimitDecision(
                allowed=False,
                retry_after_seconds=60,
                remaining=0,
            )
        )

        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ), patch.object(
            main,
            "_send_email_verification",
            side_effect=AssertionError(
                "Verification delivery was reached"
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                main.resend_email_verification(
                    request_data=(
                        main.EmailVerificationResendSchema(
                            email="patient@example.com"
                        )
                    ),
                    request=self.request,
                    db=DatabaseMustNotBeUsed(),
                )

        self.assertEqual(
            raised.exception.status_code,
            429,
        )
        self.assertEqual(
            raised.exception.detail,
            "Too many verification requests",
        )
        self.assertEqual(
            raised.exception.headers,
            {"Retry-After": "60"},
        )
        self.assertEqual(
            limiter.calls[0][0],
            "verification_resend",
        )

    def test_unknown_resend_identity_uses_the_same_policy(self):
        from gateway import main

        limiter = RecordingLimiter()
        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ):
            main._enforce_authentication_rate_limit(
                action="verification_resend",
                identity="missing@example.com",
                request=self.request,
            )

        action, rules = limiter.calls[0]
        self.assertEqual(action, "verification_resend")
        self.assertEqual(
            rules[0].subject,
            "missing@example.com",
        )
        self.assertEqual(
            rules[1].subject,
            "missing@example.com",
        )

    def test_redis_failure_returns_sanitized_503(self):
        from gateway import main

        limiter = RecordingLimiter(
            error=RateLimitUnavailable(
                "redis://secret@internal-host:6379"
            )
        )

        with patch.object(
            main,
            "auth_rate_limiter",
            limiter,
        ), self.assertLogs(
            "gateway.main",
            level="ERROR",
        ) as logs:
            with self.assertRaises(HTTPException) as raised:
                main._enforce_authentication_rate_limit(
                    action="login",
                    identity="patient@example.com",
                    request=self.request,
                )

        self.assertEqual(
            raised.exception.status_code,
            503,
        )
        self.assertEqual(
            raised.exception.detail,
            "Authentication service temporarily unavailable",
        )

        public_and_logs = (
            str(raised.exception.detail)
            + " "
            + " ".join(logs.output)
        )
        self.assertNotIn(
            "internal-host",
            public_and_logs,
        )
        self.assertNotIn(
            "secret@",
            public_and_logs,
        )

    def test_missing_direct_client_address_fails_closed(self):
        from gateway import main

        request = SimpleNamespace(
            client=None,
            headers={
                "x-forwarded-for": "203.0.113.99",
            },
        )

        with patch.object(
            main,
            "auth_rate_limiter",
            RecordingLimiter(),
        ):
            with self.assertRaises(HTTPException) as raised:
                main._enforce_authentication_rate_limit(
                    action="login",
                    identity="patient@example.com",
                    request=request,
                )

        self.assertEqual(
            raised.exception.status_code,
            503,
        )


if __name__ == "__main__":
    unittest.main()
