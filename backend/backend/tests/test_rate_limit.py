from __future__ import annotations

import unittest

from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.rate_limit import (
    AuthenticationRateLimitSettings,
    RateLimitConfigurationError,
    RateLimitRule,
    RateLimitUnavailable,
    RedisRateLimiter,
)


class RecordingRedis:
    def __init__(self, response=(1, 0, 4), error=None):
        self.response = response
        self.error = error
        self.calls = []

    def eval(self, script, number_of_keys, *values):
        self.calls.append(
            (script, number_of_keys, values)
        )
        if self.error is not None:
            raise self.error
        return self.response


class RedisRateLimiterTests(unittest.TestCase):
    def make_limiter(self, client):
        return RedisRateLimiter(
            client=client,
            key_secret="test-secret-never-log",
        )

    def rules(self):
        return (
            RateLimitRule(
                dimension="identity",
                subject="patient@example.com",
                limit=10,
                window_seconds=300,
            ),
            RateLimitRule(
                dimension="network",
                subject="203.0.113.10",
                limit=100,
                window_seconds=300,
            ),
        )

    def test_checks_all_dimensions_in_one_atomic_script(self):
        client = RecordingRedis(response=(1, 0, 9))
        decision = self.make_limiter(client).check(
            action="login",
            rules=self.rules(),
        )

        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_seconds, 0)
        self.assertEqual(decision.remaining, 9)
        self.assertEqual(len(client.calls), 1)

        script, number_of_keys, values = client.calls[0]
        self.assertIn('redis.call("INCR", key)', script)
        self.assertEqual(number_of_keys, 2)

        keys = values[:number_of_keys]
        arguments = values[number_of_keys:]
        self.assertEqual(
            arguments,
            (10, 300, 100, 300),
        )
        self.assertIn(":login:identity:", keys[0])
        self.assertIn(":login:network:", keys[1])

    def test_plain_identity_and_address_never_enter_redis_keys(self):
        client = RecordingRedis()
        limiter = self.make_limiter(client)
        limiter.check(action="login", rules=self.rules())

        _, number_of_keys, values = client.calls[0]
        keys = values[:number_of_keys]
        joined = " ".join(str(key) for key in keys)

        self.assertNotIn("patient@example.com", joined)
        self.assertNotIn("203.0.113.10", joined)

    def test_same_subject_is_stable_but_secret_changes_digest(self):
        first_client = RecordingRedis()
        second_client = RecordingRedis()

        self.make_limiter(first_client).check(
            action="login",
            rules=self.rules(),
        )
        RedisRateLimiter(
            client=second_client,
            key_secret="different-secret",
        ).check(
            action="login",
            rules=self.rules(),
        )

        first_key = first_client.calls[0][2][0]
        second_key = second_client.calls[0][2][0]
        self.assertNotEqual(first_key, second_key)

    def test_blocked_decision_preserves_retry_after(self):
        client = RecordingRedis(response=(0, 287, 0))
        decision = self.make_limiter(client).check(
            action="login",
            rules=self.rules(),
        )

        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_seconds, 287)
        self.assertEqual(decision.remaining, 0)

    def test_redis_failure_becomes_sanitized_unavailable_error(self):
        client = RecordingRedis(
            error=RedisConnectionError(
                "redis://secret@internal-host:6379"
            )
        )

        with self.assertRaisesRegex(
            RateLimitUnavailable,
            "rate limiter is unavailable",
        ) as raised:
            self.make_limiter(client).check(
                action="login",
                rules=self.rules(),
            )

        self.assertNotIn(
            "internal-host",
            str(raised.exception),
        )

    def test_invalid_redis_response_fails_closed(self):
        client = RecordingRedis(response=("bad",))

        with self.assertRaises(RateLimitUnavailable):
            self.make_limiter(client).check(
                action="login",
                rules=self.rules(),
            )

    def test_invalid_rule_and_action_are_rejected(self):
        with self.assertRaises(RateLimitConfigurationError):
            RateLimitRule(
                dimension="Invalid Dimension",
                subject="patient@example.com",
                limit=1,
                window_seconds=60,
            )

        with self.assertRaises(RateLimitConfigurationError):
            self.make_limiter(RecordingRedis()).check(
                action="Login Attempt",
                rules=self.rules(),
            )

    def test_empty_secret_and_rules_are_rejected(self):
        with self.assertRaises(RateLimitConfigurationError):
            RedisRateLimiter(
                client=RecordingRedis(),
                key_secret="",
            )

        with self.assertRaises(RateLimitConfigurationError):
            self.make_limiter(RecordingRedis()).check(
                action="login",
                rules=(),
            )


class AuthenticationRateLimitSettingsTests(unittest.TestCase):
    def test_defaults_balance_identity_and_shared_network_limits(self):
        settings = AuthenticationRateLimitSettings.from_env({})

        self.assertEqual(settings.signup_identity_limit, 3)
        self.assertEqual(settings.signup_network_limit, 20)
        self.assertEqual(settings.signup_window_seconds, 3600)
        self.assertEqual(
            settings.login_identity_network_limit,
            10,
        )
        self.assertEqual(settings.login_network_limit, 100)
        self.assertEqual(settings.login_window_seconds, 300)
        self.assertEqual(settings.resend_cooldown_seconds, 60)
        self.assertEqual(
            settings.resend_identity_daily_limit,
            5,
        )
        self.assertEqual(
            settings.resend_network_daily_limit,
            50,
        )
        self.assertEqual(
            settings.resend_daily_window_seconds,
            86400,
        )
        self.assertEqual(settings.redis_timeout_seconds, 1.0)

    def test_every_policy_value_can_be_configured(self):
        settings = AuthenticationRateLimitSettings.from_env({
            "MEDUNO_SIGNUP_IDENTITY_LIMIT": "4",
            "MEDUNO_SIGNUP_NETWORK_LIMIT": "30",
            "MEDUNO_SIGNUP_RATE_WINDOW_SECONDS": "7200",
            "MEDUNO_LOGIN_IDENTITY_NETWORK_LIMIT": "12",
            "MEDUNO_LOGIN_NETWORK_LIMIT": "150",
            "MEDUNO_LOGIN_RATE_WINDOW_SECONDS": "600",
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "COOLDOWN_SECONDS"
            ): "90",
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "IDENTITY_DAILY_LIMIT"
            ): "7",
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "NETWORK_DAILY_LIMIT"
            ): "75",
            (
                "MEDUNO_EMAIL_VERIFICATION_RESEND_"
                "DAILY_WINDOW_SECONDS"
            ): "43200",
            "MEDUNO_AUTH_REDIS_TIMEOUT_SECONDS": "0.75",
        })

        self.assertEqual(settings.signup_identity_limit, 4)
        self.assertEqual(settings.signup_network_limit, 30)
        self.assertEqual(settings.signup_window_seconds, 7200)
        self.assertEqual(
            settings.login_identity_network_limit,
            12,
        )
        self.assertEqual(settings.login_network_limit, 150)
        self.assertEqual(settings.login_window_seconds, 600)
        self.assertEqual(settings.resend_cooldown_seconds, 90)
        self.assertEqual(
            settings.resend_identity_daily_limit,
            7,
        )
        self.assertEqual(
            settings.resend_network_daily_limit,
            75,
        )
        self.assertEqual(
            settings.resend_daily_window_seconds,
            43200,
        )
        self.assertEqual(settings.redis_timeout_seconds, 0.75)

    def test_zero_negative_and_non_integer_values_are_rejected(self):
        invalid_values = ("0", "-1", "not-a-number")

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(
                    RateLimitConfigurationError
                ):
                    AuthenticationRateLimitSettings.from_env({
                        "MEDUNO_LOGIN_IDENTITY_NETWORK_LIMIT": value,
                    })

        resend_variables = (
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
        for variable in resend_variables:
            for value in invalid_values:
                with self.subTest(
                    variable=variable,
                    value=value,
                ):
                    with self.assertRaises(
                        RateLimitConfigurationError
                    ):
                        AuthenticationRateLimitSettings.from_env({
                            variable: value,
                        })

        for value in ("0", "-1", "not-a-number"):
            with self.subTest(timeout=value):
                with self.assertRaises(
                    RateLimitConfigurationError
                ):
                    AuthenticationRateLimitSettings.from_env({
                        "MEDUNO_AUTH_REDIS_TIMEOUT_SECONDS": value,
                    })


if __name__ == "__main__":
    unittest.main()
