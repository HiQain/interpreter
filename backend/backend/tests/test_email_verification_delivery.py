import unittest
from urllib.parse import parse_qs, urlparse

from gateway.email_verification_delivery import (
    DisabledEmailVerificationSender,
    EmailVerificationDeliveryConfigurationError,
    EmailVerificationDeliveryError,
    EmailVerificationDeliverySettings,
    SMTPEmailVerificationSender,
)


SECRET = "v" * 48


def smtp_environment(**overrides):
    environment = {
        "MEDUNO_ENV": "production",
        "MEDUNO_EMAIL_VERIFICATION_MODE": "smtp",
        "MEDUNO_EMAIL_VERIFICATION_SECRET": SECRET,
        "MEDUNO_EMAIL_VERIFICATION_TTL_SECONDS": "86400",
        "MEDUNO_PUBLIC_APP_URL": (
            "https://app.meduno.example"
        ),
        "MEDUNO_SMTP_HOST": "smtp.example.com",
        "MEDUNO_SMTP_PORT": "587",
        "MEDUNO_SMTP_USERNAME": "mailer",
        "MEDUNO_SMTP_PASSWORD": "private-password",
        "MEDUNO_SMTP_FROM_ADDRESS": (
            "security@meduno.example"
        ),
        "MEDUNO_SMTP_TIMEOUT_SECONDS": "4.5",
    }
    environment.update(overrides)
    return environment


class RecordingSMTP:
    instances = []

    def __init__(
        self,
        host,
        port,
        *,
        timeout,
    ):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.calls = []
        self.message = None
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(
        self,
        exception_type,
        exception,
        traceback,
    ):
        return False

    def ehlo(self):
        self.calls.append(("ehlo",))

    def starttls(self, *, context):
        self.calls.append(("starttls", context))

    def login(self, username, password):
        self.calls.append(
            ("login", username, password)
        )

    def send_message(self, message):
        self.calls.append(("send_message",))
        self.message = message


class FailingSMTP:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "smtp://user:password@internal-host"
        )


class EmailVerificationDeliverySettingsTests(
    unittest.TestCase
):
    def test_development_can_keep_delivery_disabled(self):
        settings = (
            EmailVerificationDeliverySettings
            .from_env({})
        )

        self.assertFalse(settings.enabled)
        self.assertEqual(settings.mode, "disabled")
        self.assertFalse(
            settings.development_auto_verify
        )
        self.assertEqual(
            settings.token_ttl_seconds,
            86400,
        )

    def test_development_auto_verify_is_explicit(self):
        settings = (
            EmailVerificationDeliverySettings
            .from_env({
                "MEDUNO_ENV": "development",
                "MEDUNO_DEV_AUTO_VERIFY": "1",
            })
        )

        self.assertFalse(settings.enabled)
        self.assertTrue(
            settings.development_auto_verify
        )

    def test_auto_verify_is_rejected_in_production(self):
        with self.assertRaisesRegex(
            EmailVerificationDeliveryConfigurationError,
            "cannot be enabled in production",
        ):
            (
                EmailVerificationDeliverySettings
                .from_env({
                    "MEDUNO_ENV": "production",
                    "MEDUNO_DEV_AUTO_VERIFY": "1",
                })
            )

    def test_auto_verify_cannot_coexist_with_smtp(self):
        with self.assertRaisesRegex(
            EmailVerificationDeliveryConfigurationError,
            "cannot be combined",
        ):
            (
                EmailVerificationDeliverySettings
                .from_env({
                    **smtp_environment(),
                    "MEDUNO_ENV": "development",
                    "MEDUNO_DEV_AUTO_VERIFY": "1",
                })
            )

    def test_auto_verify_rejects_ambiguous_values(self):
        for value in ("true", "yes", "-1", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    EmailVerificationDeliveryConfigurationError,
                    "must be 0 or 1",
                ):
                    (
                        EmailVerificationDeliverySettings
                        .from_env({
                            "MEDUNO_DEV_AUTO_VERIFY":
                                value,
                        })
                    )

    def test_production_requires_complete_smtp(self):
        with self.assertRaises(
            EmailVerificationDeliveryConfigurationError
        ):
            (
                EmailVerificationDeliverySettings
                .from_env({
                    "MEDUNO_ENV": "production",
                })
            )

    def test_production_accepts_secure_smtp(self):
        settings = (
            EmailVerificationDeliverySettings
            .from_env(smtp_environment())
        )

        self.assertTrue(settings.enabled)
        self.assertEqual(
            settings.smtp_host,
            "smtp.example.com",
        )
        self.assertEqual(settings.smtp_port, 587)
        self.assertEqual(
            settings.smtp_timeout_seconds,
            4.5,
        )

    def test_rejects_short_secret_and_unsafe_url(self):
        invalid_cases = (
            {
                "MEDUNO_EMAIL_VERIFICATION_SECRET":
                    "short",
            },
            {
                "MEDUNO_PUBLIC_APP_URL":
                    "http://app.meduno.example",
            },
        )

        for override in invalid_cases:
            with self.subTest(override=override):
                with self.assertRaises(
                    EmailVerificationDeliveryConfigurationError
                ):
                    (
                        EmailVerificationDeliverySettings
                        .from_env(
                            smtp_environment(
                                **override
                            )
                        )
                    )

    def test_local_http_url_is_development_only(self):
        settings = (
            EmailVerificationDeliverySettings
            .from_env({
                **smtp_environment(),
                "MEDUNO_ENV": "development",
                "MEDUNO_PUBLIC_APP_URL":
                    "http://localhost:5173",
            })
        )

        self.assertEqual(
            settings.public_app_url,
            "http://localhost:5173",
        )

    def test_invalid_ttl_and_timeout_are_rejected(self):
        cases = (
            {
                "MEDUNO_EMAIL_VERIFICATION_TTL_SECONDS":
                    "0",
            },
            {
                "MEDUNO_EMAIL_VERIFICATION_TTL_SECONDS":
                    "604801",
            },
            {
                "MEDUNO_SMTP_TIMEOUT_SECONDS": "0",
            },
            {
                "MEDUNO_SMTP_TIMEOUT_SECONDS":
                    "not-a-number",
            },
        )

        for override in cases:
            with self.subTest(override=override):
                with self.assertRaises(
                    EmailVerificationDeliveryConfigurationError
                ):
                    (
                        EmailVerificationDeliverySettings
                        .from_env(
                            smtp_environment(
                                **override
                            )
                        )
                    )


class SMTPEmailVerificationSenderTests(
    unittest.TestCase
):
    def setUp(self):
        RecordingSMTP.instances.clear()
        self.settings = (
            EmailVerificationDeliverySettings
            .from_env(smtp_environment())
        )

    def test_sends_tls_authenticated_bounded_email(self):
        sender = SMTPEmailVerificationSender(
            settings=self.settings,
            smtp_factory=RecordingSMTP,
        )

        raw_token = "secret/token+value"
        sender.send(
            recipient="patient@example.com",
            recipient_name="Patient",
            token=raw_token,
        )

        client = RecordingSMTP.instances[-1]
        self.assertEqual(
            client.host,
            "smtp.example.com",
        )
        self.assertEqual(client.port, 587)
        self.assertEqual(client.timeout, 4.5)
        self.assertEqual(
            [call[0] for call in client.calls],
            [
                "ehlo",
                "starttls",
                "ehlo",
                "login",
                "send_message",
            ],
        )
        self.assertEqual(
            client.message["To"],
            "patient@example.com",
        )
        self.assertEqual(
            client.message["From"],
            "security@meduno.example",
        )

        body = client.message.get_content()
        parsed = urlparse(
            next(
                line
                for line in body.splitlines()
                if line.startswith("https://")
            )
        )
        self.assertEqual(
            parsed.path,
            "/verify-email",
        )
        self.assertEqual(
            parse_qs(parsed.query)["token"],
            [raw_token],
        )

    def test_smtp_failure_is_sanitized(self):
        sender = SMTPEmailVerificationSender(
            settings=self.settings,
            smtp_factory=FailingSMTP,
        )

        with self.assertRaises(
            EmailVerificationDeliveryError
        ) as raised:
            sender.send(
                recipient="patient@example.com",
                recipient_name="Patient",
                token="private-token",
            )

        message = str(raised.exception)
        self.assertNotIn("internal-host", message)
        self.assertNotIn("password", message)
        self.assertNotIn("private-token", message)

    def test_disabled_sender_fails_closed(self):
        sender = DisabledEmailVerificationSender()

        with self.assertRaises(
            EmailVerificationDeliveryError
        ):
            sender.send(
                recipient="patient@example.com",
                recipient_name="Patient",
                token="private-token",
            )


if __name__ == "__main__":
    unittest.main()
