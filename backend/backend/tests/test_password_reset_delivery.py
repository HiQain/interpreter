import unittest
from urllib.parse import parse_qs, urlparse

from gateway.password_reset_delivery import (
    DisabledPasswordChangedNotificationSender,
    DisabledPasswordResetSender,
    PasswordResetDeliveryConfigurationError,
    PasswordResetDeliveryError,
    PasswordResetDeliverySettings,
    SMTPPasswordChangedNotificationSender,
    SMTPPasswordResetSender,
)


RESET_SECRET = (
    "password-reset-delivery-test-secret-"
    "with-more-than-thirty-two-bytes"
)
VERIFICATION_SECRET = (
    "email-verification-delivery-test-secret-"
    "with-more-than-thirty-two-bytes"
)


def smtp_environment(**updates):
    environment = {
        "MEDUNO_ENV": "development",
        "MEDUNO_EMAIL_VERIFICATION_MODE": "smtp",
        "MEDUNO_EMAIL_VERIFICATION_SECRET": (
            VERIFICATION_SECRET
        ),
        "MEDUNO_EMAIL_VERIFICATION_TTL_SECONDS": (
            "86400"
        ),
        "MEDUNO_PUBLIC_APP_URL": (
            "https://app.meduno.test"
        ),
        "MEDUNO_SMTP_HOST": "smtp.meduno.test",
        "MEDUNO_SMTP_PORT": "587",
        "MEDUNO_SMTP_USERNAME": "smtp-user",
        "MEDUNO_SMTP_PASSWORD": "smtp-password",
        "MEDUNO_SMTP_FROM_ADDRESS": (
            "security@meduno.test"
        ),
        "MEDUNO_SMTP_TIMEOUT_SECONDS": "3.5",
        "MEDUNO_PASSWORD_RESET_MODE": "smtp",
        "MEDUNO_PASSWORD_RESET_SECRET": RESET_SECRET,
        "MEDUNO_PASSWORD_RESET_TTL_SECONDS": "1800",
    }
    environment.update(updates)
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
        self.calls.append(
            ("starttls", context)
        )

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
            "smtp://private:password@internal-host"
        )


class PasswordResetDeliverySettingsTests(
    unittest.TestCase
):
    def test_development_can_keep_reset_disabled(self):
        settings = (
            PasswordResetDeliverySettings.from_env({
                "MEDUNO_ENV": "development",
                "MEDUNO_EMAIL_VERIFICATION_MODE": (
                    "disabled"
                ),
                "MEDUNO_PASSWORD_RESET_MODE": (
                    "disabled"
                ),
            })
        )

        self.assertFalse(settings.enabled)
        self.assertEqual(
            settings.token_ttl_seconds,
            1800,
        )

    def test_smtp_reuses_verified_delivery(self):
        settings = (
            PasswordResetDeliverySettings.from_env(
                smtp_environment()
            )
        )

        self.assertTrue(settings.enabled)
        self.assertTrue(
            settings.email_delivery.enabled
        )
        self.assertEqual(
            settings.token_secret,
            RESET_SECRET,
        )

    def test_production_requires_reset_service(self):
        environment = smtp_environment(
            MEDUNO_ENV="production",
            MEDUNO_PASSWORD_RESET_MODE="disabled",
            MEDUNO_PASSWORD_RESET_SECRET="",
        )

        with self.assertRaises(
            PasswordResetDeliveryConfigurationError
        ):
            PasswordResetDeliverySettings.from_env(
                environment
            )

    def test_rejects_short_secret_and_bad_ttl(self):
        with self.assertRaises(
            PasswordResetDeliveryConfigurationError
        ):
            PasswordResetDeliverySettings.from_env(
                smtp_environment(
                    MEDUNO_PASSWORD_RESET_SECRET="short"
                )
            )

        for ttl in ("0", "59", "86401", "invalid"):
            with self.subTest(ttl=ttl):
                with self.assertRaises(
                    PasswordResetDeliveryConfigurationError
                ):
                    PasswordResetDeliverySettings.from_env(
                        smtp_environment(
                            MEDUNO_PASSWORD_RESET_TTL_SECONDS=ttl
                        )
                    )

    def test_smtp_requires_verified_smtp_contract(self):
        with self.assertRaises(
            PasswordResetDeliveryConfigurationError
        ):
            PasswordResetDeliverySettings.from_env({
                "MEDUNO_ENV": "development",
                "MEDUNO_EMAIL_VERIFICATION_MODE": (
                    "disabled"
                ),
                "MEDUNO_PASSWORD_RESET_MODE": "smtp",
                "MEDUNO_PASSWORD_RESET_SECRET": (
                    RESET_SECRET
                ),
            })

    def test_reset_url_uses_only_reset_route(self):
        settings = (
            PasswordResetDeliverySettings.from_env(
                smtp_environment()
            )
        )

        raw_token = "secret/token+value"
        url = settings.reset_url(raw_token)
        parsed = urlparse(url)

        self.assertEqual(
            parsed.scheme,
            "https",
        )
        self.assertEqual(
            parsed.path,
            "/reset-password",
        )
        self.assertEqual(parsed.query, "")
        self.assertEqual(
            parse_qs(parsed.fragment)["token"],
            [raw_token],
        )


class PasswordResetSenderTests(unittest.TestCase):
    def setUp(self):
        RecordingSMTP.instances.clear()
        self.settings = (
            PasswordResetDeliverySettings.from_env(
                smtp_environment()
            )
        )

    def test_sends_tls_authenticated_bounded_email(self):
        sender = SMTPPasswordResetSender(
            settings=self.settings,
            smtp_factory=RecordingSMTP,
        )

        raw_token = "private-reset-token"
        sender.send(
            recipient="patient@example.com",
            token=raw_token,
        )

        self.assertEqual(
            len(RecordingSMTP.instances),
            1,
        )
        client = RecordingSMTP.instances[0]

        self.assertEqual(
            client.host,
            "smtp.meduno.test",
        )
        self.assertEqual(client.port, 587)
        self.assertEqual(client.timeout, 3.5)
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
            client.calls[3],
            (
                "login",
                "smtp-user",
                "smtp-password",
            ),
        )

        message = client.message
        self.assertEqual(
            message["To"],
            "patient@example.com",
        )
        self.assertEqual(
            message["From"],
            "security@meduno.test",
        )

        body = message.get_content()
        reset_url = self.settings.reset_url(raw_token)

        # The complete URL must occupy its own line. Literal
        # backslash-n text can corrupt link detection in clients.
        self.assertIn(
            f"\n{reset_url}\n",
            body,
        )
        self.assertNotIn(
            "\\n",
            body,
        )
        self.assertIn(
            "/reset-password#token=",
            body,
        )
        self.assertIn(
            "30 minutes",
            body,
        )
        self.assertNotIn(
            "smtp-password",
            body,
        )

    def test_smtp_failure_is_sanitized(self):
        sender = SMTPPasswordResetSender(
            settings=self.settings,
            smtp_factory=FailingSMTP,
        )

        with self.assertRaises(
            PasswordResetDeliveryError
        ) as raised:
            sender.send(
                recipient="patient@example.com",
                token="private-token",
            )

        message = str(raised.exception)
        self.assertEqual(
            message,
            "Password reset email could not be sent",
        )
        self.assertNotIn("internal-host", message)
        self.assertNotIn("smtp://", message)
        self.assertNotIn("private-token", message)
        self.assertNotIn(
            "smtp-password",
            message,
        )

    def test_disabled_sender_fails_closed(self):
        sender = DisabledPasswordResetSender()

        with self.assertRaises(
            PasswordResetDeliveryError
        ):
            sender.send(
                recipient="patient@example.com",
                token="private-token",
            )


class PasswordChangedNotificationSenderTests(
    unittest.TestCase
):
    def setUp(self):
        RecordingSMTP.instances.clear()
        self.settings = (
            PasswordResetDeliverySettings.from_env(
                smtp_environment()
            )
        )

    def test_sends_token_free_tls_security_alert(self):
        sender = SMTPPasswordChangedNotificationSender(
            settings=self.settings,
            smtp_factory=RecordingSMTP,
        )

        sender.send(
            recipient="patient@example.com",
        )

        self.assertEqual(
            len(RecordingSMTP.instances),
            1,
        )
        client = RecordingSMTP.instances[0]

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

        message = client.message
        body = message.get_content()

        self.assertEqual(
            message["Subject"],
            "Your MEDUNO password was changed",
        )
        self.assertEqual(
            message["To"],
            "patient@example.com",
        )
        self.assertIn(
            "password for your MEDUNO account was changed",
            body,
        )
        self.assertIn(
            "sessions have been signed out",
            body,
        )
        self.assertNotIn("#token=", body)
        self.assertNotIn("?token=", body)
        self.assertNotIn("private-token", body)
        self.assertNotIn("smtp-password", body)

    def test_notification_failure_is_sanitized(self):
        sender = SMTPPasswordChangedNotificationSender(
            settings=self.settings,
            smtp_factory=FailingSMTP,
        )

        with self.assertRaises(
            PasswordResetDeliveryError
        ) as raised:
            sender.send(
                recipient="patient@example.com",
            )

        message = str(raised.exception)
        self.assertEqual(
            message,
            "Security notification could not be sent",
        )
        self.assertNotIn("internal-host", message)
        self.assertNotIn("smtp://", message)
        self.assertNotIn("smtp-password", message)

    def test_disabled_notification_is_safe_noop(self):
        sender = (
            DisabledPasswordChangedNotificationSender()
        )

        self.assertIsNone(
            sender.send(
                recipient="patient@example.com",
            )
        )


if __name__ == "__main__":
    unittest.main()
