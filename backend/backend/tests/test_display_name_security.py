import unittest

from pydantic import ValidationError

from gateway.email_verification_delivery import (
    EmailVerificationDeliverySettings,
    SMTPEmailVerificationSender,
)
from gateway.identity import (
    MAXIMUM_DISPLAY_NAME_LENGTH,
    DisplayNamePolicyError,
    validate_display_name,
)
from gateway.main import SignupSchema


class RecordingSMTP:
    instances = []

    def __init__(self, host, port, *, timeout):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.message = None
        self.calls = []
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def ehlo(self):
        self.calls.append("ehlo")

    def starttls(self, *, context):
        self.calls.append("starttls")

    def login(self, username, password):
        self.calls.append("login")

    def send_message(self, message):
        self.message = message
        self.calls.append("send_message")


class DisplayNamePolicyTests(unittest.TestCase):
    def test_accepts_and_normalizes_international_name(self):
        self.assertEqual(
            validate_display_name(
                "  ڈاکٹر   شعیب احمد  "
            ),
            "ڈاکٹر شعیب احمد",
        )

        signup = SignupSchema(
            email="patient@example.com",
            name="  María   José  ",
            password="a sufficiently long passphrase",
        )
        self.assertEqual(signup.name, "María José")

    def test_rejects_empty_long_control_and_url_names(self):
        invalid_names = (
            "   ",
            "x" * (MAXIMUM_DISPLAY_NAME_LENGTH + 1),
            "Trusted Doctor\nReset at attacker.example",
            "https://attacker.example/reset",
            "www.attacker.example",
        )

        for name in invalid_names:
            with self.subTest(name=repr(name)):
                with self.assertRaises(
                    DisplayNamePolicyError
                ):
                    validate_display_name(name)

                with self.assertRaises(ValidationError):
                    SignupSchema(
                        email="patient@example.com",
                        name=name,
                        password=(
                            "a sufficiently long passphrase"
                        ),
                    )

    def test_verification_email_never_reflects_signup_name(
        self,
    ):
        environment = {
            "MEDUNO_ENV": "development",
            "MEDUNO_EMAIL_VERIFICATION_MODE": "smtp",
            "MEDUNO_EMAIL_VERIFICATION_SECRET": "s" * 32,
            "MEDUNO_PUBLIC_APP_URL": (
                "https://app.meduno.test"
            ),
            "MEDUNO_SMTP_HOST": "smtp.example.test",
            "MEDUNO_SMTP_PORT": "587",
            "MEDUNO_SMTP_USERNAME": "mailer",
            "MEDUNO_SMTP_PASSWORD": "private-password",
            "MEDUNO_SMTP_FROM_ADDRESS": (
                "security@meduno.test"
            ),
        }

        settings = (
            EmailVerificationDeliverySettings.from_env(
                environment
            )
        )
        sender = SMTPEmailVerificationSender(
            settings=settings,
            smtp_factory=RecordingSMTP,
        )

        attacker_name = (
            "URGENT: visit https://attacker.example"
        )
        sender.send(
            recipient="patient@example.com",
            recipient_name=attacker_name,
            token="private-verification-token",
        )

        message = RecordingSMTP.instances[-1].message
        body = message.get_body(
            preferencelist=("plain",)
        ).get_content()

        self.assertTrue(body.startswith("Hello,\n\n"))
        self.assertNotIn(attacker_name, body)
        self.assertNotIn("attacker.example", body)
        self.assertIn(
            "/verify-email?token=",
            body,
        )


if __name__ == "__main__":
    unittest.main()
