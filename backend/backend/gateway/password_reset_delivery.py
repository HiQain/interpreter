from __future__ import annotations

import os
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Callable, Mapping
from urllib.parse import urlencode

from .email_verification_delivery import (
    EmailVerificationDeliverySettings,
)


class PasswordResetDeliveryError(RuntimeError):
    pass


class PasswordResetDeliveryConfigurationError(
    RuntimeError
):
    pass


def _value(
    environment: Mapping[str, str],
    name: str,
    default: str = "",
) -> str:
    return str(
        environment.get(name) or default
    ).strip()


def _positive_int(
    environment: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    raw = _value(environment, name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise PasswordResetDeliveryConfigurationError(
            f"{name} must be an integer"
        ) from error

    if value <= 0:
        raise PasswordResetDeliveryConfigurationError(
            f"{name} must be positive"
        )
    return value


@dataclass(frozen=True, slots=True)
class PasswordResetDeliverySettings:
    environment: str
    mode: str
    token_secret: str
    token_ttl_seconds: int
    email_delivery: EmailVerificationDeliverySettings

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ):
        environment = environment or os.environ

        email_delivery = (
            EmailVerificationDeliverySettings.from_env(
                environment
            )
        )
        mode_name = _value(
            environment,
            "MEDUNO_ENV",
            "development",
        ).lower()
        production = mode_name in {
            "production",
            "prod",
        }

        delivery_mode = _value(
            environment,
            "MEDUNO_PASSWORD_RESET_MODE",
            "disabled",
        ).lower()
        if delivery_mode not in {
            "disabled",
            "smtp",
        }:
            raise (
                PasswordResetDeliveryConfigurationError(
                    "MEDUNO_PASSWORD_RESET_MODE "
                    "must be disabled or smtp"
                )
            )

        token_secret = _value(
            environment,
            "MEDUNO_PASSWORD_RESET_SECRET",
        )
        token_ttl_seconds = _positive_int(
            environment,
            "MEDUNO_PASSWORD_RESET_TTL_SECONDS",
            1800,
        )

        if not (
            60
            <= token_ttl_seconds
            <= 24 * 60 * 60
        ):
            raise (
                PasswordResetDeliveryConfigurationError(
                    "Password reset TTL must be between "
                    "60 seconds and 24 hours"
                )
            )

        if (
            token_secret
            and len(token_secret.encode("utf-8")) < 32
        ):
            raise (
                PasswordResetDeliveryConfigurationError(
                    "MEDUNO_PASSWORD_RESET_SECRET "
                    "must contain at least 32 bytes"
                )
            )

        if production:
            missing = []
            if delivery_mode != "smtp":
                missing.append(
                    "MEDUNO_PASSWORD_RESET_MODE=smtp"
                )
            if not token_secret:
                missing.append(
                    "MEDUNO_PASSWORD_RESET_SECRET"
                )
            if missing:
                raise (
                    PasswordResetDeliveryConfigurationError(
                        "Production password reset "
                        "configuration is incomplete: "
                        + ", ".join(missing)
                    )
                )

        if delivery_mode == "smtp":
            if not token_secret:
                raise (
                    PasswordResetDeliveryConfigurationError(
                        "SMTP password reset requires "
                        "MEDUNO_PASSWORD_RESET_SECRET"
                    )
                )
            if not email_delivery.enabled:
                raise (
                    PasswordResetDeliveryConfigurationError(
                        "SMTP password reset requires the "
                        "verified SMTP delivery contract"
                    )
                )

        return cls(
            environment=mode_name,
            mode=delivery_mode,
            token_secret=token_secret,
            token_ttl_seconds=token_ttl_seconds,
            email_delivery=email_delivery,
        )

    @property
    def enabled(self) -> bool:
        return self.mode == "smtp"

    def reset_url(self, token: str) -> str:
        public_app_url = (
            self.email_delivery.public_app_url
        )
        if not public_app_url:
            raise PasswordResetDeliveryError(
                "Password reset is not configured"
            )

        query = urlencode({"token": str(token)})
        return (
            f"{public_app_url}/reset-password"
            f"#{query}"
        )


class DisabledPasswordResetSender:
    def send(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        raise PasswordResetDeliveryError(
            "Password reset delivery is disabled"
        )


class SMTPPasswordResetSender:
    """Sends reset links without logging token or identity."""

    def __init__(
        self,
        *,
        settings: PasswordResetDeliverySettings,
        smtp_factory: Callable = smtplib.SMTP,
    ):
        if not settings.enabled:
            raise (
                PasswordResetDeliveryConfigurationError(
                    "SMTP sender requires smtp mode"
                )
            )

        self.settings = settings
        self.smtp_factory = smtp_factory

    def send(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        email_settings = (
            self.settings.email_delivery
        )
        reset_url = self.settings.reset_url(token)
        lifetime_minutes = max(
            1,
            self.settings.token_ttl_seconds // 60,
        )

        message = EmailMessage()
        message["Subject"] = (
            "Reset your MEDUNO password"
        )
        message["From"] = (
            email_settings.smtp_from_address
        )
        message["To"] = recipient
        message.set_content(
            "A password reset was requested for this "
            "MEDUNO account. Use the secure single-use "
            "link below. The link expires in "
            f"{lifetime_minutes} minutes.\n\n"
            f"{reset_url}\n\n"
            "If you did not request this reset, ignore "
            "this email. Your password has not changed.\n"
        )

        try:
            with self.smtp_factory(
                email_settings.smtp_host,
                email_settings.smtp_port,
                timeout=(
                    email_settings
                    .smtp_timeout_seconds
                ),
            ) as client:
                client.ehlo()
                client.starttls(
                    context=ssl.create_default_context()
                )
                client.ehlo()
                client.login(
                    email_settings.smtp_username,
                    email_settings.smtp_password,
                )
                client.send_message(message)
        except Exception as error:
            # SMTP exceptions can contain internal hosts,
            # credentials or recipient data.
            raise PasswordResetDeliveryError(
                "Password reset email could not be sent"
            ) from error


class DisabledPasswordChangedNotificationSender:
    """Safely does nothing when email delivery is disabled."""

    def send(self, *, recipient: str) -> None:
        _ = recipient


class SMTPPasswordChangedNotificationSender:
    """Sends a token-free credential-change security alert."""

    def __init__(
        self,
        *,
        settings: PasswordResetDeliverySettings,
        smtp_factory: Callable = smtplib.SMTP,
    ):
        if not settings.enabled:
            raise (
                PasswordResetDeliveryConfigurationError(
                    "SMTP notification sender requires smtp mode"
                )
            )

        self.settings = settings
        self.smtp_factory = smtp_factory

    def send(self, *, recipient: str) -> None:
        email_settings = self.settings.email_delivery

        message = EmailMessage()
        message["Subject"] = (
            "Your MEDUNO password was changed"
        )
        message["From"] = (
            email_settings.smtp_from_address
        )
        message["To"] = recipient
        message.set_content(
            "The password for your MEDUNO account was "
            "changed successfully. All previously issued "
            "MEDUNO sessions have been signed out.\n\n"
            "If you made this change, no further action is "
            "required. If you did not make this change, "
            "contact MEDUNO support immediately.\n"
        )

        try:
            with self.smtp_factory(
                email_settings.smtp_host,
                email_settings.smtp_port,
                timeout=(
                    email_settings.smtp_timeout_seconds
                ),
            ) as client:
                client.ehlo()
                client.starttls(
                    context=ssl.create_default_context()
                )
                client.ehlo()
                client.login(
                    email_settings.smtp_username,
                    email_settings.smtp_password,
                )
                client.send_message(message)
        except Exception as error:
            raise PasswordResetDeliveryError(
                "Security notification could not be sent"
            ) from error
