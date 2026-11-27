from __future__ import annotations

import os
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Callable, Mapping
from urllib.parse import urlencode, urlparse


class EmailVerificationDeliveryError(RuntimeError):
    pass


class EmailVerificationDeliveryConfigurationError(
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


def _binary_flag(
    environment: Mapping[str, str],
    name: str,
    default: bool = False,
) -> bool:
    raw = _value(
        environment,
        name,
        "1" if default else "0",
    )
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise EmailVerificationDeliveryConfigurationError(
        f"{name} must be 0 or 1"
    )


def _positive_int(
    environment: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    raw = _value(environment, name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise (
            EmailVerificationDeliveryConfigurationError(
                f"{name} must be an integer"
            )
        ) from error

    if value <= 0:
        raise (
            EmailVerificationDeliveryConfigurationError(
                f"{name} must be positive"
            )
        )
    return value


def _positive_float(
    environment: Mapping[str, str],
    name: str,
    default: float,
) -> float:
    raw = _value(environment, name, str(default))
    try:
        value = float(raw)
    except ValueError as error:
        raise (
            EmailVerificationDeliveryConfigurationError(
                f"{name} must be a number"
            )
        ) from error

    if value <= 0:
        raise (
            EmailVerificationDeliveryConfigurationError(
                f"{name} must be positive"
            )
        )
    return value


@dataclass(frozen=True, slots=True)
class EmailVerificationDeliverySettings:
    environment: str
    mode: str
    development_auto_verify: bool
    token_secret: str
    token_ttl_seconds: int
    public_app_url: str
    smtp_host: str
    smtp_port: int
    smtp_username: str
    smtp_password: str
    smtp_from_address: str
    smtp_timeout_seconds: float

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ):
        environment = environment or os.environ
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
            "MEDUNO_EMAIL_VERIFICATION_MODE",
            "disabled",
        ).lower()
        if delivery_mode not in {"disabled", "smtp"}:
            raise (
                EmailVerificationDeliveryConfigurationError(
                    "MEDUNO_EMAIL_VERIFICATION_MODE "
                    "must be disabled or smtp"
                )
            )

        development_auto_verify = _binary_flag(
            environment,
            "MEDUNO_DEV_AUTO_VERIFY",
        )
        if production and development_auto_verify:
            raise EmailVerificationDeliveryConfigurationError(
                "MEDUNO_DEV_AUTO_VERIFY cannot be enabled "
                "in production"
            )
        if (
            delivery_mode == "smtp"
            and development_auto_verify
        ):
            raise EmailVerificationDeliveryConfigurationError(
                "MEDUNO_DEV_AUTO_VERIFY cannot be combined "
                "with SMTP email verification"
            )

        token_secret = _value(
            environment,
            "MEDUNO_EMAIL_VERIFICATION_SECRET",
        )
        token_ttl_seconds = _positive_int(
            environment,
            "MEDUNO_EMAIL_VERIFICATION_TTL_SECONDS",
            86400,
        )
        if token_ttl_seconds > 7 * 24 * 60 * 60:
            raise (
                EmailVerificationDeliveryConfigurationError(
                    "Email verification TTL cannot "
                    "exceed 7 days"
                )
            )

        public_app_url = _value(
            environment,
            "MEDUNO_PUBLIC_APP_URL",
        ).rstrip("/")
        smtp_host = _value(
            environment,
            "MEDUNO_SMTP_HOST",
        )
        smtp_port = _positive_int(
            environment,
            "MEDUNO_SMTP_PORT",
            587,
        )
        smtp_username = _value(
            environment,
            "MEDUNO_SMTP_USERNAME",
        )
        smtp_password = _value(
            environment,
            "MEDUNO_SMTP_PASSWORD",
        )
        smtp_from_address = _value(
            environment,
            "MEDUNO_SMTP_FROM_ADDRESS",
        )
        smtp_timeout_seconds = _positive_float(
            environment,
            "MEDUNO_SMTP_TIMEOUT_SECONDS",
            5.0,
        )

        if token_secret and len(
            token_secret.encode("utf-8")
        ) < 32:
            raise (
                EmailVerificationDeliveryConfigurationError(
                    "MEDUNO_EMAIL_VERIFICATION_SECRET "
                    "must contain at least 32 bytes"
                )
            )

        if public_app_url:
            parsed = urlparse(public_app_url)
            local_development = (
                not production
                and parsed.scheme == "http"
                and parsed.hostname in {
                    "127.0.0.1",
                    "localhost",
                }
            )
            if not (
                parsed.scheme == "https"
                or local_development
            ):
                raise (
                    EmailVerificationDeliveryConfigurationError(
                        "MEDUNO_PUBLIC_APP_URL must use "
                        "HTTPS outside local development"
                    )
                )
            if not parsed.netloc:
                raise (
                    EmailVerificationDeliveryConfigurationError(
                        "MEDUNO_PUBLIC_APP_URL is invalid"
                    )
                )

        if production:
            missing = []
            if delivery_mode != "smtp":
                missing.append(
                    "MEDUNO_EMAIL_VERIFICATION_MODE=smtp"
                )
            for variable, value in (
                (
                    "MEDUNO_EMAIL_VERIFICATION_SECRET",
                    token_secret,
                ),
                (
                    "MEDUNO_PUBLIC_APP_URL",
                    public_app_url,
                ),
                ("MEDUNO_SMTP_HOST", smtp_host),
                (
                    "MEDUNO_SMTP_USERNAME",
                    smtp_username,
                ),
                (
                    "MEDUNO_SMTP_PASSWORD",
                    smtp_password,
                ),
                (
                    "MEDUNO_SMTP_FROM_ADDRESS",
                    smtp_from_address,
                ),
            ):
                if not value:
                    missing.append(variable)

            if missing:
                raise (
                    EmailVerificationDeliveryConfigurationError(
                        "Production email verification "
                        "configuration is incomplete: "
                        + ", ".join(missing)
                    )
                )

        if delivery_mode == "smtp":
            missing = [
                variable
                for variable, value in (
                    (
                        "MEDUNO_EMAIL_VERIFICATION_SECRET",
                        token_secret,
                    ),
                    (
                        "MEDUNO_PUBLIC_APP_URL",
                        public_app_url,
                    ),
                    ("MEDUNO_SMTP_HOST", smtp_host),
                    (
                        "MEDUNO_SMTP_USERNAME",
                        smtp_username,
                    ),
                    (
                        "MEDUNO_SMTP_PASSWORD",
                        smtp_password,
                    ),
                    (
                        "MEDUNO_SMTP_FROM_ADDRESS",
                        smtp_from_address,
                    ),
                )
                if not value
            ]
            if missing:
                raise (
                    EmailVerificationDeliveryConfigurationError(
                        "SMTP email verification "
                        "configuration is incomplete: "
                        + ", ".join(missing)
                    )
                )

        return cls(
            environment=mode_name,
            mode=delivery_mode,
            development_auto_verify=(
                development_auto_verify
            ),
            token_secret=token_secret,
            token_ttl_seconds=token_ttl_seconds,
            public_app_url=public_app_url,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_username=smtp_username,
            smtp_password=smtp_password,
            smtp_from_address=smtp_from_address,
            smtp_timeout_seconds=smtp_timeout_seconds,
        )

    @property
    def enabled(self) -> bool:
        return self.mode == "smtp"

    def verification_url(self, token: str) -> str:
        if not self.public_app_url:
            raise EmailVerificationDeliveryError(
                "Email verification is not configured"
            )
        query = urlencode({"token": str(token)})
        return (
            f"{self.public_app_url}/verify-email"
            f"?{query}"
        )


class DisabledEmailVerificationSender:
    def send(
        self,
        *,
        recipient: str,
        recipient_name: str,
        token: str,
    ) -> None:
        raise EmailVerificationDeliveryError(
            "Email verification delivery is disabled"
        )


class SMTPEmailVerificationSender:
    """Sends a verification link without logging its token."""

    def __init__(
        self,
        *,
        settings: EmailVerificationDeliverySettings,
        smtp_factory: Callable = smtplib.SMTP,
    ):
        if not settings.enabled:
            raise (
                EmailVerificationDeliveryConfigurationError(
                    "SMTP sender requires smtp mode"
                )
            )
        self.settings = settings
        self.smtp_factory = smtp_factory

    def send(
        self,
        *,
        recipient: str,
        recipient_name: str,
        token: str,
    ) -> None:
        message = EmailMessage()
        message["Subject"] = (
            "Verify your MEDUNO email address"
        )
        message["From"] = (
            self.settings.smtp_from_address
        )
        message["To"] = recipient

        # Signup names are never reflected into security email
        # content. Keeping this argument preserves sender compatibility.
        _ = recipient_name
        verification_url = (
            self.settings.verification_url(token)
        )
        message.set_content(
            "Hello,\n\n"
            "Verify your MEDUNO email address using "
            "the secure link below. The link expires "
            "in 24 hours and can be used once.\n\n"
            f"{verification_url}\n\n"
            "If you did not create this account, "
            "you can ignore this email.\n"
        )

        try:
            with self.smtp_factory(
                self.settings.smtp_host,
                self.settings.smtp_port,
                timeout=(
                    self.settings
                    .smtp_timeout_seconds
                ),
            ) as client:
                client.ehlo()
                client.starttls(
                    context=ssl.create_default_context()
                )
                client.ehlo()
                client.login(
                    self.settings.smtp_username,
                    self.settings.smtp_password,
                )
                client.send_message(message)
        except Exception as error:
            # SMTP errors can contain internal hosts or
            # credentials. Callers receive only a safe type.
            raise EmailVerificationDeliveryError(
                "Verification email could not be sent"
            ) from error
