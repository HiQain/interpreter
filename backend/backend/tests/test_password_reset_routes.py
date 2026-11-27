from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.auth import hash_password, verify_password
from gateway.models import Base, User
from gateway.password_reset import PasswordResetService
from gateway.password_reset_delivery import (
    PasswordResetDeliveryError,
)
from gateway.rate_limit import (
    AuthenticationRateLimitSettings,
    RateLimitDecision,
)


SECRET = (
    "password-reset-route-test-secret-"
    "with-more-than-thirty-two-bytes"
)


class RecordingSender:
    def __init__(self):
        self.sent = []

    def send(self, *, recipient, token):
        self.sent.append({
            "recipient": recipient,
            "token": token,
        })


class RecordingNotificationSender:
    def __init__(self):
        self.sent = []

    def send(self, *, recipient):
        self.sent.append({
            "recipient": recipient,
        })


class FailingNotificationSender:
    def send(self, *, recipient):
        _ = recipient
        raise PasswordResetDeliveryError(
            "private SMTP detail must stay hidden"
        )


class RecordingLimiter:
    def __init__(self, decision=None):
        self.decision = decision or RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )
        self.calls = []

    def check(self, *, action, rules):
        self.calls.append((action, rules))
        return self.decision


class PasswordResetRouteTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        from gateway import main

        self.main = main
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.sender = RecordingSender()
        self.notification_sender = (
            RecordingNotificationSender()
        )
        self.service = PasswordResetService(
            session_factory=self.Session,
            token_secret=SECRET,
            ttl_seconds=1800,
            clock_ms=lambda: 1_800_000_000_000.0,
        )
        self.limiter = RecordingLimiter()
        self.session_registry = AsyncMock()
        self.request = SimpleNamespace(
            client=SimpleNamespace(
                host="198.51.100.61",
            ),
            headers={
                "x-forwarded-for": "203.0.113.90",
            },
        )

        self.patches = [
            patch.object(
                main,
                "PASSWORD_RESET_SETTINGS",
                SimpleNamespace(enabled=True),
            ),
            patch.object(
                main,
                "password_reset_service",
                self.service,
            ),
            patch.object(
                main,
                "password_reset_sender",
                self.sender,
            ),
            patch.object(
                main,
                "password_changed_notification_sender",
                self.notification_sender,
            ),
            patch.object(
                main,
                "auth_rate_limiter",
                self.limiter,
            ),
            patch.object(
                main,
                "active_websocket_sessions",
                self.session_registry,
            ),
        ]
        for active_patch in self.patches:
            active_patch.start()

    def tearDown(self):
        for active_patch in reversed(self.patches):
            active_patch.stop()
        self.engine.dispose()

    def create_user(
        self,
        email="patient@example.com",
        password="Original secure passphrase 123",
        verified=True,
    ):
        database = self.Session()
        try:
            user = User(
                email=email,
                name="Patient",
                password=hash_password(password),
                email_verified=verified,
                email_verified_at_ms=(
                    1_700_000_000_000.0
                    if verified
                    else None
                ),
            )
            database.add(user)
            database.commit()
        finally:
            database.close()

    def request_reset(self, email):
        return self.main.request_password_reset(
            self.main.PasswordResetRequestSchema(
                email=email,
            ),
            request=self.request,
        )

    def test_verified_account_receives_single_use_link(self):
        self.create_user()

        result = self.request_reset(
            " Patient@Example.com ",
        )

        self.assertEqual(
            result["message"],
            self.main.PASSWORD_RESET_NEUTRAL_MESSAGE,
        )
        self.assertEqual(len(self.sender.sent), 1)
        self.assertEqual(
            self.sender.sent[0]["recipient"],
            "patient@example.com",
        )
        self.assertTrue(self.sender.sent[0]["token"])

    def test_unknown_and_unverified_accounts_are_neutral(self):
        unknown = self.request_reset(
            "missing@example.com",
        )
        self.create_user(
            email="pending@example.com",
            verified=False,
        )
        pending = self.request_reset(
            "pending@example.com",
        )

        self.assertEqual(
            unknown["message"],
            self.main.PASSWORD_RESET_NEUTRAL_MESSAGE,
        )
        self.assertEqual(
            pending["message"],
            self.main.PASSWORD_RESET_NEUTRAL_MESSAGE,
        )
        self.assertEqual(self.sender.sent, [])

    async def test_confirm_replaces_password_and_link_is_single_use(
        self,
    ):
        old_password = "Original secure passphrase 123"
        new_password = "Replacement secure passphrase 456"
        self.create_user(password=old_password)
        self.request_reset("patient@example.com")
        token = self.sender.sent[0]["token"]

        result = await self.main.confirm_password_reset(
            self.main.PasswordResetConfirmSchema(
                token=token,
                new_password=new_password,
            )
        )

        self.assertEqual(
            result,
            {
                "message": "Password reset successfully",
                "email": "patient@example.com",
            },
        )
        self.assertEqual(
            self.notification_sender.sent,
            [{"recipient": "patient@example.com"}],
        )

        database = self.Session()
        reset_user = database.query(User).one()
        self.session_registry.revoke_before.assert_awaited_once_with(
            user_id=int(reset_user.id),
            minimum_auth_version=1,
        )
        try:
            user = (
                database.query(User)
                .filter(User.email == "patient@example.com")
                .one()
            )
            self.assertFalse(
                verify_password(old_password, user.password)
            )
            self.assertTrue(
                verify_password(new_password, user.password)
            )
        finally:
            database.close()

        with self.assertRaises(HTTPException) as reused:
            await self.main.confirm_password_reset(
                self.main.PasswordResetConfirmSchema(
                    token=token,
                    new_password=(
                        "Another secure replacement 789"
                    ),
                )
            )
        self.assertEqual(
            reused.exception.status_code,
            400,
        )
        self.assertEqual(
            reused.exception.detail,
            "Password reset link is invalid",
        )


    async def test_notification_failure_does_not_fail_reset(
        self,
    ):
        old_password = "Original secure passphrase 123"
        new_password = "Replacement secure passphrase 456"
        self.create_user(password=old_password)
        self.request_reset("patient@example.com")
        token = self.sender.sent[0]["token"]

        with patch.object(
            self.main,
            "password_changed_notification_sender",
            FailingNotificationSender(),
        ):
            with self.assertLogs(
                self.main.LOGGER,
                level="ERROR",
            ) as captured:
                result = await self.main.confirm_password_reset(
                    self.main.PasswordResetConfirmSchema(
                        token=token,
                        new_password=new_password,
                    )
                )

        self.assertEqual(
            result["message"],
            "Password reset successfully",
        )
        self.assertEqual(
            result["email"],
            "patient@example.com",
        )
        self.assertTrue(
            any(
                "Password changed notification failed "
                "(PasswordResetDeliveryError)"
                in message
                for message in captured.output
            )
        )
        self.assertTrue(
            all(
                "private SMTP detail" not in message
                for message in captured.output
            )
        )

        database = self.Session()
        try:
            user = database.query(User).one()
            self.assertTrue(
                verify_password(
                    new_password,
                    user.password,
                )
            )
            self.assertEqual(user.auth_version, 1)
        finally:
            database.close()

    async def test_invalid_confirmation_is_sanitized(self):
        with self.assertRaises(HTTPException) as invalid:
            await self.main.confirm_password_reset(
                self.main.PasswordResetConfirmSchema(
                    token="unknown-private-token",
                    new_password=(
                        "Replacement secure passphrase 456"
                    ),
                )
            )

        self.assertEqual(invalid.exception.status_code, 400)
        self.assertEqual(
            invalid.exception.detail,
            "Password reset link is invalid",
        )
        self.assertNotIn(
            "unknown-private-token",
            str(invalid.exception.detail),
        )

    def test_disabled_request_stays_neutral(self):
        with patch.object(
            self.main,
            "PASSWORD_RESET_SETTINGS",
            SimpleNamespace(enabled=False),
        ):
            result = self.request_reset(
                "missing@example.com",
            )

        self.assertEqual(
            result["message"],
            self.main.PASSWORD_RESET_NEUTRAL_MESSAGE,
        )
        self.assertEqual(self.sender.sent, [])

    def test_request_uses_dedicated_atomic_policy(self):
        self.request_reset("patient@example.com")

        self.assertEqual(len(self.limiter.calls), 1)
        action, rules = self.limiter.calls[0]
        self.assertEqual(
            action,
            "password_reset_request",
        )
        self.assertEqual(len(rules), 3)

        cooldown, identity_daily, network_daily = rules
        settings = (
            AuthenticationRateLimitSettings.from_env({})
        )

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
            settings.password_reset_cooldown_seconds,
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
            settings.password_reset_identity_daily_limit,
        )
        self.assertEqual(
            identity_daily.window_seconds,
            settings.password_reset_daily_window_seconds,
        )

        self.assertEqual(
            network_daily.dimension,
            "network_daily",
        )
        self.assertEqual(
            network_daily.subject,
            "198.51.100.61",
        )
        self.assertNotEqual(
            network_daily.subject,
            "203.0.113.90",
        )
        self.assertEqual(
            network_daily.limit,
            settings.password_reset_network_daily_limit,
        )

    def test_blocked_request_stops_before_token_and_email(self):
        limiter = RecordingLimiter(
            decision=RateLimitDecision(
                allowed=False,
                retry_after_seconds=60,
                remaining=0,
            )
        )

        with patch.object(
            self.main,
            "auth_rate_limiter",
            limiter,
        ), patch.object(
            self.main,
            "_send_password_reset",
            side_effect=AssertionError(
                "Token or delivery reached after blocking"
            ),
        ):
            with self.assertRaises(HTTPException) as blocked:
                self.request_reset(
                    "patient@example.com",
                )

        self.assertEqual(
            blocked.exception.status_code,
            429,
        )
        self.assertEqual(
            blocked.exception.detail,
            "Too many password reset requests",
        )
        self.assertEqual(
            blocked.exception.headers["Retry-After"],
            "60",
        )


class PasswordResetPolicySettingsTests(unittest.TestCase):
    def test_safe_defaults(self):
        settings = (
            AuthenticationRateLimitSettings.from_env({})
        )

        self.assertEqual(
            settings.password_reset_cooldown_seconds,
            60,
        )
        self.assertEqual(
            settings.password_reset_identity_daily_limit,
            5,
        )
        self.assertEqual(
            settings.password_reset_network_daily_limit,
            50,
        )
        self.assertEqual(
            settings.password_reset_daily_window_seconds,
            86400,
        )

    def test_every_reset_policy_value_is_configurable(self):
        settings = AuthenticationRateLimitSettings.from_env({
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "COOLDOWN_SECONDS": "91",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "IDENTITY_DAILY_LIMIT": "7",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "NETWORK_DAILY_LIMIT": "71",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "DAILY_WINDOW_SECONDS": "43210",
        })

        self.assertEqual(
            settings.password_reset_cooldown_seconds,
            91,
        )
        self.assertEqual(
            settings.password_reset_identity_daily_limit,
            7,
        )
        self.assertEqual(
            settings.password_reset_network_daily_limit,
            71,
        )
        self.assertEqual(
            settings.password_reset_daily_window_seconds,
            43210,
        )

    def test_invalid_reset_policy_values_are_rejected(self):
        variables = (
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "COOLDOWN_SECONDS",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "IDENTITY_DAILY_LIMIT",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "NETWORK_DAILY_LIMIT",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "DAILY_WINDOW_SECONDS",
        )

        for variable in variables:
            for value in ("0", "-1", "not-a-number"):
                with self.subTest(
                    variable=variable,
                    value=value,
                ):
                    with self.assertRaises(Exception):
                        AuthenticationRateLimitSettings.from_env({
                            variable: value,
                        })


if __name__ == "__main__":
    unittest.main()
