from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from gateway.email_verification import (
    VerificationTokenExpired,
    VerificationTokenInvalid,
)
from gateway.password_reset import (
    PasswordResetResult,
    PasswordResetTokenExpired,
    PasswordResetTokenInvalid,
)
from gateway.rate_limit import RateLimitDecision
from gateway.websocket_ticket import (
    WebSocketTicketUnavailable,
)


class RecordingAudit:
    def __init__(self):
        self.entries = []

    def record(self, **entry):
        self.entries.append(entry)
        return True


class AllowingLimiter:
    def check(self, *, action, rules):
        return RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )


class FakeVerificationService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def verify(self, token, *, password_hash_factory):
        if self.error is not None:
            raise self.error

        password_hash_factory()
        return self.result


class FakeResetService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def reset_password_with_session(
        self,
        token,
        *,
        password_hash_factory,
    ):
        if self.error is not None:
            raise self.error

        password_hash_factory()
        return self.result


class AccountRecoverySecurityAuditTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        from gateway import main

        self.main = main
        self.audit = RecordingAudit()
        self.request = SimpleNamespace(
            client=SimpleNamespace(
                host="198.51.100.88",
            ),
            headers={},
        )

        self.patches = [
            patch.object(
                main,
                "security_audit_log",
                self.audit,
            ),
            patch.object(
                main,
                "auth_rate_limiter",
                AllowingLimiter(),
            ),
            patch.object(
                main,
                "hash_password",
                lambda password: "replacement-hash",
            ),
        ]

        for active_patch in self.patches:
            active_patch.start()

    def tearDown(self):
        for active_patch in reversed(self.patches):
            active_patch.stop()

    def test_verification_success_records_identity_not_token(self):
        service = FakeVerificationService(
            result="patient@example.com",
        )

        with patch.object(
            self.main,
            "email_verification_service",
            service,
        ):
            result = self.main.confirm_email_verification(
                self.main.EmailVerificationConfirmSchema(
                    token="private-verification-token",
                    new_password=(
                        "Replacement secure passphrase 123"
                    ),
                )
            )

        self.assertEqual(
            result["email"],
            "patient@example.com",
        )
        self.assertEqual(
            self.audit.entries[0]["reason_code"],
            "ownership_verified",
        )
        self.assertNotIn(
            "private-verification-token",
            str(self.audit.entries),
        )

    def test_invalid_and_expired_verification_are_bounded(self):
        for error, reason in (
            (
                VerificationTokenInvalid("private detail"),
                "token_invalid",
            ),
            (
                VerificationTokenExpired("private detail"),
                "token_expired",
            ),
        ):
            self.audit.entries.clear()

            with self.subTest(reason=reason), patch.object(
                self.main,
                "email_verification_service",
                FakeVerificationService(error=error),
            ):
                with self.assertRaises(HTTPException):
                    self.main.confirm_email_verification(
                        self.main.EmailVerificationConfirmSchema(
                            token="private-verification-token",
                            new_password=(
                                "Replacement secure "
                                "passphrase 123"
                            ),
                        )
                    )

            self.assertEqual(
                self.audit.entries[0]["reason_code"],
                reason,
            )
            self.assertIsNone(
                self.audit.entries[0]["actor_identity"],
            )

    def test_reset_request_remains_neutral_in_audit(self):
        settings = SimpleNamespace(enabled=True)

        with patch.object(
            self.main,
            "PASSWORD_RESET_SETTINGS",
            settings,
        ), patch.object(
            self.main,
            "_send_password_reset",
            side_effect=PasswordResetTokenInvalid(
                "unknown account"
            ),
        ):
            result = self.main.request_password_reset(
                self.main.PasswordResetRequestSchema(
                    email="missing@example.com",
                ),
                request=self.request,
            )

        self.assertEqual(
            result["message"],
            self.main.PASSWORD_RESET_NEUTRAL_MESSAGE,
        )
        self.assertEqual(
            self.audit.entries,
            [
                {
                    "action": "password_reset.request",
                    "outcome": "success",
                    "actor_identity": "missing@example.com",
                    "resource_type": "account",
                    "resource_identity": None,
                    "reason_code": "request_accepted",
                    "network_identity": "198.51.100.88",
                }
            ],
        )

    async def test_reset_success_records_no_token_or_password(self):
        result = PasswordResetResult(
            identity="patient@example.com",
            user_id=7,
            auth_version=2,
        )
        registry = AsyncMock()
        notification = MagicMock()

        with patch.object(
            self.main,
            "password_reset_service",
            FakeResetService(result=result),
        ), patch.object(
            self.main,
            "active_websocket_sessions",
            registry,
        ), patch.object(
            self.main,
            "password_changed_notification_sender",
            notification,
        ):
            response = await self.main.confirm_password_reset(
                self.main.PasswordResetConfirmSchema(
                    token="private-reset-token",
                    new_password=(
                        "Replacement secure passphrase 123"
                    ),
                )
            )

        self.assertEqual(
            response["email"],
            "patient@example.com",
        )
        self.assertEqual(
            self.audit.entries[0]["reason_code"],
            "credentials_replaced",
        )

        serialized = str(self.audit.entries).lower()
        self.assertNotIn("private-reset-token", serialized)
        self.assertNotIn(
            "replacement secure passphrase",
            serialized,
        )

    async def test_invalid_and_expired_reset_are_bounded(self):
        for error, reason in (
            (
                PasswordResetTokenInvalid("private detail"),
                "token_invalid",
            ),
            (
                PasswordResetTokenExpired("private detail"),
                "token_expired",
            ),
        ):
            self.audit.entries.clear()

            with self.subTest(reason=reason), patch.object(
                self.main,
                "password_reset_service",
                FakeResetService(error=error),
            ):
                with self.assertRaises(HTTPException):
                    await self.main.confirm_password_reset(
                        self.main.PasswordResetConfirmSchema(
                            token="private-reset-token",
                            new_password=(
                                "Replacement secure "
                                "passphrase 123"
                            ),
                        )
                    )

            self.assertEqual(
                self.audit.entries[0]["reason_code"],
                reason,
            )
            self.assertIsNone(
                self.audit.entries[0]["actor_identity"],
            )

    async def test_ticket_success_records_bound_resource(self):
        authorizer = AsyncMock()
        authorizer.authorize.return_value = True
        service = MagicMock()
        service.issue.return_value = "one-time-ticket"

        current_user = SimpleNamespace(
            id=7,
            email="patient@example.com",
            auth_version=2,
        )

        with patch.object(
            self.main,
            "websocket_ticket_authorizer",
            authorizer,
        ), patch.object(
            self.main,
            "websocket_ticket_service",
            service,
        ):
            response = await self.main.issue_websocket_ticket(
                self.main.WebSocketTicketRequestSchema(
                    purpose="signaling",
                    consultation_id="consultation-private-1",
                ),
                current_user=current_user,
                request=self.request,
            )

        self.assertEqual(
            response["ticket"],
            "one-time-ticket",
        )
        self.assertEqual(
            self.audit.entries[0],
            {
                "action": "websocket_ticket.issue",
                "outcome": "success",
                "actor_identity": "patient@example.com",
                "resource_type": "consultation",
                "resource_identity": (
                    "consultation-private-1"
                ),
                "reason_code": "ticket_issued",
                "network_identity": None,
            },
        )

    async def test_ticket_denial_and_outage_are_bounded(self):
        current_user = SimpleNamespace(
            id=7,
            email="patient@example.com",
            auth_version=2,
        )
        request = self.main.WebSocketTicketRequestSchema(
            purpose="signaling",
            consultation_id="consultation-private-1",
        )

        authorizer = AsyncMock()
        authorizer.authorize.return_value = False

        with patch.object(
            self.main,
            "websocket_ticket_authorizer",
            authorizer,
        ):
            with self.assertRaises(HTTPException):
                await self.main.issue_websocket_ticket(
                    request,
                    current_user=current_user,
                    request=self.request,
                )

        self.assertEqual(
            self.audit.entries[-1]["reason_code"],
            "not_participant",
        )

        self.audit.entries.clear()
        authorizer.authorize.return_value = True
        service = MagicMock()
        service.issue.side_effect = (
            WebSocketTicketUnavailable(
                "redis password=private"
            )
        )

        with patch.object(
            self.main,
            "websocket_ticket_authorizer",
            authorizer,
        ), patch.object(
            self.main,
            "websocket_ticket_service",
            service,
        ):
            with self.assertRaises(HTTPException):
                await self.main.issue_websocket_ticket(
                    request,
                    current_user=current_user,
                    request=self.request,
                )

        self.assertEqual(
            self.audit.entries[-1]["reason_code"],
            "ticket_store_unavailable",
        )
        serialized = str(self.audit.entries).lower()
        self.assertNotIn(
            "redis password=private",
            serialized,
        )
        self.assertNotIn(
            "password=",
            serialized,
        )


if __name__ == "__main__":
    unittest.main()
