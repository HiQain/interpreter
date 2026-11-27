from types import SimpleNamespace
import inspect
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gateway.websocket_ticket import (
    WebSocketTicketUnavailable,
)


class RecordingTicketService:
    def __init__(self, *, error=None):
        self.error = error
        self.calls = []

    def issue(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return "one-time-private-ticket"


class RecordingAuthorizer:
    def __init__(self, *, allowed=True, error=None):
        self.allowed = allowed
        self.error = error
        self.calls = []

    async def authorize(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.allowed


class WebSocketTicketRouteTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        from gateway import main

        self.main = main
        self.user = SimpleNamespace(
            id=17,
            email="doctor@example.com",
            auth_version=4,
            email_verified=True,
        )
        self.service = RecordingTicketService()
        self.authorizer = RecordingAuthorizer()

        self.request = SimpleNamespace(
            client=SimpleNamespace(host="198.51.100.25")
        )

        self.patches = [
            patch.object(
                main,
                "_enforce_websocket_ticket_rate_limit",
            ),
            patch.object(
                main,
                "websocket_ticket_service",
                self.service,
            ),
            patch.object(
                main,
                "websocket_ticket_authorizer",
                self.authorizer,
            ),
            patch.object(
                main,
                "WEBSOCKET_TICKET_SETTINGS",
                SimpleNamespace(ttl_seconds=30),
            ),
        ]

        for active in self.patches:
            active.start()

    def tearDown(self):
        for active in reversed(self.patches):
            active.stop()

    async def test_signaling_ticket_is_bound_to_user_and_room(
        self,
    ):
        request = self.main.WebSocketTicketRequestSchema(
            purpose="signaling",
            consultation_id=" consultation-1 ",
        )

        result = await self.main.issue_websocket_ticket(
            request,
            current_user=self.user,
            request=self.request,
        )

        self.assertEqual(
            result,
            {
                "ticket": "one-time-private-ticket",
                "expires_in": 30,
            },
        )
        self.assertEqual(
            self.authorizer.calls,
            [{
                "participant_id": "doctor@example.com",
                "room_id": "consultation-1",
                "role": None,
            }],
        )
        self.assertEqual(
            self.service.calls,
            [{
                "user_id": 17,
                "auth_version": 4,
                "purpose": "signaling",
                "consultation_id": "consultation-1",
                "role": "",
                "language": "",
            }],
        )

    async def test_interpreter_ticket_enforces_role_and_language(
        self,
    ):
        request = self.main.WebSocketTicketRequestSchema(
            purpose="interpreter",
            consultation_id="consultation-2",
            role="doctor",
            language="EN",
        )

        await self.main.issue_websocket_ticket(
            request,
            current_user=self.user,
            request=self.request,
        )

        self.assertEqual(
            self.authorizer.calls[0]["role"],
            "doctor",
        )
        self.assertEqual(
            self.service.calls[0]["role"],
            "doctor",
        )
        self.assertEqual(
            self.service.calls[0]["language"],
            "en",
        )

    async def test_non_member_is_denied_before_ticket_issue(self):
        self.authorizer.allowed = False

        with self.assertRaises(HTTPException) as raised:
            await self.main.issue_websocket_ticket(
                self.main.WebSocketTicketRequestSchema(
                    purpose="signaling",
                    consultation_id="private-consultation",
                ),
                current_user=self.user,
                request=self.request,
            )

        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(self.service.calls, [])

    async def test_invalid_purpose_fields_are_rejected(self):
        invalid = (
            {
                "purpose": "signaling",
                "consultation_id": "consultation-1",
                "role": "doctor",
            },
            {
                "purpose": "interpreter",
                "consultation_id": "consultation-1",
                "role": "doctor",
            },
        )

        for payload in invalid:
            with self.subTest(payload=payload):
                with self.assertRaises(
                    HTTPException
                ) as raised:
                    await self.main.issue_websocket_ticket(
                        self.main.WebSocketTicketRequestSchema(
                            **payload
                        ),
                        current_user=self.user,
                request=self.request,
                    )

                self.assertEqual(
                    raised.exception.status_code,
                    400,
                )

        self.assertEqual(self.service.calls, [])

    async def test_redis_failure_is_sanitized(self):
        self.service.error = WebSocketTicketUnavailable(
            "internal redis password=private"
        )

        with self.assertRaises(HTTPException) as raised:
            await self.main.issue_websocket_ticket(
                self.main.WebSocketTicketRequestSchema(
                    purpose="signaling",
                    consultation_id="consultation-1",
                ),
                current_user=self.user,
                request=self.request,
            )

        self.assertEqual(raised.exception.status_code, 503)
        self.assertNotIn(
            "redis",
            str(raised.exception.detail).lower(),
        )
        self.assertNotIn(
            "password",
            str(raised.exception.detail).lower(),
        )

    async def test_authorization_failure_fails_closed(self):
        self.authorizer.error = RuntimeError(
            "database password=private"
        )

        with self.assertRaises(HTTPException) as raised:
            await self.main.issue_websocket_ticket(
                self.main.WebSocketTicketRequestSchema(
                    purpose="signaling",
                    consultation_id="consultation-1",
                ),
                current_user=self.user,
                request=self.request,
            )

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(self.service.calls, [])


    async def test_rate_limit_runs_before_authorization(self):
        request_data = self.main.WebSocketTicketRequestSchema(
            purpose="signaling",
            consultation_id="consultation-1",
        )

        await self.main.issue_websocket_ticket(
            request_data,
            request=self.request,
            current_user=self.user,
        )

        self.main._enforce_websocket_ticket_rate_limit.assert_called_once_with(
            account_identity="doctor@example.com",
            request=self.request,
        )

        self.assertEqual(len(self.authorizer.calls), 1)
        self.assertEqual(len(self.service.calls), 1)

    async def test_rate_limit_rejection_prevents_authorization_and_issue(self):
        request_data = self.main.WebSocketTicketRequestSchema(
            purpose="signaling",
            consultation_id="consultation-1",
        )

        self.main._enforce_websocket_ticket_rate_limit.side_effect = (
            HTTPException(
                status_code=429,
                detail="Too many ticket requests",
                headers={"Retry-After": "25"},
            )
        )

        with self.assertRaises(HTTPException) as caught:
            await self.main.issue_websocket_ticket(
                request_data,
                request=self.request,
                current_user=self.user,
            )

        self.assertEqual(caught.exception.status_code, 429)
        self.assertEqual(self.authorizer.calls, [])
        self.assertEqual(self.service.calls, [])



class WebSocketRouteQuerySecurityTests(unittest.TestCase):
    def test_websocket_routes_accept_ticket_not_jwt_query(self):
        from gateway.interpreter_router import (
            create_interpreter_router,
        )
        from gateway.webrtc_signaling import (
            create_webrtc_signaling_router,
        )

        application = SimpleNamespace(adapter=object())
        routers = (
            create_webrtc_signaling_router(),
            create_interpreter_router(
                application=application,
            ),
        )

        routes = [
            route
            for router in routers
            for route in router.routes
            if "websocket" in type(route).__name__.lower()
        ]

        self.assertEqual(len(routes), 2)

        for route in routes:
            parameters = inspect.signature(
                route.endpoint
            ).parameters

            self.assertIn("ticket", parameters)
            self.assertNotIn("token", parameters)


if __name__ == "__main__":
    unittest.main()
