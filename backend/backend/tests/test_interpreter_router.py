from __future__ import annotations

import unittest

from gateway.interpreter_router import (
    INTERNAL_ERROR,
    POLICY_VIOLATION,
    InterpreterAuthenticationError,
    InterpreterTokenAuthenticator,
    InterpreterWebSocketEndpoint,
    create_interpreter_router,
)


class FakeSocket:
    def __init__(self):
        self.messages = []
        self.closed = []

    async def send_json(self, message):
        self.messages.append(message)

    async def close(self, code=1000):
        self.closed.append(code)


class FakeAuthenticator:
    def __init__(self, identity=None, error=None):
        self.identity = identity
        self.error = error
        self.tokens = []

    async def authenticate(self, token):
        self.tokens.append(token)
        if self.error:
            raise self.error
        return self.identity


class FakeAuthorizer:
    def __init__(self, allowed=True):
        self.allowed = allowed
        self.calls = []

    async def authorize(self, *, participant_id, room_id, role):
        self.calls.append((participant_id, room_id, role))
        return self.allowed



class FakeVocabularyResolver:
    def __init__(self, vocabulary=(), error=None):
        self.vocabulary = vocabulary
        self.error = error
        self.calls = []

    async def resolve(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.vocabulary


class FakeProtocol:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    async def serve(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error


class FakeQuery:
    def __init__(self, user):
        self.user = user

    def filter(self, expression):
        return self

    def first(self):
        return self.user


class FakeDatabase:
    def __init__(self, user):
        self.user = user
        self.closed = False

    def query(self, model):
        return FakeQuery(self.user)

    def close(self):
        self.closed = True


class InterpreterRouterTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_authenticated_identity_reaches_protocol(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=FakeAuthenticator(
                identity="doctor@example.com"
            ),
        )

        await endpoint.handle(
            websocket=socket,
            token="valid",
            consultation_id="consultation-1",
            role="doctor",
            language="en",
        )

        self.assertEqual(len(protocol.calls), 1)
        self.assertEqual(
            protocol.calls[0][
                "authenticated_participant_id"
            ],
            "doctor@example.com",
        )
        self.assertEqual(socket.closed, [])

    async def test_valid_user_cannot_join_unassigned_consultation(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        authorizer = FakeAuthorizer(allowed=False)

        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=FakeAuthenticator(
                identity="intruder@example.com"
            ),
            authorizer=authorizer,
        )

        await endpoint.handle(
            websocket=socket,
            token="valid",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(
            authorizer.calls,
            [("intruder@example.com", "consultation-1", "patient")],
        )
        self.assertEqual(protocol.calls, [])
        self.assertEqual(
            socket.closed,
            [POLICY_VIOLATION],
        )


    async def test_authorized_join_receives_server_vocabulary(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        resolver = FakeVocabularyResolver(
            vocabulary=("شعیب احمد", "بلڈ پریشر"),
        )
        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=FakeAuthenticator(
                identity="patient@example.com"
            ),
            authorizer=FakeAuthorizer(allowed=True),
            vocabulary_resolver=resolver,
        )

        await endpoint.handle(
            websocket=socket,
            token="valid",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(
            resolver.calls,
            [{
                "participant_id": "patient@example.com",
                "consultation_id": "consultation-1",
                "role": "patient",
                "language": "ur",
            }],
        )
        self.assertEqual(
            protocol.calls[0]["trusted_asr_vocabulary"],
            ("شعیب احمد", "بلڈ پریشر"),
        )

    async def test_resolver_failure_uses_no_client_trust(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        resolver = FakeVocabularyResolver(
            error=RuntimeError("database unavailable"),
        )
        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=FakeAuthenticator(
                identity="patient@example.com"
            ),
            authorizer=FakeAuthorizer(allowed=True),
            vocabulary_resolver=resolver,
        )

        await endpoint.handle(
            websocket=socket,
            token="valid",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(
            protocol.calls[0]["trusted_asr_vocabulary"],
            (),
        )
        self.assertEqual(socket.closed, [])

    async def test_invalid_token_closes_with_policy_code(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=FakeAuthenticator(
                error=InterpreterAuthenticationError(
                    "invalid"
                )
            ),
        )

        await endpoint.handle(
            websocket=socket,
            token="bad",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(protocol.calls, [])
        self.assertEqual(
            socket.closed,
            [POLICY_VIOLATION],
        )

    async def test_protocol_violation_returns_safe_error(self):
        socket = FakeSocket()
        endpoint = InterpreterWebSocketEndpoint(
            protocol=FakeProtocol(
                error=ValueError("invalid role")
            ),
            authenticator=FakeAuthenticator(
                identity="patient@example.com"
            ),
        )

        await endpoint.handle(
            websocket=socket,
            token="valid",
            consultation_id="consultation-1",
            role="admin",
            language="ur",
        )

        self.assertEqual(
            socket.messages[0]["type"],
            "interpreter.error",
        )
        self.assertEqual(
            socket.closed,
            [POLICY_VIOLATION],
        )

    async def test_internal_failure_hides_sensitive_detail(self):
        socket = FakeSocket()
        endpoint = InterpreterWebSocketEndpoint(
            protocol=FakeProtocol(
                error=RuntimeError(
                    "password=secret database failure"
                )
            ),
            authenticator=FakeAuthenticator(
                identity="doctor@example.com"
            ),
        )

        await endpoint.handle(
            websocket=socket,
            token="valid",
            consultation_id="consultation-1",
            role="doctor",
            language="en",
        )

        self.assertEqual(
            socket.closed,
            [INTERNAL_ERROR],
        )
        self.assertEqual(
            socket.messages[0]["detail"],
            "Interpreter service unavailable",
        )
        self.assertNotIn(
            "secret",
            str(socket.messages),
        )

    def test_token_authenticator_rejects_empty_token(self):
        authenticator = InterpreterTokenAuthenticator(
            session_factory=lambda: None,
        )

        with self.assertRaises(
            InterpreterAuthenticationError
        ):
            authenticator._authenticate_sync(" ")

    async def test_router_wires_consultation_authorizer(self):
        socket = FakeSocket()
        authorizer = FakeAuthorizer(allowed=False)

        application = type(
            "Application",
            (),
            {"adapter": object()},
        )()

        router = create_interpreter_router(
            application=application,
            authenticator=FakeAuthenticator(
                identity="intruder@example.com"
            ),
            authorizer=authorizer,
        )

        route = next(
            route
            for route in router.routes
            if route.path == "/ws/interpreter/v2"
        )

        await route.endpoint(
            websocket=socket,
            ticket="valid-ticket",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(
            authorizer.calls,
            [("intruder@example.com", "consultation-1", "patient")],
        )
        self.assertEqual(
            socket.closed,
            [POLICY_VIOLATION],
        )


    async def test_default_router_rejects_unassigned_consultation(self):
        from unittest.mock import AsyncMock, patch
        from gateway.webrtc_signaling import ConsultationAccessAuthorizer

        socket = FakeSocket()
        application = type(
            "Application", (), {"adapter": object()}
        )()
        authorize = AsyncMock(return_value=False)
        serve = AsyncMock()

        with patch.object(
            ConsultationAccessAuthorizer, "authorize", authorize
        ), patch(
            "gateway.interpreter_router.InterpreterWebSocketProtocol.serve",
            serve,
        ):
            router = create_interpreter_router(
                application=application,
                authenticator=FakeAuthenticator(
                    identity="intruder@example.com"
                ),
            )
            route = next(
                route for route in router.routes
                if route.path == "/ws/interpreter/v2"
            )
            await route.endpoint(
                websocket=socket,
                ticket="valid-ticket",
                consultation_id="consultation-1",
                role="patient",
                language="ur",
            )

        authorize.assert_awaited_once_with(
            participant_id="intruder@example.com",
            room_id="consultation-1",
            role="patient",
        )
        serve.assert_not_awaited()
        self.assertEqual(socket.closed, [POLICY_VIOLATION])
        self.assertEqual(socket.messages, [])

    async def test_default_router_allows_authorized_participant(self):
        from unittest.mock import AsyncMock, patch
        from gateway.consultation_access import ConsultationAccessAuthorizer

        socket = FakeSocket()
        application = type(
            "Application", (), {"adapter": object()}
        )()
        authorize = AsyncMock(return_value=True)
        serve = AsyncMock()

        with patch.object(
            ConsultationAccessAuthorizer, "authorize", authorize
        ), patch(
            "gateway.interpreter_router.InterpreterWebSocketProtocol.serve",
            serve,
        ):
            router = create_interpreter_router(
                application=application,
                authenticator=FakeAuthenticator(
                    identity="doctor@example.com"
                ),
            )
            route = next(
                route for route in router.routes
                if route.path == "/ws/interpreter/v2"
            )
            await route.endpoint(
                websocket=socket,
                ticket="valid-ticket",
                consultation_id="consultation-1",
                role="doctor",
                language="en",
            )

        authorize.assert_awaited_once_with(
            participant_id="doctor@example.com",
            room_id="consultation-1",
            role="doctor",
        )
        serve.assert_awaited_once_with(
            websocket=socket,
            authenticated_participant_id="doctor@example.com",
            consultation_id="consultation-1",
            role="doctor",
            language="en",
            trusted_asr_vocabulary=(),
        )
        self.assertEqual(socket.closed, [])
        self.assertEqual(socket.messages, [])

    async def test_access_service_failure_closes_safely_before_protocol(self):
        from unittest.mock import AsyncMock

        for failing_stage in ("authentication", "authorization"):
            with self.subTest(stage=failing_stage):
                socket = AsyncMock()
                protocol = AsyncMock()
                authenticator = AsyncMock()
                authenticator.authenticate.return_value = "doctor@example.com"
                authorizer = AsyncMock()
                authorizer.authorize.return_value = True
                error = RuntimeError("password=secret database failure")

                if failing_stage == "authentication":
                    authenticator.authenticate.side_effect = error
                else:
                    authorizer.authorize.side_effect = error

                endpoint = InterpreterWebSocketEndpoint(
                    protocol=protocol,
                    authenticator=authenticator,
                    authorizer=authorizer,
                )
                await endpoint.handle(
                    websocket=socket,
                    token="valid-test-token",
                    consultation_id="consultation-1",
                    role="doctor",
                    language="en",
                )

                protocol.serve.assert_not_awaited()
                socket.accept.assert_not_awaited()
                socket.send_json.assert_not_awaited()
                socket.close.assert_awaited_once_with(code=INTERNAL_ERROR)
                if failing_stage == "authentication":
                    authorizer.authorize.assert_not_awaited()

    def test_router_registers_v2_websocket_path(self):
        application = type(
            "Application",
            (),
            {"adapter": object()},
        )()

        router = create_interpreter_router(
            application=application,
            authenticator=FakeAuthenticator(
                identity="user@example.com"
            ),
        )

        paths = {
            route.path
            for route in router.routes
        }
        self.assertIn(
            "/ws/interpreter/v2",
            paths,
        )


if __name__ == "__main__":
    unittest.main()
