import unittest
from unittest.mock import AsyncMock

from gateway.interpreter_router import (
    InterpreterWebSocketEndpoint,
)
from gateway.webrtc_signaling import (
    SignalingWebSocketEndpoint,
)
from gateway.websocket_session_registry import (
    AuthenticatedWebSocketSession,
)


class SessionAuthenticator:
    uses_websocket_ticket_bindings = True

    def __init__(self):
        self.session = AuthenticatedWebSocketSession(
            identity="patient@example.com",
            user_id=17,
            auth_version=4,
        )

    async def authenticate_session(self, ticket, **bindings):
        return self.session


class AllowAuthorizer:
    async def authorize(self, **kwargs):
        return True


class RecordingRegistry:
    def __init__(self, *, registered=True):
        self.registered = registered
        self.calls = []

    async def register(self, session, websocket):
        self.calls.append(("register", session, websocket))
        if not self.registered:
            await websocket.close(code=1008)
        return self.registered

    async def unregister(self, session, websocket):
        self.calls.append(("unregister", session, websocket))
        return True


class ActiveWebSocketRouteTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_signaling_registers_and_always_unregisters(self):
        websocket = AsyncMock()
        protocol = AsyncMock()
        registry = RecordingRegistry()
        authenticator = SessionAuthenticator()

        endpoint = SignalingWebSocketEndpoint(
            protocol=protocol,
            authenticator=authenticator,
            authorizer=AllowAuthorizer(),
            session_registry=registry,
        )

        await endpoint.handle(
            websocket=websocket,
            room_id="consultation-1",
            token="one-time-ticket",
        )

        protocol.serve.assert_awaited_once()
        self.assertEqual(
            [call[0] for call in registry.calls],
            ["register", "unregister"],
        )
        self.assertIs(
            registry.calls[0][1],
            authenticator.session,
        )

    async def test_interpreter_registers_and_always_unregisters(self):
        websocket = AsyncMock()
        protocol = AsyncMock()
        registry = RecordingRegistry()
        authenticator = SessionAuthenticator()

        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=authenticator,
            authorizer=AllowAuthorizer(),
            vocabulary_resolver=None,
            session_registry=registry,
        )

        await endpoint.handle(
            websocket=websocket,
            token="one-time-ticket",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        protocol.serve.assert_awaited_once()
        self.assertEqual(
            [call[0] for call in registry.calls],
            ["register", "unregister"],
        )

    async def test_stale_registration_never_reaches_protocol(self):
        for endpoint_type in ("signaling", "interpreter"):
            with self.subTest(endpoint=endpoint_type):
                websocket = AsyncMock()
                protocol = AsyncMock()
                registry = RecordingRegistry(
                    registered=False,
                )
                authenticator = SessionAuthenticator()

                if endpoint_type == "signaling":
                    endpoint = SignalingWebSocketEndpoint(
                        protocol=protocol,
                        authenticator=authenticator,
                        authorizer=AllowAuthorizer(),
                        session_registry=registry,
                    )
                    await endpoint.handle(
                        websocket=websocket,
                        room_id="consultation-1",
                        token="one-time-ticket",
                    )
                else:
                    endpoint = InterpreterWebSocketEndpoint(
                        protocol=protocol,
                        authenticator=authenticator,
                        authorizer=AllowAuthorizer(),
                        vocabulary_resolver=None,
                        session_registry=registry,
                    )
                    await endpoint.handle(
                        websocket=websocket,
                        token="one-time-ticket",
                        consultation_id="consultation-1",
                        role="patient",
                        language="ur",
                    )

                protocol.serve.assert_not_awaited()
                websocket.close.assert_awaited_once_with(
                    code=1008
                )
                self.assertEqual(
                    [call[0] for call in registry.calls],
                    ["register"],
                )


if __name__ == "__main__":
    unittest.main()
