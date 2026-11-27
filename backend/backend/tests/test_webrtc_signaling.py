from __future__ import annotations

import unittest

from gateway.interpreter_router import InterpreterAuthenticationError
from gateway.webrtc_signaling import (
    POLICY_VIOLATION,
    ConsultationAccessAuthorizer,
    SignalingWebSocketEndpoint,
    create_webrtc_signaling_router,
    router as production_router,
)


class FakeSocket:
    def __init__(self):
        self.accepted = False
        self.closed = []

    async def accept(self):
        self.accepted = True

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

    async def authorize(self, *, participant_id, room_id):
        self.calls.append((participant_id, room_id))
        return self.allowed


class FakeProtocol:
    def __init__(self):
        self.calls = []

    async def serve(self, **kwargs):
        self.calls.append(kwargs)


class SignalingSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def test_access_service_failure_closes_safely_before_protocol(self):
        from unittest.mock import AsyncMock

        for stage in ("authentication", "authorization"):
            with self.subTest(stage=stage):
                socket = AsyncMock()
                protocol = AsyncMock()
                authenticator = AsyncMock()
                authenticator.authenticate.return_value = "doctor@example.com"
                authorizer = AsyncMock()
                authorizer.authorize.return_value = True
                error = RuntimeError("password=secret database failure")

                if stage == "authentication":
                    authenticator.authenticate.side_effect = error
                else:
                    authorizer.authorize.side_effect = error

                endpoint = SignalingWebSocketEndpoint(
                    protocol=protocol,
                    authenticator=authenticator,
                    authorizer=authorizer,
                )
                await endpoint.handle(
                    websocket=socket,
                    room_id="consultation-1",
                    token="valid-test-token",
                )

                protocol.serve.assert_not_awaited()
                socket.accept.assert_not_awaited()
                socket.send_json.assert_not_awaited()
                socket.send_text.assert_not_awaited()
                socket.close.assert_awaited_once_with(code=1011)
                if stage == "authentication":
                    authorizer.authorize.assert_not_awaited()

    async def test_terminate_signaling_room_closes_peers_and_clears_state(self):
        from unittest.mock import AsyncMock, patch
        from collections import defaultdict, deque
        from gateway import webrtc_signaling as signaling

        patient = AsyncMock()
        doctor = AsyncMock()
        other = AsyncMock()
        room_id = "consultation-terminate"
        other_id = "consultation-other"

        isolated = {
            "rooms": defaultdict(set, {
                room_id: {patient, doctor},
                other_id: {other},
            }),
            "last_offer": {room_id: "old-offer", other_id: "other-offer"},
            "pending_ice": defaultdict(
                lambda: deque(maxlen=300),
                {room_id: deque(["old-ice"]), other_id: deque(["other-ice"])},
            ),
            "room_activity": {room_id: 1, other_id: 2},
            "peer_meta": {
                patient: {"room": room_id},
                doctor: {"room": room_id},
                other: {"room": other_id},
            },
        }
        with patch.multiple(signaling, **isolated):
            await signaling.terminate_signaling_room(room_id)

            patient.close.assert_awaited_once_with(code=1008)
            doctor.close.assert_awaited_once_with(code=1008)
            other.close.assert_not_awaited()

            for name in ("rooms", "last_offer", "pending_ice", "room_activity"):
                self.assertNotIn(room_id, isolated[name])
                self.assertIn(other_id, isolated[name])
            self.assertNotIn(patient, isolated["peer_meta"])
            self.assertNotIn(doctor, isolated["peer_meta"])
            self.assertEqual(isolated["peer_meta"][other], {"room": other_id})
            self.assertEqual(isolated["rooms"][other_id], {other})
            self.assertEqual(isolated["last_offer"][other_id], "other-offer")
            self.assertEqual(list(isolated["pending_ice"][other_id]), ["other-ice"])

            await signaling.terminate_signaling_room(room_id)
            patient.close.assert_awaited_once()
            doctor.close.assert_awaited_once()

    async def test_terminated_socket_cannot_recreate_signaling_state(self):
        import asyncio
        from collections import defaultdict, deque
        from unittest.mock import AsyncMock, patch
        from fastapi import WebSocketDisconnect
        from gateway import webrtc_signaling as signaling

        room_id = "consultation-late-message"
        socket = AsyncMock()
        receiving = asyncio.Event()
        release_message = asyncio.Event()
        recreated = []
        reads = 0

        async def receive_text():
            nonlocal reads
            reads += 1
            if reads == 1:
                receiving.set()
                await release_message.wait()
                return '{"type":"offer","sdp":"stale-offer"}'
            if room_id in signaling.last_offer:
                recreated.append(signaling.last_offer[room_id])
            raise WebSocketDisconnect(code=1000)

        socket.receive_text.side_effect = receive_text
        isolated = {
            "rooms": defaultdict(set),
            "last_offer": {},
            "pending_ice": defaultdict(lambda: deque(maxlen=300)),
            "room_activity": {},
            "peer_meta": {},
        }
        with patch.multiple(signaling, **isolated):
            task = asyncio.create_task(signaling._serve_signal_ws(
                websocket=socket,
                room_id=room_id,
                authenticated_participant_id="patient@example.com",
            ))
            try:
                await asyncio.wait_for(receiving.wait(), timeout=2)
                await signaling.terminate_signaling_room(room_id)
                release_message.set()
                await asyncio.wait_for(task, timeout=2)

                self.assertEqual(
                    recreated, [],
                    "Terminated socket recreated a cached SDP offer",
                )
                for name in (
                    "rooms", "last_offer", "pending_ice", "room_activity"
                ):
                    self.assertNotIn(room_id, isolated[name])
                self.assertNotIn(socket, isolated["peer_meta"])
            finally:
                release_message.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_pending_accept_cannot_join_terminated_signaling_room(self):
        import asyncio
        from collections import defaultdict, deque
        from unittest.mock import AsyncMock, patch
        from fastapi import WebSocketDisconnect
        from gateway import webrtc_signaling as signaling

        room_id = "consultation-pending-accept"
        accepting = asyncio.Event()
        release_accept = asyncio.Event()
        joined_after_termination = []
        socket = AsyncMock()

        async def delayed_accept():
            accepting.set()
            await release_accept.wait()

        async def receive_text():
            if socket in signaling.rooms.get(room_id, ()):
                joined_after_termination.append(True)
            raise WebSocketDisconnect(code=1000)

        socket.accept.side_effect = delayed_accept
        socket.receive_text.side_effect = receive_text
        isolated = {
            "rooms": defaultdict(set),
            "last_offer": {},
            "pending_ice": defaultdict(lambda: deque(maxlen=300)),
            "room_activity": {},
            "peer_meta": {},
        }

        with patch.multiple(signaling, **isolated):
            task = asyncio.create_task(signaling._serve_signal_ws(
                websocket=socket,
                room_id=room_id,
                authenticated_participant_id="patient@example.com",
            ))
            try:
                await asyncio.wait_for(accepting.wait(), timeout=2)
                await signaling.terminate_signaling_room(room_id)
                release_accept.set()
                await asyncio.wait_for(task, timeout=2)

                self.assertEqual(
                    joined_after_termination, [],
                    "Pending socket joined after consultation termination",
                )
                socket.receive_text.assert_not_awaited()
                socket.close.assert_awaited_once_with(code=1008)
                self.assertNotIn(room_id, signaling.rooms)
                self.assertNotIn(socket, signaling.peer_meta)
            finally:
                release_accept.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_authorized_participant_reaches_signaling_protocol(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        authenticator = FakeAuthenticator(
            identity="doctor@example.com"
        )
        authorizer = FakeAuthorizer(allowed=True)

        endpoint = SignalingWebSocketEndpoint(
            protocol=protocol,
            authenticator=authenticator,
            authorizer=authorizer,
        )

        await endpoint.handle(
            websocket=socket,
            room_id="consultation-1",
            token="valid-token",
        )

        self.assertEqual(authenticator.tokens, ["valid-token"])
        self.assertEqual(
            authorizer.calls,
            [("doctor@example.com", "consultation-1")],
        )
        self.assertEqual(len(protocol.calls), 1)
        self.assertEqual(
            protocol.calls[0]["authenticated_participant_id"],
            "doctor@example.com",
        )
        self.assertEqual(
            protocol.calls[0]["room_id"],
            "consultation-1",
        )
        self.assertIs(
            protocol.calls[0]["websocket"],
            socket,
        )
        self.assertEqual(socket.closed, [])


    async def test_unauthorized_participant_is_rejected_before_protocol(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        authenticator = FakeAuthenticator(
            identity="intruder@example.com"
        )
        authorizer = FakeAuthorizer(allowed=False)

        endpoint = SignalingWebSocketEndpoint(
            protocol=protocol,
            authenticator=authenticator,
            authorizer=authorizer,
        )

        await endpoint.handle(
            websocket=socket,
            room_id="consultation-1",
            token="valid-token",
        )

        self.assertFalse(socket.accepted)
        self.assertEqual(socket.closed, [POLICY_VIOLATION])
        self.assertEqual(protocol.calls, [])
        self.assertEqual(
            authorizer.calls,
            [("intruder@example.com", "consultation-1")],
        )


    async def test_invalid_token_is_rejected_before_socket_accept(self):
        socket = FakeSocket()
        protocol = FakeProtocol()
        authorizer = FakeAuthorizer()

        endpoint = SignalingWebSocketEndpoint(
            protocol=protocol,
            authenticator=FakeAuthenticator(
                error=InterpreterAuthenticationError("invalid")
            ),
            authorizer=authorizer,
        )

        await endpoint.handle(
            websocket=socket,
            room_id="consultation-1",
            token="bad-token",
        )

        self.assertFalse(socket.accepted)
        self.assertEqual(socket.closed, [POLICY_VIOLATION])
        self.assertEqual(protocol.calls, [])
        self.assertEqual(authorizer.calls, [])

class FakeMembership:
    def __init__(self, patient_email, doctor_email):
        self.patient_email = patient_email
        self.doctor_email = doctor_email


class FakeMembershipQuery:
    def __init__(self, membership):
        self.membership = membership

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self.membership


class FakeMembershipDatabase:
    def __init__(self, membership):
        self.membership = membership
        self.closed = False

    def query(self, model):
        return FakeMembershipQuery(self.membership)

    def close(self):
        self.closed = True


class ConsultationAccessAuthorizerTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_authenticated_non_participant_is_rejected(self):
        database = FakeMembershipDatabase(
            FakeMembership(
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )
        )
        authorizer = ConsultationAccessAuthorizer(
            session_factory=lambda: database,
        )

        allowed = await authorizer.authorize(
            participant_id="intruder@example.com",
            room_id="consultation-1",
        )

        self.assertFalse(allowed)
        self.assertTrue(database.closed)


class SignalingRouterTests(unittest.TestCase):
    def test_production_router_registers_secure_signal_path(self):
        paths = {route.path for route in production_router.routes}
        self.assertIn("/ws/signal/{room_id}", paths)

    def test_secure_router_registers_signal_path(self):
        router = create_webrtc_signaling_router(
            protocol=FakeProtocol(),
            authenticator=FakeAuthenticator(
                identity="doctor@example.com"
            ),
            authorizer=FakeAuthorizer(allowed=True),
        )

        paths = {route.path for route in router.routes}
        self.assertIn("/ws/signal/{room_id}", paths)



if __name__ == "__main__":
    unittest.main()


class StaleHandshakeTests(unittest.IsolatedAsyncioTestCase):
    """The room must not hand a finished handshake to the next joiner."""

    ROOM = "consultation-stale-handshake"

    def setUp(self):
        import asyncio
        from collections import defaultdict, deque
        from unittest.mock import patch
        from gateway import webrtc_signaling as signaling

        self.signaling = signaling
        self.tasks = []
        self.sockets = []
        isolated = {
            "rooms": defaultdict(set),
            "last_offer": {},
            "pending_ice": defaultdict(lambda: deque(maxlen=300)),
            "room_activity": {},
            "peer_meta": {},
            "terminated_rooms": set(),
        }
        patcher = patch.multiple(signaling, **isolated)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.asyncio = asyncio

    async def asyncTearDown(self):
        for socket in self.sockets:
            socket.inbox.put_nowait(None)
        await self.asyncio.gather(*self.tasks, return_exceptions=True)

    async def settle(self):
        for _ in range(30):
            await self.asyncio.sleep(0)

    async def join(self, identity):
        from fastapi import WebSocketDisconnect

        asyncio = self.asyncio

        class ScriptedSocket:
            def __init__(self):
                self.sent = []
                self.inbox = asyncio.Queue()

            async def accept(self):
                pass

            async def send_text(self, text):
                self.sent.append(text)

            async def receive_text(self):
                item = await self.inbox.get()
                if item is None:
                    raise WebSocketDisconnect(code=1000)
                return item

            async def close(self, code=1000):
                pass

        socket = ScriptedSocket()
        self.sockets.append(socket)
        self.tasks.append(asyncio.create_task(
            self.signaling._serve_signal_ws(
                websocket=socket,
                room_id=self.ROOM,
                authenticated_participant_id=identity,
            )
        ))
        await self.settle()
        return socket

    async def test_late_joiner_still_receives_a_pending_offer(self):
        patient = await self.join("patient@example.com")
        patient.inbox.put_nowait('{"type":"offer","sdp":"live-offer"}')
        await self.settle()

        doctor = await self.join("doctor@example.com")

        self.assertEqual(doctor.sent, ['{"type":"offer","sdp":"live-offer"}'])

    async def test_answered_offer_is_not_replayed_to_a_later_joiner(self):
        patient = await self.join("patient@example.com")
        doctor = await self.join("doctor@example.com")
        patient.inbox.put_nowait('{"type":"offer","sdp":"offer"}')
        await self.settle()
        doctor.inbox.put_nowait('{"type":"answer","sdp":"answer"}')
        await self.settle()

        self.assertNotIn(self.ROOM, self.signaling.last_offer)

        rejoined = await self.join("doctor@example.com")

        self.assertEqual(rejoined.sent, [])

    async def test_hangup_discards_an_unanswered_offer(self):
        patient = await self.join("patient@example.com")
        patient.inbox.put_nowait('{"type":"offer","sdp":"offer"}')
        await self.settle()
        patient.inbox.put_nowait('{"type":"call.hangup","from":"patient"}')
        await self.settle()

        late = await self.join("doctor@example.com")

        self.assertEqual(late.sent, [])

    async def test_decline_discards_an_unanswered_offer(self):
        patient = await self.join("patient@example.com")
        doctor = await self.join("doctor@example.com")
        patient.inbox.put_nowait('{"type":"offer","sdp":"offer"}')
        await self.settle()
        doctor.inbox.put_nowait('{"type":"call.decline","from":"doctor"}')
        await self.settle()

        self.assertNotIn(self.ROOM, self.signaling.last_offer)

    async def test_ice_queued_for_an_old_offer_is_dropped_by_a_new_one(self):
        patient = await self.join("patient@example.com")
        patient.inbox.put_nowait('{"type":"ice","candidate":"old"}')
        await self.settle()
        patient.inbox.put_nowait('{"type":"offer","sdp":"new-offer"}')
        patient.inbox.put_nowait('{"type":"ice","candidate":"new"}')
        await self.settle()

        doctor = await self.join("doctor@example.com")

        self.assertEqual(doctor.sent, [
            '{"type":"offer","sdp":"new-offer"}',
            '{"type":"ice","candidate":"new"}',
        ])

    async def test_messages_still_reach_the_other_participant(self):
        patient = await self.join("patient@example.com")
        doctor = await self.join("doctor@example.com")
        patient.inbox.put_nowait('{"type":"call.invite","from":"patient"}')
        await self.settle()
        doctor.inbox.put_nowait('{"type":"call.accept","from":"doctor"}')
        patient.inbox.put_nowait('{"type":"offer","sdp":"offer"}')
        await self.settle()
        doctor.inbox.put_nowait('{"type":"answer","sdp":"answer"}')
        await self.settle()

        self.assertEqual(doctor.sent, [
            '{"type":"call.invite","from":"patient"}',
            '{"type":"offer","sdp":"offer"}',
        ])
        self.assertEqual(patient.sent, [
            '{"type":"call.accept","from":"doctor"}',
            '{"type":"answer","sdp":"answer"}',
        ])
