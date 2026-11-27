from collections import defaultdict, deque
import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import time

from .audit import AUDIT_LOG, AuditAction, AuditOutcome
from .consultation_access import ConsultationAccessAuthorizer
from .interpreter_router import (
    InterpreterAuthenticationError,
)
from .models import ConsultationAccess
from .websocket_ticket import (
    WebSocketTicketInvalid,
    WebSocketTicketUnavailable,
)
from .websocket_ticket_runtime import (
    websocket_ticket_authenticator,
)
from .websocket_session_registry import (
    active_websocket_sessions,
)

router = APIRouter()

POLICY_VIOLATION = 1008
INTERNAL_ERROR = 1011


class SignalingWebSocketEndpoint:
    def __init__(
        self,
        *,
        protocol,
        authenticator,
        authorizer,
        audit=AUDIT_LOG,
        session_registry=active_websocket_sessions,
    ):
        self.protocol = protocol
        self.authenticator = authenticator
        self.authorizer = authorizer
        self.audit = audit
        self.session_registry = session_registry

    async def handle(self, *, websocket, room_id: str, token: str):
        try:
            session = None
            if getattr(
                self.authenticator,
                "uses_websocket_ticket_bindings",
                False,
            ):
                if callable(
                    getattr(
                        type(self.authenticator),
                        "authenticate_session",
                        None,
                    )
                ):
                    session = (
                        await self.authenticator.authenticate_session(
                            token,
                            purpose="signaling",
                            consultation_id=room_id,
                        )
                    )
                    participant_id = session.identity
                else:
                    participant_id = (
                        await self.authenticator.authenticate(
                            token,
                            purpose="signaling",
                            consultation_id=room_id,
                        )
                    )
            else:
                # Dependency-injected legacy test doubles remain usable;
                # the production router always uses the binding-aware
                # one-time ticket authenticator.
                participant_id = (
                    await self.authenticator.authenticate(token)
                )
        except (
            InterpreterAuthenticationError,
            WebSocketTicketInvalid,
        ):
            self._audit(
                AuditOutcome.DENIED,
                room_id,
                None,
                "authentication rejected",
            )
            await self._safe_close(websocket, POLICY_VIOLATION)
            return
        except WebSocketTicketUnavailable:
            self._audit(
                AuditOutcome.ERROR,
                room_id,
                None,
                "ticket service unavailable",
            )
            await self._safe_close(websocket, INTERNAL_ERROR)
            return
        except Exception:
            self._audit(
                AuditOutcome.ERROR,
                room_id,
                None,
                "authentication failed",
            )
            await self._safe_close(websocket, INTERNAL_ERROR)
            return

        try:
            allowed = await self.authorizer.authorize(
                participant_id=participant_id,
                room_id=room_id,
            )
        except Exception:
            self._audit(
                AuditOutcome.ERROR,
                room_id,
                participant_id,
                "authorization check failed",
            )
            await self._safe_close(websocket, INTERNAL_ERROR)
            return
        if not allowed:
            self._audit(
                AuditOutcome.DENIED,
                room_id,
                participant_id,
                "not assigned to this consultation",
            )
            await self._safe_close(websocket, POLICY_VIOLATION)
            return

        if session is not None:
            registered = await self.session_registry.register(
                session,
                websocket,
            )
            if not registered:
                return

        self._audit(AuditOutcome.ALLOWED, room_id, participant_id)

        try:
            await self.protocol.serve(
                websocket=websocket,
                room_id=room_id,
                authenticated_participant_id=participant_id,
            )
        finally:
            if session is not None:
                await self.session_registry.unregister(
                    session,
                    websocket,
                )

    def _audit(
        self,
        outcome,
        room_id: str,
        participant_id: str | None,
        reason: str = "",
    ) -> None:
        self.audit.record(
            action=AuditAction.SIGNALING_JOIN,
            outcome=outcome,
            consultation_id=room_id,
            participant_id=participant_id,
            reason=reason,
        )

    @staticmethod
    async def _safe_close(websocket, code: int):
        try:
            await websocket.close(code=code)
        except Exception:
            pass

# =========================================================
# ROOM STATE
# =========================================================

# room_id -> set(ws)
rooms = defaultdict(set)

# room_id -> last SDP offer
last_offer = {}

# room_id -> pending ICE queue
pending_ice = defaultdict(lambda: deque(maxlen=300))

# room_id -> last activity timestamp
room_activity = {}

# ws -> peer metadata
peer_meta = {}

# Explicitly terminated consultations cannot rejoin this process.
terminated_rooms: set[str] = set()

ROOM_TIMEOUT_SEC = 60 * 30


# =========================================================
# HELPERS
# =========================================================

def now():
    return int(time.time())


def cleanup_room(room_id: str):
    rooms.pop(room_id, None)
    last_offer.pop(room_id, None)
    pending_ice.pop(room_id, None)
    room_activity.pop(room_id, None)


async def terminate_signaling_room(room_id: str) -> None:
    terminated_rooms.add(room_id)
    peers = tuple(rooms.get(room_id, ()))
    cleanup_room(room_id)
    for websocket in peers:
        peer_meta.pop(websocket, None)

    async def close_peer(websocket):
        await asyncio.wait_for(
            websocket.close(code=POLICY_VIOLATION),
            timeout=5.0,
        )

    results = await asyncio.gather(
        *(close_peer(websocket) for websocket in peers),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            raise RuntimeError(
                "Signaling socket cleanup failed"
            ) from result


def safe_json(msg: str):
    try:
        return json.loads(msg)
    except Exception:
        return None


async def safe_send(ws: WebSocket, text: str):
    try:
        await ws.send_text(text)
        return True
    except Exception:
        return False


# =========================================================
# SIGNALING WS
# =========================================================

async def _serve_signal_ws(
    websocket: WebSocket,
    room_id: str,
    authenticated_participant_id: str,
):
    if room_id in terminated_rooms:
        await SignalingWebSocketEndpoint._safe_close(
            websocket, POLICY_VIOLATION
        )
        return

    await websocket.accept()

    if room_id in terminated_rooms:
        await SignalingWebSocketEndpoint._safe_close(
            websocket, POLICY_VIOLATION
        )
        return

    rooms[room_id].add(websocket)

    room_activity[room_id] = now()

    peer_meta[websocket] = {
        "joined": now(),
        "room": room_id,
        "participant_id": authenticated_participant_id,
    }

    print(f"[WS] peer joined room={room_id}")

    # =====================================================
    # SEND EXISTING OFFER TO NEW PEER
    # =====================================================

    try:
        if room_id in last_offer:
            await websocket.send_text(
                last_offer[room_id]
            )

        while pending_ice[room_id]:
            ice = pending_ice[room_id].popleft()

            await websocket.send_text(ice)

    except Exception as e:
        print("initial sync error:", e)

    # =====================================================
    # MAIN LOOP
    # =====================================================

    try:
        while True:

            msg = await websocket.receive_text()

            if websocket not in rooms.get(room_id, ()):
                break

            room_activity[room_id] = now()

            parsed = safe_json(msg)

            if not parsed:
                continue

            mtype = parsed.get("type")

            # =============================================
            # OFFER CACHE
            # =============================================

            if mtype == "offer":
                last_offer[room_id] = msg

                # ICE queued before this offer belongs to an older
                # handshake and would only confuse the next joiner.
                pending_ice.pop(room_id, None)

                print(
                    f"[WS] offer cached room={room_id}"
                )

            # =============================================
            # END OF HANDSHAKE
            # =============================================

            # An answer means the cached offer has been taken up, and a
            # hangup or decline ends the call. Either way the cached
            # offer and queued ICE describe a finished handshake. If
            # they stayed, the next participant to join (or rejoin)
            # would be handed a stale offer and answer a call that no
            # longer exists.

            if mtype in ("answer", "call.hangup", "call.decline"):
                last_offer.pop(room_id, None)
                pending_ice.pop(room_id, None)

            # =============================================
            # ICE HANDLING
            # =============================================

            if mtype == "ice":

                # if peer alone in room
                # queue ICE until another peer joins

                if len(rooms[room_id]) <= 1:

                    pending_ice[room_id].append(msg)

                    continue

            # =============================================
            # BROADCAST
            # =============================================

            dead = []

            for ws in list(rooms[room_id]):

                if ws is websocket:
                    continue

                ok = await safe_send(ws, msg)

                if not ok:
                    dead.append(ws)

            # cleanup dead sockets
            for ws in dead:

                try:
                    rooms[room_id].discard(ws)
                except Exception:
                    pass

                try:
                    peer_meta.pop(ws, None)
                except Exception:
                    pass

    except WebSocketDisconnect:

        print(
            f"[WS] disconnected room={room_id}"
        )

    except Exception as e:

        print("signal ws error:", e)

    finally:

        # =============================================
        # REMOVE PEER
        # =============================================

        try:
            rooms[room_id].discard(websocket)
        except Exception:
            pass

        try:
            peer_meta.pop(websocket, None)
        except Exception:
            pass

        # =============================================
        # ROOM CLEANUP
        # =============================================

        if len(rooms[room_id]) == 0:

            print(
                f"[WS] cleanup room={room_id}"
            )

            cleanup_room(room_id)

        # =============================================
        # CLOSE SOCKET
        # =============================================

        try:
            await websocket.close()
        except Exception:
            pass


class SignalingProtocol:
    async def serve(
        self,
        *,
        websocket,
        room_id: str,
        authenticated_participant_id: str,
    ):
        await _serve_signal_ws(
            websocket=websocket,
            room_id=room_id,
            authenticated_participant_id=authenticated_participant_id,
        )


def create_webrtc_signaling_router(
    *,
    protocol=None,
    authenticator=None,
    authorizer=None,
) -> APIRouter:
    secure_router = APIRouter()

    endpoint = SignalingWebSocketEndpoint(
        protocol=protocol or SignalingProtocol(),
        authenticator=(
            authenticator or websocket_ticket_authenticator
        ),
        authorizer=(
            authorizer or ConsultationAccessAuthorizer()
        ),
    )

    @secure_router.websocket("/ws/signal/{room_id}")
    async def secure_signal_ws(
        websocket: WebSocket,
        room_id: str,
        ticket: str,
    ):
        await endpoint.handle(
            websocket=websocket,
            room_id=room_id,
            token=ticket,
        )

    return secure_router


# Production router imported by gateway.main.
# Authentication and consultation authorization are enforced
# before the WebSocket is accepted or added to room state.
router = create_webrtc_signaling_router()
