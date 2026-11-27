import asyncio
from collections import defaultdict
from dataclasses import dataclass


POLICY_VIOLATION = 1008


@dataclass(frozen=True, slots=True)
class AuthenticatedWebSocketSession:
    identity: str
    user_id: int
    auth_version: int


class ActiveWebSocketSessionRegistry:
    """Tracks live sockets against their account session version.

    Revocation records the minimum currently valid authentication
    version before closing sockets. A connection that authenticated
    immediately before logout but tries to register immediately after
    it is therefore rejected and closed instead of escaping the revoke.
    """

    def __init__(self, *, close_timeout_seconds: float = 5.0):
        if (
            not isinstance(close_timeout_seconds, (int, float))
            or isinstance(close_timeout_seconds, bool)
            or not 0 < float(close_timeout_seconds) <= 30
        ):
            raise ValueError(
                "WebSocket close timeout must be between "
                "0 and 30 seconds"
            )

        self.close_timeout_seconds = float(
            close_timeout_seconds
        )
        self._lock = asyncio.Lock()
        self._sockets = defaultdict(set)
        self._minimum_versions = {}

    @staticmethod
    def _validate_session(session):
        if not isinstance(
            session,
            AuthenticatedWebSocketSession,
        ):
            raise ValueError(
                "Authenticated WebSocket session is required"
            )
        if (
            not isinstance(session.user_id, int)
            or isinstance(session.user_id, bool)
            or session.user_id <= 0
        ):
            raise ValueError("WebSocket user_id must be positive")
        if (
            not isinstance(session.auth_version, int)
            or isinstance(session.auth_version, bool)
            or session.auth_version < 0
        ):
            raise ValueError(
                "WebSocket auth_version must be non-negative"
            )
        if (
            not isinstance(session.identity, str)
            or not session.identity.strip()
        ):
            raise ValueError(
                "WebSocket identity cannot be empty"
            )

    async def register(self, session, websocket) -> bool:
        self._validate_session(session)
        if websocket is None:
            raise ValueError("WebSocket connection is required")

        stale = False
        key = (session.user_id, session.auth_version)

        async with self._lock:
            minimum = self._minimum_versions.get(
                session.user_id,
                0,
            )
            if session.auth_version < minimum:
                stale = True
            else:
                self._sockets[key].add(websocket)

        if stale:
            await self._close(websocket)
            return False

        return True

    async def unregister(self, session, websocket) -> bool:
        self._validate_session(session)
        key = (session.user_id, session.auth_version)

        async with self._lock:
            sockets = self._sockets.get(key)
            if not sockets or websocket not in sockets:
                return False

            sockets.discard(websocket)
            if not sockets:
                self._sockets.pop(key, None)

        return True

    async def revoke_before(
        self,
        *,
        user_id: int,
        minimum_auth_version: int,
    ) -> int:
        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
        ):
            raise ValueError("WebSocket user_id must be positive")
        if (
            not isinstance(minimum_auth_version, int)
            or isinstance(minimum_auth_version, bool)
            or minimum_auth_version < 1
        ):
            raise ValueError(
                "Minimum auth version must be positive"
            )

        revoked = []

        async with self._lock:
            current = self._minimum_versions.get(user_id, 0)
            self._minimum_versions[user_id] = max(
                current,
                minimum_auth_version,
            )

            for key in tuple(self._sockets):
                socket_user_id, auth_version = key
                if (
                    socket_user_id == user_id
                    and auth_version < minimum_auth_version
                ):
                    revoked.extend(self._sockets.pop(key))

        if revoked:
            await asyncio.gather(
                *(self._close(socket) for socket in revoked),
                return_exceptions=True,
            )

        return len(revoked)

    async def _close(self, websocket) -> None:
        try:
            await asyncio.wait_for(
                websocket.close(code=POLICY_VIOLATION),
                timeout=self.close_timeout_seconds,
            )
        except Exception:
            # Session revocation remains authoritative even if a broken
            # transport cannot complete its close handshake.
            pass

    async def active_count(self, *, user_id: int) -> int:
        async with self._lock:
            return sum(
                len(sockets)
                for (
                    socket_user_id,
                    _auth_version,
                ), sockets in self._sockets.items()
                if socket_user_id == user_id
            )


active_websocket_sessions = ActiveWebSocketSessionRegistry()
