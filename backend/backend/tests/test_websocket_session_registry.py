import asyncio
import unittest
from unittest.mock import AsyncMock

from gateway.websocket_session_registry import (
    ActiveWebSocketSessionRegistry,
    AuthenticatedWebSocketSession,
)


class ActiveWebSocketSessionRegistryTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        self.registry = ActiveWebSocketSessionRegistry(
            close_timeout_seconds=1,
        )
        self.version_four = AuthenticatedWebSocketSession(
            identity="patient@example.com",
            user_id=17,
            auth_version=4,
        )
        self.version_five = AuthenticatedWebSocketSession(
            identity="patient@example.com",
            user_id=17,
            auth_version=5,
        )

    async def test_revocation_closes_only_stale_account_sockets(self):
        signaling = AsyncMock()
        interpreter = AsyncMock()
        current = AsyncMock()
        other_user = AsyncMock()

        await self.registry.register(
            self.version_four,
            signaling,
        )
        await self.registry.register(
            self.version_four,
            interpreter,
        )
        await self.registry.register(
            self.version_five,
            current,
        )
        await self.registry.register(
            AuthenticatedWebSocketSession(
                identity="doctor@example.com",
                user_id=18,
                auth_version=2,
            ),
            other_user,
        )

        closed = await self.registry.revoke_before(
            user_id=17,
            minimum_auth_version=5,
        )

        self.assertEqual(closed, 2)
        signaling.close.assert_awaited_once_with(code=1008)
        interpreter.close.assert_awaited_once_with(code=1008)
        current.close.assert_not_awaited()
        other_user.close.assert_not_awaited()
        self.assertEqual(
            await self.registry.active_count(user_id=17),
            1,
        )

    async def test_pending_stale_registration_cannot_escape_revoke(
        self,
    ):
        await self.registry.revoke_before(
            user_id=17,
            minimum_auth_version=5,
        )
        late_socket = AsyncMock()

        registered = await self.registry.register(
            self.version_four,
            late_socket,
        )

        self.assertFalse(registered)
        late_socket.close.assert_awaited_once_with(code=1008)
        self.assertEqual(
            await self.registry.active_count(user_id=17),
            0,
        )

    async def test_unregister_removes_only_exact_socket(self):
        first = AsyncMock()
        second = AsyncMock()

        await self.registry.register(
            self.version_four,
            first,
        )
        await self.registry.register(
            self.version_four,
            second,
        )

        removed = await self.registry.unregister(
            self.version_four,
            first,
        )

        self.assertTrue(removed)
        self.assertEqual(
            await self.registry.active_count(user_id=17),
            1,
        )
        first.close.assert_not_awaited()
        second.close.assert_not_awaited()

    async def test_close_failure_cannot_undo_revocation(self):
        broken = AsyncMock()
        broken.close.side_effect = RuntimeError(
            "internal transport password=private"
        )
        await self.registry.register(
            self.version_four,
            broken,
        )

        closed = await self.registry.revoke_before(
            user_id=17,
            minimum_auth_version=5,
        )

        self.assertEqual(closed, 1)
        self.assertEqual(
            await self.registry.active_count(user_id=17),
            0,
        )

        late_socket = AsyncMock()
        self.assertFalse(
            await self.registry.register(
                self.version_four,
                late_socket,
            )
        )

    async def test_invalid_sessions_and_versions_are_rejected(self):
        socket = AsyncMock()

        for invalid in (
            None,
            AuthenticatedWebSocketSession("", 17, 4),
            AuthenticatedWebSocketSession(
                "patient@example.com",
                0,
                4,
            ),
            AuthenticatedWebSocketSession(
                "patient@example.com",
                17,
                -1,
            ),
        ):
            with self.subTest(session=invalid):
                with self.assertRaises(ValueError):
                    await self.registry.register(
                        invalid,
                        socket,
                    )

        for minimum in (True, 0, -1):
            with self.subTest(minimum=minimum):
                with self.assertRaises(ValueError):
                    await self.registry.revoke_before(
                        user_id=17,
                        minimum_auth_version=minimum,
                    )


if __name__ == "__main__":
    unittest.main()
