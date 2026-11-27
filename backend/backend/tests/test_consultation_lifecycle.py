from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from gateway.consultation_lifecycle import ConsultationLifecycleService


class ConsultationLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_database_failure_does_not_report_success_or_start_cleanup(self):
        provisioner = SimpleNamespace(
            revoke=AsyncMock(side_effect=RuntimeError("database unavailable")),
        )
        adapter = SimpleNamespace(terminate_consultation=AsyncMock())
        signaling = AsyncMock()
        service = ConsultationLifecycleService(
            provisioner=provisioner,
            adapter=adapter,
            signaling_terminator=signaling,
        )

        with self.assertRaisesRegex(RuntimeError, "database unavailable"):
            await service.revoke(consultation_id="consultation-1")

        adapter.terminate_consultation.assert_not_awaited()
        signaling.assert_not_awaited()

    async def test_cleanup_failure_still_attempts_both_paths(self):
        from gateway.consultation_lifecycle import ConsultationLifecycleError

        for failing_path in ("interpreter", "signaling"):
            with self.subTest(path=failing_path):
                provisioner = SimpleNamespace(revoke=AsyncMock(return_value=True))
                adapter = SimpleNamespace(terminate_consultation=AsyncMock())
                signaling = AsyncMock()
                error = RuntimeError("socket cleanup failed")
                if failing_path == "interpreter":
                    adapter.terminate_consultation.side_effect = error
                else:
                    signaling.side_effect = error

                service = ConsultationLifecycleService(
                    provisioner=provisioner,
                    adapter=adapter,
                    signaling_terminator=signaling,
                )
                with self.assertRaises(ConsultationLifecycleError) as raised:
                    await service.revoke(consultation_id="consultation-1")

                self.assertIs(raised.exception.__cause__, error)
                provisioner.revoke.assert_awaited_once_with(
                    consultation_id="consultation-1",
                )
                adapter.terminate_consultation.assert_awaited_once_with(
                    "consultation-1",
                )
                signaling.assert_awaited_once_with("consultation-1")

    async def test_revoke_removes_access_before_both_runtime_cleanups(self):
        for removed in (True, False):
            with self.subTest(access_record_existed=removed):
                order = []

                async def revoke_access(*, consultation_id):
                    self.assertEqual(consultation_id, "consultation-1")
                    order.append("access-revoked")
                    return removed

                async def terminate_interpreter(consultation_id):
                    self.assertEqual(consultation_id, "consultation-1")
                    self.assertEqual(order[0], "access-revoked")
                    order.append("interpreter-terminated")

                async def terminate_signaling(consultation_id):
                    self.assertEqual(consultation_id, "consultation-1")
                    self.assertEqual(order[0], "access-revoked")
                    order.append("signaling-terminated")

                provisioner = SimpleNamespace(
                    revoke=AsyncMock(side_effect=revoke_access),
                )
                adapter = SimpleNamespace(
                    terminate_consultation=AsyncMock(
                        side_effect=terminate_interpreter,
                    ),
                )
                signaling_terminator = AsyncMock(
                    side_effect=terminate_signaling,
                )
                service = ConsultationLifecycleService(
                    provisioner=provisioner,
                    adapter=adapter,
                    signaling_terminator=signaling_terminator,
                )

                result = await service.revoke(
                    consultation_id="consultation-1",
                )

                self.assertIs(result, removed)
                provisioner.revoke.assert_awaited_once_with(
                    consultation_id="consultation-1",
                )
                adapter.terminate_consultation.assert_awaited_once_with(
                    "consultation-1",
                )
                signaling_terminator.assert_awaited_once_with(
                    "consultation-1",
                )
                self.assertCountEqual(order, [
                    "access-revoked",
                    "interpreter-terminated",
                    "signaling-terminated",
                ])


if __name__ == "__main__":
    unittest.main()
