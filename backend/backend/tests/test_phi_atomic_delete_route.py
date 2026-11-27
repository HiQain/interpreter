
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from gateway import main
from gateway.transcript_archive import TranscriptAccessDenied


class AtomicDeleteRouteTests(
    unittest.IsolatedAsyncioTestCase
):
    def setUp(self):
        self.user = SimpleNamespace(
            email="doctor@example.com"
        )

    async def test_success_calls_atomic_method_once(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                return_value=3,
            ) as atomic,
            patch.object(
                main, "_security_audit_event"
            ) as secondary_audit,
        ):
            response = await main.erase_transcript(
                "consultation-1",
                self.user,
            )

        self.assertEqual(response["removed"], 3)

        atomic.assert_awaited_once_with(
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
            audit_writer=main.security_audit_log,
        )

        # The atomic method commits the success audit.
        # The endpoint must not independently write it.
        secondary_audit.assert_not_called()

    async def test_atomic_failure_returns_sanitized_503(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                side_effect=RuntimeError(
                    "postgres password=PRIVATE"
                ),
            ),
            patch.object(
                main, "_security_audit_event",
                return_value=False,
            ) as error_audit,
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.erase_transcript(
                    "consultation-1",
                    self.user,
                )

        self.assertEqual(caught.exception.status_code, 503)

        detail = str(caught.exception.detail)
        self.assertNotIn("PRIVATE", detail)
        self.assertNotIn("password", detail.lower())

        self.assertEqual(
            error_audit.call_args.kwargs["outcome"],
            "error",
        )

    async def test_unauthorized_user_stays_denied(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                side_effect=TranscriptAccessDenied(),
            ),
            patch.object(
                main, "_security_audit_event",
                return_value=False,
            ) as audit,
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.erase_transcript(
                    "consultation-1",
                    self.user,
                )

        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(
            audit.call_args.kwargs["outcome"],
            "denied",
        )

    async def test_zero_record_deletion_stays_successful(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                return_value=0,
            ) as atomic,
            patch.object(
                main, "_security_audit_event"
            ) as secondary_audit,
        ):
            response = await main.erase_transcript(
                "consultation-1",
                self.user,
            )

        self.assertEqual(response["removed"], 0)
        atomic.assert_awaited_once()
        secondary_audit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
