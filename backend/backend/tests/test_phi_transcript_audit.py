
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, MagicMock

from fastapi import HTTPException
from gateway import main
from gateway.transcript_archive import TranscriptAccessDenied


class PHITranscriptAuditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.user = SimpleNamespace(email="doctor@example.com")

    async def test_read_success(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                return_value=[{"sequence": 1}],
            ),
            patch.object(
                main, "_security_audit_event"
            ) as audit,
        ):
            result = await main.read_transcript(
                "consultation-1", self.user
            )

        self.assertEqual(len(result["turns"]), 1)
        audit.assert_called_once_with(
            action="phi.transcript.read",
            outcome="success",
            resource_type="consultation",
            actor_identity="doctor@example.com",
            resource_identity="consultation-1",
            reason_code="access_allowed",
        )

    async def test_read_denied(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                side_effect=TranscriptAccessDenied(),
            ),
            patch.object(
                main, "_security_audit_event"
            ) as audit,
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.read_transcript(
                    "consultation-1", self.user
                )

        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(
            audit.call_args.kwargs["outcome"], "denied"
        )

    async def test_read_error(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                side_effect=RuntimeError("private clinical detail"),
            ),
            patch.object(
                main, "_security_audit_event"
            ) as audit,
        ):
            with self.assertRaises(RuntimeError):
                await main.read_transcript(
                    "consultation-1", self.user
                )

        self.assertEqual(
            audit.call_args.kwargs["outcome"], "error"
        )
        self.assertNotIn(
            "private clinical detail",
            str(audit.call_args),
        )

    async def test_erase_success(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                return_value=3,
            ),
            patch.object(
                main, "_security_audit_event"
            ) as audit,
        ):
            result = await main.erase_transcript(
                "consultation-1", self.user
            )

        self.assertEqual(result["removed"], 3)
        # The atomic archive transaction already owns the
        # success audit. No duplicate independent event.
        audit.assert_not_called()

    async def test_erase_denied(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                side_effect=TranscriptAccessDenied(),
            ),
            patch.object(
                main, "_security_audit_event"
            ) as audit,
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.erase_transcript(
                    "consultation-1", self.user
                )

        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(
            audit.call_args.kwargs["outcome"], "denied"
        )

    async def test_erase_error(self):
        with (
            patch.object(
                main.transcript_archive,
                "erase_audited",
                new_callable=AsyncMock,
                side_effect=RuntimeError("private SQL error"),
            ),
            patch.object(
                main, "_security_audit_event"
            ) as audit,
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.erase_transcript(
                    "consultation-1", self.user
                )

        self.assertEqual(caught.exception.status_code, 503)
        self.assertNotIn(
            "private SQL error",
            str(caught.exception.detail),
        )
        self.assertEqual(
            audit.call_args.kwargs["outcome"], "error"
        )
        self.assertNotIn(
            "private SQL error", str(audit.call_args)
        )


if __name__ == "__main__":
    unittest.main()
