
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from gateway import main
from gateway.transcript_archive import TranscriptAccessDenied


class PHIReadFailClosedTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.user = SimpleNamespace(
            email="doctor@example.com"
        )
        self.private_turn = {
            "sequence": 1,
            "source_text": "PRIVATE CLINICAL TEXT",
            "translated_text": "PRIVATE TRANSLATION",
        }

    async def test_successful_audit_allows_read(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                return_value=[self.private_turn],
            ),
            patch.object(
                main.security_audit_log,
                "record",
                return_value=True,
            ) as audit,
        ):
            response = await main.read_transcript(
                "consultation-1",
                self.user,
            )

        self.assertEqual(
            response["turns"], [self.private_turn]
        )
        self.assertEqual(
            audit.call_args.kwargs["action"],
            "phi.transcript.read",
        )

    async def test_failed_audit_blocks_clinical_response(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                return_value=[self.private_turn],
            ),
            patch.object(
                main.security_audit_log,
                "record",
                return_value=False,
            ),
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.read_transcript(
                    "consultation-1",
                    self.user,
                )

        self.assertEqual(
            caught.exception.status_code, 503
        )
        self.assertNotIn(
            "PRIVATE",
            str(caught.exception.detail),
        )

    async def test_audit_exception_is_sanitized(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                return_value=[self.private_turn],
            ),
            patch.object(
                main.security_audit_log,
                "record",
                side_effect=RuntimeError(
                    "postgres password=PRIVATE"
                ),
            ),
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.read_transcript(
                    "consultation-1",
                    self.user,
                )

        self.assertEqual(
            caught.exception.status_code, 503
        )
        self.assertNotIn(
            "password",
            str(caught.exception.detail).lower(),
        )

    async def test_denied_user_stays_denied_if_audit_fails(self):
        with (
            patch.object(
                main.transcript_archive,
                "for_consultation",
                new_callable=AsyncMock,
                side_effect=TranscriptAccessDenied(),
            ),
            patch.object(
                main.security_audit_log,
                "record",
                return_value=False,
            ),
        ):
            with self.assertRaises(HTTPException) as caught:
                await main.read_transcript(
                    "consultation-1",
                    self.user,
                )

        self.assertEqual(
            caught.exception.status_code, 403
        )


if __name__ == "__main__":
    unittest.main()
