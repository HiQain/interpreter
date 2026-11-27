from __future__ import annotations

import unittest
from unittest.mock import patch

from gateway import main


class RedisHealthSecurityTests(unittest.TestCase):
    def test_healthy_response_keeps_existing_contract(self):
        with patch.object(
            main.redis_health_client,
            "ping",
            return_value=True,
        ):
            self.assertEqual(
                main.redis_health(),
                {"redis": "connected"},
            )

    def test_failure_does_not_expose_internal_details(self):
        sensitive_detail = (
            "redis://private-user:private-password@"
            "internal-redis.meduno.local:6379"
        )

        with patch.object(
            main.redis_health_client,
            "ping",
            side_effect=RuntimeError(sensitive_detail),
        ):
            with self.assertLogs(
                "gateway.main",
                level="ERROR",
            ) as captured:
                response = main.redis_health()

        self.assertEqual(
            response,
            {"redis": "error"},
        )
        self.assertNotIn(
            sensitive_detail,
            repr(response),
        )
        self.assertNotIn(
            sensitive_detail,
            "\n".join(captured.output),
        )
        self.assertIn(
            "RuntimeError",
            "\n".join(captured.output),
        )

    def test_failure_response_has_no_details_field(self):
        with patch.object(
            main.redis_health_client,
            "ping",
            side_effect=ConnectionError("internal endpoint"),
        ):
            with self.assertLogs(
                "gateway.main",
                level="ERROR",
            ):
                response = main.redis_health()

        self.assertNotIn("details", response)
        self.assertEqual(set(response), {"redis"})


if __name__ == "__main__":
    unittest.main()
