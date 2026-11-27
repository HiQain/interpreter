
from pathlib import Path
import unittest

from gateway.websocket_ticket_rate_limit import (
    WebSocketTicketRateLimitSettings,
)

BACKEND = Path(__file__).resolve().parents[1]

ENV_FILES = (
    BACKEND / ".env.example",
    BACKEND / "deploy/runpod.env.example",
)

DEFAULTS = {
    "MEDUNO_WS_TICKET_ACCOUNT_LIMIT": 30,
    "MEDUNO_WS_TICKET_NETWORK_LIMIT": 120,
    "MEDUNO_WS_TICKET_WINDOW_SECONDS": 60,
}


class TicketRateDeploymentTests(unittest.TestCase):
    def test_templates_expose_each_setting_once(self):
        for path in ENV_FILES:
            content = path.read_text(encoding="utf-8")
            for name, value in DEFAULTS.items():
                with self.subTest(path=path.name, name=name):
                    self.assertEqual(
                        content.count(name + "="), 1
                    )
                    self.assertIn(
                        f"{name}={value}", content
                    )

    def test_templates_match_runtime_defaults(self):
        settings = WebSocketTicketRateLimitSettings.from_env({})
        self.assertEqual(
            settings.account_limit,
            DEFAULTS["MEDUNO_WS_TICKET_ACCOUNT_LIMIT"],
        )
        self.assertEqual(
            settings.network_limit,
            DEFAULTS["MEDUNO_WS_TICKET_NETWORK_LIMIT"],
        )
        self.assertEqual(
            settings.window_seconds,
            DEFAULTS["MEDUNO_WS_TICKET_WINDOW_SECONDS"],
        )

    def test_deployment_explains_failure_behavior(self):
        content = (
            BACKEND / "deploy/DEPLOY_RUNPOD.md"
        ).read_text(encoding="utf-8")

        for item in (
            "MEDUNO_WS_TICKET_ACCOUNT_LIMIT",
            "MEDUNO_WS_TICKET_NETWORK_LIMIT",
            "MEDUNO_WS_TICKET_WINDOW_SECONDS",
            "429",
            "Retry-After",
            "503",
            "HMAC",
            "trusted-proxy",
        ):
            with self.subTest(item=item):
                self.assertIn(item, content)


if __name__ == "__main__":
    unittest.main()
