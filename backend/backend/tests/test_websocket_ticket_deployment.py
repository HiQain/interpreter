from pathlib import Path
import unittest


BACKEND = Path(__file__).resolve().parents[1]
GENERAL_ENV = BACKEND / ".env.example"
RUNPOD_ENV = BACKEND / "deploy/runpod.env.example"
RUNPOD_GUIDE = BACKEND / "deploy/DEPLOY_RUNPOD.md"

VARIABLES = (
    "MEDUNO_WS_TICKET_SECRET",
    "MEDUNO_WS_TICKET_TTL_SECONDS",
)


class WebSocketTicketDeploymentTests(unittest.TestCase):
    def test_environment_templates_expose_each_setting_once(self):
        general = GENERAL_ENV.read_text(encoding="utf-8")
        runpod = RUNPOD_ENV.read_text(encoding="utf-8")

        for variable in VARIABLES:
            with self.subTest(variable=variable):
                self.assertEqual(general.count(variable), 1)
                self.assertEqual(runpod.count(variable), 1)

    def test_runpod_documents_independent_single_use_boundary(self):
        runpod = RUNPOD_ENV.read_text(encoding="utf-8")
        guide = RUNPOD_GUIDE.read_text(encoding="utf-8")

        self.assertIn("MEDUNO_WS_TICKET_SECRET=", runpod)
        self.assertIn(
            "MEDUNO_WS_TICKET_TTL_SECONDS=30",
            runpod,
        )

        for phrase in (
            "POST /websocket-ticket",
            "must never appear in a WebSocket URL",
            "atomic consumption",
            "HMAC",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, guide)


if __name__ == "__main__":
    unittest.main()
