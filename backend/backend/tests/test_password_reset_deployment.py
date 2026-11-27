from pathlib import Path
import unittest

from gateway.password_reset_delivery import (
    PasswordResetDeliverySettings,
)
from gateway.rate_limit import (
    AuthenticationRateLimitSettings,
)


class PasswordResetDeploymentContractTests(
    unittest.TestCase
):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[2]
        self.general = (
            self.root / "backend/.env.example"
        ).read_text(encoding="utf-8")
        self.runpod = (
            self.root / "backend/deploy/runpod.env.example"
        ).read_text(encoding="utf-8")
        self.deploy = (
            self.root / "backend/deploy/DEPLOY_RUNPOD.md"
        ).read_text(encoding="utf-8")

    def test_delivery_variables_are_documented(self):
        variables = (
            "MEDUNO_PASSWORD_RESET_MODE",
            "MEDUNO_PASSWORD_RESET_SECRET",
            "MEDUNO_PASSWORD_RESET_TTL_SECONDS",
        )
        for variable in variables:
            with self.subTest(variable=variable):
                self.assertIn(variable, self.general)
                self.assertIn(variable, self.runpod)
                self.assertIn(variable, self.deploy)

    def test_abuse_variables_are_documented(self):
        variables = (
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "COOLDOWN_SECONDS",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "IDENTITY_DAILY_LIMIT",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "NETWORK_DAILY_LIMIT",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "DAILY_WINDOW_SECONDS",
        )
        for variable in variables:
            with self.subTest(variable=variable):
                self.assertIn(variable, self.general)
                self.assertIn(variable, self.runpod)

    def test_runpod_requires_secure_reset_delivery(self):
        self.assertIn(
            "MEDUNO_PASSWORD_RESET_MODE=smtp",
            self.runpod,
        )
        self.assertIn(
            "MEDUNO_PASSWORD_RESET_SECRET=",
            self.runpod,
        )
        self.assertNotIn(
            "MEDUNO_PASSWORD_RESET_SECRET=CHANGE",
            self.runpod,
        )

    def test_runtime_consumes_documented_values(self):
        rate = AuthenticationRateLimitSettings.from_env({
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "COOLDOWN_SECONDS": "61",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "IDENTITY_DAILY_LIMIT": "6",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "NETWORK_DAILY_LIMIT": "51",
            "MEDUNO_PASSWORD_RESET_REQUEST_"
            "DAILY_WINDOW_SECONDS": "80000",
        })
        self.assertEqual(
            (
                rate.password_reset_cooldown_seconds,
                rate.password_reset_identity_daily_limit,
                rate.password_reset_network_daily_limit,
                rate.password_reset_daily_window_seconds,
            ),
            (61, 6, 51, 80000),
        )

        delivery = PasswordResetDeliverySettings.from_env({
            "MEDUNO_ENV": "development",
            "MEDUNO_PASSWORD_RESET_MODE": "disabled",
            "MEDUNO_PASSWORD_RESET_TTL_SECONDS": "1200",
        })
        self.assertEqual(
            delivery.token_ttl_seconds,
            1200,
        )


if __name__ == "__main__":
    unittest.main()
