from __future__ import annotations

import unittest
from datetime import timedelta

from jose import jwt

from gateway.auth import (
    ALGORITHM,
    SECRET_KEY,
    AuthenticationConfigurationError,
    AuthenticationSettings,
    create_access_token,
)


class AuthenticationSettingsTests(unittest.TestCase):
    def test_development_keeps_legacy_compatibility(self):
        settings = AuthenticationSettings.from_env({})

        self.assertEqual(
            settings.environment,
            "development",
        )
        self.assertEqual(settings.algorithm, "HS256")
        self.assertEqual(
            settings.access_token_expire_minutes,
            60,
        )

    def test_production_requires_explicit_secret(self):
        with self.assertRaisesRegex(
            AuthenticationConfigurationError,
            "MEDUNO_JWT_SECRET",
        ):
            AuthenticationSettings.from_env({
                "MEDUNO_ENV": "production",
            })

    def test_production_rejects_short_secret(self):
        with self.assertRaises(
            AuthenticationConfigurationError
        ):
            AuthenticationSettings.from_env({
                "MEDUNO_ENV": "production",
                "MEDUNO_JWT_SECRET": "too-short",
            })

    def test_production_accepts_strong_secret(self):
        secret = "x" * 48
        settings = AuthenticationSettings.from_env({
            "MEDUNO_ENV": "production",
            "MEDUNO_JWT_SECRET": secret,
        })

        self.assertEqual(settings.secret_key, secret)

    def test_invalid_expiry_is_rejected(self):
        with self.assertRaisesRegex(
            AuthenticationConfigurationError,
            "positive",
        ):
            AuthenticationSettings.from_env({
                "MEDUNO_ACCESS_TOKEN_EXPIRE_MINUTES": "0",
            })

    def test_created_token_contains_subject_and_expiry(self):
        token = create_access_token(
            {"sub": "doctor@example.com"},
            expires_delta=timedelta(minutes=5),
        )
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )

        self.assertEqual(
            payload["sub"],
            "doctor@example.com",
        )
        self.assertIn("exp", payload)


if __name__ == "__main__":
    unittest.main()
