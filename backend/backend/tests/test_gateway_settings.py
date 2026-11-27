from __future__ import annotations

import unittest

from gateway.settings import (
    DEFAULT_DEVELOPMENT_ORIGINS,
    GatewayConfigurationError,
    GatewaySettings,
)


class GatewaySettingsTests(unittest.TestCase):
    def test_development_defaults_are_safe_and_usable(self):
        settings = GatewaySettings.from_env({})

        self.assertEqual(
            settings.redis_url,
            "redis://127.0.0.1:6379/0",
        )
        self.assertTrue(
            settings.database_url.startswith(
                "sqlite:///"
            )
        )
        self.assertEqual(
            settings.cors_origins,
            DEFAULT_DEVELOPMENT_ORIGINS,
        )

    def test_meduno_database_url_has_priority(self):
        settings = GatewaySettings.from_env({
            "MEDUNO_DATABASE_URL": (
                "postgresql://meduno:secret@db/meduno"
            ),
            "DATABASE_URL": "sqlite:///legacy.db",
        })

        self.assertEqual(
            settings.database_url,
            "postgresql://meduno:secret@db/meduno",
        )

    def test_legacy_database_url_remains_compatible(self):
        settings = GatewaySettings.from_env({
            "DATABASE_URL": "sqlite:///legacy.db",
        })

        self.assertEqual(
            settings.database_url,
            "sqlite:///legacy.db",
        )

    def test_redis_host_and_port_are_parsed(self):
        settings = GatewaySettings.from_env({
            "MEDUNO_REDIS_URL": (
                "redis://redis.internal:6389/2"
            ),
        })

        self.assertEqual(
            settings.redis_host,
            "redis.internal",
        )
        self.assertEqual(settings.redis_port, 6389)

    def test_production_requires_explicit_origins(self):
        with self.assertRaisesRegex(
            GatewayConfigurationError,
            "MEDUNO_CORS_ORIGINS",
        ):
            GatewaySettings.from_env({
                "MEDUNO_ENV": "production",
            })

    def test_wildcard_origin_is_rejected(self):
        with self.assertRaisesRegex(
            GatewayConfigurationError,
            "Invalid CORS",
        ):
            GatewaySettings.from_env({
                "MEDUNO_CORS_ORIGINS": "*",
            })

    def test_invalid_redis_url_is_rejected(self):
        with self.assertRaisesRegex(
            GatewayConfigurationError,
            "MEDUNO_REDIS_URL",
        ):
            GatewaySettings.from_env({
                "MEDUNO_REDIS_URL": "localhost:6379",
            })


if __name__ == "__main__":
    unittest.main()


def production(**overrides):
    environment = {
        "MEDUNO_ENV": "production",
        "MEDUNO_CORS_ORIGINS": "https://clinic.example.com",
        "MEDUNO_DATABASE_URL": (
            "postgresql://meduno@db.internal:5432/meduno"
        ),
    }
    environment.update(overrides)
    return environment


class ProductionHardeningTests(unittest.TestCase):
    def test_a_valid_production_configuration_is_accepted(self):
        settings = GatewaySettings.from_env(production())

        self.assertEqual(settings.environment, "production")
        self.assertTrue(settings.is_production)

    def test_plaintext_origins_are_refused_in_production(self):
        # Microphone access and the JWT both travel over this origin,
        # and a browser will not grant a microphone to plain HTTP.
        with self.assertRaises(GatewayConfigurationError) as caught:
            GatewaySettings.from_env(
                production(
                    MEDUNO_CORS_ORIGINS="http://clinic.example.com",
                )
            )

        self.assertIn("https", str(caught.exception).lower())

    def test_one_plaintext_origin_among_several_is_refused(self):
        with self.assertRaises(GatewayConfigurationError):
            GatewaySettings.from_env(
                production(
                    MEDUNO_CORS_ORIGINS=(
                        "https://clinic.example.com,"
                        "http://staging.example.com"
                    ),
                )
            )

    def test_plaintext_origins_stay_allowed_outside_production(self):
        settings = GatewaySettings.from_env({
            "MEDUNO_CORS_ORIGINS": "http://localhost:5173",
        })

        self.assertEqual(
            settings.cors_origins,
            ("http://localhost:5173",),
        )

    def test_sqlite_is_refused_in_production(self):
        # SQLite has no place under concurrent consultations, and the
        # file quietly disappears with the pod.
        with self.assertRaises(GatewayConfigurationError) as caught:
            GatewaySettings.from_env(
                production(
                    MEDUNO_DATABASE_URL="sqlite:///./meduno.db",
                )
            )

        self.assertIn("sqlite", str(caught.exception).lower())

    def test_sqlite_can_be_allowed_deliberately(self):
        settings = GatewaySettings.from_env(
            production(
                MEDUNO_DATABASE_URL="sqlite:///./meduno.db",
                MEDUNO_ALLOW_SQLITE="1",
            )
        )

        self.assertTrue(
            settings.database_url.startswith("sqlite:")
        )

    def test_development_keeps_sqlite(self):
        settings = GatewaySettings.from_env({})

        self.assertTrue(
            settings.database_url.startswith("sqlite:")
        )
        self.assertFalse(settings.is_production)
