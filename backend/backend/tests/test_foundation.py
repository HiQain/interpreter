import os
import unittest
from unittest.mock import patch

from interpreter.config import InterpreterSettings
from interpreter.contracts import EngineMode


class FoundationTests(unittest.TestCase):
    def test_clinical_redis_separates_from_operational_redis(self):
        with patch.dict(os.environ, {
            "MEDUNO_REDIS_URL": "redis://127.0.0.1:6379/0",
            "MEDUNO_CLINICAL_REDIS_URL": "redis://127.0.0.1:6381/0",
        }, clear=True):
            settings = InterpreterSettings.from_env()
        self.assertEqual(settings.redis_url, "redis://127.0.0.1:6381/0")

    def test_production_requires_clinical_redis_url(self):
        with patch.dict(os.environ, {
            "MEDUNO_ENV": "production",
            "MEDUNO_REDIS_URL": "redis://127.0.0.1:6379/0",
        }, clear=True):
            with self.assertRaisesRegex(ValueError, "MEDUNO_CLINICAL_REDIS_URL"):
                InterpreterSettings.from_env()

    def test_production_rejects_shared_clinical_endpoint(self):
        with patch.dict(os.environ, {
            "MEDUNO_ENV": "production",
            "MEDUNO_REDIS_URL": "redis://localhost:6379/0",
            "MEDUNO_CLINICAL_REDIS_URL": "redis://127.0.0.1:6379/1",
        }, clear=True):
            with self.assertRaisesRegex(ValueError, "different Redis server/port"):
                InterpreterSettings.from_env()

    def test_bad_clinical_redis_url_rejected(self):
        with patch.dict(os.environ, {
            "MEDUNO_CLINICAL_REDIS_URL": "not-a-redis-url",
        }, clear=True):
            with self.assertRaisesRegex(ValueError, "valid redis"):
                InterpreterSettings.from_env()

    def test_development_redis_fallback_is_preserved(self):
        with patch.dict(os.environ, {
            "MEDUNO_REDIS_URL": "redis://127.0.0.1:6389/0",
        }, clear=True):
            settings = InterpreterSettings.from_env()
        self.assertEqual(settings.redis_url, "redis://127.0.0.1:6389/0")

    def test_local_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = InterpreterSettings.from_env()

        self.assertEqual(settings.asr.mode, EngineMode.LOCAL)
        self.assertEqual(settings.asr.provider, "local_whisper")
        self.assertEqual(
            settings.translation.provider,
            "local_nllb",
        )
        self.assertEqual(settings.voice.provider, "local_piper")

    def test_remote_requires_endpoint(self):
        with patch.dict(
            os.environ,
            {"MEDUNO_ASR_MODE": "remote"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "MEDUNO_ASR_ENDPOINT",
            ):
                InterpreterSettings.from_env()

    def test_remote_endpoint_is_loaded(self):
        with patch.dict(
            os.environ,
            {
                "MEDUNO_ASR_MODE": "remote",
                "MEDUNO_ASR_PROVIDER": "runpod_whisper",
                "MEDUNO_ASR_ENDPOINT": "https://gpu.example/asr",
            },
            clear=True,
        ):
            settings = InterpreterSettings.from_env()

        self.assertEqual(settings.asr.mode, EngineMode.REMOTE)
        self.assertEqual(
            settings.asr.provider,
            "runpod_whisper",
        )
        self.assertEqual(
            settings.asr.endpoint,
            "https://gpu.example/asr",
        )

    def test_translation_routing_mode_is_loaded_from_env(self):
        with patch.dict(
            os.environ,
            {"MEDUNO_TRANSLATION_ROUTING_MODE": "production"},
            clear=True,
        ):
            settings = InterpreterSettings.from_env()

        self.assertEqual(
            settings.translation_routing_mode,
            "production",
        )

    def test_invalid_translation_routing_mode_is_rejected(self):
        with patch.dict(
            os.environ,
            {"MEDUNO_TRANSLATION_ROUTING_MODE": "prodution"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "MEDUNO_TRANSLATION_ROUTING_MODE",
            ):
                InterpreterSettings.from_env()


if __name__ == "__main__":
    unittest.main()
