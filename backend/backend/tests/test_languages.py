from __future__ import annotations

import unittest

from interpreter.languages import (
    LanguageConfigurationError,
    LanguageRegistry,
    LanguageSpec,
    UnsupportedLanguage,
    default_language_registry,
)


class LanguageRegistryTests(unittest.TestCase):
    def test_urdu_provider_codes(self):
        self.assertEqual(
            default_language_registry.whisper_code("ur"),
            "ur",
        )
        self.assertEqual(
            default_language_registry.nllb_code("ur"),
            "urd_Arab",
        )

    def test_indictrans2_provider_codes(self):
        expected = {
            "en": "eng_Latn",
            "ur": "urd_Arab",
            "hi": "hin_Deva",
            "bn": "ben_Beng",
            "pa": "pan_Guru",
        }

        for language, provider_code in expected.items():
            with self.subTest(language=language):
                self.assertEqual(
                    default_language_registry.provider_code(
                        "indictrans2",
                        language,
                    ),
                    provider_code,
                )

    def test_generic_provider_code_resolves_back_to_language(self):
        language = default_language_registry.resolve(
            "urd_Arab"
        )
        self.assertEqual(language.code, "ur")

    def test_provider_code_resolves_back_to_language(self):
        language = default_language_registry.resolve(
            "urd_Arab"
        )
        self.assertEqual(language.code, "ur")

    def test_regional_aliases_are_normalized(self):
        self.assertEqual(
            default_language_registry.resolve(
                "EN_us"
            ).code,
            "en",
        )
        self.assertEqual(
            default_language_registry.resolve(
                "es-MX"
            ).code,
            "es",
        )

    def test_chinese_scripts_remain_distinct(self):
        simplified = default_language_registry.resolve(
            "zh-CN"
        )
        traditional = default_language_registry.resolve(
            "zh-TW"
        )

        self.assertEqual(
            simplified.nllb_code,
            "zho_Hans",
        )
        self.assertEqual(
            traditional.nllb_code,
            "zho_Hant",
        )

    def test_major_initial_languages_are_available(self):
        for code in (
            "en", "ur", "es", "zh",
            "ar", "hi", "bn", "pa",
            "fr", "de", "pt", "it",
            "ru", "tr", "id",
        ):
            with self.subTest(code=code):
                self.assertTrue(
                    default_language_registry.supports(code)
                )

    def test_unknown_language_is_rejected(self):
        with self.assertRaises(UnsupportedLanguage):
            default_language_registry.resolve("unknown")

    def test_missing_provider_mapping_is_rejected(self):
        registry = LanguageRegistry([
            LanguageSpec(
                code="test",
                name="Test",
                whisper_code=None,
                nllb_code="tst_Latn",
            )
        ])

        with self.assertRaisesRegex(
            UnsupportedLanguage,
            "Whisper",
        ):
            registry.whisper_code("test")

    def test_duplicate_alias_is_rejected(self):
        with self.assertRaises(
            LanguageConfigurationError
        ):
            LanguageRegistry([
                LanguageSpec(
                    "a", "A", "a", "aaa_Latn",
                    ("shared",),
                ),
                LanguageSpec(
                    "b", "B", "b", "bbb_Latn",
                    ("shared",),
                ),
            ])


if __name__ == "__main__":
    unittest.main()
