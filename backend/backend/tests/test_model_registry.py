from __future__ import annotations

import unittest

from interpreter.model_registry import (
    CommercialUseStatus,
    LanguagePairRoute,
    ModelDescriptor,
    ModelRegistry,
    ModelRegistryError,
    ModelTask,
    TranslationRouteSelector,
)


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = ModelRegistry()

        self.registry.register(
            ModelDescriptor(
                model_id="indictrans2_indic_en",
                model_name="IndicTrans2",
                provider="local_indictrans2_indic_en",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur", "hi"),
                verified_languages=("en", "ur"),
                license="MIT",
                commercial_use_status=(
                    CommercialUseStatus.APPROVED
                ),
            )
        )

        self.registry.register(
            ModelDescriptor(
                model_id="nllb",
                model_name="NLLB",
                provider="local_nllb",
                model_version="600m",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur", "es"),
                commercial_use_status=(
                    CommercialUseStatus.REVIEW_REQUIRED
                ),
            )
        )

        self.registry.register(
            ModelDescriptor(
                model_id="qwen",
                model_name="Qwen Translation",
                provider="local_qwen",
                model_version="test",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur", "zh"),
                commercial_use_status=(
                    CommercialUseStatus.EXPERIMENTAL_ONLY
                ),
            )
        )

    def test_register_and_get_model(self):
        model = self.registry.get("indictrans2_indic_en")

        self.assertEqual(model.provider, "local_indictrans2_indic_en")
        self.assertEqual(model.task, ModelTask.TRANSLATION)

    def test_duplicate_model_is_rejected(self):
        with self.assertRaises(ModelRegistryError):
            self.registry.register(
                self.registry.get("indictrans2_indic_en")
            )

    def test_translation_models_for_pair_returns_eligible_models(self):
        models = self.registry.translation_models_for_pair(
            "UR",
            "EN",
        )

        self.assertEqual(
            tuple(model.model_id for model in models),
            (
                "indictrans2_indic_en",
                "nllb",
                "qwen",
            ),
        )

    def test_translation_models_for_pair_excludes_ineligible_models(self):
        self.registry.register(
            ModelDescriptor(
                model_id="disabled",
                model_name="Disabled MT",
                provider="disabled_provider",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur"),
                enabled=False,
            )
        )
        self.registry.register(
            ModelDescriptor(
                model_id="whisper",
                model_name="Whisper",
                provider="local_whisper",
                model_version="1",
                task=ModelTask.ASR,
                supported_languages=("en", "ur"),
            )
        )

        models = self.registry.translation_models_for_pair(
            "ur",
            "zh",
        )

        self.assertEqual(
            tuple(model.model_id for model in models),
            ("qwen",),
        )

    def test_production_translation_models_require_commercial_approval(self):
        models = self.registry.production_translation_models_for_pair(
            "ur",
            "en",
        )

        self.assertEqual(
            tuple(model.model_id for model in models),
            ("indictrans2_indic_en",),
        )

    def test_production_models_prefer_verified_language_pair(self):
        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="approved_unverified",
                model_name="Approved Unverified MT",
                provider="approved_unverified_provider",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur"),
                commercial_use_status=CommercialUseStatus.APPROVED,
            )
        )
        registry.register(
            ModelDescriptor(
                model_id="approved_verified",
                model_name="Approved Verified MT",
                provider="approved_verified_provider",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur"),
                verified_languages=("en", "ur"),
                commercial_use_status=CommercialUseStatus.APPROVED,
            )
        )

        models = registry.production_translation_models_for_pair(
            "ur",
            "en",
        )

        self.assertEqual(
            tuple(model.model_id for model in models),
            (
                "approved_verified",
                "approved_unverified",
            ),
        )

    def test_production_models_use_fallback_priority_within_same_verification_tier(self):
        registry = ModelRegistry()

        for model_id, priority in (
            ("lower_preference", 50),
            ("higher_preference", 10),
        ):
            registry.register(
                ModelDescriptor(
                    model_id=model_id,
                    model_name=model_id,
                    provider=f"{model_id}_provider",
                    model_version="1",
                    task=ModelTask.TRANSLATION,
                    supported_languages=("en", "ur"),
                    verified_languages=("en", "ur"),
                    commercial_use_status=CommercialUseStatus.APPROVED,
                    fallback_priority=priority,
                )
            )

        models = registry.production_translation_models_for_pair(
            "ur",
            "en",
        )

        self.assertEqual(
            tuple(model.model_id for model in models),
            (
                "higher_preference",
                "lower_preference",
            ),
        )

    def test_language_pair_route(self):
        self.registry.register_translation_route(
            LanguagePairRoute(
                source_language="ur",
                target_language="en",
                primary="indictrans2_indic_en",
                secondary="qwen",
                fallback="nllb",
            )
        )

        route = self.registry.translation_route(
            "UR",
            "EN",
        )

        self.assertEqual(route.primary, "indictrans2_indic_en")
        self.assertEqual(route.secondary, "qwen")
        self.assertEqual(route.fallback, "nllb")

    def test_route_rejects_unknown_model(self):
        with self.assertRaisesRegex(
            ModelRegistryError,
            "Unknown model_id",
        ):
            self.registry.register_translation_route(
                LanguagePairRoute(
                    source_language="ur",
                    target_language="en",
                    primary="missing-model",
                )
            )

    def test_route_rejects_non_translation_model(self):
        self.registry.register(
            ModelDescriptor(
                model_id="whisper",
                model_name="Whisper",
                provider="local_whisper",
                model_version="medium",
                task=ModelTask.ASR,
            )
        )

        with self.assertRaisesRegex(
            ModelRegistryError,
            "not a translation model",
        ):
            self.registry.register_translation_route(
                LanguagePairRoute(
                    source_language="ur",
                    target_language="en",
                    primary="whisper",
                )
            )

    def test_unknown_route_is_rejected(self):
        with self.assertRaisesRegex(
            ModelRegistryError,
            "No translation route configured",
        ):
            self.registry.translation_route(
                "es",
                "en",
            )


class TranslationRouteSelectorTests(unittest.TestCase):
    def setUp(self):
        self.registry = ModelRegistry()

        self.registry.register(
            ModelDescriptor(
                model_id="indictrans2_indic_en",
                model_name="IndicTrans2",
                provider="local_indictrans2_indic_en",
                model_version="1",
                task=ModelTask.TRANSLATION,
            )
        )
        self.registry.register(
            ModelDescriptor(
                model_id="qwen",
                model_name="Qwen",
                provider="local_qwen",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )
        self.registry.register(
            ModelDescriptor(
                model_id="nllb",
                model_name="NLLB",
                provider="local_nllb",
                model_version="600m",
                task=ModelTask.TRANSLATION,
            )
        )

        self.registry.register_translation_route(
            LanguagePairRoute(
                source_language="ur",
                target_language="en",
                primary="indictrans2_indic_en",
                secondary="qwen",
                fallback="nllb",
            )
        )

    def test_selector_returns_provider_names(self):
        selector = TranslationRouteSelector(
            self.registry
        )

        selection = selector.select("ur", "en")

        self.assertEqual(
            selection.primary,
            "local_indictrans2_indic_en",
        )
        self.assertEqual(
            selection.secondary,
            "local_qwen",
        )
        self.assertEqual(
            selection.fallback,
            "local_nllb",
        )

    def test_production_selector_builds_route_from_ranked_models(self):
        registry = ModelRegistry()

        for model_id, provider, verified, priority in (
            ("fallback", "fallback_provider", (), 30),
            ("secondary", "secondary_provider", ("en", "ur"), 20),
            ("primary", "primary_provider", ("en", "ur"), 10),
        ):
            registry.register(
                ModelDescriptor(
                    model_id=model_id,
                    model_name=model_id,
                    provider=provider,
                    model_version="1",
                    task=ModelTask.TRANSLATION,
                    supported_languages=("en", "ur"),
                    verified_languages=verified,
                    commercial_use_status=CommercialUseStatus.APPROVED,
                    fallback_priority=priority,
                )
            )

        selector = TranslationRouteSelector(registry)
        selection = selector.select_production("ur", "en")

        self.assertEqual(selection.primary, "primary_provider")
        self.assertEqual(selection.secondary, "secondary_provider")
        self.assertEqual(selection.fallback, "fallback_provider")

    def test_production_selector_respects_directional_language_pairs(self):
        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="indic_en",
                model_name="indic-en",
                provider="local_indictrans2_indic_en",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur"),
                supported_language_pairs=(("ur", "en"),),
                verified_languages=("en", "ur"),
                commercial_use_status=CommercialUseStatus.APPROVED,
                fallback_priority=10,
            )
        )

        registry.register(
            ModelDescriptor(
                model_id="en_indic",
                model_name="en-indic",
                provider="local_indictrans2_en_indic",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur"),
                supported_language_pairs=(("en", "ur"),),
                verified_languages=("en", "ur"),
                commercial_use_status=CommercialUseStatus.APPROVED,
                fallback_priority=10,
            )
        )

        selector = TranslationRouteSelector(registry)

        self.assertEqual(
            selector.select_production("ur", "en").primary,
            "local_indictrans2_indic_en",
        )
        self.assertEqual(
            selector.select_production("en", "ur").primary,
            "local_indictrans2_en_indic",
        )

    def test_production_selector_rejects_pair_without_approved_model(self):
        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="experimental",
                model_name="Experimental MT",
                provider="experimental_provider",
                model_version="1",
                task=ModelTask.TRANSLATION,
                supported_languages=("en", "ur"),
                commercial_use_status=CommercialUseStatus.EXPERIMENTAL_ONLY,
            )
        )

        selector = TranslationRouteSelector(registry)

        with self.assertRaisesRegex(
            ModelRegistryError,
            "No production translation model available",
        ):
            selector.select_production("ur", "en")

    def test_selector_rejects_disabled_model(self):
        registry = ModelRegistry()

        registry.register(
            ModelDescriptor(
                model_id="disabled",
                model_name="Disabled MT",
                provider="disabled_provider",
                model_version="1",
                task=ModelTask.TRANSLATION,
                enabled=False,
            )
        )

        registry.register_translation_route(
            LanguagePairRoute(
                source_language="ur",
                target_language="en",
                primary="disabled",
            )
        )

        selector = TranslationRouteSelector(registry)

        with self.assertRaisesRegex(
            ModelRegistryError,
            "Model is disabled",
        ):
            selector.select("ur", "en")

if __name__ == "__main__":
    unittest.main()
