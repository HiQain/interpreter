from __future__ import annotations

import asyncio
from dataclasses import replace

import unittest
from unittest.mock import patch

from gateway.interpreter_bootstrap import (
    GatewayBootstrapOptions,
    build_gateway_application,
)
from interpreter.config import (
    EngineSettings,
    InterpreterSettings,
)
from interpreter.contracts import EngineMode
from interpreter.factory import (
    ProviderCatalog,
    RuntimeConfigurationError,
)
from interpreter.model_registry import (
    ModelRegistry,
    TranslationRouteSelector,
)
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)


class FakeTransport:
    async def publish(self, stream, event):
        return "1-0"

    async def read(self, **kwargs):
        return []

    async def recover_stale(self, **kwargs):
        return []

    async def acknowledge(self, delivery):
        pass

    async def fail(self, delivery, error):
        pass


def engine_setting(provider):
    return EngineSettings(
        provider=provider,
        mode=EngineMode.LOCAL,
        endpoint=None,
        fallback_provider=None,
        timeout_ms=1000,
    )


def settings():
    return InterpreterSettings(
        asr=engine_setting("asr"),
        translation=engine_setting("translation"),
        voice=engine_setting("voice"),
        redis_url="redis://127.0.0.1:6389/0",
        database_url="sqlite:///test.db",
        metrics_enabled=True,
    )


def catalog():
    providers = ProviderCatalog()
    providers.register_asr(
        LocalASREngine("asr", lambda request: "speech")
    )
    providers.register_translation(
        LocalTranslationEngine(
            "translation",
            lambda request: "translation",
        )
    )
    providers.register_voice(
        LocalVoiceEngine(
            "voice",
            lambda request: b"voice",
        )
    )
    return providers


class InterpreterBootstrapTests(unittest.TestCase):
    def test_application_wires_consultation_lifecycle(self):
        from gateway.consultation_access import ConsultationAccessProvisioner
        from gateway.consultation_lifecycle import ConsultationLifecycleService
        from gateway.database import SessionLocal
        from gateway.webrtc_signaling import terminate_signaling_room

        application = build_gateway_application(
            settings=settings(),
            catalog=catalog(),
            transport=FakeTransport(),
        )

        lifecycle = application.consultation_lifecycle
        self.assertIsInstance(lifecycle, ConsultationLifecycleService)
        self.assertIs(lifecycle.adapter, application.adapter)
        self.assertIsInstance(
            lifecycle.provisioner,
            ConsultationAccessProvisioner,
        )
        self.assertIs(lifecycle.provisioner.session_factory, SessionLocal)
        self.assertIs(
            lifecycle.signaling_terminator,
            terminate_signaling_room,
        )

    def test_environment_enables_voice_streaming_at_application_startup(self):
        import os
        from interpreter.runtime import build_runtime

        environment = {
            "MEDUNO_ASR_PROVIDER": "asr",
            "MEDUNO_ASR_MODE": "local",
            "MEDUNO_TRANSLATION_PROVIDER": "translation",
            "MEDUNO_TRANSLATION_MODE": "local",
            "MEDUNO_VOICE_PROVIDER": "voice",
            "MEDUNO_VOICE_MODE": "local",
            "MEDUNO_VOICE_STREAMING_ENABLED": "1",
        }

        with patch.dict(os.environ, environment, clear=True):
            with patch(
                "gateway.interpreter_bootstrap.build_runtime",
                wraps=build_runtime,
            ) as runtime_builder:
                application = build_gateway_application(
                    catalog=catalog(),
                    transport=FakeTransport(),
                )

        runtime_builder.assert_called_once()
        options = runtime_builder.call_args.kwargs["options"]
        self.assertIsNotNone(
            options,
            "Startup must forward the configured streaming option",
        )
        self.assertIs(options.voice_streaming_enabled, True)
        self.assertIs(application.settings.voice_streaming_enabled, True)

    def test_complete_gateway_application_is_assembled(self):
        transport = FakeTransport()

        application = build_gateway_application(
            settings=settings(),
            catalog=catalog(),
            transport=transport,
        )

        self.assertIs(application.transport, transport)
        self.assertIs(
            application.runtime.transport,
            transport,
        )
        self.assertIs(
            application.adapter.runtime,
            application.runtime,
        )
        self.assertIs(
            application.adapter.connections,
            application.connections,
        )
        self.assertIs(
            application.voice_worker.worker.transport,
            transport,
        )
        self.assertIs(
            application.service.pipeline_worker,
            application.runtime.worker,
        )
        self.assertIs(
            application.service.voice_worker,
            application.voice_worker,
        )

    def test_transport_is_created_from_configured_redis(self):
        fake_transport = FakeTransport()

        with patch(
            "gateway.interpreter_bootstrap."
            "RedisStreamTransport.from_url",
            return_value=fake_transport,
        ) as from_url:
            application = build_gateway_application(
                settings=settings(),
                catalog=catalog(),
            )

        from_url.assert_called_once_with(
            "redis://127.0.0.1:6389/0",
            stream_prefix="meduno",
            max_attempts=3,
        )
        self.assertIs(
            application.transport,
            fake_transport,
        )

    def test_custom_transport_options_are_forwarded(self):
        fake_transport = FakeTransport()
        options = GatewayBootstrapOptions(
            stream_prefix="meduno-production",
            max_attempts=5,
        )

        with patch(
            "gateway.interpreter_bootstrap."
            "RedisStreamTransport.from_url",
            return_value=fake_transport,
        ) as from_url:
            build_gateway_application(
                settings=settings(),
                catalog=catalog(),
                bootstrap_options=options,
            )

        from_url.assert_called_once_with(
            "redis://127.0.0.1:6389/0",
            stream_prefix="meduno-production",
            max_attempts=5,
        )

    def test_translation_routing_mode_is_forwarded_to_runtime(self):
        production_settings = replace(
            settings(),
            translation_routing_mode="production",
        )

        application = build_gateway_application(
            settings=production_settings,
            catalog=catalog(),
            transport=FakeTransport(),
            translation_route_selector=TranslationRouteSelector(
                ModelRegistry()
            ),
        )

        self.assertEqual(
            application.runtime.orchestrator.pipeline.translation_routing_mode,
            "production",
        )

    @patch(
        "gateway.interpreter_bootstrap."
        "build_translation_model_registry"
    )
    @patch(
        "gateway.interpreter_bootstrap."
        "build_local_model_catalog"
    )
    @patch(
        "gateway.interpreter_bootstrap."
        "LocalModelSettings.from_env"
    )
    def test_production_routing_builds_selector_automatically(
        self,
        from_env,
        build_catalog,
        build_registry,
    ):
        production_settings = replace(
            settings(),
            translation_routing_mode="production",
        )
        local_settings = from_env.return_value
        build_catalog.return_value = catalog()
        registry = ModelRegistry()
        build_registry.return_value = registry

        application = build_gateway_application(
            settings=production_settings,
            transport=FakeTransport(),
        )

        selector = (
            application.runtime.orchestrator.pipeline
            .translation_route_selector
        )
        self.assertIsNotNone(selector)
        build_catalog.assert_called_once_with(local_settings)
        build_registry.assert_called_once_with(local_settings)

    @patch(
        "gateway.interpreter_bootstrap."
        "build_translation_model_registry"
    )
    @patch(
        "gateway.interpreter_bootstrap."
        "build_local_model_catalog"
    )
    @patch(
        "gateway.interpreter_bootstrap."
        "LocalModelSettings.from_env"
    )
    def test_configured_directional_routing_builds_selector_automatically(
        self,
        from_env,
        build_catalog,
        build_registry,
    ):
        configured_settings = replace(
            settings(),
            translation_routing_mode="configured",
        )

        local_settings = from_env.return_value
        directional_model = type(
            "DirectionalModel",
            (),
            {
                "supported_language_pairs": (
                    ("en", "ur"),
                )
            },
        )()
        local_settings.translation_models = (
            directional_model,
        )

        build_catalog.return_value = catalog()
        registry = ModelRegistry()
        build_registry.return_value = registry

        application = build_gateway_application(
            settings=configured_settings,
            transport=FakeTransport(),
        )

        selector = (
            application.runtime.orchestrator.pipeline
            .translation_route_selector
        )

        self.assertIsNotNone(selector)
        build_registry.assert_called_once_with(local_settings)

    def test_production_routing_with_custom_catalog_requires_selector(self):
        custom_catalog = catalog()

        production_settings = replace(
            settings(),
            translation_routing_mode="production",
        )

        with self.assertRaises(ValueError):
            build_gateway_application(
                settings=production_settings,
                catalog=custom_catalog,
            )

    def test_translation_route_selector_is_forwarded_to_runtime(self):
        selector = TranslationRouteSelector(ModelRegistry())

        application = build_gateway_application(
            settings=settings(),
            catalog=catalog(),
            transport=FakeTransport(),
            translation_route_selector=selector,
        )

        self.assertIs(
            application.runtime.orchestrator.pipeline.translation_route_selector,
            selector,
        )

    def test_missing_local_provider_fails_at_startup(self):
        with self.assertRaises(RuntimeConfigurationError):
            build_gateway_application(
                settings=settings(),
                catalog=ProviderCatalog(),
                transport=FakeTransport(),
            )

    def test_invalid_bootstrap_options_are_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "voice_consumer_name",
        ):
            GatewayBootstrapOptions(
                voice_consumer_name=" "
            )


if __name__ == "__main__":
    unittest.main()


class CooperativeTransport(FakeTransport):
    """Yields to the event loop.

    ReliableEventWorker.run_forever loops without awaiting anything that
    suspends, so a transport that returns instantly starves every other
    task on the loop, including the background warmup.
    """

    async def read(self, **kwargs):
        await asyncio.sleep(0.001)
        return []


class SlowVoiceEngine:
    def __init__(self, delay_seconds: float):
        self.delay_seconds = delay_seconds
        self.started = 0

    @property
    def provider_name(self) -> str:
        return "voice"

    async def synthesize(self, request):
        self.started += 1
        await asyncio.sleep(self.delay_seconds)
        raise AssertionError("Slow warmup should have been cancelled")

    async def health(self):
        from interpreter.contracts import EngineHealth

        return EngineHealth(provider="voice", available=True)


class GatewayWarmupWiringTests(unittest.IsolatedAsyncioTestCase):
    def build(self, *, providers=None, transport=None, **overrides):
        from dataclasses import replace as dataclass_replace

        base = settings()
        return build_gateway_application(
            settings=dataclass_replace(base, **overrides),
            catalog=providers or catalog(),
            transport=transport or FakeTransport(),
        )

    async def test_configured_pairs_produce_a_warmup_coordinator(self):
        from interpreter.warmup import (
            WarmupCoordinator,
            WarmupLanguagePair,
        )

        application = self.build(
            warmup_enabled=True,
            warmup_language_pairs=(
                WarmupLanguagePair(source="ur", target="en"),
            ),
        )

        self.assertIsInstance(application.warmup, WarmupCoordinator)
        self.assertEqual(
            application.warmup.pairs,
            (WarmupLanguagePair(source="ur", target="en"),),
        )

    async def test_start_warms_models_in_the_background(self):
        from interpreter.warmup import WarmupLanguagePair

        application = self.build(
            transport=CooperativeTransport(),
            warmup_enabled=True,
            warmup_language_pairs=(
                WarmupLanguagePair(source="ur", target="en"),
            ),
        )

        try:
            self.assertTrue(await application.start())
            self.assertIsNotNone(application.warmup_task)
            await application.warmup_task
            self.assertTrue(application.warmup.completed)
            self.assertTrue(application.warmup.report.ok)
        finally:
            await application.stop()

    async def test_blocking_warmup_finishes_before_start_returns(self):
        from interpreter.warmup import WarmupLanguagePair

        application = self.build(
            transport=CooperativeTransport(),
            warmup_enabled=True,
            warmup_blocking=True,
            warmup_language_pairs=(
                WarmupLanguagePair(source="ur", target="en"),
            ),
        )

        try:
            self.assertTrue(await application.start())
            self.assertIsNotNone(application.warmup_task)
            self.assertTrue(application.warmup_task.done())
            self.assertTrue(application.warmup.completed)
            self.assertTrue(application.warmup.report.ok)
        finally:
            await application.stop()

    async def test_disabled_warmup_leaves_no_coordinator(self):
        from interpreter.warmup import WarmupLanguagePair

        application = self.build(
            transport=CooperativeTransport(),
            warmup_enabled=False,
            warmup_language_pairs=(
                WarmupLanguagePair(source="ur", target="en"),
            ),
        )

        self.assertIsNone(application.warmup)

        try:
            self.assertTrue(await application.start())
            self.assertIsNone(application.warmup_task)
        finally:
            await application.stop()

    async def test_no_configured_pairs_leaves_no_coordinator(self):
        application = self.build(
            warmup_enabled=True,
            warmup_language_pairs=(),
        )

        self.assertIsNone(application.warmup)

    async def test_stop_cancels_a_warmup_still_running(self):
        from interpreter.warmup import WarmupLanguagePair

        slow_voice = SlowVoiceEngine(delay_seconds=30)
        providers = ProviderCatalog()
        providers.register_asr(
            LocalASREngine("asr", lambda request: "speech")
        )
        providers.register_translation(
            LocalTranslationEngine(
                "translation",
                lambda request: "translation",
            )
        )
        providers.register_voice(slow_voice)

        application = self.build(
            providers=providers,
            transport=CooperativeTransport(),
            warmup_enabled=True,
            warmup_language_pairs=(
                WarmupLanguagePair(source="ur", target="en"),
            ),
        )

        await application.start()
        task = application.warmup_task

        # Let the warmup reach the slow voice stage before shutting down.
        while slow_voice.started == 0:
            await asyncio.sleep(0.001)

        await application.stop()

        self.assertTrue(task.done())
        self.assertFalse(application.warmup.completed)

    async def test_stop_closes_catalog_resources(self):
        providers = catalog()
        closed = []

        providers.voice["voice"].close = (
            lambda: closed.append("voice")
        )

        application = self.build(
            providers=providers,
        )

        stopped = await application.stop()

        self.assertFalse(stopped)
        self.assertIs(application.catalog, providers)
        self.assertEqual(closed, ["voice"])
