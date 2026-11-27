from __future__ import annotations

import unittest
from types import SimpleNamespace

from gateway.interpreter_integration import (
    InterpreterGatewayIntegration,
)
from interpreter.providers.local_catalog import (
    LocalModelConfigurationError,
)


class FakeFastAPI:
    def __init__(self):
        self.routers = []
        self.handlers = {}

    def include_router(self, router):
        self.routers.append(router)

    def add_event_handler(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)


class FakeApplication:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.adapter = object()
        self.service = SimpleNamespace(
            status=SimpleNamespace(
                running=False,
                failed=False,
                failure_detail=None,
            )
        )

    async def start(self):
        self.started += 1
        self.service.status.running = True
        return True

    async def stop(self):
        self.stopped += 1
        self.service.status.running = False
        return True


class InterpreterIntegrationTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_configured_application_mounts_router(self):
        app = FakeFastAPI()
        runtime = FakeApplication()
        integration = InterpreterGatewayIntegration(
            application_factory=lambda: runtime,
            router_factory=lambda **kwargs: "router",
        )

        installed = integration.install(app)

        self.assertTrue(installed)
        self.assertEqual(app.routers, ["router"])
        self.assertIn("startup", app.handlers)
        self.assertIn("shutdown", app.handlers)

    async def test_router_lifecycle_fallback_is_supported(self):
        class Router:
            def __init__(self):
                self.on_startup = []
                self.on_shutdown = []

        class ModernApp:
            def __init__(self):
                self.router = Router()
                self.routers = []

            def include_router(self, router):
                self.routers.append(router)

        app = ModernApp()
        integration = InterpreterGatewayIntegration(
            application_factory=lambda: FakeApplication(),
            router_factory=lambda **kwargs: "router",
        )

        self.assertTrue(integration.install(app))
        self.assertEqual(len(app.router.on_startup), 1)
        self.assertEqual(len(app.router.on_shutdown), 1)

    async def test_lifecycle_starts_and_stops_application(self):
        app = FakeFastAPI()
        runtime = FakeApplication()
        integration = InterpreterGatewayIntegration(
            application_factory=lambda: runtime,
            router_factory=lambda **kwargs: "router",
        )
        integration.install(app)

        await integration.start()
        self.assertEqual(runtime.started, 1)
        self.assertTrue(
            integration.status().running
        )

        await integration.stop()
        self.assertEqual(runtime.stopped, 1)

    async def test_missing_local_models_do_not_break_gateway(self):
        app = FakeFastAPI()

        def fail():
            raise LocalModelConfigurationError(
                "Piper model missing"
            )

        integration = InterpreterGatewayIntegration(
            application_factory=fail,
        )

        installed = integration.install(app)
        status = integration.status()

        self.assertFalse(installed)
        self.assertFalse(status.configured)
        self.assertTrue(status.failed)
        self.assertIn("Piper", status.detail)
        self.assertEqual(app.routers, [])

    async def test_unexpected_programming_error_is_not_hidden(self):
        def fail():
            raise TypeError("programming bug")

        integration = InterpreterGatewayIntegration(
            application_factory=fail,
        )

        with self.assertRaisesRegex(
            TypeError,
            "programming bug",
        ):
            integration.install(FakeFastAPI())

    async def test_health_payload_is_serializable(self):
        integration = InterpreterGatewayIntegration(
            application_factory=lambda: FakeApplication(),
            router_factory=lambda **kwargs: "router",
        )
        integration.install(FakeFastAPI())

        payload = integration.health_payload()

        self.assertEqual(payload["configured"], True)
        self.assertEqual(payload["running"], False)
        self.assertEqual(payload["failed"], False)


if __name__ == "__main__":
    unittest.main()
