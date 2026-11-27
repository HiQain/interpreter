import asyncio

import pytest
import unittest

from interpreter.cancellation import (
    CancellationRegistry,
    PipelineCancelled,
    PipelineKey,
)
from interpreter.router import ModelRouter, RouteFailed


class FakeEngine:
    def __init__(
        self,
        result=None,
        error=None,
        delay=0,
    ):
        self.result = result
        self.error = error
        self.delay = delay

    async def run(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.result


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_has_provider_tracks_registration(self):
        router = ModelRouter("translation")

        self.assertFalse(router.has_provider("primary"))

        router.register(
            "primary",
            FakeEngine(result="ok"),
        )

        self.assertTrue(router.has_provider("primary"))
        self.assertFalse(router.has_provider("missing"))

    async def test_primary_provider_succeeds(self):
        router = ModelRouter("asr")
        router.register("primary", FakeEngine(result="ok"))

        result = await router.execute(
            primary="primary",
            fallback=None,
            timeout_ms=100,
            operation=lambda engine: engine.run(),
        )

        self.assertEqual(result, "ok")

    async def test_fallback_runs_after_primary_failure(self):
        router = ModelRouter("translation")
        router.register(
            "primary",
            FakeEngine(error=RuntimeError("offline")),
        )
        router.register(
            "fallback",
            FakeEngine(result="translated"),
        )

        result = await router.execute(
            primary="primary",
            fallback="fallback",
            timeout_ms=100,
            operation=lambda engine: engine.run(),
        )

        self.assertEqual(result, "translated")

    async def test_timeout_uses_fallback(self):
        router = ModelRouter("voice")
        router.register(
            "slow",
            FakeEngine(result="late", delay=0.05),
        )
        router.register(
            "fallback",
            FakeEngine(result="audio"),
        )

        result = await router.execute(
            primary="slow",
            fallback="fallback",
            timeout_ms=10,
            operation=lambda engine: engine.run(),
        )

        self.assertEqual(result, "audio")

    async def test_all_failures_are_reported(self):
        router = ModelRouter("asr")
        router.register(
            "one",
            FakeEngine(error=ValueError("bad")),
        )
        router.register(
            "two",
            FakeEngine(error=RuntimeError("down")),
        )

        with self.assertRaises(RouteFailed) as raised:
            await router.execute(
                primary="one",
                fallback="two",
                timeout_ms=100,
                operation=lambda engine: engine.run(),
            )

        self.assertEqual(len(raised.exception.attempts), 2)

    async def test_new_generation_cancels_stale_work(self):
        registry = CancellationRegistry()
        key = PipelineKey("session-1", "patient", "ur-en")

        old_token = registry.begin(key)

        router = ModelRouter("asr")
        router.register(
            "slow",
            FakeEngine(result="stale", delay=1),
        )

        task = asyncio.create_task(
            router.execute(
                primary="slow",
                fallback=None,
                timeout_ms=2000,
                operation=lambda engine: engine.run(),
                cancellation=old_token,
            )
        )

        await asyncio.sleep(0.01)
        new_token = registry.begin(key)

        with self.assertRaises(PipelineCancelled):
            await task

        self.assertTrue(old_token.cancelled)
        self.assertTrue(registry.is_current(new_token))


@pytest.mark.asyncio
async def test_execute_chain_uses_secondary_then_fallback():
    router = ModelRouter("translation")

    class Engine:
        def __init__(self, name):
            self.name = name

    router.register("primary", Engine("primary"))
    router.register("secondary", Engine("secondary"))
    router.register("fallback", Engine("fallback"))

    calls = []

    async def operation(engine):
        calls.append(engine.name)

        if engine.name in {"primary", "secondary"}:
            raise RuntimeError(f"{engine.name} failed")

        return "ok"

    result = await router.execute_chain(
        providers=(
            "primary",
            "secondary",
            "fallback",
        ),
        timeout_ms=1000,
        operation=operation,
    )

    assert result == "ok"
    assert calls == [
        "primary",
        "secondary",
        "fallback",
    ]

if __name__ == "__main__":
    unittest.main()
