from __future__ import annotations

import asyncio
import unittest

from gateway.interpreter_service import (
    InterpreterGatewayService,
    InterpreterServiceError,
)


class FakeWorker:
    def __init__(
        self,
        *,
        fail=None,
        ignore_stop=False,
    ):
        self.fail = fail
        self.ignore_stop = ignore_stop
        self.started = asyncio.Event()
        self.cancelled = False

    async def run_forever(self, *, stop_event):
        self.started.set()

        if self.fail is not None:
            raise self.fail

        try:
            if self.ignore_stop:
                await asyncio.Event().wait()
            else:
                await stop_event.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class InterpreterServiceTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_start_runs_both_workers(self):
        pipeline = FakeWorker()
        voice = FakeWorker()
        service = InterpreterGatewayService(
            pipeline_worker=pipeline,
            voice_worker=voice,
        )

        started = await service.start()
        await pipeline.started.wait()
        await voice.started.wait()

        self.assertTrue(started)
        self.assertTrue(service.status.running)
        self.assertEqual(service.status.task_count, 2)

        await service.stop()

    async def test_start_is_idempotent(self):
        service = InterpreterGatewayService(
            pipeline_worker=FakeWorker(),
            voice_worker=FakeWorker(),
        )

        first = await service.start()
        second = await service.start()

        self.assertTrue(first)
        self.assertFalse(second)

        await service.stop()

    async def test_stop_finishes_both_workers(self):
        service = InterpreterGatewayService(
            pipeline_worker=FakeWorker(),
            voice_worker=FakeWorker(),
        )
        await service.start()

        stopped = await service.stop()

        self.assertTrue(stopped)
        self.assertFalse(service.status.running)
        self.assertEqual(service.status.task_count, 0)

    async def test_stop_before_start_is_safe(self):
        service = InterpreterGatewayService(
            pipeline_worker=FakeWorker(),
            voice_worker=FakeWorker(),
        )

        self.assertFalse(await service.stop())

    async def test_worker_failure_is_reported(self):
        failure = RuntimeError("redis unavailable")
        pipeline = FakeWorker(fail=failure)
        voice = FakeWorker()
        service = InterpreterGatewayService(
            pipeline_worker=pipeline,
            voice_worker=voice,
        )

        await service.start()
        await pipeline.started.wait()
        await asyncio.sleep(0)

        self.assertTrue(service.status.failed)
        self.assertEqual(
            service.status.failure_detail,
            "RuntimeError",
        )
        with self.assertRaises(InterpreterServiceError):
            service.raise_if_failed()

        await service.stop()

    async def test_shutdown_timeout_cancels_blocked_workers(self):
        pipeline = FakeWorker(ignore_stop=True)
        voice = FakeWorker(ignore_stop=True)
        service = InterpreterGatewayService(
            pipeline_worker=pipeline,
            voice_worker=voice,
            shutdown_timeout_seconds=0.01,
        )

        await service.start()
        await pipeline.started.wait()
        await voice.started.wait()
        await service.stop()

        self.assertTrue(pipeline.cancelled)
        self.assertTrue(voice.cancelled)
        self.assertFalse(service.status.running)


if __name__ == "__main__":
    unittest.main()
