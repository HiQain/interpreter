from __future__ import annotations

import asyncio
from dataclasses import dataclass


class InterpreterServiceError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ServiceStatus:
    running: bool
    task_count: int
    failed: bool
    failure_detail: str | None


class InterpreterGatewayService:
    def __init__(
        self,
        *,
        pipeline_worker,
        voice_worker,
        shutdown_timeout_seconds: float = 5.0,
    ):
        if shutdown_timeout_seconds <= 0:
            raise ValueError(
                "shutdown_timeout_seconds must be positive"
            )

        self.pipeline_worker = pipeline_worker
        self.voice_worker = voice_worker
        self.shutdown_timeout_seconds = (
            shutdown_timeout_seconds
        )

        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._failure: BaseException | None = None
        self._lock = asyncio.Lock()

    @property
    def status(self) -> ServiceStatus:
        active = [
            task for task in self._tasks
            if not task.done()
        ]
        return ServiceStatus(
            running=bool(active) and not self._stop_event.is_set(),
            task_count=len(active),
            failed=self._failure is not None,
            failure_detail=(
                type(self._failure).__name__
                if self._failure is not None
                else None
            ),
        )

    async def start(self) -> bool:
        async with self._lock:
            if any(not task.done() for task in self._tasks):
                return False

            self._stop_event = asyncio.Event()
            self._failure = None

            self._tasks = [
                asyncio.create_task(
                    self.pipeline_worker.run_forever(
                        stop_event=self._stop_event
                    ),
                    name="meduno-interpreter-pipeline",
                ),
                asyncio.create_task(
                    self.voice_worker.run_forever(
                        stop_event=self._stop_event
                    ),
                    name="meduno-interpreter-voice-output",
                ),
            ]

            for task in self._tasks:
                task.add_done_callback(self._worker_done)

            return True

    def _worker_done(self, task: asyncio.Task):
        if task.cancelled():
            return

        try:
            error = task.exception()
        except asyncio.CancelledError:
            return

        if error is not None:
            if self._failure is None:
                self._failure = error
            self._stop_event.set()
        elif not self._stop_event.is_set():
            if self._failure is None:
                self._failure = InterpreterServiceError(
                    f"Worker exited unexpectedly: {task.get_name()}"
                )
            self._stop_event.set()

    async def stop(self) -> bool:
        async with self._lock:
            tasks = list(self._tasks)
            if not tasks:
                return False

            self._stop_event.set()

        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *tasks,
                    return_exceptions=True,
                ),
                timeout=self.shutdown_timeout_seconds,
            )
        except asyncio.TimeoutError:
            for task in tasks:
                if not task.done():
                    task.cancel()

            await asyncio.gather(
                *tasks,
                return_exceptions=True,
            )

        async with self._lock:
            self._tasks = []

        return True

    def raise_if_failed(self):
        if self._failure is not None:
            raise InterpreterServiceError(
                "Interpreter background service failed"
            ) from self._failure
