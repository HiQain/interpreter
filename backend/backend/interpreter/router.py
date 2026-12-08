from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Generic, TypeVar

from .cancellation import CancellationToken, PipelineCancelled


LOGGER = logging.getLogger(__name__)

EngineT = TypeVar("EngineT")
ResultT = TypeVar("ResultT")


@dataclass(frozen=True, slots=True)
class RouteAttempt:
    provider: str
    error_type: str
    detail: str


class RouteFailed(RuntimeError):
    def __init__(self, stage: str, attempts: list[RouteAttempt]):
        self.stage = stage
        self.attempts = tuple(attempts)

        detail = "; ".join(
            f"{item.provider}: {item.error_type}"
            for item in attempts
        )
        super().__init__(
            f"No {stage} provider succeeded ({detail})"
        )


class ModelRouter(Generic[EngineT]):
    def __init__(self, stage: str):
        self.stage = stage
        self._engines: dict[str, EngineT] = {}

    def register(self, provider: str, engine: EngineT):
        provider = provider.strip()
        if not provider:
            raise ValueError("Provider name cannot be empty")
        if provider in self._engines:
            raise ValueError(
                f"Provider already registered: {provider}"
            )
        self._engines[provider] = engine

    def has_provider(self, provider: str) -> bool:
        return provider in self._engines

    def get(self, provider: str) -> EngineT:
        try:
            return self._engines[provider]
        except KeyError as error:
            raise KeyError(
                f"Unknown {self.stage} provider: {provider}"
            ) from error

    async def execute(
        self,
        *,
        primary: str,
        fallback: str | None,
        timeout_ms: int,
        operation: Callable[[EngineT], Awaitable[ResultT]],
        cancellation: CancellationToken | None = None,
    ) -> ResultT:
        providers = [primary]

        if fallback and fallback != primary:
            providers.append(fallback)

        return await self.execute_chain(
            providers=providers,
            timeout_ms=timeout_ms,
            operation=operation,
            cancellation=cancellation,
        )

    async def execute_chain(
        self,
        *,
        providers: list[str] | tuple[str, ...],
        timeout_ms: int,
        operation: Callable[[EngineT], Awaitable[ResultT]],
        cancellation: CancellationToken | None = None,
    ) -> ResultT:
        ordered = []
        seen = set()

        for provider in providers:
            if not provider or provider in seen:
                continue
            seen.add(provider)
            ordered.append(provider)

        if not ordered:
            raise ValueError(
                "At least one provider is required"
            )

        attempts: list[RouteAttempt] = []

        for position, provider in enumerate(ordered):
            if cancellation:
                cancellation.raise_if_cancelled()

            try:
                engine = self.get(provider)
                return await _run_controlled(
                    operation(engine),
                    timeout_ms=timeout_ms,
                    cancellation=cancellation,
                )
            except (PipelineCancelled, asyncio.CancelledError):
                raise
            except Exception as error:
                attempts.append(
                    RouteAttempt(
                        provider=provider,
                        error_type=type(error).__name__,
                        detail=str(error),
                    )
                )
                # Without this a fallback is invisible: the turn still
                # succeeds, just on a different model than intended.
                remaining = ordered[position + 1:]
                LOGGER.warning(
                    "%s provider %s failed with %s: %s%s",
                    self.stage,
                    provider,
                    type(error).__name__,
                    str(error)[:200],
                    (
                        f"; falling back to {remaining[0]}"
                        if remaining
                        else "; no fallback left"
                    ),
                )

        raise RouteFailed(self.stage, attempts)


async def _run_controlled(
    operation: Awaitable[ResultT],
    *,
    timeout_ms: int,
    cancellation: CancellationToken | None,
) -> ResultT:
    operation_task = asyncio.create_task(operation)
    cancellation_task = None

    if cancellation:
        cancellation_task = asyncio.create_task(
            cancellation.wait()
        )

    wait_for = {operation_task}
    if cancellation_task:
        wait_for.add(cancellation_task)

    try:
        completed, _pending = await asyncio.wait(
            wait_for,
            timeout=timeout_ms / 1000,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if (
            cancellation_task
            and cancellation_task in completed
        ):
            operation_task.cancel()
            await asyncio.gather(
                operation_task,
                return_exceptions=True,
            )
            raise PipelineCancelled(
                "Pipeline cancelled during engine execution"
            )

        if operation_task in completed:
            return await operation_task

        operation_task.cancel()
        await asyncio.gather(
            operation_task,
            return_exceptions=True,
        )
        raise TimeoutError(
            f"Engine timed out after {timeout_ms}ms"
        )
    finally:
        if cancellation_task:
            cancellation_task.cancel()
            await asyncio.gather(
                cancellation_task,
                return_exceptions=True,
            )
