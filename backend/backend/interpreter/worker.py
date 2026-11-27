from __future__ import annotations

import asyncio
import logging
import random
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError, BusyLoadingError
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .events import (
    EventDelivery,
    EventTransport,
    InterpreterEvent,
    StreamName,
)


LOGGER = logging.getLogger(__name__)
_REDIS_OUTAGES = (RedisConnectionError, RedisTimeoutError, BusyLoadingError, OSError)

EventHandler = Callable[
    [InterpreterEvent],
    Awaitable[None],
]


@dataclass(frozen=True, slots=True)
class WorkerBatchResult:
    received: int
    succeeded: int
    failed: int
    recovered: int


class ReliableEventWorker:
    def __init__(
        self,
        *,
        transport: EventTransport,
        input_stream: StreamName,
        consumer_group: str,
        consumer_name: str,
        handler: EventHandler,
        stale_after_ms: int = 30000,
        batch_size: int = 10,
        block_ms: int = 1000,
        redis_retry_initial_seconds: float = 0.25,
        redis_retry_max_seconds: float = 10.0,
    ):
        if not consumer_group.strip():
            raise ValueError("Consumer group cannot be empty")
        if not consumer_name.strip():
            raise ValueError("Consumer name cannot be empty")
        if stale_after_ms <= 0:
            raise ValueError("stale_after_ms must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if block_ms < 0:
            raise ValueError("block_ms cannot be negative")

        if redis_retry_initial_seconds <= 0 or redis_retry_max_seconds < redis_retry_initial_seconds:
            raise ValueError("Invalid Redis retry backoff settings")
        self.redis_retry_initial_seconds = redis_retry_initial_seconds
        self.redis_retry_max_seconds = redis_retry_max_seconds
        self.transport = transport
        self.input_stream = input_stream
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name
        self.handler = handler
        self.stale_after_ms = stale_after_ms
        self.batch_size = batch_size
        self.block_ms = block_ms

    async def run_once(self) -> WorkerBatchResult:
        recovered = await self.transport.recover_stale(
            stream=self.input_stream,
            group=self.consumer_group,
            consumer=self.consumer_name,
            minimum_idle_ms=self.stale_after_ms,
            count=self.batch_size,
        )

        remaining = max(0, self.batch_size - len(recovered))
        fresh = []

        if remaining:
            fresh = await self.transport.read(
                stream=self.input_stream,
                group=self.consumer_group,
                consumer=self.consumer_name,
                count=remaining,
                block_ms=self.block_ms,
            )

        deliveries = [*recovered, *fresh]
        succeeded = 0
        failed = 0

        for delivery in deliveries:
            try:
                await self.handler(delivery.event)
            except asyncio.CancelledError:
                # Leave message pending for another consumer/recovery.
                raise
            except Exception as error:
                failed += 1
                await self.transport.fail(delivery, error)
            else:
                # ACK occurs only after the handler—including any
                # downstream publish—has completed successfully.
                await self.transport.acknowledge(delivery)
                succeeded += 1

        return WorkerBatchResult(
            received=len(deliveries),
            succeeded=succeeded,
            failed=failed,
            recovered=len(recovered),
        )

    async def run_forever(
        self,
        *,
        stop_event: asyncio.Event,
    ):
        failures = 0
        while not stop_event.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except _REDIS_OUTAGES:
                # Never log exception text: it can contain sensitive keys.
                failures += 1
                cap = min(self.redis_retry_max_seconds,
                          self.redis_retry_initial_seconds * (2 ** min(failures - 1, 16)))
                delay = cap * random.uniform(0.8, 1.0)
                LOGGER.warning("Interpreter Redis temporarily unavailable; retrying (attempt=%d)", failures)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
            else:
                failures = 0
