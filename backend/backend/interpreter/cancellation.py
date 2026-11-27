from __future__ import annotations

import asyncio
from dataclasses import dataclass


class PipelineCancelled(Exception):
    """Raised when stale work must not reach playback."""


@dataclass(frozen=True, slots=True)
class PipelineKey:
    session_id: str
    participant_id: str
    direction: str


class CancellationToken:
    def __init__(self, key: PipelineKey, generation: int):
        self.key = key
        self.generation = generation
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self):
        self._event.set()

    async def wait(self):
        await self._event.wait()

    def raise_if_cancelled(self):
        if self.cancelled:
            raise PipelineCancelled(
                f"Pipeline cancelled: {self.key} "
                f"generation={self.generation}"
            )


class CancellationRegistry:
    def __init__(self):
        self._tokens: dict[PipelineKey, CancellationToken] = {}
        self._generations: dict[PipelineKey, int] = {}

    def begin(self, key: PipelineKey) -> CancellationToken:
        previous = self._tokens.get(key)
        if previous:
            previous.cancel()

        generation = self._generations.get(key, 0) + 1
        self._generations[key] = generation

        token = CancellationToken(key, generation)
        self._tokens[key] = token
        return token

    def cancel(self, key: PipelineKey) -> bool:
        token = self._tokens.get(key)
        if not token:
            return False
        token.cancel()
        return True

    def complete(self, token: CancellationToken):
        current = self._tokens.get(token.key)
        if current is token:
            self._tokens.pop(token.key, None)

    def is_current(self, token: CancellationToken) -> bool:
        return (
            self._tokens.get(token.key) is token
            and not token.cancelled
        )
