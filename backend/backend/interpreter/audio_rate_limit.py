"""Per-WebSocket audio traffic budget; not a clinical audio filter.

Burst tokens accommodate browser scheduling jitter, while sustained audio
significantly faster than real time is rejected (never silently dropped).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

# Browser sends 1024-frame chunks (~47/s at 48 kHz). Allow brief bursts
# and a generous sustainable frame rate, including small chunk sizes.
AUDIO_FRAMES_PER_SECOND = 100.0
AUDIO_FRAMES_BURST = 200.0
AUDIO_MS_PER_SECOND = 1250.0
AUDIO_MS_BURST = 3000.0


class AudioTrafficExceeded(ValueError):
    """The sender exceeded their per-connection ingress budget."""


@dataclass(slots=True)
class AudioFrameBudget:
    clock: Callable[[], float] = time.monotonic
    frame_tokens: float = AUDIO_FRAMES_BURST
    audio_ms_tokens: float = AUDIO_MS_BURST
    last_at: float = field(init=False)

    def __post_init__(self):
        self.last_at = self.clock()

    def consume(self, *, byte_count: int, sample_rate: int, channels: int) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self.last_at)
        available_frames = min(
            AUDIO_FRAMES_BURST,
            self.frame_tokens + elapsed * AUDIO_FRAMES_PER_SECOND,
        )
        available_audio_ms = min(
            AUDIO_MS_BURST,
            self.audio_ms_tokens + elapsed * AUDIO_MS_PER_SECOND,
        )
        audio_ms = byte_count * 1000.0 / (sample_rate * channels * 2)
        if available_frames < 1.0 or available_audio_ms + 1e-9 < audio_ms:
            raise AudioTrafficExceeded(
                "Audio ingress rate exceeded; reconnect after reducing traffic"
            )
        self.frame_tokens = available_frames - 1.0
        self.audio_ms_tokens = available_audio_ms - audio_ms
        self.last_at = now
