from __future__ import annotations

import math
import sys
from array import array
import os
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from .audio_limits import validate_pcm16_frame


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


class SegmentEndReason(str, Enum):
    SILENCE = "silence"
    MAX_DURATION = "max_duration"
    MANUAL_FLUSH = "manual_flush"


@dataclass(frozen=True, slots=True)
class SegmentationKey:
    session_id: str
    participant_id: str
    direction: str


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    absolute_start_rms: float = 0.015
    absolute_stop_rms: float = 0.010
    start_noise_multiplier: float = 2.5
    stop_noise_multiplier: float = 1.5
    noise_smoothing: float = 0.95
    initial_noise_floor: float = 0.003
    # A natural mid-sentence pause runs past 650ms, which used to end the
    # utterance early and send half a sentence down the pipeline. This is
    # now the only place voice activity is decided, so the client no
    # longer gates audio and the noise floor below sees true silence.
    pre_roll_ms: int = 300
    hangover_ms: int = 900
    minimum_speech_ms: int = 350
    maximum_utterance_ms: int = 8000

    @classmethod
    def from_env(cls) -> "SegmentationConfig":
        return cls(
            absolute_start_rms=_env_float(
                "MEDUNO_VAD_ABSOLUTE_START_RMS", 0.015
            ),
            absolute_stop_rms=_env_float(
                "MEDUNO_VAD_ABSOLUTE_STOP_RMS", 0.010
            ),
            start_noise_multiplier=_env_float(
                "MEDUNO_VAD_START_NOISE_MULTIPLIER", 2.5
            ),
            stop_noise_multiplier=_env_float(
                "MEDUNO_VAD_STOP_NOISE_MULTIPLIER", 1.5
            ),
            noise_smoothing=_env_float(
                "MEDUNO_VAD_NOISE_SMOOTHING", 0.95
            ),
            initial_noise_floor=_env_float(
                "MEDUNO_VAD_INITIAL_NOISE_FLOOR", 0.003
            ),
            pre_roll_ms=_env_int("MEDUNO_VAD_PRE_ROLL_MS", 300),
            hangover_ms=_env_int("MEDUNO_VAD_HANGOVER_MS", 900),
            minimum_speech_ms=_env_int(
                "MEDUNO_VAD_MINIMUM_SPEECH_MS", 350
            ),
            maximum_utterance_ms=_env_int(
                "MEDUNO_VAD_MAXIMUM_UTTERANCE_MS", 8000
            ),
        )

    def __post_init__(self):
        if not 0 <= self.noise_smoothing < 1:
            raise ValueError(
                "noise_smoothing must be in [0, 1)"
            )
        if self.absolute_start_rms <= 0:
            raise ValueError("absolute_start_rms must be positive")
        if self.absolute_stop_rms <= 0:
            raise ValueError("absolute_stop_rms must be positive")
        if self.start_noise_multiplier <= 0:
            raise ValueError(
                "start_noise_multiplier must be positive"
            )
        if self.stop_noise_multiplier <= 0:
            raise ValueError(
                "stop_noise_multiplier must be positive"
            )
        if self.pre_roll_ms < 0:
            raise ValueError("pre_roll_ms cannot be negative")
        if self.hangover_ms <= 0:
            raise ValueError("hangover_ms must be positive")
        if self.minimum_speech_ms <= 0:
            raise ValueError(
                "minimum_speech_ms must be positive"
            )
        if self.maximum_utterance_ms < self.minimum_speech_ms:
            raise ValueError(
                "maximum_utterance_ms cannot be shorter "
                "than minimum_speech_ms"
            )


@dataclass(frozen=True, slots=True)
class UtteranceSegment:
    key: SegmentationKey
    pcm: bytes
    sample_rate: int
    channels: int
    encoding: str
    audio_ms: int
    voiced_ms: int
    end_reason: SegmentEndReason
    # Silence waited through before deciding the turn was over. On a warm
    # GPU this is the largest single contributor to perceived latency,
    # larger than ASR, translation and speech synthesis combined.
    trailing_silence_ms: int = 0
    # Wall clock at the cut, so the rest of the pipeline can be measured
    # against the moment the speaker actually stopped.
    cut_at_ms: float = 0.0


@dataclass(slots=True)
class _Frame:
    pcm: bytes
    duration_ms: float


@dataclass(slots=True)
class _State:
    noise_floor: float
    pre_roll: deque[_Frame] = field(default_factory=deque)
    pre_roll_ms: float = 0.0
    active: bool = False
    buffer: bytearray = field(default_factory=bytearray)
    audio_ms: float = 0.0
    voiced_ms: float = 0.0
    silence_ms: float = 0.0
    sample_rate: int = 0
    channels: int = 1


class AdaptiveEnergySegmenter:
    def __init__(
        self,
        config: SegmentationConfig | None = None,
    ):
        self.config = config or SegmentationConfig()
        self._states: dict[SegmentationKey, _State] = {}

    def push(
        self,
        *,
        key: SegmentationKey,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
    ) -> list[UtteranceSegment]:
        self._validate_audio(pcm, sample_rate, channels)

        state = self._states.setdefault(
            key,
            _State(
                noise_floor=self.config.initial_noise_floor
            ),
        )

        if (
            state.sample_rate
            and (
                state.sample_rate != sample_rate
                or state.channels != channels
            )
        ):
            self.reset(key)
            state = self._states.setdefault(
                key,
                _State(
                    noise_floor=self.config.initial_noise_floor
                ),
            )

        state.sample_rate = sample_rate
        state.channels = channels

        duration_ms = self._duration_ms(
            pcm,
            sample_rate,
            channels,
        )
        rms = self._rms_pcm16(pcm)

        start_threshold = max(
            self.config.absolute_start_rms,
            state.noise_floor
            * self.config.start_noise_multiplier,
        )
        stop_threshold = max(
            self.config.absolute_stop_rms,
            state.noise_floor
            * self.config.stop_noise_multiplier,
        )

        if not state.active:
            if rms >= start_threshold:
                state.active = True

                while state.pre_roll:
                    frame = state.pre_roll.popleft()
                    state.buffer.extend(frame.pcm)
                    state.audio_ms += frame.duration_ms

                state.pre_roll_ms = 0.0
                state.buffer.extend(pcm)
                state.audio_ms += duration_ms
                state.voiced_ms += duration_ms
                state.silence_ms = 0.0
            else:
                self._update_noise_floor(state, rms)
                self._append_pre_roll(
                    state,
                    _Frame(pcm=pcm, duration_ms=duration_ms),
                )
                return []
        else:
            state.buffer.extend(pcm)
            state.audio_ms += duration_ms

            if rms >= stop_threshold:
                state.voiced_ms += duration_ms
                state.silence_ms = 0.0
            else:
                state.silence_ms += duration_ms

        if state.audio_ms >= self.config.maximum_utterance_ms:
            segment = self._finish(
                key,
                state,
                SegmentEndReason.MAX_DURATION,
            )
            return [segment] if segment else []

        if state.silence_ms >= self.config.hangover_ms:
            segment = self._finish(
                key,
                state,
                SegmentEndReason.SILENCE,
            )
            return [segment] if segment else []

        return []

    def flush(
        self,
        key: SegmentationKey,
    ) -> UtteranceSegment | None:
        state = self._states.get(key)
        if not state or not state.active:
            self.reset(key)
            return None

        return self._finish(
            key,
            state,
            SegmentEndReason.MANUAL_FLUSH,
        )

    def reset(self, key: SegmentationKey):
        self._states.pop(key, None)

    def reset_session(self, session_id: str):
        for key in list(self._states):
            if key.session_id == session_id:
                self._states.pop(key, None)

    def _finish(
        self,
        key: SegmentationKey,
        state: _State,
        reason: SegmentEndReason,
    ) -> UtteranceSegment | None:
        valid = (
            state.voiced_ms >= self.config.minimum_speech_ms
            and bool(state.buffer)
        )

        segment = None
        if valid:
            segment = UtteranceSegment(
                key=key,
                pcm=bytes(state.buffer),
                sample_rate=state.sample_rate,
                channels=state.channels,
                encoding="pcm_s16le",
                audio_ms=round(state.audio_ms),
                voiced_ms=round(state.voiced_ms),
                end_reason=reason,
                trailing_silence_ms=round(state.silence_ms),
                cut_at_ms=time.time() * 1000,
            )

        preserved_noise = state.noise_floor
        self._states[key] = _State(
            noise_floor=preserved_noise
        )
        return segment

    def _append_pre_roll(
        self,
        state: _State,
        frame: _Frame,
    ):
        if self.config.pre_roll_ms == 0:
            return

        state.pre_roll.append(frame)
        state.pre_roll_ms += frame.duration_ms

        while (
            state.pre_roll
            and state.pre_roll_ms > self.config.pre_roll_ms
        ):
            removed = state.pre_roll.popleft()
            state.pre_roll_ms -= removed.duration_ms

    def _update_noise_floor(
        self,
        state: _State,
        rms: float,
    ):
        smoothing = self.config.noise_smoothing
        state.noise_floor = (
            smoothing * state.noise_floor
            + (1.0 - smoothing) * rms
        )

    @staticmethod
    def _validate_audio(
        pcm: bytes,
        sample_rate: int,
        channels: int,
    ):
        validate_pcm16_frame(pcm, sample_rate, channels)

    @staticmethod
    def _duration_ms(
        pcm: bytes,
        sample_rate: int,
        channels: int,
    ) -> float:
        samples_per_channel = len(pcm) / 2 / channels
        return samples_per_channel / sample_rate * 1000

    @staticmethod
    def _rms_pcm16(pcm: bytes) -> float:
        samples = array("h")
        samples.frombytes(pcm)

        # Input encoding is always signed 16-bit little-endian.
        if sys.byteorder != "little":
            samples.byteswap()

        total = sum(sample * sample for sample in samples)
        return math.sqrt(total / len(samples)) / 32768.0
