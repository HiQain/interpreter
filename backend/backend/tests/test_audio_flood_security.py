from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from gateway.interpreter_protocol import (
    AudioMetadata,
    InterpreterProtocolError,
    InterpreterSocketState,
    InterpreterWebSocketProtocol,
)
from interpreter.audio_rate_limit import AudioFrameBudget, AudioTrafficExceeded
from interpreter.session import ParticipantRole


class FakeClock:
    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value


class AudioRateBudgetTests(unittest.TestCase):
    def test_normal_realtime_audio(self):
        clock = FakeClock()
        budget = AudioFrameBudget(clock=clock)
        for _ in range(500):
            budget.consume(byte_count=1920, sample_rate=48000, channels=1)
            clock.value += 0.02

    def test_many_tiny_frames_fail(self):
        budget = AudioFrameBudget(clock=FakeClock())
        for _ in range(200):
            budget.consume(byte_count=2, sample_rate=48000, channels=1)
        with self.assertRaisesRegex(AudioTrafficExceeded, "rate exceeded"):
            budget.consume(byte_count=2, sample_rate=48000, channels=1)

    def test_too_much_audio_fails_even_with_few_frames(self):
        budget = AudioFrameBudget(clock=FakeClock())
        for _ in range(3):
            budget.consume(byte_count=96000, sample_rate=48000, channels=1)
        with self.assertRaisesRegex(AudioTrafficExceeded, "rate exceeded"):
            budget.consume(byte_count=96000, sample_rate=48000, channels=1)

    def test_refill_after_time(self):
        clock = FakeClock()
        budget = AudioFrameBudget(clock=clock)
        for _ in range(3):
            budget.consume(byte_count=96000, sample_rate=48000, channels=1)
        clock.value += 1.0
        budget.consume(byte_count=96000, sample_rate=48000, channels=1)

    def test_rejection_does_not_spend_tokens(self):
        clock = FakeClock()
        budget = AudioFrameBudget(clock=clock)
        for _ in range(3):
            budget.consume(byte_count=96000, sample_rate=48000, channels=1)
        before = (budget.frame_tokens, budget.audio_ms_tokens, budget.last_at)
        with self.assertRaises(AudioTrafficExceeded):
            budget.consume(byte_count=96000, sample_rate=48000, channels=1)
        self.assertEqual(before, (budget.frame_tokens, budget.audio_ms_tokens, budget.last_at))

    def test_distinct_connections_are_independent(self):
        clock = FakeClock()
        a = AudioFrameBudget(clock=clock)
        b = AudioFrameBudget(clock=clock)
        for _ in range(3):
            a.consume(byte_count=96000, sample_rate=48000, channels=1)
        with self.assertRaises(AudioTrafficExceeded):
            a.consume(byte_count=96000, sample_rate=48000, channels=1)
        b.consume(byte_count=96000, sample_rate=48000, channels=1)


class AudioMetadataBoundsTests(unittest.TestCase):
    def test_reject_high_sample_rate(self):
        with self.assertRaisesRegex(InterpreterProtocolError, "sample_rate"):
            AudioMetadata().update({"sample_rate": 192001})

    def test_reject_excess_channels(self):
        with self.assertRaisesRegex(InterpreterProtocolError, "channels"):
            AudioMetadata().update({"channels": 3})

    def test_allow_web_audio_and_stereo(self):
        meta = AudioMetadata()
        meta.update({"sample_rate": 48000, "channels": 2})
        self.assertEqual((meta.sample_rate, meta.channels), (48000, 2))


class AudioProtocolFloodTests(unittest.IsolatedAsyncioTestCase):
    async def test_flood_rejected_before_adapter(self):
        class Adapter:
            def __init__(self):
                self.frames = []
            async def push_audio(self, **kwargs):
                self.frames.append(kwargs)
        clock = FakeClock()
        adapter = Adapter()
        protocol = InterpreterWebSocketProtocol(adapter=adapter)
        state = InterpreterSocketState(
            consultation_id="c1", participant_id="p1",
            role=ParticipantRole.DOCTOR, language="en", connection=object(),
        )
        state.audio_budget = AudioFrameBudget(clock=clock)
        for _ in range(3):
            await protocol.handle_message(state, {"bytes": bytes(96000)})
        with self.assertRaisesRegex(InterpreterProtocolError, "rate exceeded"):
            await protocol.handle_message(state, {"bytes": bytes(96000)})
        self.assertEqual(len(adapter.frames), 3)

    async def test_flood_does_not_affect_another_socket(self):
        class Adapter:
            def __init__(self):
                self.frames = []
            async def push_audio(self, **kwargs):
                self.frames.append(kwargs)
        adapter = Adapter()
        protocol = InterpreterWebSocketProtocol(adapter=adapter)
        clock = FakeClock()
        def state(name):
            s = InterpreterSocketState(
                consultation_id=name, participant_id="p1",
                role=ParticipantRole.DOCTOR, language="en", connection=object(),
            )
            s.audio_budget = AudioFrameBudget(clock=clock)
            return s
        a, b = state("a"), state("b")
        for _ in range(3):
            await protocol.handle_message(a, {"bytes": bytes(96000)})
        with self.assertRaises(InterpreterProtocolError):
            await protocol.handle_message(a, {"bytes": bytes(96000)})
        await protocol.handle_message(b, {"bytes": bytes(96000)})
        self.assertEqual(len(adapter.frames), 4)
