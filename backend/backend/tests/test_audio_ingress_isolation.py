from __future__ import annotations

import asyncio
import math
import struct
import unittest
from types import SimpleNamespace

from interpreter.ingress import AudioIngressController
from interpreter.segmentation import AdaptiveEnergySegmenter


class RmsOptimizationTests(unittest.TestCase):
    def test_silence(self):
        self.assertEqual(
            AdaptiveEnergySegmenter._rms_pcm16(bytes(2048)), 0.0,
        )

    def test_signed_pcm_samples(self):
        values = [-32768, -12000, 0, 12000, 32767]
        audio = struct.pack("<5h", *values)
        expected = math.sqrt(
            sum(x * x for x in values) / len(values)
        ) / 32768.0
        self.assertAlmostEqual(
            AdaptiveEnergySegmenter._rms_pcm16(audio),
            expected,
            places=12,
        )


class FakeSessions:
    async def get(self, session_id):
        return SimpleNamespace(
            direction_for=lambda speaker_id: "en-to-ur"
        )


class FakeSegmenter:
    def push(self, *, key, pcm, sample_rate, channels):
        return [SimpleNamespace(key=key)]


class SessionLockTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.controller = AudioIngressController(
            sessions=FakeSessions(),
            segmenter=FakeSegmenter(),
            transport=object(),
        )

    async def test_other_consultation_not_blocked_by_publish(self):
        started = asyncio.Event()
        release = asyncio.Event()
        published = []

        async def fake_publish(segment, *, metadata):
            sid = segment.key.session_id
            published.append(sid)
            if sid == "consultation-a":
                started.set()
                await release.wait()
            return sid

        self.controller._publish_segment = fake_publish

        async def push(sid):
            return await self.controller.push_frame(
                session_id=sid,
                speaker_id="doctor-1",
                pcm=bytes(2048),
                sample_rate=48000,
                channels=1,
            )

        first = asyncio.create_task(push("consultation-a"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            second = await asyncio.wait_for(
                push("consultation-b"), timeout=2,
            )
            self.assertEqual(
                second.published_event_ids, ("consultation-b",),
            )
        finally:
            release.set()
            await first
        self.assertEqual(
            published, ["consultation-a", "consultation-b"],
        )

    async def test_same_consultation_is_serialized(self):
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def fake_publish(segment, *, metadata):
            calls.append("started")
            if len(calls) == 1:
                started.set()
                await release.wait()
            return "event-1"

        self.controller._publish_segment = fake_publish

        async def push():
            return await self.controller.push_frame(
                session_id="consultation-a",
                speaker_id="doctor-1",
                pcm=bytes(2048),
                sample_rate=48000,
                channels=1,
            )

        first = asyncio.create_task(push())
        second = None
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            second = asyncio.create_task(push())
            await asyncio.sleep(0)
            self.assertEqual(calls, ["started"])
            self.assertFalse(second.done())
        finally:
            release.set()
            await first
            if second is not None:
                await second
        self.assertEqual(calls, ["started", "started"])
