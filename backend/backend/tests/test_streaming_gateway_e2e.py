from __future__ import annotations

import asyncio
import base64
import unittest

from gateway.interpreter_adapter import InterpreterGatewayAdapter
from gateway.interpreter_output import GatewayVoiceWorker
from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import (
    EngineMode,
    VoiceChunk,
    VoiceResult,
)
from interpreter.events import (
    EventDelivery,
    EventType,
    InterpreterEvent,
    StreamName,
)
from interpreter.factory import ProviderCatalog
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
)
from interpreter.runtime import RuntimeOptions, build_runtime
from interpreter.session import ParticipantRole


class LoopbackTransport:
    def __init__(self):
        self.queues = {}
        self.acked = []
        self.failed = []
        self.counter = 0

    async def publish(self, stream, event):
        self.counter += 1
        message_id = f"{self.counter}-0"
        self.queues.setdefault(stream, []).append(
            (message_id, event)
        )
        return message_id

    async def read(
        self,
        *,
        stream,
        group,
        consumer,
        count=10,
        block_ms=1000,
    ):
        queued = self.queues.setdefault(stream, [])
        selected = queued[:count]
        del queued[:count]

        return [
            EventDelivery(
                stream=stream,
                message_id=message_id,
                event=event,
                consumer_group=group,
                consumer_name=consumer,
            )
            for message_id, event in selected
        ]

    async def recover_stale(self, **kwargs):
        return []

    async def acknowledge(self, delivery):
        self.acked.append(delivery)

    async def fail(self, delivery, error):
        self.failed.append((delivery, error))


class FakeSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, message):
        self.messages.append(message)


class ThreadedStreamingVoice:
    provider_name = "voice"

    async def synthesize(self, request):
        raise AssertionError(
            "non-streaming synthesis should not be used"
        )

    async def synthesize_streaming(
        self,
        request,
        emit_chunk,
    ):
        await asyncio.to_thread(
            emit_chunk,
            VoiceChunk(
                provider="voice",
                audio=b"e2e-stream-pcm",
                sample_rate=44100,
                channels=1,
                encoding="pcm_s16le",
                chunk_index=0,
            ),
        )

        return VoiceResult(
            provider="voice",
            elapsed_ms=5,
            audio=b"final-wav-must-not-be-delivered",
            sample_rate=44100,
            channels=1,
            encoding="wav",
            duration_ms=100,
        )

    async def health(self):
        raise NotImplementedError


def setting(provider):
    return EngineSettings(
        provider=provider,
        mode=EngineMode.LOCAL,
        endpoint=None,
        fallback_provider=None,
        timeout_ms=1000,
    )


def settings():
    return InterpreterSettings(
        asr=setting("asr"),
        translation=setting("translation"),
        voice=setting("voice"),
        redis_url="redis://127.0.0.1:6379/0",
        database_url="sqlite:///test.db",
        metrics_enabled=True,
    )


def audio_event():
    return InterpreterEvent(
        event_id="input-e2e-1",
        event_type=EventType.AUDIO_RECEIVED,
        session_id="consultation-1",
        sender_id="patient-1",
        recipient_id="doctor-1",
        direction="patient-to-doctor",
        sequence=1,
        trace_id="trace-e2e-1",
        payload={
            "audio_b64": base64.b64encode(
                b"patient-pcm"
            ).decode("ascii"),
            "sample_rate": 48000,
            "channels": 1,
            "encoding": "pcm_s16le",
        },
    )


class StreamingGatewayE2ETests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_streaming_chunk_reaches_only_recipient_socket(self):
        catalog = ProviderCatalog()
        catalog.register_asr(
            LocalASREngine(
                "asr",
                lambda request: "mera naam Shoaib hai",
            )
        )
        catalog.register_translation(
            LocalTranslationEngine(
                "translation",
                lambda request: "My name is Shoaib",
            )
        )
        catalog.register_voice(
            ThreadedStreamingVoice()
        )

        transport = LoopbackTransport()

        runtime = build_runtime(
            settings=settings(),
            catalog=catalog,
            transport=transport,
            options=RuntimeOptions(
                block_ms=0,
                voice_streaming_enabled=True,
            ),
        )

        adapter = InterpreterGatewayAdapter(
            runtime=runtime
        )

        patient = FakeSocket()
        doctor = FakeSocket()

        await adapter.join(
            authenticated_participant_id="patient-1",
            consultation_id="consultation-1",
            role=ParticipantRole.PATIENT,
            language="ur",
            connection=patient,
        )
        await adapter.join(
            authenticated_participant_id="doctor-1",
            consultation_id="consultation-1",
            role=ParticipantRole.DOCTOR,
            language="en",
            connection=doctor,
        )

        await runtime.handler(audio_event())

        queued = transport.queues[
            StreamName.VOICE_OUTPUT
        ]

        self.assertEqual(len(queued), 2)

        first_queued = queued[0][1]
        final_queued = queued[1][1]

        self.assertEqual(
            first_queued.event_type,
            EventType.VOICE_CHUNK,
        )
        self.assertFalse(
            first_queued.payload["is_final"]
        )

        self.assertEqual(
            final_queued.event_type,
            EventType.VOICE_CHUNK,
        )
        self.assertTrue(
            final_queued.payload["is_final"]
        )

        gateway_worker = GatewayVoiceWorker(
            transport=transport,
            adapter=adapter,
            block_ms=0,
        )

        result = await gateway_worker.run_once()

        self.assertEqual(result.succeeded, 2)
        self.assertEqual(result.failed, 0)
        self.assertEqual(transport.failed, [])

        self.assertEqual(patient.messages, [])
        self.assertEqual(len(doctor.messages), 2)

        first_message = doctor.messages[0]
        final_message = doctor.messages[1]

        self.assertEqual(
            first_message["type"],
            EventType.VOICE_CHUNK.value,
        )
        self.assertEqual(
            first_message["recipient_id"],
            "doctor-1",
        )
        self.assertEqual(
            first_message["direction"],
            "patient-to-doctor",
        )
        self.assertEqual(
            base64.b64decode(
                first_message["audio_b64"]
            ),
            b"e2e-stream-pcm",
        )
        self.assertEqual(
            first_message["chunk_index"],
            0,
        )
        self.assertFalse(
            first_message["is_final"]
        )

        self.assertEqual(
            final_message["type"],
            EventType.VOICE_CHUNK.value,
        )
        self.assertEqual(
            final_message["recipient_id"],
            "doctor-1",
        )
        self.assertEqual(
            final_message["direction"],
            "patient-to-doctor",
        )
        self.assertEqual(
            base64.b64decode(
                final_message["audio_b64"]
            ),
            b"",
        )
        self.assertEqual(
            final_message["chunk_index"],
            1,
        )
        self.assertTrue(
            final_message["is_final"]
        )


if __name__ == "__main__":
    unittest.main()
