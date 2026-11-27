from __future__ import annotations

import base64
import unittest

from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import EngineMode
from interpreter.events import (
    EventDelivery,
    EventType,
    StreamName,
)
from interpreter.factory import ProviderCatalog
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)
from interpreter.runtime import (
    RuntimeOptions,
    build_runtime,
)
from interpreter.segmentation import SegmentationConfig
from interpreter.session import Participant, ParticipantRole


SAMPLE_RATE = 1000
FRAME_MS = 100


def frame(amplitude):
    sample = int(amplitude).to_bytes(
        2,
        byteorder="little",
        signed=True,
    )
    return sample * FRAME_MS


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


def catalog():
    result = ProviderCatalog()
    result.register_asr(
        LocalASREngine(
            "asr",
            lambda request: (
                f"speech-{request.context.participant_id}"
            ),
        )
    )
    result.register_translation(
        LocalTranslationEngine(
            "translation",
            lambda request: (
                f"{request.context.target_language}:"
                f"{request.text}"
            ),
        )
    )
    result.register_voice(
        LocalVoiceEngine(
            "voice",
            lambda request: request.text.encode("utf-8"),
        )
    )
    return result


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
        self.acked.append(delivery.message_id)

    async def fail(self, delivery, error):
        self.failed.append((delivery.message_id, error))


async def make_runtime():
    transport = LoopbackTransport()
    runtime = build_runtime(
        settings=settings(),
        catalog=catalog(),
        transport=transport,
        options=RuntimeOptions(block_ms=0),
        segmentation=SegmentationConfig(
            absolute_start_rms=0.02,
            absolute_stop_rms=0.01,
            start_noise_multiplier=2.0,
            stop_noise_multiplier=1.2,
            initial_noise_floor=0.002,
            pre_roll_ms=0,
            hangover_ms=200,
            minimum_speech_ms=200,
            maximum_utterance_ms=1000,
        ),
    )

    await runtime.orchestrator.create_session(
        session_id="consultation-1",
        patient=Participant(
            participant_id="patient-1",
            role=ParticipantRole.PATIENT,
            language="ur",
        ),
        doctor=Participant(
            participant_id="doctor-1",
            role=ParticipantRole.DOCTOR,
            language="en",
        ),
    )
    return runtime, transport


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_components_share_one_session_registry(self):
        runtime, _transport = await make_runtime()

        self.assertIs(
            runtime.ingress.sessions,
            runtime.sessions,
        )
        self.assertIs(
            runtime.orchestrator.sessions,
            runtime.sessions,
        )
        self.assertIs(
            runtime.worker.handler,
            runtime.handler,
        )

    async def test_patient_frames_reach_doctor_voice_queue(self):
        runtime, transport = await make_runtime()

        for amplitude in (3000, 3000, 0, 0):
            await runtime.ingress.push_frame(
                session_id="consultation-1",
                speaker_id="patient-1",
                pcm=frame(amplitude),
                sample_rate=SAMPLE_RATE,
            )

        result = await runtime.worker.run_once()

        self.assertEqual(result.succeeded, 1)
        self.assertEqual(transport.failed, [])

        voice_queue = transport.queues[
            StreamName.VOICE_OUTPUT
        ]
        # A turn now also publishes captions, so select the voice.
        voices = [
            event for _id, event in voice_queue
            if event.event_type is EventType.VOICE_READY
        ]
        self.assertEqual(len(voices), 1)

        voice = voices[0]
        self.assertEqual(voice.recipient_id, "doctor-1")
        self.assertEqual(
            base64.b64decode(
                voice.payload["audio_b64"]
            ),
            b"en:speech-patient-1",
        )

    async def test_doctor_frames_reach_patient_voice_queue(self):
        runtime, transport = await make_runtime()

        for amplitude in (3000, 3000, 0, 0):
            await runtime.ingress.push_frame(
                session_id="consultation-1",
                speaker_id="doctor-1",
                pcm=frame(amplitude),
                sample_rate=SAMPLE_RATE,
            )

        await runtime.worker.run_once()

        # A turn now also publishes captions, so select the voice.
        voice = next(
            event
            for _id, event in transport.queues[
                StreamName.VOICE_OUTPUT
            ]
            if event.event_type is EventType.VOICE_READY
        )
        self.assertEqual(voice.recipient_id, "patient-1")
        self.assertEqual(
            voice.direction,
            "doctor-to-patient",
        )
        self.assertEqual(
            base64.b64decode(
                voice.payload["audio_b64"]
            ),
            b"ur:speech-doctor-1",
        )

    async def test_runtime_propagates_voice_streaming_option(self):
        transport = LoopbackTransport()

        runtime = build_runtime(
            settings=settings(),
            catalog=catalog(),
            transport=transport,
            options=RuntimeOptions(
                block_ms=0,
                voice_streaming_enabled=True,
            ),
        )

        self.assertTrue(
            runtime.handler.voice_streaming_enabled
        )

    async def test_invalid_runtime_options_are_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "consumer_name",
        ):
            RuntimeOptions(consumer_name="   ")


if __name__ == "__main__":
    unittest.main()


class RuntimeRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_runtime_passes_translation_route_selector(self):
        from interpreter.model_registry import (
            LanguagePairRoute,
            ModelDescriptor,
            ModelRegistry,
            ModelTask,
            TranslationRouteSelector,
        )

        test_catalog = catalog()

        test_catalog.register_translation(
            LocalTranslationEngine(
                "routed-translation",
                lambda request: "routed",
            )
        )

        registry = ModelRegistry()
        registry.register(
            ModelDescriptor(
                model_id="routed-model",
                model_name="Routed Model",
                provider="routed-translation",
                model_version="test",
                task=ModelTask.TRANSLATION,
            )
        )
        registry.register_translation_route(
            LanguagePairRoute(
                source_language="ur",
                target_language="en",
                primary="routed-model",
            )
        )

        selector = TranslationRouteSelector(registry)
        transport = LoopbackTransport()

        runtime = build_runtime(
            settings=settings(),
            catalog=test_catalog,
            transport=transport,
            options=RuntimeOptions(block_ms=0),
            translation_route_selector=selector,
        )

        self.assertIs(
            runtime.orchestrator.pipeline.translation_route_selector,
            selector,
        )
        self.assertEqual(
            runtime.orchestrator.pipeline.translation_router.get(
                "routed-translation"
            ).provider_name,
            "routed-translation",
        )

    async def test_runtime_forwards_production_translation_routing_mode(self):
        runtime = build_runtime(
            settings=settings(),
            catalog=catalog(),
            transport=LoopbackTransport(),
            options=RuntimeOptions(block_ms=0),
            translation_routing_mode="production",
        )

        self.assertEqual(
            runtime.orchestrator.pipeline.translation_routing_mode,
            "production",
        )
