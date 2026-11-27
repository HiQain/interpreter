from __future__ import annotations

import asyncio
import unittest

from interpreter.cancellation import PipelineCancelled
from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import (
    EngineMode,
    SpeechResult,
    VoiceChunk,
    VoiceResult,
)
from interpreter.factory import ProviderCatalog, build_pipeline
from interpreter.orchestrator import (
    InterpreterOrchestrator,
    VoiceChunkEnvelope,
)
from interpreter.pipeline import PipelineResult
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)
from interpreter.session import (
    Participant,
    ParticipantRole,
    SessionRegistry,
    SessionState,
)


def setting(provider):
    return EngineSettings(
        provider=provider,
        mode=EngineMode.LOCAL,
        endpoint=None,
        fallback_provider=None,
        timeout_ms=1000,
    )


def pipeline_settings():
    return InterpreterSettings(
        asr=setting("asr"),
        translation=setting("translation"),
        voice=setting("voice"),
        redis_url="redis://127.0.0.1:6379/0",
        database_url="sqlite:///test.db",
        metrics_enabled=True,
    )


def make_orchestrator(asr=None):
    catalog = ProviderCatalog()
    catalog.register_asr(
        asr or LocalASREngine(
            "asr",
            lambda request: (
                f"speech-from-{request.context.participant_id}"
            ),
        )
    )
    catalog.register_translation(
        LocalTranslationEngine(
            "translation",
            lambda request: (
                f"{request.context.target_language}: {request.text}"
            ),
        )
    )
    catalog.register_voice(
        LocalVoiceEngine(
            "voice",
            lambda request: request.text.encode("utf-8"),
        )
    )

    return InterpreterOrchestrator(
        sessions=SessionRegistry(),
        pipeline=build_pipeline(
            pipeline_settings(),
            catalog=catalog,
        ),
    )


async def create_consultation(orchestrator):
    return await orchestrator.create_session(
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


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_patient_audio_routes_only_to_doctor(self):
        orchestrator = make_orchestrator()
        await create_consultation(orchestrator)

        envelope = await orchestrator.process_audio(
            session_id="consultation-1",
            speaker_id="patient-1",
            pcm=b"patient-pcm",
            sample_rate=48000,
            trace_id="patient-trace",
        )

        self.assertEqual(envelope.sender_id, "patient-1")
        self.assertEqual(envelope.recipient_id, "doctor-1")
        self.assertEqual(envelope.direction, "patient-to-doctor")
        self.assertEqual(envelope.sequence, 1)
        self.assertEqual(
            envelope.translated_text,
            "en: speech-from-patient-1",
        )
        self.assertTrue(envelope.deliverable)

    async def test_doctor_audio_routes_only_to_patient(self):
        orchestrator = make_orchestrator()
        await create_consultation(orchestrator)

        envelope = await orchestrator.process_audio(
            session_id="consultation-1",
            speaker_id="doctor-1",
            pcm=b"doctor-pcm",
            sample_rate=48000,
        )

        self.assertEqual(envelope.sender_id, "doctor-1")
        self.assertEqual(envelope.recipient_id, "patient-1")
        self.assertEqual(envelope.direction, "doctor-to-patient")
        self.assertEqual(
            envelope.translated_text,
            "ur: speech-from-doctor-1",
        )

    async def test_direction_sequences_remain_independent(self):
        orchestrator = make_orchestrator()
        await create_consultation(orchestrator)

        patient_one = await orchestrator.process_audio(
            session_id="consultation-1",
            speaker_id="patient-1",
            pcm=b"one",
            sample_rate=16000,
        )
        doctor_one = await orchestrator.process_audio(
            session_id="consultation-1",
            speaker_id="doctor-1",
            pcm=b"two",
            sample_rate=16000,
        )
        patient_two = await orchestrator.process_audio(
            session_id="consultation-1",
            speaker_id="patient-1",
            pcm=b"three",
            sample_rate=16000,
        )

        self.assertEqual(patient_one.sequence, 1)
        self.assertEqual(doctor_one.sequence, 1)
        self.assertEqual(patient_two.sequence, 2)

    async def test_streaming_chunk_uses_session_routing_context(self):
        class StreamingPipeline:
            async def process_audio(
                self,
                request,
                *,
                direction,
                on_voice_chunk=None,
                on_transcript=None,
            ):
                if on_voice_chunk is None:
                    raise AssertionError(
                        "streaming callback was not forwarded"
                    )

                on_voice_chunk(
                    VoiceChunk(
                        provider="voice",
                        audio=b"pcm-one",
                        sample_rate=44100,
                        channels=1,
                        encoding="pcm_s16le",
                        chunk_index=0,
                    )
                )

                return PipelineResult(
                    context=request.context,
                    speech=SpeechResult(
                        provider="asr",
                        elapsed_ms=1,
                        text="hello",
                    ),
                    translation=None,
                    voice=VoiceResult(
                        provider="voice",
                        elapsed_ms=1,
                        audio=b"final-wav",
                        sample_rate=44100,
                        encoding="wav",
                    ),
                    total_elapsed_ms=2,
                    stage_elapsed_ms={
                        "asr": 1,
                        "translation": 0,
                        "voice": 1,
                    },
                )

            def cancel(self, **kwargs):
                return False

        orchestrator = InterpreterOrchestrator(
            sessions=SessionRegistry(),
            pipeline=StreamingPipeline(),
        )
        await create_consultation(orchestrator)

        emitted = []

        await orchestrator.process_audio(
            session_id="consultation-1",
            speaker_id="patient-1",
            pcm=b"audio",
            sample_rate=16000,
            trace_id="stream-trace",
            on_voice_chunk=emitted.append,
        )

        self.assertEqual(len(emitted), 1)

        chunk_envelope = emitted[0]

        self.assertIsInstance(
            chunk_envelope,
            VoiceChunkEnvelope,
        )
        self.assertEqual(
            chunk_envelope.session_id,
            "consultation-1",
        )
        self.assertEqual(
            chunk_envelope.sender_id,
            "patient-1",
        )
        self.assertEqual(
            chunk_envelope.recipient_id,
            "doctor-1",
        )
        self.assertEqual(
            chunk_envelope.direction,
            "patient-to-doctor",
        )
        self.assertEqual(chunk_envelope.sequence, 1)
        self.assertEqual(
            chunk_envelope.trace_id,
            "stream-trace",
        )
        self.assertEqual(
            chunk_envelope.chunk.audio,
            b"pcm-one",
        )

    async def test_end_session_cancels_running_pipeline(self):
        class BlockingASR:
            provider_name = "asr"

            def __init__(self):
                self.started = asyncio.Event()
                self.release = asyncio.Event()

            async def recognize(self, request):
                self.started.set()
                await self.release.wait()
                return SpeechResult(
                    provider="asr",
                    elapsed_ms=1,
                    text="late speech",
                )

        blocking = BlockingASR()
        orchestrator = make_orchestrator(asr=blocking)
        session = await create_consultation(orchestrator)

        active = asyncio.create_task(
            orchestrator.process_audio(
                session_id="consultation-1",
                speaker_id="patient-1",
                pcm=b"audio",
                sample_rate=16000,
            )
        )
        await blocking.started.wait()

        ended = await orchestrator.end_session("consultation-1")

        with self.assertRaises(PipelineCancelled):
            await active

        self.assertEqual(ended.state, SessionState.ENDED)
        self.assertEqual(session.state, SessionState.ENDED)


if __name__ == "__main__":
    unittest.main()
