from __future__ import annotations

import asyncio
import base64
import time
import unittest

from interpreter.config import EngineSettings, InterpreterSettings
from interpreter.contracts import (
    EngineMode,
    VoiceChunk,
    VoiceResult,
)
from interpreter.events import (
    EventType,
    InterpreterEvent,
    StreamName,
)
from interpreter.factory import ProviderCatalog, build_pipeline
from interpreter.handlers import (
    InvalidAudioEvent,
    PipelineEventHandler,
)
from interpreter.orchestrator import InterpreterOrchestrator
from interpreter.providers import (
    LocalASREngine,
    LocalTranslationEngine,
    LocalVoiceEngine,
)
from interpreter.session import (
    Participant,
    ParticipantRole,
    SessionRegistry,
)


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


class RecordingTransport:
    def __init__(self, *, fail_publish=False):
        self.published = []
        self.fail_publish = fail_publish

    async def publish(self, stream, event):
        if self.fail_publish:
            raise RuntimeError("Redis unavailable")
        self.published.append((stream, event))
        return "1-0"


async def build_handler(
    *,
    asr_text="mera naam Shoaib hai",
    transport=None,
    voice=None,
    voice_streaming_enabled=False,
):
    catalog = ProviderCatalog()
    catalog.register_asr(
        LocalASREngine("asr", lambda request: asr_text)
    )
    catalog.register_translation(
        LocalTranslationEngine(
            "translation",
            lambda request: "My name is Shoaib",
        )
    )
    catalog.register_voice(
        voice
        or LocalVoiceEngine(
            "voice",
            lambda request: b"generated-wav",
        )
    )

    orchestrator = InterpreterOrchestrator(
        sessions=SessionRegistry(),
        pipeline=build_pipeline(
            settings(),
            catalog=catalog,
        ),
    )
    await orchestrator.create_session(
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

    chosen_transport = transport or RecordingTransport()
    return (
        PipelineEventHandler(
            orchestrator=orchestrator,
            transport=chosen_transport,
            voice_streaming_enabled=voice_streaming_enabled,
        ),
        chosen_transport,
    )


def audio_event(**changes):
    values = {
        "event_id": "input-1",
        "event_type": EventType.AUDIO_RECEIVED,
        "session_id": "consultation-1",
        "sender_id": "patient-1",
        "recipient_id": "doctor-1",
        "direction": "patient-to-doctor",
        "sequence": 1,
        "trace_id": "trace-1",
        "payload": {
            "audio_b64": base64.b64encode(
                b"pcm-audio"
            ).decode("ascii"),
            "sample_rate": 48000,
            "channels": 1,
            "encoding": "pcm_s16le",
        },
    }
    values.update(changes)
    return InterpreterEvent(**values)


class PipelineHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcript_and_voice_use_original_clinical_timestamp(self):
        from interpreter.orchestrator import TranscriptEnvelope, VoiceChunkEnvelope
        handler, transport = await build_handler()
        origin = time.time() - 30.0
        input_event = audio_event(created_at=origin)

        # Non-streaming voice is produced by the main handler.
        await handler(input_event)
        voices = [ev for stream, ev in transport.published
                  if stream is StreamName.VOICE_OUTPUT
                  and ev.event_type is EventType.VOICE_READY]
        self.assertEqual(len(voices), 1)

        # Transcripts are scheduled by a separate async callback in the
        # orchestrator. Exercise its event constructor deterministically;
        # a callback's scheduling order is NOT an event-retention guarantee.
        transcript = TranscriptEnvelope(
            session_id=input_event.session_id,
            sender_id=input_event.sender_id,
            recipient_id=input_event.recipient_id,
            direction=input_event.direction,
            sequence=input_event.sequence,
            trace_id=input_event.trace_id,
            source_language="ur", target_language="en",
            source_text="synthetic source", translated_text="synthetic translation",
        )
        await handler._publish_transcript(input_event, transcript)

        chunk = VoiceChunkEnvelope(
            session_id=input_event.session_id,
            sender_id=input_event.sender_id,
            recipient_id=input_event.recipient_id,
            direction=input_event.direction,
            sequence=input_event.sequence,
            trace_id=input_event.trace_id,
            chunk=VoiceChunk(provider="synthetic", audio=b"synthetic-audio", sample_rate=22050),
        )
        await handler._publish_voice_chunk(input_event, chunk)

        produced = [ev for stream, ev in transport.published
                    if stream is StreamName.VOICE_OUTPUT and ev.event_type in {
                        EventType.VOICE_READY, EventType.TRANSCRIPT, EventType.VOICE_CHUNK
                    }]
        for kind in (EventType.VOICE_READY, EventType.TRANSCRIPT, EventType.VOICE_CHUNK):
            self.assertTrue(any(ev.event_type is kind for ev in produced))
        for ev in produced:
            self.assertEqual(ev.created_at, origin)
            self.assertEqual(ev.payload["input_event_id"], input_event.event_id)

    async def test_expired_input_emits_failure_without_asr(self):
        from unittest.mock import patch
        handler, transport = await build_handler()
        old = audio_event(created_at=time.time() - 600)
        with patch.object(
            handler.orchestrator, "process_audio",
            side_effect=AssertionError("expired audio reached ASR"),
        ) as process:
            await handler(old)
        process.assert_not_awaited()
        self.assertEqual(len(transport.published), 1)
        stream, failure = transport.published[0]
        self.assertEqual(stream, StreamName.VOICE_OUTPUT)
        self.assertEqual(failure.event_type, EventType.PIPELINE_FAILED)
        self.assertEqual(failure.payload["code"], "clinical_input_expired")
        self.assertEqual(failure.payload["input_event_id"], old.event_id)
        self.assertNotIn("audio_b64", failure.payload)

    async def test_expired_input_notification_failure_propagates(self):
        handler, _ = await build_handler(
            transport=RecordingTransport(fail_publish=True)
        )
        with self.assertRaisesRegex(RuntimeError, "Redis unavailable"):
            await handler(audio_event(created_at=time.time() - 600))

    async def test_output_preserves_preallocated_input_sequence(self):
        handler, transport = await build_handler()
        sessions = handler.orchestrator.sessions

        context, direction = await sessions.next_context(
            session_id="consultation-1",
            speaker_id="patient-1",
        )
        event = audio_event(
            sequence=context.sequence,
            trace_id=context.trace_id,
            direction=direction,
        )

        await handler(event)

        # A turn now also publishes captions, so select the voice.
        outputs = [
            published
            for _stream, published in transport.published
            if published.event_type is EventType.VOICE_READY
        ]
        self.assertEqual(len(outputs), 1)
        output = outputs[0]
        self.assertEqual(
            output.sequence,
            event.sequence,
            "Processing must preserve the ingress-assigned sequence",
        )
        self.assertEqual(output.trace_id, event.trace_id)
        self.assertEqual(output.session_id, event.session_id)
        self.assertEqual(output.sender_id, event.sender_id)
        self.assertEqual(output.recipient_id, event.recipient_id)
        self.assertEqual(output.direction, event.direction)
        self.assertEqual(output.payload["input_event_id"], event.event_id)

        session = await sessions.get("consultation-1")
        self.assertEqual(
            session.direction_sequences[direction],
            event.sequence,
            "Processing must not allocate another sequence",
        )

    async def test_retry_preserves_sequence_without_advancing_session_counter(self):
        transport = RecordingTransport(fail_publish=True)
        handler, _ = await build_handler(transport=transport)
        sessions = handler.orchestrator.sessions
        context, direction = await sessions.next_context(
            session_id="consultation-1",
            speaker_id="patient-1",
        )
        event = audio_event(
            sequence=context.sequence,
            trace_id=context.trace_id,
            direction=direction,
        )

        with self.assertRaisesRegex(RuntimeError, "Redis unavailable"):
            await handler(event)

        # A newer utterance can be allocated before the older retry runs.
        newer, _ = await sessions.next_context(
            session_id="consultation-1",
            speaker_id="patient-1",
        )
        transport.fail_publish = False
        await handler(event.retried())

        self.assertEqual(len(transport.published), 1)
        output = transport.published[0][1]
        self.assertEqual(output.sequence, event.sequence)
        self.assertEqual(output.trace_id, event.trace_id)
        self.assertEqual(output.payload["input_event_id"], event.event_id)

        session = await sessions.get("consultation-1")
        self.assertEqual(
            session.direction_sequences[direction],
            newer.sequence,
            "Retry must neither increment nor rewind the sequence counter",
        )

    async def test_persisted_context_survives_session_disconnect(self):
        handler, transport = await build_handler()

        event = audio_event(
            payload={
                **dict(audio_event().payload),
                "request_context": {
                    "source_language": "ur",
                    "target_language": "en",
                    "metadata": {
                        "speaker_role": "patient",
                        "recipient_id": "doctor-1",
                        "recipient_role": "doctor",
                    },
                },
            },
        )

        await handler.orchestrator.disconnect(
            session_id="consultation-1",
            participant_id="patient-1",
        )
        ended = await handler.orchestrator.disconnect(
            session_id="consultation-1",
            participant_id="doctor-1",
        )
        self.assertTrue(ended)

        await handler(event)

        # A turn now also publishes captions, so select the voice.
        outputs = [
            published
            for _stream, published in transport.published
            if published.event_type is EventType.VOICE_READY
        ]
        self.assertEqual(len(outputs), 1)
        output = outputs[0]
        self.assertEqual(output.session_id, event.session_id)
        self.assertEqual(output.sender_id, event.sender_id)
        self.assertEqual(output.recipient_id, event.recipient_id)
        self.assertEqual(output.direction, event.direction)
        self.assertEqual(output.sequence, event.sequence)
        self.assertEqual(
            output.payload["translated_text"],
            "My name is Shoaib",
        )
        self.assertEqual(
            output.payload["input_event_id"],
            event.event_id,
        )

    async def test_failure_after_published_audio_is_not_retryable(self):
        published_audio = asyncio.Event()

        class ObservedTransport(RecordingTransport):
            async def publish(self, stream, event):
                result = await super().publish(stream, event)
                if (
                    event.event_type is EventType.VOICE_CHUNK
                    and event.payload.get("audio_b64")
                ):
                    published_audio.set()
                return result

        class FailingStreamingVoice:
            provider_name = "voice"

            async def synthesize(self, request):
                raise AssertionError("Streaming path required")

            async def synthesize_streaming(self, request, emit_chunk):
                await asyncio.to_thread(
                    emit_chunk,
                    VoiceChunk(
                        provider="voice",
                        audio=bytes([1, 0, 2, 0]),
                        sample_rate=24000,
                        channels=1,
                        encoding="pcm_s16le",
                        chunk_index=0,
                    ),
                )
                await asyncio.wait_for(published_audio.wait(), timeout=2)
                raise RuntimeError("TTS failed after first published chunk")

            async def health(self):
                raise NotImplementedError

        transport = ObservedTransport()
        handler, _ = await build_handler(
            transport=transport,
            voice=FailingStreamingVoice(),
            voice_streaming_enabled=True,
        )

        caught = None
        try:
            await handler(audio_event())
        except Exception as error:
            caught = error

        self.assertTrue(published_audio.is_set())
        self.assertIsNotNone(caught, "Partial-stream failure must be reported")
        self.assertIs(
            getattr(caught, "retryable", True),
            False,
            "Published speech must not trigger automatic input replay",
        )
        audio_outputs = [
            event for _, event in transport.published
            if event.event_type is EventType.VOICE_CHUNK
            and event.payload.get("audio_b64")
        ]
        self.assertEqual(len(audio_outputs), 1)

    async def test_worker_does_not_replay_input_after_partial_stream_failure(self):
        from unittest.mock import patch
        from interpreter.orchestrator import VoiceChunkEnvelope
        from interpreter.transports import RedisStreamTransport
        from interpreter.worker import ReliableEventWorker
        from tests.test_redis_transport import FakeRedis

        published = asyncio.Event()
        client = FakeRedis()

        class ObservedTransport(RedisStreamTransport):
            async def publish(self, stream, event):
                result = await super().publish(stream, event)
                if event.event_type is EventType.VOICE_CHUNK:
                    published.set()
                return result

        transport = ObservedTransport(client, stream_prefix="partial-test")
        handler, _ = await build_handler(
            transport=transport,
            voice_streaming_enabled=True,
        )
        event = audio_event()

        async def partial_failure(**kwargs):
            envelope = VoiceChunkEnvelope(
                session_id=event.session_id,
                sender_id=event.sender_id,
                recipient_id=event.recipient_id,
                direction=event.direction,
                sequence=event.sequence,
                trace_id=event.trace_id,
                chunk=VoiceChunk(
                    provider="voice",
                    audio=bytes([1, 0]),
                    sample_rate=24000,
                    channels=1,
                    encoding="pcm_s16le",
                    chunk_index=0,
                ),
            )
            await asyncio.to_thread(kwargs["on_voice_chunk"], envelope)
            await asyncio.wait_for(published.wait(), timeout=2)
            raise RuntimeError("TTS failed after publication")

        worker = ReliableEventWorker(
            transport=transport,
            input_stream=StreamName.AUDIO_INPUT,
            consumer_group="pipeline",
            consumer_name="pipeline-1",
            handler=handler,
            block_ms=1,
        )
        await transport.publish(StreamName.AUDIO_INPUT, event)

        with patch.object(
            handler.orchestrator, "process_audio", side_effect=partial_failure
        ) as process:
            first = await worker.run_once()
            second = await worker.run_once()
            self.assertEqual(process.await_count, 1)

        self.assertEqual(first.failed, 1)
        self.assertEqual(first.succeeded, 0)
        self.assertEqual(second.received, 0)
        dead = client.messages.get("partial-test:interpreter.dead-letter", [])
        self.assertEqual(len(dead), 1)
        recorded = InterpreterEvent.from_json(dead[0][1]["data"])
        self.assertEqual(recorded.event_id, "redacted")
        self.assertEqual(recorded.session_id, "redacted")
        self.assertEqual(recorded.sender_id, "redacted")
        self.assertIsNone(recorded.recipient_id)
        self.assertEqual(
            recorded.payload,
            {"error_type": "PartialStreamFailure"},
        )
        self.assertEqual(len(client.acknowledged), 1)
        outputs = client.messages.get("partial-test:interpreter.voice.output", [])
        self.assertEqual(
            len(outputs), 2,
            "Partial audio must be followed by a failure notification",
        )
        audio_output, failure = [
            InterpreterEvent.from_json(fields["data"])
            for _, fields in outputs
        ]
        self.assertEqual(audio_output.event_type, EventType.VOICE_CHUNK)
        self.assertFalse(audio_output.payload["is_final"])
        self.assertEqual(failure.event_type, EventType.PIPELINE_FAILED)
        self.assertEqual(failure.session_id, event.session_id)
        self.assertEqual(failure.sender_id, event.sender_id)
        self.assertEqual(failure.recipient_id, event.recipient_id)
        self.assertEqual(failure.direction, event.direction)
        self.assertEqual(failure.sequence, event.sequence)
        self.assertEqual(failure.trace_id, event.trace_id)
        self.assertEqual(failure.payload["input_event_id"], event.event_id)
        self.assertEqual(failure.payload["code"], "voice_stream_incomplete")
        self.assertEqual(
            failure.payload["detail"],
            "Translated speech was interrupted.",
        )
        self.assertIs(failure.payload["retryable"], False)
        self.assertNotIn("audio_b64", failure.payload)
        self.assertNotIn("TTS failed after publication", failure.to_json())

    async def test_notification_publish_failure_does_not_replay_partial_audio(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from interpreter.orchestrator import VoiceChunkEnvelope
        from interpreter.transports import RedisStreamTransport
        from interpreter.worker import ReliableEventWorker
        from tests.test_redis_transport import FakeRedis

        published_audio = asyncio.Event()
        notification_attempts = []
        client = FakeRedis()

        class NotificationFailingTransport(RedisStreamTransport):
            async def publish(self, stream, event):
                if event.event_type is EventType.PIPELINE_FAILED:
                    notification_attempts.append(event)
                    raise ConnectionError("notification publish unavailable")
                result = await super().publish(stream, event)
                if event.event_type is EventType.VOICE_CHUNK:
                    published_audio.set()
                return result

        transport = NotificationFailingTransport(
            client, stream_prefix="notification-failure-test",
        )
        event = audio_event()

        async def partial_failure(**kwargs):
            envelope = VoiceChunkEnvelope(
                session_id=event.session_id,
                sender_id=event.sender_id,
                recipient_id=event.recipient_id,
                direction=event.direction,
                sequence=event.sequence,
                trace_id=event.trace_id,
                chunk=VoiceChunk(
                    provider="voice",
                    audio=bytes([1, 0]),
                    sample_rate=24000,
                    channels=1,
                    encoding="pcm_s16le",
                    chunk_index=0,
                ),
            )
            await asyncio.to_thread(kwargs["on_voice_chunk"], envelope)
            await asyncio.wait_for(published_audio.wait(), timeout=2)
            raise RuntimeError("TTS interrupted")

        process = AsyncMock(side_effect=partial_failure)
        handler = PipelineEventHandler(
            orchestrator=SimpleNamespace(process_audio=process),
            transport=transport,
            voice_streaming_enabled=True,
        )
        worker = ReliableEventWorker(
            transport=transport,
            input_stream=StreamName.AUDIO_INPUT,
            consumer_group="pipeline",
            consumer_name="pipeline-1",
            handler=handler,
            block_ms=1,
        )
        await transport.publish(StreamName.AUDIO_INPUT, event)

        first = await worker.run_once()
        second = await worker.run_once()

        self.assertEqual(first.failed, 1)
        self.assertEqual(first.succeeded, 0)
        self.assertEqual(second.received, 0)
        process.assert_awaited_once()
        self.assertTrue(published_audio.is_set())
        self.assertEqual(len(notification_attempts), 1)

        outputs = client.messages.get(
            "notification-failure-test:interpreter.voice.output", [],
        )
        self.assertEqual(len(outputs), 1, "Partial audio must not replay")
        audio = InterpreterEvent.from_json(outputs[0][1]["data"])
        self.assertEqual(audio.event_type, EventType.VOICE_CHUNK)
        self.assertFalse(audio.payload["is_final"])

        dead = client.messages.get(
            "notification-failure-test:interpreter.dead-letter", [],
        )
        self.assertEqual(len(dead), 1)
        recorded = InterpreterEvent.from_json(dead[0][1]["data"])
        self.assertEqual(recorded.event_id, "redacted")
        self.assertEqual(recorded.session_id, "redacted")
        self.assertEqual(recorded.sender_id, "redacted")
        self.assertIsNone(recorded.recipient_id)
        self.assertEqual(
            recorded.payload,
            {"error_type": "PartialStreamFailure"},
        )
        self.assertEqual(len(client.acknowledged), 1)

    async def test_audio_event_publishes_remote_voice(self):
        handler, transport = await build_handler()

        await handler(audio_event())

        self.assertEqual(len(transport.published), 1)
        stream, output = transport.published[0]

        self.assertEqual(stream, StreamName.VOICE_OUTPUT)
        self.assertEqual(output.event_type, EventType.VOICE_READY)
        self.assertEqual(output.sender_id, "patient-1")
        self.assertEqual(output.recipient_id, "doctor-1")
        self.assertEqual(
            output.direction,
            "patient-to-doctor",
        )
        self.assertEqual(
            base64.b64decode(output.payload["audio_b64"]),
            b"generated-wav",
        )
        self.assertEqual(
            output.payload["translated_text"],
            "My name is Shoaib",
        )

    async def test_streaming_voice_publishes_chunk_without_duplicate_ready(self):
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
                chunk = VoiceChunk(
                    provider="voice",
                    audio=b"stream-pcm",
                    sample_rate=44100,
                    channels=1,
                    encoding="pcm_s16le",
                    chunk_index=0,
                )

                await asyncio.to_thread(
                    emit_chunk,
                    chunk,
                )

                return VoiceResult(
                    provider="voice",
                    elapsed_ms=5,
                    audio=b"final-wav",
                    sample_rate=44100,
                    channels=1,
                    encoding="wav",
                    duration_ms=100,
                )

            async def health(self):
                raise NotImplementedError

        handler, transport = await build_handler(
            voice=ThreadedStreamingVoice(),
            voice_streaming_enabled=True,
        )

        await handler(audio_event())

        events = [
            output
            for _stream, output in transport.published
        ]

        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(
            events[0].event_type,
            EventType.VOICE_CHUNK,
        )
        self.assertEqual(
            base64.b64decode(
                events[0].payload["audio_b64"]
            ),
            b"stream-pcm",
        )
        self.assertEqual(
            events[0].payload["chunk_index"],
            0,
        )
        self.assertFalse(
            events[0].payload["is_final"]
        )
        self.assertFalse(
            any(
                output.event_type is EventType.VOICE_READY
                for output in events
            )
        )

    async def test_streaming_voice_emits_final_chunk_marker(self):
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
                chunk = VoiceChunk(
                    provider="voice",
                    audio=b"stream-pcm",
                    sample_rate=44100,
                    channels=1,
                    encoding="pcm_s16le",
                    chunk_index=0,
                )

                await asyncio.to_thread(
                    emit_chunk,
                    chunk,
                )

                return VoiceResult(
                    provider="voice",
                    elapsed_ms=5,
                    audio=b"final-wav",
                    sample_rate=44100,
                    channels=1,
                    encoding="wav",
                    duration_ms=100,
                )

            async def health(self):
                raise NotImplementedError

        handler, transport = await build_handler(
            voice=ThreadedStreamingVoice(),
            voice_streaming_enabled=True,
        )

        await handler(audio_event())

        events = [
            output
            for _stream, output in transport.published
        ]

        self.assertEqual(len(events), 2)

        first, final = events

        self.assertEqual(
            first.event_type,
            EventType.VOICE_CHUNK,
        )
        self.assertFalse(first.payload["is_final"])

        self.assertEqual(
            final.event_type,
            EventType.VOICE_CHUNK,
        )
        self.assertTrue(final.payload["is_final"])
        self.assertEqual(
            base64.b64decode(final.payload["audio_b64"]),
            b"",
        )
        self.assertEqual(final.payload["chunk_index"], 1)

        self.assertFalse(
            any(
                output.event_type is EventType.VOICE_READY
                for output in events
            )
        )

    async def test_non_audio_event_is_rejected(self):
        handler, _transport = await build_handler()

        with self.assertRaisesRegex(
            InvalidAudioEvent,
            "Expected audio.received",
        ):
            await handler(
                audio_event(
                    event_type=EventType.SESSION_CREATED
                )
            )

    async def test_invalid_base64_is_rejected(self):
        handler, _transport = await build_handler()
        malformed = audio_event(
            payload={
                "audio_b64": "not valid ***",
                "sample_rate": 48000,
                "channels": 1,
            }
        )

        with self.assertRaisesRegex(
            InvalidAudioEvent,
            "not valid base64",
        ):
            await handler(malformed)

    async def test_empty_asr_does_not_publish_voice(self):
        handler, transport = await build_handler(
            asr_text="   "
        )

        await handler(audio_event())

        self.assertEqual(transport.published, [])

    async def test_publish_failure_propagates_for_retry(self):
        transport = RecordingTransport(fail_publish=True)
        handler, _ = await build_handler(
            transport=transport
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Redis unavailable",
        ):
            await handler(audio_event())


if __name__ == "__main__":
    unittest.main()
