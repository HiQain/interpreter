from __future__ import annotations

import unittest
from types import SimpleNamespace

from gateway.interpreter_adapter import (
    InterpreterGatewayAdapter,
    InvalidVoiceEvent,
    StaleConnection,
)
from interpreter.events import (
    EventType,
    InterpreterEvent,
)
from interpreter.session import (
    ParticipantRole,
    SessionRegistry,
)


class FakeSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, message):
        self.messages.append(message)


class FakeOrchestrator:
    def __init__(self, sessions):
        self.sessions = sessions
        self.disconnects = []

    async def create_session(self, **kwargs):
        return await self.sessions.create(**kwargs)

    async def disconnect(self, **kwargs):
        self.disconnects.append(kwargs)
        return await self.sessions.disconnect(**kwargs)


class FakeIngress:
    def __init__(self):
        self.frames = []
        self.flushes = []
        self.resets = []

    async def push_frame(self, **kwargs):
        self.frames.append(kwargs)
        return "accepted"

    async def flush_participant(self, **kwargs):
        self.flushes.append(kwargs)
        return None

    async def reset_participant(self, **kwargs):
        self.resets.append(kwargs)


def voice_event(*, recipient_id="doctor-1"):
    return InterpreterEvent(
        event_type=EventType.VOICE_READY,
        session_id="consultation-1",
        sender_id="patient-1",
        recipient_id=recipient_id,
        direction="patient-to-doctor",
        sequence=1,
        trace_id="trace-1",
        payload={
            "audio_b64": "d2F2",
            "encoding": "wav",
            "sample_rate": 22050,
            "channels": 1,
            "translated_text": "Hello",
        },
    )


class GatewayAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        sessions = SessionRegistry()
        self.ingress = FakeIngress()
        self.orchestrator = FakeOrchestrator(sessions)
        self.runtime = SimpleNamespace(
            sessions=sessions,
            ingress=self.ingress,
            orchestrator=self.orchestrator,
        )
        self.adapter = InterpreterGatewayAdapter(
            runtime=self.runtime
        )
        self.patient = FakeSocket()
        self.doctor = FakeSocket()

    async def join_patient(self, socket=None):
        return await self.adapter.join(
            authenticated_participant_id="patient-1",
            consultation_id="consultation-1",
            role=ParticipantRole.PATIENT,
            language="ur",
            connection=socket or self.patient,
        )

    async def join_doctor(self):
        return await self.adapter.join(
            authenticated_participant_id="doctor-1",
            consultation_id="consultation-1",
            role=ParticipantRole.DOCTOR,
            language="en",
            connection=self.doctor,
        )

    async def ready_consultation(self):
        await self.join_patient()
        await self.join_doctor()

    async def test_terminate_consultation_stops_runtime_and_connections(self):
        from unittest.mock import AsyncMock, Mock, call
        from interpreter.orchestrator import InterpreterOrchestrator
        from interpreter.session import SessionState

        pipeline = SimpleNamespace(cancel=Mock(return_value=True))
        self.runtime.orchestrator = InterpreterOrchestrator(
            sessions=self.runtime.sessions,
            pipeline=pipeline,
        )
        self.ingress.reset_session = AsyncMock()
        self.patient.close = AsyncMock()
        self.doctor.close = AsyncMock()
        await self.ready_consultation()

        await self.adapter.terminate_consultation("consultation-1")

        self.assertFalse(
            await self.adapter.connections.is_ready("consultation-1")
        )
        session = await self.runtime.sessions.get("consultation-1")
        self.assertEqual(session.state, SessionState.ENDED)
        self.assertEqual(session.connected_participants, set())
        pipeline.cancel.assert_has_calls([
            call(
                session_id="consultation-1",
                participant_id="patient-1",
                direction="patient-to-doctor",
            ),
            call(
                session_id="consultation-1",
                participant_id="doctor-1",
                direction="doctor-to-patient",
            ),
        ])
        self.assertEqual(pipeline.cancel.call_count, 2)
        self.ingress.reset_session.assert_awaited_once_with("consultation-1")
        self.assertEqual(self.ingress.flushes, [])
        self.patient.close.assert_awaited_once_with(code=1008)
        self.doctor.close.assert_awaited_once_with(code=1008)

        with self.assertRaises(StaleConnection):
            await self.adapter.push_audio(
                consultation_id="consultation-1",
                participant_id="patient-1",
                connection=self.patient,
                pcm=bytes([1, 0]),
                sample_rate=48000,
            )
        self.assertEqual(self.ingress.frames, [])
        self.assertFalse(await self.adapter.deliver_voice(voice_event()))
        self.assertEqual(self.doctor.messages, [])

    async def test_termination_cleans_up_when_one_socket_close_fails(self):
        from unittest.mock import AsyncMock, Mock
        from interpreter.orchestrator import InterpreterOrchestrator
        from interpreter.session import SessionState

        self.runtime.orchestrator = InterpreterOrchestrator(
            sessions=self.runtime.sessions,
            pipeline=SimpleNamespace(cancel=Mock(return_value=True)),
        )
        self.ingress.reset_session = AsyncMock()
        self.patient.close = AsyncMock(
            side_effect=OSError("socket already broken")
        )
        self.doctor.close = AsyncMock()
        await self.ready_consultation()

        with self.assertRaisesRegex(
            RuntimeError, "Consultation socket cleanup failed"
        ):
            await self.adapter.terminate_consultation("consultation-1")

        self.patient.close.assert_awaited_once_with(code=1008)
        self.doctor.close.assert_awaited_once_with(code=1008)
        self.ingress.reset_session.assert_awaited_once_with("consultation-1")
        self.assertEqual(self.ingress.flushes, [])
        self.assertFalse(
            await self.adapter.connections.is_ready("consultation-1")
        )
        session = await self.runtime.sessions.get("consultation-1")
        self.assertEqual(session.state, SessionState.ENDED)
        self.assertFalse(await self.adapter.deliver_voice(voice_event()))
        self.assertEqual(self.doctor.messages, [])

    async def test_join_is_rejected_while_consultation_terminates(self):
        import asyncio
        from unittest.mock import AsyncMock, Mock
        from gateway.interpreter_adapter import GatewayProtocolError
        from interpreter.orchestrator import InterpreterOrchestrator

        self.runtime.orchestrator = InterpreterOrchestrator(
            sessions=self.runtime.sessions,
            pipeline=SimpleNamespace(cancel=Mock(return_value=True)),
        )
        self.ingress.reset_session = AsyncMock()
        closing = asyncio.Event()
        release_close = asyncio.Event()

        async def delayed_close(*, code):
            closing.set()
            await release_close.wait()

        self.patient.close = AsyncMock(side_effect=delayed_close)
        self.doctor.close = AsyncMock(side_effect=delayed_close)
        await self.ready_consultation()

        task = asyncio.create_task(
            self.adapter.terminate_consultation("consultation-1")
        )
        try:
            await asyncio.wait_for(closing.wait(), timeout=2)
            with self.assertRaises(GatewayProtocolError):
                await self.join_patient(FakeSocket())

            from gateway.interpreter_connections import ConnectionNotFound
            with self.assertRaises(ConnectionNotFound):
                await self.adapter.connections.get(
                    consultation_id="consultation-1",
                    participant_id="patient-1",
                )
        finally:
            release_close.set()
            await asyncio.wait_for(task, timeout=2)

    async def test_retried_voice_event_is_not_sent_twice(self):
        await self.ready_consultation()
        event = voice_event()

        self.assertTrue(await self.adapter.deliver_voice(event))
        await self.adapter.deliver_voice(event.retried())

        self.assertEqual(
            len(self.doctor.messages),
            1,
            "Retry of an already delivered event must not repeat audio",
        )
        self.assertEqual(self.doctor.messages[0]["event_id"], event.event_id)
        self.assertEqual(self.patient.messages, [])

    async def test_failed_voice_send_can_retry_before_duplicate_suppression(self):
        from unittest.mock import AsyncMock

        await self.ready_consultation()
        event = voice_event()
        self.doctor.send_json = AsyncMock(
            side_effect=[OSError("temporary socket failure"), None],
        )

        with self.assertRaisesRegex(OSError, "temporary socket failure"):
            await self.adapter.deliver_voice(event)

        self.assertTrue(
            await self.adapter.deliver_voice(event.retried())
        )
        self.assertEqual(self.doctor.send_json.await_count, 2)

        await self.adapter.deliver_voice(event.retried().retried())
        self.assertEqual(
            self.doctor.send_json.await_count,
            2,
            "Only successful delivery should suppress later retries",
        )
        self.assertEqual(self.patient.messages, [])

    async def test_pipeline_failure_reaches_only_recipient_once(self):
        from dataclasses import replace

        await self.ready_consultation()
        failure = replace(
            voice_event(),
            event_type=EventType.PIPELINE_FAILED,
            payload={
                "code": "voice_stream_incomplete",
                "detail": "Translated speech was interrupted.",
                "input_event_id": "input-1",
                "retryable": False,
            },
        )

        self.assertTrue(await self.adapter.deliver_voice(failure))
        await self.adapter.deliver_voice(failure.retried())

        self.assertEqual(self.patient.messages, [])
        self.assertEqual(len(self.doctor.messages), 1)
        message = self.doctor.messages[0]
        self.assertEqual(message["type"], "pipeline.failed")
        self.assertEqual(message["recipient_id"], "doctor-1")
        self.assertEqual(message["session_id"], failure.session_id)
        self.assertEqual(message["sequence"], failure.sequence)
        self.assertEqual(message["trace_id"], failure.trace_id)
        self.assertEqual(message["code"], "voice_stream_incomplete")
        self.assertEqual(message["input_event_id"], "input-1")
        self.assertIs(message["retryable"], False)
        self.assertNotIn("audio_b64", message)

    async def test_first_participant_waits_for_peer(self):
        result = await self.join_patient()

        self.assertTrue(result.waiting_for_peer)
        self.assertFalse(result.ready)

    async def test_second_participant_creates_shared_session(self):
        await self.ready_consultation()

        session = await self.runtime.sessions.get(
            "consultation-1"
        )
        self.assertEqual(
            session.patient.participant_id,
            "patient-1",
        )
        self.assertEqual(
            session.doctor.participant_id,
            "doctor-1",
        )

    async def test_audio_enters_shared_runtime(self):
        await self.ready_consultation()

        result = await self.adapter.push_audio(
            consultation_id="consultation-1",
            participant_id="patient-1",
            connection=self.patient,
            pcm=b"\x01\x00",
            sample_rate=48000,
        )

        self.assertEqual(result, "accepted")
        self.assertEqual(
            self.ingress.frames[0]["speaker_id"],
            "patient-1",
        )

    async def test_replaced_socket_cannot_send_audio(self):
        await self.ready_consultation()
        replacement = FakeSocket()
        await self.join_patient(replacement)

        with self.assertRaises(StaleConnection):
            await self.adapter.push_audio(
                consultation_id="consultation-1",
                participant_id="patient-1",
                connection=self.patient,
                pcm=b"\x01\x00",
                sample_rate=48000,
            )

    async def test_voice_is_sent_only_to_recipient(self):
        await self.ready_consultation()

        delivered = await self.adapter.deliver_voice(
            voice_event()
        )

        self.assertTrue(delivered)
        self.assertEqual(len(self.patient.messages), 0)
        self.assertEqual(len(self.doctor.messages), 1)
        self.assertEqual(
            self.doctor.messages[0]["recipient_id"],
            "doctor-1",
        )
        self.assertEqual(
            self.doctor.messages[0]["audio_b64"],
            "d2F2",
        )

    async def test_voice_chunk_is_sent_to_recipient(self):
        await self.ready_consultation()

        chunk = voice_event()
        chunk = InterpreterEvent(
            event_type=EventType.VOICE_CHUNK,
            session_id=chunk.session_id,
            sender_id=chunk.sender_id,
            recipient_id=chunk.recipient_id,
            direction=chunk.direction,
            sequence=chunk.sequence,
            trace_id=chunk.trace_id,
            payload={
                "audio_b64": "Y2h1bms=",
                "encoding": "pcm_s16le",
                "sample_rate": 44100,
                "channels": 1,
                "chunk_index": 0,
                "is_final": False,
            },
        )

        delivered = await self.adapter.deliver_voice(chunk)

        self.assertTrue(delivered)
        self.assertEqual(len(self.patient.messages), 0)
        self.assertEqual(len(self.doctor.messages), 1)
        self.assertEqual(
            self.doctor.messages[0]["type"],
            "voice.chunk",
        )
        self.assertEqual(
            self.doctor.messages[0]["audio_b64"],
            "Y2h1bms=",
        )
        self.assertEqual(
            self.doctor.messages[0]["chunk_index"],
            0,
        )

    async def test_disconnected_recipient_is_not_sent_voice(self):
        await self.ready_consultation()
        await self.adapter.leave(
            consultation_id="consultation-1",
            participant_id="doctor-1",
            connection=self.doctor,
        )

        delivered = await self.adapter.deliver_voice(
            voice_event()
        )

        self.assertFalse(delivered)
        self.assertEqual(self.doctor.messages, [])

    async def test_non_voice_event_is_rejected(self):
        event = voice_event()
        invalid = InterpreterEvent(
            event_type=EventType.AUDIO_RECEIVED,
            session_id=event.session_id,
            sender_id=event.sender_id,
            recipient_id=event.recipient_id,
            direction=event.direction,
            sequence=event.sequence,
            trace_id=event.trace_id,
            payload=event.payload,
        )

        with self.assertRaises(InvalidVoiceEvent):
            await self.adapter.deliver_voice(invalid)

    async def test_consultation_can_restart_after_both_participants_disconnect(self):
        await self.ready_consultation()

        await self.adapter.leave(
            consultation_id="consultation-1",
            participant_id="doctor-1",
            connection=self.doctor,
        )
        await self.adapter.leave(
            consultation_id="consultation-1",
            participant_id="patient-1",
            connection=self.patient,
        )

        replacement_patient = FakeSocket()
        replacement_doctor = FakeSocket()

        waiting = await self.join_patient(
            replacement_patient
        )
        self.assertTrue(waiting.waiting_for_peer)

        ready = await self.adapter.join(
            authenticated_participant_id="doctor-1",
            consultation_id="consultation-1",
            role=ParticipantRole.DOCTOR,
            language="en",
            connection=replacement_doctor,
        )

        self.assertTrue(ready.ready)

        session = await self.runtime.sessions.get(
            "consultation-1"
        )
        self.assertEqual(
            session.connected_participants,
            {"patient-1", "doctor-1"},
        )

    async def test_stale_socket_leave_does_not_disconnect_session(self):
        await self.ready_consultation()
        replacement = FakeSocket()
        await self.join_patient(replacement)

        removed = await self.adapter.leave(
            consultation_id="consultation-1",
            participant_id="patient-1",
            connection=self.patient,
        )

        self.assertFalse(removed)
        self.assertEqual(self.orchestrator.disconnects, [])


if __name__ == "__main__":
    unittest.main()
