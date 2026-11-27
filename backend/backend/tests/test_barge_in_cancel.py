from __future__ import annotations

import json
import unittest

from interpreter.orchestrator import InterpreterOrchestrator
from interpreter.session import (
    Participant,
    ParticipantRole,
    SessionRegistry,
)


class RecordingPipeline:
    def __init__(self, cancelled=True):
        self.calls = []
        self._cancelled = cancelled

    def cancel(self, *, session_id, participant_id, direction):
        self.calls.append((session_id, participant_id, direction))
        return self._cancelled


async def build_orchestrator(pipeline):
    sessions = SessionRegistry()
    await sessions.create(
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
    return InterpreterOrchestrator(
        sessions=sessions,
        pipeline=pipeline,
    )


class CancelForListenerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancels_the_speaker_feeding_this_listener(self):
        pipeline = RecordingPipeline()
        orchestrator = await build_orchestrator(pipeline)

        # The patient interrupts, so it is the doctor's in-flight
        # translation that must stop, not the patient's own.
        cancelled = await orchestrator.cancel_for_listener(
            session_id="consultation-1",
            listener_id="patient-1",
        )

        self.assertTrue(cancelled)
        self.assertEqual(
            pipeline.calls,
            [("consultation-1", "doctor-1", "doctor-to-patient")],
        )

    async def test_cancels_in_the_other_direction_too(self):
        pipeline = RecordingPipeline()
        orchestrator = await build_orchestrator(pipeline)

        await orchestrator.cancel_for_listener(
            session_id="consultation-1",
            listener_id="doctor-1",
        )

        self.assertEqual(
            pipeline.calls,
            [("consultation-1", "patient-1", "patient-to-doctor")],
        )

    async def test_reports_when_nothing_was_in_flight(self):
        pipeline = RecordingPipeline(cancelled=False)
        orchestrator = await build_orchestrator(pipeline)

        self.assertFalse(
            await orchestrator.cancel_for_listener(
                session_id="consultation-1",
                listener_id="patient-1",
            )
        )


class CancelProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_message_reaches_the_adapter(self):
        from gateway.interpreter_protocol import (
            InterpreterWebSocketProtocol,
        )

        sent = []
        cancelled = []

        class Adapter:
            async def cancel_playback(
                self,
                *,
                consultation_id,
                participant_id,
            ):
                cancelled.append(
                    (consultation_id, participant_id)
                )
                return True

        class Connection:
            async def send_json(self, message):
                sent.append(message)

        class State:
            def __init__(self):
                self.connection = Connection()
                self.consultation_id = "consultation-1"
                self.participant_id = "patient-1"

        protocol = InterpreterWebSocketProtocol(adapter=Adapter())

        handled = await protocol._handle_text(
            State(),
            json.dumps({"type": "cancel"}),
        )

        self.assertTrue(handled)
        self.assertEqual(
            cancelled, [("consultation-1", "patient-1")]
        )
        self.assertEqual(
            sent[-1],
            {"type": "interpreter.cancelled", "cancelled": True},
        )


if __name__ == "__main__":
    unittest.main()
