from __future__ import annotations

import unittest

from interpreter.session import (
    Participant,
    ParticipantNotFound,
    ParticipantRole,
    SessionNotActive,
    SessionNotFound,
    SessionRegistry,
    SessionState,
)


def patient():
    return Participant(
        participant_id="patient-1",
        role=ParticipantRole.PATIENT,
        language="ur",
    )


def doctor():
    return Participant(
        participant_id="doctor-1",
        role=ParticipantRole.DOCTOR,
        language="en",
    )


class MutableClock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class SessionLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clock = MutableClock()
        self.registry = SessionRegistry(
            ttl_seconds=30,
            clock=self.clock,
        )
        self.session = await self.registry.create(
            patient=patient(),
            doctor=doctor(),
            session_id="consultation-1",
        )

    async def test_patient_to_doctor_context(self):
        context, direction = await self.registry.next_context(
            session_id=self.session.session_id,
            speaker_id="patient-1",
            trace_id="trace-patient",
        )

        self.assertEqual(direction, "patient-to-doctor")
        self.assertEqual(context.source_language, "ur")
        self.assertEqual(context.target_language, "en")
        self.assertEqual(context.sequence, 1)
        self.assertEqual(
            context.metadata["recipient_id"],
            "doctor-1",
        )

    async def test_directions_have_independent_sequences(self):
        patient_one, _ = await self.registry.next_context(
            session_id="consultation-1",
            speaker_id="patient-1",
        )
        doctor_one, doctor_direction = (
            await self.registry.next_context(
                session_id="consultation-1",
                speaker_id="doctor-1",
            )
        )
        patient_two, patient_direction = (
            await self.registry.next_context(
                session_id="consultation-1",
                speaker_id="patient-1",
            )
        )

        self.assertEqual(patient_one.sequence, 1)
        self.assertEqual(doctor_one.sequence, 1)
        self.assertEqual(patient_two.sequence, 2)
        self.assertEqual(doctor_direction, "doctor-to-patient")
        self.assertEqual(patient_direction, "patient-to-doctor")

    async def test_unknown_participant_is_rejected(self):
        with self.assertRaises(ParticipantNotFound):
            await self.registry.next_context(
                session_id="consultation-1",
                speaker_id="stranger",
            )

    async def test_ended_session_rejects_new_audio(self):
        ended = await self.registry.end("consultation-1")
        self.assertEqual(ended.state, SessionState.ENDED)

        with self.assertRaises(SessionNotActive):
            await self.registry.next_context(
                session_id="consultation-1",
                speaker_id="patient-1",
            )

    async def test_session_ends_after_both_disconnect(self):
        first_ended = await self.registry.disconnect(
            session_id="consultation-1",
            participant_id="patient-1",
        )
        second_ended = await self.registry.disconnect(
            session_id="consultation-1",
            participant_id="doctor-1",
        )

        self.assertFalse(first_ended)
        self.assertTrue(second_ended)
        self.assertEqual(self.session.state, SessionState.ENDED)

    async def test_expired_session_is_removed(self):
        self.clock.advance(31)

        expired = await self.registry.purge_expired()

        self.assertEqual(expired, ("consultation-1",))
        self.assertEqual(self.session.state, SessionState.EXPIRED)

        with self.assertRaises(SessionNotFound):
            await self.registry.get("consultation-1")

    async def test_invalid_role_pair_is_rejected(self):
        invalid_registry = SessionRegistry()

        with self.assertRaisesRegex(
            ValueError,
            "patient role",
        ):
            await invalid_registry.create(
                patient=Participant(
                    participant_id="wrong",
                    role=ParticipantRole.DOCTOR,
                    language="ur",
                ),
                doctor=doctor(),
            )


if __name__ == "__main__":
    unittest.main()
