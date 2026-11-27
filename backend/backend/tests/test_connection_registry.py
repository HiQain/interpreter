from __future__ import annotations

import unittest

from gateway.interpreter_connections import (
    AuthenticationMismatch,
    ConnectionHello,
    ConsultationNotReady,
    InterpreterConnectionRegistry,
    RoleOccupied,
)
from interpreter.session import ParticipantRole


def hello(
    role,
    participant_id,
    *,
    consultation_id="consultation-1",
    language=None,
):
    return ConnectionHello(
        consultation_id=consultation_id,
        participant_id=participant_id,
        role=role,
        language=language or (
            "ur"
            if role is ParticipantRole.PATIENT
            else "en"
        ),
    )


class ConnectionRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.registry = InterpreterConnectionRegistry()
        self.patient_socket = object()
        self.doctor_socket = object()

    async def test_detach_consultation_removes_both_connections_only(self):
        from gateway.interpreter_connections import ConnectionNotFound

        for role, identity, socket in (
            (ParticipantRole.PATIENT, "patient-1", self.patient_socket),
            (ParticipantRole.DOCTOR, "doctor-1", self.doctor_socket),
        ):
            await self.registry.join(
                authenticated_participant_id=identity,
                hello=hello(role, identity),
                connection=socket,
            )

        other_socket = object()
        await self.registry.join(
            authenticated_participant_id="patient-2",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-2",
                consultation_id="consultation-2",
            ),
            connection=other_socket,
        )

        detached = await self.registry.detach_consultation("consultation-1")
        self.assertEqual(
            {record.connection for record in detached},
            {self.patient_socket, self.doctor_socket},
        )
        self.assertFalse(await self.registry.is_ready("consultation-1"))

        for identity in ("patient-1", "doctor-1"):
            with self.assertRaises(ConnectionNotFound):
                await self.registry.get(
                    consultation_id="consultation-1",
                    participant_id=identity,
                )

        other = await self.registry.get(
            consultation_id="consultation-2",
            participant_id="patient-2",
        )
        self.assertIs(other.connection, other_socket)
        self.assertEqual(
            await self.registry.detach_consultation("consultation-1"),
            (),
        )

    async def test_first_participant_waits_for_peer(self):
        joined = await self.registry.join(
            authenticated_participant_id="patient-1",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-1",
            ),
            connection=self.patient_socket,
        )

        self.assertFalse(joined.ready)
        self.assertIsNone(joined.peer)

        with self.assertRaises(ConsultationNotReady):
            await self.registry.recipient(
                consultation_id="consultation-1",
                sender_id="patient-1",
            )

    async def test_second_role_makes_consultation_ready(self):
        await self.registry.join(
            authenticated_participant_id="patient-1",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-1",
            ),
            connection=self.patient_socket,
        )
        joined = await self.registry.join(
            authenticated_participant_id="doctor-1",
            hello=hello(
                ParticipantRole.DOCTOR,
                "doctor-1",
            ),
            connection=self.doctor_socket,
        )

        self.assertTrue(joined.ready)
        self.assertEqual(
            joined.peer.hello.participant_id,
            "patient-1",
        )

    async def test_authenticated_identity_must_match(self):
        with self.assertRaises(AuthenticationMismatch):
            await self.registry.join(
                authenticated_participant_id="attacker",
                hello=hello(
                    ParticipantRole.PATIENT,
                    "patient-1",
                ),
                connection=self.patient_socket,
            )

    async def test_different_user_cannot_take_occupied_role(self):
        await self.registry.join(
            authenticated_participant_id="patient-1",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-1",
            ),
            connection=self.patient_socket,
        )

        with self.assertRaises(RoleOccupied):
            await self.registry.join(
                authenticated_participant_id="patient-2",
                hello=hello(
                    ParticipantRole.PATIENT,
                    "patient-2",
                ),
                connection=object(),
            )

    async def test_same_account_cannot_fill_both_roles(self):
        await self.registry.join(
            authenticated_participant_id="shared-user",
            hello=hello(
                ParticipantRole.PATIENT,
                "shared-user",
            ),
            connection=self.patient_socket,
        )

        with self.assertRaises(AuthenticationMismatch):
            await self.registry.join(
                authenticated_participant_id="shared-user",
                hello=hello(
                    ParticipantRole.DOCTOR,
                    "shared-user",
                ),
                connection=self.doctor_socket,
            )

    async def test_recipient_lookup_is_bidirectional(self):
        await self.registry.join(
            authenticated_participant_id="patient-1",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-1",
            ),
            connection=self.patient_socket,
        )
        await self.registry.join(
            authenticated_participant_id="doctor-1",
            hello=hello(
                ParticipantRole.DOCTOR,
                "doctor-1",
            ),
            connection=self.doctor_socket,
        )

        doctor = await self.registry.recipient(
            consultation_id="consultation-1",
            sender_id="patient-1",
        )
        patient = await self.registry.recipient(
            consultation_id="consultation-1",
            sender_id="doctor-1",
        )

        self.assertIs(doctor.connection, self.doctor_socket)
        self.assertIs(patient.connection, self.patient_socket)

    async def test_reconnect_replaces_only_same_participant(self):
        old_socket = self.patient_socket
        new_socket = object()

        await self.registry.join(
            authenticated_participant_id="patient-1",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-1",
            ),
            connection=old_socket,
        )
        rejoined = await self.registry.join(
            authenticated_participant_id="patient-1",
            hello=hello(
                ParticipantRole.PATIENT,
                "patient-1",
            ),
            connection=new_socket,
        )

        stale_removed = await self.registry.leave(
            consultation_id="consultation-1",
            participant_id="patient-1",
            connection=old_socket,
        )
        current = await self.registry.get(
            consultation_id="consultation-1",
            participant_id="patient-1",
        )

        self.assertTrue(rejoined.replaced_existing)
        self.assertFalse(stale_removed)
        self.assertIs(current.connection, new_socket)


if __name__ == "__main__":
    unittest.main()
