from __future__ import annotations

import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import ConsultationAccess, User
from gateway.consultation_access import (
    ConsultationAccessAuthorizer,
    ConsultationAccessProvisioner,
    ConsultationAccessProvisioningError,
)


class ConsultationAccessProvisionerTests(
    unittest.IsolatedAsyncioTestCase
):
    async def asyncSetUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine)

        db = self.Session()
        db.add_all([
            User(
                email="patient@example.com",
                name="Patient",
                password="x",
                email_verified=True,
            ),
            User(
                email="doctor@example.com",
                name="Doctor",
                password="x",
                email_verified=True,
            ),
        ])
        db.commit()
        db.close()

    async def asyncTearDown(self):
        self.engine.dispose()

    async def test_assigned_patient_cannot_join_as_doctor(self):
        from unittest.mock import AsyncMock
        from gateway.consultation_access import ConsultationAccessAuthorizer
        from gateway.interpreter_router import (
            InterpreterWebSocketEndpoint,
            POLICY_VIOLATION,
        )

        await ConsultationAccessProvisioner(
            session_factory=self.Session,
        ).provision(
            consultation_id="consultation-role-check",
            patient_email="patient@example.com",
            doctor_email="doctor@example.com",
        )

        socket = AsyncMock()
        protocol = AsyncMock()
        authenticator = AsyncMock()
        authenticator.authenticate.return_value = "patient@example.com"

        endpoint = InterpreterWebSocketEndpoint(
            protocol=protocol,
            authenticator=authenticator,
            authorizer=ConsultationAccessAuthorizer(
                session_factory=self.Session,
            ),
        )
        await endpoint.handle(
            websocket=socket,
            token="valid-test-token",
            consultation_id="consultation-role-check",
            role="doctor",
            language="ur",
        )

        protocol.serve.assert_not_awaited()
        socket.accept.assert_not_awaited()
        socket.close.assert_awaited_once_with(code=POLICY_VIOLATION)

    async def test_assigned_roles_allow_correct_and_reject_swapped_entries(self):
        from unittest.mock import AsyncMock
        from gateway.consultation_access import ConsultationAccessAuthorizer
        from gateway.interpreter_router import (
            InterpreterWebSocketEndpoint,
            POLICY_VIOLATION,
        )

        await ConsultationAccessProvisioner(
            session_factory=self.Session,
        ).provision(
            consultation_id="consultation-role-matrix",
            patient_email="patient@example.com",
            doctor_email="doctor@example.com",
        )

        cases = (
            ("patient@example.com", "patient", "ur", True),
            ("doctor@example.com", "doctor", "en", True),
            ("patient@example.com", "doctor", "ur", False),
            ("doctor@example.com", "patient", "en", False),
        )
        for identity, role, language, allowed in cases:
            with self.subTest(identity=identity, role=role):
                socket = AsyncMock()
                protocol = AsyncMock()
                authenticator = AsyncMock()
                authenticator.authenticate.return_value = identity

                endpoint = InterpreterWebSocketEndpoint(
                    protocol=protocol,
                    authenticator=authenticator,
                    authorizer=ConsultationAccessAuthorizer(
                        session_factory=self.Session,
                    ),
                )
                await endpoint.handle(
                    websocket=socket,
                    token="valid-test-token",
                    consultation_id="consultation-role-matrix",
                    role=role,
                    language=language,
                )

                if allowed:
                    protocol.serve.assert_awaited_once_with(
                        websocket=socket,
                        authenticated_participant_id=identity,
                        consultation_id="consultation-role-matrix",
                        role=role,
                        language=language,
                    )
                    socket.close.assert_not_awaited()
                else:
                    protocol.serve.assert_not_awaited()
                    socket.accept.assert_not_awaited()
                    socket.close.assert_awaited_once_with(
                        code=POLICY_VIOLATION,
                    )

    async def test_revoke_integrates_database_runtime_and_signaling(self):
        from collections import defaultdict, deque
        from unittest.mock import AsyncMock, patch
        from gateway import webrtc_signaling as signaling
        from gateway.consultation_access import ConsultationAccessAuthorizer
        from gateway.interpreter_bootstrap import build_gateway_application
        from gateway.interpreter_adapter import StaleConnection
        from interpreter.session import ParticipantRole, SessionState
        from tests.test_interpreter_bootstrap import settings, catalog, FakeTransport

        room_id = "consultation-revoke-integrated"
        app = build_gateway_application(
            settings=settings(), catalog=catalog(), transport=FakeTransport(),
        )
        app.consultation_lifecycle.provisioner = ConsultationAccessProvisioner(
            session_factory=self.Session,
        )
        await app.consultation_lifecycle.provisioner.provision(
            consultation_id=room_id,
            patient_email="patient@example.com",
            doctor_email="doctor@example.com",
        )

        patient, doctor = AsyncMock(), AsyncMock()
        patient_signal, doctor_signal = AsyncMock(), AsyncMock()
        for identity, role, language, socket in (
            ("patient@example.com", ParticipantRole.PATIENT, "ur", patient),
            ("doctor@example.com", ParticipantRole.DOCTOR, "en", doctor),
        ):
            await app.adapter.join(
                authenticated_participant_id=identity,
                consultation_id=room_id,
                role=role,
                language=language,
                connection=socket,
            )

        isolated = {
            "rooms": defaultdict(set, {
                room_id: {patient_signal, doctor_signal},
            }),
            "last_offer": {room_id: "old-offer"},
            "pending_ice": defaultdict(lambda: deque(maxlen=300)),
            "room_activity": {room_id: 1},
            "peer_meta": {
                patient_signal: {"room": room_id},
                doctor_signal: {"room": room_id},
            },
        }
        with patch.multiple(signaling, **isolated):
            self.assertTrue(await app.consultation_lifecycle.revoke(
                consultation_id=room_id,
            ))
            for socket in (patient, doctor, patient_signal, doctor_signal):
                socket.close.assert_awaited_once_with(code=1008)
            for name in ("rooms", "last_offer", "pending_ice", "room_activity"):
                self.assertNotIn(room_id, isolated[name])
            self.assertEqual(isolated["peer_meta"], {})

        authorizer = ConsultationAccessAuthorizer(session_factory=self.Session)
        for identity in ("patient@example.com", "doctor@example.com"):
            self.assertFalse(await authorizer.authorize(
                participant_id=identity, room_id=room_id,
            ))

        session = await app.runtime.sessions.get(room_id)
        self.assertEqual(session.state, SessionState.ENDED)
        self.assertFalse(await app.connections.is_ready(room_id))
        with self.assertRaises(StaleConnection):
            await app.adapter.push_audio(
                consultation_id=room_id,
                participant_id="patient@example.com",
                connection=patient,
                pcm=bytes([1, 0]),
                sample_rate=48000,
            )

    async def test_provision_rejects_unverified_participant(self):
        database = self.Session()
        patient = (
            database.query(User)
            .filter(User.email == "patient@example.com")
            .one()
        )
        patient.email_verified = False
        database.commit()
        database.close()

        provisioner = ConsultationAccessProvisioner(
            session_factory=self.Session,
        )

        with self.assertRaisesRegex(
            ConsultationAccessProvisioningError,
            "verify",
        ):
            await provisioner.provision(
                consultation_id="consultation-unverified",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )

        database = self.Session()
        self.assertEqual(
            database.query(ConsultationAccess)
            .filter(
                ConsultationAccess.consultation_id
                == "consultation-unverified"
            )
            .count(),
            0,
        )
        database.close()

    async def test_existing_access_rejects_lost_verification(self):
        database = self.Session()
        database.add(
            ConsultationAccess(
                consultation_id="consultation-existing",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )
        )
        patient = (
            database.query(User)
            .filter(User.email == "patient@example.com")
            .one()
        )
        patient.email_verified = False
        database.commit()
        database.close()

        authorizer = ConsultationAccessAuthorizer(
            session_factory=self.Session,
        )

        self.assertFalse(
            await authorizer.authorize(
                participant_id="patient@example.com",
                room_id="consultation-existing",
                role="patient",
            )
        )
        self.assertTrue(
            await authorizer.authorize(
                participant_id="doctor@example.com",
                room_id="consultation-existing",
                role="doctor",
            )
        )

    async def test_provision_creates_consultation_membership(self):
        provisioner = ConsultationAccessProvisioner(
            session_factory=self.Session,
        )

        await provisioner.provision(
            consultation_id="consultation-1",
            patient_email="patient@example.com",
            doctor_email="doctor@example.com",
        )

        db = self.Session()
        try:
            access = (
                db.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == "consultation-1"
                )
                .first()
            )
            self.assertIsNotNone(access)
            self.assertEqual(
                access.patient_email,
                "patient@example.com",
            )
            self.assertEqual(
                access.doctor_email,
                "doctor@example.com",
            )
        finally:
            db.close()

    async def test_provision_stores_trusted_vocabulary(self):
        provisioner = ConsultationAccessProvisioner(
            session_factory=self.Session,
        )

        await provisioner.provision(
            consultation_id="consultation-vocabulary",
            patient_email="patient@example.com",
            doctor_email="doctor@example.com",
            patient_spoken_names={"ur": "شعیب احمد"},
            doctor_spoken_names={"en": "Doctor Smith"},
            asr_vocabulary={
                "ur": ["بلڈ پریشر", "چکر"],
                "en": ["blood pressure", "dizziness"],
            },
        )

        db = self.Session()
        try:
            patient = (
                db.query(User)
                .filter(
                    User.email == "patient@example.com"
                )
                .first()
            )
            doctor = (
                db.query(User)
                .filter(
                    User.email == "doctor@example.com"
                )
                .first()
            )
            access = (
                db.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == "consultation-vocabulary"
                )
                .first()
            )

            self.assertIn(
                "شعیب احمد",
                patient.spoken_names_json,
            )
            self.assertIn(
                "Doctor Smith",
                doctor.spoken_names_json,
            )
            self.assertIn(
                "بلڈ پریشر",
                access.asr_vocabulary_json,
            )
            self.assertIn(
                "dizziness",
                access.asr_vocabulary_json,
            )
        finally:
            db.close()

    async def test_revoke_removes_consultation_membership(self):
        provisioner = ConsultationAccessProvisioner(
            session_factory=self.Session,
        )

        await provisioner.provision(
            consultation_id="consultation-revoke",
            patient_email="patient@example.com",
            doctor_email="doctor@example.com",
        )

        removed = await provisioner.revoke(
            consultation_id="consultation-revoke",
        )

        self.assertTrue(removed)

        db = self.Session()
        try:
            access = (
                db.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == "consultation-revoke"
                )
                .first()
            )
            self.assertIsNone(access)
        finally:
            db.close()



if __name__ == "__main__":
    unittest.main()
