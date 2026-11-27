from __future__ import annotations

import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.consultation_access import ConsultationDirectory
from gateway.database import Base
from gateway.models import ConsultationAccess, User


def build_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        # Every connection to an in-memory database is a separate
        # database unless they all share one.
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


class ConsultationDirectoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sessions = build_session_factory()
        database = self.sessions()

        for email, name in (
            ("patient@example.com", "Patient"),
            ("doctor@example.com", "Doctor"),
            ("other@example.com", "Other"),
        ):
            database.add(User(email=email, name=name, password="x"))

        database.add(
            ConsultationAccess(
                consultation_id="consultation-1",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )
        )
        database.add(
            ConsultationAccess(
                consultation_id="consultation-2",
                patient_email="other@example.com",
                doctor_email="doctor@example.com",
            )
        )
        database.commit()
        database.close()

        self.directory = ConsultationDirectory(
            session_factory=self.sessions,
        )

    async def test_lists_only_the_caller_s_own_consultations(self):
        listed = await self.directory.for_participant(
            "patient@example.com"
        )

        self.assertEqual(
            [entry["consultation_id"] for entry in listed],
            ["consultation-1"],
        )

    async def test_role_comes_from_the_consultation_not_the_account(self):
        # The same account can be the doctor in one consultation and a
        # patient in another, so the role belongs to the consultation.
        as_doctor = await self.directory.for_participant(
            "doctor@example.com"
        )

        self.assertEqual(len(as_doctor), 2)
        self.assertEqual(
            {entry["role"] for entry in as_doctor},
            {"doctor"},
        )

        as_patient = await self.directory.for_participant(
            "patient@example.com"
        )
        self.assertEqual(as_patient[0]["role"], "patient")

    async def test_each_entry_names_the_other_participant(self):
        listed = await self.directory.for_participant(
            "patient@example.com"
        )

        self.assertEqual(
            listed[0]["counterpart"],
            "doctor@example.com",
        )

    async def test_an_account_with_no_consultations_lists_nothing(self):
        self.assertEqual(
            await self.directory.for_participant("nobody@example.com"),
            [],
        )

    async def test_lookup_ignores_case_and_padding(self):
        listed = await self.directory.for_participant(
            "  Patient@Example.com  "
        )

        self.assertEqual(len(listed), 1)

    async def test_a_blank_participant_lists_nothing(self):
        self.assertEqual(
            await self.directory.for_participant("   "),
            [],
        )

    async def test_entries_are_ordered_for_a_stable_list(self):
        listed = await self.directory.for_participant(
            "doctor@example.com"
        )

        self.assertEqual(
            [entry["consultation_id"] for entry in listed],
            ["consultation-1", "consultation-2"],
        )


if __name__ == "__main__":
    unittest.main()
