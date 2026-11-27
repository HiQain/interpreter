from __future__ import annotations

import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import ConsultationAccess, ConsultationTranscript
from gateway.transcript_archive import TranscriptArchive


def build_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


def turn(**overrides):
    payload = {
        "consultation_id": "consultation-1",
        "sequence": 1,
        "direction": "doctor-to-patient",
        "speaker_id": "doctor@example.com",
        "source_text": "Where does it hurt",
        "translated_text": "آپ کو درد کہاں ہو رہا ہے",
        "source_language": "en",
        "target_language": "ur",
    }
    payload.update(overrides)
    return payload


class RetentionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sessions = build_session_factory()
        database = self.sessions()
        database.add(
            ConsultationAccess(
                consultation_id="consultation-1",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )
        )
        database.commit()
        database.close()

    def archive(self, *, retain):
        return TranscriptArchive(
            session_factory=self.sessions,
            retain=retain,
        )

    async def test_nothing_is_written_when_retention_is_off(self):
        # Clinical conversation is not kept unless the deployment has
        # deliberately opted in.
        archive = self.archive(retain=False)

        self.assertFalse(await archive.record(**turn()))

        database = self.sessions()
        self.assertEqual(
            database.query(ConsultationTranscript).count(), 0
        )
        database.close()

    async def test_a_turn_is_kept_when_retention_is_on(self):
        archive = self.archive(retain=True)

        self.assertTrue(await archive.record(**turn()))

        stored = await archive.for_consultation(
            consultation_id="consultation-1",
            participant_id="patient@example.com",
        )

        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["source_text"], "Where does it hurt")
        self.assertEqual(stored[0]["speaker_id"], "doctor@example.com")
        self.assertGreater(stored[0]["at_ms"], 0)

    async def test_a_retried_turn_is_not_stored_twice(self):
        archive = self.archive(retain=True)

        await archive.record(**turn())
        await archive.record(**turn())

        stored = await archive.for_consultation(
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )
        self.assertEqual(len(stored), 1)

    async def test_turns_come_back_in_order(self):
        archive = self.archive(retain=True)

        await archive.record(**turn(sequence=2))
        await archive.record(**turn(sequence=1))
        await archive.record(
            **turn(sequence=1, direction="patient-to-doctor")
        )

        stored = await archive.for_consultation(
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )

        self.assertEqual(
            [entry["sequence"] for entry in stored],
            [1, 1, 2],
        )

    async def test_an_empty_turn_is_not_stored(self):
        archive = self.archive(retain=True)

        self.assertFalse(
            await archive.record(
                **turn(source_text="  ", translated_text="")
            )
        )


class TranscriptAccessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sessions = build_session_factory()
        database = self.sessions()
        database.add(
            ConsultationAccess(
                consultation_id="consultation-1",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )
        )
        database.commit()
        database.close()

        self.archive = TranscriptArchive(
            session_factory=self.sessions,
            retain=True,
        )

    async def test_a_participant_can_read_the_consultation(self):
        await self.archive.record(**turn())

        for participant in (
            "patient@example.com",
            "doctor@example.com",
        ):
            stored = await self.archive.for_consultation(
                consultation_id="consultation-1",
                participant_id=participant,
            )
            self.assertEqual(len(stored), 1)

    async def test_an_outsider_reads_nothing(self):
        # Checked here as well as at the route, so a future caller
        # cannot reach clinical text by skipping the endpoint.
        await self.archive.record(**turn())

        from gateway.transcript_archive import TranscriptAccessDenied

        with self.assertRaises(TranscriptAccessDenied):
            await self.archive.for_consultation(
                consultation_id="consultation-1",
                participant_id="intruder@example.com",
            )

    async def test_an_unknown_consultation_is_refused(self):
        from gateway.transcript_archive import TranscriptAccessDenied

        with self.assertRaises(TranscriptAccessDenied):
            await self.archive.for_consultation(
                consultation_id="consultation-9",
                participant_id="patient@example.com",
            )

    async def test_a_participant_can_erase_the_record(self):
        await self.archive.record(**turn())

        removed = await self.archive.erase(
            consultation_id="consultation-1",
            participant_id="patient@example.com",
        )

        self.assertEqual(removed, 1)
        self.assertEqual(
            await self.archive.for_consultation(
                consultation_id="consultation-1",
                participant_id="patient@example.com",
            ),
            [],
        )

    async def test_an_outsider_cannot_erase(self):
        from gateway.transcript_archive import TranscriptAccessDenied

        await self.archive.record(**turn())

        with self.assertRaises(TranscriptAccessDenied):
            await self.archive.erase(
                consultation_id="consultation-1",
                participant_id="intruder@example.com",
            )


if __name__ == "__main__":
    unittest.main()
