from __future__ import annotations

import json
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.database import Base
from gateway.models import ConsultationAccess, User
from gateway.trusted_vocabulary import (
    MAX_ASR_VOCABULARY_TERMS,
    TrustedASRVocabularyResolver,
    merge_trusted_vocabulary,
    serialize_consultation_vocabulary,
    serialize_spoken_names,
)


class TrustedVocabularyTests(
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

        database = self.Session()
        database.add_all([
            User(
                email="patient@example.com",
                name="Shoaib Ahmed",
                password="x",
                spoken_names_json=json.dumps(
                    {
                        "ur": "شعیب احمد",
                        "en": "Shoaib Ahmed",
                    },
                    ensure_ascii=False,
                ),
            ),
            User(
                email="doctor@example.com",
                name="Doctor",
                password="x",
                spoken_names_json=json.dumps(
                    {"en": "Doctor Smith"}
                ),
            ),
            User(
                email="outsider@example.com",
                name="Outsider",
                password="x",
            ),
        ])
        database.add(
            ConsultationAccess(
                consultation_id="consultation-1",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
                asr_vocabulary_json=json.dumps(
                    {
                        "ur": [
                            "بلڈ پریشر",
                            "میڈونو",
                        ],
                        "en": [
                            "blood pressure",
                            "Meduno",
                        ],
                    },
                    ensure_ascii=False,
                ),
            )
        )
        database.commit()
        database.close()

        self.resolver = TrustedASRVocabularyResolver(
            session_factory=self.Session,
        )

    async def asyncTearDown(self):
        self.engine.dispose()

    async def test_spoken_name_is_prioritized(self):
        resolved = await self.resolver.resolve(
            participant_id="patient@example.com",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(
            resolved,
            (
                "شعیب احمد",
                "بلڈ پریشر",
                "میڈونو",
            ),
        )

    async def test_language_specific_values_are_used(self):
        resolved = await self.resolver.resolve(
            participant_id="doctor@example.com",
            consultation_id="consultation-1",
            role="doctor",
            language="en-US",
        )

        self.assertEqual(
            resolved,
            (
                "Doctor Smith",
                "blood pressure",
                "Meduno",
            ),
        )

    async def test_outsider_receives_no_vocabulary(self):
        resolved = await self.resolver.resolve(
            participant_id="outsider@example.com",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertEqual(resolved, ())

    async def test_swapped_role_receives_no_vocabulary(self):
        resolved = await self.resolver.resolve(
            participant_id="patient@example.com",
            consultation_id="consultation-1",
            role="doctor",
            language="ur",
        )

        self.assertEqual(resolved, ())

    async def test_generic_profile_name_is_not_guessed(self):
        database = self.Session()
        try:
            user = (
                database.query(User)
                .filter(
                    User.email
                    == "patient@example.com"
                )
                .first()
            )
            user.spoken_names_json = "{}"
            database.commit()
        finally:
            database.close()

        resolved = await self.resolver.resolve(
            participant_id="patient@example.com",
            consultation_id="consultation-1",
            role="patient",
            language="ur",
        )

        self.assertNotIn("Shoaib Ahmed", resolved)
        self.assertEqual(
            resolved,
            ("بلڈ پریشر", "میڈونو"),
        )

    def test_unsafe_and_duplicate_terms_are_dropped(self):
        resolved = merge_trusted_vocabulary(
            spoken_names={
                "ur": "میڈونو\u200cہیلتھ",
            },
            consultation_vocabulary={
                "ur": [
                    "میڈونو\u200cہیلتھ",
                    "unsafe\u2060term",
                    "بلڈ پریشر",
                ],
            },
            language="ur",
        )

        self.assertEqual(
            resolved,
            (
                "میڈونو\u200cہیلتھ",
                "بلڈ پریشر",
            ),
        )

    def test_name_survives_the_term_limit(self):
        terms = [
            f"term-{index}"
            for index in range(
                MAX_ASR_VOCABULARY_TERMS + 5
            )
        ]

        resolved = merge_trusted_vocabulary(
            spoken_names={"ur": "شعیب احمد"},
            consultation_vocabulary={"ur": terms},
            language="ur",
        )

        self.assertEqual(
            len(resolved),
            MAX_ASR_VOCABULARY_TERMS,
        )
        self.assertEqual(resolved[0], "شعیب احمد")
        self.assertNotIn("term-15", resolved)

    def test_malformed_json_fails_closed(self):
        resolved = merge_trusted_vocabulary(
            spoken_names="{invalid",
            consultation_vocabulary="{invalid",
            language="ur",
        )

        self.assertEqual(resolved, ())

    def test_serializers_reject_unsafe_values(self):
        with self.assertRaises(ValueError):
            serialize_spoken_names({
                "ur": "unsafe\u2060name",
            })

        with self.assertRaises(ValueError):
            serialize_consultation_vocabulary({
                "ur": ["unsafe\nterm"],
            })

    def test_serializers_keep_unicode_without_escaping(self):
        names = serialize_spoken_names({
            "ur": "شعیب احمد",
        })
        vocabulary = serialize_consultation_vocabulary({
            "ur": ["بلڈ پریشر"],
        })

        self.assertIn("شعیب احمد", names)
        self.assertIn("بلڈ پریشر", vocabulary)


if __name__ == "__main__":
    unittest.main()
