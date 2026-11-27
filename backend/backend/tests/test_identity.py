from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from jose import jwt
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from gateway.auth import (
    MAXIMUM_PASSWORD_LENGTH,
    MINIMUM_PASSWORD_LENGTH,
    PasswordPolicyError,
    validate_new_password,
    verify_password,
)
from gateway.consultation_access import (
    ConsultationAccessAuthorizer,
    ConsultationAccessProvisioner,
)
from gateway.database import Base
from gateway.identity import canonicalize_email
from gateway.interpreter_router import (
    InterpreterTokenAuthenticator,
)
from gateway.rate_limit import RateLimitDecision
from gateway.models import (
    ConsultationAccess,
    ConsultationTranscript,
    User,
)
from gateway.transcript_archive import TranscriptArchive
from gateway.trusted_vocabulary import (
    TrustedASRVocabularyResolver,
)


class EmailCanonicalizationTests(unittest.TestCase):
    def test_normalizes_case_whitespace_and_unicode_width(self):
        self.assertEqual(
            canonicalize_email(
                "  ＳＨＯＡＩＢ＠ＥＸＡＭＰＬＥ．ＣＯＭ  "
            ),
            "shoaib@example.com",
        )

    def test_rejects_empty_non_string_and_control_input(self):
        self.assertEqual(canonicalize_email("   "), "")
        self.assertEqual(canonicalize_email(None), "")
        self.assertEqual(
            canonicalize_email("doctor@\u202eexample.com"),
            "",
        )


class PasswordPolicyTests(unittest.TestCase):
    def test_accepts_long_passphrases_unicode_and_spaces(self):
        password = "میرا محفوظ پاس ورڈ بہت لمبا ہے"

        self.assertEqual(
            validate_new_password(password),
            password,
        )

    def test_rejects_short_passwords(self):
        with self.assertRaisesRegex(
            PasswordPolicyError,
            str(MINIMUM_PASSWORD_LENGTH),
        ):
            validate_new_password(
                "x" * (MINIMUM_PASSWORD_LENGTH - 1)
            )

    def test_rejects_excessively_long_passwords(self):
        with self.assertRaisesRegex(
            PasswordPolicyError,
            str(MAXIMUM_PASSWORD_LENGTH),
        ):
            validate_new_password(
                "x" * (MAXIMUM_PASSWORD_LENGTH + 1)
            )

    def test_rejects_control_characters(self):
        with self.assertRaisesRegex(
            PasswordPolicyError,
            "control characters",
        ):
            validate_new_password(
                "valid-length-password\n"
            )

    def test_signup_schema_enforces_policy(self):
        from gateway.main import SignupSchema

        with self.assertRaises(ValidationError):
            SignupSchema(
                email="patient@example.com",
                name="Patient",
                password="too-short",
            )

        accepted = SignupSchema(
            email="patient@example.com",
            name="Patient",
            password="a sufficiently long passphrase",
        )
        self.assertEqual(
            accepted.password,
            "a sufficiently long passphrase",
        )


class AllowingRateLimiter:
    def __init__(self):
        self.calls = []

    def check(self, *, action, rules):
        self.calls.append((action, rules))
        return RateLimitDecision(
            allowed=True,
            retry_after_seconds=0,
            remaining=1,
        )


class AuthenticationCanonicalizationTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.request = SimpleNamespace(
            client=SimpleNamespace(host="198.51.100.20")
        )
        self.limiter = AllowingRateLimiter()
        self.limiter_patch = patch(
            "gateway.main.auth_rate_limiter",
            self.limiter,
        )
        self.limiter_patch.start()
        self.verification_settings_patch = patch(
            "gateway.main.EMAIL_VERIFICATION_SETTINGS",
            SimpleNamespace(
                enabled=False,
                development_auto_verify=True,
            ),
        )
        self.verification_settings_patch.start()

    def tearDown(self):
        self.verification_settings_patch.stop()
        self.limiter_patch.stop()
        self.engine.dispose()

    def test_signup_login_and_http_token_use_one_identity(self):
        from gateway.main import (
            SignupSchema,
            get_current_user,
            login,
            signup,
        )

        database = self.Session()
        try:
            result = signup(
                SignupSchema(
                    email="  Patient@Example.COM  ",
                    name="Patient",
                    password="correct horse battery staple",
                ),
                request=self.request,
                db=database,
            )
            self.assertEqual(
                result,
                {
                    "message": (
                        "If the address can receive email, "
                        "a verification link has been sent"
                    )
                },
            )

            stored = database.query(User).one()
            self.assertEqual(
                stored.email,
                "patient@example.com",
            )
            self.assertTrue(
                verify_password(
                    "correct horse battery staple",
                    stored.password,
                )
            )

            token_result = login(
                request=self.request,
                form_data=SimpleNamespace(
                    username="PATIENT@example.com",
                    password="correct horse battery staple",
                ),
                db=database,
            )
            self.assertEqual(
                token_result["token_type"],
                "bearer",
            )

            authenticated = get_current_user(
                token_result["access_token"],
                db=database,
            )
            self.assertEqual(
                authenticated.email,
                "patient@example.com",
            )
        finally:
            database.close()

    def test_signup_schema_rejects_invalid_email_format(self):
        from gateway.main import SignupSchema

        invalid_addresses = [
            "not-an-email",
            "missing-domain@",
            "@missing-local.example",
            "two@@example.com",
        ]

        for address in invalid_addresses:
            with self.subTest(address=address):
                with self.assertRaises(ValidationError):
                    SignupSchema(
                        email=address,
                        name="Invalid",
                        password="not-used",
                    )

    def test_case_variant_duplicate_is_rejected(self):
        from gateway.main import SignupSchema, signup

        database = self.Session()
        try:
            signup(
                SignupSchema(
                    email="duplicate@example.com",
                    name="First",
                    password="first-password-long",
                ),
                request=self.request,
                db=database,
            )

            duplicate_result = signup(
                SignupSchema(
                    email=" DUPLICATE@EXAMPLE.COM ",
                    name="Second",
                    password="second-password-long",
                ),
                request=self.request,
                db=database,
            )

            self.assertEqual(
                duplicate_result,
                {
                    "message": (
                        "If the address can receive email, "
                        "a verification link has been sent"
                    )
                },
            )
            self.assertEqual(
                database.query(User).count(),
                1,
            )
        finally:
            database.close()

    def test_concurrent_duplicate_insert_rolls_back_safely(self):
        from gateway.main import SignupSchema, signup

        database = self.Session()
        try:
            integrity_error = IntegrityError(
                "INSERT INTO users",
                {},
                Exception("unique constraint"),
            )

            with patch.object(
                database,
                "commit",
                side_effect=integrity_error,
            ), patch.object(
                database,
                "rollback",
            ) as rollback:
                result = signup(
                    SignupSchema(
                        email="race@example.com",
                        name="Race",
                        password="race-password-long",
                    ),
                    request=self.request,
                    db=database,
                )

            self.assertEqual(
                result,
                {
                    "message": (
                        "If the address can receive email, "
                        "a verification link has been sent"
                    )
                },
            )
            rollback.assert_called_once_with()
        finally:
            database.close()

    def test_old_http_token_cannot_bypass_verification(self):
        from gateway.auth import ALGORITHM, SECRET_KEY
        from gateway.main import get_current_user

        database = self.Session()
        database.add(
            User(
                email="unverified@example.com",
                name="Unverified",
                password="unused",
                email_verified=False,
            )
        )
        database.commit()

        token = jwt.encode(
            {"sub": "unverified@example.com"},
            SECRET_KEY,
            algorithm=ALGORITHM,
        )

        try:
            with self.assertRaises(HTTPException) as raised:
                get_current_user(token, db=database)

            self.assertEqual(
                raised.exception.status_code,
                403,
            )
            self.assertEqual(
                raised.exception.detail,
                "Email verification required",
            )
        finally:
            database.close()

    def test_websocket_jwt_subject_is_canonicalized(self):
        secret = "phase-05-test-secret-at-least-32-bytes"
        database = self.Session()
        database.add(
            User(
                email="doctor@example.com",
                name="Doctor",
                password="unused",
                email_verified=True,
            )
        )
        database.commit()
        database.close()

        token = jwt.encode(
            {"sub": "  Doctor@Example.COM  "},
            secret,
            algorithm="HS256",
        )
        authenticator = InterpreterTokenAuthenticator(
            session_factory=self.Session,
            secret_key=secret,
            algorithm="HS256",
        )

        self.assertEqual(
            authenticator._authenticate_sync(token),
            "doctor@example.com",
        )


class ServiceIdentityCanonicalizationTests(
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
        database.commit()
        database.close()

    async def asyncTearDown(self):
        self.engine.dispose()

    async def test_mixed_case_provisioning_and_authorization(self):
        access = await ConsultationAccessProvisioner(
            session_factory=self.Session,
        ).provision(
            consultation_id="identity-consultation",
            patient_email=" Patient@Example.COM ",
            doctor_email=" DOCTOR@example.com ",
            patient_spoken_names={
                "ur": "شعیب احمد",
            },
            asr_vocabulary={
                "ur": ["سر درد", "چکر"],
            },
        )

        self.assertEqual(
            access.patient_email,
            "patient@example.com",
        )
        self.assertEqual(
            access.doctor_email,
            "doctor@example.com",
        )

        authorizer = ConsultationAccessAuthorizer(
            session_factory=self.Session,
        )
        self.assertTrue(
            await authorizer.authorize(
                participant_id=" PATIENT@EXAMPLE.COM ",
                room_id="identity-consultation",
                role="patient",
            )
        )
        self.assertTrue(
            await authorizer.authorize(
                participant_id="Doctor@Example.Com",
                room_id="identity-consultation",
                role="doctor",
            )
        )
        self.assertFalse(
            await authorizer.authorize(
                participant_id="Patient@Example.Com",
                room_id="identity-consultation",
                role="doctor",
            )
        )

    async def test_trusted_vocabulary_uses_canonical_identity(self):
        await ConsultationAccessProvisioner(
            session_factory=self.Session,
        ).provision(
            consultation_id="vocabulary-consultation",
            patient_email="PATIENT@example.com",
            doctor_email="doctor@EXAMPLE.com",
            patient_spoken_names={
                "ur": "شعیب احمد",
            },
            asr_vocabulary={
                "ur": ["سر درد", "چکر"],
            },
        )

        vocabulary = await TrustedASRVocabularyResolver(
            session_factory=self.Session,
        ).resolve(
            participant_id=" Patient@Example.COM ",
            consultation_id="vocabulary-consultation",
            role="patient",
            language="ur",
        )

        self.assertEqual(
            vocabulary,
            ("شعیب احمد", "سر درد", "چکر"),
        )

    async def test_transcript_stores_and_reads_canonical_identity(self):
        database = self.Session()
        database.add(
            ConsultationAccess(
                consultation_id="transcript-consultation",
                patient_email="patient@example.com",
                doctor_email="doctor@example.com",
            )
        )
        database.commit()
        database.close()

        archive = TranscriptArchive(
            session_factory=self.Session,
            retain=True,
        )

        self.assertTrue(
            await archive.record(
                consultation_id="transcript-consultation",
                sequence=1,
                direction="doctor-to-patient",
                speaker_id="  Doctor@Example.COM ",
                source_text="Where does it hurt?",
                translated_text="آپ کو درد کہاں ہو رہا ہے؟",
                source_language="en",
                target_language="ur",
            )
        )

        turns = await archive.for_consultation(
            consultation_id="transcript-consultation",
            participant_id=" PATIENT@EXAMPLE.COM ",
        )
        self.assertEqual(len(turns), 1)
        self.assertEqual(
            turns[0]["speaker_id"],
            "doctor@example.com",
        )

        database = self.Session()
        try:
            stored = database.query(
                ConsultationTranscript
            ).one()
            self.assertEqual(
                stored.speaker_id,
                "doctor@example.com",
            )
        finally:
            database.close()


if __name__ == "__main__":
    unittest.main()
