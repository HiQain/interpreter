"""Canonicalize stored email identities.

Revision ID: f4c8d2a91b60
Revises: e8b4a1c7d390
"""
from typing import Sequence, Union
import unicodedata

from alembic import op
import sqlalchemy as sa


revision: str = "f4c8d2a91b60"
down_revision: Union[str, Sequence[str], None] = (
    "e8b4a1c7d390"
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _canonicalize_email(value: object) -> str:
    if not isinstance(value, str):
        return ""

    canonical = (
        unicodedata.normalize("NFKC", value)
        .strip()
        .casefold()
    )

    if not canonical:
        return ""

    if any(
        unicodedata.category(character).startswith("C")
        for character in canonical
    ):
        return ""

    return canonical


def _identity_rows(connection):
    users = connection.execute(
        sa.text("SELECT id, email FROM users ORDER BY id")
    ).mappings().all()

    access = connection.execute(
        sa.text(
            "SELECT id, patient_email, doctor_email "
            "FROM consultation_access ORDER BY id"
        )
    ).mappings().all()

    transcripts = connection.execute(
        sa.text(
            "SELECT id, speaker_id "
            "FROM consultation_transcripts ORDER BY id"
        )
    ).mappings().all()

    return users, access, transcripts


def _build_update_plan(connection):
    users, access, transcripts = _identity_rows(connection)

    canonical_owners: dict[str, int] = {}
    user_updates: list[tuple[int, str]] = []

    for row in users:
        canonical = _canonicalize_email(row["email"])
        if not canonical:
            raise RuntimeError(
                "Email canonicalization migration found an "
                "invalid user identity"
            )

        existing_owner = canonical_owners.get(canonical)
        if (
            existing_owner is not None
            and existing_owner != row["id"]
        ):
            raise RuntimeError(
                "Email canonicalization collision detected; "
                "resolve duplicate accounts before migration"
            )

        canonical_owners[canonical] = row["id"]

        if row["email"] != canonical:
            user_updates.append((row["id"], canonical))

    access_updates: list[tuple[int, str, str]] = []

    for row in access:
        patient = _canonicalize_email(row["patient_email"])
        doctor = _canonicalize_email(row["doctor_email"])

        if not patient or not doctor:
            raise RuntimeError(
                "Email canonicalization migration found an "
                "invalid consultation identity"
            )
        if patient == doctor:
            raise RuntimeError(
                "Email canonicalization would assign both "
                "consultation roles to one identity"
            )

        if (
            row["patient_email"] != patient
            or row["doctor_email"] != doctor
        ):
            access_updates.append(
                (row["id"], patient, doctor)
            )

    transcript_updates: list[tuple[int, str]] = []

    for row in transcripts:
        speaker = _canonicalize_email(row["speaker_id"])
        if not speaker:
            raise RuntimeError(
                "Email canonicalization migration found an "
                "invalid transcript speaker identity"
            )

        if row["speaker_id"] != speaker:
            transcript_updates.append(
                (row["id"], speaker)
            )

    return user_updates, access_updates, transcript_updates


def upgrade():
    connection = op.get_bind()

    (
        user_updates,
        access_updates,
        transcript_updates,
    ) = _build_update_plan(connection)

    # All validation and collision detection happens before the
    # first write, so a bad legacy record cannot leave a partially
    # canonicalized identity graph.
    for user_id, email in user_updates:
        connection.execute(
            sa.text(
                "UPDATE users SET email = :email "
                "WHERE id = :user_id"
            ),
            {
                "email": email,
                "user_id": user_id,
            },
        )

    for access_id, patient, doctor in access_updates:
        connection.execute(
            sa.text(
                "UPDATE consultation_access "
                "SET patient_email = :patient, "
                "doctor_email = :doctor "
                "WHERE id = :access_id"
            ),
            {
                "patient": patient,
                "doctor": doctor,
                "access_id": access_id,
            },
        )

    for transcript_id, speaker in transcript_updates:
        connection.execute(
            sa.text(
                "UPDATE consultation_transcripts "
                "SET speaker_id = :speaker "
                "WHERE id = :transcript_id"
            ),
            {
                "speaker": speaker,
                "transcript_id": transcript_id,
            },
        )


def downgrade():
    # Original casing and compatibility characters cannot be
    # reconstructed after canonicalization. The normalized values
    # remain valid for the previous schema, so downgrade is a
    # deliberate data no-op.
    pass
