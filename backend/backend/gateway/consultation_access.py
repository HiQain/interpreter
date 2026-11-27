from __future__ import annotations

import asyncio
from collections.abc import Mapping

from .audit import AUDIT_LOG, AuditAction, AuditOutcome
from .database import SessionLocal
from .identity import canonicalize_email
from .models import ConsultationAccess, User
from .trusted_vocabulary import (
    serialize_consultation_vocabulary,
    serialize_spoken_names,
)


class ConsultationDirectory:
    """The consultations one account is a participant in.

    Read only and scoped to the caller, so it cannot be used to discover
    consultations belonging to anyone else.
    """

    def __init__(self, *, session_factory=SessionLocal):
        self.session_factory = session_factory

    async def for_participant(self, participant_id: str) -> list[dict]:
        return await asyncio.to_thread(
            self._for_participant_sync,
            participant_id,
        )

    def _for_participant_sync(self, participant_id: str) -> list[dict]:
        email = canonicalize_email(participant_id)
        if not email:
            return []

        database = self.session_factory()
        try:
            rows = (
                database.query(ConsultationAccess)
                .filter(
                    (ConsultationAccess.patient_email == email)
                    | (ConsultationAccess.doctor_email == email)
                )
                .order_by(ConsultationAccess.consultation_id)
                .all()
            )

            listed = []
            for row in rows:
                # The role belongs to the consultation, not the account:
                # the same person can be a doctor in one and a patient
                # in another.
                is_patient = row.patient_email == email
                listed.append({
                    "consultation_id": row.consultation_id,
                    "role": "patient" if is_patient else "doctor",
                    "counterpart": (
                        row.doctor_email
                        if is_patient
                        else row.patient_email
                    ),
                })

            return listed
        finally:
            database.close()


class ConsultationAccessAuthorizer:
    def __init__(self, *, session_factory=SessionLocal):
        self.session_factory = session_factory

    async def authorize(
        self,
        *,
        participant_id: str,
        room_id: str,
        role: str | None = None,
    ) -> bool:
        return await asyncio.to_thread(
            self._authorize_sync,
            participant_id,
            room_id,
            role,
        )

    def _authorize_sync(
        self,
        participant_id: str,
        room_id: str,
        role: str | None = None,
    ) -> bool:
        participant_id = canonicalize_email(participant_id)
        room_id = str(room_id or "").strip()

        if not participant_id or not room_id:
            return False

        database = self.session_factory()
        try:
            membership = (
                database.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == room_id
                )
                .first()
            )
            participant = (
                database.query(User)
                .filter(User.email == participant_id)
                .first()
            )
            if (
                participant is None
                or not bool(
                    getattr(
                        participant,
                        "email_verified",
                        False,
                    )
                )
            ):
                # Old test doubles and incomplete database rows must
                # never be interpreted as verified accounts.
                return False
        finally:
            database.close()

        if membership is None:
            return False

        if role is not None:
            if not isinstance(role, str):
                return False
            assigned_email = {
                "patient": membership.patient_email,
                "doctor": membership.doctor_email,
            }.get(role.strip().lower())
            return (
                assigned_email is not None
                and participant_id
                == canonicalize_email(assigned_email)
            )

        return participant_id in {
            canonicalize_email(membership.patient_email),
            canonicalize_email(membership.doctor_email),
        }


class ConsultationAccessProvisioningError(RuntimeError):
    pass


class ConsultationAccessProvisioner:
    def __init__(
        self,
        *,
        session_factory=SessionLocal,
        audit=AUDIT_LOG,
    ):
        self.session_factory = session_factory
        self.audit = audit

    async def provision(
        self,
        *,
        consultation_id: str,
        patient_email: str,
        doctor_email: str,
        patient_spoken_names: Mapping[str, str] | None = None,
        doctor_spoken_names: Mapping[str, str] | None = None,
        asr_vocabulary: Mapping[str, list[str]] | None = None,
    ) -> ConsultationAccess:
        access = await asyncio.to_thread(
            self._provision_sync,
            consultation_id,
            patient_email,
            doctor_email,
            patient_spoken_names,
            doctor_spoken_names,
            asr_vocabulary,
        )

        # Who was granted reach into a consultation matters as much as
        # who later walked through the door.
        for participant in (
            access.patient_email,
            access.doctor_email,
        ):
            self.audit.record(
                action=AuditAction.CONSULTATION_GRANT,
                outcome=AuditOutcome.ALLOWED,
                consultation_id=consultation_id,
                participant_id=participant,
            )

        return access

    async def revoke(
        self,
        *,
        consultation_id: str,
    ) -> bool:
        removed = await asyncio.to_thread(
            self._revoke_sync,
            consultation_id,
        )

        if removed:
            self.audit.record(
                action=AuditAction.CONSULTATION_REVOKE,
                outcome=AuditOutcome.ALLOWED,
                consultation_id=consultation_id,
                participant_id=None,
            )

        return removed

    def _revoke_sync(
        self,
        consultation_id: str,
    ) -> bool:
        consultation_id = str(consultation_id or "").strip()

        if not consultation_id:
            raise ConsultationAccessProvisioningError(
                "consultation_id is required"
            )

        database = self.session_factory()
        try:
            access = (
                database.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == consultation_id
                )
                .first()
            )

            if access is None:
                return False

            database.delete(access)
            database.commit()
            return True

        except Exception:
            database.rollback()
            raise
        finally:
            database.close()


    def _provision_sync(
        self,
        consultation_id: str,
        patient_email: str,
        doctor_email: str,
        patient_spoken_names: Mapping[str, str] | None,
        doctor_spoken_names: Mapping[str, str] | None,
        asr_vocabulary: Mapping[str, list[str]] | None,
    ) -> ConsultationAccess:
        consultation_id = str(consultation_id or "").strip()
        patient_email = canonicalize_email(patient_email)
        doctor_email = canonicalize_email(doctor_email)

        try:
            patient_names_json = (
                serialize_spoken_names(patient_spoken_names)
                if patient_spoken_names is not None
                else None
            )
            doctor_names_json = (
                serialize_spoken_names(doctor_spoken_names)
                if doctor_spoken_names is not None
                else None
            )
            vocabulary_json = (
                serialize_consultation_vocabulary(
                    asr_vocabulary
                )
                if asr_vocabulary is not None
                else None
            )
        except ValueError as error:
            raise ConsultationAccessProvisioningError(
                str(error)
            ) from error

        if not consultation_id:
            raise ConsultationAccessProvisioningError(
                "consultation_id is required"
            )
        if not patient_email or not doctor_email:
            raise ConsultationAccessProvisioningError(
                "patient_email and doctor_email are required"
            )
        if patient_email == doctor_email:
            raise ConsultationAccessProvisioningError(
                "Patient and doctor must be different users"
            )

        database = self.session_factory()
        try:
            users = {
                canonicalize_email(user.email): user
                for user in (
                    database.query(User)
                    .filter(
                        User.email.in_(
                            [patient_email, doctor_email]
                        )
                    )
                    .all()
                )
            }

            missing = [
                email
                for email in (patient_email, doctor_email)
                if email not in users
            ]
            if missing:
                raise ConsultationAccessProvisioningError(
                    "Consultation participant does not exist"
                )

            unverified = [
                email
                for email in (
                    patient_email,
                    doctor_email,
                )
                if not users[email].email_verified
            ]
            if unverified:
                raise ConsultationAccessProvisioningError(
                    "Consultation participants must verify "
                    "their email addresses"
                )

            access = (
                database.query(ConsultationAccess)
                .filter(
                    ConsultationAccess.consultation_id
                    == consultation_id
                )
                .first()
            )

            if access is None:
                access = ConsultationAccess(
                    consultation_id=consultation_id,
                    patient_email=patient_email,
                    doctor_email=doctor_email,
                )
                database.add(access)
            else:
                access.patient_email = patient_email
                access.doctor_email = doctor_email

            if patient_names_json is not None:
                users[patient_email].spoken_names_json = (
                    patient_names_json
                )
            if doctor_names_json is not None:
                users[doctor_email].spoken_names_json = (
                    doctor_names_json
                )
            if vocabulary_json is not None:
                access.asr_vocabulary_json = vocabulary_json

            database.commit()
            database.refresh(access)
            return access

        except Exception:
            database.rollback()
            raise
        finally:
            database.close()
