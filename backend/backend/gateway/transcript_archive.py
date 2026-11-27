"""Keeping, reading and erasing what was said in a consultation.

Retention is off unless the deployment sets MEDUNO_RETAIN_TRANSCRIPTS.
Until now that setting existed in the example environment files but was
read by nothing, so it promised a control that did not exist; this is
what it now governs.

Reads and erases check participation here, not only at the route, so
clinical text cannot be reached by a caller that skips the endpoint.
"""
from __future__ import annotations

import asyncio
import os
import time

from .database import SessionLocal
from .identity import canonicalize_email
from .models import ConsultationAccess, ConsultationTranscript

_TRUE = {"1", "true", "yes", "on"}


class TranscriptAccessDenied(PermissionError):
    pass


def retention_enabled(environment=None) -> bool:
    environment = environment if environment is not None else os.environ
    raw = str(
        environment.get("MEDUNO_RETAIN_TRANSCRIPTS") or ""
    ).strip().lower()
    return raw in _TRUE


class TranscriptArchive:
    def __init__(
        self,
        *,
        session_factory=SessionLocal,
        retain: bool | None = None,
    ):
        self.session_factory = session_factory
        self.retain = (
            retention_enabled() if retain is None else bool(retain)
        )

    async def record(
        self,
        *,
        consultation_id: str,
        sequence: int,
        direction: str,
        speaker_id: str,
        source_text: str,
        translated_text: str,
        source_language: str = "",
        target_language: str = "",
    ) -> bool:
        if not self.retain:
            return False

        source_text = str(source_text or "").strip()
        translated_text = str(translated_text or "").strip()
        if not source_text and not translated_text:
            return False

        return await asyncio.to_thread(
            self._record_sync,
            consultation_id,
            sequence,
            direction,
            speaker_id,
            source_text,
            translated_text,
            source_language,
            target_language,
        )

    def _record_sync(
        self,
        consultation_id,
        sequence,
        direction,
        speaker_id,
        source_text,
        translated_text,
        source_language,
        target_language,
    ) -> bool:
        database = self.session_factory()
        try:
            existing = (
                database.query(ConsultationTranscript)
                .filter(
                    ConsultationTranscript.consultation_id
                    == consultation_id,
                    ConsultationTranscript.direction == direction,
                    ConsultationTranscript.sequence == sequence,
                )
                .first()
            )
            # A retried turn is the same turn.
            if existing is not None:
                return False

            database.add(
                ConsultationTranscript(
                    consultation_id=consultation_id,
                    sequence=sequence,
                    direction=direction,
                    speaker_id=canonicalize_email(speaker_id),
                    source_text=source_text,
                    translated_text=translated_text,
                    source_language=source_language or "",
                    target_language=target_language or "",
                    created_at_ms=time.time() * 1000,
                )
            )
            database.commit()
            return True
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()

    async def for_consultation(
        self,
        *,
        consultation_id: str,
        participant_id: str,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._read_sync,
            consultation_id,
            participant_id,
        )

    def _read_sync(
        self,
        consultation_id: str,
        participant_id: str,
    ) -> list[dict]:
        database = self.session_factory()
        try:
            self._require_participant(
                database,
                consultation_id,
                participant_id,
            )

            rows = (
                database.query(ConsultationTranscript)
                .filter(
                    ConsultationTranscript.consultation_id
                    == consultation_id
                )
                .order_by(
                    ConsultationTranscript.sequence,
                    ConsultationTranscript.id,
                )
                .all()
            )

            return [
                {
                    "sequence": row.sequence,
                    "direction": row.direction,
                    "speaker_id": row.speaker_id,
                    "source_text": row.source_text,
                    "translated_text": row.translated_text,
                    "source_language": row.source_language,
                    "target_language": row.target_language,
                    "at_ms": row.created_at_ms,
                }
                for row in rows
            ]
        finally:
            database.close()

    async def erase(
        self,
        *,
        consultation_id: str,
        participant_id: str,
    ) -> int:
        return await asyncio.to_thread(
            self._erase_sync,
            consultation_id,
            participant_id,
        )

    async def erase_audited(
        self,
        *,
        consultation_id: str,
        participant_id: str,
        audit_writer,
    ) -> int:
        """Atomically delete retained turns and add an audit event."""
        return await asyncio.to_thread(
            self._erase_audited_sync,
            consultation_id,
            participant_id,
            audit_writer,
        )

    def _erase_audited_sync(
        self,
        consultation_id: str,
        participant_id: str,
        audit_writer,
    ) -> int:
        database = self.session_factory()
        persistence_attempted = False
        try:
            # Authorization precedes any destructive operation.
            self._require_participant(
                database,
                consultation_id,
                participant_id,
            )

            # Audit event preparation validates all fields and
            # digests identities before deletion is attempted.
            event = audit_writer.prepare_event(
                action="phi.transcript.erase",
                outcome="success",
                resource_type="consultation",
                actor_identity=participant_id,
                resource_identity=consultation_id,
                reason_code="operation_completed",
            )

            removed = (
                database.query(ConsultationTranscript)
                .filter(
                    ConsultationTranscript.consultation_id
                    == consultation_id
                )
                .delete(synchronize_session=False)
            )

            # Both changes share exactly the same SQLAlchemy
            # transaction. A failed audit insert rolls back DELETE.
            # Separate transcript SQL failures from audit
            # persistence failures. Flush all earlier work first.
            database.flush()

            persistence_attempted = True
            database.add(event)
            database.commit()

            # The DB transaction is already committed.
            # Monitoring must never reverse its HTTP outcome.
            try:
                audit_writer.note_atomic_commit()
            except Exception:
                pass

            return int(removed)

        except Exception:
            database.rollback()

            if persistence_attempted:
                try:
                    audit_writer.note_atomic_persistence_failure()
                except Exception:
                    pass

            raise
        finally:
            database.close()

    def _erase_sync(
        self,
        consultation_id: str,
        participant_id: str,
    ) -> int:
        database = self.session_factory()
        try:
            self._require_participant(
                database,
                consultation_id,
                participant_id,
            )

            removed = (
                database.query(ConsultationTranscript)
                .filter(
                    ConsultationTranscript.consultation_id
                    == consultation_id
                )
                .delete(synchronize_session=False)
            )
            database.commit()
            return int(removed)
        except TranscriptAccessDenied:
            raise
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()

    @staticmethod
    def _require_participant(
        database,
        consultation_id: str,
        participant_id: str,
    ) -> None:
        email = canonicalize_email(participant_id)
        membership = (
            database.query(ConsultationAccess)
            .filter(
                ConsultationAccess.consultation_id == consultation_id
            )
            .first()
        )

        if membership is None or email not in {
            canonicalize_email(membership.patient_email),
            canonicalize_email(membership.doctor_email),
        }:
            raise TranscriptAccessDenied(
                "Not a participant in this consultation"
            )
