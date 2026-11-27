"""Fail-closed minimal persistence boundary for clinical failure notifications.

NOT YET connected to the Redis cleanup scheduler or WebSocket replay.
"""
from __future__ import annotations

import asyncio
import time
from sqlalchemy.exc import IntegrityError
from .database import SessionLocal
from .models import ClinicalFailureOutbox


ALLOWED_FAILURE_CODES = frozenset({
    "clinical_input_expired", "clinical_output_expired",
    "voice_stream_incomplete", "clinical_retention_expired",
})


class ClinicalFailureOutboxStore:
    def __init__(self, *, session_factory=SessionLocal, clock_ms=None):
        self.session_factory = session_factory
        self.clock_ms = clock_ms or (lambda: time.time() * 1000)

    async def record(self, *, event_id: str, consultation_id: str,
                     recipient_id: str, reason_code: str,
                     expires_at_ms: float) -> bool:
        if reason_code not in ALLOWED_FAILURE_CODES:
            raise ValueError("Unapproved clinical failure reason code")
        if not all(isinstance(v, str) and 0 < len(v) <= limit
                   for v, limit in ((event_id,64),(consultation_id,255),(recipient_id,255))):
            raise ValueError("Invalid clinical failure routing reference")
        now=float(self.clock_ms())
        deadline=float(expires_at_ms)
        if not (now < deadline <= now + 86_400_000):
            raise ValueError("Invalid clinical failure notification deadline")
        return await asyncio.to_thread(
            self._record_sync, event_id, consultation_id,
            recipient_id, reason_code, now, deadline)

    async def pending_for(self, *, consultation_id: str, recipient_id: str,
                          limit: int = 50) -> list[dict]:
        """Only call after independently verifying consultation membership.

        Reconnect replay must reauthorize before invoking this function.
        Reading never marks a message as delivered.
        """
        self._validate_route(consultation_id, recipient_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Invalid outbox page size")
        return await asyncio.to_thread(
            self._pending_sync, consultation_id, recipient_id,
            float(self.clock_ms()), limit,
        )

    def _pending_sync(self, consultation_id, recipient_id, now, limit):
        db = self.session_factory()
        try:
            rows = (db.query(ClinicalFailureOutbox)
                    .filter(ClinicalFailureOutbox.consultation_id == consultation_id,
                            ClinicalFailureOutbox.recipient_id == recipient_id,
                            ClinicalFailureOutbox.delivered_at_ms.is_(None),
                            ClinicalFailureOutbox.expires_at_ms > now)
                    .order_by(ClinicalFailureOutbox.id)
                    .limit(limit).all())
            return [dict(event_id=row.event_id, reason_code=row.reason_code)
                    for row in rows]
        finally:
            db.close()

    async def acknowledge(self, *, consultation_id: str, recipient_id: str,
                          event_id: str) -> bool:
        """Record client-confirmed delivery, never mere WebSocket send success.

        Caller MUST authenticate the WebSocket and reauthorize consultation
        membership, and validate the client acknowledgement's event_id.
        """
        self._validate_route(consultation_id, recipient_id)
        if not isinstance(event_id, str) or not 0 < len(event_id) <= 64:
            raise ValueError("Invalid failure event reference")
        return await asyncio.to_thread(
            self._acknowledge_sync, consultation_id, recipient_id,
            event_id, float(self.clock_ms()),
        )

    def _acknowledge_sync(self, consultation_id, recipient_id, event_id, now):
        db = self.session_factory()
        try:
            updated = (db.query(ClinicalFailureOutbox)
                       .filter(ClinicalFailureOutbox.consultation_id == consultation_id,
                               ClinicalFailureOutbox.recipient_id == recipient_id,
                               ClinicalFailureOutbox.event_id == event_id,
                               ClinicalFailureOutbox.delivered_at_ms.is_(None),
                               ClinicalFailureOutbox.expires_at_ms > now)
                       .update({ClinicalFailureOutbox.delivered_at_ms: now},
                               synchronize_session=False))
            db.commit()
            return bool(updated)
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    async def purge_expired(self) -> int:
        """Remove expired routing metadata irrespective of delivery state."""
        return await asyncio.to_thread(self._purge_expired_sync,
                                       float(self.clock_ms()))

    def _purge_expired_sync(self, now):
        db = self.session_factory()
        try:
            deleted = (db.query(ClinicalFailureOutbox)
                       .filter(ClinicalFailureOutbox.expires_at_ms <= now)
                       .delete(synchronize_session=False))
            db.commit()
            return deleted
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _validate_route(consultation_id, recipient_id):
        if not all(isinstance(value, str) and 0 < len(value) <= 255
                   for value in (consultation_id, recipient_id)):
            raise ValueError("Invalid clinical outbox routing reference")


    async def has_durable_expiry_failure(self, *, event_id: str, consultation_id: str, recipient_id: str) -> bool:
        """Verify exact committed, unexpired outbox row. Never trust caller claim."""
        self._validate_route(consultation_id, recipient_id)
        if not isinstance(event_id, str) or not 0 < len(event_id) <= 64:
            raise ValueError("Invalid clinical failure event reference")
        return await asyncio.to_thread(
            self._has_durable_expiry_failure_sync, event_id, consultation_id,
            recipient_id, float(self.clock_ms()))

    def _has_durable_expiry_failure_sync(self, event_id, consultation_id, recipient_id, now):
        db = self.session_factory()
        try:
            return (db.query(ClinicalFailureOutbox.id)
                    .filter(ClinicalFailureOutbox.event_id == event_id,
                            ClinicalFailureOutbox.consultation_id == consultation_id,
                            ClinicalFailureOutbox.recipient_id == recipient_id,
                            ClinicalFailureOutbox.reason_code == 'clinical_retention_expired',
                            ClinicalFailureOutbox.expires_at_ms > now)
                    .first() is not None)
        finally:
            db.close()

    def _record_sync(self, event_id, consultation_id, recipient_id,
                     reason_code, now, deadline):
        db=self.session_factory()
        try:
            db.add(ClinicalFailureOutbox(
                event_id=event_id, consultation_id=consultation_id,
                recipient_id=recipient_id, reason_code=reason_code,
                created_at_ms=now, expires_at_ms=deadline))
            db.commit()
            return True
        except IntegrityError:
            db.rollback()
            # Only report idempotency for the same immutable routing intent.
            row=db.query(ClinicalFailureOutbox).filter_by(
                event_id=event_id, recipient_id=recipient_id).one_or_none()
            if row and row.consultation_id==consultation_id and row.reason_code==reason_code:
                return False
            raise
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()
