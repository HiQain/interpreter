"""06K-C1BT-A: durable routing journal; NOT YET wired to clinical Redis.

A successful register must precede clinical reference publication once wired.
On Redis publish failure a route can be orphaned; reconciliation MUST check the
actual Redis stream reference before creating a failure notification.
Never purge unresolved routes until failure-outbox reconciliation is durable.
"""
from __future__ import annotations

import asyncio
import time
from sqlalchemy.exc import IntegrityError
from .database import SessionLocal
from .models import ClinicalEventRoute


class ClinicalEventRouteStore:
    def __init__(self, *, session_factory=SessionLocal, clock_ms=None):
        self.session_factory = session_factory
        self.clock_ms = clock_ms or (lambda: time.time() * 1000)

    @staticmethod
    def _validate_text(value, limit, label):
        if not isinstance(value, str) or not 0 < len(value) <= limit:
            raise ValueError("Invalid clinical route " + label)
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError("Invalid clinical route " + label)

    async def register(self, *, payload_ref: str, stream_key: str,
                       event_id: str, consultation_id: str, recipient_id: str,
                       payload_deadline_ms: float, route_expires_at_ms: float) -> bool:
        self._validate_text(stream_key, 255, "stream key")
        self._validate_text(payload_ref, 512, "payload reference")
        self._validate_text(event_id, 64, "event ID")
        self._validate_text(consultation_id, 255, "consultation ID")
        self._validate_text(recipient_id, 255, "recipient ID")
        if not payload_ref.startswith(stream_key + ":payload:"):
            raise ValueError("Clinical route reference outside stream namespace")
        suffix = payload_ref[len(stream_key + ":payload:"):]
        if len(suffix) != 32 or any(c not in "0123456789abcdef" for c in suffix):
            raise ValueError("Clinical payload reference must have random hex suffix")
        now = float(self.clock_ms())
        payload_deadline_ms = float(payload_deadline_ms)
        route_expires_at_ms = float(route_expires_at_ms)
        if not (now < payload_deadline_ms <= now + 3_600_000):
            raise ValueError("Clinical payload deadline outside allowed window")
        if not (payload_deadline_ms < route_expires_at_ms <= now + 86_400_000):
            raise ValueError("Clinical routing metadata retention invalid")
        return await asyncio.to_thread(
            self._register_sync, payload_ref, stream_key, event_id,
            consultation_id, recipient_id, payload_deadline_ms,
            route_expires_at_ms)

    def _register_sync(self, payload_ref, stream_key, event_id, consultation_id,
                       recipient_id, payload_deadline_ms, route_expires_at_ms):
        db = self.session_factory()
        try:
            db.add(ClinicalEventRoute(
                payload_ref=payload_ref, stream_key=stream_key,
                event_id=event_id, consultation_id=consultation_id,
                recipient_id=recipient_id,
                payload_deadline_ms=payload_deadline_ms,
                route_expires_at_ms=route_expires_at_ms,
            ))
            db.commit()
            return True
        except IntegrityError:
            db.rollback()
            row = db.query(ClinicalEventRoute).filter_by(payload_ref=payload_ref).one_or_none()
            if row and (
                row.stream_key, row.event_id, row.consultation_id,
                row.recipient_id, row.payload_deadline_ms, row.route_expires_at_ms,
            ) == (
                stream_key, event_id, consultation_id, recipient_id,
                payload_deadline_ms, route_expires_at_ms,
            ):
                return False
            raise
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    async def expired_route(self, *, payload_ref: str, stream_key: str) -> dict | None:
        """Return an expired, unresolved intent; caller MUST verify Redis state.

        This is an internal cleanup API, never exposed directly to a client.
        A found row is NOT by itself evidence that publication succeeded.
        """
        self._validate_text(payload_ref, 512, "payload reference")
        self._validate_text(stream_key, 255, "stream key")
        return await asyncio.to_thread(
            self._expired_route_sync, payload_ref, stream_key, float(self.clock_ms()))

    def _expired_route_sync(self, payload_ref, stream_key, now):
        db = self.session_factory()
        try:
            row = (db.query(ClinicalEventRoute)
                   .filter(ClinicalEventRoute.payload_ref == payload_ref,
                           ClinicalEventRoute.stream_key == stream_key,
                           ClinicalEventRoute.completed_at_ms.is_(None),
                           ClinicalEventRoute.payload_deadline_ms <= now,
                           ClinicalEventRoute.route_expires_at_ms > now)
                   .one_or_none())
            if row is None:
                return None
            return {"event_id": row.event_id,
                    "consultation_id": row.consultation_id,
                    "recipient_id": row.recipient_id,
                    "payload_ref": row.payload_ref}
        finally:
            db.close()

    async def mark_completed(self, *, payload_ref: str, stream_key: str) -> bool:
        """Call ONLY after successful ACK, or after durable failure-outbox + cleanup."""
        self._validate_text(payload_ref, 512, "payload reference")
        self._validate_text(stream_key, 255, "stream key")
        return await asyncio.to_thread(
            self._complete_sync, payload_ref, stream_key, float(self.clock_ms()))

    def _complete_sync(self, payload_ref, stream_key, now):
        db = self.session_factory()
        try:
            changed = (db.query(ClinicalEventRoute)
                       .filter(ClinicalEventRoute.payload_ref == payload_ref,
                               ClinicalEventRoute.stream_key == stream_key,
                               ClinicalEventRoute.completed_at_ms.is_(None))
                       .update({ClinicalEventRoute.completed_at_ms: now},
                               synchronize_session=False))
            db.commit()
            return bool(changed)
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    async def list_unresolved_for_ack(self, *, limit: int = 100, after_id: int = 0) -> list[dict]:
        """Bounded metadata-only scan; no clinical payload or Redis calls.

        An absent receipt must never be interpreted as a failed delivery.
        Rows remain unresolved for a separate expiry reconciliation protocol.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Invalid clinical ACK reconciliation batch limit")
        if isinstance(after_id, bool) or not isinstance(after_id, int) or after_id < 0:
            raise ValueError("Invalid clinical ACK reconciliation cursor")
        return await asyncio.to_thread(self._list_unresolved_for_ack_sync, limit, after_id)

    def _list_unresolved_for_ack_sync(self, limit, after_id):
        db = self.session_factory()
        try:
            rows = (db.query(ClinicalEventRoute)
                    .filter(ClinicalEventRoute.completed_at_ms.is_(None),
                            ClinicalEventRoute.id > after_id)
                    .order_by(ClinicalEventRoute.id)
                    .limit(limit).all())
            return [dict(id=row.id, payload_ref=row.payload_ref, stream_key=row.stream_key)
                    for row in rows]
        finally:
            db.close()

    async def list_expired_unresolved_for_recovery(self, *, limit: int = 50,
                                                    after_id: int = 0) -> list[dict]:
        """Scan only unresolved expired payloads whose route TTL is still valid.

        This is candidate discovery, NEVER authority to send a notification or
        delete a Redis message. That requires a fenced outbox-first protocol.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Invalid clinical expiry scan limit")
        if isinstance(after_id, bool) or not isinstance(after_id, int) or after_id < 0:
            raise ValueError("Invalid clinical expiry scan cursor")
        return await asyncio.to_thread(
            self._list_expired_unresolved_for_recovery_sync, limit, after_id,
            float(self.clock_ms()),
        )

    def _list_expired_unresolved_for_recovery_sync(self, limit, after_id, now):
        db = self.session_factory()
        try:
            rows = (db.query(ClinicalEventRoute)
                    .filter(ClinicalEventRoute.completed_at_ms.is_(None),
                            ClinicalEventRoute.payload_deadline_ms <= now,
                            ClinicalEventRoute.route_expires_at_ms > now,
                            ClinicalEventRoute.id > after_id)
                    .order_by(ClinicalEventRoute.id)
                    .limit(limit).all())
            return [dict(id=row.id, payload_ref=row.payload_ref,
                         stream_key=row.stream_key, event_id=row.event_id,
                         consultation_id=row.consultation_id,
                         recipient_id=row.recipient_id)
                    for row in rows]
        finally:
            db.close()


    async def has_sibling_attempt(self, *, event_id: str, consultation_id: str, payload_ref: str) -> bool:
        """Conservative sibling check; never assume another attempt is safe to fail."""
        self._validate_text(event_id, 64, "event ID")
        self._validate_text(consultation_id, 255, "consultation ID")
        self._validate_text(payload_ref, 512, "payload reference")
        return await asyncio.to_thread(self._has_sibling_attempt_sync,
                                       event_id, consultation_id, payload_ref)

    def _has_sibling_attempt_sync(self, event_id, consultation_id, payload_ref):
        db = self.session_factory()
        try:
            return (db.query(ClinicalEventRoute.id)
                    .filter(ClinicalEventRoute.event_id == event_id,
                            ClinicalEventRoute.consultation_id == consultation_id,
                            ClinicalEventRoute.payload_ref != payload_ref)
                    .first() is not None)
        finally:
            db.close()

    async def purge_completed_expired(self) -> int:
        """Never purge unresolved records: those need durable reconciliation."""
        return await asyncio.to_thread(self._purge_sync, float(self.clock_ms()))

    def _purge_sync(self, now):
        db = self.session_factory()
        try:
            n = (db.query(ClinicalEventRoute)
                 .filter(ClinicalEventRoute.completed_at_ms.is_not(None),
                         ClinicalEventRoute.route_expires_at_ms <= now)
                 .delete(synchronize_session=False))
            db.commit()
            return n
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()
