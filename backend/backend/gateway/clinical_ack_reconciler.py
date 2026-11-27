"""06K-C1BT-E: Manual/staging ACK-receipt reconciliation only.

An ACK receipt is written by a Redis Lua transaction together with XACK/XDEL.
It proves that Redis ACK succeeded even if PostgreSQL completion then failed.
Never treat a missing/expired receipt as evidence of clinical failure.
No scheduler, Redis cleanup or failure outbox integration is installed here.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class AckReconcileResult:
    examined: int
    completed: int
    without_receipt: int
    already_completed: int


class ClinicalAckReconciler:
    def __init__(self, *, route_store, redis_client):
        if not callable(getattr(route_store, 'list_unresolved_for_ack', None)):
            raise ValueError('Routing journal lacks bounded ACK scan')
        if not callable(getattr(route_store, 'mark_completed', None)):
            raise ValueError('Routing journal lacks completion method')
        if not callable(getattr(redis_client, 'get', None)):
            raise ValueError('Redis client lacks GET')
        self.route_store = route_store
        self.redis_client = redis_client
        # In-memory scan cursor rotates through unresolved records, avoiding
        # starvation when old records have no receipts. A restart can rescan.
        self._after_id = 0

    async def reconcile_once(self, *, limit: int = 100) -> AckReconcileResult:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError('Invalid clinical ACK reconciliation batch limit')
        rows = await self.route_store.list_unresolved_for_ack(limit=limit, after_id=self._after_id)
        if not rows and self._after_id:
            self._after_id = 0
            rows = await self.route_store.list_unresolved_for_ack(limit=limit, after_id=0)
        if len(rows) > limit:
            raise RuntimeError('Unbounded clinical routing-store response')
        completed = without_receipt = already_completed = 0
        for item in rows:
            self._after_id = item["id"]
            ref = item['payload_ref']
            stream = item['stream_key']
            if not isinstance(stream, str) or not isinstance(ref, str) or not ref.startswith(stream + ':payload:'):
                raise ValueError('Clinical route reference outside stream namespace')
            suffix = ref[len(stream + ':payload:'):]
            if len(suffix) != 32 or any(c not in '0123456789abcdef' for c in suffix):
                raise ValueError('Invalid clinical route reference')
            # A Redis outage must propagate; it is NOT a missing ACK receipt.
            receipt = await asyncio.to_thread(self.redis_client.get, ref + ':acked')
            if receipt is None:
                without_receipt += 1
                continue
            if receipt != '1' and receipt != b'1':
                raise RuntimeError('Invalid clinical ACK receipt value')
            # PostgreSQL failure must propagate, leaving route unresolved.
            changed = await self.route_store.mark_completed(payload_ref=ref, stream_key=stream)
            if changed:
                completed += 1
            else:
                # Another reconciler or live ACK may have completed it.
                already_completed += 1
        return AckReconcileResult(
            examined=len(rows), completed=completed,
            without_receipt=without_receipt, already_completed=already_completed,
        )
