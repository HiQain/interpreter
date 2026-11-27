"""MEDUNO 06K-C1BT-F1: read-only, conservative expiry evidence scanner.

Deliberately does NOT delete, XACK, set locks, or create failure notifications.
An absent ACK receipt is NOT proof of failure. A present Redis stream reference
and absent expired payload together form a *candidate*, requiring an atomic
fencing protocol and durable failure-outbox write in the NEXT phase.
This module is not scheduled or wired to bootstrap.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class ExpiryScanResult:
    examined: int
    candidates: tuple[dict, ...]
    with_ack_receipt: int
    payload_present: int
    ambiguous: int


class ClinicalExpiredReferenceScanner:
    def __init__(self, *, route_store, redis_client):
        if not callable(getattr(route_store, 'list_expired_unresolved_for_recovery', None)):
            raise ValueError('Routing journal lacks bounded expired-route scan')
        for method in ('get', 'xrange'):
            if not callable(getattr(redis_client, method, None)):
                raise ValueError('Redis client lacks ' + method)
        self.route_store = route_store
        self.redis_client = redis_client
        self._after_id = 0

    async def scan_once(self, *, limit: int = 50) -> ExpiryScanResult:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError('Invalid expiry scan limit')
        rows = await self.route_store.list_expired_unresolved_for_recovery(
            limit=limit, after_id=self._after_id,
        )
        if not rows and self._after_id:
            self._after_id = 0
            rows = await self.route_store.list_expired_unresolved_for_recovery(
                limit=limit, after_id=0,
            )
        if len(rows) > limit:
            raise RuntimeError('Unbounded clinical expiry route scan')
        candidates = []
        with_receipt = present = ambiguous = 0
        for item in rows:
            # A Redis/DB exception propagates: NEVER interpret outage as expiry.
            self._after_id = item['id']
            ref, stream = item['payload_ref'], item['stream_key']
            if not isinstance(ref, str) or not isinstance(stream, str):
                raise ValueError('Invalid clinical route type')
            prefix = stream + ':payload:'
            suffix = ref[len(prefix):] if ref.startswith(prefix) else ''
            if len(suffix) != 32 or any(c not in '0123456789abcdef' for c in suffix):
                raise ValueError('Invalid clinical route namespace')
            receipt = await asyncio.to_thread(self.redis_client.get, ref + ':acked')
            if receipt is not None:
                if receipt not in ('1', b'1'):
                    raise RuntimeError('Invalid clinical ACK receipt')
                with_receipt += 1
                continue
            payload = await asyncio.to_thread(self.redis_client.get, ref)
            if payload is not None:
                present += 1
                continue
            # This bounded query is for discovery only: a concurrent ACK or
            # writer can change state immediately after this read.
            entries = await asyncio.to_thread(
                self.redis_client.xrange, stream, min='-', max='+', count=257,
            )
            if len(entries) >= 257:
                ambiguous += 1
                continue
            matching = 0
            for _message_id, fields in entries:
                pointer = fields.get('ref', fields.get(b'ref'))
                if isinstance(pointer, bytes):
                    pointer = pointer.decode('utf-8')
                if pointer == ref:
                    matching += 1
            if matching != 1:
                # Missing stream entry could mean ACK was successful and its
                # 24h receipt has expired; NEVER infer a failure from absence.
                ambiguous += 1
                continue
            # This is *not* an instruction to notify, delete, or XACK.
            candidates.append(dict(item))
        return ExpiryScanResult(
            examined=len(rows), candidates=tuple(candidates),
            with_ack_receipt=with_receipt, payload_present=present,
            ambiguous=ambiguous,
        )
