"""MEDUNO 06K-C1BT-F2: manual/staging-only fenced failure persistence.

A read-only scanner candidate is not proof of failure. This module rechecks
PostgreSQL and uses a single Redis Lua operation to fence the exact stream
reference against the *journalled* ACK script. Only then is the minimal
failure outbox written. Fencing is retryable if the database is unavailable.

NOT an automatic scheduler or Redis cleanup. Route completion must be deferred
until durable outbox AND safe Redis cleanup are done. All workers must use the
journalled ACK mode before this coordinator may be enabled.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass


# Script is intentionally read-only except for the bounded opaque fence key.
# Redis Lua executes atomically against the journalled ACK script.
# Stream admission limit is 256; a larger stream is ambiguous, not eligible.
_EXPIRY_FENCE_SCRIPT = """
local stream=KEYS[1]
local ref=KEYS[2]
local receipt=ref .. ':acked'
local fence=ref .. ':expiry-fence'
local prefix=stream .. ':payload:'
if string.sub(ref,1,string.len(prefix)) ~= prefix
   or string.len(ref) ~= string.len(prefix)+32
   or not string.match(string.sub(ref,string.len(prefix)+1), '^[0-9a-f]+$') then
  return redis.error_reply('MEDUNO_EXPIRY_INVALID_REFERENCE')
end
if redis.call('EXISTS',receipt)==1 then return 'ACKED' end
if redis.call('EXISTS',ref)==1 then return 'PAYLOAD_PRESENT' end
local entries=redis.call('XRANGE',stream,'-','+','COUNT',257)
if #entries>=257 then return 'AMBIGUOUS' end
local count=0
for i=1,#entries do
  local fields=entries[i][2]
  for j=1,#fields,2 do
    if fields[j]=='ref' and fields[j+1]==ref then count=count+1 end
  end
end
if count~=1 then return 'AMBIGUOUS' end
-- A 24h fence outlives the short payload TTL; it contains no PHI.
redis.call('SET',fence,'1','NX','PX',86400000)
return 'FENCED'
"""


@dataclass(frozen=True)
class ExpiryFenceResult:
    status: str
    outbox_recorded: bool = False


class ClinicalExpiryFenceCoordinator:
    def __init__(self, *, route_store, failure_outbox_store, redis_client, clock_ms=None):
        for obj, names in (
            (route_store, ('expired_route',)),
            (failure_outbox_store, ('record',)),
            (redis_client, ('eval',)),
        ):
            for name in names:
                if not callable(getattr(obj, name, None)):
                    raise ValueError('Missing expiry coordination API: ' + name)
        self.routes = route_store
        self.outbox = failure_outbox_store
        self.redis = redis_client
        self.clock_ms = clock_ms

    async def fence_and_record(self, *, candidate: dict) -> ExpiryFenceResult:
        """One candidate only. No Redis XACK/XDEL or route completion.

        Failure records are written only after the fence; on DB outage, the
        fence remains to prevent a competing journalled ACK and allows retry.
        """
        if not isinstance(candidate, dict):
            raise ValueError('Invalid expiry candidate')
        ref = candidate.get('payload_ref')
        stream = candidate.get('stream_key')
        if not isinstance(stream, str) or not isinstance(ref, str):
            raise ValueError('Invalid expiry route reference')
        prefix = stream + ':payload:'
        suffix = ref[len(prefix):] if ref.startswith(prefix) else ''
        if len(suffix)!=32 or any(c not in '0123456789abcdef' for c in suffix):
            raise ValueError('Invalid expiry route namespace')
        # SQL recheck protects against stale scanner outputs and expired route TTL.
        route = await self.routes.expired_route(payload_ref=ref, stream_key=stream)
        if route is None:
            return ExpiryFenceResult('NOT_ELIGIBLE')
        for field in ('event_id','consultation_id','recipient_id','payload_ref'):
            if not isinstance(route.get(field), str) or not route[field]:
                raise ValueError('Invalid durable clinical routing data')
        if route['payload_ref'] != ref:
            raise RuntimeError('Mismatched durable route')
        # The Redis Lua fence and journalled worker ACK Lua execute atomically.
        state = await asyncio.to_thread(self.redis.eval, _EXPIRY_FENCE_SCRIPT,
                                        2, stream, ref)
        if isinstance(state, bytes):
            state = state.decode('utf-8')
        if state in ('ACKED', 'PAYLOAD_PRESENT', 'AMBIGUOUS'):
            return ExpiryFenceResult(state)
        if state != 'FENCED':
            raise RuntimeError('Unexpected Redis expiry fence status')
        # A durable failure outbox is mandatory BEFORE any later Redis cleanup.
        # Short finite retention; no raw audio/transcription stored.
        if self.clock_ms is None:
            import time
            now_ms = time.time() * 1000
        else:
            now_ms = float(self.clock_ms())
        created = await self.outbox.record(
            event_id=route['event_id'],
            consultation_id=route['consultation_id'],
            recipient_id=route['recipient_id'],
            reason_code='clinical_retention_expired',
            expires_at_ms=now_ms + 3_600_000,
        )
        return ExpiryFenceResult('OUTBOX_DURABLE', bool(created))
