"""06K-C1BT-F4: manual/staging-only outbox-verified expiry cleanup.

A fenced, expired, unique Redis reference is removable only after a matching
committed PostgreSQL failure-outbox row. Conservatively block any known sibling
retry attempt. This is NOT a general-purpose scheduler or production arbiter.
Only use with all consumers running the journalled ACK Lua and one group/stream.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

# Lua is atomic, but Lua errors do not roll back writes: perform all validation
# BEFORE XACK/XDEL. The :cleaned marker permits retry after lost SQL commit.
_CLEANUP_SCRIPT = """
local stream=KEYS[1]
local ref=KEYS[2]
local group=ARGV[1]
local prefix=stream .. ':payload:'
if string.sub(ref,1,string.len(prefix)) ~= prefix
   or string.len(ref) ~= string.len(prefix)+32
   or not string.match(string.sub(ref,string.len(prefix)+1),'^[0-9a-f]+$') then
  return 'INVALID_REFERENCE'
end
if redis.call('GET',ref .. ':acked') then return 'ACKED' end
if redis.call('GET',ref .. ':expiry-fence') ~= '1' then return 'FENCE_MISSING' end
if redis.call('GET',ref) then return 'PAYLOAD_PRESENT' end
if redis.call('GET',ref .. ':cleaned') == '1' then return 'ALREADY_CLEANED' end
local entries=redis.call('XRANGE',stream,'-','+','COUNT',257)
if #entries>=257 then return 'AMBIGUOUS' end
local count=0
local message_id=nil
for i=1,#entries do
  local fields=entries[i][2]
  for j=1,#fields,2 do
    if fields[j]=='ref' and fields[j+1]==ref then
      count=count+1
      message_id=entries[i][1]
    end
  end
end
if count~=1 then return 'AMBIGUOUS' end
local ok, groups=pcall(redis.call,'XINFO','GROUPS',stream)
if not ok or #groups~=1 then return 'GROUP_AMBIGUOUS' end
local actual=nil
for i=1,#groups[1],2 do
  if groups[1][i]=='name' then actual=groups[1][i+1] end
end
if actual~=group then return 'GROUP_AMBIGUOUS' end
-- All guards passed. XACK may return 0 if the event was not delivered yet;
-- the single group's no-PHI reference is still safe to delete after outbox.
redis.call('XACK',stream,group,message_id)
redis.call('XDEL',stream,message_id)
redis.call('SET',ref .. ':cleaned','1','PX',86400000)
return 'CLEANED'
"""

@dataclass(frozen=True)
class CleanupResult:
    status: str
    route_completed: bool = False

class ClinicalExpiryCleanup:
    def __init__(self, *, route_store, failure_outbox_store, redis_client, consumer_group: str):
        for obj, names in ((route_store, ('expired_route','mark_completed','has_sibling_attempt')),
                           (failure_outbox_store, ('has_durable_expiry_failure',)),
                           (redis_client, ('eval',))):
            for name in names:
                if not callable(getattr(obj,name,None)):
                    raise ValueError('Missing guarded cleanup API: '+name)
        if not isinstance(consumer_group,str) or not consumer_group.strip():
            raise ValueError('Consumer group required')
        self.routes=route_store
        self.outbox=failure_outbox_store
        self.redis=redis_client
        self.group=consumer_group

    async def cleanup_one(self, *, payload_ref: str, stream_key: str) -> CleanupResult:
        if not isinstance(stream_key,str) or not isinstance(payload_ref,str):
            raise ValueError('Invalid clinical cleanup reference')
        prefix=stream_key+':payload:'
        suffix=payload_ref[len(prefix):] if payload_ref.startswith(prefix) else ''
        if len(suffix)!=32 or any(c not in '0123456789abcdef' for c in suffix):
            raise ValueError('Clinical cleanup reference outside namespace')
        # Re-read database; never trust a previous scanner/caller's classification.
        route=await self.routes.expired_route(payload_ref=payload_ref,stream_key=stream_key)
        if route is None:
            return CleanupResult('NOT_ELIGIBLE')
        if route.get('payload_ref') != payload_ref:
            raise RuntimeError('Mismatched clinical cleanup route')
        ids=('event_id','consultation_id','recipient_id')
        if any(not isinstance(route.get(k),str) or not route[k] for k in ids):
            raise ValueError('Incomplete clinical cleanup route')
        # Conservatively block any known retry/sibling; transactionally safe
        # arbitration across future retries remains a separate prerequisite.
        if await self.routes.has_sibling_attempt(
                event_id=route['event_id'],consultation_id=route['consultation_id'],
                payload_ref=payload_ref):
            return CleanupResult('SIBLING_AMBIGUOUS')
        committed=await self.outbox.has_durable_expiry_failure(
            event_id=route['event_id'],consultation_id=route['consultation_id'],
            recipient_id=route['recipient_id'])
        if not committed:
            return CleanupResult('OUTBOX_NOT_DURABLE')
        state=await asyncio.to_thread(self.redis.eval,_CLEANUP_SCRIPT,2,
                                      stream_key,payload_ref,self.group)
        if isinstance(state,bytes):
            state=state.decode('utf-8')
        if state not in ('CLEANED','ALREADY_CLEANED'):
            if state not in ('INVALID_REFERENCE','ACKED','FENCE_MISSING','PAYLOAD_PRESENT',
                             'AMBIGUOUS','GROUP_AMBIGUOUS'):
                raise RuntimeError('Unexpected Redis cleanup result')
            return CleanupResult(state)
        # A DB outage here is retriable: Redis :cleaned receipt survives 24h.
        changed=await self.routes.mark_completed(payload_ref=payload_ref,stream_key=stream_key)
        if not changed:
            raise RuntimeError('Redis cleanup completed but route journal not finalized')
        return CleanupResult(state,route_completed=True)
