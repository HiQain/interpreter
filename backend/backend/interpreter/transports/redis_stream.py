from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import replace
from typing import Any

from ..events import (
    EventDelivery,
    InterpreterEvent,
    StreamName,
)


class TransportConfigurationError(RuntimeError):
    pass


# Atomic ACK + removal; do not remove a payload unless THIS group ACKs it.
# Current live streams have a single consumer group each. Do not use for
# multiple independent groups without designing a fan-out retention policy.
_ACK_DELETE_SCRIPT = """
local acked = redis.call('XACK', KEYS[1], ARGV[1], ARGV[2])
if acked == 1 then
    redis.call('XDEL', KEYS[1], ARGV[2])
end
return acked
"""

# Dead letters may contain PHI. Bound message count even under continuous
# error traffic; expire the stream after inactivity. A separate timed purge
# policy is still required for strict maximum age during continuous writes.
DEAD_LETTER_MAX_MESSAGES = 100
DEAD_LETTER_IDLE_TTL_SECONDS = 3600

# Live queues must never trim pending patient events. Reject additional
# publications atomically when the count reaches this cap. This is an
# admission limit, NOT an age/retention policy and NOT a byte-size quota.
DEFAULT_STREAM_BACKLOG_LIMIT = 256
_BACKLOG_FULL_TOKEN = "MEDUNO_STREAM_BACKLOG_FULL"
_BOUNDED_XADD_SCRIPT = """
local n = redis.call('XLEN', KEYS[1])
if n >= tonumber(ARGV[1]) then
    return redis.error_reply('MEDUNO_STREAM_BACKLOG_FULL')
end
return redis.call('XADD', KEYS[1], '*', 'data', ARGV[2])
"""


# MEDUNO_C1BQ_REFERENCE_MODE: new writes can store only an opaque pointer in streams.
# Lua atomically checks admission, sets a fixed absolute expiry, and adds pointer.
# Existing inline messages remain readable during a separately planned migration.
_REFERENCE_ADD_SCRIPT = """
local n = redis.call('XLEN', KEYS[1])
if n >= tonumber(ARGV[1]) then
    return redis.error_reply('MEDUNO_STREAM_BACKLOG_FULL')
end
local now = redis.call('TIME')
local now_ms = tonumber(now[1])*1000 + math.floor(tonumber(now[2])/1000)
local expires_at = math.min(tonumber(ARGV[3]), now_ms + tonumber(ARGV[4]))
if expires_at <= now_ms then
    return redis.error_reply('MEDUNO_CLINICAL_EVENT_EXPIRED')
end
redis.call('SET', KEYS[2], ARGV[2], 'PXAT', expires_at)
return redis.call('XADD', KEYS[1], '*', 'ref', KEYS[2])
"""

# Only remove payload for the stream entry this consumer group successfully ACKed.
# Never follow a Redis reference outside this stream-specific namespace.
_ACK_DELETE_REFERENCE_SCRIPT = """
local items=redis.call('XRANGE',KEYS[1],ARGV[2],ARGV[2])
local ref=nil
if #items==1 then
  local fields=items[1][2]
  for i=1,#fields,2 do
    if fields[i]=='ref' then ref=fields[i+1] end
  end
end
local acked=redis.call('XACK',KEYS[1],ARGV[1],ARGV[2])
if acked==1 then
  redis.call('XDEL',KEYS[1],ARGV[2])
  if ref and string.sub(ref,1,string.len(ARGV[3]))==ARGV[3] then
    redis.call('DEL',ref)
  end
end
return acked
"""

# MEDUNO_C1BT_C_ACK_RECEIPT: a bounded, opaque ACK receipt makes a crash
# after Redis ACK but before the database commit distinguishable from expiry.
# Only activated when reference mode AND durable route journal are supplied.
# Receipt key is payload_ref + ':acked', holds constant '1', expires after 24h.
# No clinical content or recipient identifiers are stored in the receipt.
_ACK_JOURNALED_REFERENCE_SCRIPT = """
local items = redis.call('XRANGE', KEYS[1], ARGV[2], ARGV[2])
if #items ~= 1 then
  return redis.error_reply('MEDUNO_ACK_MISSING_STREAM_ENTRY')
end
local fields = items[1][2]
local ref = nil
for i=1,#fields,2 do
  if fields[i] == 'ref' then ref = fields[i+1] end
end
local prefix = ARGV[3]
if not ref or string.sub(ref, 1, string.len(prefix)) ~= prefix
   or string.len(ref) ~= string.len(prefix) + 32
   or not string.match(string.sub(ref, string.len(prefix)+1), '^[0-9a-f]+$') then
  return redis.error_reply('MEDUNO_ACK_INVALID_REFERENCE')
end
-- Check expiry fence BEFORE XACK. A Redis Lua error does not roll back XACK.
if redis.call('EXISTS', ref .. ':expiry-fence') == 1 then
  return redis.error_reply('MEDUNO_CLINICAL_EXPIRY_FENCED')
end
local acked = redis.call('XACK', KEYS[1], ARGV[1], ARGV[2])
if acked ~= 1 then
  return redis.error_reply('MEDUNO_ACK_NOT_PENDING')
end
redis.call('SET', ref .. ':acked', '1', 'PX', 86400000)
redis.call('XDEL', KEYS[1], ARGV[2])
redis.call('DEL', ref)
return ref
"""

class ClinicalReferenceExpired(RuntimeError):
    """The reference has expired: do not process an event without its payload.

    Caller must separately coordinate outbox failure reporting and stale cleanup.
    """


class StreamBackpressureError(RuntimeError):
    """Admission denied: message was NOT stored or trimmed."""

    retryable = False


class RedisStreamTransport:
    def __init__(
        self,
        client,
        *,
        stream_prefix: str = "meduno",
        max_attempts: int = 3,
        max_stream_messages: int = DEFAULT_STREAM_BACKLOG_LIMIT,
        clinical_reference_mode: bool = False,
        clinical_ttl_seconds: int = 120,
        clinical_route_store=None,
    ):
        if max_attempts <= 0:
            raise ValueError("max_attempts must be greater than zero")
        if max_stream_messages <= 0:
            raise ValueError("max_stream_messages must be greater than zero")

        if clinical_ttl_seconds <= 0 or clinical_ttl_seconds > 3600:
            raise ValueError("clinical_ttl_seconds must be between 1 and 3600")
        # MEDUNO_C1BT_B_ROUTE_FIRST: injected journal, OFF by default.
        # The interpreter transport never imports the gateway/database layer.
        if clinical_route_store is not None and not clinical_reference_mode:
            raise ValueError("Clinical routing journal requires reference mode")
        if clinical_route_store is not None and not callable(getattr(clinical_route_store, "register", None)):
            raise ValueError("Clinical route store requires async register")
        self.clinical_route_store = clinical_route_store
        self.clinical_reference_mode = bool(clinical_reference_mode)
        self.clinical_ttl_seconds = int(clinical_ttl_seconds)
        self.max_stream_messages = max_stream_messages
        self.client = client
        self.stream_prefix = stream_prefix.strip().strip(":")
        self.max_attempts = max_attempts

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        *,
        stream_prefix: str = "meduno",
        max_attempts: int = 3,
        max_stream_messages: int = DEFAULT_STREAM_BACKLOG_LIMIT,
        clinical_reference_mode: bool = False,
        clinical_ttl_seconds: int = 120,
        clinical_route_store=None,
    ):
        try:
            import redis
        except ImportError as error:
            raise TransportConfigurationError(
                "Redis transport requires the 'redis' Python package"
            ) from error

        client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
        )
        return cls(
            client,
            stream_prefix=stream_prefix,
            max_attempts=max_attempts,
            max_stream_messages=max_stream_messages,
            clinical_reference_mode=clinical_reference_mode,
            clinical_ttl_seconds=clinical_ttl_seconds,
            clinical_route_store=clinical_route_store,
        )

    async def publish(
        self,
        stream: StreamName,
        event: InterpreterEvent,
    ) -> str:
        stream_key = self._stream_key(stream)
        if stream is StreamName.DEAD_LETTER:
            # This stream MUST NOT persist raw clinical text, voice samples,
            # emails, IDs, error details or other patient metadata. It is
            # diagnostic-only; no worker consumes it for automatic replay.
            # Operators can count failures without storing patient content.
            error_info = event.payload.get("_delivery_error")
            raw_error_type = (
                error_info.get("type") if isinstance(error_info, dict) else None
            )
            safe_error_type = (
                raw_error_type
                if isinstance(raw_error_type, str) and raw_error_type in {
                    "PartialStreamFailure", "RuntimeError", "ValueError",
                    "TimeoutError", "ConnectionError", "Exception",
                }
                else "unknown"
            )
            event = replace(
                event,
                event_id="redacted",
                session_id="redacted",
                sender_id="redacted",
                recipient_id=None,
                direction="redacted",
                trace_id="redacted",
                sequence=0,
                payload={"error_type": safe_error_type},
            )
            # Transaction prevents a published dead-letter without expiry.
            def store_dead_letter():
                with self.client.pipeline(transaction=True) as pipe:
                    pipe.xadd(
                        stream_key,
                        {"data": event.to_json()},
                        maxlen=DEAD_LETTER_MAX_MESSAGES,
                        approximate=False,
                    )
                    pipe.expire(stream_key, DEAD_LETTER_IDLE_TTL_SECONDS)
                    return pipe.execute()[0]

            message_id = await asyncio.to_thread(store_dead_letter)
        elif self.clinical_reference_mode:
            # The event's original deadline is never reset on retries.
            # Random reference keys are scoped to the exact stream.
            payload_key = stream_key + ":payload:" + uuid.uuid4().hex
            # Persist minimal routing intent BEFORE publishing any clinical data.
            # The journal can be orphaned if Redis publication fails; a later
            # reconciler MUST verify actual stream existence before notifying.
            # Never delete/complete the journal on an ambiguous Redis error.
            if self.clinical_route_store is not None:
                if not event.recipient_id:
                    raise ValueError("Clinical event lacks notification recipient")
                now_ms = time.time() * 1000
                deadline_ms = event.created_at * 1000 + self.clinical_ttl_seconds * 1000
                route_deadline_ms = max(now_ms + 3_600_000, deadline_ms + 1000)
                await self.clinical_route_store.register(
                    payload_ref=payload_key,
                    stream_key=stream_key,
                    event_id=event.event_id,
                    consultation_id=event.session_id,
                    recipient_id=event.recipient_id,
                    payload_deadline_ms=deadline_ms,
                    route_expires_at_ms=route_deadline_ms,
                )
            try:
                message_id = await asyncio.to_thread(
                    self.client.eval, _REFERENCE_ADD_SCRIPT, 2,
                    stream_key, payload_key,
                    self.max_stream_messages,
                    event.to_json(),
                    int(event.created_at * 1000 + self.clinical_ttl_seconds * 1000),
                    self.clinical_ttl_seconds * 1000,
                )
            except Exception as error:
                if _BACKLOG_FULL_TOKEN in str(error):
                    raise StreamBackpressureError(
                        "Interpreter stream backlog full; new event rejected"
                    ) from error
                if "MEDUNO_CLINICAL_EVENT_EXPIRED" in str(error):
                    raise ClinicalReferenceExpired("Clinical event deadline passed") from error
                raise
        else:
            # XLEN+XADD must be in ONE Redis script. A Python-side check
            # races against concurrent WebSocket publishers.
            try:
                message_id = await asyncio.to_thread(
                    self.client.eval,
                    _BOUNDED_XADD_SCRIPT,
                    1,
                    stream_key,
                    self.max_stream_messages,
                    event.to_json(),
                )
            except Exception as error:
                # Redis raises ResponseError for Lua error_reply. Do NOT
                # turn network outages or other Redis errors into a
                # backpressure exception; callers must see those failures.
                if _BACKLOG_FULL_TOKEN in str(error):
                    raise StreamBackpressureError(
                        "Interpreter stream backlog full; new event rejected"
                    ) from error
                raise
        return self._text(message_id)

    async def read(
        self,
        *,
        stream: StreamName,
        group: str,
        consumer: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[EventDelivery]:
        self._validate_consumer(group, consumer)
        await self._ensure_group(stream, group)

        response = await asyncio.to_thread(
            self.client.xreadgroup,
            group,
            consumer,
            {self._stream_key(stream): ">"},
            count=count,
            block=block_ms,
        )
        if self.clinical_reference_mode:
            response = await asyncio.to_thread(self._resolve_references, response, stream)
        return self._decode_response(
            response,
            stream=stream,
            group=group,
            consumer=consumer,
        )

    async def acknowledge(
        self,
        delivery: EventDelivery,
    ) -> None:
        stream_key = self._stream_key(delivery.stream)
        if self.clinical_reference_mode and delivery.stream is not StreamName.DEAD_LETTER:
            if self.clinical_route_store is not None:
                # One atomic Redis operation: ACK + XDEL + payload erase +
                # bounded ACK receipt. A later reconciler can resolve a crash
                # between this Redis step and PostgreSQL completion.
                payload_ref = await asyncio.to_thread(
                    self.client.eval, _ACK_JOURNALED_REFERENCE_SCRIPT, 1,
                    stream_key, delivery.consumer_group, delivery.message_id,
                    stream_key + ":payload:",
                )
                payload_ref = self._text(payload_ref)
                # Do not suppress database errors. The Redis receipt remains
                # for C1BT-D crash reconciliation if this commit fails.
                completed = await self.clinical_route_store.mark_completed(
                    payload_ref=payload_ref, stream_key=stream_key,
                )
                if not completed:
                    raise RuntimeError(
                        "Clinical ACK receipt recorded but journal completion missing"
                    )
                return
            script = _ACK_DELETE_REFERENCE_SCRIPT
            args = (delivery.consumer_group, delivery.message_id, stream_key + ":payload:")
        else:
            script = _ACK_DELETE_SCRIPT
            args = (delivery.consumer_group, delivery.message_id)
        acknowledged = await asyncio.to_thread(
            self.client.eval, script, 1, stream_key, *args,
        )
        if acknowledged != 1:
            raise RuntimeError(
                "Redis delivery was not pending for ACK; payload not erased"
            )

    async def fail(
        self,
        delivery: EventDelivery,
        error: Exception,
    ) -> None:
        retry = delivery.event.retried()
        payload = dict(retry.payload)
        payload["_delivery_error"] = {
            "type": type(error).__name__,
            "detail": str(error)[:1000],
        }
        retry = replace(retry, payload=payload)

        destination = (
            StreamName.DEAD_LETTER
            if (
                getattr(error, "retryable", True) is False
                or retry.attempt >= self.max_attempts
            )
            else delivery.stream
        )

        # Publish first. If publishing fails, the original remains
        # pending and can be recovered instead of being lost.
        await self.publish(destination, retry)
        await self.acknowledge(delivery)

    async def recover_stale(
        self,
        *,
        stream: StreamName,
        group: str,
        consumer: str,
        minimum_idle_ms: int,
        count: int = 10,
    ) -> list[EventDelivery]:
        self._validate_consumer(group, consumer)
        if minimum_idle_ms <= 0:
            raise ValueError(
                "minimum_idle_ms must be greater than zero"
            )

        await self._ensure_group(stream, group)
        response = await asyncio.to_thread(
            self.client.xautoclaim,
            self._stream_key(stream),
            group,
            consumer,
            minimum_idle_ms,
            "0-0",
            count=count,
        )

        messages = []
        if response and len(response) >= 2:
            messages = response[1]

        normalized = [
            (
                self._stream_key(stream),
                messages,
            )
        ]
        if self.clinical_reference_mode:
            normalized = await asyncio.to_thread(self._resolve_references, normalized, stream)
        return self._decode_response(
            normalized,
            stream=stream,
            group=group,
            consumer=consumer,
        )

    async def _ensure_group(
        self,
        stream: StreamName,
        group: str,
    ):
        try:
            await asyncio.to_thread(
                self.client.xgroup_create,
                self._stream_key(stream),
                group,
                id="0-0",
                mkstream=True,
            )
        except Exception as error:
            if "BUSYGROUP" not in str(error).upper():
                raise

    def _resolve_references(self, response, stream):
        """Read transient payloads; fail closed if a reference is missing.

        Expired reference handling / pending-group cleanup is NOT implemented here.
        Those require a durable failure outbox record before removal.
        """
        normalized = []
        namespace = self._stream_key(stream) + ":payload:"
        for stream_key, messages in response or []:
            resolved = []
            for message_id, fields in messages:
                ref = self._field(fields, "ref") if ("ref" in fields or b"ref" in fields) else None
                if ref is None:
                    resolved.append((message_id, fields))
                    continue
                ref = self._text(ref)
                if not ref.startswith(namespace) or len(ref) != len(namespace) + 32:
                    raise ClinicalReferenceExpired("Invalid clinical reference")
                data = self.client.get(ref)
                if data is None:
                    raise ClinicalReferenceExpired("Clinical payload expired")
                resolved.append((message_id, {"data": data}))
            normalized.append((stream_key, resolved))
        return normalized

    def _decode_response(
        self,
        response,
        *,
        stream: StreamName,
        group: str,
        consumer: str,
    ) -> list[EventDelivery]:
        deliveries = []

        for _stream_key, messages in response or []:
            for message_id, fields in messages:
                data = self._field(fields, "data")
                deliveries.append(
                    EventDelivery(
                        stream=stream,
                        message_id=self._text(message_id),
                        event=InterpreterEvent.from_json(data),
                        consumer_group=group,
                        consumer_name=consumer,
                    )
                )

        return deliveries

    def _stream_key(self, stream: StreamName) -> str:
        if not self.stream_prefix:
            return stream.value
        return f"{self.stream_prefix}:{stream.value}"

    @staticmethod
    def _validate_consumer(group: str, consumer: str):
        if not group.strip():
            raise ValueError("Consumer group cannot be empty")
        if not consumer.strip():
            raise ValueError("Consumer name cannot be empty")

    @staticmethod
    def _field(fields: dict[Any, Any], name: str):
        if name in fields:
            return fields[name]

        encoded = name.encode("utf-8")
        if encoded in fields:
            return fields[encoded]

        raise ValueError(f"Redis message field missing: {name}")

    @staticmethod
    def _text(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)
