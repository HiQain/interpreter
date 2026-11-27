"""Who reached which consultation, and whether they were allowed.

A consultation carries clinical conversation, so every attempt to join
one is worth a record: who, when, and the outcome. The trail records
access only. Nothing said in the call belongs here, which is why the
signature takes a fixed set of fields and refuses anything else.

Losing an audit line must never close a live consultation, so writing
one cannot raise.
"""
from __future__ import annotations

import json
import logging
import time
from enum import Enum

LOGGER = logging.getLogger("meduno.audit")


class AuditOutcome(str, Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    ERROR = "error"


class AuditAction(str, Enum):
    INTERPRETER_JOIN = "interpreter.join"
    SIGNALING_JOIN = "signaling.join"
    CONSULTATION_GRANT = "consultation.grant"
    CONSULTATION_REVOKE = "consultation.revoke"


class AuditLog:
    def __init__(
        self,
        *,
        logger: logging.Logger | None = None,
        durable_writer=None,
    ):
        self.logger = logger or LOGGER
        self.durable_writer = durable_writer

    def attach_durable_writer(self, writer) -> None:
        if writer is None or not callable(
            getattr(writer, "record", None)
        ):
            raise ValueError(
                "Durable audit writer must provide record()"
            )

        self.durable_writer = writer

    def record(
        self,
        *,
        action,
        outcome: AuditOutcome,
        consultation_id: str,
        participant_id: str | None,
        reason: str = "",
    ) -> None:
        durable_reason = {
            AuditOutcome.ALLOWED: "access_allowed",
            AuditOutcome.DENIED: "access_denied",
            AuditOutcome.ERROR: "access_error",
        }.get(outcome, "access_error")

        # Operational logs contain only bounded classification data.
        # Raw account and consultation identifiers are passed only to
        # the durable writer, which stores keyed HMAC digests.
        entry = {
            "action": getattr(action, "value", str(action)),
            "outcome": getattr(outcome, "value", str(outcome)),
            "resource_type": "consultation",
            "actor_present": bool(participant_id),
            "reason_code": durable_reason,
            "at_ms": time.time() * 1000,
        }

        level = (
            logging.INFO
            if outcome is AuditOutcome.ALLOWED
            else logging.WARNING
        )

        try:
            self.logger.log(level, json.dumps(entry))
        except Exception:
            # A failed operational log write must not take the call
            # down with it.
            pass

        writer = self.durable_writer
        if writer is None:
            return

        try:
            writer.record(
                action=entry["action"],
                outcome=entry["outcome"],
                actor_identity=(
                    str(participant_id)
                    if participant_id
                    else None
                ),
                resource_type="consultation",
                resource_identity=str(
                    consultation_id or ""
                ),
                reason_code=durable_reason,
            )
        except Exception:
            # The durable writer is independently fail-safe, but this
            # boundary also protects live clinical calls from a broken
            # replacement or test double.
            pass


AUDIT_LOG = AuditLog()
