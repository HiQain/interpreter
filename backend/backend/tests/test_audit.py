from __future__ import annotations

import json
import logging
import unittest

from gateway.audit import AuditLog, AuditOutcome


class AuditLogTests(unittest.TestCase):
    def setUp(self):
        self.records = []

        class Sink(logging.Handler):
            def emit(handler_self, record):
                self.records.append(record)

        self.logger = logging.getLogger("meduno.audit.test")
        self.logger.handlers = [Sink()]
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.audit = AuditLog(logger=self.logger)

    def payload(self):
        return json.loads(self.records[-1].getMessage())

    def test_records_an_allowed_join(self):
        self.audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.ALLOWED,
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )

        entry = self.payload()
        self.assertEqual(entry["action"], "interpreter.join")
        self.assertEqual(entry["outcome"], "allowed")
        self.assertEqual(
            entry["resource_type"],
            "consultation",
        )
        self.assertTrue(entry["actor_present"])
        self.assertEqual(
            entry["reason_code"],
            "access_allowed",
        )
        self.assertNotIn("consultation_id", entry)
        self.assertNotIn("participant_id", entry)
        self.assertGreater(entry["at_ms"], 0)

    def test_a_denial_is_recorded_at_warning_level(self):
        self.audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.DENIED,
            consultation_id="consultation-1",
            participant_id="intruder@example.com",
            reason="not a participant",
        )

        self.assertEqual(self.records[-1].levelno, logging.WARNING)
        entry = self.payload()
        self.assertEqual(entry["outcome"], "denied")
        self.assertEqual(
            entry["reason_code"],
            "access_denied",
        )
        self.assertNotIn("reason", entry)

    def test_an_allowed_event_is_recorded_at_info_level(self):
        self.audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.ALLOWED,
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )

        self.assertEqual(self.records[-1].levelno, logging.INFO)

    def test_an_unauthenticated_join_has_no_participant(self):
        self.audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.DENIED,
            consultation_id="consultation-1",
            participant_id=None,
            reason="invalid token",
        )

        entry = self.payload()
        self.assertFalse(entry["actor_present"])
        self.assertNotIn("participant_id", entry)

    def test_operational_json_contains_no_raw_identifiers(self):
        self.audit.record(
            action="signaling.join",
            outcome=AuditOutcome.DENIED,
            consultation_id="consultation-private-123",
            participant_id="private.patient@example.com",
            reason=(
                "database password=private "
                "host=internal"
            ),
        )

        serialized = self.records[-1].getMessage().lower()

        self.assertNotIn(
            "consultation-private-123",
            serialized,
        )
        self.assertNotIn(
            "private.patient@example.com",
            serialized,
        )
        self.assertNotIn("password=private", serialized)
        self.assertNotIn("host=internal", serialized)

        entry = json.loads(serialized)
        self.assertEqual(
            set(entry),
            {
                "action",
                "outcome",
                "resource_type",
                "actor_present",
                "reason_code",
                "at_ms",
            },
        )
        self.assertEqual(
            entry["reason_code"],
            "access_denied",
        )

    def test_clinical_content_is_never_accepted(self):
        # An audit trail records access, not what was said. Nothing in
        # the call should be able to reach it.
        with self.assertRaises(TypeError):
            self.audit.record(
                action="interpreter.join",
                outcome=AuditOutcome.ALLOWED,
                consultation_id="consultation-1",
                participant_id="doctor@example.com",
                transcript="mujhe bukhar hai",
            )

    def test_a_broken_sink_never_breaks_the_caller(self):
        class Exploding(logging.Handler):
            def emit(self, record):
                raise RuntimeError("disk full")

        self.logger.handlers = [Exploding()]

        # Losing an audit line must not close a live consultation.
        self.audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.ALLOWED,
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )


class RecordingDurableWriter:
    def __init__(self, *, error=None):
        self.error = error
        self.entries = []

    def record(self, **entry):
        self.entries.append(entry)

        if self.error is not None:
            raise self.error

        return True


class DurableConsultationAuditTests(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger(
            "meduno.audit.durable.test"
        )
        self.logger.handlers.clear()
        self.logger.propagate = False
        self.logger.addHandler(logging.NullHandler())

    def tearDown(self):
        self.logger.handlers.clear()

    def test_join_event_is_persisted_without_raw_free_text(self):
        durable = RecordingDurableWriter()
        audit = AuditLog(
            logger=self.logger,
            durable_writer=durable,
        )

        audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.DENIED,
            consultation_id="private-consultation-123",
            participant_id="patient@example.com",
            reason=(
                "database password=private "
                "host=internal"
            ),
        )

        self.assertEqual(len(durable.entries), 1)
        entry = durable.entries[0]

        self.assertEqual(
            entry,
            {
                "action": "interpreter.join",
                "outcome": "denied",
                "actor_identity": "patient@example.com",
                "resource_type": "consultation",
                "resource_identity": (
                    "private-consultation-123"
                ),
                "reason_code": "access_denied",
            },
        )

        serialized = str(entry).lower()
        self.assertNotIn("password=private", serialized)
        self.assertNotIn("host=internal", serialized)

    def test_allowed_and_error_outcomes_use_fixed_codes(self):
        durable = RecordingDurableWriter()
        audit = AuditLog(
            logger=self.logger,
            durable_writer=durable,
        )

        audit.record(
            action="signaling.join",
            outcome=AuditOutcome.ALLOWED,
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )
        audit.record(
            action="signaling.join",
            outcome=AuditOutcome.ERROR,
            consultation_id="consultation-1",
            participant_id=None,
            reason="arbitrary sensitive exception",
        )

        self.assertEqual(
            [
                entry["reason_code"]
                for entry in durable.entries
            ],
            [
                "access_allowed",
                "access_error",
            ],
        )

    def test_durable_failure_never_interrupts_call(self):
        durable = RecordingDurableWriter(
            error=RuntimeError(
                "database password=private"
            )
        )
        audit = AuditLog(
            logger=self.logger,
            durable_writer=durable,
        )

        # Must not raise.
        audit.record(
            action="interpreter.join",
            outcome=AuditOutcome.ALLOWED,
            consultation_id="consultation-1",
            participant_id="doctor@example.com",
        )

        self.assertEqual(len(durable.entries), 1)

    def test_writer_attachment_is_strict(self):
        audit = AuditLog(logger=self.logger)

        with self.assertRaises(ValueError):
            audit.attach_durable_writer(None)

        with self.assertRaises(ValueError):
            audit.attach_durable_writer(object())

        durable = RecordingDurableWriter()
        audit.attach_durable_writer(durable)

        self.assertIs(audit.durable_writer, durable)


if __name__ == "__main__":
    unittest.main()


class RecordingAudit:
    def __init__(self):
        self.entries = []

    def record(
        self,
        *,
        action,
        outcome,
        consultation_id,
        participant_id,
        reason="",
    ):
        self.entries.append({
            "action": getattr(action, "value", action),
            "outcome": getattr(outcome, "value", outcome),
            "consultation_id": consultation_id,
            "participant_id": participant_id,
            "reason": reason,
        })


class InterpreterJoinAuditTests(unittest.IsolatedAsyncioTestCase):
    def endpoint(self, audit, *, identity=None, error=None, allowed=True):
        from gateway.interpreter_router import (
            InterpreterWebSocketEndpoint,
        )
        from tests.test_interpreter_router import (
            FakeAuthenticator,
            FakeAuthorizer,
            FakeProtocol,
        )

        return InterpreterWebSocketEndpoint(
            protocol=FakeProtocol(),
            authenticator=FakeAuthenticator(
                identity=identity,
                error=error,
            ),
            authorizer=FakeAuthorizer(allowed=allowed),
            audit=audit,
        )

    async def join(self, endpoint):
        from tests.test_interpreter_router import FakeSocket

        await endpoint.handle(
            websocket=FakeSocket(),
            token="t",
            consultation_id="consultation-1",
            role="doctor",
            language="en",
        )

    async def test_an_accepted_join_is_recorded(self):
        audit = RecordingAudit()
        await self.join(
            self.endpoint(audit, identity="doctor@example.com")
        )

        self.assertEqual(
            audit.entries,
            [{
                "action": "interpreter.join",
                "outcome": "allowed",
                "consultation_id": "consultation-1",
                "participant_id": "doctor@example.com",
                "reason": "",
            }],
        )

    async def test_a_rejected_token_is_recorded_without_identity(self):
        from gateway.interpreter_router import (
            InterpreterAuthenticationError,
        )

        audit = RecordingAudit()
        await self.join(
            self.endpoint(
                audit,
                error=InterpreterAuthenticationError("bad"),
            )
        )

        self.assertEqual(len(audit.entries), 1)
        self.assertEqual(audit.entries[0]["outcome"], "denied")
        self.assertIsNone(audit.entries[0]["participant_id"])

    async def test_an_unassigned_participant_is_recorded(self):
        audit = RecordingAudit()
        await self.join(
            self.endpoint(
                audit,
                identity="intruder@example.com",
                allowed=False,
            )
        )

        self.assertEqual(len(audit.entries), 1)
        entry = audit.entries[0]
        self.assertEqual(entry["outcome"], "denied")
        self.assertEqual(
            entry["participant_id"], "intruder@example.com"
        )
        self.assertTrue(entry["reason"])
