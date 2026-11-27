from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from gateway.interpreter_adapter import GatewayJoinStatus
from gateway.interpreter_protocol import (
    InterpreterProtocolError,
    InterpreterWebSocketProtocol,
)


class FakeSocket:
    def __init__(self):
        self.accepted = False
        self.messages = []

    async def accept(self):
        self.accepted = True

    async def send_json(self, message):
        self.messages.append(message)


class FakeConnections:
    def __init__(self):
        self.peer = None
        self.current = None

    async def get(self, *, consultation_id, participant_id):
        return SimpleNamespace(connection=self.current)

    async def recipient(self, **kwargs):
        return SimpleNamespace(
            connection=self.peer,
            hello=SimpleNamespace(
                participant_id="patient-1"
            ),
        )


class FakeAdapter:
    def __init__(self):
        self.connections = FakeConnections()
        self.joins = []
        self.frames = []
        self.flushes = []
        self.leaves = []
        self.ready = False

    async def join(self, **kwargs):
        self.joins.append(kwargs)
        self.connections.current = kwargs["connection"]
        participant_id = (
            kwargs["authenticated_participant_id"]
        )
        return GatewayJoinStatus(
            consultation_id=kwargs["consultation_id"],
            participant_id=participant_id,
            ready=self.ready,
            waiting_for_peer=not self.ready,
            replaced_existing=False,
        )

    async def push_audio(self, **kwargs):
        self.frames.append(kwargs)
        return "accepted"

    async def flush_audio(self, **kwargs):
        self.flushes.append(kwargs)
        return "event-1"

    async def leave(self, **kwargs):
        self.leaves.append(kwargs)
        return True


class FakeFailureOutbox:
    def __init__(self):
        self.pending = []
        self.acks = []
        self.fetches = []

    async def pending_for(self, **kwargs):
        self.fetches.append(kwargs)
        return list(self.pending)

    async def acknowledge(self, **kwargs):
        self.acks.append(kwargs)
        return True


class InterpreterProtocolTests(
    unittest.IsolatedAsyncioTestCase
):
    async def asyncSetUp(self):
        self.adapter = FakeAdapter()
        self.protocol = InterpreterWebSocketProtocol(
            adapter=self.adapter
        )
        self.socket = FakeSocket()

    async def connect(self, **overrides):
        values = {
            "websocket": self.socket,
            "authenticated_participant_id": "doctor-1",
            "consultation_id": "consultation-1",
            "role": "doctor",
            "language": "en",
        }
        values.update(overrides)
        return await self.protocol.connect(**values)

    async def test_replay_on_join_does_not_auto_ack(self):
        outbox = FakeFailureOutbox()
        outbox.pending = [{"event_id": "failure-1",
                           "reason_code": "clinical_input_expired"}]
        self.protocol = InterpreterWebSocketProtocol(
            adapter=self.adapter, failure_outbox=outbox)
        await self.connect()
        self.assertEqual(outbox.fetches, [
            {"consultation_id": "consultation-1",
             "recipient_id": "doctor-1", "limit": 50}])
        self.assertEqual(outbox.acks, [])
        self.assertEqual(self.socket.messages[-1]["type"], "pipeline.failed")
        self.assertTrue(self.socket.messages[-1]["ack_required"])
        self.assertEqual(self.socket.messages[-1]["event_id"], "failure-1")

    async def test_explicit_client_ack_is_scoped_to_authenticated_socket(self):
        outbox = FakeFailureOutbox()
        self.protocol = InterpreterWebSocketProtocol(
            adapter=self.adapter, failure_outbox=outbox)
        state = await self.connect()
        keep_open = await self.protocol.handle_message(
            state, {"text": json.dumps({
                "type": "clinical.failure.ack",
                "event_id": "failure-1",
                "consultation_id": "untrusted-room",
                "recipient_id": "untrusted-account",
            })})
        self.assertTrue(keep_open)
        self.assertEqual(outbox.acks, [{
            "consultation_id": "consultation-1",
            "recipient_id": "doctor-1",
            "event_id": "failure-1",
        }])
        self.assertEqual(self.socket.messages[-1]["type"],
                         "clinical.failure.acknowledged")

    async def test_replaced_socket_cannot_ack_failures(self):
        outbox = FakeFailureOutbox()
        self.protocol = InterpreterWebSocketProtocol(
            adapter=self.adapter, failure_outbox=outbox)
        state = await self.connect()
        self.adapter.connections.current = FakeSocket()
        with self.assertRaisesRegex(InterpreterProtocolError, "Stale"):
            await self.protocol.handle_message(state, {
                "text": json.dumps({
                    "type": "clinical.failure.ack",
                    "event_id": "failure-1",
                })})
        self.assertEqual(outbox.acks, [])

    async def test_invalid_failure_ack_reference_rejected(self):
        outbox = FakeFailureOutbox()
        self.protocol = InterpreterWebSocketProtocol(
            adapter=self.adapter, failure_outbox=outbox)
        state = await self.connect()
        with self.assertRaisesRegex(InterpreterProtocolError, "Invalid"):
            await self.protocol.handle_message(state, {
                "text": json.dumps({
                    "type": "clinical.failure.ack",
                    "event_id": 123,
                })})
        self.assertEqual(outbox.acks, [])

    async def test_verified_identity_joins_consultation(self):
        state = await self.connect()

        self.assertTrue(self.socket.accepted)
        self.assertEqual(state.participant_id, "doctor-1")
        self.assertEqual(
            self.adapter.joins[0][
                "authenticated_participant_id"
            ],
            "doctor-1",
        )
        self.assertEqual(
            self.socket.messages[0]["type"],
            "interpreter.waiting",
        )

    async def test_ready_join_notifies_both_participants(self):
        peer = FakeSocket()
        self.adapter.ready = True
        self.adapter.connections.peer = peer

        await self.connect()

        self.assertEqual(
            self.socket.messages[0]["type"],
            "interpreter.ready",
        )
        self.assertEqual(
            peer.messages[0]["type"],
            "interpreter.ready",
        )

    async def test_binary_audio_uses_accepted_metadata(self):
        state = await self.connect()
        await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "pcm_s16le",
                    "chunk_samples": 320,
                })
            },
        )

        await self.protocol.handle_message(
            state,
            {"bytes": b"\x01\x00"},
        )

        frame = self.adapter.frames[0]
        self.assertEqual(frame["sample_rate"], 16000)
        self.assertEqual(frame["channels"], 1)
        self.assertEqual(
            frame["participant_id"],
            "doctor-1",
        )

    async def test_asr_vocabulary_is_forwarded_and_acknowledged(self):
        state = await self.connect()

        await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "pcm_s16le",
                    "asr_vocabulary": [
                        "  شعیب احمد  ",
                        "میڈونو",
                        "شعیب احمد",
                    ],
                })
            },
        )

        accepted = self.socket.messages[-1]
        self.assertEqual(
            accepted["type"],
            "audio_meta.accepted",
        )
        self.assertEqual(
            accepted["asr_vocabulary_count"],
            2,
        )
        self.assertEqual(
            accepted["asr_vocabulary_rejected_count"],
            1,
        )
        self.assertNotIn("asr_vocabulary", accepted)

        await self.protocol.handle_message(
            state,
            {"bytes": b"\x01\x00"},
        )

        self.assertEqual(
            self.adapter.frames[-1]["metadata"][
                "asr_vocabulary"
            ],
            ["شعیب احمد", "میڈونو"],
        )

    async def test_non_list_vocabulary_is_ignored_safely(self):
        state = await self.connect()

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "asr_vocabulary": "شعیب احمد",
                })
            },
        )

        self.assertTrue(keep_open)
        accepted = self.socket.messages[-1]
        self.assertEqual(accepted["asr_vocabulary_count"], 0)
        self.assertEqual(
            accepted["asr_vocabulary_rejected_count"],
            1,
        )

    async def test_excess_vocabulary_is_truncated_safely(self):
        state = await self.connect()

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "asr_vocabulary": [
                        f"term-{index}"
                        for index in range(17)
                    ],
                })
            },
        )

        self.assertTrue(keep_open)
        accepted = self.socket.messages[-1]
        self.assertEqual(accepted["asr_vocabulary_count"], 16)
        self.assertEqual(
            accepted["asr_vocabulary_rejected_count"],
            1,
        )

    async def test_unsafe_vocabulary_term_is_dropped_safely(self):
        state = await self.connect()

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "asr_vocabulary": [
                        "شعیب\nاحمد",
                        "میڈونو",
                    ],
                })
            },
        )

        self.assertTrue(keep_open)
        accepted = self.socket.messages[-1]
        self.assertEqual(accepted["asr_vocabulary_count"], 1)
        self.assertEqual(
            accepted["asr_vocabulary_rejected_count"],
            1,
        )
        self.assertEqual(
            state.audio.asr_vocabulary,
            ("میڈونو",),
        )

    async def test_trusted_vocabulary_overrides_client_hints(self):
        state = await self.connect(
            trusted_asr_vocabulary=(
                "شعیب احمد",
                "بلڈ پریشر",
            ),
        )

        await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "pcm_s16le",
                    "asr_vocabulary": [
                        "untrusted replacement",
                    ],
                })
            },
        )

        accepted = self.socket.messages[-1]
        self.assertEqual(
            accepted["asr_vocabulary_source"],
            "server",
        )
        self.assertEqual(
            accepted["asr_vocabulary_count"],
            2,
        )
        self.assertEqual(
            accepted["asr_vocabulary_rejected_count"],
            1,
        )
        self.assertEqual(
            state.audio.asr_vocabulary,
            ("شعیب احمد", "بلڈ پریشر"),
        )

        await self.protocol.handle_message(
            state,
            {"bytes": b"\x01\x00"},
        )

        self.assertEqual(
            self.adapter.frames[0]["metadata"][
                "asr_vocabulary"
            ],
            ["شعیب احمد", "بلڈ پریشر"],
        )

    async def test_empty_trusted_vocabulary_still_blocks_client_hints(self):
        state = await self.connect(
            trusted_asr_vocabulary=(),
        )

        await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "asr_vocabulary": ["client supplied"],
                })
            },
        )

        accepted = self.socket.messages[-1]
        self.assertEqual(
            accepted["asr_vocabulary_source"],
            "server",
        )
        self.assertEqual(
            accepted["asr_vocabulary_count"],
            0,
        )
        self.assertEqual(
            state.audio.asr_vocabulary,
            (),
        )

    async def test_flush_preserves_asr_vocabulary(self):
        state = await self.connect()

        await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "asr_vocabulary": ["شعیب احمد"],
                })
            },
        )

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "flush",
                })
            },
        )

        self.assertTrue(keep_open)
        metadata = self.adapter.flushes[-1]["metadata"]
        self.assertEqual(
            metadata["asr_vocabulary"],
            ["شعیب احمد"],
        )
        self.assertEqual(
            metadata["reason"],
            "client-flush",
        )
        self.assertEqual(metadata["role"], "doctor")

    async def test_stop_preserves_asr_vocabulary(self):
        state = await self.connect()

        await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "audio_meta",
                    "asr_vocabulary": ["شعیب احمد"],
                })
            },
        )

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "stop",
                })
            },
        )

        self.assertFalse(keep_open)
        metadata = self.adapter.flushes[-1]["metadata"]
        self.assertEqual(
            metadata["asr_vocabulary"],
            ["شعیب احمد"],
        )
        self.assertEqual(metadata["reason"], "stop")

    async def test_unsupported_audio_encoding_is_rejected(self):
        state = await self.connect()

        with self.assertRaisesRegex(
            InterpreterProtocolError,
            "pcm_s16le",
        ):
            await self.protocol.handle_message(
                state,
                {
                    "text": json.dumps({
                        "type": "audio_meta",
                        "format": "mp3",
                    })
                },
            )

    async def test_flush_keeps_socket_open(self):
        state = await self.connect()

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "flush",
                })
            },
        )

        self.assertTrue(keep_open)
        self.assertEqual(len(self.adapter.flushes), 1)
        self.assertEqual(
            self.socket.messages[-1]["type"],
            "interpreter.flushed",
        )

    async def test_stop_flushes_and_closes_protocol_loop(self):
        state = await self.connect()

        keep_open = await self.protocol.handle_message(
            state,
            {
                "text": json.dumps({
                    "type": "stop",
                })
            },
        )

        self.assertFalse(keep_open)
        self.assertEqual(len(self.adapter.flushes), 1)

    async def test_disconnect_is_idempotent(self):
        state = await self.connect()

        first = await self.protocol.disconnect(state)
        second = await self.protocol.disconnect(state)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(len(self.adapter.leaves), 1)


if __name__ == "__main__":
    unittest.main()
