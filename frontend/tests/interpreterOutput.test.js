import test from "node:test";
import assert from "node:assert/strict";
import { createInterpreterOutputHandler } from "../src/rtls/interpreterOutput.js";

function voiceChunk(changes = {}) {
  return {
    type: "voice.chunk",
    session_id: "consultation-1",
    sender_id: "patient-1",
    recipient_id: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
    chunk_index: 0,
    is_final: false,
    encoding: "pcm_s16le",
    sample_rate: 24000,
    channels: 1,
    audio_b64: "AIA=",
    ...changes,
  };
}

test("V2 receiver decodes recipient audio into the playback queue", () => {
  const chunks = [];
  const receive = createInterpreterOutputHandler({
    consultationId: "consultation-1",
    participantId: "doctor-1",
    queue: { enqueue: (chunk) => chunks.push(chunk) },
  });

  receive(voiceChunk());

  assert.equal(chunks.length, 1);
  assert.deepEqual(Array.from(chunks[0].samples), [-1]);
  assert.equal(chunks[0].sessionId, "consultation-1");
  assert.equal(chunks[0].recipientId, "doctor-1");
  assert.equal(chunks[0].sequence, 1);
  assert.equal(chunks[0].chunkIndex, 0);
  assert.equal(chunks[0].sampleRate, 24000);
});

test("V2 receiver ignores other consultations, recipients, and self audio", () => {
  const chunks = [];
  const receive = createInterpreterOutputHandler({
    consultationId: "consultation-1",
    participantId: "doctor-1",
    queue: { enqueue: (chunk) => chunks.push(chunk) },
  });

  receive(voiceChunk({ session_id: "consultation-2" }));
  receive(voiceChunk({ recipient_id: "another-doctor" }));
  receive(voiceChunk({ sender_id: "doctor-1" }));
  receive({ type: "pong" });

  assert.equal(chunks.length, 0);
});

test("pipeline failure cancels only its sequence before notifying UI", () => {
  const actions = [];
  const receive = createInterpreterOutputHandler({
    consultationId: "consultation-1",
    participantId: "doctor-1",
    queue: {
      enqueue() { assert.fail("Failure must not enqueue audio"); },
      cancelSequence(identity) { actions.push(["cancel", identity]); },
      clear() { assert.fail("Failure must not clear unrelated sequences"); },
    },
    onFailure: (notice) => actions.push(["notify", notice]),
  });

  const failure = {
    type: "pipeline.failed",
    session_id: "consultation-1",
    sender_id: "patient-1",
    recipient_id: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
    trace_id: "trace-1",
    code: "voice_stream_incomplete",
    detail: "Translated speech was interrupted.",
    retryable: false,
  };

  receive({ ...failure, session_id: "another-consultation" });
  receive({ ...failure, recipient_id: "another-doctor" });
  assert.equal(actions.length, 0);

  receive(failure);

  assert.equal(actions.length, 2);
  assert.deepEqual(actions[0], ["cancel", {
    sessionId: "consultation-1",
    senderId: "patient-1",
    recipientId: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
  }]);
  assert.equal(actions[1][0], "notify");
  assert.equal(actions[1][1].code, "voice_stream_incomplete");
  assert.equal(actions[1][1].detail, "Translated speech was interrupted.");
  assert.equal(actions[1][1].sequence, 1);
  assert.equal(actions[1][1].retryable, false);
});

test("reports latency marks for the first chunk of a turn", () => {
  const scheduled = [];
  const queue = {
    enqueue(chunk) {
      scheduled.push(chunk);
      return 12.5;
    },
    cancelSequence() {},
  };

  const seen = [];
  const receive = createInterpreterOutputHandler({
    consultationId: "consultation-1",
    participantId: "patient@example.com",
    queue,
    onLatency: (report) => seen.push(report),
  });

  const base = {
    type: "voice.chunk",
    session_id: "consultation-1",
    sender_id: "doctor@example.com",
    recipient_id: "patient@example.com",
    direction: "doctor_to_patient",
    sequence: 4,
    encoding: "pcm_s16le",
    sample_rate: 16000,
    channels: 1,
    audio_b64: "AAA=",
    is_final: false,
    latency: {
      speech_ended_at_ms: 10_000,
      segment_cut_at_ms: 10_900,
      trailing_silence_ms: 900,
      chunk_published_at_ms: 11_500,
    },
  };

  receive({ ...base, chunk_index: 0 });
  receive({ ...base, chunk_index: 1 });

  // Only the first chunk of a turn carries the perceived latency.
  assert.equal(seen.length, 1);
  assert.equal(seen[0].scheduledAtSeconds, 12.5);
  assert.deepEqual(seen[0].marks, base.latency);
  assert.equal(seen[0].sequence, 4);
});

test("a chunk without latency marks reports nothing", () => {
  const seen = [];
  const receive = createInterpreterOutputHandler({
    consultationId: "consultation-1",
    participantId: "patient@example.com",
    queue: { enqueue: () => 1, cancelSequence() {} },
    onLatency: (report) => seen.push(report),
  });

  receive({
    type: "voice.chunk",
    session_id: "consultation-1",
    sender_id: "doctor@example.com",
    recipient_id: "patient@example.com",
    direction: "doctor_to_patient",
    sequence: 1,
    chunk_index: 0,
    encoding: "pcm_s16le",
    sample_rate: 16000,
    channels: 1,
    audio_b64: "AAA=",
  });

  assert.equal(seen.length, 0);
});
