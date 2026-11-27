import test from "node:test";
import assert from "node:assert/strict";
import { decodeVoiceChunk } from "../src/rtls/voiceChunk.js";

function message(overrides = {}) {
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
    sample_rate: 44100,
    channels: 1,
    audio_b64: Buffer.from([0x00, 0x80, 0x00, 0x40]).toString("base64"),
    ...overrides,
  };
}

test("decodes top-level V2 voice.chunk and preserves routing and order", () => {
  const chunk = decodeVoiceChunk(message());

  assert.deepEqual(Array.from(chunk.samples), [-1, 0.5]);
  assert.equal(chunk.sampleRate, 44100);
  assert.equal(chunk.channels, 1);
  assert.equal(chunk.sessionId, "consultation-1");
  assert.equal(chunk.senderId, "patient-1");
  assert.equal(chunk.recipientId, "doctor-1");
  assert.equal(chunk.direction, "patient-to-doctor");
  assert.equal(chunk.sequence, 1);
  assert.equal(chunk.chunkIndex, 0);
  assert.equal(chunk.isFinal, false);
});

test("accepts an empty terminal chunk without producing audio samples", () => {
  const chunk = decodeVoiceChunk(message({
    audio_b64: "",
    chunk_index: 1,
    is_final: true,
  }));

  assert.ok(chunk.samples instanceof Float32Array);
  assert.equal(chunk.samples.length, 0);
  assert.equal(chunk.chunkIndex, 1);
  assert.equal(chunk.sequence, 1);
  assert.equal(chunk.isFinal, true);
});
