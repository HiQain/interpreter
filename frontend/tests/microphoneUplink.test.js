import test from "node:test";
import assert from "node:assert/strict";
import { createMicrophoneUplink } from "../src/rtls/microphoneUplink.js";

function frame(byte) {
  return new Uint8Array([byte]).buffer;
}

test("streams every frame when no translated audio is playing", () => {
  const sent = [];
  const uplink = createMicrophoneUplink({
    send: (bytes) => sent.push(bytes),
    isPlaybackActive: () => false,
  });

  assert.equal(uplink.pushFrame(frame(1)), true);
  assert.equal(uplink.pushFrame(frame(2)), true);

  assert.equal(sent.length, 2);
  assert.deepEqual(uplink.stats, {
    sentFrames: 2,
    suppressedFrames: 0,
  });
});

test("suppresses the microphone while translated audio plays", () => {
  const sent = [];
  let playing = true;
  const uplink = createMicrophoneUplink({
    send: (bytes) => sent.push(bytes),
    isPlaybackActive: () => playing,
  });

  assert.equal(uplink.pushFrame(frame(1)), false);
  assert.equal(sent.length, 0);

  playing = false;
  assert.equal(uplink.pushFrame(frame(2)), true);

  assert.equal(sent.length, 1);
  assert.deepEqual(uplink.stats, {
    sentFrames: 1,
    suppressedFrames: 1,
  });
});

test("streams continuously rather than gating on loudness", () => {
  // Silence must reach the server: the backend segmenter calibrates its
  // noise floor on true silence, which a client-side gate never sends.
  const sent = [];
  const uplink = createMicrophoneUplink({
    send: (bytes) => sent.push(bytes),
  });

  for (let index = 0; index < 5; index += 1) {
    uplink.pushFrame(frame(0));
  }

  assert.equal(sent.length, 5);
});

test("rejects a missing send channel", () => {
  assert.throws(() => createMicrophoneUplink({}), TypeError);
});

test("rejects a non-callable playback probe", () => {
  assert.throws(
    () => createMicrophoneUplink({
      send: () => {},
      isPlaybackActive: "yes",
    }),
    TypeError,
  );
});
