import test from "node:test";
import assert from "node:assert/strict";
import { createBargeInDetector } from "../src/rtls/bargeIn.js";

test("stays quiet when no translated audio is playing", () => {
  const fired = [];
  const detector = createBargeInDetector({
    activationRms: 0.05,
    sustainMs: 200,
    onBargeIn: () => fired.push(true),
  });

  for (let i = 0; i < 20; i += 1) {
    detector.feed({ rms: 0.9, chunkMs: 20, playbackActive: false });
  }

  assert.equal(fired.length, 0);
});

test("fires once the listener speaks over the translation", () => {
  const fired = [];
  const detector = createBargeInDetector({
    activationRms: 0.05,
    sustainMs: 200,
    onBargeIn: () => fired.push(true),
  });

  // 180ms is not yet enough to count as a real interruption.
  for (let i = 0; i < 9; i += 1) {
    assert.equal(
      detector.feed({ rms: 0.2, chunkMs: 20, playbackActive: true }),
      false,
    );
  }
  assert.equal(fired.length, 0);

  assert.equal(
    detector.feed({ rms: 0.2, chunkMs: 20, playbackActive: true }),
    true,
  );
  assert.equal(fired.length, 1);
});

test("a short burst of echo or noise does not interrupt", () => {
  const fired = [];
  const detector = createBargeInDetector({
    activationRms: 0.05,
    sustainMs: 200,
    onBargeIn: () => fired.push(true),
  });

  for (let i = 0; i < 30; i += 1) {
    // Loud blip, then back below the threshold.
    detector.feed({ rms: 0.9, chunkMs: 20, playbackActive: true });
    detector.feed({ rms: 0.01, chunkMs: 20, playbackActive: true });
  }

  assert.equal(fired.length, 0);
});

test("speech below the activation level is ignored", () => {
  const fired = [];
  const detector = createBargeInDetector({
    activationRms: 0.05,
    sustainMs: 100,
    onBargeIn: () => fired.push(true),
  });

  for (let i = 0; i < 50; i += 1) {
    detector.feed({ rms: 0.04, chunkMs: 20, playbackActive: true });
  }

  assert.equal(fired.length, 0);
});

test("playback ending resets the detector", () => {
  const fired = [];
  const detector = createBargeInDetector({
    activationRms: 0.05,
    sustainMs: 200,
    onBargeIn: () => fired.push(true),
  });

  for (let i = 0; i < 9; i += 1) {
    detector.feed({ rms: 0.2, chunkMs: 20, playbackActive: true });
  }
  detector.feed({ rms: 0.2, chunkMs: 20, playbackActive: false });

  // The earlier partial run must not carry over into the next turn.
  for (let i = 0; i < 9; i += 1) {
    detector.feed({ rms: 0.2, chunkMs: 20, playbackActive: true });
  }

  assert.equal(fired.length, 0);
});

test("rejects a missing callback", () => {
  assert.throws(() => createBargeInDetector({}), TypeError);
});
