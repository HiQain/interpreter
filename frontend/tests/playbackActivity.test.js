import test from "node:test";
import assert from "node:assert/strict";
import { PcmPlaybackQueue } from "../src/rtls/pcmPlaybackQueue.js";

function buildContext(currentTime = 0) {
  return {
    currentTime,
    state: "running",
    destination: {},
    createBuffer(channels, length, sampleRate) {
      const data = Array.from(
        { length: channels }, () => new Float32Array(length),
      );
      return {
        numberOfChannels: channels,
        length,
        sampleRate,
        duration: length / sampleRate,
        getChannelData: (channel) => data[channel],
      };
    },
    createBufferSource() {
      return {
        buffer: null,
        onended: null,
        connect() {},
        disconnect() {},
        start() {},
        stop() {},
      };
    },
  };
}

function chunk(sampleCount) {
  return {
    samples: new Float32Array(sampleCount),
    sampleRate: 16000,
    channels: 1,
    sessionId: "consultation-1",
    senderId: "doctor@example.com",
    recipientId: "patient@example.com",
    direction: "doctor_to_patient",
    sequence: 0,
  };
}

test("reports inactive before anything is queued", () => {
  const queue = new PcmPlaybackQueue({ context: buildContext() });
  assert.equal(queue.isActive(), false);
});

test("reports active while scheduled audio has not finished", () => {
  const context = buildContext(0);
  const queue = new PcmPlaybackQueue({
    context,
    initialBufferMs: 0,
  });

  queue.enqueue(chunk(16000));

  assert.equal(queue.isActive(), true);

  context.currentTime = 0.5;
  assert.equal(queue.isActive(), true);

  context.currentTime = 1.5;
  assert.equal(queue.isActive(), false);
});

test("a trailing guard keeps the microphone shut past the last sample", () => {
  // Speaker sound reaches the microphone after the buffer ends, so the
  // guard covers that acoustic tail.
  const context = buildContext(0);
  const queue = new PcmPlaybackQueue({
    context,
    initialBufferMs: 0,
  });

  queue.enqueue(chunk(16000));
  context.currentTime = 1.1;

  assert.equal(queue.isActive(), false);
  assert.equal(queue.isActive(0.25), true);
});

test("clearing playback reports inactive immediately", () => {
  const context = buildContext(0);
  const queue = new PcmPlaybackQueue({
    context,
    initialBufferMs: 0,
  });

  queue.enqueue(chunk(16000));
  queue.clear();

  assert.equal(queue.isActive(), false);
});

test("enqueue reports when the chunk is scheduled to sound", () => {
  const context = buildContext(10);
  const queue = new PcmPlaybackQueue({
    context,
    initialBufferMs: 140,
  });

  const startAt = queue.enqueue(chunk(16000));

  assert.equal(startAt, 10.14);
});

test("a dropped chunk reports no scheduled time", () => {
  const context = buildContext(10);
  const queue = new PcmPlaybackQueue({ context });

  const empty = { ...chunk(0), samples: new Float32Array(0) };

  assert.equal(queue.enqueue(empty), null);
});
