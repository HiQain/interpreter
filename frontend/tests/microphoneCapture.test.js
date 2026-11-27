import test from "node:test";
import assert from "node:assert/strict";
import { startMicrophoneCapture } from "../src/rtls/microphoneCapture.js";

function buildContext({ worklet = true } = {}) {
  const created = [];
  const context = {
    sampleRate: 48000,
    createMediaStreamSource: () => ({
      connect() {},
      disconnect() {},
    }),
    createGain: () => ({
      gain: { value: 1 },
      connect() {},
      disconnect() {},
    }),
    destination: {},
  };

  if (worklet) {
    context.audioWorklet = {
      addModule: async (url) => created.push(url),
    };
  }

  return { context, created };
}

function buildScriptProcessorContext() {
  const { context } = buildContext({ worklet: false });
  let node = null;

  context.createScriptProcessor = (bufferSize) => {
    node = {
      bufferSize,
      onaudioprocess: null,
      connect() {},
      disconnect() {},
    };
    return node;
  };

  return { context, getNode: () => node };
}

class FakeWorkletNode {
  constructor(context, name, options) {
    this.context = context;
    this.name = name;
    this.options = options;
    this.port = { onmessage: null, close() {} };
    FakeWorkletNode.last = this;
  }

  connect() {}
  disconnect() {}
}

test("prefers the audio thread when worklets are available", async () => {
  const { context, created } = buildContext();
  const frames = [];

  const capture = await startMicrophoneCapture({
    context,
    stream: {},
    frameSize: 1024,
    onFrame: (frame) => frames.push(frame),
    workletUrl: "meduno-mic-worklet.js",
    workletNodeFactory: (ctx, name, options) =>
      new FakeWorkletNode(ctx, name, options),
  });

  assert.equal(capture.mode, "worklet");
  assert.deepEqual(created, ["meduno-mic-worklet.js"]);

  FakeWorkletNode.last.port.onmessage({
    data: { bytes: new ArrayBuffer(2048), rms: 0.3, frames: 1024 },
  });

  assert.equal(frames.length, 1);
  assert.equal(frames[0].rms, 0.3);
  // 1024 frames at 48kHz.
  assert.ok(Math.abs(frames[0].chunkMs - 21.333) < 0.01);

  capture.stop();
});

test("falls back to the main thread when worklets are missing", async () => {
  const { context, getNode } = buildScriptProcessorContext();
  const frames = [];

  const capture = await startMicrophoneCapture({
    context,
    stream: {},
    frameSize: 1024,
    onFrame: (frame) => frames.push(frame),
  });

  assert.equal(capture.mode, "script-processor");

  getNode().onaudioprocess({
    inputBuffer: {
      getChannelData: () => new Float32Array([0.5, -0.5]),
    },
  });

  assert.equal(frames.length, 1);
  assert.equal(frames[0].bytes.byteLength, 4);
  assert.ok(frames[0].rms > 0);

  capture.stop();
});

test("falls back when the worklet module cannot be loaded", async () => {
  const { context } = buildScriptProcessorContext();
  context.audioWorklet = {
    addModule: async () => {
      throw new Error("blocked by policy");
    },
  };

  const capture = await startMicrophoneCapture({
    context,
    stream: {},
    frameSize: 1024,
    onFrame: () => {},
    workletUrl: "meduno-mic-worklet.js",
    workletNodeFactory: () => new FakeWorkletNode(),
  });

  // Capture must survive: losing the microphone is worse than
  // running on the main thread.
  assert.equal(capture.mode, "script-processor");
  capture.stop();
});

test("requires a frame callback", async () => {
  const { context } = buildContext();

  await assert.rejects(
    () => startMicrophoneCapture({ context, stream: {} }),
    TypeError,
  );
});
