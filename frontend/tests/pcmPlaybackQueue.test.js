import test from "node:test";
import assert from "node:assert/strict";
import { PcmPlaybackQueue } from "../src/rtls/pcmPlaybackQueue.js";

test("schedules consecutive chunks contiguously and skips empty final audio", () => {
  const sources = [];
  const context = {
    currentTime: 10,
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
      const source = {
        buffer: null,
        connect(destination) { this.destination = destination; },
        start(time) { this.startTime = time; },
        stop() {},
        disconnect() {},
      };
      sources.push(source);
      return source;
    },
  };

  const queue = new PcmPlaybackQueue({ context, initialBufferMs: 40 });
  const base = {
    sessionId: "consultation-1",
    senderId: "patient-1",
    recipientId: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
    sampleRate: 24000,
    channels: 1,
    isFinal: false,
  };
  const first = new Float32Array(2400).fill(0.25);
  const second = new Float32Array(1200).fill(-0.5);

  queue.enqueue({ ...base, chunkIndex: 0, samples: first });
  queue.enqueue({ ...base, chunkIndex: 1, samples: second });
  queue.enqueue({
    ...base, chunkIndex: 2, samples: new Float32Array(0), isFinal: true,
  });

  assert.equal(sources.length, 2);
  assert.ok(Math.abs(sources[0].startTime - 10.04) < 1e-9);
  assert.equal(
    sources[1].startTime,
    sources[0].startTime + sources[0].buffer.duration,
  );
  assert.equal(sources[0].destination, context.destination);
  assert.equal(sources[1].destination, context.destination);
  assert.equal(sources[0].buffer.sampleRate, 24000);
  assert.deepEqual(sources[0].buffer.getChannelData(0), first);
  assert.deepEqual(sources[1].buffer.getChannelData(0), second);
});

test("clear stops all scheduled audio and resets the playback timeline", () => {
  const sources = [];
  const context = {
    currentTime: 10,
    state: "running",
    destination: {},
    createBuffer(channels, length, sampleRate) {
      const data = Array.from(
        { length: channels }, () => new Float32Array(length),
      );
      return {
        duration: length / sampleRate,
        getChannelData: (channel) => data[channel],
      };
    },
    createBufferSource() {
      const source = {
        stopped: false,
        disconnected: false,
        connect() {},
        start(time) { this.startTime = time; },
        stop() { this.stopped = true; },
        disconnect() { this.disconnected = true; },
      };
      sources.push(source);
      return source;
    },
  };
  const queue = new PcmPlaybackQueue({ context, initialBufferMs: 40 });
  const chunk = {
    sessionId: "consultation-1",
    senderId: "patient-1",
    recipientId: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
    sampleRate: 24000,
    channels: 1,
    isFinal: false,
    samples: new Float32Array(24000),
  };

  queue.enqueue({ ...chunk, chunkIndex: 0 });
  queue.enqueue({ ...chunk, chunkIndex: 1 });
  queue.clear();

  assert.ok(sources[0].stopped && sources[0].disconnected);
  assert.ok(sources[1].stopped && sources[1].disconnected);
  assert.equal(context.state, "running");
  assert.doesNotThrow(() => queue.clear());

  context.currentTime = 10.2;
  queue.enqueue({ ...chunk, sequence: 2, chunkIndex: 0 });
  assert.equal(sources.length, 3);
  assert.ok(Math.abs(sources[2].startTime - 10.24) < 1e-9);
});

test("clear rejects late chunks from the cancelled sequence", () => {
  const sources = [];
  const context = {
    currentTime: 10,
    state: "running",
    destination: {},
    createBuffer(channels, length, sampleRate) {
      const data = Array.from(
        { length: channels }, () => new Float32Array(length),
      );
      return {
        duration: length / sampleRate,
        getChannelData: (channel) => data[channel],
      };
    },
    createBufferSource() {
      const source = {
        connect() {},
        start() {},
        stop() {},
        disconnect() {},
      };
      sources.push(source);
      return source;
    },
  };
  const queue = new PcmPlaybackQueue({ context });
  const chunk = {
    sessionId: "consultation-1",
    senderId: "patient-1",
    recipientId: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
    chunkIndex: 0,
    sampleRate: 24000,
    channels: 1,
    isFinal: false,
    samples: new Float32Array(240),
  };

  queue.enqueue(chunk);
  queue.clear();

  queue.enqueue({ ...chunk, chunkIndex: 1 });
  assert.equal(sources.length, 1, "Cancelled sequence must stay silent");

  queue.enqueue({ ...chunk, sequence: 2, chunkIndex: 0 });
  assert.equal(sources.length, 2, "New sequence must be playable");

  queue.enqueue({ ...chunk, chunkIndex: 2 });
  assert.equal(sources.length, 2, "Older sequence must remain rejected");
});

test("cancelSequence stops failed audio without stopping newer speech", () => {
  const sources = [];
  const context = {
    currentTime: 10,
    state: "running",
    destination: {},
    createBuffer(channels, length, sampleRate) {
      const data = Array.from(
        { length: channels }, () => new Float32Array(length),
      );
      return {
        duration: length / sampleRate,
        getChannelData: (channel) => data[channel],
      };
    },
    createBufferSource() {
      const source = {
        stopped: false,
        disconnected: false,
        connect() {},
        start(time) { this.startTime = time; },
        stop() { this.stopped = true; },
        disconnect() { this.disconnected = true; },
      };
      sources.push(source);
      return source;
    },
  };
  const queue = new PcmPlaybackQueue({ context });
  const identity = {
    sessionId: "consultation-1",
    senderId: "patient-1",
    recipientId: "doctor-1",
    direction: "patient-to-doctor",
    sequence: 1,
  };
  const chunk = {
    ...identity,
    chunkIndex: 0,
    sampleRate: 24000,
    channels: 1,
    isFinal: false,
    samples: new Float32Array(240),
  };

  queue.enqueue(chunk);
  queue.enqueue({ ...chunk, sequence: 2 });
  const newerStart = sources[1].startTime;

  queue.cancelSequence(identity);

  assert.ok(sources[0].stopped && sources[0].disconnected);
  assert.equal(sources[1].stopped, false);
  assert.equal(sources[1].disconnected, false);
  assert.equal(sources[1].startTime, newerStart);

  queue.enqueue({ ...chunk, chunkIndex: 1 });
  assert.equal(sources.length, 2, "Failed sequence must remain silent");

  queue.enqueue({ ...chunk, sequence: 2, chunkIndex: 1 });
  assert.equal(sources.length, 3);
  assert.equal(
    sources[2].startTime,
    newerStart + sources[1].buffer.duration,
    "Newer speech must keep its playback timeline",
  );
  assert.doesNotThrow(() => queue.cancelSequence(identity));
  assert.equal(sources[1].stopped, false);
  assert.equal(sources[2].stopped, false);
});
