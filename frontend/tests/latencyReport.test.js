import test from "node:test";
import assert from "node:assert/strict";
import {
  createClockOffsetEstimator,
  buildLatencyReport,
} from "../src/rtls/latencyReport.js";

test("offset is unknown until a round trip completes", () => {
  const estimator = createClockOffsetEstimator();
  assert.equal(estimator.offsetMs, null);
});

test("estimates the server clock offset from one round trip", () => {
  const estimator = createClockOffsetEstimator();

  // Client sent at 1000, received at 1100, server stamped 5050.
  // Midpoint of the round trip is 1050, so the server runs 4000 ahead.
  estimator.accept({
    clientSentAtMs: 1000,
    serverTimeMs: 5050,
    clientReceivedAtMs: 1100,
  });

  assert.equal(estimator.offsetMs, 4000);
  assert.equal(estimator.roundTripMs, 100);
});

test("keeps the sample with the tightest round trip", () => {
  const estimator = createClockOffsetEstimator();

  estimator.accept({
    clientSentAtMs: 0,
    serverTimeMs: 4500,
    clientReceivedAtMs: 1000,
  });
  estimator.accept({
    clientSentAtMs: 2000,
    serverTimeMs: 6020,
    clientReceivedAtMs: 2040,
  });
  estimator.accept({
    clientSentAtMs: 3000,
    serverTimeMs: 7800,
    clientReceivedAtMs: 3600,
  });

  assert.equal(estimator.roundTripMs, 40);
  assert.equal(estimator.offsetMs, 4000);
});

test("ignores a malformed round trip", () => {
  const estimator = createClockOffsetEstimator();

  estimator.accept({ clientSentAtMs: 1000 });
  estimator.accept({
    clientSentAtMs: 1000,
    serverTimeMs: 5050,
    clientReceivedAtMs: 900,
  });

  assert.equal(estimator.offsetMs, null);
});

test("breaks perceived latency into the parts that can be acted on", () => {
  const marks = {
    speech_ended_at_ms: 10_000,
    segment_cut_at_ms: 10_900,
    trailing_silence_ms: 900,
    chunk_published_at_ms: 11_500,
  };

  const report = buildLatencyReport({
    marks,
    clientReceivedAtMs: 7_560,
    playbackDelayMs: 140,
    serverClockOffsetMs: 4_000,
  });

  // Waiting to decide the turn was over.
  assert.equal(report.endpointingMs, 900);
  // ASR + translation + first speech chunk.
  assert.equal(report.pipelineMs, 600);
  // 11_500 server == 7_500 client, received at 7_560.
  assert.equal(report.transportMs, 60);
  assert.equal(report.playbackMs, 140);
  assert.equal(report.totalMs, 1_700);
  assert.equal(report.estimated, false);
});

test("marks the report estimated when the clock offset is unknown", () => {
  const report = buildLatencyReport({
    marks: {
      speech_ended_at_ms: 10_000,
      segment_cut_at_ms: 10_900,
      trailing_silence_ms: 900,
      chunk_published_at_ms: 11_500,
    },
    clientReceivedAtMs: 7_560,
    playbackDelayMs: 140,
    serverClockOffsetMs: null,
  });

  assert.equal(report.estimated, true);
  assert.equal(report.transportMs, null);
  // The parts measured on a single clock stay exact.
  assert.equal(report.endpointingMs, 900);
  assert.equal(report.pipelineMs, 600);
  assert.equal(report.playbackMs, 140);
  assert.equal(report.totalMs, null);
});

test("returns null when the server sent no marks", () => {
  assert.equal(
    buildLatencyReport({
      marks: undefined,
      clientReceivedAtMs: 1,
      playbackDelayMs: 1,
    }),
    null,
  );
});
