import test from "node:test";
import assert from "node:assert/strict";
import { decodePcm16LE } from "../src/rtls/pcm16.js";

test("decodes signed PCM16 little-endian samples into Float32 audio", () => {
  // -32768, -16384, 0, 16384, 32767
  const bytes = Uint8Array.from([
    0x00, 0x80,
    0x00, 0xc0,
    0x00, 0x00,
    0x00, 0x40,
    0xff, 0x7f,
  ]);

  const samples = decodePcm16LE(bytes);

  assert.ok(samples instanceof Float32Array);
  assert.deepEqual(
    Array.from(samples),
    [-1, -0.5, 0, 0.5, 32767 / 32768],
  );
});

test("respects byte offsets and lengths of sliced PCM buffers", () => {
  const backing = Uint8Array.from([
    0xff, 0x00, 0x80, 0x00, 0x40, 0xff,
  ]);
  const bytes = backing.subarray(1, 5);
  assert.deepEqual(Array.from(decodePcm16LE(bytes)), [-1, 0.5]);
});

test("empty PCM produces no samples", () => {
  const samples = decodePcm16LE(new Uint8Array(0));
  assert.ok(samples instanceof Float32Array);
  assert.equal(samples.length, 0);
});

test("rejects incomplete PCM16 samples", () => {
  assert.throws(
    () => decodePcm16LE(Uint8Array.from([0x00, 0x80, 0xff])),
    RangeError,
  );
});

test("rejects input that is not a byte array", () => {
  for (const value of [null, undefined, [0, 0], new ArrayBuffer(2)]) {
    assert.throws(() => decodePcm16LE(value), TypeError);
  }
});

test("encodes float samples to little endian PCM16 and reports level", async () => {
  const { encodePcm16LE } = await import("../src/rtls/pcm16.js");

  const { bytes, rms } = encodePcm16LE(
    new Float32Array([0, 0.5, -0.5, 1, -1]),
  );

  assert.equal(bytes.byteLength, 10);

  const view = new DataView(bytes);
  assert.equal(view.getInt16(0, true), 0);
  assert.equal(view.getInt16(2, true), 16383);
  assert.equal(view.getInt16(4, true), -16384);
  assert.equal(view.getInt16(6, true), 32767);
  assert.equal(view.getInt16(8, true), -32768);

  // Level is the root mean square of the same samples.
  const expected = Math.sqrt(
    (0 + 0.25 + 0.25 + 1 + 1) / 5,
  );
  assert.ok(Math.abs(rms - expected) < 1e-6);
});

test("clamps samples beyond the representable range", async () => {
  const { encodePcm16LE } = await import("../src/rtls/pcm16.js");

  const { bytes } = encodePcm16LE(new Float32Array([4, -4]));
  const view = new DataView(bytes);

  assert.equal(view.getInt16(0, true), 32767);
  assert.equal(view.getInt16(2, true), -32768);
});

test("an empty buffer encodes to nothing with no level", async () => {
  const { encodePcm16LE } = await import("../src/rtls/pcm16.js");

  const { bytes, rms } = encodePcm16LE(new Float32Array(0));

  assert.equal(bytes.byteLength, 0);
  assert.equal(rms, 0);
});

test("rejects a non float32 input", async () => {
  const { encodePcm16LE } = await import("../src/rtls/pcm16.js");

  assert.throws(() => encodePcm16LE([0, 1]), TypeError);
});
