/**
 * Encodes captured audio and reports its level in one pass.
 *
 * The level is only used to notice an interruption; utterance
 * boundaries are decided by the backend segmenter.
 */
export function encodePcm16LE(samples) {
  if (!(samples instanceof Float32Array)) {
    throw new TypeError("Capture input must be a Float32Array");
  }

  const bytes = new ArrayBuffer(samples.length * 2);
  const view = new DataView(bytes);
  let energy = 0;

  for (let i = 0; i < samples.length; i += 1) {
    const value = Math.max(-1, Math.min(1, samples[i]));
    energy += value * value;
    view.setInt16(
      i * 2,
      value < 0 ? value * 32768 : value * 32767,
      true,
    );
  }

  return {
    bytes,
    rms: samples.length === 0
      ? 0
      : Math.sqrt(energy / samples.length),
  };
}

export function decodePcm16LE(bytes) {
  if (!(bytes instanceof Uint8Array)) {
    throw new TypeError("PCM input must be a Uint8Array");
  }
  if (bytes.byteLength % 2 !== 0) {
    throw new RangeError("PCM16 input must contain complete 2-byte samples");
  }

  const view = new DataView(
    bytes.buffer,
    bytes.byteOffset,
    bytes.byteLength,
  );
  const samples = new Float32Array(bytes.byteLength / 2);

  for (let i = 0; i < samples.length; i += 1) {
    samples[i] = view.getInt16(i * 2, true) / 32768;
  }

  return samples;
}
