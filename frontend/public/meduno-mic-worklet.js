/**
 * Microphone capture on the audio thread.
 *
 * ScriptProcessorNode, which this replaces, runs its callback on the
 * main thread, so a React render or a slow paint could delay it and
 * drop captured audio. An AudioWorklet runs on the audio thread and
 * keeps capturing regardless of what the page is doing.
 *
 * This file is loaded through addModule(), so it cannot import: the
 * encoder below is deliberately a copy of encodePcm16LE in pcm16.js,
 * which is unit tested. Keep the two in step.
 */
class MicrophoneCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const frameSize =
      options?.processorOptions?.frameSize ?? 1024;
    this.frameSize = frameSize;
    this.pending = new Float32Array(frameSize);
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i += 1) {
      this.pending[this.filled] = channel[i];
      this.filled += 1;

      if (this.filled === this.frameSize) {
        this.emit();
        this.filled = 0;
      }
    }

    return true;
  }

  emit() {
    const samples = this.pending;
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

    this.port.postMessage(
      {
        bytes,
        rms: Math.sqrt(energy / samples.length),
        frames: samples.length,
      },
      [bytes],
    );
  }
}

registerProcessor(
  "meduno-microphone-capture",
  MicrophoneCaptureProcessor,
);
