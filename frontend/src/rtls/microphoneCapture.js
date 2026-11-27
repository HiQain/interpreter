import { encodePcm16LE } from "./pcm16.js";

const PROCESSOR_NAME = "meduno-microphone-capture";

/**
 * Captures microphone audio as PCM16 frames.
 *
 * Prefers an AudioWorklet, which runs on the audio thread and keeps
 * capturing while the page renders. Falls back to the deprecated
 * ScriptProcessorNode when worklets are unavailable or blocked, because
 * capturing on the main thread is still far better than not capturing.
 */
export async function startMicrophoneCapture({
  context,
  stream,
  frameSize = 1024,
  onFrame,
  workletUrl = null,
  workletNodeFactory = null,
} = {}) {
  if (typeof onFrame !== "function") {
    throw new TypeError("Capture requires an onFrame callback");
  }

  const source = context.createMediaStreamSource(stream);
  const silent = context.createGain();
  silent.gain.value = 0;

  const chunkMsFor = (frames) =>
    (frames / context.sampleRate) * 1000;

  if (context.audioWorklet && workletUrl && workletNodeFactory) {
    try {
      await context.audioWorklet.addModule(workletUrl);

      const node = workletNodeFactory(context, PROCESSOR_NAME, {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1,
        processorOptions: { frameSize },
      });

      node.port.onmessage = (event) => {
        const { bytes, rms, frames } = event.data || {};
        if (!bytes) return;
        onFrame({ bytes, rms, chunkMs: chunkMsFor(frames) });
      };

      source.connect(node);
      node.connect(silent);
      silent.connect(context.destination);

      return {
        mode: "worklet",
        stop() {
          node.port.onmessage = null;
          for (const item of [source, node, silent]) {
            try { item.disconnect(); } catch { /* already gone */ }
          }
        },
      };
    } catch {
      // Blocked or unsupported: fall through to the main thread.
    }
  }

  const processor = context.createScriptProcessor(frameSize, 1, 1);

  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    const { bytes, rms } = encodePcm16LE(input);
    onFrame({ bytes, rms, chunkMs: chunkMsFor(input.length) });
  };

  source.connect(processor);
  processor.connect(silent);
  silent.connect(context.destination);

  return {
    mode: "script-processor",
    stop() {
      processor.onaudioprocess = null;
      for (const item of [source, processor, silent]) {
        try { item.disconnect(); } catch { /* already gone */ }
      }
    },
  };
}
