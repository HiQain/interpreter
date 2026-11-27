/**
 * Streams microphone frames to the interpreter socket.
 *
 * The client deliberately does no voice activity detection. Utterance
 * boundaries are decided by the backend segmenter, which is the only
 * place that sees the whole signal: a client-side gate never forwards
 * true silence, so the server could not calibrate its noise floor, and a
 * fixed client threshold clipped soft sentence onsets.
 *
 * The one thing the client must still decide is echo. Playback and
 * capture share a device, so translated speech would otherwise be picked
 * up by the microphone, transcribed, and sent back as the listener's own
 * words. While translated audio plays, capture is suppressed.
 */
export function createMicrophoneUplink({
  send,
  isPlaybackActive = () => false,
} = {}) {
  if (typeof send !== "function") {
    throw new TypeError("An uplink requires a send channel");
  }
  if (typeof isPlaybackActive !== "function") {
    throw new TypeError("isPlaybackActive must be a function");
  }

  let sentFrames = 0;
  let suppressedFrames = 0;

  return {
    pushFrame(frame) {
      if (isPlaybackActive()) {
        suppressedFrames += 1;
        return false;
      }

      send(frame);
      sentFrames += 1;
      return true;
    },

    get stats() {
      return { sentFrames, suppressedFrames };
    },
  };
}
