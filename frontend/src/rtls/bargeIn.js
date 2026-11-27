/**
 * Detects the listener talking over the translation.
 *
 * While translated speech is sounding, the microphone also hears that
 * speech coming back off the speaker. Interrupting therefore cannot be
 * decided on "is there sound" alone: it needs sound that is clearly
 * louder than the echo and that keeps going, since echo tracks the
 * translation and stops when it stops.
 *
 * `activationRms` and `sustainMs` decide that, and both need tuning
 * against a real consultation on real hardware.
 */
export function createBargeInDetector({
  activationRms = 0.05,
  sustainMs = 200,
  onBargeIn,
} = {}) {
  if (typeof onBargeIn !== "function") {
    throw new TypeError("Barge-in requires an onBargeIn callback");
  }
  if (!Number.isFinite(activationRms) || activationRms <= 0) {
    throw new RangeError("activationRms must be positive");
  }
  if (!Number.isFinite(sustainMs) || sustainMs <= 0) {
    throw new RangeError("sustainMs must be positive");
  }

  let sustainedMs = 0;

  return {
    feed({ rms, chunkMs, playbackActive } = {}) {
      // Nothing to interrupt.
      if (!playbackActive) {
        sustainedMs = 0;
        return false;
      }

      if (!Number.isFinite(rms) || rms < activationRms) {
        // A blip of echo or a knock drops straight back below the
        // line, so the run has to restart.
        sustainedMs = 0;
        return false;
      }

      sustainedMs += Number.isFinite(chunkMs) ? chunkMs : 0;
      if (sustainedMs < sustainMs) return false;

      sustainedMs = 0;
      onBargeIn();
      return true;
    },

    reset() {
      sustainedMs = 0;
    },
  };
}
