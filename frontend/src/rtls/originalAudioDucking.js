/**
 * Keeps the original speaker audible underneath the translation.
 *
 * Silencing the original call entirely strips out tone, urgency and
 * emotion, which in a consultation carry real clinical meaning. Instead
 * the original plays quietly underneath and is ducked further while
 * translated speech is sounding, the way an interpreter's voice-over
 * works.
 *
 * The levels need tuning by ear on real hardware.
 */
export function createDuckingController({
  setVolume,
  baseVolume = 1,
  listeningVolume = 0.25,
  duckedVolume = 0.05,
} = {}) {
  if (typeof setVolume !== "function") {
    throw new TypeError("Ducking requires a setVolume channel");
  }

  for (const [name, value] of Object.entries({
    baseVolume, listeningVolume, duckedVolume,
  })) {
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new RangeError(`${name} must be between 0 and 1`);
    }
  }

  let applied = null;

  return {
    update({ translationActive, translatedSpeechPlaying } = {}) {
      let target = baseVolume;

      if (translationActive) {
        target = translatedSpeechPlaying
          ? duckedVolume
          : listeningVolume;
      }

      if (target === applied) return applied;

      applied = target;
      setVolume(target);
      return target;
    },

    get volume() {
      return applied;
    },
  };
}
