import test from "node:test";
import assert from "node:assert/strict";
import { createDuckingController } from "../src/rtls/originalAudioDucking.js";

function build() {
  const levels = [];
  const controller = createDuckingController({
    setVolume: (value) => levels.push(value),
    listeningVolume: 0.25,
    duckedVolume: 0.05,
  });
  return { controller, levels };
}

test("plays the original call at full volume with translation off", () => {
  const { controller, levels } = build();

  controller.update({
    translationActive: false,
    translatedSpeechPlaying: false,
  });

  assert.deepEqual(levels, [1]);
});

test("keeps the original speaker audible underneath the translation", () => {
  const { controller, levels } = build();

  controller.update({
    translationActive: true,
    translatedSpeechPlaying: false,
  });

  // Audible, not silenced: the listener still hears tone and emotion.
  assert.deepEqual(levels, [0.25]);
});

test("ducks further while translated speech is sounding", () => {
  const { controller, levels } = build();

  controller.update({
    translationActive: true,
    translatedSpeechPlaying: false,
  });
  controller.update({
    translationActive: true,
    translatedSpeechPlaying: true,
  });

  assert.deepEqual(levels, [0.25, 0.05]);
});

test("restores the level once translated speech stops", () => {
  const { controller, levels } = build();

  controller.update({
    translationActive: true,
    translatedSpeechPlaying: true,
  });
  controller.update({
    translationActive: true,
    translatedSpeechPlaying: false,
  });

  assert.deepEqual(levels, [0.05, 0.25]);
});

test("does not rewrite the volume when nothing changed", () => {
  const { controller, levels } = build();

  for (let i = 0; i < 5; i += 1) {
    controller.update({
      translationActive: true,
      translatedSpeechPlaying: true,
    });
  }

  assert.deepEqual(levels, [0.05]);
});

test("rejects a missing volume channel", () => {
  assert.throws(() => createDuckingController({}), TypeError);
});
