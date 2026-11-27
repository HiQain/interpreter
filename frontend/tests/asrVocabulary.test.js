import test from "node:test";
import assert from "node:assert/strict";

import {
  MAX_ASR_VOCABULARY_TERMS,
  normalizeAsrVocabulary,
  resolveAsrVocabulary,
} from "../src/rtls/asrVocabulary.js";

test("normalizes and deduplicates explicit vocabulary", () => {
  assert.deepEqual(
    normalizeAsrVocabulary([
      "  شعیب احمد  ",
      "میڈونو",
      "شعیب احمد",
    ]),
    ["شعیب احمد", "میڈونو"],
  );
});

test("accepts comma and newline separated vocabulary", () => {
  assert.deepEqual(
    normalizeAsrVocabulary(
      "شعیب احمد، میڈونو\nبلڈ پریشر",
    ),
    ["شعیب احمد", "میڈونو", "بلڈ پریشر"],
  );
});

test("drops malformed and unsafe vocabulary terms", () => {
  assert.deepEqual(
    normalizeAsrVocabulary([
      "",
      123,
      "شعیب\nاحمد",
      "x".repeat(65),
      "میڈونو",
    ]),
    ["میڈونو"],
  );
});

test("limits vocabulary to the server contract", () => {
  const vocabulary = normalizeAsrVocabulary(
    Array.from({ length: 30 }, (_, index) => `term-${index}`),
  );

  assert.equal(
    vocabulary.length,
    MAX_ASR_VOCABULARY_TERMS,
  );
  assert.equal(vocabulary[0], "term-0");
  assert.equal(vocabulary.at(-1), "term-15");
});

test("selects only the active language vocabulary", () => {
  assert.deepEqual(
    resolveAsrVocabulary({
      language: "ur",
      profile: {
        asrVocabularyByLanguage: {
          ur: ["شعیب احمد"],
          en: ["Shoaib Ahmed"],
        },
      },
    }),
    ["شعیب احمد"],
  );
});

test("uses explicit spoken name without guessing from profile name", () => {
  const profile = {
    name: "Shoaib Ahmed",
    spokenNameByLanguage: {
      ur: "شعیب احمد",
    },
  };

  assert.deepEqual(
    resolveAsrVocabulary({
      language: "ur",
      profile,
    }),
    ["شعیب احمد"],
  );

  assert.deepEqual(
    resolveAsrVocabulary({
      language: "en",
      profile: {
        name: "Shoaib Ahmed",
      },
    }),
    [],
  );
});

test("combines consultation and profile vocabulary safely", () => {
  assert.deepEqual(
    resolveAsrVocabulary({
      language: "ur",
      configured: ["بلڈ پریشر", "شعیب احمد"],
      profile: {
        asr_vocabulary_by_language: {
          ur: ["شعیب احمد", "میڈونو"],
        },
      },
    }),
    ["بلڈ پریشر", "شعیب احمد", "میڈونو"],
  );
});

test("counts Unicode code points consistently with the server", () => {
  const emojiTerm = "🩺".repeat(40);

  assert.deepEqual(
    normalizeAsrVocabulary([emojiTerm]),
    [emojiTerm],
  );
});

test("preserves safe Urdu and Persian joiners", () => {
  const zwnjTerm = "میڈونو\u200cہیلتھ";
  const zwjTerm = "میڈونو\u200dہیلتھ";

  assert.deepEqual(
    normalizeAsrVocabulary([zwnjTerm, zwjTerm]),
    [zwnjTerm, zwjTerm],
  );
});

test("prioritizes the spoken name before general vocabulary", () => {
  const configured = Array.from(
    { length: MAX_ASR_VOCABULARY_TERMS },
    (_, index) => `term-${index}`,
  );

  const vocabulary = resolveAsrVocabulary({
    language: "ur",
    configured,
    profile: {
      spokenNameByLanguage: {
        ur: "شعیب احمد",
      },
    },
  });

  assert.equal(vocabulary.length, MAX_ASR_VOCABULARY_TERMS);
  assert.equal(vocabulary[0], "شعیب احمد");
  assert.equal(vocabulary.includes("term-15"), false);
});
