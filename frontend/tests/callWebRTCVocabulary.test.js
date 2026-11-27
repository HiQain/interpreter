import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(
  new URL("../src/pages/CallWebRTC.jsx", import.meta.url),
  "utf8",
);

const appSource = readFileSync(
  new URL("../src/App.jsx", import.meta.url),
  "utf8",
);

test("source language is initialized before ASR vocabulary is resolved", () => {
  const languageState = source.indexOf(
    'const [srcLang, setSrcLang] = useState("ur")',
  );
  const vocabularyMemo = source.indexOf(
    "const asrVocabulary = useMemo(",
  );

  assert.notEqual(languageState, -1);
  assert.notEqual(vocabularyMemo, -1);
  assert.ok(
    languageState < vocabularyMemo,
    "srcLang must exist before the vocabulary memo executes",
  );
});

test("configured vocabulary has a stable empty default", () => {
  assert.match(
    source,
    /asrVocabulary:\s*configuredAsrVocabulary\s*=\s*null/,
  );
});


test("App passes a stable empty vocabulary value", () => {
  assert.doesNotMatch(
    appSource,
    /consultation\.asr_vocabulary\s*\|\|\s*\[\]/,
  );
  assert.match(
    appSource,
    /consultation\.asr_vocabulary\s*\|\|\s*null/,
  );
});

test("server vocabulary count is authoritative", () => {
  assert.match(
    source,
    /message\.asr_vocabulary_source\s*!==\s*"server"/,
  );
});
