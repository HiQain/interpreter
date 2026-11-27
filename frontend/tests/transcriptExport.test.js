import test from "node:test";
import assert from "node:assert/strict";
import { buildTranscriptFile } from "../src/rtls/transcriptExport.js";

const turns = [
  {
    id: "doctor-to-patient:1",
    sequence: 1,
    direction: "doctor-to-patient",
    speaker: "them",
    sourceText: "Where does it hurt",
    translatedText: "آپ کو درد کہاں ہو رہا ہے",
    sourceLanguage: "en",
    targetLanguage: "ur",
    at: 1758000000000,
  },
  {
    id: "patient-to-doctor:1",
    sequence: 1,
    direction: "patient-to-doctor",
    speaker: "me",
    sourceText: "مجھے بخار ہے",
    translatedText: "I have a fever",
    sourceLanguage: "ur",
    targetLanguage: "en",
    at: 1758000009000,
  },
];

const meta = {
  consultationId: "consultation-1",
  me: "patient@example.com",
  counterpart: "doctor@example.com",
};

test("a text export reads as a consultation record", () => {
  const file = buildTranscriptFile(turns, meta, "text");

  assert.equal(file.mime, "text/plain;charset=utf-8");
  assert.ok(file.filename.endsWith(".txt"));
  assert.ok(file.filename.includes("consultation-1"));

  // Both languages of every turn survive the export.
  assert.ok(file.content.includes("Where does it hurt"));
  assert.ok(file.content.includes("آپ کو درد کہاں ہو رہا ہے"));
  assert.ok(file.content.includes("I have a fever"));
  assert.ok(file.content.includes("مجھے بخار ہے"));

  // And who said what.
  assert.ok(file.content.includes("doctor@example.com"));
  assert.ok(file.content.includes("patient@example.com"));
});

test("a json export keeps the structure for another system", () => {
  const file = buildTranscriptFile(turns, meta, "json");

  assert.equal(file.mime, "application/json");
  assert.ok(file.filename.endsWith(".json"));

  const parsed = JSON.parse(file.content);
  assert.equal(parsed.consultation_id, "consultation-1");
  assert.equal(parsed.turns.length, 2);
  assert.equal(parsed.turns[0].source_text, "Where does it hurt");
  assert.equal(parsed.turns[1].speaker_id, "patient@example.com");
});

test("turns are exported in the order they were spoken", () => {
  const file = buildTranscriptFile(turns, meta, "json");
  const parsed = JSON.parse(file.content);

  assert.deepEqual(
    parsed.turns.map((entry) => entry.at_ms),
    [1758000000000, 1758000009000],
  );
});

test("an empty consultation still produces a readable file", () => {
  const file = buildTranscriptFile([], meta, "text");

  assert.ok(file.content.includes("consultation-1"));
  assert.ok(file.content.length > 0);
});

test("an unknown format falls back to text rather than failing", () => {
  const file = buildTranscriptFile(turns, meta, "pdf");

  assert.equal(file.mime, "text/plain;charset=utf-8");
});

test("the filename carries no path separators", () => {
  const file = buildTranscriptFile(turns, {
    ...meta,
    consultationId: "../../etc/passwd",
  }, "text");

  assert.ok(!file.filename.includes("/"));
  assert.ok(!file.filename.includes("\\"));
});
