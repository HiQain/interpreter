import test from "node:test";
import assert from "node:assert/strict";
import { createTranscriptLog } from "../src/rtls/transcriptLog.js";

function build(overrides = {}) {
  return createTranscriptLog({
    consultationId: "consultation-1",
    participantId: "patient@example.com",
    ...overrides,
  });
}

function transcript(overrides = {}) {
  return {
    type: "transcript.ready",
    session_id: "consultation-1",
    sender_id: "doctor@example.com",
    recipient_id: "patient@example.com",
    direction: "doctor-to-patient",
    sequence: 1,
    source_text: "Where does it hurt",
    translated_text: "آپ کو درد کہاں ہو رہا ہے",
    source_language: "en",
    target_language: "ur",
    ...overrides,
  };
}

test("keeps what the other participant said, in both languages", () => {
  const log = build();
  const entry = log.accept(transcript());

  assert.equal(entry.speaker, "them");
  assert.equal(entry.sourceText, "Where does it hurt");
  assert.equal(entry.translatedText, "آپ کو درد کہاں ہو رہا ہے");
  assert.equal(entry.sourceLanguage, "en");
  assert.equal(entry.targetLanguage, "ur");
  assert.equal(log.entries.length, 1);
});

test("marks the listener's own speech when it is echoed back", () => {
  const log = build();
  const entry = log.accept(
    transcript({
      sender_id: "patient@example.com",
      recipient_id: "doctor@example.com",
      direction: "patient-to-doctor",
    }),
  );

  assert.equal(entry.speaker, "me");
});

test("ignores anything that is not a transcript", () => {
  const log = build();

  assert.equal(log.accept({ type: "voice.chunk" }), null);
  assert.equal(log.accept(null), null);
  assert.equal(log.entries.length, 0);
});

test("ignores a transcript from another consultation", () => {
  const log = build();

  assert.equal(
    log.accept(transcript({ session_id: "consultation-2" })),
    null,
  );
  assert.equal(log.entries.length, 0);
});

test("ignores a transcript this participant is not part of", () => {
  const log = build();

  assert.equal(
    log.accept(
      transcript({
        sender_id: "someone@example.com",
        recipient_id: "another@example.com",
      }),
    ),
    null,
  );
});

test("a retried turn does not appear twice", () => {
  const log = build();

  log.accept(transcript());
  log.accept(transcript());

  assert.equal(log.entries.length, 1);
});

test("the same sequence in each direction is kept apart", () => {
  const log = build();

  log.accept(transcript({ sequence: 4 }));
  log.accept(
    transcript({
      sequence: 4,
      sender_id: "patient@example.com",
      recipient_id: "doctor@example.com",
      direction: "patient-to-doctor",
    }),
  );

  assert.equal(log.entries.length, 2);
});

test("a long consultation does not grow without bound", () => {
  const log = build({ limit: 3 });

  for (let sequence = 1; sequence <= 5; sequence += 1) {
    log.accept(transcript({ sequence }));
  }

  assert.equal(log.entries.length, 3);
  // The oldest turns are the ones dropped.
  assert.deepEqual(
    log.entries.map((entry) => entry.sequence),
    [3, 4, 5],
  );
});

test("an empty transcript is not recorded", () => {
  const log = build();

  assert.equal(
    log.accept(transcript({ source_text: "  ", translated_text: " " })),
    null,
  );
  assert.equal(log.entries.length, 0);
});

test("clearing empties the log", () => {
  const log = build();
  log.accept(transcript());
  log.clear();

  assert.equal(log.entries.length, 0);
});

test("requires the consultation and participant", () => {
  assert.throws(() => createTranscriptLog({}), TypeError);
});
