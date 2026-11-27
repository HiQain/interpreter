/**
 * Saving what was said, from the copy the browser already holds.
 *
 * This needs no server retention: the file is built from the turns on
 * screen, so a deployment that keeps nothing can still hand a record to
 * the people who were in the consultation.
 */
function safeName(value) {
  // The consultation id reaches the filename, so it cannot carry a path.
  return String(value || "consultation")
    .replace(/[^a-zA-Z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64) || "consultation";
}

function speakerOf(turn, meta) {
  return turn.speaker === "me" ? meta.me : meta.counterpart;
}

function stamp(at) {
  const date = new Date(at);
  return Number.isNaN(date.getTime())
    ? ""
    : date.toISOString().replace("T", " ").slice(0, 19);
}

function toText(turns, meta) {
  const lines = [
    `MEDUNO consultation transcript`,
    `Consultation: ${meta.consultationId}`,
    `Participants: ${meta.me || "unknown"}, ${
      meta.counterpart || "unknown"
    }`,
    `Exported: ${stamp(Date.now())}`,
    "",
  ];

  if (turns.length === 0) {
    lines.push("No turns were recorded in this consultation.");
  }

  for (const turn of turns) {
    lines.push(`[${stamp(turn.at)}] ${speakerOf(turn, meta)}`);
    lines.push(`  (${turn.sourceLanguage}) ${turn.sourceText}`);
    lines.push(`  (${turn.targetLanguage}) ${turn.translatedText}`);
    lines.push("");
  }

  return lines.join("\n");
}

function toJson(turns, meta) {
  return JSON.stringify(
    {
      consultation_id: meta.consultationId,
      participants: [meta.me, meta.counterpart].filter(Boolean),
      exported_at_ms: Date.now(),
      turns: turns.map((turn) => ({
        sequence: turn.sequence,
        direction: turn.direction,
        speaker_id: speakerOf(turn, meta),
        source_text: turn.sourceText,
        translated_text: turn.translatedText,
        source_language: turn.sourceLanguage,
        target_language: turn.targetLanguage,
        at_ms: turn.at,
      })),
    },
    null,
    2,
  );
}

export function buildTranscriptFile(turns, meta, format = "text") {
  const ordered = [...(turns || [])].sort(
    (left, right) => (left.at || 0) - (right.at || 0),
  );
  const base = safeName(meta?.consultationId);
  const day = new Date().toISOString().slice(0, 10);

  if (format === "json") {
    return {
      filename: `meduno-${base}-${day}.json`,
      mime: "application/json",
      content: toJson(ordered, meta || {}),
    };
  }

  return {
    filename: `meduno-${base}-${day}.txt`,
    mime: "text/plain;charset=utf-8",
    content: toText(ordered, meta || {}),
  };
}
