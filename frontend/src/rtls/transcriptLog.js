/**
 * The running record of a consultation, in both languages.
 *
 * Captions arrive ahead of the translated voice, so this fills while
 * the speech is still being synthesised. Nothing here is persisted:
 * the log lives for the length of the call and is cleared with it.
 */
export function createTranscriptLog({
  consultationId,
  participantId,
  limit = 200,
} = {}) {
  for (const [name, value] of Object.entries({
    consultationId, participantId,
  })) {
    if (typeof value !== "string" || !value.trim()) {
      throw new TypeError(`${name} is required`);
    }
  }

  const entries = [];
  const seen = new Set();

  return {
    accept(message) {
      if (!message || message.type !== "transcript.ready") return null;
      if (message.session_id !== consultationId) return null;

      const fromMe = message.sender_id === participantId;
      const toMe = message.recipient_id === participantId;
      // A transcript for a consultation this participant is not part of
      // must never be shown, whatever the server sent.
      if (!fromMe && !toMe) return null;

      const sourceText = String(message.source_text || "").trim();
      const translatedText = String(
        message.translated_text || "",
      ).trim();
      if (!sourceText && !translatedText) return null;

      // A retried turn carries the same direction and sequence.
      const key = `${message.direction}:${message.sequence}`;
      if (seen.has(key)) return null;
      seen.add(key);

      const entry = {
        id: key,
        sequence: message.sequence,
        direction: message.direction,
        speaker: fromMe ? "me" : "them",
        sourceText,
        translatedText,
        sourceLanguage: message.source_language,
        targetLanguage: message.target_language,
        at: Date.now(),
      };

      entries.push(entry);

      // A long consultation must not grow the page without bound.
      while (entries.length > limit) {
        const dropped = entries.shift();
        seen.delete(dropped.id);
      }

      return entry;
    },

    get entries() {
      return entries.slice();
    },

    clear() {
      entries.length = 0;
      seen.clear();
    },
  };
}
