import { decodeVoiceChunk } from "./voiceChunk.js";

export function createInterpreterOutputHandler({
  consultationId,
  participantId,
  queue,
  onFailure = () => {},
  onLatency = null,
} = {}) {
  for (const [name, value] of Object.entries({
    consultationId, participantId,
  })) {
    if (typeof value !== "string" || !value.trim()) {
      throw new TypeError(`${name} is required`);
    }
  }
  if (!queue || typeof queue.enqueue !== "function") {
    throw new TypeError("Playback queue is required");
  }

  return function receive(message) {
    if (!message || !["voice.chunk", "pipeline.failed"].includes(message.type)) {
      return;
    }
    if (message.session_id !== consultationId) return;
    if (message.recipient_id !== participantId) return;
    if (
      typeof message.sender_id !== "string" ||
      !message.sender_id.trim() ||
      message.sender_id === participantId
    ) return;

    if (message.type === "pipeline.failed") {
      if (message.code !== "voice_stream_incomplete") return;
      if (!Number.isSafeInteger(message.sequence) || message.sequence < 0) {
        throw new TypeError("Invalid failure sequence");
      }
      if (typeof message.direction !== "string" || !message.direction.trim()) {
        throw new TypeError("Failure direction is required");
      }
      if (typeof queue.cancelSequence !== "function") {
        throw new TypeError("Playback queue must support sequence cancellation");
      }
      if (typeof onFailure !== "function") {
        throw new TypeError("Failure callback must be a function");
      }

      const identity = {
        sessionId: message.session_id,
        senderId: message.sender_id,
        recipientId: message.recipient_id,
        direction: message.direction,
        sequence: message.sequence,
      };
      queue.cancelSequence(identity);
      onFailure({
        ...identity,
        code: "voice_stream_incomplete",
        detail: "Translated speech was interrupted.",
        retryable: false,
      });
      return;
    }

    const chunk = decodeVoiceChunk(message);
    const scheduledAtSeconds = queue.enqueue(chunk);

    // Only the opening chunk of a turn shows what the listener waited
    // through; later chunks are already streaming behind it.
    if (
      typeof onLatency === "function" &&
      chunk.chunkIndex === 0 &&
      message.latency &&
      typeof message.latency === "object"
    ) {
      onLatency({
        marks: message.latency,
        scheduledAtSeconds,
        sequence: chunk.sequence,
        direction: chunk.direction,
      });
    }
  };
}
