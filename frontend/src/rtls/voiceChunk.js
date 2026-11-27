import { decodePcm16LE } from "./pcm16.js";

export function decodeVoiceChunk(message) {
  if (!message || message.type !== "voice.chunk") {
    throw new TypeError("Expected a voice.chunk message");
  }
  if (message.encoding !== "pcm_s16le") {
    throw new TypeError("Unsupported voice chunk encoding");
  }
  if (typeof message.audio_b64 !== "string") {
    throw new TypeError("Voice chunk audio must be base64 text");
  }
  if (!Number.isInteger(message.sample_rate) || message.sample_rate <= 0) {
    throw new RangeError("Invalid sample rate");
  }
  if (!Number.isInteger(message.channels) || message.channels <= 0) {
    throw new RangeError("Invalid channel count");
  }

  const binary = atob(message.audio_b64);
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  const samples = decodePcm16LE(bytes);

  if (samples.length % message.channels !== 0) {
    throw new RangeError("Incomplete PCM channel frame");
  }

  return {
    samples,
    sampleRate: message.sample_rate,
    channels: message.channels,
    sessionId: message.session_id,
    senderId: message.sender_id,
    recipientId: message.recipient_id,
    direction: message.direction,
    sequence: message.sequence,
    chunkIndex: message.chunk_index,
    isFinal: message.is_final,
  };
}
