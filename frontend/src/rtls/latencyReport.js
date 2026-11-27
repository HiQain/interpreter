/**
 * Measures what the listener actually waits through.
 *
 * Perceived latency spans two devices, so the clocks differ. Three of
 * the four parts avoid that problem: endpointing and pipeline are both
 * stamped by the server, and playback is measured entirely in the
 * browser. Only the network hop crosses clocks, so it needs the offset
 * estimated from a ping round trip, and is reported as unknown until
 * one completes.
 */

/**
 * NTP-style offset: the server stamp is compared against the midpoint of
 * the client's own send and receive times. The tightest round trip gives
 * the least uncertainty, so that sample wins.
 */
export function createClockOffsetEstimator() {
  let bestRoundTripMs = null;
  let bestOffsetMs = null;

  return {
    accept({ clientSentAtMs, serverTimeMs, clientReceivedAtMs } = {}) {
      if (
        !Number.isFinite(clientSentAtMs) ||
        !Number.isFinite(serverTimeMs) ||
        !Number.isFinite(clientReceivedAtMs)
      ) return false;

      const roundTripMs = clientReceivedAtMs - clientSentAtMs;
      if (roundTripMs < 0) return false;

      if (bestRoundTripMs !== null && roundTripMs >= bestRoundTripMs) {
        return false;
      }

      bestRoundTripMs = roundTripMs;
      bestOffsetMs =
        serverTimeMs - (clientSentAtMs + clientReceivedAtMs) / 2;
      return true;
    },

    get offsetMs() {
      return bestOffsetMs;
    },

    get roundTripMs() {
      return bestRoundTripMs;
    },
  };
}

export function buildLatencyReport({
  marks,
  clientReceivedAtMs,
  playbackDelayMs,
  serverClockOffsetMs = null,
} = {}) {
  if (!marks || typeof marks !== "object") return null;

  const speechEndedAt = Number(marks.speech_ended_at_ms);
  const cutAt = Number(marks.segment_cut_at_ms);
  const publishedAt = Number(marks.chunk_published_at_ms);

  if (
    !Number.isFinite(speechEndedAt) ||
    !Number.isFinite(cutAt) ||
    !Number.isFinite(publishedAt)
  ) return null;

  // Silence waited through before the turn was judged over. On a warm
  // GPU this is usually the largest single part.
  const endpointingMs = Math.round(cutAt - speechEndedAt);
  // ASR, translation and the first speech chunk.
  const pipelineMs = Math.round(publishedAt - cutAt);
  const playback = Number.isFinite(playbackDelayMs)
    ? Math.round(playbackDelayMs)
    : null;

  const offsetKnown = Number.isFinite(serverClockOffsetMs);
  const transportMs = offsetKnown
    ? Math.round(
      clientReceivedAtMs - (publishedAt - serverClockOffsetMs),
    )
    : null;

  const totalMs =
    transportMs === null || playback === null
      ? null
      : endpointingMs + pipelineMs + transportMs + playback;

  return {
    endpointingMs,
    pipelineMs,
    transportMs,
    playbackMs: playback,
    totalMs,
    estimated: !offsetKnown,
  };
}
