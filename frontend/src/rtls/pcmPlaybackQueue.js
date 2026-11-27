export class PcmPlaybackQueue {
  constructor({ context, initialBufferMs = 40 }) {
    if (!Number.isFinite(initialBufferMs) || initialBufferMs < 0) {
      throw new RangeError("Invalid initial buffer duration");
    }
    this.context = context;
    this.initialBufferSeconds = initialBufferMs / 1000;
    this.nextTime = null;
    this.sources = new Set();
    this.sourceMetadata = new WeakMap();
    this.sequenceStates = new Map();
  }

  /**
   * Whether translated audio is still sounding.
   *
   * `tailSeconds` extends the window past the last scheduled sample, to
   * cover the acoustic delay between speaker and microphone.
   */
  isActive(tailSeconds = 0) {
    if (this.nextTime === null) return false;
    return this.nextTime + tailSeconds > this.context.currentTime;
  }

  clear() {
    for (const state of this.sequenceStates.values()) {
      state.cancelledThrough = state.latest;
    }
    const sources = Array.from(this.sources);
    this.sources.clear();
    this.nextTime = null;

    for (const source of sources) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Continue cleanup if a source has already stopped.
      }
      try {
        source.disconnect();
      } catch {
        // One source must not prevent cleanup of the others.
      }
    }
  }

  cancelSequence(identity) {
    const route = [
      identity.sessionId, identity.senderId,
      identity.recipientId, identity.direction,
    ];
    if (route.some((value) => typeof value !== "string" || !value.trim())) {
      throw new TypeError("Cancellation requires routing identity");
    }
    if (!Number.isSafeInteger(identity.sequence) || identity.sequence < 0) {
      throw new RangeError("Invalid cancellation sequence");
    }

    const key = JSON.stringify(route);
    const state = this.sequenceStates.get(key) || {
      latest: -1,
      cancelledThrough: -1,
    };
    state.cancelledSequences ??= new Set();
    state.cancelledSequences.add(identity.sequence);
    state.latest = Math.max(state.latest, identity.sequence);
    this.sequenceStates.set(key, state);

    let removed = false;
    for (const source of Array.from(this.sources)) {
      const metadata = this.sourceMetadata.get(source);
      if (
        metadata?.key !== key ||
        metadata.sequence !== identity.sequence
      ) continue;

      removed = true;
      this.sources.delete(source);
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Continue cleanup even if this source already stopped.
      }
      try {
        source.disconnect();
      } catch {
        // Other matching sources must still be cleaned up.
      }
    }

    if (removed) {
      let latestEnd = null;
      for (const source of this.sources) {
        const endTime = this.sourceMetadata.get(source).endTime;
        latestEnd = latestEnd === null
          ? endTime
          : Math.max(latestEnd, endTime);
      }
      this.nextTime = latestEnd;
    }
  }

  enqueue(chunk) {
    const { samples, sampleRate, channels } = chunk;
    if (!(samples instanceof Float32Array)) {
      throw new TypeError("Expected Float32 audio samples");
    }
    if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
      throw new RangeError("Invalid sample rate");
    }
    if (!Number.isInteger(channels) || channels <= 0) {
      throw new RangeError("Invalid channel count");
    }
    if (samples.length % channels !== 0) {
      throw new RangeError("Incomplete PCM channel frame");
    }
    const route = [
      chunk.sessionId, chunk.senderId, chunk.recipientId, chunk.direction,
    ];
    if (route.some((value) => typeof value !== "string" || !value.trim())) {
      throw new TypeError("Playback chunk requires routing identity");
    }
    if (!Number.isSafeInteger(chunk.sequence) || chunk.sequence < 0) {
      throw new RangeError("Invalid playback sequence");
    }

    const key = JSON.stringify(route);
    const state = this.sequenceStates.get(key) || {
      latest: -1,
      cancelledThrough: -1,
    };
    if (
      chunk.sequence <= state.cancelledThrough ||
      state.cancelledSequences?.has(chunk.sequence)
    ) return null;

    const rememberSequence = () => {
      state.latest = Math.max(state.latest, chunk.sequence);
      this.sequenceStates.set(key, state);
    };
    if (samples.length === 0) {
      rememberSequence();
      return null;
    }

    const ctx = this.context;
    if (ctx.state !== "running") {
      throw new Error("Playback AudioContext must be running");
    }

    const frameCount = samples.length / channels;
    const buffer = ctx.createBuffer(channels, frameCount, sampleRate);
    for (let channel = 0; channel < channels; channel += 1) {
      const output = buffer.getChannelData(channel);
      for (let frame = 0; frame < frameCount; frame += 1) {
        output[frame] = samples[frame * channels + channel];
      }
    }

    const startAt =
      this.nextTime === null || this.nextTime < ctx.currentTime
        ? ctx.currentTime + this.initialBufferSeconds
        : this.nextTime;

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.onended = () => {
      this.sources.delete(source);
      source.disconnect();
    };

    this.sourceMetadata.set(source, {
      key,
      sequence: chunk.sequence,
      endTime: startAt + buffer.duration,
    });
    this.sources.add(source);
    try {
      source.start(startAt);
    } catch (error) {
      this.sources.delete(source);
      source.disconnect();
      throw error;
    }
    this.nextTime = startAt + buffer.duration;
    rememberSequence();
    // When this audio will actually sound, so perceived latency can be
    // measured to the speaker rather than only to the network.
    return startAt;
  }
}
