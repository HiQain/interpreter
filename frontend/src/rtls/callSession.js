/**
 * Ring, answer, decline, hang up.
 *
 * The signaling room relays any message to the other participant, so
 * the call handshake lives entirely here. Both participants are already
 * in the room before anyone calls: joining the room is being reachable,
 * not being in a call.
 */
const STATES = ["idle", "dialing", "ringing", "connected"];

export function createCallSession({
  participantId,
  send,
  onStateChange = () => {},
} = {}) {
  if (typeof participantId !== "string" || !participantId.trim()) {
    throw new TypeError("A call session requires a participant id");
  }
  if (typeof send !== "function") {
    throw new TypeError("A call session requires a send channel");
  }

  let state = "idle";
  let peerId = null;
  let lastReason = "";

  function moveTo(next, reason = "") {
    if (!STATES.includes(next)) {
      throw new RangeError(`Unknown call state: ${next}`);
    }
    if (next === state) return;

    state = next;
    lastReason = reason;
    if (state === "idle") peerId = null;
    onStateChange(state, reason);
  }

  function emit(type) {
    send({ type, from: participantId });
  }

  return {
    invite() {
      if (state !== "idle") return;
      moveTo("dialing");
      emit("call.invite");
    },

    accept() {
      if (state !== "ringing") return;
      moveTo("connected");
      emit("call.accept");
    },

    decline() {
      if (state !== "ringing") return;
      emit("call.decline");
      moveTo("idle", "declined here");
    },

    hangup() {
      if (state === "idle") return;
      emit("call.hangup");
      moveTo("idle", "ended here");
    },

    handle(message) {
      if (!message || typeof message.type !== "string") return;

      switch (message.type) {
        case "call.invite":
          if (state === "idle") {
            peerId = message.from || null;
            moveTo("ringing");
          } else if (state === "dialing") {
            // Both pressed call before either invite landed. Neither
            // side is ringing, so waiting for an answer would hang the
            // pair; both wanted the call, so connect.
            peerId = message.from || peerId;
            moveTo("connected");
            emit("call.accept");
          }
          return;

        case "call.accept":
          if (state === "dialing") {
            peerId = message.from || peerId;
            moveTo("connected");
          }
          return;

        case "call.decline":
          if (state === "dialing") moveTo("idle", "declined");
          return;

        case "call.hangup":
          if (state !== "idle") {
            moveTo("idle", "ended by the other participant");
          }
          return;

        default:
          // Offers, ICE and anything else belong to WebRTC, not here.
          return;
      }
    },

    get state() {
      return state;
    },

    get peerId() {
      return peerId;
    },

    get lastReason() {
      return lastReason;
    },
  };
}
