/**
 * Call negotiation helpers that do not depend on React.
 *
 * Kept separate from the call page so the rules that decide whether
 * media actually flows can be tested without a browser.
 */

const MEDIA_KINDS = ["audio", "video"];

/**
 * Attach the local microphone and camera to a peer connection.
 *
 * Both participants must do this, whichever side places the call. The
 * caller attaches before creating its offer; the answerer attaches after
 * accepting the offer, which reuses the transceivers the offer created.
 *
 * With `receiveOnlyFallback`, a kind the caller cannot send (for example
 * no camera) is still negotiated as receive-only. Without it the offer
 * would have no section for that kind and the other participant could
 * never send it back.
 */
export function attachLocalMedia(
  pc,
  stream,
  { receiveOnlyFallback = false } = {},
) {
  const attached = [];

  for (const kind of MEDIA_KINDS) {
    const track = stream
      ?.getTracks?.()
      .find((candidate) =>
        candidate.kind === kind && candidate.readyState === "live");

    if (track) {
      if (!pc.getSenders().some((sender) => sender.track === track)) {
        pc.addTrack(track, stream);
      }
      attached.push(kind);
      continue;
    }

    if (!receiveOnlyFallback) continue;

    const alreadyNegotiated = pc
      .getTransceivers()
      .some((transceiver) => transceiver.receiver?.track?.kind === kind);
    if (!alreadyNegotiated) {
      pc.addTransceiver(kind, { direction: "recvonly" });
    }
  }

  return attached;
}

/**
 * What to do with an offer that arrives while this side may already have
 * made an offer of its own (both pressed "Call" at the same moment).
 *
 * One side is polite and steps back; the other keeps its own offer. That
 * way exactly one offer survives instead of both being dropped or both
 * being answered.
 */
export function planIncomingOffer({ signalingState, polite }) {
  if (signalingState === "stable") return "answer";
  if (signalingState === "have-local-offer") {
    return polite ? "rollback" : "ignore";
  }
  return "ignore";
}

/**
 * Ask for camera and microphone, falling back to the microphone alone.
 *
 * A camera that is busy (another tab, another browser, another app) or
 * missing must not stop the call: the microphone is what the
 * consultation cannot do without. If even the microphone fails, that
 * error is the one reported.
 */
export async function requestUserMedia(mediaDevices, { video, audio }) {
  if (!mediaDevices?.getUserMedia) {
    const error = new Error("Media devices are unavailable");
    error.name = "InsecureContextError";
    throw error;
  }

  try {
    const stream = await mediaDevices.getUserMedia({ video, audio });
    return { stream, videoError: null };
  } catch (videoError) {
    const stream = await mediaDevices.getUserMedia({ audio });
    return { stream, videoError };
  }
}

export function describeMediaError(error) {
  switch (error?.name) {
    case "InsecureContextError":
      return (
        "The camera and microphone need a secure page. Open the app " +
        "from https:// or from localhost."
      );
    case "NotAllowedError":
    case "SecurityError":
      return (
        "Camera or microphone access is blocked. Allow it in the " +
        "address bar, then join again."
      );
    case "NotFoundError":
      return "No microphone was found on this device.";
    case "NotReadableError":
    case "AbortError":
      return (
        "The microphone is being used by another app or browser. " +
        "Close it and join again."
      );
    case "OverconstrainedError":
      return "This device cannot meet the requested audio settings.";
    default:
      return error?.message || "Could not start the call.";
  }
}

export function describeVideoUnavailable(error) {
  const reason =
    error?.name === "NotReadableError" || error?.name === "AbortError"
      ? "it is being used by another app, tab or browser"
      : error?.name === "NotAllowedError" || error?.name === "SecurityError"
        ? "access was blocked"
        : error?.name === "NotFoundError"
          ? "none was found"
          : "it could not be started";
  return `Camera unavailable (${reason}). You joined with the microphone only.`;
}

/**
 * Resolve when the signaling socket is open, reject if it closes or
 * errors first. A server that refuses the connection (bad token, not
 * assigned to the consultation) closes the socket without ever opening
 * it, and waiting on `open` alone would hang the join forever.
 */
export function waitForSocketOpen(socket, { timeoutMs = 10000 } = {}) {
  const OPEN = 1;

  return new Promise((resolve, reject) => {
    if (socket.readyState === OPEN) {
      resolve();
      return;
    }

    let timer;

    function settle(callback, value) {
      clearTimeout(timer);
      socket.removeEventListener("open", onOpen);
      socket.removeEventListener("close", onClose);
      socket.removeEventListener("error", onError);
      callback(value);
    }

    function onOpen() {
      settle(resolve);
    }

    function onClose() {
      settle(reject, new Error(
        "The consultation connection was refused. Sign in again, then " +
        "join.",
      ));
    }

    function onError() {
      settle(reject, new Error(
        "Could not reach the consultation server.",
      ));
    }

    socket.addEventListener("open", onOpen);
    socket.addEventListener("close", onClose);
    socket.addEventListener("error", onError);
    timer = setTimeout(() => {
      settle(reject, new Error(
        "Timed out connecting to the consultation server.",
      ));
    }, timeoutMs);
  });
}
