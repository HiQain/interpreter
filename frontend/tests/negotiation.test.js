import assert from "node:assert/strict";
import test from "node:test";

import {
  attachLocalMedia,
  describeMediaError,
  describeVideoUnavailable,
  planIncomingOffer,
  requestUserMedia,
  waitForSocketOpen,
} from "../src/webrtc/negotiation.js";
import { buildIceServers } from "../src/webrtc/peer.js";

function track(kind, readyState = "live") {
  return { kind, readyState };
}

function streamOf(...tracks) {
  return { getTracks: () => tracks };
}

// Mirrors the parts of RTCPeerConnection that attachLocalMedia relies on.
function fakePeer() {
  const senders = [];
  const transceivers = [];
  return {
    senders,
    transceivers,
    getSenders: () => senders,
    getTransceivers: () => transceivers,
    addTrack(mediaTrack) {
      senders.push({ track: mediaTrack });
      transceivers.push({ receiver: { track: { kind: mediaTrack.kind } } });
    },
    addTransceiver(kind, init) {
      transceivers.push({ receiver: { track: { kind } }, init });
    },
  };
}

test("attaches both the microphone and the camera", () => {
  const pc = fakePeer();
  const audio = track("audio");
  const video = track("video");

  const attached = attachLocalMedia(pc, streamOf(audio, video));

  assert.deepEqual(attached, ["audio", "video"]);
  assert.deepEqual(pc.senders.map((sender) => sender.track), [audio, video]);
});

test("a doctor placing the call attaches media just like a patient", () => {
  // The bug this guards against: tracks were only attached up front for
  // the patient, so a doctor's offer carried no audio or video at all.
  const pc = fakePeer();

  attachLocalMedia(pc, streamOf(track("audio"), track("video")), {
    receiveOnlyFallback: true,
  });

  assert.equal(pc.senders.length, 2);
});

test("does not attach the same track twice", () => {
  const pc = fakePeer();
  const stream = streamOf(track("audio"), track("video"));

  attachLocalMedia(pc, stream);
  attachLocalMedia(pc, stream);

  assert.equal(pc.senders.length, 2);
});

test("skips tracks that are no longer live", () => {
  const pc = fakePeer();

  const attached = attachLocalMedia(
    pc,
    streamOf(track("audio"), track("video", "ended")),
  );

  assert.deepEqual(attached, ["audio"]);
  assert.equal(pc.senders.length, 1);
});

test("without a camera the caller still negotiates receiving video", () => {
  const pc = fakePeer();

  attachLocalMedia(pc, streamOf(track("audio")), {
    receiveOnlyFallback: true,
  });

  assert.equal(pc.senders.length, 1);
  assert.deepEqual(
    pc.transceivers.filter((t) => t.init).map((t) => [
      t.receiver.track.kind,
      t.init.direction,
    ]),
    [["video", "recvonly"]],
  );
});

test("the answerer adds no receive-only sections of its own", () => {
  const pc = fakePeer();

  attachLocalMedia(pc, streamOf(track("audio")));

  assert.equal(pc.transceivers.filter((t) => t.init).length, 0);
});

test("does not duplicate a receive-only section on a repeat call", () => {
  const pc = fakePeer();
  const stream = streamOf(track("audio"));

  attachLocalMedia(pc, stream, { receiveOnlyFallback: true });
  attachLocalMedia(pc, stream, { receiveOnlyFallback: true });

  assert.equal(pc.transceivers.filter((t) => t.init).length, 1);
});

test("tolerates a missing stream", () => {
  const pc = fakePeer();

  assert.deepEqual(attachLocalMedia(pc, null), []);
  assert.deepEqual(
    attachLocalMedia(pc, undefined, { receiveOnlyFallback: true }),
    [],
  );
});

test("answers an offer when nothing is in flight", () => {
  assert.equal(
    planIncomingOffer({ signalingState: "stable", polite: false }),
    "answer",
  );
  assert.equal(
    planIncomingOffer({ signalingState: "stable", polite: true }),
    "answer",
  );
});

test("when both sides offer, the polite side steps back", () => {
  assert.equal(
    planIncomingOffer({ signalingState: "have-local-offer", polite: true }),
    "rollback",
  );
});

test("when both sides offer, the other side keeps its own offer", () => {
  assert.equal(
    planIncomingOffer({ signalingState: "have-local-offer", polite: false }),
    "ignore",
  );
});

test("ignores an offer in any other state", () => {
  for (const signalingState of ["have-remote-offer", "closed"]) {
    assert.equal(
      planIncomingOffer({ signalingState, polite: true }),
      "ignore",
    );
  }
});

test("requestUserMedia returns camera and microphone when both work", async () => {
  const stream = {};
  const calls = [];
  const mediaDevices = {
    getUserMedia: async (constraints) => {
      calls.push(constraints);
      return stream;
    },
  };

  const result = await requestUserMedia(mediaDevices, {
    video: { facingMode: "user" },
    audio: { echoCancellation: true },
  });

  assert.equal(result.stream, stream);
  assert.equal(result.videoError, null);
  assert.equal(calls.length, 1);
});

test("requestUserMedia falls back to the microphone when the camera is busy", async () => {
  const audioOnly = {};
  const busy = Object.assign(new Error("busy"), { name: "NotReadableError" });
  const calls = [];
  const mediaDevices = {
    getUserMedia: async (constraints) => {
      calls.push(constraints);
      if (constraints.video) throw busy;
      return audioOnly;
    },
  };

  const result = await requestUserMedia(mediaDevices, {
    video: true,
    audio: { echoCancellation: true },
  });

  assert.equal(result.stream, audioOnly);
  assert.equal(result.videoError, busy);
  assert.equal(calls.length, 2);
  assert.equal("video" in calls[1], false);
  assert.deepEqual(calls[1].audio, { echoCancellation: true });
});

test("requestUserMedia reports the microphone error when nothing works", async () => {
  const denied = Object.assign(new Error("no"), { name: "NotAllowedError" });
  const mediaDevices = {
    getUserMedia: async () => {
      throw denied;
    },
  };

  await assert.rejects(
    requestUserMedia(mediaDevices, { video: true, audio: true }),
    (error) => error === denied,
  );
});

test("requestUserMedia explains an insecure page", async () => {
  // navigator.mediaDevices is undefined on plain http:// pages that are
  // not localhost, which looks like a dead camera and microphone.
  await assert.rejects(
    requestUserMedia(undefined, { video: true, audio: true }),
    (error) => error.name === "InsecureContextError",
  );
});

test("media errors are explained in plain language", () => {
  assert.match(
    describeMediaError({ name: "InsecureContextError" }),
    /https:\/\/ or from localhost/,
  );
  assert.match(describeMediaError({ name: "NotAllowedError" }), /blocked/);
  assert.match(describeMediaError({ name: "NotFoundError" }), /No microphone/);
  assert.match(
    describeMediaError({ name: "NotReadableError" }),
    /another app or browser/,
  );
  assert.match(
    describeMediaError({ name: "Weird", message: "boom" }),
    /boom/,
  );
  assert.equal(describeMediaError(undefined), "Could not start the call.");
});

test("explains why the camera is unavailable", () => {
  assert.match(
    describeVideoUnavailable({ name: "NotReadableError" }),
    /another app, tab or browser/,
  );
  assert.match(
    describeVideoUnavailable({ name: "NotFoundError" }),
    /none was found/,
  );
  assert.match(
    describeVideoUnavailable({ name: "NotAllowedError" }),
    /access was blocked/,
  );
  assert.match(describeVideoUnavailable(undefined), /microphone only/);
});

function fakeSocket(readyState = 0) {
  const listeners = new Map();
  return {
    readyState,
    addEventListener(type, handler) {
      listeners.set(type, [...(listeners.get(type) ?? []), handler]);
    },
    removeEventListener(type, handler) {
      listeners.set(
        type,
        (listeners.get(type) ?? []).filter((item) => item !== handler),
      );
    },
    emit(type) {
      for (const handler of listeners.get(type) ?? []) handler({ type });
    },
    count(type) {
      return (listeners.get(type) ?? []).length;
    },
  };
}

test("waitForSocketOpen resolves when the socket opens", async () => {
  const socket = fakeSocket();
  const pending = waitForSocketOpen(socket);

  socket.emit("open");

  await pending;
  assert.equal(socket.count("open"), 0);
  assert.equal(socket.count("close"), 0);
  assert.equal(socket.count("error"), 0);
});

test("waitForSocketOpen resolves at once for an open socket", async () => {
  await waitForSocketOpen(fakeSocket(1));
});

test("waitForSocketOpen rejects when the server refuses the socket", async () => {
  const socket = fakeSocket();
  const pending = waitForSocketOpen(socket);

  socket.emit("close");

  await assert.rejects(pending, /refused/);
});

test("waitForSocketOpen rejects when the server cannot be reached", async () => {
  const socket = fakeSocket();
  const pending = waitForSocketOpen(socket);

  socket.emit("error");

  await assert.rejects(pending, /Could not reach/);
});

test("waitForSocketOpen gives up after the timeout", async () => {
  const socket = fakeSocket();

  await assert.rejects(
    waitForSocketOpen(socket, { timeoutMs: 10 }),
    /Timed out/,
  );
  assert.equal(socket.count("open"), 0);
});

test("ICE servers are STUN only until a TURN server is configured", () => {
  const servers = buildIceServers({});

  assert.equal(servers.length, 1);
  assert.ok(servers[0].urls.every((url) => url.startsWith("stun:")));
});

test("a configured TURN server is added with its credentials", () => {
  const servers = buildIceServers({
    VITE_TURN_URL: "turn:turn.example.com:3478, turns:turn.example.com:5349",
    VITE_TURN_USERNAME: "user",
    VITE_TURN_CREDENTIAL: "secret",
  });

  assert.equal(servers.length, 2);
  assert.deepEqual(servers[1].urls, [
    "turn:turn.example.com:3478",
    "turns:turn.example.com:5349",
  ]);
  assert.equal(servers[1].username, "user");
  assert.equal(servers[1].credential, "secret");
});

test("a blank TURN url is ignored", () => {
  assert.equal(buildIceServers({ VITE_TURN_URL: "   " }).length, 1);
});
