import test from "node:test";
import assert from "node:assert/strict";
import { createCallSession } from "../src/rtls/callSession.js";

function build({ participantId = "doctor@example.com" } = {}) {
  const sent = [];
  const states = [];
  const session = createCallSession({
    participantId,
    send: (message) => sent.push(message),
    onStateChange: (state) => states.push(state),
  });
  return { session, sent, states };
}

test("starts idle", () => {
  const { session } = build();
  assert.equal(session.state, "idle");
});

test("calling the other participant rings them", () => {
  const { session, sent } = build();

  session.invite();

  assert.equal(session.state, "dialing");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].type, "call.invite");
  assert.equal(sent[0].from, "doctor@example.com");
});

test("an incoming invite rings here", () => {
  const { session, sent } = build({ participantId: "patient@example.com" });

  session.handle({ type: "call.invite", from: "doctor@example.com" });

  assert.equal(session.state, "ringing");
  assert.equal(session.peerId, "doctor@example.com");
  // Ringing is not an answer, so nothing is sent yet.
  assert.equal(sent.length, 0);
});

test("answering connects the call", () => {
  const { session, sent } = build({ participantId: "patient@example.com" });

  session.handle({ type: "call.invite", from: "doctor@example.com" });
  session.accept();

  assert.equal(session.state, "connected");
  assert.equal(sent.at(-1).type, "call.accept");
});

test("declining returns to idle and tells the caller", () => {
  const { session, sent } = build({ participantId: "patient@example.com" });

  session.handle({ type: "call.invite", from: "doctor@example.com" });
  session.decline();

  assert.equal(session.state, "idle");
  assert.equal(sent.at(-1).type, "call.decline");
});

test("the caller connects when the invite is answered", () => {
  const { session } = build();

  session.invite();
  session.handle({ type: "call.accept", from: "patient@example.com" });

  assert.equal(session.state, "connected");
});

test("the caller is told when the invite is declined", () => {
  const { session } = build();

  session.invite();
  session.handle({ type: "call.decline", from: "patient@example.com" });

  assert.equal(session.state, "idle");
  assert.equal(session.lastReason, "declined");
});

test("hanging up ends the call for both sides", () => {
  const { session, sent } = build();

  session.invite();
  session.handle({ type: "call.accept", from: "patient@example.com" });
  session.hangup();

  assert.equal(session.state, "idle");
  assert.equal(sent.at(-1).type, "call.hangup");
});

test("a remote hang up ends the call here", () => {
  const { session } = build();

  session.invite();
  session.handle({ type: "call.accept", from: "patient@example.com" });
  session.handle({ type: "call.hangup", from: "patient@example.com" });

  assert.equal(session.state, "idle");
  assert.equal(session.lastReason, "ended by the other participant");
});

test("both calling at once connects instead of deadlocking", () => {
  // Each side pressed call before the other's invite arrived. Neither
  // is ringing, so waiting for an answer would hang both.
  const { session, sent } = build();

  session.invite();
  session.handle({ type: "call.invite", from: "patient@example.com" });

  assert.equal(session.state, "connected");
  assert.equal(sent.at(-1).type, "call.accept");
});

test("cancelling a dial stops the ringing at the other end", () => {
  const { session, sent } = build();

  session.invite();
  session.hangup();

  assert.equal(session.state, "idle");
  assert.equal(sent.at(-1).type, "call.hangup");
});

test("answering when nothing is ringing does nothing", () => {
  const { session, sent } = build();

  session.accept();

  assert.equal(session.state, "idle");
  assert.equal(sent.length, 0);
});

test("an invite while already connected is not disruptive", () => {
  const { session } = build();

  session.invite();
  session.handle({ type: "call.accept", from: "patient@example.com" });
  session.handle({ type: "call.invite", from: "patient@example.com" });

  assert.equal(session.state, "connected");
});

test("unrelated signaling messages are ignored", () => {
  const { session } = build();

  session.handle({ type: "offer", sdp: "..." });
  session.handle({ type: "ice" });
  session.handle(null);

  assert.equal(session.state, "idle");
});

test("every change is reported once", () => {
  const { session, states } = build();

  session.invite();
  session.handle({ type: "call.accept", from: "patient@example.com" });
  session.hangup();

  assert.deepEqual(states, ["dialing", "connected", "idle"]);
});

test("requires a participant and a channel", () => {
  assert.throws(() => createCallSession({}), TypeError);
  assert.throws(
    () => createCallSession({ participantId: "a@b.c" }),
    TypeError,
  );
});
