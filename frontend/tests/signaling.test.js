import test from "node:test";
import assert from "node:assert/strict";
import { makeSignalWS } from "../src/api/signaling.js";

test("signaling sends a one-time ticket without exposing the JWT", (t) => {
  const previousWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const previousSocket = Object.getOwnPropertyDescriptor(globalThis, "WebSocket");
  const opened = [];
  const logs = [];
  t.mock.method(console, "log", (...args) => logs.push(args));

  class FakeWebSocket {
    constructor(url) {
      this.url = url;
      opened.push(this);
    }
  }

  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: { location: { hostname: "localhost", protocol: "http:" } },
  });
  Object.defineProperty(globalThis, "WebSocket", {
    configurable: true,
    value: FakeWebSocket,
  });

  try {
    const ticket = "private+ticket&value=1";
    const socket = makeSignalWS("consultation /1", {
      ticket,
      baseUrl: "wss://meduno.example/ws/signal",
    });

    assert.equal(opened.length, 1);
    assert.equal(socket, opened[0]);
    const url = new URL(socket.url);
    assert.equal(url.origin, "wss://meduno.example");
    assert.equal(url.pathname, "/ws/signal/consultation%20%2F1");
    assert.equal(url.searchParams.get("ticket"), ticket);

    socket.onopen?.();
    const logged = JSON.stringify(logs);
    assert.ok(!logged.includes(ticket));
    assert.ok(!logged.includes(encodeURIComponent(ticket)));
    assert.equal(url.searchParams.has("token"), false);

    for (const missing of [undefined, "", "   "]) {
      assert.throws(
        () => makeSignalWS("consultation-1", {
          ticket: missing,
          baseUrl: "wss://meduno.example/ws/signal",
        }),
        { name: "TypeError" },
      );
    }
    assert.equal(opened.length, 1, "Missing ticket must not open a socket");
  } finally {
    if (previousWindow) {
      Object.defineProperty(globalThis, "window", previousWindow);
    } else {
      delete globalThis.window;
    }
    if (previousSocket) {
      Object.defineProperty(globalThis, "WebSocket", previousSocket);
    } else {
      delete globalThis.WebSocket;
    }
  }
});
