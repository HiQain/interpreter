import test from "node:test";
import assert from "node:assert/strict";
import { buildInterpreterV2Url } from "../src/rtls/interpreterV2Url.js";

const options = {
  endpoint: "wss://meduno.example/ws/interpreter/v2",
  ticket: "test+ticket&value=1",
  consultationId: "consultation one",
  role: "patient",
  language: "ur",
};

test("builds the V2 URL with consultation identity and encoded one-time ticket", () => {
  const url = new URL(buildInterpreterV2Url(options));

  assert.equal(url.protocol, "wss:");
  assert.equal(url.host, "meduno.example");
  assert.equal(url.pathname, "/ws/interpreter/v2");
  assert.equal(url.searchParams.has("token"), false);
  assert.deepEqual(
    Object.fromEntries(url.searchParams),
    {
      ticket: options.ticket,
      consultation_id: options.consultationId,
      role: "patient",
      language: "ur",
    },
  );
});

test("supports the doctor connection on local WSL", () => {
  const url = new URL(buildInterpreterV2Url({
    ...options,
    endpoint: "ws://127.0.0.1:8000/ws/interpreter/v2",
    role: "doctor",
    language: "en",
  }));
  assert.equal(url.protocol, "ws:");
  assert.equal(url.searchParams.get("role"), "doctor");
  assert.equal(url.searchParams.get("language"), "en");
});

test("rejects missing identity fields and invalid roles", () => {
  for (const field of ["ticket", "consultationId", "role", "language"]) {
    for (const value of [undefined, null, "", "   "]) {
      assert.throws(
        () => buildInterpreterV2Url({ ...options, [field]: value }),
        { name: "TypeError" },
      );
    }
  }
  assert.throws(
    () => buildInterpreterV2Url({ ...options, role: "admin" }),
    { name: "TypeError" },
  );
});
