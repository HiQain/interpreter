import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createApiClient, ApiError } from "../src/api/client.js";

function fakeFetch(responses) {
  const calls = [];
  const queue = Array.isArray(responses) ? [...responses] : [responses];

  const fetcher = async (url, options) => {
    calls.push({ url, options });
    const next = queue.length > 1 ? queue.shift() : queue[0];
    return {
      ok: next.status >= 200 && next.status < 300,
      status: next.status,
      json: async () => next.body ?? {},
    };
  };

  fetcher.calls = calls;
  return fetcher;
}

test("signs in and returns the access token", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { access_token: "jwt-123", token_type: "bearer" },
  });
  const api = createApiClient({ baseUrl: "https://api.test", fetcher });

  const token = await api.login("doctor@example.com", "secret");

  assert.equal(token, "jwt-123");
  assert.equal(fetcher.calls[0].url, "https://api.test/login");
  // The login route expects a form body, not JSON.
  assert.ok(fetcher.calls[0].options.body instanceof URLSearchParams);
  assert.equal(
    fetcher.calls[0].options.body.get("username"),
    "doctor@example.com",
  );
});

test("a rejected sign in reports the reason, not a crash", async () => {
  const fetcher = fakeFetch({
    status: 401,
    body: { detail: "Invalid credentials" },
  });
  const api = createApiClient({ baseUrl: "https://api.test", fetcher });

  await assert.rejects(
    () => api.login("doctor@example.com", "wrong"),
    (error) => {
      assert.ok(error instanceof ApiError);
      assert.equal(error.status, 401);
      assert.equal(error.message, "Invalid credentials");
      return true;
    },
  );
});

test("creating an account posts JSON", async () => {
  const fetcher = fakeFetch({ status: 200, body: { message: "ok" } });
  const api = createApiClient({ baseUrl: "https://api.test", fetcher });

  await api.signup({
    email: "p@example.com",
    name: "Patient",
    password: "secret",
  });

  const call = fetcher.calls[0];
  assert.equal(call.url, "https://api.test/signup");
  assert.equal(
    call.options.headers["Content-Type"],
    "application/json",
  );
  assert.deepEqual(JSON.parse(call.options.body), {
    email: "p@example.com",
    name: "Patient",
    password: "secret",
  });
});

test("confirms an email verification token as JSON", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { message: "Email verified successfully" },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
  });

  await api.confirmEmail(
    "raw-token",
    "verified owner password",
  );

  const call = fetcher.calls[0];
  assert.equal(
    call.url,
    "https://api.test/email-verification/confirm",
  );
  assert.deepEqual(
    JSON.parse(call.options.body),
    {
      token: "raw-token",
      new_password: "verified owner password",
    },
  );
});

test("requests a neutral verification resend", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { message: "If the address can receive email" },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
  });

  await api.resendEmailVerification("patient@example.com");

  const call = fetcher.calls[0];
  assert.equal(
    call.url,
    "https://api.test/email-verification/resend",
  );
  assert.deepEqual(
    JSON.parse(call.options.body),
    { email: "patient@example.com" },
  );
});

test("authenticated calls carry the bearer token", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { email: "doctor@example.com", name: "Doctor" },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "jwt-123",
  });

  const me = await api.me();

  assert.equal(me.email, "doctor@example.com");
  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    "Bearer jwt-123",
  );
});

test("logout revokes with bearer then clears local token", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { message: "Logged out" },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "jwt-current",
  });

  const result = await api.logout();

  assert.deepEqual(result, { message: "Logged out" });
  assert.equal(fetcher.calls.length, 1);
  assert.equal(
    fetcher.calls[0].url,
    "https://api.test/logout",
  );
  assert.equal(
    fetcher.calls[0].options.method,
    "POST",
  );
  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    "Bearer jwt-current",
  );
  assert.equal(api.token, null);
});

test("failed logout still clears the browser credential", async () => {
  const api = createApiClient({
    baseUrl: "https://api.test",
    token: "jwt-current",
    fetcher: async () => {
      throw new TypeError("gateway offline");
    },
  });

  await assert.rejects(
    () => api.logout(),
    (error) => {
      assert.ok(error instanceof ApiError);
      assert.equal(error.status, 0);
      return true;
    },
  );

  assert.equal(api.token, null);
});

test("consultations come back as a list", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: {
      consultations: [
        {
          consultation_id: "c-1",
          role: "doctor",
          counterpart: "p@example.com",
        },
      ],
    },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "jwt-123",
  });

  const listed = await api.consultations();

  assert.equal(listed.length, 1);
  assert.equal(listed[0].consultation_id, "c-1");
});

test("an expired session is reported as unauthorised", async () => {
  const fetcher = fakeFetch({ status: 401, body: {} });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "stale",
  });

  await assert.rejects(
    () => api.consultations(),
    (error) => error.status === 401,
  );
});

test("a trailing slash on the base url does not double up", async () => {
  const fetcher = fakeFetch({ status: 200, body: {} });
  const api = createApiClient({
    baseUrl: "https://api.test/",
    fetcher,
    token: "t",
  });

  await api.me();

  assert.equal(fetcher.calls[0].url, "https://api.test/me");
});

test("a network failure surfaces as an ApiError", async () => {
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher: async () => {
      throw new TypeError("Failed to fetch");
    },
  });

  await assert.rejects(
    () => api.me(),
    (error) => {
      assert.ok(error instanceof ApiError);
      assert.equal(error.status, 0);
      return true;
    },
  );
});

test("the token can be replaced after signing in", async () => {
  const fetcher = fakeFetch({ status: 200, body: {} });
  const api = createApiClient({ baseUrl: "https://api.test", fetcher });

  api.setToken("fresh");
  await api.me();

  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    "Bearer fresh",
  );
});


test("requests a neutral password reset email", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { message: "If the address can receive email" },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
  });

  await api.requestPasswordReset("patient@example.com");

  const call = fetcher.calls[0];
  assert.equal(
    call.url,
    "https://api.test/password-reset/request",
  );
  assert.deepEqual(
    JSON.parse(call.options.body),
    { email: "patient@example.com" },
  );
});

test("confirms a password reset token as JSON", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { message: "Password reset successfully" },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
  });

  await api.confirmPasswordReset(
    "raw-reset-token",
    "replacement secure passphrase",
  );

  const call = fetcher.calls[0];
  assert.equal(
    call.url,
    "https://api.test/password-reset/confirm",
  );
  assert.deepEqual(
    JSON.parse(call.options.body),
    {
      token: "raw-reset-token",
      new_password: "replacement secure passphrase",
    },
  );
});

test("authenticated 401 clears token and notifies once", async () => {
  const fetcher = fakeFetch({
    status: 401,
    body: { detail: "Invalid token" },
  });
  let unauthorizedCalls = 0;

  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "stale-jwt",
    onUnauthorized: () => {
      unauthorizedCalls += 1;
    },
  });

  await assert.rejects(
    () => api.consultations(),
    (error) => {
      assert.ok(error instanceof ApiError);
      assert.equal(error.status, 401);
      return true;
    },
  );

  assert.equal(unauthorizedCalls, 1);
  assert.equal(api.token, null);
  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    "Bearer stale-jwt",
  );
});

test("public login 401 never triggers global sign-out", async () => {
  const fetcher = fakeFetch({
    status: 401,
    body: { detail: "Invalid credentials" },
  });
  let unauthorizedCalls = 0;

  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    onUnauthorized: () => {
      unauthorizedCalls += 1;
    },
  });

  await assert.rejects(
    () => api.login("doctor@example.com", "wrong"),
    (error) => error instanceof ApiError && error.status === 401,
  );

  assert.equal(unauthorizedCalls, 0);
  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    undefined,
  );
});

test("public routes never receive a stored bearer token", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: { message: "ok" },
  });

  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "existing-jwt",
  });

  await api.requestPasswordReset("patient@example.com");

  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    undefined,
  );
});

test("app wires authenticated 401 to complete session cleanup", () => {
  const appSource = readFileSync(
    new URL("../src/App.jsx", import.meta.url),
    "utf8",
  );

  assert.match(appSource, /onUnauthorized:\s*clearSession/);
  assert.match(appSource, /storeToken\(null\)/);
  assert.match(appSource, /setConsultation\(null\)/);
});

test("requests a bound one-time WebSocket ticket", async () => {
  const fetcher = fakeFetch({
    status: 200,
    body: {
      ticket: "one-time-ticket",
      expires_in_seconds: 30,
    },
  });
  const api = createApiClient({
    baseUrl: "https://api.test",
    fetcher,
    token: "jwt-current",
  });

  const ticket = await api.websocketTicket({
    purpose: "interpreter",
    consultationId: "consultation-1",
    role: "doctor",
    language: "en",
  });

  assert.equal(ticket, "one-time-ticket");
  assert.equal(
    fetcher.calls[0].url,
    "https://api.test/websocket-ticket",
  );
  assert.equal(fetcher.calls[0].options.method, "POST");
  assert.equal(
    fetcher.calls[0].options.headers.Authorization,
    "Bearer jwt-current",
  );
  assert.deepEqual(
    JSON.parse(fetcher.calls[0].options.body),
    {
      purpose: "interpreter",
      consultation_id: "consultation-1",
      role: "doctor",
      language: "en",
    },
  );
});

test("call sockets use tickets and never read a global JWT", () => {
  const callSource = readFileSync(
    new URL("../src/pages/CallWebRTC.jsx", import.meta.url),
    "utf8",
  );
  const appSource = readFileSync(
    new URL("../src/App.jsx", import.meta.url),
    "utf8",
  );

  assert.doesNotMatch(callSource, /__MEDUNO_JWT/);
  assert.doesNotMatch(appSource, /__MEDUNO_JWT/);
  assert.match(
    callSource,
    /purpose:\s*"signaling"/,
  );
  assert.match(
    callSource,
    /purpose:\s*"interpreter"/,
  );
  assert.match(appSource, /api=\{api\}/);
});
