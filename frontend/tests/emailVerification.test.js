import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  clearEmailVerificationUrl,
  isEmailVerificationRequired,
  readEmailVerificationToken,
} from "../src/rtls/emailVerification.js";

test("reads a token only from the verification route", () => {
  assert.equal(
    readEmailVerificationToken({
      pathname: "/verify-email",
      search: "?token=secret%2Fvalue",
    }),
    "secret/value",
  );
  assert.equal(
    readEmailVerificationToken({
      pathname: "/",
      search: "?token=must-not-be-read",
    }),
    null,
  );
});

test("missing verification token stays explicit", () => {
  assert.equal(
    readEmailVerificationToken({
      pathname: "/verify-email",
      search: "",
    }),
    "",
  );
});

test("clears the raw token from browser history", () => {
  const calls = [];
  clearEmailVerificationUrl({
    historyLike: {
      replaceState(...argumentsList) {
        calls.push(argumentsList);
      },
    },
  });

  assert.deepEqual(calls, [[{}, "", "/"]]);
});

const signInSource = readFileSync(
  new URL("../src/pages/SignIn.jsx", import.meta.url),
  "utf8",
);
const appSource = readFileSync(
  new URL("../src/App.jsx", import.meta.url),
  "utf8",
);
const verifySource = readFileSync(
  new URL("../src/pages/VerifyEmail.jsx", import.meta.url),
  "utf8",
);

test("signup waits for verification instead of auto-login", () => {
  const signupPosition = signInSource.indexOf(
    "await api.signup",
  );
  const pendingPosition = signInSource.indexOf(
    'setMode("verification-pending")',
  );
  const loginPosition = signInSource.indexOf(
    "await api.login",
  );

  assert.ok(signupPosition >= 0);
  assert.ok(pendingPosition > signupPosition);
  assert.ok(loginPosition > pendingPosition);
  assert.match(
    signInSource,
    /Resend verification email/,
  );
});

test("app routes verification links to a dedicated screen", () => {
  assert.match(
    appSource,
    /readEmailVerificationToken/,
  );
  assert.match(appSource, /<VerifyEmail/);
  assert.match(
    verifySource,
    /clearEmailVerificationUrl/,
  );
  assert.doesNotMatch(
    verifySource,
    /console\.(log|error).*token/,
  );
});


test("verification owner must set a replacement password", () => {
  assert.match(
    verifySource,
    /Set password and verify email/,
  );
  assert.match(
    verifySource,
    /minLength=\{15\}/,
  );
  assert.match(
    verifySource,
    /maxLength=\{128\}/,
  );
  assert.match(
    verifySource,
    /api\.confirmEmail\(\s*token,\s*password/s,
  );
  assert.match(
    verifySource,
    /password !== confirmation/,
  );
});

test("verification no longer confirms automatically on page load", () => {
  const effectStart = verifySource.indexOf("useEffect");
  const submitStart = verifySource.indexOf(
    "async function submit",
  );
  const confirmStart = verifySource.indexOf(
    "api.confirmEmail",
  );

  assert.ok(effectStart >= 0);
  assert.ok(submitStart > effectStart);
  assert.ok(confirmStart > submitStart);
  assert.doesNotMatch(
    verifySource.slice(effectStart, submitStart),
    /confirmEmail/,
  );
});


test("only the verified-credential response enters recovery", () => {
  assert.equal(
    isEmailVerificationRequired({
      status: 403,
      message: "Email verification required",
    }),
    true,
  );
  assert.equal(
    isEmailVerificationRequired({
      status: 401,
      message: "Incorrect email or password",
    }),
    false,
  );
  assert.equal(
    isEmailVerificationRequired({
      status: 403,
      message: "Access denied",
    }),
    false,
  );
});

test("unverified login preserves email and opens resend recovery", () => {
  assert.match(
    signInSource,
    /isEmailVerificationRequired\(failure\)/,
  );
  assert.match(
    signInSource,
    /setPendingEmail\(email\.trim\(\)\)/,
  );
  assert.match(
    signInSource,
    /setPassword\(""\)/,
  );
  assert.match(
    signInSource,
    /setMode\("verification-pending"\)/,
  );
  assert.match(
    signInSource,
    /Resend verification email/,
  );
});
