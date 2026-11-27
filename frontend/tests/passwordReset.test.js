import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  clearPasswordResetUrl,
  readPasswordResetToken,
} from "../src/rtls/passwordReset.js";

test("reads a token only from the reset route", () => {
  assert.equal(
    readPasswordResetToken({
      pathname: "/reset-password",
      search: "",
      hash: "#token=secret%2Fvalue",
    }),
    "secret/value",
  );
  assert.equal(
    readPasswordResetToken({
      pathname: "/verify-email",
      search: "",
      hash: "#token=must-not-be-read",
    }),
    null,
  );
});

test("missing reset token stays explicit", () => {
  assert.equal(
    readPasswordResetToken({
      pathname: "/reset-password",
      search: "",
      hash: "",
    }),
    "",
  );

  assert.equal(
    readPasswordResetToken({
      pathname: "/reset-password",
      search: "?token=query-secret-must-be-ignored",
      hash: "",
    }),
    "",
  );
});

test("clears the raw reset token from browser history", () => {
  const calls = [];
  clearPasswordResetUrl({
    historyLike: {
      replaceState(...arguments_) {
        calls.push(arguments_);
      },
    },
  });

  assert.deepEqual(calls, [[{}, "", "/"]]);
});

const appSource = readFileSync(
  new URL("../src/App.jsx", import.meta.url),
  "utf8",
);
const resetSource = readFileSync(
  new URL("../src/pages/ResetPassword.jsx", import.meta.url),
  "utf8",
);

test("app routes reset links to a dedicated screen", () => {
  assert.match(appSource, /readPasswordResetToken/);
  assert.match(appSource, /<ResetPassword/);
  assert.match(resetSource, /clearPasswordResetUrl/);
  assert.doesNotMatch(
    resetSource,
    /console\.(log|error).*token/,
  );
});

test("reset requires a matching bounded passphrase", () => {
  assert.match(
    resetSource,
    /password !== confirmation/,
  );
  assert.match(resetSource, /minLength=\{15\}/);
  assert.match(resetSource, /maxLength=\{128\}/);
  assert.match(
    resetSource,
    /api\.confirmPasswordReset\(token, password\)/,
  );
});

test("reset does not submit automatically on page load", () => {
  const effectStart = resetSource.indexOf("useEffect");
  const submitStart = resetSource.indexOf(
    "async function submit",
  );
  const confirmStart = resetSource.indexOf(
    "api.confirmPasswordReset",
  );

  assert.ok(effectStart >= 0);
  assert.ok(submitStart > effectStart);
  assert.ok(confirmStart > submitStart);
  assert.doesNotMatch(
    resetSource.slice(effectStart, submitStart),
    /confirmPasswordReset/,
  );
});


const signInSource = readFileSync(
  new URL("../src/pages/SignIn.jsx", import.meta.url),
  "utf8",
);

test("sign in exposes a neutral password reset request", () => {
  assert.match(signInSource, /Forgot password\?/);
  assert.match(
    signInSource,
    /setMode\("password-reset-request"\)/,
  );
  assert.match(
    signInSource,
    /api\.requestPasswordReset\(email\)/,
  );
  assert.match(
    signInSource,
    /If the address can receive email/,
  );
});

test("password reset request is email-only", () => {
  assert.match(
    signInSource,
    /!resetRequesting && \(/,
  );
  assert.match(
    signInSource,
    /Send password reset link/,
  );
  assert.match(
    signInSource,
    /Back to sign in/,
  );
});
