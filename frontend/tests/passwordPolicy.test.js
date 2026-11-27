import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(
  new URL("../src/pages/SignIn.jsx", import.meta.url),
  "utf8",
);

test("new passwords require at least 15 characters", () => {
  assert.match(
    source,
    /minLength=\{creating \? 15 : undefined\}/,
  );
  assert.match(source, /Use at least 15 characters/);
});

test("new passwords have a bounded maximum", () => {
  assert.match(
    source,
    /maxLength=\{creating \? 128 : undefined\}/,
  );
});

test("existing account login is not restricted", () => {
  assert.doesNotMatch(source, /minLength=\{15\}/);
  assert.doesNotMatch(source, /maxLength=\{128\}/);
});
