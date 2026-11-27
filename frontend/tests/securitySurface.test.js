import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import path from "node:path";

const testDirectory = path.dirname(
  fileURLToPath(import.meta.url),
);
const frontendRoot = path.resolve(
  testDirectory,
  "..",
);
const callSource = readFileSync(
  path.join(
    frontendRoot,
    "src/pages/CallWebRTC.jsx",
  ),
  "utf8",
);

test(
  "call page uses only the explicit secure v2 interpreter",
  () => {
    assert.match(
      callSource,
      /VITE_INTERPRETER_V2_WS_URL/,
    );
    assert.match(
      callSource,
      /\/ws\/interpreter\/v2/,
    );
    assert.doesNotMatch(
      callSource,
      /VITE_RTLS_WS_BASE/,
    );
  },
);

test(
  "legacy frontend interpreter client stays removed",
  () => {
    assert.equal(
      existsSync(
        path.join(
          frontendRoot,
          "src/rtls/rtlsClient.js",
        ),
      ),
      false,
    );
  },
);
