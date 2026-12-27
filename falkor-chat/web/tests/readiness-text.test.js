"use strict";
// Plain-assertion coverage for `readiness-text.js` (GAL-F0080, AC-4): what the readiness
// panel says. No framework, no DOM: run with
//   node web/tests/readiness-text.test.js

const assert = require("node:assert/strict");
const { readinessText } = require("../readiness-text.js");

let failures = 0;

function test(name, fn) {
  try {
    fn();
    console.log(`ok - ${name}`);
  } catch (err) {
    failures++;
    console.error(`FAIL - ${name}`);
    console.error(`       ${err.message}`);
  }
}

const TRIAGE = { key: "triage", version: "v1", optional: false,
  defPresent: true, snapshotPresent: true, inSync: true, problems: [] };
const EXAMPLE = { ...TRIAGE, key: "access-request", optional: true };
const NOT_LOADED = "Sample not loaded: access-request@v1 (optional). " +
  "To load it: ./scripts/load_sample_data.sh <workspace>";

test("without the example, only what is there is called in sync", () => {
  // `defPresent` stays true when another workspace loaded the sample.
  for (const defPresent of [true, false]) {
    const absent = { ...EXAMPLE, defPresent, snapshotPresent: false, inSync: false };
    assert.deepEqual(readinessText([TRIAGE, absent]), {
      problems: [],
      notes: ["Published, materialized, and in sync: triage@v1.", NOT_LOADED],
    });
  }
});

test("with the example loaded, both are named", () => {
  assert.deepEqual(readinessText([TRIAGE, EXAMPLE]), {
    problems: [],
    notes: ["Published, materialized, and in sync: triage@v1, access-request@v1."],
  });
});

test("a def with a problem is listed as one and never as in sync", () => {
  const missing = { ...TRIAGE, snapshotPresent: false, inSync: false, problems: ["p1", "p2"] };
  const absent = { ...EXAMPLE, snapshotPresent: false, inSync: false };
  assert.deepEqual(readinessText([missing, absent]), {
    problems: ["p1", "p2"], notes: [NOT_LOADED],
  });
});

test("an in-sync def with a problem (two START edges) is not called in sync", () => {
  assert.deepEqual(readinessText([{ ...TRIAGE, problems: ["two starts"] }]),
    { problems: ["two starts"], notes: [] });
});

test("no defs at all", () => {
  assert.deepEqual(readinessText(undefined), { problems: [], notes: [] });
});

if (failures) {
  console.error(`\n${failures} failure(s)`);
  process.exit(1);
}
console.log("\nall passed");
