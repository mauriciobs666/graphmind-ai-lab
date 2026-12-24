"use strict";
// What the readiness panel says about the workflow defs of `GET /workspaces/{ws}/readiness`
// (GAL-F0080): the problems, then notes. An optional def with no copy in this workspace is
// sample data that was not loaded, never a problem.
//
// Dependency-free, like run-select.js: a plain <script> tag in the browser, `require()` in
// the bare-`node` test.

function readinessText(defs) {
  const problems = [], inSync = [], notLoaded = [];
  for (const def of defs || []) {
    const label = `${def.key}@${def.version}`;
    if (def.optional && !def.snapshotPresent) notLoaded.push(label);
    else if (def.problems.length) problems.push(...def.problems);
    else inSync.push(label);
  }
  const notes = [];
  if (inSync.length) notes.push(`Published, materialized, and in sync: ${inSync.join(", ")}.`);
  for (const label of notLoaded) {
    notes.push(`Sample not loaded: ${label} (optional). ` +
      "To load it: ./scripts/load_sample_data.sh <workspace>");
  }
  return { problems, notes };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { readinessText };
}
if (typeof window !== "undefined") {
  window.readinessText = readinessText;
}
