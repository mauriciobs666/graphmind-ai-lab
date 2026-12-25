"use strict";
// What the readiness badge and its panel say about `GET /workspaces/{ws}/readiness`
// (GAL-F0080).
//
// Dependency-free, like run-select.js: a plain <script> tag in the browser, `require()` in
// the bare-`node` test.

const ENGINE_OFF_NOTE = "Mentions are not answered by a workflow on this server: its " +
  "configuration leaves the workflow engine off. This is a setting, not a fault.";

// The badge, and what the panel lists. With the engine off the panel says only that: the
// workflows it would report on, or offer to load, never run on this server. Without `state`
// (a server started before it existed) `ready` decides.
function readinessView(report) {
  if (report.state === "workflow-engine-off") {
    return { label: "Workflow engine off", tone: "off",
      problems: [], notes: [ENGINE_OFF_NOTE], postSuccess: null };
  }
  return { label: report.ready ? "Ready to demo" : "Not ready",
    tone: report.ready ? "ready" : "not-ready",
    ...readinessText(report.defs), postSuccess: report.postSuccess };
}

// The defs: the problems, then notes. An optional def with no copy in this workspace is
// sample data that was not loaded, never a problem.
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
  module.exports = { readinessText, readinessView };
}
if (typeof window !== "undefined") {
  window.readinessView = readinessView;
}
