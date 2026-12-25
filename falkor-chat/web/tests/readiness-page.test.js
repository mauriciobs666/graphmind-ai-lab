"use strict";
// What the page itself shows for each case of `GET /workspaces/{ws}/readiness` (GAL-F0080):
// the shipped helper and `app.js` run against a stand-in `document` and `fetch`, with the
// script tags and colours of the shipped `index.html`. No framework: run with
//   node web/tests/readiness-page.test.js

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..");
const read = (name) => fs.readFileSync(path.join(WEB, name), "utf8");
const HTML = read("index.html");
const SCRIPTS = [...HTML.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1]);

// One stand-in element per id, whatever the page asks of it.
function element() {
  return { className: "", textContent: "", innerHTML: "", style: {},
    addEventListener() {}, appendChild() {}, setAttribute() {}, classList: { toggle() {} } };
}

async function show(report) {
  const elements = {};
  const context = vm.createContext({
    console, setTimeout, clearTimeout, setInterval: () => 0, clearInterval() {},
    document: {
      getElementById: (id) => (elements[id] ||= element()),
      createElement: element, addEventListener() {},
    },
    fetch: async (url) => ({ ok: true, status: 200,
      json: async () => (url.endsWith("/readiness") ? structuredClone(report) : []) }),
  });
  context.window = context;
  for (const name of SCRIPTS) vm.runInContext(read(name), context, { filename: name });
  await new Promise((done) => setTimeout(done, 20));  // the two loads at page start
  const badge = elements["readiness-badge"];
  return { badge: badge.textContent, classes: badge.className.split(" "),
    panel: elements["readiness-content"].innerHTML };
}

// The background and text colour the page's own stylesheet gives a class.
function colours(cls) {
  const rule = HTML.match(new RegExp(`\\.${cls}\\b[^{}]*\\{([^}]*)\\}`));
  assert.ok(rule, `index.html has no style for .${cls}`);
  return [/background:\s*([^;]+)/, /(?:^|[;\s])color:\s*([^;]+)/].map((re) => rule[1].match(re)?.[1]);
}

let failures = 0;
async function test(name, fn) {
  try {
    await fn();
    console.log(`ok - ${name}`);
  } catch (err) {
    failures++;
    console.error(`FAIL - ${name}`);
    console.error(`       ${err.message}`);
  }
}

const TRIAGE_OK = { key: "triage", version: "v1", optional: false,
  defPresent: true, snapshotPresent: true, inSync: true, problems: [] };
const TRIAGE_MISSING = { ...TRIAGE_OK, defPresent: false, snapshotPresent: false, inSync: false,
  problems: ["triage@v1: not published here"] };
const RUNS = { sampleSize: 7, postedCount: 3, rate: 3 / 7, status: "degraded" };
const REPLY = {
  off: { state: "workflow-engine-off", ready: false, defs: [TRIAGE_MISSING], postSuccess: RUNS },
  notReady: { state: "not-ready", ready: false, defs: [TRIAGE_MISSING], postSuccess: RUNS },
  ready: { state: "ready", ready: true, defs: [TRIAGE_OK], postSuccess: RUNS },
};

(async () => {
  await test("engine off: a grey badge that says so, not a fault", async () => {
    const page = await show(REPLY.off);
    assert.equal(page.badge, "Workflow engine off");
    assert.deepEqual(page.classes, ["readiness", "readiness--off"]);
    // the grey of the page's "Checking…", neither the red nor the green
    assert.deepEqual(colours("readiness--off"), ["#1d2430", "var(--muted)"]);
  });

  await test("engine off: the panel explains it in one or two sentences, and only that", async () => {
    for (const defs of [[TRIAGE_MISSING], [TRIAGE_OK], []]) {
      const { panel } = await show({ ...REPLY.off, defs });
      const text = panel.replace(/<[^>]+>/g, " ").trim();
      assert.match(text, /mentions are not answered/i);
      assert.match(text, /on this server/i);
      assert.match(text, /configuration/i);
      assert.match(text, /this is a setting, not a fault/i);
      // more than the server knows: a model that is down also leaves a mention unanswered
      assert.doesNotMatch(text, /broken/i);
      assert.ok(text.split(/[.!?](?:\s+|$)/).filter(Boolean).length <= 2, text);
      // no fault, no repair hint, no run statistics
      assert.doesNotMatch(text, /triage|sample|load|3\/7/i);
    }
  });

  await test("engine on, something missing: still Not ready, with the reason", async () => {
    const page = await show(REPLY.notReady);
    assert.equal(page.badge, "Not ready");
    assert.deepEqual(page.classes, ["readiness", "readiness--not-ready"]);
    assert.match(page.panel, /<li>triage@v1: not published here<\/li>/);
    assert.match(page.panel, /3\/7 replied/);
    assert.doesNotMatch(page.panel, /engine/i);
  });

  await test("engine on, all there: as before", async () => {
    const page = await show(REPLY.ready);
    assert.equal(page.badge, "Ready to demo");
    assert.deepEqual(page.classes, ["readiness", "readiness--ready"]);
    assert.match(page.panel, /in sync: triage@v1\./);
    assert.match(page.panel, /3\/7 replied/);
    assert.doesNotMatch(page.panel, /engine/i);
  });

  await test("a server started before `state` existed is shown by `ready`", async () => {
    // The page is served from disk: it changes under a server that is still running.
    for (const [reply, text] of [[REPLY.ready, "Ready to demo"], [REPLY.notReady, "Not ready"]]) {
      const { state, ...older } = reply;
      assert.equal((await show(older)).badge, text);
    }
  });

  if (failures) {
    console.error(`\n${failures} failure(s)`);
    process.exit(1);
  }
  console.log("\nall passed");
})();
