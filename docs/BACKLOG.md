# Backlog — CPG code-graph component

> **Forward-looking only.** Open work for the repo-root **CPG / code-graph** component
> (Joern → FalkorDB). Requirements in
> [`requirements/joern-cpg-pipeline.md`](./requirements/joern-cpg-pipeline.md) and, for the read
> path, [`requirements/cpg-query-access.md`](./requirements/cpg-query-access.md).
> **Delivered work is not kept here.** A closed item's record is [`HISTORY.md`](./HISTORY.md) —
> which indexes every `C-` item by milestone — or, when it is a live constraint on the system
> rather than a record of work, the design surface that owns it (`cypher-mcp/README.md` for the
> MCP server, the requirements docs for scope decisions).
> Item IDs use the `C-` prefix (distinct from falkor-chat's `K-`); the hundreds digit tracks the
> milestone the item was opened under (C-2xx = M2, C-3xx = M3).
> Status: 🔵 proposed · 🟡 in-progress · ⚪ deferred
> Last reviewed: 2026-12-20.

**Where the component is:** what is delivered is the entries of [`HISTORY.md`](./HISTORY.md); what is open is below.

## Open

### In progress 🟡

### C-1001 — Connected code graph: code maps linked across languages, components and repositories, serving five use cases

- **Status:** 🟡 in-progress

The use cases are impact mapping, root-cause analysis,
code review, test coverage map and security. Requirements: `docs/requirements/connected-code-graph.md`;
architecture proposal: `docs/plans/connected-code-graph.md`. **Phases P0 and P1, and the P1 close-out unit, are delivered**
(record: `HISTORY.md`, the 2026-12-16 close-out entry and the 2026-11-24 P1 close entry; per-AC status: the 16-row table in
`docs/test-reports/connected-code-graph-p1-closure-report.md` section 8.1: 5 closed, 8 closed for a stated sub-scope, 3 not
closed). **P3 increment A (code to data) is delivered, its AC-5 data gate recorded NO-GO** (record: `HISTORY.md`, the 2026-12-18 entry; units and gates: `docs/plans/connected-code-graph-p3-coordination.md`). **P3 increments B (change preview), C (test map) and D (change review) are delivered and gated** (record: `HISTORY.md`, the 2026-12-18 and the two 2026-12-19 entries); increment C closed with AC-14 met in part and then, after the recall unit D-9, **met on the registered gates, with stated limits** (record: `HISTORY.md`, the 2026-12-20 entry), increment D with AC-13 met in part, AC-10 met on the fixture only, AC-11 met in part and AC-8 delivered through the witnessed preview (decision log 2026-12-19 and 2026-12-20; the three AC-13 narrowings are accepted). **P3 is closed (its documents are archived, 2026-12-20). What remains: the carried items below, which go to P5 and P2, then P4 onward** in the stakeholder's order P0 → P1 → P3 → P4 → P5 → P2 (P2, generality, is scheduled
last, not descoped), then the Arduino `.ino` slot, which needs P2's C/C++ extractor and gates no phase. The feature stays open
until P2 is built, and AC-8 closes at P2 exit. The whole-component `cpg/` live spec is owed at the feature close after P2
(`analyst` checks it), which is also where the `REVIEW.md` additions the close-out reviews proposed are applied. Owner:
`teco`.

- **A complete graph rebuild on CPython 3.12 is owed** (`devops`; the stakeholder chooses the time): the first one there (2026-12-27, 3 h 22 min) ran to its end and left 4 of 1592 units unbuilt (python `falkor-chat/server`, `llm-gateway`, `model-bench`; javascript `salesperson`). Their causes are fixed (`HISTORY.md`, 2026-12-27) and all four pass normalization and bundle validation on copies of their Joern output; linking and loading them is untested until the rebuild.
- **Strings and names that still fail a unit or lose a value** (`tdd-engineer`; low; Touches: `cpg/extractors/joern/normalize/`; `docs/reviews/ccg-rebuild-unit-failures.md`): a decomposed (not NFC) character in the text of a Python f-string, or in a template literal without substitutions, fails the whole unit; so would a JS function name with a line break and, by reading only, an `import("\ud83d")` specifier (neither seen in real code). A JS emoji written as an escaped pair (`"\ud83d\ude00"`) becomes `unknown`; the pair should be joined first. `failed_record_type` (`cpg/ccg/bundle.py`) would name the previous record for an unparsable line of `loads`, which no build calls.
- **Tests in `cpg/` that fail on this machine or tree for older reasons** (`tdd-engineer`; 28 in the offline suite on CPython 3.12.16, 2026-12-26; none comes from the change of Python: the same tests failed on 3.14, the absent file apart): `test_atrest.py` 2 (a docstring that names the work folder), `test_ac14_recall_v3_data.py` 1 (its `sample.log` is ignored by git and absent), `test_refresh_after_rename.py` 15 (the test's own wrapper passes `manifest` twice to `ccg.refresh.refresh`), `test_fixtures.py` 1 (Git 2.53 writes a UTC date as `Z`, the test wants `+00:00`), `test_units.py` 1 (the golden unit list lacks newer components such as `dashboard`; regenerate it), `test_bindparts.py` 1 and `test_manifest.py` 1 (Python now writes `::ffff:7f00:1` as `::ffff:127.0.0.1`), `test_shell_extractor.py` 1 (51 literals, 50 expected), `test_statecoupled.py` 2 (the list lacks newer tests), `test_gateway_suite_fr8.py` 1 (its key scan finds the made-up key in a recorded test name), `test_gitsafe.py` 1 and `test_patch_recipe.py` 1 (cause not looked into).
- **Free-prose ccg needs the gateway, and its hosted path is unproven** (`teco`): the interpreter calls through `llm-gateway/` (`cpg/ccg/front/interpret.py`), so the AC-24 live rig and the CLI/MCP free-prose route need `llmgateway` in `cpg/.venv`, the owner's `simple-key setup` and the running broker (simple key mode, `GAL-F0079`, `cpg/README.md`); the root-owned D14 install (`/etc/llmgateway/gateway.toml`) is parked; structured and parser questions are unaffected. `run --real` records its free-prose steps (`cli-ask-prose`, `cli-ask-prose-test-map`, `mcp-session`) as blocked and ends `incomplete` (exit 3), never `pass`: the offline component image has no `llmgateway` and cannot reach a root-owned owner config. Putting the gateway and a config into that image is a later unit (stakeholder decision 2026-12-20, option B now, A later). `mcp-session` is blocked whole although only its prose `ask` needs the gateway: splitting `drive_mcp.py` so `list_tools`, `resolve`, the structured `ask` and `raw_query` still run is open. `test_ac8_real` and `test_ac8_preview_entry` pin the blocked form and flip back when the image carries the gateway. The hosted path (D12) is wired and the tracked manifest marks its only repository `egress: hosted`; a system with a repository marked local-only is still refused a hosted chain. It is unproven live: a hosted step sends a keyword-stripped copy of the grammar and `max_tokens` (with the key holder also `temperature`) and refuses a question over 1,000 characters (`docs/plans/llm-gateway-hosted-ccg.md` §3A; the local validator keeps the full grammar), `eval/tools/ac24_smoke.py` refuses a hosted model, and `$schema`/`title` acceptance and real token cost wait for the human's Anthropic smoke. A hosted reply the local validator refuses reads as "no reading", the same as a question naming nothing (no marker yet); a lone-surrogate question still crashes a local step in the cache key (`ids.tuple_id`). Open on the hosted path: the summary call carries no hosted/local marker and is not fingerprinted; with the key holder, a local-first chain with a hosted fallback would send the prompt before the fallback is refused (the sample has none), and `ac24_smoke.py` looks only at the first step; the `self._config(wiring)` call in `_the_gateway` is redundant today and its test survives its removal.

**Carried to P2 (stakeholder decisions 2026-12-15/16; one pointer each in the closure report section 8.3).**

- **Start of P2** (`qa-engineer`): re-run the P1-42 live driver and P1T-19 on the final engine; the rows marked "vintage"
  rest on pre-1.3 live evidence. Set the AC-24 a-priori minimum.
- **AC-5 re-gate on a new blind list** (`teco`; AC-5 is "not met at P1"): the fresh supply is short (23 scorable items
  against the floor 35, `docs/test-reports/connected-code-graph-p1-regate-feasibility-report.md`). The wiring and flow strata
  (99 held-out flow items; `python.flowAvailable` false) stay withheld until built; the noise clause and the
  95%-confirmed clause are unmeasured on held-out.
- **Scripts engine-change candidates** (`architect`, `tdd-engineer`; trigger: before P2 spends a held-out list), tested
  nowhere: **C1** (an interpreter word takes the next argument; python modules become call targets; covers up to 4 of the 9
  held-out misses) and **C2** (helper-argument reading plus a unique-basename tier; covers 2 to 3; fitting risk high)
  (`docs/plans/connected-code-graph-coordination.md`, ledger 2026-12-15). The miss-triage document
  `docs/reviews/connected-code-graph-p1-gate-r4-miss-triage.md` is held uncommitted until P2 and is not for builders. The
  CO-2 ancestor-directory tier (6 true edges lost) is revisited only if a built-family miss comes from it.
- **Wiring halves of AC-2 and AC-4** (`architect`): a `config` item exists only as the target of a `Link`, so it needs an
  answer-spec change (`docs/plans/connected-code-graph-p1-closeout.md`).
- **AC-24 retry, CO-11** (`data-scientist`, `qa-engineer`; deferred past P3, user 2026-12-15): not met at P1 for the local
  model; a candidate model on a new dev set, then the entry check, without spending the held-out set; the AC-24 held-out item
  that the freeze-checks contacted is replaced by a fresh draw.
- **AC-8** (`devops`; Q-E to the stakeholder with it): the fetch, download and hosted-override clauses, the vacuous rows and
  a full refresh; the real-component run passes (`docs/test-reports/connected-code-graph-p1-ac8-real-report.md`).
- **CO-10 carries** (`security-expert`, `graph-dba`): M1 (per-role credential files), M2 (production-store hardening), why
  `LOAD CSV file://` is refused and whether the four-command rename list is the intended boundary, the `model-unavailable`
  wording, the P-h check not judging tmpfs options (`docs/reviews/connected-code-graph-p1-closeout-co10-security.md`,
  `docs/reviews/connected-code-graph-p1-closeout-co10.md`).
- **CO-12 seam findings** (`docs/reviews/connected-code-graph-p1-closeout-co12.md`): wording findings F1, F2, F4, F9 to
  `cobb` (`claude/teco/teco.md`); plan wording F8 and the AC-10 "reviews" scope gap (F-3) to `tico`; the 54-versus-55
  broker-decision discrepancy. AC-10's six unobserved behaviours stay flagged.
- **`raw_query` is unbounded** (`devops`): `QUERY_MEM_CAPACITY` is set (CO-8) but is not a hard limit; a Cartesian-product
  aggregate still exhausts the store, a documented P1 limit; refusal is P4 (FR-24/FR-25,
  `docs/reviews/connected-code-graph-p1-closeout-co8-security.md`).
- **P1 close documents** (`tico`, `teco`): the plan-wording fix of closure report section 5 item 2, `docs/test-plans/connected-code-graph-p1.md`
  P1-40, `docs/plans/connected-code-graph-p1-closeout.md` (Q5 and Q9 open, expected dev counts), the spec2 section 4
  mention-cut sentence, the `render/common.py` "distance 2" wording.
- **Other rows still open**: AC-6 dynamic import (Q-DYN B), AC-9b unbound crossing, AC-17 queue name (branch and stack
  trace not built), AC-16 omitted items past level 1, AC-25 control half (below), the 9 held-out scripts misses.

**Carried from P3 increment A (the data gate; each line: Depends on · Priority · Touches).**

- **AC-5 data re-run at P5** (`teco`, `data-scientist`, `qa-engineer`; Depends on: the miss-class rule below and a fresh key on
  names not yet used; Priority: high, AC-5 data stays not closed until it passes; Touches: `cpg/eval/heldout-manifest-p3.json`
  successor, `cpg/eval/preregistration.jsonl`). The held-out list of P3 is spent; the re-run uses unused names, one
  `ask --gate-run`. Two procedure rules, both from the failed run: **a written pre-spend check that every item's file is
  readable by the labeller** (the P3 writer's export left out every `docs/` directory, so 115 held-out `docs/` rows were
  unreadable and confirmed precision read 141/227 = 0.621; relabelled, 224/227 = 0.987,
  `docs/test-reports/connected-code-graph-p3-a-report.md` Stage 2b), and **`ask --gate-run`, not `score`, writes the one-run
  marker and spends the list**.
- **Engine rule for the held-out miss class** (`architect`, `tdd-engineer`; Depends on: nothing; Priority: high, judged at the P5
  re-run; Touches: `cpg/ccg/packrt/`, `cpg/ccg/embedded.py`). Both misses (91/93) were a query-text constant defined in
  one module, imported by another and passed to a pass-through helper that sends it: the graph has the call edge, no `READS`
  edge reaches the caller, and no dev item has the shape. A general rule is wanted, measured on the dev set first and
  judged on the P5 key, not fitted to the spent one.
- **`DEFINED_BY` has no walker** (`architect`; Depends on: a requirement for it; Priority: low; Touches: `cpg/ccg/engine/bfs.py`
  rows, answer schema V19, `cpg/eval/tools/gate.py`, which types it class X). Stored by P3 A, never a hop; not a hole against AC-3
  or AC-5 (`docs/reviews/connected-code-graph-p3-a-impl.md`, minor m1).
- **Old P1 gate records pin algorithms 1.2 and 1.3** (`qa-engineer`; Depends on: the P1 gate being re-run on a new list;
  Priority: low; Touches: `cpg/eval/preregistration.jsonl` P1 records). The shipped walk is 1.5, so the P1 gate-mode
  `observed` check was already unequal before 1.5; 1.4 stays pinned as a record only
  (`docs/reviews/connected-code-graph-p3-a8-flow-impl.md`, "What was checked").
- **`cpg/eval/superset_dev.py` pins still differ from the files** (`tdd-engineer`; Depends on: nothing; Priority: low; Touches: `cpg/eval/superset_dev.py`,
  `cpg/tests/test_superset_dev_tool.py`). The pin test is green: an explicit allow-list `POST_P1_UNPINNED` (the test file; today `launched.py`, added after P1) admits build-path
  files the P1 record never pinned, and a new unpinned file still fails (commit `1529e50c`). What remains: the P1 engine-file pins themselves differ from the files (53 of 91 at the
  A8 flow review, not re-counted since), so the pins do not guard the files they name; re-pin or retire them with the P1 gate records.
- **Join-isolation spike findings F8 and F9** (`tdd-engineer`; Depends on: a decision to wire the scanner, which changes the
  snapshotId and needs a rebuild; Priority: low; Touches: `cpg/spikes/join-isolation/`). F8 (open, pinned `xfail`): a literal
  `SKIP`/`LIMIT` on rows still multiplied by an optional read is reported isolated; F9 (minor): the mandatory-`MATCH` break in
  `_iso_sweep` is untested. The scanner measured 756/177 = 4.271 against the noise limit 4
  (`docs/plans/connected-code-graph-p3-a8-join.md`, `docs/reviews/connected-code-graph-p3-a8-join.md`).
- **Symbol-anchored `CALLS <-`/`VIA <-` chains stay `confirmed` at distance 2** (`data-scientist`, `qa-engineer`; Depends on:
  nothing; Priority: medium; Touches: `cpg/ccg/engine/bfs.py` `_JOIN_ROWS`, `cpg/tests/test_engine_data_walk.py`). The
  `flow-dependent` demotion fires only on a `READS <-` arrival and was measured on name-anchored dev items; a site reached by
  `CALLS <-` or `VIA <-` that also writes a name is not demoted, a documented-limit test pins it. Measure the symbol-anchored
  population before relying on its precision (`docs/reviews/connected-code-graph-p3-a8-flow-impl.md`, F1).
- **AC-17 "without naming a component"** (requirement owner `tico`; Depends on: the stakeholder; Priority: medium; Touches:
  `docs/requirements/connected-code-graph.md` AC-17). A change anchor requires `repo`; the B6 gate left the ruling open
  (`docs/plans/connected-code-graph-p3-coordination.md`, B6 gate entry).
- **Shell `python -c` and similar launches are not read** (`architect`; Depends on: nothing; Priority: low; Touches:
  `cpg/packs/graph-clients-shell/`, `cpg/tests/test_query_sweep.py`). Accepted limits of the P3 sweep: `bash -c`, `ssh`, shell
  `python -c`, `call_procedure`, getattr and alias calls, env `in os.environ` and `dict(os.environ)`; rule D covers the
  Python-side `-c` launch only (coordination ledger, A7 M4 and A4a-1 rows).

**Carried from P3 increments B, C and D (each line: Depends on · Priority · Touches; IDs allocated by `teco` with `wi` at the close).**

- **Memory of two full-size previews** (`qa-engineer`, `devops`; Depends on: a quiet window and a throwaway store; Priority: low, it gates whether `policy.previewCap` 2 (four graphs) is safe at full size; Touches: `policy.previewCap`,
  `docs/plans/connected-code-graph-p3.md` section 6.1 risk row). One full-size range preview is measured: store `used_memory` 448,338,240 bytes before and 1,317,134,080 with it, 2,840 s, client peak RSS 2.67 GB, sandbox containers peaking at 1.27 GiB
  (5-s samples, a lower bound) (`docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md` section 11). Two previews held at once at full size are not measured.
- **Front input for branch, base, head and overlay** (`architect`, `tico`; Depends on: the repository/base/head/overlay design; Priority:
  medium, carried to P5; Touches: `cpg/ccg/front/`, `docs/requirements/connected-code-graph.md` AC-11). The plain-language front cannot name
  a branch, base, head or patch, so a plain-language question for a change review returns the typed `not-built`; P3 meets AC-11's review
  by the structured request saved as Markdown (decision log 2026-12-19).
- **Preview-build security finding F2** (`architect`; Depends on: a decision to accept patches from outside the operator; Priority: low while previews are the operator's own un-merged work (stakeholder decision 2026-12-19: own work only, residual documented), high before any outside patch; Touches: `cpg/ccg/build.py`, the host extractors). Patch bytes of shell, config and markdown units are parsed in the process that holds the `build` credential and the HMAC key. A confinement is not cheap: the config extractor needs the key, and the shell and markdown extractors take `history` closures (git blame), so a subprocess with `RLIMIT_AS`/`RLIMIT_CPU` and a wall-clock timeout (or the sandbox image with `--network none`) needs a blobs-in, records-out protocol (blame precomputed, key over a pipe) in `build.py`; an in-process rlimit would kill the shared server. Options: that subprocess unit, or keep the own-work-only rule (`docs/reviews/connected-code-graph-p3-preview-security.md`).
- **The witnessed preview is not the one the front reads** (`devops`, `qa-engineer`; Depends on: nothing; Priority: low; Touches: `cpg/sandbox/ac8/`). The AC-8 window
  holds a real preview build (`build_witness.py --preview`, judged by P-i) and a provisioned preview with both sides that the front container reads (change-anchor ask,
  Markdown review, `preview drop`), but the two are different previews: the witness loads into a recording store because the host cannot reach the harness's store, and the
  provisioned graph is the engine's small test world. A preview built under the witness and then read by the front would need the store reachable from the build; the repository's
  own full-size preview is the item below.
- **A graph that vanished before its recorded expiry answers `base-not-built`, also after a store restart** (`tdd-engineer`; Depends on: nothing; Priority: low; Touches: `cpg/ccg/engine/review.py` or the patch-digest check, `cpg/clients/common.py`, `cpg/ccg/previews.py`).
  A patch ask on a TTL-expired, dropped or retired preview answers `preview-expired` by a local record check (commits `33a450f4`, `ffeaf288`). The residual is a record that is not expired while its
  overlay graph is gone (the store has no persistence, so any restart does this): it answers `base-not-built`. Both end in "rebuild", so the harm is a misleading message
  (`docs/test-reports/connected-code-graph-p3-d-report.md` section 7, D5-2).
- **A range `review` answer is unreadably large** (`architect`, `tdd-engineer`; Depends on: the AC-13/AC-11 reading for a range review; Priority: medium, carried to P5; Touches: `cpg/ccg/engine/review.py`, `cpg/ccg/render/`, `cpg/ccg/answer.py`). The structured range review of 136 changed units returned 13,504,568 bytes of Markdown, 119,115 lines and 12,119 items (37 confirmed, 12,082 possible) after 1,267 s; it is an answer, not a readable one, and the JSON form at that size was never run. No AC bounds the size; a cap or a ranking of the `possible` items (as the test map caps its `possible` tests) is the candidate (`docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md` O-5, `docs/reviews/connected-code-graph-p3-tests-recall.md` Pass 14 (4)).
- **Parametrized test node ids are cut at the first space in the eval tooling** (`tdd-engineer`; Depends on: nothing; Priority: low; Touches: `cpg/eval/tools/` `baseline.py` and `inject.py` (the `\S+` node-id regexes)). A node id with a space in its parameters is cut, so it has no facts record: 35 ids in sample v1, 56 in v2 and 71 in v3. It cannot hide a miss (a key whose ids lack facts falls to C or U, never to N); the fix is to read the junit or `-rfE` summary instead of a `\S+` match (Pass 14 (4), Q1b report O-6).
- **The `/out` disk of the offline build container needs a host quota** (`devops`; Depends on: a host-level quota decision (a size-limited volume or filesystem quota); Priority: low while previews are the operator's own work; Touches: `cpg/sandbox/offline-run.sh`, `cpg/sandbox/README.md`). `/out` is a host overlay with no size bound; a `--ulimit fsize` breaks the C# frontend's `dotnetastgen`, so the bound has to come from the host, not the container.
- **An ENOSPC on the build container's `/tmp` is not named** (`tdd-engineer`; Depends on: nothing; Priority: low; Touches: `cpg/extractors/joern/run.py`, `cpg/sandbox/README.md`). A full `/tmp` tmpfs (`CCG_SBX_TMP_SIZE`) surfaces as whatever the tool reports (the message was not checked); only the memory kill (exit 137) is typed (`RunnerLimitKilled`) and names its override.
- **Stale mutants in the sandbox mutants table** (`tdd-engineer`; Depends on: nothing; Priority: low; Touches: `cpg/sandbox/tests/`, `cpg/sandbox/README.md`). R03, R04, R05, DT4, H06 and H07 are stale (reported by the coordinator at the P3 close; the reason was not re-checked: find each in `cpg/sandbox/tests/mutants_ac8.py` and the README table); re-point or retire them so the table holds only live mutants.
- **The component image build needs the network for an unpinned `apt-get install git`** (`devops`; Depends on: nothing; Priority: low; Touches: `cpg/sandbox/ac8/component/Dockerfile`, line 8). The image is not reproducible and cannot be built offline; pin the package version or vendor the layer.
- **Test-recall residual: 382 coverage-blind tests outside the state-coupled class, forkserver later children, `posix_spawn` and `os.exec*`** (`qa-engineer`, `data-scientist`; Depends on: a measurement design; Priority: low; Touches: `cpg/eval/`, `cpg/importers/coveragepy/`). AC-14 is met on the registered gates with stated limits: the 382 coverage-blind tests that are not state-coupled were never sampled (U = 0 over 2,404 v3 pairs is incidental evidence only), and the child recorder (hooked at `_posixsubprocess.fork_exec`) does not see later children of a forkserver, nor `posix_spawn` or `os.exec*` launches (`docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md` section 14; `docs/reviews/connected-code-graph-p3-tests-recall.md` Pass 14 (2)).
- **The unit-kind symbol count fell by 185 beside e2e 25 to 8** (`qa-engineer`; Depends on: a store being up; Priority: low; Touches: nothing until read). Q1b: 8,332 to 8,147 unit-kind symbols with the e2e fix explaining only 17 of them; confirm by file type with one query when the next store is up (Pass 14 (5)).
- **No review of a patch that changes a covered function, and no 2-per-system cap under load at full size** (`qa-engineer`, `devops`; Depends on: a quiet window and a throwaway store; Priority: low; Touches: `cpg/ccg/engine/review.py`,
  `cpg/importers/coveragepy/run_coverage.sh`, the fixture system). The full-size range review ran on a merged coverage run (1,267 s, an answer; Q1b report section 11); a review of a patch that changes a covered function,
  the `previewCap` under load and the review's Cypher cost on such a patch were not run (`docs/test-reports/connected-code-graph-p3-d-report.md` section 8).

**Product and close-document items (trigger: stated per line).**

- **An HTTP address put together from parts is not matched** (`architect`; trigger: the P2 pack and linking
  work): the impact answer for `GET /health` misses the dashboard's health probe
  (`dashboard/dashboard/checks/probe_http.py`), `dev-env`'s `probe.http_get` calls and
  `claude/scripts/wait-for-mcp-server.sh`, with all 1,616 parts built. The cause is inferred from how the three
  build the address.
- **The "no-anchor" answer does not say what to add** (`coder`; trigger: the next change to the plain-language
  front): name the accepted forms (path:line, path::symbol, `VERB /route`, `A.b`).

- **AC-25 control half** (`architect`; trigger: python flow flips by an accepted re-measurement record): V-both ships; the guarded-code rows are not listed
  (`docs/plans/connected-code-graph-p1-flow-fallback-result-ml.md`).
- **Rule-pack spec rows** (`architect`; trigger: the feature close after P2): `docs/plans/connected-code-graph-p1.md` §11
  (the shell `mcp-call`, `python-http-client` and `ts-mcp-client` rows, the `ownSite`/`urlLike`/`wrapperSite` words).
- **Pack and linking work for P2** (`architect`; trigger: the P2 plan): `library_api` linking (Q-DYN B: AC6-DYN-1..3,
  TW-1), indexer adoption (the corpus measurement and the `ccg-p1-indexer-v1` record), AC-17's queue-name group. Also:
  a string-only guard for `ts-mcp-client` (a pack-format change), JS
  `import.meta.env` environment records (AC6-EX-2), the `/api` base-constant join, Python string-constant prompt mentions
  (AC6-PM-3's original shape), a code consumer binding a config URL (AC6-EX-1's original `launch` shape), a receiver check
  for the TypeScript `store.fetch`, AC-9b's wider rule (an unbound crossing into a never-built unit), and one sentence in
  `extractors/joern/README.md` (D13: the default file filter has no left boundary on `test`/`spec`/`conf`, so `latest.ts`
  is `frontend-ignore`).
- **3 `test_no_network.py` failures** (not P1's; owner: the llm-gateway feature's session; trigger: its close):
  `cpg/ccg/gateway/brokertransport.py:27` (llm-gateway D10) imports `BrokerClient` outside P1's import-boundary pin.
- **S10 product defect** (`falkor-chat`/`salesperson` owners; belongs in `falkor-chat/docs/BACKLOG.md` on filing): the
  salesperson JoinScreen posts `displayName ''` after a reset and gets 422; the SPA must resend the name or the server
  accept a language-only re-join (`docs/reviews/connected-code-graph-p1-47-impl.md`). With it, the `falkor-chat`
  `test_queries.sh` §14.8 failure (460/461, `SUPERSEDES.matchId` relationship index, same review m3).
- **Delete or vendor `cpg/spikes/vertical-slice/`** (`coder`): frozen, not deleted. Blocked by (a) `cpg/tests/slice/*`
  and `tests/test_engine_answer_v18.py` oracle imports (trigger: P2 retires the slice equivalence gates, or the oracles
  are vendored as golden-free fixtures); (b) `cpg/spikes/store/{bfs,synth,lock_replay}.py` and
  `store/tests/test_store_spikes.py` line 404 (re-point to vendored copies or retire the store spikes with their
  results); (c) `s28_run.py`'s default `EXTRACT` and `tests/test_s28_run_extract.py` (re-point only if the S28 record is
  retired). Done when `git grep -n vertical-slice` outside `docs/` shows only historical hits and the suite is green
  (`docs/test-reports/connected-code-graph-p1-spike-dispositions-report.md`).
- **Git-fetch path** (`architect`; trigger: a manifest first naming an https `remote`): deferred by Q1 = C; design inputs in
  `docs/plans/connected-code-graph-egress-spec3.md`.
- **TS/JS flow remedy** (`architect`; trigger: JavaScript flow is measured): `switch`-case cond synthesis.
- **Teardown of `ccg-falkordb-tw-16390`** (`devops`; trigger: the user's `--yes`).

### Proposed 🔵

### C-310 — OpenCode + Kiro MCP wiring for the `cypher` server

- **Status:** 🔵 proposed

`.mcp.json` and
`enabledMcpjsonServers` are **Claude Code only**; OpenCode and Kiro configure MCP through their
own files and neither is wired. `skills/cpg-analysis` is a *shared* skill, so today it reaches
the MCP path in exactly one harness and `redis-cli GRAPH.QUERY` remains the **only** path under
OpenCode/Kiro. Includes the `allowed-tools` portability result from S4 (an unknown entry is
ignored, not rejected — spot-checked, not exercised by a real OpenCode invocation).
The launch command is `cypher-mcp/docker-run.sh` (containerized at C-320). That keeps the
property this item depends on — the launch surface is *a single command*, and a script ports
where a JSON `args` array does not — while changing the per-host question from "is there a
working Python 3.12 venv" to "is there a Docker daemon". So this item carries two obligations
beyond the wiring itself: Docker is a prerequisite on any harness host (`run.sh` is what ports to
a Docker-less one), and **`MCP_TIMEOUT` is a Claude-Code knob** — OpenCode's and Kiro's own
startup budgets have to be established here. Owner: `cobb` / `devops`.


### C-507 — AC-5's append-before-delete ordering is enforced procedurally, not mechanically

- **Status:** 🔵 proposed

`cobb`'s 4-step distillation sequence (append to `history.md`/knowledge base, confirm, only then
curator-clear) is a documented discipline, not a tool-enforced invariant — `mcp__cypher__query` has
no way to require or check the ordering of two independent write calls
(`docs/plans/generic-cypher-mcp.md` §9 names this explicitly as procedural, not mechanical,
enforcement). U7's acceptance pass could confirm only end-state consistency, not the raw sequence
of API-call timestamps (`docs/test-reports/generic-cypher-mcp-report.md`, "AC-5 detail" section
and Feedback & recommendations #1). U7's one real dispatch behaved correctly, but a single
successful run is weaker long-run assurance than a mechanically-enforced invariant would be. No
action needed for this delivery (the trade-off was already named and accepted at plan-gate time),
but if this pattern extends to a second curator agent or a higher-volume distillation cadence,
consider a tool-side "last write timestamp" queryable independently of the dispatched agent's own
narration, rather than relying on end-state consistency plus self-report. Owner: `architect`
(next time this tool's write path is revisited).


### C-809 — A `cypher-mcp` rebuild does not affect an already-running MCP connection

- **Status:** 🔵 proposed

Live-confirmed during S6: `docker-run.sh` resolves the image by content hash per new connection,
so a long-running Claude Code session (or a subagent inheriting its parent's stdio pipe) keeps
talking to whichever container it started with, indefinitely, until that connection restarts —
a rebuild is not retroactive. At S6 time, `docker ps` showed 3 live `cypher-mcp` containers on 2
different images simultaneously (one fresh, two pre-M8, 10h/21h old) with nothing in the tool's
responses to let a caller detect which build it's actually talking to. Two concrete
improvements worth considering: (a) `cypher-mcp/README.md` should state this explicitly rather
than imply "resolves automatically"; (b) surface a short image/version marker in the tool's
responses (or a dedicated no-op diagnostic query) so a caller can positively confirm its build
without shelling out to `docker ps`/`docker inspect`. Owner: `devops` (README + possible
server-side change).


### C-810 — Decide whether to restart the two containers found still running the pre-M8 image

- **Status:** 🔵 proposed

Found live during S6 (`cypher-mcp:aa088de045e2`, containers `recursing_lamarr`/
`vibrant_knuth`, 10h/21h old at the time) — for as long as they keep running, whatever session
each is bound to is silently exposed to the pre-M8 cross-clause smuggling gap this milestone
closes (C-803), and cannot use any of the 4 new write shapes. Not acted on during this milestone
since each belongs to a different long-running session that may still be in active use — a
restart decision needs the owning session's own context, not a unilateral call from this
coordination. Owner: whoever owns those sessions, or `devops` if they're confirmed abandoned.


### C-811 — The review's literal Attack A/C reproduction text is not valid live Cypher grammar

- **Status:** 🔵 proposed

`docs/reviews/kaizen-agent-ontology.md`'s Attack A/C text (`CREATE (...) MATCH (...) DETACH
DELETE/SET/REMOVE ...`) parses as a genuine FalkorDB grammar error live (a `WITH` must separate
an updating clause from a following `MATCH`) — it never reaches `authorize_write()` on this
engine, though the offline pytest suite is unaffected (it calls the function directly, no real
parser involved). If these strings are ever reused as a live fixture, they need a bridging
`WITH 1 AS _dummy` to actually exercise anything. No owner assigned — informational, act on it
only if/when these strings get copy-pasted into a live context.


### C-812 — Consider making `cobb`'s partial-vs-full deletion branch programmatic, not manual

- **Status:** 🔵 proposed

S6's dry-run self-caught one execution slip: the read-then-decide branch
(`skills/agent-maintenance/SKILL.md` §5) is documented correctly, but a human/agent computing
`otherRemaining` by hand and choosing the branch is easy to get wrong under procedural discipline
alone (caught and corrected in the same run, no lasting effect). Low-priority: worth a future
look at whether `cobb`'s tooling could compute the count and select the branch automatically
rather than relying purely on manual arithmetic every pass. Owner: `cobb`/`architect`, next time
this distillation mechanism is revisited.


### C-324 — Decide what to do with the `cpg_deprecated_salesperson` worked example in the CPG skills

- **Status:** 🔵 proposed

The graph is deleted (2026-09-18) and the component it described is gone from the
repo (removed after commit `3a686012`), yet five live skill files still use it as their
illustrative example of a frozen/retired-component graph and of the `:CpgBuildInfo` key set:
`skills/joern-cpg/references/cpg-model.md`, `skills/cpg-analysis/references/freshness.md` (two
places), and comments in `skills/joern-cpg/scripts/git-provenance.sh` and `pipeline.sh`. The
findings they cite (labels absent on `pysrc2cpg` graphs; marker key set) were observed there, so
the call is whether to keep them as provenance, reword them to cite `cpg_falkorchat` evidence
only, or trim. Only prose and comments, no behavior. Owner: unassigned (skills are `graph-dba`'s
and `cobb`'s to judge).


### GAL-I02-K0103 — ccg broker entry point: small open points

- **Status:** 🔵 proposed
- **Priority:** low
- **Depends on:** none
- **Touches:** file:cpg/ccg/broker/**; file:cpg/infra/ccg-broker.sh; file:cpg/tests/test_broker_*.py

`cpg/infra/ccg-broker.sh` and the simple key in the broker. None blocks their use. Details:
`docs/reviews/simple-hosted-key-impl.md` Passes 11 and 12, `docs/reviews/simple-hosted-key-security.md`
Passes 9 to 11.

1. Nothing limits the size of `broker.log`.
2. `control.py`: the remedy for `audit-unwritable` does not solve a full disk; a halted broker that was
   asked about 17 times can no longer be found by `stop`; `_flock_held` ignores the device of the file.
3. Nine wrong implementations of `control.py` pass its tests (Pass 12, table of m2, the last nine rows' effects).
4. `simplekey.py`: a whole but compressed reply is asked and paid for twice; a provider name that leads
   to a forbidden address is asked twice, with a misleading message; unusual spellings of the key in a
   reply (broken JSON, upper-case hexadecimal) are not removed.
5. `cpg/tests/test_broker_startup_process.py` leaves key-holder processes running when its broker refuses
   to start, as it does under umask 002. Stop the holder when the set-up fails; give the manifest a fixed mode.
6. `ccg.gitsafe` leaves an empty `/tmp/gitsafe-home-*` folder when its process is killed.
7. `codecheck.py` misses three cases of an edit that is undone while the broker starts: in
   `ccg/__init__.py` or `ccg/broker/__init__.py` (harmless while both hold only a docstring; a test should
   keep that true), in a module that replaces its own `sys.modules` entry (compare the recorded files too:
   `{*loaded, *ran}`), and in the two JSON schemas.
8. A wrong compiled file that cannot be deleted keeps hosted use paused after every `restart`, and only
   `broker.log` names the file.
9. Some tests of `test_broker_startup.py` and `test_broker_entry_code.py` fail with umask 0002.
10. `status` says `hosted=on` when the spending limits are unset or reached, although every hosted question is
    then refused.

### GAL-I01-D0028 — The `cpg` test suite is red on HEAD

The default run (`-m "not live"`, about 49 minutes) has 76 failures and errors that also occur without any local change (2027-01-01):
`test_ac8_assertions.py`/`test_ac8_real.py` (`facts` has no `confinement`, 46), `test_refresh_after_rename.py` (15), and 15 more across
`statecoupled`, `shell_extractor`, `atrest`, `expected_scripts` and others; two collection errors stop the run without
`--continue-on-collection-errors`. A long `TMPDIR` path breaks the Unix-socket tests: use a short `--basetemp`.
**Depends on:** —. **Priority:** medium. **Touches:** `cpg/`.

### Deferred ⚪

### GAL-F0082 — ccg available in new projects

- **Status:** ⚪ deferred
- **Depends on:** C-1001

ccg answers for this repository only, so a project started elsewhere gets no ccg answers. The stakeholder
chose to wait for P2 rather than add it to the engagement of new projects (`GAL-F0063`,
`claude/docs/requirements/team-engagement-in-other-repos.md`, decision log 2026-12-27). The trigger is the P2
(generality) plan of `C-1001`. Still to settle then: how a new project is set up for ccg, on demand and with no copy of the team's tooling.

### C-323 — Bulk repath of the remaining module-anchored references to full root-anchoring (S5)

- **Status:** ⚪ deferred

**Deliberately deferred — recorded, not scheduled.** C-322 normalised the **live guidance**
files and left the module-anchored `` `docs/…` `` citations that sit inside **dated records and
per-item ledgers**, where the module-relative spelling is arguably correct as written;
`falkor-chat/docs/HISTORY.md` and `falkor-chat/docs/BACKLOG.md` account for most of them. A full
conversion is a **~60-file, judgement-heavy sweep** — each citation must be resolved against its
citing file before it can be rewritten — and the plan's cost decomposition puts the return at
**≤4.5% of future archival churn**, a churn D4 has *already* removed by keeping frozen documents
in place. **Do not schedule this.** Un-defer only on a measured, repeated failure to resolve one
of these citations. Cost analysis: `docs/plans/doc-reference-convention.md` §1.2, §2.1 and §12
*"Not scheduled"*. Owner: unassigned.


### C-409 — No live dispatch had observed a populated `:CpgBuildInfo` marker

- **Status:** ⚪ deferred

**Narrowed,
not fully closed** — `graph-dba` rebuilt `cpg_falkorchat` on request; `qa-engineer`'s targeted
follow-up (`docs/test-plans/cpg-agent-adoption2.md`, `docs/test-reports/
cpg-agent-adoption2-report.md`, 2026-08-17) dispatched `coder` against it and confirmed, live:
the freshness marker query now returns a real populated row (not zero rows); the agent correctly
falls back on `SOURCE_COMMIT`/`SOURCE_DIRTY` being absent (this graph's known `.git`-less
scratch-copy build pattern, `docs/plans/cpg-agent-adoption-graph.md` §6) without erroring or
misreading the absence; and it correctly avoids a false-positive stale claim on a genuinely
fresh marker (the mirror of AC-4's positive branch) — PASS, 4/4, zero defects. That closes two
of the three edges this item named: "no marker at all" (covered since Pass 1/Pass 2) and "fresh,
populated marker" (covered now). **What remains open, and why it's deferred rather than
re-triggered:** a *genuinely stale, populated* marker actually producing a concrete refresh
suggestion has still never been observed live — `cpg_falkorchat`'s marker was minutes old at
this follow-up's dispatch time, and there's no organic source drift to observe that branch
against without fabricating a stale timestamp/commit, which the follow-up correctly declined to
do. This edge is inherently time-dependent (needs either real elapsed time + independent commits
on a rebuilt graph, or a future rebuild that happens to land already behind current source) —
not something to chase with another proactive rebuild ping. Deferred as an accepted residual
risk; re-open only if a future dispatch happens to hit this condition organically, or if a
stakeholder decides the branch is worth deliberately engineering a real (not fabricated)
drift scenario for. Owner: `qa-engineer` (this pass, closed); no active trigger owner while
deferred.
