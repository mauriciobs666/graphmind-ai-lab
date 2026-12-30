# Change History — CPG code-graph component

> Dated log of actual changes to the repo-root **CPG / code-graph** component (Joern → FalkorDB).
> Most recent first. Forward-looking work lives in [`BACKLOG.md`](./BACKLOG.md); requirements in
> [`requirements/joern-cpg-pipeline.md`](./requirements/joern-cpg-pipeline.md) and, for the read
> path, [`requirements/cpg-query-access.md`](./requirements/cpg-query-access.md).

## 2026-12-30 — GAL-F0079, ccg's part: plain-language questions use the saved key

ccg's broker asks Claude Haiku 5.5 with the owner's saved key and holds the month's spending limit. Use:
`cpg/README.md`. No live spec for ccg yet. Delivery record: `llm-gateway/docs/HISTORY.md`.

## 2026-12-28 — GAL-F0080 delivered: ccg's database and broker are started and stopped by `dev-env`

ccg's side: lost limits of the store are set again without losing the graph, "ready" means that ccg can read
(`ccg.store.ready`), and a lookup of the caller's project decides which graph answers, or `no-graph-for-project`
(`ccg.projects`). Use: `cpg/README.md`. Record: `dev-env/docs/HISTORY.md`.

## 2026-12-27 — C-1001: the four units that the first rebuild on CPython 3.12 could not build; a failed unit names its exception

The rebuild built 1588 of 1592 units. `extract:failed` (three python units): a string with a lone surrogate has no UTF-8 bytes; `Resolver.lit` (`cpg/extractors/joern/normalize/core.py`)
and `_element` (`cpg/extractors/shell/extract.py`) now give it as unknown. `bundle:invalid` (`salesperson`): Joern names a type written over several lines with its line breaks; `build_scopes`
(`cpg/extractors/joern/normalize/javascript.py`) collapses such a name, all other names and their ids stay. The refresh report adds a failed unit's exception class and record type, never its text
(`BundleResult.fail_detail`; the graph and the stored state are unchanged). dev-env and the manuals say that a rebuild can take several hours on a busy machine. All four units pass bundle
validation on copies of their Joern output; no rebuild was run (`docs/BACKLOG.md`). Units and review: `docs/plans/ccg-rebuild-unit-failures-coordination.md`, `docs/reviews/ccg-rebuild-unit-failures.md` (approve with suggestions).

## 2026-12-20 — C-1001 P3 recall unit D-9 closed in P3, AC-14 met on the registered gates with stated limits; P3 debt units A, B, D-1, D-3, the e2e `callbackOf` fix and the superset_dev allow-list

**D-9 (AC-14 recall).** Plan `docs/plans/connected-code-graph-p3-tests-recall.md` and `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md`; the decision-log entries of 2026-12-19 (D-9 closes in P3, Q-A/Q-B/Q-C/Q-D) and 2026-12-20 (AC-14 met), `docs/requirements/connected-code-graph.md`; review `docs/reviews/connected-code-graph-p3-tests-recall.md` (Pass 1 to 14, last verdict approve with suggestions); reports `docs/test-reports/connected-code-graph-p3-tests-recall-q1-report.md` (Q1: AC-14 met in part, prediction refuted: 5 undisclosed pairs from 3 state-coupled tests) and `-q1b-report.md` (closing run at the freeze `F` = `4a0b2dc5`). Commits: `82a5bb2d` (reversing decision-log entries), `e8e92171` (recall plan), `c9c5c8dd` U0 (frozen sample, classifier), `f5609007` U1 (`possibleTestsWindow`), `e4ce3f3b` Q0, `866cf8d6` and `810be3e7` (U0b, N/C/U classes), `5ebbc6d0` U2a, `4e95bc29` U2b (`run_coverage.sh` measures children), `a3696a71` U2c, `f1aa16ae` U3 (notice `test-evidence-not-measured`), `c1477d10` (fresh-draw ranker), `a20268f6`, `b7d0ec2a` (Q1 result, state-coupled plan), `808e84a2` S1, `cd8c429d` S2, `04088f68` S3a/S3b, `4a0b2dc5` S3c, `b5d7febd` S4, `f1e3b670` (Pass 13 gate, the run commit) and `d05f3b55` (the Q1b closing re-run and its Pass 14). **Outcome:** AC-14 is **met on the registered gates, with stated limits**: frozen sample (20 functions, 1,024 pairs) undisclosed 0, cap alone 1 (0.098 %), cap plus unmeasurable 16 (1.56 %); fresh draw v3 (30 functions, 2,404 pairs) 0 / 0 / 4 (0.17 %); the v2 result (5 undisclosed) stays recorded as a fail. Limits (Pass 14): the state-coupled class (20 tests) was designed from v2's misses and widened once before the freeze and v3 holds 2 of its pairs; the 382 coverage-blind tests outside it are unsampled; the frozen sample's 16 are one function; 20 and 30 functions bound the rate loosely and injection truth is a lower bound. **AC-13** stays met in part, with the three accepted narrowings (no security finding, `existing` holds test impact only, contract kinds topic and library signature carried to P2). The 2026-12-19 AC-8 reading (no preview build in the witnessed window) is overtaken by the witnessed preview of the debt entry below (decision log 2026-12-20); AC-8 still closes at P2 exit. D-3 held at full size: the range review of a 136-unit preview returned an answer (13.5 MB, 1,267 s), not a `store-error`.

**What shipped.** `possibleTestsWindow` and `TESTS_WINDOW_MAX` (`f5609007`); the coverage plugin and `run_coverage.sh` record child processes, shared fixture contexts and the state-coupled class in the sidecar (`processes`, `fixtures`, `stateCoupled`) and the notice `test-evidence-not-measured` names what coverage cannot measure (`f1aa16ae`, `4a0b2dc5`); D-1 records `multiprocessing` spawn and forkserver children at `_posixsubprocess.fork_exec` (`c97240e1`); D-3 answers a review whose head holds a unit the base lacks (`e3f70a90`); only a callback passed directly to a test call is a test, rule-pack field `callbackOf` (`90b50e57`; e2e kind 25 to 8 symbols, stores need a rebuild); debt A: a patch ask on a TTL-expired preview record answers `preview-expired` (`ffeaf288`, with review-delta pins; O-3 and O-4 declined with reasons); debt B: V21 tightened, `run_coverage.sh` root/report tie test and 0700 dirs, `MEASURED_SUFFIXES` owned by the importer, named TS functions in test files are helpers not tests (`de3af2fe`, `ed580cd4` for the review wiring reads); `superset_dev` pin check admits the explicit allow-list `POST_P1_UNPINNED` (`1529e50c`, 156 tests pass); the offline build container's resource limits (`dfcb1327`, `4aaa6461`) and the witnessed preview (`577d5e5c`) are the entries below. Documentation: `cpg/README.md` rows (`possibleTestsWindow`, the notice, the state-coupled class, `callbackOf`, D-3, the previews' expiry), the ccg manual `5a408b0e`. Open carries (rewritten, not stacked): `docs/BACKLOG.md`.

## 2026-12-19 — C-1001 P3 debt: the AC-8 window holds a real preview build (P-i), the provisioned preview has both sides and a repository, `report.json` names the driven steps

`cpg/sandbox/ac8/run.sh run --real` now also runs `build_witness.py --preview` (`ccg.overlay.build_preview` over a second commit of the first repository, its Joern units through the offline
sandbox, into a recording store); `assertions.py` P-i judges that it reached `build_units`, changed a unit, ran inside the window with real credentials forbidden and a launched sandbox
record and no broker decision in its interval. The provisioned preview loads both sides and the front container holds a planted repository (and git), so the change-anchor ask
(`cli-ask-overlay-change`), the Markdown review (`cli-review-overlay`) and `preview drop` with its control (`cli-ask-overlay-dropped`) are driven and judged by `expect`; `report.json`
`driveSteps` names every driven step, how it is judged and its verdict. Also fixed: the component image lacked `importers/`, which `ccg.answer` imports since the P3 debt B commit, so a rebuilt
image could not start the front. Run `twprev1` (`~/.local/state/ccg-ac8/twprev1`): PASS, exit 0, `selfTest == []`. Tests `tests/test_ac8_{preview_witness,preview_entry,assertions,real}.py`, mutants
`PW`/`PB`/`PV`/`RS`/`DF` in `cpg/sandbox/tests/mutants_ac8.py`; the overlay graph itself is the engine's small test world, not a preview of this repository (`docs/BACKLOG.md`).

## 2026-12-19 — C-1001 P3 debt: the offline build container is resource-limited (preview-security finding F1 closed for memory, CPU, processes and `/tmp`; `/out` disk unbounded, a residual)

`cpg/sandbox/offline-run.sh` gives the container `--memory` = `--memory-swap` 4g, `--cpus` 4, `--pids-limit` 4096 and
`size=` on both tmpfs mounts (1g, 128m), each overridable by `CCG_SBX_*` (validated, refused as `usage`); an exit 137 prints a
`sandbox-limit` line and `extractors/joern/run.py` raises `RunnerLimitKilled` (`extract:failed`). Tests `cpg/sandbox/tests/test_limits.sh`
(real `ccg-limit-probe-*` container), `tests/test_joern_run.py`, the launcher clause of `test_sandbox.sh`; mutants in the sandbox README.
Not done: a bound on `/out` (a `--ulimit fsize` breaks `csharpsrc2cpg`'s `dotnetastgen`, found by the existing suite); the SIGKILL fallback's removal by label; F2 stays open (`docs/BACKLOG.md`).

## 2026-12-19 — C-1001 P3 increment D (change review) delivered and gated; AC-13 met in part, AC-10 met on the fixture only, AC-11 met in part, AC-8 narrowed PASS

Increment D of `docs/plans/connected-code-graph-p3.md` §3.4 and §4.4 (units D1 to D5); units, gates and agent ids in
`docs/plans/connected-code-graph-p3-coordination.md`; the unit gates in `docs/reviews/connected-code-graph-p3-d1.md`, `-d1-graph.md`, `-d2a.md`,
`-d2b.md`, `-d3.md`, `-d4a.md`, `-d4b.md`, `-d4.md`, the cross-unit review `docs/reviews/connected-code-graph-p3-d-impl.md` and Pass 8 to 9 of
`docs/reviews/connected-code-graph-p3.md` (the plan); the D5 gate in `docs/test-reports/connected-code-graph-p3-d-report.md` (plan
`docs/test-plans/connected-code-graph-p3-d.md`, TP-D01..D19).

**Delivered (commits):**

- **D1 `34bc11b5`, the delta model.** A change delta in overlay graphs only (`RemovedPoint`, `WAS_CONSUMED_BY`, `dynamicOnly`; `ccg/delta.py`).
- **D-8 `16c8de7e`.** The head side of a patch preview takes its repository head from the commit it is built at (closes the C6b D-8).
- **D2a `79e24e1a`, the answer contract.** The `review` use case, answer schema 1.4, V21 section check, V22, `showExisting`, `existingCount`.
- **D4a `62302d4f`, the patch recipe.** `cpg/clients/ccg-patch.sh`: the working state against one base, a temporary index and object directory, the
  user's index untouched.
- **D2b `2c212929`, the review engine.** Four wiring reads (the recipe replay live-verified), the `existing`/`new` split, `ask_change` lift for test
  use cases with an overlay.
- **D3 `46f566f5`, front and renderer.** A plain-language review returns the typed `not-built` with the preview pointer; the model route emits
  `test-map` and `tests-for-change`; the review renderer (Markdown and text), MCP and CLI help.
- **`d2be2f8e`, CLI patch bytes.** `--patch` reads keep the patch's CR/LF bytes (file and stdin), so a request carrying that text matches the
  preview's digest.
- **D4b `6c537239`, AC-8 harness.** It drives `ask --overlay` over a provisioned overlay (control: an absent overlay is `preview-expired`) and the
  model-route prose rows; `driveExpect` in the verdict; a pin test that a preview build reaches `build_units`.
- **D4 `b85a0df7`, `7f34899d`, the `teco` seam.** `claude/teco/teco.md` and `skills/cpg-analysis/SKILL.md`: the patch recipe, the structured review
  request, the answer-reading rules, the own-work-only residual; `--format markdown` for a saved review.
- **Follow-ups `9f0a1cc1`.** `--fail-on` refused for a review (and nothing on stdout when a typed error follows), an MCP `ask` refuses a top-level
  `overlay` (the C2 O-1), a singular counts line.
- **README `7d238ff6`** (`cpg/README.md`: review use case, test use cases with an overlay, ccg-patch.sh, review engine, own-work-only limit, AC-8
  additions) and **D5 fixes `33a450f4`** (D5-1, D5-2 below).

**The snapshot id moved twice, at D1 and at D-8.** `ccg/assemble/rows.py` and `ccg/store/ddl_v1.cypher` are in `ASSEMBLY_CODE`, so the code hash, an
input of `contentSnapshotId`, changed; no test, fixture or document holds a literal id (cross-unit review, check 3). Consequence, as at the T1
move: the dev-gold probe refuses a different code state, which is the AC-5 re-run's cost, not new.

**The gates, majors only.** D1 (`analyst`) and its graph review (`graph-dba`): approve with suggestions, no major. D2a: approve with suggestions;
F1 `existing` is not recoverable from a review's `recipe.queries`, a plan sentence stronger than the code (D2b must carry it). D4a: Pass 1 needs
changes (F1 blocker: a user's `color.ui=always` corrupts the patch; F2 `diff.submodule=log` and other output-shape config; F3 the UTF-8 gate looser
than the CLI's; F4 the cleanup trap untested); Pass 2 approve with suggestions. D2b: approve with suggestions; F1 a patch preview reports
runtime-tested code as newly untested; F2 the link status and reason of a `bound` wiring row pinned by no test. D3: approve with suggestions; F1 the
stale-run caveat tells a measured function it was "not measured"; F2 `stillWired` not pinned to the right row; F3 the plan-named prompt change
untested. D4b: approve with suggestions; F1 the new `expect` verdicts never reach `report.json`; F2 the two prose rows can fail or be vacuous
unnoticed. D4: Pass 1 needs changes (M1 the `ask` step's `change` anchor was elided, the part a delegate cannot guess); Pass 2 needs changes (N1
`newline=""` made the ask patch differ from the preview's patch for a CR); Pass 3 approve with suggestions. Plan Pass 8 needs changes (P8-1
`review_wiring_head` finds nothing for a removed provider; P8-2 the embedded-literal helper does not exist and the engine refuses literals), Pass 9
approve with suggestions. Cross-unit review (`-d-impl`): approve with suggestions; F1 `ask --fail-on` accepts a review and judges only its impact
items; F2 a top-level MCP `overlay` is silently ignored; F3 the items "carried to P5" were in no backlog; F4 `cpg/README.md` stated things Part D made
false; F1, F2 and F7 closed by `9f0a1cc1` and `7f34899d`, F3 and F4 by `7e24d694` and `7d238ff6`.

**D5 QA verdicts, as the report states them** (commit measured `7f34899d`; fixture system `cpg/fixtures/system1`, four scratch repositories, a
throwaway store; no full-size preview built): **AC-13 met in part. AC-10 met on a fixture system, recipe executed as written (not on this repository
at full size). AC-11 met in part:** the structured review saved as Markdown met, the plain-language review typed `not-built` met, the test-map free
prose (TP-032) partial. **AC-8 narrowed PASS** (exit 0, `selfTest == []`), with its bounds: no preview build in the window, the provisioned overlay
is head-only, the pin covers `build_preview` not `Client.preview_create`'s default builder. Offline baseline 1652 passed in 40.9 s (the review
counted 1648 at its commit); the live suites 19 passed, 1 failed at the gate (D5-1); mutation `entry_ids[:1]` killed offline, invisible to a live
two-entry review.

**AC-13 narrowings, pending stakeholder confirmation:** (1) no security finding (the review states it was not analysed); (2) `existing` holds test
impact only; (3) four contract kinds (http endpoint, MCP tool, data label/table, env key; topic and library signature carried to P2).

**D5 defects, fixed in `33a450f4`:** D5-1, a stale live test (`Client` built without `manifest` and `repo_root`), repaired; D5-2, a review of a patch
against a gone overlay answered `base-not-built`, now `preview-expired`; a live three-entry wiring case kills the `entry_ids[:1]` mutant. Residual of
D5-2 and observations O-1 to O-4: `docs/BACKLOG.md`.

**Stakeholder decisions of 2026-12-19** (decision log, `docs/requirements/connected-code-graph.md`): the review is met in P3 by the structured
request (`ask` with a `change` anchor and `--overlay`) saved as Markdown; a plain-language question for a change review returns the typed
`not-built`, the front's branch/base/head/patch input carried to P5; previews are the operator's own un-merged work only (own-work-only, residual
documented, not enforced in code); AC-8 is re-run with the narrower claim and a pinning test, a witnessed preview build carried to P5; AC-14 met in
part (D-9, recorded with increment C).

**Carried, not closed (`docs/BACKLOG.md` C-1001):** the D5 observations O-1, O-3, O-4, the D5-2 residual and the `report.json` naming gap (O-2);
no full-size review run and no review over a merged coverage run; the head-only provisioned overlay and the witnessed preview build (AC-8); the
front's input for a branch, base, head and overlay; the 200-test cap lift, out-of-process coverage and the raise-injection re-run; real-size
`used_memory` for a preview; the not-enforced own-work-only limit. The P3 close (freeze, living-document compaction by the human, work-item IDs)
follows.

## 2026-12-19 — C-1001 P3 increment C (test map, `tests-reach-v1`) delivered; D-1..D-8 closed at the C6b re-gate, AC-14 met in part (D-9, stakeholder decision), AC-11 test-map half partial

Increment C of `docs/plans/connected-code-graph-p3.md` §4.3, plus the rework plan `docs/plans/connected-code-graph-p3-test-map-rework.md`
(units T0 to T9); units, gates and agent ids in `docs/plans/connected-code-graph-p3-coordination.md`; the implementation review in
`docs/reviews/connected-code-graph-p3-c-impl.md` (Pass 1 to 4, last verdict: approve with suggestions); the gates in
`docs/test-reports/connected-code-graph-p3-c-report.md` (C6) and `docs/test-reports/connected-code-graph-p3-c2-report.md` (C6b, T8,
with the kind-matrix addendum); plan `docs/test-plans/connected-code-graph-p3-c.md`.

**Delivered:**

- **Test facts and coverage (C1 to C5a).** Test classification (`packs/test-frameworks/`, `Test`/`testKind`, TypeScript test facts), the
  `coverage.py` importer (`RAN` edges, `CoverageRun`, a run at another commit listed `stale` and merged into nothing), the coverage script
  `run_coverage.sh` (three suites), and `changeCount` (distinct commits among blamed lines in the 90 days before the built commit; Python and
  JavaScript only).
- **The test-map operators (C5b).** `tests-for-change` and `test-map` through the CLI, MCP and the plain-language front, on recipe
  `tests-reach-v1`: reverse call-reach, `confirmed`/`possible` tests, runtime and static halves with their disagreements, untested code ranked
  by a score with the reasons. A test map of a preview (an overlay) is a typed `not-built` in this phase.
- **The rework after the C6 gate (T0 to T9).** Runtime data scoped to what a run measured (`measuredRoots`, `testMap.unmeasuredAnchors`);
  `possible` tests capped at 200, ranked by distance (`TESTS_POSSIBLE_MAX`), `confirmed` never capped, the cut disclosed
  (`possibleTestsCap`, `possibleTestsNotListed`, `nearestUnlistedDistance`); a manifest `coverage:` key as a list; `CCG_MANIFEST`,
  `CCG_WORK_ROOT`, `CCG_REPO_ROOT` (and flags) honoured by `ask`, `resolve`, `refresh` and `preview`, an empty value a `bad-request`;
  preview and refresh check every coverage file before any scratch repository or build and read it from the live checkout; JSX component
  tags as `possible` name-matched call sites (normalizer 0.8, read from the Babel AST); the planted AC-14 world with hand-derived expected
  sets, written before the code.
- **D-8 fix (`16c8de7e`).** The head side of a patch preview takes its repository head from the commit it is built at, so a run at the base
  commit is `stale` there; `docs/reviews/connected-code-graph-p3-c-impl.md` Pass 4 approved it with two minors, both fixed.

**The gates.** C6 (`qa-engineer`, 2026-12-18/19, commit `6551ff1c`) was partial and found D-1 to D-7: a test that reaches a function only by
rendering a component was missing (D-1); runtime data was per repository, so unmeasured code read `static-only` (D-2); the `possible` set was
7437 tests for several anchors and one ask 3.09 MB (D-3); a live EXPLAIN test was red (D-4); a preview of a system with a `coverage` key
failed after 2078 s (D-5); the manifest took one report per repository while the script wrote three (D-6); a file-level anchor was not
askable (D-7). The stakeholder approved the 200 cap, disclosed (2026-12-19). The implementation review of T1 to T7 returned needs changes
(R1 a false "the recipe lists them" sentence, R2 an empty override selected the live defaults, R3 `check_coverage_files` refused less than
its docstring), all fixed and re-checked in Pass 3. The C6b re-gate (T8, commit `8d1767cc`) closed **D-1 to D-7**: the largest
answer is 196,343 bytes (C6: 3.09 MB) with the cap disclosed; `ConfigSource.get` lists 268 `confirmed` tests, equal to the store's `RAN`
truth, 0 missing, 0 extra; `static-only` of `write_in_home` fell from 50 of 58 to 7 of 58, with 44 `runtimeData: false`; the live set passed
(88); a real preview built (1,984 s) and answered; the three runs loaded as one manifest list; the file-level anchor answers; the rendering
test of D-1 is listed `possible`. It opened **D-8** (fixed `16c8de7e`, above) and **D-9** (open, below). Measured seconds as the report
states them: `run_coverage.sh` 267 s; refresh 2,151 s (build 1,035.6, resolve 330.1, link 556.1, assemble 15.7, load 12.1; peak RSS 1.79 GB
by `/usr/bin/time`); preview 1,984 s; one ask 0.3 to 15 s.

**AC verdicts as the report states them.** AC-14: partial, not closable by the report; the decision log of 2026-12-19 records it **met in
part** (D-9). AC-11 test-map half: partial (parser forms, three clients and Markdown pass; the free-prose route is Part D's). The AC-14
raise-injection recall sample, TP-123, **failed**: 87 of 1,024 truth tests missing (8.5 %), 12 of 20 functions complete (D-9). TP-122
(a planted TypeScript or shell anchor above 200 `possible` tests), the planted live row and TP-032 were not run. TP-124, the kind confusion
matrix, was scored after the report by `teco` (addendum): 50 sampled tests, all system-labelled `unit`; the blind labeller agreed on 39 of 50
(0.78), 39 of 47 with three non-tests set aside (0.83); the 8 disagreements are tests that cross a socket or process boundary; the sample
cannot score `integration` or `e2e` precision, and the plan's own tolerance decides the row, not judged here.

**D-9 and the stakeholder decision (2026-12-19).** Tests that run out of process are not measured by coverage and the 200 cap hides some
`possible` tests; the answer did not say so. "None missing with data merged" is **not claimed**: the renderer carries a sentence that
untested is unproven where tests run out of process, and a head test map on a patch preview is "not measured"; P3 does not design
out-of-process coverage measurement (`docs/requirements/connected-code-graph.md`, decision log).

**Carried, not closed (`docs/BACKLOG.md` C-1001):** the lift-the-cap request flag and a way to list the cut tests, out-of-process coverage
and the raise-injection re-run; a real-size `used_memory` and build-seconds measurement for preview and refresh; the review minors R5 to R7;
O-1 (an MCP top-level `overlay` argument is silently ignored) and O-2 (helper functions in a test file are listed as tests).

`cpg/README.md` carries the test-map, coverage, override and cap rows.

## 2026-12-18 — C-1001 P3 increment A (code to data) delivered; the AC-5 data gate recorded NO-GO, AC-5 data not closed

Increment A of `docs/plans/connected-code-graph-p3.md`; units, gates and agent ids in
`docs/plans/connected-code-graph-p3-coordination.md`; the gate run in `docs/test-reports/connected-code-graph-p3-a-report.md`
(Stage 2b sections); the implementation review in `docs/reviews/connected-code-graph-p3-a-impl.md`.

**Delivered:**

- **Data in the graph.** Query text is read from Python, shell (including heredocs and `execute_command`) and SQL sites
  (`cpg/ccg/embedded.py`, packs `graph-clients`, `graph-clients-shell`, `python-env`, the SQL pack); `SchemaEntry` nodes and
  `DEFINED_BY` edges from `.sql` and query-site `CREATE`; environment `WRITES`; unreadable query text is a `data:unresolved`
  point, grouped as `runtime-built-access`. The walk gained data rows (algorithm 1.4, answer schema 1.3) and the anchors
  `label X`, `relationship X`, `table x`, `env X`. `DEFINED_BY` is stored, not walked.
- **Dev set and key.** 90 dev items and a held-out key of 93 items over 15 names (`cpg/eval/dev/ac5-data.jsonl`,
  `cpg/eval/heldout-manifest-p3.json`); the data-stratum scorer `cpg/eval/tools/data_score.py` (`ask`/`export`/`score`).
- **Flow-dependent demotion (algorithm 1.5, A8).** A data chain through a call site that reads one name and writes another
  is `possible` with the reason `flow-dependent`, because python flow is unavailable: 559 confirmed items at distance 2
  became possible (confirmed 208, all at distance 1). The scorer refuses an answer asked under another walk version.
  The rule covers the `READS <-` then `WRITES ->` join only; a symbol-anchored `CALLS <-`/`VIA <-` arrival is not demoted
  (pinned by `tests/test_engine_data_walk.py`; `docs/reviews/connected-code-graph-p3-a8-flow-impl.md`).
- **Scorer `--waive`.** `score --waive noise=<ref>:<num>/<den>:<labels sha256>` records a stakeholder waiver of the census-noise
  gate as `GO-WAIVED` on a dev score; procedural, never with `--gate-run` (`docs/reviews/connected-code-graph-p3-a8-waiver.md`).
- **Join-isolation spike, unwired.** `cpg/spikes/join-isolation/` keeps the scanner that would stop a read and a write joined
  across unlinked query segments; measured at 756/177 = 4.271 against the limit 4 and not adopted
  (`docs/plans/connected-code-graph-p3-a8-join.md`); analyst finding F8 open (pinned `xfail`), F9 open.
- **Dry-run fixes before the run.** Rule D (a string constant passed as `-c` to a Python interpreter launch), lifting
  fixes A and B, `groupSeeds`/`setFunctions` in the scorer, the sweep exception list at 70 entries
  (`docs/plans/connected-code-graph-p3-a8-diagnosis.md`).

**The held-out run (2026-12-18, HEAD `4d19b179`, one `ask --gate-run`, no `--waive`): NO-GO.** The dev dry run was re-made as
`GO-WAIVED` (run 4: recall 90/90, confirmed precision 207/208 = 0.995, census noise 771/177 = 4.356 waived by the stakeholder,
limit stays 4). Held-out figures, as the report states them:

| Threshold | Figure | Result |
|---|---|---|
| Every item listed | 91/93 | not met |
| Confirmed precision at least 0.95 | 141/227 = 0.621 | not met |
| Census wrong-possible per real at most 4 | 475/138 = 3.442 (bootstrap 2.24 to 4.42; probably overstated) | under 4 as scored |
| Group-only `20*g <= n` | g = 2, n = 93 | met |

Both misses are one cause class: a query-text constant imported from another module and passed to a pass-through helper, so no
`READS` edge reaches the caller; no engine rule covers it and no dev item has the shape. The confirmed-precision miss is the
export: the key writer's export left out every `docs/` directory, so the labeller could not read 115 held-out `docs/` rows
and they counted wrong (confirmed `docs/` rows 0/85; census 83/83, tests 58/59). **Secondary, not the gate:** with the
`docs/` rows relabelled by a fresh labeller, confirmed precision is 224/227 = 0.987 (Wilson 0.962 to 0.995). The held-out list
is spent; no fix-and-rerun inside P3. **AC-5 data is not closed.** Re-run at P5 on unused names:
`docs/BACKLOG.md` C-1001.

`cpg/README.md` carries the walk, scorer and spike lines.

## 2026-12-18 — C-1001 P3 increment B (change preview) delivered; B6 gate passed (AC-19, AC-17 branch, AC-9a), AC-17 "without naming a component" ruling open

Increment B of `docs/plans/connected-code-graph-p3.md` §4.2; units, gates and agent ids in
`docs/plans/connected-code-graph-p3-coordination.md`; the implementation review in `docs/reviews/connected-code-graph-p3-b-impl.md`
(verdict at Pass 3: approve with suggestions); the gate run in `docs/test-reports/connected-code-graph-p3-b-report.md`
(plan `docs/test-plans/connected-code-graph-p3-b.md`).

**Delivered:**

- **Change anchors (B1).** A change given as a range, a patch or a branch (`mergeBase`) maps to changed, new and deleted
  symbols and is answered on the live snapshot; a snapshot that is not at the base is refused as `base-not-built`
  (`cpg/ccg/change.py`, `cpg/ccg/engine/anchors.py`; patches are applied to a scratch commit by `cpg/ccg/gitscratch.py`,
  security-reviewed in `docs/reviews/connected-code-graph-p3-b3a-security.md`).
- **Shared build pipeline (B2).** `assemble` and `assemble_and_load` extracted from refresh into `cpg/ccg/pipeline.py`, no
  behaviour change.
- **Preview (B3b, B4, B7, B9, B10).** `preview create|drop` in the CLI and the MCP `preview` tool build an overlay of a
  change as two graphs (head key and `<ID>-base`) beside the live graph, which is never written; `ask`, `resolve` and
  `raw_query` take `overlay`. A change ask on a preview is answered from both graphs and prints the answer with the change
  report (`anchors`, `deleted`, `new`, `added`, `notMapped`, `preview`); the recipe names `overlay` and `baseOverlay`
  (answer schema label stays 1.3; Part D owns 1.4). At most `policy.previewCap` previews (default 2) per system, the least
  recently used retired, so the cap bounds four graphs. A patch preview is held by its patch digest, and a create in the
  other change form (range versus patch) replaces the preview instead of returning it as current (D-1, `074f2c1d`).
- **Refresh triggers (B5, B8).** Four triggers, `schedule`, `ci`, `staleness` and `demand`, through `refresh --trigger` and
  `--if-stale`; `infra/ccg-refresh-{common,cron,ci}.sh` (not installed; they refuse any store but `127.0.0.1:6390`);
  staleness is read from the live graph; one refresh per system at a time, a second is the typed `refresh-running`, exit 75.
- **Review fixes before the gate.** The B6 review found one blocker (B-1: AC-19 was answerable by no built path) and seven
  majors; the fixes B7 to B10 closed them and the same analyst's Pass 3 closed N-1 to N-4.

**The B6 gate** (`qa-engineer`, 2026-12-18, a throwaway store, real CLI and MCP over a three-repository fixture build): all
four gate rows pass, 0 blockers. AC-19: a planted `fx-svc` change with the live snapshot at another commit lists 11 of 11
expected items in `fx-web` and `fx-job` for range, patch and branch, over the CLI and the MCP, with the live graph's counts
(1416 nodes, 2151 edges) and snapshot id unchanged. AC-17 branch: answered from the repository and two branches, with and
without a preview. AC-9a: the four triggers each start a refresh and say so in the report; a concurrent refresh is refused
with exit 75 through the CLI, both scripts and the MCP. Build time of the first range preview 38.077 s (37.7 to 59.1 s across
runs, cause not investigated); `used_memory` 7271256 live only, 15685688 with one preview, 23975056 with two. Both live preview
test files passed on the gate's store (8 and 5 tests). The full offline suite on the final tree, from `cpg/`: 19708 passed,
4 red (three known `test_no_network` failures from llm-gateway's `brokertransport.py`; one error-class table that lacked
`RefreshRunning`, fixed and committed).

**Carried, not closed:**

- **AC-17 "without naming a component".** A change anchor requires `repo`; whether that counts as naming a component is the
  requirement owner's ruling: `docs/BACKLOG.md` C-1001.
- **Fixture scale only.** The memory and seconds figures above are fixture-scale; the gate did not run the real-size system
  (about 30 minutes a build, per the report) and the report recommends one scheduled run if the figure gates the cap. No
  backlog item carries it.
- **D-2 accepted.** The scripts accept store port 6390 only; the gate could run them only from a modified copy.

`cpg/README.md` carries the preview, change-ask, refresh-trigger and infra lines.

## 2026-12-17 — C-1001 technical debt cleared after the P1 close ✅

Ledger rows TD-1 to TD-4 of `docs/plans/connected-code-graph-coordination.md`.

- **Red tests** attributed and fixed: test and harness defects, path-dependent tests and stale expectations; no product
  defect found. The live DDL test no longer targets the shared store
  (`docs/test-reports/connected-code-graph-td-red-tests-report.md`, `docs/reviews/connected-code-graph-td-red-tests.md`).
  The 3 `test_no_network.py` failures remain (llm-gateway's).
- **`refresh`** (P5-1): a failure after the swap rename now says the live graph has been, or may have been, replaced and
  to run `refresh` again, as `refresh-failed` or `store-auth`. The defect was the report, not a stranded store: a
  following refresh already succeeded (`docs/reviews/connected-code-graph-td-refresh.md`).
- **Oracle runner:** tests pin the per-phase fence and the 16390 exclusion; record `ccg-oracle-v5`
  (`docs/reviews/connected-code-graph-td-oracle.md`).
- **`joern-cpg` skill:** the `test-stamp-wiring.sh` parse error (a grammar limit; output unchanged) and a note that the
  `ccg` extractor reuses the `joern-parse` step only.

## 2026-12-16 — C-1001 P1 close-out unit delivered, AC-5 closed not met at P1 ✅

The P1 close-out unit (plan `docs/plans/connected-code-graph-p1-closeout.md`; coordinated in
`docs/plans/connected-code-graph-coordination.md`, entries 2026-11-24 to 2026-12-16) is delivered. **Per-AC status after it
is the 16-row table in `docs/test-reports/connected-code-graph-p1-closure-report.md` §8.1** (5 closed: AC-1, AC-10, AC-11,
AC-18, AC-21; 8 closed for a stated sub-scope; 3 not closed: AC-4, AC-5, AC-24); the whole-close review is
`docs/reviews/connected-code-graph-p1-closeout-impl.md` (approve with suggestions, majors applied). Not restated here.

**Delivered:**

- **CO-1** dev probe and scope ruling (`docs/test-reports/connected-code-graph-p1-closeout-co1-report.md`); **CO-2/CO-2a/CO-2b/CO-2c**
  scripts resolver and its tiers; **CO-3** the shell and Markdown URL source (DEF-1) and the mention bound (algorithm 1.3,
  noise fix option A, `docs/reviews/connected-code-graph-p1-noise-fix-impl.md`).
- **CO-5** gate-harness minors and the harness pin; **CO-6a** the S1 noise-bar record; **CO-6b** the pre-registration
  records `ac5-gate-1` to `ac5-gate-1-r4`; **CO-6c** the gated-strata reconciliation (http, mcp, scripts gated; wiring and
  flow withheld).
- **CO-8** `raw_query` memory cap `QUERY_MEM_CAPACITY` (`docs/reviews/connected-code-graph-p1-closeout-co8-security.md`;
  not a hard limit).
- **CO-9** the dev rehearsals and the held-out AC-5 gate run once at R4: verdict `fail` (pooled 101 of 110 scored; http
  26/26, mcp 30/30, scripts 45/54), `docs/test-reports/connected-code-graph-p1-gate-run-r4-report.md`, freeze-check
  `docs/test-reports/connected-code-graph-p1-freeze-check-r4-report.md`, rehearsal
  `docs/test-reports/connected-code-graph-p1-gate-rehearsal-co9-r4-report.md`.
- **CO-10** the AC-8 real-component run (`docs/test-reports/connected-code-graph-p1-ac8-real-report.md`, reviews
  `docs/reviews/connected-code-graph-p1-closeout-co10.md` and `-co10-security.md`).
- **CO-12** the AC-10 observation with a stand-in model, "met with flagged unobserved" (six behaviours unobserved;
  `docs/test-reports/connected-code-graph-p1-ac10-observation-report.md`, `docs/reviews/connected-code-graph-p1-closeout-co12.md`).
- The two P1-caused red tests and the `.env` config-extractor red were fixed (closure report §2).

**Not delivered:** CO-4 (wiring) was removed from the plan; CO-7 (oracle fence test) was not triggered; **CO-11** (AC-24
retry) is deferred past P3.

**Stakeholder decisions** (decision log of `docs/requirements/connected-code-graph.md`, 2026-12-15 and 2026-12-16): AC-5
closes "not met at P1" and carries to P2, the re-gate on a new blind list being a P2 obligation; CO-11 deferred past P3;
AC-1 flip to closed and AC-10 "met with flagged unobserved" confirmed; the any-distance hit reading accepted and the
depth-bound 5-versus-0 left unreconciled; "unchanged" rows accepted on pre-1.3 live evidence, the P1-42 driver and P1T-19
re-run at the start of P2; the wiring halves of AC-2 and AC-4 go to P2; Q-E carried to P2 with AC-8; the R4 miss-triage
document stays uncommitted until P2. The AC-2, AC-4 and AC-5 wording was edited to match. Open work: `docs/BACKLOG.md` C-1001.

## 2026-11-24 — C-1001 P1 close: impact and depends-on over the local store, every client; the open ACs are carried ✅

Phase P1 of the connected code graph (plan index `docs/plans/connected-code-graph-p1.md`, sub-plans
`-p1-extraction.md`, `-p1-linking.md`, `-p1-answers.md`, `-p1-gates.md`; coordinated in
`docs/plans/connected-code-graph-coordination.md`) is delivered in five waves (the entries just below). **Which ACs
closed, for what scope, and which did not, with the closing step and evidence file for each, is the AC-closure table in
`docs/test-reports/connected-code-graph-p1-closure-report.md` (§2 verdict, §4 per AC, §5 items contradicting the AC
text); the later runs that table cites are `docs/test-reports/connected-code-graph-p1-closing-items-report.md` (P1T-19,
P1T-20, P1T-38) and `docs/test-reports/connected-code-graph-p1-ac8-report.md` (P1-40 part 1).** Not restated here.
The whole-phase `analyst` review is `docs/reviews/connected-code-graph-p1-impl.md` (first verdict: needs changes; its
findings are folded into this entry and the other close documents). The work P1 did not close is a **P1 close-out unit
scheduled before P3** (stakeholder decision on review Q1): scripts and wiring linking, the held-out AC-5 gate, the AC-8
real-component run and the AC-24 retry. Open work: `docs/BACKLOG.md` C-1001. The close-out unit was delivered: see the 2026-12-16 entry above.

**Stakeholder decisions** (all from the ledger, `docs/plans/connected-code-graph-coordination.md`):

- **Q1 = C** (egress): git-remote fetch deferred, the proxy is a detector; **Q-E** (how AC-8 closes without the fetch
  path) is unanswered (`docs/plans/connected-code-graph-p1.md` §6, §10).
- **V-both ships** (2026-11-19): the default walk answers with a flow notice because python flow is unavailable
  (`docs/plans/connected-code-graph-p1-flow-fallback-result-ml.md`); FR-8 is not met for flag-false flow, accepted.
- **Q-AC6 B'** (2026-11-20): PM-3 = Markdown list item, floor 3 kept; EX-1 = a Markdown mention bound through a second
  `.mcp.example.json` URL entry, floor 2 kept. **AC-6 two instances** accepted at P1 for example config (2026-11-23).
- **Q-DYN B** (2026-11-21): dynamic import (`library_api`) is not met at P1 (AC6-DYN-1..3, TW-1 to P2, generality).
- **AC-24 not met** for the local model (2026-11-22), carried and retried in the close-out unit: see the AC-24 row of the closure report.
- **Narrow the gate to http+mcp** (2026-11-23), then **defer the held-out AC-5 gate to the close-out unit** (2026-11-23): P1-37 not run,
  P1-43 does not apply, the held-out list is unspent; scripts and wiring are "not delivered at P1" (RCA
  `docs/reviews/connected-code-graph-p1-gate-zero-hit-rca.md`).
- **AC-8 carry** (2026-11-24): P1-40's real-component run goes to the close-out unit (the component image and an
  in-scenario local-model path do not exist), with Q-E; P1 records the harness live-tested, `test_ac8.sh` 72 passed, 0 failed with the
  authorised host probes (`docs/test-reports/connected-code-graph-p1-ac8-report.md` §1).
- **AC-10 closes on review**, flagged "behaviour unobserved" (2026-11-23, Q-4). **AC-18 reading:** "file and line at each
  step" excludes contract-point hops (2026-11-23). **AC-1 sub-scope** (2026-11-24): closed for a stated sub-scope,
  DEF-1 carried (`docs/test-reports/connected-code-graph-p1-closing-items-report.md` §3.3, §6).
- The 40-item spot-check redo went to an AI reviewer on the `fable` model, and item 26's key-error was accepted as the
  AI's call (2026-11-22).

**Disclosures** (ledger entries of the dates shown; the figures are the cited file's):

- **Custodian role.** The coordinator, not the human owner, held the P1-34 flow-draw custodian role (user-authorised,
  2026-11-21); no anchor or held-out value was read or printed.
- **S36 redo and key-error were AI-only.** The 40-item EP §7.3 redo took about 4 minutes on the `fable` model, 39 correct
  and 1 incorrect (`docs/test-reports/connected-code-graph-p1-s36-redo-report.md`); three `doubt:` items (1, 9, 37) stay
  as marked, and a stricter reading gives 4 of 40, which would fire the escalation trigger. No human confirmed any item
  or the key-error (EP §12.1 asks the stakeholder to confirm each key-error).
- **AC-24 prompt revised and dev2 shape.** The prompt was revised after the first dev check failed; dev2
  (`cpg/eval/dev/ac24-r2.jsonl`) has no `two-use-cases` item, and its contract-point split is 2 en + 4 pt
  (`docs/test-reports/connected-code-graph-p1-ac24-dev2-report.md`, ledger 2026-11-22).
- **Oracle capture limits** (`docs/reviews/connected-code-graph-p1-47-impl.md`): no `mcp_tool` oracle edge exists at P1;
  SPA edges are at file grain; `salesperson/tests/e2e` was not run; `/order/advance` is one key for three transitions; the
  second `/session` join was not driven (the S10 defect). The noise bar and the AC-5 per-kind breakdown inherit them.
- **P1-34 flow decision** (`cpg/eval/decisions/ccg-p1-flow-python-v2-decision.json`): the labellers worked from the
  sample's source text alone, the entry value had zero margin, and the two adjudicators (120 of 120 agreed) are one model
  family.
- **AC-8 host probes.** `test_ac8.sh`'s host-address and `.invalid` probes were authorised by the user (after "no, later",
  "sorry, actually i want to run"), and the user confirmed that reading on 2026-11-24.
- **A denied `ls`.** The dev2 custodian's `ls` of the held-out custodian directory was denied by the classifier
  (ledger 2026-11-21); no held-out content was read.
- **`raw_query` memory limit (a documented P1 limit, stakeholder decision 2026-11-19).** A raw query can exhaust instance
  memory and drop the no-persistence snapshot (graphs, ACL users and runtime config; recovery is `ccg-falkordb.sh up`,
  `create_users`, then `refresh`): `GRAPH.RO_QUERY` is not gated by `maxmemory`, only the 2g container cap
  bounds it, and `QUERY_MEM_CAPACITY` exists but is off; per-user limits are P4 (FR-24)
  (`docs/plans/connected-code-graph-p1-raw-query-memory-graph.md`). This is not a safety claim.
- **Suite state.** The full default suite on the committed tree (ledger 2026-11-24): 9 failed, 17330 passed, 10 skipped,
  531 deselected, 1 xfailed. Two reds are **P1's own** and are being fixed: `test_p1_11b_*` (P1-27 added the `ccg` entry
  with a `bash -c` launcher to `.mcp.json`) and the package-data-glob test (P1-26's interpreter prompt and grammar files
  have no `pyproject.toml` glob, so a non-editable install would ship without them). Not P1's: the `test_units` golden.
  Not traced: the `test_ac8_lib` signal flake, the leaf-harness survivor-tell, `test_scip_parse` x4 (did not reproduce
  in isolation) (`docs/reviews/connected-code-graph-p1-impl.md` M1). The falkor-chat `test_queries.sh` §14.8 failure is
  not P1's (`docs/reviews/connected-code-graph-p1-47-impl.md` m3). The throwaway `ccg-falkordb-tw-16390` is still up; its
  teardown needs the user's `--yes`.

**Spike dispositions (index D7).** `cpg/spikes/vertical-slice/` is frozen, not deleted: 60 tracked hits in 39 files at the spike report's commit 62d3ca48 (63 in 41 files now, since the close documents themselves mention the frozen directory) were
ruled one by one in `docs/test-reports/connected-code-graph-p1-spike-dispositions-report.md`; the directory carries a
`FROZEN` README and `cpg/README.md` marks it. Deletion is a backlog item (C-1001).

**Other documentation updated at this close:** `cpg/README.md` (Layout, Setup extras, Tests markers, a "Running a build
and an answer" section, the frozen marker) and the `cpg/` bullet of root `AGENTS.md`. Left to their owners: the
rule-pack spec rows, `skills/joern-cpg`/`skills/cpg-analysis`, the archive flips and the whole-component `cpg/` live spec
(owed at the feature close after P2), all listed in `docs/plans/connected-code-graph-p1.md` §11. The README does not list
`ccg/gateway/`, `holderclient.py` or the `../llm-gateway` install step: they belong to the llm-gateway feature's own
close. Requirements follow-ups for `tico` (non-blocking): Q-ENV and the P1-34 fresh draw are not yet in the requirements
decision log.

## 2026-11-24 — C-1001 P1 wave W4: egress, gates, flow re-measure, smoke, noise, oracle, exit runs ✅

The egress broker core (P1-29) and the AC-8 part 1 harness (P1-31) landed first (`docs/reviews/connected-code-graph-p1-29.md`,
`-31.md`; security advisories `-29-security.md`, `-31-security.md`); the dedicated `ccg-falkordb` script and its
throwaway mode are P1-48. **Flow re-measure (P1-34):** python flow is **not** available at P1 (`FALSE:measured`): decision
cell 296/334 = 0.8862, Wilson 95% [0.8477, 0.9160], rule not met, no registry flip
(`cpg/eval/decisions/ccg-p1-flow-python-v2-decision.json`; `docs/reviews/connected-code-graph-p1-34-impl.md`;
`cpg/ccg/registry/flow-availability.yaml`). **AC-24 smoke (P1-35):** harness delivered, dev results recorded, the local
model target not met (`docs/reviews/connected-code-graph-p1-35-impl.md`,
`docs/plans/connected-code-graph-p1-interpreter-design-fault.md`). **Noise export and oracle capture (P1-36, P1-47):**
`docs/reviews/connected-code-graph-p1-36-impl.md`, `-47-impl.md` (13 of 13 scripted steps, 18 app edges over 17 keys,
ledger 2026-11-21). **Gate harness (P1-32a/b):** verbs, `gate.py` and `gate_run.py`, gated at Pass 5, approve with
suggestions (`docs/reviews/connected-code-graph-p1-32b-impl.md`); the dress rehearsal was RED and was fixed by rounds E and
F (`docs/test-reports/connected-code-graph-p1-gate-rehearsal-report.md`). The gate itself was not run: the held-out AC-5
gate is deferred to the close-out unit (the P1 close entry above; held-out counts `docs/test-reports/connected-code-graph-p1-heldout-strata-counts-report.md`).
**Exit runs (P1-38, P1-40):** the closing items run (proving-system build 1335 of 1335 units fresh), `test_ac8.sh` 72
passed with the authorised host probes, and the spike dispositions are in the reports cited above.

## 2026-11-21 — C-1001 P1 wave W3: the answer engine and all four clients ✅

Reader and anchors, the walk with the V-both flow fallback, grouping, staleness and the answer builder (P1-21..23d, P1-39,
P1-45/45b: `docs/reviews/connected-code-graph-p1-21.md` through `-39d-impl.md`, `-45b-impl.md`); the grouped text and
Markdown renderers (P1-24/24b); the CLI, the MCP server (tools `ask`, `resolve`, `refresh`, `raw_query`), the raw leg and
the plain-language front (P1-25a/b, P1-26: `-25a-impl.md`, `-25b-impl.md`, `-26a-impl.md`); the `teco` v1 seam (P1-27,
`docs/reviews/connected-code-graph-p1-27-impl.md`). The AC-level driver over the fixture system is P1-42
(`docs/reviews/connected-code-graph-p1-42-impl.md`, approve with suggestions); its per-AC results are in the closure report
(AC-9, AC-11, AC-16, AC-17, AC-18, AC-21, AC-25 rows).

## 2026-11-21 — C-1001 P1 wave W2: pack runtime, linker, assembler, store, refresh, consumer packs ✅

The pack runtime (P1-16), the linker with binding chains (P1-17), the assembler (P1-18/18b), the store loader and ACL
users (P1-19/19b), refresh and staleness (P1-20), the build dispatch (P1-44/44a), and the consumer packs
`packs/shell-mcp-call/`, `packs/python-http-client/`, `packs/ts-mcp-client/` (P1-46, P1-49..52); the live-QA defects were
triaged into P1-53..57 (`docs/reviews/connected-code-graph-p1-51-53.md` through `-57-impl.md`). The fixture gate passed
81 of 81 P1 rows on the live tier, closed world 0 unplanted (`docs/test-reports/connected-code-graph-p1-report.md`,
"P1-41 dispatch C"). The proving-system build links 934 Links (http 376, mcp_tool 558; confirmed 104, possible 830) over
1335 fresh units (`docs/test-reports/connected-code-graph-p1-closing-items-report.md` §2). **Not delivered:** shell
exec/URL/script-hop facts and a shell URL source, so scripts and wiring link nothing (engine gap, the close-out unit's; RCA
`docs/reviews/connected-code-graph-p1-gate-zero-hit-rca.md`).

## 2026-11-20 — C-1001 P1 wave W1: extraction ✅

The manifest and unit discovery (P1-03), the Joern extractor port (P1-04) and the Python/TypeScript normalizer
(P1-05, with its 5c and 5d rounds and P1-50), the writer rules and `bindParts` (P1-07, P1-13/14), the projection fix
(P1-09), and the shell, configuration, Compose, `.mcp.json` and prompt/Markdown extractors (P1-10, P1-11/11b, P1-12);
indexer adoption is code-only (P1-15: the corpus measurement and the `ccg-p1-indexer-v1` record are not built; `cpg/README.md`).
Reviews: `docs/reviews/connected-code-graph-p1-03.md` through `-p1-15.md` (one per step; P1-05 also `-p1-05-5b.md`, `-p1-5c.md`).
Equivalence to the frozen slice is asserted by `cpg/tests/slice/` (marker `slice`; a skipped oracle is reported unrun,
index D9).

## 2026-11-10 — C-1001 P1 wave W0: specs and intake ✅

Package stubs, extras and the `slice` marker (P1-01), bundle-at-rest and the dedicated store script (P1-02, P1-48), and the
successor specs the builders needed: `docs/plans/connected-code-graph-bundle-spec5.md` (`bindParts`),
`-egress-spec4.md`, `-answer-spec2.md`, `-bundle-spec6.md`, plus the `-p1-ml.md` and `-p1-graph.md` notes (reviews
`docs/reviews/connected-code-graph-p1.md`, `-p1-01.md`, `-p1-02-48.md`).

## 2026-11-09 — C-1002: the contact-map pin survives a rebase ✅

`cpg/spikes/frontend-fitness/contact.json` now pins `derivedFromTree`, the git **tree** hash the derivation
read, in place of the commit-sha `derivedFrom`; `make_contact.check()` (`cpg/spikes/frontend-fitness/make_contact.py`)
re-derives from that tree and no longer has an ancestry guard. The whole tree is the right input set, since
`derive()` reads every committed artifact, the corpus universe and `sample/*-flow.jsonl`; a tree hash is
content-addressed, so a rebase that keeps the content leaves it valid, and a later commit still cannot move the
list. `check()` fails if the hash does not resolve to a tree object (a commit sha is refused) or if the file
differs from its re-derivation. A tree no commit references can still be garbage-collected, and the check then fails
loudly. Root cause and the rebase that triggered it: `docs/reviews/cpg-contact-derivedfrom-rca.md`.
`cpg/tests/test_contact.py` gained a same-tree-different-commit ("rebased") test and a changed-input test; five
deliberate breaks of `check()` (ignore the pin, skip the object check, accept commits, skip the comparison, restore the
ancestry guard) each turn a test red. `contact.json` was regenerated with the generator from the tree of `edb6adf1`;
the diff is the one pin line.

## 2026-11-06 — C-1001 P0 (9/9) close: contracts frozen, evidence gathered, P1 next (S50, S51) ✅

Phase P0 of the connected code graph (`docs/plans/connected-code-graph-p0-2.md`, coordinated in
`docs/plans/connected-code-graph-coordination.md`, requirements `docs/requirements/connected-code-graph.md`)
is delivered in eight groups (the entries just below). **S50** folded the P0
measurements into the proposal (`docs/plans/connected-code-graph.md` v3.4) and the plan (v1.6); the gate
(`docs/reviews/connected-code-graph-p0-impl.md`, Pass 9/9b) approved with suggestions and confirmed the ACL key
pattern `~ccg_<s> ~ccg_<s>__*` by a live planted test. P0's exit also required `-spec3` accepted (group 3).
The stakeholder reordered the remaining phases on 2026-11-01: P0, P1, P3, P4, P5, then P2 (optional,
last), then the Arduino slot; the feature stays open until P2 is built and AC-8 closes at P2 exit.

**The P0 disclosures** (post-result rule changes, process slips, reversible rulings, deviations) are in
`docs/test-reports/connected-code-graph-p0-ground-truth-report.md`, `## P0 disclosures`. The outcomes that matter:

- **No measured language passes the call-site recall screen on its decision stratum**, and Kotlin is
  unmeasured (Joern builds no CPG for it); the remedy per language (reference-indexer adoption or
  recognizer work) is in the fitness report (group 5).
- **`flowAvailable` is false for all six measured languages**, so P1 flow for Python and TypeScript is
  call-level until the projection is fixed (group 5).
- **Census completeness is below 0.95 for `mcp` (0.845) and `flow` (0.765)**; the pooled figure is 0.884
  (group 7).
- **Wiring's held-out set sits exactly at its floor of 8**: screened, not certified. Flow completeness
  0.765 is a lower bound: 15 KA-flow key lines failed validation (V1/V2), which led to EP v1.7.
- **Process slips and rule changes after results** (firewall slips in S57, S54 open items O1-O3, rules
  revised after results) are itemised in the report's disclosures, not repeated here.
- **The labels are AI-agent labels**, with a human check only on the 8 PT gold items; the 40 code
  entries of the spot-check were AI-verified, not human-checked (a deviation from stakeholder decision S36).

**Slip, disclosed:** during the S50 gate the reviewing `analyst` planted an ACL user and six keys on the
shared `falkordb-dev` (port 6379) instead of a scratch instance; the brief had not fenced live
writes. They were deleted and the instance was independently read back clean (no such user or keys);
its ACL log keeps nine denial entries from the test. The ACL finding stands (glob matching does not
depend on the instance); **P1's ACL test runs on `ccg-falkordb`**.

**Open:** C-1001 in `docs/BACKLOG.md` (P1 onward; the P1-bound obligations are
`docs/plans/connected-code-graph-p0-2.md` §15). Root `AGENTS.md`'s `cpg/` bullet gained one clause;
its full rewrite is a P1 item.

## 2026-11-06 — C-1001 P0 (7/9): fixtures and ground truth (S35–S55, S59) ✅

The synthetic multi-repo fixture system and the isolated ground-truth process that produced the AC-5
held-out set. Counts only: no held-out or key content is recorded in this file or in the repo's docs.
Records: `docs/test-plans/connected-code-graph-fixtures.md`, `docs/reviews/connected-code-graph-fixtures.md`
(and `-fixtures-trees`, `-fixtures-materializer`, `-fixtures-ml`), `docs/reviews/connected-code-graph-eval-kit-ml.md`,
`docs/reviews/connected-code-graph-p0-impl.md`, `docs/test-reports/connected-code-graph-p0-ground-truth-report.md`,
protocol `docs/plans/connected-code-graph-eval-protocol-ml.md` (v1.8) and
`docs/plans/connected-code-graph-eval-protocol2-ml.md` (v1.5).

- **Fixtures (S35–S39):** a plan of 132 planted rows (44 link rows, 21 gateable at P3) over four repos
  (`fx-svc`, `fx-web`, `fx-lib`, `fx-job`), a materializer with `cross.yaml` and a fixture-manifest
  schema (`cpg/tests/test_fixtures.py`, 73 tests at acceptance), and a Compose-binding decision
  (`docs/plans/connected-code-graph-p0-compose-binding.md`). Each repo's gate sent fixes back.
- **Isolation machinery (S52–S55):** headless agent definitions and a path guard
  (`cpg/eval/headless/`, 101 guard tests), a launcher (162 tests, 0 of 42 mutants surviving), and a
  rehearsal that **failed once** (the guard missed brace and backslash traversal in path-less
  globs) and passed after the fix. A real capture session (S55) recorded the CLI's output shapes.
- **Tools (S48, S49):** export, gold-strip and audit (230 tests); key matching, capture and split
  (508 tests). Both were gated by `analyst` with method rulings by `data-scientist`.
- **Sessions (S40–S44):** a kit pinned at one eval commit with 13 briefs; five strata (http, mcp,
  scripts, wiring, flow) written by two independent writer roles (KA, KB), a 48-question set (24 English,
  24 Portuguese) and two blind answer sessions. Every session was audited clean (0 schema failures, none
  voided).
- **Matching (S45):** 678 key lines (663 valid; the 15 invalid are all KA-flow) matched into 368 items, 420 after the second passes,
  419 after the S46 removal; extra passes ran for flow,
  http and mcp under the protocol's rule. Census completeness: http 1.000, mcp 0.845, scripts 0.976,
  wiring 0.994, flow 0.765, pooled 0.884; no near-miss pairs were found.
- **Spot-check (S46):** the 40 code entries were verified by `analyst` (47 of 48 sheet entries correct,
  one removed), not by a human; the stakeholder checked the 8 PT gold items, and the 8 EN gold
  items were checked by `analyst`.
- **Split (S47, S59):** union of 419 items, held-out set 258 items (159 of them counting items; flow contributes 0), reserve 35, leak check 0, AC-24
  30 held-out and 14 development; the development-contact list (S59) is 7 Python and 2 TS/JS files.

## 2026-11-05 — C-1001 P0 (5/9): frontend fitness (S25–S28, S27c, S56, S57) ✅

Whether Joern's frontends are good enough to be the extraction layer for each of the seven languages,
measured against a blind reference. Record: `docs/test-reports/connected-code-graph-p0-frontend-fitness-report.md`
(§a1 call-site recall and census, §a2 flow), protocol `docs/plans/connected-code-graph-p0-ml.md` (v1.17),
gates in `docs/reviews/connected-code-graph-frontend-fitness.md`. **The labels are AI-agent labels** (blind
labellers, then adjudication); the only human check in P0 is the 8 PT gold items (group 9).

- **Corpora and labels (S25, S26, S56):** seven corpora drawn, one per language, with Kotlin added
  after the stakeholder authorised a sandboxed Gradle build. The TS/JS frame was 87% test code while
  the bundle excludes TS/JS tests, so the stakeholder chose a production-only census of 523 sites.
  Call-site label sets: Python 240, TS/JS 523, Go 373, Java 500, C# 313, C++ 187, Kotlin 430. Flow
  pairs after audit: Python 480, TS/JS 151, Go 433, Java 465, C# 392, C++ 349, Kotlin 477.
- **Adjudication (S57):** each language adjudicated site by site, audited, and validated by
  `validate_final.py`; the noise-flag rule was amended twice after results were seen (ML v1.11, v1.12)
  and both outcomes per language are in the report.
- **Call-site recall (S27, S27c):** strict recall Python .981, TS/JS .625, Go .767, Java .447 (.921 with
  the test-path override), C# .54, C++ .132 (.513 with the override). Python's decision stratum
  (files with no development contact) is 146 of 149, under the screen, and the verdict depends on the
  contact definition (143 of 145 with any-file contact). **No measured language passes the recall
  screen on its decision stratum.** Kotlin is unmeasured: Joern's `ReachingDefPass` crashes and no CPG
  loads. A definitions census (S27c) records macro, operator and decorator limits.
- **Flow (S28):** pooled flow recall Python .640, TS/JS .401, Go .571, Java .675, C# .587, C++ .333 (adjudicated figures).
  **`flowAvailable` is false for all six measured languages**; the adjudicated misses are
  projection-side (`defsOf` follows only assignment targets; a variant reached .968 for Java, but on
  the data it was designed on). It reopens on a fresh draw of at least 120 pairs reaching .95 on both
  configurations with projection success of .95.
- **Disclosures** (post-result rule changes: C5 classes for C#/C++, v1.11 to v1.17): in the report and
  the P0 close entry (group 9).

## 2026-11-04 — C-1001 P0 (6/9): rule-pack and answer contracts (S30–S34) ✅

The two contracts P1 implements against, each with schema code and tests, each gated by `analyst` and
by `data-scientist` for method. Records: `docs/reviews/connected-code-graph-rule-pack-spec.md` and
`docs/reviews/connected-code-graph-rule-pack-spec-ml.md`, `docs/reviews/connected-code-graph-answer-spec.md`
and `docs/reviews/connected-code-graph-answer-spec-ml.md`, `docs/reviews/connected-code-graph-answer-impl.md`.

- **Rule-pack spec (S30)** `docs/plans/connected-code-graph-rule-pack-spec.md` (v1.5 now; v1.3 accepted
  after three passes by each reviewer): topics are modelled as `PROVIDES`/`CONSUMES` plus `Link`, per
  AC-23 and the frozen `-spec3` §7.2. `cpg/tests/test_rule_pack_spec.py` (104 tests at acceptance)
  was hardened against surviving mutants.
- **Schema, packs and leaf harness (S31, S32):** the pack schema and `cpg/ccg/rulepack.py`, `reasons.yaml`
  and the packs, then seven packs that validate, with a leaf mutation
  harness (562 leaves killed, 24 P1-only survivors); 897 tests passed at the S32 follow-up.
  **Limit:** 34 of 45 signatures are authored and unvalidated; the probe set is a regression pin, not
  validation (carried to P1, `docs/plans/connected-code-graph-p0-2.md` §15).
- **Answer spec (S33)** `docs/plans/connected-code-graph-answer-spec.md` (v1.3): the first version's
  masking patterns could not validate (B1); v1.1 and v1.2 fixed it, v1.3 added the V16 span rule and
  the `.PY` case rule.
- **Answer code (S34):** `cpg/ccg/answer.py` and its tests, 577 tests at acceptance (the whole `cpg`
  suite 2978 passed); the gate's real bugs (a lone surrogate raised, sort-key ties accepted) were fixed.

## 2026-11-04 — C-1001 P0 (4/9): store spikes (S20–S23) ✅

Live measurements on `ccg-falkordb` that fix the answer engine's traversal and the loader's limits.
Record: `docs/reviews/connected-code-graph-store-spikes.md` (Passes 1–3), measurement text in
`docs/plans/connected-code-graph-p0-graph.md`, quirks in `claude/graph-dba/falkordb-quirks.md`.

- **Traversal (S20, S21):** the in-process breadth-first search (`bfs-v1`) is the decision; `SSpaths`
  was rejected. The gate's blocker was a wrong cause: the 10,000-row ceiling is `pathCount`, not
  `RESULTSET_SIZE`, corrected in all four places that stated it.
- **Incident:** a `pathCount` 3,000,000 probe OOM-killed `ccg-falkordb` at its 2 GB cap and, with no
  persistence, lost both spike and slice graphs; the spike was rebuilt, the slice reloaded from the
  bundles on 2026-11-04. The rule that followed: a probe sweeping a memory-scaling parameter states
  its ceiling first (S22/S23 ran under a 1 GB RSS ceiling).
- **Loader limits (S22, S23):** `TIMEOUT_MAX` 10,000 ms, lock ttl 2,000 ms, `BATCH_MAX` 20,000 rows
  (ceiling 100k). The `PING` stall on a single 100k-edge write was **not reproduced** (an un-indexed
  write explanation was inferred and not run). These are P0-scale defaults that P1 re-derives.
- **ACL:** the proposal's §3.5 user shape, as written, breaks the release script's `GET`; `ccg_build`
  needs `+exists` and every user `+info`. Carried into S50 (group 9). Live store tests run serially
  (the ACL test uses fixed user and key names).

## 2026-11-01 — C-1001 P0 (3/9): vertical slice, freeze gate and graph model (S11–S17) ✅

An end-to-end slice (extract, assemble, load, impact answer) over the proving repos, scored against
SL-1…SL-7, then the **freeze of bundle schema v1 and graph model v1 at S15**. Record: the slice report
`docs/test-reports/connected-code-graph-p0-slice-report.md` and the gate Passes in
`docs/reviews/connected-code-graph-p0.md`.

- **Slice (S11–S13)** in `cpg/spikes/vertical-slice/`: extraction, `assemble.py` (11 links, 0 unmatched on
  the real bundles), and a live load and impact query against `ccg_p0slice` (11 live tests passed).
  Each step's gate sent fixes back (S11: the JS bundle's 33 absent files traced to `jssrc2cpg` default
  exclusions; S12: an unresolved alternative left a link confirmed).
- **Verdicts (S14):** SL-1…SL-4, SL-6 and SL-7 pass; SL-5 passes on density, and on time under the
  plan's reading of "projection stage" (extract plus normalize is 4.1–4.2x parse under the widest
  reading). SL-4 carries a design caveat: value-mode callers are not reached through path-matched
  `DATA`.
- **Freeze (S15):** `analyst` and `graph-dba` approved; the freeze took effect when `-spec4` was
  accepted (commit `88eb134d`), with schema, validator and tests landing in the same commit. The
  stakeholder ruled the open question (Q3): production files are included when `jssrc2cpg`'s ignore
  can be overridden, and TS tests are excluded by design with a skipped-file list, which added the
  optional `header.skippedFiles` inside schema 1.0.
- **Contracts consolidated (S16):** `docs/plans/connected-code-graph-bundle-spec3.md` (v1.2,
  `Supersedes:` the bundle spec and `-spec2`) and `docs/plans/connected-code-graph-bundle-spec4.md`;
  `test_bundle.py` and `test_ids.py` re-pointed at them.
- **Graph model and loader (S17):** `docs/plans/connected-code-graph-p0-graph.md`, `ddl_v1.cypher`
  with `test_ddl_live.py`, and loader changes (zero-retry, `SkippedFile` lookup, M2 labelling of
  value-mode items as possible); the `cpg` suite was 1383 passed at the DDL unit's acceptance, and
  the slice graph held 11 constraints (the coder's count after the reload).

## 2026-11-01 — C-1001 P0 (1/9): environment and sandbox (S01, S02, S08, S24) ✅

The runnable P0 environment, all under `cpg/`, each unit gated by `analyst`
(`docs/reviews/connected-code-graph-p0-impl.md`, `docs/reviews/connected-code-graph-toolchain.md`).

- **S01 — `ccg-falkordb`** (`cpg/infra/ccg-falkordb.sh`, `cpg/infra/README.md`): a dedicated FalkorDB
  instance on 127.0.0.1:6390, 2 GB memory cap, ownership-label guard, separate from the shared
  `falkordb-dev`. It has no persistence, so a restart or OOM loses every graph; bundles on disk are
  the source. Stub-harness test 327 passed after the fix round.
- **S02 — toolchain image** (`cpg/infra/toolchain/`): the image tag is the hash of its build inputs, an
  apt snapshot pin and a `ccg-versions` check that exits non-zero on failure (both found by the
  Pass 1 gate).
- **S24 — truth tools** layered onto the same image (final tag `a82faf5219b3`): `ccg-truth-smoke` 8 of
  8 passed under `--network none`. Whether the clang-built corpus was usable was left to S25
  (group 5).
- **S08 — offline sandbox runner** (`cpg/sandbox/offline-run.sh`, allowed/forbidden flag lists,
  `cpg/sandbox/README.md`), enforcing the egress spec (group 2). Four gate passes ended at approve with
  suggestions: a `//>` directive bypass through control characters, a leaked container on early
  SIGTERM, and a scratch-directory leak were found and fixed; the solo suite ran 452 passed, 0 failed,
  with a per-mutant timeout added to the mutation script. The S08 image-dependent tests (3/6/9/10)
  were reported 132 passed by `devops` and not independently re-run.

## 2026-10-30 — C-1001 P0 (8/9): the `bindValue` advisory (S58) ✅

A `security-expert` advisory (not a gate) on how a bundle may carry bound values without storing
secrets, ordered before P1 by the P0 plan. Record: `docs/reviews/connected-code-graph-bindvalue.md`
(Passes 1–3). Pass 1 said **needs changes before P1** and not a P0-slice blocker: SA-1 (`launchFact`
`default`/`args` in clear) and SA-9(a) (an `http` `keyNorm` carrying a webhook token) had to land
before S15. Pass 2 (on `-bundle-spec2`) and Pass 3 (on v1.1) found the same argv-gap class twice,
which the spec amendments closed at v1.3.

- **Stakeholder decisions folded in:** FR-15's "never stores" covers the graph and answers, not the
  local bundle files; internal hostnames in clear are acceptable (SA-13).
- **Closure evidence:** the analyst's stopping condition (no Pass 4) was met by an oracle run — 17,280
  grid cells and 6,480 separator-axis cells with 0 values in clear; the S10 follow-up added an
  85,536-cell allow-list grid, 0 in clear (`docs/reviews/connected-code-graph-p0-impl.md`). One
  accepted residual: a bare positional value (BV-11) in a transplant grid of 675 cells.
- **Carried to P1** (`docs/plans/connected-code-graph-p0-2.md` §15): the writer-side obligations (F-10,
  F-6, F-7, F-9, F-1), including bundle-file mode and retention before the first non-proving-repo build.

Specs: `docs/plans/connected-code-graph-bundle-spec2.md`, `docs/plans/connected-code-graph-egress-spec2.md`
(consolidated in `docs/plans/connected-code-graph-bundle-spec3.md`, group 3).

## 2026-10-29 — C-1001 P0 (2/9): contracts and their code (S03–S06, with S07, S09, S10) ✅

The written contracts the rest of P0 builds against, each gated by `analyst` (and `graph-dba` for
the graph mapping) before anything depended on it; the unit-by-unit trail is
`docs/plans/connected-code-graph-coordination.md` and the gate text is
`docs/reviews/connected-code-graph-p0-impl.md`. S07, S09 and S10 fall between the plan's delivery
groups, so they are recorded here with the contracts they implement.

- **S03 — bundle spec** (`docs/plans/connected-code-graph-bundle-spec.md`, accepted at v1.3): path-based
  `qname`, 22 golden vectors (recomputed independently by the gate), Go interface specs and vendored
  paths ruled. Pass 1 found a blocker (the `fieldAccess` id omitted `path`); Pass 3 approved.
- **S04 — egress spec** (`docs/plans/connected-code-graph-egress-spec.md`, accepted at v1.3): escape axes
  A1–A7, the AC-8 check map, a closed `joern --script` form, 13 forbidden and 3 allowed flags in the
  help sweep. Pass 2 showed by execution that `--tmpfs /tmp:noexec` breaks the frontends (the revised shape
  keeps `/tmp` executable); Pass 3 approved. Whether a host-granular git tunnel is acceptable (egress Q1) stays open for the
  stakeholder at P1.
- **S05 and S06 — method notes** (`docs/plans/connected-code-graph-p0-ml.md`, accepted at v1.2 here;
  `docs/plans/connected-code-graph-eval-protocol-ml.md`, accepted at v1.2 here): both were amended later
  in P0 and are recorded in the groups that forced the amendments (5 and 7).
- **S07** — `claude/graph-dba/falkordb-quirks.md`: seven entries re-verified on FalkorDB 4.18.11.
- **S09 and S10 — contract code**: `cpg/ccg/ids.py` (189 tests passed at acceptance) and
  `cpg/ccg/bundle.py` with `cpg/ccg/schemas/bundle-v1.schema.json` (1213 tests passed in the `cpg`
  suite at acceptance).
- **Amendments**: the `bindValue` advisory (group 8) produced `-bundle-spec2` and `-egress-spec2`
  (both `Extends:`), consolidated into `-bundle-spec3` at S16 (group 3).

Documents: `docs/plans/connected-code-graph-bundle-spec.md`, `docs/plans/connected-code-graph-egress-spec.md`,
`docs/plans/connected-code-graph-p0-ml.md`, `docs/plans/connected-code-graph-eval-protocol-ml.md`.

## 2026-10-15 — `cpg_falkorchat` rebuilt to current source; reload artifacts refreshed

**What:** teco-dispatched, stakeholder-approved rebuild of `cpg_falkorchat` by `graph-dba`, using
the standard `joern-cpg` pipeline (`pythonsrc`, Joern v4.0.579, JDK 21.0.12). The freshness check
(`skills/cpg-analysis/references/freshness.md`) had found the 2026-09-18 build (commit `07c252de`,
tree `bbc647b4`) 7 commits / +1137 −12 behind under `falkor-chat/server`. The only key touched was
`cpg_falkorchat`, with an explicit `GRAPH.DELETE` before the load.

**Source:** commit `5c82170f2b87f703aa21e155b3c01b003672207f`. The `falkor-chat/server` tree is
`9e41122ef7c9e6b12b93b44ea33ba618920a93d3`, with `SOURCE_DIRTY false`. Staged with
`git archive 5c82170f:falkor-chat/server falkorchat tests` (same scope as previous builds), and
`diff -rq` showed it identical to the working tree: 97 `.py` + 10 `.json` + 4 `.jsonl`. HEAD moved to
`e7a020cc` mid-build, but that commit does not touch `falkor-chat/server` (the tree is unchanged),
so the graph also matches it. Marker: `PARSED_AT 2026-10-15T00:34:39Z`,
`BUILT_AT 2026-10-15T00:39:12Z`, `PROVENANCE source-origin`, read back by the pipeline.

| Query (`GRAPH.RO_QUERY cpg_falkorchat`) | 2026-09-18 build | This build |
|---|---|---|
| `MATCH (n) RETURN count(n)` | 380,601 | 387,483 |
| `MATCH ()-[r]->() RETURN count(r)` | 2,597,827 | 2,642,844 |
| `CpgNode` count / distinct `id` | — | 387,482 / 387,482 |
| `METHOD` | — | 6,140 |
| `METHOD` `FILENAME STARTS WITH 'falkorchat/'` / `'tests/'` | — | 1,534 / 3,885 |
| `(:CALL)-[:CALL]->(:METHOD)` | — | 6,866 |

(— = not observed by this run. The 2026-09-18 figures are the two counts taken from the live
graph just before the delete.) Load stats: 6,083 statements, 0 failed. The pre-dedup export was
801,564 nodes and 5,506,826 edges. Spot check:
`tests/test_embedding_migration.py` has 108 `METHOD`s and `tests/test_create_workspace_script.py`
has 10. `pin` ×11 and `migrate` ×15 `CALL`s were found via `(:METHOD)-[:CONTAINS]->(:CALL)`. No
`falkorchat/` `METHOD` matches rrf/fusion/lexical, so the K-030 RRF revert held.

**Scope caveat:** the embedding-migration `pin`/`migrate` subcommands are implemented in
`falkor-chat/scripts/embedding_migration.py`. That file is outside the `falkor-chat/server` parse
root, so the graph has only their tests and call sites. I did not widen the scope, because doing
so would change the source origin and the `falkorchat/`/`tests/` `FILENAME` prefixes the
`cpg-analysis` recipes filter on.

**Facts surfaced:**
- **The 2026-09-18 rebuild reloaded the graph but never refreshed `cpg/.cpg-artifacts/`.** That
  directory's `MANIFEST.txt` still described the 2026-09-07 build until this run. Refreshing the
  artifacts (`cpg.bin`, `load.cypher`, loader copy, `pipeline.log`, staged `src/`, `MANIFEST.txt`)
  is part of a rebuild's done-condition. All of them were refreshed this time.
- **This end-to-end run took ~4.5 min** (parse → export → transform → load → verify → stamp,
  00:34:39Z → 00:39:15Z), not the ~3 h the 2026-09-07 manifest budgeted. I did not investigate
  why the old figure didn't reproduce.

## 2026-09-18 — `cpg_deprecated_salesperson` deleted; skill-doc/script references corrected

**What:** teco-coordinated FalkorDB cleanup, at the stakeholder's explicit request (RAM cost —
FalkorDB/Redis keeps every graph resident in memory, and the ~17,550-node CPG served no purpose
beyond being a documentation example). This **reverses** the standing decision recorded in
`docs/plans/salesperson-ui-coordination.md:386-392` (2026-09-02): "not deleted: a drop is
destructive and irreversible... keeping it costs nothing but ~17.5k nodes of RAM." That note is
now superseded by this entry, not edited in place (the coordination doc is `Status: archived`). Not
literally irreversible either way — `deprecated/salesperson/`'s source is retained, so `graph-dba`
can rebuild the CPG via Joern if it's ever needed again.

`cobb` corrected every living reference that cited the graph as a currently-queryable example,
reframing each as historical rather than inventing a replacement: `skills/cpg-analysis/references/
freshness.md` (the "stale, not rebuildable on demand" pattern's worked example, and the hand-
backfilled-marker key list), `skills/joern-cpg/references/cpg-model.md` (the absent-Joern-labels
caveat, now noting the finding is historical evidence from two independent builds rather than a
claim checkable against two live graphs today), and matching comments in `skills/joern-cpg/scripts/
pipeline.sh` and `git-provenance.sh`. Dated, frozen historical records (reviews, test-reports,
kaizen history) that merely reported the graph's past existence were correctly left untouched.
Commit `6d73a1e`.

The rest of that day's cleanup (spent probe graphs, closed QA workspaces, an orphan workflow-def
snapshot) is `falkor-chat`'s own — `falkor-chat/docs/HISTORY.md`, same date.

## 2026-09-12 — M9: Cypher MCP tool surface — direct in-tool graph discovery (C-901, C-902) ✅

`mcp__cypher__query` gains a fourth directive, `GRAPHS` (alongside `EXPLAIN`/`PROFILE`), that lists
every FalkorDB graph on the instance directly — no deliberately-wrong graph name, no `redis-cli`.
No new parameter; `graph`/`cypher` stay the only two required ones. Same blast radius as what the
"graph not found" error already leaked (`client.list_graphs()`, unfiltered). `docs/requirements/
cpg-query-access.md` FR-2 gains a header-pointer annotation to `docs/plans/
cypher-mcp-tool-surface.md`, alongside its existing `generic-cypher-mcp.md` FR-1 pointer.
AC-1…AC-3 verified: offline unit suite (host venv) 125 passed/11 deselected, including the two
frozen-shape regression pins (`test_input_schema_has_two_required_params_and_one_optional_agent`,
`test_exactly_one_tool_named_query`) run explicitly and passing unedited; host `-m live` suite (real
FalkorDB) 11 passed/125 deselected, including `test_live_graphs_directive_matches_list_graphs`
(AC-2, direct comparison against `client.list_graphs()`); in-container gate rebuilt at the new
content hash — `docker run cypher-mcp:test pytest tests -q` 116 passed/11 deselected,
`-m live` 11 passed/116 deselected — followed by `redis-cli GRAPH.LIST`, confirming no
`_cypher_mcp_selftest_*` residue. `cypher-mcp/README.md` and `docs/requirements/cpg-query-access.md`
re-read after the edits and confirmed to agree (AC-3). Mutation-killed both the `\s*\Z`-anchoring
decision (dropping the anchor made the new `"GRAPHS MATCH (n) RETURN n"` test fail as expected) and
the `"graphs"` branch in `run_query()` (deleting it failed all 4 new offline tests), then restored
and reconfirmed green.

## 2026-08-22 — M8: Kaizen agent/learning-note ontology — delivery & gate closure (S0…S6) ✅

`:KaizenEntry`'s plain `author` string property (M5/M7) is replaced, for entries created from this
point on, by real `:Agent {agentId}` identity connected via a locked
`(:Agent)-[:PRODUCED {sessionId}]->(:KaizenEntry)` edge, plus an optional
`(:KaizenEntry)-[:MENTIONS]->(:Agent)` edge `cobb` tags during distillation — names/directions
matched exactly to `falkor-chat`'s own `PRODUCED`/`MENTIONS` precedent. Historical (pre-M8) entries
are unretrofitted, unchanged. Full unit-by-unit detail lives in
`docs/plans/kaizen-agent-ontology-coordination.md` (U1…U10 ledger) and
`docs/test-reports/kaizen-agent-ontology.md`.

- **U1** (`graph-dba`) — `docs/plans/kaizen-agent-ontology-graph.md`: the schema, both
  relationships' exact Cypher shapes, and the crux — dropping `author` leaves
  `cypher-mcp/server.py`'s `authorize_write()` with no non-curator allow-path at all, since its
  only recognition signal is the property this milestone removes.
- **U2/U2b/U2c** (`architect`) — `docs/plans/kaizen-agent-ontology.md` (Version 3): grew
  `authorize_write()`'s design from 2 to 6 recognized write shapes. Plan gate (`analyst`,
  `docs/reviews/kaizen-agent-ontology.md`) ran **3 passes**: Pass 1 approve with suggestions,
  flagging a real gap — a self-attributed decoy write clause chained with an unrelated malicious
  clause (`MERGE`/`DELETE`) rides through unauthorized on the first clause's strength alone; the
  stakeholder directed **close it, not accept it**. Pass 2 found the first closure itself
  under-scoped (missing `SET`/`REMOVE`, reopening a known SET-based author-reassignment attack) —
  **needs changes**. Pass 3, on the widened closure, **approve**.
- **U4/U5 (S0/S1)** (`graph-dba` + `tdd-engineer`, parallel) — `Agent.agentId` index+constraint
  provisioned live on `kaizen_team` via `redis-cli` (schema DDL is rejected unconditionally through
  the MCP tool); `cypher-mcp/server.py`/`tests/test_server.py`/`README.md` implement the approved
  design test-first, 23 new tests (mutation-tested against 4 deliberate regressions, each caught at
  the exact granularity required), existing 16-case suite byte-unmodified. Commit `e01045b`. Code
  re-gate (`analyst`, `docs/reviews/kaizen-agent-ontology-impl.md`) — **approve**, independently
  re-ran all 4 mutation tests via hash-diff and the offline+live suites.
- **U7/U8 (S3/S4)** (`cobb`, parallel) — all 13 `claude/<agent>/*.md` Learning-capture blocks
  retargeted to the producer-write shape (commit `4da588a`); `skills/agent-maintenance/SKILL.md`
  §5's distillation procedure rewritten for the dual read, `MENTIONS`-tagging routing branch, and
  read-then-decide partial-edge-or-full-node clear, with the MENTIONS-before-count ordering
  invariant stated explicitly (commit `b7520f0`).
- **U9 (S5)** (`cobb`) — catalog docs (`claude/README.md`, `claude/AGENTS.md`, root `AGENTS.md`)
  updated to describe the new ontology; a stale "`author`-partitioned" claim independently found
  (not in the original plan scope) across 15 occurrences in 13 agent files' own prose, corrected in
  the same unit (commit `e0eabf0`).
- **U10 (S6)** (`qa-engineer`) — live dry-run acceptance, `docs/test-reports/
  kaizen-agent-ontology.md`. **PASS**: all 3 adversarial attacks the plan review traced correctly
  rejected by the deployed, rebuilt container; one full producer-write → MENTIONS-tag →
  count-and-decide → partial-resolve ×2 → full-clear distillation cycle completed cleanly, graph
  left at its exact pre-run baseline. Two non-regression findings recorded as follow-ups
  (`docs/BACKLOG.md` C-809…C-812): a long-running session's MCP connection can stay silently bound
  to a pre-rebuild image, and the review's literal attack-text needs a `WITH`-bridge to be valid
  live Cypher.

**Items delivered (C-801…C-808).** C-801 graph schema/write-shape design · C-802 implementation
plan (S0…S6) · C-803 `authorize_write()` redesign, 6 write shapes · C-804 `Agent.agentId` DDL
provisioning · C-805 13 agent prompts retargeted · C-806 distillation procedure rewrite
(`agent-maintenance` §5) · C-807 catalog docs + wording fix · C-808 closing acceptance.
Open follow-ups stay in `docs/BACKLOG.md`: C-809, C-810, C-811, C-812.

**Milestone closed.** C-809…C-812 are its follow-ups, and are the M8 items still open in
`docs/BACKLOG.md`. Per-document `Status: archived` flips on the
requirements/graph-design/plan/reviews/test-plan/test-report/coordination files are handled by
`teco` in the same close (see each document's own header).

## 2026-08-20 — M7: Generic Cypher MCP, team-wide rollout (C-701…C-721) ✅

*Written 2026-08-25, backfilled.* M7 delivered on 2026-08-20 and closed out on 2026-08-21 without
ever landing an entry here — its only component-level record was its `docs/BACKLOG.md`
milestone-map cell, which had grown to ~500 words carrying the delivery, the gate trail, and a
"superseding the framing above" close-out. That is the accretion this backfill exists to undo
(`claude/docs/plans/prompt-waste-reduction.md`, Stage G2): the cell is now a one-line row and this
is the record.

`mcp__cypher__query`'s write path (M5) rolled out from `graph-dba` alone to all twelve agents,
consolidated onto one shared graph — **no new write mechanism (FR-1), zero `cypher-mcp/server.py`
logic changes.**

- **One graph, `kaizen_team`** (C-704, C-707…C-718), `author`-partitioned at this point — the
  `:Agent`/`PRODUCED` edge shape arrived two days later at M8. Data migration by each agent
  itself, prompt retarget by `cobb`; 10 clean, 5 correctly no-op with nothing to migrate.
  Supersedes an interim ad hoc rollout (`ccf9c8b`, same day) that had built one graph per agent.
- **FR-7's one-query team-wide surface and FR-8a's `sessionId` field** delivered — one query now
  reaches every agent's raw learnings, which is the whole point of the consolidation.
- **FR-12/AC-9 delivered as written** (C-702, C-705): a newly created agent gets no
  `kaizen/inbox.md`, and `audit-team.sh` check 1 was narrowed to require only the plan+history
  pair. Catalogs and server doc-strings retargeted in the same milestone (C-701, C-703).
- **Acceptance:** interim `Q1` **PASS**; closing `Q2` **PASS with noted open items**, AC-1…AC-13
  (two superseded) exercised live — `docs/test-plans/generic-cypher-mcp2.md` /
  `docs/test-reports/generic-cypher-mcp2-report.md`. `Q2`'s one new defect, D-1 (stale pre-M7
  wording in `claude/cobb/cobb.md`), fixed same-day.
- **Close-out, 2026-08-21 — the three items `Q2` left open, all resolved.** `kaizen_team` was
  independently confirmed **completely empty**: every entry any agent had written there was
  already distilled and cleared through routine passes, which mooted the planned `cobb`
  curator-clear fix for the two known single-entry data-fidelity defects (`teco`, `analyst` — a
  byte-level escaping slip, not data loss; both entries had been promoted regardless). `G1`'s last
  2 of 12 `kaizen_<agent>` keys (`kaizen_analyst`, `kaizen_teco`) were then retired by `graph-dba`.
  Separately and going beyond this milestone's own "every `inbox.md` stays frozen" decision, the
  stakeholder directed that all 12 `kaizen/inbox.md` files be **deleted outright** (`6fdc107`; git
  history retains each in full) — each file's pre-migration content had been imported verbatim on
  2026-08-20. Full verification trail: `claude/cobb/kaizen/history.md`, 2026-08-21 entry.

Requirements `docs/requirements/generic-cypher-mcp2.md` · plan `docs/plans/generic-cypher-mcp2.md` ·
coordination `docs/plans/generic-cypher-mcp2-coordination.md` (`archived`, unedited — this entry and
the backlog's M7 section are the current record).

## 2026-08-19 — M6: MCP tool rename — delivery & gate closure (U1…U8) ✅

The MCP server/tool is renamed `cpg`/`mcp__cpg__query` → `cypher`/`mcp__cypher__query`, relocated
`cpg/mcp/` → `cypher-mcp/`, as a single atomic rename (no dual-name period) across 60+ repo-wide
references, leaving genuinely CPG-specific naming (`cpg-analysis`/`joern-cpg` skills,
`cpg_<component>` graph names, the top-level `cpg/` directory) untouched. Full detail lives in
`docs/plans/cpg-mcp-rename-coordination.md` (U1…U8 ledger) and
`docs/test-reports/cpg-mcp-rename-report.md`.

- **U1/U2** (`architect` + `analyst` plan gate) — `docs/plans/cpg-mcp-rename.md`: designed a
  status-driven `git grep` discovery/sweep mechanism (not a fixed file list, direct fix for a
  prior M5-precedent gap) with an ordered per-hit classification. Plan gate (`analyst`,
  `docs/reviews/cpg-mcp-rename.md`): 2 passes — Pass 1 **needs changes** (blocker B1: the sweep
  pattern missed bare unquoted `cpg` tool-identity references, would have false-clean-passed its
  own AC-1 proof gate; major M1: the self-referential document exemption list omitted the review
  document itself) — both fixed; Pass 2 **approve with suggestions**.
- **U3** (`coder`, step 1, commit `e00b9f6`) — relocated `cpg/mcp/` → `cypher-mcp/` (`git mv`, 15
  files), full identity mapping applied (tool/server name, Docker image/label, env-var prefix,
  shell-function names, log prefix). Offline suite 84 passed/7 deselected (baseline match).
- **U4** (`coder`, step 2, commit `59a03c4`, includes U4-fix) — `.mcp.json`/`.claude/settings.json`
  rewired, `analyst`/`architect` `tools:` lines and `skills/cpg-analysis/SKILL.md` renamed.
- **U5** (`cobb`, step 3a, commit `acecb34`) — 26 files across `claude/`+`skills/`+root
  `AGENTS.md` swept.
- **U6** (`cobb`, step 3b, commit `cd4142f`) — 19 files across `docs/`+`mcp-monitor/`+
  `falkor-chat/` swept, plus the `docs/BACKLOG.md` M6 section and the `generic-cypher-mcp2.md`
  `(M6)`→`(M7)` header bump (resolving a milestone-number collision).
- **U7** (`qa-engineer`, step 4, acceptance, commits `b384354`/`690a2b1`) — **PASS**: all 9 test
  items (TP-001…TP-009) executed live/static, AC-1…AC-6 all hold, regression floor exact (84/7
  unchanged). One low-severity defect found: D-1, 3 `mcp-monitor/` source-comment files with
  stale `cpg/mcp/` path citations (comment-only, no functional impact).
- **U8** (this unit, `cobb`) — fixed D-1, flipped `docs/BACKLOG.md` C-601…C-605 to ✅, wrote this
  close-out entry.

**Items delivered (C-601…C-605).** C-601 relocate + rebuild `cypher-mcp/` · C-602 harness +
agent-tool-surface wiring · C-603 `claude/` + `skills/` sweep · C-604 `docs/` + `mcp-monitor/` +
`falkor-chat/` sweep · C-605 acceptance pass.

**Milestone closed** in this same entry.
Per-document `Status: archived` flips on the requirements/plan/review/test-plan/test-report/
coordination files are separate closing units, routed to each document's own owner (`tico`,
`architect`, `analyst`, `qa-engineer`, `teco`) — handled in parallel, not performed here.

## 2026-08-18 — M5: Generic Cypher MCP — delivery & gate closure (U1…U7) ✅

`mcp__cypher__query` gains write capability — an optional `agent` parameter and two enforced write
shapes (author-write, curator-clear) — piloted end to end on `graph-dba`'s kaizen working memory:
the graph (`kaizen_graph_dba`) replaces `inbox.md` as the raw-capture layer, `history.md` stays
unchanged, `inbox.md` is frozen after a one-time import, and `cobb`'s distillation workflow now
runs against the graph. Full unit-by-unit detail lives in
`docs/plans/generic-cypher-mcp-coordination.md` (U1…U7 ledger) and
`docs/test-reports/generic-cypher-mcp-report.md`; summarized here for the change log.

- **U1** (`graph-dba`) — `docs/plans/generic-cypher-mcp-graph.md`: `:KaizenEntry` schema (5
  markdown fields + `entryId`/`author`/`createdAt`), curator-clear as a hard `DETACH DELETE` by
  `entryId` with append-before-delete ordering flagged non-negotiable, migration mapping for all 6
  existing inbox entries.
- **U2** (`architect`) — `docs/plans/generic-cypher-mcp.md`: extends `cypher-mcp/server.py` in place
  (optional `agent` param), FR-8 enforcement via static regex on `author:` literals plus a
  curator-clear skeleton, FR-4 frozen note, BACKLOG.md M5/C-501…505 proposal, 5-step
  implementation table.
- **U3 plan gate** (`analyst`, on U1+U2 combined) — three passes: Pass 1 **needs changes** (blocker
  B1 — two agents' operative prompts missing from the close-out file list; majors M1/M2/M3 on the
  write-detection/authorization regex); **U2-fix** closed all four. Pass 2 (**U3-regate**) —
  **needs changes** again (a new major, M1-residual, on the CREATE-clause-location step not being
  string-literal-aware); **U2-fix2** closed it. Pass 3 (**U3-regate2**) — **approve**. Plan gate
  closed.
- **U4** (`coder`, steps 1+2 — `cypher-mcp/server.py` write path + `cypher-mcp/tests/test_server.py`, 83
  passed/7 deselected offline) — code re-gate (`analyst`) → **approve with suggestions**; fixed at
  **U4-fix** (added the real M2 regression pin, independently confirmed by `teco`, suite green
  **84 passed/7 deselected**).
- **U5** (`graph-dba`, step 3 — live migration): real write against `kaizen_graph_dba`
  (`labels_added=6, nodes_created=6, properties_set=48`), `inbox.md` frozen note prepended,
  `history.md` untouched — independently verified by `teco` via direct `redis-cli`. A live
  plan-text defect was found and worked around (this FalkorDB build's constraint keyword is
  `NODE`, not `LABEL`), captured in `graph-dba`'s `falkordb-quirks.md`.
- **U6** (`cobb`, steps 4a+4b — 9 files: repo-wide catalogs + agents' operative prompts +
  `skills/agent-maintenance/SKILL.md` §5's distillation sequence) — code re-gate (`analyst`) →
  **approve with suggestions**; fixed at **U6-fix** (BACKLOG.md C-501…C-505 flip, a kaizen-history
  wording extension), independently confirmed by `teco`.
- **U7** (`qa-engineer`, step 5 — acceptance pass, `docs/test-plans/generic-cypher-mcp.md`
  TP-001…TP-008): **PASS** — all 8 acceptance criteria (AC-1…AC-8) hold under live exercise, no
  defects found. AC-5 (the criterion requiring a real dispatch, not a stand-in) ran `cobb`'s actual
  4-step distillation procedure on a real migrated entry, independently re-verified by both
  `qa-engineer` and `teco` (graph count 6→5, `history.md` new entry, `cpg-model.md` knowledge-base
  edit all present and correct).

**Items delivered (C-501…C-506).** C-501 MCP server write path (optional `agent` param) ·
C-502 requirements pointer · C-503 migration + inbox freeze · C-504 repo-wide catalog/backlog docs ·
C-505 agents' operative-prompt + distillation-workflow docs · C-506 acceptance pass.
Open follow-up stays in `docs/BACKLOG.md`: C-507.

**Milestone closed** in this same entry.
Per-document `Status: archived` flips on the requirements/plan/graph-plan/review/test-plan/
test-report files are separate closing units, routed to each document's own owner (`tico`,
`architect`, `graph-dba`, `analyst`, `qa-engineer`) — handled in parallel, not performed here.

## 2026-08-16 — M4: CPG agent adoption ✅ (implementation) — C-401…C-407

Widens which agents discover and use a loaded CPG, and makes that discovery a default
orientation step instead of a conditional one. Roster: `coder`, `tdd-engineer`, and
`frontend-engineer` join `analyst`/`architect`/`qa-engineer` as named `cpg-analysis` consumers —
six, up from three — each excluded/included call reasoned explicitly (`devops`/`cobb`/
`data-scientist`/`teco`/`tico` stay out, each for a stated code-shape reason). A consulting agent
can now judge/flag graph staleness via `graph-dba`'s new `:CpgBuildInfo` freshness marker, bundled
into the same default discovery step rather than a separate pass, and a `CPG: used | considered,
not relevant | not applicable` one-line evidence-trail convention landed in all six agents'
deliverable skeletons.

- **`skills/cpg-analysis/references/freshness.md`** (new) — the freshness-marker read recipe;
  **`skills/joern-cpg/scripts/pipeline.sh`** gained the stamping step at the end of its `--load`
  branch. Owner: `graph-dba` (unit U4a).
- **`skills/cpg-analysis/SKILL.md`** — frontmatter `description` widened to six consumers; §1
  gained the `cpg_<component>` naming-convention paragraph (the one-query, no-noise-on-a-miss
  discovery guess); §4's nav-table impact-analysis row gained `coder`/`tdd-engineer`/
  `frontend-engineer`. Owner: `cobb` (unit U4b-1).
- **`claude/{analyst,architect,qa-engineer,coder,tdd-engineer,frontend-engineer}/*.md`** — all six
  reworded/wired: discovery moved from conditional ("with a loaded CPG…") to default-orientation
  framing, freshness-check bundling added, `CPG:` evidence-trail line added to each deliverable
  skeleton, dated `kaizen/history.md` entries. `coder`/`tdd-engineer`/`frontend-engineer` are new
  consumers; the other three were reworded, not newly wired. Owner: `cobb` (units U4b-2…U4b-4).
- **Catalog & doc sync** — `claude/README.md` (all six agents' capability lines reworded to
  default-orientation framing), `skills/README.md` (`cpg-analysis` row widened to name all six
  consumers), this backlog (new `## M4 — CPG agent adoption` section, C-401…C-407, milestone-map
  row). Root `AGENTS.md`'s `skills/` bullet was checked and left unchanged — its `cpg-analysis`
  description was already consumer-agnostic ("the consumer side"), never named the old
  three-consumer roster, so nothing there needed correcting. Owner: `cobb` (unit U4b-5).

**Reviews:** `analyst` U3 plan-gate — **approve with suggestions, zero blockers** (1 Major on
§7's FR/AC-tagging gap, 2 minor; all three addressed in a same-day U2-fix, independently
re-verified). Design: `docs/plans/cpg-agent-adoption.md` (`cobb`'s roster/discovery/evidence-trail
slice) + `docs/plans/cpg-agent-adoption-graph.md` (`graph-dba`'s freshness mechanics). Requirements:
`docs/requirements/cpg-agent-adoption.md` (FR-1…FR-9 / AC-1…AC-6). Coordination:
`docs/plans/cpg-agent-adoption-coordination.md`.

**Not yet closed as of this entry.** Per the coordination ledger, two gates remain queued: **U5**
(`analyst`'s diff-scoped re-gate, distinct from the design-level U3 plan-gate already passed) and
**U6** (`qa-engineer`'s acceptance pass against AC-1…AC-6). `docs/BACKLOG.md`'s M4 milestone-map
row is marked 🟡 in-progress, not ✅, until both close — matching M2/M3's own precedent of flipping
✅ only once acceptance-tested, not merely implemented.

**No agent prompt file, `skills/cpg-analysis/SKILL.md`, or `skills/joern-cpg/scripts/pipeline.sh`
touched in this entry's own scope (U4b-5)** — those are the five sibling units' (U4a, U4b-1…U4b-4)
already-delivered, already-verified work, cataloged here, not re-edited.

## 2026-08-16 — M4: CPG agent adoption — gate closure (U5…U9) ✅

Closes the milestone the earlier same-day entry above left open pending two review gates. Full
unit-by-unit detail lives in `docs/plans/cpg-agent-adoption-coordination.md` (archived, U1…U9
ledger) and `docs/test-reports/cpg-agent-adoption-report.md` (Pass 1 + Pass 2); summarized here
for the change log.

- **U5** (`analyst`, diff-scoped code gate on the C-401…C-407 implementation, distinct from the
  design-level U3 plan-gate already passed) — **approve**.
- **U6** (`qa-engineer`, live-dispatch acceptance pass against AC-1…AC-6, three real subagent
  dispatches) — **FAIL**. AC-1/AC-6 held; AC-2/AC-3/AC-4 each broke a different way: **DEF-1**
  (moderate, `coder`) genuinely used the CPG and reasoned about freshness correctly but never
  emitted the literal `CPG:` evidence-trail line; **DEF-2** (major, `architect`) used the CPG and
  emitted the line, but explicitly declined to run the mandated freshness check, reasoning past
  it with a grep/CPG-agreement substitute; **DEF-3** (major, `tdd-engineer`, no-CPG-loaded
  component) produced a thorough deliverable with zero mention of "CPG" in any form —
  indistinguishable from the discovery step never running.
- **U7 + U7-fix** (`cobb`) — two same-feature wording-tightening rounds across all six wired agent
  files (`claude/{analyst,architect,qa-engineer,coder,tdd-engineer,frontend-engineer}/*.md`): the
  freshness-check sentence hardened into a same-tool-call/step sequencing rule with an explicit
  "skipping it in favor of a substitute check... doesn't satisfy this" clause (closes DEF-2), and
  the `CPG:` line instruction anchored as "written verbatim and required in all three cases
  including when the CPG isn't relevant — not paraphrased, not dropped" (closes DEF-1/DEF-3).
  U7-fix folded in three wording-precision findings (two minors, one nit) from U8 below.
- **U8** (`analyst`, diff gate on the U7 fix round) — **approve with suggestions**. Two minors
  (`frontend-engineer.md` missing the "tool call/" qualifier the other five carried; a pronoun
  ambiguity in "...this is not a separate, optional judgment call" that could misparse which
  clause was non-optional) and one nit ("query the freshness check" vs. the cleaner "query the
  freshness marker") — all three folded into U7-fix.
- **U9** (`qa-engineer`, live-dispatch re-pass against different target functions/components than
  the original U6 dispatches — stronger evidence a fix generalizes than a replay) — **PASS, with
  one new minor finding.** DEF-1 and DEF-2 closed cleanly, both showing behavior that is the clear
  opposite of the original failure. DEF-3's silence failure also closed (a `CPG:` line is now
  present where before there was none) — but the re-pass surfaced **DEF-4** (new, minor):
  `tdd-engineer` selected `CPG: not applicable` for a code-level task on a component with no
  loaded CPG, where the plan's own worked example (`docs/plans/cpg-agent-adoption.md` §3) calls
  for `CPG: considered, not relevant`. Severity minor — AC-2's anti-silence guarantee is intact;
  only a shape-specific spot-check would miss it.

**Disposition of DEF-4:** logged as a `docs/BACKLOG.md` follow-up (**C-408**) rather than a fourth
fix-and-regate round, per the U9 report's own "accept as low-severity edge case" option and
`teco`'s coordination call. A second follow-up, **C-409**, records that no live dispatch has yet
observed AC-4's positive/actionable branch (a genuinely stale, populated `:CpgBuildInfo` marker) —
both live CPGs still return zero rows as of U9.

**Items delivered (C-401…C-407).** C-401 freshness-marker mechanics (`:CpgBuildInfo`) ·
C-402 `cpg-analysis` SKILL.md broaden + discovery mechanic · C-403 wire
`analyst`/`architect`/`qa-engineer` (default-orientation reword) · C-404 wire `coder`/`tdd-engineer`
as new consumers · C-405 wire `frontend-engineer` · C-406 evidence-trail convention (the `CPG:`
line) · C-407 catalog & doc sync. Follow-up C-408 (`CPG:` shape-selection ambiguity, DEF-4) closed
2026-08-21; C-409 stays deferred in `docs/BACKLOG.md`.

**Milestone closed** in this same entry.
Per-document `Status: archived` flips on the plan/review/requirements/test-plan/test-report files
are separate closing units, routed to each document's own owner.

## 2026-08-09 — CPG backlog follow-ups closed (C-308, C-312, C-314, C-315, C-318, C-319, C-321)

Closeout phase of a `teco`-coordinated round of follow-up backlog items from M3 and the M3
containerization (C-320). All implementation and review work completed; final documentation updates
applied.

**Closed items:**
- **C-308** — bounded transitive upward call-closure query, live-verified against `cpg_falkorchat`;
  one genuine transitive addition detected, two name-collision artifacts explained, first-draft
  self-recursion bug caught and fixed (documented inline).
- **C-312** — `FILENAME` post-load verification flag added to `pipeline.sh`, scripted and manual
  fallback documented in `SKILL.md` Gotchas.
- **C-314** — map-valued cells now render as plain `dict` instead of leaking `OrderedDict` — fixed
  via new `_normalize_for_repr()` helper that recursively walks nested structures; caught after
  Pass-1 review and verified with edge cases.
- **C-315** — booleans now render lowercase `true`/`false` instead of Python-style, fixed in the
  same pass as C-314.
- **C-318** — server `instructions=` string pinned in test suite; pin verified real by transiently
  blanking the string and confirming assertion failure.
- **C-319** — approval-scoping behavior documented in `skills/agent-standards/claude-code.md` §MCP;
  causal-link error caught and fixed in self-review before finalization.
- **C-321** — both halves done: scratch-graph-name UUID uniqueness fix (replaces `os.getpid()`),
  plus autobuild pull-free gate (`CYPHER_MCP_NO_PULL=1`), hash-walk robustness (`image-tag.sh`), and
  build-step reordering (`test` then `runtime`).
- **C-316** also closed this round via a separate process; see its BACKLOG entry.

**Reviews:** `coder`/`devops` implementation; `analyst` independent code review
(`docs/reviews/cpg-followups-impl.md`, **approve**, Pass 2 after one Major finding on C-314/C-315
re-fix); `cobb` skill/doc review (`docs/reviews/cpg-followups-skills-impl.md`, **approve**, one
Major self-caught finding on C-319 wording, fixed in place).

**Test suite (host venv):** `cypher-mcp/.venv/bin/python -m pytest -q` → **67 passed, 7 deselected**
(offline default run); with `-m live` selected, the 7 live-marked tests pass (67 deselected). No new
failures introduced.

**Documentation fix:** `cypher-mcp/README.md` lines 434–439 updated from present-tense warning about
PID-1 collision to past-tense reflection that the issue is fixed by C-321.

## 2026-08-08 — C-311 follow-up: tightened the pipeline.sh --reset match after review; fixed a stale C-312 owner

Same-day follow-up to the C-309/C-311 fix below (commit `6ab4ffe`). `analyst`'s independent review
(`docs/reviews/safety-net-guard-fixes.md`, verdict approve, no blockers) flagged one non-blocking
finding: the new `guard-destructive-ops.sh` branch matched `pipeline.sh` as a bare, unanchored
substring, so it also fired on unrelated commands merely containing "pipeline.sh" and "--reset"
(confirmed live with `mypipeline.sh --reset`). The stakeholder asked for it tightened.

**Fix:** added a left token-boundary requirement on the `pipeline.sh` basename (start-of-string or
non-alphanumeric immediately before it) — rejects the confirmed false positive without requiring
any specific directory prefix. Deliberately **not** anchored to the full
`skills/joern-cpg/scripts/` path: the skill's own documented usage
(`scripts/pipeline.sh <source> ...` in `skills/joern-cpg/SKILL.md`) is written cwd-relative, so a
real invocation may legitimately appear in the Bash command text as `scripts/pipeline.sh`,
`./pipeline.sh`, or bare `pipeline.sh` depending on the caller's cwd — anchoring on the full path
would have risked a false negative on exactly the gap C-311 exists to close. Re-verified with
synthetic PreToolUse payloads: every realistic invocation shape (full repo-root path,
`bash`/`sh`-prefixed, SKILL.md's documented cwd-relative form, bare basename, absolute path)
still asks; `mypipeline.sh --reset` now passes through clean; a prose/argument mention of the
real path (e.g. inside `grep`/`echo`) still asks — accepted as inherent to command-text matching
and shared by the pre-existing `GRAPH.DELETE`/`FLUSHALL` branches, not a regression.

**Pass-2 correction, same day.** The re-review (`docs/reviews/safety-net-guard-fixes.md`,
revised — verdict *needs changes*) caught that the tightened regex, as first written, was one
alternation (`pipeline\.sh.*--reset|--reset.*pipeline\.sh`) whose left- and right-boundary groups
could both need to consume the *same* single-space separator when the tokens sat right next to
each other — so `--reset pipeline.sh` (bare basename, flag before the name) silently stopped
matching, a real regression against the already-approved `6ab4ffe`, and falsified this entry's
"before or after the path" claim above. Rated major, not blocker — no realistic single command
can put `--reset` textually before a *bare* `pipeline.sh`, since the executable has to precede
its own flags — but the written claim was wrong regardless. **Fixed:** replaced the one
intertwined alternation with two independent `grep` checks ANDed together (`pipeline.sh` present,
basename-anchored, AND `--reset` present as its own token), so each boundary consumes its own
separator no matter which token comes first or how far apart they sit. Re-verified through the
actual script (`bash claude/scripts/guard-destructive-ops.sh`, not a standalone shell
`grep -qiE` — this sandbox's interactive `grep` is shadowed by `ugrep` with different ERE
semantics than the GNU grep the script subprocess actually runs) against the full matrix:
`pipeline.sh --reset`, `--reset pipeline.sh` (the regression case, now asks correctly),
`scripts/pipeline.sh --reset`, `bash .../pipeline.sh --reset`, absolute path, `sh`-prefixed, and
the negative `mypipeline.sh --reset` (still does not ask); all pre-existing branches and the
fail-open malformed-stdin contract re-verified unchanged.

**Also fixed in passing:** `docs/BACKLOG.md`'s C-312 entry still listed `Owner: joern` — that
agent was retired into `graph-dba` in commit `cbf26c4` (the same fact C-309(a) already cited).
Corrected to `graph-dba`, which now drives the `joern-cpg` skill's pipeline that C-312 concerns.

**Confined to `claude/scripts/guard-destructive-ops.sh` and `docs/BACKLOG.md` — no other script,
hook contract, or the `audit-team.sh` fix from earlier today touched.**

## 2026-08-08 — Two safety-net script gaps closed: audit-team.sh untracked-file blindness, guard-destructive-ops.sh wrapped-delete blindness (C-309, C-311)

`claude/scripts/audit-team.sh` check 7 (personal-info leak scan) and
`claude/scripts/guard-destructive-ops.sh` (destructive-ops PreToolUse guard) each had a hole in
their own safety net.

**C-309 (two parts, both closed).** Part (a) — five pre-existing home-path/username leaks the
backlog had flagged — turned out to already be genericized as fallout from earlier, unrelated
work (`claude/joern/kaizen/inbox.md` no longer exists; the joern agent folded into `graph-dba` in
commit `cbf26c4`); confirmed clean by direct grep and a green `audit-team.sh` run, so this closed
as bookkeeping with **no code change**. Part (b) was real: check 7 scanned via `git grep`, seeing
tracked files only, so a brand-new file leaking an identifier passed the gate silently until its
first commit. Fixed by unioning `git ls-files --cached` with `git ls-files --others
--exclude-standard` before grepping, so untracked-but-not-gitignored files are covered too.
Verified by planting an untracked file containing `$HOME` under `claude/`, confirming the gate
FAILed, then removing it and confirming `RESULT: PASS` returned.

**C-311.** `guard-destructive-ops.sh` matches the literal Bash command string for destructive ops
(`GRAPH.DELETE`, `FLUSHALL`/`FLUSHDB`, `docker rm -f`, volume wipes), but
`skills/joern-cpg/scripts/pipeline.sh --reset` runs `GRAPH.DELETE` *inside* the script — the
guard never saw the string, so the graph could be deleted with zero human approval. Added a
wrapper-match branch (matching `pipeline.sh` + `--reset` in either token order) alongside the
existing patterns, with a reason string naming it as a wrapped `GRAPH.DELETE`; commented in place
that this ad-hoc match should be replaced by a documented wrapper-registry convention if a second
such wrapper ever appears (re-grepped `skills/*/scripts/` and confirmed `pipeline.sh` is still the
only one today). Verified with manual PreToolUse-payload tests covering both `--reset` orderings,
the no-`--reset` case, an unrelated benign command, and all pre-existing patterns — all behaved as
expected.

Also updated `claude/AGENTS.md`'s "Hook machinery" section to mention the new wrapper pattern.
**Both fixes confined to `claude/scripts/audit-team.sh` and
`claude/scripts/guard-destructive-ops.sh` — no other script or hook contract changed.**

## 2026-07-30 — CPG getting-started manual, reviewed and behavior-verified (doc-only)

New `docs/manuals/cpg-getting-started.md` — the component's first end-user-facing manual,
walking a reader through readiness checks, the read-only `mcp__cypher__query` tool, and routing
CPG-build requests to `graph-dba` — authored by `tico` (commit `814c954`). Independently
reviewed by `analyst` for factual/architectural accuracy (`docs/reviews/cpg-getting-started.md`,
**approve with suggestions**, no blocker; commit `15d3ad5`) and behavior-verified by `qa-engineer`
by driving the manual's walkthroughs against the running tool
(`docs/test-plans/cpg-getting-started.md` / `docs/test-reports/cpg-getting-started-report.md`,
commit `4fe43a0`) — 1 real defect found: **DEF-001**, the manual's claim that "the underlying
count is always the true one" is false above FalkorDB's 10,000-row `RESULTSET_SIZE` default cap.
DEF-001's wording was folded back into the manual the same day (commit `27ec883`). **Doc-only —
no source, test, script or container touched.**

## 2026-07-27 — Documentation reference & naming convention adopted (C-322, doc-only)

The repo carried **two silently competing anchoring conventions** for citing a document, and no
stated rule for naming one. `docs/plans/doc-reference-convention.md` (v1.4, twice reviewed —
`docs/reviews/doc-reference-convention.md`) settles both, and it is now in force: root `AGENTS.md`
states the citation spelling, the filename grammar, the closed role set, the collision rules and a
3-field header block; the producing agent prompts point at it; and every active feature document
opens with a canonical `Status:` line. **Doc-only — no source, test, script or container touched.**

**The rulings, one line each:**

- **D4 — a document that freezes no longer moves.** `Status: archived` in its own header block
  replaces the `git mv` into `archive/` **and the inbound-link repair that move required**. The
  existing `archive/` trees become read-only history of the previous convention: nothing moves into
  them again and nothing is un-archived.
- **D1 — no clickable-link mandate.** A citation is a **backticked path from the repo root**. A
  markdown link is permitted and never required; if one is written its target must be **relative**,
  never `/docs/…` — a leading slash resolves against the filesystem root, which an agent cannot
  follow.
- **D6 — the filename grammar is adopted**, forward-only:
  `<component>/docs/<kind>/<topic-slug>[-<role>].md`, a closed role set, and a prohibition on an
  `m<digit>`/`k<digit>`/date **prefix** (the token may sit *inside* the slug when the topic genuinely
  is a milestone). **Zero renames** — an existing `m<n>-` prefix is part of a name, not a lifecycle
  claim.
- **D2 and D3 taken by default.** The link checker stays optional and gates nothing (D2); the
  unauditable baseline is retired rather than replaced (D3).

**The counts recorded here, and only these.** D3 admits a number into this file only if a
**committed** artifact regenerates it in one line:

| Count | Value | Regenerated by |
|---|---:|---|
| Composed-form references — a backticked path *label* wrapped in a markdown link, i.e. the path written twice on one line | **153** | ``git grep -ohE '\[`[^`]+\.md`\]\([^)]+\)' -- '*.md' \| wc -l`` |
| Milestone-prefixed documents | **36** | ``find . -path '*/docs/*' -name '*.md' \| grep -cE '/m[0-9]-'`` |
| Active documents lacking a canonical `Status:` | **25 → 0** | the done-condition loop in `docs/plans/doc-reference-convention.md` §12 step 3 |

**The exclusion rules, stated beside the counts — they are what makes each number a choice rather
than a fact.** (a) **Placeholder basenames** (`x.md`, `relative.md`, `<slug>.md`) and (b)
**illustrative paths** — a path written to demonstrate a spelling rather than to cite a document —
are excluded from any *defect* count; without the rule, a document *about* link syntax is flagged
once per example it contains. The composed-form figure above applies **neither** exclusion: it is
the raw repo-wide count, and **8 of the 153 are `docs/plans/doc-reference-convention.md`'s own
illustrations of the form**, leaving **145** real citations. The assessment measured a lower figure
while that plan was still untracked; **the one-liner is the authority, not the prose.**

**Deliberately not recorded here: the three scratch-script figures** — dead path-bearing citations,
missed archival repaths, and the broken-link count — which the assessment produced with a script it
did not commit. No committed artifact regenerates them, which is the same objection that retired the
earlier "unresolved backticked strings" baseline. They stay in
`docs/plans/doc-reference-convention.md` §1, attributed to that script.

**The qualitative findings, which is what the rest of the assessment is:**

- **Two anchoring conventions coexist.** Almost all citations are backticked path strings, written
  from the repo root in some files and from the module root in others. The module-anchored ones do
  not resolve for an agent reading from the repo root — a live correctness defect independent of
  archiving. The convention picks repo-root anchoring and normalises the **live guidance** files
  only.
- **Archival rot is confined to dated records.** References to a pre-move path survive almost
  entirely in point-in-time documents, where the pre-move path is arguably correct as written. Only
  the forward-looking ones are repathed.
- **The composed form is the repo's only source of broken links.** Every broken relative link the
  assessment found in the tracked tree was that spelling, with the two halves disagreeing — which is
  precisely why D1 declines to mandate it. The three real ones are fixed here; the survivor is an
  illustrative fake target in an agent inbox note.

**Not done, on purpose:** no renames (zero `git mv`), no hook edits, no CI gate. The bulk repath of
the remaining module-anchored references is filed as **C-323 — deferred, not scheduled**.

## 2026-07-26 — M3-close documentation-archival sweep (doc-only)

Housekeeping pass following **milestone M3 — CPG query access via MCP ✅ (delivered 2026-07-25)**:
its completed acceptance artifacts move to `docs/archive/` per the module documentation convention
([root `AGENTS.md`](../AGENTS.md) → "Module documentation convention"). This creates the
component's **first `docs/archive/`**; `falkor-chat/docs/archive/` is the shape followed — bare
`archive/<same-subdir>/` trees, no index file, no status banner stamped into the moved documents.
**Doc-only — no source, test, script, image or container touched** (every path in the diff ends
in `.md`; git shows two renames plus link edits and this entry).

**Moved (via `git mv`, history preserved) — 2 files:**

- **1 test-plan** `docs/test-plans/ → docs/archive/test-plans/`: `cpg-query-access.md`.
- **1 test-report** `docs/test-reports/ → docs/archive/test-reports/`: `cpg-query-access-report.md`.

This also closes review finding **m-26** in `docs/reviews/cpg-mcp-containerization.md`, which
proposed exactly this ("archive the M3 test-plan/test-report pair now that M3 has closed, fixing
inbound links in the same change") as the cleaner of its two options.

**Links fixed in the same change — 22 path strings, both directions:**

- **9 outbound, inside the moved pair.** Both files sit one level deeper, so their `../plans/`,
  `../requirements/` and `../reviews/` links became `../../`. Their links *to each other*
  (`../test-plans/`, `../test-reports/`) are correct **unchanged**, because both moved together —
  those were verified, not assumed. The report's §7 "Artifacts" self-citations were repathed to
  `docs/archive/…`, and one prose citation lacking a `docs/` prefix (`requirements/cpg-query-access.md`
  in the addendum) was normalised to the full repo-root form.
- **13 inbound, across 6 live documents**: `docs/BACKLOG.md` 1 (the M3 acceptance link),
  this file 2, `docs/plans/cpg-query-access.md` 4, `docs/plans/cpg-query-access-coordination.md` 2,
  `docs/requirements/cpg-query-access.md` 1, `docs/reviews/cpg-mcp-containerization.md` 3.
  Several are **prose citations, not markdown links** (`§7` artifact lists, S9 step text, m-26's
  evidence lines) — repathed too, since a reader follows a bare path exactly as far as a link.

**Verified, not eyeballed.** A resolution script walked every relative markdown link and every
backticked repo-root `*.md` path in all tracked `*.md`: **19 references involve the archived pair,
0 unresolved**. Repo-wide totals are **identical to `HEAD`** (3 pre-existing broken links, all in
`falkor-chat/docs/BACKLOG.md`, unrelated; 442 unresolved backticked strings before **and** after),
so the pass introduced no new dangling path. `claude/scripts/audit-team.sh` unchanged at the known
C-309a baseline (2 FAILs: username + home path in tracked files).

**Deliberately left active (not archived).** `docs/requirements/cpg-query-access.md` — still `cpg/`'s
entry doc in the root `AGENTS.md` component table, and the standing contract for the read path;
`docs/plans/cpg-query-access.md`, `docs/reviews/cpg-query-access.md` and
`docs/plans/cpg-query-access-coordination.md` — the M3 design/review/coordination set, whose §4.4 is
still cited as the live rendering authority (C-313) and which the open C-314…C-316 cleanups reference;
and the whole C-320 containerization set (`docs/plans/cpg-mcp-containerization.md` and
`docs/reviews/cpg-mcp-containerization.md`), which is current work, not a closed milestone.
**[Corrected 2026-07-27]** `docs/test-plans/` and `docs/test-reports/` do **not** survive as empty
directories — git tracks no empty directory, so moving each one's single file out removed the path
itself. Neither exists in the tree; `falkor-chat/docs/` is the same.

## 2026-07-26 — `--verify-inputs` no longer answers "OK" for a line-continued `COPY` (C-320 review follow-up) ✅

The `analyst` review of the delivered C-320 change (Part III of
`docs/reviews/cpg-mcp-containerization.md`, *approve with suggestions*, no blocker) found one must-fix.
This is that fix plus the doc corrections; no design decision moved.

- **The defect (M-7).** `build.sh --verify-inputs` parsed the Dockerfile **line by line**, so a
  `\`-continued `COPY` was invisible to it and the check answered *"--verify-inputs OK"*. Reproduced
  against the shipped script: appending `COPY requirements.txt \` / `     setup.sh /app/` to the
  Dockerfile passed with exit 0, while the single-line control `COPY setup.sh setup.sh` correctly
  failed. That is the **one direction that costs correctness**: the file lands in the image, the
  content hash does not move, `docker image inspect` hits, and the launch path serves an image without
  the change — the exact failure the hash exists to make unrepresentable. `--verify-inputs` is the only
  mechanism enforcing that invariant, which `Dockerfile`, `image-tag.sh` and `README.md` all state as
  absolute. Nothing was wrong in the committed tree (no continued `COPY` in it); it was a trap for the
  next editor.
- **The fix** — the `awk` parse now joins continuations (and drops comment lines, which Docker also
  permits *inside* a continuation) before any rule looks at a `COPY`. Same pass: `COPY --from=<stage>`
  is skipped, because its sources come from another build stage and were being misreported as missing
  build-context files — a wrong diagnostic on the natural next edit to a multi-stage Dockerfile.
- **The regression is checked in, because a silent false pass is undetectable without one.**
  `cypher-mcp/tests/test_build_inputs.py` (9 cases) runs `--verify-inputs` against a throwaway copy of
  `cypher-mcp/` in pytest's `tmp_path`: the unmodified tree passes and writes nothing to stdout; the two
  continued-`COPY` forms and the single-line control all fail with the offending operand named; a
  *covered* continued `COPY` still passes; `COPY --from=` is accepted; and the directory rule (M-4)
  keeps its cover. Proven to catch the bug: run against the pre-fix `build.sh`, exactly the two M-7
  cases and the `--from=` case fail. It needs no Docker and never touches the tracked tree.
  It lives in `tests/` — the component's only automatically-run signal — but is the one **host-only**
  module: `.dockerignore` deliberately keeps the build tooling out of the build context, so
  `conftest.py` does not collect it when `build.sh` is absent. Not collecting (rather than skipping)
  keeps the in-image gate's counts **exactly** what they were, so a real regression there still shows
  as a diff. Host: **62 passed, 7 deselected** / **7 passed, 62 deselected**. In-image, unchanged:
  **53 passed, 7 deselected** / **7 passed, 53 deselected**.
- **Doc corrections** — `docs/BACKLOG.md`'s C-320 entry claimed "no registry contact" unqualified
  (true on a hit; a miss builds and does pull); `docs/archive/test-plans/cpg-query-access.md`'s environment
  table still recorded the wiring as `run.sh`; and the plan's §12 M-4 row claimed the hash walk applies
  `.dockerignore`'s exclusions when it applies two of the three (`.pytest_cache` is not excluded —
  safe direction, filed on C-321).
- **Deferred by stakeholder decision, recorded on C-321 (M-8).** The autobuild calls
  `build.sh --runtime-only` without `CYPHER_MCP_NO_PULL`, so a hash miss puts an unbounded Docker Hub
  pull inside the 30 s MCP startup budget — and because the hash covers `tests/`, `pytest.ini` and
  `requirements-dev.txt` while the *runtime* stage COPYs none of them, a test-only edit forces a
  rebuild of a byte-identical runtime image. C-321 already edits `tests/test_server.py`, so it will
  trigger exactly this; the finding, the reason it belongs there and the cheapest fix
  (`CYPHER_MCP_NO_PULL=1` on the autobuild call) are now on that entry, together with the review's other
  one-line `image-tag.sh` minors. **Not implemented here.**
- **Verified** — the images were rebuilt at the new hash (`ba910c48571d` → `3f825c8afe4f`; the tag
  moves only because of the two `tests/` changes — `build.sh` is not a hash input), so the wired path
  does not pay for a build at the next session start. Full protocol handshake through
  `cypher-mcp/docker-run.sh`: ids 1–3 answered, `MATCH (m:METHOD) RETURN count(m)` on `cpg_falkorchat` →
  **1968**, stdout pure JSON. `docker ps -a --filter label=cypher-mcp=1` shows one `Up` container (this
  session's own server, on the pre-change tag) and **no `Exited`/`Created`** entry, i.e. no orphan.
  `GRAPH.LIST` still the same five graphs, no `_cypher_mcp_selftest_*` residue; `falkordb-dev` and
  `falkordb-data` untouched. `claude/scripts/audit-team.sh`: **no new failures** — the same two
  pre-existing C-309a leaks, in none of the files this change touches (the new file is untracked, so
  it was grepped directly for all five personal identifiers: clean).

## 2026-07-26 — The `cypher` MCP server is containerized (C-320) ✅

A clone now needs **Docker**, not a correctly built local Python 3.12 venv, to answer CPG queries.
The tool contract did not change — one tool, two parameters, read-only, same output format — and
`server.py` was not touched. `.mcp.json` changed by exactly two lines.

- **What shipped** — `cypher-mcp/Dockerfile` (multi-stage: `runtime` carries `server.py` and runtime
  deps only, `test` adds pytest and the suite; non-root `appuser`; `python:3.12-slim` following
  `falkor-chat/Dockerfile`; **no `EXPOSE` and no `HEALTHCHECK`** because this is a one-shot stdio
  process, not a service, and for the same reason **no Compose service** — `falkor-chat/compose.yaml`
  already defines a `falkordb` service that would bind a *second* engine on `:6379` over the same
  volume). Plus `.dockerignore`, `image-tag.sh` (sourced), `build.sh`, `docker-run.sh`.
- **The launch gate is a content hash, and that is the load-bearing decision.** `cypher-mcp:<hash12>` is
  a SHA-256 over every build input; `docker-run.sh` does one `docker image inspect` (~0.05 s, purely
  local) and builds **only on a miss**. The first design had the wrapper run a cached `docker build`
  on every launch; measurement killed it — **a warm, fully-cached BuildKit build still makes a Docker
  Hub `load metadata` round trip every single time** (0.5 s, essentially the whole build cost) unless
  the base image is in the local **image store**, which a BuildKit build does *not* populate. That
  would have made every session start depend on Hub reachability, a straight regression against the
  venv path, which needs no network at all. Verified end-to-end: in a network namespace with no
  connectivity and no DNS, the full handshake still returned real rows. Because the tag *is* the
  bytes, "missing" and "stale" become the same question, and two concurrent sessions can never
  clobber each other's image.
- **Networking** — default bridge + `--add-host=host.docker.internal:host-gateway`, riding the host
  port `falkordb-dev` already publishes. **The shared FalkorDB container and the `falkordb-data`
  volume were not touched, restarted or reconfigured** (`StartedAt` and `RestartCount 0` unchanged
  throughout). `--network host` was rejected as maximal privilege for one outbound connection, and
  behaves differently under Docker Desktop; a shared user-defined network was rejected because it
  needs either re-creating the shared container (`falkor-chat` + `salesperson` depend on it) or a
  manual, non-persistent `docker network connect`.
- **Lifecycle, measured** — `--init` is *required*, not defensive: PID-1 `python` **ignores
  `SIGTERM`** (still running a minute later), so without tini the harness's shutdown sequence cannot
  stop it. `--label cypher-mcp=1` makes any leak findable, `--rm` reaps, and **no `--name`** because a
  fixed name would collide across the concurrent sessions this repo encourages. `--read-only
  --tmpfs /tmp` was adopted only after probing every tool-body path under it.
- **Two implementation-time finds, both fixed here.** Docker's bare `-e VAR` form does **not** fall
  through to the image's `ENV` when the variable is unset in the caller's environment — it **deletes**
  it in the container, which silently left `server.py` on its `127.0.0.1` default, i.e. the container
  talking to itself. Env vars are now forwarded only when actually set. And `CYPHER_MCP_IMAGE`, which is
  documented to *bypass* the hash gate, still fell into the autobuild branch on a miss and then failed
  with docker's bare `No such image`; it now short-circuits with a curated message.
- **The host venv path is retained** (`setup.sh`, `run.sh`, `.venv`) and re-documented as (a) the fast
  regression loop and (b) the fallback. Both regression commands are unchanged and still green:
  `cypher-mcp/.venv/bin/pytest cypher-mcp/tests -q` → **53 passed, 7 deselected**; `-q -m live` → **7
  passed, 53 deselected**. The same suite **inside the image** gives byte-identical counts, which is
  the control against the two paths drifting. Rollback is those two `.mcp.json` lines plus a restart.
- **Measured** — connect through the wrapper, spawn → `initialize` + `tools/list`: **median 1.47 s**
  over 7 runs (1.40–1.58), i.e. **4.9 % of the 30 s startup budget**. That budget was *verified*, not
  assumed, closing an ambiguity between the official env-var table and its prose: `MCP_TIMEOUT=1
  claude mcp list` → *"connection timed out after 1ms"*, while `MCP_CONNECT_TIMEOUT_MS=1` still
  connected. **`MCP_TIMEOUT` is the startup knob**; `.mcp.json`'s `"timeout": 60000` is the
  per-tool-call wall.
- **Design & review** — `docs/plans/cpg-mcp-containerization.md` (v3) and
  `docs/reviews/cpg-mcp-containerization.md` (two `analyst` passes: *needs changes* on v1, then
  *approve with suggestions* on v2). Backlog: **C-320** ✅, new **C-321** (the live suite's
  `os.getpid()`-derived scratch-graph name collapses to the constant `_cypher_mcp_selftest_1` inside a
  container — test code, so out of scope here and worked around by documentation plus a residue
  check). **C-310 is not absorbed**; no OpenCode/Kiro config was written.

## 2026-07-25 — M3: CPG query access — the MCP read path ✅

Asking the code graph a question is now **one tool call**, not a hand-assembled shell command.
`mcp__cypher__query(graph, cypher)` replaces `redis-cli GRAPH.QUERY` on the CPG **read** path:
the graph key and the Cypher text are parameters, so nothing has to survive a shell layer.

- **`cypher` MCP server** (`cypher-mcp/`) — a Python **FastMCP** stdio server exposing **exactly one**
  read-only tool over `GRAPH.RO_QUERY`, with `setup.sh`, `run.sh`, a README and a pytest suite
  (**53 offline / 7 live** — the component's only regression signal). Semantics: read-only;
  **`EXPLAIN`-only, `PROFILE` removed** (decision D4 — `GRAPH.PROFILE` *executes* the query
  including writes, so routing to it from a `readOnlyHint=True` tool was a read-only hole;
  `graph-dba` keeps `PROFILE` via `redis-cli`); the `PROFILE` refusal is comment-blind, because
  `/* c */ PROFILE …` through raw `GRAPH.RO_QUERY` really does return results; a typo'd graph name
  returns a curated not-found listing the loaded graphs and **does not materialise an empty key**
  (closing the known FalkorDB quirk); truncation is **display-only** (200 rows / 300-char cells /
  30,000 chars) with the notice repeated as the first *and* last line.
- **Wiring** — repo-root `.mcp.json` (`bash -c 'exec "$CLAUDE_PROJECT_DIR/cypher-mcp/run.sh"'`, no
  absolute paths) plus `enabledMcpjsonServers` in `.claude/settings.json`. This is the repo's
  **first MCP wiring, and it is Claude-Code-only** — OpenCode and Kiro configure MCP through their
  own files and neither is wired (backlog **C-310**), so `redis-cli GRAPH.QUERY` remains their only
  path and stays documented as the fallback everywhere.
- **Consumers** — `mcp__cypher__query` added to the `analyst` and `architect` `tools:` allowlists
  (without which the tool is invisible to them; `qa-engineer` declares none and inherits) and to
  `skills/cpg-analysis/SKILL.md` `allowed-tools`, with §1 rewritten around the tool.
  `skills/agent-standards/claude-code.md` §MCP was rewritten and an **OpenCode MCP** section added,
  recording the divergences and the cross-tool rule that **MCP wiring does not port**.
- **`joern-cpg-pipeline.md` FR-9 reversed** — it had chosen `redis-cli` *"over MCP tool"*; it now
  routes through `mcp__cypher__query` and points at `docs/requirements/cpg-query-access.md`, with
  `redis-cli` as the documented fallback (**AC-4**).
- **Build, not buy** — the official `@falkordb/mcpserver` v1.3.0 exposes 7 tools including
  `delete_graph` with no tool filtering (a flat FR-2 violation) and needs Node ≥18, absent on the
  Linux side; **reversal trigger:** an upstream server that can be filtered to one read-only tool.
- **CPG rebuilt** (stakeholder-authorised destructive rebuild, decision D1) from
  `falkor-chat/server/{falkorchat,tests}`. **New baseline for `cpg_falkorchat`: 110,048 nodes ·
  734,929 edges · 1,968 METHODs · 1,019 test-file METHODs (512 `test_*`) · direct callers of
  `post_message` = 21 · test-gap = 50 rows / 43 distinct names** (the pair does not collapse to one
  number).
  ⚠ **These figures supersede the M2 numbers below** (79,581 nodes / 522,182 edges; test-gap 39
  rows / 32 distinct names). Those describe a specific build of a *moving* source tree — 8 commits
  have landed in `falkor-chat/server` since — not a property of the access mechanism. They are not
  a target and must not be iterated toward.
  The M2 entry stays as written; it was true when written.
- **Acceptance: PASS WITH DEFECTS** (`docs/archive/test-reports/cpg-query-access-report.md`, 23 cases,
  22 pass / 1 fail). **AC-1** (one tool call, zero shell quoting; 1 tool / 2 parameters at protocol
  level), **AC-2** (multi-line ≡ single-line, byte-identical row bodies) and **AC-4** pass.
  The one failing case (TP-010) was **DEF-1**, a conflict between two approved specs — AC-3's
  *"byte-identical value sets"* vs plan §4.4's `repr` rendering for list/map cells, which cannot
  both hold for any query projecting a non-scalar. 5 of 6 tool-vs-`redis-cli` pairs were
  byte-identical; the sixth (RCA data-flow, projecting `labels()`) returned the same 44 rows in the
  same order with identical values and differed only in list syntax.
- **DEF-1 ruled the same day (stakeholder decision D5, Option A) → C-313 closed.** **AC-3 is
  narrowed to values + row counts + ordering**, excluding the display rendering of non-scalar cells,
  with plan §4.4 named as the authority for how a cell is rendered — a **specification
  reconciliation, not a code fix**: the alternative (re-rendering lists `redis-cli`-style) was
  rejected and **no source changed**. **AC-3 passes** under the reconciled wording, so
  **AC-1…AC-4 are all met**. The test report keeps its original results and verdict as the dated
  execution record, with the ruling appended as an addendum. DEF-2/DEF-3/DEF-5 remain low-severity
  cleanups (C-314/C-315/C-316).
- **Known limits:** Claude-Code-only wiring; read-only; `EXPLAIN`-only; display-only truncation;
  non-scalar cell rendering diverges from `redis-cli`; the transitive upward call-closure query is
  deferred to **C-308** (D3 — this feature changed how Cypher is *transmitted*, not how powerful it
  is). Also learned, and bigger than this feature: `FILENAME` is **relative to the Joern parse
  root**, so the parse root alone silently decides whether every `STARTS WITH 'tests/'` recipe
  filter works — and the failure is invisible in node/edge counts. That, not the missing test
  sources, is why the pre-rebuild graph was useless; a post-load check is filed as **C-312**.

**Items delivered (C-301…C-307).** C-301 MCP server (`cypher-mcp/`) · C-302 harness wiring
(`.mcp.json`) · C-303 skill surface · C-304 agent wiring & catalogs · C-305 requirements
reconciliation · C-306 CPG rebuild, fresh baseline, live acceptance · C-307 knowledge capture into
`skills/agent-standards/`. **Follow-ups, all closed:** C-308 bounded transitive upward call-closure
query · C-309 `audit-team.sh` untracked-file blindness · C-311 `guard-destructive-ops.sh` blind to
script-wrapped deletes · C-312 `FILENAME` post-load verification · C-313 DEF-1 (AC-3 reconciled by
D5) · C-314 map-valued cells leaking client type · C-315 booleans rendering Python-style · C-316
DEF-5 char-cap probe · C-317 DEF-4 dangling `C-308` citation · C-318 pin the server `instructions=`
string · C-319 document `enabledMcpjsonServers` approval scoping · C-320 containerize the server ·
C-321 both halves closed · C-322 documentation reference & naming convention. **Still open in
`docs/BACKLOG.md`:** C-310 (OpenCode + Kiro wiring), C-323 (bulk repath — deferred, do not
schedule).

Delivers M3 (FR-1…FR-6 / AC-1…AC-4 of `docs/requirements/cpg-query-access.md`, superseding FR-9 of
`joern-cpg-pipeline.md`) — items **C-301…C-307**, follow-ups **C-308…C-319** in
[`BACKLOG.md`](./BACKLOG.md). Consumer skill was M2 (2026-07-19); producer pipeline M1 (2026-07-17).

## 2026-07-19 — M2: CPG consumer skill (`cpg-analysis`) ✅

The **consumer** side of the component: one `cpg-analysis` skill teaches the agent team to
query a loaded CPG in FalkorDB with Cypher (`redis-cli GRAPH.QUERY`), closing the M2 gap.

- **`cpg-analysis` skill** (`skills/cpg-analysis/`) — lean `SKILL.md` core (connection idiom,
  silent-failure gotchas, shared traversal idioms: `CONTAINS`→`CALL`, `REACHING_DEF`,
  interprocedural bridge) plus four on-demand `references/` recipes: **impact-analysis**
  (callers/callees + transitive reach), **rca** (data-flow slice + cross-file symbol def/ref),
  **code-review** (taint to risky sinks), **test-gap** (production methods outside the
  test-reach closure). Cites the single canonical schema
  `skills/joern-cpg/references/cpg-model.md` (FR-14) — no duplicated schema; C-201 added a
  "Consumer-query facts" section there.
- **Consumers wired** (C-207): CPG-capability lines added to the `analyst`, `architect`, and
  `qa-engineer` routing descriptions (skill owned by `graph-dba`).
- **Satisfies FR-9…FR-14 / AC-2…AC-8.** Live-verified against `cpg_falkorchat` (79,581 nodes /
  522,182 edges — a Python CPG of `falkor-chat/server/{falkorchat,tests}` via `pysrc2cpg`):
  AC-2 callers=21; AC-3 transitive reach; AC-4 `REACHING_DEF` backward slice; AC-5
  `hybrid_search` cross-file def/ref; **AC-6 independent cold invocation by `analyst` passed on
  all four recipes** (correct results without hand-knowing the schema); AC-7 taint both
  directions (clean=none is a true clean with a documented coverage caveat); AC-8 test-gap =
  **39 untested-method sites / 32 distinct names**.
- **Reviews:** plan Gate-1 (`docs/reviews/m2-cpg-analysis.md`) and skill Gate-2a
  (`docs/reviews/m2-cpg-analysis-skill.md`) both **approve with suggestions**; cobb standards
  Gate-2b **accept**. All suggestions folded in.
- **Known limits:** verification is **Python-only** (JS/TS frontends not exercised);
  `REACHING_DEF` is intraprocedural in this CPG; deep interprocedural taint routes to the
  `joern` agent's `reachableBy`.

**Items delivered (C-200…C-208).** C-200 requirements pass for the two scope extensions ·
C-201 adopt the schema contract · C-202 skill core (`SKILL.md`) · C-203 recipe: impact-analysis ·
C-204 recipe: rca · C-205 recipe: code-review · C-206 recipe: test-gap · C-207 agent wiring ·
C-208 catalog & doc sync.

**The access-mechanism decision (user, 2026-07-18, resolving OQ1)** — one `cpg-analysis` skill, not
four sibling skills: a lean `SKILL.md` core plus four on-demand `references/` recipes, keeping the
CPG schema contract in one place so it cannot drift four ways. `graph-dba` owns it (it queries a
loaded FalkorDB graph with Cypher), `cobb` vets it against skill standards, `teco` coordinates.
Renamed `cpg-test-coverage` → `cpg-test-gap`: a static CPG has structural reachability, not runtime
coverage. Carried in `docs/requirements/joern-cpg-pipeline.md`, which is its authoritative home.

Delivers M2 (FR-9…FR-14 / AC-2…AC-8). Producer pipeline was M1 (2026-07-17).

## 2026-07-17 — M1: Producer pipeline (CPG build → FalkorDB load) ✅

First milestone: the **producer** side of the component — turn any source repository into a Code
Property Graph and materialize it in FalkorDB so the code graph is traversable with Cypher.
Delivered as commit `b2b9a6e` and **live-load verified**.

- **`joern` agent** (`claude/joern/`) — CPG specialist that operates the Joern toolset in the local
  Linux environment: builds CPGs with `joern-parse`, queries via the REPL/CPGQL (AST·CFG·CDG·DDG·PDG,
  call graphs, data-flow & taint), exports (neo4jcsv), transforms to FalkorDB-dialect Cypher, and
  ingests end-to-end.
- **`joern-cpg` skill** (`skills/joern-cpg/`) — the scripts and contract the agent drives:
  `pipeline.sh` (build → export → transform → optional load), the CPG→FalkorDB model (shared
  `:CpgNode` label + `CpgNode(id)` index, UPPER_CASE property keys, real booleans), and a CPGQL
  cheat-sheet. Schema/model reference: `skills/joern-cpg/references/cpg-model.md`.
- **Satisfies FR-1** (extract a CPG and load it into FalkorDB) and **AC-1** (a run yields a
  queryable CPG in FalkorDB). Verified against `falkordb v4.18.11`, Joern v4.0.579, JDK 21.

**Follow-up C-101 — loader `MAX_ARG_STRLEN` failure + masked exit code.** ✅ Closed in commit
`e773060` on this same date, and found already-resolved on 2026-08-21 during a doc-accuracy pass —
the backlog entry had simply never been flipped. `cpg-to-falkordb.py --load` streams every statement
over **one persistent RESP socket** (`load_statements()`) instead of spawning a `redis-cli` per
statement, so there is no argv at all and `MAX_ARG_STRLEN` is sidestepped by construction (a
stronger fix than the stdin-`-x` workaround originally proposed), which also killed the
connection-reset storm the old path caused; and the loader now `sys.exit(1 if failed else 0)`s under
`pipeline.sh`'s `set -euo pipefail`, so a real failure count aborts loudly instead of the old masked
exit 0. Verified end-to-end on `falkor-chat/server/falkorchat`: 453/453 statements at batch 500 —
the exact batch size the old path died on — landing 29,447 nodes / 185,517 edges.

Consumer-side querying (letting `analyst`/`architect`/`qa-engineer` use the loaded CPG) was the next
milestone — **M2** (C-200…C-208), delivered 2026-07-19.
