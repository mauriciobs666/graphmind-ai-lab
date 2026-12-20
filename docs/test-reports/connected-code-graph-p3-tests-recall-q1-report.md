# Connected code graph P3 D-9 (AC-14 recall): Q1 closing re-run, test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9) · **Extends:** `docs/test-reports/connected-code-graph-p3-tests-recall-report.md` · **Reviews:** `docs/reviews/connected-code-graph-p3-tests-recall.md`

Plan: `docs/test-plans/connected-code-graph-p3-tests-recall.md` section 8 (TP-Q1-01..11); design: `docs/plans/connected-code-graph-p3-tests-recall.md` row Q1, 2.2 to 2.5. Every figure below was read from this run's command output (files under the QA scratch `/tmp/claude-1000/s/545725601446/scratchpad/q1/run/out/`). A fresh `qa-engineer` instance; I wrote none of the code.

## 1. Summary

**CPG:** considered, not relevant: an execution gate of a built feature; the evidence is a throwaway ccg store built from a real refresh, real suites and the recall instrument (the ccg tools were unavailable, store-error, until my store was up).

**Verdict: AC-14 is not met; the row stays "met in part".** On the frozen sample M1 holds (U = 0) but C / truth is 1.56 % (ceiling 1 %), and the plan's falsifiable prediction (C = 0, N = 16) is **REFUTED**: C = 16, N = 0. On the fresh sample (2,426 truth tests) **M1 fails: U = 5**, while M3 holds (C = 11, 0.45 %; C + N = 0.45 %). I do not decide Q-C; the numbers are in sections 3 and 4.

- **Frozen commit: `a20268f6274d72d2a792174282a5c430cec16521`** (`git rev-parse HEAD` at start; the coverage sidecars, the three `CoverageRun` nodes and every facts record carry it). HEAD stayed there through the coverage run, the refresh, both samples and the first preview; it **moved at the end** to `34677952efe7bde06e0bd9ff2877b403d57f0ee9` by one docs-only commit (`claude/graph-dba/graph-dba.md`, `claude/security-expert/security-expert.md`; `git diff --stat a20268f6 HEAD` lists only those two). Nothing under the three measured components changed.
- Own throwaway store `ccg-falkordb-tw-16395`, stopped by exact name at the end (section 9). 6390, `falkordb-dev` and `kind_payne` were not addressed.

## 2. Results by plan item

| ID | Result | Evidence |
|---|---|---|
| TP-Q1-01 | pass | `score.py --validity --commit HEAD`: `valid: true`, `changed: []`, build `8d1767cc`; `--dry`: 20 functions, 1,024 truth tests |
| TP-Q1-02 | pass | `run_coverage.sh --out cpg/.ccg-work/coverage-q1 --work <scratch>`: exit 0, 285 s wall; llm-gateway 1113 passed, 98 deselected (63 s); model-bench 3674 passed, 5 deselected, 2 xfailed (85 s); falkor-chat 3793 passed, 2 skipped, 14 deselected, 2 xfailed (116 s); same pass counts as c2/Q0; work directory 784 MB at the end (limit 2 GB not hit). Section 3.1 for the child counts |
| TP-Q1-03 | pass | plain facts runs with the committed plugin (`-p ccg_cov_plugin --ccg-facts`, no coverage): rc 0; 1113 / 3674 + 2 xfailed / 3793 + 2 skipped + 2 xfailed (52 s, 24 s, 77 s). `facts.read_facts` accepts all three; fixtures and launch counts per test equal the coverage run's facts for every test (1113, 3676, 3797 tests). The plain records carry no `dataFile`/`attributed` and no `unattributedChildren`, so the classifier input is the coverage run's `facts.json` (O-1) |
| TP-Q1-04 | pass | `refresh` exit 0, 2,205 s wall (36:41.79; peak RSS 1,844,568 KB), 1395 fresh; 3 `CoverageRun` nodes all `merged`, `commit` = `builtCommit` = `a20268f6`; their `processTests / unmeasuredProcessTests / unattributedFixtureTests` = 84/47/82, 0/0/0, 146/86/1138 (equal to the sidecars); **119,544 `RAN` edges** (c2 and Q0: 105,755); snapshot `3e98f12eb75873ac06dffad5b2c70d1b` |
| TP-Q1-05 | **fail (prediction refuted)** | section 3 |
| TP-Q1-06 | **fail (M1)** | section 4 |
| TP-Q1-07 | pass | section 5 |
| TP-Q1-08 | pass (with a limit) | section 6 |
| TP-Q1-09 | pass (no limit fired) | section 7 |
| TP-Q1-10 | **blocked on a patch preview; defect on a range preview** | section 8 |
| TP-Q1-11 | pass | section 9 |

### 3.1 Coverage run with children (step A)

`unattributedChildren` per component, as the run printed it (read **before** the prediction): **llm-gateway 5, model-bench 0, falkor-chat 0.**

| Component | child data files | child bytes | still running after the wait | tests launching | unmeasured | unattributed children | unattributed-fixture tests |
|---|---|---|---|---|---|---|---|
| llm-gateway | 71 | 3,780,608 | 0 | 84 | 47 | **5** | 82 |
| model-bench | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| falkor-chat | 142 | 7,561,216 | 0 | 146 | 86 | 0 | 1,138 |

Cause of the 5 (read from `covwork/llm-gateway/run`): five data files (pids 1910983 to 1910987, one empty, four with `records.py`/`types.py` lines) whose parent pid 1908943 appears in neither `spawns.jsonl` nor `proc/`. The only test that starts processes this way is `llm-gateway/tests/test_records.py::test_concurrent_processes_lose_nothing` (`multiprocessing.get_context("spawn").Pool(4)`, line 220: four workers plus the resource tracker = 5). `multiprocessing` starts its children through `_posixsubprocess.fork_exec`, which the plugin does not wrap (it wraps `Popen`, `os.fork`, `os.system`), so no launch is recorded and the children resolve to no test. This is the defect D-1 below.

## 3. Frozen sample, classes and the prediction (step C, TP-Q1-05)

Instrument: `score.py --run` over the 20 functions (all window pages), facts = the coverage run's `facts.json`, `--run-marker` = the run start; 1,254 s; rc 0. `unattributedChildren` in the output: `{falkor-chat: 0, llm-gateway: 5, model-bench: 0}`.

| Suite | functions | truth tests | listed | missing | class N | class C | class U | label sets | M2 recall |
|---|---|---|---|---|---|---|---|---|---|
| llm-gateway | 7 | 286 | 270 | 16 | 0 | 16 | 0 | PU+W 16 | 0.9441 |
| model-bench | 7 | 702 | 702 | 0 | 0 | 0 | 0 | | 1.0 |
| falkor-chat | 6 | 36 | 36 | 0 | 0 | 0 | 0 | | 1.0 |
| **all** | **20** | **1,024** | **1,008** | **16** | **0** | **16** | **0** | PU+W 16 | **0.984375** (1008/1024, N excluded 0) |

- **M1:** U = 0, PASS. **M3:** C = 16 (1.5625 %, ceiling 1 %: FAIL), N = 0, C + N = 16 (1.5625 %, ceiling 3 %: PASS). **W-any 16 (1.5625 %), W-only 0 beside C 16.** M4: static found 1,008, not found by static 16 (of 1,024).
- The 16 are exactly the `check_deployment` tests of Q0 (`test_install_sh.py` 14, `test_deployment.py` 1, `test_holder_process.py` 1). Every one has labels PU+W and is C for the stated reason `unattributedChildren is 5, not 0: PU not trusted` (15 of 16 with only that reason; the bootstrap test `test_bootstrap_pipeline_extracts_exactly_the_committed_tree_despite_a_hostile_repo` also "launches another binary").
- Q0 to Q1: missing 87 (59 / 28 / 0) became 16 (16 / 0 / 0); the 71 tests that left the missing set are the llm-gateway 43 and the model-bench 28 of the Q0 report by count (llm-gateway 59 to 16, model-bench 28 to 0); I did not re-identify them one by one.

**Prediction (C = 0, N = 16 after U3): REFUTED.** Observed C = 16, N = 0. Half held (the `stored` and `test_service.py` tests moved: model-bench 0 missing, llm-gateway missing only `check_deployment`). The other half did not, because the plan's own rule (2.2: a PU label is trusted only when the component's `unattributedChildren` is 0) fires: llm-gateway has 5 (section 3.1), so all 16 are C. M2 0.984 is below the predicted 0.995, as follows from N = 0 (no N tests leave the denominator).

## 4. Fresh sample (step D, TP-Q1-06)

**Draw.** Population read from the built store at the freeze commit: llm-gateway 273, model-bench 514, falkor-chat 697 (the c2 counts). `draw.py --commit a20268f6... --n 40` (seed `ccg-p3-tests-v2|a20268f6274d72d2a792174282a5c430cec16521`); positive control: `--seed 'ccg-p3-tests-v1|8d1767cc...'` over the same population reproduces the stored v1 `draw.json` for all three components (True x 3). Baselines (2 per component, scratch copy of the tree without `.git`): llm-gateway 0 / 0 failed, model-bench 0 / 0, falkor-chat 56 / 56 (as at c2); `sample.py` with `inject.py`, quota 10 each: **31 tries, 30 truth functions, 1 skip** (`keyholder.py::FS.lstat`, `skip-no-failing-test`; no timeout, no collection skip), 2,018 s; shortfall `{}`. Truth: **2,426 tests** (llm-gateway 1,200, model-bench 855, falkor-chat 371), 0 removed as baseline failures.

**Result** (`score.py --sample ... --run`, 1,823 s, rc 0, same facts, same store; `keyMerges` 0, `nodeidsWithoutFacts` 0):

| Suite | truth | listed | missing | N | C | U | label sets | M2 |
|---|---|---|---|---|---|---|---|---|
| llm-gateway | 1,200 | 1,191 | 9 | 0 | 9 | 0 | PU+W 9 | 0.9925 |
| model-bench | 855 | 855 | 0 | 0 | 0 | 0 | | 1.0 |
| falkor-chat | 371 | 364 | 7 | 0 | 2 | **5** | W 2, X 5 | 0.9811 |
| **all** | **2,426** | **2,410** | **16** | **0** | **11** | **5** | | **0.993405** |

- **U = 5: M1 FAIL** (gate 0). **C = 11 (0.4534 %): PASS** (ceiling 1 %). **(C + N) / truth = 11 / 2,426 = 0.4534 %: PASS** (ceiling 3 %). W-any 11, W-only 2 (0.0824 %). M4: static found 2,295, not found by static 131.
- **U detail (new defect D-2).** All 5 are pairs of one falkor-chat file, `falkor-chat/server/tests/test_storefront_api.py`, three distinct tests: `test_every_row_of_the_table_was_produced_by_execution` (3 pairs: `_default_clock`, `Storefront.reset_all`, `build_storefront_router`), `test_no_response_this_file_observed_is_missing_from_the_table` (`_default_clock`), `test_the_raises_a_route_can_reach_are_exactly_what_the_exemptions_assume` (`_default_clock`). Label X (no launch, no fixture). Raw query: each of the three has testKind `unit` and **0 `RAN` edges to any symbol**; none appears in `coverage.json` contexts (0 line contexts). They are order-dependent meta-tests ("last in the file, deliberately") that read a module-level `_OBSERVED` set filled by the earlier tests, so they fail when a function raises without executing it themselves. The window listing does not hold them either (class U by the classifier's rule).
- **C detail.** 9 llm-gateway PU+W (`_write_via_child`: `test_deployment.py` 7, `test_install_sh.py` 2), again with `unattributedChildren` 5; 2 falkor-chat W-only (`test_the_raises_a_route_can_reach...` for `Storefront.reset_all` and `build_storefront_router`).
- **How many fresh truth tests come from process or fixture files** (my tabulation from the same facts; truth test = (file, function) pair): 2,426 truth tests; with at least one launch (any binary) **177** (launch only 110 + both 67); with at least one repository-defined fixture of scope class, module, package or session **607** (fixture only 540 + both 67); neither 1,699; 10 without a facts record. By file: 58 files hold truth tests; 6 (all llm-gateway) hold a launch-labelled truth test, 19 (falkor-chat 14, llm-gateway 4, model-bench 1) a shared-fixture-labelled one. So the fresh result is **not** silent on the mechanism.
- **Gate summary.** Frozen: M1 PASS, M3 C FAIL (1.56 % > 1 %), M3 C + N PASS. Fresh: M1 FAIL (U 5), M3 C PASS, M3 C + N PASS. Under Q-C read as C, the row is "met in part" on both samples (frozen: C over the ceiling; fresh: M1). Whether a reading of "cap alone" as W-only would change the frozen result (W-only 0) is Q-C's question and I do not decide it; M1 on the fresh sample fails under any reading.

## 5. The five C6 anchors (step E, TP-Q1-07)

Canonical answer bytes (`score.py` M5), confirmed count, `RAN` edges into the anchor symbol (raw query, distinct tests), against Q0 (bytes / confirmed / RAN):

| Anchor | bytes Q1 | confirmed Q1 | RAN Q1 | Q0 | delta confirmed |
|---|---|---|---|---|---|
| `ConfigSource.get` | 209,969 | 301 | 301 | 196,342 / 268 / 268 | +33 |
| `write_in_home` | 100,677 | 34 | 34 | 86,656 / 0 / 0 | +34 |
| falkor-chat `llm.py::_default_transport` | 112,566 | 56 | 2 | 111,363 / 54 / 0 | +2 |
| falkor-chat `embedding.py::_default_transport` | 92,635 | 9 | 0 | 92,287 / 9 / 0 | 0 |
| `render_cell` | 121,597 | 82 | 0 | 121,249 / 82 / 0 | 0 |
| `_scan_leading_trivia` | 116,804 | 70 | 0 | 116,456 / 70 / 0 | 0 |

All under 600,000 (M5 pass true; largest 209,969). Total `RAN` edges 105,755 (c2, Q0) to **119,544** (+13,789). The `write_in_home` confirmed set (0 to 34) is child-process evidence; the 'confirmed' of the last three anchors comes from static confirmed hops, not `RAN` (RAN 0).

## 6. Rendered notice (step F, TP-Q1-08)

`ask tests-for-change` (symbol `keyholder.py::check_deployment`, `--format markdown`, saved `out/tfc_check_deployment.md`): 241 tests (41 confirmed, 200 possible), "7218 further possible tests not listed (nearest at distance 3)". The Summary carries the notice: "Some tests run code that coverage cannot measure, so a function shown as untested may be exercised there; the runtime data section may say how many tests are affected." The "Runtime data" section prints, per merged run: llm-gateway "47 of 84 tests that started a process started one coverage could not measure (a shell script, another interpreter, a killed process): a function they exercise only there shows as untested." and "82 tests use a package- or session-scoped fixture whose setup coverage cannot attribute to them: ..."; falkor-chat the same with 86 of 146 and 1138; model-bench prints neither line (both counts 0). Matches the design's line selection.

**The `review` rendering with these lines could not be produced** (section 8): on a patch preview all three runs are stale, so the review prints "Runtime data unavailable (needs per-test coverage): static reach only." and no notice; the range preview that would keep the runs merged failed (D-3).

## 7. Full-size preview under the new sandbox limits (step G, TP-Q1-09)

`preview create --repo graphmind-ai-lab --base a20268f6... --patch q1.patch` (a one-line comment added to `Service._embed` in `llm-gateway/src/llmgateway/service.py`, patch made by `cpg/clients/ccg-patch.sh` against a local clone; the checkout was not edited), through the offline sandbox with the default limits (4 GiB, 4 cpus), `docker stats --no-stream` every 10 s into `out/preview_stats.txt`:

- exit 0; **2,132 s** script wall (35:32.32 `/usr/bin/time`; CLI `seconds`: base 946.613, head 1118.561, load 27.741, scratch 0.374, total 2,093.855); `built` base 0 / head 1, `reused` 1395 / 1394, 1 changed unit; client peak RSS 2,711,700 KB; overlay `242b38608eb480dc8b22b44512d3e9e4`.
- **No limit fired** (no 137, rc 0). Sandbox containers sampled: 3 (the changed unit's three stages), memory 437.2 MiB, 459.7 MiB, **785.9 MiB peak (19.19 % of 4 GiB)**, CPU up to 405.69 % (of 4 cpus).
- **Second sample, bigger.** A range preview `--base ed52e489f2b999ff90c5531b4f2a1356f8d92817 --head a20268f6...` (the parent of the last commit that touched `llm-gateway/src`): rc 0, 46:39 wall, `built` base 72 / head 0, client peak RSS 2,643,664 KB; 39 sandbox samples (every 5 s), **peak 1,168.38 MiB (1.141 GiB, 28.5 % of 4 GiB), peak CPU 403.89 %**, no 137. A first range preview with no changed unit (`a20268f6~1` to `a20268f6`: `changedUnits: []`, nothing built, 33:54) took no sandbox.
- **Store `used_memory`** (INFO memory): live only **425.89 MB** (peak 489.38 MB); with the patch preview (base and head graphs) **1,317,482,024 bytes (1.23 G)**; after `preview drop`: 425.95 MB (read 20 s after; immediately after the drop it still read 1.10 G, lazy free). The store container's cap is 2 GiB; the host (5.9 GB) read 146 MB free during the longest preview with 1,229 MB available.
- **Reading.** The 4g default was not exceeded: the largest observed container use is 28.5 % of it, on samples that may miss sub-5-s peaks; the refresh's own full build ran in the sandbox but was not sampled, so the claim is limited to the units these two previews built (73 units in total, the largest python unit among them unknown to me). I did not raise any limit.

## 8. Structured `review` over the preview (step H, TP-Q1-10)

- **Patch preview** (`review_req.json`, `--format markdown`, `out/review.md`, 56,256 bytes, 30 s): "43 items listed (1 confirmed, 42 possible)"; Review line "7 tests listed (0 confirmed, 7 possible); 36 functions classified, 0 untested; 1 existing untested". Section "Test impact: Coverage runs (3)": all three **"stale, listed and not merged ... the build is at d49b2a61605b"** and "Runtime data unavailable (needs per-test coverage): static reach only."; the testImpact has no runtime evidence and the unmeasured notice does not ride (rule (e) needs a merged run). Raw queries: head overlay runs `stale`, `builtCommit d49b2a61...`, 0 `RAN` edges; `<id>-base` runs `merged`, 119,544 `RAN` edges. So the c2 defect D-8 (head run `merged` with all `RAN` edges) is **closed**; its consequence is that every patch preview of a covered component has no runtime evidence at all (the commit comparison is per repository: the comment edit in llm-gateway also stales the model-bench and falkor-chat runs). "Runtime-tested items correctly tested" **cannot be shown through a patch preview**; the live graph shows them (section 6). Observation O-2.
- **Range preview with head = the run commit** (all 3 runs `merged` on the head overlay, checked): `ask` review of `{"kind":"change","base":ed52e489...,"head":a20268f6...}` returned after 11 minutes `{"error":{"code":"store-error","message":"a unit named by the answer has no Unit row"}}` (rc 2, no markdown). Defect D-3.

## 9. Kind sample (step I, TP-Q1-11)

Seed `ccg-p3-q1-kind|a20268f6274d72d2a792174282a5c430cec16521`, ranked by `sha256(seed + qname)`. Store populations (testKind): integration 200 (all python functions), e2e 25 (all javascript lambdas), unit 8,332; control population 2,968. Drawn **25 integration, 25 e2e (all that exist), 25 unit, 25 control = 100 items**, order shuffled by a second hash. **Interpretation of "nontest-flagged":** the system assigns no `nontest` kind, so the control is `function`/`method` symbols that carry **no testKind** but lie in a file that holds tests (292 such files); the labeller will see them as helpers or inner functions. Files: blind `/tmp/claude-1000/s/545725601446/scratchpad/q1/kind-sample-blind.json` (id, path, symbol, lines, excerpt up to 40 lines; no kind) and sealed key `/tmp/claude-1000/s/545725601446/scratchpad/q1/kind-key-sealed.json` (id to stratum; not opened after writing, contents not reported).

## 10. Defects and observations

| ID | Sev | Title | Repro / evidence |
|---|---|---|---|
| **D-1** | major (decides the gate) | `multiprocessing` spawn children are unrecorded, so `unattributedChildren` is 5 for llm-gateway and the plan's rule turns all 16 `check_deployment` tests from N into C | `run_coverage.sh --only llm-gateway`: summary "unattributed children 5"; the children trace to `tests/test_records.py::test_concurrent_processes_lose_nothing` (`get_context("spawn").Pool(4)`), started through `_posixsubprocess.fork_exec`, which `ccg_cov_plugin` does not wrap. Expected: those children attributed to that test (or counted per test, not per component) so unrelated PU tests stay trusted. Effect: C 16 and N 0 instead of C 0 and N 16 on the frozen sample; 9 of the fresh C. Note the rule itself ("every PU candidate of the component is C when the count is above 0") makes one unrelated test poison the whole suite |
| **D-2** | major (M1) | order-dependent meta-tests fail under injection but have no coverage and no static link: 5 U on the fresh sample | `falkor-chat/server/tests/test_storefront_api.py`, 3 tests (section 4); each has 0 `RAN` edges; M1 gate 0 fails. Class of test: reads shared module state filled by earlier tests. Not measurable by per-test coverage; the instrument cannot disclose them |
| **D-3** | major (review on a range preview) | `review` of a many-unit range preview returns `store-error: a unit named by the answer has no Unit row` after 11 min | preview `--base ed52e489... --head a20268f6...` (72 base units built), then the review request of section 8; the preview itself reported rc 0 and 3 merged runs. Expected a review (possibly large) or a typed refusal |
| O-1 | minor | plain facts records cannot feed the classifier for N (no `dataFile`, no `unattributedChildren`), and the plan's step A wording ("plain facts run as at Q0") leaves the input implicit | classifier input here is the coverage run's `facts.json` |
| O-2 | design question | a patch preview stales every coverage run of the repository, so a review of a patch never carries runtime evidence | section 8; D-8 is closed, this is its flip side |
| O-3 | minor | `score.py` has no CLI input for `RAN` counts: M5 `ran` is null (as Q0 O-3) | counted by hand (section 5) |
| O-4 | minor | `docker stats` of a short-lived sandbox container is caught 1 to 3 times at a 10 s interval, so the peak is a lower bound | section 7 |

## 11. Coverage, gaps, limits

- **Covered:** the frozen 20 functions (1,024 truth tests) and a fresh 30 functions (2,426) at one commit; all three suites with children; both samples through the same classifier; the five C6 anchors; two real previews through the sandbox with sampled limits; the rendering of the notice on the live graph.
- **Not covered:** a review rendering with the new lines (D-3, O-2); whether a corrected `unattributedChildren` would turn the 16 into N (a counterfactual I did not run); the sandbox peak for the largest unit of the repository; `--children off` equivalence; held-out data and `~/.local/share/ccg-eval/` not read.
- **Limits:** the fresh sample has 1,200 / 855 / 371 truth tests per suite for 10 functions each; 30 functions bound the rate loosely; truth is a lower bound (a swallowed exception hides a test); the scratch copy has no `.git`, so the falkor-chat baseline excludes 56 tests; a `posix_spawn`, `os.exec*` and `_posixsubprocess` launch is not recorded by the plugin (D-1).

## 12. Seconds per heavy step, teardown

| Step | Seconds |
|---|---|
| coverage run with children | 285 |
| plain facts runs | 52 + 24 + 77 (about 160 incl. container) |
| refresh | 2,205 |
| frozen classification (`score.py --run`) | 1,254 |
| fresh draw, baselines, injection | baselines 298; sample 2,018 (31 tries) |
| fresh classification | 1,823 |
| patch preview | 2,132 |
| range preview, no change | 2,034 (33:54) |
| range preview, 72 base units | 2,799 (46:39) |
| review, patch preview | 30; review on the range preview 11 min to a store-error |

One heavy step at a time. **Teardown:** `ccg-falkordb.sh --throwaway down` stopped and removed `ccg-falkordb-tw-16395` (exact name); my falkor-chat suite and injection containers were stopped by their scripts; both previews dropped (`{"dropped":true}`); `docker ps` at the end shows `kind_payne`, `falkordb-dev`, and two containers (`fervent_wright`, `charming_elgamal`) that I did not start; `ccg-falkordb-tw-16390` was no longer listed (not mine, not touched). Left in place (gitignored): `cpg/.ccg-work/coverage-q1/`. Edited by me: the test plan (section 8) and this report; nothing committed; no source edited.
