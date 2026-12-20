# Connected code graph P3 D-9 (AC-14 recall): Q0 baseline split, test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9) · **Reviews:** `docs/reviews/connected-code-graph-p3-tests-recall.md`

Plan: `docs/test-plans/connected-code-graph-p3-tests-recall.md` (TP-Q0-01..07); design: `docs/plans/connected-code-graph-p3-tests-recall.md` row Q0. Every figure below was read from this run's command output (files under the QA scratch `/tmp/claude-1000/s/545725601446/scratchpad/q0/out/`).

## 1. Summary

**CPG:** considered, not relevant: an execution gate of a built feature; the evidence is a throwaway ccg store built from a real refresh, real suites and the recall instrument (the ccg tools were unavailable, store-error).

**Verdict: the Q0 split is done and the stop rule fires.** Of the 87 missing truth tests, **87 (100 %) carry the label W** (they are in the lifted window listing: the 200-test cap hides them). **W only: 0; W+F: 28; W+P?: 59; W+both: 0; X: 0.** W-any (100 %) is above 25 % of the misses while W-only (0 %) is below it, so by the plan's row the report **raises the question to the architect before U2** instead of passing. I do not decide the next design.

- **Frozen commit: `b9b23ff259d402cbe4ada853dbfd100ee15d0055`** (`git rev-parse HEAD` before the coverage run; the coverage sidecars and the store's three `CoverageRun` nodes carry it as `commit` and `builtCommit`). HEAD moved during the run to `4aaa646130ff430b7b0a2334ff1259fd8269c66f` (two commits by another session, `dfcb1327` and `4aaa6461`, both under `cpg/sandbox`): `git diff --stat b9b23ff2 HEAD -- llm-gateway model-bench falkor-chat/server` is empty. The refresh measures the working tree, which also held uncommitted edits by other sessions outside the three components (`cpg/extractors/joern/run.py`, `cpg/sandbox/*`, `cpg/tests/test_joern_run.py`, three `claude/` documents); none lies in a measured component.
- Own throwaway store `ccg-falkordb-tw-16393`, stopped by exact name at the end. 6390, `ccg-falkordb-tw-16390` and `falkordb-dev` were not addressed (the last two were seen running and still running at the end).

## 2. Results by plan item

| ID | Result | Evidence |
|---|---|---|
| TP-Q0-01 | pass | `score.py --validity --commit b9b23ff2` and `--commit HEAD`: `valid: true`, `changed: []` (before the run and at the end); `--dry`: 20 functions, 1,024 truth tests (llm-gateway 7/286, model-bench 7/702, falkor-chat 6/36), 0 removed as baseline failures |
| TP-Q0-02 | pass | `run_coverage.sh --out cpg/.ccg-work/coverage-q0 --work <scratch>/covwork`: exit 0 each; llm-gateway 1113 passed (56 s), model-bench 3674 passed, 2 xfailed (82 s), falkor-chat 3793 passed, 2 skipped, 2 xfailed (112 s); same pass counts as the c2 baseline; sidecar `commit` `b9b23ff2`; R6 check: report files under each measuredRoot (21 of 21, 23 of 28, 31 of 31) |
| TP-Q0-03 | pass | `refresh` exit 0 (`1395 fresh, 0 stale-kept, 0 not-mapped`); raw query: 3 `CoverageRun` nodes, all `merged`, `commit` = `builtCommit` = `b9b23ff2`, one `measuredRoots` list each; 105,755 `RAN` edges (same as c2) |
| TP-Q0-04 | pass | facts files validated by `facts.read_facts`; plain runs equal the coverage run: llm-gateway 1113 passed, model-bench 3674 passed 2 xfailed, falkor-chat 3793 passed 2 skipped 2 xfailed |
| TP-Q0-05 | pass (ran) | `score.py --run` rc 0; 87 misses labelled (section 3) |
| TP-Q0-06 | **stop rule fires** | W-any 87 of 87, W-only 0 (section 4) |
| TP-Q0-07 | pass | missing per suite 59 / 28 / 0 = the c2 row as corrected; listed 227 / 674 / 36 = 937; per-function counts in section 3 |

## 3. The split

**Instrument:** `cpg/eval/ac14_recall/score.py --run` (lister: all windows of `tests-for-change` per function, same `stamp` as the default answer; classifier: labels from the facts records). Facts: a throwaway plugin kept in the scratch (`plug/q0_facts.py`, not in the tree, no coverage): per test the fixture closure (name, scope, `repoDefined` = defined in a file under the repository) from `item._fixtureinfo`, and every `subprocess.Popen` / `os.fork` / `os.system` launch with the test current at the call (nodeid, argv0, kind, pid, `pythonCapable` = `python*`, a shell in `{bash, sh, dash, zsh, env, make}`, or a path ending `.py`/`.sh`). I used one plain run per suite, which records both (fixtures are read at collection in the same run); a separate `--collect-only` pass was not made (the run's collection is the same code path).

**By label set (87 misses):**

| Suite | missing | W only | W+F | W+P? | W+F+P? | X |
|---|---|---|---|---|---|---|
| llm-gateway | 59 | 0 | 0 | 59 | 0 | 0 |
| model-bench | 28 | 0 | 28 | 0 | 0 | 0 |
| falkor-chat | 0 | 0 | 0 | 0 | 0 | 0 |
| **all** | **87** | **0** | **28** | **59** | **0** | **0** |

Shares of the 87: W-any 87 (100 %), W-only 0 (0 %), W+F 28 (32.2 %), W+P? 59 (67.8 %), X 0. Shares of the 1,024 truth tests: W-any 8.50 %, W-only 0 %.

**By function** (truth / missing): llm-gateway `OpenAICompatProvider.detail` 33/5, `_response_dict` 8/8, `_supports_residency` 40/6, `check_deployment` 23/16, `exchange` 29/8, `valid_scope_id` 151/16, `_config_error` 2/0 (all missing ones W+P?); model-bench `_encode` 171/20, `_decision_scorer_problem` 176/8 (W+F), `_decode` 134/0, `_family_ci_levels` 29/0, `_require_effective` 185/0, `design_effect` 2/0, `precision_at_k` 5/0; falkor-chat: 6 functions, 0 missing.

**By file of the 87:** llm-gateway `tests/test_service.py` 43, `tests/test_install_sh.py` 14, `tests/test_deployment.py` 1, `tests/test_holder_process.py` 1 (the 16 of `check_deployment`: 14 + 1 + 1); model-bench `tests/test_decision_bar.py` 28. The F label of all 28 model-bench misses is one fixture, `stored`, scope `module` (58 node ids of the misses request it; no other shared repository fixture appears among the misses).

**What the labels mean at Q0:** W says the test is in the window listing of the same snapshot, so the cap is the reason it is not in the default answer's 200. **P? (launched) is not measured at Q0**: no child data exists, so a launch is neither confirmed measured nor unmeasured and the label is not read as an out-of-process miss. F says only that the test requests a repository-defined shared fixture, not that the fixture caused the miss (a W+F test is also hidden by the cap).

**Contrast (my own tabulation, from the same facts, saved in `out/breakdown.txt`):** over all 1,024 truth tests, 143 carry a P? launch or a repository-defined shared fixture (P? only 60, F only 73, both 10) and 881 carry neither; of the 87 misses, all 87 carry one of them, so 56 of the 143 labelled truth tests were listed and 87 were not, and every unlabelled truth test (881) was listed.

**Observation against the design text (plan section 1, "the cap cannot hide these").** The plan expected the llm-gateway out-of-process tests (about 43 in `test_service.py`) to have no static edge to the anchor, so the cap could not hide them. This run shows all 59 llm-gateway misses, including the 43 of `test_service.py` and the 16 of `check_deployment`, in the window listing: they are statically reachable `possible` tests that rank below the 200 cut. The c2 report's statement "none was listed `possible`" is consistent (they were cut, not listed).

## 4. Stop rule and M1 to M5 (as the classifier computes them)

**Stop rule (plan row Q0):** W-only 0 of 87 (below 25 %); **W-any 87 of 87 (above 25 %)** with W-only below it: "the report raises the question to the architect before U2 instead of passing". Split for that decision: W only 0, W+F 28, W+P? 59, W+both 0, rest 0. The row's note that a cap-cut miss that also carries a fixture or launcher label may be fixed by either lever applies to all 87; the ranking lever (window default or ordering) and the instrument lever (U2a) both address the same 87. I did not evaluate either lever.

| Measure | Q0 value (classifier output) | Reading |
|---|---|---|
| M1 undisclosed misses (gate 0) | **87** (llm-gateway 59, model-bench 28, falkor-chat 0); pass false | every miss carries a label that today's answer does not disclose: F (28) and P? (59). P labels are **not measured at Q0**; the classifier counts P? as never disclosed, and 59 of the 87 are undisclosed only through P? (`ofWhichOnlyPUnresolved` 59). No notice exists at Q0, so no PU-style disclosure is possible. The W label is disclosed by the cap sentence in every answer (`possibleTestsNotListed` present) |
| M2 recall of the measurable | 937 / 1,024 = **0.915** (llm-gateway 227/286 = 0.794, model-bench 674/702 = 0.960, falkor-chat 36/36 = 1.0) | no test is excluded from the denominator at Q0 (the exclusion applies to PU and package/session F, none labelled here) |
| M3 disclosed share | disclosed **0** of 1,024 (a miss counts only when every label is disclosed; each of the 87 also has F or P?); W-any 87 = 8.50 % against the W ceiling 1 % (over); total ceiling 3 % not exceeded by the disclosed count (0) | the W alone share is 0 %, W-any 8.50 % |
| M4 static-only | static or both found 937; not found by static 87; truth 1,024 | every listed truth test carries static evidence; the 87 misses are the ones not listed |
| M5 precision guard | six answers (the five C6 anchors, with `_default_transport` taken in both falkor-chat files, as in the c2 table): bytes (canonical JSON) / confirmed: `ConfigSource.get` 196,342 / 268; `write_in_home` 86,656 / 0; falkor-chat `llm.py::_default_transport` 111,363 / 54; `embedding.py::_default_transport` 92,287 / 9; `render_cell` 121,249 / 82; `_scan_leading_trivia` 116,456 / 70. All under 600,000 (pass true) | CLI bytes equal c2's within the 1-byte newline (196,343 / 86,657 / 111,364 / 92,288 / 121,250 / 116,457); `RAN` edges into the anchor symbol from a raw query (distinct tests): `ConfigSource.get` 268 (268 distinct), the other five 0 |

## 5. Defects and observations

No new defect against the product. Observations:

- **O-3 (instrument):** `score.py` takes `ran_counts` only through `summarize` and has no CLI option for it, so M5's `ran` is `null` in `score.json`; I queried the store for the `RAN` counts above by hand (the five cypher counts are in the transcript of this run only: raw query `MATCH (t)-[e:RAN]->(s:Symbol {qname:...}) RETURN count(e), count(DISTINCT t)`).
- **O-4 (sample):** the frozen sample's node ids are truncated at a space for one parametrized family (`...[351.0-not...`, `[load mode...`, `[ancestor ...`); 35 truncated node ids across the truth sets lack facts (counted over all truth keys, not only misses); `nodeidsWithoutFacts` is 1 among the misses, and the key is classified from its other node ids. No miss ended X.
- **O-5 (recipe):** pytest treats an existing-directory option value as a path argument for rootdir (a facts plugin option given as `--q0-repo /path` moved the rootdir to the repository and prefixed every node id with `llm-gateway/`); the `--opt=value` form avoids it.

## 6. Coverage, gaps, limits

- **Covered:** the 20 functions and 1,024 truth tests of the frozen sample at one frozen commit; all three suites; the lister over every window page (stamp checked by the lister); the six C6 answers.
- **Not covered:** P? is not split into measured or unmeasured (no child data at Q0); whether the F fixture itself caused a miss (every F test is also W); W's counterfactual (a test being in the window listing does not say what a higher cap or a different ranking would list); the fresh sample (Q1); `--collect-only` as a separate pass; held-out data not read.
- **Limits:** the frozen sample is regression data only (the design saw its misses); 20 functions bound the rate loosely; the facts plugin wraps `Popen`/`fork`/`os.system` only (a `posix_spawn` or `os.exec*` launch is not recorded; a grep of the three test trees found none); a launch in a module-scoped fixture is attributed to the test current when it ran.

## 7. Seconds per heavy step, teardown

| Step | Seconds |
|---|---|
| coverage run (`run_coverage.sh`) | 269 (llm-gateway 56, model-bench 82, falkor-chat 112) |
| refresh | **2,266** wall (37 min 46 s; `/usr/bin/time` 37:45; stages: build 1,239.87, resolve 353.39, link 598.73, assemble 17.23, load 13.57, swap 0.01; peak RSS 1,778,332 KB, assemble-stage peak 2,174,224 KB) |
| facts runs (plain) | llm-gateway 55, model-bench 24, falkor-chat 77 |
| six anchor answers (default) | 12.4 to 14.0 each |
| lister and classifier (`score.py --run`, 20 functions, all windows) | 1,247 |

One heavy step at a time throughout. **Teardown:** `ccg-falkordb.sh --throwaway down` stopped and removed `ccg-falkordb-tw-16393` (exact name); the falkor-chat suite containers (`ccg-c4-falkordb-*` of the coverage script, `ccg-q0-facts-falkordb-*` of the facts run) were stopped by their scripts; `docker ps` at the end shows `kind_payne`, `ccg-falkordb-tw-16390`, `falkordb-dev` only, none mine. Left in place (gitignored): `cpg/.ccg-work/coverage-q0/` (the coverage reports of this run). Nothing in the tree edited by me except the two documents (plan, report); nothing committed.
