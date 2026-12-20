# Connected code graph P3 D-9 (AC-14 recall): Q1b closing re-run at the freeze commit, test report

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9) · **Extends:** `docs/test-reports/connected-code-graph-p3-tests-recall-q1-report.md` · **Reviews:** `docs/reviews/connected-code-graph-p3-tests-recall.md`

Plan: `docs/test-plans/connected-code-graph-p3-tests-recall.md` section 9 (TP-Q1b-01..09); procedure `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.6. Every figure is read from this run's command output under the QA scratch `/tmp/claude-1000/s/545725601446/scratchpad/q1b/run/out/`. A fresh `qa-engineer`; I wrote none of the product code. **I do not decide whether AC-14 is "met"**; M1 to M5 per sample, the predictions' outcomes and the denominators are below.

**Status of this run: complete.**

## 1. Summary

**CPG:** considered, not relevant: an execution gate of a built feature; the evidence is a throwaway ccg store built by a real refresh, real suites, real injection runs and the recall instrument (the store was queried read-only for populations, `RAN` edges, kinds and anchors).

**What I measured, per sample (no verdict on AC-14; the decision is the stakeholder's after an independent review).** Commit state: freeze `F` = `4a0b2dc585c600ba95f044a5a7872262bafad9aa`; the run's HEAD was `f1e3b670` and moved to `7380b8db` by docs and dashboard commits of other sessions; `git diff --quiet F HEAD -- cpg llm-gateway model-bench falkor-chat salesperson` was 0 before and after every heavy step and at the end (stop condition never fired). The facts, sidecars and store carry `f1e3b670` (O-1).

| | v1 frozen, re-run at F | v2 fresh (Q1, quoted unchanged, **not re-run**) | v3 fresh (new draw) |
|---|---|---|---|
| truth pairs | 1,024 | 2,426 | 2,404 |
| **M1** U (gate 0) | **0, pass** | **5, FAIL** (recorded) | **0, pass** |
| M2 recall (confirmed / (truth - N)) | 0.999009 (1,008 / 1,009) | 0.993405 | 1.0 (2,400 / 2,400) |
| M3 C / truth (ceiling 1 %) | 1 = 0.0977 %, pass | 11 = 0.4534 %, pass | 0 = 0 %, pass |
| M3 (C + N) / truth (ceiling 3 %) | 16 = 1.5625 %, pass | 11 = 0.4534 %, pass | 4 = 0.1664 %, pass |
| W-any / W-only | 16 / 0 | 11 / 2 | 2 / 0 |
| M4 static found / truth | 1,008 / 1,024 | 2,295 / 2,426 | 1,873 / 2,404 |
| M5 anchors under 600,000 B | pass (largest 209,234; one run for all samples, section 10) | | |
| P pairs (listed / missing) | 0 | 8 (1 / 7), post-hoc reading | 2 (1 / 1) = 0.0832 % |
| `unattributedChildren` | 0 / 0 / 0 | 5 / 0 / 0 (Q1) | 0 / 0 / 0 |

- **Predictions (plan 2.6):** 1 (v1 at F: C 1, N 15, U 0, 0 unattributed children) confirmed on every number; 2 (v3: U = 0, C at most 1 %, C + N at most 3 %, P pairs 0 to 0.4 %) held on every number, falsifier not hit; 3 (e2e kind) held, population 8 (25 before), all direct `test()` callbacks; 4 (D-3) confirmed, the range review returned an answer (rc 0, 1,267 s, 13.5 MB) with the notice lines. Section 12.
- **Guards:** readback matched (11 / 4 / 5, union sentence, a state line per component); the post-hoc positive control gave U 0, the 5 former U and 2 W-only C pairs N by S, the listed pair stayed listed (labelled "post-hoc, not a result"); the `RAN` check found 0 edges to an injected function on all 8 N-by-S pairs (7 control, 1 v3). The reference blob hash of `ccg_statecoupled.py` at `F` is `237ae9986e1f34fba2d5ac25c7ae195521c59ae4` (equal to S5's); the scan of P at `F` gives 11 / 4 / 5 and equals the Appendix by name.
- **Honest denominators:** the C and (C + N) shares above are over truth pairs (function x test), the plan's denominator. Over distinct (file, function) tests v3 has 1,139 (C + N = 2 tests, 0.1756 %); per component C + N is 0.2340 % (llm-gateway), 0 % (model-bench), 0.4000 % (falkor-chat, 1 of 250). v3 holds only 2 P pairs, so M1 on v3 says little about P's recall on unseen cases beyond the one missing pair that was N by S; the coverage-blind residual outside P is unsampled (section 14). All C figures are 0 or 1 pairs in samples of 30 functions.

## 2. Results by plan item

| ID | Result | Evidence |
|---|---|---|
| TP-Q1b-01 | pass | section 3: exit 0; pass counts equal Q1's; `unattributedChildren` 0 / 0 / 0, `stateCoupledTests` 4 / 5 / 11 printed before any prediction; plain-facts runs agree with the coverage facts |
| TP-Q1b-02 | pass | section 4: refresh exit 0, 2,301 s, 1,409 fresh, 3 `CoverageRun` nodes `merged`, 119,571 `RAN` edges |
| TP-Q1b-03 | pass | section 5: 11 / 4 / 5, union sentence, state line per component |
| TP-Q1b-04 | pass (post-hoc, not a result) | section 6: U 0, 7 N by S, listed pair stays listed, 0 `RAN` defects |
| TP-Q1b-05 | pass | section 7: C 1, N 15, U 0 (prediction confirmed); M1 and M3 pass |
| TP-Q1b-06 | pass | section 9: U 0, C 0, C + N 4 (0.1664 %), P pairs 2 (0.0832 %) |
| TP-Q1b-07 | pass | section 10: six anchors under 600,000 B; confirmed and `RAN` equal Q1's |
| TP-Q1b-08 | pass | section 11: range review returns an answer with the notice lines |
| TP-Q1b-09 | pass | section 8: 8 e2e symbols, all direct `test()` callbacks; 25 before |

## 3. Step A: coverage run with children, plain facts (TP-Q1b-01)

Commit state: freeze `F` = `4a0b2dc585c600ba95f044a5a7872262bafad9aa`; `git rev-parse HEAD` at start `f1e3b670c719f456af0783f0ca9a24710b9e25a1` (a docs and dashboard head; `git diff --quiet F HEAD -- cpg llm-gateway model-bench falkor-chat salesperson` exit 0 and `git status --short` over the same trees empty, rechecked before and after each heavy step by `run/guard.sh`). **The coverage sidecars, facts records and the store's `builtCommit` carry `f1e3b670`, not `F`**: the plugin and the refresh stamp `git rev-parse HEAD`; the measured trees are equal to `F`'s. Blob hash of `cpg/importers/coveragepy/ccg_statecoupled.py` at `F` (`git rev-parse F:cpg/importers/coveragepy/ccg_statecoupled.py`): `237ae9986e1f34fba2d5ac25c7ae195521c59ae4`, equal to S5's reference hash.

`run_coverage.sh --out cpg/.ccg-work/coverage-q1b --work <scratch>` exit 0, summary lines as printed (read **before** any prediction):

| Component | pytest | child data files | child bytes | tests launching | unmeasured | unattributedChildren | unattributed-fixture tests | stateCoupledTests (sidecar) |
|---|---|---|---|---|---|---|---|---|
| llm-gateway | 1113 passed, 98 deselected (64 s) | 71 | 3,780,608 | 85 | 47 | **0** | 82 | **4** |
| model-bench | 3674 passed, 5 deselected, 2 xfailed (90 s) | 0 | 0 | 0 | 0 | **0** | 0 | **5** |
| falkor-chat | 3793 passed, 2 skipped, 14 deselected, 2 xfailed (128 s) | 142 | 7,561,216 | 146 | 86 | **0** | 1,138 | **11** |

Pass counts equal Q1's. llm-gateway `unattributedChildren` went 5 to 0 (D-1 fix; launching 84 to 85, the spawn pool now recorded). The facts record's `stateCoupledTests` list lengths 4 / 5 / 11 equal the sidecar counts.

Plain facts runs (`-p ccg_cov_plugin --ccg-facts`, no coverage): rc 0 for all; 1113 passed / 3674 passed + 2 xfailed / 3793 passed + 2 skipped + 2 xfailed. Compared with the coverage run's facts (`run/cmp_facts.py`): same test ids (1113, 3676, 3797), the same `stateCoupled` flagged set (4, 5, 11), the same launch and fixture records per test, 0 differences. The plain record carries no `unattributedChildren` (as in Q1, O-1); the classifier input is the coverage run's `facts.json`.

Scan of P at `F` by `q1b_reports.py --scan` (blobs by `git show`): falkor-chat 11, llm-gateway 4, model-bench 5, 0 unparsable: equal to the Appendix counts; the name-for-name comparison is in section 4.

## 4. Step B: refresh into my own throwaway store (TP-Q1b-02)

Store `ccg-falkordb-tw-16390` (`ccg-falkordb.sh --throwaway up` with my own `CCG_CONFIG_DIR`; users created with `ccg.store.acl.create_users` against it; the first `refresh` attempt failed in 0.2 s with `no-credentials` before users existed, no side effect). `refresh` exit 0, **2,301 s** (38:20.73 `/usr/bin/time`, peak RSS 1,867,544 KB): "1409 fresh, 0 stale-kept, 0 not-mapped" (Q1: 1395 fresh), snapshot `4ddc8580a9c93b1d298d8035a04a3f4d`; 3 `CoverageRun` nodes, all `merged`, `commit` = `builtCommit` = `f1e3b670c719f456af0783f0ca9a24710b9e25a1`; **119,571 `RAN` edges** (Q1: 119,544). 6390, `falkordb-dev`, `kind_payne`, `fervent_wright`, `charming_elgamal` and `crazy_hellman` (a container I did not start) were not addressed.

## 5. Step B2: readback (TP-Q1b-03; a guard, not a sample)

`run/readback.py` (one `ask` `tests-for-change` for `llm-gateway/src/llmgateway/keyholder.py::check_deployment`, JSON, then Markdown); output `out/readback.txt`, `out/readback_answer.md`:

| Run entry | `stateCoupledTests` | expected | `unattributedChildren` (sidecar) |
|---|---|---|---|
| falkor-chat | 11 | 11 | 0 |
| llm-gateway | 4 | 4 | 0 |
| model-bench | 5 | 5 | 0 |

`unattributedChildren` is a sidecar field and not a run-entry field; read from the three sidecars of step A (0, 0, 0). The Markdown Summary carries the **union sentence** verbatim ("Some tests run code that coverage cannot measure, or judge code without running it (they read what other tests recorded, or the source text), so a function shown as untested may be exercised or judged there; the runtime data section may say how many tests are affected.") and the Runtime data section prints "N tests judge code by reading what other tests recorded or the source text, rather than by running it: ..." with N = 5, 4, 11 under the model-bench, llm-gateway and falkor-chat roots. **Readback matches; Q1b continues.**

## 6. Step C: positive control, 3 P-hit v2 functions (TP-Q1b-04; **post-hoc, not a result**)

Validity of the v2 truth at `F`: `git diff --quiet a20268f6274d72d2a792174282a5c430cec16521 4a0b2dc585c600ba95f044a5a7872262bafad9aa -- llm-gateway model-bench falkor-chat/server`: exit 0 (the plan's wording, verbatim). Sample copy `q1b/pc3/` = `cpg/tests/data/ac14_recall/v2/base_*.json` plus an `inj_results.json` holding only `falkor-chat/server/falkorchat/storefront.py::Storefront.reset_all`, `storefront.py::_default_clock` and `storefront_api.py::build_storefront_router` (219 truth tests: 13 / 99 / 107). (`ingestion.py::_default_clock` is a different function and is not in it.) `score.py --run --sample q1b/pc3`, 331 s, rc 0; `unattributedChildren` {falkor-chat: 0}; `keyMerges` 0; `nodeidsWithoutFacts` 0.

| Truth tests | listed | missing | N | C | U | label sets |
|---|---|---|---|---|---|---|
| 219 | 212 | 7 | **7** | **0** | **0** | S 5, S+W 2 |

The 7 are exactly the 5 former U pairs (label S, was X) and the 2 former W-only C pairs (label S+W, was W). The 8th P pair (`build_storefront_router` x `test_no_route_can_raise_a_refusal_it_does_not_declare`) stays listed. Expected by hand: U 0, 5 + 2 N by S, one stays listed: **held**. `q1b_reports.py` over this run: 8 P pairs, 4 distinct tests, 7 N by S alone, every one with clause (SM 4 pairs, SR 3 pairs: reset_all x row-table SM, reset_all x raises SR, _default_clock x row-table SM, x no_response SM, x raises SR, router x row-table SM, router x raises SR), `RAN` edges to any symbol **0** for each (each test symbol exists in the store, testKind `unit`; other tests of the same file have RAN edges: 106 tests, 7,123 edges), `ranToInjected` false for all 7, so 0 instrument defects. (M3 on 3 functions, 7 / 219 = 3.2 %, is meaningless here and not a result.)

## 7. Step D: frozen v1 sample re-run at F (TP-Q1b-05)

Validity: `git diff --quiet 8d1767cc3e02d9c60aae8d3909cfc91d398f81b9 4a0b2dc585c600ba95f044a5a7872262bafad9aa -- llm-gateway model-bench falkor-chat/server`: exit 0; `score.py --validity --commit f1e3b670...`: `valid: true`, `changed: []`, build `8d1767cc`; `--dry`: 20 functions, 1,024 truth tests. `score.py --run` (all window pages; facts = the step A coverage run's `facts.json`; `--run-marker` = the run start; `--commit f1e3b670` because the default `HEAD` moved under me and the facts and store carry `f1e3b670`, same content as `F`), **1,429 s**, rc 0. `unattributedChildren` printed by the run: **`{falkor-chat: 0, llm-gateway: 0, model-bench: 0}`** (read before the prediction).

| Suite | functions | truth tests | listed | missing | N | C | U | label sets | M2 |
|---|---|---|---|---|---|---|---|---|---|
| llm-gateway | 7 | 286 | 270 | 16 | **15** | **1** | 0 | PU+W 16 | 0.99631 |
| model-bench | 7 | 702 | 702 | 0 | 0 | 0 | 0 | | 1.0 |
| falkor-chat | 6 | 36 | 36 | 0 | 0 | 0 | 0 | | 1.0 |
| **all** | **20** | **1,024** | **1,008** | **16** | **15** | **1** | **0** | PU+W 16 | **0.999009** (1008 / 1009, N excluded 15) |

- **M1 PASS** (U = 0). **M3 PASS**: C = 1 (1 / 1,024 = 0.0977 %, ceiling 1 %), C + N = 16 (1.5625 %, ceiling 3 %). W-any 16 (1.5625 %), W-only 0 beside C 1. M4: static found 1,008, not found by static 16 (of 1,024). `keyMerges` 0; `nodeidsWithoutFacts` 1 (a parametrized node id truncated at a space by the sampler's `\S+` regex, `test_a_bad_key_on_stdin_is_refused_and_not_stored[has...`; the key's other node ids have facts).
- The one C is `test_install_sh.py::test_bootstrap_pipeline_extracts_exactly_the_committed_tree_despite_a_hostile_repo`, labels PU+W, `notNBecause`: "the test also launches another binary: its in-process side is unexplained". The 15 N are the other `check_deployment` tests (`test_install_sh.py` 13, `test_deployment.py` 1, `test_holder_process.py` 1), labels PU+W, no blocker.
- Q1 to Q1b on this sample: C 16, N 0 (Q1) became C 1, N 15; U 0 both. P pairs in v1: 0 (`q1b_reports.py`, section 8).

**Pre-registered prediction (plan 2.6, 1): C 1, N 15, U 0; `unattributedChildren` 0 for all three; M1 pass; M3 pass (C 0.098 %, C + N 1.56 %); M2 about 0.999: CONFIRMED on every number** (C 1, N 15, U 0; 0/0/0; M1 pass; M3 pass at 0.0977 % and 1.5625 %; M2 0.999009).

## 8. Step H: e2e kind check (TP-Q1b-09; prediction 3 in its narrowed form)

`run/e2e.py` over the store at `f1e3b670` (raw read-only queries; `salesperson/` is unchanged between `F` and HEAD, `git diff --quiet`). Store counts by `testKind`: **e2e 8**, integration 200, unit 8,147 (Q1 report: 25 e2e, 200 integration, 8,332 unit); by file type: e2e 8 TypeScript; integration 200 Python; unit 7,910 Python, 205 TS, 23 JS, 9 other. The 8 e2e symbols (all kind `lambda`):

| Symbol | Lines | `test(` call it is the callback of |
|---|---|---|
| `salesperson/tests/e2e/mobile-shell.spec.ts::<anon>#1.<anon>#1` .. `#5` | 18-22, 24-39, 41-71, 73-80, 82-134 | the five `test(...)` calls at lines 18, 24, 41, 73, 82 (inside `test.describe` at 17) |
| `salesperson/tests/e2e/presenter.spec.ts::<anon>#1.<anon>#1` .. `#3` | 13-52, 54-93, 95-144 | the three `test(...)` calls at lines 13, 54, 95 (inside `test.describe` at 12) |

I read both spec files (grep of every `test(`, `it(`, `describe(` and arrow function): 5 + 3 = 8 `test(` calls, each start line equals an e2e symbol's start line. **Not direct test callbacks among the e2e symbols: none.** The inner callbacks (`page.route` handlers at mobile-shell lines 96, 108, 112; presenter 17, 35, 63, 104, 114; the `addInitScript`, `expect.poll` and `page.evaluate` arrows) and the two `test.describe` callbacks carry no e2e kind. The e2e count went 25 to 8 (17 fewer). **Prediction 3 (no e2e-kind item is an inner callback) held in the population itself** (all 8 listed and checked, not a 100-item sample; no blind-labeller round, as briefed). The unit count also fell by 185 (8,332 to 8,147; Q1's figures, I did not re-derive its composition); I did not trace why, and the TS/JS unit population (228) was not read item by item.

## 9. Step E: v3 fresh draw and classification (TP-Q1b-06)

**Draw.** Population: the three package roots at `F` read **by source** (`cpg/eval/ac14_recall/q1b_population.py`, `git show` + `ast`; a committed-QA-side new file, `draw.py` untouched): 273 / 514 / 697 functions and methods (property accessors excluded). Cross-checks: the same extractor at `8d1767cc` gives 273 / 514 / 697 and `draw.py` over it with the v1 seed `ccg-p3-tests-v1|8d1767cc3e02d9c60aae8d3909cfc91d398f81b9` reproduces the stored v1 `draw.json` for all three components (**True x 3**, the positive control of the draw rule; my first extractor versions missed property accessors and inner functions under `with`/`if` and failed this control, fixed before the result); and the store at `f1e3b670` (raw query: `Symbol` kind function/method, no `testKind`, under the three roots) holds 1,484 symbols whose qnames equal the source population's 1,484 exactly (no source-only, no store-only). Draw: `draw.py --population <population at F> --seed 'ccg-p3-tests-v3|4a0b2dc585c600ba95f044a5a7872262bafad9aa' --n 40` (the **explicit** `--seed`, full hash, pipe included; `--commit F` alone would have drawn with the v2 seed, Pass 13 Q3). Baselines (2 per component, scratch copy without `.git`): llm-gateway 0 / 0 failed, model-bench 0 / 0, falkor-chat 56 / 56 (as in Q1). `sample.py` with `inject.py`, quota 10 each: **31 tries, 30 truth functions, 1 skip** (`falkor-chat/server/falkorchat/api.py::get_context`, `skip-no-failing-test`; no timeout, no collection skip), 1,764 s; shortfall `{}`. Truth: **2,404 truth tests** (llm-gateway 1,282, model-bench 872, falkor-chat 250; 1,139 distinct (file, function) test keys), 0 removed as baseline failures. Functions of v3 also drawn before: 0 in v1, **1 in v2** (`llm-gateway/src/llmgateway/engine.py::Gateway._interpret`).

**Classification.** `score.py --sample <v3 dir> --run`, 1,885 s, rc 0, facts = step A, store = step B; `unattributedChildren` `{falkor-chat: 0, llm-gateway: 0, model-bench: 0}`; `keyMerges` 0; `nodeidsWithoutFacts` 0.

| Suite | functions | truth | listed | missing | N | C | U | label sets | M2 |
|---|---|---|---|---|---|---|---|---|---|
| llm-gateway | 10 | 1,282 | 1,279 | 3 | 3 | 0 | 0 | PU 1, PU+W 2 | 1.0 |
| model-bench | 10 | 872 | 872 | 0 | 0 | 0 | 0 | | 1.0 |
| falkor-chat | 10 | 250 | 249 | 1 | 1 | 0 | 0 | S 1 | 1.0 |
| **all** | **30** | **2,404** | **2,400** | **4** | **4** | **0** | **0** | PU 1, PU+W 2, S 1 | **1.0** (2,400 / 2,400, N excluded 4) |

The 4 missing pairs (`out/v3.json`): `ownercheck.py::read_owner_file` (PU+W), `ownercheck.py::_dir_problem` (PU+W) and `records.py::_Closing.__enter__` (PU), all x `llm-gateway/tests/test_service_entry.py::test_the_shim_runs_isolated_from_its_own_src_and_ignores_the_environment` (one distinct test, it launches the shim; class N, no blocker); and `falkor-chat/server/falkorchat/services.py::Services.ensure_actor` x `falkor-chat/server/tests/test_storefront_api.py::test_every_row_of_the_table_was_produced_by_execution` (label **S** alone, class N).

**Gates.** **M1 PASS** (U = 0). **M3 PASS**: C = 0, C + N = 4 (0.1664 % of pairs, ceiling 3 %). W-any 2 (0.0832 %), **W-only 0 beside C 0**. M4: static found 1,873, not found by static 531 (of 2,404). M5: section 10. M2 = 1.0.

**C and C + N under several denominators** (C is 0 under each; C + N is the figure that moves):

| Denominator | truth | C | C / truth | C + N | (C + N) / truth |
|---|---|---|---|---|---|
| truth pairs (function x test) | 2,404 | 0 | 0 % | 4 | 0.1664 % |
| distinct (file, function) tests | 1,139 | 0 | 0 % | 2 distinct tests | 0.1756 % |
| llm-gateway pairs | 1,282 | 0 | 0 % | 3 | 0.2340 % |
| model-bench pairs | 872 | 0 | 0 % | 0 | 0 % |
| falkor-chat pairs | 250 | 0 | 0 % | 1 | 0.4000 % |

(distinct tests per component: llm-gateway 351, model-bench 540, falkor-chat 248.)

**S4 reports (`cpg/eval/ac14_recall/q1b_reports.py`, plan 2.4, Pass 13 Q2; a QA-side new file, `classify.py` and `score.py` untouched).**
- Truth pairs in P: **2 of 2,404 (0.0832 %)**, 2 distinct tests; **1 listed, 1 missing**. The listed pair: `model-bench/modelbench/lmstudio.py::LMStudio._url` x `model-bench/tests/test_lmstudio.py::test_every_raise_site_of_lmstudio_call_failed_is_covered_here` (clause SR). The missing pair is the S one above (clause SM).
- N by S alone: 1 pair, clause SM; `RAN` edges of the test symbol (read-only `ccg raw`; the symbol is found in the store, `testKind` unit): **0**, `ranToInjected` false, so no instrument defect and 0 pairs moved to U.
- P tests at `F`: falkor-chat 11, llm-gateway 4, model-bench 5 = 20, 0 unparsable, equal by name to the plan's Appendix (20 names); the list with clause is `q1b/scan_F.json`. The 3 PU N pairs are not P.
- **Pre-registered prediction (plan 2.6, 2): U = 0; C at most 1 %; C + N at most 3 %; P pairs 0 to 0.4 % of v3's truth pairs; falsifier U above 0. Held on every number: U = 0 (falsifier not hit); C 0 of 2,404; C + N 0.1664 %; P pairs 0.0832 %.** What this licenses is as the plan states: M1 holds at `F` for this draw, with P an enumeration of 20 and the coverage-blind residual unsampled. The chain's behaviour on unseen P data is evidenced here by one missing pair (plus the post-hoc control of section 6).

## 10. Step F: the C6 anchors (TP-Q1b-07)

`run/anchors.py` (the six anchors of Q1: `ask tests-for-change` per qname, canonical JSON bytes, `RAN` edges into the anchor by a raw query), store at `f1e3b670`; Q1 values from the Q1 report section 5:

| Anchor | bytes | confirmed | RAN | Q1 bytes | Q1 confirmed | Q1 RAN |
|---|---|---|---|---|---|---|
| `ConfigSource.get` | 209,234 | 301 | 301 | 209,969 | 301 | 301 |
| `write_in_home` | 100,765 | 34 | 34 | 100,677 | 34 | 34 |
| falkor-chat `llm.py::_default_transport` | 112,814 | 56 | 2 | 112,566 | 56 | 2 |
| falkor-chat `embedding.py::_default_transport` | 92,878 | 9 | 0 | 92,635 | 9 | 0 |
| `render_cell` | 121,685 | 82 | 0 | 121,597 | 82 | 0 |
| `_scan_leading_trivia` | 116,892 | 70 | 0 | 116,804 | 70 | 0 |

All under 600,000 (**M5 pass true**; largest 209,234). Confirmed and `RAN` counts equal Q1's for all six (the brief says "five"; Q1 and this run measure six). Total `RAN` edges 119,544 (Q1) to **119,571** (+27). The byte sizes differ from Q1's by small amounts in both directions; I did not itemize why.

## 11. Step G: D-3 re-check, range preview and structured review (TP-Q1b-08)

`run/stepG.sh`: `preview create --repo graphmind-ai-lab --base ed52e489f2b999ff90c5531b4f2a1356f8d92817 --head f1e3b670c719f456af0783f0ca9a24710b9e25a1` through the offline sandbox with default limits, `docker stats` of the `ccg-sbx*` containers every 5 s. **Head choice:** I used `f1e3b670` (the commit the three `CoverageRun` nodes carry, content-equal to `F` under the measured trees) rather than the literal `F`, so that all three runs stay `merged` on the head overlay as in Q1 and the notice can ride; with head `F` they would be stale. Same base as Q1.

- Preview: rc 0, **2,840 s** wall (47:19.94 `/usr/bin/time`, client peak RSS 2,670,292 KB; CLI `seconds`: base 1632.866, head 1087.025, load 27.384, total 2747.954), `built` base 74 / head 0, `reused` 1274 / 1409, **136** changed units (Q1's range preview: 72 built, 120 changed). Sandbox containers sampled: 37 samples over 29 distinct names, **peak memory 1,303.55 MiB (1.273 GiB, 31.8 % of the 4 GiB default)**, peak CPU 411.83 %; no 137, no limit fired (sub-5-s peaks may be missed). Store `used_memory`: 448,338,240 bytes (427.57 M) before, **1,317,134,080 (1.23 G)** with the preview, 1,056,316,128 (1007.38 M) read right after the drop (lazy free, as in Q1; not re-read later).
- **Structured `review`** (`{"useCase":"review","anchor":{"kind":"change","repo":"graphmind-ai-lab","base":"ed52e489...","head":"f1e3b670..."},"overlay":"<id>"}`, `ask --format markdown`): **rc 0 after 1,267 s, an answer, not `store-error`** (`out/range_review.md`: 13,504,568 bytes, 119,115 lines; 0 occurrences of `store-error`). Summary line "12119 items listed (37 confirmed, 12082 possible)"; "Test impact: Coverage runs (3)": all three `merged`, commit `f1e3b670c719`. The Summary carries the **union notice sentence** (line 177, verbatim as in section 5) and "Test impact: Runtime data" prints, per run: model-bench "5 tests judge code by reading..."; llm-gateway "47 of 85 tests that started a process...", "82 tests use a package- or session-scoped fixture...", "4 tests judge code by reading..."; falkor-chat "86 of 146...", "1138 tests...", "11 tests judge code by reading..."; then "196 of 200 listed functions lie outside what was measured and no test ran them: static reach only."
- A second `ask` of the same request in JSON (queued by my script) was **killed by me** after about a minute (rc 143, `out/range_review_json_rc.txt`) to save time; it is not a result. The preview was dropped (`{"dropped":true,"overlay":"0f7313c3ad5398d22e90b1f5111fe286"}`).
- **Prediction 4 (plan 2.6): the range review returns an answer, not a store-error, and prints the notice lines: CONFIRMED.** (Q1: `store-error: a unit named by the answer has no Unit row` after 11 min, same base.)

## 12. Predictions: which held (plan 2.6)

| # | Prediction | Outcome |
|---|---|---|
| 1 | v1 at `F`: `unattributedChildren` 0 for all three; C 1, N 15, U 0; M1 pass; M3 pass (C 0.098 %, C + N 1.56 %); M2 about 0.999 | **CONFIRMED** on every number (section 7): 0/0/0; C 1, N 15, U 0; 0.0977 %, 1.5625 %; M2 0.999009 |
| 2 | v3: U = 0; C at most 1 %; C + N at most 3 %; P pairs 0 to 0.4 % of truth pairs; falsifier U above 0 | **HELD** (section 9): U 0; C 0 of 2,404; C + N 4 (0.1664 %); P pairs 2 (0.0832 %) |
| 3 | e2e kind: no e2e-kind item is an inner callback | **HELD in the whole population** (8 of 8 are direct `test()` callbacks; 25 before); the 100-item sample and blind labeller were not run, as briefed (section 8) |
| 4 | D-3: range review returns an answer and prints the notice lines | **CONFIRMED** (section 11) |
| - | Positive control (post-hoc, not a result): U 0; 5 former U and 2 W-only C pairs N by S; the listed pair stays listed | **held** (section 6) |
| - | Readback 11 / 4 / 5 and the union sentence | **matched** (section 5) |

## 13. Defects and observations

No defect against a pre-registered prediction and no instrument defect (no `RAN` edge to an injected function on any N-by-S pair; the positive control gave the expected classes). Observations for the record:

| ID | Sev | Observation | Evidence |
|---|---|---|---|
| O-1 | minor (tooling) | The coverage sidecars, facts records and the store's `builtCommit` carry `git rev-parse HEAD` at the time of the run (`f1e3b670`), not `F`; `score.py --run` defaults `--commit` to `HEAD`, which moved three times during the run (other sessions committed docs and dashboard files), and the first control run was refused (`facts-commit-mismatch`, rc 3) until `--commit f1e3b670...` was given. The tree content under the measured components is equal to `F` throughout (`git diff --quiet F HEAD -- cpg llm-gateway model-bench falkor-chat salesperson` = 0 before and after every heavy step), so the facts are valid for `F` by content, not by hash | `out/pc3.err` first attempt; `run/guard.sh` lines |
| O-2 | minor (tooling) | `score.py --validity` is v1-only (hard-coded build commit); v2 and v3 truth validity was checked with the plan's `git diff --quiet` verbatim (Pass 13 Q4c) | section 6, 7 |
| O-3 | minor | `unattributedChildren` is a sidecar field only; the readback of "run entries read ... (and `unattributedChildren`)" is satisfied by the sidecar and the classifier's printed value, not by the answer's run entry | section 5 |
| O-4 | minor | The population extractor must exclude property accessors and recurse into `with`/`if` bodies to match the store's 273 / 514 / 697; recorded in the script header | section 9 |
| O-5 | usability | The structured range `review` is 13.5 MB of Markdown (119,115 lines, 12,119 items, 12,082 of them `possible`) and took 1,267 s on a 136-unit preview; it is an answer, but not a readable one | section 11 |
| O-6 | minor | Sampler node ids are cut at the first space (`\S+` regex): 35 v1 truth node ids (5 keys) of parametrized tests have no facts record; only 1 lies on a missing key (`nodeidsWithoutFacts` 1) and that key's other node ids carry the labels, the rest are on listed keys, so the classes are unaffected here | section 7 |
| O-7 | info | In v3 the only P pair outside the listed set (`Services.ensure_actor` x `test_every_row_of_the_table_was_produced_by_execution`) is N by S; the 3 other N pairs are PU (one launching test), which are N only because `unattributedChildren` is 0 (D-1 fixed) | section 9 |
| O-8 | info | The brief and Q1 both say "five C6 anchors"; six anchors are measured (the falkor-chat `llm.py` and `embedding.py` `_default_transport` count as two) | section 10 |

## 14. Coverage, gaps, limits

- **Covered:** readback; the post-hoc positive control on the real chain (plugin flag, sidecar, importer, store, run entry, notice, classifier) with 8 real P pairs; the frozen sample at `F` (20 functions, 1,024 truth tests); a fresh v3 draw (30 functions, 2,404 truth tests) with the S4 reports and the `RAN` check; six anchors; one full-size range preview and structured review; the e2e kind population.
- **Not covered / limits:** v3 holds 2 P pairs (1 missing), so the S branch of the classifier is exercised on unseen data once; the 382-test coverage-blind residual outside P is unsampled (plan 2.1; I did not read it); 30 functions per sample bound the rate loosely; truth is a lower bound (a swallowed exception hides a test); the scratch copy has no `.git`, so the falkor-chat baseline excludes 56 tests; the e2e check is a population read, not the 100-item blind sample; the preview's sandbox peak is a lower bound (5-s sampling); **v2 was not re-run as a sample** (its Q1 result, M1 FAIL with U = 5, C 11, stays as recorded); no blind-labeller round; the `AC-14` decision is not mine.
- **Held-out data and `~/.local/share/ccg-eval/` were not read; no file with `key` in its name was opened.**

## 15. Seconds per heavy step, teardown, artifacts

| Step | Seconds |
|---|---|
| coverage run with children | 288 |
| plain facts runs | 55 + 27 + 81 |
| refresh | 2,301 |
| positive control (3 functions) | 331 |
| frozen v1 classification | 1,429 |
| v3 baselines (6 runs) | 299 |
| v3 injection (31 tries) | 1,764 |
| v3 classification | 1,885 |
| six anchors | under 3 min (not timed) |
| range preview (74 base units built) | 2,840 |
| structured review on it | 1,267 |

One heavy step at a time throughout (at most one pytest tree, one build, one injection). **Teardown:** `ccg-falkordb.sh --throwaway down` stopped and removed `ccg-falkordb-tw-16390` (exact name, my own); my facts and injection containers were stopped by their scripts' traps; the preview was dropped. `docker ps` at the end shows `crazy_hellman`, `charming_elgamal`, `kind_payne` and `falkordb-dev`, none started by me and none touched (the two `dashboard-test-*` containers seen mid-run belonged to another session and were gone at the end). Left in place (gitignored): `cpg/.ccg-work/coverage-q1b/`. **Created by me (nothing committed):** this report, section 9 of `docs/test-plans/connected-code-graph-p3-tests-recall.md`, and two new files `cpg/eval/ac14_recall/q1b_reports.py` and `cpg/eval/ac14_recall/q1b_population.py` (QA-side; untracked, outside the frozen chain: `git diff F HEAD` over the measured trees is unchanged by them). No source, plan or review document edited. Scratch: `/tmp/claude-1000/s/545725601446/scratchpad/q1b/`.
