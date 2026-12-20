# Connected code graph P3 D-9 (AC-14 recall): Q0 baseline split, test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9) · **Reviews:** `docs/reviews/connected-code-graph-p3-tests-recall.md`

Plan row: `docs/plans/connected-code-graph-p3-tests-recall.md` section 3 row Q0, with 2.2 (labels), 2.5 (M1 to M5) and 4. This plan covers **Q0 only** (the baseline split); Q1 (the closing re-run) gets its own successor plan.

## 1. Scope and objective

Split the 87 missing truth tests of the frozen 20-function raise-injection sample (`cpg/tests/data/ac14_recall/`) by label (W cap, P? launched, F repository-defined fixture scope, X other) at **one frozen commit**, with today's coverage run (no child measurement, U2a does not exist), and apply the plan's stop rule on the W shares. Q0 does **not** decide the next design.

## 2. References

`docs/plans/connected-code-graph-p3-tests-recall.md` (1, 2.2, 2.5, 3 row Q0, 4); `docs/reviews/connected-code-graph-p3-tests-recall.md` Passes 1 to 5; `docs/test-reports/connected-code-graph-p3-c2-report.md` sections 2, 5, 6 (recipe); instrument `cpg/eval/ac14_recall/` (`score.py`, `lister.py`, `classify.py`, `facts.py`, `validity.py`); U1's `possibleTestsWindow`.

## 3. Risks

| Risk | Handling |
|---|---|
| The commit moves mid-run (other sessions commit) | `git rev-parse HEAD` recorded before the coverage run and re-read after every heavy step; the coverage sidecar commit and the store's `builtCommit` must equal it; a move under the three components invalidates the run |
| The frozen sample is stale at the frozen commit | `score.py --validity` at that commit (`TP-Q0-01`) |
| The lister reads pages across a snapshot change | the lister aborts on a changed `stamp`; one store, no refresh during listing |
| The facts plugin disturbs the suites | plain run (no coverage); pass counts compared with the coverage run |
| Parallel heavy load crashes the machine | one heavy step at a time (coverage, refresh, facts runs, listing) |
| Shared stores | own throwaway store only; no contact with 6390, `ccg-falkordb-tw-16390`, `falkordb-dev` |

## 4. Test items

| ID | Title | Steps | Expected | Priority | Type |
|---|---|---|---|---|---|
| TP-Q0-01 | Validity at the frozen commit | `score.py --validity --commit <frozen>`; `score.py --dry` | `valid: true`, no changed file; 20 functions, 1,024 truth tests | high | functional |
| TP-Q0-02 | Coverage run at the frozen commit | `run_coverage.sh` with own `--out` and `--work`, own FalkorDB container for falkor-chat | exit 0 for three components, sidecar `commit` = frozen commit, pass counts as the previous baseline | high | integration |
| TP-Q0-03 | Refresh at the frozen commit, own throwaway store | `refresh` with `CCG_MANIFEST` (three coverage entries), `CCG_WORK_ROOT`, `CCG_REPO_ROOT` | exit 0; 3 `CoverageRun` nodes `merged`; `builtCommit` = frozen commit | high | integration |
| TP-Q0-04 | Facts: fixture closure and launches | throwaway plugin (not shipped, not in the tree): `--collect-only` and a plain run of the three suites | a facts record per component in the shape of `cpg/eval/ac14_recall/facts.py` (validated by `read_facts`); pass counts equal the coverage run | high | functional |
| TP-Q0-05 | Lister and classifier over the 20 functions | `score.py --run` with the three facts files and the five C6 anchors (M5) | the 87 misses, each with a label set; M1 to M5 as JSON | high | acceptance |
| TP-Q0-06 | Stop rule | compute W-any, W-only shares of the 87 and the split W only / W+F / W+P? / W+both | stated; stop for the architect when W-any is above 25 % of the misses | high | acceptance |
| TP-Q0-07 | Consistency checks | the missing count per suite equals the report row (59, 28, 0); per-function counts; HEAD unchanged at the end | equal, or the difference reported | medium | functional |

## 5. Environment and data

Own scratch directory (venvs, work root, credentials, logs). Own throwaway store `ccg-falkordb-tw-16393` (`cpg/infra/ccg-falkordb.sh --throwaway up`, stopped by exact name at the end). Coverage reports in `cpg/.ccg-work/coverage-q0/` (gitignored), not the live default `--out`. The facts plugin lives in the scratch directory.

## 6. Entry and exit

Entry: U0 and U1 committed and gated; the store is reachable. Exit: every item has a recorded outcome; the report states the split, M1 to M5 as the classifier computes them (P labels "not measured at Q0"), and the stop-rule outcome.

## 7. Out of scope

The next design (U2a onward), the fresh sample (Q1), the held-out data and `~/.local/share/ccg-eval/`, any source edit, the live store 6390.

## 8. Q1: the closing re-run (added 2026-12-19; report `docs/test-reports/connected-code-graph-p3-tests-recall-q1-report.md`)

Plan row: `docs/plans/connected-code-graph-p3-tests-recall.md` section 3 row Q1 with 2.2 to 2.5. A fresh `qa-engineer` instance, one frozen commit (`a20268f6274d72d2a792174282a5c430cec16521`, `git rev-parse HEAD` at start; a move by docs-only commits is stated), own throwaway store, one heavy step at a time. The gates are the plan's (M1 U = 0; M3 C / truth at most 1 %, (C + N) / truth at most 3 %); Q-C (whether "cap alone" means C) is an open stakeholder question, so the report records PASS/FAIL per gate and "met in part" or "would be met under Q-C", never "met".

**Risks.** The commit moves mid-run (re-read after each heavy step); `unattributedChildren` above 0 for a component makes its PU tests C by rule (printed before the prediction is read, analyst F4); the 4 GB sandbox default may kill a full-size preview build (reported as the finding, limits not raised by me); the machine crashed twice under parallel load (strictly serial heavy steps); the fresh truth needs real injection runs (hang timeouts and skips reported, never replaced silently).

| ID | Title | Steps | Expected | Priority | Type |
|---|---|---|---|---|---|
| TP-Q1-01 | Frozen sample still valid | `score.py --validity --commit HEAD`; `--dry` | `valid: true`, 20 functions, 1,024 truth tests | high | functional |
| TP-Q1-02 | Coverage run with children, all three components | `run_coverage.sh --out cpg/.ccg-work/coverage-q1 --work <scratch>` | exit 0; pass counts as c2/Q0 (1113 / 3674 + 2 xfailed / 3793 + 2 skipped + 2 xfailed); `unattributedChildren`, process, fixture counts, child file count and bytes recorded; work under 2 GB | high | integration |
| TP-Q1-03 | Plain facts run with the committed plugin | `-p ccg_cov_plugin --ccg-facts` per suite, no coverage | `facts.read_facts` accepts each record; same pass counts; launches and fixtures equal the coverage run's | high | functional |
| TP-Q1-04 | Refresh at the frozen commit with the coverage sidecars | `refresh` with `CCG_MANIFEST`, `CCG_WORK_ROOT`, `CCG_REPO_ROOT` | exit 0; 3 `CoverageRun` nodes `merged`, `commit` = `builtCommit` = frozen | high | integration |
| TP-Q1-05 | Frozen sample classified (prediction) | `score.py --run` with the coverage-run facts | classes N/C/U per suite, M1 to M5, W-any, W-only; prediction C = 0, N = 16 CONFIRMED or REFUTED with `unattributedChildren` printed first | high | acceptance |
| TP-Q1-06 | Fresh sample (closing evidence) | population from the store, `draw.py` seed `ccg-p3-tests-v2|<commit>`, 30 functions (10 per component), `sample.py` with real `inject.py` after two baselines per component, same classifier | U, C, N, (C+N)/truth, share of truth from process or fixture files; M1 and M3 PASS/FAIL | high | acceptance |
| TP-Q1-07 | Five C6 anchors | `ask` per anchor | bytes under 600,000; confirmed count; `RAN` delta against c2/Q0 | high | non-functional |
| TP-Q1-08 | Rendered notice | one `tests-for-change` and one `review` rendering (Markdown) | the process and fixture lines present as designed | medium | functional |
| TP-Q1-09 | Full-size preview under the new sandbox limits | `preview create` of a one-line patch through the offline sandbox (defaults) while `docker stats` is sampled every 10 s; `INFO memory` before and with the preview; `preview drop` | peak memory and CPU, wall seconds, whether a limit fired (137), store `used_memory` both ways | high | non-functional |
| TP-Q1-10 | Structured `review` of the preview over the merged coverage run | `ask` review `--format markdown` on the preview | testImpact runtime evidence section: runtime-tested items shown as tested; notice lines | high | functional |
| TP-Q1-11 | Kind-check sample | stratified draw (25 integration, 25 e2e, 25 unit, 25 nontest), seeded; blind file without the kind, sealed key file | two files written; the key is not read again | medium | exploratory |

Out of scope: any source edit, the live store 6390, held-out data, the labeller (teco's), deciding Q-C, TS and shell coverage.

## 9. Q1b: the closing re-run at the freeze commit (added 2026-12-19; report `docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md`)

Procedure: `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.6; findings Q1 to Q4 of `docs/reviews/connected-code-graph-p3-tests-recall.md` Pass 13. A fresh `qa-engineer`, freeze commit `F` = `4a0b2dc585c600ba95f044a5a7872262bafad9aa`, one heavy step at a time, own throwaway store, scratch `/tmp/claude-1000/s/545725601446/scratchpad/q1b/`. Guard before and after every heavy step: `git diff --quiet F HEAD -- cpg llm-gateway model-bench falkor-chat salesperson` is 0 and `git status --short` over the same trees is empty; a move stops the run. Predictions are those of plan 2.6 (quoted in the report, outcome per number). This section adds new items only; sections 1 to 8 stay as executed. AC-14 is not decided here.

**Tooling written by this run (QA side, no edit of `classify.py`/`score.py`):** a readback script; a population extractor (store, and a source-level extractor for the v1 control as of `8d1767cc`); an S4 report script (`cpg/eval/ac14_recall/q1b_reports.py`: truth pairs in P per sample, clause per N-by-S pair, list of P tests with clause, `RAN` check); a 3-function copy of `cpg/tests/data/ac14_recall/v2/` for the positive control.

| ID | Title | Steps | Expected | Priority | Type |
|---|---|---|---|---|---|
| TP-Q1b-01 | Coverage run with children at F | `run_coverage.sh --out cpg/.ccg-work/coverage-q1b --work <scratch>`; plain facts runs | exit 0; pass counts as Q1; per-component `unattributedChildren` and `stateCoupledTests` printed before any prediction is read | high | integration |
| TP-Q1b-02 | Refresh at F, own throwaway store | `refresh` with the three sidecars | exit 0; 3 `CoverageRun` nodes `merged` at F | high | integration |
| TP-Q1b-03 | Readback (guard) | run entries: `stateCoupledTests` falkor-chat 11, llm-gateway 4, model-bench 5, `unattributedChildren` 0; one `tests-for-change` answer prints the union Summary sentence and a state line per component | equal; a mismatch stops Q1b | high | contract |
| TP-Q1b-04 | Positive control, 3 P-hit v2 functions (post-hoc, not a result) | `git diff --quiet a20268f6 F` over `llm-gateway model-bench falkor-chat/server`; `score.py --sample <3-function copy> --run` | U 0; 5 former U pairs and 2 W-only C pairs N by S; the listed pair stays listed; otherwise instrument defect, stop | high | acceptance |
| TP-Q1b-05 | Frozen v1 re-run at F | `git diff --quiet 8d1767cc F` over the same paths; `score.py --run` | prediction C 1, N 15, U 0; `unattributedChildren` 0 per component | high | acceptance |
| TP-Q1b-06 | v3 fresh draw and classification | `draw.py --seed 'ccg-p3-tests-v3|F'`, 30 functions 10/10/10, 2 baselines per component, `sample.py` quota 10, `score.py --run`; S4 reports | prediction U = 0, C at most 1 %, C + N at most 3 %, P pairs 0 to 0.4 %; C/truth under three denominators, W-any and W-only, M1 to M5 | high | acceptance |
| TP-Q1b-07 | The five C6 anchors | `ask` per anchor | bytes under 600,000; confirmed count; `RAN` delta against Q1 | high | non-functional |
| TP-Q1b-08 | D-3 re-check | range preview `ed52e489` to F, structured `review`; drop | an answer, not store-error | high | functional |
| TP-Q1b-09 | e2e kind check | list store symbols with testKind e2e; read the two spec files | only direct `test()`/`it()` callbacks; count against 25 before | medium | functional |

Out of scope: deciding AC-14, the blind-labeller round, any source/plan/review edit, held-out data, `~/.local/share/ccg-eval/`, the live store 6390.
