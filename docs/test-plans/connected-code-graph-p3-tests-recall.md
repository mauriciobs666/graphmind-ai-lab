# Connected code graph P3 D-9 (AC-14 recall): Q0 baseline split, test plan

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9) · **Reviews:** `docs/reviews/connected-code-graph-p3-tests-recall.md`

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
