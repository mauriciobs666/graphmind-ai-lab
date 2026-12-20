# AC-14 recall: the fresh sample v3 and the Q1b closing records

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9)

The closing fresh draw of AC-14's recall check and the recorded scores of the Q1b re-run
(`docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md`, gate `docs/reviews/connected-code-graph-p3-tests-recall.md` Pass 14),
copied from the QA scratch so a reboot cannot lose the closing evidence. Same layout as `../v2/`; instrument `cpg/eval/ac14_recall/` (`score.py --sample <this dir>`).

| Item | Value |
|---|---|
| Freeze commit `F` (the code the draw and the truth describe) | `4a0b2dc585c600ba95f044a5a7872262bafad9aa` |
| Seed | `"ccg-p3-tests-v3|4a0b2dc585c600ba95f044a5a7872262bafad9aa"` (the pipe is part of the string; passed as an explicit `--seed`, `--commit` alone would draw with the v2 seed) |
| Population | 273 / 514 / 697 functions at `F`, read by source with `cpg/eval/ac14_recall/q1b_population.py` (`git show` + `ast`, no store); 40 ranked candidates per component in `draw.json`, taken in order until 10 / 10 / 10 had a failing test |
| Result of the sampling | 31 tries, 30 truth functions, 1 skip (`falkor-chat/server/falkorchat/api.py::get_context`, `skip-no-failing-test`) |
| Truth | 2,404 pairs (llm-gateway 1,282, model-bench 872, falkor-chat 250), 1,139 distinct (file, function) tests; 0 removed as baseline failures |
| Recorded v3 score | U 0, C 0, N 4 (listed 2,400, missing 4); `unattributedChildren` 0 / 0 / 0 |
| Recorded v1-at-F score | over the frozen sample (`../`, 1,024 pairs): U 0, C 1, N 15, all 16 on `keyholder.py::check_deployment` |
| Recorded positive control | `score.py --run` over the 219 pairs of v2's three P-hit functions, post-hoc, "not a result": U 0, C 0, N 7 (listed 212) |

**Why the sidecars say `f1e3b670`.** The coverage facts, their sidecars and the throwaway store were built from the working tree at the run's
HEAD `f1e3b670c719f456af0783f0ca9a24710b9e25a1`, a descendant of `F`. `git diff --quiet F f1e3b670 -- cpg llm-gateway model-bench falkor-chat salesperson`
is rc 0 (the commits in between touch only `dashboard/`, `docs/`, `AGENTS.md`, `REVIEW.md`), so the measured trees are those of `F`; the stamp is
the build's, not a different code state (report O-1).

| File | Content |
|---|---|
| `inj_results.json`, `base_<component>_{1,2}.json` | the sample: one row per tried function (`truth` node ids relative to the component directory) and the two baseline runs per component (what `score.load_sample` reads) |
| `draw.json` | the ranked candidates per component under the v3 seed (equal to `draw.rank` over the population at `F`) |
| `baseline.log`, `sample.log` | the baseline summary lines and the one line per tried function of the sampler |
| `v3_score_recorded.json`, `v1_at_F_score_recorded.json`, `pc3_score_recorded.json` | the recorded `score.py --run` outputs (classes, M1 to M4, every miss with class, labels, `notNBecause`) |
| `scan_P_at_F.json` | the list of P (the state-coupled predicate) tests at `F` per component: 11 / 4 / 5 |
| `readback.txt` | the readback guard's output: the three merged runs with `stateCoupledTests` 11 / 4 / 5 (llm-gateway 4, model-bench 5, falkor-chat 11) and the sidecars' key figures |
| `coverage_summary.txt` | the three coverage runs' summary lines |
| `anchors_out.txt`, `anchor_qnames.json` | the M5 anchor check's output (six answers, largest 209,234 bytes, bound 600,000) and its input |

Not copied: the answers, the facts records, the injection scratch copy, the store, the positive control's sample (its three P-hit functions' `inj_results.json`)
and the range-review output (13.5 MB; report section 10). Size: about 450 KB.

**Scripts.** The report's tables rest on `cpg/eval/ac14_recall/q1b_reports.py`, `q1b_population.py` (offline, tested in `cpg/tests/test_ac14_recall_q1b_tools.py`),
`q1b_analyze.py` (offline, tested in `cpg/tests/test_ac14_recall_v3_data.py`), and `q1b_readback.py`, `q1b_anchors.py`, `q1b_e2e.py` (each needs a live ccg
store and says so in its docstring). The three live-store scripts are the scratch scripts parametrised (CLI command and output directory as arguments,
no hard-coded scratch paths); `q1b_readback.py` additionally fails on a count other than 11 / 4 / 5, the scratch version only printed.

**Validity:** describes the code at `F`; `validity.py` must pass before the data is used as truth at a later commit. Tests: `cpg/tests/test_ac14_recall_v3_data.py`.
