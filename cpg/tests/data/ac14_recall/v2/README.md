# AC-14 recall: the fresh sample v2 (recorded fail)

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9)

The first **fresh** draw of AC-14's recall check (Q1, `docs/test-reports/connected-code-graph-p3-tests-recall-q1-report.md`),
copied from the QA scratch so a reboot cannot lose it: the closing re-run (`docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md`
2.6) quotes v2's result "unchanged" and runs the positive control (`score.py --run` over v2's three P-hit functions) from this truth.
Same file layout as the frozen sample one directory up; instrument: `cpg/eval/ac14_recall/` (`score.py --sample <this dir>`).

**Its result stays recorded as a fail: M1 failed with U = 5** (C 11, N 0, over 2,426 truth tests, classified by the rule before the
state-coupled class). It is not rewritten, not re-classified and not re-drawn; v3 is the closing fresh evidence.

| Item | Value |
|---|---|
| Seed | `"ccg-p3-tests-v2|a20268f6274d72d2a792174282a5c430cec16521"` (the pipe is part of the string) |
| Freeze commit (build and coverage run) | `a20268f6274d72d2a792174282a5c430cec16521` |
| Draw | `draw.py --commit a20268f6... --n 40`; 40 ranked candidates per component; taken in order until 10 / 10 / 10 had a failing test |
| Result of the sampling | 31 tries, 30 truth functions, 1 skip (`keyholder.py::FS.lstat`, `skip-no-failing-test`); 2,018 s |
| Truth | 2,426 truth tests (llm-gateway 1,200, model-bench 855, falkor-chat 371); 0 removed as baseline failures |
| Baselines | 2 per component: llm-gateway 0 / 0 failed, model-bench 0 / 0, falkor-chat 56 / 56 (none is a truth test) |

| File | Content |
|---|---|
| `draw.json` | the ranked candidates per component (as the frozen sample's) |
| `inj_results.json` | one row per tried function: `comp`, `qname`, `id`, `status`, `truth` (node ids relative to the component directory), `tail` |
| `base_<component>_{1,2}.json` | the two baseline runs of the unmodified copy: `failed` node ids and the pytest tail |
| `baseline.log`, `sample.log` | the baseline summary lines and the one line per tried function of the sampler |
| `q1_score_recorded.json` | the Q1 `score.py --run` output on this sample (classes, M1 to M4, the 16 missing tests with class, labels and `notNBecause`): the recorded classification |

Size: about 390 KB in 11 files. All of it is needed: `score.py --run` reads `inj_results.json` and the six `base_*.json`
(`load_sample`); `draw.json` and `q1_score_recorded.json` are the record the loader test checks them against. Not copied
(the control does not read them): the Q1 facts records, the answers and the coverage run (rebuilt at the freeze commit `F`).

**Validity:** describes the code at `a20268f6`; `validity.py` (`git diff --quiet a20268f6 <commit> -- llm-gateway model-bench falkor-chat/server`)
must pass before the data is used as truth at a later commit.
