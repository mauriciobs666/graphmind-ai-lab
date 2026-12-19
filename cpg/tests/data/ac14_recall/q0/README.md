# AC-14 recall: the Q0 inputs

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9)

The recorded inputs of the Q0 baseline split (`docs/test-reports/connected-code-graph-p3-tests-recall-report.md`) at commit `b9b23ff2`
(`frozen_commit.txt`), so the classifier re-runs with no store and no refresh:
`cd cpg && .venv/bin/python eval/ac14_recall/score.py --offline tests/data/ac14_recall/q0`.

| File | Content |
|---|---|
| `facts_<component>.json` | the three plain-mode facts records of Q0 (no `dataFile`/`attributed`, so every launch is `P?`) |
| `answers.json` | per function of the 20: the truth keys listed in the default answer, the window-listing keys, and `answer_info` (cap sentence, notice, merged runs) |
| `q0_score_recorded.json` | the output of the Q0 `score.py --run` under the U0 classifier (87 misses with their labels), the source of `answers.json` |

**`answers.json` is a reconstructed digest, not the raw answers.** The raw default and windowed answers of Q0 were not kept (the live
run read them from the store and kept only its score output). The digest is derived from `q0_score_recorded.json`: a truth test is
listed when it is not one of the 87 recorded misses; a miss labelled W is in the window listing (all 87); the cap sentence is present
for a function that has misses (the U0 classifier counted W as disclosed there); the answer carries no notice and the runs carry no
count fields (the run predates U2c/U3). Listed entries carry status `confirmed` (937 listed = the recorded M2 numerator) and evidence
`unrecorded`, so **M4 is not reproduced offline** (it reads 0 static finds). `stamp` is `unrecorded`. A closing run (Q1) reads the
live store, not this digest.
