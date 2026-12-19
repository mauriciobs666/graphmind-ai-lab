# AC-14 recall: the frozen sample

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 C, AC-14, D-9)

The 20-function raise-injection sample of `docs/test-reports/connected-code-graph-p3-c2-report.md` section 6 (TP-123), copied
from the QA scratch so a reboot cannot lose it. It is **regression data only** (the plan design saw its misses); closing
evidence is a fresh draw (`docs/plans/connected-code-graph-p3-tests-recall.md` 2.5). Instruments: `cpg/eval/ac14_recall/`.

| File | Content |
|---|---|
| `draw.json` | the ranked candidates per component (40 each: `id`, `qname`, `path`, `l0`, `l1`); the draw takes them in order until 7/7/6 have a failing test |
| `inj_results.json` | one row per tried function: `comp`, `qname`, `status` (`truth`, `skip-hang-timeout`, `skip-no-failing-test`, `skip-collection`), `truth` (node ids relative to the component directory, **already net of every test that failed in either baseline of the same component**) |
| `base_<component>_{1,2}.json` | the two baseline runs of the unmodified copy: `failed` node ids and the pytest tail line (falkor-chat: 56 failing in both; no truth test is among them) |

**Build commit:** `8d1767cc3e02d9c60aae8d3909cfc91d398f81b9` (`8d1767cc`), the commit the store and the coverage run were built at.

**Seed:** `"ccg-p3-tests-v1|8d1767cc3e02d9c60aae8d3909cfc91d398f81b9"` (the pipe is part of the string).

**Draw rule:** population = every non-test `Symbol` of kind `function` or `method` under `llm-gateway/src/llmgateway`,
`model-bench/modelbench`, `falkor-chat/server/falkorchat` (273, 514, 697), ranked ascending by `sha256(seed + qname)`, taken in
order until 7 / 7 / 6 have at least one truth test. A try with no failing test, a hang past 360 s or a collection break is a
reported skip and the next candidate is taken (3 of 23 tries here). The draw is recomputable from a store at the build commit;
`draw.json` is the stored result, so a redraw is a check.

**Truth** (per function): the tests that fail with `raise RuntimeError("ccg-inject")` inserted as the function's first
statement (`ast`, whole suite) and passed both baseline runs. A truth **test** is the pair (file path, function name with
`[params]` stripped), as `score.py` counts: 1,240 node ids are 1,024 truth tests (llm-gateway 286, model-bench 702,
falkor-chat 36).

**Validity:** the sample describes the code at `8d1767cc`. `validity.py` runs
`git diff --quiet 8d1767cc <commit> -- llm-gateway model-bench falkor-chat/server` over the **whole components**; a hit means
re-inject the affected functions (`inject.py`) or drop and report them.
