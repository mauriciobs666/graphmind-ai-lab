# Connected code graph, phase P3 — Coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** — (`docs/requirements/connected-code-graph.md`)

## Goal & definition of done

Phase P3 (data, tests, change, review) of `docs/plans/connected-code-graph.md` §4, started on the user's
approval 2026-12-17. P0, P1 and the P1 close-out are recorded in `docs/plans/connected-code-graph-coordination.md`.

Planning is done when the P3 phase plan is gated by `analyst` and its stakeholder questions are answered.
P3 is done when the plan's ACs are gated as it states.

Documentation-impact scan: `docs/BACKLOG.md` (C-1001), `docs/HISTORY.md` (entry per delivered change),
`cpg/README.md`, `skills/cpg-analysis/SKILL.md`, `claude/teco/teco.md` (teco v2 integration, `cobb`). Live
`cpg/` spec: at the feature close after P2.

## Ledger

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P3-PLAN | `architect` | `abbbb621e971ded84` | accepted | `docs/plans/connected-code-graph-p3.md` (v3, fresh `architect` `ace5ab33262bcb323`); stakeholder questions Q1–Q10 open | `analyst` → pass 2 needs changes (0 blockers, 8 majors); pass 3 (narrow, `analyst` `a9b35d360be393f58`) needs changes, 3 majors 1 minor, each closable without review; done-conditions applied, checked by `teco` against the plan, no pass 4 (`docs/reviews/connected-code-graph-p3.md`) | architect 264k + 324k; analyst 246k + 300k (cumulative per agent) |
| P3-ANS | `tico` | `a0d765972a6711fcf` | accepted | `docs/requirements/connected-code-graph.md` (decision log, FR-8, AC-5); plan §6.2 folded by `teco` | skipped (two log entries and two one-line edits, diff checked by `teco`) → ok | 69k / 7 |
| E1 | `data-scientist` | `afd915816b9403a1e` | accepted | `docs/plans/connected-code-graph-p3-ml.md` (+ plan A3, A6 rows) | `analyst` `a7b0b807588b77c53` → pass 2 needs changes, 2 majors closed by exact text, applied by `teco`, no pass 3 (`docs/reviews/connected-code-graph-p3-ml.md`) | 169k; analyst 139k (cumulative) |
| A2 | `tdd-engineer` | `a700cfed697ef04a6` | delivered | `cpg/ccg/embedded.py`, `cpg/tests/test_embedded.py` (152 pass; full suite 3 known `test_no_network.py` failures, per the delegate) | `analyst` at A7 → —; A7 also judges the implementer's three calls beyond plan §3.1 (partial reads keep triples plus `data:unresolved`; `SET`/`REMOVE`/`DELETE` write bound labels and types; `db.idx.*` reads, `DROP`/`ALTER`/`TRUNCATE` writes) | 132k / 22 |
| E2 | `qa-engineer` | `af73a70da9929472c` | in-flight | key written (E = `afae5365`; spawn-prompt sha256 `cec834c83f90e13d2dc07218df95bb76bfcbec1703c7cedc1f6ee5562f0b9ed0`; dev 90 items / 10 names, held-out 93 / 15); spot-check by E2-SPOT, then `SPOT` to the writer and the manifest | E2-SPOT, then isolation audit → — | 257k / 41 |
| E2-SPOT | `general-purpose` | `a244b1d18159a819b` | in-flight | answers in `ROOT/work/spot.md` (stakeholder 2026-12-17: an independent agent replaces their spot-check) | isolation audit → — | — |

Stakeholder, 2026-12-17: all ten recommendations of plan §6.2 accepted (Q1–Q10; Q7 = data links first), and
part A approved to start. A1 waits for E2; E2 waits for E1's review.

A3 brief carries: `parse(text, "cypher"|"sql")` returns triples, `()` for a non-query, or `UNPARSED` (add both
`reads` and `writes` on `data:unresolved`). Known limits for A7: `DETACH DELETE n` reports no removed
relationship types; a fragment after `RETURN n ORDER BY n.x` lists both verbs.
