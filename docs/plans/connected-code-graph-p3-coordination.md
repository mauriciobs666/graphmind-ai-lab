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
