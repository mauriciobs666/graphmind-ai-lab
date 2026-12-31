# Three backlog defects — coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** GAL-I01-D0012, GAL-I01-D0014, GAL-F0078

## Context

Baseline `e6fce613`. Each item's body in its component's `docs/BACKLOG.md` is the spec. Another session
works on the storefront in the same working tree: `falkor-chat/`, `salesperson/`,
`docs/plans/cyber-storefront*`, `docs/requirements/cyber-storefront.md` and `resume_tico_cybershop.sh`
are not touched; commits are by explicit path. No KB write to the shared `ws:agent-team`, no paid model call.

Owner's decisions (2026-12-31): D0012, fix the sign; D0014, runs of different pack versions get no
verdict (each run's numbers, and why they cannot be compared). Same version with a different content
hash is not covered by that answer.

## Documentation impact

`model-bench/docs/DESIGN.md` (§2.3, §8.4, §9) and `coordination-graph/docs/DESIGN.md` §9 at each
feature's close; both components' `HISTORY.md` and `BACKLOG.md`; `coordination-graph/AGENTS.md` if its
KB rules change.

## Ledger

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 | `tdd-engineer` | `a57cbca4873baa718` | accepted | `4ac52913` (GAL-I01-D0012), `0e8d4247` (GAL-I01-D0014) | `analyst` (`aa43baf4b7c59c4d6`) → D0012 approve; D0014 approve with suggestions (m-2 closed, teco-verified) | 230k / 5 last round |
| U2 | `tdd-engineer` | `a601581e0e50ffc9e` | accepted | `791c3233` (GAL-F0078) | `analyst` (`a13920b7807a1678d`) → approve with suggestions (m5 to backlog) | 253k / 15 last round |
| U3 | `tdd-engineer` | `ab044a75adec0a213` | accepted | `17859e90` (spec, GAL-F0084, history, review rules) | `analyst` (`a529d3be9ad89edb9`) → approve | 164k / 15 last round |
| U4 | `tdd-engineer` | `add4546b0d9ac8b27` | accepted | `15075444` (spec, GAL-I02-K0111, GAL-I01-D0015, history) | `analyst` (`aa8cb4f219636153e`) → approve with suggestions (m-3, m-5 closed by teco) | 171k / 5 last round |

## Open for the owner

- Same pack version with a different content hash still gets a paired verdict (GAL-I02-K0108).
- An other-version run counts in the family size, and the ranked table orders mixed versions together (GAL-I02-K0111).
