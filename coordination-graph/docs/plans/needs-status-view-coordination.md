# needs-status view: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0036

Source: backlog item `GAL-F0036` in `coordination-graph/docs/BACKLOG.md` ("CLI surface for `identity.resolve_need` and `needs_status`"): need resolution (`met` / `unmet` / `unresolvable` for a unit's `Needs` cell) exists only as library code in `coordgraph/identity.py`; what remains is a command or view that reports a unit's needs status, as `claude/docs/plans/coordination-graph3.md` §3.4 and `docs/requirements/cross-initiative-coordination.md` AC-3/AC-4 assume. Stakeholder, 2026-12-18: start two small real units with ledgers (this one and `kb-status-retry-counts-coordination.md`) so the GAL-F0053 measurement has coordinations to count.

Documentation impact: `coordination-graph/docs/DESIGN.md` (CLI and views), `coordination-graph/README.md` (command surface), `skills/coordination-graph/SKILL.md` if it lists the views, `coordination-graph/docs/BACKLOG.md` (item removed), `coordination-graph/docs/HISTORY.md` (entry). The live spec is updated once, at the feature close (U3), not in the build unit.

Sequencing: U1 runs in parallel with `kb-status-retry-counts-coordination.md` U1 (disjoint files); the U3 units both edit `docs/DESIGN.md`, `docs/BACKLOG.md`, `docs/HISTORY.md`, so they run one after the other (this ledger's U3 after the other's).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 expose needs status through the CLI (extend the `unit` view or add a view; the delegate decides from plan3 §3.4 and DESIGN, and stops to ask if the choice changes a public contract), with offline tests | `tdd-engineer` | `aeb710d9ef1daceb3` | accepted | `coordination-graph/coordgraph/{identity,views,cli}.py` as needed, tests under `coordination-graph/tests/` | `analyst` a91895ed4f722da3a → approve with suggestions (F1 precedence: stakeholder chose unmet wins; F2 scope: `ready` stays GAL-F0003; F3-F6 applied by the implementer); live test 15 passed, offline 1296 passed, both re-run by teco; containment mutant killed by 3 tests | live test of the five Cypher statements added (never run on an engine before)
| U3 feature close: live spec, backlog, history, skill doc | `tdd-engineer` | `a5802c97e546cc8ea` | accepted | `coordination-graph/docs/DESIGN.md`, `README.md`, `skills/coordination-graph/SKILL.md` if it lists views, `docs/BACKLOG.md`, `docs/HISTORY.md` | `analyst` a88837ce6a3d24eb0 → approve with suggestions (`reviews/needs-status-view-impl.md`); F1-F3 fixed by the implementer (`a5802c97e546cc8ea`), teco re-ran offline 1296 passed and lint | — |

## Notes

- U2 (the `analyst` gate on U1) and U4 (the `analyst` check of the spec update against the shipped diff, `reviews/needs-status-view-impl.md`) are gate rows of U1 and U3, not separate units.
