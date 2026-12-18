# kb-status retry counts: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0039

Source: backlog item `GAL-F0039` in `coordination-graph/docs/BACKLOG.md` ("`kb-status` does not show retry counts"): `retryCount` and `lastRetryAt` are stored on `:KbSection` but `kb-status` prints neither. Stakeholder, 2026-12-18: start two small real units with ledgers (this one and `needs-status-view-coordination.md`) so the GAL-F0053 measurement has coordinations to count.

Documentation impact: `coordination-graph/docs/DESIGN.md` (kb-status description) and `coordination-graph/README.md` if it shows `kb-status` output, `coordination-graph/docs/BACKLOG.md` (item removed), `coordination-graph/docs/HISTORY.md` (entry). The live spec is updated once, at the feature close (U3), not in the build unit.

Sequencing: U1 runs in parallel with `needs-status-view-coordination.md` U1 (disjoint files: `commands_kb.py`/`kbsync.py` here, `identity.py`/`views.py`/`cli.py` there); the U3 units both edit `docs/DESIGN.md`, `docs/BACKLOG.md`, `docs/HISTORY.md`, so they run one after the other.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 print `retryCount` and `lastRetryAt` on `failed-doc` lines of `kb-status`, with offline tests | `tdd-engineer` | `a9fc08ccf0f5fd1bb` | accepted | `coordination-graph/coordgraph/kbsync.py`, `coordination-graph/coordgraph/commands_kb.py` (if needed), tests under `coordination-graph/tests/` | `analyst` a63440467074cc239 → approve with suggestions; F1-F4 applied by the implementer (`a9fc08ccf0f5fd1bb`), teco re-ran offline suite 1290 passed and killed an argument mutant (retry_max hard-coded: 2 tests fail) | 1257 offline tests pass (1251 before), 6 mutants killed, re-run by teco: KB files only (another unit red mid-build)
| U3 feature close: live spec, backlog and history | `tdd-engineer` | `ad5f797ec14618ae8` | accepted | `coordination-graph/docs/DESIGN.md`, `docs/BACKLOG.md`, `docs/HISTORY.md` | `analyst` a01c8fe7f4c591001 → approve with suggestions (spec check in `reviews/kb-status-retry-counts.md`) | — |

## Notes

- U2 (the `analyst` gate on U1) and U4 (the `analyst` check of the spec update against the shipped diff, `reviews/kb-status-retry-counts-impl.md`) are gate rows of U1 and U3, not separate units.
