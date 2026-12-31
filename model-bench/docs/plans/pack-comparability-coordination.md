# Comparisons across pack content and versions — coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** GAL-I02-K0108, GAL-I02-K0111

## Context

Baseline `1ec8b55b`. Follows `docs/plans/backlog-three-defects-coordination.md`. The owner approved all
three recommendations on 2026-12-31 ("Ok for all 3"):

1. Runs of one pack version with different content get no verdict, as runs of different versions do.
2. A run that gets no verdict does not count towards the number of models compared.
3. `rank` keeps the warning and lists runs of older versions separately.

The storefront's files, which another session is editing, are not touched; commits are by explicit path.
No paid model call, no service change.

## Ledger

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 | `tdd-engineer` | `ada779f366482a45a` | accepted | `8d40b96e` | `analyst` (`a108ba9aa1284047d`) → approve with suggestions (m-4, n-3 to backlog) | 244k / 44 last round |
| U2 | `tdd-engineer` | `add4546b0d9ac8b27` | accepted | close: `model-bench/docs/DESIGN.md`, `FORMATS.md`, history, backlog GAL-I01-D0016, GAL-I02-K0112 | `analyst` (`aa8cb4f219636153e`, recheck `a92e297c3c03fa861`) → approve with suggestions | 232k / 11 last round |
