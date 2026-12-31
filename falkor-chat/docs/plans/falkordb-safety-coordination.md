# FalkorDB safety: coordination

> **Status:** active · **Owner:** `tico` · **Tracks:** GAL-I01-D0006, GAL-I02-K0004

Goal: a reviewed design that closes the database's network exposure and turns on durable writes without
losing data. Docs only; the implementation goes to `teco`. Nothing on the running database changes until
the stakeholder approves the steps (his word to start the design, 2026-12-31).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| D1 design and runbook | `architect` | `aec0d8eb0ca228e90` | accepted | `falkor-chat/docs/plans/falkordb-safety.md` | `analyst` → Pass 3 approve with suggestions; n1 open for U4 | 264k / — |
| D2 design review | `analyst` | `aa6e10a323d70441c` | accepted | `falkor-chat/docs/reviews/falkordb-safety.md` (Passes 1–3) | — | 238k / — |

## Handoff

2026-12-31: the stakeholder agreed to start `teco` on the build, stopping before anything touches the live
database. From here this ledger is `teco`'s.

## Open

- Implementation (plan units U1–U6) is `teco`'s, on the stakeholder's word. It carries review nit n1: run the
  rehearsal script once against port 6379 to show that it refuses, and add
  `~/.local/state/graphmind-ai-lab/db-logs` to the values it refuses.
- Stakeholder approved the 2 GB memory ceiling (2026-12-31). No second computer at present:
  GAL-I01-D0006-T01.
- Stakeholder: the WSL2 computer is still in use and must be covered as well as this laptop (2026-12-31;
  no change to the plan). Its Docker setup is not yet reported.
- Stakeholder: a `git pull` on the WSL2 computer cannot be relied on not to happen (2026-12-31), so an
  unprepared pull must be harmless. D1 revised for it (`aec0d8eb0ca228e90`); `analyst` Pass 4
  → needs changes (M5, M6, 4 minor); revised; Pass 5 approve with suggestions.
- Carried to implementation from Pass 5: m11 (the runbook's resume test must ask whether `falkordb-dev` is on
  `graphmind-db`, not look for `172.17.0.1`; fix before the stakeholder runs the runbook) and n2 (compose
  overlay header "converted computers only"; the never-revert rule goes into `falkor-chat/AGENTS.md` with the
  code). n1 is in the plan.
- Stakeholder: the time of the runbook.
