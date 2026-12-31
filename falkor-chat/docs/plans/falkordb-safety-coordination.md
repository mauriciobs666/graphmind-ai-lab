# FalkorDB safety: coordination

> **Status:** active · **Owner:** `tico` · **Tracks:** GAL-I01-D0006, GAL-I02-K0004

Goal: a reviewed design that closes the database's network exposure and turns on durable writes without
losing data. Docs only; the implementation goes to `teco`. Nothing on the running database changes until
the stakeholder approves the steps (his word to start the design, 2026-12-31).

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| D1 design and runbook | `architect` | `aec0d8eb0ca228e90` | accepted | `falkor-chat/docs/plans/falkordb-safety.md` | `analyst` → Pass 3 approve with suggestions; n1 open for U4 | 264k / — |
| D2 design review | `analyst` | `aa6e10a323d70441c` | accepted | `falkor-chat/docs/reviews/falkordb-safety.md` (Passes 1–3) | — | 238k / — |

## Open

- Implementation (plan units U1–U6) is `teco`'s, on the stakeholder's word. It carries review nit n1: run the
  rehearsal script once against port 6379 to show that it refuses, and add
  `~/.local/state/graphmind-ai-lab/db-logs` to the values it refuses.
- Stakeholder approved the 2 GB memory ceiling (2026-12-31). No second computer at present:
  GAL-I01-D0006-T01.
- Stakeholder: whether the WSL2 computer is still in use (he noted that this machine is bare-metal Ubuntu),
  and the time of the runbook.
