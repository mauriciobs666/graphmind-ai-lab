# Simple hosted key: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0079` · **Reviews:** `docs/reviews/simple-hosted-key.md`, `docs/reviews/simple-hosted-key-security.md`

Plan (units, order, tests, owner steps): `docs/plans/simple-hosted-key.md`. Requirements: `docs/requirements/simple-hosted-key.md`. Handed over by the stakeholder on 2026-12-24. Baseline sha: `9eaebe87`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 Guard | `tdd-engineer` | — | queued | plan §3.2, §4 U1, broken-guard proof included | `analyst` + `security-expert` + `cobb` → — | — |
| U2 Gateway core | `tdd-engineer` | — | queued | plan §3.3, §4 U2; after U1 | `analyst` + `security-expert` → — | — |
| U3 Adapter | `tdd-engineer` | — | queued | plan §3.3, §4 U3; after U1 | `analyst` → — | — |
| U4 Hosted run | `coder` | — | queued | plan §3.4, §4 U4; after U2, U3 | `analyst` → — | — |
| U5 Reports | `coder` | — | queued | plan §3.4, §4 U5; after U4 | `analyst` → — | — |
| U6 Step 1 docs | `coder` | — | queued | plan §4 U6, without the owner steps; after U5 | `analyst` (AC-12) → — | — |
| U7 Broker | `tdd-engineer` | — | queued | plan §3.5, §4 U7 | `analyst` + `security-expert` → — | — |
| U8 Entry point | `tdd-engineer` | — | queued | plan §3.6, §4 U8; unblocks `GAL-F0080` | `analyst` + `security-expert` → — | — |
| U9 Front | `coder` | — | queued | plan §3.5, §4 U9 | `analyst` → — | — |
| U10 Step 2 docs, first question | `coder` | — | queued | plan §4 U10 | `analyst` → — | — |
| U11 Dashboard | `frontend-engineer` | — | queued | optional; not started without the stakeholder's word | `analyst` → — | — |

## Standing limits

From the stakeholder, in every brief: no real key read, asked for, created or used; no hosted or paid call (U1's `claude -p` proof excepted); nothing installed into the real `~/.claude`; no owner command run; no owner step added; the key-holder installation unchanged; the running `falkordb-dev`, `ccg-falkordb` and falkor-chat server untouched. Learnings are collected in the reports, not ingested, because ingestion here calls paid Haiku.

## Open for the feature close

- First whole-component spec for `llm-gateway/` and `cpg/` before their first close (root `AGENTS.md`): undecided by the stakeholder.
