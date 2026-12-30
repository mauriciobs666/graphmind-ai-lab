# Simple hosted key, third step (limits, agent-started runs): coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0079` · **Extends:** `docs/plans/simple-hosted-key-coordination.md` · **Reviews:** `docs/reviews/simple-hosted-key.md`

Plan (units, tests, owner steps): `docs/plans/simple-hosted-key2.md`. Requirements: `docs/requirements/simple-hosted-key.md` FR-13, FR-14, AC-16. Go-ahead by the stakeholder on 2026-12-29. Baseline sha: `8ccbefa0`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| L1 Gateway limits | `tdd-engineer` | `adc9fa41e8763bb0a` | accepted | plan §4 L1 and impl Pass 20 m1; gateway suite 4051 passed, 3 failed (not L1); simple-key tests after the fix 1408 passed | `analyst` `a064cdaa0f8407c8e` → approve with suggestions (impl Pass 20); `security-expert` `acfcd55b050448dae` → approve with suggestions (security Pass 13) | 255k / 60; gates 146k, 131k |
| L2 ccg broker | `tdd-engineer` | `ab77a9d60830300cf` | accepted | plan §4 L2; simple-key, front and entry-code files 726 passed; whole cpg suite not run; broker restarted after the commit | `analyst` `a064cdaa0f8407c8e` → needs changes (impl Pass 22, M1 test-only), closed, gate final; m1 (status says hosted=on with no limits) open | 238k / 60 |
| L3 model-bench | `coder` | `a19d0ef0fd73d5cef` | accepted | plan §4 L3; `b86e785c`; model-bench 5121 passed after the fixes (one survivor: turn and ending of a kept reply fixed to constants stays green) | `analyst` `a064cdaa0f8407c8e` → approve with suggestions (impl Pass 21) | 178k / 25; gate 195k |
| L4 Agent-started runs, guard | `tdd-engineer` | — | queued | plan §4 L4; only after L1 to L3 passed review | `analyst` → —; `security-expert` → —; `cobb` (guard) → — | — |

## Standing limits

In every brief: no hosted or paid call; no real key read, asked for or used; no paid model-bench run or paid ccg question; stubs only. Nothing under `~/.config/llmgateway/`, `~/.claude/settings*.json` or `~/.claude/hooks/hosted_guard.py` is read or edited; a guard refusal is reported, never worked around. No `simple-key setup|key|guard|limit|apply-ccg` or `confirm-content`. No default amount in code. No service stopped or restarted, except the broker after a committed and reviewed change. No learning is ingested (ingestion calls a paid model): learnings come back in reports. `BACKLOG.md` only with the Edit tool.

## Open for the feature close

- Live-spec sections of `model-bench/` (first plan's list), check, `HISTORY.md` entries.
- First whole-component spec for `llm-gateway/` and `cpg/`: undecided by the stakeholder.
- Owner steps: `simple-key limit` after L1, `simple-key guard` after L4, then the agent's harmless refusal check (plan §5).
