# Kaizen — Improvement Plan: architect

> Forward-looking backlog for the `architect` agent.
> Status: 🔵 proposed · 🟡 in-progress · ✅ done (then moved to history.md) · ⚪ rejected/deferred
> Last reviewed: 2026-12-18 (K-005 closed)

## Active


### K-004 — `falkor-chat` `llm.py`: the `tool_calls`-argument probe collision is real and untested

- **Added:** 2026-09-07
- **Status:** 🔵 proposed
- **Priority:** medium
- **Rationale:** In `server/falkorchat/llm.py`, `_parse_content_tool_calls` runs the JSON probe
  before the bare-call probe, and its `{"tool_calls": [...]}` envelope branch runs *before* the
  K-035 `_BARE_CALL_OPEN` guard. So a content string of the form `x({"tool_calls": [...]})` is
  simultaneously a bare-call match and a native-envelope match, and only the probe order decides
  which wins. Re-verified 2026-09-07 against `llm.py:284-322` and the 857-line
  `server/tests/test_llm.py`: the six K-035 pins cover `name`/`action`/`tool` shadowing only, and
  the two `tool_calls`-envelope tests use non-bare-call content — **nothing pins this shape.** The
  function's docstring names a different residual (a genuine envelope beside an *unrelated*
  bare-call line); this one is not mentioned. Anyone reordering the probes flips the branch with a
  green suite.
- **Proposed change:** file it in `falkor-chat/docs/BACKLOG.md` as a test-gap item — one
  characterization pin driving `llm.chat(...)` with `x({"tool_calls":[{...}]})`, plus one sentence
  in `_parse_content_tool_calls`'s docstring residual paragraph naming the collision. Both targets
  are `falkor-chat` source/docs, outside `architect`'s and `cobb`'s write remit: route via `teco`
  to `qa-engineer` (backlog item) and `tdd-engineer` (the pin).
- **Notes:** from `kaizen_team` entry `a3f5c8e2-4b1d-4e9a-9c7f-6d2b1a8e5f30` (2026-09-01),
  distillation pass 2 unit U7.

> Summary: Undocumented `llm.py` probe-order collision: a bare call whose sole argument is a `tool_calls` list

## Parking lot / ideas

### GAL-I02-K0017 — Growth-stops pointer: confirm on first live use (2026-10-29)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The U2 pointer (`docs/plans/document-size-discipline.md`) is judgment-enforced (plan D6). On the first in-scope revision/gate after delivery, check this agent actually followed it; if not, sharpen the clause rather than restating the root bullet.

### GAL-I02-K0018 — Live-probe seam check (parked, 2026-08-09 — ex-inbox entry 4)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Before scheduling a plan step that runs a live probe/experiment, check the target actually has a graph/tenancy/environment seam that makes the probe isolated (e.g. a throwaway `ws:<probe>` workspace) — surfaced designing K-031 (falkor-chat's `publish_def` writes to a hardcoded `reference` graph with no per-workspace override; `materialize_snapshot`'s shared query constant against a throwaway `ws:` graph was the workaround). Judged narrow/single-occurrence, not promoted to Guardrails — revisit if a second instance turns up.

### GAL-I02-K0019 — Self-review checklist before delivering a plan

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Every step concrete & file-specific, alternatives recorded, risks listed, handoff summary present — and, since 2026-07-27, the canonical header block present and its `Status:`/`Owner:`/`Tracks:` filled.

### GAL-I02-K0020 — `architect` owns one recurring flip it isn't told about yet (noted 2026-07-27)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Root `AGENTS.md`'s routing table makes the architect the performer of the `Status: archived` flip on `plans/<slug>.md` at milestone close, on `teco`'s coordination. Today that reaches the agent only through the closing unit's brief; if a close ever ships with plans left `active`, the fix is one line in this prompt.

### GAL-I02-K0021 — Delegate wide codebase sweeps to Explore by default

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Optional, for large repos.

### GAL-I02-K0022 — Guard hook coverage of Bash write patterns

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Extend `hooks/guard-plan-doc-writes.sh` to cover them (`sed -i`, `>` redirects, `git commit`, package installs) **only if** the prompt-guarded Bash ever proves leaky in practice — deliberately left out on 2026-07-08 (see history).
