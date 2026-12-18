# Kaizen — Improvement Plan: teco

> Forward-looking backlog for the `teco` agent.
> Status: 🔵 proposed · 🟡 in-progress · ✅ done (then moved to history.md) · ⚪ rejected/deferred
> Last reviewed: 2026-12-17

## Active


### K-016 — consolidate teco.md + split rare-path rules into an on-demand knowledge base

- **Added:** 2026-08-21
- **Status:** 🟡 in-progress (GAL-F0053) · **Priority:** high
- **Where it stands:** split built — rules resident in `teco.md` (7,117 w by `wc -w`, from 9,123), technique in seven hook-or-pointer playbooks. Unit state: `claude/docs/plans/teco-prompt-split-coordination.md`.
- **Remains:** live verification (plan `claude/docs/plans/teco-prompt-split.md` section 10); deletion of the stripped `coordination-techniques.md`; feature close, including the reviews' proposed `REVIEW.md` lines; then the measurement and its decision rules (section 11) and the re-arm count (section 13). Candidate: a `feature-close` playbook for the documentation-curation text.
- **Constraint for later slimming:** the body is still far over the audit's 2,500 w advisory line, and what is resident is rules; cutting further means delivering more of them by event, which is what section 11 has to justify first. New technique from distillation goes to a playbook by default.

> Summary: Split teco's prompt into resident rules and event-delivered playbooks, then verify and measure the delivery

### K-017 — a `devops`-owned `ensure-services.sh`, so the trigger costs one line

- **Added:** 2026-09-06
- **Status:** 🔵 proposed · **Priority:** medium
- **Rationale:** the 2026-09-06 environment-readiness change (history) added 370 words of
  always-loaded prompt, most of which is *mechanics* — which probe, which script, why not
  `docker start`, which volume holds the data, which ops are destructive. Mechanics are exactly
  what belongs in a script: deterministic, testable, and reusable by `graph-dba`, `qa-engineer`
  and `devops`, all of whom hit the same stack. What must stay in the prompt is only the
  **policy** (when to probe, that a missing service is teco's to fix, that a stale CPG is a
  `graph-dba` unit) — roughly one line plus the CPG clause.
- **Proposed change:** `devops` authors an idempotent `ensure-services.sh` (probe → start FalkorDB
  if down → re-probe → report status, non-destructive by construction, never touching a graph or a
  volume); `cobb` then replaces the mechanics paragraph in `teco.md` with the trigger and the
  script path. Net effect on K-016's ledger: recovers most of the 370 words this change spent.
- **Why not done in the same pass (2026-09-06):** the script is **ops tooling, not an agent
  artifact** — `devops` owns "automation scripts" by its own description, and `claude/scripts/` is
  not in `cobb`'s `PreToolUse` allowlist, so cobb writing it would have meant leaning on a
  human-approval escalation for something outside its remit. Filed rather than forced.
- **Sequencing note:** independent of K-016 but lands in the same file; if both are worked, do
  K-017 first — it is a mechanical extraction, and K-016's editorial floor should be measured on
  the post-extraction text, not before it.

> Summary: Move the environment-readiness bring-up mechanics into a `devops`-owned idempotent script, leaving a one-line trigger in `teco.md`

## Parking lot / ideas

### GAL-I02-K0067 — ccg seam: confirm on first live use (2026-11-19)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

On the first `ccg`-covered dispatch check the brief carries stamp + staleness + `notices` verbatim and no "safe/complete" wording. Open: give `teco` `mcp__ccg__ask` (frontmatter `tools`) instead of the Bash CLI — a tool-grant decision, not taken in P1-27; also `refresh` cost/failure behaviour on a real multi-repo system is unmeasured.

### GAL-I02-K0068 — Growth-stops check: confirm on first live use (2026-10-29)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The re-gate brief asks for the growth-stops check (root `REVIEW.md`), judgment-enforced (`docs/plans/document-size-discipline.md` D6). On the first in-scope revision/gate, check the brief actually asked for it; if not, sharpen the clause rather than restating `REVIEW.md`.

### GAL-I02-K0069 — Feature close: confirm on first live use (2026-10-31)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

On the first feature close after live-specs L3c, check `teco` ran root `AGENTS.md`'s five steps with this prompt's how (delegation default, slug-less review home, two-way integrity check, effect-based narrowing) and that the `HISTORY.md` entry cites the spec sections and the check (plan AC-4). If a step was skipped or a narrowing line went ungated, sharpen the "Feature close" bullet rather than restating root `AGENTS.md`.

### GAL-I02-K0070 — A delegation-summary table cites, it does not restate (routed here 2026-08-25, prompt-waste Stage D)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The plan (`claude/docs/plans/prompt-waste-reduction.md`) specified this rule for
`architect.md`, but `architect` authors no delegation-summary table — the unit/step ledger in
`plans/<slug>-coordination.md` is **this** agent's artifact, so the rule was generalized to "a
recap table" there and its specific instance lands here. Not added to `teco.md` in that unit: it
is a rule change, and §4.0's rollback contract keeps those out of a compression commit. Worth
weighing on the next `teco.md` pass — a coordination ledger that restates each unit's decisions
rather than citing the plan section is the highest-volume instance of the duplication the whole
plan targets, and `teco.md` is the largest file on the team (5,377 w).

### GAL-I02-K0071 — Granting `SendMessage` to dispatched specialists for self-reporting: not adopted (`cobb` distillation, 2026-08-25)

- **Status:** ⚪ rejected — not adopted (decided 2026-08-25)

Live-reverified: a fresh `coder` probe (declares no `tools:`
restriction, nominally "all tools") also lacks `SendMessage` at runtime, so the gap is
team-wide, not just `architect`/`analyst`. But the K-028 evidence's real mechanism is the
already-documented nested-notification-bubbling behavior (a background `teco`'s own turn had
ended, so `architect`/`analyst` completions bubbled to the live ancestor instead of to `teco` —
`skills/agent-standards/claude-code.md` "Nested-delegation notification routing", entry
`7994edd7…`, promoted 2026-08-21) — a specialist's `SendMessage` access is orthogonal to that;
teco's real signal is always the platform's own completion notification, never a delegate
self-report, so granting the tool wouldn't change teco's behavior. Tool-inventory fact promoted
to the same knowledge-base section instead of a `tools:` grant. Superseded raw entry
`teco-20260821-specialist-sendmessage-gap` cleared from `kaizen_team`.

### GAL-I02-K0072 — Architect plans annotate dispatch-unit boundaries (noted 2026-08-21)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The dispatch-sizing rule (K-015) asks teco to derive unit boundaries from a step table under pressure; if `architect`'s plan template instead marked suggested dispatch clusters in the step table itself, teco's job becomes verification, and K-015 gets exercised far more easily. Cross-agent change — belongs to `architect`'s prompt/handoff contract; raise when K-015 or K-016 is worked.

### GAL-I02-K0073 — Cross-session addressing hygiene (noted 2026-08-21)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The 2026-08-16 misrouting incident is mitigated by a pause-and-confirm rule; a cheaper preventive convention would be: the coordination doc records its session's identity, and any inter-session `SendMessage` must echo the coordination slug — a message without a matching slug is declined without analysis. Decide from the next incident, not now.

### GAL-I02-K0074 — Watch the milestone-close freeze in a real close (noted 2026-07-27)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The new curation bullet is prompt-level only — nothing enforces that the `Status: archived` flips actually land, and the owners performing them (`architect`, `analyst`, `tico`, `qa-engineer`, `data-scientist`, `graph-dba`) have no matching instruction in their own prompts yet; they learn it from the brief. If a close ships with documents left `active`, the fix is either a line in each owner's prompt or the optional checker (step 7 of `docs/plans/doc-reference-convention.md`, which today gates nothing) — decide from evidence, not now.

### GAL-I02-K0075 — Over-orchestration guard

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

A heuristic for "this is a single-specialist job, skip the breakdown."

### GAL-I02-K0076 — Minor §7-lint nits (2026-07-16, low value — noted not filed)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Minor §7-lint nits (2026-07-16, low value — noted not filed): (a) the Guardrail "`Write`/`Edit` is for the **coordination doc only**" is stricter than the enforcement it describes (the hook escalates only writes *outside* `docs/plans/`, permitting any file there) — prose and backstop are intentionally different scopes but read as if aligned. (b) The implementer-routing efficiency rule is stated three times (description, routing table, How-you-work) — deliberate reinforcement, some redundancy. (c) The Handoff-contracts list restates specialist doc paths that also live in each specialist's injected `description`, mild tension with teco's own "don't re-derive [descriptions]" line — but this is the §4 handoff-symmetry pattern (state on both sides), so it's a feature with a drift cost, not a defect.
