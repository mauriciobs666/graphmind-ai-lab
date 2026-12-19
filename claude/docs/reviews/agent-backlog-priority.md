# Review: agent kaizen backlog priority proposal

> **Status:** active · **Owner:** `analyst` · **Tracks:** —

## Scope & verdict

Reviewed `agent-backlog-priority-proposal.md` (session scratchpad) against the real `## Active` bodies of every `claude/*/kaizen/plan.md`, and spot-checked each load-bearing claim against the tree (`claude/AGENTS.md`, `cypher-mcp/server.py`, `docs/manuals/graph-ontology.md`, `claude/teco/hooks/`, `falkor-chat/docs/SERVER.md`, `git log`). Not reviewed: bodies of tier 4/5 items beyond the headers and status lines, and the tier-2 items outside the ones named below (data-scientist K-005, coder K-006, qa K-007 were checked for coverage only, not for whether their facts already have a home).

**Verdict (after Pass 2): needs changes to the proposal, which the corrected order below replaces.** The coverage was complete, but two of the five tier-1 items rested on stale premises, one of the three headline bullets was a misreading, and the highest-severity open item in the backlog (cobb K-019) was parked in tier 5. The tier-1 items have since been delivered and gated (`claude/docs/reviews/agent-backlog-tier1-fixes.md`).

CPG: considered, not relevant — the artifact is a prioritisation of agent-prompt and doc backlog items; the few code facts checked (`cypher-mcp/server.py`, a shell hook) were read directly.

## Findings

### F1 (blocker) cobb K-019 is parked in tier 5 but is the highest-severity open item

`claude/cobb/kaizen/plan.md` K-019: *Priority: high — filed upstream*. Its body reports four live tests (2026-08-21, Auto Mode) in which `PreToolUse` `ask` hooks did not pause on `Bash` or `Write`/`Edit`, and concludes that "every 'harness-enforced' Guardrails claim across every guarded agent ... is currently unverified, and actively disconfirmed on the two mechanisms tested." I found no later doc that resolves it: `claude/AGENTS.md` mentions only the native `permissions.deny` rule, which sits ahead of hooks (`claude/AGENTS.md:164-166`). Consequences for the order:
- It is "wrong now" by the proposal's own tier-1 definition (a guarantee the team believes it has and may not).
- It undercuts the whole tier-3 guard cluster (security-expert K-002/K-004, devops K-004, cobb K-009/K-029): hardening a guard hook whose `ask` may never surface is low value until K-019 is re-tested.
- Its own next-steps are cheap: re-run one probe on the current Claude Code version (the entry is from 2.1.238, four months old), fill the one untested cell, and either close it or file a decision.
Move to tier 1, first or second. Scope it as "re-verify, then decide", not as a fix.

### F2 (major) The "AGENTS.md is ~9x over budget" claim is wrong twice, and K-031/32/33 are mostly overtaken

- The "9x" in cobb K-033 is the ratio between a corrected and an originally-logged *growth delta* (+291 vs +33 words), not an overage. At the time the overage was 574 words over a 2,500-word line, about 1.2x.
- Today it is not over at all: `wc -w claude/AGENTS.md` = **2,092**. Commit `51e26f35` (today, "AGENTS.md Hook machinery trimmed to a map plus commit policy") took the file from 3,574 (`git show 51e26f35^:claude/AGENTS.md | wc -w`) to 2,092. K-033's measured 3,074 baseline and "574 over" are stale.
- That removes K-033's stated urgency and K-031's blocking dependency (K-031 "needs K-032's trim first ... already 53 words past its smell"). The disjointness half of K-031 is also partly in the file now (`claude/AGENTS.md:172`, "File-disjoint work does not avoid it"); I did not find the holding-cost bound. K-032's enumerated roster topic lists are still present (`claude/AGENTS.md:58`).
Action: demote K-033 to "close with a re-measure"; K-032 and K-031 become small, low-pressure edits and move to tier 2 or 3. They do not belong in tier 1 and should not be bundled as one "size problem".

### F3 (major) teco K-017 is superseded and should leave the order

K-017 asks `devops` to write an `ensure-services.sh` so the readiness mechanics leave `teco.md`. `claude/teco/hooks/ensure-environment.sh` (K-054, delivered) already does this: FalkorDB probe and start, the `ws:agent-team` server, CPG freshness report, wired as a `SessionStart` hook (`claude/teco/teco.md:11`), and `teco.md:84` reduces the policy to one run-the-script paragraph. Remaining real work is cobb K-055(a) (skip `pip install -e` so cold start fits the MCP retry window). Close K-017 (cobb to verify against `history.md`); do not rank it. The proposal's tier-3 slot for it is stale.

### F4 (major) Tier 1 contains items that are not "wrong now" by their own bodies

- **cobb K-060** is `Priority: low` in the plan. It is a narrow ordering gap in a curation procedure (an interrupted new-claim write leaves a duplicate), found while fixing a review finding, with no reported occurrence. Tier 3 (guards/robustness), not tier 1.
- **cobb K-056 (a)+(b)**: (b) is a one-token status flip on `claude/docs/plans/identifier-leak-cleanup-coordination.md` (still `Status: active`, confirmed), which `teco` performs mechanically at close; (a) is prompt-guidance work with no failing artifact. Priority is medium. Fold (b) into the next teco close and drop (a) to tier 3.
- **cobb K-055**: medium; (a) is real and cheap (one `pip install -e` skip, but in falkor-chat's `start_agent_team.sh`, so it routes through `teco` to an implementer, not cobb). Keep, but tier 2, since a warm start works.
- **tico K-015: confirmed, but with a cheaper twin.** `docs/manuals/graph-ontology.md` (the repo-root manual, not under `claude/docs/manuals/`) still names `kaizen_team` in its H1, its table and diagram (lines 1, 41, 70); `Last updated: 2026-09-08`. cobb K-024 also edits the same manual (field list, FAQ P4-3). These are one edit to one document by one owner (`tico`) and should be dispatched together, not in two tiers. Keep it high; add K-024's manual half to it.

### F5 (major) Tier 2 mixes items of very different standing

- **cobb K-020** is real and still open (`cypher-mcp/server.py:917` still says "or docker start falkordb-dev"; the entry's `:878-882` has drifted but the string is there). One clause removed in a component file: genuinely small and genuinely wrong now. Move up to tier 1 alongside K-015.
- **tdd-engineer K-007** (flaky shared FalkorDB) is already documented: `falkor-chat/docs/SERVER.md:699-703` ("The full pytest suite is not a reliable baseline while other sessions share the instance", observed 2026-09-20). Close it as delivered, after the owner checks that the "re-run and compare the failure *set*" diagnostic is covered.
- **cobb K-021** (entryId shape) is valid (`cypher-mcp/server.py` validates `entryId` only as `[^'"]+`, lines 304/528-539) but the body itself says shape validation is "a floor, not a fix"; the motivating collisions are on a retired graph (`kaizen_team`). Lower than stated; keep in tier 3.
- **data-scientist K-004** (ULP wording): `model-bench/tests/test_stats.py:107` and `model-bench/docs/HISTORY.md:5736` still say "one ULP", so it is open and trivially fixable, but it is a comment in a closed component. Fine in tier 2, not above K-020.
- **architect K-005 / tdd K-008**: `falkor-chat/AGENTS.md` key-scripts table still writes `<wsId>` with no "bare id, no `ws:` prefix" note (no match for `bare` in that sense). Open, low effort, genuine silent-wrong-graph hazard (exit 0, bogus `ws:ws:<id>`). Moves up with K-020.

### F6 (minor) Tier 4 is not one batch

analyst K-001 is `in-progress` with plan-review and code-review done and only RCA mode left: one small unit, not part of a batch. tico K-014 is `Priority: high` (hand-off protocol untested) and is the only tico spin that gates anything (docs-chain to `teco`); the proposal notes it goes first, but it should be tier 3, not buried. The remaining spins are low-value until the guards (F1) are trustworthy, because several test guard-governed behaviour.

### F7 (minor) Tier 5 items worth a second look

- **cobb K-022** (priority high) and **K-030** (high, in-progress: only the team-wide raw-capture cutover remains) are correctly noted as strategic. K-030's remaining item is a decision, not a build; tier 3.
- **cobb K-063** is `Priority: low`, and its body is a closure report with a few user-owned actions (delete dispositioned raw docs); it is not a backlog item to schedule.
- **teco K-016** (high, in-progress, GAL-F0053) is missing from the proposal's tiers' reasoning: it is the only in-progress high-priority item with a named feature close and `REVIEW.md` lines owed. Tier 3 as proposed is fine, but it is in flight and should be labelled "finish the open close", not queued.
- **cobb K-029** is `Priority: high`, placed in tier 3 as "CI guards". Part (a) of its body (python-web-quirks description 4,584 chars) is fixed per K-063(3) (now 973 characters); the open part is the `audit-team.sh` frontmatter check (`scripts/audit-team.sh` checks the agent boundary-pair descriptions, not skill frontmatter). Keep tier 3, retitle as "add the audit check", and drop the remediation half.

### F8 (nit) Completeness

All active headings were diffed: every K-id appears somewhere in the proposal except **tdd-engineer K-003** (deferred; belongs in tier 5). (Pass 2 corrects an earlier remark here: cobb has exactly one `### K-063` heading; the duplicate was an artefact of my heading extraction.)

## Method note on the proposal's reasoning

The tiering order (wrong now > wrong guidance > guards > shakedowns > parked) is reasonable in the abstract. The failure is the inputs: four of five tier-1 slots were chosen from titles, and the titles overstated K-060/K-056/K-031-33 while understating K-019. Re-tiering by `Priority:` fields and `Status:` lines alone would have caught most of F1, F3, F4.

## Corrected priority order

**Tier 1 — wrong now**
1. cobb K-019: re-verify under the current Claude Code version, then close or file a decision (F1).
2. tico K-015 (+ K-024's manual half, same document, one dispatch).
3. cobb K-020 (one clause in `cypher-mcp/server.py`).
4. tdd-engineer K-008 / architect K-005 (falkor-chat `AGENTS.md` bare-id and `ws:acme` warnings; one edit pair).

**Tier 2 — wrong or missing guidance**
5. cobb K-055(a); cobb K-052; data-scientist K-004, K-005; coder K-006, qa K-007 (verify whether each fact already has a falkor-chat home first); architect K-004.
6. cobb K-032, then K-031 (small now that the file is 2,092 words); K-033 close with a re-measure.

**Tier 3 — guards and robustness**
7. teco K-016 close-out; cobb K-029 (audit check), K-021, K-060, K-056(a), K-009, K-059; security-expert K-002/K-004; devops K-004; graph-dba K-007; tico K-014; analyst K-001 (RCA mode).
8. cobb K-022, K-030 cutover decision.

**Tier 4 — shakedowns**: remaining first-run spins (after tier 1 item 1).

**Tier 5 — parked / close**: close teco K-017 and tdd-engineer K-007 as delivered (owner verifies); K-056(b) done by teco at close; the rest as proposed, including tdd-engineer K-003 (deferred) and cobb K-063 (closure notice).

## What's solid

- Coverage is complete against the headings (F8), and the tier concept is sound.
- tico K-015 is real and correctly the first doc-accuracy fix; cobb K-020 and tdd K-008 are real, unfixed, and cheap.
- Treating the shakedowns as a batch behind the correctness items is a good call, once the guard question (F1) is settled.

## Open questions

1. Should cobb K-019 be re-tested before any guard-hardening work is scheduled? I recommend yes; it needs a human on a current Claude Code version, not a subagent.
2. Does the human consider the K-031/K-033 premise (always-loaded size) closed now that `claude/AGENTS.md` is 2,092 words? If so, K-033 can be removed (verify it is in `claude/cobb/kaizen/history.md` first).

## Pass 2: full sweep of the remaining items

Every remaining `## Active` item checked against the current tree this run: (a) is the problem still present, (b) delivered or superseded, (c) do cited paths still exist. Statuses: still-open / delivered / superseded / unverifiable. Not rechecked beyond Pass 1: cobb K-022, K-030 detail, K-052, K-021's `entryId` claim (read, not re-run).

### Corrections to Pass 1

- **F1 (cobb K-019) is overstated.** `skills/agent-standards/claude-code.md` (Hooks section, lines ~127-156) already carries the finding and the guidance "don't treat a `PreToolUse` ask hook as a reliable backstop under Auto Mode"; `claude/AGENTS.md:164-166` records the native `permissions.deny` rule that does not depend on hooks. The upstream report is still unanswered, so the item is open, but it is a **documented standing caveat**, not an undiscovered hazard. Downgrade F1 from blocker to major: rank it tier 2 as "re-test on the current Claude Code version and rewrite to one caveat line", not tier 1.
- F8: one `### K-063` heading, not two.

### Item table

| Item | Status | Evidence (this run) | Disposition |
|---|---|---|---|
| analyst K-001 | delivered in effect | 16 `*-rca.md` documents exist in `docs/reviews/` and `falkor-chat/docs/reviews/`, 14 of them `Owner: analyst` (e.g. `falkor-chat/docs/reviews/mcp-input-bounds-rca.md`); history 2026-07-12 records the other two modes | close (cobb confirms the RCA run counts), else rank last |
| analyst K-002 | still-open | no change found; own body says only if gates become standing, and they now are (analyst gates are in `AGENTS.md` close rules) | rewrite as "roster mention" or close; low |
| analyst K-003 | still-open | trap list unchanged in prompt; body says editorial floor | park |
| data-scientist K-001 | delivered in effect | `-ml.md` method notes/reviews exist (`docs/plans/anthropic-api-adoption-ml.md`, `docs/plans/connected-code-graph-eval-protocol-ml.md`) | close |
| data-scientist K-002 | still-open | no `model-landscape.md` | park |
| data-scientist K-005 | still-open | `model-bench/docs/BACKLOG.md:26` uses `37/38` with no "mean, not hit-rate" note | tier 2, one sentence, but owner is `model-bench` docs |
| devops K-002, K-003 | unverifiable | personal settings allowlist and a persona preference; no repo evidence either way | park |
| frontend-engineer K-001 | unverifiable | `salesperson` SPA exists, but I found no record naming frontend-engineer in its history | park; ask teco whether it ran |
| frontend-engineer K-002 | still-open | no browser tooling wired (not searched beyond prompt) | park |
| graph-dba K-001, K-002 | still-open (deferred) | deferral decisions, no trigger fired | park |
| graph-dba K-005 | still-open | `skills/joern-cpg/scripts/cpg-to-falkordb.py` still dedups in-memory (`edges = {}`, line 82) | park until a large-repo build |
| graph-dba K-006 | still-open | `skills/joern-cpg/scripts/queries/` does not exist | park |
| qa-engineer K-001 | still-open | no `qa-templates` skill or `_templates` dir | park |
| qa-engineer K-003 | unverifiable | body says only an in-practice assessment remains | park |
| qa-engineer K-004 | still-open | `claude/README.md` has no restart-for-new-agent note | tier 3, one line |
| qa-engineer K-007 | still-open (all 3) | `SERVER.md` section 1.7 QA list (line 680) has none of the three; `config/opencode.example.json:25` still ships the `openai` block; `app.py` `WorkflowTrigger(` still has no `trace=`; `schemas.py:297` nested `input` confirmed | tier 2, one `falkor-chat` edit with coder K-006 and tdd K-010 |
| coder K-006 | still-open (mostly) | `SERVER.md`/`falkor-chat/AGENTS.md` grep found none of the FakeRepo, `_SCHEMAS`, JIT-swap, `waitsForHuman` validation, catalog-leftover facts; row-by-row not exhaustively re-derived | tier 2, same doc pass |
| coder K-002 | unverifiable | handoff proven by another agent; coder run not found | park |
| security-expert K-001 | delivered in effect (partly) | dozens of `*-security.md` reviews, incl. agent-prompt reviews (`claude/docs/reviews/claude-guard-defects-security.md`); no record found of the supervised exploitation attempt | rewrite to the exploitation-attempt remainder, which needs fresh human approval |
| security-expert K-002, K-004 | still-open | pattern work, no trigger | tier 3 as before, after K-019 re-test |
| security-expert K-003 | still-open | trigger (second offensive agent) has not occurred | park |
| tdd-engineer K-003 | still-open (deferred) | deferral decision | park |
| tdd-engineer K-007 | delivered | `falkor-chat/docs/SERVER.md:699-703` states the full suite is not a baseline while sessions share the instance | close |
| tdd-engineer K-008 | still-open | `falkor-chat/AGENTS.md` key-scripts table still writes `<wsId>`, no bare-id note | tier 1 |
| tdd-engineer K-009 | still-open | `querygen.DatasetSchema` docstring has no pointer to `test_repository.py` | tier 3 (docstring) |
| tdd-engineer K-010 | still-open | `SERVER.md` has no tracer bullet (grep `tracer` empty) | tier 2, with qa K-007 |
| tdd-engineer K-011 | still-open | `model-bench/AGENTS.md` has no dead-code/`select` sentence | tier 3 |
| tdd-engineer K-013 | unverifiable | body says not reproduced under a minimal probe; I did not re-probe | park |
| architect K-004 | not rechecked beyond Pass 1 | `test_llm*.py` has native-shape test, probe collision untested per body | tier 2 |
| architect K-005 | still-open | `falkor-chat/AGENTS.md` has no "`ws:acme` is populated" warning (only line 103 mention) | tier 1 with tdd K-008 |
| tico K-001, K-004, K-006, K-010, K-011, K-012, K-013, K-014 | unverifiable | live-spin items; tico has authored many requirements/manuals (`docs/requirements/` has 26 files), so K-001/K-004 are exercised in practice, but no spin transcript is recorded | close K-001 and K-004 as "exercised by use" if teco confirms; keep K-014 (hand-off) and fold K-011..K-013 into one spin |
| tico K-003 | still-open | body says build only after a real handoff shows need | park |
| tico K-015 | still-open | `docs/manuals/graph-ontology.md` lines 1, 41, 70 name `kaizen_team` | tier 1 (see Pass 1) |
| cobb K-001 | still-open | no re-verification job exists; cadence item | park (superseded by K-005 if built) |
| cobb K-002 | still-open | no worked porting example | park |
| cobb K-003 | partly delivered | `agent-standards` files mention cursor/gemini/codex | rewrite or close |
| cobb K-005 | still-open | no `sources/` snapshot dir, no scheduled job | park, but note it is the structural fix for K-001 |
| cobb K-008 | still-open | `cobb.md` has no `memory:` key | park |
| cobb K-009 | still-open | `audit-team.sh` has no `CLAUDE.md` stub check | tier 3 |
| cobb K-014 | still-open | `skills/README.md` has no per-skill kaizen-home rule | tier 3, docs only |
| cobb K-017 | still-open | no instances ever identified | park |
| cobb K-021 | superseded in part | `kaizen_team` is retired; `cypher-mcp/server.py` still authorizes `KaizenEntry` writes (lines 133-157, 304), but curated ids now live in `ws:agent-team` | rewrite: decide whether the producer-write shape should be removed |
| cobb K-024 | still-open | neither `docs/manuals/graph-ontology.md` nor the plan carries the "eight properties / closed by construction" text | tier 1, merged into tico K-015 |
| cobb K-025 | superseded | `agent-maintenance` SKILL.md:508 says `MENTIONS` is "retired with `kaizen_team`" | close |
| cobb K-053 | superseded | same premise (partial-edge `MENTIONS` nodes) | close |
| cobb K-026 | still-open and overdue | `grep -c '^## .*TestClient' skills/python-web-quirks/SKILL.md` = 4 (lines 568, 585, 641, 662); the item's own "third entry" trigger has already fired | tier 2, restructure under a parent heading |
| cobb K-055(a) | still-open | `falkor-chat/scripts/start_agent_team.sh:217` runs `pip install -q -e` unconditionally | tier 2, route via teco |
| cobb K-056 | still-open | coordination doc still `Status: active`; (a) guidance not found in `claude/AGENTS.md` | (b) at next teco close; (a) tier 3 |
| cobb K-057 | delivered | `claude/AGENTS.md:197` update rule now ends "and, when team behavior or roster changes, the end-user manual `claude/docs/manuals/agent-team.md`" | close |
| cobb K-059 | still-open | `audit-team.sh:160` prints `$AGENTS_HOME` expanded | tier 3, trivial |
| cobb K-060 | still-open | not rechecked beyond Pass 1; priority low | tier 3 |
| cobb K-063 | closure notice | status line of an item whose own body says nothing is left to schedule | close after user decides on the raw-document deletes; `skills/python-web-quirks` description length (973 claimed) not recomputed |
| cobb K-029 | still-open | `audit-team.sh` has no skill-frontmatter check; remediation half delivered | tier 3 |
| cobb K-030 | delivered | the cutover was recorded closed 2026-09-19 (commit `209017cf`, `claude/cobb/kaizen/history.md`); all 13 agent prompts carry `ingest_document` with `produced_by` | close |
| teco K-017 | superseded | see F3 | close |

### Updated corrected priority order

**Tier 1, wrong now and cheap**
1. tico K-015 + cobb K-024 (one manual, one owner).
2. cobb K-020 (one clause in `cypher-mcp/server.py:917`).
3. tdd-engineer K-008 + architect K-005 (one `falkor-chat/AGENTS.md` edit pair).

**Tier 2, one `falkor-chat` docs pass and guidance fixes**
4. One `falkor-chat/docs/SERVER.md` section 1.7 pass covering qa K-007 (all three, plus fixing `opencode.example.json`), coder K-006, tdd K-010. This replaces six separately ranked items.
5. cobb K-026 (trigger already fired), K-055(a) via teco, cobb K-019 (re-test, then one caveat line), data-scientist K-004/K-005, architect K-004, cobb K-052.
6. cobb K-032, then K-031; K-033 closed with a re-measure.

**Tier 3, guards and small robustness**
7. teco K-016 close-out, cobb K-029, K-009, K-059, K-014, K-060, K-056(a), tdd K-009/K-011, qa K-004, security-expert K-002/K-004, devops K-004, graph-dba K-007, tico K-014 (+K-011..K-013 as one spin), cobb K-022, cobb K-021 rewrite.

**Close now (owner verifies first)**: teco K-017, tdd-engineer K-007, cobb K-025, K-053, K-057, K-063, analyst K-001, data-scientist K-001, tico K-001/K-004, cobb K-030 (delivered).

**Park**: everything else in the table marked park.

Verdict unchanged: **needs changes** to the proposal, now with the sweep behind it. Roughly 14 of the ~95 items were closable as delivered or superseded, and the proposal's tier-1 and tier-2 lists were built on four of them (K-017, K-031-33, K-021, K-007).
