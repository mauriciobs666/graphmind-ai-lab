# Review — Team engagement in other repos (requirements and plan)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0063 · **Last updated:** 2026-12-27

## Pass 1 — 2026-11-03

**Scope:** `claude/docs/requirements/team-engagement-in-other-repos.md` (untracked, `Status: Interviewing`), pre-flip gate to *Ready for design*. Baselines: root `REVIEW.md` (growth-stops check; no `claude/REVIEW.md` exists), root `AGENTS.md` header and status rules, prior decisions in `claude/docs/requirements/`, `docs/requirements/`, `claude/*/kaizen/history.md`.
CPG: considered, not relevant — requirements document; the claims checked are about config files and agent prompts, not code structure.

**Verdict: approve with suggestions.** No blocker. The two majors are about testability and are cheap to fix before the flip. The architect can design from the document as it stands, but the flip should wait for them or carry them as explicit design inputs.

### Premise verification (Problem & current state)

| Claim | Result |
|---|---|
| `~/.claude/agents` symlinks to this repo's `claude/` | Verified: `ls -l` shows `agents -> /home/<user>/prg/graphmind-ai-lab/claude`. |
| Skills live in repo-root `skills/` | Verified. `~/.claude/skills/` holds only the platform's `synced/` bundles, none of the team's skills. This supports FR-6 being a real gap. |
| Agents name `mcp__falkor-chat-agent-team__ingest_document` | Verified: all 13 `claude/*/*.md` agent files. |
| `ws:agent-team` pinned by `start_agent_team.sh` | Verified (`FALKORCHAT_WS_ID=agent-team`, port 8200). |
| "The `cypher` MCP wiring stays in this repo" | Verified, and stronger than stated. Both `cypher` and `falkor-chat-agent-team` are wired only in repo-root `.mcp.json`; `~/.claude.json` has no user-level `mcpServers`. In another repo neither the capture tool nor the cypher tool exists today. This is the real substance of FR-5/FR-2b and it is stated only implicitly. |

### Findings

**M1 (major, verified) — FR-2b, FR-3 and FR-1's ordering clause have no acceptance criterion, and "on demand" has no observable trigger.** The ACs cover FR-1, 2, 2a, 4, 5, 5a and 6 only. FR-2b ("added on demand, not at kickoff") and FR-3 ("can grow later without re-scaffolding") are untestable as written: no AC says who or what requests the addition, or what "without re-scaffolding" means observably. AC-1 checks the end state, so it cannot show that "no scaffolding precedes" the interview (FR-1).
Suggestion: add an AC for each. For FR-2b: after kickoff the repo contains no `REVIEW.md` and no cypher/graph wiring, and a later stakeholder request or review need adds one without touching existing files. For FR-3: adding a convention leaves the existing `AGENTS.md` and docs files unchanged except for appended content. For FR-1: the transcript or git history shows no file written before the requirements document. Keep each in the Given/When/Then form of AC-1 to AC-4.

**M2 (major, verified) — AC-1 is internally ambiguous.** It requires "a project rules file plus docs layout, and nothing else scaffolded" at the end of a `tico` session, but `tico` is today a requirements and manuals agent (`claude/tico/tico.md`) with no scaffolding remit. The AC does not say what "docs layout" contains (which directories, the status-header block, a `HISTORY.md`/`BACKLOG.md`?). "Nothing else" cannot be checked against an undefined "something". The FR-2 wording ("`AGENTS.md`: what the project is, how to run and test it") also creates a tension: the test-run instruction must be written before the test setup exists (FR-2a defers it to first build).
Suggestion: enumerate the kickoff set in FR-2 or AC-1 (which directories are created, whether the status-header convention is exhibited by the requirements doc itself). State what the `AGENTS.md` "how to run and test" section says before FR-2a runs (for example "to be established at first build"). Who scaffolds stays a design choice, but the AC should name the observable outcome only.

**m1 (minor, inferred) — AC-3 and AC-4 depend on infrastructure the document never states as a requirement.** AC-3 requires the shared pool to be reachable and writable from the new repo; AC-4 requires skills to be discoverable. The "Context for design" note hints at this. The document should say in one sentence that the new project must not need the stakeholder to hand-configure either the pool connection or skill access (AC-4 already says "no setup of its own"; AC-3 does not). Otherwise AC-3 could be satisfied by manual wiring done once per project, which contradicts FR-6's spirit.

**m2 (minor, inferred) — Project-specific content entering the shared pool.** FR-5a separates project-specific from general learnings for `cobb`, but nothing says whether a new project's raw content (code, names, possibly private information) is acceptable in a pool that is global across projects. A stakeholder decision or an explicit "accepted" note is cheap now and expensive after the architect has designed around it. This is not an open-questions item only if the stakeholder already decided it; the decision log shows only "Yes, shared". Raise it with the stakeholder at the flip readback or record it as accepted.

**m3 (minor, verified) — Decision log entries 3 and 5 carry "FRs TBD" and "scope of FRs TBD".** The log is append-only, so these are not edited, but later entries do resolve them. A reader who stops at the log sees unresolved placeholders. Add one closing log line (question → answer) stating that entries 1 to 3 are covered by FR-1 to FR-6; do not rewrite the earlier lines.

**n1 (nit) — FR-4 ("as it does today") and AC-2's "pausing only at genuine decision points" are loose.** FR-4 is verifiable only by comparison with an unstated baseline. AC-2 is the real test and is acceptable; naming the specialist handoffs (requirements to plan to review to build) would sharpen it. Optional.

### Checks that came back clean

- **Solution language.** FRs are phrased as outcomes. `AGENTS.md`/`REVIEW.md`/cypher MCP are existing convention names, not design. FR-5a defers mechanism to design.
- **FR to AC mapping.** Every cited reference is correct (AC-1 cites FR-1/FR-2; AC-2 cites FR-2a/FR-4; AC-3 cites FR-5/FR-5a; AC-4 cites FR-6); only FR-2b, FR-3 and FR-1's ordering are uncovered (M1).
- **Prior decisions.** Grepped `claude/docs/requirements/`, `docs/requirements/` and every `claude/*/kaizen/history.md` for portability, user-scoped, other-projects, green-field and shared-pool decisions. The only precedent is `devops` being made portable and user-scoped (`claude/devops/kaizen/history.md`, 2026-xx portable-agent entry), which this document extends rather than reverses. The shared `ws:agent-team` pool is the settled single capture store (`claude/AGENTS.md`); FR-5 is consistent. Nothing reverses a recorded decision. Skills location (repo-root `skills/`) is not changed by this document, which only asks that they be reachable.
- **Open questions "None".** Legitimate for the stakeholder-facing scope, subject to m2.
- **"Context for design" note.** Stays design-neutral: it names the problems (reaching the pool and skills without editing every agent, attribution) and prescribes no mechanism.
- **Growth-stops check.** The document is new (first revision), so all of its content is new scope; no rework growth, restated history or restated facts found. No prior review exists. The "Problem & current state" paragraph restates no fact owned elsewhere beyond citing it.
- **Header block.** Matches the root `AGENTS.md` convention (`Status: Interviewing`, `Owner`, `Tracks`, `Last updated`).
- **Out of scope** (legacy projects, other stacks) is explicit and consistent with the decision log.

### What's solid

Tight, outcome-phrased FRs; a clean decision log with FR/AC references; correct and verified premises; legacy scope deferred cleanly; "lighter by default" settled as a decision rather than left implicit.

### Open questions for the caller

1. Is it acceptable that a new project's raw learnings (possibly private content) land in the global shared pool? (m2)
2. Flip now with M1/M2 carried as design inputs, or fold the AC additions in first? Recommended: fold in first; it is a few lines.

### Proposed REVIEW.md lines

None.

## Pass 2 — 2026-12-27

**Scope:** `claude/docs/plans/team-engagement-in-other-repos.md` (untracked, `Status: active`) against the requirements as amended by `905810ba` and the working tree. Also gates that amendment. Baselines: root `REVIEW.md` (no `claude/REVIEW.md`; neither component `REVIEW.md` covers this work), `claude/docs/SPEC.md`, the agent prompts, hooks, checks and `skills/work-items`, the Claude Code hooks, sub-agents and memory docs. No agent session was started, so no harness behaviour was probed.
CPG: considered, not relevant — prompts, shell hooks, a small CLI subcommand and a skill; no loaded graph covers them.

**Verdict: needs changes.** No blocker. The design is sound and proportionate, but four majors need plan edits before build: the opt-out hook fails open, the new `AGENTS.md` omits conventions the prompts cite, the harness premises are probed too late, and the kickoff order fails its own acceptance check.

### Findings

**P1 (major, checked against docs) — the opt-out hook fails open (§3.5, U2).** "An internal error denies" can only cover errors the script catches. A `PreToolUse` hook that cannot start, exits with a code other than 0 or 2, prints invalid JSON or times out lets the call through (code.claude.com/docs/en/hooks, "Block the action when a hook fails"). A missing wrapper target, a broken `/usr/bin/python3` or a syntax error therefore writes an opted-out project's capture to the pool (FR-5b, AC-6).
Improvement: set `onFailure: "block"` on both registrations (needs 2.1.295; installed 2.1.358). Add U2 cases with a missing script and a crashing core, make audit check (c) require the field, and include one broken-hook call in the live probe, since the field was not tried here in agent frontmatter.

**P2 (major, verified) — the new `AGENTS.md` lacks conventions the prompts cite from it (§2, §3.2).** §2 names only the header block. Prompts also send agents to "root `AGENTS.md`" for the growth-stops bullet, the live-spec and feature-close bullet, the family collision rule, the owner-by-kind table and the filename grammar (Appendix A). In a new project these point at nothing, so reviews run no growth-stops check and `teco`'s close steps are undefined. FR-4 asks for the same stages.
Improvement: build the template from an unfiltered sweep of those citations: each gets a template section or an explicit "does not apply in a new project". Whether the feature close applies is open question 1; "no live spec" answers it without saying what `teco` does instead.

**P3 (major, verified against the plan and repo notes) — the harness premises are probed after the build (§5, U4).** The design rests on a main-agent frontmatter hook denying a delegate's MCP call, and on `Skill` in `tools:` running a team skill without a prompt. The only evidence for the first is one transcript about `Write`/`Edit`, "not re-run live", which also says a recorded hook run does not show the decision was enforced (`skills/agent-standards/claude-code.md`, frontmatter-hooks bullet). Root `REVIEW.md` requires a probe and a pass/fail route per premise.
Improvement: make the probe a first unit, before U2 and U3, with a throwaway hook. Cover a delegate and a delegate's delegate, under `claude --agent teco` and `tico`, in a directory outside the repository. Give the `Skill` premise a fail route too.

**P4 (major, verified by running it) — the kickoff order leaves the requirements document without its `Item:` header (U3.1).** The plan runs `wi new F --slug <slug> --sync` before the interview, when no document exists, so the sync writes nothing. Scratch run: claim, init, `new --sync`, write the document, `flush`, `check` gives `no-id: … requirements document has no Item: header`, exit 1. AC-1 expects `wi check` clean. A later `wi headers sync` fixes it.
Improvement: claim and init early; run `wi new F … --sync` when the requirements document is created, as `tico.md` already says. Also have U3.3 replace `tico.md`'s "Work-item IDs" bullet with a pointer: it gives a second kickoff order that never asks about the pool.

**P5 (minor, verified) — the hook allows every other write outside this repository (§3.5).** "Anything else → none" lets `send_message`, `create_thread`, `delete_document`, `confirm_*` and `reject_*` through from a feeding project, unlabelled; agents with no `tools:` line inherit all of them. The read list also omits five read tools (`get_document_deletion`, `list_pending_document_updates`, `list_document_updates`, `list_pending_matches`, `list_matches`), so an opted-out project is denied them (`falkor-chat/server/falkorchat/mcp.py`).
Improvement: outside this repository allow only the reads and the two ingest tools, deny the rest. A U2 test takes the tool names from `mcp.py`, so a new tool needs a classification.

**P6 (minor, verified) — the capture template still asks for the task (§3.4).** Every prompt's template has `Context: <the task where it surfaced, one line>`, which invites project content that the new sentence forbids. The `teco`/`tico` sentence being replaced said what `Context:` holds there.
Improvement: add to the shared sentence that `Context:` and `Evidence:` name no task, file or feature of that project.

**P7 (minor, verified) — a new project's CPG pollutes this repository's freshness report (§3.7).** `claude/teco/hooks/ensure-environment.sh` checks every `cpg_*` graph and resolves `SOURCE_ORIGIN` at this repository's `HEAD` (lines 135-137). A foreign graph is reported "does not resolve" at every `teco` start here. One built from its repository root has origin `.`, which resolves to this repository's tree (`git rev-parse HEAD:./.` run) and is reported stale.
Improvement: add to a unit that the hook skips graphs named for another claimed key, with a planted graph listing in `test-ensure-environment.sh`.

**P8 (minor, verified) — unit ownership and new checks (U3, U1-U2).** `cobb`'s write guard lists neither `skills/project-kickoff/` nor `claude/scripts/check-dev-env-agents.py` (`claude/cobb/hooks/guard-cobb-topic-writes.sh`), so U3 stops for human approval: reassign, or extend the list and SPEC §3.1. Audit checks (a) to (c) name no input that turns them red: give each a planted defect.

**P9 (minor, verified) — a "works today" citation shows less than claimed (§2, FR-5 row).** TP-05 and AC-11 of `docs/test-reports/dev-environment-switch-report.md` show a database query and a knowledge-base search from a scratch project, not a capture.
Improvement: say reached and searched; capture is first shown by this feature's AC-3.

**P10 (nit, inferred) — AC-6's count check.** The pool is shared, so its document count can change from another session. Search for a unique marker string instead.

### Prior findings and folded-in answers

- M1: fixed — AC-1 orders the interview first; AC-5 covers FR-2b and FR-3.
- M2: fixed — AC-1 enumerates the kickoff set and the test section.
- m1: fixed — AC-3 says no hand-wiring.
- m2: answered — shared, with an opt-out (FR-5b); content limited to tool and team observations (FR-5, AC-3).
- m3: fixed — closing-note log entry.
- n1: fixed — FR-4 names the baseline; AC-2 names the pause condition.
- Amendment `905810ba` (may a learning carry project content? → no; label with the key): consistent across FR-5, FR-5a and AC-3; the log entry names what it overturns. No finding.

**Growth-stops check.** The plan is a first version, so all of it is new scope; no disposition table or restated history. The amendment replaced FR text in place and appended one log entry. No finding.

### What's solid

The gap table otherwise matches the code: `feeds_pool` is written and never read, exactly six agents have `tools:` without `Skill`, the eight team skills are linked, `coordgraph` takes relative paths as this repository's, and the `AGENTS.md` loading rule matches the memory docs. `check-mapping.py` and `check-dev-env-agents.py` pass today. A hook for the opt-out, one skill for the kickoff and no copied machinery are the right size.

### Open questions for the stakeholder

1. Does a new project get the feature close this repository runs (live spec update, its check, review-proposed `REVIEW.md` lines), or is a `docs/HISTORY.md` entry the whole close? FR-4 says "same stages", FR-2 "lighter by default". Recommended: `HISTORY.md` only until a live spec is asked for, stated in the template and, if so, in FR-4.
2. AC-1 says no `docs/` content exists until the interview concludes, but `tico` writes the requirements document during the interview, and the plan's test allows it. Recommended: amend AC-1 to except that document.

### Appendix A — "root `AGENTS.md`" citations beyond the header block

- growth-stops bullet: `analyst.md:68`, `architect.md:59`, `data-scientist.md:81`, `graph-dba.md:64`, `teco.md:188`, `tico.md:104`
- live spec and feature close: `architect.md:37`, `data-scientist.md:81`, `graph-dba.md:64`, `teco.md:201`
- collision rule 2 and archive flip: `teco.md:206`, `tico.md:97`, `tico.md:169`, `tico.md:192`
- filename grammar and doc conventions: `qa-engineer.md:45`, `qa-engineer.md:76`, `tico.md:166`

### Proposed REVIEW.md lines

Source: P1. Target `REVIEW.md`, "Always check", add:

- A `PreToolUse` hook that enforces a prohibition sets `onFailure: "block"` and is tested with its script missing and crashing; a deny written inside the script does not cover its own failure to run.

## Pass 3 — 2026-12-27

**Scope:** the revised plan against the requirements at `3539577f`, plus that amendment and the ccg note (`GAL-F0082`). No agent session was started.
CPG: considered, not relevant — prompts, shell hooks, a small CLI subcommand and a skill; no loaded graph covers them.

**Verdict: approve with suggestions.** All four majors are closed in the plan. Two minors and one nit are new; none needs a stakeholder decision or blocks U0.

### Earlier findings

- P1: fixed — `onFailure: "block"` and `|| exit 2` (§3.5), missing-core case (§5), both forms probed (U0), audit check (c).
- P2: fixed — §3.2 has a section for each Appendix A topic; U3a.1's done condition is a sweep, which runs as written.
- P3: fixed — U0 comes before U2 and U3, under `claude --agent`, with a fail route per premise; see P11.
- P4: fixed — `new --sync` runs when the document exists; scratch run of that order gives `wi check` exit 0; U3b.1 removes the second order from `tico.md`.
- P5: fixed — default deny; the 13 reads and 2 ingest tools match `mcp.py`; an unclassified name fails the test.
- P6: fixed — the shared sentence covers `Context:` and `Evidence:`; AC-3 checks both.
- P7: fixed — the hook skips other keys' graphs, with a planted listing; see P12.
- P8: fixed — the skill and check moved to `coder`; audit checks have planted defects.
- P9: fixed — the FR-5 row claims reach and search only.
- P10: fixed — AC-6 reads by a unique marker; see P11.

### Folded-in answers

- Full feature close or history entry only? → full. In FR-4, §3.2 and AC-2; it matches the five steps in root `AGENTS.md`.
- May the requirements document be written during the interview? → yes. In AC-1; the plan's AC-1 check agrees.
- ccg in new projects? → waits for P2. In Out of scope, §1 and §3.7; `GAL-F0082` is in `docs/BACKLOG.md`.

### New findings

**P11 (minor, inferred) — two "nothing happened" checks have no positive control (U0, AC-6).** U0 passes when "the stub logs no call", which also happens if the delegate never had the stub's tool or never tried it. AC-6 passes when the marker query finds nothing, which a wrong query also does.
Improvement: in U0, first run the same calls with an allowing hook and require them in the stub's log; in the blocked run, require the delegate's transcript to show the refused call. In AC-6, run the same query for a marker captured from a feeding project and require a hit.

**P12 (minor, verified by reading) — the skip can hide this repository's own graph (§3.7).** `cpg_<key>_<component>` has one separator, and this repository's graphs are `cpg_<component>`. A project claiming `DEV`, `LLM`, `MCP` or `MODEL` would silently drop `cpg_dev_env`, `cpg_llm_gateway`, `cpg_mcp_monitor` or `cpg_model_bench` from the freshness report. Only `cpg_falkorchat` is loaded today.
Improvement: name new projects' graphs `cpg_<key>__<component>` (no component name here holds `__`) and skip only that shape; plant `cpg_dev_env` with a claimed `DEV` key and require it in the report.

**P13 (nit) — growth-stops.** The added words are mostly new work (U0, the hook rows, the template sections). One restatement: §2's first "Further findings" bullet lists the conventions that §3.2's table lists. Cut it to the fact and a pointer. The requirements changes are new scope with one log entry each.

### Proposed REVIEW.md lines

This replaces Pass 2's line, since the plan leaves open which form blocks in agent frontmatter. Source: P1. Target `REVIEW.md`, "Always check", add:

- A `PreToolUse` hook that enforces a prohibition also blocks when it fails to run (`onFailure: "block"` or `|| exit 2`, whichever a probe shows blocks), and is tested with its script missing and crashing.
