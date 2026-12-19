# Kaizen — Improvement Plan: cobb

> Forward-looking backlog for the `cobb` agent.
> Status: 🔵 proposed · 🟡 in-progress · ✅ done (then moved to history.md) · ⚪ rejected/deferred
> Last reviewed: 2026-12-18 (backlog reconcile; K-019, K-026, K-031-33, K-052, K-055, K-060 not re-reviewed)

## Active

### K-014 — Skills outside cobb's two have no kaizen home

- **Status:** 🔵 proposed
- **Priority:** medium
- **Added:** 2026-07-25

Skills outside cobb's two have **no kaizen home**: `skills/` carries no `kaizen/` dirs and `skills/README.md` routes only `agent-maintenance`/`agent-standards` changes to cobb's history — so edits to `cpg-analysis`, `joern-cpg`, etc. land with no per-artifact log. Three skills now cover three different "owner" shapes — cobb's own machinery (`agent-maintenance`/`agent-standards`), `graph-dba`-driven (`cpg-analysis`, `joern-cpg`), and nobody's (`python-web-quirks`) — and **all three landed in an owning agent's history** by by-example precedent. That is converging evidence that "owner-agent's history" already *is* the convention; the work is writing it into `skills/README.md` + `claude/AGENTS.md` where a new skill author would find it, not deciding it.

### K-009 — Add a CI/script guard that every component `AGENTS.md` has a sibling `CLAUDE.md` =

- **Status:** 🔵 proposed
- **Priority:** medium
- **Added:** 2026-06-20

Add a CI/script guard that every component `AGENTS.md` has a sibling `CLAUDE.md` = `@AGENTS.md` stub (so Claude Code never silently misses context — it reads `CLAUDE.md`, not `AGENTS.md`). Fold into the K-005 drift job. *(Sibling shipped 2026-07-09: `claude/scripts/audit-team.sh` covers the agent-collection invariants — the `@AGENTS.md`-stub check could join it.)*

### K-017 — Item 4 of the "Broader team-verbosity reduction" diagnosis

- **Status:** 🔵 proposed
- **Priority:** low
- **Added:** 2026-08-20

Item 4 of the "Broader team-verbosity reduction" diagnosis (surfaced 2026-08-19; items 1-3 delivered, see `history.md`): prune hedge-stacking once a rule has structural backup (a hook, a routing table) instead of three defensive clauses. No specific instances identified yet — start with a scan across the agent prompts for hedge-stacked clauses backed by real harness enforcement (a `PreToolUse` hook, a routing table) and trim each to one clean statement.

### K-056 — Identifier-leak cleanup delivered

- **Status:** 🔵 proposed
- **Priority:** medium
- **Added:** 2026-10-20

Identifier-leak cleanup delivered (U1–U3, `claude/docs/plans/identifier-leak-cleanup-coordination.md`; `audit-team.sh` check 7 and the full audit pass 2026-11-09). Still open: (a) the **upstream** fix — specialists keep pasting absolute paths/command output into deliverables, so the durable fix is brief/prompt guidance to write repo-relative paths; (b) flip the coordination doc's `Status:` (still `active`) to `archived` via `teco`.

### K-059 — `audit-team.sh` checks 2/3 print the expanded `$HOME` path in their PASS lines

- **Status:** 🔵 proposed
- **Priority:** low
- **Added:** 2026-10-30

`audit-team.sh` checks 2/3 print the expanded `$HOME` path in their PASS lines (`deployed (/home/<user>/.claude/agents/…)`), so pasting audit output into a review or kaizen file re-creates the leak check 7 then flags. Check 7 now prints `path:line` only; print `~/.claude/agents/…` (or `$HOME/…` literally) in checks 2/3 too.

### K-060 — `agent-maintenance` §5's "New claim" step writes its manifest entry only *after*

- **Status:** 🔵 proposed
- **Priority:** low
- **Added:** 2026-10-31

**`agent-maintenance` §5's "New claim" step writes its manifest entry only *after* `ingest_document`**, so an interruption between the two leaves no `"pending"` entry, and recovery never examines that claim. A rerun can then ingest a second, untracked copy. The gap predates the title-length work and has nothing to do with titles. It was found while fixing review F5 (`claude/docs/reviews/capture-title-limit.md`). Possible fix: write the entry (recorded `title`, `verified: "pending"`, no `documentId`) before the ingest, and let the pending-at-start recovery treat a missing id as its `None` branch, whose title sweep already resolves cases (a) and (b).

### K-063 — Raw-learnings housekeeping left after distillation

- **Status:** 🔵 proposed
- **Priority:** low
- **Added:** 2026-11-06

Distillation of the raw `Fact:` entries is done: every swept id sits under a `_dispositioned_raw_distillation{3,4,5,6}` key in `claude/cobb/scripts/kb-claim-manifest.json` (re-run the §5 step 1 query to confirm the count of unswept entries before relying on this). What remains is housekeeping that is not cobb's to finish alone: (1) the user's delete of the dispositioned raw documents; none is cited by id in a repo document except `98a4de01` (named by the distillation 5 reports), while `480ef825`, `a1d388f4` and `a93905a6` are cited by model-bench fixtures and plans and must stay. (2) Five distillation-3 entries lost attribution (`u1`); which client writes without `produced_by` is unknown. (3) The user's delete of the superseded KB claims `fd27e4a9` and `9bdc41de` (replaced by `d9efef15`, `424a70a2`; `docs/reviews/team-learnings-followups-sweep.md`). (4) Of the six failed raw documents from distillation 4, three lack chunk embeddings (`4b9c6680`, `15de3552`, `2cc6debd`) and cannot be re-embedded without a falkor-chat repair path (backlog K-102); the other three are fully embedded and need a root cause. (5) Optional: one cross-reference in `falkor-chat/docs/DESIGN.md` near line 501 for `2885564b`, whose behavior is already documented at `SERVER.md` line 430 and `DESIGN.md` line 638. Not re-verified against the live graph on 2026-12-18; the former sub-item on `skills/python-web-quirks/SKILL.md` `description:` length is closed (973 characters by `yaml.safe_load`, limit 1024).


### GAL-I02-K0001 — Capture `38cd49cddb004207a5c7abd10181a4eb`

- **Status:** 🔵 proposed
- **Priority:** low
- **Added:** 2026-11-10

Capture `38cd49cddb004207a5c7abd10181a4eb` (architect; BackgroundTasks runs one request's tasks sequentially) is deleted by the user at H1 of `docs/plans/python-web-quirks-kb.md`, so its promotion text is recorded here first (S7, Q1). Its gap statement (the skill covers the 40/100-token bound but not per-request serialization) is already closed: promoted per `docs/reviews/team-learnings-distillation3-sweep.md` row 11 and carried verbatim by `skills/python-web-quirks/SKILL.md` §889 ("The bounded-pool entry above is about *total* parallelism; this is the per-request half.", verified 2026-11-06) and by `claude/knowledge/python-web-quirks.md`; the promotion text is that section, no new text. Open: (1) the user's delete of the capture at H1 (full list and rulings: `docs/plans/python-web-quirks-kb-captures.md`). (2) Optional, small: the skill's mutation-copy section (§990) omits the cwd condition from capture `6ce4a2321bcb44989d382e2c762edd0f`: `PYTHONPATH=<copy>` is overridden when the cwd is the real package directory.

### K-019 — `PreToolUse` `ask` hooks did not pause execution under Auto Mode (2.1.238): re-test on the current version

- **Status:** 🔵 proposed
- **Priority:** medium (was high; the standing caveat is documented)
- **Added:** 2026-08-21

On 2026-08-21, Claude Code 2.1.238, Auto Mode: four isolated tests (a subagent frontmatter `Bash` hook, the same guard as a session-wide `settings.local.json` `Bash` hook, after a `/hooks` reload, and a `Write`/`Edit` frontmatter hook) each showed a correctly emitting `ask` hook that did not pause the real call. Filed upstream via `/feedback`; no answer recorded. The consequence is already carried where agents read it: `skills/agent-standards/claude-code.md` (Hooks, the "Contradicted by four independent controlled live tests" note) says not to treat an `ask` hook as a backstop under Auto Mode, and `claude/AGENTS.md` (the commit-footer paragraph) relies on a native `permissions.deny` rule that resolves ahead of hooks and the classifier. Remaining: one human re-test on the current version (2.1.353 here) and then either shrink the `agent-standards` note to one caveat line (if `ask` now pauses) or restate its version bound. Untested cell: `Write`/`Edit` in a Task-dispatched subagent. Needs a session where the user can watch for the prompt; not run by the maintainer agent (it would need a hook registered in a settings file).


### K-001 — Re-verify standards against live docs

- **Added:** 2026-05-31
- **Status:** 🔵 proposed
- **Priority:** high
- **Rationale:** Frontmatter fields, directory paths, and inclusion modes for Claude Code, Kiro, and OpenCode shift between releases. Stale specifics would make Cobb produce broken artifacts.
- **Proposed change:** On a cadence (or whenever a user reports a mismatch), fetch kiro.dev/docs, opencode.ai/docs, code.claude.com/docs, platform.claude.com/docs and reconcile the "Standards you know cold" section. Log diffs in history.md.
- **Notes:** Baseline verified 2026-05-31 at creation. Subagent context-loading + frontmatter re-verified 2026-06-07 against code.claude.com/docs/en/sub-agents. **Kiro + OpenCode re-verified 2026-06-07** (kiro.dev/docs/steering, opencode.ai/docs/agents+rules) during the K-007 skill extraction — caught real OpenCode drift (`mode: all` default, new `disable`/`color`/`top_p`/`steps` fields, granular permission keys, AGENTS.md precedence). All current specifics now live in the `agent-standards` skill with per-file `Verified:` stamps. **2026-06-20:** Claude Code **subagents** re-verified against code.claude.com/docs/en/sub-agents (tool inheritance + withheld-tools list, expanded frontmatter, discovery/scopes, agent teams + background agents) — claude-code.md stamp bumped to 2026-06-20. Claude Code **Skills/Memory/Hooks/MCP/SDK** still on the 2026-05-31 baseline — next refresh target. **Kiro** docs re-read 2026-06-20 (agents/subagents, steering, specs, hooks). NB: the old "does `inclusion: always` steering reach a subagent" dispute is **not** resolved by a doc re-read — docs affirm it, but it's field-disputed and needs a runtime test on the install. Specs/Hooks confirmed *not* reaching subagents. **OpenCode** re-verified 2026-06-20 (agents/permissions/rules — caught the `tools`→`permission` deprecation; subagent nesting documented; flagged the parent-context divergence vs Claude). **All three tools' agent/subagent surfaces now current as of 2026-06-20.** **2026-07-25:** Claude Code **MCP** fully re-verified against `code.claude.com/docs/en/mcp` and rewritten from a 3-line stub into a full section (scopes/approval + untrusted-workspace gate, `.mcp.json` shape, `${VAR}`-only expansion + the `CLAUDE_PROJECT_DIR`-in-the-server's-env trap, tool naming, the four timeout layers, **tool search on by default** + `alwaysLoad` + server `instructions`, **output limits and the persist-to-disk/file-reference behaviour**, stdio non-reconnection, and how MCP meets subagent `tools:` allowlists); **OpenCode** MCP + Skills sections added/re-verified against `opencode.ai/docs/{mcp-servers,skills}`. Remaining stale: Claude Code Skills/Memory/Hooks/SDK (2026-05-31); Kiro MCP not re-checked since 2026-06-20.

> Summary: Periodically re-verify the documented standards against live official docs (these ecosystems change fast).

### K-002 — Worked cross-tool porting example

- **Added:** 2026-05-31
- **Status:** 🔵 proposed
- **Priority:** medium
- **Rationale:** Porting between tools is a common request; a canonical example would make answers faster and more consistent.
- **Proposed change:** Add a reference walkthrough mapping a Claude Code subagent's frontmatter/body to an OpenCode markdown agent and to Kiro steering, noting what each tool drops or renames.
- **Notes:** Could live as a skill rather than bloat the agent prompt.

> Summary: Add a worked "port an agent across tools" reference example (Claude subagent ↔ OpenCode agent ↔ Kiro steering) — now skill material, candidate for the `agent-maintenance` bundle.

### K-003 — Broaden tool coverage

- **Added:** 2026-05-31
- **Status:** 🔵 proposed
- **Priority:** low
- **Rationale:** The open AGENTS.md and Agent Skills standards are adopted by more tools than the core three.
- **Proposed change:** Add concise coverage of Codex CLI, Cursor, Gemini CLI, Copilot where they intersect the open standards, clearly flagged as secondary.
- **Notes:** Keep the big-three depth primary; don't dilute.

> Summary: Track additional agentic tools as they mature (e.g. Codex CLI, Cursor, Gemini CLI) where they share the open AGENTS.md / Agent Skills standards.

### K-005 — Automate doc-drift detection

- **Added:** 2026-06-07
- **Status:** 🔵 proposed
- **Priority:** high
- **Rationale:** K-001 (manual re-verify) relies on someone remembering. A frozen prompt silently rots between checks. Determinism beats hope: a harness-run job that diffs the official docs and surfaces changes is the real safeguard.
- **Proposed change:** A scheduled agent (Claude Code `/schedule` cron routine, or local cron) that, per tool, fetches the canonical pages (code.claude.com/docs, opencode.ai/docs, kiro.dev/docs, platform.claude.com/docs), diffs the relevant sections against a stored `sources/` snapshot (last-verified date + section excerpt/hash), and on change appends an item to this plan + pings the user. Keeps perishable specifics out of the always-on prompt and re-checked on a cadence.
- **Notes:** Surfaced 2026-06-07 — user asked "how do we ensure the info won't drift?" Pairs with the new "Drift-resistance" principle (timestamp + verify volatile facts). Offered to build it; awaiting go-ahead.

> Summary: Automate doc-drift detection: a scheduled routine that re-fetches the canonical docs, diffs vs. stored snapshots, and files a kaizen item on change.

### K-008 — Dog-food the frontmatter cobb teaches

- **Added:** 2026-06-07
- **Status:** 🔵 proposed
- **Priority:** low
- **Rationale:** Cobb runs on `name`/`description`/`model` only, yet teaches a rich field set (`memory`, `disallowedTools`, `permissionMode`, `skills`, `isolation`, `effort`). A `memory: project` store (auto-injected `MEMORY.md`) would give cobb persistent cross-session knowledge of drift findings / verified-dates / gotchas — distinct from kaizen (human change-log, not auto-injected into the prompt).
- **Proposed change:** Evaluate adding `memory: project`. Leave the `agent-maintenance` skill on-demand (do NOT pin via `skills:` — pinning defeats leanness; the on-demand choice is deliberate).
- **Notes:** Surfaced 2026-06-07 self-review.

> Summary: Dog-food the frontmatter cobb teaches: evaluate adding `memory: project` for a persistent cross-session drift/verified-date store (distinct from kaizen).

### K-021 — `cypher-mcp` still authorizes `KaizenEntry` writes to a graph that no longer exists

- **Added:** 2026-09-07
- **Status:** 🔵 proposed · **Priority:** low
- **Fact:** `kaizen_team` is retired and deleted; raw capture is `mcp__falkor-chat-agent-team__ingest_document` into `ws:agent-team`, whose ids the server assigns. The original ask, validating `entryId` shape in the producer-write authorizer, had no other purpose than that graph and is moot. What is still true in `cypher-mcp/server.py`: the producer-write (`MERGE (:Agent)` + `CREATE (...)-[:PRODUCED]->(...:KaizenEntry {...})`), the legacy author-write, and the curator `MENTIONS`-write/edge-resolve/`entryId`-clear shapes are all still authorized (tool description and `SERVER_INSTRUCTIONS`, lines ~133-157, `_CURATOR_CLEAR_RE` ~304), and `SERVER_INSTRUCTIONS` still advertises `kaizen_team` and "the team's kaizen working memory" to every client.
- **Decision to take:** remove the `KaizenEntry` write shapes and the `kaizen_team` advertisement (a smaller write surface, and the instructions stop pointing agents at a deleted graph), or keep them for a possible rebuild. Recommendation: remove, since the graph's deletion is recorded in `claude/docs/plans/kaizen-team-retirement-coordination.md`. Component code in `cypher-mcp/` with its tests: route via `teco` to an implementer; takes effect for agents only after `cypher-mcp/build.sh` and a session restart.

> Summary: `cypher-mcp/server.py` still authorizes `KaizenEntry` producer/curator writes and advertises `kaizen_team`, which is deleted; decide whether to remove them (entryId-shape validation is moot)


### K-022 — The "wrong rather than absent" defect class may have outgrown per-agent guardrails

- **Added:** 2026-09-08
- **Status:** 🔵 proposed
- **Priority:** high
- **Rationale:** The same defect shape has now surfaced **nine** times across different agents and
  artifact kinds — derived in U64 by counting this paragraph's own enumeration: 3 values + 5 prose
  + 1 executable = 9. **Count the prose group by clause, not by semicolon**: it is 1 + 1 + *2 in one
  passage* + 1, which is where a reader tallying separators gets 4. **Three are values:** a CPG marker naming a commit whose tree was never parsed; a
  stamp that could fail and still announce success; `git rev-parse` echoing its argument back on
  stdout so a marker took the literal string `HEAD:./src` as a tree OID. **Five are prose:**
  `architect`'s `kaizen_team` entry `7f3c1a92` asserting a CPython deadlock mechanism that does not
  exist; a `cobb` sentence in `freshness.md` (`81b43cd`) giving a false mechanism for a correct
  rule; and — 2026-09-08, gate Pass 6 — two more in the *same passage as that repair*: *"there is no
  list at any layer"* (false one clause wide: `CPG_STAMPED_KEYS` is a list, at the assertion layer)
  and *"both earlier ones covered the primitive and not the call path"* (untrue of mechanism one,
  whose credential was a re-reading one); and — 2026-09-08, gate Pass 7 — the *"3-for-3"* claim
  written in the sentence that repaired those two, false of tombstone one and propagated into three
  files before it was caught. **One is executable**, which is what makes the
  class bigger than prose: `test-stamp-wiring.sh`'s first oracle certified the *wiring* while being
  structurally unable to see a wiring defect — deleting `replay_stamp` left all six cases green at
  rc 127. The invariant across all nine: **a slot that should have been empty or loud instead held
  a plausible, checkable-looking value that was wrong**, and every downstream reader accepted it
  because it had the shape of a verified one. A green suite is that slot too.
  <br>**What the `freshness.md` tombstones isolate, and it is sharper than the earlier diagnosis.**
  Each of the three was written in the same sitting as the fix it certifies, by whoever had just
  made it, and **all three certifications proved unreliable** — two had their certifying sentence
  corrected on review, and the **first never did**: *"Re-checked there, not inferred"* stands
  unedited today, while the mechanism it certified was retracted the same day by a defect that
  credential could not have caught. **The earlier framing of this as a controlled experiment with a
  "3-for-3 failure rate" is withdrawn, and was itself the ninth instance** — n=3, self-selected,
  adjudicated by the agent that wrote them, and false of the first. What survives is stronger than
  a rate, because the two routes differ: review caught two and would never have caught the first.
  **Review is not what this form fails at; being believed is.** The earlier reading was *a rule's
  stated justification is the least-verified prose in a document, because agreement with the
  conclusion suppresses scrutiny of the premise*. That still holds, and this adds the stronger half:
  **a retraction launders credibility onto whatever sits next to it.** The retraction half is
  trustworthy — it reports a failure that already happened, against evidence. The certification half
  attached to it is a fresh, unreviewed claim, and it is read at the confidence of its neighbour.
  "The first two were wrong and here is why this one is different" is the highest-risk sentence
  shape found so far, and nobody re-opens the script behind a rule they already think is right.
  <br>**Escalation ruling (U64, 2026-09-10 — `cobb`'s call, assigned by gate Pass 7 open question
  1): K-022 still escalates, on a narrower and better-founded basis.** The escalation never rested
  on the tombstone rate; it rests on the class's *breadth* — nine instances, three artifact kinds,
  and four agents (`architect`, `cobb`, `analyst`, `graph-dba`, named so the numeral is checkable) —
  and that count went up, not down, when the rate was corrected. The tombstone
  evidence is retained as an *illustration* of the mechanism, not as a measurement: quoting a rate
  off three self-adjudicated trials is the same defect the entry is about, and it will not be
  quoted again. Escalation target unchanged: the `agent-maintenance` §7 lint for the prose half.
- **Proposed change:** at the next certification pass (§4), decide whether this is one rule or
  several. The value cases and the prose cases do **not** share a fix — the value fix is "make the
  failure loud", and no amount of loudness helps prose, which has no schema to validate against,
  only a reader — so they are at least two rules, and the executable instance argues for a third.
  Each half now has a concrete candidate home:
  - **Prose** — a named check in the `agent-maintenance` §7 lint: *verify the reason, not just the
    rule*, with two corollaries now earned rather than proposed. (1) The repair for a correct rule
    with a false mechanism is a **tombstone on the mechanism, not deletion of the rule** (applied at
    v1.27). (2) **A tombstone certifies nothing.** A claim about the current mechanism gets no
    credit from the retraction it is attached to; state the mechanism and the level its evidence
    covers, and stop. Do not write a further tombstone certifying the last one — record a revision
    as one dated line. Both corollaries are written into `freshness.md`'s tombstone as a worked
    instance the lint can point at — compacted in U64 from three stacked tombstones to one, which
    is corollary (2) applied to itself.
  - **Executable** — the mutation standard this arc converged on, which is stricter than "the test
    fails when the code is deleted": **the mutant worth running is the design that was rejected.**
    Deleting a mechanism only proves the test reaches the code; substituting the alternative the
    plan turned down proves the decision was load-bearing. Candidate home is the same §7 lint or
    `analyst`'s `review-techniques.md`; it is a review technique, not an agent rule.
  - **Values** — unchanged, in ascending cost: a shared on-demand knowledge base; one bullet in each
    affected agent's Guardrails (`architect` already has its half as of 2026-09-08 — *"a mechanism
    claim is only as verified as its least-verified clause"*); or a root-`AGENTS.md`-level
    statement, still probably wrong for a class this abstract.
- **Notes:** most of these instances have been in evidence in a `cobb` run — the retraction pass;
  one self-inflicted and self-found; and the rest self-inflicted and caught by the gate, including
  the soft oracle and this entry's own withdrawn "3-for-3". That retires the earlier reason for not
  acting: writing a team-wide rule from a single instance is the same error the rule would be about.
  **Enumerated rather than tallied on purpose** — the tally here was previously "four of the eight"
  and was already off by one before U64 added another, which is the drift surface a numeral
  duplicating a list always is. All but the first of the `cobb` instances were **self-inflicted
  inside a repair**, which is the argument for a lint check rather than a Guardrails bullet: the
  author was already being careful. The remaining instances live in `analyst`'s and `graph-dba`'s
  files. Full trail: `docs/reviews/cpg-provenance-stamp.md` (Passes 5-7),
  `docs/reviews/salesperson-ui-impl.md` Passes 17-18, and `kaizen_team` entry
  `3b351bb5-a8a1-4006-8aa6-bdb3ef1c6448`.

> Summary: The **wrong-rather-than-absent** defect class now has **eight** instances — three values, **four prose**, and one **executable** (a test oracle that certified the wiring while structurally unable to see a wiring defect). The 2026-09-08 tombstone sequence isolates the mechanism: three certifications written in the same act as the fix they certify, **all three since corrected** — a retraction launders credibility onto whatever sits next to it. Two candidates were named for where the rule should live. **The first is now settled and shipped elsewhere:** U38 (2026-09-09) promoted *verify the reason, not just the rule* into `claude/analyst/review-techniques.md` as a **review-methodology** section, not an `agent-maintenance` §7 lint check — §7's scope is one *prompt/skill/steering artifact* over seven prompt-authoring dimensions, and the instance that produced the rule is a `references/` document read by a reviewer. **The mutation standard is now settled too:** U43 (2026-09-10) promoted *the mutant to specify is the design the plan rejected* into `teco.md`'s briefing bullet — the rule already existed in `tdd-engineer.md:41` and reached `coder` (which carries no mutation rule at all) through nothing but the brief. **What remains is only the still-open question of whether *a tombstone certifies nothing* is a third rule or a restatement of the first. Decide at the next certification pass.

### K-024 — `docs/plans/cpg-agent-adoption-graph.md` §1.1 still describes the pre-K-023 marker

- **Added:** 2026-09-08
- **Status:** 🔵 proposed
- **Priority:** medium
- **Fact:** the manual half shipped (`a2a5201e`: eight-key stamp, `MARKER_ORIGIN` checked before `PROVENANCE`). The plan half remains: §1.1 of `docs/plans/cpg-agent-adoption-graph.md` (`Status: archived`, owner `graph-dba`, executed against) still shows `SOURCE_COMMIT` as a "short SHA" (line 74) and a code block with the superseded `SET b.BUILT_AT = ..., b.SOURCE_PATH = ...` concatenation (line 112). The stamp now writes **eight** properties by one `SET b = {...}` map assignment (`skills/joern-cpg/scripts/git-provenance.sh`), with full 40-character OIDs, and the property set is **closed by construction**: any key not in the stamp, hand-authored or otherwise, is erased by the next rebuild.
- **Proposed change:** `architect` writes a header pointer or a successor (an archived, executed-against plan takes no in-place amendment) stating those four corrections: the eight properties, full OIDs, the superseded write form, and the closed set. **Do not add** `MARKER_ORIGIN`, `MARKER_WRITTEN_AT`, `NOTE`, `STATUS` or `RENAMED_FROM` to any schema table: the stamp never wrote them. `skills/cpg-analysis/references/freshness.md` and the plan must describe the same marker shapes. Route via `teco`; neither `cobb` nor the plan's `graph-dba` owner is the by-kind owner.

> Summary: `docs/plans/cpg-agent-adoption-graph.md` §1.1 still shows a short-SHA, concatenated-`SET` marker; owes the eight-property, full-OID, map-assignment, closed-set corrections (`architect`; manual half shipped in `a2a5201e`)


### K-026 — `python-web-quirks` has four flat `TestClient` behaviour sections; the promised parent heading is owed

- **Added:** 2026-09-09
- **Status:** 🔵 proposed
- **Priority:** medium
- **Fact:** the trigger ("on the third `TestClient` entry, promote the shared line to a parent heading, do not add a third flat sibling") has fired: `skills/python-web-quirks/SKILL.md` carries four flat `TestClient` behaviour sections (teardown cancels running tasks, line 568; default `raise_server_exceptions=True` re-raise, 585; `app.state` absent until the `with` block is entered, 641; flip the flag on the live client, 662) plus the `httpx`/`httpx2` version-rot rider (624). `grep -c '^## .*TestClient'` returns 4 (checked 2026-12-18). They share the opening line "`TestClient` is not a real client, and each convenience it adds is separately opt-outable."
- **Proposed change:** one parent heading (`## TestClient is not a real HTTP client`) with the four as `###` sub-sections, the rider kept as the last one. Not done in this pass because `claude/knowledge/python-web-quirks.md` is the copy of record rendered from a pinned source by `claude/cobb/scripts/pwq_kb.py` (unit-per-claim, manifest `pwq-kb-manifest.json`, live `ws:agent-team` documents; `replace`/`retire` refuse production and print a stakeholder `curl -X DELETE`), so re-parenting the headings re-runs that migration and needs a stakeholder step. Decide: (a) re-parent in the skill only and accept the divergence, (b) re-run the pwq migration with the new structure, (c) keep the flat sections and drop the trigger. Keep the `description:` under 1024 characters (973 now).


### K-029 — Nothing audits a skill's frontmatter: that it parses, fits the listing budget, and names the right audience

- **Added:** 2026-09-09
- **Status:** 🔵 proposed
- **Priority:** high
- **Origin:** U35 (the audience list, the budget) and U36 (the parse, the consolidation),
  2026-09-09. **Consolidates and closes K-027 and K-028** — no content was dropped; those two IDs
  are retired and never reused (`history.md`, 2026-09-09).

> Summary: **Nothing audits a skill's frontmatter — that it parses, fits the 1,536-char listing budget, and names the right audience. One missing check, not three** (consolidates K-027 + K-028 + U36's parse finding; no content dropped). The three are the same gap seen three ways, and the budget is what makes the other two moot: `python-web-quirks`' description is **4,584 chars**, so U35's audience fix sits ~3,000 chars past the cut and reaches no router. Carries a remediation (that description) and a check (`audit-team.sh`), plus the instrument caveat that strict YAML is the **wrong** parser to audit with.

- **Why one item and not three.** All three are the same missing check on the same six lines of
  YAML, and they are not independent: the budget is what makes the other two moot. U35 corrected
  `python-web-quirks`' audience clause in all four places it is stated — and that clause sits at
  the very **end** of a 4,584-character description, roughly 3,000 characters past the cut, so no
  router has ever read it. Auditing the audience list without auditing the budget certifies a
  string nothing reads.

**(a) The budget — the instance, and it is real.** Verified 2026-09-09 against
`code.claude.com/docs/en/skills`: *"the combined `description` and `when_to_use` text is truncated
at 1,536 characters in the skill listing to reduce context usage."* No error is raised, the skill
still loads, and the **body** is unaffected — only the listing, which is the text a router reads to
decide whether to invoke at all. Measured with `yaml.safe_load`, not raw text (see (d)):
`python-web-quirks` **4,584**; siblings all inside budget — `cpg-analysis` 1,003,
`agent-maintenance` 947, `joern-cpg` 555, `agent-standards` 475. This session's own listing cuts
`python-web-quirks` mid-clause at **1,534**. Everything past ~1,536 is invisible to routing: the
audience clause, and the fact clauses added by U7b, U8, U9, U12, U22 and U35. Those units' **body**
promotions are unaffected; their description extensions are not, and U35's audience fix survives
only in the three prose catalogs (`skills/README.md`, root `AGENTS.md`, `claude/README.md`), which
are documentation and are not truncated.

- **Not fixed as a rider, deliberately.** Compressing 4,584 → 1,536 means deleting roughly two
  thirds of an enumerated fact list six accepted distillation units deliberately built, in an
  artifact five agents load. Three candidates, increasing cost:
  1. **Reorder, delete nothing** — move the audience clause and the highest-value triggers into the
     first 1,536 chars. Cheapest, non-destructive, matches the doc's own *"put the key use case
     first"*; concedes the rest is decoration.
  2. **Compress to a routing description** — the description's job is *when to invoke*, not *what is
     inside*. Replace the fact enumeration with a trigger list plus categories; the body already
     carries every fact in full. Most correct, largest single edit.
  3. **Split the skill** — web/async framework quirks vs. pytest/test-harness traps, two packages
     each inside budget. Also fixes the grows-forever property that produced this, and gives
     K-026's `TestClient` family a natural home.

**(b) The audience list — a cross-artifact claim with no cross-artifact check.** `6b0a401 chore(claude):
trim agent frontmatter descriptions` removed the reciprocal `python-web-quirks` routing clause from
all four consumer prompts (`grep -rn 'python-web-quirks' claude/*/*.md` now returns nothing). The
trim is defensible — skills are discovered by their own description — but it leaves that
description the **sole** routing signal, and it had gone stale, naming `coder, tdd-engineer,
architect, analyst` while `qa-engineer` was producing kaizen entries on the skill's own subject.
Nothing checks this: §3 audits catalogs against disk, §4 audits agent-to-agent interfaces; a
skill's audience list is neither. The list is also stated in `SKILL.md`, `skills/README.md` and
root `AGENTS.md` — a greppable triple that drifted here.

**(c) The parse — found by U36, and its answer is the opposite of what it looked like.**
`skills/agent-standards/SKILL.md`'s frontmatter did not parse under `yaml.safe_load` (*mapping
values are not allowed here*, line 2 col 404) because a plain YAML scalar may not contain `: `, and
the description read *"Perishable: every fact is dated"*. **Claude Code loads it anyway** — see (d).
Fixed in U36 by converting the description to a folded block scalar (`>-`), the idiom
`cpg-analysis` and `python-web-quirks` already use, with the value byte-identical to `HEAD`. Done
for cross-tool portability, not because anything was broken: `skills/` is the cross-tool home and
another harness's parser may well be strict.

**(d) The instrument caveat — load-bearing, and the reason this must not be written with
`yaml.safe_load`.** Strict YAML is the **wrong** parser for auditing Claude Code frontmatter. A
repo-wide scan of all 24 frontmatter files, 2026-09-09, found **four** strict-parse failures, all
the same `: `-in-a-plain-scalar cause: `skills/agent-standards/SKILL.md` plus the agent definitions
`claude/tdd-engineer/tdd-engineer.md`, `claude/frontend-engineer/frontend-engineer.md` and
`claude/security-expert/security-expert.md`. **All four load correctly** — the three agents appear
in this session's agent-type listing and the skill in its skill listing, each with the complete
description *including the text after the offending colon*, and invoking `agent-standards` rendered
its body end to end. So the harness runs a real YAML parser (it folds `>-` block scalars correctly,
observed live) that is **more permissive than PyYAML on plain scalars containing `: `**. An audit
built on `yaml.safe_load` would fail three live agent definitions on day one — this pass's own
recurring lesson (*test the instrument before filing the finding*) aimed at the check itself. The
three agent files are therefore **left alone**: the defect is inert in the only harness that loads
them, and rewriting a routing `description` has a behavioural surface for no benefit.

- **Proposed change — one check, three assertions, in `claude/scripts/audit-team.sh`** (not §4's
  judgment checklist, and not §5's routing step): all three are mechanical and drift silently,
  which is exactly what checks 7 and 8 already are. For each `skills/*/SKILL.md` and each
  `claude/*/*.md`: (1) frontmatter yields `name` + `description` under a **lenient** read — accept
  a plain scalar containing `: `, and if a strict parser is used, fall back rather than fail;
  (2) `len(description) <= 1536`, reported as a number so a near-miss is visible before it becomes
  a cut; (3) for a skill, the audience list is stated identically in `SKILL.md`,
  `skills/README.md` and root `AGENTS.md`. Sub-check (3)'s harder half — *is any agent outside the
  list working in this skill's subject area* — is judgment and belongs in §4, referencing this
  check's output. Add to `skills/agent-maintenance/SKILL.md` §5's routing step the standing rule a
  script cannot enforce: **a unit promoting into a skill checks the description against the budget
  instead of appending to it by reflex.**

### K-031 — The holding-cost bound on shared-tree commits lives only in `teco.md`

- **Added:** 2026-09-10
- **Status:** 🔵 proposed
- **Priority:** low
- **Fact:** `claude/AGENTS.md` grants every agent path-limited interactive committing and now states the file-overlap hazard (a path-limited commit takes the whole working-tree content, so a concurrent session's edit to a named file lands under your message). What stays only in `claude/teco/teco.md` ("Holding a shared file out of commits is bounded": past two or three units, commit it with the foreign content verbatim, identified in the message body) is an integrator practice. How often a non-`teco` agent commits interactively is unmeasured (every commit has one author, so `git log` cannot tell; a survey of agent histories could).
- **Decision:** either add the one holding-cost clause (about 25 words) to the `AGENTS.md` atomicity paragraph and cite it from `teco.md`, or accept the split because only the integrator holds files across units. Headroom is no longer the objection: `claude/AGENTS.md` measures 1,990 words.


### K-055 — Follow-ups left open by K-054 (environment auto-bring-up)

- **Added:** 2026-10-14
- **Status:** 🔵 proposed
- **Priority:** low
- **Origin:** K-054 delivery and its analyst review (`claude/docs/reviews/teco-env-autostart.md`).
- **Where it stands:**
  - **(a) Cold start still misses the MCP connect window, narrowly.** Claude Code connects MCP servers in parallel with `SessionStart`, retries a refused HTTP connect 3 times (1s/2s/4s, ~7s) and then gives up until `/mcp` Reconnect. `start_agent_team.sh` now skips `pip install -e` when its install stamp is current (`4587e4de`; `a4bd818b` degrades to a reinstall when the manifest, venv python or `sha256sum` is missing): a warm start saves ~2s of ~3.5s. A truly cold venv still installs for ~16s and so still misses the window. Fixing that needs prebuilt wheels or a different launch design, not attempted; a stdio MCP shim that waits stays rejected because it changes the transport for every agent. A delegated `teco` is covered, since step 1 runs the same script by hand.
  - **(b) Only `teco` brings the environment up.** `.claude/settings.json` has no `SessionStart` entry for `claude/teco/hooks/ensure-environment.sh` (checked 2026-12-18); the hook runs from `teco`'s frontmatter only. If a main session of another agent hits `ECONNREFUSED` on `ws:agent-team`, register it there (its input carries `agent_type` under `--agent`, so it can filter). Registering it is the stakeholder's edit.
  - **(c) `freshness.md` names one consumer.** The `Consumer:` line of `skills/cpg-analysis/references/freshness.md` (line 5) names only `teco` at dispatch, while the start-time report in `ensure-environment.sh` now reads it too; one clause, if that skill's owner wants it.

> Summary: K-054 follow-ups: (a) a cold venv still installs ~16s and misses the MCP retry window (warm start fixed); (b) the environment hook is not registered in `settings.json`; (c) `freshness.md`'s `Consumer:` line omits the start-time report

