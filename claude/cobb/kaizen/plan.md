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

### K-019 — Systemic, now confirmed matcher-agnostic too

- **Status:** 🔵 proposed
- **Priority:** high — filed upstream
- **Added:** 2026-08-21

**Systemic, now confirmed matcher-agnostic too. `PreToolUse` "ask" hooks do not reliably pause execution in this session under Auto Mode, on either `Bash` or `Write`/`Edit`, regardless of hook source or execution context.** Four independent, isolated live tests, 2026-08-21, Claude Code 2.1.238, all under Auto Mode: (1) `graph-dba`'s own frontmatter `Bash` hook, Task-dispatched with `subagent_type` explicitly correct — didn't fire. (2) The identical guard mirrored as a session-wide `.claude/settings.local.json` `Bash` hook, run from `cobb`'s own **main session** — didn't fire. (3) Same test repeated after the user explicitly reloaded hook config via `/hooks` (visibly listed as registered, `[Local] Bash — 1 hook`) — still didn't fire. (4) **`cobb`'s own frontmatter `Write`/`Edit` hook** (`guard-cobb-topic-writes.sh`) — a `Write` to a path plainly outside cobb's allowlist (`docs/_hook_test_k019_scratch.md`) went through with zero interruption; re-fed the exact real payload to the script directly afterward and confirmed it correctly returns `ask` for that path. **Every test used a real, disposable payload (scratch graph or scratch file, immediately cleaned up) and independently pipe-test-confirmed correct hook logic** — ruling out `subagent_type` omission, stale config, hook-not-registered, and matcher-specific quirks as explanations. **Working hypothesis:** Auto Mode's classifier layer silently resolves/overrides a correctly-emitted `ask` decision before a human ever sees it, across both tool matchers tested. **Filed upstream 2026-08-21** via `/feedback` (user-submitted, confirmed "Feedback / bug report submitted") with the 3-test Bash repro; the 4th (Write/Edit) test landed after filing, not yet included in a follow-up report. **Practical consequence, effective immediately: every "harness-enforced" Guardrails claim across every guarded agent in this team — all three destructive-ops guards, all eight doc-write allow-list guards, the one broad-write deny-list guard — is currently unverified, and actively disconfirmed on the two mechanisms tested, under Auto Mode, in every execution context tried.** Not yet tested: the Write/Edit + Task-dispatched-subagent combination specifically (all 4 tests covered 3 of the 4 matcher×context cells) — very likely shares the gap given the pattern, not confirmed. **Next steps:** (1) monitor for an Anthropic response to the filed report; (2) treat this as the standing state of the team's enforcement model — Auto Mode being off is the only known workaround, untested/not decided; (3) fill the last untested cell (Write/Edit, subagent-dispatched) if a clean answer is ever needed before Anthropic responds.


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


### K-026 — `python-web-quirks` now has two `TestClient` sections; at a third, they need a parent, not a fourth sibling

- **Added:** 2026-09-09
- **Status:** 🔵 proposed
- **Priority:** medium
- **Origin:** U35 (`claude/docs/plans/kaizen-distillation2-coordination.md`), 2026-09-09 — see
  `history.md`.

> Summary: `python-web-quirks` carries **two** `TestClient` **behaviour** sections (teardown task-cancellation; the default `raise_server_exceptions=True` re-raising into the caller), deliberately unmerged because the mechanisms, consequences and fixes differ. They are bound by a shared opening line naming the class. **On the third such entry, promote that line to a parent heading with sub-sections — do not add a third flat sibling.** The count is **still two**: U38 (2026-09-09) added a third section touching `TestClient` — the `httpx`→`httpx2` transport deprecation, which warns on *both* pinned starlette versions — and it is a **version-rot rider on the pair**, carrying no `TestClient` mechanism of its own, so the trigger did not fire. It was **retitled** to lead with the migration rather than the class precisely so a header scan cannot read it as a third sibling and defeat this count.

- **The risk.** The skill now carries two sections on `starlette.testclient.TestClient` — teardown
  cancelling every still-running task, and the default `raise_server_exceptions=True` re-raising
  into the caller. They were deliberately **not** merged: different mechanisms, different
  consequences, different fixes, so one section would make a reader hunt inside it for the branch
  that applies. They are bound instead by a shared opening line naming the class — *`TestClient` is
  not a real client, and each convenience it adds is separately opt-outable.*
- **The trigger, stated so it is not a judgment call later.** On the **third** `TestClient` entry,
  promote that shared line to a parent heading (`## TestClient is not a real HTTP client`) with the
  individual surprises as sub-sections — do not add a third flat sibling. A skill that accretes one
  flat section per surprise in a single class stops being scannable, and this class has an obvious
  generator (every `TestClient` convenience is a divergence from a real client).
- **Cheap check:** `grep -c '^## .*TestClient' skills/python-web-quirks/SKILL.md` — currently 2.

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

### K-031 — Shared-tree commit rules are split by audience, and the half that bounds the grant is teco-only

- **Added:** 2026-09-10
- **Status:** 🔵 proposed
- **Priority:** medium
- **Rationale:** U44 was asked to judge whether four (now five) statements about committing in a
  shared working tree are fragmentation or correct separation. Read as they now stand, they are
  coherent **for `teco`** and incomplete **for everyone else**. `claude/AGENTS.md` is loaded by every
  session in `claude/`; `teco.md` by one agent. The context file grants all twelve agents
  path-limited committing (*Universal interactive-mode grant*) and explains the index race — but the
  two conditions that bound the grant live only in `teco.md`: **disjointness** (a pathspec commit
  protects a concurrent session only where the paths do not overlap, U43 `0e2a0bf5`) and the
  **holding cost** (leaving a shared file uncommitted has a rising cost and no natural end, U44
  `9ba6b4f4`). Nothing in `claude/AGENTS.md` points at either. An `analyst` or `coder` committing
  interactively is therefore told it may commit, told how the index can bite it, and not told the
  two things that decide whether its commit is safe.
- **Proposed change:** move (not copy) the disjointness condition and the holding-cost bound into
  `claude/AGENTS.md`'s atomicity paragraph, and reduce `teco.md`'s two bullets to the integrator
  specifics plus a citation — the pattern `teco.md` already uses twice for that paragraph.
- **Live evidence toward the unmeasured question (2026-09-16):** while fixing
  `docs/reviews/commit-granularity.md`'s findings this pass, a one-clause edit to
  `claude/AGENTS.md` (the finding-4 terminal-state mapping) was left uncommitted per the
  delegated-subagent rule — and was nonetheless swept into an unrelated concurrent commit,
  `702704f` ("chore(kaizen): distill frontend-engineer's 8 raw kaizen_team entries... (U2)"),
  whose own diff/message cover only frontend-engineer distillation work. Confirmed via
  `git diff 320f682 -- claude/AGENTS.md`: the terminal-state clause was already present in `HEAD`
  though this session never ran `git commit`. Content landed correct, but under a commit message
  that doesn't describe it — the exact shared-index hazard `claude/AGENTS.md` itself documents,
  observed here from the swept-in side rather than the sweeping side. One data point, not a
  measurement, but it argues the race is live and not merely theoretical for a file this central.
- **Notes:** Not free in either direction, which is why it is filed rather than done. Consolidating
  into the always-loaded file makes eleven agents pay for it every session and needs K-032's trim
  first (that file is already 53 words past its smell). Leaving it makes the split permanent. **The
  deciding fact is unmeasured: how often a non-`teco` agent actually commits into this tree under
  the interactive grant.** `git log` attribution cannot answer it directly — every commit carries
  the same author — so the measurement is a survey of agent kaizen histories, or an explicit
  decision that the universal grant is rare enough to ignore. Depends on: K-032. Related: K-030
  (the same "no knowledge base" pressure, from the other side).

> Summary: **Shared-working-tree commit knowledge is fragmented by *audience*, not by topic — and the split leaks.** Five statements now cover it: `claude/AGENTS.md`'s atomicity paragraph (index race, path-limited remedy, and — U44 — the unconditional index-ignored rule), its universal interactive-mode grant, `teco.md`'s grant bullet (path-limited form + the U43 disjointness condition), `teco.md`'s new holding-cost bullet (U44), and `teco.md`'s grant-scoping bullet. **Within a `teco` session the set is coherent** — the two `teco.md` bullets are adjacent and cite `claude/AGENTS.md` twice by section title. **For every other agent it is not:** `claude/AGENTS.md` grants all twelve agents path-limited committing into this shared tree and gives them the index race, but the two facts that bound the grant — *path-limiting protects nobody where the paths are not disjoint*, and *holding a shared file out has a rising cost with no natural end* — exist **only** in `teco`'s prompt, and nothing in `claude/AGENTS.md` points at them. Recommended home: the `claude/AGENTS.md` atomicity paragraph, because the grant that creates the hazard is already stated there for everyone. **Cost, and why it is not free either way:** moving prose *into* the always-loaded context file makes eleven other agents pay tokens for it every session (~+100 w on a file already 53 past its smell, forcing the K-032 trim first), while leaving it in `teco.md` keeps the cost narrow and leaves the other agents granted-but-uninformed. The deciding question is empirical and unmeasured: **how often does a non-`teco` agent actually commit into this tree under the interactive-mode grant?** Measure that before moving anything. Not performed in U44 by instruction.

### K-033 — 2026-09-13 changes widened the `claude/AGENTS.md` overage K-031/K-032 already flagged, by roughly 9x the figure first logged

- **Added:** 2026-09-13
- **Status:** 🔵 proposed
- **Priority:** medium (raised 2026-09-16 from low — see below)
- **Rationale:** K-031/K-032 already note `claude/AGENTS.md` sat ~53 words past the root
  `AGENTS.md`-stated ~2,500-word smell as of 2026-09-10. **Corrected 2026-09-16**
  (`docs/reviews/commit-granularity.md` gated the original entry and flagged this figure as
  materially wrong; independently re-measured here, not copied from the review's table):
  `git show 320f682^:<path> | wc -w` vs. `git show 320f682:<path> | wc -w` gives
  `claude/AGENTS.md` **2,783→3,074 words (+291)**, `claude/teco/teco.md` **10,765→10,899 (+134)**,
  `claude/tico/tico.md` **5,623→5,809 (+186)**. The original entry claimed `claude/AGENTS.md`
  +33 (net of an offsetting footer-section trim) and `teco.md` ~450 — the real `claude/AGENTS.md`
  delta is ~9x the claim, and `teco.md`'s is ~3x smaller than claimed; `tico.md`'s ~250 was close.
  `claude/AGENTS.md` now sits at 3,074 words, **574 over** root `AGENTS.md`'s own ~2,500-word smell
  line — a real, current overage, not the near-negligible one the original +33 figure implied.
- **Priority reassessment:** raised low→medium. The original "low, folds into whichever of
  K-030/K-031/K-032 executes first" call was made on a figure that undercounted the actual growth
  by an order of magnitude; at 574 words over the smell line, this is no longer a marginal add-on
  to fold in opportunistically. It does not need its own dedicated unit — the fix is still the same
  trim K-031/K-032 already propose (K-032's ~35-word roster cut, prerequisite to K-031's move) —
  but that trim should be scheduled sooner rather than deferred to "whichever executes first," and
  whoever executes it should size the cut against the corrected 3,074-word baseline, not the
  original 3,074-implied-as-3,041 one.
- **Proposed change:** no separate unit — still folds into K-031/K-032 — but flag to whoever picks
  either up that `claude/AGENTS.md`'s actual current word count is 3,074 (not the ~3,041 implied by
  the original K-033 note) and that the overage is now significant enough to prioritize the K-032
  prerequisite trim rather than let K-031 add more words to the file before that trim lands.
- **Notes:** flagged per the maintenance duty to record smells found even on a narrow, otherwise-
  complete change; not blocking anything on its own. Correction logged in `history.md`,
  2026-09-16.

> Summary: **Corrected 2026-09-16** (`docs/reviews/commit-granularity.md` finding): the original word-count claim materially understated the 2026-09-13 growth. Independently re-measured (`git show 320f682^:<path> | wc -w` vs. `git show 320f682:<path> | wc -w`): `claude/AGENTS.md` **2,783→3,074 (+291**, not the originally-claimed +33 — ~9x), `teco.md` **10,765→10,899 (+134**, not ~450), `tico.md` **5,623→5,809 (+186**, close to the originally-claimed ~250). `claude/AGENTS.md` now sits 574 words over root `AGENTS.md`'s own ~2,500-word smell line — a real, not marginal, overage. Priority raised low→medium on the corrected figures.

### K-032 — The `claude/AGENTS.md` roster enumerates knowledge-base topics that `README.md` already owns

- **Added:** 2026-09-10
- **Status:** 🔵 proposed
- **Priority:** low
- **Rationale:** The roster's per-agent parentheticals list each knowledge base's *topics*. So does
  `claude/README.md`, at greater length. U43 added the probe/oracle split to
  `guard-testing-techniques.md` and to `README.md`'s entry, and not to `AGENTS.md:37-41` — a
  divergence that is now demonstrable rather than hypothetical. The enumeration cannot be kept in
  sync by duty alone: it is a second copy of a catalog, in the one file that is always loaded in
  full and therefore the copy whose rot is invisible.
- **Proposed change:** delete the topic enumerations from the roster; keep the KB **names** and the
  existing pointer to `README.md`. Do **not** close the divergence by adding the missing topic —
  that ratifies the duplication. Roughly 35 words back, and the two-place update duty retires with
  it.
- **Notes:** Raised by U44 and deliberately left unfixed there, since the brief reserved the call.
  Seven roster entries carry such lists (`tdd-engineer`, `qa-engineer`, `analyst`,
  `data-scientist`, `graph-dba`, `devops`, and `tico`'s consult-roster clause); the same reasoning
  covers all of them, and it is one edit, not seven follow-ups. K-031 depends on the headroom this
  frees.

> Summary: **`claude/AGENTS.md`'s roster enumerates each agent's knowledge-base *topics*, duplicating `claude/README.md`, and the two have now measurably diverged.** `AGENTS.md:37-41` lists `guard-testing-techniques.md` as *coverage probe vs. mutation test, the two axes of a hand-written resolver, the docstring-states-more-than-the-body defect*; `README.md`'s parallel entry carries those **plus** the probe/oracle split U43 added. **The divergence is not the defect — the enumeration is.** A context file is always loaded in full, `README.md` is the catalog of record, and no agent routes to another agent's knowledge base (routing runs on the injected `description`), so the topic lists buy nothing and create a standing two-place update duty on the copy that rots unnoticed. **Recommended fix: do not add the missing topic — delete the enumerations**, leaving the roster to name each KB and point at `README.md` (~35 words back on a file 53 past its smell, and it retires the duty). Same judgement applies to the six other roster entries carrying topic lists. **Deliberately not fixed silently in U44**; U44 likewise added no `README.md` entry because it created **zero** new sections anywhere. Carries the K-031 dependency: this trim is what makes room for that consolidation.

### K-052 — A mid-session `tools:` frontmatter edit doesn't reach a subagent spawned later in the same session

- **Status:** 🔵 proposed
- **Priority:** medium
- **Origin:** 2026-09-19, U1 (`agent-knowledge-base-strategy5-coordination.md`) — its own "close the
  loop" tool-visibility probe. A fresh `security-expert` subagent, spawned *after* adding
  `mcp__falkor-chat-agent-team__ingest_document` to its frontmatter `tools:` line, failed to
  resolve or call that tool twice (once self-reported, once on an actual attempted invocation) —
  and both times also reported `Grep`/`Glob` as absent, which are unambiguously granted in its
  pre-existing frontmatter, ruling out "the edit is wrong" as the explanation. A control probe of
  `teco` (whose `ingest_document` grant predates this session) succeeded on a real call in the
  same session. The deployed file itself is correct (`Read`/`grep`-confirmed against both the repo
  path and its `~/.claude/agents/` symlink target).
- **The fact, stated as a rule:** a subagent's available-tool set appears to be resolved once
  (session start, or first reference to that agent type), not re-read from disk on each `Agent`
  dispatch — so a `tools:` frontmatter change only reaches a subagent spawned in a **new** session
  that starts after the edit, not one spawned later in the same session that made the edit. This
  sharpens a caveat already in `claude/AGENTS.md`'s hook-machinery section ("a frontmatter change
  only takes effect for a freshly-spawned instance") — the unit that must be fresh is the
  *session*, not the dispatch.
- **Proposed change:** if reproduced again, promote this into `agent-maintenance` skill's guidance
  for verifying a `tools:`/hook frontmatter change (§4's certification pass, or wherever a future
  unit is told to "confirm at runtime") — the correct verification is a fresh top-level session,
  not a same-session `Agent` dispatch, and the probe method used here (attempt a real call, not a
  self-reported tool list — the self-report is separately unreliable, see the Grep/Glob miss)
  should be named as the right technique either way.
- **Notes:** not yet reproduced a second time on the *original* shape (a subagent spawning a
  nested grandchild to verify its own edit); filed rather than promoted on a single incident, per
  the standing "don't write a team-wide rule from one instance" discipline. Test document
  `38c4883cea374065866755616ce7edc9` (the control probe's real write) cleaned up via
  `delete_document` immediately after use — no leftover artifact in `ws:agent-team`.
- **2026-09-20 (`kaizen_team` distillation pass 3, U9, teco's own entry) — a contrasting
  corroboration, not a reproduction: refines the boundary to nesting depth.** `teco`, dispatching
  from its own top-level (unchanged) session right after the same `cobb` subagent above had
  completed its `security-expert.md` edit, sent a *fresh* `security-expert` probe that **did** see
  and successfully call the new tool — the opposite outcome from the nested-grandchild case this
  item describes. Promoted as a caveat on the matching `skills/agent-standards/claude-code.md`
  bullet (this file's own destination for K-052 once promoted): the failure mode looks like a
  subagent verifying its own edit via a nested spawn within its own session, not "the session that
  made the edit" as a whole — a top-level coordinator's post-edit dispatch is a different case,
  corroborated once. Still not enough to close this item or soften its "fresh session is the safe
  method" conclusion; raises the bar for what "reproduced" should mean here — the next repro
  attempt should test the nested-grandchild shape specifically, not just any same-session dispatch.

### K-055 — Follow-ups left open by K-054 (environment auto-bring-up)

- **Added:** 2026-10-14
- **Status:** 🔵 proposed
- **Priority:** medium
- **Origin:** K-054 delivery and its analyst review, 2026-10-14 (`history.md`;
  `claude/docs/reviews/teco-env-autostart.md`).
- **Rationale and proposed change:**
  - **(a) Cold starts miss the MCP's connect window.** Claude Code (2.1.300, live-verified)
    connects MCP servers in parallel with `SessionStart`, retries a refused HTTP connect 3 times
    (1s/2s/4s), and then gives up until `/mcp` → Reconnect. A warm `start_agent_team.sh` is
    healthy in ~3.5s and the MCP connects unaided. The 2026-10-14 incident's ~20s start would not.
    **Proposal:** ask the falkor-chat owner, via `teco`, to skip `pip install -e` when the venv
    is current. That is not cobb's remit. Review finding m3 (FalkorDB start gated on the container
    name) is a separate issue, already fixed in `e7a020cc`.
  - **(b) Other agents depend on `ws:agent-team` too.** If a main session other than `teco` hits
    the same `ECONNREFUSED`, consider promoting the script to a project `settings.json`
    `SessionStart`. Its input carries `agent_type` under `--agent`, so it can still filter.
  - **(c) `freshness.md` names only one consumer.** In
    `skills/cpg-analysis/references/freshness.md` (not cobb's package), the `Consumer:` line
    names only `teco` at dispatch. The start-time report in `ensure-environment.sh` now reads it
    too, so the line needs one clause if that skill's owner wants it.
- **Notes:** a delegated `teco` is covered: step 1 runs the same script by hand in both modes.
  A stdio MCP shim in `.mcp.json` that waits for the server stays rejected, because it changes
  the transport for every agent and tool.

> Summary: Follow-ups K-054 left open: (a) MCP auto-connect needs the server healthy within the client's ~7s retry window, and `start_agent_team.sh`'s unconditional `pip install -e` makes a cold start miss it; (b) other agents also depend on `ws:agent-team`; (c) `freshness.md`'s `Consumer:` line doesn't name the start-time report.
