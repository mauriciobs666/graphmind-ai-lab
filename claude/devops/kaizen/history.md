# Kaizen — Change History: devops

> Dated log of actual changes to the `devops` agent. Most recent first.

## 2026-12-28 — GAL-F0063 U3b: working in another project

- **What:** `Project: <KEY>` capture sentence and the sentence on where `claude/…`, `skills/…`, `cpg/…` paths resolve (`audit-team.sh` check 22). Both stand outside the shared persona span.
- **Why:** team engagement in other repos, `claude/docs/plans/team-engagement-in-other-repos.md` §3.3, §3.4 (FR-5, FR-5a).
- **Plan items:** —

## 2026-12-25 — GAL-F0080 U6a: the `dev-env` rule

- **What:** one bullet in "Claude Code specifics" (outside the shared-persona span): `dev-env stop` only when the user asks, only in their own message; `--yes` only after they agree to that list, start and stop in the background or with a 10-minute limit. Word for word the same in `teco` and `tico` (`audit-team.sh` check 20).
- **Why:** `docs/plans/dev-environment-switch.md` §4.3.
- **Plan items:** none.

## 2026-12-17 — KB-retrieval paragraph moved out of the shared-persona span

- **What:** the `ws:agent-team` knowledge-base retrieval paragraph (4 lines) moved from inside the `SHARED-PERSONA` markers of `devops.md` to the top of `## Claude Code specifics`, text unchanged. On a scratch copy, `sync-persona.sh` before the move changed `devops.md` (diff exit 1, deleting those 4 lines); after it, no change (diff exit 0).
- **Why:** the paragraph was never in `devops-persona.md`, so the next sync would have deleted it, and `claude/README.md` calls the span a byte-identical copy. The persona is read live by OpenCode's `tank`, which has no `ws:agent-team`, so it stays Claude-only (`claude/docs/reviews/claude-spec-impl.md` F3).
- **Plan items:** none.

## 2026-11-09 — plan.md: K-004 narrowed (review-only)

- **What:** K-004 said the frontmatter hook uses an absolute repo path. It has used `$HOME/.claude/agents/devops/hooks/guard-destructive-ops.sh` since the 2026-07-10 team-wide change. Rewritten to the two points that remain (jq/python3 fallback, fixed pattern list).
- **Why:** maintainer asked for an out-of-date check across all agents' plans.
- **Plan items:** K-004 rewritten. Other rows not re-reviewed.

## 2026-11-07 — Distillation 6: raw entries dispositioned

- **What:** `2f9e2cc6` (a PreToolUse deny or `onFailure: block` failure persists no hook attachment) merged into the `claude-code.md` hook-records bullet; re-read on the cited probe transcript (2.1.316), not re-run on 2.1.319. All swept entries are dispositioned, not deleted.
- **Why:** distillation 6, the last of K-063 (`docs/reviews/team-learnings-distillation6-sweep.md`); each row there carries the evidence and what was not re-run.
- **Plan items:** none.

## 2026-11-07 — Distillation 5: raw entries dispositioned

- **What:** Entries swept (all dispositioned, not deleted): `18988b5c` (doc'd in `embedder-context-report.md` and BACKLOG K-100; re-run today: an over-context `/v1/embeddings` input returns HTTP 200 with the same vector as a shorter one).
- **Why:** distillation 5 (`docs/reviews/team-learnings-distillation5-sweep.md`); each row there carries the evidence and what was not re-run.
- **Plan items:** none.

## 2026-11-06 — Distillation 4: raw entries dispositioned

- **What:** Entries swept (all dispositioned, not deleted): `dfbcdf08`, `31115c98`, `9b6886df`, `78040b73`, `72e164b3`, `26255ae0`, `ebcf3cf5`, `2cc6debd` (all doc'd in `cpg/infra`, `cpg/sandbox`, `opencode/agents/tank/README.md`), `a46d1844` (promoted: `ops-quirks.md` redis-cli claim, KB `ec14609e`; the `NOAUTH` rc half was not re-run).
- **Why:** distillation 4 (`docs/reviews/team-learnings-distillation4-sweep.md`); each row there carries the evidence.
- **Plan items:** none.

## 2026-11-06 — Distillation 3: 2 raw entries dispositioned

- **What:** `a2cf142e` (`--reload` reloader parent survives): re-run live 2026-11-06 — the app imports twice (confirmed) but `ss` listed both PIDs and one TERM ended everything, so the 'kills only the worker' claim did not reproduce; discarded.
  - `a767dde2`: discarded, in `SERVER.md` §1.10.
- **Why:** `ws:agent-team` raw-capture distillation (§5), report `docs/reviews/team-learnings-distillation3-sweep.md`. Raw documents were not cleared (delete needs approval).
- **Plan items:** none.

## 2026-10-31 — Capture template: the full fact stays in `text`'s `Fact:` line

- **What:** the refusal clause in the Learning-capture write line now reads "(an over-length `title` is refused — shorten it and retry; the full fact stays in `text`'s `Fact:` line)", replacing "keeping the detail in `text`". Nothing else in the prompt changed.
- **Why:** `analyst` review `claude/docs/reviews/capture-title-limit.md` F4. The `text` template's `Fact:` placeholder also says "one line", so a literal reading of the old clause could shorten `Fact:` to match the title and lose the detail. Naming the line removes that reading, costs a few words, and keeps all 13 copies identical.
- **Plan items:** none.

## 2026-10-31 — Raw-capture template states the 200-character `title` limit

- **What:** the Learning-capture write line now reads `title=<the fact, one line, ≤ 200 characters>` and adds "(an over-length `title` is refused — shorten it and retry, keeping the detail in `text`)". Nothing else in the prompt changed.
- **Why:** falkor-chat's MCP `ingest_document` now refuses a `title` over 200 characters (`schemas.MAX_NAME_LEN`, backlog K-101, commit 7490f634) with an `isError` result; before, it was accepted, and `ws:agent-team` already holds 7 documents with titles that long, so a capture that isn't retried is lost. Stakeholder-approved 2026-10-31; one team-wide edit by `cobb` across all 13 agents' templates.
- **Plan items:** none.

## 2026-10-14 — `ops-quirks.md`: WSL2 process-spawn stall (~13.1s, about 1 in 3,000–6,000 spawns), promoted by `cobb`

- **What:** a new entry at the top of `claude/devops/ops-quirks.md`. On this host any spawned
  process can occasionally stall ~13.1s, `timeout`-wrapped or not. So a hook or CI timeout is
  sized for one stall on top of the real worst case.
- **Why:** it surfaced as review finding P2-m1 (`claude/docs/reviews/teco-env-autostart.md`),
  read there as specific to GNU `timeout`. Two 6,000-run controls, timed with the builtin clock,
  showed a bare `/bin/true` stalls at the same rate. That is a host/toolchain trap, which is
  `devops`'s knowledge base. It was promoted straight to a file because the `ws:agent-team`
  ingest MCP was not connected in that session.

## 2026-09-20 — standing distillation pass, `cobb`, U5 of `claude/docs/plans/kaizen-distillation3-coordination.md`: all 3 `devops` current-shape entries — 1 PROMOTED into `claude/devops/ops-quirks.md`, 2 DISCARDED (already published at equal or greater depth), 0 kept open — `devops` closes at 0 produced / 0 mentioned

- **What:** `cobb` ran the standing `kaizen_team` distillation (`skills/agent-maintenance/SKILL.md`
  §5), scoped explicitly to `kaizen_team` only — not `devops`'s post-2026-09-19 `ws:agent-team`
  captures, a separate, later pass per the coordination doc's opening paragraph.
- **Re-queried fresh at dispatch, not trusted from the pinned snapshot.** Current-shape read
  (`(:Agent {agentId:'devops'})-[:PRODUCED]->`/`-[:MENTIONS]->`) returned exactly **3** rows,
  matching `teco`'s 2026-09-20 pinned snapshot exactly — no arrival, no drift. Legacy
  (`author`-property) read for `devops` returned **0** rows, also matching. No count discrepancy
  to attribute.
- **Every entry's cell content was paged via `substring`+`size()` before judging** — all 3 entries'
  `fact`/`evidence` exceeded the `cypher` MCP tool's 300-char per-cell cut (`fact` 335-430 chars,
  `evidence` 307-691 chars); the truncated `…(+N chars)` tails would otherwise have hidden exactly
  the mechanism/remedy detail each disposition below turns on.

### 1. `7dd400c6-fedf-46d0-8230-4b24db3e027b` (2026-09-18) — PROMOTED to `claude/devops/ops-quirks.md`
- **Fact:** falkor-chat's `ingest_document` MCP tool auto-supersedes on identical text+title
  (`document-ingestion2`), so a probe/verification script that unconditionally calls
  `ingest_document` before a conditional `delete_document` silently leaves a second live document
  behind unless both the original and its auto-superseding successor id are cleaned up.
- **Context:** Live bring-up verification of `falkor-chat/scripts/start_agent_team.sh` (Stage 3,
  K-030) — the two-tier (liveness + ws-pinning) health check over the MCP streamable-HTTP
  endpoint. `suggestedHome`: knowledge base.
- **Verified — re-derived directly, not taken on the entry's word.** Two independent lines of
  corroboration. (a) `document-ingestion2`'s auto-supersede design is real and matches the entry's
  mechanism exactly: `falkor-chat/docs/plans/document-ingestion2.md` (FR-8/9/10, the atomic
  auto-supersede write) and `falkor-chat/docs/reviews/document-ingestion2-impl.md` both describe
  `create_document_with_auto_supersede`/`autoSuperseded`/`supersededDocumentId` triggering on
  byte-identical-modulo-whitespace text+title — the same fields and trigger condition the entry
  names. (b) The *instance* the entry describes is independently confirmed in
  `claude/docs/plans/agent-knowledge-base-strategy3-coordination.md`'s own U7 ledger row (the
  `devops`-delivered Stage 3 process bring-up unit): "`teco`... re-confirmed 0 Documents/13 Agents
  in `ws:agent-team`... kaizen entry `7dd400c6…` confirmed" — `teco` independently re-ran the
  workspace query after cleanup and found the document count genuinely back to 0, corroborating
  that two documents (not one) needed deleting, exactly as this entry claims.
- **Grepped for prior publication before promoting.** The U7 ledger row above confirms this
  specific *instance* passed cleanup correctly, but neither it nor any other doc in the repo states
  the **general** lesson for whoever next writes a similar ingest/delete probe script — grepped
  `claude/devops/ops-quirks.md` (no existing section on `ingest_document`/`delete_document`/
  `auto-super*`), `falkor-chat/scripts/start_agent_team.sh` itself (no in-script warning — its
  health check is a plain `/health` curl, not this two-tier probe), and every
  `agent-knowledge-base-strategy*` coordination/review doc repo-wide for
  `autoSuperseded`/`auto-supersed*` (all hits are the feature's own design/review/test docs, none
  of them framed as an operational gotcha for a *caller* writing verification tooling). This is
  genuinely new, not-yet-generalized content squarely in `ops-quirks.md`'s remit ("obvious but
  wrong" traps for devops's own operational scripts against this lab's infra) — not
  falkor-chat/graph-dba's design domain, so no `MENTIONS` tag.
- **Disposition:** promoted, new dated section in `claude/devops/ops-quirks.md` ("falkor-chat's
  `ingest_document` MCP tool auto-supersedes on identical text+title…"), generalized from the one
  instance into a standing check: verify the workspace's actual `Document` count returns to
  baseline after cleanup, don't trust a single successful `delete_document` call on the id the last
  `ingest_document` handed back.

### 2. `b3f2c1a4-7e6d-4b9a-9c3f-2d8e5a1f6b9c` (2026-09-18) — DISCARDED, already published in substance
- **Fact:** LM Studio on the Windows host can list a model via `/v1/models` yet still 400 `"Model
  is unloaded.."` on `/v1/embeddings`/`/v1/chat/completions` — reachability is necessary but not
  sufficient; use the Windows `lms.exe` CLI (WSL2 path `/mnt/c/Users/<user>/.lmstudio/bin/lms.exe`)
  to check/force actual load state (`lms.exe ps`/`lms.exe load <model-id>`) before trusting a 400
  as an application bug.
- **Context:** Root-causing a `ws:agent-team` `search_documents` failure (K-030 follow-up), after
  fixing a stale LAN-IP `baseURL` in the `FALKORCHAT_OPENCODE_CONFIG` override. `suggestedHome`:
  knowledge base.
- **Verified — re-derived directly against the current, far deeper existing treatment**, not taken
  on the entry's word. Read `claude/data-scientist/lm-studio-model-notes.md:159-218` whole
  ("The machine-readable measurement surface is on `/api/v0/`, not `/v1/`…" section) — it already
  and independently establishes every mechanic that explains and remedies this exact symptom: (i)
  `/v1/models`/`/api/v0/models` list the whole catalog regardless of load state (line 132-137, and
  the `state: loaded|not-loaded` field at line 101/134); (ii) this LM Studio config holds **exactly
  one model resident at a time**, loading a second silently evicting the first with no explicit
  unload (line 215-218) — the direct mechanism behind "listed but not currently loaded"; (iii) a
  request naming an unloaded model triggers JIT auto-load, and that cold load **can itself fail**
  (line 172-180, a related-but-distinct HTTP 400 string, `"Failed to load model … Error loading
  model"`); (iv) `lms.exe` is reachable from WSL only via the identical path
  (`/mnt/c/Users/<user>/.lmstudio/bin/lms.exe`, line 159-160) and is the documented tool for
  checking real state (`lms ps --json`, line 161). Independently corroborates the fact rather than
  merely citing it — this is `data-scientist`'s own live-verified measurement of the same LM Studio
  instance's behavior, not a secondhand reference.
- **Grepped for prior publication before deciding.** No hit anywhere in the repo for `"Model is
  unloaded"` (the exact string) outside this entry and one unrelated `falkor-chat/docs/
  test-reports/document-ingestion-report.md:162` mention describing the same symptom class, and no
  hit for `"stale LAN-IP"`/`"LAN-IP baseURL"` at all — so this exact incident's narrative is
  nowhere else, but the underlying mechanism and remedy are.
- **Disposition:** discard, not promoted. The entry's actionable content — reachability ≠
  loaded-state, use `lms.exe` to check/force load — is a direct, narrower application of mechanics
  `lm-studio-model-notes.md` already documents in substantially greater depth (the one-resident-model
  rule, JIT-load-can-fail, the exact `lms.exe` path and commands). Promoting it into
  `ops-quirks.md` as well would duplicate an already-authoritative treatment living in a sibling
  agent's KB rather than add anything a future reader of either file couldn't already derive from
  `lm-studio-model-notes.md` alone. Not `MENTIONS`-tagged: nothing is left to route since the
  destination file already covers it — `MENTIONS` exists to get an unpublished fact to the right
  agent's future pass, not to flag a duplicate.

### 3. `c1e6f8a2-3b4d-4e2a-9f7a-2d6c4b9a1e35` (2026-09-18) — DISCARDED, already published
- **Fact:** LM Studio (Windows host, reached from WSL2 via `localhost:1234`) crashed a specific
  model mid-request under concurrent multi-model load, returning HTTP 400 `{"error":"terminated"}`
  then HTTP 500 for a tight burst of consecutive requests, then fully recovered with zero further
  errors — a hard crash/evict-and-restart signature, not graceful degradation or a rate limit.
- **Context:** K-030 Track 2 Stage 6 KB migration into `ws:agent-team` — diagnosing why one
  12-item `ingest_documents` batch landed all-failed while three earlier comparable batches
  succeeded. `suggestedHome`: knowledge base.
- **Verified — re-derived directly against `devops`'s own already-delivered work product**, not
  taken on the entry's word. This is the exact diagnosis `devops` itself produced as unit U3b of
  `claude/docs/plans/agent-knowledge-base-strategy4-coordination.md` (line 35): "root cause:
  transient LM Studio crash of extractor model `qwen3-4b-2507` under cross-model contention (14
  extract failures, 0 embed failures — `teco`-reverified via log grep) — recommends retry now,
  smaller batches." Every specific figure matches: 14 extract-role failures, 0 embed-role
  failures, model `qwen3-4b-2507`, cross-model contention as the cause. `teco` independently
  re-verified this same finding against the raw log directly (same coordination doc, "skipped,
  diagnostic finding independently re-verified by teco against raw log + graph state instead").
  The fuller narrative (the HTTP 400→500 sequence, the concurrent `mistralai/ministral-3-3b`
  chat-model activity) is additionally on record in `claude/cobb/kaizen/history.md`'s 2026-09-18
  Stage 6 entries, cross-referenced by name from the same coordination-doc row ("see... `claude/
  cobb/kaizen/history.md` for the full diagnosis").
- **Grepped for prior publication before deciding.** `grep -rn "start_agent_team\|Model is
  unloaded"` and a direct read of the U3b ledger row confirm this is `devops`'s own delivered
  diagnostic unit, already accepted and cited by `entryId`-adjacent figures in project docs — the
  textbook "captured while producing the very artifact that now states the same fact" case SKILL.md
  §5 step 2 and U4's precedent both flag as the commonest already-published shape.
- **Disposition:** discard. Already published at equal or greater depth, as `devops`'s own accepted
  work product (`agent-knowledge-base-strategy4-coordination.md` U3b row) with independent
  `teco` re-verification and a fuller narrative cross-referenced in `cobb`'s own kaizen history.
  Nothing left for a separate KB promotion to add.

- **Files touched:** `claude/devops/ops-quirks.md` (1 new dated section, entry 1's promotion),
  `claude/devops/kaizen/history.md` (this entry) — `plan.md` unchanged, no entry warranted a
  kept-open backlog item.
- **Duplicate-heading check:** `grep '^## ' claude/devops/kaizen/history.md | sort | uniq -d` —
  empty, before and after this edit.
- **Graph:** all 3 entries were pure producer-write current-shape (1 `PRODUCED` edge each, 0
  `MENTIONS`) — confirmed by the per-entry edge count immediately before each clear (see graph
  query log below). `otherRemaining == 0` in all three cases → full-node `DETACH DELETE`, run only
  after this history entry was durably written (append-before-mutate). Re-queried both the
  current-shape `PRODUCED`/`MENTIONS` read and the legacy `author`-property read for `devops`
  afterward: **zero** raw entries remain, either shape.

## 2026-09-18 — `ops-quirks.md`: `jq` absence + python3 `dict.get()` exact-match lookup (inbound `MENTIONS` promotion, U11)

- **What:** U11 of `docs/plans/kaizen-team-distillation2-coordination.md` — the sweep's 3
  `MENTIONS`-only orphans (entries whose own `PRODUCED` edge was already resolved in an earlier
  pass, leaving only a dangling `MENTIONS` edge). `devops` carried one of the three:
  `a3f1c8e2-6b4d-4e91-9a7c-2d5f8b1e0c93` (2026-09-13).
- **Verified:** re-derived directly rather than trusting the entry's own citation — `which jq` →
  exit 1 (absent), `which python3` → `/usr/bin/python3` (present) on this box; `opencode/agents/
  tank/scripts/lib.sh:39-48` (`resolve_slug()`) confirmed to actually use `json.load()` +
  `data.get(slug)` exactly as claimed. Also confirmed neither `opencode/agents/tank/README.md` nor
  `opencode/AGENTS.md` mentioned `jq`/`python3` before this edit (grep, both files) — not already
  documented elsewhere.
- **Disposition — promoted** as a new entry in `claude/devops/ops-quirks.md` (1,707→1,842 words):
  `jq` is not installed on this dev box; a bash script needing exact-match JSON key lookup should
  use `python3 -c` + `json.load()`/`dict.get()` rather than `jq` or grep/regex parsing —
  `dict.get()` gives true key equality for free, which matters for a security-relevant exact-match
  gate. Sited in `devops`'s own KB rather than `opencode/agents/tank/README.md` or
  `opencode/AGENTS.md`: the lesson is general dev-environment advice (any bash script doing
  exact-match JSON lookup, on any project), not narrowly `opencode`-scoped, and `devops` is the
  user-scoped agent that carries forward across projects. Not promoted into the always-loaded
  `devops.md`/`devops-persona.md` prompt — a tool-availability fact for occasional bash-scripting
  work, not something that changes behavior in most sessions.
- **Graph:** counted before mutating — 0 `PRODUCED` / 1 `MENTIONS`, so `otherRemaining = 0 + 1 − 1
  = 0` ⇒ full-node curator `DETACH DELETE` (not a partial edge-resolve).

## 2026-09-13 — Persona split for cross-tool sharing with OpenCode's `tank` (U2, `devops-opencode-headless-coordination.md`)

- **What:** `cobb` (U2 of the `tank`-headless-agent coordination, plan
  `opencode/docs/plans/devops-opencode-headless.md` v3 §3.1/§4 steps 1-3) split `devops.md`'s body
  into `claude/devops/devops-persona.md` (new, no frontmatter — the canonical, runtime-agnostic
  persona: identity, "Orient yourself" minus the Claude-specific memory-hierarchy-order
  parenthetical, "Core expertise", all seven domain subsections, "Operating principles" minus the
  `PreToolUse`-hook parenthetical and the "Interactive-mode commit" bullet, "How you work",
  "Boundaries & handoffs" minus the `tico`-handoff bullet and the closing subagent line) and
  `claude/devops/scripts/sync-persona.sh` (new, idempotent — splices `devops-persona.md` between
  `<!-- SHARED-PERSONA:BEGIN/END -->` markers in `devops.md`, fails loudly on a missing or
  duplicated marker). `devops.md` keeps its frontmatter unchanged; its body is now the marked
  byte-for-byte copy plus the four dropped Claude-only pieces restated under a new "Claude Code
  specifics" heading, then the unchanged "Learning capture" section. Net behavior for `devops`
  itself is unchanged — this is a source-file reorganization, not a prompt-content edit (only the
  two prose trims specified by the plan actually changed any wording, and both are restored,
  verbatim, in `devops.md`'s Claude-only tail).
- **Why:** FR-3 of the `tank` plan ("one canonical persona, shared mechanically") needs a
  runtime-agnostic source file OpenCode's headless `tank` agent (built in the sequenced-after U3
  unit, `opencode/agents/tank/`) can live-include via `{file:...}`, while `devops.md` stays the
  literal Claude Code subagent prompt (no `@import` expansion for subagent bodies) kept in lockstep
  by regeneration rather than a live include.
- **Verification:** `sync-persona.sh` run twice — the first run against the hand-authored
  `devops.md` was already a no-op diff (md5 unchanged), and a second run against its own prior
  output was confirmed byte-identical, proving idempotency per the plan's §5 test for this piece.
  Also exercised the three failure paths (no markers, duplicated `BEGIN`, `END` before `BEGIN`)
  against scratch copies — all three fail loudly with a clear message and non-zero exit, none
  touched the real files.
- **Docs touched:** `claude/devops/{devops.md,devops-persona.md,scripts/sync-persona.sh,
  kaizen/history.md}` · `claude/README.md` (new sentence in the kaizen-section addendum block
  pointing at the split and the sync script). `claude/AGENTS.md`'s roster/Layout bullets and the
  root `AGENTS.md` needed no change — `devops`'s catalog description, tools, and handoffs are
  unchanged; only its own directory grew two files, the same class of per-agent addendum
  `graph-dba`'s and `cobb`'s extra files already are. `claude/docs/HISTORY.md` does not exist in
  this repo (checked: `claude/docs/` holds only `manuals/`, `plans/`, `requirements/`, `reviews/`),
  so no module-level history entry exists to extend — this agent-folder `kaizen/history.md` entry
  is the record.
- **Plan items:** none opened.

## 2026-09-09 — `ops-quirks.md`: a `git worktree` does not isolate an editable install (inbound `MENTIONS` promotion, U31)

- **What:** U31 of `claude/docs/plans/kaizen-distillation2-coordination.md` — the **orphan-backlog** unit, the first shaped by *edge* rather than by producer. The 11 nodes it covers carry **0 `PRODUCED` edges** and are alive only on `MENTIONS`; every earlier unit was organised by producer, so none of them could ever have been reached. `devops` carried one of the 12 edges.
- **`a2f1c8e4-3b7d-4e1a-9c2f-6d8b5a7e0f11` (2026-08-30) — promoted to `claude/devops/ops-quirks.md`, mechanism corrected.** Re-derived by **execution**, not by reading, using `falkor-chat/server/.venv`'s live `falkorchat` editable install and a synthetic worktree carrying its own marker package. Both legs of the entry reproduce: cwd inside the worktree's `server/` resolves the **worktree's** package; cwd at the worktree repo root resolves the **main tree's**. Same command, only cwd differs.
- **The correction is the value.** The entry explains the working case as *"the local package shadows the finder"*, which is true but not predictive. The finder module's `install()` does `sys.meta_path.append(_EditableFinder)` — **append**, so it sits *after* the stdlib `PathFinder`; the editable finder is a **fallback** that only ever answers what `sys.path` could not. The operative rule is therefore *a worktree is isolated exactly when the package's own parent directory is on `sys.path`*, which tells a reader what to check instead of giving them a two-case table to memorise. Absolute paths genericized in the promoted text.
- **Not previously published.** `grep -rniE 'worktree|editable|\.pth|pip -e' claude/devops/` was empty before this edit.
- **Graph:** counted before mutating — 0 `PRODUCED` / 1 `MENTIONS`, so `otherRemaining = 0 + 1 − 1 = 0` ⇒ full-node curator `DETACH DELETE`.
- **Budget:** `ops-quirks.md` **1,378 → 1,707 w**, one new section, no line past the 700-char smell.
- **Docs touched:** `claude/devops/{ops-quirks.md,kaizen/history.md}`.
## 2026-09-07 — Distillation pass, unit U3: devops's three raw entries (teco-coordinated, kaizen-distillation2-coordination.md)

- **What:** ran the `agent-maintenance` §5 procedure against `kaizen_team` scoped to `devops` — 2 current-shape entries `PRODUCED` by `devops`, plus 1 reachable only through the `MENTIONS→devops` edge pass 1 left behind. All three verified by **re-deriving the fact**, not by re-checking the cited evidence; two promoted to `ops-quirks.md`, one discarded. No legacy (`author`-property) entries exist anywhere in the graph.

- **`bf3935da` (2026-09-02, WSL2 `npm`-without-`node`) — promoted to `claude/devops/ops-quirks.md`, generalized.** Re-derived live 2026-09-07 and it **still reproduces exactly**: `node` is not found, `npm` resolves to `/mnt/c/Program Files/nodejs/npm` (11.11.0). Two corrections the re-derivation forced: (1) the entry's "Fixed by installing the official Linux tarball … and prepending its bin dir" reads as settled, but the fix **did not persist** — `~/.local/node/current/bin` exists (Node v24.20.0) and is on no `PATH` and in no shell rc, so a fresh shell reproduces the hazard; the durable resolution that actually shipped is `salesperson/scripts/install_node.sh` plus `salesperson/build.sh` resolving the interpreter itself. (2) The project-specific instance is **already fully documented** in `salesperson/README.md` § Prerequisites and `salesperson/AGENTS.md`, so promoting it as a project fact would have been a duplicate. What is *not* documented anywhere `devops` can see it is the generalized rule — probe for `node`, never `npm`; reject any interpreter under `/mnt/` — and `devops` is user-scoped, so the salesperson docs reach it in exactly one component out of every project it runs in. The knowledge-base entry states the rule and **cites** the worked instance rather than restating it.
- **`a7dfd39c` (2026-09-02, npm 11.19.0 arborist crash) — promoted to `claude/devops/ops-quirks.md`.** Corroborated rather than re-run (re-running the failing install would churn `node_modules` for no added certainty): the installed Linux npm is exactly **11.19.0**, and `salesperson/package.json` carries `vitest ^4.1.11` with **no `@vitest/ui`** — precisely the workaround shape the entry describes. Not documented anywhere in project docs (`grep -i "arborist\|ERESOLVE\|vitest/ui"` over `salesperson/{AGENTS,README}.md` and `docs/` is clean). Version-stamped in the knowledge base: the npm bug will be fixed upstream, but the diagnostic pattern — an internal `TypeError` standing in for a peer conflict — outlives it.
- **`8301b20f` (2026-08-23, `cypher-mcp/server.py`) — discarded; superseded by shipped code.** Pass 1 (`cobb`, 2026-08-25) had already disproven claim (1) — `_CURATOR_CLEAR_RE` does *not* require a literal space after `entryId:` — and tagged the entry `MENTIONS→devops` on the strength of claim (2). Re-deriving claim (2)'s three named targets today shows two of the three **already delivered**, in commit `b616c0a` (2026-08-23 18:32, i.e. hours after the entry was written): `authorize_write()`'s fallback now names the trailing-clause trap specifically and echoes the offending excerpt (`server.py` 482–492), and **two** RETURN-specific regression tests exist (`test_producer_write_with_trailing_return_clause_gives_specific_trailer_message`, `…_trailing_return_k_…`). `cypher-mcp/README.md` documents the trap and the new message (167–174). Only the third target survives: `TOOL_DESCRIPTION`/`SERVER_INSTRUCTIONS` (`server.py` 121–153) still omit the restriction — re-read both blocks end to end, confirmed. **Discarded rather than kept open**, deliberately: both strings are injected into every session and every subagent spawn, so a caveat there is paid always; the trap now self-reports at the exact point of failure with the offending text, at zero cost when not hit; and both live bites on record (`teco`, `cobb`) predate that message. `server.py` is outside `cobb`'s write remit in any case. Recorded here rather than dropped silently so the trade is greppable if it is ever revisited.

- **No `MENTIONS` tags added.** All three are squarely devops-discipline; none turned out to be about a different agent.
- **Graph state after this pass:** edge counts read before each mutation — `bf3935da` 1 `PRODUCED` / 0 `MENTIONS`, `a7dfd39c` 1 / 0, `8301b20f` 0 / 1 (its `PRODUCED` edge resolved by pass 1). `otherRemaining == 0` for all three, so each was cleared with the full-node curator `DETACH DELETE`. `devops` now has zero uncleared entries in `kaizen_team`.
- **Docs touched:** `claude/devops/{ops-quirks.md,devops.md,kaizen/{plan,history}.md}` · `claude/AGENTS.md` · `claude/README.md`.
- **Plan items:** none opened — nothing was kept open. One parking-lot observation recorded (`build.sh`'s `command -v node` fallback branch does not apply the `/mnt/` rejection the knowledge-base rule states).

## 2026-08-24 — Prompt-waste compression, Stage C4: the orientation example deleted after its third rot — file measured at its editorial floor
- **What:** One edit (2,212 → 2,110 w, −102, −4.6%), executed as one unit with `security-expert.md` (`claude/docs/plans/prompt-waste-reduction.md`, Stage C4). Deleted the ~118-w blockquote after the infra-brief paragraph: "**Example of what this yields (the graphmind-ai-lab repo where this agent was authored):** …" — the Docker-centric-monorepo brief citing `falkordb/falkordb:v4.18.11`, ports 6379/3000, the `falkordb-data` volume, the `start_falkordb.sh` delegation, Python ≥3.12, the `pyproject`-vs-`requirements` split, and "greenfield gaps (no Compose, no CI, no app image builds)".
- **Why — three arguments, in ascending order of weight:**
  1. **It had rotted.** Live-verified 2026-08-24: `falkor-chat/compose.yaml` exists (and pins the same `v4.18.11`), `falkor-chat/Dockerfile` and `cypher-mcp/Dockerfile` exist. So "no Compose, no CI, no app image builds" was **2/3 false**. Only "no CI" still holds — `.github/workflows/falkor-chat.yml` was removed in `5a97821`.
  2. **This was its third rot, and refresh-in-place had provably stopped working.** The block was already repaired twice — 2026-07-09 (image tag `edge` → `v4.18.11`) and 2026-07-11 (start-script consolidation). The tag installed by the first repair is *still accurate*; the block rotted in a **different slot** each time. Repairing the fact that broke last time never protected the facts that broke next. A third refresh would have re-armed the same trap.
  3. **`devops` is user-scoped — this is the decisive argument.** The agent runs in every project. A memorized snapshot of *this* repo was a false anchor competing with the real project's orientation in every non-graphmind project, on the one agent whose entire remit is "don't generalize from another repo." It was a counter-example to the file's own thesis, and to its own §Orient rule ("confirm against live state, don't trust the docs blindly").
- **Gate (a) inventory — no rule lost.** The block contained no class-1/2 clause. Its two functions both survive: (i) the **content spec** for a brief is stated abstractly and completely in the paragraph directly above it (*what the stack is, how it's containerized, how a dev boots it, where state and secrets live, what CI/deploy exists, and what's missing*) — six named slots; (ii) the **portability rule** it closed with ("*not* a memorized fact… in a different repo you'd derive a completely different brief") is stated three other times: "You do **not** assume a stack, a toolchain, or a convention", "Never generalize from another repo", and the ranked principle "an assumption carried in from another repo is the most likely way to break something".
- **Gate (b) — every deleted fact traced to a surviving home** (`cobb` verified independently): shared FalkorDB as the one runtime → root `AGENTS.md`; `start_falkordb.sh` + the `falkordb-data` volume → `falkor-chat/AGENTS.md`; salesperson delegating to falkor-chat's script, one instance → `salesperson/README.md`; image tag and ports → `falkor-chat/scripts/start_falkordb.sh` and `falkor-chat/compose.yaml`. Nothing was destroyed — it was already in project docs, which is where this prompt's own routing rule says project facts belong.
- **Counter-argument weighed and rejected:** that the blockquote was the file's only concrete illustration of a finished infra brief, and abstract specs shape output less well than worked examples. `cobb` checked the premise and it is false — "**Diagnose or design** at the right altitude" already gives three worked, non-perishable shapes (a one-line port-clash fix, a Compose file unifying ad-hoc run scripts, a pipeline spec for "add CI"), and the "Shared stateful services" principle keeps a live concrete anchor, correctly hedged ("*In this repo that shared service is the FalkorDB instance; in another it might be Postgres, Redis, or a cloud resource*"). Sharper still: the blockquote **was not an example of a brief** — it was one run-on of repo facts that filled some of the six slots and skipped others, so as output-shaping it was *worse* than the abstract spec above it, modelling "recite what you found" rather than "fill the six slots." No replacement was written. If the form-shaping benefit is ever wanted, the correct artifact is a slot skeleton, not a repo snapshot.
- **Considered and kept:** the `ops-quirks.md` blockquote **including** its three parenthetical trap examples (registry round trips on a "fully cached" build, `-e VAR` deleting an image's `ENV` default, `pipefail` + an early-exiting pipe consumer). Under the plan's finding 8 these are **trigger stubs**, and `cobb` confirmed each is recognizable from the task surface *without already knowing the trap* — you know you're doing a cached build, passing `-e VAR`, or piping to an early-exiting consumer. This file is a **model implementation** of finding 8's progressive disclosure; do not "tidy" those parentheticals away. Also kept: the "**Orient before you act.**" principle despite orient appearing in a section heading, a principle, and step 1 — different decision points (*while* orienting vs. *whether* to orient at all), and its why-clause is unique to it.
- **Plan items:** the parking-lot item "Keep the graphmind-ai-lab example in the prompt lightweight" is **resolved by deletion** (marked ⚪ with the reasoning). Three further parking-lot items were stale in the same way and were corrected: the unifying-Compose item (partially delivered by `falkor-chat/compose.yaml`, re-scoped to extending coverage to `salesperson`; its dangling "the prompt's orientation example already frames it" pointer struck), the app-image item (re-scoped to the salesperson image only), and the CI item (still valid, annotated as a *re*-introduction pointing at the deleted `5a97821` file). The lore had rotted in the backlog as well as the prompt — independent corroboration of argument 2.
- **Residual class-6/7 inventory: ~22 w in 2,110 w (1.0%) — at the editorial floor**, on the same threshold as `analyst.md` after C3. Zero provenance of any kind remains; the residual is two judged-and-kept restatements of don't-generalize across three read surfaces. Separately flagged, not counted: the "Shared stateful services" FalkorDB parenthetical (~28 w) is now the file's **only** repo-specific claim and therefore its whole remaining rot surface — low risk (no version pin, no filename, hedged with the generic alternative), but it is the block to check first if this repo ever changes its shared store.
- **Verified:** `audit-team.sh` PASS (115 PASS, 0 FAIL); `cobb` §7 lint 0 blockers, 0 majors on this file.

## 2026-08-23 — Prompt-waste Stage B wave 2: two boilerplate blocks compressed to pilot shapes
- **What:** Interactive-commit-grant bullet and learning-capture intro/tail compressed to the pilot-validated wordings in `architect.md`/`coder.md` (`claude/docs/plans/prompt-waste-reduction.md` v4, §3 doctrine + Stage B). No CPG-freshness clause exists in this file.
- **Removed (class 5/6, already on record):** the grant's "same as before. Stakeholder decision, 2026-08-21 — see `kaizen/history.md`" — this file's 2026-08-21 grant entry; the tail's inbox-replacement sentence + ", exactly like the old inbox was" — this file's 2026-08-21 inbox-deletion entry; the intro's ":Agent node it's `PRODUCED`-linked to" mechanics restatement (mechanics live in the Cypher template below); the grant parenthetical's "— not spawned via `Agent`/`Task` as an isolated delegate" (moved into the carve-out sentence).
- **Gate (a) inventory — all preserved:** grant scope (own verified infra changes, explicit path), full never-list, delegated-subagent carve-out + audit check-8 tokens, the user-scoped parenthetical ("this graph resolves in every project — you are user-scoped"), the project-fact routing rule ("a fact about *a project* belongs in that project's docs, flagged in your report"), Cypher template + call line verbatim, "raw capture: `cobb` promotes; never edit your own definition".
- **Verified:** `audit-team.sh` PASS; cobb §7 lint pass.

## 2026-08-21 — Interactive-mode commit grant added (team-wide stakeholder decision)
- **What:** New Operating-principles bullet: when running interactively (`claude --agent devops`,
  a human present turn-by-turn — not a delegated subagent), may `git add`/`git commit` its own
  verified infra changes from the session, by explicit path, never bulk-staged/pushed/reset/
  rebased/amended; the grant does not apply when spawned as a delegated subagent.
- **Why:** Direct stakeholder ruling, 2026-08-21, after `tico` hit exactly this gap closing out a
  Mode-3 verification pass (its own commissioned artifacts left uncommitted, since only
  `tico`/`teco` had any commit authority). Rather than pin the fix to those two, the stakeholder
  ruled the exception should reach every agent, gated by invocation mode, not identity — full
  rationale, the `claude/AGENTS.md` rewrite, and the `audit-team.sh` check-8 redesign in
  `claude/cobb/kaizen/history.md`, 2026-08-21 entry.
- **Verified:** `bash claude/scripts/audit-team.sh` — clean, all 13 agents pass check 8.
- **Plan items:** none opened — direct implementation of an explicit stakeholder decision.

## 2026-08-21 — `kaizen/inbox.md` deleted (content already fully captured elsewhere)

- **What:** `cobb` deleted this agent's frozen `kaizen/inbox.md` (git history retains it in full, unaltered) as part of a team-wide cleanup of all 12 agents' frozen inboxes.
- **Why:** user-directed — "no point keeping [it] since it's already git history." Verified lossless first: `kaizen_team` (the shared graph every agent's raw capture routes through since 2026-08-20) was confirmed completely empty before any deletion — every entry any agent ever wrote there has already been distilled and cleared — and this file's own pre-migration content (if any) was already imported into the graph system verbatim back on 2026-08-20 (see that date's entry below). Full rationale and verification method: `claude/cobb/kaizen/history.md`, 2026-08-21 entry.
- **Verified:** see `cobb`'s entry (cross-agent verification, not repeated per file).
- **Plan items:** none opened — pure cleanup, no behavior change.

## 2026-08-20 — Learnings capture migrated to a working-memory graph (`kaizen_devops`), mirroring `graph-dba`
- **What:** The "Learning capture" closing-protocol section now writes a `:KaizenEntry` node
  directly into `kaizen_devops` (FalkorDB, via `mcp__cypher__query`) instead of appending to
  `kaizen/inbox.md`. `kaizen/inbox.md` is now a frozen historical snapshot — it had no
  pre-existing entries to migrate; its own header explains the freeze and gives the live-read
  query. The "a fact about *a project* belongs in that project's docs" distinction and the
  user-scoped-path note were both kept.
- **Why:** User-directed team-wide redesign ("I will migrate all agents to write their learnings
  to the graph like graph-dba"), reversing yesterday's file-based Learning-capture dedup (entry
  below) — the user determined the whole team should follow `graph-dba`'s existing graph-based
  capture pattern instead of the file-based inbox convention.
- **Plan items:** —

## 2026-08-19 — Learning-capture paragraph de-duplicated against the inbox's own header
- **What:** Trimmed the "Learning capture" paragraph: dropped "(fact, evidence, suggested home; format in the file header)" and "The inbox is raw capture — the team maintainer verifies and promotes entries" — both already stated verbatim in `kaizen/inbox.md`'s own header template (agent-maintenance skill §5), which the agent necessarily opens to append. Kept everything devops-specific: the discipline fact-kind clause, the user-scoped path note, the "a fact about *a project* belongs in that project's docs" distinction, and "never edit your own agent definition" (no write-guard clause — devops has no doc-scoped write guard). Behavior unchanged.
- **Why:** User-directed prompt-verbosity reduction, item 1 of the parked diagnosis (`cobb/kaizen/plan.md`) — the mechanics were literally duplicated (prompt + inbox header say the same thing), not just similar boilerplate; pointing at the file's own header removes the duplication without losing information, since the agent reads that file to act anyway.
- **Plan items:** —

## 2026-08-11 — Inbox distillation: 13 entries — new `ops-quirks.md` knowledge base (9 entries), 2 to `skills/joern-cpg/SKILL.md`, 1 folded into `claude/cobb/TESTING.md`, 1 discarded as already covered

- **What:** `cobb` processed all 13 entries in `devops/kaizen/inbox.md` (§5). (A prior version of
  this entry's header said "9 entries" — undercounted by 4, though every entry was in fact already
  described in the prose below; caught by `analyst`'s review, M-1 in
  `docs/reviews/kaizen-distillation-2026-08.md`.)
- **Promoted:** new on-demand knowledge base `claude/devops/ops-quirks.md`, pointed to from
  `devops.md`'s "Core expertise" header, carrying 7 written entries (9 raw inbox facts — the
  `.mcp.json` verification pair and the `CreatedSince`/image-ID-verification pair are each
  bundled into one written entry): `.mcp.json`/`claude mcp list`
  verification, `docker run` stdout-cleanliness, BuildKit's registry round trip for `FROM`
  metadata despite a full cache hit, `SIGTERM` being ignored by a bare-interpreter PID 1, build
  resumability after an interrupted `docker build`, `docker run -e VAR` deleting (not
  falling through to) an image's `ENV` default, and `set -euo pipefail` turning a legitimate
  early-exiting pipe consumer's SIGPIPE into a silent kill or a false "producer failed" — plus the
  `docker image ls` `CreatedSince` staleness-illusion trap, filed in the same entry as the image-ID
  verification rule it motivates. One more entry — the stdin-EOF stdio-MCP response-loss race —
  was folded into `claude/cobb/TESTING.md` instead (a testing-technique fact, not an ops fact).
- **Also promoted (Joern-specific, not Docker):** `pysrc2cpg` ships with no cold-start download,
  and a release's `.sha512` sidecar carries a build-relative path → `skills/joern-cpg/SKILL.md`
  Gotchas.
- **Discarded:** `joern-parse --version` throwing a stack trace — the skill already tells readers
  to use `joern --version` instead (line 18), so the negative case needed no separate callout.
- **Verified:** `bash claude/scripts/audit-team.sh` clean.
- **Docs touched:** `claude/devops/{devops.md,ops-quirks.md,kaizen/{history,inbox}.md}` ·
  `skills/joern-cpg/SKILL.md` · `claude/cobb/TESTING.md`.

## 2026-08-09 — Learnings-inbox entry promoted: `.mcp.json` approval scoping (C-319, cobb)
- **What:** The 2026-07-25 inbox entry "Claude Code MCP: `.mcp.json` discovery walks up to the
  repo root, but project-approval scope is keyed on the session's cwd" was verified (re-checked
  `~/.claude.json`'s `projects` map: still exactly one entry for this repo, none for
  `falkor-chat/`) and promoted into `skills/agent-standards/claude-code.md` §MCP → "Scopes,
  precedence, and the approval gate", citing this inbox entry's original evidence directly rather
  than re-deriving it. Entry removed from `kaizen/inbox.md`.
- **Why:** Backlog item C-319 asked for this durable fact to move from the inbox into the
  standards doc, matching the style/detail level of the doc's other observed-behavior bullets
  (e.g. the Lifecycle section's containerized-stdio-server note). Distillation performed by
  `cobb` per agent-maintenance skill §5.
- **Plan items:** none.

## 2026-07-31 — Boundary note: `tico` may hand off demo-environment lifecycle requests
- **What:** Added one bullet to Boundaries & handoffs: `tico` (stakeholder-facing, all three of its modes) may hand devops a demo-environment bring-up/cleanup request mid-conversation — a stakeholder wants to see a feature live or verify a manual's walkthrough. Framed explicitly as a plain lifecycle op: orient, boot/tear down what's asked, non-destructive by default, this agent's existing destructive-ops gate (hook + prompt-level judgment) applies exactly as it would to any other caller. No new capability, no frontmatter/tool/hook change — devops already does exactly this kind of work; the only thing new is who else may ask for it.
- **Why:** Reciprocal to the same-day `tico` change (`claude/tico/kaizen/history.md`, 2026-07-31): tico can now offer a live demo and delegates the actual bring-up/cleanup to devops via `Agent`. devops's own prompt needed the matching boundary note so the handoff isn't one-sided — tico owns *what* gets shown, devops owns *whether the environment is up*, and devops doesn't take instructions from tico about what to explain or document (the reverse boundary, made explicit).
- **Plan items:** none new here — the e2e verification is tracked on tico's side (K-006, `claude/tico/kaizen/plan.md`), since tico is the one initiating the delegation.

## 2026-07-27 — Unpinned from `model: opus` (team-wide)
- **What:** Removed the `model: opus` frontmatter line. The field is now absent, so the agent runs on Claude Code's default — `model` **defaults to `inherit`** (re-verified 2026-07-27 against `code.claude.com/docs/en/sub-agents`), i.e. the model the session/system default selects. No other frontmatter or body change.
- **Why:** User no longer wants the team locked to Opus. Model choice belongs at the session level (one decision, changeable with `/model`), not duplicated across 13 frontmatter files where it silently overrides whatever the user picked.
- **Plan items:** —

## 2026-07-24 — Description slimmed further (second team-wide token-cost pass)
- **What:** Frontmatter `description` compressed 654 → 572 chars (-12%): tightened phrasing, dropped restated detail, kept every routing/boundary clause. `claude/scripts/audit-team.sh` boundary-pair symmetry (devops↔graph-dba) re-verified green. No body/catalog change.
- **Why:** All 13 agents' descriptions are auto-injected into every session and subagent spawn; the roster grew to 13 (graph-dba, joern added) since the first pass on 2026-07-11, and per-agent `/context` output showed room to cut further. User-requested via a `/context` token audit.
- **Plan items:** none.

## 2026-07-24 — Frontmatter: `permissionMode: acceptEdits`
- **What:** Added `permissionMode: acceptEdits` to the frontmatter, matching the same-day change across the team (`coder`, `tdd-engineer`, `frontend-engineer`, `architect`, `qa-engineer`, `analyst`). File-edit/write approvals are session-scoped in Claude Code (unlike Bash approvals, which persist permanently per repo+command), so users otherwise have to re-grant write permission every session even with a global `Edit`/`Write` allow rule in `~/.claude/settings.json`.
- **Why:** Verified against current Claude Code docs (`hooks-guide.md` "Hooks and permission modes") that this doesn't weaken `devops`'s own guard: its `guard-destructive-ops.sh` hook matches Bash command patterns (volume wipes, `docker rm -f`, etc.), unrelated to `acceptEdits` (which only covers Edit/Write and common filesystem commands) — and `PreToolUse` hooks fire before any permission-mode check regardless, so a hook `"ask"` decision would survive even if the two overlapped.
- **Plan items:** none.

## 2026-07-12 — Learning-capture loop: kaizen inbox + closing protocol
- **What:** Added `kaizen/inbox.md` (append-only learnings inbox, seeded empty) and a "Learning capture" closing-protocol section to the prompt: durable, non-obvious environment facts discovered during runs are appended as dated, evidence-backed inbox entries; the agent never promotes its own entries.
- **Why:** Team-wide self-improvement loop (agent-maintenance skill §5, added the same day): capture is cheap and unreviewed during runs, promotion is curated — cobb periodically verifies each entry and routes it to the prompt, an on-demand knowledge base, or project docs. Requested by the user.
- **Plan items:** none.

## 2026-07-11 — Destructive-ops guard refactored to a shared core (no behavior change)
- **What:** `devops/hooks/guard-destructive-ops.sh` became a thin wrapper (mirroring the doc-guard wrappers) over the new shared core `claude/scripts/guard-destructive-ops.sh`, which takes the agent name for its escalation message; the matching logic is byte-identical. The core is now also wired into `graph-dba` and `qa-engineer` (cobb K-011 — they run against the same shared live FalkorDB). Wrapper + core verified: `docker volume rm` and `GRAPH.DELETE` escalate, read-only commands pass through.
- **Why:** Team-coherence certification (2026-07-11) found the destructive-ops gate protected the shared datastore only when devops was the actor; sharing the core follows the guard-doc-writes consolidation precedent.
- **Plan items:** none (cobb K-011).

## 2026-07-11 — Description slimmed (team-wide token-cost pass)
- **What:** Frontmatter `description` compressed from 1359 to 652 chars: capability lists tightened, reciprocal boundary prose reduced to short route-away clauses that still name the counterpart agents (audit check 6 boundary symmetry preserved — full pass green), and "how I work" detail dropped from the description since the prompt body already carries it. Routing semantics unchanged; no body/catalog changes needed.
- **Why:** All 12 agents' descriptions are auto-injected into every session and into every subagent spawn that carries the `Agent` tool; team-wide they cost 12,609 chars (~3.1K tokens) per injection. The pass cut them to 7,036 chars (~44%), saving ≈1,400 tokens per session/spawn with the same routing contract.
- **Plan items:** none.

## 2026-07-11 — Orientation example refreshed after start-script consolidation
- **What:** the infra-brief example in the prompt no longer describes "the two `start_falkordb.sh` scripts" (falkor-chat's named-volume variant vs. salesperson's ephemeral one, conflicting on host 6379) — `salesperson/start_falkordb.sh` is now a thin wrapper delegating to the canonical `falkor-chat/scripts/start_falkordb.sh`, so the example now states one container / one host port. No behavior change to the agent.
- **Why:** a repo redundancy audit (2026-07-11) consolidated the duplicated start scripts; the example's factual claim would otherwise have gone stale.
- **Plan items:** none.

## 2026-07-10 — Hook command made machine-independent (`$HOME` symlink path)
- **What:** the frontmatter `PreToolUse` hook command was rewired from the absolute repo path (`/home/<user>/prg/graphmind-ai-lab/claude/devops/hooks/guard-destructive-ops.sh`) to `$HOME/.claude/agents/devops/hooks/guard-destructive-ops.sh`, which resolves through the user-scope deployment symlink (`~/.claude/agents/devops` → the repo folder). Shell-form hook commands (no `args`) run via `sh -c`, so `$HOME` expands — verified 2026-07-10 against `code.claude.com/docs/en/hooks`. Resolution through the symlink confirmed (`test -x` passes).
- **Why:** the committed agent source leaked the user's personal home path into the repo; the symlink path is identical on any machine that follows the deployment convention (`~/.claude/agents/<name>` → `claude/<name>`), keeping the hook enforceable without machine-specific paths. (`${CLAUDE_PROJECT_DIR}` was rejected: the agents are user-scoped and must guard in any project, where the project dir isn't this repo.)
- **Plan items:** none.

## 2026-07-09 — FalkorDB image fact updated: edge → v4.18.11
- **What:** The grounding example in `devops.md` (and the devops rows in root `AGENTS.md` / `claude/AGENTS.md`) now cite the shared FalkorDB service as `falkordb/falkordb:v4.18.11` instead of `:edge`. The actual swap: both `start_falkordb.sh` scripts, `falkor-chat/compose.yaml`, and the CI service container pinned to `v4.18.11`; container recreated on the same `falkordb-data` volume (data intact), suites green (193/193 queries, 196 pytest).
- **Why:** Deployment pinned to the latest tagged release (user decision, 2026-07-09); the prompt's example must cite the real image or orientation drifts.
- **Plan items:** none.

## 2026-07-02 — K-001: harness-enforced destructive-op guard (PreToolUse hook)

- **What:** Added a **subagent-scoped `PreToolUse` hook** so the "approval-gate destructive/
  shared-state ops" guardrail is enforced by the harness, not just requested in the prompt. New
  script `devops/hooks/guard-destructive-ops.sh` returns `permissionDecision: "ask"` (escalates to
  the human with a permission dialog) for: `docker volume rm|prune`, `docker system prune`,
  `docker rm -f`/`--force`, `docker compose down -v|--volumes`, and Redis/FalkorDB `FLUSHALL`/
  `FLUSHDB`/`GRAPH.DELETE`. Wired via `hooks: PreToolUse → matcher: Bash` in `devops.md`
  frontmatter (scoped to this subagent only; auto-cleaned when it finishes). Added a note in the
  prompt's "guarded ops" principle that the hook is a backstop, not a substitute for judgment.
- **Why:** K-001. The guardrail was prompt-level (hopeful text); the mandate's own principle is
  "deterministic enforcement beats hope." User asked to implement it.
- **Verification (evidence-over-assertion):**
  - Verified the hook contract live (2026-07-02) against `code.claude.com/docs/en/hooks` (PreToolUse
    stdin `.tool_input.command`; JSON `hookSpecificOutput.permissionDecision` allows
    `allow|deny|ask|defer`) and subagent frontmatter `hooks:` schema against `/en/sub-agents`
    (supported, scoped to the subagent, `matcher` = tool name).
  - Tested the script over a 10-case matrix: all 6 destructive shapes → `ask`; all 4 safe ops
    (`docker build`, `ps`/`volume ls`, `compose up -d`, `logs -f`) → pass.
  - **Caught a real defect by testing:** `jq` is **not installed** on this WSL box (the doc examples
    assume it), so the first cut silently fell back to scanning the raw JSON, where end-anchored
    patterns (`-v$`, `FLUSHALL$`) failed because the token is followed by `"}}`. Fixed by (a) making
    extraction jq-optional (jq → python3 → raw payload) and (b) using non-alphanumeric token
    boundaries so patterns match on either a clean command or the raw payload.
- **Design choices:** `ask` (not hard `deny`) — matches "approval-gated," keeps the human in the
  loop rather than making the agent give up. Absolute script path in frontmatter because a subagent's
  cwd is the *target project*, not the agent's home — a relative path wouldn't resolve cross-project.
- **Portability caveat (logged):** the absolute path is machine-specific (same as the deploy
  symlink); re-point it on a new machine. `jq` optional but `python3` gives the cleanest extraction.
- **Plan items:** K-001 (done → moved out of the active table).

## 2026-07-02 — made project-agnostic (orient-first)

- **What:** Reworked the agent from a graphmind-ai-lab-specific prompt into a **portable, any-project**
  agent. Replaced the hard-coded "This repo's infra reality" section with an **"Orient yourself in
  the project first"** discipline: read the project's README / `AGENTS.md` / `CLAUDE.md` / `docs/` /
  infra & manifest files + confirm live state, form an *infra brief*, then act. The graphmind-ai-lab
  FalkorDB details are now a clearly-labeled **example** of what orientation yields, not baked-in
  truth. Genericized deps (cross-ecosystem, not Python-only), CI (any CI system), the shared-service
  guardrail (any datastore; FalkorDB as this repo's instance), and the DBA handoff (project's DBA /
  graph-dba here). Rewrote the `description` accordingly. Updated all three catalogs
  (`claude/README.md`, `claude/AGENTS.md`, root `AGENTS.md`) to describe the portable, user-scoped agent.
- **Why:** User will use this agent across **other projects**, and stressed it must read the project's
  README and docs to understand context. As authored it was over-fitted to this repo; since it's
  symlinked into **user scope** (`~/.claude/agents/`) it's already active in every project.
- **Key mechanism baked in:** a subagent auto-receives the `CLAUDE.md`/`AGENTS.md` memory hierarchy,
  but **README/`docs/` are NOT auto-loaded** — the prompt makes it actively `Read` them. (Per
  agent-standards `claude-code.md`, verified 2026-06-20.)

## 2026-07-02 — created

- **What:** Created the `devops` agent (`devops/devops.md`, `model: opus`) — a DevOps /
  platform-engineering persona owning environments, containerization, dependencies/config,
  automation, CI/CD, deployment, and observability for the monorepo. Seeded this kaizen pair and
  registered the agent in `claude/README.md`, `claude/AGENTS.md`, and the root `AGENTS.md`
  subagents table. Created the deployment symlink `~/.claude/agents/devops → claude/devops`.
- **Why:** User asked for "a devops persona, responsible for all our environments, containerization
  etc." No infra-focused agent existed (graph-dba covers the DB; coder/tdd-engineer the app code).
- **Design decisions (from user, via AskUserQuestion):**
  - **Name** = `devops` (role name, like `graph-dba`/`qa-engineer`) over a persona name.
  - **Autonomy** = *build + guarded ops*: freely authors/edits infra files and runs build/inspect
    commands; treats destructive/shared-state ops (volume wipes, `system prune`, touching the live
    shared FalkorDB) as approval-gated. Inherits all tools (no `tools:` allowlist) so the guardrail
    is prompt-level, not tool-level — see K-001.
  - **Scope** = *full DevOps remit* (containerization + dev-env + deps/secrets + CI/CD + deploy +
    observability), grounded in the repo's current Docker-only reality.
- **Grounding captured in the prompt:** the two competing `start_falkordb.sh` scripts
  (`falkordb/falkordb:edge`, ports 6379/3000, named container `falkordb-dev` + volume
  `falkordb-data` in falkor-chat vs. unnamed/ephemeral in salesperson; both bind 6379 so can't run
  together), Python ≥3.12, pyproject vs requirements split, and the greenfield gaps (no Compose, no
  CI, no Makefile, no app image builds).
