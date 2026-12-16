# Review: teco prompt split plan

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Item:** `GAL-F0053`

## Scope and verdict

Reviewed `claude/docs/plans/teco-prompt-split.md` (author `cobb`, status `active`, never approved or executed against) against its spike report `claude/docs/reviews/teco-split-skill-loading-spike.md`, both baseline files read via `git show 738e5ec8:claude/teco/teco.md` and `...coordination-techniques.md` (neither is modified in the working tree), `claude/teco/hooks/ensure-environment.sh` and `test-ensure-environment.sh`, root `REVIEW.md` and `AGENTS.md`, `claude/AGENTS.md`, the 10 teco main-session transcripts, `coordination-graph/` KB code, `claude/scripts/audit-team.sh`, and `~/.claude/skills`. Static review. I did not run the hook test suite (it needs Docker and a throwaway FalkorDB) and did not re-run the spike.

**Verdict: needs changes.** No blocker: nothing in the design is wrong or unsafe as written. But five majors change what the plan prescribes before an implementer can start (an uncited open plan edits the same files; the acceptance gate cannot detect the premise failing; several skills have no usable trigger; the measurement rule would misfire; the hook sentences miss the commonest case), and one more (deleting the KB file) has consumers the change set omits.

CPG: considered, not relevant — the artifacts are prompts, skills, a Bash hook and doc registries; no code-level call-graph question arose.

## Findings

### Major

**M1. An open feature's plan edits the same files and is not cited or sequenced** (root `REVIEW.md`: a plan that depends on behaviour an open feature changes must cite its plan).
Evidence: `docs/plans/agent-reading-cost.md` (`active`, v1.4), unit C1 (lines ~703-722; ledger row at line 529, owner `cobb`) adds three rules to `teco.md` (name sections and `--component` in briefs, leg attribution and `Cost` cells, escape recording), makes `ensure-environment.sh` bring up `start_team_docs.sh`, and edits `skills/README.md` and `claude/README.md`. `agent-reading/README.md` exists in the tree, `skills/team-doc-retrieval/` does not, so C1 has not landed. The split plan mentions none of this (grep of the plan for `agent-reading`: no hit).
Why it matters: two plans rewrite `teco.md`, the hook and its test matrix; the C1 rules have no T-row, and the plan's `Cost`-column text (T11, going to `teco-ledger`) is the same cell C1 changes. Whichever lands second reconciles by hand.
Fix: cite `docs/plans/agent-reading-cost.md` C1; state the order (recommend the split first, C1's three rules then written into the new resident text and `teco-ledger`, its hook change into the new test cells); name this as a same-file serialization.

**M2. The acceptance gate does not test the premise the design depends on.**
Evidence: §4's gate is `claude -p --agent teco "list the skills you can see"`, which proves a listing, not that a symlinked skill body loads or that `teco` invokes it at the event. The spike itself lists both as untested (spike "Verified vs assumed"), and its method names the skill in the prompt ("invoke `probe-token`"), so it tests tool availability, not description-driven discovery; first-order cells ran `claude -p` on `haiku`, not interactive `--agent teco`; one run per cell. Compaction persistence of an invoked skill is untested, and teco sessions are long (one of the 10 has 1,006 tool calls). Root `REVIEW.md` requires, for a harness-behaviour premise, a probe under the production invocation with a pass/fail route and a smoke that goes red if the premise is false.
The deployment step has already failed silently once: `~/.claude/skills` holds 7 symlinks (`agent-kb-retrieval`, `agent-maintenance`, `agent-standards`, `cpg-analysis`, `joern-cpg`, `python-web-quirks`, `work-items`) and **no `coordination-graph`**, though `skills/README.md` row 25 lists it and `teco.md` step 1 cites it. §4 says "the existing six"; `audit-team.sh` checks 5/14/15 but nothing about skill symlinks (grep of `symlink|skills/` in the script).
Fix: (a) add the symlink check to `audit-team.sh` as its own small round **before** the seven skills are authored, so it is red until the maintainer runs the `ln -s`; do not fold it into the skills' round, where its expected set would contain the new names from birth. (b) Replace the listing probe with a scripted scenario per skill, run first-order and as a delegated subagent, asserting in the transcript a `Skill` tool_use naming the skill and a tool_result carrying its first heading; run it once with one symlink removed as the negative control (expect no result). (c) State what happens on red (pointer moves earlier, or the rule goes back to resident text) before the techniques file is deleted.

**M3. Several skills lack a usable trigger; per-edit and per-dispatch rules sit behind a once-loaded skill.**
Evidence and fixes:
- *Dying-session checkpoint (K19/T35):* the rule fires when `teco` **writes** a checkpoint ("give every in-flight unit an explicit cold-start fallback"). Neither the `teco-delegate-recovery` description nor its step-4 pointer events name it ("a SendMessage will not resolve" is the aftermath, in the next session). Add the write-time event, or keep one resident sentence.
- *Sibling relay (K20) and misrouting (K23):* §3 placement notes assign them to recovery, but the description lists neither ("a resume/pause message conflicts with the ledger" covers K22 only). Add them to the description and the pointer's event list.
- *Ledger (T11):* "a ledger edit is done only when the mirror hook reports no failure; with no report, run `coordgraph sync <ledger>`" applies to every edit, and the plan moves all of it to `teco-ledger`, pointed only at the open-a-ledger sentence. In the transcripts ledger edits are Bash `python` writes (179) and `sed -i` (53) against 3 `Edit`/`Write` calls, so the §3 observable ("Write/Edit/sed") misses the dominant method. Keep that rule as one resident line and list python/heredoc writes in the trigger.
- *`ccg-impact-brief`:* the trigger "a unit that changes existing code" fires on every implementer and architect dispatch (140 and 21 in the baseline), but `ccg ask` ran 16 times: the rule only applies to ccg-covered systems, which the reader cannot tell before loading. Say "ccg-covered system (`cpg/ccg/system.yaml`)" in the description. T30 also holds "this check is centralized here and only here; a standalone specialist does not get it" — if the pointer is not followed, nobody checks CPG freshness; keep that sentence resident.
- *Three-way commit check:* the resident T69 "2 lines" must carry the method in one clause (baseline sha vs `HEAD` vs worktree, content not size), not only "mandatory with `cobb`", because the commit event recurs (see M4) and the method is only in the skill.
- *`teco-integration-verification`:* "a delivered unit that carries a figure" is nearly every unit; "about to contradict a delegate" is a mental state, not a tool call, so §11 cannot count it.
- *`teco-delegate-recovery` split:* I would not split on situation count (about 11 sections: K2, K13-K23 map to it). Fix the missing events above, and let the §11 rule split it if it under-fires.
Coverage probe (require it in the plan, rather than my list): for every section mapped to a skill, record its event and require that event to appear in the description **and** in the pointer's event list; a section with no event, or an event only in one of the two, fails. Mutate by deleting one event from either and expect the probe red.

**M4. The measurement protocol's decision rules would misfire on dense events.**
Evidence (my recount, deduped by tool-use id, 10 sessions): 615 Bash calls containing `git commit` (406 with it on the first line); 232 Bash ledger writes (`sed -i` 53, python 179). Skill content, once loaded, stays in context, so §11's "load rate = loads / events" is a few percent for `teco-integration-commit` and `teco-ledger` however well they work, and rule 4 ("under 50%: promote to resident") would fire for exactly the skills that work. Also, the clause-rate rule divides by all 423 dispatches although the clauses apply to subsets: of 140 implementer dispatches 136 carry a mutation clause and 106 the kill clause, against 66% and 67% overall, so a ±10-point rule on the whole denominator tracks dispatch mix. The fork-clause regex is not given (mine: 126; the plan: 127; kill: 286 vs the plan's 284).
Fix: define the unit as the coordination: "loaded before the first trigger event in this coordination" (yes/no), with the first-event position taken from the transcript; compute clause rates over the dispatch types the clause applies to; pin all three regexes in the plan.

**M5. Hook plan: the retry sentence misses the commonest case, one sentence has no host message, and the test plan does not pin what it claims.**
Evidence (`ensure-environment.sh`): the "FalkorDB … being started" messages (lines 193, 196) print only when `server_launch` is 0 (line 190). When FalkorDB and the server are both down (a cold start), only line 171 prints, with `$extra` = "FalkorDB was down too; the same script starts it first" (line 167). A "retry the failed query once" sentence added to 193/196 never reaches that case. "Bring-up failure" is not a message at all: the launch is detached and failure lands in the log (header lines 27-31); 193/196 already say "a failed bring-up is a devops blocker". The three sentences are absent today (grep for `retry|docker start|destructive|GRAPH.DELETE|docker rm|--reset|ccg-impact`: only line 294 "teco step 3" and the unrelated MCP-client "retry window"), so the plan's "already exists nowhere" check passes.
Test plan (`test-ensure-environment.sh`): `has` is a substring check on `$SM$AC` (line ~206) and the cells `curl=7 ping=refused`, `loading`, `hang` exist, so a positive cell per sentence is easy. But `--mutants` runs only three CPG mutants (MARKER_ORIGIN, SOURCE_DIRTY, GRAPH.LIST error); re-running it "with `--mutants`" proves nothing about the new text. The replaced "(teco step 3)" at line 294 has no pin anywhere in the test. The silent-when-healthy contract is pinned (cell `health=200 falkordb=pong` fails on any output) and new text confined to non-healthy branches keeps it.
Fix: put the retry sentence in `$extra` / line 171 as well as 193/196; drop "bring-up failure" or attach it to line 171's text; add one mutant per new or replaced sentence (a `sed` deleting it), each required red, plus a pin for the new CPG-stale wording. Do the hook edit after M1's decision, since C1 edits the same script.

**M6. Deleting `coordination-techniques.md` has consumers the change set omits, and an order that matters.**
Evidence (grep, whole repo, unfiltered):
- `coordination-graph/kb-files.txt` line 13 (the plan names it). `audit-team.sh` check 14 fails on "registered path missing on disk" and on mirror classes `orphan|unregistered|non-current` (lines ~434-460). `kbsync.py` deletes a section's documents only when a heading leaves a still-registered file (line ~623, `removed`); documents with no mapping are reported `orphan` by `kb-reconcile` (line ~744). So: empty or stub the file and `kb-sync` first, then remove the registry line and the file, then `kb-status`/audit 14 clean. This is read from code, not executed; §6 already says Phase 2 checks it, so make the order the plan's text.
- `claude/cobb/scripts/fixtures/kb-golden-45.json` lines 324-392: 5 of 45 golden pairs (C1-C5) have this file as `kb`, expected ids being its mirrored documents; `kb-claim-manifest.json` key `_teco_coordination_techniques`. Deleting turns 5 pairs dangling (or retires them: say which).
- `cpg/eval/dev/ac5-http.jsonl:1`, `ac5-scripts.jsonl:23` and `kit-manifest.json` name the file as an impacted consumer of `GET /health` and of the `query` tool (ground-truth items for the connected-code-graph evaluation, whose close-out is in flight). Deletion changes what a fresh ground-truth derivation returns; the ccg owner should know.
- `docs/plans/agent-reading-cost.md:86` (active) lists the file in a five-file rule set (also M1).
- The content also leaves the `search_documents`-searchable team KB for skills, which are not mirrored; §6 does not acknowledge the lost retrieval channel (it is a deliberate loss for the 7 skills' content, so state it).
Fix: add these to §10 as named owners or no-change rulings, with the order above.

### Minor

**m1. Word-count savings are overstated against the lines they name.** Recounted from `git show 738e5ec8:claude/teco/teco.md` (9,123 words, matches): the ccg + CPG bullets (lines 120-121) are 587 words, plan says 640; the pointer block (lines 26-36 plus the KB paragraph 38-40 that stays) is 119 + 38, plan says 210; the five "tail" bullets (lines 110, 111, 112, 115, 118) total 406 words including their rules, plan says 540 for their tails alone (the tails are about 150-200). Wholesale moves of the named blocks (ccg/CPG 587, pointer block 119, step-4 moved bullets 460, step-5 moved bullets 286, ledger lines 95-102 430, guardrail lines 179 + 185-187 240, close-condition 223, description 51) sum to about 2,400 before the resident pointer lines the plan adds (7 pointers plus step lines) and before the parts that stay resident (status words, mirror-hook line). Itemized sum 3,590 is arithmetically right, but its terms do not reconcile to the source text, so 5,500 +/- 300 is unlikely by the listed moves alone. The gate is "measured count" with no pass/fail number: state a ceiling (say 6,500) and what is cut beyond the listed items if it is missed.

**m2. "Every agent lists them" is wrong, and the cost is small.** Only agents with no `tools:` line hold `Skill`: `cobb`, `coder`, `devops`, `frontend-engineer`, `graph-dba`, `qa-engineer`, `tdd-engineer` (grep of every `claude/*/*.md`), plus default sessions and `general-purpose`; `analyst`, `architect`, `data-scientist`, `security-expert`, `tico` list an explicit `tools:` without it. The seven drafts total 263 words by my count (`teco-review-gates` is 53, over the "~45" cap); the 8 existing skill descriptions are 68-157 words each, so about +28%. Against a 143k-token dispatch floor this is negligible; accept it, but correct §13's "every agent's skill listing".

**m3. Mapping IDs are not anchored.** K1-K40 match the 40 `##` headings in order (counted: 40), so they can be checked. The 80 T-IDs have no line or heading anchor and cannot be mechanically compared with `teco.md`. Add `sha:line-range` per T row so Phase 2 can run the sentence-level coverage probe (below).

**m4. Doc conventions.** Header block correct. The open decisions are stated three times (§6, §12.6, §13) and the 67%/66% baseline twice (§1, §11); "Phase 0/1/2" is used but never defined in the plan (Phase 1 appears only in the spike). The spike is filed under `reviews/` but is a probe report with a different slug (`teco-split-skill-loading-spike`); acceptable, not worth a move. First version, so no growth-stops finding applies.

**m5. K1 residue.** "Graphs live in the named volume `falkordb-data` and survive a restart" is neither in the hook messages nor kept resident, and §5's "everything else is already printed" is therefore slightly wider than true. One clause in the line-200/193 messages covers it.

### Q4: baseline recomputed (my run, `python3 -I` over the 10 sessions with `agent-setting: teco`, deduped by tool-use id)

| Figure | Plan | Mine |
|---|---|---|
| tool calls | 2,919 | 2,919 (Bash 2,014; Agent 423; SendMessage 384) |
| `Agent` dispatches | 423 | 423; all carry `subagent_type` (3 are explicit `general-purpose`) |
| kill clause ("incrementally") | 284 / 67% | 286 / 67.6% |
| mutation clause ("mutat") | 280 / 66% | 280 / 66.2% |
| fork clause ("guessing wrong would change scope") | 127 / 30% | 126 / 29.8% |
| calls naming `coordination-techniques.md` | 2 | 2 (one Bash `sed -n 25p`, one `Agent` brief naming it; so one actual read) |
| `Skill` calls | n/a | 0 (teco has no `Skill` tool) |

The plan's figures reproduce within regex variance. The inference "resident text is followed, the pointer-only file is not" is supported only for the second half (1 read in 2,919 calls). The first half is a 2-in-3 rate for resident clauses, and the baseline has no control showing that an imperative pointer to a skill is followed better than the old descriptive "Full technique … in `<file>`" tails: that is the M2 smoke's job, not this baseline's.

### Q1: mapping completeness, both directions

Sampled about 16 sentences from `teco.md` and about 12 from the techniques file (by reading, not a scripted draw), each across different sections (seam citations, symbol-vs-line citations, haiku clause, REVIEW.md precedence, step-id namespace, unfiltered sweep inside one document, manuals split by claim, service-up untouchable, `.mcp.json` classifier incident, `&& test -s` backup check, content-not-size, and others): every one lands in a row. The grouped rows hide no unmapped section: K13-K19 is seven sections (placeholder, transient, abnormal termination, two surfaces, resume-vs-fresh, vanished edits, `agentId` scope), K24-K31 is eight, each has a destination; K17 has no T row but is covered by the group. Reverse direction: no skill description or hook sentence in the plan lacks a source. Residual gaps are M3's trigger holes and m5. The sentence-level coverage probe worth requiring in Phase 2: split both baselines into sentences by sha, require each to carry a destination (file plus anchor) or a listed drop, and mutate by deleting one sentence from a destination and expecting the check red; a row-ID table cannot catch a clause lost inside a "condensed" row (T68, T75).

## What's solid

- Mapping coverage is genuinely complete at section level, in both directions (Q1).
- The mechanism is the right shape: no `skills:` preload, `Skill` in `tools:`, an event-shaped description plus an imperative pointer at a named step, and every-run rules left resident (seven status words T12, explicit `subagent_type` T23, the verbatim fork clause T18, kill clause T20, two-gates T75). The baseline supports keeping `subagent_type` resident: 423 of 423 dispatches carry it.
- Spike conclusions are consistent with `skills/agent-standards/claude-code.md` lines 85-87 and 219-220 (preload and `skills`/`mcpServers` ignored outside the subagent path), and the table reads as claimed for availability.
- The §5 hook change is small, non-healthy-only, and the existing test already pins silence when healthy.
- Dropping the `kaizen_team` example and 11-of-29 figure is correct: that store is deleted (`claude/AGENTS.md`).

## Open questions

1. M1: does the split land before or after `agent-reading-cost` C1? (Recommendation: split first.)
2. M6: is losing the `search_documents` route for this content, and retiring or re-pointing golden pairs C1-C5, acceptable to the stakeholder? Does the ccg owner want the eval ground-truth items re-derived?
3. m1: what measured `teco.md` ceiling counts as a pass?

## Appendix: figures not in the body

Plan draft description word counts (my count): ledger 25, recovery 43, verification 37, review-gates 53, mutation 29, commit 40, ccg 36; total 263. Existing skill descriptions (regex over frontmatter, approximate): agent-kb-retrieval 155, agent-maintenance 122, agent-standards 68, coordination-graph 122, cpg-analysis 157, joern-cpg 89, python-web-quirks 116, work-items 102. `teco.md` lines over 700 chars today: 24 (the context-file smell bar). Not run: the hook test suite and `--mutants`; the spike.

## Pass 2

Re-gate of the in-place rewrite (skills dropped; hook-injected and pointer playbooks), against `claude/docs/reviews/teco-split-hook-injection-spike.md`, baseline `738e5ec8` (exists; `git cat-file -t` = commit). Static; the hook-doc precedence page could not be fetched this run (rate limit), so hook-decision precedence is unverified, not asserted. Not run: the hook test suites and `kb-status`/`kb-sync` (shared port).

**Verdict: needs changes.** No blocker. Four majors, all fixable in the plan text.

### Pass 1 dispositions

- **M1** fixed: §1 item 3 cites `docs/plans/agent-reading-cost.md`, orders the split first, adds a "no C-unit in flight" precondition. Rechecked: its ledger (`agent-reading-cost-coordination.md`, 18 lines) has no C rows, so the precondition holds today. Residue (N8).
- **M2** superseded and partly fixed: no skills, so no symlink gate. §10 now has a stdin smoke with negative control and a live probe per mode asserting the denial heading then the executed retry. Residue: N4, N7.
- **M3** partly fixed: misrouting, sibling relay, checkpoint sentence, mirror-hook line, "centralized here" sentence and the three-way clause are resident or pointer events; ccg applicability test moved into the playbook. Not fixed for the two no-event playbooks (N1).
- **M4** fixed: unit = coordination, subset rates, pinned regexes. Rechecked: my recount gives kill 284 (case-sensitive; 286 case-insensitive), 106/140 implementer; mutation 280, 136/140; fork 126, 73/140. All match §11.
- **M5** partly fixed: cold-start `$extra` placement, one mutant per sentence and a CPG pin are specified. The bring-up-failure claim is wrong (N6).
- **M6** partly fixed: C1-C5, manifest key, `agent-reading-cost.md:86`, a `cpg/eval` ruling (open) and the retained search route are all covered; the proposed order is contradicted by the code (N5).
- **m1** fixed (size reported, not gated). **m2** moot. **m3** fixed: T line ranges and K starts match the baseline (K heading lines recomputed: identical list). **m4** fixed: phases defined, open items once in §14. **m5** fixed: volume clause added in §6.

Stakeholder rulings: all four reflected (§1 items 1-4; `tools:` unchanged in §9.4; golden re-point in §7.2).

### New findings

**N1 (major). The two no-event playbooks take over rules that are resident today, against "reliability over size".** `integration-verification.md` (T45-T48, baseline lines 141-144) and `review-gates.md` (T49, T68-T70, lines 145, 185-187) are pointer-only; §12 gives them no resident statement, only the clause "before overriding a delegate, read the playbook". Baseline evidence on pointers: 1 real read of the old file in 2,919 calls across its pointer sites. §3's fallback for both is "n/a", Phase 3 tests hook events only, and §11 measures after the old text is gone. Fix: keep each rule's one-sentence statement resident (as today), with the playbook as depth; or find an event that precedes all step-5/gate work (the first `Agent` dispatch does; untested; the baseline text of the two is 4,779 and 5,096 characters, so they cannot share one 9,000-character message).

**N2 (major). The denial text says "reissue the same call unchanged", which defeats two playbooks.** `ccg-impact-brief` requires pasting a stamped answer into the brief, `mutation-testing` adds instructions to it, and `integration-commit` requires checks before the commit. An unchanged retry passes the hook (marker already set at denial) and skips the content. Fix: per-playbook retry wording ("revise the brief, then reissue" for `Agent`), and a Phase 3 cell that asserts the retried dispatch differs from the denied one.

**N3 (major). Same-turn parallel calls race the once-marker.** 81 assistant messages in the 10 sessions carry more than one `Agent` call (0 carry two commit calls). With a non-atomic marker, either every sibling is denied or the first is denied and the rest run without the text; neither is specified, and the `Agent` event (first dispatch) is where batches occur. Fix: atomic marker creation (`mkdir`), a stated sibling rule, and a two-parallel-dispatch cell; or keep `Agent` playbooks resident plus pointer.

**N4 (major). No cell for hook precedence.** §13.3 calls it untested, but §10 lists no cell. `guard-repo-writes` returns an explicit allow on in-repo `Write|Edit` and `guard-agent-dispatch` can return ask, on the same matchers the new wrapper uses (§9.4). Add a cell: playbook deny plus guard allow/ask on one call, asserting the deny reaches the model and the call does not run. Commit safety otherwise holds: a denied call never executes, a compound command has no first-run side effects, and no same-turn commit pair occurs in the data; I found no double- or lost-commit path. The classifier acts on commands, and the denial text is not a command.

**N5 (major). §7's order is contradicted by `kbsync.py`.** `Context.build` gives claim ownership to the first section carrying a hash (`owners.setdefault`), and `refusal` (lines ~341-350) refuses a section whose claim text equals another key's claim ("dedupe in the file"). So "every claim exists twice" holds only for reworded claims; verbatim-moved text is refused (non-zero `kb-sync`, new section unmirrored) until the old file is stripped. Step 2's golden run also executes while old and new near-duplicates coexist. Inferred from code, not executed. Fix: add, sync (expect `refused` for verbatim claims or reword), strip old, sync, then run the golden pairs, gating step 4 on that run. Consumers otherwise have owners: C1-C5 and the manifest key are cobb's script data; the three `cpg/eval` files are an open ruling (below).

**N6 (minor). "Bring-up failure" sentence is not where claimed.** §6 says it is attached to the server-start text, "already present at line ~175". Line 175 is the lock-held message; the first-launch message (line 171, the cold-start path) has no devops route, and after a failed launch the lock is free, so the next run reprints 171, never 175. Resident T8 covers it. Add the sentence to 171; put new sentences in `tell` only (`$extra` also feeds the user-facing `say`, line 170). The "retry once" and volume clauses belong in the `down)` arm of `$extra` (lines 166-169), which is empty otherwise.

**N7 (minor). Live probe is not safe or complete as written.** Scenarios "git commit" and a ledger write in the repo are real side effects, and `claude -p --agent teco` from the repo fires `ensure-environment.sh` (starts services). Use a scratch clone or a selector-matching dry command, and add a live leakage control (real teco, first-order, one delegate call). Also name "the real user-scope teco file" as a premise (spike caveat: not probed) and `SessionStart` matcher `clear` (spike tested `compact` only).

**N8 (minor). Smaller text fixes.** (a) §3 says the checkpoint's cold-start detail is "injected on the checkpoint's ledger write"; `ledger.md` is once-per-session, so that write is not the first. The resident sentence carries the rule; reword. (b) The five-file docs-only commit rule edit belongs to C4 ("commit-rule exception", `agent-reading-cost.md` §526-529), not C1: name the right owner. (c) The coverage probe needs a machine-readable selector table; its form is unspecified. (d) "40 selected events": say per playbook or global.

### Answers to the specific questions

1. Hook classes beyond the spike are labelled and have a red route (§2, §3 column 5, §10); the gaps are N7 (user-scope file, `clear`) and N4.
2. The `agent_type == teco` guard degrades safely (unset type means no text, covered by resident plus pointer); nested teco is keyed by `agent_id`; leakage is supported by spike cells L1/B-pt-inject (leak) and L3b/L4b (guard), one run each on haiku probe agents.
3. See N2-N4.
4. Sentence-level mapping: sampled fresh sentences (the 2026-09-18 incident, "belt-and-braces", the haiku figures clause, "hold shared file past two or three units", skeleton-first exception, `wi flush`); all land. T29-T32, K13-K20 and K24-K31 hide no clause. Every K1-K40 has a row. Weakness is delivery (N1), not mapping.
5. The stdin smoke asserts the script's output, not model receipt; the live probe asserts both; see N4, N7.
6. N6.
7. N5.
8. Sequencing and measurement: fixed. Growth-stops: no finding→resolution table, one sentence of replaced-design history in the header paragraph (minor), §13 restates the gate scope (acceptable).

### Stakeholder decisions still open

1. Accept deny-once friction (one retried call per playbook per session and per compaction), or pick a per-event fallback (now also: the parallel-dispatch rule, N3, and per-playbook retry wording, N2).
2. Ruling on the `cpg/eval` ground-truth files (`ac5-http.jsonl:1`, `ac5-scripts.jsonl:23`, `kit-manifest.json`): leave and note in the ccg ledger (the plan's recommendation), or re-derive.
3. The delegated-teco re-arm count (40) is a guess until measured.
4. New: whether the two no-event playbooks keep a resident statement (N1 recommendation) or go to a first-dispatch hook.

## Pass 3

Re-gate of the in-place revision (plan 4,406 words; spike report updated with a6 precedence and a7 parallel rows). Baseline `738e5ec8`. Static; not run: hook suites, `kb-sync`/`kb-status` (shared port), the live probes.

**Verdict: approve with suggestions.** No blocker. The plan is clean enough to put to the stakeholder now; the three majors below are text and cell changes for Phase 2/3, none alters the design's shape or the three open decisions' wording except decision 1 (friction), which gets lighter if A is taken.

### Pass 2 dispositions

- **N1** mostly fixed: §1.3 adds the ruling and §4 lists resident rules per group; T-rows are `R+P`. Residue in D.
- **N2** partly fixed: per-playbook retry wording is in §2 and §3 column 5. The hash loop bound is flawed (A).
- **N3** partly fixed: atomic `mkdir` and a 3 s sibling window are specified, with a stdin cell. Time proxy and concurrency are open (B).
- **N4** fixed and honestly labelled: §2 says docs plus substitute guards (spike a6) and §10 adds a real-script cell with a red route. Rechecked: `guard-repo-writes.sh` emits only `allow` (in-repo, `/tmp`) or `ask` (outside, `.git/`); `guard-agent-dispatch.sh` emits `ask` or nothing. Neither emits `deny`, so a mask is possible only if the docs' `deny > ask > allow` order is wrong, which the cell tests.
- **N5** fixed: re-read `Context.refusal` (kbsync.py ~341-350), `Context.build` ownership, and `sync_file`/`remove_section` (~607-645). The sync, strip, sync order is consistent with them: step 1 refuses verbatim claims, step 2 deletes the old documents, step 3 mirrors the rest. Owners and rulings: C1-C5 and the manifest key are §7.4 (cobb scripts), the three `cpg/eval` files are decision 2. Residue F.
- **N6** mostly fixed: lines ~171, 180, 182, 186, 193, 196, 200 are `tell` strings; the `say` lines (170, 174, 179, 185, 192, 195, 199) get nothing; first-launch 171 reprints after a failed launch (lock free), so "route to devops" there is reachable. Residue E.
- **N7** partly fixed: scratch clone, leakage control, `clear` and the user-scope file are named. The no-op claim holds (`ensure-environment.sh` lines 89-94 exit unless the project is under the script's own `REPO_DIR`). Not fixed: C.
- **N8** fixed: C4 owns the commit-rule retarget (agent-reading-cost plan lines 526-529 "commit-rule exception"; its lines ~82-90 list the five places); the checkpoint sentence is correctly resident; re-arm is per playbook (§2, §14.3); `selectors.tsv` is the single source for wrapper and probe (columns unspecified: minor).

### New findings

**A (major). The must-change hash check traps the common legitimate retry and passes wrong ones.** §2: identical retry denied again, a third passes. Baseline: 136 of 140 implementer briefs already carry a mutation clause, so for `mutation-testing` the correct response to the first denial is usually an identical retry, which costs two further denials; `ccg-impact-brief` applies to about 16 of ~161 code-changing dispatches (16 `ccg ask` runs) so the other ~90% change the brief only to add a `CPG:` line. Conversely any edit (even the `description` field) passes, and the marker holds one hash, so an unrevised parallel sibling with a different input passes. Fix: replace "hash differs" by a content predicate over the brief (mutation: matches `mutat`; ccg/CPG: matches `snapshotId`, `ccg unavailable` or `CPG:`), deny while it fails, cap at three attempts, fail-open. The predicate can both pass and fail; add a mutant per predicate.

**B (major). The sibling rule is a time proxy and its concurrency premise is unnamed.** A fast model's genuine retry can land inside 3 s of the denial and be denied as a sibling (one wasted round trip, no unsafety); the stdin cell tests only a retry past 3 s. Spike a7 says hooks ran sequentially and concurrency "is not guaranteed", but §10 does not name it as a premise or give a concurrent cell (a stdin cell fed sequentially cannot exercise `mkdir` races). With concurrent hooks the loser can read the winner's stamp before it is written. Fix: treat "marker directory exists, stamp absent" as sibling; discriminate retry from sibling by whether the denied `tool_use_id` already has a result in `transcript_path` (observable, testable) or keep the window with a cell for a sub-3 s retry; add a cell launching two hook processes concurrently (`&`, `wait`) and name concurrent execution as a Phase 3 premise with the red route.

**C (major). The "scratch clone" live probe mutates shared state.** A clone carries the tracked `.claude/settings.json`, whose `PostToolUse`/`PostToolUseFailure` hook (`${CLAUDE_PROJECT_DIR}/coordination-graph/hooks/post-tool-sync.sh`, `Write|Edit|Bash`, literal shared confirm key per its header) mirrors a clone's ledger edit into the shared `coordination` graph. §10 says commit and ledger scenarios "mutate only the clone". Fix: run the probe with `COORDGRAPH_HOOK_DISABLED=1` in the environment (the script's documented kill switch) or in a `git init` directory without `.claude/`; the clone's `allow` rules are otherwise a useful precedence control, so prefer the first.

**D (minor). §4 still omits resident clauses of the baseline, and §12 claims two that do not exist.** Baseline line 125 (resident today): diff the tree on abnormal termination; ask whether artifact and record agree; re-dispatch with a state-recovery brief only on non-resolution; §4's "In flight" keeps only "resume by `SendMessage` first". Line 112's "routing is the gate's least trustworthy opinion", line 104's "blocker as a premise question" and "failure mode in its likeliest form" are not in §4. §12 T49 says the growth-stops sentence is "also R in curation": baseline curation (lines 154-165) has none (only line 145 carries it), and §4 does not list it; §12 K37-K40 says the classifier rule "has one resident sentence", absent from §4. Fix: add the clauses to §4 or correct the rows; the Phase 3 sentence-level check will catch the rest.

**E (minor). The `docker start falkordb-dev` sentence is on the wrong messages.** §6 puts it on 180, 182, 186, 200 (non-200, timeout, "could not be confirmed"); the case where a model reaches for `docker start` is FalkorDB down or being started (171, 193, 196). Put it there too; the retry-the-query sentence at 171 also prints when only the server was down (harmless).

**F (minor). KB gate needs a baseline and a rollback.** §7.4's "prior pass level" is never measured: add a step 0 golden run before step 1. Step 2 removes the old documents before the step 4 gate; state the rollback (restore the file from git, `kb-sync`). The combined `ccg` + `mutation` denial is estimated at about 7,700 characters from baseline text (3,889 + 3,840); make the audit check the sum for pairs delivered together, not only each file at 9,000.

### Mapping, both ways, and growth-stops

Fresh baseline sentences (lines 100, 117, 121, 123, 134, 140, 146, 156, 162-163, 178, 180, 184; K2, K12, K25-K28, K36): all land except those in D. Row ranges and K starts match the baseline. Every K1-K40 has a row; T29-T32, K13-K20 and K24-K31 hide no unmapped clause beyond D. No every-run rule is left with only a pointer, apart from D's items. Playbook sizes (baseline text, characters): commit 3,489, ledger about 5,150, recovery about 5,950, verification 4,779, review-gates 5,096: each under 9,000.
Growth-stops: +408 words (3,998 to 4,406). §4 (493 words) and the §2 mechanics are new scope (ruling 3, N2/N3, `selectors.tsv`); §13 (195 words) is accretion: a reviewer's checklist that restates §10 and the gate brief, with no design content. Delete it. No finding-resolution table or history paragraph; §14 holds the decisions once; header block and phase list are correct; counts in §3 and §11 repeat the spike's (one fact, two homes: cite instead).
Sequence against `docs/plans/agent-reading-cost.md`: consistent (§1.4; its ledger has no C rows today).

### Open stakeholder decisions

1. Deny-once friction (and, if A is taken, one denial instead of up to three for must-change classes); recommendation in §14: accept for `git commit`, ledger and `Agent`, `SendMessage` last.
2. `cpg/eval` ground-truth files: leave and note in the ccg ledger (recommended), or re-derive.
3. Delegated-teco re-arm count N per playbook (guess 40).

### Phase 3 only (unverified now)

The real user-scope `teco` hook firing; deny-once on `Agent`, `SendMessage`, `Edit`/`Write`; `SessionStart` matcher `clear`; precedence with the real guard scripts and the repo's blanket `allow` rules; concurrent hook execution; the model's retry on the real teco model; a delegated teco's re-arm; pointer-following (measured in Phase 4 only); behaviour on releases after 2.1.348.

## Pass 4

Confirming gate of the in-place revision (plan 4,435 words, `wc -w`). Static; nothing run.

**Verdict: approve with suggestions.** No blocker. One major (N1) and three minors remain, all one-sentence text fixes; none touches the stakeholder decisions.

### Pass 3 dispositions

- **A** partly fixed: §2 "Content predicate" replaces the hash check; a brief that already carries the clause passes with no denial, so the common identical retry is no longer trapped. Residue N2.
- **B** partly fixed: §2 decides retry versus sibling by a result for the denied `tool_use_id` in `transcript_path`, reads an unstamped marker directory as sibling, and names concurrency and transcript timing as Phase 3 premises with a red route. The runtime fallback for an unflushed or unreadable transcript is missing (N1).
- **C** fixed: §10 runs the live probe with `COORDGRAPH_HOOK_DISABLED=1` and says why (checked against the hook script's header kill switch).
- **D** fixed: §4 now carries the line-125 clauses (state-recovery brief, tree diff, two-surfaces), blocker-as-premise, likeliest failure form, routing-as-least-trustworthy, the growth-stops re-gate sentence and the classifier sentence; §12 T49 and K37-K40 now point to §4.
- **E** fixed: `docker start falkordb-dev` is at the first-launch message, at 193/196 and at 180/182/186/200 (§6).
- **F** fixed: step 0 baseline run, rollback after step 2, and the combined-pair size in the audit check (§7, §9.6).
- **G** fixed: §13 is now 28 words (the re-arm guess only); the reviewer checklist and the stakeholder section are gone.
- **H** fixed: §3 and §11 cite the spike's selector counts instead of restating them.

### Growth (+29 words, 4,406 to 4,435)

Section counts: §1 214 to 286 (decisions folded in), §2 523 to 587 and §4 493 to 593 (new mechanism and the resident clauses ruling 3 requires), against the removed checklist and stakeholder section (about 350 words). The growth is new scope; I found no restated history, finding table or duplicated fact beyond N4. §1.4 records the decisions as accepted: deny-once for commit, ledger and `Agent`, `SendMessage` last and decided per event; `cpg/eval` files left, with a note in the ccg ledger. Both match what you asked me to check; whether they are the stakeholder's own rulings I cannot see from the plan.

### New findings

**N1 (major). The loop bound does not cover a retry misread as a sibling.** The 3-attempt cap is written only in the content-predicate paragraph. For `integration-commit`, `ledger` and `delegate-recovery`, a call is a retry only if the denied `tool_use_id` has a result in `transcript_path`; otherwise "a same-turn sibling ... denied too". If the transcript is not yet flushed, unreadable, or `transcript_path` is absent, a genuine retry is denied as a sibling again, with no stated limit: the commit could be denied until the model gives up. §2's red route ("fall back to the 3-attempt cap alone") only exists for predicate classes. Fix: one rule for all classes: at most 3 denials per marker, and a missing, unreadable or lagging transcript counts as "retry" (fail-open); add a stdin cell (no `transcript_path`; result not yet written) and a mutant that removes the cap.

**N2 (minor). Predicate semantics are open.** (a) The `CPG:` alternative passes any brief that merely contains the string, including one for a `ccg`-covered system that lacks a stamp; use the resident forms (`CPG: <graph>, built`, `no CPG found`) or `snapshotId`. (b) When the predicate already passes, no denial occurs and the playbook is never delivered (136 of 140 implementer briefs carry `mutat` today), which contradicts §2's "delivered the first time its event occurs"; say so, or deliver the text once on the first dispatch regardless. (c) State when the marker is stamped for these classes: if only on denial, every later non-conforming dispatch is re-evaluated and denied up to 3 times, which exceeds the "once per session" friction §1.4 accepts.

**N3 (minor). §1.4 describes the accepted friction more narrowly than the design.** "One retried call per playbook per session and per compaction" omits sibling denials for parallel dispatches and up to 3 predicate denials; name them so the acceptance covers what ships.

**N4 (nit).** §10 still has a cell "a retry faster than 3 s is not mistaken for a sibling" although §2 no longer has a 3 s window (reword to the transcript test); `selectors.tsv` columns remain unspecified.

### Still Phase-3-only unverified

The real user-scope `teco` hook firing; deny-once on `Agent`, `SendMessage` and `Edit`/`Write`; `SessionStart` matcher `clear`; precedence with the real guard scripts; concurrent hook execution; transcript flush timing; the model's retry on the real teco model; a delegated teco's re-arm (N = 40, §13); pointer-following (Phase 4 only); releases after 2.1.348.

## Pass 5

Re-check of the in-place revision (plan 4,549 words, `wc -w`). Static; nothing run.

**Verdict: approve with suggestions.** No blocker. Two minors (M-a, M-b) and one nit are spec contradictions or omissions to fix in text before Phase 2; the plan can go to the stakeholder as is.

### Pass 4 dispositions

- **N1** partly fixed: §2 "One loop bound for every class" gives one cap (3 denials per marker, then pass) for all classes, and a missing `transcript_path` or an unreadable transcript fails open; §9.1 adds a cap mutant. Not fixed for "not-yet-flushed" (M-a).
- **N2** fixed: (a) the predicate forms are `snapshotId`, `ccg unavailable`, `CPG: <graph>, built`, `no CPG found`, and "the bare `CPG:` does not pass"; they match the resident formats in baseline `teco.md` line 121 (`CPG: <graph>, built <builtAt>, fresh` / `no CPG found`), so the stricter form accepts every legitimate brief; (b) the plan now says a conforming brief passes and the playbook is not delivered; (c) "stamped on the first denial (a conforming first dispatch stamps nothing)" is stated. Consequences in M-b and N5-note below.
- **N3** fixed: §1.4 now names sibling denials and up to 3 predicate denials.
- **N4** fixed: the §10 cell now reads "a retry whose result is already in the transcript is not mistaken for a sibling"; `selectors.tsv` columns are specified (`playbook`, `tool`, `matcher`, `event-label`, `predicate`).

### Finding E: which placement the plan has

The plan's §6 has `docker start falkordb-dev` is not a recovery path at **three** places: the first-launch message (~171), the being-started messages (~193/196), **and** the non-200/timeout/"could not be confirmed" row (~180, 182, 186, 200). cobb's report that it was removed from the last row is wrong; the row still carries it (together with the destructive-step routing). Baseline `ensure-environment.sh`: 171 (server launched; FalkorDB possibly down), 193/196 (FalkorDB down, launch started or lock held) and 200 (FalkorDB `notready`/`noprobe`: loading, hung, `redis-cli` missing) all concern FalkorDB not coming up, where `docker start` is tempting, so those four are right. Lines 180, 182 and 186 are server-side messages (the server answers non-200 while FalkorDB is up, or a curl failure), where FalkorDB's container is not the subject: the sentence there is noise. Right placement: the `docker start` sentence on 171, 193/196, 200; the destructive-step routing on 180, 182, 186, 200 (it applies to a failing server too). Minor edit to the §6 row.

### New findings

**M-a (minor, fix before Phase 2). The "not-yet-flushed passes" clause contradicts the sibling test.** §2 says a retry versus sibling is decided by whether the denied `tool_use_id` has a result in `transcript_path`, and (N1) that a "not-yet-flushed" transcript counts as retry and passes; §10 has both cells ("one without is a sibling" and "a result not yet written passes"). The hook's observation is identical in the two cases (denied id has no result), so a true same-turn sibling and a lagging retry cannot be told apart. Only a missing or unreadable transcript is detectable. Fix: drop "not-yet-flushed" and its cell; state that a lagging retry is bounded by the cap (at most 3 denials), or add a stamp-age fallback (a stamp older than N seconds counts as retry). Also, siblings spend the cap: in the transcripts parallel `Agent` batches number 65 of two calls, 14 of three and 3 of four, so a batch of 4 exhausts a cap of 3 on its own (first plus three siblings) and its last call passes unseen; count only non-sibling denials, or accept and say so.

**M-b (minor). §11's delivery metric now misfires for the predicate classes.** Item 1 counts "delivered before first event" as a hook denial carrying the heading, and rule 3 falls back below 80%. With §2's "a conforming brief passes and the playbook is not delivered" (136 of 140 implementer briefs carry `mutat`), `mutation-testing` scores a few percent by design and the rule would fire falsely. Fix: for the two predicate classes measure "brief conforming at dispatch" (the §11.2 clause rate) instead of denial presence.

**N5 (nit).** A combined `ccg-impact-brief` plus `mutation-testing` denial: say whether it counts toward both markers' caps. §9.1 lacks a mutant or cell for "missing `transcript_path` passes" (the §10 cell exists; add its mutant).

### Growth (+114 words, 4,435 to 4,549)

§2 grew 587 to 671 (+84), §1 +15, §10 +12, §9 +3. Most is new scope: the loop-bound rule, the predicate forms, the `selectors.tsv` column spec, the §1.4 friction wording. Accretion worth cutting (about 100 words, roughly offsetting the growth): §2's "Per-playbook retry wording" bullet (about 75 words) restates §3's "Denial instruction" column (one fact, two homes: keep the column, cite it); §2's "Fail-open and latency" figures (16 ms, 2 ms, the `if` rationale) and the "Deny-once, not `additionalContext`" and "Precedence" bullets restate spike rows a3/a4/a6/e2/e4 and could cite them in one clause.

### Phase-3-only unverified (unchanged)

The real user-scope `teco` hook firing; deny-once on `Agent`, `SendMessage`, `Edit`/`Write`; matcher `clear`; precedence with the real guard scripts; concurrent hook execution and transcript flush timing; the real model's retry; a delegated teco's re-arm (N = 40); pointer-following; releases after 2.1.348.

## Pass 6

Confirming check of the in-place revision (plan 4,538 words, `wc -w`). Static; nothing run.

**Verdict: approve with suggestions.** No blocker and no major. Three minor wording fixes remain; the plan can proceed to Phase 2 with them folded in.

### Pass 5 dispositions

- **M-a** fixed: §2 drops "not-yet-flushed passes" and says "a lagging retry is bounded by the cap"; §10 keeps "no `transcript_path` passes" and no longer has the contradicting cell; siblings spend the cap, stated.
- **M-b** fixed for `mutation-testing`: §11.1 measures "brief conforming at dispatch" for the two predicate classes. Residue (C below).
- **N5** fixed: "a combined `ccg`+`mutation` denial counts once toward each marker" (§2); §9.1 lists the mutant "a missing `transcript_path` passing".
- **docker start placement** fixed: §6 has it at ~171, ~193/196 and ~200 only; the 180/182/186 row carries "only the destructive-step routing"; ~200 carries the routing and the `docker start` sentence. Matches my Pass 5 placement.
- **Trim** fixed: §2's retry-wording bullet is folded into the deny-once bullet citing §3's "Denial instruction" column, and the column holds all five instructions (commit, ledger, ccg, mutation, recovery); latency and precedence now cite spike e2, e4, a6, which exist in the spike report. No dangling reference found except C.

### The `Agent` cap of 6

Coherent with the data: baseline parallel `Agent` batches are 65 of two, 14 of three, 3 of four (recounted in Pass 5); a batch of 4 spends 4 denials (first plus three siblings), leaving two for predicate retries. For the other classes 3 covers the largest observed batch (`SendMessage`: 42 of two, 5 of three, my recount; no parallel commit or ledger-write pairs). The cell "an `Agent` batch of 4 is handled within the cap" and the cap mutant exist.

### New findings (all minor)

**A. "Two predicate retries" counts denials, not rounds.** A revised batch of four that still fails a predicate costs four more denials, so a second round exhausts the cap after two calls and the other two pass unseen (accepted in §2, but the sentence implies two rounds). Reword as "two further denials", and make the §10 cell assert all four calls of the batch are denied once and the revised four pass; with that assertion a mutant setting the `Agent` cap to 3 turns it red (the current "handled within the cap" does not say what is asserted).

**B. "The cap" is two numbers.** §1.4 and §10 say "up to the cap"; §2 defines 3 and 6. Write "up to the cap (3; 6 for `Agent` classes)" once in §1.4 so the accepted friction is unambiguous; the §9.1 mutant list should name the `Agent` cap separately from the general one.

**C. §11.1's replacement metric points nowhere.** It says "the section-2 clause rate", but the clause rates are §11 item 2 (not §2), and item 2 defines kill, mutation and fork only. `mutation-testing` is covered (`mutat`, implementer subset); `ccg-impact-brief` has no conforming-at-dispatch rate (its predicate is `snapshotId`, `ccg unavailable`, `CPG: <graph>, built`, `no CPG found`). Add that regex to item 2 and fix the reference.

### Growth (+/-: 4,549 to 4,538, net -11)

The trim offset the additions; nothing left that I would cut.

### Phase-3-only unverified (unchanged)

The real user-scope `teco` hook firing; deny-once on `Agent`, `SendMessage`, `Edit`/`Write`; matcher `clear`; precedence with the real guard scripts; concurrent hook execution and transcript flush timing; the real model's retry; a delegated teco's re-arm (N = 40); pointer-following; releases after 2.1.348.

## Pass 7 (2026-12-16) — POC and test phase of the hook-injection spike

**Verdict: approve with suggestions.** The core mechanism is supported for the five tools, with the caveats below. Two plan wordings must change (F1, F2) and one premise (1b) is still open. Basis: I read the spike section and the POC (`spike3/poc/inject.py`, 76 lines), and re-read its logs (`log/cells*.jsonl`, `c2`, `c4`, `stdin.jsonl`) and debug traces (`out/A.dbg`, `B.dbg`, `t1.dbg`). I did not re-run the live model rows (those need the model and the scratch project).

**Support per row (what the evidence shows, not what is called "confirmed"):**
- Deny-once and precedence: `out/B.dbg` shows PreToolUse deny decisions on Bash, Agent and SendMessage; `A.dbg` on Write. `A.dbg` also shows the real `guard-repo-writes` returning `allow` on Write and Edit. In the same traces the hook's deny comes first and the call is held. Supported (3a). Both runs use the `--agents` source, not the real file.
- 3b is weaker than "confirmed". It shows only that deny precedes an `ask` in `-p`, where nobody can answer an `ask`. It does not show that an interactive `ask` is masked. The plan's precedence line (deny > defer > ask > allow) still holds from the docs, but this row is not its proof.
- Row 4: `log/stdin.jsonl` shows `clear` and `compact` fire in headless `-p --resume` only, each followed by a `resume`. Interactive `/clear` and `/compact` were not run. The matcher `compact|clear` is right.
- Sibling detection (rows 5/6): `c2.jsonl` and `c4.jsonl` agree with the report (2 and 4 same-instant calls: one `deny-first`, rest `deny-sibling`, `has_result` false). `cells3.jsonl` is a stdin race of 4 calls at ~1 ms, with one `mkdir` winner and three `pass-retry` rows. That is the POC's rule for a non-predicate class, where it applies. Note that `inject.py` treats an unreadable transcript as "retry" (pass). That contradicts the plan, which says "fail open" only for the transcript case; it is the same result, but write it down.
- Real model retries (row 7): single runs on one model. No evidence for other models.
- Row 8: N=5 stdin only; N=40 uncalibrated (plan §13).

**F1 — plan wording must change (major).** `inject.py` prints, for every class, "delivered once; the next call of this kind will not be held". For a predicate class (`ccg-impact-brief`, `mutation-testing`) that sentence is false: a call without the token is denied again, up to the cap (3 denials in a row observed). Changes:
1. §2 "Deny-once" and §1.4: state that a predicate class is held until the brief contains a conforming token or the cap is reached; "once" holds only for the non-predicate classes (`integration-commit`, `ledger`, `delegate-recovery`).
2. §3 "Denial instruction" column: for a predicate class the denial text names the exact accepted tokens (`snapshotId`; `ccg unavailable: <reason>`; `CPG: <graph>, built <date>`; `no CPG found`; for mutation `mutat`) and says the call is held until one is present. Also say a token is a statement of fact: write `ccg unavailable` only if the answer was not obtained. F1 showed the model satisfied the regex with a false statement, so the predicate is a gate on shape, not on truth.
3. Any other class with the flaw: none has a predicate, so the "once" sentence holds. The remaining mismatches are fit, not wording: F3 (mutation clause on a non-code brief) and F4 (SendMessage hold on a no-fault resume). Keep them in §1.4 as accepted friction; F3 is cheap to cut by scoping the Agent predicate to briefs naming a code change.

**F2 — cap design (minor, change one rule).** Acceptable as friction, but not as written. In `c4.jsonl` the 4-batch records `denials` 1, 2, 3, 4 on both markers within one round: siblings spend the cap, so only 2 of 6 remain for real retries, which matches the observed three rounds. Make sibling denials not count toward the cap (count the first denial and predicate denials only), and give them a short text with no playbook, as the POC already does. Say in the plan whether the bound is rounds or denials (my Pass 6 findings A and B, still open). Add the mutant that would catch it: a 4-batch must reach pass in at most two rounds.

**Option for blocked item 1b.** Risk matters: this is the one premise that the real teco file honours a new `hooks:` entry, and the whole design depends on it. The `--agents` source and the existing real hooks (row 1a) make it likely, not proven. Recommendation: **(b), the user-scope probe agent `~/.claude/agents/pt-teco.md`**. It touches one new file, removable afterwards, under `~/.claude/agents/`; the stakeholder must approve that write. It tests the same source (user scope) and the same new-hook path, with a logging-only hook and the `agent_type` guard on its own name. **(a) as described has a defect**: `~/.claude/agents/teco` is a symlink to `/home/mauricio/prg/graphmind-ai-lab/claude/teco` (checked with `ls -la`), so a branch checkout, or an edit of `teco.md` there, changes the live agent for every concurrent session; a worktree copy is not loaded at all unless the probe is run with that agent definition as a project-scope file, which then tests a different source (project scope needs a trusted folder, per the spike). Use (a) only through a copy named differently, which is (b) again.

**Still unproven for Phase 2:** 1b above; interactive `/clear` and `/compact` re-arm; interactive `ask` under a deny; hook concurrency in a live batch beyond the 2- and 4-batch runs (the hooks ran at near-identical instants, but ordering is not guaranteed); a retry fired in the same instant as its late result (row 6); N=40 calibration; behaviour after releases past 2.1.350; other models' retry behaviour; Phase 4 pointer-following. Nothing here blocks the stakeholder decision on the wording changes; 1b blocks Phase 2 start only as the plan's own §10 live probe, which can run first.

## Pass 8 (2026-12-16) — final check before the design documents are committed

**Verdict: approve with suggestions.** One major (sibling denials are unbounded) and three minors, all plan wording or a test cell; none needs a redesign. Plan is 4,649 words (`wc -w`); it is untracked, so I could not diff it against the earlier fold and checked the trim by reading only.

**Dispositions (Pass 7):**
- F1 (predicate wording): fixed. Plan lines 29 and 36 limit "delivered once" to the three non-predicate classes and name the tokens; §3 rows `ccg-impact-brief` and `mutation-testing` carry "held until it contains …"; the anti-gaming sentence is present.
- F2 (siblings spend the cap): fixed in text. Line 32: 3 denials per marker, siblings do not count, short sibling text; mutants name "counting siblings toward the cap" and "a 4-batch needing three rounds"; the §10 cell has the 4-batch passing in round two. See M1, which this fix opened.
- F3 (mutation clause on non-code briefs): partly. The scope pattern (line 31) addresses it, but the measurement behind it is thinner than stated (below).
- Unreadable transcript: fixed, line 32 states "counts as retry and the call passes (fail-open)", matching the POC.
- Trim: no dangling reference found. Every `section N` cited exists (1.4, 1.5, 3-7, 9-13); the cap-6 wording is gone from the text (only `the cap` remains). I did not re-run the sentence-level mapping, so "no rule lost" rests on §12 being unchanged in shape, not on a fresh check.

**Row 1b: confirmed, with the stand-in stated honestly.** `pt1b/log.jsonl` has two lines: `PreToolUse` Bash `agent_type=pt-teco`, `agent_id` null; and the same hook firing for an Explore delegate with `agent_id` set. `ls -la ~/.claude/agents` shows no `pt-teco.md`, so the file is gone. The row says the real `teco.md` was not edited and that "the real file is assumed to behave alike", and §10 lists it as still to run. That is honest. Two limits: the log shows only Bash, no SessionStart entry or second event type from the new block, and the stand-in is not symlinked as the real `teco` is. Residual risk low. Stale text remains in the spike report: the "Plan sections this would change" paragraph says only 1b and `clear` remain, and the "Blocked item, exactly" section still says "Neither was done". Fix both before commit.

**Scope-pattern measurement (question 3).** I re-drew from the same 10 transcripts independently (script in my scratchpad `s8.py`): 450 `Agent` calls, 146 to `coder`/`tdd-engineer` (63 + 83), none to `frontend-engineer`. Counts match cobb's: 140 carry `mutat`, 0 of 140 fail the scope pattern, 5 of the other 6 match.
- Miss rate 0/143 is not circular as arithmetic (the pattern is independent of the `mutat` token), but the label is the weak part. Reading the 140 shows docs-only briefs inside the "code" set: `xJ16bD` ("Docs-only unit in `model-bench/`"), `sWgtDm` and `8vR2iL` (live-spec fix rounds on `falkor-chat/docs/SERVER.md`), `5ku6CL` (unit L6 of the live-specs plan), `N4MYNF` (llm-gateway documentation unit). They match only because the brief mentions `app.py`, `runner.py` and similar. So the true over-match is not 2 of 3: of roughly 8 no-code briefs I can name (3 of the 6 plus about 5 in the 140), nearly all match. Path-only matches are 26 of 140, the largest class.
- Which error matters: a missed code brief loses the mutation instruction on a unit whose tests are the safety net; a held no-code brief costs one retry (and the model can write "no mutation testing, docs only", which contains `mutat` and passes). Wide is the right direction, and the cost is acceptable at 1 in about 12 implementer briefs.
- "Re-measure in Phase 4" is enough only if stated as a measure: report the share of `mutation-testing` denials where the model's retry says the unit is docs-only or non-code. Nothing in §11 captures that today. `frontend-engineer` has no baseline brief at all, so its code/no-code split is unmeasured; the text should say so.
- Three of the six no-`mutat` briefs are genuine code briefs that lacked the clause in the baseline (`PnDwwt`, `TVdgYu`, `ohMxkv`); the predicate would have held all three. That is the best evidence for the check.

**New findings:**
- **M1 (major): sibling denials are unbounded, and the plan names the wrong bound.** Line 32 says siblings do not count toward the cap; line 34 says "Red route for concurrency and transcript timing: the cap alone". Both cannot hold. If `transcript_path` exists but a retry's stamped `tool_use_id` is not found (flush lag, or a result format the match does not recognise), every later call reads as a sibling, is denied, and is never counted: an endless hold. The POC avoided this only because it counted siblings (`inject.py`: `deny-sibling` increments `denials`; `c4.jsonl` shows 1 to 4). Fix: a second, separate bound for sibling denials (for example 4 per marker, then the call passes), name it in line 32 and 34, and add a stdin mutant: a stamped id that never gets a result must pass within the bound.
- **m1:** line 28 lists five `selectors.tsv` columns, and line 31 adds a `scope` column "mutation row only". The column list, the coverage probe and the audit check (§9.6) must name six columns and the empty value for other rows.
- **m2:** the cue-only mutant needs a fixture: a code brief that matches only by file path. The §10 cell says "a code brief without `mutat` is held" without that. Also the 4-batch cell should state it is one call set naming both classes, since the combined denial is what makes the count 1 + 3.
- **m3:** line 12 still says "sibling denials and predicate denials up to the cap"; siblings are now outside the cap.

**Phase 2 blockers:** none, once M1 is folded. Still unproven (as §10 lists): real `teco.md` new-hook firing, interactive `/clear`, `/compact` and `ask` under deny, retry at the same instant as its result, N=40.

## Pass 9 (2026-12-16) — confirming check

**Verdict: approve with suggestions.** The design documents are ready to commit once the one test-cell gap below (m4) is closed. It is a one-line edit to §10, and nothing in it changes the design. Plan is 4,744 words (`wc -w`).

**Dispositions (Pass 8):**
- M1 (unbounded siblings): fixed. Line 32 now sets 4 sibling denials per marker, then the call passes; line 34 names "the two bounds alone" as the red route; a lagging retry is bounded by the sibling bound. Only the §10 cell is missing (m4).
- m1 (six columns): fixed, line 28 lists six columns including `scope` (`-` outside the mutation row). I did not re-read the §9.6 audit wording.
- m2 (cue-only fixture, 4-batch naming both classes): fixed, §9.1 gives the fixture and §10 has both cells.
- m3 (line 12): fixed, "each up to its bound".
- Scope-measurement statement: fixed, line 31 now says the 0/143 is a proxy-label result, names the docs-only briefs inside the 140, gives about 1 in 12 as the analyst estimate, notes `frontend-engineer` has no baseline, and §11 item 4 measures it.
- Spike stale texts: both fixed. Line 83 now says only the real-file new-hook firing, interactive `clear`/`compact`, `ask` under deny and the same-instant retry remain; line 87 says row 1b was resolved by option (b) and the real `teco.md` was still not edited.

**Two-bound mechanism (read against `inject.py` and plan lines 29-34):**
- Batch of 4: 1 counted plus 3 siblings is within both bounds; the revised four pass in round two. Batch of 5: 1 plus 4 siblings, still within bounds. Batch of 6 or more: the fifth sibling passes unrevised and unheld in round one. Coherent and fail-open, but the plan should say so; baseline max is 4, so it is cost-free in practice.
- Deny forever: no sequence found. Counted denials stop at 3 and sibling denials at 4 per marker, so any run of denials ends. A stamped id that never gets a result is a sibling every time, and ends at 4.
- Pass a call that should have been held: three ways, all accepted fail-open. After the 3 counted denials a predicate class stops checking for the rest of the session (until re-arm); the fifth and later siblings of a big batch; and an unreadable transcript. The first is the one to state in §1.4 (m5, wording only), since it means a later non-conforming dispatch in the same session is not held. §11 item 2's clause rates measure it.
- Not a hole: a conforming call is tested before any marker logic, so it passes even as a "sibling".

**New findings:**
- **m4 (minor, gate before Phase 2 tests are written):** §9.1 lists the mutants "the sibling bound" and "a stamped id that never gets a result", but no §10 cell kills them. A mutant needs a cell that fails when the mutation is made: the §10 list has "denied up to its cap" (kills the counted cap) and the 4-batch (kills siblings counted toward the cap and a three-round batch), but nothing exercises the sibling bound. Add one cell: a stamped id that never gets a result and 5 same-instant calls, where the first four are denied as siblings and the fifth passes. One cell then kills both mutants; a single mutant standing in for a missing cell is not enough on its own.
- **m5 (minor):** line 29 still says "(or the cap)"; it should say "the bounds". Add to §1.4 that a predicate class stops holding after its counted bound within a session.

**+95 words:** justified. They are new scope (the second bound, the measurement caveat, §11 item 4, two mutants and cells), not accretion; the scope sentence (line 31) could lose about 20 words (the named briefs) without harm, optional.

**Still unproven, as §10 lists:** real `teco.md` new-hook firing, interactive `/clear`, `/compact` and `ask` under deny, the same-instant retry, N=40.
