# teco prompt split: resident rules, hook-injected playbooks, pointer playbooks

> **Status:** active · **Owner:** `cobb` · **Tracks:** — · **Item:** `GAL-F0053` · **Extended by:** `claude/docs/plans/teco-prompt-split-ml.md`

Moves technique depth out of `claude/teco/teco.md` into playbooks delivered at the event that needs them, while every rule that is resident today keeps a resident statement. Evidence: `claude/docs/reviews/teco-split-hook-injection-spike.md` (hooks), `claude/docs/reviews/teco-split-skill-loading-spike.md` (no skills). Gate record: `claude/docs/reviews/teco-prompt-split.md`. Nothing in `teco.md`, hooks, KB registry or catalogs is edited yet.

## 1. Rulings and sequence

1. **Reliability over size.** `teco.md` size is reported, not gated.
2. **No skills.** No `Skill` tool, no `~/.claude/skills` entries, nothing in `skills/`.
3. **A rule resident today keeps a resident sentence.** A pointer is not a delivery mechanism (baseline: 1 real read of the old file in 2,919 calls). A playbook holds the technique; the resident sentence holds the rule. A playbook is moved to a hook only where a tool event exists.
4. **Accepted:** deny-once friction (one retried call per playbook per session and per compaction, plus sibling denials and predicate denials, each up to its bound; a predicate class stops holding after its counted bound within a session) for `git commit`, ledger writes and `Agent` dispatch; `SendMessage` comes last and is decided per event from the Phase 3 cells. The `cpg/eval` ground-truth files (`ac5-http.jsonl` line 1, `ac5-scripts.jsonl` line 23, `kit-manifest.json`) stay as they are; the ccg ledger gets a note that the cited path was dissolved.
5. **Order against `docs/plans/agent-reading-cost.md` (active, v1.4).** The split lands first; precondition for Phase 2: no unit C1-C4 in flight (read its ledger). Units C2 -> C4 -> C3 -> C1 are serial on `claude/AGENTS.md`; afterwards C1 writes its rules into the homes named here (section-naming rule into the resident brief block, `Cost`/leg attribution into `playbooks/ledger.md`, its `ensure-environment.sh` change with test cells). Unit C4 owns the docs-only commit-rule retarget (its lines ~82-90 name the old file five times); this plan does not edit it.
6. **Search route kept** (section 7).

Phases: 0 skill spike (done) · 0b hook spike (done) · 1 this plan and gate · 2 build (section 9) · 3 verification (section 10) · 4 measurement over three real coordinations (section 11). Open item: section 13.

## 2. Design

| Home | What | Delivery |
|---|---|---|
| Resident `teco.md` | Every-run and every-dispatch rules (section 4), at most 3 lines each, plus one pointer per playbook | Always loaded |
| Hook-injected playbook | A file in `claude/teco/playbooks/`, delivered the first time its tool event occurs, except a predicate-class dispatch whose brief already conforms (no denial, no delivery) | `PreToolUse` deny-once |
| Pointer playbook | Same files; no tool event to key on | Pointer at the step; the resident sentence carries the rule |

A technique has one home (the playbook); the resident sentence names the rule and cites it. A failing hook (fail-open, spike e1) degrades to resident plus pointer.

**Hook mechanics (`claude/scripts/inject-playbook.sh` core, thin wrapper `claude/teco/hooks/inject-playbook.sh`; selectors in `claude/teco/playbooks/selectors.tsv` (tab-separated columns `playbook`, `tool`, `matcher` (regex on the command, `file_path` or `subagent_type`), `event-label`, `predicate` (regex or `-`), `scope` (regex, mutation row only; `-` elsewhere): six columns), read by both the wrapper and the coverage probe).**
- **Deny-once, not `additionalContext`** (arrives after the event, spike a3-a4); the denial text ends with that playbook's instruction from section 3's "Denial instruction" column, never "reissue unchanged". "Delivered once" holds only for `integration-commit`, `ledger` and `delegate-recovery`; a predicate class is held until the brief contains an accepted token (or the bounds): its text names the tokens and says a token states a fact (`ccg unavailable` only if the answer was not obtained), not a way past the check.
- **Content predicate** (`ccg-impact-brief`, `mutation-testing`): a dispatch passes only when the brief matches the playbook's predicate: mutation `mutat` (case-insensitive), checked only when the brief names a code change (scope below); ccg/CPG `snapshotId`, `ccg unavailable`, `CPG: <graph>, built` or `no CPG found` (the bare string `CPG:` does not pass). A conforming brief passes with no denial and no delivery. The marker is stamped on the first denial (a conforming first dispatch stamps nothing), so a later non-conforming dispatch is judged under the same marker and cap.
- **Mutation scope** (`selectors.tsv` column `scope`): the predicate is checked only when the brief matches `\b(implement|refactor|fix(es)? (a |the )?(defect|bug)|failing (reproduction )?test|strict tdd|test-first|suite green|pytest|new (module|function|test))\b|\b[\w./-]+\.(py|ts|tsx|js|sh|sql|cypher|go|rs)\b` (case-insensitive); other briefs pass unheld. Wide on purpose: a held no-code brief costs one retry, a missed code brief skips the clause. Measured on the 146 baseline implementer briefs (140 carry `mutat`, taken as code; 6 others labelled by hand, 3 code, 3 not): 0 of 143 code briefs missed: a proxy-label result, since docs-only briefs inside the 140 match through a mentioned file path (five named), so the true over-match is well above 2 of 3 and about 1 in 12 implementer briefs (analyst estimate). Cue-only (no path alternative) misses 26 of 143: rejected. `frontend-engineer` has no baseline brief. Re-measure in Phase 4 (section 11 item 4).
- **Two loop bounds for every class, both counting denials, not rounds:** at most 3 counted denials per marker (the first denial and predicate denials), then the call passes; and at most 4 sibling denials per marker, then the call passes. Sibling denials carry a short text with no playbook. A 4-call batch (baseline max 4: 1 counted + 3 siblings) passes in at most two rounds when the revision conforms; calls beyond the sibling bound in a batch of 6 or more pass unrevised (fail-open, accepted). A combined `ccg`+`mutation` denial counts once per marker. A missing `transcript_path` or an unreadable transcript counts as "retry" and the call passes (fail-open); a lagging retry is bounded by the sibling bound.
- **Guard:** act only when hook input `agent_type == "teco"`. First-order, teco's frontmatter hooks also fire on its delegates' calls (spike b, probe 1c); as a subagent they do not. Delegates get nothing in both modes.
- **Dedupe and parallel calls:** the marker is a directory created atomically (`mkdir`) per playbook under `${XDG_STATE_HOME:-$HOME/.local/state}/graphmind-ai-lab/teco-playbooks/<session_id, or agent_id when present>/`, holding the denied `tool_use_id` once stamped. Retry versus sibling: a later call of the class is a retry when the denied `tool_use_id` already has a result in `transcript_path`; otherwise it is a same-turn sibling, denied with the short reason "sibling of a denied call: revise and reissue". A marker directory with no stamp yet also reads as sibling. Red route for concurrency and transcript timing: the two bounds alone.
- **Re-arm:** a second `SessionStart` entry, matcher `compact|clear`, clears the session's markers (compaction drops the raw text, spike c1). A delegated teco has no such event: each playbook re-arms after N of its own selector matches (N in section 13).
- **Message:** `teco playbook <name> (delivered once):` (a predicate class: `(held until the brief contains …):`) plus the body, at most 9,000 characters (cap 10,000, spike e3), frontmatter stripped.
- **Fail-open:** any error exits 0 silently; timeout 5 s; `if` pre-filter (`Bash(*commit*)`, `Bash(*coordination.md*)`) per spike e2, e4.
- **Precedence:** deny wins over teco's existing `Write|Edit` allow and `Agent|Task` ask guards (spike a6); cell with the real scripts: section 10.

## 3. Playbooks, events, selectors

Selector counts: the spike's "Event selectors".

| Playbook | Delivery | Trigger event | Selector | Denial instruction | If the selector is unreliable |
|---|---|---|---|---|---|
| `integration-commit.md` | hook | Bash `git commit` | `\bgit\s+(-C\s+\S+\s+)?commit\b` (spike: 1 false positive, 0 misses) | run the checks, reissue the path-limited commit | Resident clause (the method: baseline sha vs `HEAD` vs worktree, content not size; mandatory when `cobb` is in the unit list) |
| `ledger.md` | hook | Bash write signal on a path containing `-coordination.md`, or `Edit`/`Write` on `*-coordination.md` | strict write signal (`sed -i`, `>>`, `tee`, `cat >`, python `write`/`open(,'w')`); glob- or variable-built paths are an unmeasurable miss | apply the technique, reissue, confirm placement | Resident mirror-hook line |
| `ccg-impact-brief.md` (with CPG freshness) | hook | First `Agent` dispatch to `architect`, `coder`, `tdd-engineer`, `frontend-engineer` | `tool_name == Agent` + `subagent_type`; applicability to a `ccg`-covered system is not visible to a hook, so the playbook opens with the test (`cpg/ccg/system.yaml`) | revise the brief with the stamped answer, `CPG:` line or `ccg unavailable: <reason>`, re-dispatch (held until it contains `snapshotId`, `ccg unavailable: <reason>`, `CPG: <graph>, built <date>` or `no CPG found`) | Resident clauses (section 4) |
| `mutation-testing.md` | hook | First `Agent` dispatch to `coder`, `tdd-engineer`, `frontend-engineer` | same, plus the mutation scope above; one combined denial when both rows apply | add the mutation clause to the brief (held until it contains `mutat`), re-dispatch | Resident 2-line clause |
| `delegate-recovery.md` | hook + pointer | First `SendMessage`; pointer events below | `tool_name == SendMessage` | re-send with the points applied | Pointer (resident sentences carry every rule) |
| `integration-verification.md` | pointer | Step 5 on a delivered unit that reports a figure, a recovery or a refutation; before overriding a delegate; a unit whose tests use only hand-built fixtures or mocked models | none | n/a | Resident sentences (section 4) carry the rules |
| `review-gates.md` | pointer | A second or later pass of a gate; an audit of an inventory; a re-gate after a revision that closed several findings; a review returning a suggested fix; a PASS on a brand-new mechanism | none | n/a | Resident sentences carry the rules |

Pointer events for `delegate-recovery.md`: a `completed` result that reads like a status line; an API-error, kill or timeout notification; a reported file missing from the tree; a `SendMessage` that will not resolve; a delegate silent for minutes (a Bash edit mentioning a guarded string stalls on a prompt); a resume/pause message that conflicts with the ledger; a message about a unit absent from the ledger (misrouting); a finding arriving while a sibling runs (sibling relay); writing a checkpoint for a dying session. For the last, the resident sentence carries the rule (every in-flight unit gets an explicit cold-start fallback, never just "resume `<agentId>`"); `ledger.md`, delivered once at the session's first ledger write, holds the detail, and the checkpoint is not that write.

**Coverage probe (gate artifact, rerun in Phase 3).** Each playbook section's event must appear in `selectors.tsv` (six columns; hook-delivered) and in the `teco.md` pointer line (all); otherwise it fails. Mutation: delete one event from either place; the probe goes red. A playbook is split on the per-event delivery rate (section 11), not situation count.

## 4. Resident in `teco.md`

Persona; routing table and handoff contracts (dated "Since" annotations dropped); steps 1-6 skeleton; documentation curation; pause vs proceed; guardrails; learning capture. Rules kept resident, one to three lines each, every one a rule present in the baseline `teco.md`:

- **Briefing and dispatch:** brief contents by path; a mandate as a question, a blocker as a premise question, a failure mode in its likeliest form; a figure as a prior; a constraint gets a number; defect lessons as methods; the high-stakes-fork clause verbatim; the kill clause with its skeleton-first exception; mutation-test the green-on-arrival tests (name the rejected alternative; mutate one argument at integration); a `ccg` impact answer goes in the brief verbatim, never "safe"/"complete"; "CPG freshness is checked here and only here: a specialist run standalone gets no check"; a reviewer's suggested fix is a finding to judge, and the gate's routing of it is its least trustworthy opinion; parallel vs sequential dispatch; explicit `subagent_type`; sizing; record the `agentId`; model routing; fence by file; no tree-mutating git in a brief.
- **Ledger:** the seven status words; the ledger holds state; cite, don't restate; own summary is a secondary source; gate right after delivery; the mirror-hook line (an edit is done only when the hook reports no failure, else `coordgraph sync <ledger>`).
- **In flight:** never predict a result; a status-line `completed` result is not a deliverable (ask for the actual state); a 5xx/529/timeout/kill is not a deficient result (resume by `SendMessage` first, re-dispatch with a state-recovery brief only on non-resolution; on abnormal termination diff the tree before checking the deliverable; where a unit writes an artifact and its record, ask whether they agree); edits can vanish with no failure and no git trail (believe the report, redo from the settled design, commit by explicit path promptly); an `agentId` dies with its session (cold-start fallback in every checkpoint); a finding that invalidates a running sibling's premise is relayed at once and ledgered; a defect class named by one gate goes to other in-flight gates as a question; a resume/pause message's intent is authoritative and its state claims are not; a message about work absent from the ledger is a misrouting signal (confirm identity first); a superseded unit is `abandoned`; paused-unit handling including the two-hop resume.
- **Integration and gates:** re-verify summarized numbers and identifiers; a green suite proves only that nothing test-covered was lost (diff the symbol inventory after a self-reported recovery); your own rebuttal of a delegate is unchecked by any gate (confirm your evidence can see the claim; an empty result is suspect); compute any load-bearing count under several definitions; sweep a closed upstream artifact's handed-onward list into the downstream one; a revision closing several findings: brief the re-gate to check the fixes against each other; on a document the growth-stops rule covers, the revision brief says rewrite in place and the re-gate brief asks for the growth-stops check; when fixes produce the marginal finding, ask the reviewer for a falsifiable stopping condition; re-audit the cleared half of an audited inventory with the original reviewer; a PASS on a brand-new mechanism shows the scripted scenario only (a "for real" run is a legitimate follow-up); the two-gates rule and the live-run requirement; close the loop on the same delegate; commit timing; the commit grant, path-limited form and the three-way clause; a standing commit grant does not exempt a self-governing file from the platform classifier (a block on it goes to the user); work-item IDs; the generic close-condition rule (the `kaizen_team` example and its 11-of-29 figure dropped: that store is deleted).

## 5. Pointer lines (one per playbook, at the step where its event occurs)

Step 2 at the ledger sentence -> `ledger.md`. Step 3 before "Dispatch" -> `ccg-impact-brief.md` and `mutation-testing.md`; reviewer's-fix bullet -> `review-gates.md`. Step 4 head -> `delegate-recovery.md` with its event list. Step 5 at "Re-verify" -> `integration-verification.md`; "Commit what you verified" and the commit-grant guardrail -> `integration-commit.md`; guardrail "independently reviewed" -> `review-gates.md`. Hook-delivered ones add: delivered at the first event; read the file if not.

## 6. Environment readiness: hook output (`ensure-environment.sh`)

New sentences go into the model-facing `tell` strings only (`$extra` also feeds the user-facing `say`, line ~170: add nothing to it). Placement by case:
- **Server start, first launch (line ~171; the cold-start path when FalkorDB is also down):** retry the failed query once (the `cypher` MCP recovers its pool, `docs/plans/cpg-query-access.md` §7.3; if not, capture it as a finding); `docker start falkordb-dev` is not a recovery path; graphs live in the named volume `falkordb-data` and survive; if the log shows the start failed, route to `devops`. After a failed launch the lock is free, so this message reprints (line ~175, lock held, keeps its existing devops route).
- **FalkorDB being started / already being started (lines ~193/196):** the retry and volume sentences, and `docker start falkordb-dev` is not a recovery path (`docker run --rm`).
- **Server non-200 and timeout (lines ~180, 182, 186):** only the destructive-step routing (`docker rm -f`, `GRAPH.DELETE`, volume removal, `pipeline.sh --reset` go to `devops`/`graph-dba`). **"Could not be confirmed" (~200):** that routing and `docker start falkordb-dev` is not a recovery path.
- **CPG STALE (line ~294):** "teco step 3" becomes "the `ccg-impact-brief` playbook".
Silent-when-healthy is untouched. **Tests (`test-ensure-environment.sh`):** one positive cell per added sentence in the cell that prints it (cold start `curl=7 ping=refused` for the server-start sentences); a pin for the CPG wording; `--mutants` gains one `sed`-deletion mutant per new or replaced sentence, each required red. C1's `start_team_docs.sh` change is not made here.

## 7. KB route (inferred from `coordination-graph/coordgraph/kbsync.py`; `kb-status` refuses the shared port, so nothing below was executed)

A section is keyed `(path, heading)`. `sync_file` removes a section's documents only for a still-registered file whose heading is gone. `Context.refusal` (~lines 341-350) refuses a section whose claim text equals another key's claim; the first section carrying a verbatim claim owns it. So verbatim-moved text is refused, not duplicated, while the old file still carries it. Order:
0. Run the golden retrieval once on the current mirror and record the 45 pairs' pass level (the baseline for step 4).
1. Write the seven playbooks as registered KB files (`##` sections, claim split as in sibling KB files); add them to `coordination-graph/kb-files.txt`; run `kb-sync`. Verbatim-moved claims are refused, reworded ones sync.
2. Strip `claude/teco/coordination-techniques.md` to its title and run `kb-sync`: its documents are removed. Rollback if step 4 fails: restore the file from git, `kb-sync`.
3. Run `kb-sync` again: the refused sections now mirror.
4. Re-point golden pairs C1-C5 in `claude/cobb/scripts/fixtures/kb-golden-45.json` (lines ~324-392) to the new files, recompute expected ids from the mirrored documents, update the `_teco_coordination_techniques` key in `claude/cobb/scripts/kb-claim-manifest.json`, and run the golden retrieval run. **Gate:** the step-0 pass level.
5. Only after step 4 passes: remove the file's line from `kb-files.txt`, delete the file, run `kb-status` and `audit-team.sh` check 14 (no missing registered path, no orphan/unregistered/non-current).
6. Consumers outside this change: the three `cpg/eval` files stay as they are (section 1.4); unit C4's retarget (section 1.5).

## 8. Cleanups in the same pass

Frontmatter `description` to about 40 words; dated "Since <date>" annotations, the "S0 probe" mention, the 2026-11-07 re-derivation note and the 2026-09-18 classifier incident narrative to `claude/teco/kaizen/history.md` (the rule's one-sentence example stays in the playbook); bold reduced to a rule's lead phrase; every "Full technique ... in `coordination-techniques.md`" tail and the top pointer block removed.

## 9. Phase 2 build order

1. Hook core, wrapper, `selectors.tsv` and `test-inject-playbook.sh` (stdin cells in section 10; mutants: drop the guard, the dedupe, the atomic create, the sibling test, the re-arm, each content predicate, the counted cap, the sibling bound, counting siblings toward the cap, dropping the mutation scope (a no-code brief held), narrowing it to the cue-only form (fixture: a code brief matching only by file path), a 4-batch needing three rounds, a missing `transcript_path` passing, a stamped id that never gets a result, which must pass within the sibling bound).
2. Playbook files (content per section 12).
3. `ensure-environment.sh` and tests (section 6).
4. `teco.md`: rewrite, pointers, resident sentences, frontmatter hooks (`PreToolUse` matcher `Bash|SendMessage|Agent|Edit|Write` for the wrapper; `SessionStart` entry `compact|clear`); `tools:` unchanged.
5. KB order of section 7.
6. `claude/scripts/audit-team.sh`: new check (every playbook named in `selectors.tsv` or a pointer exists, is registered in `kb-files.txt`, has `##` sections, is at most 9,000 characters, and the combined body of playbooks delivered together, `ccg-impact-brief` plus `mutation-testing` (about 7,700 characters), is at most 9,000; `selectors.tsv` has six columns). Catalogs and bookkeeping: `claude/README.md`, `claude/AGENTS.md` (teco's hooks, shared-core list, KB clause), `claude/docs/manuals/agent-team.md` if it names the teco KB, `claude/teco/kaizen/{plan,history}.md`, cobb's `kaizen/history.md`. Run `audit-team.sh`; report it and `wc -w` before/after.

## 10. Verification (Phase 3)

- **Stdin smoke per hook event** (`test-inject-playbook.sh`): denial carries the playbook's first heading and its own retry wording (never "unchanged"); a second identical event is silent; the guard silences a delegate; a non-trigger command is silent; a brief that already satisfies a predicate passes with no denial, a no-code brief (no scope match) passes with no mutation hold while a code brief without `mutat` is held, a code brief matching only by file path is held, a stamped id that never gets a result plus 5 same-instant calls: the first four are denied as siblings and the fifth passes (kills both mutants), one that fails is denied up to its cap and then passes; a retry whose denied `tool_use_id` has a result is a retry, one without is a sibling; a retry whose result is already in the transcript is not mistaken for a sibling; no `transcript_path` passes; for one batch of 4 `Agent` calls naming both classes, all four are denied once (one counted, three siblings) and the revised four pass in the second round; two hook processes started concurrently (`&`, `wait`) yield exactly one stamped denial and no unstamped loser passing silently; compact/clear re-arms; bad stdin and a missing playbook are silent; an over-size playbook is refused.
- **Precedence cell:** playbook denial together with the real `guard-repo-writes` (explicit allow, on `Write|Edit` of an in-repo file) and the real `guard-agent-dispatch` (ask, on an `Agent` with no `subagent_type`): the denial reaches the model and the call does not run.
- **Live premise probe, once first-order and once as a delegated subagent,** with the real user-scope `teco` file, run from a scratch git clone outside the repo with `COORDGRAPH_HOOK_DISABLED=1` in the environment (the tracked `.claude/settings.json` carries a `coordgraph` hook that would mirror a clone ledger edit into the shared graph; `ensure-environment.sh` is a no-op elsewhere). Pass per event: a denial naming the heading, then a retried call that differs where the class must change it. Also: a **live leakage control** (real first-order teco dispatches one delegate that runs a matching command; the delegate's transcript must carry no playbook text); on the real `teco.md`: the new hook entry firing (probe 1b used a stand-in), interactive `/clear` and `/compact` re-arm, an interactive `ask` under a deny, a retry in the same instant as its result. **Red route**, decided before the old file is deleted: that event falls back to resident plus pointer (section 3's last column).
- **Pointer-following:** untestable before use; section 11 measures it, resident sentences are the net.
- **Coverage probe** (section 3) and **sentence-level mapping check:** split both baselines (`git show 738e5ec8:claude/teco/teco.md`, `...coordination-techniques.md`) into sentences; each carries a destination (file plus heading) or a listed drop; deleting one destination sentence turns the check red.
- `analyst` gates the diff; `audit-team.sh` clean.

## 11. Measurement protocol (defined, not run)

Unit = one coordination. Events from the transcript (deduped by tool-use id): commit = Bash `git commit` at command position; ledger = strict write signal or `Edit`/`Write` on `*-coordination.md`; dispatch = `Agent` to the listed types; send = `SendMessage`.
1. **Delivered before first event,** per playbook (for `mutation-testing` and `ccg-impact-brief`, which pass a conforming brief with no delivery, measure "brief conforming at dispatch", the item-2 clause rate, instead) per coordination: yes if a hook denial carrying its heading (hook-delivered) or a `Read` of the file (pointer playbooks) precedes the first event of its class; rate = yeses over coordinations where the class occurred. After each compaction the next event of the class must be re-delivered.
2. **Clause rates over the applicable subset,** pinned regexes: kill `incrementally` (all dispatches); mutation `mutat` (case-insensitive; `coder`/`tdd-engineer`/`frontend-engineer`); fork `guessing wrong would change scope`; `ccg-impact-brief` conforming `snapshotId|ccg unavailable|CPG: <graph>, built|no CPG found`. Baseline (spike recount; 423 dispatches, 140 implementer): kill 284/423, 106/140 implementer; mutation 280/423, 136/140 implementer; fork 126/423, 73/140 implementer.
3. **Decision rules (stakeholder to confirm):** delivery under 80% over three coordinations (not applied to the two predicate classes): that event falls back to resident plus pointer; an implementer-subset clause rate more than 10 points below baseline: restore fuller resident text; text delivered where no event occurred: fix the guard first.
4. **Mutation scope over-match:** the share of `mutation-testing` denials where the retry says the unit is docs-only or non-code.
Compare to transcript tool calls, not the model's report.

## 12. Mapping table

Baseline `738e5ec8`. `T` = `teco.md` line range; `K` = techniques-file `##` heading in order (K1-K40; start lines 13, 54, 66, 89, 99, 112, 120, 149, 169, 184, 201, 222, 238, 247, 259, 264, 274, 282, 294, 302, 311, 319, 326, 333, 339, 346, 353, 361, 368, 377, 384, 391, 398, 410, 426, 438, 445, 453, 467, 475). R = resident sentence(s); H = hook output; P:`<name>` = playbook technique. "R+P" means the rule's sentence is resident (section 4) and the technique is in the playbook.

| ID | Lines | Rule | Home |
|---|---|---|---|
| T1 | 1-4 | Frontmatter | R (description ~40 words; hooks added; `tools:` unchanged) |
| T2 | 23 | Persona, trivial-fix exception | R |
| T3 | 26-36 | Pointer block to the techniques file | X: replaced by section 5 |
| T4 | 38-40 | Team-KB search pointer | R |
| T5-T7 | 44-79 | Routing, handoff contracts, typical feature | R ("Since 2026-09-01" dropped) |
| T8-T9 | 83-91 | Grounding, ledger as state of record, bring-up, `/mcp` | R (3 lines) + H |
| T10-T11 | 92-93 | Decompose, seams, open-ledger thresholds | R |
| T12 | 95-100 | Ledger table, paused row, `Cost`, mirror hook, `Item`/`Needs`; status words; state/cite/summary/gate rules | R: status words, mirror-hook line, state/cite/summary/gate; P:ledger: table, paused row, `Cost`, `Item`/`Needs` ("S0 probe" clause X, history) |
| T13 | 102 | Ledger-edit technique | R (assert the match, anchor on a row) + P:ledger (K3) |
| T14-T15 | 104-109 | Brief contents, premises, priors, negation, subagent-awareness, fork clause | R (clause verbatim) |
| T16 | 110 | Mutation-test green tests | R+P:mutation-testing |
| T17 | 111 | Kill clause | R (K9) |
| T18 | 112 | Reviewer's suggested fix | R+P:review-gates (K10) |
| T19-T25 | 113-119 | Dispatch, `subagent_type`, sizing, `agentId`, model routing, fencing, no tree-mutating git | R (K11, K12) |
| T26-T27 | 120-121 | `ccg` impact answer; CPG freshness | R (impact-in-brief clause; "checked here and only here") + P:ccg-impact-brief |
| T28 | 123 | Never predict; silent is not dead | R |
| T29-T32 | 124-127 | Placeholder; transient failure, termination, two surfaces; vanished edits; `agentId` scope | R+P:delegate-recovery (K13-K19) |
| T33 | 128 | Superseded unit abandoned | R |
| T34-T37 | 129-132 | Sibling relay; defect-class transfer; resume/pause message; misrouting | R+P:delegate-recovery (K20, K22, K23); defect-class transfer R+P:review-gates (K21) |
| T38-T41 | 133-136 | Paused unit; resume same delegate; stalls only itself; no cap | R |
| T42-T43 | 138-139 | Fit and completeness, `REVIEW.md`; docs part of done | R |
| T44 | 140 | Re-verify numbers and identifiers; reachability | R+P:integration-verification |
| T45-T48 | 141-144 | Self-reported recovery; own rebuttal; own instrument; closing upstream | R+P:integration-verification (K24-K31) |
| T49 | 145 | Interacting fixes; growth-stops re-gate brief | R+P:review-gates (K32); growth-stops sentence R (section 4) |
| T50 | 146 | Close the loop on the same delegate | R |
| T51-T54 | 147-150 | Commit timing; work-item IDs; learnings ride; report | R |
| T55 | 154-165 | Documentation curation | R; a `feature-close` playbook logged as a candidate |
| T56-T57 | 169-171 | Pause vs proceed; close condition you cannot reach | R; `kaizen_team` example and 11-of-29 X (history) |
| T58-T60 | 175-177 | Coordinate-don't-do and write guard; own "proceed" is not approval; Bash scope | R |
| T61 | 178 | Commit grant, path-limited form, index race, disjointness, three-way check | R (grant, three-way clause) + P:integration-commit (K37, K38) |
| T62 | 179 | Holding a shared file | R (one sentence) + P:integration-commit (K39) |
| T63-T66 | 180-183 | Never mutate; grant scoping; no hook backstops; tool grants | R |
| T67 | 184 | Independently reviewed; two gates; live-run requirement | R + P:integration-verification (K33) |
| T68-T70 | 185-187 | Stopping signal; audit clears; brand-new mechanism | R+P:review-gates (K34-K36) |
| T71-T72 | 188-206 | Do not claim unverified; altitude; learning capture; language | R |
| K0 | header | Origin note | X: history |
| K1 | 13 | Environment readiness | H (section 6); the script header's duplicate X |
| K2 | 54 | Bash edit mentioning a guarded string stalls | P:delegate-recovery (event: silent delegate) |
| K3 | 66 | Ledger editing | P:ledger |
| K4-K6 | 89-112 | Prior; negation; defect lessons | R |
| K7-K8 | 120-149 | Mutation technique; equivalent-mutant verdict | P:mutation-testing (re-derivation note X, history) |
| K9, K11, K12 | 169, 201, 222 | Kill; sizing; fencing | R |
| K10 | 184 | Reviewer's fix | R+P:review-gates |
| K13-K20, K22, K23 | 238-302, 319-326 | Placeholder ... relay; resume/pause; misrouting | R+P:delegate-recovery |
| K21, K32, K34-K36 | 311, 391, 410-438 | Defect-class transfer; interacting fixes; stopping signal; audit clears; brand-new mechanism | R+P:review-gates |
| K24-K31, K33 | 333-384, 398 | Verification traps; fixtures/live-model gap | P:integration-verification (rules R where resident in T44-T48, T67) |
| K37-K40 | 445-475 | Pathspec; three-way; holding a shared file; classifier vs self-governing file | P:integration-commit (incident narrative X, history); the classifier rule has one resident sentence (section 4) |

## 13. Open measure-later item

Delegated-teco re-arm count N (per playbook, selector matches since the last delivery): 40 as a guess; revisit from the first three coordinations' compaction records.
