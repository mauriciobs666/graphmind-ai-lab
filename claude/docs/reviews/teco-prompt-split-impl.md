# teco prompt split: implementation review

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Item:** `GAL-F0053`

One section per delivered unit of `claude/docs/plans/teco-prompt-split.md`.

## U1: hook core, wrapper, selectors, stdin test

**Verdict: approve with suggestions.** F1 should be fixed before U4 registers the hook.

CPG: not applicable — Bash hooks with embedded Python; no CPG covers `claude/`.

**Scope.** Untracked `claude/scripts/inject-playbook.sh`, `claude/teco/hooks/inject-playbook.sh`, `claude/teco/hooks/test-inject-playbook.sh`, `claude/teco/playbooks/selectors.tsv`, against plan sections 2, 3, 9 (item 1), 10 and the injection spike. Playbook files not reviewed. No live hook run: registration is U4's.

**Checks run.** `test-inject-playbook.sh --mutants`: 21 cells green, 17 of 17 mutants red. Stdin probes and extra mutants on scratch copies. Retry detection against a real 41 MB transcript: passes correctly, 0.07 s; a non-matching call costs 0.025 s.

### Findings

**F1. Major · fix: hook · verified.** The hook can block calls by failing. A bash parse error early in the core exits 2, which `PreToolUse` treats as a block. The matcher will cover `Bash|SendMessage|Agent|Edit|Write`, so a half-edited core (the files are live through the `~/.claude/agents` symlink) stops teco's commands and its edits, including the repair. The header's "every error exits 0" and plan section 2 "Fail-open" do not hold. Planted `if then` under `set`: rc 2.
Fix: in the wrapper, replace `exec X` with `X` followed by `exit 0`. Run on a copy: rc 0, denial JSON still emitted, suite green. Add a cell that plants a parse error in the core copy and expects rc 0 (the `exec` form turns it red).

**F2. Major · fix: plan section 10, run by the live-probe unit · verified by simulation.** When the denied call's result is not visible to the hook, the failure is not "pass". The retry reads as a sibling: eight identical sequential commits gave five denials, then passes, four of them with no playbook and "revise and reissue". This happens if the harness passes neither path that holds the result, or if the transcript lags (the hooks docs say it is written asynchronously and may lag). It stays bounded. But section 10's live pass condition ("a denial, then a retried call") is also met by the sixth attempt, so it cannot detect this.
Fix: require that the first reissue passes and that a sequential probe leaves no `sibling-*` directory in the state folder, first-order and delegated.

**F3. Minor · fix: plan section 3 and `selectors.tsv` · verified.** `\bgit\s+(-C\s+\S+\s+)?commit\b` misses `git -c k=v commit`, `git --no-pager commit` and `git -C "/a b" commit`. The hook follows the plan verbatim. Tested replacement, which matches all three and still rejects `git log --grep commit` and `git show commit`, suite green:
`\bgit\s+(?:(?:-[cC]\s+(?:"[^"]*"|'[^']*'|\S+)|--[\w-]+(?:=\S+)?)\s+)*commit\b`
The ledger selector also misses `sed -e … -i`, `perl -pi` and `cp` onto a ledger. It matches `git add <ledger> && echo ok >> log`. Both are tolerable under deny-once; no change asked.

**F4. Minor · fix: hook, and U6's audit · verified by reading.** `size += len(text)` runs before `verdict`, so an already-delivered body still uses the 9,000-character budget. If a pair grows past it, the second playbook is silently never delivered on a combined call. Today's pairs fit (reasons 7,831 and 7,554 characters). Fix: add to `size` only when the result is `counted` (run on a copy: suite green; no cell pins it, so add one with a delivered first row and two 5,000-character fixtures). Plan section 9 item 6 audits only `ccg`+`mutation`; `integration-commit`+`ledger` also combine.

**F5. Minor · fix: U4 · checked against docs.** Nothing inside the script bounds its run time, and the default command-hook timeout is 600 s. U4 must register both entries with `timeout: 5` (plan section 2).

**F6. Nit · fix: hook test.** Mutants that survive the suite: `"w" if result == "counted" else "a"` to `"a"` (match count no longer resets on a counted predicate denial), `re.fullmatch(tools, …)` to `re.search`, dropping `name in seen`, and `safe()` as identity.

### Rulings on the implementer's claims

- **Cells pass, mutants killed:** confirmed.
- **Reading `<session>/subagents/agent-<id>.jsonl`:** sound. The layout is real (537 such files under `~/.claude/projects`, all flat). Which path the harness passes to a delegated hook remains unverified; reading both is right either way, and F2 covers the live check.
- **Denial texts in a table in the core:** acceptable for one consumer. It puts teco's playbook names (and `TECO_PLAYBOOK_REARM_N`) in a shared core, and a new selector row silently gets generic text. U6's audit should require an entry per `selectors.tsv` playbook; move the table beside the selectors when a second agent adopts the core.
- **No `if` pre-filter:** agreed; **change the plan** (section 2, "Fail-open"). Per the hooks docs, `if` holds exactly one rule, is evaluated per tool, and strips leading `VAR=value` from Bash subcommands. One handler with `Bash(...)` would not cover the other four tools, and `f=x-coordination.md; echo r >> "$f"`, which the core regex catches, would be at risk of being filtered. The saving is about 25 ms per call.

### Can it hold a call, hold a delegate, or break a call?

- **Indefinitely:** no. Every denial claims a new directory, at most 3 counted plus 4 sibling per playbook, until a re-arm (compaction, clear, or the delegated match count).
- **Delegates:** no. The `agent_type == teco` test is positive, and its mutant is red. A fork's `agent_type` was not probed (inferred silent).
- **By failing:** Python errors, bad JSON and missing playbooks or selectors pass silently (tested). A bash parse error does not (F1).

### What is solid

The atomic `mkdir` claim, the two separate bounds, per-row exception isolation and the mutant harness (which fails a mutant that does not apply). The section 9 item 1 mutant list is covered in full. The precedence and live cells of section 10 are left to Phase 3, as the test header says.

### U1 Pass 2

**Verdict: approve with suggestions.** The two hook defects I asked to fix and the selector are fixed; what remains belongs to the plan, U4 and U6.

**Run.** `test-inject-playbook.sh --mutants`: 24 cells green, 20 of 20 mutants red. Stdin probes on copies of the tree's files.

| Finding | Disposition |
|---|---|
| F1 parse error blocks | Fixed for the core: planted parse error gives rc 0; a healthy denial still comes through the child wrapper; the new mutant (`exec` restored) is red. |
| F2 live probe cannot see sibling retries | Open: plan section 10 has no "first reissue passes, no `sibling-*`" condition. |
| F3 commit selector | Fixed in `selectors.tsv`; plan section 3 still carries the old regex. |
| F4 size budget | Fixed in the hook, cell and mutant red. U6's audit of the `integration-commit`+`ledger` pair still open. |
| F5 timeout | Open, U4. |
| F6 surviving mutants | Not addressed: the same four survive (nit). |
| `if` pre-filter ruling | Open: plan section 2 still asks for it. |

**The implementer's commit regex: accept it; mine was weaker.** On 12 commit forms and 6 non-commits it has no miss and no false match. Mine missed 5 of the 12 (`-c user.name="A B"`, spaced or quoted `--git-dir`/`--work-tree`, `-p`, `-P`). Its repeated groups show no backtracking cost: under 0.02 s on inputs up to 240 kB.

**Fixes against each other:** no conflict. The wider selector only adds matches to the commit row, the size fix is independent of it, and the wrapper change keeps stdin, stdout and the symlink path (cell green).

**F7. Major · fix: U4, with the audit · verified.** A parse error in the wrapper itself still exits 2 (run). **Ruling: adopt `|| true`** on the registered `PreToolUse` command: the same broken wrapper then gives rc 0, a healthy call is still denied, and the hook never uses exit 2 on purpose. The docs say a command without `args` runs through `sh -c`; `||` there is my inference plus the run above, so U4 must not use `args`. **It breaks `audit-team.sh` check 3 as written:** the check takes everything after `command:` as a path, so the suffixed line reports "hook missing or not executable" (reproduced with the check's own `awk` and `-x` lines). U4 must strip a trailing `|| true` there, in the same change, not in U6. Also put `|| true` and `timeout: 5` in plan section 9 item 4.

## U3: `ensure-environment.sh` and tests

**Verdict: approve with suggestions.** No blocker or major.

CPG: not applicable — Bash hook and its test; no CPG covers `claude/`.

**Scope.** Working-tree diff of `claude/teco/hooks/ensure-environment.sh` and `test-ensure-environment.sh`, against plan sections 6 and 9 (item 3).

**Checks run.** `test-ensure-environment.sh --mutants` with `TEST_FALKORDB_PORT=6417` (its own throwaway container): shipped hook green, all 19 mutants red. Each sentence of section 6 is in the report the plan names; all are `tell` only; the healthy case stays silent (pinned); the CPG wording is replaced and pinned. The live services were not stopped or restarted.

### Findings

**F1. Minor · fix: plan section 6, then the hook · verified by run.** FalkorDB refused while another launch holds the server lock: teco gets the server "already being started" report and "CPG freshness was not checked because FalkorDB is not up", but none of the retry, `docker start` or volume sentences. Two sessions starting together can reach this before the first launch has started FalkorDB. So the implementer's "no FalkorDB message at all" is slightly too strong: the CPG line mentions it. Fix: in that report, when `falkor = down`, append `$S_RETRY $S_NOSTART $S_VOLUME`, with a matrix cell (server lock held, ping refused) and its deletion mutants. It was not run as a change.

**F2. Minor · fix: `cypher-mcp/server.py` (outside this unit) · verified by run.** The unreachable error says "Start it (… start_falkordb.sh, or docker start falkordb-dev)". The new sentence says `docker start falkordb-dev` is not a recovery path, which `start_falkordb.sh`'s `--rm` supports. Teco will see both at the moment of recovery. Drop the `docker start` clause there (a backlog item is enough).

**F3. Nit · fix: U4 · verified by reading.** The stale report already names "the `ccg-impact-brief` playbook", and the hook is live, while the resident `teco.md` does not mention playbooks yet. The pointer resolves once U4 lands; do not leave the two apart for long.

### Rulings on the implementer's claims

- **Suite and mutants green:** confirmed.
- **Cold start prints retry, `docker start`, volume only when FalkorDB refused:** right. Section 6 places them in "the cold-start path when FalkorDB is also down" and tests them with `ping=refused`; with FalkorDB up they would be noise. "If the log shows the start failed, route to devops" prints on every first launch, which is also right. A loading or hung FalkorDB already gets the `docker start` sentence from the "could not be confirmed" report. No plan change.
- **"is expected to recover" for "recovers":** acceptable, and no plan change. I ran `cypher-mcp`'s `query` on a throwaway FalkorDB: success, unreachable after stop, success again on the same client after a new container. So recovery holds for the host-venv code path; the containerized stdio path was not exercised, and I found no report of plan section 7.3's row being executed.
- **Server-lock gap left in place:** faithful to the plan, but the plan should change (F1).

### U3 Pass 2

**Verdict: approve.** No new finding.

**Run.** `test-ensure-environment.sh --mutants` (`TEST_FALKORDB_PORT=6417`): shipped hook green, 22 of 22 mutants red, the three `lockheld-*` deletions included; its throwaway container is gone afterwards.

| Finding | Disposition |
|---|---|
| F1 server lock held, FalkorDB refused | Fixed: my stubbed reproduction now ends the server report with the retry, `docker start` and volume sentences, `systemMessage` unchanged; the new cells also require none of them when FalkorDB answers. Plan section 6 does not yet say this. |
| F2 `cypher-mcp` error suggests `docker start` | Open, outside this unit. |
| F3 playbook named before `teco.md` points to it | Open, U4. |

## U2: seven playbooks

**Verdict: approve with suggestions.** The text carries the old techniques faithfully; the delivery gaps below are fixed in `teco.md` or `selectors.tsv`, not in the playbook bodies.

CPG: not applicable — Markdown playbooks and hook configuration; no CPG covers `claude/`.

**Scope.** `claude/teco/playbooks/*.md` (working tree) against both `738e5ec8` baselines and plan sections 3, 5 and 12.

**Checks run.** All seven read whole against the matching baseline sections. Each hook delivery simulated on a copy with the registered command: `integration-commit` (4,197 characters), `ccg-impact-brief` with `mutation-testing` (7,831), `delegate-recovery` (7,036), `integration-commit` with `ledger` (7,554), all under 9,000.

### Findings

**F1. Minor · fix: `cobb` (`teco.md` pointer, or one resident sentence) · verified by run.** `mutation-testing.md` will rarely reach teco. The resident clause makes teco write `mutat`, and a conforming brief passes with no delivery (run: silent); 136 of 140 baseline implementer briefs already conformed (plan section 11). Its two integration-time sections (mutate one argument; "equivalent" is a claim) have only a dispatch event, which is not when they are needed. No rule resident before is lost. Fix: add `at integration, mutating an argument or clearing a surviving mutant` to the pointer and to those sections' `Event:` lines, and allow that second pointer-only event in `check-coverage.py`, which currently requires every `mutation-testing` event to start with `Agent dispatch` (read).

**F2. Nit · fix: `cobb` · verified by reading.** `delegate-recovery.md`, "resume-versus-fresh", says to dispatch fresh once the reasoning is pinned on disk; `teco.md` step 4 says re-dispatch "only on non-resolution". The tension existed before, but both now arrive together. Name it in the resident sentence as the exception, or drop "only".

**What is solid.** Wording is the baseline's, with history moved out; the growth-stops sentence added to `review-gates.md` matches the resident one; no other contradiction with the resident text beyond U4 F1.

## U4: `teco.md` rewrite, hook registration, checks

**Verdict: needs changes.** No blocker. Two majors, each a few sentences in `teco.md`: a resident rule was narrowed, and several resident rules now live only in a playbook that a conforming brief never delivers.

CPG: not applicable — a prompt, hook registration and check scripts; no CPG covers `claude/`.

**Scope.** `claude/teco/teco.md`, `claude/teco/checks/`, `claude/scripts/audit-team.sh` (working tree) against `738e5ec8` `teco.md` and `coordination-techniques.md`, plan sections 3-5, 9 (item 4), 10, 12 and the gate rulings. The old `teco.md` was compared by reading, section by section; meaning was judged by me, not by the mapping check. Not done: no live harness run (U7).

**Checks run.** `check-mapping.py` green (591 sentences), `--mutants` 457/457 red. `check-coverage.py` green, `--mutants` 44/44 red. `test-inject-playbook.sh` 24 cells, 0 failed. Frontmatter parses; description 39 words; `tools:` unchanged. Registered command run through `sh -c` on a copy: broken wrapper rc 0, missing wrapper rc 0. `audit-team.sh` fails on home paths and `coordgraph lint` only; no teco check fails.

### Findings

**F1. Major · fix: `cobb` · verified by reading and run.** Rules resident before are now only in `ccg-impact-brief.md` (against ruling 3), and one sentence pointing there is not enough:

- `anchor-ambiguous`/`anchor-unresolved` are not failures. The resident text now reads "No stamp means no answer: write `ccg unavailable`", and those errors exit 2 with no stamp: a teco without the playbook discards the candidates. "Pass `ambiguous`/`unresolved` candidates on" sits next to it but reads as the exit-0 `interpretation` values. This contradicts the playbook.
- `bad-request` gets one corrected retry; a refresh failure is reported, never omitted; a unit leaning lightly on a stale graph may proceed, saying which was chosen.

The hook does not cover it: a brief with a `CPG:` line or `ccg unavailable` passes silently (run), including the first one after a compaction, and "before your first such brief" reads as already done.
Fix: add to the `ccg` bullet "`anchor-ambiguous`/`anchor-unresolved` (exit 2) are not failures: pass `error.detail`'s candidates on; `bad-request` gets one corrected retry; report a failed refresh as the stale view it leaves", and to the CPG bullet the lean-lightly clause; change "before your first such brief" to "whenever its text is not in your context". Update the mapping rows (T174-T176, T186).

**F2. Major · fix: `cobb` · verified by reading.** The audit-clears gate rule is narrowed. Old: flagged items are re-checked, cleared ones never, so "dispatch a re-audit of the **cleared** set explicitly". New: "**after its criterion proves defective**, have the original reviewer re-audit the cleared set". The condition is borrowed from the technique's rationale; the old resident sentence had none. Mapping rows T353/T354 point both sentences at the narrowed one, so the check is green.
Fix: "**An audit's clears are its untrusted half**: nothing re-runs them by default, so dispatch a re-audit of the cleared set, by the original reviewer."

**F3. Minor · fix: `cobb` · verified by reading.** "Remind each delegate that, for routine ambiguity, it still can't ask questions mid-run" became the description "for routine ambiguity a delegate states its reasoning and makes the call". The duty to put it in the brief is gone; the verbatim clause covers only high-stakes forks. Fix: "Tell each delegate that for routine ambiguity it states its reasoning and makes the call."

**F4. Minor · fix: `cobb` · verified by reading.** Two smaller resident statements are gone. (a) The session-start CPG report only flags and never certifies; step 1 now says silence means "no CPG needs flagging", which can read as fresh (add "that is not 'fresh'; step 3 is authoritative"). (b) What `Cost` records is now only in `ledger.md`; the close-the-loop rule reads it (add "(completion tokens / tool uses)" to the column list).

**F5. Minor · fix: `cobb` · verified by run.** `check-coverage.py`'s docstring claims each hook row has "a matcher that matches what its events name". Only `Agent` role names are checked: replacing the `integration-commit` matcher with `NEVERMATCH` leaves it green. `test-inject-playbook.sh` owns matcher behaviour, so narrow the docstring to what is checked. It also cannot see an event deleted from a playbook and its pointer together, since its expected events come from the playbooks; the mapping check covers that only while it is run.

### Rulings on the implementer's claims

- **Both checks green and red under mutation:** confirmed. Green proves that a sentence exists, not that it states the rule (F2, F3, F4 all pass it).
- **K4-K6, K9, K11, K12 stated whole in resident text:** confirmed; only examples and rationale were dropped.
- **One resident sentence is enough for `ccg-impact-brief`:** no (F1).
- **The coverage probe's own delivery table:** not circular. It is a second declaration of plan section 3, independent of `selectors.tsv`, so a deleted row reddens. Its limits are F5.
- **The mapping check stays out of the audit:** agreed; any later rewording reddens it. Nothing need run it after this gate. Whether to keep its 182 kB `mapping.tsv` in the tree is `teco`'s call.

### Hook registration

Valid: two `SessionStart` entries, three `PreToolUse` entries, `timeout: 5` and `|| true` on the new one, no `if`. It cannot block teco by failing (run), and its denials are bounded (U1). `audit-team.sh`'s suffix strip passes the teco hooks. U1 F5 and F7 and U3 F3 are now fixed. Catalogs (`claude/README.md`, `claude/AGENTS.md`) still describe the old shape; plan section 9 item 6 gives them to U6.

### The home path at `claude/docs/reviews/teco-prompt-split.md:326`

Yes, fix it in this item: it is this item's own tracked document, and it keeps `audit-team.sh` from being clean, which U6 requires. Genericize the one line (`$HOME/...`); no new pass is needed. Owner: `teco` as a mechanical edit, or `cobb` in U6. The other listed files are not this item's.

### Proposed REVIEW.md lines

Target `REVIEW.md`, *Always check*. Source: U4 F1, F2.

- A change that moves prompt rules into on-demand or hook-delivered files is checked rule by rule for added conditions and lost obligations in the text that stays resident; a predicate-gated delivery that a conforming call skips counts as not delivering.

### Open questions

None.

### U2 Pass 2 (2026-12-17)

**Verdict: approve.** Both findings fixed; the two playbook edits agree with `teco.md`.

| Finding | Disposition |
|---|---|
| F1 `mutation-testing.md` has no integration event | Fixed: step 5 carries the pointer, sections 2 and 3 name the event, `check-coverage.py` pins it as pointer-only (47 of 47 mutants red). |
| F2 resume-versus-fresh against "only on non-resolution" | Fixed: step 4 states the exception and `delegate-recovery.md` points to it; both match the technique. |

### U4 Pass 2 (2026-12-17)

**Verdict: approve.** Both majors and the three minors are fixed; two nits remain, neither blocking.

**Run.** `check-mapping.py --mutants` 462 of 462 red; `check-coverage.py --mutants` 47 of 47 red; `test-inject-playbook.sh` 24 cells, 0 failed. `audit-team.sh` still fails on home paths and `coordgraph lint`, none in this item's files. Changed sentences were judged against the `738e5ec8` baselines, not by the mapping check.

| Finding | Disposition |
|---|---|
| F1 `ccg` rules only in the playbook | Fixed: the anchor errors, `bad-request` retry, failed refresh and lean-lightly clause are resident; the read pointer is "whenever its text is not in your context". |
| F2 audit-clears narrowed | Fixed: unconditional again; rows T353/T354 point at the new sentence. |
| F3 routine-ambiguity reminder | Fixed. |
| F4 CPG report never certifies; `Cost` | Fixed, both resident. |
| F5 `check-coverage.py` docstring | Fixed for matchers. Its new last sentence still overstates (nit below). |
| Home path in the plan review | Fixed in `11379a9c`. |

**The implementer is right about my F1 fix.** I added a sentence beside "No stamp means no answer" and left that rule unconditional, so the anchor errors, which have no stamp, still fell under it. The new text orders them: anchor errors, then `bad-request`, then "anything else that fails or carries no stamp". That is the baseline's order.

**The further restored conditions are correct**, each checked against the baseline: tell every delegate (kill); brief the implementer to read the contract (reviewer's fix); brief symbol citations; each side's ownership in both briefs; coherent, independent batches (sizing); "once concurrent churn shows"; a dying-session checkpoint; "wholly absent from ledger and active context"; free-text output, "before you accept the unit"; the stopping condition promoted above the findings; freshness evidence in the `graph-dba` brief; "nothing affected"; the answer replaces the CPG line. My first pass missed these. No contradiction found between them, or with the playbooks.

**Nit · fix: `cobb` · verified by run.** `check-coverage.py` says `check-mapping.py` covers an event deleted from a playbook and its pointer. Removing a whole section does redden it; removing only the event from the `Event:` line and the pointer leaves both checks green, because neither line is a mapped sentence. Say "a deleted section". My pass 1 F5 said the same thing too broadly.

**Nit · fix: `cobb`, or leave · verified by run on the predicate, inferred for the live flow.** A brief that correctly carries anchor candidates has no accepted token, so the hook holds it until a CPG line or `ccg unavailable` is added, or the denial bound is reached. It predates these fixes. Adding `anchor-(?:ambiguous|unresolved)` to the `ccg-impact-brief` predicate accepts such a brief that names the error (copy: suite and coverage probe green; no cell pins the new token).

The proposed `REVIEW.md` line above is unchanged and awaits `teco`.

## U5: KB route, plan section 7 steps 0-4

**Verdict: needs changes.** No blocker. One major: two stale documents of the old file are still current in the mirror. The file changes are correct.

CPG: not applicable — a KB registry, two JSON fixtures, a stripped Markdown file and KB documents; no code change.

**Scope.** Working-tree diff of `coordination-graph/kb-files.txt`, `claude/teco/coordination-techniques.md`, `kb-golden-45.json`, `kb-claim-manifest.json`, the live `ws:agent-team` mirror (read-only), and the implementer's before/after records (session scratchpad). Step 5 is not reviewed.

**Checks run.** Golden runner against port 8200: output identical to the implementer's after-record. C4 and C-pair distances recomputed against the embedding model. `kb-status`: degraded lines only. `audit-team.sh`: KB registry and mirror checks pass (its two failures are home paths and `coordgraph lint`). `check-mapping.py` (591 sentences), `check-coverage.py`, and the runner, content-loss and split-flag selftests: green. Every document swept for sentences of the old file.

### Findings

**F1. Major · fix: `cobb`, needs the user's approval for the delete · verified by run.** `ef4c32cc11c44747994bb60e62bb5940` and `9b4b886de76f4f74adb686f2d6280c5a` (producer `cobb`, `currentVersion` true) remain. They are claim-split copies of "Mutation-test the green-on-arrival tests" that the mirror never mapped, so `kb-status` and audit check 14 cannot see them, and step 5 will not remove them. `ef4c…` ranks first on C2, above the new expected document (rank 3), and fourth on R1 and G2. Their content is carried by the first two sections of `mutation-testing.md`, reworded.
Fix: delete both, then rerun the golden run and compare pair by pair. Auto mode denied the delete, so the user decides; no other route. The sweep found no other stale copy. The deleted `6096554928834cdfa3b4087f349a5170` is also carried by the second section.

**F2. Major for the record, not a change to the files · fix: `teco` · verified by run.** C4 went from a floor-applied hit to a miss (0.4134 to 0.4561, floor 0.43), still rank 1. The equal total, 30/39, holds only because R5 gained one sibling in the same run. R5's gain follows from the replaced neighbour documents (inferred), so it is no improvement to set against C4. Ruling below.

**F3. Minor · fix: U6 · verified by reading.** The manifest key `_teco_coordination_techniques` now lists playbook documents, but `check_content_loss.py`'s usage example (line 94) still pairs that key with the stripped file. Drop or repoint the example when step 5 deletes the file. `claude/AGENTS.md` and `claude/README.md` still name the old file (already U6's). The new `_note` says 39 documents at migration; the array it replaced held 38 ids.

### C4: accept, and record it as a regression

- The plan's gate is "the step-0 pass level". As a total it is met (floor-applied 30/39 before and after; top-5 30 to 31). Pair by pair it is not. The record must say which reading was used; do not write "gate passed" alone.
- Cause, confirmed: without the `Event:` line the mirrored text sits at 0.4146, the old text's distance; with it, 0.4561. Moving the line to the end gives 0.4361, still a miss.
- The line is not uniformly harmful. Distance with it against without: C1 0.340/0.406, C2 0.321/0.305, C3 0.276/0.281, C4 0.456/0.415, C5 0.365/0.350. Lower is closer. Excluding `Event:` lines in the mirror would be a parser change in `coordination-graph`, a resync of all 42 documents and a second re-point, justified by one pair. I would not do it inside this item.
- What is lost in practice: an agent asking C4's question now gets nothing under the floor. `teco` still has the rule resident ("Your own rebuttal of a delegate is checked by no gate") and the pointer to `integration-verification.md` before overriding a delegate.
- Do not raise the floor, reword the C4 situation or re-point C4 elsewhere. File a backlog item: decide whether delivery metadata belongs in mirrored claim text, measured over more than five pairs. No rollback.

If the gate was meant pair by pair, that is the stakeholder's call, and the parser change is the route; rollback would not fix the cause.

### Golden pairs

C1-C5 test what they tested. Each new expected document is the section with the same heading and the same claim as the old one. C2's old target was a `cobb` split claim; the new one is the whole first section, which holds that claim. C2's hit is weaker until F1 is done. C1 missed before and after. D1 and D2 expect ids absent from the mirror (`graph-dba` KB, not this item), so two of the nine misses cannot hit.

### Content and what is solid

The old file is unchanged since the `738e5ec8` baseline the sentence mapping reads, and that check is green with the file stripped. No content loss found beyond the listed drops. The 42 manifest ids all exist and are current, one per playbook section.

### Proposed REVIEW.md lines

Target `REVIEW.md`, *Always check*. Source: U5 F2.

- A before/after gate on a scored set (golden retrieval, benchmark) is compared item by item; an equal total with one item lost and another gained is reported as a regression.

## U5b: `Event:` lines kept out of the mirrored claim text

**Verdict: approve with suggestions.** No blocker or major. The stakeholder chose this over accepting C4; it supersedes my U5 ruling on C4.

CPG: considered, not relevant — a ten-line change to one parser function, traced by reading its callers.

**Scope.** Working-tree diff of `coordination-graph/` without `kb-files.txt`, against the contract: a section's `Event:` line is not mirrored, nothing else about claims changes, files untouched. The shared mirror was read, not written.

**Checks run.** Offline suite: 1248 passed. `test_kb_live.py` on its throwaway stores: 12 passed. Old parser against new over the 20 registered files: 42 of 201 sections change, all in the seven playbooks, each by exactly its one `Event:` line; no warning changes, no duplicate claim. Against the live mirror: exactly those 42 sections differ by hash (`kb-status`: 42 stale), and no current document already carries a new claim's hash, so the resync should not auto-supersede anything. Nine mutants on a copy: six red, three survive (F1).

**No parser-version bump: the implementer is right.** `PARSER_VERSION` gates `:Source` skipping only. `kb-sync` runs every section of every file (`sync_file`) and skips one only when `sectionHash` and mode match; the hash is taken from the stripped body, and the mutant that hashes the full body is red. The hook skips a file whose bytes are unchanged, so it will not do the resync; `HISTORY.md` says so.

### Findings

**F1. Minor · fix: `coder`, `tests/test_kb.py` · verified by run.** Three clauses of the documented rule are unpinned: `^Event:` without the space, `.lstrip()` before the match, and `^Event: ` without the required text all pass. Adding a parametrized test that expects the claim text to equal `body.strip()` for `"Event:no space.\n\nBody."`, `"  Event: indented.\n\nBody."` and `"Event: \n\nBody."` passes on the shipped parser and reddens each of the three.

**F2. Minor · fix: `cobb`, `claude/teco/checks/check-coverage.py`, outside this change · parser side verified by run, checker side by reading.** A hard-wrapped `Event:` line is kept in the claim (by design, to spare prose), so a later rewrap of a playbook would put it back in the index with nothing reporting it: the checker's `^Event: (.+)$` accepts the first line of a wrapped one. All 42 are single-line today. Make the checker require a blank line or section end after the line.

### Still owed before GAL-F0053 closes U5

- Resync, then `kb-status` with no stale line. It replaces all 42 playbook documents, so the C1-C5 expected ids and the manifest ids in the U5 diff must be re-pointed again.
- Rerun the golden set and compare pair by pair with the step-0 record. C4's text then matches the old text, which measured 0.4146. C1 moves farther (0.340 to 0.406; a miss before and after). R5's gain may revert. None of this is a run result yet.

### U5 Pass 2 (2026-12-17, after the U5b resync)

**Verdict: approve.** The files and the resynced mirror are right. F1 of pass 1 stays open until the user deletes the two documents; it is not the implementer's to fix.

**Checks run.** `kb-status`: no stale, pending or unmirrored line, degraded only. The 42 manifest ids equal the mapping's playbook ids in order; all are current, fully embedded, without an `Event:` line, and their texts equal the parsed files (29 still `processing`, that is, extraction not finished). C1-C5 each expect the current document of the same heading. Golden set rerun read-only: same scores and hits as `final1.json`.

**Pair by pair, the gate is met.** Every pair has its step-0 hit status, top-5 and floor-applied; totals equal step 0 (30/39, 30/39). Against the pre-resync run two pairs differ: C4 is a hit again (0.4146, floor 0.43) and R5 is a miss again.

| Finding | Disposition |
|---|---|
| F1 two stale documents | Open: both still current. C2's new target now ranks first (0.3047), `ef4c…` second (0.3056). |
| F2 C4 regression | Superseded by U5b: fixed, verified by run. |
| F3 usage example, catalogs | Open, U6. The `_note`'s "39 documents" stands. |
| U5b F1, F2 (parser tests, wrapped `Event:` line) | Not rechecked here. |

**R5: accept it; change nothing in this item.** It equals step 0. Its missing sibling, `af28…`, is a `cobb` split claim of a `review-techniques.md` section that no KB section maps, while the mapped `kb-mirror` document `c275…` holds the same text whole. The top five chunks collapse to three documents, and third place goes to a `teco` playbook document (0.3162); before the resync its `Event:` line pushed that neighbour down and let `af28…` in at 0.3641. The pre-resync hit was therefore no improvement. Do not re-point R5 or tune any text now: that would move the baseline the gate compares against.

**Follow-up, outside this item.** The same condition reaches well beyond `teco`: apart from C1-C5, most expected ids in the golden fixture are mapped by no KB section (R5's pair read and confirmed; D1 and D2 are absent altogether; the others not examined). A backlog item for `cobb`: decide what happens to the pre-mirror split documents, and re-point the fixture with them.

**After the delete**, rerun the golden set once, pair by pair. Removing a competitor should not lose a hit (inferred).

## U6: audit check 16, gate nits, catalogs, kaizen

**Verdict: needs changes.** No blocker. Two majors: the live hook holds a brief that pastes the `ccg` answer as the playbook says to (a U1 defect on a line this unit edited), and check 16 passes a `selectors.tsv` that silently stops delivery. The `anchor-*` token is not too loose.

CPG: considered, not relevant — hook configuration, check scripts and Markdown; the one `ccg` renderer line was read directly.

**Scope.** Working-tree diff of the 13 files in the brief, against plan sections 8 and 9 (item 6) and the gate rulings naming U6. `claude/docs/manuals/` and `cpg/` belong to other sessions; `cpg/ccg/render/` was read only. No live hook run.

**Checks run.** `check-teco-playbooks.py --mutants` 11 of 11 red. `check-coverage.py` green, `--mutants` 89 of 89. `check-mapping.py` green (591 sentences). `test-inject-playbook.sh --mutants` 20 of 20 killed; with the `anchor-*` alternative removed on a copy, one cell is red. The new `check_content_loss.py` usage example run with `--live`: clean, 19 claims. `audit-team.sh`: check 16 passes; it fails on home paths (files under `cpg/`) and `coordgraph lint` (`falkor-chat/docs/BACKLOG.md`), neither in this unit.

### Findings

**F1. Major · fix: `cobb`, before U7 · verified by run.** The `ccg-impact-brief` predicate looks for `snapshotId`, but `cpg/ccg/render/text.py:27` and `markdown.py:27` print `Snapshot <id>, verdict log offset <n>.`; only the JSON form says `snapshotId`. The playbook prescribes `--format text` pasted verbatim, so the correct brief is denied (run: a brief carrying that line is held). No past dispatch in the local transcripts carries the line yet. The suite cannot see it: it feeds a hand-written `snapshotId: 4f2a`. Reported by the stakeholder from a parallel session; also M2 of `claude/docs/reviews/teco-coordination-manual.md`.

Predicate: keep `snapshotId` and add `\bsnapshot [0-9a-f]{32}, verdict log offset \d+` (the pattern is under `(?i)`). The id is 32 hex characters by `cpg/ccg/schemas/answer-v1.schema.json`. Run on a copy: the rendered line passes, "take a snapshot of the repo" is still held, 24 cells green. Do not accept `Snapshot <anything>`.

Change with it:

- `claude/teco/playbooks/selectors.tsv`: the predicate.
- `claude/scripts/inject-playbook.sh`: the denial's token list names the `Snapshot <id>, verdict log offset <n>.` line.
- `claude/teco/hooks/test-inject-playbook.sh`: a pass cell with the line exactly as rendered, a held cell for "snapshot" in prose, and the new token in the denial-text cell. The first must go red on the old predicate.
- `claude/teco/playbooks/ccg-impact-brief.md`, "its stamp (`snapshotId`)": name the printed line. Re-sync the mirror and run `check-mapping.py`.
- Plan section 11's "conforming" regex (and section 3's row): the plan is not edited, so record the new pattern, with `anchor-(ambiguous|unresolved)`, as a gate ruling in the coordination ledger. Without it the measurement counts correct briefs as non-conforming.
- `claude/docs/manuals/teco-coordination.md` (`tico`): remove the "Known gap" paragraph once fixed, and add the `Snapshot` line and `anchor-*` to the table row.
- `teco.md`: no change; it names no token.

**F2. Major · fix: `cobb` · verified by run.** Check 16 compiles only the tool regex. Four planted rows leave it at rc 0 while the hook silently delivers less:

| Planted in `selectors.tsv` | Lost |
|---|---|
| bad matcher regex, `integration-commit` row | the commit delivery (`re.search` is outside the per-row `try`, so the error ends the whole run) |
| bad predicate regex, `ccg-impact-brief` row | that playbook |
| bad scope regex, `mutation-testing` row | that playbook |
| tool regex `Bsh` | that row |

Its docstring says a bad row is where this check sees a fault, and the hook is fail-open. Fix: compile columns 2, 3, 5 and 6 (skipping `-`), require the tool regex to full-match one of `TOOLS`, and add one mutant for each of the four. The first two were run as a patch on a copy: all four plants give rc 1, the real tree rc 0.

**F3. Minor · fix: `cobb` · verified by reading the hook.** The new `claude/AGENTS.md` bullet says the hook denies "that call once" and "checks nothing". For the two predicate classes it checks the brief and denies up to three counted times, plus siblings (`COUNTED_MAX`, `verdict`). This file is always loaded. The bullet also restates the script header ("silent for any other agent", "fail-open"), against root `AGENTS.md`'s cite-the-home rule. Fix: "delivers a playbook at the tool call that needs it, by denying the call with the playbook as the reason (a predicate class is held until the brief carries its token, within a bound)", then the wrapper, selectors, contract and test pointers; drop "It checks nothing".

**F4. Minor · fix: `cobb` (`teco.md` and the playbook) · verified by run and reading.** `anchor-unresolved` can come with no candidates (`unknown-name`; one past dispatch in the transcripts reports exactly that). Such a brief now passes with no impact answer and no CPG line. `teco.md` says to pass candidates on, and there are none. Fix: add "with no candidates it counts as no answer: write `ccg unavailable` and add the CPG line". The denial text's "with the candidates" is not something the predicate checks.

**F5. Nit · fix: `cobb`.** `claude/README.md`: "One hook is not a guard: ... Another is ... `SessionStart` hook, [...] (...), brings FalkorDB" says one, then another, and lacks "which" before "brings".

**For U8.** Besides `coordination-graph/kb-files.txt:18`, `claude/cobb/scripts/flag_split_candidates.py:117` has a usage example that runs on the file to be deleted.

### Rulings asked

- **Is the `anchor-*` token too loose?** No. Of 181 dispatches to the four roles in local transcripts, 6 mention `anchor-ambiguous`/`anchor-unresolved` and 4 would pass only because of it; the excerpts of all 4 report a real `ccg` result. A brief that merely discusses the error codes would pass, but the same already holds for `snapshotId`, and the hook is a reminder, not a gate. F4 is the one real gap.
- **Catalog statements:** true against the tree (teco's frontmatter hooks and matchers, seven playbooks, the pointer lines, six guard cores) except F3 and F5. `claude/docs/manuals/agent-team.md` needs no change for the old file's name.
- **Context-file convention:** no line in `claude/AGENTS.md` is over 700 characters. It grows from 3,472 to 3,579 words, already over the ~2,500 smell; F3's trim is the cheap part to give back.

### Gate items carried to U6

Both size-budget pairs (7,436 and 7,313 characters), the U2/U4 nits, the U5 F3 minors (the manifest's 38 matches the old array) and U5b F2 are done. `wc -w`: `teco.md` 9,123 to 7,098; old techniques file 5,752, playbooks 5,344. The kaizen entries' figures match.

### What is solid

The checker measures bodies the way the hook does and groups by shared tool, so a new row joins the budget without an edit. The new `check-coverage.py` rule and its mutants do what U5b F2 asked, and its docstring now claims only what is checked.

### Proposed REVIEW.md lines

Target `REVIEW.md`, *Always check*. Source: U6 F1.

- A pattern that accepts another program's output is tested on text that program emits (run it, or copy it from the emitting line), never on a hand-written stand-in.

### Open questions

None.

### U6 Pass 2 (2026-12-17)

**Verdict: approve with suggestions.** F1-F5 are fixed. One new wording finding in the F4 sentence.

**Run.** `test-inject-playbook.sh --mutants`: 26 cells green, 22 of 22 mutants red. `check-teco-playbooks.py --mutants` 15 of 15; `check-coverage.py --mutants` 89 of 89; `check-mapping.py --mutants` 462 of 462. `audit-team.sh`: checks 14 and 16 pass; the two failures are the same as in pass 1. Real renderer output: `render_text` and `render_markdown` over `cpg/tests/golden/answer-ac1.json`, fed to the registered wrapper. A live `ask` was not possible (`ccg` store not reachable; not started).

| Finding | Disposition |
|---|---|
| F1 rendered stamp line held | Fixed: both rendered answers pass, whole and stamp line alone, with no `snapshotId` in either; "take a snapshot of the repo" is held. Both new mutants (old predicate, any "snapshot") are red. |
| F2 check 16 misses bad rows | Fixed: my four plants now give rc 1 (the hook still loses the delivery, as expected), the real tree rc 0. |
| F3 "once", "checks nothing" | Fixed: the bullet states the hold and drops the restated header facts. `claude/AGENTS.md` is 3,569 words. |
| F4 no candidates | Fixed in `teco.md` and the playbook; wording below (F6). The predicate still passes a brief that only names `anchor-unresolved` (run), accepted: the resident sentence now tells teco to add `ccg unavailable` and the CPG line. |
| F5 README sentence | Fixed. |
| U8 usage example, section 11 regex | Both recorded as rulings in the coordination ledger. |

**Manifest ids.** `38d01471…` and `45d78365…` became `7b219b02005040ceb60d368a87e5e444` ("Get the `ccg` impact answer ...") and `31f4fc4040444a29b1ac900f012b3f68` ("`ccg` errors: ..."): the two edited sections, at the same positions. Both new documents are current and ready, the old two are gone, no tracked file outside `reviews/` cites an old id, and audit check 14 reports no stale section.

**The fixes against each other:** the denial's token list, the predicate, the playbook's stamp bullet and the ledger ruling name the same forms. The added text fits the budget (Agent pair 7,627 of 9,000).

**F6. Minor · fix: `cobb` · verified by reading.** The F4 sentence, in `teco.md` and in the playbook, reads "An error that carries no candidates counts as no answer". A `bad-request` carries none either, and the next sentence gives it one corrected retry, so the two conflict. Say "Either of these two with no candidates counts as no answer". A playbook edit needs a re-sync and another manifest id.

**Still open, not U6's code:**

- `claude/docs/manuals/teco-coordination.md` still shows the gap (table row, "Known gap" paragraph, and the "known `Snapshot` gap" clause near line 370). The row also needs the `anchor-*` forms. `tico`, per the ledger.
- The two stale documents of U5 F1 (`ef4c32cc…`, `9b4b886d…`) are still current (read from `ws:agent-team`).

## U8: the old techniques file deleted (plan section 7 step 5)

**Verdict: approve with suggestions.** Nothing that runs depends on the deleted file. F1 and F2 are records owed before feature close, not changes to this diff.

CPG: not applicable — no impact graph requested for this unit; no CPG covers `claude/`.

**Scope.** The uncommitted change to the eight paths of the U8 brief, against `HEAD` 56cb994d. Other dirty files were not reviewed.

**Checks run.**

- Unfiltered sweep of the repo (all extensions, `.git` excluded) for `coordination-techniques`, plus a prose-synonym grep outside `docs/`. No agent prompt, hook, selector, setting, skill, manual or registry names the file.
- `check-mapping.py --mutants`: 591 sentences green, 462 deletions, 0 survived. The old file's sentences come from `git show 738e5ec8` (an ancestor of `HEAD`), and a destination pointing at the missing file would read as an empty set and fail.
- `check-coverage.py --mutants`: green, 89 mutants, 0 survived. `check-teco-playbooks.py`: green.
- `audit-team.sh`: FAIL, only on the two known items (11 home-path lines, all under `cpg/`; `falkor-chat/docs/BACKLOG.md:169`). Checks 14 (19 registered paths, mirror clean) and 16 pass.
- `flag_split_candidates.py` selftest 3/3 and the new usage example runs; `check_content_loss_selftest.py` 26/26.
- `cpg/tests/test_gate_run_ask_semantics.py` and `test_withheld_shapes.py`, which read the dev lists that cite the old file: 329 passed. `coordination-graph/tests/test_kb*.py`: 127 passed, 12 deselected.
- `ws:agent-team`: `ef4c32cc…` and `9b4b886d…` are now absent (positive control `8e4c830c…` returned current and ready).

**Left referencing it, correctly:** `checks/{sentences.py,mapping.tsv}` (baseline and DROP rows), the path-keyed entries of `kb-claim-manifest.json`, the provenance clause at `claude/analyst/review-techniques.md:1746` (a mirrored claim; editing it forces a re-sync for no gain), kaizen files, `coordination-graph/docs/HISTORY.md`, gated documents, and `cpg/eval` gold lists and results (plan section 1.4; `eval/results/co3/co3_dev.py` is a recorded one-off that would not find the file if re-run).

### Findings

**F1. Minor · fix: `teco` · verified by grep.** Plan section 1.4 rules that the `cpg/eval` files stay and that "the ccg ledger gets a note that the cited path was dissolved". I found no such note in `docs/plans/connected-code-graph*coordination*.md`, `docs/BACKLOG.md` or `docs/HISTORY.md`. Without it, a later eval run at a commit after this deletion meets two dev gold consumers that no longer exist, with no explanation. Fix: add the note, naming `ac5-http.jsonl` line 1 (`GET /health`) and `ac5-scripts.jsonl` line 23 (`mcp_tool query`).

**F2. Minor · fix: `teco`, then `architect` · verified by reading.** `docs/plans/agent-reading-cost.md` is `active`, its ledger shows only design units, and section 1 (line 86) still lists `claude/teco/coordination-techniques.md` "A delegate's edits can vanish mid-run" as a home of the docs-only commit-once rule, which unit C4 retargets. That text now sits in `claude/teco/playbooks/delegate-recovery.md:78` (also `integration-commit.md:17`). Not editing the plan here is right (split plan section 1.5), but an implementer of C4 would miss both homes. Fix: record the two new homes in that plan's ledger, for the next plan revision.

**F3. Nit · fix: `cobb` · verified by run.** `flag_split_candidates.py:89` says the run against the retired file, "before its retirement", flagged 2/37 sections. That is its 37-section state (`6f4cf023`, `6d834f0d`); the last version flags 3/40, the third being "Environment readiness". Say "at its 37-section state".

**F4. Nit · fix: none needed · verified by query and grep.** A `:KbFile` node for the deleted path remains in the `coordination` graph, with no sections; `kbsync.py` deletes only `:KbSection` nodes. I saw no check that flags it.

The comment in `sentences.py`, the docstring edit in the selftest and the three kaizen edits are true. One looseness: cobb's history entry lists what keeps references and leaves out the `review-techniques.md` clause and `claude/teco/checks/`.

The ledger still reads "Still open: the stakeholder's manual deletion" of the two documents. They are gone; I found no record there of the golden rerun that was to follow, so record it or run it before close.
