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
