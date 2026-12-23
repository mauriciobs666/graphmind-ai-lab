# Review: feature close of GAL-I01-D0005 (spec update and hook wording)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-I01-D0005

## Scope and verdict

Reviewed, all uncommitted:

- The spec update: `docs/DESIGN.md` §8.3, §9, §11, `docs/FORMATS.md` §9, `README.md`, `AGENTS.md`, `docs/BACKLOG.md` (GAL-F0038, GAL-F0078) and `skills/agent-maintenance/SKILL.md`, against `git diff 7c6cb0c4 -- coordination-graph/coordgraph`.
- The code and tests changed since `d9e65cb2`.

Paths are relative to `coordination-graph/` unless they start with `skills/`. Nothing ran against 6379 or 8200.

**Verdict: needs changes.** The retry contract in the spec matches the code in almost every point run, and no contract the diff changed is contradicted, so there is no blocker. M1 must be fixed before the close: the recovery command named after a guard refusal does nothing for a KB file and exits 0, and DESIGN §8.4 now contradicts §8.3. The minors are short text or message edits.

CPG: considered, not relevant — no graph is loaded for this component; the few modules involved were read directly and executed.

## Findings

### M1 — major (verified: run). After a guard refusal, the named command never mirrors a KB file

- `commands_hook._refusal`, DESIGN §8.4 and the README guard-refusal bullet name `coordgraph sync <file>`; the last two add `sync --all`.
- Run on the fakes: a KB edit is refused, then the guard is fixed. `sync kb/a.md` prints `skipped … not a covered file` and exits 0. `sync --all` exits 0. Neither posts anything. The refusal queues nothing and the shell advances the stamp on exit 2 (read), so the claim stays stale until the next edit or a manual `kb-sync`.
- `skills/coordination-graph/SKILL.md` rule 3 has the same error and more reach. It lists "registered KB file" as covered, then says `coordgraph sync <file>` forces the sync, and to run it when no hook report appears.
- **On the scope question:** the text is older, but it belongs in this close. §8.3 now says "`sync` skips one", so §8.4 contradicts it, and root `REVIEW.md` counts a carried-over contradiction as a new one.
- Fix: in all four places name `coordgraph kb-sync <file>` for a KB file, and say `sync --all` covers coordination files only. For `_refusal` I ran "`coordgraph sync <file>` (`coordgraph kb-sync <file>` for a KB file)" on a copy: no hook test changed result. No test pins this text, so add one that refuses a KB path and expects `kb-sync`.

### m1 — minor (verified: run, fakes and live). When the last allowed attempt fails, a retry is still promised

- The attempt that uses up the limit prints `a submitted document failed or vanished before embedding`. The hook then says "it is retried automatically"; `kb-sync` and `kb-finish` say "retried by the next `kb-sync`". All are false: the next run holds. The true message comes one run later.
- In the live run the embed failure outlasted the 15 s budget, so `kb-finish` printed the false line. It normally runs detached, so only `hook.log` gets it.
- DESIGN §8.3 ("a KB section at its retry limit is not promised a retry") is false for that one run.
- Fix, tried on a copy: when the failed attempt's count has reached the limit, append the hold text to the outcome detail in `_sync_locked` and `_finish_one`, except after a refund. The hook and `kb-sync` closings were then right at once; I did not re-run the `kb-finish` one.
- One test must change: `test_a_file_with_a_held_and_another_incomplete_section_gets_both_closings` plants `retry_max = 0`, where a first submission is already at the limit. Alternatively, qualify the §8.3 sentence.

### m2 — minor (verified: run). For a pending section the hook names a command that does nothing

- The closing reads "retried automatically, or run `coordgraph kb-sync <file>` once the cause is back". Nothing is down, and that `kb-sync` answers `pending … left to `kb-finish``. The launched `kb-finish` is not mentioned.
- "Retried automatically" is true: a later `retry-failed` finds the section unchanged and records the file.
- Fix, tried on a copy: add a clause such as "a pending section is completed by `coordgraph kb-finish`, already launched". It printed correctly. Keep the retry clause, because `pending` also covers a lease held by another actor.
- A `refused` section also gets "once the cause is back", although only an edit helps. Its own line says so, so this is optional.

### m3 — minor (verified: run). GAL-F0078 misses a fourth case, and DESIGN §9 calls the list complete

- A claim **moved one way** to another heading, or a bullet moved to another section, goes from 1 searchable document to 0 when the embed fails. It is neither a rename nor an exchange.
- When a bullet moves from A to B, A ends `synced` and only B is flagged `stale`.
- The backlog says "in three cases". DESIGN §9 says "The cases where a claim is not served throughout are GAL-F0078".
- Fix: widen the third bullet to "a claim that moves to another section (one way, or two headings exchanging)". In DESIGN write "known cases".

### m4 — minor (verified: run). Two sentences of the retry budget are too absolute

- "The first submission … of a re-ingest … is never held" is false when the same text already spent its budget. A `failed-doc` at its limit whose document then goes missing is held by `kb-reconcile` with 0 posts. Suggested: "is not an attempt unless this text already has a budget".
- "It starts over when **`kb-sync`** sees another text" is too narrow. `kb-reconcile` cleared a spent count for another text in the same way. Suggested: "when a sync of the section (any command)".

### n1 — nit (read). Facts stated twice in the spec set

- The defaults 3, 1800 and 4 are in DESIGN §9 and in the §11 table. All copies are correct. Keep them in §11.
- When the count is written, kept and cleared is in DESIGN §9 and FORMATS §9. FORMATS could keep the field meanings and cite §9 for the rest.

### n2 — nit (verified: run; exit code read). Small gaps

- `kb-reconcile` exits 2 for `degraded`, `orphan` and `non-current`. DESIGN §9 lists only `pending`, `refused` and `failed` as exit 2, §5 says "any result to review" without naming them, and the README exit-code line omits them. This matters more now that a re-ingest can end `degraded`.
- With `COORDGRAPH_KB_RETRY_MAX=0`, `kb-status` says "`kb-sync` retries it (no retry yet; limit 0)" while `kb-sync` holds it.

## Answers to the brief's questions

**Numbers and quoted text.** With a sync every minute and embeds that always fail:

| Start | Posts | At minute |
|---|---|---|
| New text | 4 | 0, 1, 31, 91 |
| Missing document, `kb-reconcile` | 4 | 0, 1, 31, 91 |
| Mapped `failed-doc` | 3 | 0, 30, 90 |

This is what §9 states: 3 attempts, no wait before the first, then 1800 s doubling. The limit and backoff hold texts and the `kb-status` limit form match the output. The run-cap text and the other `kb-status` forms were compared with the source only.

**Operator route, followed literally** through the real CLI, on an ephemeral FalkorDB and a scratch falkor-chat:

- `kb-sync` with the two printed settings: `synced`, exit 0.
- For a hold printed by `kb-reconcile`: `kb-sync` with the settings does nothing and exits 0, `kb-status` is clean, and `kb-reconcile` with the settings ends `re-ingested`, exit 0. DESIGN and README say so.
- On the shared instance the command also needs `--confirm coordination` or the standing variable. The hold text does not say it; without it the command refuses loudly.

**Hook messages.**

| Case | True? |
|---|---|
| Held only | yes |
| Held plus another failure in the same file | yes |
| Coordination file failed plus KB file held | yes |
| Coordination plus KB files, FalkorDB down | yes (existing test) |
| Pending | partly (m2) |
| Last attempt just failed | no (m1) |

**Backlog.** `lint docs/BACKLOG.md` reports 0 errors. The two items do not overlap: GAL-F0038 is about judging a mapped document, GAL-F0078 about replacing one. The statements I checked are true apart from m3; the MCP parallel-jobs edge is taken from the first review. I found nothing dropped: m3, m4, n2, n3 and n4 of the first review are done, and its backlog notes are recorded. The slow automatic retry is an option in GAL-F0078.

## What is solid

- §9 now has one rule for submitted documents and one for mapped ones, and both match `submission_state` and `_mapped_state`.
- The new hook branches are well tested: six mutants of `_message` and the `held` bookkeeping were all killed.
- The updated sections carry no change history and keep their numbering.

## Checks run

- Offline suite on the tree: 1427 passed, 1 failed (`test_migrate.py`, the known one).
- Probes, mutants and trial fixes ran on copies outside the tree. The committed live tests were not re-run; one live probe of my own passed.
- The trial fixes were run against `test_hook_sync.py`; m1's also against `test_kbsync.py` and `test_kb_cli.py`. The only failure was the test named in m1.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check*:

- **Keep the line the first review proposes** (retry counter against every error after the commit). It changes what a reviewer does, and no test or hook enforces it for other components.
- New (source: M1, m2, and n2 in Pass 2 of `coordination-graph/docs/reviews/kb-sync-extraction-failed.md`): "A message, spec line or skill that names a recovery command is checked by running that command once for each kind of subject the message can be about (each file class, each state). A command that exits 0 and changes nothing is a finding, and every other copy of the instruction is swept, skills included."

No line in the file is now enforced elsewhere, as far as I read, so I propose no prune.

## Open questions

None.

## Pass 2 (2026-12-23)

**Scope:** the working tree against `d9e65cb2` for `coordination-graph/` and `skills/`. **Verdict: approve with suggestions.** No blocker or major is open. m5 is a small code fix I would make before the close.

CPG: considered, not relevant — no graph is loaded for this component; the few modules involved were read directly and executed.

### Earlier findings

- **M1: fixed.** `_refusal`, DESIGN §8.4, README and `skills/coordination-graph/SKILL.md` rule 3 name `kb-sync` for a KB file. New tests run the named command and the other one for each kind of file.
- **m1: fixed.** The attempt that uses up the budget prints the limit text in the hook, `kb-sync` and `kb-finish`; a refunded attempt does not.
- **m2: fixed.** Pending and refused sections have their own clause, and "once the cause is back" is gone from both.
- **m3: fixed.** GAL-F0078 covers a claim that moves one way; DESIGN says "known cases".
- **m4: fixed.** Both sentences match the code.
- **n1: fixed.** The defaults are only in §11; the write, keep and clear rules are only in DESIGN §9.
- **n2: fixed.** The `kb-reconcile` exit codes are in §5 and README, and `kb-status` with a limit of 0 says what `kb-sync` does.

### New findings

- **m5 — minor (verified: run). `kb-finish` can still name the wrong command.** `_was_reingest` returns false as soon as one mapped document needs a retry. Take a split section with one document missing (or mismatched) and another one `failed-doc`:
  - `kb-reconcile` submits both, `kb-finish` gives up and names `kb-sync`. That `kb-sync` re-posts only the `failed-doc` one, ends `synced`, and `kb-status` prints nothing, while the missing claim has 0 searchable copies. `kb-reconcile` repairs both. The same happens at the retry limit.
  - The older message always named `kb-sync`, so this is not a regression.
  - Fix, run on a copy: in `_was_reingest`, replace the `_mapped_state` test with the condition `_verify` uses, that is, any mapped document that is absent or whose hash differs. In the failing cases `kb-finish` then names `kb-reconcile`, which restores every claim; the other cases keep their command, and the three KB and hook test files stay green.
  - No current test would catch this fix being wrong, so add the mixed case (missing or mismatched, plus `failed-doc`) and run the named command in it.
- **m6 — minor (verified: run). DESIGN §9 omits the refused case for `kb-sync`.** The `kb-sync` bullet says an incomplete run is completed by `kb-finish` or the next `kb-sync`, except at the limit. For a refused section the command now prints only "a refused section stays out until its duplicate claim text leaves the file". Add that case to the sentence.
- **n3 — nit (verified: mutants survive).** Two conditions of `_was_reingest` have no test: dropping `not intact`, and dropping the comparison of the pending text with the mapped one. For the second, add an edited text whose mapped document is missing: `kb-sync` must be named, because `kb-reconcile` skips a section whose text changed (read).

### Checks asked for

- **Named commands, run per subject.** On the fakes I ran the command `kb-finish` names for nine section states, below and at the limit. It settled the submitted text except in m5. In one more case, an edited split section with an unrelated missing document, `kb-sync` settles the edit and leaves the missing one. That is the documented blind spot (§9: only `kb-reconcile` sees it), not a wrong message.
- **Hook closings and `_command`.** The new tests cover each kind, several mixes, a coordination file next to a KB file, and a refused first run. I read them and they can fail: 11 mutants of the new code, 9 killed, the other two are n3.
- **`_retry_note` with a limit of 0:** right; the settings it prints allow one attempt.
- **`docs/hook-settings.md`:** the three places are right. `sync` skips KB files, and `kb-sync` without a path takes every registered one.
- **The two documents left for their owners are wrong for KB files:**
  - `claude/AGENTS.md`, "runs `coordgraph sync <file>` itself": does nothing for a registered KB file. Name `kb-sync` for those, or only cite the skill.
  - `claude/docs/manuals/agent-team.md`: "or at once with `sync --all`" (re-enabling the hook) and "or run `sync --all`" (guard refusal) both leave KB files out. The ledger advice is right. The same section also says the hook is "not registered yet", which is out of date: README and DESIGN §8 say it is registered.
- **Sweep.** An unfiltered `git grep` for the `sync` forms, outside kaizen, reviews, test reports, history and tests, found no other live text with this error. The remaining hits speak of ledgers, backlogs or drift, which `sync` does cover, or are plans and other process records.
- **Suites.** Offline: 1462 passed and the known `test_migrate.py` failure. Live `test_kb_live.py` and `test_hook_live.py`: 25 passed. `lint docs/BACKLOG.md`: 0 errors.
- **Growth-stops check:** not applicable to the live spec, README or backlog. The ledger's change is a status update.
