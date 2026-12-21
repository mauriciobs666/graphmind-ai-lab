# Dashboard D4b (Blocked, drift, assembly): implementation gate

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

## 1. Scope and verdict

Unit D4b of `dashboard/` against `docs/plans/dashboard.md` §3.1 (Execution rows, coverage line, FR-11), §3.3, §3.4, §5 row D4b, §6 and `docs/requirements/dashboard.md` (FR-7, FR-10, FR-11, AC-4, AC-8, AC-9). Files: `dashboard/dashboard/checks/{blocked,drift,coordination}.py`, `tests/{test_blocked,test_drift,test_coordination,coordfakes}.py`, `tests/live/test_coordination_live.py`. D4a (`docs/reviews/dashboard-d4a.md`) is the baseline; D3/D6 files ignored. Root `REVIEW.md` applied.

**Verdict: needs changes.** One blocker: the working tree currently contains a leftover mutation, `return []` at `dashboard/dashboard/checks/drift.py:48` (first statement of `collect_drift`), that disables drift detection and the empty-graph sentinel. One major: Waiting reads "clear" over a half-synced graph. Once the leftover line is removed the unit is otherwise sound.

CPG: considered, not relevant — no `cpg_dashboard` graph is loaded; new untracked code.

## 2. Findings

### B1 (blocker). A leftover mutation is in the tree: `drift.py:48` `return []`

Evidence: `sed -n 44,50p dashboard/dashboard/checks/drift.py` shows `return []` directly after the docstring, so `Parser.for_root`, `drift.check` and the sentinel are dead code. mtime 23:31:21 (same instant as `blocked.py`, which I diffed against my earlier reading and found unchanged). Effect, measured on the tree as found: offline `tests/test_drift.py` + `tests/test_coordination.py`: **12 failed**; live `test_coordination_live.py`: **3 failed** (planted drift not shown, empty graph reads clear, real-tree positive control sees no drift). With the one line removed on a scratch copy: 60 offline passed (D4b files), 149 passed over D4a+D4b files, live 4 of 5 passed (the fifth, the real-tree control, needs the real root; run separately below). The full offline suite was 667 passed, 18 deselected, ruff clean, before the line appeared.
Fix: delete the line, rerun the whole suite and the live file, and check the rest of the tree by hash against the intended content (D4b files `blocked.py`, `coordination.py` read in full here: no other anomaly). The mutation harness should work on a copy; a hung run that cannot restore must not be able to leave the real tree edited.

### M1 (major). Over a half-synced graph the Waiting area says "clear" while its sources are missing

The sentinel (`drift.py:51-54`) only fires at `Source` count 0. With some sources present, drift appears only as a `graph-drift` finding in Execution; `collect_waiting` reads whatever is in the graph. Reproduced on a throwaway container (scratch copy of the fixed code): a tree with an unsynced `a/docs/reviews/r.md` whose verdict is "needs changes" gave `waiting: ('clear', 0)`, `execution: ('problems', 3)`; after `sync` the review appeared in Waiting. The page is not all-clear overall (FR-11 is met), but the Waiting heading renders "Nothing to report" while the owner's item exists unseen: the false all-clear that FR-10/AC-8 forbid for a source that cannot be read in full.
Rule to implement: in `collect_drift`/`CoordinationCheck._collect`, when any drift entry (`changed`, `unsynced`, `gone`, `stale-parser`) is a source Waiting reads (path under `*/docs/reviews/`, `*/docs/requirements/`, or a `-coordination.md` ledger, matching what `Q_PAUSED`/`Q_READY`/`Q_REVIEWS` read), add a Waiting-area finding (kind `graph-drift`, same text, "Waiting may be incomplete: N file(s) not yet in the graph") in addition to the Execution one. Alternative: make the Waiting area `unreadable`. A finding is the lighter choice and keeps the items that are present. Tests (round before): an unsynced review beside a synced tree must leave Waiting non-clear, mutant: Execution-only emission; and an unsynced backlog file must not add a Waiting finding (near miss).

### m1 (minor). Silent-argument mutants that survive the 60 D4b tests

Ran 23 mutants on a scratch copy; 19 killed (`require_populated`, timeout classification, coverage dropped, `depends_on`, sentinel, parse-error log, area, unit statuses, item words, finished word, `open is True`, unresolvable counted as blocked, not-recorded skipped, unmet mapping, extra line, registry check, status-text masking, `recorded` counter, self-reference exclusion). Survivors: (a) `timeout_s` default 12.0 changed to 120.0 (the scheduler reads `check.timeout_s`, `scheduler.py:111`, and the §3.5 budget assumes 12); pin the default, or take it as a required argument from config in D7; (b) `blocking[:1]` (only the first open blocker is listed); (c) item `title` redaction (`free_text` to `plain` in the blocked-item detail); (d) `MAX_LISTED` (the character budget governs in practice; keep or drop it). Add one test each for (a) to (c).

### m2 (minor). Fixture clock

`test_real_tree_positive_control` depends on the real tree currently having an unsynced file. It held when I ran it by hand (below) but will fail the day the owner syncs; make it skip, not fail, when the real tree shows no drift, or plant one in a scratch tree.

## 3. Answers to the specific questions

- **Independent recount (my own queries, not the code under test).** Blocked units: units in non-archived ledgers with status queued/paused/in-flight: **1** (`docs/plans/dashboard-coordination.md` unit "D7, D8", queued; the ledger has no Needs column), blocked 0. Open items with marker word proposed or in-progress: **204** (192 + 2 + 4 + 1 proposed, 4 + 1 in-progress; 231 open in total minus deferred, rejected and one marker-less); `dependsOn` set on **0**. Expected coverage "Needs recorded on 0 of 1 units; Depends on recorded on 0 of 204 items". The check on the real repo returned exactly that line, no blocked finding, no extra line.
- **Drift on the real tree** (code with the leftover line removed): one finding, "Coordination graph is behind the files (1 file)", `docs/reviews/connected-code-graph-td-red-tests.md (unsynced)`; coordgraph's own `drift.check` independently reports 648 sources and the same single entry.
- **Empty-graph sentinel.** An existing graph with no `Source` rows over a populated tree is `graph-unreadable` in both areas (live test and offline test pass with the line removed); an empty tree over an empty graph is not a false alarm. A *partially* populated graph is M1.
- **No-write snapshot.** Whole `.work-items/` and git common dir (names, sizes, mtimes, sha256, listing; objects excluded) before and after one full real-repo cycle: **identical**. Offline guard test with the `read_state` positive control also passes.
- **Hang and connection growth.** A server that accepts and never answers made each cycle return `timeout` after 5.0 to 5.9 s, inside the 12 s scheduler budget; refused connections return immediately (`graph-unreadable`). The client has no explicit close, but refcount collection releases it: 200 healthy cycles (30 s) held fds at 4 to 11 and established connections at 8 to 22, returning to 4 and 8 after `gc.collect()`; 100 refused cycles added 0 fds. Hung-cycle client fds could not be separated from my in-process fake server's accepted sockets, so that case is a bound. Residual: a slow server answering each of about ten statements just under the 5 s socket timeout can exceed 12 s in total; the scheduler's abandonment is what bounds it (a D2 property, not tested here).
- **Extra "could not be resolved" line.** Acceptable and in the spirit of plan §3.3 (unknown tokens counted): it appears only when a count is non-zero, is plain text with no problem class (killed by the mutant that removes it), and keeps the required first line verbatim. The plan's coverage row should name it; architect's note.
- **Leftover mutation.** Found, see B1. `ruff check` and `ruff format --check` were clean when run; they cannot see this kind of edit.

## 4. What is solid

`coordination.py` has one failure funnel (any exception becomes a fixed `ReasonClass`, raw text to the log only) and builds its identity reader at construction so a foreign `wilib` refuses at start. `blocked.py` evaluates exactly the set the coverage line counts, uses coordgraph's own `needs_for`, treats a rejected dependency as finished and a deferred one as blocking, and raises instead of reading "nothing blocked" when the registry is missing. Drift lists repo-relative paths, bounds its detail, and keeps parse-error text out of the finding. The scratch-repo live test builds blocked, near-miss, unresolvable and archived-ledger cases and checks each.

## 5. Open questions

For the architect: confirm M1's rule (Waiting-area drift finding for review/requirement/ledger sources) and add the coverage extra line to plan §3.3.

## Pass 2

**Verdict: approve with suggestions.** B1 and M1 are fixed; no new blocker or major.

Tree state, by execution: `blocked.py`, `drift.py`, `coordination.py` read in full, no leftover mutation (`drift.py` has no stray `return`; `blocked.py` and `coordination.py` match the logic I read in Pass 1); `ruff check` and `ruff format --check` clean; full offline suite **694 passed** (19 deselected); live `test_coordination_live.py` + `test_waiting_live.py` on a throwaway container **10 passed** (this includes the real-tree control, now a skip-or-pass).

Dispositions:
- **B1 fixed** (line gone; whole suite green).
- **M1 fixed.** Reproduction re-run on a throwaway container (scratch tree, unsynced needs-changes review): Waiting `problems`, count 1, one `graph-drift` finding titled "Waiting list may be incomplete: the graph is behind 1 file it reads"; Execution `problems` with its own drift finding; both ids distinct. Near misses: an unsynced backlog file adds a drift finding in Execution only; after `sync`, Waiting shows the real `needs-changes` and Execution drops drift. A tree with nothing drifting: Waiting `clear`, count 0, no findings (the all-clear path of AC-4 is not disturbed); the page's `clear` guard (`app.js:226`) requires count 0 and no findings, so "Nothing to report" is intact.
- **Accounting.** `compose` counts findings per area (`compose.py:120`); the new finding is one in Waiting and the old one one in Execution, so each chip is right for its area. `app.js` has no cross-area total (only the per-area `count`), so no double count in a chip; one cause appearing once per affected area is the intended reading.
- **m1:** timeout default, `blocking[:1]`, item title masking: now killed. `MAX_LISTED` still survives (the character budget governs; delete the constant or pin it). **m2** fixed (skip).

New mutants (14 on the Waiting finding and kinds): killed: each kind dropped from or added to `WAITING_KINDS` (`ledger`, `requirement`, `review`, `backlog`), area swapped, shared key, `behind` emptied, sentinel `and parser.found` removed. **Survivors (minor):** the Waiting finding's `count` field and its title count taken from all drifts instead of the Waiting-read ones; the per-file state text (`(unsynced)`) dropped; `plain()` removed from the path. All three are only observable with a mixed set (one review plus one backlog drifting) and a control character in a path; add one test with a drifted review and a drifted backlog asserting the Waiting finding says "1 file" and lists only the review with its state, and one planted control character in a drifted path.
