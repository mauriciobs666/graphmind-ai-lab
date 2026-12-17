# Review: TD-3, oracle runner test and record `ccg-oracle-v5`

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001

## Scope and verdict

Reviewed against HEAD `1e98a808`: the untracked `cpg/tests/test_oracle_runner.py` and the one line added to
`cpg/eval/preregistration.jsonl`, for the `docs/BACKLOG.md` C-1001 bullet "`ccg-oracle-v5` and a runner test".

**Verdict: approve with suggestions.** No blocker or major. One condition on the commit: the record and the test go in
together (or the test first), because v5 pins a file that HEAD does not hold yet.

CPG: considered, not relevant — a one-file test and a one-line record, read directly.

## Findings

1. **minor. The new file does not pin the up-front refusal.** Deleting the `return 3` of the first `check_fence` in
   `oracle_runner._run` leaves all 4 tests passing: the check inside the loop refuses again, but only after `Ctx` and
   `prepare_export` have run. The per-phase fence itself is pinned. The existing
   `test_runner_refuses_through_the_fence_before_creating_anything` (`cpg/tests/test_oracle_capture.py`) should catch
   this mutant (read, not run: one of its inputs names a forbidden port).
   Suggestion, if the new file should stand alone: add
   `assert _run_phases(tmp_path, monkeypatch, refuse_at=1) == (3, ["fence"])`. Run on a copy: passes on the current code,
   fails on the mutant. Adding it changes the file's sha, so re-pin it in the v5 line before that line is committed.
2. **nit. The removal test partly repeats an existing one.** `test_remove_throwaway_never_touches_a_foreign_or_the_16390_container`
   already covers the 16390 name. The new one adds the positive control (16401 is removed), which is worth keeping. The
   name-prefix guard is pinned only by the older test.
3. **nit. Plan documents still name v4** as the record to commit before a capture:
   `docs/plans/connected-code-graph-p1-gates.md:231`, `-p1-ml.md:759` and `:823`, `-p1.md:426`,
   `docs/test-plans/connected-code-graph-p1.md:325`. v4 stays in the file, so nothing breaks. Before another capture,
   the owner of that capture should cite v5. No edit needed in this unit.

## Checks run

- **New test:** 4 passed (`cpg/.venv`, from `cpg/`).
- **Mutants,** on a copy in the session scratchpad, new test file only. Red:
  - per-phase check removed; up-front check removed; checked before the first phase only; checked after each phase;
  - refusal in the loop turned into `continue` or `break`;
  - port search starting at 16390; an extra dial of 16390;
  - removal guard no longer excluding 16390; removal never running.
- **Mutants that survive:** finding 1; the dropped name prefix (finding 2); `free_port` starting at 16390, which picks
  the server port and is not the exclusion asked for.
- **Test safety:** the four tests fake the fence or docker, redis-cli and the socket, as they apply.
- **Append:** HEAD's bytes are an exact prefix of the file; one newline-terminated line added.
- **v4 to v5:** only `id`, `supersedes` (`ccg-oracle-v4`, the latest oracle record), `supersedesReason` and `tools`
  differ; inside `tools` only the new test's entry. `supersedesReason` matches that diff.
- **Pins:** all sha256 values in v5 (four tools, two shims, session script, two e2e specs) match the working tree; all
  but the new test also match HEAD.
- **`evalCommit`:** equal to `cpg/eval/EVAL_COMMIT`. It names the exported code under capture, not the tooling: the
  oracle tools do not exist at that commit. Leaving it at v4's value while pinning a newer test is correct.
- **Readers of the file:** oracle records carry no `schema` key, so `gate.find_prereg_line`'s schema and stratum match
  cannot select one. I found no code that validates the `ccg-oracle-*` chain; the chain was checked by hand.
  `tests/test_ac24_smoke.py -k prereg_record`: 39 passed.
- **Existing runner tests:** `test_oracle_capture.py -k 'remove_throwaway or start_throwaway or verify_started or
  docker_run_cmd'`: 14 passed.

**Not run:** the full `cpg/` suite, and the fence cases in `test_oracle_capture.py` (some name forbidden ports). The
record's "no capture run exists under v4 or v5" was checked only against
`docs/plans/connected-code-graph-coordination.md`, which shows run2 under v3 and no later capture; the custodian root
was not read.

## What is solid

The fence tests assert the exact event order and exit code, so a moved, skipped or ignored check shows up. Expected
phases and ports are written out in the test, not read from the runner. The record is a minimal successor.
