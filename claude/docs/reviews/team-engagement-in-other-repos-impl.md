# Team engagement in other repos: implementation review

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0063

## Pass 1 (2026-12-27): U1, `wi key pool`

### Scope and verdict

The uncommitted diff under `skills/work-items/` (`SKILL.md`, `cli.py`, `keys.py`,
`tests/test_keys.py`) against `claude/docs/plans/team-engagement-in-other-repos.md` §3.5, §4 U1, §5
U1 and FR-5b.

**Verdict: approve with suggestions.** No blocker. U1 does what the plan asks. F1 should be settled
before U2 writes the reader of `feeds_pool`.

CPG: considered, not relevant — `cpg_falkorchat` does not cover these files.

### Findings

**F1 (major, for U2; small change in U1) — a non-boolean or missing flag reads as feeding.**
Verified by running `wi key pool AAA` on hand-written lists: `"feeds_pool": "false"` and `"off"`
print `on` (`bool()` of a non-empty string, `skills/work-items/scripts/wilib/keys.py:146`). Plan
§3.5 denies only on `feeds_pool: false`, so a hook written literally also allows `"false"` and an
entry with no flag, while `pool` refuses a missing one. Inferred for the hook, which does not exist
yet. Either case needs a hand edit of `keys.json`, but the failure is an opted-out project writing to
the shared pool.
Also verified: with two entries for one key, `set_pool` changes only the first and reports success,
so a reader that takes another entry still sees the old value.
Suggestion:
- In `pool`, refuse unless `type(entry["feeds_pool"]) is bool`, with a test planting `"false"`.
- In `set_pool`, set every entry with the key, or refuse a duplicate.
- In U2 (`teco` to put it in the brief): allow only when every entry for the key has
  `feeds_pool is True`; deny anything else, with planted `"false"`, missing-flag and duplicate cases.

**F2 (minor) — a reader can see an empty list while `wi` writes, and a failed write leaves it
empty.** `_write` (`keys.py:114`) truncates the live file, then writes. `pool` and `suggest` read
without the lock, and so will the hook. Verified:
- With `set_pool` in a tight loop, 6975 of 27932 `pool` reads of another key answered "not listed".
  `_load` turns an empty file into `[]`. The share reflects the loop, not real use, where writes
  are rare.
- With `os.pwrite` raising `ENOSPC`, `keys.json` was left at 0 bytes: every entry and opt-out gone
  until restored from git.

Under §3.5 both deny ("key not listed"), so nothing leaks. The costs are a feeding project's capture
refused for good if the agent does not retry, and a later `claim` writing a one-entry list over the
loss. The truncate-and-write predates this diff (`claim`); `set_pool` adds a second path to it.
Suggestion: write a temporary file and `os.replace` it, and after taking the `flock` reopen if the
path's inode changed (without that check a waiter writes to the replaced file). Prototype in the
appendix: the loop then gave only correct reads (15698 of 15698). Add a test that fails the write and
requires the old list intact.

**F3 (nit) — a non-object entry gives a traceback.** `["x"]` in `keys.json` raises `AttributeError`
from `_entry` (verified) instead of `wi: ...`. `check_key` already did this for `claim`. `_load`
could refuse non-object entries for all callers.

**F4 (nit) — `wi key pool GAL off` has no effect.** It reports success, but §3.5 passes the team's own
key before reading the flag (read from the plan). Acceptable if intended, since FR-5b concerns other
projects.

### What's solid

- The write is under the same `flock` as `claim`, the unlisted key exits 1 without writing, the
  missing list is not created, and the `SKILL.md` line carries the stakeholder condition.
- `python3 -m pytest -q` from `skills/work-items/`: 524 passed.
- The tests can fail. Each of these mutants in a scratch copy reddened `tests/test_keys.py`: no lock
  in `set_pool`, missing flag allowed through, integer flag written, no truncate.
- `docs/SPEC.md` §3 and §10 do not yet list the command; the plan puts that at feature close.

### Open questions

None. No new `REVIEW.md` line proposed.

## Pass 2 (2026-12-27): U1 revised

**Verdict: approve.** No new blocker, major or minor. CPG: considered, not relevant — as in Pass 1.

- **F1: fixed in U1.** `pool` refuses a non-boolean, missing or disagreeing flag, and `set_pool` sets
  every entry. The command the refusal names (`wi key pool AAA off`) was run on two such lists and
  then `pool` printed `off`. The U2 half stands: the hook allows only when every entry for the key has
  `feeds_pool is True`, and denies an unusable list.
- **F2: fixed.** The tight-writer loop gave 37272 correct reads of 37272. Five rounds of 46
  concurrent `set`, `claim` and `pool` processes, half through a symlink, lost no write, kept the link
  and mode 0664, and left no temporary file.
- **F2, the Pass 1 prototype: superseded.** It raised a `FileNotFoundError` traceback when the list
  was removed while a writer waited (run); the revision answers `wi: key list ... not found` (run).
- **F3: fixed.** Covered for `claim`, `suggest` and `pool` by the new non-object tests.
- **F4: not changed**, as intended.

Checks: `python3 -m pytest -q` from `skills/work-items/` gave 555 passed. Each of these mutants in a
scratch copy reddened `tests/test_keys.py`: no inode check, no removed-file catch, no `fchmod`, no
symlink resolve, no temporary-file cleanup, in-place write, no boolean check, no agreement check, set
first entry only, no non-object check. Eight parallel runs of that file on 4 CPUs gave 81 passed
each.

## Appendix: F2 prototype (Pass 1, superseded by `keys.py`)

Run in a scratch copy of the skill: 523 passed, 1 failed (`test_frontmatter_valid`, which compares
the skill name with the copy's directory name). With the inode check replaced by `if True:`, two
existing tests redden (the concurrent-claim test and the new lock test).

```python
@contextmanager
def _locked(path):
    path = path.resolve()               # os.replace must hit the file, not a symlink to it
    while True:
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            raise _missing(path) from None
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.fstat(fd).st_ino == os.stat(path).st_ino:
            break
        os.close(fd)                    # replaced while we waited
    try:
        yield fd, _load(os.pread(fd, 1 << 24, 0).decode("utf-8"), path)
    finally:
        os.close(fd)


def _write(fd, entries, path):          # callers pass path.resolve()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as out:
            os.fchmod(out.fileno(), os.fstat(fd).st_mode & 0o777)
            out.write(json.dumps(entries, indent=2) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
```
