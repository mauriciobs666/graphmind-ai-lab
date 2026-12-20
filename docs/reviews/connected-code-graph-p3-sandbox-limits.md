# Review: offline preview-build container resource limits (F1 debt, commit dfcb1327)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3)

## Scope & verdict

Reviewed commit `dfcb1327`: `cpg/sandbox/offline-run.sh`, `cpg/extractors/joern/run.py`, `cpg/sandbox/tests/test_limits.sh`, `test_sandbox.sh` launcher clause, `cpg/tests/test_joern_run.py`, `cpg/sandbox/README.md`, `cpg/README.md` preview row, `docs/BACKLOG.md` / `docs/HISTORY.md`. Baseline: F1 of `docs/reviews/connected-code-graph-p3-preview-security.md` and the 2026-12-19 own-work-only decision in `docs/requirements/connected-code-graph.md`. Root `REVIEW.md` applied (no `cpg/REVIEW.md` exists). Growth-stops: new document, not a revision; the BACKLOG F2 item was rewritten in place, not appended to (checked, ok).

**Verdict: approve with suggestions.** No blocker. Two majors: an unsupported headroom basis, and two surviving mutants.

CPG: considered, not relevant — the change is shell/launcher flags and a Python exception class; `ccg` was unavailable (store-error) and a call-graph would add nothing over reading the diff.

Run: `cpg/sandbox/tests/test_limits.sh` once, 15 ok / 0 failed, no probe container left behind. `test_sandbox.sh` and the full `test_joern_run.py` were not run on the real tree (the latter ran, 81 passed, on a mutated copy; see M2). Nothing outside `ccg-limit-probe-*` was touched.

## Findings

### M1 (major, verified by reading, inferred for the consequence) — the 4g headroom is justified by a number that is not the container's

`cpg/sandbox/README.md` ("4g is over twice the 1.79 GB RSS peak of a full refresh") and the `offline-run.sh` comment use the c2 figure. In `docs/test-reports/connected-code-graph-p3-c2-report.md` §2 that 1.79 GB is the peak RSS of the whole `refresh` client process (`/usr/bin/time` on the CLI: Python build, resolve, link, assemble), on the host. The container only runs joern/astgen under `-Xmx2g`; its peak was never measured. Worst case in-container is heap 2g + metaspace/native/frontend off-heap + up to 1g `/tmp` + 128m `/home/ccg`, and tmpfs pages count against the cgroup with swap equal to memory (no swap), so a unit that fills `/tmp` while the JVM is at heap limit has little margin (roughly 3.5 to 3.8 of 4g, my estimate, not measured). 4g may well be right; the stated reason is not evidence for it.
Fix: measure the largest real unit once (`docker stats`, or the container cgroup `memory.peak` before exit) and replace the sentence with that number; or drop "over twice" and say "starting value, tune with `CCG_SBX_MEMORY`".

### M2 (major, mutation-verified) — two mutants survive; the README's "all killed" list omits them

Copy-aside mutants, original restored by copy and `test -s`:

| Mutant | Result |
|---|---|
| runner: drop `--memory-swap` | killed (test 1, 2) |
| runner: add `--ulimit fsize` | killed (test 1) |
| runner: `sbx_limit_verdict` without `[ "$1" = 137 ]` (prints for every rc) | **survives, 15 ok** |
| runner: verdict without the `SBX_BACKEND = container` guard, `rc >= 0` | **survives, 15 ok** |
| `run.py`: `note()` returns `LIMIT_NOTE` for every rc | **survives, `test_joern_run.py` 81 passed** |

Every check pins the positive case only. With the first mutant an ordinary tool failure (exit 1, or the watchdog's 124) would print "killed by the memory limit", exactly the misreport question 2 asks about; with the third, a plain failure of any stage reads as a memory kill. Fix: a negative control in `test_limits.sh` (probe that exits 0, 1 and 124; the output must not contain `sandbox-limit`, and `SBX_BACKEND=namespace` with 137 likewise) and, in `test_joern_run.py`, the existing `exit124` / generic-failure cases asserting `"memory limit" not in str(exc)`. These guard existing code, so they may land in the same round.

### m1 (minor, verified) — a `/tmp` overflow is not named

`size=1g` makes a write fail with ENOSPC inside the tool. The runner prints `sandbox-limit` only for 137; the unit fails as a plain `RunnerError` pointing at `<stage>.log`, with no mention of `CCG_SBX_TMP_SIZE`. Nothing in the repo suggests a tool needs more than 1g of `/tmp` (joern writes the CPG to `/out`; I found no `/tmp` use in `run.py`), so it is unlikely, but the operator who hits it gets no pointer. Fix: say in the sandbox README which symptom (`No space left on device` in the stage log) maps to `CCG_SBX_TMP_SIZE`; no code needed.

### m2 (minor, verified) — exit 137 is attributed honestly, but the README row states it as fact

Both emitters say "most likely" (`offline-run.sh` verdict, `LIMIT_NOTE`). 137 can also come from `docker kill`/`docker stop` past its grace, the host OOM killer on this 6 GB host (4g container + 1.8 GB client + FalkorDB), or an inner child's 137 surfaced by a wrapper shell. The runner's own watchdog is 124 and SIGTERM to the runner is 143/128+n; `_run`'s SIGKILL of the runner reads `-9` in Python, not 137, so those three do not collide (traced in `run.py:_run`, `sbx_launch`). `cpg/README.md` preview row says "a memory kill (exit 137) fails the unit ... naming `CCG_SBX_MEMORY`": acceptable, but "an exit 137, read as a memory kill" is the true statement.

### m3 (minor, verified) — validation: no injection; two small mismatches

Each value is one array element in `SBX_LIMIT_ARGS` or inside a comma-delimited `--tmpfs` option, behind anchored regexes. I fed `4g`+newline, `4g\n--privileged`, `5`+newline, `00g`: all refused, so `[[ =~ ]]` `$` is not fooled by a trailing newline and no extra docker flag or tmpfs option can be injected. Mismatches: `CCG_SBX_CPUS=0.5` and `1.` are refused though the message says "must be a positive number"; and a 21-digit `CCG_SBX_MEMORY` is accepted and fails at the `docker run` (a launch error, not a `usage` refusal). Fix: `^(0?\.[0-9]*[1-9][0-9]*|[1-9][0-9]*(\.[0-9]+)?)$` for cpus (or say "at least 1" in the message), optional digit cap.

### m4 (minor) — "F1 closed" overstates

F1 named memory, CPU **and disk**. `/out` is unbounded, so the disk part stays open by decision (documented). The HISTORY title and `cpg/README.md` ("F1 closed") should read "F1 closed except the `/out` disk bound". The residual is stated in three places an operator reads (`cpg/sandbox/README.md`, the `cpg/README.md` preview row, the `offline-run.sh` comment) and not in BACKLOG, correctly, since BACKLOG is forward-looking and the residual is a live constraint with its owner doc. Whether `/out` is genuinely unbounded: yes, it is an overlay `upperdir` on the host filesystem; its dirty page cache is charged to the cgroup but reclaimable, so it is bounded only by the host disk (read from `sbx_container_argv`; not filled).

### n1 (nit, verified) — `--ulimit fsize` claim reproduced; "any value" is bounded by what was tried

Running `dotnetastgen-linux` from `ccg-toolchain-indexer:73b9fb76bd2a` on a one-line `.cs` file under the production-shaped flags: no limit, rc 0, `a.json` written; with `--ulimit fsize=` 2,000,000,000, 20,000,000,000 and 1,099,511,627,776: "File size limit exceeded (core dumped)", no output. The claim holds for all three values I tried (the README's "any value" is consistent). The failure is in the C# astgen only; a per-frontend `fsize` for the other frontends is an option the text does not weigh (unverified, and it would still not bound `/out` in total).

### n2 (nit, verified) — BACKLOG F2 rewrite is true

Checked against code: `_shell_records` / `_markdown_records` take `history` closures (`ccg/build.py:295, 328`; `extract_shell(... history=...)`), `_config_records` takes `key` (`build.py:300-307`), so the "blobs-in, records-out protocol" cost is real. It dropped the preview-security review's alternative "same sandbox image with `--network none`", which is the other option the review offered; add it or say why not. The F1 half is gone from BACKLOG and indexed in HISTORY, as the convention asks.

## What's solid

Env pass-through: `CCG_SBX_*` are in the `sbx_clean_env` allow-list and the `keep` array; test 3 drives the real runner and sees the refusal and `usage` record after the `env -i` re-exec; `run.py` spawns the runner with the inherited environment, so an operator override reaches it. The real-container probe (137 with verdict, roomy control, ENOSPC on a 1m tmpfs, no leftover) is a meaningful check with a control. `test_sandbox.sh`'s launcher clause pins one `--memory`, one `--memory-swap`, equality, `size=` on `/tmp`. The 137 branch is placed before the 124 check in `exit_error`, and the 124 timeout classification is unchanged.

## Open questions

1. Is the container peak for the largest unit available (M1)? One measurement settles the default.
2. Should the SIGKILL-fallback container removal by label (HISTORY "Not done") get a backlog line? It is a forward item, and it currently lives only in HISTORY.
