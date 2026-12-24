# Environment start/stop command: implementation reviews

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0080 · **Item:** `GAL-F0080`

## U0b — Pass 1

**Scope.** `docs/reviews/dev-environment-switch-evidence/` (uncommitted) against `docs/plans/dev-environment-switch.md` §4.2, §3.2, §3.5 step 8. All code read, database table recomputed, `shutdown_save_proof.py` re-run in full, its crash case four more times, own probes on labelled throwaways. The transient-unit, dashboard and refusal scripts were not re-run.

CPG: considered, not relevant — standalone proof scripts that no graph covers.

**Verdict: needs changes.** The central proof holds and the design stands. M1 and M2 are wrong statements that U5 would build on; M3 is a plan edit needed before U4.

### Findings

**M1 (major, verified). "A crash makes `docker wait` print 139" is mostly false, and its check cannot see that.** In 4 of my 5 runs of the crash case, both signals left the database running after 15 s and answering `PONG`; one run gave 139. The script still said "all expectations held": it only requires `reply != "0"`. Likely cause (inferred): Redis re-raises the signal with the default action, which the kernel ignores for process 1.
*Fix:* expect exactly `139` or drop the case; correct the README. For "another exit code", U5 uses `docker kill` on its throwaway (137 in all 20 control runs, recorded and mine).

**M2 (major, verified). "Its own exit status is 0 in every case" is false, and a U5 consequence is missing.** For a container already gone, `docker wait` exits 1 with `No such container`. With `--rm`, a waiter attached too late gets exactly that. It attached in time in 12 of 12 immediate stops, but nothing guarantees it. After a refused shutdown the waiter keeps running.
*Fix:* add for U5: only a printed `0` confirms the save; no number means "not confirmed"; end the waiter when the shutdown is refused or the limit passes.

**M3 (major, verified; owner `architect`). The plan still requires the two refused settings.** Each gives exit 218 here; `PrivateUsers=yes` does not help `CapabilityBoundingSet=`; the kernel log shows AppArmor denying `setpcap`. Smallest change:
- §3.2, dashboard bullet: "…hardening and limits included, except `ProtectKernelModules=` and `CapabilityBoundingSet=`, which this system's user manager refuses".
- §3.9: "Its limits, hardening (as in §3.2) and crash restart…"; the moved checks expect that list and the absence of both.
- §5, Launch (U4): the dashboard's real settings, through the real `systemd-run` on a spare port, reach `/healthz`. Must fail when either setting returns.

No requirement or owner decision is weakened: the FR-4 decision promises the restart and the limits, and both stay. The loss is small: no effective capabilities, `NoNewPrivileges`, and module loading ends in SIGSYS; Docker-group access is root-equivalent anyway (`docs/reviews/dashboard-security.md` m6). That review's S1 records both settings as applied, so `security-expert` should see this at U4.

**m1 (minor, verified). Missing for U4:** between automatic restarts a unit is `activating (auto-restart)`, not `active`, and a second launch is refused with exit 1. §3.2's "if it is active" must include `activating`. After the last attempt `--collect` removes the unit, so `status` must take the reason from the log.

**m2 (minor, verified). Stop time is not bounded by "0.7 to 1.4 s".** My 30 runs, with other work on the machine, took 0.4 to 8.4 s. Say so; U5 keeps the 60 s limit.

**m3 (minor, verified). The recorded database run (15:53) is older than its script (15:58).** My re-run agrees on the losses. Replace the record when M1 is fixed.

**m4 (minor, verified by reading). Claims without a recorded or sufficient check:** cleanup after a planted failure and after SIGTERM (no output in `runs/`); "on 127.0.0.1 only" (other listeners are not excluded); refusal of a name Docker already has (the stub always answers "no such object").

**m5 (minor, inferred). Two remote isolation gaps.** `dashboard_unit_proof.py` sends SIGKILL to a process number read over 35 s earlier; use `systemctl --user kill` on the unit. A script ended while `docker run` returns leaves its throwaway behind, because the id is not stored yet.

### What is solid

- **No acknowledged write lost.** The recomputed table matches. A dead lookup would report every write missing, not zero; an empty acknowledged set is excluded by the counts. The controls use the same lookup and see losses. My re-run: 71,537 acknowledged, 12,160 of them after the `SAVE`, 0 lost in 30 stops; both controls lost in 5 of 5.
- **A refused save leaves the database running:** reproduced, late writes readable; `docker stop` then lost 6,249 of 6,249.
- **Isolation:** no path found that stops or changes a live container, volume or unit, errors included, beyond m5. The dashboard reads live graphs through a read-only wrapper.
- The other U4, U5 and U7 consequences are right.

## U0b — Pass 2

**Scope.** The revised evidence folder, and §3.2, §3.5 step 8 and §5 of plan version 4. Run: the crash case (10 each way), the refused-save and late-waiter cases, `refusal_proof.py`, `transient_unit_proof.py`, own probes and mutants on labelled throwaways. Read only: `dashboard_unit_proof.py`; `cleanup_proof.py`, whose premises I probed myself.

CPG: considered, not relevant — standalone proof scripts that no graph covers.

**Verdict: approve with suggestions.** The U0b evidence can be accepted. N1 is a plan edit for `architect` before U5.

### Earlier findings

- **M1: fixed.** `DEBUG SEGFAULT` gave 139 in 10 of 10; `--crash-by signal` made the check fail (2 of 10 gave 139, exit 1). A better remedy than either of mine.
- **M2: fixed.** The late waiter (exit 1, no number) and the refused shutdown (the waiter ends, the container stays) are reproduced; the README and plan rows match.
- **M3: fixed** in plan §3.2 and in the §5 row, which goes red for each setting.
- **m1: fixed.** Plan §3.2 covers `activating`; reproduced.
- **m2: fixed.** Both ranges stated, "neither is a bound".
- **m3: fixed.** The checksum in every recorded header matches the current script; the recomputed table matches the README.
- **m4: fixed.** Listener control read; the name-in-use rows are green in my run.
- **m5: fixed.** The kill goes through the unit (read). SIGTERM at 13 points around `docker run`, and one SIGINT and one SIGHUP, left nothing.

### The fixes against each other

- **Cleanup by label matches only this run's.** Four near misses (longer value, prefixed value, no value, similar key) were kept. A container with this run's exact label but another volume was refused and kept. A container created but never started was removed.
- **Holding the signal back cannot make the script unkillable.** With a `docker run` that never returns, SIGTERM took effect after 119.6 s, the script's own command limit. SIGKILL always works.

### New findings

**N1 (major, verified; owner `architect`, before U5). Step 8 and the README disagree about the 60 s limit, and neither covers a shutdown that ends later.** The README says to look at the container again after ending the waiter: gone means "not confirmed". Step 8 has only "Still running after 60 s with no answer: the same", so a container that stops at the limit has no outcome. A second look is not enough either. With the server busy for 8 s and a limit of 3 s, that look said "running", and the database still stopped seconds later, its last write saved. Ending the clients does not withdraw the command, so "left running" would be a false report.
*Fix:* replace that line in step 8 with: "No number after 60 s: `dev-env` ends the waiter, reads what it printed, and looks at the container once more. A printed `0` counts as stopped. Gone without a number: 'stopped, last save not confirmed'. Still there: 'still running; the shutdown was sent and may still complete'. Exit 1 for the last two." The limit covers the `docker exec` too, which otherwise blocks as long as the server does. Add the two last outcomes to the U5 README row and to AC-2 in §5; `DEBUG SLEEP` before the shutdown on the throwaway produces the last one.

**N2 (minor, verified). A second signal during cleanup leaves the throwaway behind.** A second SIGTERM 0.8 or 1.1 s after the first left a running container and its volume; at 0.3 and 0.5 s it did not. *Fix:* ignore the three signals from the start of `cleanup()`, or limit the README's "cleans up after itself" to one signal.

**N3 (minor, verified). The README's cleanup control does not match the current code.** Without the held-back signal alone, nothing was left in 13 of 13 tries, because the label search finds the container. Only without both was something left, in 6 of 8. *Fix:* say that the control removes both, and record it in `runs/`, where it is missing.
