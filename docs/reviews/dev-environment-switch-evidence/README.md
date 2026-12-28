# Environment start/stop command: database and unit proofs (U0b)

> **Status:** archived · **Owner:** `devops` · **Tracks:** GAL-F0080 · **Item:** `GAL-F0080`

Results of `docs/plans/dev-environment-switch.md` §4.2, measured on 2026-12-24 on this machine (Ubuntu, kernel 7.0.0-56, systemd 259.9, Docker 29.9.2). Raw output is in `runs/`; the first line of each JSON file has the checksum of the script that wrote it (`throwaway.py` included).

**In short.** The design of §3.5 step 8 holds: no acknowledged write was lost in 30 stops under load, and a refused save leaves the database running. Transient units behave as §3.2 says. One premise of §3.2 is false: **with all of the dashboard's hardening settings the unit never starts here**. Two settings are refused by this machine and three are accepted but protect nothing. Without the two refused ones the dashboard works, its Docker and `cypher` checks included.

## How to run

From this folder. Each script cleans up after itself, also when it fails or gets SIGTERM, SIGHUP or SIGINT, once or repeatedly (`cleanup_proof.py` shows it). It stays killable: a cleanup that hangs is ended after 90 s (exit 70). That and SIGKILL are the two ways to leave a throwaway behind; it carries the label `dev-env-u0b`.

| Script | Does | Time |
|---|---|---|
| `refusal_proof.py` | shows that live names and ports, and names Docker already has, are refused, with stub `docker`, `systemd-run` and `systemctl` | 10 s |
| `cleanup_proof.py` | fails or ends the other proofs half way and looks for leftovers, with a control; two refusals against the real Docker | 5 min |
| `shutdown_save_proof.py` | the database cases (`--case`, `--reps1`, `--reps2`, `--reps-crash`) | 7 min |
| `transient_unit_proof.py` | the units, with `stub_service.py` | 25 s |
| `dashboard_unit_proof.py` | the settings one by one, then the real dashboard on 127.0.0.1:18399; needs `dashboard/.venv` | 4 min |
| `cold_start.py` | how long `dev-env start` takes until the agents' server answers, on the sandbox of `dev-env/tests/` (`--runs`) | 6 min for 5 runs |
| `activation.py` | the steps of the activation, plan §4.5, and their rehearsal (below) | 11 min |

`--out FILE` appends one JSON line per result. Exit 0: every expectation held; 1: one did not; 64: refused to run.

**Isolation.** `throwaway.py` refuses a live container, volume, unit or port, any name without the prefix `devenv-u0b-` and any name that Docker already has, before the first changing command. Containers are labelled, have no network and no published port, and are addressed by the id that `docker run` returned; before a kill or a removal the label is read back. A planted live name or port, or a name in use, was refused in 11 of 11 rows with no changing call (`runs/refusal.txt`); the control, a permitted value, reaches the stub in all 3 rows. Against the real Docker, a name in use is refused as well and its owner keeps running.

**Cleanup** (`runs/cleanup.jsonl`; the code is in `throwaway.py`). The first signal ends the script through its cleanup, or waits until a running `docker run` has returned the id. Later ones are ignored. Nothing was left after:
- SIGTERM at five moments while `docker run` was working;
- SIGTERM under load and a second one 0.05 to 1.4 s later, which came during the cleanup in 6 of 6 runs;
- Ctrl-C twice to the whole process group, and a signal every 0.05 s until the script ended.

*Control:* a copy of the scripts without the four protections (holding the first signal back, ignoring later ones, a second cleanup attempt at exit, the search by label) left a container and a volume in 3 of 4 runs signalled during `docker run`, and in 6 of 6 with a second SIGTERM. The control takes away all four, so it does not say what each one contributes.

## `SHUTDOWN SAVE`

Image `falkordb/falkordb:v4.18.11`, digest `sha256:2496643cabd67e87fd82458383400c049324daec1fe674ba0db4c5bdaca5d25f`, the one the live container runs, with its module settings. The volume holds 100,000 nodes and a second graph. Load: 6 connections, each sending one `GRAPH.QUERY … CREATE` at a time; a write counts as acknowledged when FalkorDB's closing line for it has come back. After the restart every acknowledged write is looked up one by one.

| Case | Runs | Acknowledged writes | Of these, after the good `SAVE` | Lost | `docker wait` printed |
|---|---|---|---|---|---|
| 1 control: `docker kill` | 5 | 10,383 | no `SAVE` | **10,383**, in 5 of 5 runs | 137 |
| 1 control: step 8 with `docker kill` as its last command | 5 | 20,307 | 3,110 | **3,284**, 528 to 744 in each run | 137 |
| 2 step 8 as designed | 30 | 82,239 | 18,019, 365 to 806 in each run | **0** | 0 |
| 2 the same with a background save started just before | 5 | 15,542 | 5,888 | **0** | 0 |

- **Not luck.** The second control has the same order and timing as the design and differs in one command. It lost writes in 5 of 5 runs, the design in 0 of 35. (It lost more than the third column shows, because the `SAVE` takes its picture before its `OK` is read.) For the 30 runs of case 2 alone, a true loss rate above about 10 % of stops is excluded with 95 % confidence.
- **Stop time** depends on what else the machine does. From the last command to the reply of `docker wait` it took 0.7 to 2.1 s here (median 0.8 s); the reviewer's 30 runs, on a busier machine, took 0.4 to 8.4 s (`docs/reviews/dev-environment-switch-impl.md`). Neither is a bound.
- **Case 3, refused save: holds.** Redis runs as root. After a good `SAVE` and the directory `temp-1.rdb`, `SAVE` answers `ERR`. `SHUTDOWN SAVE` answers `ERR Errors trying to SHUTDOWN. Check logs.`, the container keeps running, `PING` answers, all late writes are readable, and the load goes on without an error (2,567 more writes in the next second). Control: with the directory removed, the same stop succeeds and loses nothing.
- **Case 4, `docker stop` in that state: loses the late writes,** 4,180 of 4,180, after 10.4 s, with 137. Control: in a healthy state `docker stop` lost none of 1,231 and gave 0, so the refused save is the cause.

**What `docker wait <id>` says.** It prints the container's exit code on stdout. Its own exit status only tells whether it got one.

| Outcome | Prints | Its exit status |
|---|---|---|
| `SHUTDOWN SAVE`, or `docker stop` with a working save | `0` | 0 |
| killed: `docker kill`, or `docker stop` after its time limit | `137` | 0 |
| the server crashes | `139` | 0 |
| the container is already gone when the wait starts (`--rm`), even after a good stop | nothing; `No such container: <id>` on stderr | 1 |
| the shutdown is refused | nothing, it keeps waiting. Ending the waiter does not touch the container | — |

The crash is a real one: `DEBUG SEGFAULT`, with a setting that only the throwaway gets, gave 139 in 5 of 5 runs. **A SIGSEGV sent from outside is no crash test:** Redis catches it, and in 7 of 10 runs the database went on and answered `PONG`. `--crash-by signal` does this and makes the check fail (`runs/crash-control.jsonl`).

**When the limit passes first.** With the server busy for 8 s and a limit shortened to 3 s, `SHUTDOWN SAVE` had no answer, the waiter had printed nothing, and the container was still running at the second look. The command stays with the server although its client has ended: the database stopped by itself 5 s later, with its last write saved.

**Bounds.** The throwaway has no network and a 1 GB memory limit, unlike the live one. The writes are node creations. A full disk was not tried; the directory stands in for it.

## Transient units

All rows held (`runs/transient-units.jsonl`).

| Premise of §3.2 | Result | Control |
|---|---|---|
| survives the end of the launching shell | yes, same process | a `setsid` process of the same shell died with it |
| own control group; `--scope` too | yes, both; a background child of the scope survives as well | — |
| SIGTERM first, SIGKILL after the limit | a service that ignores SIGTERM lived 3.2 s with a limit of 3 s, then SIGKILL (journal) | a polite one ended at SIGTERM |
| `KillMode=mixed` | a child that ignores SIGTERM never gets one and is gone afterwards | — |
| no unit file left, nothing loaded after a failure | yes. While it runs there is a file in `/run/user/<uid>/systemd/transient`, a folder only the owner can read | the file was seen while running |
| `env -i` keeps the user manager's environment out | the planted variable is not seen | a launch without `env -i` sees it, with the owner's whole desktop environment |
| `UnsetEnvironment=` | drops the planted variable without `env -i` | same |
| fixed description keeps the command out of the journal | yes | with the default description the planted marker is in the journal |
| `flock --no-fork` | the service is the main process and gets SIGTERM; the lock is held, then free | with plain `flock` it gets no SIGTERM |
| second launch under a running name | refused, exit 1, "was already loaded"; the first one is untouched | — |
| `ExecStopPost` records the exit status | `exited 7`, written although `--collect` had removed the unit | — |
| automatic restart | between two attempts the unit is `activating (auto-restart)`, not `active`, and a second launch is refused with exit 1. After the last attempt the unit is gone (`not-found`); only its log remains | — |

The only thing planted in the user manager was one variable named `DEVENV_U0B_PROBE_<random>`, for about 2 s. It was gone after a normal run, after a planted failure and after SIGTERM (`runs/cleanup.jsonl`), and the manager's environment was the same as before.

## The real dashboard with its unit's settings

**The settings, each alone** (`hardening_probe.py` tries what the setting forbids, against a unit with none):

| Setting | Here |
|---|---|
| `ProtectKernelModules=yes`, `CapabilityBoundingSet=` | **refused: the unit does not start**, exit 218, "Failed to drop capabilities: Operation not permitted" |
| `PrivateTmp=yes`, `ProtectKernelTunables=yes`, `ProtectControlGroups=yes` | **accepted without a message, but no protection:** no mount namespace is made, the host's `/tmp` stays visible and `/sys/fs/cgroup` writable |
| `NoNewPrivileges`, `RestrictAddressFamilies`, `LockPersonality`, `RestrictNamespaces`, `SystemCallFilter=@system-service`, `UMask`, `TasksMax`, `MemoryMax` | work |
| `RestrictRealtime=yes` | accepted, its filter is loaded; its effect was not tested |

*Cause:* Ubuntu's `kernel.apparmor_restrict_unprivileged_userns=1` denies capabilities in the user namespace that the user manager needs for these settings (the kernel log shows the AppArmor denial). `PrivateUsers=yes` does not help. Changing it needs the administrator password. As a side effect, a service with any of the three ineffective settings runs under the AppArmor profile `unprivileged_userns`.

*What the two refused settings would have added is small.* `SystemCallFilter=@system-service` already ends a process that tries to load a kernel module (shown, with a control). The dashboard runs with no capabilities, and `NoNewPrivileges` keeps it from gaining any through a new program.

**The dashboard, launched as in §3.2 without the two refused settings** (`runs/dashboard-unit.jsonl`):

- `/healthz` answers 200. 127.0.0.1 is the only address that listens on the port; control: a second listener planted on `::1` is seen. The main process is the worktree's dashboard.
- The Docker and `cypher` checks work: no finding and no notice in the Health area in the first result and again after 35 s. Control: with `DOCKER_HOST` on a missing socket the same check reports `docker-unreachable`.
- Killed with SIGKILL, it is started again by the unit. A refused configuration (exit 2) is tried once. A taken port is tried 5 times and then left alone.
- Peak memory 96 MB, against a limit of 512 MB. After the stop the port is free and no `cypher-mcp` container of its own is left.
- With **all** settings of today's `dashboard/deploy/dashboard.service` it never starts.

## Cold start (U4)

From the call of `dev-env start` to the first 200 on the agents' server's `/health`, beside the 23 s that a session waits (plan §3.4). All 20 starts came up. 4 processors; load is the 1-minute average before and after each start.

| Runs | Load | Empty volume, 5 starts | Same volume again, 5 starts | All services ready | Over 23 s |
|---|---|---|---|---|---|
| `runs/cold-start.jsonl` | 11 to 22 | 7.6 to 15.8 s | 7.5 to 14.6 s | 17 to 29 s | 0 of 10 |
| `runs/cold-start-busy.jsonl` | 20 to 27 | 15.7 to 23.5 s | 14.6 to 24.0 s | 31 to 54 s | 2 of 10 |

- **Lower bounds for a start after a reboot:** the database is nearly empty, the files are in the page cache, the Python packages are installed.
- Other agents' work made the load, so no run shows an idle machine.
- The second file was measured a few hours earlier, before the review fixes. These add a few short questions to Docker, so the difference between the two is the load.

## The activation, rehearsed (U6b)

`activation.py` has one command for each data-critical step of plan §4.5; its last line is YES (exit 0) or NO (exit 1), and 64 means refused. It merges, starts and stops nothing. The rehearsal, which can be repeated on any commit:

`python3 activation.py rehearse --commit <commit> --scratch <own folder> --out runs/activation.jsonl`

It takes `dev-env/`, `falkor-chat/` and `dashboard/` from the commit and starts the database with `main`'s script, as the live one was. Result on 88d2e175 (`runs/activation.jsonl`, 1-minute load about 32 on 4 processors):

| Case | Result |
|---|---|
| Good pass: 6 graphs, 164,028 nodes, a vector index, all services | every step YES. From `stop --yes` until the services were back: 115 s, and 125 s until compared. A graph deleted after the start: NO. Restore of `after-stop.rdb` with stop, start and compare: 87 s; the vector search works again, the write made after the copy is gone |
| A graph deleted between the two copies | `stop` is a good one; the second copy says NO, "graph vectors is missing" |
| A real crash (139) between steps 2 and 5 | every later step says NO, also after somebody started the database again and stopped it properly: the log of the run noted in step 1 has no save and shutdown at its end. Begun again at step 1: YES |

- Refused with exit 64: the live container, volume, port and state directory without `--live`, and a restore with a SHA-256 of no copy. A restore while a container mounts the volume: NO.
- **Not shown:** `--live` itself was never used. The broker (U8) and the save rule and kept log (U5c) are not in this commit.
- The restore differs from the plan's order: the new file is checked under a temporary name first and then replaces `dump.rdb` in one step, so the volume never lacks one.

## What the units must do

| Unit | Consequence |
|---|---|
| U4 | leave out `ProtectKernelModules=yes` and `CapabilityBoundingSet=`, or the dashboard never becomes ready. A test launches the real settings, because a stub `systemd-run` accepts everything |
| U4 | the three settings without effect may stay (they do no harm, and work where the system allows them), but no document may claim their protection here |
| U4 | treat `activating` like `active` when `start` looks at a unit: wait, launch nothing. After the last failed attempt the unit no longer exists, so `status` takes the reason from the log |
| U5 | read what `docker wait` **prints**, not its exit status. Only a printed `0`, after this stop's own `SHUTDOWN SAVE`, confirms the save. Another number means "stopped, last save not confirmed" |
| U5 | no number after 60 s (the limit covers the `docker exec` too): end the waiter, read what it printed, look at the container once more. **A printed `0`:** stopped. **Gone without a number:** "stopped, last save not confirmed", exit 1; this also covers a waiter that started too late, which can happen after a good stop. **Still there:** "still running; the shutdown was sent and may still complete", exit 1. `DEBUG SLEEP` before the shutdown on the throwaway produces the last one |
| U5 | when the shutdown is refused (`ERR`), end the waiter at once; the container is not affected |
| U5 | to test "last save not confirmed", use `docker kill` on the throwaway (137), or `DEBUG SEGFAULT` for a real crash (139); never a sent SIGSEGV |
| U5 | ignore the exit status of `docker exec … SHUTDOWN SAVE`: in 30 good stops it was 0 in 16 and 137 in 14, and it is also 0 when the shutdown is refused. A refusal shows in the text `ERR` and in the container still running |
| U5 | `redis-cli SAVE` also exits 0 when it fails. The reply while a background save runs is `ERR Background save already in progress`, and only that one is worth repeating for 120 s; a plain `ERR` is a failed save |
| U5 | the directory `temp-1.rdb` blocks `SAVE` and `SHUTDOWN SAVE` but **not** a background save, which writes to another name: with it in place a `BGSAVE` succeeded. A test that expects a lost or unsaved write must not trigger one (the default save points are active) |
| U7 | the settings checks that move to `dev-env/tests/` expect the two refused settings today and must change with U4 |

Repeated on 5b429067, the first with the save rule and the kept log: all three cases as expected, 149 s from `stop --yes` until compared (`runs/activation-final.jsonl`).

## Crash and save rule

`crash_proof.py` (what a crash of the database costs and what `dev-env` said about it, 2026-12-25) and `measure_save.py` (the 5-minute save, result in the plan §4.2) are kept as written: they ran from a scratch copy of the tree and need their paths adapted before a new run.
