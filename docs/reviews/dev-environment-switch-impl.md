# Environment start/stop command: implementation reviews

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0080 · **Item:** `GAL-F0080`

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

## U3 — Pass 1

**Scope.** Uncommitted `cpg/` changes against plan §3.6 (without `--rebuild-ccg`), §5 and FR-7, FR-8, FR-11. All changed code read; probes on two own throwaways, mutants on scratch copies.

CPG: considered, not relevant — the change is small, and the new modules are in no graph.

**Verdict: approve with suggestions.** Fix M1 before U4 calls `ready`.

### Findings

**M1 (major, verified). `ready` aimed at another store replaces the live store's credentials file.** `ccg-falkordb.sh --throwaway up` uses `~/.config/ccg` and its admin password by default, and the credentials file does not say which store it belongs to. With two throwaways sharing one directory, `CCG_FALKORDB_PORT=<B> python -m ccg.store.ready` exited 0, rewrote the file, and clients of A got `store-auth`. The next `ready` on A renews again and ends its sessions, a running rebuild included.
*Fix:* in `_create_users`, refuse when the endpoint is not `127.0.0.1:6390` and `CCG_CREDENTIALS_DIR` is not set. Tried: the probe is refused and the 26 tests stay green, so none covers this; add one.

**m1 (minor, verified). A graph written between the count and the stop is lost.** With the limits refused and the store empty, a graph written as `docker stop` began was gone, and `up` exited 0.
*Fix:* `CLIENT PAUSE <ms> WRITE` before `key_count`, `CLIENT UNPAUSE` if keys are found. Tried on a new write only, not on one already running.

**m2 (minor, verified). No test requires the repair to be tried first on an empty store.** A mutant that recreates an empty store at once passes all 607 checks; the replaced `U3` cases used an empty store, the new ones hold 7 keys. The cost is ccg's users and open sessions.
*Fix:* add `lost 0 tmax=0`, expecting `limits_back && same_container`.

**m3 (minor, verified). An unknown system named explicitly gets a misleading error.** All five tools answer with an error, never another project's data: `no-credentials` (`preview` drop: `store-error`, "not reachable"). `refresh` and preview creation also refuse a manifest of another system (read).
*Fix:* in `client_of`, a typed error that lists the known systems.

**m4 (minor, verified; owner of the dashboard text). `guidance.js:53` still says that drift needs a restart that wipes the store.** After this change `up` repairs lost limits and keeps the graph.
*Fix:* offer `up` first.

**m5 (minor, verified). "Another checkout … belongs to none" holds only for the main checkout's lookup.** The worktree's own copy calls the worktree `graphmind-ai-lab`, so its server reads, and `refresh` would rebuild, the shared graph. Not new; correct the docstring.

**Nit.** Ignoring `CCG_FALKORDB_HOST` in `ready._connected` breaks no test.

### Answers

1. **Only a valid `INFO keyspace` reply with no keys counts as empty.** A busy store or unreadable count is not empty; a refused password or timeout stops earlier, at `PING` (read); `docker rm` refuses a paused container. Only m1 remains.
2. **Passwords are renewed only on a refused engine password or a missing file.** Transient failures and a broken file renew nothing; two runs renew once. No password in any output I read or ran.
3. **Lookup correct** for links, subdirectories, prefixes, missing directories and broken manifests; errors exit 1, never 3. A second system changes only `sources()`, for the callers that exist now.
4. **Every tool goes through the check,** both `preview` forms and the change question included; bypass mutants fail. `CCG_SYSTEM` counts only without `CLAUDE_PROJECT_DIR`.
5. **Only m2 was lost** from the replaced checks.
6. **Run by me (Python 3.14):** the three new test files and 17 that reach the changed code, 1,619 passed, 2 failed, 1 skipped; shell checks 607 of 607; live tests 3 of 3. The two failures (`test_atrest.py`, allow-list guard) are the same at `HEAD`. The rest of the suite was not run.
7. **The tests fail for the right reasons:** 12 of 16 mutants were caught. Survivors: m2, the host nit, an unclosed connection, one equivalent.

## U3 — Pass 2

**Scope.** The fixes to Pass 1, uncommitted. Run on own throwaways with a temporary home. The ordinary start was shown by moving only `ready.DEFAULT_PORT` to the throwaway's port; 6390 was not used.

CPG: considered, not relevant — the change is small, and the new modules are in no graph.

**Verdict: approve with suggestions.** M1 is closed; N1 is a small gap in the added mirror rule.

### Earlier findings

- **M1: fixed.** From another port with the users gone, the default directory was refused and its file unchanged for every spelling tried: unset, named, trailing slash, `/.`, `//`, relative, links to it or to a parent; `..` is refused earlier. The ordinary start makes the users, a second run renews nothing, and after a restart the users are made again and clients can read.
- **m1: fixed.** A writer arriving at the stop was held back and got a connection error, not a lost graph. A long write already running showed its key at once.
- **m2: fixed.** `U3i` covers it: without the first repair attempt, nine checks fail.
- **m3: fixed.** `unknown-system` from all five tools (tests run). Letting the configured `CCG_SYSTEM` through is sound: it is the system the server already answers for.
- **m4: fixed.** `up` comes first, the wipe last. 35 guidance tests passed; 70 need a browser and were skipped.
- **m5: fixed.** The docstring now matches what I saw.
- **Nit (host): fixed,** with a test (read and run).

### The pause

| Ending | Writes |
|---|---|
| keys found; `docker stop` fails; SIGINT | resumed at once |
| SIGTERM or SIGKILL at the stop | resume by themselves after about 30 s |

During such a pause `ready` works, and a new `up` repairs the limits in 1 s and exits 0, but writes stay held until the 30 s end. No ending lost a graph. m1 and m2 do not disturb each other: the repair comes first and pauses nothing when it works. Counting before the pause, or not resuming when keys are found, turns the checks red.

### New findings

**N1 (minor, verified). Other spellings of the local host get past the mirror rule.** With `CCG_CREDENTIALS_DIR` elsewhere and the everyday port, `CCG_FALKORDB_HOST` set to `LOCALHOST`, `localhost.`, `0.0.0.0`, `127.1`, `2130706433` or `::ffff:127.0.0.1` renewed the users, and clients using the default file were cut off. `127.0.0.1` and `localhost` are refused; `::1` does not reach the store. It takes two unusual settings together, and the next ordinary start repairs it.
*Fix:* in the second condition only, treat any host that resolves to a loopback or unspecified address (IPv4-mapped included) as the everyday one. Tried on a scratch copy: all six are refused, the ordinary start still works, 36 tests pass; none of them covers these spellings, so add one. Keep the first condition strict: there an odd spelling is refused, which is safe.

**Nit (verified).** Shortening the pause to 10 s, the length of `docker stop`'s own wait, breaks no check. Require at least 20000 in `U3j`.

**Tests.** `cpg/`: 582 passed in nine files, the same 2 `test_atrest.py` failures as at `HEAD`; live 3 of 3; the repair block of the shell checks 18 of 18. The complete shell run did not finish here (machine busy, temporary disk full) and the full suite was not run.

## U1 — Pass 1

**Scope.** The uncommitted U1 diff against plan §3.8, §3.2 "Python packages" and the AC-4 row of §5. Run on a throwaway database: the default server pytest (3950 passed, 2 skipped, 14 deselected), `test_no_sample_data.py --controls` (PASS, four controls red), `test_start_agent_team.sh`, `mcp-monitor/tests/test_demo_script.py`, the web tests under `node`; real pip on a scratch copy. Not run: `test_queries.sh`, `start_demo.sh` for real, the web page in a browser.

CPG: considered, not relevant — mostly shell; the one changed method was read in full.

**Verdict: approve with suggestions.** M1 needs a decision before U9, not before this commit.

### Findings

**M1 (major, verified; owner `tico`, then `architect`). AC-4 does not hold on the agents' server, and plan §2 gives the wrong reason.** `ws:agent-team` has no workflow copy at all, so its badge stays "Not ready" because of `triage`. It also has no `assistant` agent, so nobody answers a mention there. Both are intended. FR-5 is met there (nothing is loaded), but AC-4 says "started by this command", and the command starts this server too.

| Option | What a reader wrongly believes |
|---|---|
| Leave it | the server is broken or needs seeding; following the hint adds a workflow that never runs |
| `triage` not required when the engine is off | "Ready to demo": a mention would be answered. |
| Third state: grey "Workflow engine off" | nothing |

*Fix:* the third state. The report gains the server's engine flag, `app.js` shows it, `ready` keeps its meaning. Do not put the flag into `is_sample_def`: `verify_workflows.sh` shares it, and the flag is off by default in a shell, so that check could no longer fail. AC-4 then says that mentions concern the main server.

**m1 (minor, verified). An interrupted first venv creation blocks every later start.** After a kill during `python3 -m venv`, `.venv` exists without pip, and each start ends with "pip: No such file". Not new, but U5 will stop services that are still starting. *Fix:* test for `$venv/bin/pip` instead of the directory; running `python3 -m venv` again repaired it.

**m2 (minor, verified). Two mutants survive.** (a) Without the `readiness-text.js` tag in `index.html`, pytest and the proof stay green, while `app.js` calls an undefined function. (b) Without the server path in the stamp, pytest and `test_start_agent_team.sh` stay green; a copied tree would then keep running the original's code. *Fix:* one assertion each.

**m3 (minor, verified by reading). The hard-coded `falkordb-dev` breaks nothing for U4.** §5 makes Docker unreachable when the database is dead, and `dev-env` skips the servers without a database. If U2 changes it, all three start scripts have it, and there is a trap: with a container name set but no `FALKORDB_VOLUME`, a start beside the live container would then mount `falkordb-data` a second time. *Fix:* leave it, or refuse a custom name without a custom volume.

**m4 (minor, verified). `operations.md`, "run the full query suite", still says `test_queries.sh` deletes `reference`.** It uses `reference-test`. *Fix:* drop the warning there and in the script table.

### Answers

- **`start_demo.sh`:** unchanged, and it calls the seeds without the new options. It still runs pip without the lock, as the plan has it.
- **`server_venv.sh`, real pip:** two starts at once gave one install and one skip; pip outliving a killed start still blocked the next; a failed install left no stamp; the server does not hold the lock. The wait has no limit of its own, so a hung pip holds up later starts, with a message; `dev-env`'s 120 s limit reports it.
- **Mutants that went red:** `verify_workflows.sh` always printing the short repair; the example optional even as trigger; the stamp written before pip. A demo seed added to `start_agent_team.sh` is caught only by the proof script, not by pytest.
- **Documents:** no current instruction still says that a start loads the demo thread or both workflows. `SERVER.md` §1.4 lacks `optional` until the close (§4.6).

## U2 — Pass 1 (devops)

**Scope.** Both start scripts, run in transient user units as in plan §3.2, on a snapshot of the server code, a throwaway database and a local stand-in model. The review covers operation, not code. Not run: `start_demo.sh`, the test suite, Claude Code as the client.

**Verdict: approve with suggestions.** The drain and the shutdown do what §3.5 needs.

| Measured | Time |
|---|---|
| `/health` while draining, event loop free | under 20 ms |
| drain with a REST reply and an MCP job open | 11 s, when the model had answered |
| `systemctl --user stop` after it, MCP streams open | 0.4 to 0.5 s |
| stop with a REST reply unfinished / an MCP job unfinished | 10.4 s / 0.6 s, both cut off |
| `/health` behind one `search_documents`, model silent | 30 s |
| `/health`, database frozen / also behind a tool | 10 s (503) / 20 s |
| stop behind a blocked search / with an open request too | 29.8 s / killed at 30.3 s |

### Findings

**m1 (minor, verified). A leftover drain file is hard to notice.** `/health` stays 200 `ok`, the start script and the log say nothing, and the refusal says "about to stop", which is then false. The Python MCP client shows only "503 Service Unavailable".
*Fix:* both start scripts warn when the file exists, naming it and how to remove it. They must not remove it, because a stop may be running. The server logs one warning when it first refuses, and the refusal names the file.

**m2 (minor, verified; plan). `TimeoutStopSec=30` is too short for its own parts.** A blocked search (30 s) plus the 10 s graceful limit ends in SIGKILL. It happens only after a "yes" to unfinished work.
*Fix:* 45 s.

**m3 (minor, verified). After one refused call a connected Python MCP client is unusable** (`ClosedResourceError`) and must reconnect, also when the stop is then declined. `mcp-monitor` reconnects by itself (read). Claude Code: not tested.
*Fix:* the report after a declined stop says that a client may need to reconnect.

### Answers

- **Unit's end:** `ExecStopPost` gets `success killed TERM`; a forced end gets `timeout killed KILL`. In both cases `systemctl stop` exits 0 and the unit is gone, so only that record tells them apart.
- **Path:** a symlinked home works. `XDG_STATE_HOME` is ignored, while today's hook follows it. Without `HOME` there is no drain. With a missing or unreadable directory, or a dangling link, the server reports `draining: false` and keeps working; an unreadable file still drains.
- **Who removes a leftover:** a server started by hand has only `dev-env start`, or a person. §3.5 does not say that a successful stop removes the file; it must.
- **Same file, other servers:** a server started by hand on another port drains too, though `dev-env` never stops it.
- **Servers running today:** without the variable, `/health` is unchanged and an existing file is ignored (run). Without a graceful limit, an open MCP stream does not delay the stop (0.8 s), but an unfinished request holds it until the kill. The installed uvicorn, MCP and stream packages have the same versions in both trees.
- **`--reload`:** SIGTERM to the parent ends everything; to the child, the parent keeps the port. §3.3 already names the parent.
- **`start_demo.sh`:** sets no drain; an inherited one is ignored with a warning (read).

## U2 — Pass 1 (analyst)

**Scope.** The uncommitted U2 files against plan §3.5, the drain row of §5 and FR-2. Run on a snapshot copy with a throwaway database: the three U2 test files, 68 passed. Whole default suite: 3957 passed, 65 failed, all in script and storefront tests. The copy had no `.venv` and no `docs/`; five of those six files then passed in the worktree (194). The sixth, `test_sample_data_scripts.py` (8 failures), was not run again, because the other unit is changing it. No start script was run for real.

CPG: considered, not relevant — the producers were listed by grep over the uncommitted code, which no graph holds.

**Verdict: approve with suggestions.** With one server process, as the start scripts run it, I found no work that runs or can start while `/health` says `draining` with zero counts.

### Is anything not counted?

REST background work ends inside its request; retries sleep inside their job; startup work ends before the port answers; the storefront's executor is excluded by design; `McpToolClient` has its own thread, but nothing in the app creates one. All 25 MCP tools are synchronous and run on the event loop. No GET route schedules work.

### Findings

**m1 (minor, verified). An `async` MCP tool would reopen the gap, and no test would notice.** I added one that sleeps 1 s and closed its client: `/health` showed zero counts while it ran. The 10 turns cover only the time until a tool starts, not its life. *Fix:* a test that no registered tool has `is_async` (tried: empty today, names a planted one), and a sentence beside `_SETTLE_TURNS`.

**m2 (minor, read, not run). The counts belong to one process.** With `--workers 2`, or `WEB_CONCURRENCY` in the environment, which uvicorn reads, `/health` answers for one worker while another works. *Fix:* the two everyday units set `--workers 1` (U4), and SERVER.md states the limit.

**Nit (verified).** `/health` reporting `ok` when `ping` returns false without an error breaks no U2 or other health test. Not new.

### Answers

1. **The 10 turns are sound for the pinned `mcp` 1.28.** In 1,800 abandoned calls (10 sessions, 6 noisy readers, uvloop and asyncio), the tool started at most 1 turn after its request ended. Load makes turns longer, not more numerous. Settings 0 and 1 turn the test red. An exact way, needed only if `mcp` is upgraded: for `/mcp`, withhold `http.disconnect`, so the request lasts until the tool's answer. In 600 calls without extra turns, none ran uncounted and none leaked.
2. **No upward leak found:** errors, cancellation, a failed thread start and lost clients all return to zero. A half-sent request, or a hung job, holds its count as long as it lasts, so the stop asks; it loses nothing silently.
3. **Unset: unchanged.** Both `/health` replies are byte-identical in the tests, no middleware is added, and no handler rewrote the old 503. Ignoring the variable on a storefront is right: its counts would be false.
4. **Streaming and errors:** the middleware passes `send` and exceptions through untouched. GET streams are neither counted nor refused.
5. **The two 503s differ:** `/health` is never refused, and its 503 has `detail: "FalkorDB unreachable"` plus both fields; a refusal has `error: "ServerDraining"`. The Python client raises an error and nothing was posted, so it cannot read success. Claude Code: not tested.
6. **Mutants:** seven more run. Red: settle 0, settle 1, counting an MCP job after its thread starts, a sweep loop that ends instead of pausing, a storefront that keeps the drain. Survivors: the nit, and `isfile` for `exists`, which is the same for a file.
7. **The SERVER.md text is true, but incomplete.** Add: a refused request and each paused sweep tick are counted for a moment, so a single non-zero reading proves nothing and the stop must poll; the counts cover one process; a half-sent request counts; a storefront has neither fields nor drain; the refusal's body. "Also when its client has gone" holds for MCP only while tools are synchronous.

## U1b — Pass 1

**Scope.** The uncommitted badge change (readiness reply, `falkor-chat/web/`, `workflows.md`, tests) against the stakeholder's answer to U1's M1. U2's follow-up files ignored. Run on throwaways: the four changed test files (565 passed), the web tests under `node`, real servers in four configurations. Not run: the full suite, a real browser.

CPG: considered, not relevant — one method and a small page script, read in full.

**Verdict: approve with suggestions.** `state` and `ready` are right in every combination.

**m1 (minor, verified). "Nothing is broken" says more than the server knows.** With the agent on and the engine off, `AgentResponder` does answer: my mention got its reply, with no workflow run. With the model down, the same mention got no answer, and the badge still said "Nothing is broken". The panel's first sentence is right in both cases. The manual is worse, because its reader arrives with "nothing happened" and is told to go to another server.
*Fix:* in both texts "This is a setting, not a fault." instead of "Nothing is broken"; `readiness-page.test.js` pins the old words. In the manual add: "On such a server the assistant may still answer directly. If you expected an answer and none comes, tell whoever runs the server."

### Answers

- **Flags:** both on gives `ready` or `not-ready` by the definitions; any other combination gives `workflow-engine-off`, `ready` false. With only the engine flag on, the start script still prints "Workflow: enabled=1" (not new).
- **A failed engine shown as off:** not possible today. An engine that raises while being built ends the start (tried). A storefront serves neither this page nor the route (read).
- **`verify_workflows.sh`** still fails on a missing `triage`, with the engine setting absent, 0 or 1.
- **Mutants, red:** script tag removed (closes U1's m2a), engine never bound, "Not ready" shown grey, only the last definition counted. Green: an error swallowed around `set_executor`, which cannot raise today.
- **At close:** `SERVER.md` §1.4 also needs `state`, and that `ready` is false with the engine off.

## U2b — Pass 1

**Scope.** `git diff 51ad2db4 -- falkor-chat` against plan §3.2 and §3.5 and the stakeholder's constraint. Run on a snapshot copy with a throwaway database: the three U2 test files, 82 passed, and seven mutants. Not run: the rest of the suite, the start scripts with a real server, an agent reading the refusal.

CPG: considered, not relevant — two small functions and three texts, read in full.

**Verdict: approve with suggestions.** The code is right and the constraint is met. The refusal's wording (M1) should change before the live gate.

### Earlier findings

- **m1 (analyst): fixed.** A test names any `async` tool, and the comment says why.
- **m2 (analyst): fixed here** as a docstring; the one-worker setting is U4's.
- **m1 (devops): fixed.** Both scripts warn, the server logs once, and the refusal names the file.

### Findings

**M1 (major under `falkor-chat/REVIEW.md`, text the model reads; from the plan, not tried with a model). An agent that follows the refusal can undo the owner's stop.** No work is lost: `dev-env start` waits for the stop's lock. But then it starts everything the owner has just stopped (§3.2). The condition "if no `dev-env stop` is running" is not enough, because the text names no way to check it, and §3.1 does not give `status` a line for a running stop. An agent whose call was just refused sees only a file and a command that clears it.
*Fix:* in the refusal, replace the last sentence with: "Either the environment is being stopped, or the file is a leftover, which `dev-env start` clears. Tell the person you work for and do not run it unasked: during a stop it waits, and then starts everything again." The log line and script warning need only the last clause. For `architect` (U5): `status` says whether a stop is running. The new wording is untried too.

**Nit (read). Two set-ups make a text false.** With another path in `FALKORCHAT_DRAIN_FILE`, `dev-env start` does not clear that file; §3.2 already reports such a server as "not ready". And `start_server.sh` with an inherited `FALKORCHAT_STOREFRONT_ENABLED` warns, although that server ignores the file. Neither occurs in the units `dev-env` builds.

### Answers

- **Constraint: met.** All three texts name the file and say that `dev-env start` clears it. None prints `rm`, and no server code or start script removes the file. A planted removal turns the test red.
- **Truth:** apart from the nit, all three hold during a stop and with a leftover, because the leftover is stated as a condition. The present tense is right in both.
- **The warning cannot raise, block or flood.** A file that has gone is ignored (tested; without the guard the test is red). It adds one `stat`, the same kind of call the drain check already makes. It logs again only for a new or touched file, and `stop` creates it once.
- **The start scripts still start** under `set -euo pipefail`: with a file whose name has a space and `%`, a dangling link, an unreadable directory, and no path. With the two real scripts and a stub server, the tests show the same with and without the file.
- **Test value: good.** Red: warning every time, no guard, a script that removes the file, a warning function that fails without a file, a script that does not call it. Surviving: comparing only the inode or only the time; either alone still tells the tested files apart.

## U4a — Pass 1 (devops)

**Scope.** Commit `7412e95f` from an archive copy: plan §3.2, §3.3 and §5, from the operations side. Run: `start` through the test runner on stub services in real user units; throwaway containers; and, against the live services, only the read-only look (`identity.find`) with the everyday `Config`. Not run: the shipped entry, the real-container suite, an empty machine.

**Verdict: approve with suggestions.** m1 and m2 should be fixed before the live gate.

### Findings

**m1 (minor, verified). An interrupted database launch can block every later start.** Ctrl-C, SIGTERM and the 120 s limit kill the start script's whole process group. On real Docker, 3 of 15 `docker run --rm -d` clients killed within the first half second left a container in state `Created`, which `--rm` does not remove. `start` then says "has the name, but it is created", each time, with no way out named. A port conflict leaves nothing behind.
*Fix:* when a container with our name and our volume is `created`, so it never ran, remove it by id without `--force` and launch, as `ccg-falkordb.sh` does with its own stopped one. At least name the repair.

**m2 (minor, verified). One failed question to systemd is read as "the unit is gone".** With a single `systemctl show` failing during the wait, `start` said "it ended", exit 1, while the server was still starting; it was up 5 s later. A 20 s timeout on a loaded machine has the same effect.
*Fix:* keep "no answer" apart from "not found", and go on waiting until the limit.

**m3 (minor, read). On a machine without the image, the first database start is cut off.** `start_falkordb.sh` may pull it, and the 120 s limit kills that. Not a risk here: the image is present.
*Fix:* check for the image first and name the `docker pull`.

**Nits.**
- Logs and `.ends` files only grow (read). Fine for months at today's rate; `status` could give their size.
- A start from a Claude Code session passes on its `PATH`, whose first folder is that session's own `rm` wrapper. Drop `~/.claude/rm-guard/*`.
- The agents' server's log has a new name; `SERVER.md` and `team-knowledge-base.md` still name `agent-team-8200.log` (§4.6).

### Answers

- **Unit command: sound.** systemd shows the restart limits (5 in 5 min, 5 s apart), stop time and kill modes as built.
- **Locks:** nothing launched keeps `dev-env.lock`. The live agents' server lock is recognised as held. If the terminal closes during a start, the script goes on without the lock; a second start still ended ready.
- **Docker silent:** ends after 62 s, both databases with the reason, dashboard ready. Docker taking 4 s per call: all ready in 52 s.
- **Proxy password:** not in the journal or the logs, which are 0600. It is visible to every user in `ps` for a moment, and to the owner in `systemctl --user show` while the unit runs. No proxy is set here.
- **Environment: nothing missing.** Beside the running agents' server, only the two model paths and three defaults are absent, and the start script sets those itself. Docker uses its default context; Python and `redis-cli` are in `/usr/bin`; no `node` is needed.
- **First real run:** the running main database, agents' server and ccg's database are recognised as ours, the other two as absent. The live venv's install stamp matches, so pip is skipped. What remains untried is the entry itself with the live `Config`: in §4.5, run `dev-env status` after the merge and before the stop, and go on only if it agrees with this.

## U4a — Pass 1 (analyst)

**Scope.** `start` in commit `7412e95f`, from an archive copy, against plan §3.1 to §3.3, §3.6, §5 and AC-1, AC-3, AC-7. Run under a load of about 30: the unit suite (61 passed), the stub suite (43 passed), nine planted failures, twelve mutants, and trial fixes for M1 and M2. Not run: `tests/sandbox`, and the shipped entry. One command of mine that called the entry (help, wrong use, and a `start` with an unknown service) together with a read-only live look was denied by the permission check; nothing in it ran and I did not repeat it.

CPG: considered, not relevant — none covers `dev-env/`, and all of it was read in full.

**Verdict: needs changes** (M1, M2). Both break the rule that nothing is launched beside something running, and both have a small fix.

### Findings

**M1 (major, verified). Docker failing between two calls is read as "no containers", and the database is launched on a volume in use.** `identity.containers` runs `docker ps`, then `docker inspect` with its exit status ignored (`may_fail=True`). With an unreachable daemon the real `docker inspect` prints `[]` and exits 1, so the answer is "absent", not "unknown". Planted: a tank container on our volume with no published port, and `inspect` failing until the launch. `start` ran `start_falkordb.sh` and reported ready; the control without the failure refused, naming the tank stack. The window is short, but a Docker restart opens it, the tank stack then comes back by itself, and two databases on one volume corrupt it (plan §2). The same holds if `inspect` leaves out one existing container.
*Fix (tried: refuses here, `test_identity` stays green):* after `inspect`, ask `docker ps -a -q --no-trunc` again; if an id that was not described is still listed, raise `DockerError`. A container that really ended still passes.

**M2 (major, verified). The `setsid` fallback launches a second main server or dashboard.** Only the agents' server has a lock that says "already starting".
- *No user manager:* a server slower than the limit is reported "still starting"; the next `start` launches it again. Seen for the main server and the dashboard, two launches each.
- *The manager is there but fails to answer once* (`manager_answers`, 20 s limit): with the unit still starting, `start` launched a second main server outside it, and said "no user manager answers".

The loser normally ends on the taken port, but first it runs the schema and seed steps, and the winner may be the one that no unit manages.
*Fix (tried: one launch in each case, the fallback and lock tests stay green):* fall back only if `$XDG_RUNTIME_DIR/systemd/private` does not exist; otherwise "not ready, the user manager does not answer". In the fallback, start these two under a lock file of their own, as the agents' server is, and treat a held lock as "already starting".

**m1 (minor, verified). A main server started by hand and not listening yet is not seen:** `start` launches a second one. §3.2 asks for this check only for the agents' server, so this is for `architect`: accept it, or look for a running `start_server.sh` of this repository, which `stop` must find anyway (§3.5).

**m2 (minor, verified). The agents' server's lock taken between look and launch gives "it ended with exit status 75".** The server came up seconds later. `ensure-environment.sh` launches under that lock until U6b.
*Fix:* on `LOCK_HELD`, look again instead of reporting an end.

**m3 (minor, verified). Closing the terminal leaves the start script running without the lock.** SIGTERM ends it; SIGHUP does not, against the rule in `launch.execute`.
*Fix:* handle SIGHUP like SIGTERM.

**m4 (minor, verified). A reader that goes away stops the start halfway.** With standard output closed, the database came up, nothing else was launched, and the message was "cannot use None: Broken pipe".
*Fix:* ignore a failed print and go on.

**m5 (minor, verified). A database script past its limit is reported without its log lines,** against §3.2. The script is ended and the container not looked at again, so one that came up in time is still "not ready" (read).
*Fix:* treat `TooSlow` like a failed exit: look again, quote the log.

**m6 (minor; the sum is read, the two reads were run). The limits do not add up below the lock's 10 minutes.** Database 135 s, agents' server 240 s (an ending unit 60, the launch 60, the wait 120), then ccg 240 s: 615 s, before slow Docker calls of up to 20 s each. A second `start` can then exit 2 though the first succeeds. Also, `probe.redis` and `probe.http_get` limit each receive, not the whole read: with a limit of 1 s and a peer sending a byte every 0.5 s, both took 6 s.
*Fix:* give one `start` a total deadline below `lock_wait_s`, and each probe a deadline of its own.

**m7 (minor, verified). Twelve silent corruptions survive the unit and stub suites.** Eleven ran together, all green; the last alone, against the tests that could see it. By reading, `tests/sandbox` catches none of them either.
- *Wrong target:* the dashboard's `DASHBOARD_FALKORDB_DEV_PORT` and `DASHBOARD_COORD_PORT` point at ccg's database; its `DASHBOARD_FALKOR_CHAT_URL` points at the main server; `DOCKER_HOST`, `DOCKER_CONTEXT` and `DOCKER_CONFIG` are dropped, so another Docker is asked.
- *Only the everyday `Config` reaches it:* the two `if`s around `CCG_CONFIG_DIR` and `CCG_CREDENTIALS_DIR` are removed. The live launch then gets the folder name `None`, and every test passes, because every test `Config` sets both.
- *Look:* the dashboard's port is searched on 127.0.0.1 only, although it binds 0.0.0.0; an IPv4-mapped listener is ignored; there is no second look; there is no wait for a container being removed.
- *Limits:* no time limit on `docker`, none on `systemctl`; 1 s for `/health`, where a busy server needs 30.
- *Result:* the `unit` of a running service is always empty.

*Fix:* one assertion each. First the launches built from `Config.live("/repo", …)`, compared whole with values written out, which closes the first two groups; then a `docker` and a `systemctl` that hang, and `STUB_HEALTH_DELAY`, which exists and is never used.

The state read that fails once was reproduced here too: m2 (devops).

### Answers

- **Second instance or foreign service:** yes, by M1, M2 and m1. Otherwise no: each sign is tested alone, a foreign port gets no byte, and a stolen unit name is refused by systemd and read again.
- **"Ready" when it is not:** not found. The signs, the reply and `draining` are checked on each pass. No endless wait found; the sums are in m6.
- **Environment:** clean on every path: unit, fallback and child. The three database names are always set, so the live default is out of reach. `%`, `$`, `${HOME}`, `\` and quotes in a value arrive unchanged through the real `systemd-run`.
- **Shipped path:** the tests run the real `cli.main` and `launch.execute` through a wrapper that only checks. **Unproven without the entry:** its own path set-up under `-I` and through a link; that it passes the right repository; and the launches of the everyday `Config`, whose empty ccg folders and 0.0.0.0 no test uses. The live signs were checked by `devops`. A test that calls the entry with wrong use only (exit 64, before any service code) would cover the first point safely.

### What is solid

The lock (no child keeps it, the waiting is told), the systemd quoting, ccg's identity check before any password is sent, and the harness, which checks the command really about to run.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check* (source: M1, M2, and m2 of devops):

- A look that decides whether to launch and takes several calls (`docker ps` then `inspect`, a manager probe then a state read) is tested with each call failing alone, using the output the real tool gives on failure; the result must be "unknown", never "absent".

## U7 — Pass 1

**Scope.** `git diff HEAD -- falkor-chat cpg/infra dashboard`, with the new `dev-env/tests/unit/test_dashboard_settings.py` and `test_nothing_by_itself.py`, uncommitted, against plan §3.2 (Launch), §3.5, §3.9, the U7 row and AC-1. The texts about `stop` were checked against the plan, because `stop` is not built. Other changes in the worktree were not reviewed.

CPG: considered, not relevant — no program code of `falkor-chat/` changed, and no graph covers `dashboard/` or `dev-env/`. ccg unavailable: store-auth.

**Verdict: approve with suggestions.** Nothing that starts one of our services by itself is left. M1 should be fixed before the live gate.

### Findings

**M1 (major, traced by reading). Three other help texts on the page send the owner to the wrong server.** The dashboard checks the agents' server on 8200 (`dashboard/dashboard/config.py:183`; `dev-env` passes the same). `finding:falkor-chat|refused`, `|timeout` and `|http-5xx` in `guidance.js` name `falkor-chat/scripts/start_server.sh`, which starts the main server on 8000 (`start_server.sh:257`). The owner follows the text and the finding stays. The wrong script was there before this unit. New with this feature: "leave that terminal open", "Ctrl+C in its terminal" and "the server's terminal" describe a terminal that no longer exists.
*Fix:* `refused`: `dev-env/dev-env start`. `timeout` and `http-5xx`: the log `~/.local/state/graphmind-ai-lab/agents-server.log`, then `systemctl --user stop graphmind-agents-server` and `dev-env/dev-env start`, because `start` alone restarts nothing that runs. Not run: the live services are off limits. `dashboard/docs/DESIGN.md` lists the page's commands and follows at close. The test that every named script exists (`test_guidance.py:533`) matches only `*.sh`, so it does not cover `dev-env/dev-env`: widen it.

**m1 (minor, verified). Four start scripts still tell the owner to do what the README now forbids.** `falkor-chat/README.md` says not to use `docker stop falkordb-dev`. `start_falkordb.sh:129` prints it after every background start, and the help of `start_server.sh:104`, `start_agent_team.sh:113` and `start_demo.sh:142` names it. No unit of the plan has these lines, and this unit already edits two of the files.
*Fix:* name `dev-env/dev-env stop` for the everyday container. For another container name (`FALKORDB_CONTAINER_NAME`), which `dev-env` does not manage, `docker exec <name> redis-cli SHUTDOWN SAVE` (the way of §3.5, proven in U0b).

**m2 (minor, checked against the plan). The new texts do not say what a full stop costs, and one is inexact.** `dev-env stop` empties ccg's graph (about 36 minutes to rebuild) and cuts every open agent session's connections. Neither `falkor-chat/README.md`, `dashboard/README.md` nor the manual says so. The recipe in `falkor-chat/README.md` for re-creating one container with old port addresses now stops everything without a word about it. That README also says the command "asks first" always; §3.5 step 3 asks only when something besides the caller's own session is listed.
*Fix:* one sentence in "Stopping", pointed to from the recipe and from the manual's step 3; "asks first if anything is".

**m3 (minor, verified). The check does not see the likeliest way back.** Our databases are started by scripts with `docker run`. Planted and not found: `docker run --restart=always` and `--restart unless-stopped`, `docker update --restart`, `systemctl enable`, a crontab line, an autostart `.desktop` file, and a unit written with `echo` or `printf`. The two forms that AC-1 names are found. The module's first sentence, "Nothing in this repository starts by itself", promises more.
*Fix:* add `docker run|create|update … --restart` with any value but `no`, and either cover the rest or name it in the docstring as not covered. The pattern must be tried on the whole tree: `cpg/eval/headless/run-writer.sh` has an unrelated `--restart`. Vary the axes (value after `=` or a space, line continuation, a variable as value), not only these examples.

**m4 (minor, verified). The dashboard's listen address is not pinned.** With `DASHBOARD_BIND` fixed to `127.0.0.1` in `launch.py`, `tests/unit` stays green (the one error there comes from my partial copy, and is the same without the change), because every test `Config` uses that address. The page would then be unreachable from other devices (FR-9 of `docs/requirements/dashboard.md`). This is the gap of m7 in "U4a — Pass 1 (analyst)" for this service.
*Fix:* in `test_dashboard_settings.py`, build the launch from `Config.live("/repo", …)` and compare the six settings with values written out.

**n1 (nit).** `cpg/infra/README.md:19` still says "the 6 GB WSL host", the wording this unit removed from `ccg-falkordb.sh`.

### Answers

- **Does anything still start by itself?** No. An unfiltered search of all tracked and new files for restart policies, unit activation, timers, cron, autostart and lingering finds, outside documents, only `llm-gateway/`. The crontab line of `cpg/infra/README.md` is an example, "not installed". On this machine: no unit of ours, no crontab, no lingering, and both database containers have the restart policy `no`.
- **The exception `install.sh` is justified.** It writes its two units only when the owner runs it as root from `/opt/llmgateway`, enables neither, and is parked; nothing of it is installed here. If that installation is ever taken up again, its `RUNBOOK.md` (`systemctl enable --now`, `enable-linger`) contradicts FR-4 and needs a decision then.
- **Lost settings or checks:** none without the plan saying so. `After=network.target` has no use for a unit started by hand. An added `EnvironmentFile=`, `Restart=always`, a dropped setting, a refused setting and `DASHBOARD_TEST_SEAMS` each turn the new tests red; `COORDGRAPH_*` turns `test_units.py` red.
- **`DASHBOARD_ALLOWED_HOSTS` and `DASHBOARD_PATH`:** nothing that works today is taken away. No dashboard runs, no unit is installed, both lines were comments in the template, and no shell file sets them. An IP address, this machine's name and its `.local` form are accepted without the setting (tried with the real function); only a router name such as `<name>.lan` gets 421. `docker` and `git` are in the default path. The plan does not mention the two settings; the README does, and says where to add them. Access from another device (AC-7) was never confirmed.
- **The other new texts are true:** log and `.ends` paths, unit name, restart limits, exit codes, and what the hardening does and does not protect, which matches the measured evidence.
- **Script changes:** comments only, in all three scripts and `test_web_page.py` (compared without comment lines).

**Run.** The two new test files: 7 passed. `test_deploy_guard.py`: 6 passed. `test_web_page.py` with `test_guidance.py`: 161 passed, 121 skipped, no Chromium here, so the page was not seen in a browser. `dashboard/docs/DESIGN.md` §11 still describes the removed unit; the plan updates it at close (§4.6).

### What is solid

The settings test has its own written-out list and lets systemd itself check every name and value, with two misspelt controls. The README's section on protection says plainly which settings do nothing here.

## U4 — Pass 2 (devops)

**Scope.** Commit `b22772ba` from an archive copy: plan §3.1 to §3.3, §3.6 and §5, from the operations side. Run: `tests.stub.test_rebuild` (15 passed) and four single tests of `test_start` (passed); the unit suite on a scratch clone of the commit (115 passed); own probes on throwaway units, one stub sandbox and one real container. Not run: the shipped entry, the whole stub and real-container suites, a real refresh, a real download.

**Verdict: approve with suggestions.** Nothing here can harm a running service. m4 and m5 should be fixed before the first real rebuild of U9, because `status` then says something untrue.

### Earlier findings (U4a, devops)

- **m1 fixed** (verified on real Docker): a `created` container of ours was removed by its id, the volume stayed, and `start` ended ready with a new one.
- **m2 fixed** (its test run): one silent `systemctl show` no longer counts as an end (`units.SILENT`).
- **m3 fixed** (its test run; Docker 29.9.2 really says "No such image"): the missing image is named with its `docker pull`. See "Missing image".
- **Nit, `PATH` with the `rm` wrapper: fixed**, `fixed_environment` drops it.
- **Nit, log name: open.** `falkor-chat/docs/SERVER.md` line 979 still names `agent-team-8200.log`; it belongs to §4.6.
- **Nit, growing logs: backlog item, no bound now.** The agents' server's log is 280 KB after weeks, and a unit adds one line of about 150 bytes for each end. Cutting a log that a unit holds open is more risk than it saves. If wanted later: at launch, when the unit is down, rename a log above 10 MB to `.1`.

### New findings

**m4 (minor, verified with a stub). A rebuild that built little or nothing is "finished".** ccg's `refresh` exits 0 also when units failed: they are `stale-kept` or `not-mapped` in its report (`cpg/clients/cli/main.py`, `cpg/ccg/refresh.py`, read). With a report of "0 fresh, 9 not-mapped" and exit 0, `status` said "finished … after 0 minutes" and nothing else, and that time becomes the next estimate. Likely causes here: the sandbox hits its 4 GB limit, or the image `ccg-toolchain` is missing.
*Fix:* take the three counts from the report in the log; with any unit not fresh say "finished, N of M parts not rebuilt" and name the log. Use only a full rebuild for the estimate.

**m5 (minor, verified). A rebuild cut off by a reboot or a power loss is not told.** Only `ExecStopPost` writes a record, and it does not run then. `status` showed the older "finished at …"; for a first rebuild it showed nothing. After a reboot the graph is empty, so the owner sees "finished" beside "empty".
*Fix:* write the launch time into the state directory before `systemd-run`. A launch newer than the last end, with no unit and a free lock, is "interrupted, no record of its end".

**m6 (minor, verified). Out of memory is not named.** Main process killed for memory: "it ended by signal KILL". A child killed: "by signal TERM", which reads like a normal stop. systemd's result `oom-kill` is in the record, but `End.how` ignores it. It also concerns the dashboard, which has a limit of 512 MB.
*Fix:* for `oom-kill` say "it ran out of memory", before looking at `code`.

**m7 (minor, read). At the limit the owner is not told what to do.** The line says "still starting: no answer yet", exit 1. When the database is the late one, the servers are "skipped", and nothing starts them later. For up to 2 minutes per service nothing is printed at all.
*Fix:* a first line "this can take up to 6 minutes"; after the limit one note: "`dev-env status` shows when it is up", or, with skipped services, "run `dev-env start` again".

### Answers

- **Fixed environment: nothing missing for a start.** `docker`, `redis-cli`, `git`, `flock`, `ip`, `curl` and `python3` are in `/usr/bin`; the three venvs use `/usr/bin/python3.14`. The one reference in the opencode file is a `{file:}` whose file exists; there is no `{env:}`, and the overlay has none. Docker has no `config.json` here, so no credential helper is lost. With exactly this environment ccg's command line, its extractors and the toolchain image tag load; the sandbox runner sets its own `PATH`, `HOME` and `DOCKER_HOST`. The dashboard needs `docker`, `git` and `bash`, all there. `CCG_FALKORDB_HOST` is not set, and its default is right.
- **Rebuild unit.** Own control group, `TimeoutStopSec=45`, no restart: right. SIGTERM reaches the sandbox runner, which removes its container (read).
  - **This machine does have swap:** 8 GB, 2.8 GB in use. ccg's database and the sandboxes may not use it, the rebuild's own process may. So a rebuild beside everything else gets slow rather than failing at once. 3.7 to 4.3 GB were available with the test services up, little above the 3.5 GB of the warning; warn and go on is right.
  - **Who is killed first.** `systemd-oomd` watches the user session (50 % pressure for 20 s) and ends a whole group; units and terminals are equal to it. For the kernel's own killer, `OOMScoreAdjust=600` on the rebuild's unit makes it the first choice instead of a server; the user manager accepts it (tried). *Suggested, one line.*
  - **After a hard kill** the running sandbox container goes on to its end, with up to 4 GB, and the lock is free, so a second rebuild can run beside it (read, `cpg/extractors/joern/run.py`). *Suggested:* before a launch, name a running `ccg-sbx-*` container in a note.
  - Failed, stopped, exit 75 and "started by somebody else" are told correctly.
- **6 minutes.** Enough here: Docker itself was up 3 s after its start at the last boot, the slowest measured start took 54 s. The total holds with every step stuck (test run). One weak place: a Docker silent for 20 s is "not ready" at once, although minutes remain. On a slow, cold machine ask again until the share is used up; not urgent here.
- **Cold start figures: supported.** Recomputed from the file: 7.6 to 15.8 s and 7.5 to 14.6 s, whole start 17.4 to 28.6 s, load 10.6 to 22.4, none over 23 s; the busy file 14.6 to 24.0 s, 2 of 10 over. The script's checksum matches. The method is sound for a lower bound, and says so. Two limits to keep in mind: the times are from the call of `dev-env`, so the hook's own time comes on top; and 0 of 10 excludes only a rate above about 26 %. **Quote both files together, "7.5 to 24 s":** after a login the machine is busy too, so the 23 s are not a safe bound.

### Missing image (follow-up)

**Do the download in a unit of its own, and let `start` only wait for it.** A `docker pull` that is a child of `start` ends with the limit, and with Ctrl-C.
1. `graphmind-image-pull`, a unit like the rebuild's, runs `docker pull <image>` with the fixed environment, a log and an end record. Both databases use the same image: one unit, and a second launch under its name is refused, which gives a single download.
2. `start` waits within the database's share. Up in time: it goes on as usual. Otherwise: "downloading its image, goes on in the background; run `dev-env start` again", exit 1. The next start, also that of an agent session, finds the image or waits for the same unit. `status` shows the unit.
3. The image is 157 MB compressed, so 4 minutes are enough from about 6 Mbit/s.
4. A failed download is told with its last log line (no network, disk full), and is tried again by the next start, not in a loop.
5. Always look for the image before `start_falkordb.sh`: its `docker run` would pull by itself, as a child again.
6. `stop` names a running download and leaves it.

*Not covered by this:* `ccg-toolchain` (7.9 GB) is built, not pulled; a rebuild without it should be refused with `cpg/infra/toolchain/build.sh` as the way out.

## U4 — Pass 2 (analyst)

**Scope.** `git diff 7412e95f b22772ba` for `dev-env/`, the documents and plan version 7, from an archive copy, under a load of 20 to 45. Run: the unit suite (115 tests: 111 passed, 4 errors because my partial copy lacked other folders or Git; with the folders added, those three files passed, and the Git one was not run), the stub suite (102 tests: 100 passed, two failed from load, m3), 28 mutants, six probes. Not run: `tests/sandbox`, the shipped entry with `start` or `status`, ccg's golden-file test.

CPG: considered, not relevant — none covers `dev-env/`, and the package was read in full.

**Verdict: approve with suggestions.** Both majors are closed. m1 and m2 should be settled before U5 is reviewed, because `stop` builds on them.

### Earlier findings (U4a, analyst)

- **M1 fixed.** A container that is listed and not described is "unknown". The mutant without the second listing is red.
- **M2 fixed.** No launch when the manager is silent, one launch without a manager. Both have tests.
- **m1 fixed** in plan and code: `coming_up_by_hand`.
- **m2 fixed.** Exit 75 means look again; the mutant is red.
- **m3 fixed.** SIGHUP is handled like SIGTERM; the mutant is red.
- **m4 fixed**, with a test.
- **m5 fixed.** A script past its limit gives its log lines, and the container is looked at again.
- **m6 fixed.** 6 minutes in all, and each probe's limit covers the whole reply.
- **m7 fixed.** Eleven of the twelve corruptions were planted again and are red; dropping `DOCKER_*` is now the design.

### New findings

**m1 (minor, verified). `start` and `status` can name a unit that does not hold the process.** Both report the unit whenever it is alive, without comparing it with the process on the port. Planted: the dashboard's unit waiting for its restart, and a dashboard started by hand on the port. `status` gave the hand-started `pid` together with the unit's name.
*Fix:* give the unit only if its `MainPID` is that process, or the process's cgroup is that unit. It is the proof §3.5 already asks of `stop`; one function for all three.

**m2 (minor, plan, for `architect`; U5 is being written). A server started by hand that does not listen yet has no rule in `stop`.** §3.3 counts it as "coming up by hand", like its start script, and step 2 lists it. Step 6 spares only "a start script run by hand", and step 8 looks again only for such scripts. Read literally, the database is stopped under a server that is just coming up.
*Fix:* in steps 6 and 8 say "a service coming up by hand (§3.3)": left alone and named, database saved and not stopped.

**m3 (minor, verified). Two stub tests fail on a busy machine although the code is right.**
- `test_without_a_user_manager_a_slow_server_is_launched_once` gives the server 6 s. The second `start` came later and said "already running" (seen twice). There was still one launch.
- `test_a_systemctl_that_hangs_ends_at_its_limit` also gives the stub `docker` 1 s, so the database was "not ready" (once; passed alone).

*Fix:* let the server wait for a file that the test creates, and shorten only the limit for `systemctl`.

**m4 (minor, verified). Without ccg's Python environment, `status` calls a running ccg database "unknown, internal error (FileNotFoundError …)".** Its container was recognised as ours. A fresh checkout is in this state.
*Fix:* catch `OSError` as `Starter.settle` does; the state stays "running", not ready, with the missing path.

**m5 (minor, read). Plan §3.1 lags behind the code.** Exit 1 of `start` also means "rebuild asked for and not launched" and "refused: Docker is not local, or a `=` in the path". The README has it, the plan's table does not.

**Nits.**
- When the share of the first two services runs out during a Docker call, the reason is "Docker does not answer: no answer within 0 s" instead of "still starting" (verified with short limits; with the real ones it needs a very slow Docker).
- Two mutants survive: no check of the time left right before a server's launch, and a rebuild that goes on when systemd is silent.
- §5 of the plan still speaks of "a planted proxy password"; the entry now drops the proxy, and the test plants a setting.

### Answers

- **The fixes against each other: sound.** No deadlock found. The order is unit state, port, lock, by hand, launch; each wait looks again when what it waited for has ended, and all of them end with the clock. Processes of our units are not taken for started by hand (mutant red), and a held lock is asked first. A hand-started script that hangs costs `start` its 2 minutes at each call, but it is named.
- **The 6 minutes: right.** Outside them are only the question about Docker's endpoint (20 s), the lookup for a rebuild (60 s) and the model server (3 s), so two starts in a row still stay below 14 minutes.
- **The fixed environment: right.** It is replaced before the `Config` is made, and nothing else of the caller reaches a launch.
- **`status` writes and launches nothing** of ours: no lock, no log, no service. It runs short helpers (`docker`, `systemctl`, two ccg readers), and uses the reader that makes no passwords (mutant red). It talks to a service only after `ours`. One exception by design: a GET without credentials to the model server, on this machine or a private network address.
- **"Down" or "up" without knowing:** no for the services; silence of Docker or systemd is "unknown" (mutant red). For rebuilds see m4 and m5 of `devops`.
- **Rebuild:** never without the option, never two in this checkout (unit name, ccg's lock, exit 75), never when ccg's database is not ours and readable. The mutants for the lock and for "ready" are red.
- **Exit 1 when an asked rebuild was not launched: right.** The caller asked for it, the reason is in `rebuild`, "already running" stays 0, and the session hooks never ask for one, so no false alarm.
- **U4c.** *Image:* I agree with `devops`, a unit of its own. Pulled as a child within the limit, a slow line would fail in the same way at each start and use up the agents' server's share. *`ccg-graphs`:* nothing more. If a private name disappears, `status` says "ccg cannot read it", which is wrong but loud and changes nothing, and the real-container suite runs the real file.
- **Documents:** correct against the code, but for m4 (README: "unknown" means Docker or systemd did not answer). In root `AGENTS.md` no line is over 700 characters.

## U6a — Pass 1

**Scope & verdict:** the uncommitted agents' side (`claude/`, `skills/`, `falkor-chat/`) against plan version 7 §3.4 to §3.7, §4.3, §5, the requirements and the U0a/U0c results. `dev-env/` was read only for its contract. **Approve with suggestions:** no blocker, one major, five minors.

CPG: considered, not relevant — no loaded graph covers `claude/`; ccg unavailable: store-auth.

**Run here:** `test-start-dev-env.py --mutants` 19 passed, 0 survivors; `test-wait-for-mcp-server.py` 8 passed; `check-dev-env-agents.py --mutants` all killed; `test-ensure-environment.sh --mutants` green, all red; `check-mapping.py` and `check-coverage.py` green; `test_machine_model_overlay.sh` PASS, nothing left behind. `audit-team.sh` on the worktree: FAIL, though check 20 passes. The FAIL lines seen: home paths (none in U6a's files), no coordgraph venv in this worktree, and two time limits in check 17 under a load of about 33. Repeat it before the merge on a quiet machine.

### Findings

**M1 (major, verified by reading both versions and running the new one). Case 1 of `test_machine_model_overlay.sh` no longer guards what it did.** Before, the real `start_agent_team.sh` met a dead database and had to reach the stubbed `start_falkordb.sh`: evidence that the bring-up began and that the stub stood between it and the live container. Now `dev-env` skips the server first, and the case requires that the stub was *not* called. No case enters `start_agent_team.sh:197-216` any more, although a run by hand, or a database that dies after `dev-env`'s look, still does. `falkor-chat/REVIEW.md` and plan §5 still name case 1 as the model for exactly this. Cases 2 to 5 keep their meaning; the new case 1 is a useful addition.
*Fix:* keep it, and add the old one beside it: `start_agent_team.sh` run directly under `env -i` with the scratch settings and the dead port, waiting for `start_falkordb.calls`. Then point the `REVIEW.md` line at that case.

**m1 (minor, verified by running the success report). A success is told in the present tense, whenever the owner next types.** "Every service is ready. Tell the owner so" can arrive hours later, after a stop from a terminal, and carries a time but no date.
*Fix:* "was ready at <date, time>; if that is more than a few minutes ago, run `dev-env status` before you say so".

**m2 (minor, verified on a stub: limit 5 s, failure at 15 s). A failure that arrives just after "not finished" is known and not told.** The success hook sees it, finds the mark that `run` left for "not finished", and ends. A success in the same seconds is told. The limits make this possible: 10 minutes of waiting plus 6 of starting is 16, the hooks stop at 14. It needs a long wait, so it is rare, and the first report does name `dev-env status`.
*Fix:* after "late", ignore the mark for any new result, and let the success hook, which has no limit of its own, wait until 17 minutes.

**m3 (minor, traced). The moved rules reach only an opening that fails.** "Retry a failed query once", "still loading clears by itself" and "`docker start` is no recovery path" stand in `WHAT_TO_DO`, printed only for a failure. The old script also printed them when teco ran it by hand and on every cold start. Now teco's step 1 runs `dev-env start`, which says none of it, and that is the only path of a delegated teco; a cold start that ends well does not say it either. The resident text still covers hand-made launches, restarts and `devops`; retry and loading are lost there. `mapping.tsv` K028 to K031 and K038 are green because the check only looks for the sentence in the file.
*Fix:* one clause in teco's step 1: "a database still loading clears by itself; once it answers, retry a failed query once, and report it if that fails". Point those rows there.

**m4 (minor, traced). The rebuild is offered again while one runs.** The graph stays `empty` until the refresh swaps it in, and `start --json` does not say that a rebuild is running. Opening `tico` during the 36 minutes after `teco` launched one repeats the offer. Harmless (`already running`), but not true.
*Fix:* add to the offer "unless `dev-env status` shows one running", or let `start` report the running rebuild.

**m5 (minor, read). teco's step 1 can undo a stop that is under way.** It runs `dev-env start` for every goal without looking. During the owner's stop in a terminal that start waits, then brings everything back: the case the `dev-env` rule and falkor-chat's refusal both warn of. The rule only helps an agent that has already seen the stop. An opening may do this by decision; a new goal in an open session need not.
*Fix:* in step 1, "`dev-env status` first; if a stop is running, tell the user and do not start".

### Answers

- **Who speaks.** All ready: success hook only. A failure, or a start without a result: run hook only. Run hook killed: success hook. No ticket: success hook, which asks for a start. Closed and resumed, and two sessions at once: each its own result. Past the limit: run hook, then possibly the success hook (m2). Behind a stop: as usual, with the wait named. Outside m2 nothing stays unsaid.
- **Decisions.** Nothing starts a rebuild unasked, or a stop unasked. An opening starts everything after a deliberate stop too. teco's "after a stop the user asked for, only when the new goal needs a service" fits FR-6. The texts agree except for m5.
- **Delegates.** `SessionStart` does not fire for them (U0a), so they start nothing; their MCP definitions do load, the waiting script included, which U9 measures. The hooks always go through `~/.claude/agents`, so a worktree's session uses the main checkout. ccg's lookup answers "none" for a worktree, so no offer there: right, its graph is not built from that code.
- **`mcpServers`:** same three servers, commands and settings as `.mcp.json`, apart from the planned differences; the paths do not depend on the project. ccg's lookup was run for real with `-I`: found for the repository, `none` with exit 3 for `/tmp`.
- **Waiting script:** its last request starts by 8 s and takes at most 1 s, inside Claude Code's 10.
- **Prompts:** clear. The shared rule is long, but each sentence decides something.

### Proposed REVIEW.md lines

`falkor-chat/REVIEW.md`, *Always check* (source: M1). If M1 is fixed, replace "`scripts/test_machine_model_overlay.sh`, case 1, is the model" with the name of the restored case; otherwise remove that clause.

## U6a — Pass 2

**Scope & verdict:** the settled findings of Pass 1 and the changes made with them for S16 to S23, read against each other; whether S16 to S23 are closed is for `security-expert` to say. **Approve with suggestions:** all six earlier findings are fixed; three new minors, no blocker or major.

CPG: considered, not relevant — no loaded graph covers `claude/`.

**Run here** (load about 37): `test-start-dev-env.py` 27 passed (its mutants not run again); `test-wait-for-mcp-server.py --mutants` 9 passed, 0 survivors; `check-dev-env-agents.py --mutants` all killed; `check-mapping.py`, `check-coverage.py` and `test-ensure-environment.sh` green; `test_machine_model_overlay.sh --controls` PASS, no container left. `audit-team.sh` was not repeated.

### Earlier findings

- **M1 fixed.** Case 6 runs the script by hand on the dead port and reaches the stub; its control goes red with exactly that message. The clause in `falkor-chat/REVIEW.md` still names case 1: apply the line proposed in Pass 1 with "case 6" at the close.
- **m1 fixed.** Past tense, full date, and `status` first when it arrives late.
- **m2 fixed.** `run` leaves the outcome it told, and the success hook tells any other one, until 17 minutes. Both late cases are tested.
- **m3 fixed.** The clause is in teco's step 1, and the rows K028 to K031 and K038 name it.
- **m4 fixed.** The offer holds only if `status` shows no rebuild running.
- **m5 fixed.** Step 1 looks first and does not start during a stop; m7 is what follows from it.

### The fixes against each other

- **One speaker** in every case that ends within 14 minutes: the mark equals the outcome, so the success hook is silent after a failure that was told. With `run` dead there is no mark and it speaks after 30 s. A start that never ends is told once.
- **Two speak, on purpose,** only when a result follows "not finished". The second replaces the first and both are dated. If the result comes in the seconds in which "not finished" is being written, the two can arrive in the wrong order; the first one's `dev-env status` settles that.
- 17 minutes is enough: 10 of waiting and 6 of starting, with one minute for what `dev-env` does around them.
- `python -I -m clients.mcp.server` finds the server in both checkouts (import run).

### New findings

**m6 (minor; the text is read, the effect is from Claude Code's documentation). `${!LLMGATEWAY_@}` in the ccg command looks like a Claude Code variable.** Claude Code expands `${…}` in a server's `args`. An unset name is left as it stands, so `bash` still gets the right text, but the documentation says that `/mcp` then warns of a missing variable. Whether this also holds for an agent's frontmatter is not documented and was not measured. If it does, both agents show a permanent warning, and the command rests on how an unset name is treated.
*Fix, run in `bash` with and without such variables:* `unset $(compgen -v -X 'CCG_FALKORDB_*' CCG_; compgen -v LLMGATEWAY_) && exec …`, in both agents, `CCG_CLEAN` and the two mutants. Let `check-dev-env-agents.py` refuse any `${` in `mcpServers`.

**m7 (minor, read). An opening during a stop gets two answers.** The notice says that the environment is being brought up; its start is waiting behind the stop. teco's step 1 then sees the stop in `status`, tells the owner so and does not start. The owner can take that as "it stays down", and minutes later everything is up. The decision itself is kept; only the words disagree.
*Fix:* in step 1, "not while a stop is running (tell the user; if this session has just opened, its own start follows that stop)".

**m8 (minor, read). The plan describes the old limits.** §3.4 still gives hook 3 the 14 minutes of hook 2 and says that only a success can follow "not finished"; §3.7 allows only `CCG_SYSTEM` and `headersHelper` to differ from `.mcp.json`, while the ccg command now differs too.
*Fix:* `architect` replaces those sentences in place before the activation, since U9 tests against them.

## U5a — Pass 1

**Scope.** `git diff b22772ba 21e8243e` against plan version 7 §3.5 steps 1 to 5, §5 and FR-9, from an archive copy. Run: the stub suite (165 tests under a load of 25 to 50: 163 passed, two timing failures in `test_start`, both green on a quiet machine), the unit suite (149: 145 passed, four errors because my copy was partial; three of them passed with the missing files, the one that needs Git was not run), nine probes of my own, 34 mutants (16 on U4, 18 on U5a), and trial fixes. Not run: `tests/sandbox`, the shipped entry, the real `claude`. Steps 6 to 9 are out of scope.

CPG: considered, not relevant — none covers `dev-env/`, and the package was read in full.

**Verdict: needs changes** (M1 to M3). In each of them `stop` goes on without the question that the stakeholder's decision asks for.

### Findings

**M1 (major, verified). A server that is just ending is not listed, and its work is called dead.** `_not_up` has no case for a unit that is `deactivating`: it no longer listens, but may still be finishing a request or an MCP thread for up to 45 s. Planted: the agents' server's unit ending, connected to the database, one document at `processing`. `stop` asked nothing, named neither the server nor its connection (`_managed` hides every process of our units), and said "left from an earlier cut, and nothing works on it now". That sentence is printed whenever the server gives no reason to ask, also when nobody was asked: with the same workspace served from another port it was printed too, and the server was named nowhere, as it held no connection at that moment.
*Fix (tried: it is then listed and asks):* `elif state.ending: "it is ending, and may still be finishing its work"`; say "left from an earlier cut" only when that server itself answered with zero counts, otherwise "the database holds these as unfinished, and no server could be asked". Such a server is also one that step 6 must wait for.

**M2 (major, verified). What begins after the list is never told.** The list is made once. Then come up to 120 s of question and 90 s of drain, and 120 s more for the second question. Planted while the first question was open: a ccg rebuild, a program connecting to the database, and the main server coming up with 3 requests in work. After "yes", none was mentioned, and `shut_down` was reached with the services "as they were found before the question". The drain file does not hold these back: a rebuild does not ask our servers, and a server that was down at the list is not read.
*Fix (tried: all three are told and asked about):* look again after the drain and add to the second question what is new and a reason to ask. Compare by session, process, container, system and service, not by text, since a session goes from busy to idle. Leave out the health read of servers that were already drained or cannot drain (my trial read them again, and `test_a_server_that_cannot_drain` went red for it). Give `shut_down` the second look. A few seconds remain, which is acceptable; minutes are not.

**M3 (major, verified with a stand-in for `claude`; whether the real one ever does this is not known). A session list that lacks the caller's own session is believed.** With `CLAUDE_CODE_SESSION_ID` set and the list `[]`, `stop` printed "none" and went on without a question. The list is then proved incomplete, so other sessions may be missing too.
*Fix (tried):* when the variable is set and no entry is `own`, one line that asks: "the session that runs this command is not in the list, so others may be missing".

**m1 (minor, verified). Two ways to leave the drain file behind while everything runs.**
- `Ctrl-\` (SIGQUIT) ends the command with no cleanup.
- With `stty tostop`, `stop --yes &` is suspended at its first line of output after the drain began ("Stopped (tty output)"), with the lock and the file. The next `start` waits 10 minutes and gives up.

*Fix (tried, both gone):* add SIGQUIT to `SIGNALS`; ignore SIGTTOU and SIGTTIN beside SIGTSTP.

**m2 (minor, verified). One odd reply counts as "cannot drain", and its work is then not waited for.** A server that answered HTTP 500 once at the look was "started before it could count its work". It was asked about, but with `--yes` the drain did not read it, and a job that would have ended within seconds is cut.
*Fix:* conclude "cannot drain" from the reply only when it is HTTP 200 or 503 and a JSON object without the two fields; otherwise read it in the drain like a silent one.

**m3 (minor, verified). Four mutants survive the related unit modules, `test_stop` and `test_drain`.**
- `now.cut |= unsure` removed, and `_cannot_say` returning nothing: `Stopping.cut` is what U5b reports as cut off, and nothing pins it.
- A rebuild whose state is "unknown" is no reason to ask. Only this line covers a silent systemd when the databases alone run.
- The first look gives a server 1 s instead of `status_wait_s`: a busy one is then called stuck.

A fifth, without the check of the user in `_cypher`, survives too and changes nothing: the environment of another user's process cannot be read, so `identity.process` already gives nothing.

*Fix:* one assertion each. For the first two, call `run` with a `shut_down` that keeps what it gets; U5b needs that test anyway.

**m4 (minor, read). A rebuild started from another checkout is not seen.** The lock is looked for in this checkout's `cpg/.ccg-work`; a worktree has its own and can write to the same ccg database.
*Fix:* also look for the user's processes that run `clients.cli.main … refresh`, or name the limit in the README.

**m5 (minor, read). An agent's `stop --yes` can take longer than its tool call.** Ten minutes for the lock, 90 s of drain, then the stop itself. A caller that ends it with SIGTERM is cleaned up after; SIGKILL leaves the file, and from U5b on a half-finished stop.
*Fix:* the message with exit 3 and the agents' rule say how to run it (in the background, or with the longest limit), and to read `dev-env status` if it was cut off.

### U4, not in its Pass 2

- Two more tests that fail only under load: `test_it_is_waited_for_and_nothing_is_launched` (`sleep 10`) and `test_two_at_once_…`. The second shows a small real flaw: a holder that has emptied the file and not yet released the lock is added to `waited.for` as "another dev-env".
- `status` says "gave up at …" for an old failure even if the service ran later outside a unit, or until a power loss (read). It is `devops` m5, for services.

### Answers

- **Missing, late or odd answers.** Apart from M1, M3 and m2, all become a line that asks: Docker, systemd, `ss`, `CLIENT LIST`, ccg's lookup, a silent server, an unreadable count. An `ss` that prints nothing and exits 0 is caught by the comparison with `CLIENT LIST`. In the drain nothing but one reply with `draining: true` and zero counts is accepted (four mutants red).
- **Drain file.** Removed on "no", no answer, no terminal, Ctrl-C once or twice, SIGTERM, SIGHUP and a closed terminal, and not before `shut_down` returns. Ctrl-Z is ignored. Only m1 and SIGKILL leave it; `status` shows it and `start` removes it.
- **Could exit 3 be read as a yes?** No. Input that is not a terminal is never read, what was typed before is discarded, only `y` or `yes` counts. The text says nothing was stopped and that `--yes` needs the owner's agreement; whether an agent obeys is a rule, as FR-10 accepts.
- **`--yes`** skips both questions, as FR-2 says, and prints both lists.
- **Two stops, a start during a drain:** in order, by the lock; the waiting one does not touch the file.
- **`docker-run.sh`: breaks nothing here.** The image tag is the same before and after (computed: `6664a3966a68`), so no session rebuilds the image. With the root `.mcp.json`, `$$` is the `docker run` process, a child of the session. `unset` with no `DOCKER_*` set is fine under `set -u`. The new check of the endpoint costs up to 0.3 s and reads no input. Running sessions keep their containers; those have no label and cause the question until the session is reopened, as planned.

### What is solid

Attribution of programs and containers, the comparison of two sources, the reading of the drain with one open question per server, and the signal handling.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check* (source: M1 to M3):

- A command that lists what is in use before a destructive step is tested with something that begins after the list and before the step, with a service that is ending (neither up nor down), and with a list that lacks an entry known to exist (the caller itself). Each must be told before the step.

## U5b and U4c, Pass 1

**Scope.** Commit `9cc59bcd` against `cc5e4abe`, plan version 8 §3.2, §3.3, §3.5, §5, FR-1 to FR-3 and FR-9, from archive copies, under a load of 25 to 40. Hidden crashes of the main database are left out: plan version 9 answers them. Run:
- *Unit suite* (177): 175 passed; one needs Git, which my copy lacks; one in `test_guard` failed under load and was repeated alone.
- *Stub:* `test_shutdown` and `test_stop` (101): 100 passed, one is a flaw of the test (nits). Seven tests of `test_start` and `test_status` for U4's findings: passed.
- *Real containers:* five of the seven tests in `tests/sandbox/test_shutdown.py`: passed, two of them at the second try, because `/tmp` was full at the first.
- 26 mutants, 12 probes of my own, two trial fixes.

Not run: the rest of `test_start`, `test_status`, `test_rebuild` and `tests/sandbox`, ccg's own suite, the shipped entry.

CPG: considered, not relevant — none covers `dev-env/`, and the package was read in full.

**Verdict: needs changes** (M1, M2). In both, `stop` ends or leaves something and says the opposite. No path was found that loses confirmed data of a healthy main database without saying so.

### Earlier findings

U5a, Pass 1:

- **M1 fixed** for the list and the question (mutant red). What a forced end then cuts off is not named: m1 below.
- **M2 fixed.** A second list, compared by identity; the later steps work from it (mutant red). It brought m2.
- **M3 fixed** (mutant red).
- **m1 fixed.** SIGQUIT is cleaned up after, SIGTTOU and SIGTTIN are ignored (both mutants red).
- **m2 fixed** (mutant red).
- **m3 fixed.** The four mutants were planted again and are red.
- **m4 fixed** by naming the limit in the README.
- **m5 fixed** by the README ("Time") and the agents' rule; the message with exit 3 does not say it, which is enough.

U4, Pass 2 (analyst):

- **m1 fixed:** `units.holds`, used by `start` and `status`. `stop` does not use it: M2.
- **m2 fixed** in plan and code.
- **m3 fixed.** Both tests passed under load, and so did the two named in U5a.
- **m4 not fixed.** Without `cpg/.venv/bin/python`, `status` still says "unknown, internal error (FileNotFoundError …)" of a running ccg database (run again). Its reader is outside the `OSError` handling that `start` has.
- **m5 fixed** in the plan's table.

### New findings

**M1 (major, verified). A ccg rebuild goes on, and `stop` says "nothing that dev-env knows of" with exit 0.** `_ShutDown._ccg` walks `found.systems or ()`, so a lookup that failed counts as "no systems". Planted: a rebuild in its unit, and `ccg.projects --all` failing. The list said "it cannot be told whether a ccg rebuild runs"; after `--yes` the report did not mention it, the exit code was 0, and the unit was still running, with up to 3.5 GB on a machine that was to be freed. The lookup has a limit of 60 s, so a loaded machine is enough.
*Fix (tried: the rebuild is ended, `Ccg` and three server tests stay green):* when ccg cannot say, take the names from its lock files (`refresh-*.lock`) and from `<unit>.launched`. If a name is still missing, say in the report that a rebuild may run, and end with exit 1.

**M2 (major, verified). `stop` from another checkout ends servers that its own list calls "left alone", and their work is neither read nor named.** `Server.end` stops the unit whenever it is alive. Plan §3.5 step 6 asks first that the unit is shown to hold the service's process. Planted: all services started from one tree, `stop --yes` from a second one with the same state directory, two background jobs open. The list said "holds port …: left alone", beside "it is still starting", and "Work in progress: none". There was no drain, all three were stopped, and nothing was named as cut off. This repository has worktrees, and they share the unit names, the state directory and the main database.
*Fix (tried: all three stay, the database is saved and kept, exit 1):* before `end_unit`, if the unit holds the process on the port and that process is not `OURS`, leave it and name it. Say in the list that it runs from another checkout, not "still starting". The alternative, to accept such a server as ours and drain it, changes §3.3 and is for `architect`.

**m1 (minor, verified). Work that was cut off is not named in two cases,** although step 6 of the plan and the README promise it.
- A server that was already ending at the list and was then ended by force: "stopped; ended by force", exit 0, and no word of its document at `processing`. `now.cut` takes only servers that are up.
- A server that was stopped with two jobs open, and that somebody then started by hand: the line is left out, because `result.left` is set by then.

*Fix:* put an ending server into `cut`, and let the report ask whether *that run* has ended instead of `not left`. A mutant without the condition stays green, so a server that was not stopped and has unfinished work needs a test too.

**m2 (minor, verified; the fixes against each other). A short silence of Docker at the second list keeps both databases running, for a reason that is false.** The first list had both. In the second, Docker did not answer; this was shown, and `--yes` went on. By then Docker answered again, and both lines said "another container has taken its place since the list". It was the same container. The main database is not even saved. Safe, exit 1.
*Fix:* where the second look is "unknown", compare with the first list's id, as `systems` and `clients` already fall back.

**m3 (minor, verified). A paused main database: no question, "was not running", exit 0.** The container has our name, volume and port, and data that may not be saved. The list says "left alone", which does not count as a reason to ask.
*Fix:* a container with our name and volume that has not ended is a reason to ask, "left as it is, not saved", exit 1.

**m4 (minor, verified). A ccg sandbox that is left behind is not named.** A rebuild that was started by hand is ended by a signal to its main process only. With a child process and a container labelled `ccg.sandbox` planted, both lived on, and the report said "nothing that dev-env knows of". `start` and `status` have a note for it (`notes.sandboxes`, "up to 4 GB").
*Fix:* add that note to "Still running".

**m5 (minor, verified). A file that cannot be written ends the command without its report.** With ccg's log not writable, `launch.open_log`, which stands outside the `try` in `end_ccg`, ended the stop after the servers: the main database was neither saved nor mentioned, and the cut work was not named. The same happens at `mark.write`. Exit 1, nothing is lost.
*Fix:* move `open_log` into the `try`; treat a failed mark as "saved and left running, because …".

**m6 (minor, verified). Eight of my 26 mutants survive the tests of their code,** also all eight together.
- *The fallbacks of the second look:* `systems`, `clients` and `known` of the first list dropped. The first one is M1 again.
- *A silent systemd after the yes:* both checks in `ending.py` (before the unit is stopped, and after). They are what keeps the main database for a server of which nothing is known.
- *The rest:* a rebuild that did not end no longer counts for the exit code; `_is_refresh` without the check of the unit; the condition on `cut` (m1).

*Fix:* one assertion each; for the first, a lookup that works once and then fails, with a rebuild running.

**Nits.**
- Ctrl-C a second after the shutdown was sent says "it had not stopped after 60 s".
- `test_a_child_that_outlives_the_reload_parent` reads the file `child` as soon as the port listens, before the stub has written it: failed in the suite and in one of three runs alone. Wait for the file.
- `dev-env/AGENTS.md` says that the agents' hooks (U6a) are not built; the parent commit built them.

### Answers

- **Other programs.** Apart from M2, no path was found that signals or stops something not ours: handles are taken before the last look, a listed process is compared again, databases go by id. The planted look-alikes and databases of other builds survive.
- **"Saved" without proof:** none found for a database that `stop` ends itself. Only a printed `0` counts, and every other outcome is exit 1.
- **Order:** servers, rebuild, ccg's database, main database, each waited for. A server that is left keeps the main database.
- **Signals.** Ctrl-C, SIGTERM, SIGHUP and SIGQUIT remove the drain file, and a shutdown under way is told and marked. After SIGKILL the next `start` clears both files. Two `dev-env` at once are put in order by the lock.
- **A listed database that was replaced before the second list: right.** The new one is shown as new and asked about, so ending it is agreed to (FR-9), and it is saved properly (FR-2). Exit 1 is right as well: nothing proves the last save of the one the owner first saw, and exit 0 means "the data saved". The last line of the report says so.
- **The 83 mutants: the missing repeat matters.** The rework moved the code that the first 45 were planted in, and eight of my 26 survive. That is no reason to repeat all 45. Repeat those in `stop.py` (second look, `cut`), `shutdown.py` and `ending.py` after the fixes.
- **`waited.for`: cosmetic.** It can add "and another dev-env" to one sentence of the session report. No decision reads it. Fix it when the file is open.
- **"gave up at" in `status`: minor, and more visible since U5b.** Planted: a failed launch, then the server by hand, then a clean `stop`. `status` says "gave up at …" with the old time, so a clean stop reads like a failure. The time is right and nothing acts on it. Say "its last run in its unit ended …", or let `stop` write a record for a process outside a unit. Before everyday use, not before the merge.
- **Growth-stops: pass.** Plan 12,335 → 13,667 words, README 1,210 → 1,831, `AGENTS.md` 733 → 1,135: new scope, present tense, no list of findings. No line is over 700 characters.
- **Documents against the code:** right but for the nit above, the promise in m1, and "0 … everything stopped and the data saved" (M1, m3).

### What is solid

The save and shutdown of the main database, the second list by identity, the record of how a unit ended, and the tests of the shutdown, which plant each reply instead of assuming it.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check* (source: M1, m2):

- Where a command falls back or loops over the result of a lookup (`found or ()`), plant the lookup's failure together with the thing it would have found, and read the final report and the exit code, not only the warning before the question.

## U5b and U4c, Pass 2

**Scope (2026-12-25).** Commit `88d2e175` against `d82e3f0f`, plan §3.2, §3.3, §3.5 as committed there, from archive copies, load 30 to 60. The run record of the main database and the exited container (U5c) are left out. Run:
- *Stub:* `test_stop`, `test_start`, `test_shutdown`, 210 tests: 209 passed; `test_a_slow_server_is_still_starting…` failed under load and passed alone. Not one uninterrupted run: my limit of two hours cut it after 183 tests, and the classes `Servers` and `StartAfter` were then run whole. `test_status.Ends` (9): 8 passed, one the second time, alone.
- *Unit:* 190, 188 passed; two need Git and `dashboard/`, which my copy lacked.
- *`test-ccg-falkordb.sh`:* 612 checks, all passed, in two runs (8 failed at first because my copy lacked `cpg/ccg`).
- 22 mutants in Python and one of the drift check, 8 cases of my own, a sweep that fails one call at a time (66 stops), five trial fixes.

Not run: `tests/sandbox`, `test_rebuild`, `test_drain`, the rest of `test_status`, a real download, the shipped entry. No run was void for lack of space.

CPG: considered, not relevant — none covers `dev-env/`, and the changed modules were read in full.

**Verdict: needs changes** (M3, M4). Both halves of the stopping condition were broken by one unanswered question: M3 ends something foreign, M4 gives exit 0 with an unproven save. Every earlier finding is fixed.

### Earlier findings

U5b and U4c, Pass 1:

- **M1 fixed.** Rebuilds are found by lock file, launch record and process, with ccg silent from the first or the second list on.
- **M2 fixed** for a unit whose state is read; one silent answer brings it back for a rebuild: M3.
- **m1 fixed** (work of an ending server, and of the run that ended). **m2 fixed** (mutant red). **m3 fixed** (paused, or under another name: asked, exit 1; mutant red). **m4 fixed** (the child ends, the sandbox is named, exit 1; mutants red). **m5 fixed** (log and mark; mutant red).
- **m6 fixed:** the eight have assertions now. New survivors: m10.
- **Nits fixed:** the wait after Ctrl-C, the test's wait for `child`, the hooks in `AGENTS.md`.
- **U4 m4 fixed**, **"gave up at" fixed:** the tests in `test_status.Ends` pass.

Security, U4c and U5 recheck: **S25 fixed**, **S26 fixed** (marks, the fixed line, `AGENTS.md`), **S27 fixed** for both start scripts; one more place in m11.

Operations: (1) port range **fixed**, but see m8; (2) full disk **fixed**; (3) refused exec **fixed**; (4) own unit **fixed** (mutant red); (5) time bound **fixed**, it no longer promises an end; (6) sandboxes **fixed**, but see m8; (7) Ctrl-C during the download **fixed**.

### New findings

**M3 (major, verified). One silent answer of systemd, and `stop` ends another checkout's rebuild.** `ending.end_rebuild` reads the unit's state twice. `units.elsewhere` is asked only of the first answer; after a silent one it says "not elsewhere", and `end_unit` acts on the second. Run: the rebuild launched from one tree, `stop --yes` from another, only the first of these two `systemctl show` calls failing. The unit was stopped, the report said "Rebuild of ccg's graph …: stopped", exit 0. Read, not run: the same gap is open when the other checkout launches between the two reads.
*Fix (tried: the unit stays, is named, exit 1; class `Ccg`, seven server tests and `unit/test_stop` stay green, with all five trial fixes in place):* ask `elsewhere` of the second state too, just before `end_unit`. The test has to fail **one call**, not all from a moment on: see m10.

**M4 (major, verified). A main database that ended unproven gives exit 0, "was not running", if Docker was silent at the first list.** `_ShutDown._database` calls the end unconfirmed only if one of the lists says `OURS`; `UNKNOWN` falls through to "was not running". Run: Docker fails for the first list, which says so; the database crashes during the drain; Docker answers again. With Docker answering throughout, the same crash gives exit 1. The record of U5c does not close this by itself, because a silent Docker cannot be recorded either.
*Fix (tried: exit 1):* `UNKNOWN` in either list, and nothing there now, is "it does not run, and it could not be told whether it did, so its last save is not confirmed". The price is an exit 1 when it had really been down.

**m7 (minor, verified). The child of a `--reload` server outlives its parent, serves on, and `stop` exits 0.** `start_server.sh` uses `--reload` unless told otherwise. With the real uvicorn, a parent killed by SIGKILL leaves a child that goes on answering on the port; its command line has none of our signs. Run with a stub whose parent ended during the drain: "Main server: was not running; process N holds port …: left alone", the main database shut down, "nothing that dev-env knows of", exit 0.
*Fix (tried, tests as in M3 green):* a process on the service's port that runs from that service's own venv and is classed `OTHER` is "not stopped". It need not be signalled.

**m8 (minor, verified). The rule "could be ours" for an unreadable container does not cover ccg's sandboxes.** A rebuild is ended by force and its sandbox, labelled `ccg.sandbox`, cannot be read: the list names it as unknown, then `_sandboxes` takes it for gone, "Still running" is empty, exit 0. The same container, readable, gives exit 1.
*Fix (tried):* in `_sandboxes`, an unreadable container counts as not proven to be gone.

**m9 (minor, verified). A checkout inside this one counts as this one.** `units.elsewhere` accepts any folder below `cfg.repo`. A main server still starting from `<repo>/.claude/worktrees/x` was stopped as ours, exit 0. Today's only worktree lies beside the repository, so nothing is hit now; `.claude/worktrees/` is where Claude Code puts its own.
*Fix (tried, tests as in M3 green):* compare with the folders that the launches use, `falkor-chat`, `dashboard` and `cpg`.

**m10 (minor, verified). `OneQuestionFails` cannot see M3, and four mutants of mine survive.** It fails a program always, or from the drain on, never for one call. The survivors that matter:
- `end_ccg`: Docker silent after `down` no longer counts as "may still run";
- `_sandboxes`: a silent Docker counts as "gone";
- `_servers`: an internal error while a server is ended no longer holds back the database and exit 0;
- `Stopping.also`: another checkout's ending server is put into the cut work.

*Fix:* a sweep that fails exactly the k-th call of `systemctl` and of `docker`, for every k, once with our own units and once with another checkout's, and requires: exit 0 only with nothing left, and nothing of the other checkout ended. That covers the first two and M3; the other two need an assertion each. It took me about an hour under this load, so it may be a test that is run on request.

**m11 (minor, read). `falkor-chat/compose.yaml` still starts the main database's image by the tag,** and it opens the volume `falkordb-data`. This is S27 by another door. *Fix:* the same digest. The other places that name the tag start throwaway databases for tests and evaluations and can stay.

**m12 (minor, verified). README: "Exit 0 means that nothing of it runs any more" is not true.** Exit 0 also comes with a download of the image under way, a sandbox left by an earlier rebuild, a rebuild inside an agent session, and a storefront demo of the list; all are named, and the plan wants it so. The next sentence says that the main database goes on for another checkout's rebuild; it goes on only for a server. *Fix:* "…that every service has ended and the data is saved; what else runs is named", and "server" alone in the second sentence.

### Answers

- **Can it end a process that is not this repository's?** By process: no way found. Program folder, module and unit are looked at again after the handle is taken, and the children are those of the refresh itself (mutants red). By unit: M3 and m9.
- **"Left and named" and keeping the database:** consistent for servers. All 13 single failures of `systemctl` with another checkout's units left the servers alone; only the rebuild fell (M3).
- **One question failing once, our own units:** each of the 22 `systemctl` calls and 31 `docker` calls of a stop, one at a time: no exit 0 with a unit, a container or a process left.
- **Image digest:** right. Both scripts name the same one, both live containers run that image although started by the tag, and the drift check compares ids. A mutant that accepts any image is red.
- **Growth-stops: pass.** README 1,831 → 2,062 words, `AGENTS.md` 1,135 → 1,290: new behaviour, present tense, no list of findings, no line over 700 characters.

### What is solid

Finding rebuilds in three independent ways, the refusal of Docker told apart from the database's own, the comparison by run for the cut work, and that a unit is judged by its folder and by what holds the port.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check* (source: M3, m10):

- A guard that is asked of one reading of a state, while the action uses a later one, is tested with only the first reading failing. A stub that fails always, or from a moment on, cannot show this: fail exactly the k-th call, for every k.

## Combined review before the gate

**Scope (2026-12-26).** 9f737888 (U8), 3b65ab88 (U5c, U5d), `activation.py` (bd3a491f) and the merges 35c5401d, 3808550e, 5b429067, at 5b429067. The bar is the product owner's: lost data or a false "saved"; something foreign touched; a weaker key guard; start, status or stop that does not work in normal use here. Everything else is one line under Backlog.

CPG: considered, not relevant — none covers `dev-env/`, and the changed modules were read in full.

**Verdict: approve.** No finding at the bar. The stopping condition holds in everything I ran. One condition before step 4 of the activation is below; it is about the main tree, not about this branch.

### Checked

- **The activation, rehearsed again on 5b429067,** so for the first time with the save rule, the kept log and U8's code together: all three cases as expected, 0 deviations, live containers unchanged, load about 30. From `stop --yes` until compared: 149 s. This replaces the rehearsal on 88d2e175 as evidence. The broker's entry point is absent in it.
- **The same steps on a throwaway that held a dump of the live database** (2026-12-23, 522,182 relationships in the largest graph): `begin` to `compare` all YES, a copy with its check 26 s, 95 MB of memory against the checker's 1 GB.
- **`activation.py --live`, read path by path:** the live volume is written only by `SAVE` and by `restore`. `restore` takes only a copy whose recorded and present SHA-256 are the one given, under `dev-env.lock`, with no container on the volume, and swaps the file in one step while the old one is kept. An error, a time limit or a missing record gives no YES. `compare` saves the live database before it compares: a bad state can then reach `dump.rdb`, but both copies exist by then.
- **One failing question at a time,** the sweep that m10 asked for, on stubs with a broker of ours running: each of the 14 `systemctl` calls, and each `docker` call after the endpoint check, 29 with a good end and 17 with a database that crashes during the drain. No exit 0 without a proven end; no "every write … is saved" after a crash; no drain file left.
- **Earlier findings:** M3 fixed (`elsewhere` is asked of the second state too; read). M4 fixed (sweep). m7, m8, m9 fixed (read).
- **Broker:** `dev-env` uses the entry point only, drops its error output and unknown fields, and never names the key's folder. Its second line reaches an agent marked as the owner's. A process that hides itself like the real one (not dumpable) is still found by `broker._running` (run with a stand-in).
- **Two databases on one volume:** the start script refuses on any running, paused or restarting container with the volume, and on no answer; a second start with the same name fails at `docker create`. Every removal is by id and without `--force`. Read; its real-container tests are in the coordinator's run.
- **Merges:** only 35c5401d had a conflict (`app.py`). Drain and spending record are both wired in all three ways the app is built; a storefront ignores the drain and keeps its record. The files that both sides touched show no lost change.
- **Unit tests:** 223, one error, which needs a Git checkout and my copy had none.

### Condition before step 4 of the activation (verified)

**The main tree is not clean, so the merge cannot be made as it stands.** The storefront build has uncommitted changes in four files of this branch: `falkor-chat/server/falkorchat/app.py`, `config.py`, `scripts/start_demo.sh`, `scripts/test_queries.sh`. A trial merge of their present content has two conflicts, both in `app.py`: the import line, and the block where the branch renamed `storefront_kwargs` to `deployment_kwargs`. The new line `storefront_kwargs["turn_record"] = …` has to take the new name, or the storefront ends with a `NameError` at its start.
*To do:* that build commits first, `main` is merged into the branch once more, and that `app.py` is reviewed with its tests, before the live gate. The everyday servers also run from that working tree, so nobody should edit `falkor-chat/server/` there between steps 4 and 7.

### Backlog

- `activation.py`: `coordination` can shrink for a good reason (the hook after an edit of a plan or ledger). That gives a NO which the owner then has to judge: edit no coordination files from step 2 to step 7.
- `activation.py stopped` accepts a shutdown from anywhere in the kept log, so from an earlier run of the same container too. Today's live container has had one run only (read).
- `start_falkordb.sh`: a kill during the copy of a log leaves `.unfinished.*` in `db-logs/`, which nothing removes.
- The gap between the last look at the broker and its stop stays, as `dev-env/docs/BACKLOG.md` says.
- Keep the one-call-at-a-time sweep as a test that is run on request: about 20 minutes under this load.

### Not checked

The real broker, `--live`, a reboot, a Claude Code session, Ctrl-C (read only), the full suites (the coordinator's run), and the growth of the plan (not in scope).

## Spec check at the close

**Scope (2026-12-28).** The uncommitted `dev-env/docs/DESIGN.md` (whole component, every file of `dev-env/devenv/`, `libexec/` and the entry read), `dev-env/AGENTS.md` and `README.md`, `falkor-chat/docs/SERVER.md`, `dashboard/docs/DESIGN.md`, `claude/docs/SPEC.md`, K-055, and the `dev-env` sentence in root `AGENTS.md`, against the shipped code; for `claude/` the committed one.

CPG: considered, not relevant — none covers `dev-env/`, and the check is of sentences against code that was read directly.

**Verdict: needs changes.** Four statements about `stop`, all in `dev-env/`, each repaired by the wording below. The other four documents have no untrue statement and no omitted contract that I found.

### Findings

**S1 (blocker, verified). `dev-env/docs/DESIGN.md` §6, "Exit 0" and "Exit 1": a stop that leaves something of another checkout exits 1, and the text says 0.** §3 says that a unit or broker of another checkout "is not ours"; §6 says that exit 0 means "no service of ours is left" and that other programs "do not change that". Code: `ending.py` `end_broker` and `_is_elsewhere` set `left` (the second also `failed`), and `shutdown.py` `run`, `whole = not any(e.left …)`, makes that exit 1. Run with the real functions: nothing left 0, broker of another checkout 1, its rebuild 1. `README.md` has it right. A container that is paused or under another name, with the main database's data, or ccg's own, gives 1 too.
*Wording, for the last sentence:* "Exit 1 follows when something of ours runs or may run; when a server, a dashboard, a broker or a rebuild of another checkout, or a container that has the main database's data or is ccg's, was left alone; when sandboxes of an ended rebuild are not known to be gone; or when another run had replaced the main database of the first list."

**S2 (major, verified). `DESIGN.md` §6 step 3 and `README.md`, "What `stop` does", 3: the 90 s limit the wait, not the refusal.** Both say that the servers refuse new work "for at most 90 s". Code: `stop.py` `run` creates the drain file before the wait and removes it only at the end or after a no, so the servers go on refusing through the second look, its question (up to 120 s) and the ending. Run: the file is there while the second question is asked.
*Wording, DESIGN:* "**Drain:** from here until the end, or a no, the drain file makes both servers refuse new work. `stop` waits at most 90 s until each has said in one answer that it does and that nothing is unfinished." *README:* "Both falkor-chat servers refuse new work with an error from now on. It waits at most 90 s until each has said itself that nothing is unfinished;"

**S3 (major, verified). `README.md`, "With no terminal": "with none, it stops everything at once" is not always so.** The drain and the second look still come, and what they find is asked about by the same rules. Run without a terminal, with a clean first list and a reason at the second look: exit 3, nothing stopped. `DESIGN.md` §6 steps 2 and 4 are right.
*Wording:* "with none, it goes on without asking: it waits for unfinished work, looks once more, and ends with exit 3 only if there is a reason to ask by then."

**S4 (major, read). `DESIGN.md` §6, "Main database": the list of when it is left running lacks cases.** It reads as complete, and names only "a server". Code: `shutdown.py` `SERVERS` includes the dashboard, so one that did not end keeps the database too; `database_end.py` `look` leaves it when the first list could not tell which container it was, or another container has taken its place; `_shut_down` and `_changed` leave it when the mark cannot be written or its restart policy cannot be taken off, and `_in_use` when ccg's log cannot be written. All give exit 1.
*Wording:* "It is left running when the save fails, the shutdown cannot be sent or is refused, a file that `stop` needs cannot be written, its restart policy cannot be taken off, it is not known to be the container of the list, or somebody needs it: a server or the dashboard that did not end or comes up again, or a falkor-chat server that was not in the list." In `README.md`, "a server still needs it" becomes "a server or the dashboard still needs it".

### One-liners (no second pass for these)

- `DESIGN.md` §9, "a name that others chose stands in ‹ ›": not the container that holds the web console's port (`services.py`, `_holder`). Its name can hold no blank, so nothing can be faked with it.
- `DESIGN.md` §1, "or cannot be told": without a `docker` command nothing is refused, and the databases are `unknown` (`identity.py`, `docker_refusal`).
- `DESIGN.md` §8: the values of `rebuild.outcome` are missing: `launched now`, `already running` or null.
- One fact in two specs, all copies true today: the waiting script (`SERVER.md` §2, `SPEC.md` §2.1) and the dashboard's 5 starts (`dashboard/docs/DESIGN.md` §11, `dev-env/docs/DESIGN.md` §4). One should cite the other.

### What the writers reported

- **`stop` without a terminal goes on when there is no reason to ask:** true (`stop.py`, `run`: `found.asks and not _agreed`). What was left untrue is S3.
- **`start --help`, "about half an hour":** true, in `cli.py` `parser`; the docstring of `launch.py` `ccg_rebuild` says it too. Code text; the specs say about 36 minutes.
- **FR-2, a rebuild started in an agent session cannot be ended:** true premise. `ending.py` `is_refresh` accepts this checkout's own refresh command whoever started it; only one inside the session's MCP server is left. The spec says it right; the requirement needs the narrower words.
- **`dashboard/dashboard/__main__.py`:** true, "Journal-friendly … journald stamps the time". Code text; `dashboard/docs/DESIGN.md` §10 is right.

### What is solid

Nothing that `dev-env/AGENTS.md` gave up is lost: every state file, JSON field, note kind and the warning on foreign text is in §7 to §9, and the live `status --json` has the documented fields. `SERVER.md` matches the code on the counts, the refusal, both `/health` replies, `readiness`, the sample data and the log and save rules of the main database. The dashboard's nine commands, six keys and unit settings, and `SPEC.md` §2.1, §7, §9 and check 20 match. K-055's fact is true. The root `AGENTS.md` sentence is true. Section numbers are kept, and no change history is told.

### Not checked

No suite was run. Measured times (about 23 s for a starting server, the dashboard settings without effect) and Claude Code's own behaviour are taken from the cited records.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check* (source: S1, S4):

- A spec's sentence on when a command exits 0 or not, or leaves something running, is checked term by term against the expression that decides it: for each term, set it alone and compare what the sentence predicts with what the code returns.

### Recheck of the corrections (2026-12-28)

- **S1:** fixed. `DESIGN.md` §6 gives exit 1 for each kind that `shutdown.py` `run` counts, and agrees with `README.md`.
- **S2:** fixed in both files. The refusal lasts until the end or a no, and the 90 s are the wait; the paragraph on a no or a signal fits it.
- **S3:** fixed. `README.md` now says the same as `DESIGN.md` §6, steps 2 and 4.
- **S4:** fixed in both files. Every reason in `database_end.py` and `_in_use` is covered.
- **One-liners:** §1, §8 and §9 are fixed and true. The facts told in two specs stay, by the coordinator's choice. The three code texts are true now.

**Final verdict: approve.** No new untrue statement. Read against the code; nothing was run again.
