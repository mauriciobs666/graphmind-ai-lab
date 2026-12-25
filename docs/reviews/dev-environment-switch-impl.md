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
