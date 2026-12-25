# One command to start and stop the development environment: implementation plan

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0080 · **Version:** 7 (2026-12-24, limits, fixed environment and by-hand starts follow the U4a reviews) · **Reviews:** `docs/reviews/dev-environment-switch.md` · **Item:** `GAL-F0080`

## 1. Goal and scope

Build `dev-env/dev-env start | stop | status`, a small program that runs the start scripts this repository already has, and make opening a `teco` or `tico` session run its `start` in any project. Requirements: `docs/requirements/dev-environment-switch.md` (FR and AC numbers below are its own).

Out of scope: starting after a reboot, freeing disk space, deleting data, managing the local model server, and the broker itself (`docs/plans/simple-hosted-key.md` §3.6, unit U8). Units U1 to U7 deliver the other five services without the broker; U8 adds it.

## 2. Context and findings

CPG: considered, not relevant — only `cpg_falkorchat` is loaded, and the change is mostly shell, hooks and process control outside it.

**What exists**

| Service | Started today by | Address | Facts that matter |
|---|---|---|---|
| Main database | `falkor-chat/scripts/start_falkordb.sh -d` | 127.0.0.1:6379, console :3000 | container `falkordb-dev`, `--rm`, no label, volume `falkordb-data`; a taken port 3000 makes the whole start fail; Redis is process 1 in the container and runs as root |
| Agents' server | `falkor-chat/scripts/start_agent_team.sh` | :8200 | workspace `agent-team`, no reload |
| Main server | `falkor-chat/scripts/start_server.sh` | :8000 | workspace `acme`; default `UVICORN_ARGS=--reload`; `pip install` on every start; loads the sample data |
| ccg's database | `cpg/infra/ccg-falkordb.sh up` | 127.0.0.1:6390 | labelled `ccg-falkordb=1`; empty after a stop, its read users included |
| Dashboard | `dashboard/run.sh` | :8300, `/healthz` | |
| Broker | `cpg/infra/ccg-broker.sh start`, not built yet | socket | |

- Both falkor-chat servers and the storefront demo run the same command from the same venv, `falkor-chat/server/.venv`. Both start scripts accept **any** database that answers PONG on 6379, so the check of whose database it is must come before them.
- The tank agent's stack (`falkor-chat/compose.yaml`) uses the same volume `falkordb-data` and has `restart: unless-stopped`. Two databases on one volume corrupt it.
- `claude/teco/hooks/ensure-environment.sh` starts the main database and the agents' server and reports CPG freshness. It does nothing outside this repository. It launches under a lock file, `~/.local/state/graphmind-ai-lab/agent-team-8200.lock`, held for the server's whole life.
- falkor-chat runs MCP background jobs in untracked daemon threads (`falkor-chat/server/falkorchat/mcp.py:_default_schedule`); REST background work runs inside its request. A reply or an embedding in progress has no record in the database, and a resumed run keeps its old start time, so the database alone cannot say what is unfinished. A kill leaves a document at `processing` or a run at `running` for ever. uvicorn has no shutdown time limit set, and open MCP streams would make it wait.
- The web UI badge and `falkor-chat/scripts/verify_workflows.sh` share one list, `services.py:DEMO_EXPECTED_DEFS`: the workflow that answers a mention (`triage`) and an example (`access-request`). The mention trigger does not check channel membership, so a new channel needs no seeding. Definitions are published in the shared graph `reference` and copied into each workspace: here `access-request` is published but not copied into `agent-team`, whose badge says not ready for that reason.
- No container on this machine has a restart policy today, and the dashboard's systemd unit was never installed.
- The machine is native Ubuntu (systemd 259, a user manager, no lingering), not WSL2. A process started from a terminal or an agent session stays in that terminal's control group even after `setsid`: the memory guard (`systemd-oomd`) ends whole groups, so a heavy process could take the session and all services with it, and a logout ends them without a clean stop.
- Knowledge-base search needs an embedding model from the local model server, which this feature does not start.

**Claude Code (2.1.358, official documentation read on 2026-12-24)**
- `mcpServers` in an agent's frontmatter accepts full server definitions, which connect when the agent runs as the main session or as a delegate. Definitions and hooks in `~/.claude/agents/` need no trust step; those in a project's `.claude/agents/` do.
- `SessionStart` matchers tell `startup`, `resume`, `clear`, `compact` and `fork` apart. The hook does not fire for a delegate.
- A command hook with `asyncRewake` runs in the background; exit code 2 wakes the agent with the text on stderr, and its output with exit code 0 is lost (measured). A command hook with `async: true` never wakes the agent: its `additionalContext` arrives on the next turn the owner types (measured). Neither is shown to the owner directly. Claude Code enforces the time limit of the first kind, not of the second. All hooks of one event start in parallel. With `-p`, a background hook is killed when the run ends.
- An HTTP MCP server that is down when a session opens is given up after 4 to 9 s unless its definition makes Claude Code wait (§3.4). Its tools are then not offered, so no call can reconnect it; `/mcp reconnect <name>`, typed by the owner, does (measured).
- A delegated agent uses the servers of its parent session where the names are the same. The servers of its own frontmatter start as well, unused, each time it is woken, and end when it stops (measured).
- `claude agents --json` lists open sessions with project, status and process id. It worked without a terminal.
- `~/.claude/agents` is a link to this repository's `claude/`, so the repository is found from any project with nothing to install.

What the documentation does not settle is probed in U0a (§4.1).

## 3. Design and rationale

### 3.1 The command

New top-level component `dev-env/`: Python standard library, no venv, no installation. The entry `dev-env/dev-env` runs `/usr/bin/python3 -I` with a fixed environment (§3.2). Files: `devenv/config.py` (the services table and paths as one `Config`), `identity.py`, `services.py`, `sessions.py`, `cli.py`.

| Call | Does | Exit codes |
|---|---|---|
| `start [--rebuild-ccg [<system>]] [--only <service>] [--json]` | starts what is down | 0 all ready; 1 at least one service not ready |
| `stop [--yes]` | §3.5 | 0 stopped; 1 something failed or is still running; 3 nothing was stopped: confirmation needed or declined |
| `status [--json]` | reads only, takes no lock; also shows whether a start or a stop is running now, a leftover drain (§3.5) and each rebuild's state | 0 all ready; 1 otherwise |
| any | | 64 wrong use; 2 another `dev-env` still held the lock after 10 minutes, nothing done |

`start` prints one line per service: name, `ready` / `already running` / `not ready`, address, reason. It then prints notes: the graph of each ccg system (§3.6), present or empty, sessions that may need to reconnect, free memory, a server without drain support, and whether the local model server answers ("knowledge-base search will not work" if not; its address comes from the configuration files the falkor-chat scripts resolve, and nothing else in them is printed). A broker that is not built yet reads "not available yet" and does not change the exit code. `--only` serves tests and repairs. Tests pass their own `Config` through a runner in `dev-env/tests/`; the shipped entry has no test switch.

*Why a new component:* the command spans four components, and a shell version of the identity, lock and session logic would be harder to test. *Rejected:* extending `ensure-environment.sh` (one agent's hook, no stop); a Compose file (replaces scripts that work); installed systemd unit files (they invite starting at login; the transient units of §3.2 leave no file).

### 3.2 Start

1. Take the lock `~/.local/state/graphmind-ai-lab/dev-env.lock`. `start` and `stop` share it, so they never overlap; the later caller says it is waiting and for what, a stop or another start, for at most 10 minutes; the `--json` result records it too. No child inherits the lock. The first act of `start` under the lock is to remove a leftover drain file (§3.5), and to say so, whether the servers are running or not.
2. Main database, then the agents' server. Then in parallel: main server, ccg's database, dashboard, broker.
3. If the main database is not ready, the two falkor-chat servers are reported as skipped for that reason; the rest still starts.

**Time.** From taking the lock, one `start` has 6 minutes in all; every wait, Docker call and probe also ends with that total, and a probe's limit covers its whole reply. The main database and the agents' server together get at most 4 of them, so the others always have 2. What is not up by then is "still starting", or "not launched, no time left", and its unit goes on. So a second `start` never runs out of its 10 minutes behind a first one, and the two together stay below the 14 minutes of §3.4. A start that waited longer than that, behind several others or a long stop, is still told: as "not finished", or as exit 2.

**Fixed environment.** The command serves every project, so nothing of the caller's project may reach services that outlive its session. The shipped entry therefore replaces its own environment before anything else, whoever calls it (hook, agent or owner):
- `HOME`, `USER` and `LOGNAME` from the account; `PATH=/usr/local/bin:/usr/bin:/bin`; `XDG_RUNTIME_DIR=/run/user/<uid>`; `LANG` as given. These are what a launched service gets, beside its own settings.
- `CLAUDE_CODE_SESSION_ID`, kept for the command itself (`stop`) and passed to nothing.
- Everything else is dropped, `DOCKER_*`, the proxy and the certificate variables included. A proxy, if one is ever needed, is set in `config.py`.

**Docker must be local.** Before anything is looked at, `start`, `stop` and `status` ask Docker for the endpoint it would use, a context chosen in its own configuration included. Anything but `unix://` is refused by name, and nothing is done.

**Launch.** Each server, the dashboard and a ccg rebuild run in their own transient user unit: `systemd-run --user --collect --unit=graphmind-<service> --description=<service>`. This needs no password and no file, and nothing remains after a reboot. A memory problem then ends one service, not the session, and a logout stops the servers cleanly.
- The unit gets the working directory, `KillMode=mixed`, `TimeoutStopSec=45` (a server can be held 30 s by a search whose model is silent, and then takes up to 10 s to close its requests), one log file per service (created first, mode 0600) and `env -i` with an explicit environment: the fixed one above and the service's own settings. The user manager's environment does not get through; `UnsetEnvironment=` drops `LD_PRELOAD`, `LD_AUDIT`, `LD_LIBRARY_PATH`, `BASH_ENV`, `ENV` and `PYTHONPATH` as well, because `env -i` itself, or the `ExecStopPost` line, would still load them. The description is fixed, because the default one writes the whole command with its environment to the journal.
- The dashboard's unit carries the settings of today's `dashboard/deploy/dashboard.service`, hardening and limits included, except `ProtectKernelModules=` and `CapabilityBoundingSet=`: this system's user manager refuses them and the unit would not start. `PrivateTmp=`, `ProtectKernelTunables=` and `ProtectControlGroups=` are accepted but have no effect here, so no document claims their protection. It also has `KillMode=control-group`, `Restart=on-failure`, `RestartSec=5`, `RestartPreventExitStatus=2` and a limit of 5 starts in 300 s, so that a taken port does not loop for ever. Its watchdog, which exits and expects a supervisor, keeps working.
- `ccg-broker.sh start` runs under `systemd-run --user --scope`, which only gives it its own control group. The scope has no fixed name, so a second one cannot collide.
- Only if there is no user manager at all (no `$XDG_RUNTIME_DIR/systemd/private`) are services launched with `setsid`, and the output says that they share the caller's control group. The main server and the dashboard then run under a lock file of their own, like the agents' server, and a held one means "already starting". A manager that is there but does not answer is "not ready, the user manager does not answer", and nothing is launched.
- Every falkor-chat launch gets `FALKORDB_CONTAINER_NAME`, `FALKORDB_VOLUME` and `FALKORDB_WEB_PORT` from `Config`, so a test can never fall back to the live names. The scripts get absolute paths; the command resolves its own real path once.
- The two servers get `UVICORN_ARGS="--port <port> --workers 1 --timeout-graceful-shutdown 10"`, so there is no reload. The one worker is explicit because `/health` counts the work of one process only (§3.5), and uvicorn would otherwise read `WEB_CONCURRENCY`.
- The two servers also get `FALKORCHAT_DRAIN_FILE` from `Config`, the same path that `stop` uses, and do not depend on the scripts' default. `start_server.sh` keeps `--reload` when run by hand.
- `start` reads a unit's state before launching. `active` or `activating`, which includes the wait for an automatic restart: it waits for the service and launches nothing. `deactivating`: it waits for the end, then launches. A launch refused because the name is already loaded is not a failure: the state is read again. If the unit disappears during the wait, the service is "not ready" at once.
- After its last attempt a unit is gone, and only its log tells why. So every unit has an `ExecStopPost` line that records each end in the state directory: the time, `SERVICE_RESULT`, `EXIT_CODE` and `EXIT_STATUS`. `status` says "restarting after a failure" while a restart is pending. For a service with no unit whose last end was a failure it says "not running, gave up at <time>", with the last lines of the log; after the result `timeout` it says "not running, ended by force at <time>"; after a clean stop, "not running".
- The agents' server keeps its lock file, now taken with `flock --no-fork`, so that uvicorn is the unit's main process and receives the stop signal. If that lock is held and the port is silent, the server is "already starting": `start` waits for `/health` and launches nothing.
- **Started by hand and not listening yet** (§3.3): also "already starting", with its process named; `start` waits for it and launches nothing. If it ends without having come up, `start` looks again and launches its own. What remains is the moment between look and launch. Then two run for a few seconds, whose setup steps can safely run twice, and the one that finds the port taken ends: one by hand says so in its terminal; if it is ours, the service is "already running", outside a unit, and `stop` ends it by its signs.
- **A leftover `created` container** with the main database's name, volume, mount point and port, which never ran: `start` removes it by id, without `--force`, and launches. The volume is not touched.

**Ready** means: PONG and `GRAPH.LIST` for the main database; HTTP 200 on `/health` (servers) and `/healthz` (dashboard), and a server must not say `draining: true`: one that still does after the drain file is gone looks at another file, and is "not ready, refuses new work", with the path from its environment; §3.6 for ccg; exit 0 for the broker. Each wait has a limit (120 s for a server, because a first installation is slow), within the total above. A service past its limit is "not ready, still starting" if its unit is alive. A failure quotes the last lines of the log.

- **Port 3000 taken:** 3001 is tried once and reported; if that is taken too, the database is reported as not ready, with the reason.
- **Python packages.** The install stamp in `start_agent_team.sh` moves to `falkor-chat/scripts/shlib/server_venv.sh` with a file lock. `start_server.sh` uses it too, so the two servers cannot install into one venv at once and a normal start skips pip.

### 3.3 Telling our services from others

A service is ours only when all its signs match. The name or the port alone never decides.

| Service | Signs |
|---|---|
| Main database | container `falkordb-dev` + volume `falkordb-data` mounted at `/var/lib/falkordb/data` + it publishes port 6379. One published on all interfaces (started before that was closed) is still ours, and this is reported |
| ccg's database | container `ccg-falkordb` + label `ccg-falkordb=1` + no throwaway label |
| falkor-chat servers | the process **listening** on the port, same user, command line with this repository's `falkor-chat/server/.venv` and `falkorchat.app:app`, and `/proc/<pid>/environ` with the expected workspace and no `FALKORCHAT_STOREFRONT_ENABLED`. With `--reload`, the parent process is the one identified |
| Dashboard | the listening process, same user, this repository's `dashboard/.venv` and `-m dashboard` |
| Broker | `ccg-broker.sh` checks its own process |

- A server of this repository with another workspace or port, started by hand, is "ours, not managed": listed, never stopped.
- A service **coming up by hand** is a process of the same user, outside our units, with the signs above except that it does not listen yet, or one that still runs this repository's start script for it (`start_server.sh`, `start_agent_team.sh`, `dashboard/run.sh`), with no other workspace or port in its environment or arguments. `start` (§3.2) and `stop` (§3.5) use this same look.
- A look in which any call fails is "unknown", never "absent", and nothing is launched on it. A container that is listed but not described counts as such a failure.
- The container's full id is read together with its signs, and only that id is used afterwards.
- Anything else on the port is "something else": it is named and nothing is sent to it, not even a PING.
- The tank stack is recognised by the label `com.docker.compose.project=falkor-chat` and reported as something else.
- `start` also refuses to start the main database while any other running container mounts `falkordb-data`.
- Signals go through a process handle (`os.pidfd_open`) opened before the last identity check, so a reused process number cannot be hit.

### 3.4 Opening `teco` or `tico`

Both agents get the same three `SessionStart` hooks, matcher `startup|resume`, from one shared `bash` script, `claude/scripts/start-dev-env.sh`:

1. **Notice** (ordinary hook): a `systemMessage`, shown to the owner at once, that the environment is being brought up, and the same as `additionalContext`, so that the agent does not take a missing connection for a fault meanwhile. The session is usable straight away.
2. **Run** (`asyncRewake`, limit 15 minutes): the only one that launches. It starts `dev-env start --json` detached and waits for its result. It speaks only when the start did not end with exit 0: exit 2, which wakes an idle agent to tell the owner.
3. **Success** (`async: true`): launches nothing and waits for the same result. It speaks on exit 0, and in place of hook 2 if that one died, through `additionalContext`, which the agent has from the first message the owner types after that.

- **One start, one result.** Each opening has one result file of its own, moved into place when `dev-env start` ends and holding its exit code and output. Both hooks decide from it, so normally exactly one speaks. If each launched its own start, the two results could differ and a failure could go unsaid.
- **How the third hook finds the result.** Before launching, hook 2 leaves a ticket named after the session id, with the time and the path of the result file. Hook 3 takes it by renaming it, and accepts only one written no earlier than 5 s before its own start, so a session closed and resumed within the minute does not read the old result. With no such ticket after 30 s, hook 3 tells the agent to run `dev-env start`, which changes nothing that is up, and to report its result.
- **A failure is told even if hook 2 dies.** Just before exit 2, hook 2 leaves a "told" mark beside the result file. The mark belongs to that file, not to the session, so another opening's mark never silences this one. On any outcome other than exit 0, hook 3 waits 30 s for the mark; without it, hook 3 gives the failure report itself, on the owner's next message.
- **What a report says.** Each is complete in itself: every service that is ready with its address, every one that is not with its reason and what to do, whether the start had to wait for a stop, the reconnect step, the ccg offer where it applies, and the time, because Claude Code drops a repeated identical message. If ccg itself is not ready, there is no offer. The two texts without a result ("not finished" and "no ticket") carry the reconnect step too, and name the project's ccg system, if it has one, to be offered if its graph then shows as empty.
- **Limits.** With no result 14 minutes after the launch, before Claude Code would end it silently, hook 2 marks and reports "not finished, run `dev-env status`". A start that ended without a result is a failure too. Hook 3 has the same limit, then waits its 30 s for the mark and ends, since Claude Code would never end it. A success that arrives in those seconds is still told, the one case in which both speak.
- The start is detached, so a hook's limit or a closed session never cuts it short. Two sessions opening together are two starts, which the lock puts in order.
- **Where the rebuild is offered:** only when ccg's own lookup (§3.6) finds a system for the session's project **and** that system's graph is empty. The offer names that system and the last measured duration. A project added to ccg later gets the offer with no change here.
- **Giving the agents' server time.** Only this server is affected by a cold start; the other two are started by Claude Code itself. In the two agents' definition of it, a `headersHelper` command runs `claude/scripts/wait-for-mcp-server.sh`, which waits for the server's `/health` and then prints `{}`. Claude Code runs it before each of its two real attempts, so the server has until about 23 s after the opening instead of 4 to 9 (measured: up at 15 and at 20 s it was connected with nothing typed, at 25 s it was not). The session is not blocked: a message typed meanwhile is answered. Asked for this server in that time, the agent says that it is still connecting and does not wait. With the server already up, the wait costs about 0.3 s on that one connection.
- **The waiting script** takes the address from `CLAUDE_CODE_MCP_SERVER_URL`, with `/mcp` replaced by `/health`. It asks with `curl`, no proxy, at most 1 s per request, and starts no request later than 8 s after its own start. Claude Code stops waiting for it after 10 s but does not end it, so it ends itself, with no process left. It prints `{}` and exits 0 on every path, a missing `curl` or address included. If it fails all the same, the connection is still tried.
- **Reconnecting.** After those attempts Claude Code does not try again. Every report says: if the `falkor-chat-agent-team` tools are missing, ask the owner to type `/mcp reconnect falkor-chat-agent-team` (the step FR-7 allows). It does not depend on who launched the server: of two sessions opened together, the second can find it "already running" and lack the tools all the same. How often this is needed is not known: it depends on how long a real cold start takes, which U4 measures on throwaways and U9 once, live (§5).
- `ensure-environment.sh` keeps its name, its CPG freshness report, its matcher and its limit to this repository, and loses its two launches. The rules its launch messages carry (retry once after PONG, never restart a shared service, `docker start` is no recovery path, destructive steps go to `devops`, a failed start goes to `devops`) move into the failure text of `start-dev-env.sh`, and their rows in `claude/teco/checks/mapping.tsv` point there. teco's step 1 becomes `dev-env start`, then that script. This also covers a delegated `teco`, for which no hook fires.

*Rejected:* one ordinary hook that waits for the start: a cold start can exceed any reasonable limit and blocks the session. Success told by the agent running `dev-env status` at its first turn: the start may still be running then, and it rests on the agent remembering. Waking the agent on success too: a paid turn that nobody asked for at every opening.

### 3.5 Stop

**What is unfinished** has one source: each everyday falkor-chat server counts its own work and shows it on `/health`, as `inFlight` (`requests`, `mcpJobs`, `sweep`) and `draining`. A request that is not a read counts from its start to the end of its background work, an MCP thread for its whole life, a sweep while it runs. The counts are those of one process. The database is asked only to name the documents and runs behind the numbers. Documents at `processing` or runs at `running` while the count is zero are stuck from an earlier cut; they are shown separately and do not cause the question.

1. Take the lock (§3.2).
2. **List:**
   - the open agent sessions (`claude agents --json`) with project and state; the caller's own is marked by `CLAUDE_CODE_SESSION_ID` or by process ancestry. If the list cannot be read, that is said and counts as a reason to ask;
   - each server's unfinished work, and the broker's `open=` count. A server that has not answered after 12 s is "busy or stuck, cannot say what is unfinished", which is a reason to ask;
   - a running ccg rebuild of any known system (each has its own lock, `refresh-<system>.lock`), naming the session when one holds it;
   - every program connected to the main database that is not a managed service, another project's included, by name. Two sources are combined: `ss -tnp` for programs on the host and containers that come through the published port, and `CLIENT LIST` for any address other than the bridge gateway, which is a container connected directly to the database's container. Addresses are matched to container names. A `cypher-mcp` container is listed without causing the question only if its `docker run` process descends from a listed session or from the dashboard; any other causes it. One session can have several, because each delegated `teco` or `tico` starts its own (§3.7); they are listed under that session. The process is found by a label that `cypher-mcp/docker-run.sh` adds, `cypher-mcp.client-pid=$$` (the script ends in `exec`, so that is the `docker run` process); it counts only if that process still runs a command line with the same label. A container without the label, started before this feature, causes the question;
   - a service still starting, or one coming up by hand (§3.3);
   - a server that cannot drain: started before this feature, or in its `/proc/<pid>/environ` no `FALKORCHAT_DRAIN_FILE`, or one that is not, links resolved, the file this command creates, or started with more than one worker (`--workers`, `WEB_CONCURRENCY`), so that its counts are not the whole: "cannot stop accepting work or say what is unfinished".

   One line always says that agents in other tools may not be seen.
3. If the list holds anything but the caller's own session: ask. `--yes` skips the question, no answer in 120 s means no, and with no terminal the command stops nothing and exits 3.
4. **Drain.** Create the file `drain` in the state directory. While it exists, both servers answer 503 to every request that is not a read by HTTP method, MCP calls included, and the workflow sweep pauses. The refusal asks an agent not to run `dev-env start` unasked; `dev-env status` tells it whether a stop is running or the file is a leftover. Wait up to 90 s in all for the counts and the broker's calls to reach zero. The rebuild is not waited for. ccg itself still accepts questions until its own stop.
   - Both servers are read in parallel, so a busy one does not use up the other's time. Each has one read open at a time, which may last until the 90 s are over, and the next follows 1 s after a reply. A short limit per read would be wrong: `/health` took 30 s behind one search with a silent model, and 20 s behind a tool with a frozen database, and repeated reads would only queue behind them. An idle server is done at the first reply.
   - A server is finished only when **one reply** has `draining: true` and all counts at zero; a 503 for an unreachable database counts too if it carries both. One reading above zero proves nothing, because a refused request is counted for a moment.
   - No reply in time, a reply without the fields, `draining: false`, or a server that ends by itself meanwhile is never taken for zero: it is listed as "did not confirm that nothing is unfinished", with what was seen. A server that cannot drain was asked about in step 3; it is not read here and causes no second question.
5. If anything is unfinished or not confirmed, list it and ask again, same rules. On "no", with no terminal, on Ctrl-C and on any other early exit, everything keeps running, and the report says that for those seconds the servers refused new work with an error, and that a client that called in that time may have to reconnect; for an agent session, `/mcp reconnect falkor-chat-agent-team`.

   **The drain file** is removed by `stop` as its last act, however it ends: after step 8 when it stops things, so that no server of this repository, one started by hand on another port included, takes new work while the database is going down. Only a `stop` that was killed leaves it behind; the next `start` removes it (§3.2) and `status` shows it.
6. Stop the dashboard, main server, agents' server and broker. A service still starting in its own unit, or waiting there for its automatic restart, is stopped with that unit. A start script run by hand is left alone and named; the main database is then saved but not stopped, exit 1. A service in its own unit is stopped with `systemctl --user stop`, after the identity check has placed its process in that unit, by its `/proc/<pid>/cgroup` or as the unit's `MainPID`: command line and environment are signs that a program chooses for itself. A signal of our own to a process in a unit needs the same proof. Any other gets SIGTERM and, after 45 s, SIGKILL through its process handle. The `systemctl` call itself is given 60 s; if it is not back by then, the unit's state is read, and one still ending is a server that does not end (below).

   **How a unit ended** is read from its `ExecStopPost` record, never from `systemctl stop`, which exits 0 after a forced end too. Only a record written after this stop began counts: `success` is a clean end; `timeout` is an end by force; anything else is named as it stands; no new record for a unit that had a running process is "ended, not known how". The report names every service that did not end cleanly. It also names as cut off all work that was unfinished or not confirmed when its server was stopped, even if the server then ended cleanly.

   The broker is never forced. A rebuild is ended, through a process handle, only if its lock holder is this repository's `clients.cli.main refresh`; one held by a session's ccg server is left, and the report names the session, says that the rebuild is lost and that closing the session frees its memory.
7. `cpg/infra/ccg-falkordb.sh down --force`, with the same built environment as at the start.
8. **Main database, by container id only.** Look once more for start scripts run by hand (step 6). Check that `CONFIG GET dir` is the mounted volume. `SAVE`: only the reply `OK` counts. It is repeated, for at most 120 s, only while the reply is `ERR Background save already in progress`; any other reply is a failed save, and the database is left running, exit 1. Then start `docker wait <id>`, keeping what it prints, and run `docker exec <id> redis-cli SHUTDOWN SAVE`, which saves once more and exits in one step: a write that arrives in between is kept, and a failed save leaves the database running.

   **Only what is printed counts.** The exit statuses of `docker wait`, of `redis-cli SAVE` and of the `docker exec` are not evidence: each can be 0 after a failure, and the last is often 137 after a good stop.
   - Stopped: `docker wait` prints `0` within 60 s.
   - It prints another number, or ends without one because the container was gone before it attached: "stopped, last save not confirmed", with the time of the last good `SAVE`, exit 1. The container's disappearance alone proves nothing, because `--rm` removes a crashed one too.
   - Refused: the shutdown answers with `ERR` and the container still runs. It is left running, exit 1.
   - No number and no refusal after 60 s, counted from sending the shutdown and covering the `docker exec` too: `dev-env` ends both of its processes, reads what the waiter printed, and looks at the container once more. A printed number counts as above. Gone without a number: "stopped, last save not confirmed", as above. Still there, or the look fails: "the database had not stopped after 60 s; the shutdown was sent and cannot be withdrawn, so it may still stop by itself, saving first", with the time of the last good `SAVE`, exit 1. It is never called "left running", because a busy database carries the command out later.

   `docker wait` does not end by itself after a refusal. `dev-env` ends its own `docker wait` process on every way out of this step, a refusal, the limit and Ctrl-C included; that does not touch the container. Ctrl-C after the shutdown was sent gives the same report as the limit.

   **Shutdown mark.** Just before the shutdown is sent, the container's id is written to the file `db-shutdown-sent` in the state directory. It is removed when the outcome is known (stopped, gone or refused), so it stays only while the shutdown may still complete, also when `dev-env` itself was killed.

   `docker stop` and `docker kill` are never used: they end the database after a time limit even when its last save failed. `dev-env` has no exception; the only one is a step by hand, the restore of a damaged database in §4.5.
9. **Report** what stopped, what was left and why, that ccg's graph is gone and how long a rebuild takes, whether ports 6379, 8000 and 8200 are free, and what still runs: local model server, `cypher-mcp` containers, storefront demo, tank stack, and the programs that lost the database.

If a server does not end, the main database is saved but not stopped, and the exit code is 1. Whenever the database is left running, or may still stop, the report says that `dev-env start` brings everything back. A broker that is still stopping does not hold back the database, which it does not use; the exit code is still 1.

**A start while the shutdown may still complete.** If the mark names the running container, `start` does not trust one PONG, because the database could answer it and then stop under the servers. It waits, within the usual limit, for one of two ends: the container is gone, and the database is started as new once its name is free; or it answers three PINGs in a row, 1 s apart, with the same container id, and counts as ready, because Redis handles a command that was already waiting before it gets to the later PINGs (inferred, tested in §5). Then it removes the mark and goes on with the servers. If neither happens in time, the database is "not ready, an earlier stop may still complete", the two servers are skipped, and the mark stays. A mark for any other container is removed.

**If the proof of step 8 (U0b) fails,** `dev-env stop` leaves the main database running and saved, with exit 1, and the design comes back to `architect`.

**In falkor-chat.** `FALKORCHAT_DRAIN_FILE`, set by both everyday start scripts to the path above, turns on one outermost plain ASGI middleware and the two new `/health` fields, which the 503 reply for an unreachable database carries too; the counters live in a new `falkorchat/inflight.py`, used by the middleware, `mcp.py:_default_schedule` and `app.py:_sweep_loop`. Unset, `/health` and everything else stay as they are, the storefront demo included. The new 503 and the fields are documented in `falkor-chat/docs/SERVER.md`.

*Rejected:* refusing only the MCP tools that start work (a list to keep in step for a gain of under a minute); a new admin endpoint to drain (one more surface that any local process can call); deriving unfinished work from the database (it misses replies, embeddings and resumed runs).

### 3.6 ccg

- **Lost settings are repaired, not wiped.** A running `ccg-falkordb` whose limits were lost makes `ccg-falkordb.sh up` demand a `down --force` today, which would destroy the graph. `up` now checks ownership, applies the three limits again (`apply_module_config`) and verifies them. Only if that fails **and** the store is empty does it recreate the container; otherwise it is "not ready" with the reason, and the graph stays.
- **Ready when ccg can read it.** `python -m ccg.store.ready` (new, `cpg/ccg/store/ready.py`) reads as ccg's engine user. If the store refuses the password, or the credentials file is missing, it runs `acl.create_users` once and reads again. Passwords are renewed only then, so a running ccg is not cut off. It prints one line per known system, `system=<name> graph=present` or `graph=empty`.
- **Which project belongs to which system** is answered by ccg alone: `python -m ccg.projects --for <dir>` (new, `cpg/ccg/projects.py`) returns the system, its manifest and its root, or "none"; `--all` lists the known systems. Today it reads the one default manifest. When ccg serves a second repository, with its own manifest and root, only this lookup changes. No registry and no second system are built now.
- **`--rebuild-ccg [<system>]`** launches `python -m clients.cli.main refresh` for that system in its unit, `graphmind-ccg-rebuild-<system>`, and returns; the name may be left out while there is only one system; an `ExecStopPost` line records the exit status, so `status` shows it running, finished or failed. Exit 75 means one is already running. With less than 3.5 GB of memory available the command warns and goes on (a rebuild needs up to 2.2 GB, its store 0.4 GB and its sandboxes 0.8 GB).
- **Another project.** `cpg/clients/mcp/server.py` asks the same lookup about `CLAUDE_PROJECT_DIR`. Any of the five tools called without a `system` uses the system found. If there is none, it returns the typed error `no-graph-for-project`, which names the systems that exist and how to ask for one on purpose. `CCG_SYSTEM` applies only when `CLAUDE_PROJECT_DIR` is not set (other clients, tests).

### 3.7 Connections in every project

`claude/teco/teco.md` and `claude/tico/tico.md` get `mcpServers` with the three servers of `.mcp.json`, same names, and without ccg's `CCG_SYSTEM`, which would answer every project from this one. The commands run in `bash` and first resolve the repository's real path from `$HOME/.claude/agents` (`..` through a link fails in `sh`). Both also get `mcp__ccg__ask` and `mcp__ccg__resolve` in `tools:`. Setup: none.

`.mcp.json` stays as it is: the other agents use it here, and the dashboard's probe requires its exact form. `claude/scripts/audit-team.sh` gains a check that both agents' definitions match it, apart from that variable and the `headersHelper` line of the agents' server, which both must have: `headersHelper: '"$HOME/.claude/agents/scripts/wait-for-mcp-server.sh"'`. The measurements used `type: http` there; the check treats it as equal to the `streamable-http` of `.mcp.json`.

*Rejected:* `claude mcp add --scope user`. It needs a one-time step and starts a container and a Python process in every session of every agent in every project, on a machine with 7 GB. The cost of the choice made: a `teco` or `tico` session in any project adds those two processes for itself, about 125 MB, swapped memory included. A **delegated** `teco` or `tico` adds them too, and does not use them where its parent already has the same servers; they start each time it is woken and end when it stops. This is accepted: a delegate of a plain session in another project needs them, a frontmatter cannot tell the two cases apart, and they last only as long as the agent. Also, **other agents opened directly in another project still have no connections**, which FR-11 does not ask for.

### 3.8 Sample data

- `seed_demo.sh --agent-only`: the user and the AI agent, no channel or thread. `seed_workflows.sh --only triage`: the workflow that answers a mention. `start_server.sh` uses both.
- New `falkor-chat/scripts/load_sample_data.sh [<workspace>]` runs both scripts in full, by hand only. `start_demo.sh` does not change.
- `access-request` becomes optional in `check_demo_readiness`: with **no copy in this workspace** it is "sample not loaded" and does not affect `ready`, whatever `reference` holds; with a copy, it is compared as today. Each entry of the response's `defs` gains `optional`. `verify_workflows.sh` prints "sample not loaded" and the load command. The panel text in `falkor-chat/web/app.js` no longer claims that all expected definitions are published.
- Instructions that rely on `demo-general` or `demo-welcome` say to load it first: `mcp-monitor/scripts/demo_falkor_chat.sh` (which also checks for the thread and stops with that message), `mcp-monitor/README.md`, `mcp-monitor/config.example.toml`, `kiro/README.md` (its agent's prompt has a fixed thread), `salesperson/README.md`, `falkor-chat/README.md`, `falkor-chat/AGENTS.md`, `falkor-chat/docs/manuals/operations.md`, `falkor-chat/docs/manuals/workflows.md`, `docs/manuals/graph-ontology.md`.

### 3.9 Nothing starts by itself

- `falkor-chat/compose.yaml`: both services get `restart: "no"`.
- `dashboard/deploy/dashboard.service` and its instructions are removed. Its limits, crash restart and hardening, as listed in §3.2, live on in the transient unit. The checks of `dashboard/tests/test_deploy_guard.py` on those settings move to `dev-env/tests/`, where they expect that list and the absence of the two refused settings.
- `dashboard/README.md` and the scripts this plan touches lose their WSL2 reasoning where it is wrong for this machine.

## 4. Implementation units

Units U0b to U8 are built in a separate worktree (§4.4). Each unit leaves its tree working. `analyst` reviews each; `devops` also reviews U2, U4 and U5; `security-expert` also reviews U4 and U6.

| Unit | Who | Files | Done when |
|---|---|---|---|
| **U0a Claude Code probes** | `cobb` | temporary, never committed, removed afterwards; results in the ledger | every row of §4.1 has a result and its branch |
| **U0b Database and unit proofs** | `devops` | script and results in `docs/reviews/dev-environment-switch-evidence/` | §4.2 |
| **U1 No sample data** | `tdd-engineer` | §3.8, `server_venv.sh` (§3.2), existing readiness tests in `falkor-chat/server/tests/test_services.py` and `test_api.py` | AC-4 rows of §5 |
| **U2 Drain and count** | `tdd-engineer` | `falkorchat/inflight.py`, `app.py`, `api.py`, `mcp.py`, `config.py`, both everyday start scripts | drain rows of §5; suites green |
| **U3 ccg** | `tdd-engineer` | §3.6: `cpg/infra/ccg-falkordb.sh`, `ccg/store/ready.py`, `ccg/projects.py`, `clients/mcp/server.py`, tests, a line in `cpg/README.md` | rows of §5 |
| **U4 `start` and `status`** | `tdd-engineer` | `dev-env/` with `README.md`, `AGENTS.md`, `CLAUDE.md` (`@AGENTS.md`), `docs/HISTORY.md`; both tables of root `AGENTS.md`; `.work-items/project.json`; regenerated `cpg/tests/golden/system-units.json` | rows of §5 for the five services |
| **U5 `stop`** | `tdd-engineer` | `dev-env/`; the label of §3.5 in `cypher-mcp/docker-run.sh` and its `README.md` | rows of §5 |
| **U6a Agents** | `cobb` | `claude/scripts/start-dev-env.sh` and `claude/scripts/wait-for-mcp-server.sh`, each with its test; `claude/teco/teco.md`, `claude/tico/tico.md`, `claude/devops/devops.md` (outside its shared-persona block), `ensure-environment.sh` and its test, `claude/teco/checks/mapping.tsv`, `claude/README.md`, `claude/AGENTS.md`, `claude/devops/ops-quirks.md`, `skills/agent-standards/claude-code.md`, `audit-team.sh`; `falkor-chat/scripts/test_machine_model_overlay.sh` launches through `dev-env --only` | hook rows of §5; `audit-team.sh` and `claude/teco/checks/` green in the worktree |
| **U7 Nothing by itself** | `devops` | §3.9: `falkor-chat/compose.yaml`, `dashboard/deploy/`, `dashboard/README.md`, `dashboard/AGENTS.md`, `dashboard/tests/test_deploy_guard.py`; the stop section of `falkor-chat/README.md` points at `dev-env stop`. The unit file goes only after U4 carries its settings and U0b has proven them | rows of §5 |
| **STOP: live gate** | `teco` | — | the hosted-key build (`docs/plans/simple-hosted-key-coordination.md`) has no unit in flight, **and** the owner agrees at that moment, told what is lost: for the activation, one full stop and start of everything, every open session's connections until it reconnects, and ccg's graph if one is loaded (about 36 minutes to rebuild). For the activation the owner is also asked not to open or resume a `teco` or `tico` session until the start is done and compared |
| **U6b Activation** | `teco` merges, `devops` runs the live steps | §4.5, only after its rehearsal has passed | the comparison after the start (§4.5 step 7) shows no difference, or the owner has decided on it; `status` shows five services managed, and the broker managed or "not available yet"; `audit-team.sh` green |
| **U8 Broker** | `tdd-engineer` | `dev-env/`, after U8 of `docs/plans/simple-hosted-key.md` | the exit codes and `open=` of its §3.6 are mapped; its second line (the exact command to run) is passed on |
| **U9 Acceptance** | `qa-engineer` | `docs/test-plans/dev-environment-switch.md`, `docs/test-reports/dev-environment-switch-report.md` | §5, memory use of the whole environment measured |

**Order.** U0a and U0b first. U1, then U2 (both touch `start_server.sh`), with U3 in parallel. Then U4, U5, U6a, U7. Before the gate, nothing starts, stops, restarts or writes to a live service, and nothing on the branch reaches the live tree. After the gate: U6b, then U9. Every later step that touches the live environment passes the gate again: U9's live rows (§5), and U8's first real start of the broker. U8's code may be written once the entry point exists; if U6b is done by then, it comes back in the same way (§4.4).

### 4.1 U0a: conditions and branches

A uniquely named temporary agent under `claude/` (the user level, as in production), started from a scratch folder outside the repository, in an **interactive** session driven through a pseudo-terminal, with stub MCP servers that log their calls. Its description says "do not use". A stub stands at `dev-env/dev-env`, the real path, because a permission check judges the command text. Nothing live is started. It uses a few real Claude turns. All rows are measured; the results are in `docs/plans/dev-environment-switch-coordination.md`. Exit 2 was measured on an idle session only. A turn still running, which is common, and a `/clear` before the start ends are not measured: U9 tries both (§5), and if a failure is then not told by the owner's next message, the design comes back to `architect`.

| Premise | Passes when | If it fails |
|---|---|---|
| exit 2 of an `asyncRewake` `SessionStart` hook wakes an idle session | the agent speaks with no input | the notice hook launches the detached start, and the agent runs `dev-env status` at its first turn: a failure is told on the next turn |
| `additionalContext` of a background hook that ends with exit 0 arrives on the next turn | the agent quotes a planted word | does not hold for `asyncRewake`, holds for `async: true`: hence the third hook of §3.4 |
| same server name in frontmatter and in the project's `.mcp.json` | one stub process, tools work | back to `architect` |
| a delegate of the **main** session calls the inline server, both with a `tools:` list and without | the stub logs the call | the same definitions go into the delegates' own agent files, which is documented to work, at the cost of two processes per delegate; `architect` sizes it before U6a |
| a delegate of a **delegated** agent does too | the stub logs the call | nothing: FR-11 states this limit |
| no permission prompt in another project for the three servers' tools and `dev-env start`, main and delegate | the stub logs the call **and** no prompt appears, several calls each: in `auto` mode a call can be refused without a prompt | a `PreToolUse` hook in the two agents' own frontmatter that allows exactly these; probed as part of this row, delegates included |
| a failed HTTP server reconnects when its tool is called | the stub logs the call after a late start | does not hold: the report names `/mcp` only (§3.4) |

A fallback that would need an owner step (a rule in `~/.claude/settings.json`, which the hosted-key guard stops agents from editing, or `claude mcp add --scope user`) is not taken: U0a stops there and the coordinator asks the owner.

### 4.2 U0b: proofs on throwaways

**Isolation.** Its own `docker run` of the live image, labelled as a test, with unique container and volume names and **no published port**, reached only through `docker exec <id>`. The script refuses to run if any name or volume equals a live one. It cleans up by id, and only what carries its label.

**`SHUTDOWN SAVE`**, on an ordinary throwaway volume. Load: several connections writing with `GRAPH.QUERY` and recording what was acknowledged.
1. **Control, known to lose data:** the load is ended with `docker kill`. After a restart, acknowledged writes must be missing. If none is, the test proves nothing and is repaired first.
2. **Normal case:** the same load is ended as in §3.5 step 8. After a restart no acknowledged write is missing, and `docker wait` printed `0`.
3. **Refused save:** after one good `SAVE`, a directory named `temp-1.rdb` is created in the data directory (Redis is process 1 and writes to that name). First shown: `SAVE` now fails, also for root. Then `SHUTDOWN SAVE` must be refused, with the database still answering and the late write readable.
4. **Why not `docker stop`:** in the state of case 3 it loses the late write.

**Transient units**, with a stub service: it survives the end of the shell that started it, sits in its own control group, gets SIGTERM first and SIGKILL after the limit, and leaves no unit file. One harmless variable with a unique name is planted in the user manager, is not seen by the service, and is removed by a cleanup that also runs on failure. Nothing else is ever planted there: it is the owner's live desktop session.

**Dashboard settings.** Each setting is tried alone. Then the real dashboard runs with the settings of §3.2 on a spare port, bound to 127.0.0.1: `/healthz` answers 200, and its Docker and `cypher` checks work. It only reads the live services, as the running copy does. This matters because Ubuntu restricts some of what these settings need.

### 4.3 Notes for the units

**Rules for the agents (U6).** `teco`, `tico` and `devops` state: run `stop` only when the owner asks; never because your own work is done; with exit 3, show the owner the list and use `--yes` only after they agree; run `start` and `stop` in the background or with a 10-minute limit, because they can outlast the shell tool's 2 minutes. `tico`'s "never do it unannounced" and "you don't touch Docker" get one exception, `dev-env start`. Paths given to agents are the resolved ones.

**Shelved scripts.** `falkor-chat/scripts/migrate_agent_team_wrapper.sh` and `rehearse_agent_team_wrapper.sh` depend on the old hook's launch. Their migration is shelved by the stakeholder, so U6a only adds a header note that they must be adapted first if it is revived.

### 4.4 Where it is built, and how it comes back

The hosted-key build uses this working tree, and an edit here is live at once for hooks, start scripts and new sessions. So:

- **Where.** `teco` commits this feature's documents, then creates the branch `dev-environment-switch` in a worktree beside the repository (`git worktree add ../graphmind-ai-lab-dev-env -b dev-environment-switch`). U0b to U8 are written, reviewed and committed there, unit by unit; U0a needs the live link and leaves nothing behind. Briefs name the worktree's absolute path.
- **Own Python environments.** The worktree gets its own `falkor-chat/server/.venv`, `cpg/.venv` and `dashboard/.venv`. The main tree's are editable installs that would silently test the main tree's code; each suite's first run shows that the imported package lies in the worktree.
- **Not isolated by the worktree:** ports, containers, volumes and the user manager. The rules of §5 cover those. Agent files on the branch are not live, because `~/.claude/agents` points at the main tree.
- **Before the gate opens,** `teco` merges `main` into the branch and runs every affected suite there. `analyst` reviews the result if the merge had a conflict or `main` changed one of this feature's files.
- **Coming back** is one merge into `main`, step 4 of §4.5. The files it changes must be clean in the main tree. `teco` checks that the merge brought exactly the reviewed files with the reviewed content, and nothing of the hosted-key work.

### 4.5 U6b: the activation

**Rehearsed before the gate,** on throwaway volumes: steps 2, 3, 5, 6 and 7 and the restore. One planted missing graph and one graph with fewer nodes must be caught. Also shown: a `SAVE` and a shutdown in the checking container leave the backup's SHA-256 unchanged; the restored data is still there after a further `SAVE` and a second restart; a `dev-env start` launched during the restore waits for the lock; the restore works from a database that refuses to save. The script lives with U0b's evidence and touches the live volume only with an explicit `--live`.

After the owner's yes:

The owner is asked not to open or resume a `teco` or `tico` session until step 7 is done. Every step on the live volume uses its exact name. Helper containers that read it mount it read-only.

1. **Nothing in progress.** The server now running can neither drain nor count, so `devops` checks by hand: no recent document at `processing` or run at `running`, and a quiet log. Repeated just before step 5. `devops` also lists the services of this repository that run, with container and process ids.
2. **First copy.** `SAVE` until `OK`, then copy `dump.rdb` out of the container to `~/.local/state/graphmind-ai-lab/backup/<time>/before.rdb`, mode 0600, and record its SHA-256. **The backup file is never mounted in any container.** To check it, a second copy goes into a new throwaway volume, loaded by a labelled container of the same image and module settings, with no published port and `CONFIG SET save ""`. The script refuses `falkordb-data` as that volume. Afterwards the backup's SHA-256 must be unchanged.
3. **First inventory.** From that throwaway: every graph with its node and relationship counts, except `ws:test`. It must list the same graphs as the live database.
4. **Merge** (§4.4).
5. **Stop.** First `devops` runs `dev-env status`, which only reads. The activation goes on only if it recognises as ours exactly the services of this repository that run at that moment, by the list taken by hand in step 1, and nothing of ours is "something else" or "unknown"; otherwise nothing is stopped until that is understood, or the merge is reverted. Then `dev-env stop`. Without a terminal it stops nothing, prints the list and exits 3: this is expected. The owner sees the list and agrees, then `dev-env stop --yes`. Unless that ends with exit 0, nothing further is stopped, started or restored until the reason is understood.
6. **Second copy, with the database down.** Holding `dev-env.lock`, check that no running container mounts `falkordb-data`, copy its `dump.rdb` to `after-stop.rdb` in the same way as step 2, check it the same way and take its inventory. A graph missing since step 3, or a lower count that known work does not explain, goes to the owner before anything starts. Release the lock.
7. **Start and compare.** `dev-env start`, then compare with the inventory of step 6. A missing graph or a lower count is a difference; more is expected.

**On a difference,** nothing is restored until the owner has seen it and chosen the copy: `after-stop.rdb` loses only what was written since the start; `before.rdb` loses everything since step 2. Then:
1. `dev-env stop --yes`. If the database is damaged and will not save, copy its current `dump.rdb` first; `docker stop` by container id is then allowed, in this case only and with the owner's explicit yes, because its data is being replaced.
2. Take `dev-env.lock` and check that no running container mounts `falkordb-data`. If one does, release the lock and begin again.
3. In a helper container on the volume: rename the current `dump.rdb` to `dump.rdb.replaced-<time>`, copy the chosen backup in under a temporary name, compare its SHA-256, then rename it to `dump.rdb`.
4. If the code is the cause, revert the merge now, while everything is down.
5. Release the lock, start (`dev-env start`, or the old scripts after a revert) and compare with that copy's inventory.

Both copies are kept until U9 is accepted.

These copies belong to the activation only; an everyday stop makes none.

### 4.6 At close

Live specs `claude/docs/SPEC.md` §2.1, §2.2, §7, §12; `falkor-chat/docs/SERVER.md` §1.3, §1.4, §1.7, §1.12, §2; `dashboard/docs/DESIGN.md` §11; a first `dev-env/docs/DESIGN.md`; and `cobb`'s K-055 in `claude/cobb/kaizen/plan.md`, which this work largely settles. The worktree and its branch are removed.

## 5. Test strategy

**Nothing before the live gate touches the live services or their data.**
- Tests run with a temporary home, state directory and `Config`: spare ports, unique container, volume and unit names, stubs for `docker`, `claude`, `systemd-run` and `ccg-broker.sh` where the real one is not needed.
- **Every falkor-chat suite, `scripts/test_queries.sh` included, runs with `FALKORDB_PORT` on a throwaway database.** By default they delete and rebuild `ws:test` in the live one.
- The harness refuses to run if any value equals a live port, container, volume, unit or state path, `FALKORCHAT_DRAIN_FILE` included: a test's drain file at the live path would make both live servers refuse work. It also reads the environment that each launch would really get and refuses if the three database variables of §3.2 are missing or live. A planted live value proves both refusals.
- **A test with a dead database runs with Docker unreachable** (`DOCKER_HOST` on a missing socket), because the start scripts would otherwise start the live database under its default name. The model is case 1 of `falkor-chat/scripts/test_machine_model_overlay.sh`.
- **No test runs the real `ccg-broker.sh` or writes to its key folder:** the broker finds that folder without looking at `HOME`. Here a stub stands in; the real entry point is tested with a fake key by `docs/plans/simple-hosted-key.md` (its AC-6).
- Hosted models are replaced by a stand-in.
- The rehearsal of §4.5 follows the same rules; what it must show is listed there.

| AC | Test | Must fail when |
|---|---|---|
| AC-1 | U4: sandbox start of five services, each address answers. One service made to fail, in turn for each: reason shown, independent ones ready. U7: no tracked compose service or unit file starts by itself. Reboot part: owner check (§6) | a dependent is started without the database |
| AC-2 | U5: write, stop, start, read back on a throwaway volume. Save refused (the `temp-1.rdb` directory of §4.2): container still running, exit 1. **First save good, second refused** (the directory appears between the two): same. A database ended by `docker kill` during the shutdown, and a waiter that finds the container already gone: "last save not confirmed", exit 1 each. **No answer at the limit** (`DEBUG SLEEP` on the throwaway just before the shutdown, limit shortened): "may still stop", exit 1, never "left running"; the database then stops, and its last write is there after a restart. A `dev-env start` run at once after that report launches no second database beside the first and does not start the servers until the first has gone and the new one answers. Container gone at the last look, with no number (stub `docker`): "last save not confirmed", exit 1. A mark whose database answers three times: ready, same container. After a refusal or the limit no `docker wait` process is left. A client writing during the stop loses no acknowledged write. Document and reply held past the wait: count 1, listed, nothing stopped, `drain` removed | `docker stop` replaces `SHUTDOWN SAVE`; the reply `OK` or the number that `docker wait` prints is not checked; any exit status is taken for it; the limit is reported as "left running"; `start` accepts the first PONG despite the mark; MCP threads are not counted |
| AC-3 | U4, U5: planted look-alikes: a container with a similar name, one with our name but another volume, a process with a similar command line from another path, a storefront demo, a compose-labelled stack, a `cypher-mcp` container, a model server stub. All survive a stop and are listed. Foreign database on the port: its `MONITOR` output shows no command at all | any single sign of §3.3 is dropped (one mutant each) |
| AC-4 | U1: empty workspace, both start paths: no channel, thread or copy of `access-request`; a mention in a new channel starts a run with a stand-in model; readiness is `ready`. **Sample loaded in workspace A: B is still `ready`.** After the load command the sample data is there. A removed demo channel stays away after a restart | the seeds run in full; "absent" is read from `reference` |
| AC-5 | U6a: hook run with each `source` value in this and another project; only `startup` and `resume` start. Start during a stop waits and then starts. With a stub `dev-env`: one start per opening; everything ready: only the success hook speaks; one service failing: only the run hook speaks, exit 2, with that reason, the other addresses and the offer; a start killed before its result, and one past the limit (shortened): the run hook speaks and both hooks end; **the run hook killed after its ticket, with a failing stub: the success hook tells the failure**; the same session closed before its ticket is taken and resumed 20 s later with another outcome: the new one is told; two sessions opened together, one failing: each gets its own report, and the second carries the reconnect step though its start launched nothing; no ticket: the `dev-env start` text; that text and "not finished" name the project's ccg system; a start that waited for a stop says so. U9, live: one real session of each agent, in a scratch project; and, with only the dashboard stopped, a harmless listener on its port and `dev-env.lock` held for 30 s so that the start is still pending, a failure told while a turn is running, and after a `/clear` before the start ends | the matcher includes `clear`; the success hook launches its own start; the ticket is read without being taken or without its age; the "told" mark is ignored or kept per session; the reconnect step depends on who launched |
| AC-6 | U8: start with no terminal and a stub broker that prints a planted marker on its error output and in fields `dev-env` does not know: state and remedy are passed on, the marker is nowhere in output, logs or result files; the same search finds a planted copy. U9, live: an agent's start leaves the real broker ready | broker output is copied through unfiltered |
| AC-7 | U4: second start, and two at once: same process and container ids. Touch a file in `falkor-chat/server/`: same process id | the lock is removed; `--reload` is passed |
| AC-8 | U3, U4: empty store reported, no refresh launched; with the option, a stub refresh runs for the named system. U3, U6a: **two fixture manifests with different roots:** a session in the second project gets the offer for the second system, and a third folder gets none. U9, live: a session offers and does not start it | an empty store launches the refresh; the lookup returns the default system |
| AC-9 | U5, with a pseudo-terminal: other session listed → asks; "no" keeps all; `--yes` skips; only the own session → no question; no terminal → exit 3, nothing stopped; session list unreadable → asks; a foreign program, a foreign container through the published port, one connected directly to the database's container, a `cypher-mcp` container of no listed session, and one without the label → each named, asks; two `cypher-mcp` containers of the caller's session → no question | own session is counted; only this repository's clients are listed |
| AC-10 | U6a: `audit-team.sh` checks for the rule in the three files | the rule is deleted from one |
| AC-11 | U9, live, with the local model server answering: `teco` in a scratch project: it and a delegate each query the main database and search the knowledge base. U3: each of the five tools called from a project of no system gives `no-graph-for-project`, and from the second fixture project uses the second system | the project check is dropped |

Further cases:
- **Launch (U4):** planted `PYTHONPATH`, `LD_PRELOAD`, `BASH_ENV`, `ENV`, `CCG_FALKORDB_NAME`, `FALKORCHAT_*`, `LD_AUDIT`, `LD_LIBRARY_PATH`, `DOCKER_HOST`, a proxy and a project's `PATH` have no effect in the caller's shell, and the built command clears them (the fixed environment is tested as a function, and the entry only for using it); only §4.2's harmless variable is ever planted in the user manager; the journal does not show a planted proxy password; each service is in its own control group; the `setsid` fallback says so and never launches a service twice; a manager that does not answer once launches nothing; a Docker endpoint that is not `unix://`, from a variable or a context, is refused before the first listing by each of the three calls; each call of a look failing alone gives "unknown"; the lock is free once `start` returns; a held agents' server lock launches nothing; a planted `WEB_CONCURRENCY=2` still gives one worker; the drain path in the server's environment is that of `Config`; a leftover drain file is removed before a launch and also when both servers already run, which then accept work; a server that watches another drain file is "not ready"; exit 2 after the lock limit (shortened).
- **Cold start time (U4),** a measurement and not a pass or fail: from the call of `dev-env start` to the first 200 on the agents' server's `/health`, on throwaways with the packages already installed, several runs, smallest and largest given beside the 23 s of §3.4. The throwaway holds less data than the live database, so the figure is a lower bound.
- **Waiting script (U6a):** against a closed port, one that accepts and never answers, one that answers 503, one that answers 200 after 3 s, one that answers 200 at once, a missing address and a missing `curl`: it ends within 9.5 s, at once in the last three, prints exactly `{}`, exits 0 and leaves no process. A proxy set in the environment is not used. It must fail when the time limit of a request or of the whole wait is dropped.
- **Dashboard unit (U4):** the real command that `dev-env` builds, through the real `systemd-run`, with a unique unit name, on a spare port of 127.0.0.1: `/healthz` answers 200. It must fail when `ProtectKernelModules=` or `CapabilityBoundingSet=` returns, each tried; a stub `systemd-run` accepts everything, so it cannot show this. Where there is no user manager the test says that it did not run.
- **By hand, and time (U4):** a start script by hand that is not listening yet, and its server process before it listens: nothing is launched and it is reported ready once up; one that ends first: `start` launches its own; one for another port or workspace is no reason to wait. A `created` container of ours is replaced; one with another volume is left and named. With every step at its limit (shortened), `start` ends within its total, the last services still get their share, and a second `start` waiting behind it does not exit 2. A peer that sends one byte at a time does not outlast a probe's limit.
- **Unit states (U4),** with a stub service in a real unit: a second `start` while the unit waits for its automatic restart launches nothing and reports no launch error; after the last attempt `status` gives the time and the log lines; after a clean stop it does not call that a failure; after a stop past the time limit it says "ended by force".
- **Reading the drain (U5),** with stub servers and shortened limits: one server silent and one idle: the idle one is confirmed at once, the silent one is listed and asked about; a reply that comes late but within the total counts; `draining: false` with zero counts, a 503 without the fields, a reply that is not JSON and a server that ends meanwhile are each asked about; one reading above zero followed by zero is no question; never two reads open on one server. It must fail when a missing reply is taken for zero, or when the servers are read one after the other.
- **Drain file (U5):** gone after a successful stop, a "no", Ctrl-C and a failed save; still there until step 8 is over; after a killed stop, the next `start` removes it. A server with another drain path, with two workers or with none set is listed as unable to drain. After a "no" the report names the reconnect.
- **Stop (U5):** a server that ignores SIGTERM is named as forced, in its unit (where `systemctl stop` exits 0) and outside one; an older record is not taken for this stop's; a server that needs 40 s to end (shortened in proportion) is not killed; a surviving child of the reload parent; a background save already running; a plain `ERR` from `SAVE`, which is not repeated; Ctrl-C during the wait; a stop killed halfway, then a start; a service still starting in its unit, or waiting for its restart, is stopped with it; a start script run by hand, present at the list or appearing just before step 8, is left and named, and the database keeps running; a rebuild held by a session's ccg server is left and named.
- **Drain (U2):** POST and an MCP call give 503 and GET works; the sweep pauses; removing the file restores all three; each kind of work held open shows in its count and returns to zero, errors included; a run resumed from before the server started is counted; with the database down, the 503 reply still carries both fields; a server without the variable keeps today's `/health` and is reported by U5; an open MCP stream does not hold the shutdown past its limit.
- **ccg (U3):** passwords are not renewed when the first read succeeds; a container restarted behind the script keeps its graph and gets its limits back.

**Live rows of U9:** opening `teco` and `tico`, the two failure cases of AC-5 (they stop only the dashboard, which is started again afterwards), the delegate and knowledge-base check, one stop with a list and a question, one start, and the memory measurement. At a cold start of a `teco` session: the time until the agents' server answers, and whether its tools were there with nothing typed; the same for a closed session that is resumed. Also, with the server up, a delegated `teco` starts and works normally with the waiting script in its definition; neither of these two was measured before. The stop cuts off every open session's connections and loses ccg's graph.

## 6. Risks and open questions

**Owner steps.** No setup and no administrator password.
1. Agree to each live step when asked (the gate, §4): the activation, the acceptance, the broker's first start. During the activation: open or resume no `teco` or `tico` session until told that it is done, agree to the stop after seeing its list, and decide on any difference found (§4.5).
2. After the activation: close and reopen any `teco` or `tico` session, because an open one keeps its old settings.
3. Once, after a reboot: check that nothing runs, then open `teco` or `tico` (AC-1).
4. For hosted ccg questions only: the broker feature's own key setup.

**Limits**
- **Resume and fork.** Choosing another conversation with `/resume` inside the session that ran a stop starts everything again. `claude --resume <id> --fork-session` opens a closed session but counts as a fork and starts nothing.
- A session opened by a script (`claude -p --agent teco`, as `mcp-monitor` can do) also brings everything up. Its background hooks end with it, so the result is not reported there; the start goes on, and `dev-env status` shows it.
- Success and the ccg offer are told on the owner's next message, a failure at once (§3.4).
- If the agents' server needs more than about 23 s to come up, the owner has to type the reconnect command once in that session (§3.4). How often that happens is not known before U4 and U9 have measured it.
- In `auto` mode Claude Code can still refuse a tool call or an agent's own `dev-env` command: 121 of 121 were accepted, but its check is not deterministic. The start at opening runs from a hook and is not affected.

**Risks**
- **Logging out** stops the servers in order, but a background job in progress in an agent's (MCP) thread is still cut off; the databases are containers and stay. The next start brings the servers back.
- **Memory.** About 5 GB is available today with part of the environment running; the rest is estimated at about 1 GB, which leaves roughly 1 GB during a rebuild. Each running `teco` or `tico`, a delegated one included, adds about 0.12 GB (§3.7). U9 measures it.
- **Network.** The dashboard is visible on the local network as soon as any session opens (accepted in the requirements).
- **Rollback.** During the activation: §4.5, where the owner chooses which copy is restored, if any. Later: `dev-env stop`, then revert the merge, which brings back the old hook and scripts. No data format changes.

**Open questions:** none.

## 7. Ready to implement

Implement the plan at `docs/plans/dev-environment-switch.md`: U0a and U0b prove the premises on throwaways. In a separate worktree, U1 to U3 prepare falkor-chat and ccg, U4 and U5 build `dev-env start`, `status` and `stop` on the existing scripts, and U6a and U7 prepare the agents and remove the automatic starts. Then the live gate, the activation (§4.5) and the acceptance; U8 adds the broker when its entry point exists.
