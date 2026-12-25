# dev-env

One command brings this repository's development environment up and says, per service, whether it
is ready and where to reach it. It needs no installation: Python's standard library, Docker and
systemd's user manager.

```bash
dev-env/dev-env start                    # starts what is down, leaves the rest as it is
dev-env/dev-env status                   # what runs, what does not and how it ended; changes nothing
dev-env/dev-env start --rebuild-ccg      # also rebuilds ccg's graph, in the background
dev-env/dev-env start --only dashboard   # one service
```

`stop` is not built yet. Until the environment has been moved over to this command
(`docs/plans/dev-environment-switch.md` §4.5), the agents' hook still starts the agents' server.

## Services

| Service (`--only`) | Address |
|---|---|
| `database`, the main database (container `falkordb-dev`) | `127.0.0.1:6379`; web console on 3000, or 3001 when that is taken |
| `agents-server`, the agents' falkor-chat server | `http://127.0.0.1:8200/` |
| `main-server`, the main falkor-chat server with the web UI | `http://127.0.0.1:8000/` |
| `ccg-database` (container `ccg-falkordb`) | `127.0.0.1:6390` |
| `dashboard` | `http://127.0.0.1:8300/`, also from the local network |
| `broker`, ccg's broker | not available yet |

The two servers need the main database. When it is not ready they are skipped, and the rest still
starts.

## What `start` does

- **It only touches what is ours.** A service counts as ours when all its signs match (container
  name, volume, label and port, or the program, its folder and its workspace). Anything else on a
  port is named, and nothing is sent to it.
- **It restarts nothing.** A second `start` finds everything running. Two at once are put in order:
  the later one says that it waits, for at most 10 minutes. A server that somebody has just started by
  hand is waited for as well.
- **It takes at most 6 minutes.** What is not up by then is "still starting", and goes on.
- **Nothing of the calling project gets in.** The command sets its own `HOME`, `PATH` and so on, and
  drops the rest, proxy and `DOCKER_*` variables included. A Docker that is not on this machine is
  refused before anything is looked at.
- Nothing starts by itself after a reboot, and no server restarts because a file changed. The
  dashboard alone is started again after a crash, up to 5 times in 5 minutes.
- Afterwards it notes: whether ccg's graph is there, a server that a stop could not drain, free
  memory, whether the local model server answers (knowledge-base search needs it), and how an open
  agent session reconnects.

## When something is not ready

The line of the service gives the reason and the end of its log; for an image that is missing, the
`docker pull` that fetches it. `dev-env status` also shows what
happened since:

| `status` says | Meaning |
|---|---|
| `running` | up and answering. `not ready` with a reason: it runs but does not answer, or refuses new work |
| `starting`, `stopping`, `restarting after a failure` | on its way |
| `not running` | never started, or stopped cleanly |
| `not running, gave up at …` | it failed, and will not be tried again until the next `start` |
| `not running, ended by force at …` | it did not stop within its time limit |
| `something else`, `not managed` | the port or the name is held by another program, or by a server of this repository that was started by hand with other settings |
| `unknown` | Docker or systemd did not answer |

A note about a leftover drain file means that an interrupted stop left both servers refusing new
work; `start` clears it. `--json` gives either result as one JSON object (`AGENTS.md`).

Logs are in `~/.local/state/graphmind-ai-lab/`, one per service, readable only by you. Lines quoted
from them are other programs' output: what looks like a password or a key is masked there, as a help
against accidents and not as a guarantee.

## Rebuilding ccg's graph

ccg's database keeps nothing over a restart, so its graph is empty after one. `start` says so and
never rebuilds it unasked. `--rebuild-ccg [<system>]` does, in the background: about 36 minutes when
last measured, and up to 3.5 GB of memory. `status` shows it running, finished or failed.

## Exit codes

0 all ready · 1 at least one is not, the rebuild could not be launched, or nothing was done for the
reason given · 2 another `dev-env` was
still running after 10 minutes, nothing done · 64 wrong use.

## Known limits

- The dashboard's own health checks ask whatever holds the main database's port, also another
  project's database. `dev-env` itself sends that nothing.
- Without a user manager the servers share the control group of the program that ran `start`, and
  can end with it. The output says so.
- A model configuration that refers to a variable (`{env:NAME}`) does not find it: the server stops,
  and its log names the variable. Use `{file:PATH}` there.
- A server started by hand in the very second in which `start` launches its own can make two for a
  moment. The one that finds the port taken ends.
