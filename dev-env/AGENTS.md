# dev-env

`dev-env start`, `status` and `stop` for this repository's own services; use: `README.md`. Design:
`docs/plans/dev-environment-switch.md` §3 (repo root); requirements:
`docs/requirements/dev-environment-switch.md`; record: `docs/HISTORY.md`. No live spec yet (it lands
at the feature's close). `stop` ends at `stop.shut_down`, before it stops anything (U5b); the broker (U8)
and the agents' hooks (U6a) are not built.

- **The shipped entry `dev-env` acts on the live environment and has no test switch.** Try things
  through `tests/run-dev-env <config.json> …`, which refuses (exit 70) any live name, port, path or
  unit, in the `Config` and in the environment each launch would really get (`tests/guard.py`).
- **Standard library only, run as `/usr/bin/python3 -I`.** No venv, no pytest.
- **Tests**, with `dev-env/` as the working directory and `DEVENV_TEST_TMP` on a scratch folder:
  `/usr/bin/python3 -m unittest discover -s tests/unit -t .` (also `tests/stub`: stub services in real
  user units; `tests/sandbox`: the real scripts and containers, needs Docker, a user manager and the
  three venvs). About 1, 7 and 3 minutes, twice that on a busy machine. No test runs a real ccg refresh.
- Every name, port, path and limit is a field of `Config` (`devenv/config.py`); nothing else names
  one.
- The entry replaces its environment (`config.fixed_environment`) before anything else; a launch gets
  `KEEP_ENV` of it and the service's settings. A setting that a service needs goes into `launch.py` or
  `Config.extra_env`, never into the caller's shell.
- Every wait and every question to Docker, systemd or a service is bounded by the `Clock` of the start
  (`Starter._left`). A new one must be too.
- Text of other programs (names, settings, stderr, log lines) is shown only through `text.shown` or
  `launch.last_lines`.
- `launch.py`: `execute` is the only place that runs a launch (the test runner wraps it), and every
  launch gets a complete environment of its own.
- `identity.py`: ours only when all signs match. Talk to a service only after `ours`.
- **`status` only reads:** no lock, no file, no launch. It asks ccg through `libexec/ccg-graphs`,
  because `ccg.store.ready` makes new passwords when it is refused.
- "No answer" from Docker or systemd is never "not there" (`identity.UNKNOWN`, `units.SILENT`), and
  nothing is launched on it.
- **`stop`** (`stop.py`; `sessions.py`, `connections.py`, `drain.py`): what cannot be read is a line of its own
  and a reason to ask, never an empty list. `claude` and `ss` run only through `tools.run`, and the database
  is asked only through `connections.Database`: the test runner checks both. The drain file is touched
  only under the lock, and `run` removes it on every way out.
- `ss` and `CLIENT LIST` are compared, because each misses some clients: a container on another Docker network
  comes from the bridge gateway's address like every program on this machine, but has no socket here.
- Look whether a lock is held with `lock.is_held` or `lock.holder`. Trying it takes it for a moment,
  and a `flock -n` launch in that moment gives up.
- Files in the state directory: `dev-env.lock` (who holds it), `drain`, `<service>.log`,
  `agent-team-8200.lock` (held by the agents' server for its whole life), `<service>.lock` (the same for
  one launched without a user manager),
  `<unit>.ends` (one JSON line per end of a unit, written by `libexec/record-end`, read by
  `units.read_ends`). A unit that systemd cannot set up (exit 218) leaves no record; its reason is
  in `journalctl --user`.

## JSON

`start` and `status` (`stop` has none) print one object: `schema` (1), `command`, `exit`, `startedAt`,
`finishedAt`, `error` (with it and no `services`, nothing was looked at or done), `services`, `notes`. A service: `name`, `title`, `ready` (true, false, or null for "not available
yet"), `address`, `reason`, `log`, `logTail`, `notes`, `pid`, `container`, `unit`, and for
`ccg-database` `graphs` (system → `present`, `empty`, `unknown`).

- `start` adds `waited` (null, or `for` and `seconds`), `rebuild` (null unless asked: `system`,
  `outcome`, `reason`, `unit`, `log`, `minutes`) and per service `outcome`: `launched now`, `already
  running`, `already starting` or null.
- `status` adds `running` (null, or `command` and `pid` of the start or stop that runs now), `drain`
  (null, or `path` and `leftover`), `rebuilds` (`system`, `state`, `at`, `seconds`, `reason`, `unit`,
  `log`, `logTail`) and per service `state` and `lastEnd` (`at`, `result`, `code`, `status`). The
  values of `state` are the constants of `devenv/status.py`; of a rebuild, `ccg.rebuild_state`.
- A note has `kind` and `text`: `leftover-drain`, `running`, `ccg-graph` (`system`, `graph`,
  `minutes`), `ccg-systems`, `no-drain` (`service`), `memory` and `rebuild-memory` (`availableMb`),
  `model-server` (`address`, `answers`), `reconnect` (`command`; `sessions`, a list of `project`, `state` and
  `own`, or null when Claude Code did not say).
