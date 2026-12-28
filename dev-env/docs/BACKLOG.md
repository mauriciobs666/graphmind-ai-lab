# Backlog — dev-env

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0080

> Forward-looking only: delivered work leaves this file and is recorded in `HISTORY.md` (root `AGENTS.md`).
> Status markers: 🔵 proposed · 🟡 in-progress · ⚪ rejected/deferred.

## Open items

### Two checks that only the owner can do (GAL-F0080, AC-1 and the dashboard's AC-7)

- **Status:** 🔵 proposed
- **Priority:** medium
- **Touches:** none (checks only)

- After a restart of the computer, no service of this repository runs until `teco` or `tico` is opened or `dev-env start` is run.
- The dashboard (port 8300) opens from another device on the local network.

### Follow-ups of the start and stop command (GAL-F0080; own ID when work on it is opened)

- **Status:** 🔵 proposed
- **Priority:** low
- **Touches:** `dev-env/`, `dashboard/`, `falkor-chat/compose.yaml`

- Bound the growth of the service logs and the `.ends` files in the state directory.
- Give the dashboard's checks a unit of their own.
- Test every single `systemctl` and `docker` call failing in turn, not only the groups of `OneQuestionFails`.
- Mask secrets inside nested JSON in quoted log lines.
- Name `HOME` and `XDG_CONFIG_HOME` too when a server that was started by hand brought its own.
- `falkor-chat/compose.yaml` names the databases' image by its tag; name it by its digest, as the start scripts do.
- Measure the cost of the 5-minute save a second time, on a quiet machine.
- Close the gap between the last look at the broker and its stop.
- Docker silent only at the first list of `stop`, while the main database is replaced: the run before is not told.
- `activation.py stopped` accepts the shutdown of an earlier run of the same container.
- `docker_run` in `tests/stub/test_stop.py` rewrites `bin/sleeper` while its first process may still be starting from it: `Text file busy` on a busy machine (seen once). Write it once.
- A kill while `start_falkordb.sh` copies a log leaves an `.unfinished.*` file that nothing removes.
- An agent asked for a very short first answer can leave out the offer to rebuild ccg's graph, and makes it one message later (seen once, in the live acceptance).
