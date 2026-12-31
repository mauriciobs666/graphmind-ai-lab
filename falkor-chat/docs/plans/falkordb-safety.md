# FalkorDB safety: off the network, and a crash loses about a second

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-I01-D0006, GAL-I02-K0004

## 1. Goal and scope

Nobody else on the network can reach the main database (`falkordb-dev`), a crash loses about one
second of writes instead of up to five minutes, memory has a deliberate ceiling, and no data is lost
getting there. The requirement is the two item bodies in `falkor-chat/docs/BACKLOG.md`, on this
laptop and on the WSL2 computer. A `git pull` on either, at any time, with no preparation, database
running or not, must lose no data and change nothing: the old way keeps working until the owner
converts that computer.

Out of scope: a database password; `ccg-falkordb` (loopback only, no persistence by design); other
listening services on the laptop (SSH, Samba, the dashboard on 8300); re-sizing `THREAD_COUNT`;
memory alerts; the `tank` agent.

## 2. Findings

Read from the live setup on 2026-12-31, read-only.

| Fact | Value |
|---|---|
| This machine | native Ubuntu (not WSL2), Docker 29.9.2, 4 CPUs, 7.2 GB RAM, 8 GB swap, 6.9 GB disk free |
| Network | LAN `192.168.0.11`, `docker0` `172.17.0.1`, `ip_forward` 1, `ufw` disabled, no `daemon.json` |
| `falkordb-dev` | default `bridge`; 6379 on `127.0.0.1` **and** `172.17.0.1`, 3000 on `127.0.0.1`; no password; no restart policy |
| Persistence | `appendonly no`, `save 300 1 60 10000`, `maxmemory 0` |
| Kernel | `vm.overcommit_memory = 0` |
| Data | `used_memory` 106 MB (peak 108), `dump.rdb` 23 MB, 9 graphs, constraints present on most |

**Who connects, and what changes for each**

| Client | Route today | On a converted computer |
|---|---|---|
| `cypher` MCP containers (`cypher-mcp/docker-run.sh`) | `host.docker.internal:6379`, the only user of the gateway publish | private network, `falkordb-dev:6379` (unconverted: as today) |
| falkor-chat `:8000`/`:8200`, `redis-cli`, seed/test scripts, `coordgraph`, dashboard, `claude/*/scripts`, `cypher-mcp/run.sh` | `127.0.0.1:6379` | unchanged |
| `compose.yaml` server | compose service name `falkordb` | unchanged |
| `dev-env` | launches `start_falkordb.sh`; reads loopback publish, `SAVE`, `SHUTDOWN SAVE`, `CLIENT LIST` | no change |
| ccg | own instance on `127.0.0.1:6390` | unchanged |

- `.mcp.json`, `claude/teco/teco.md` and `claude/tico/tico.md` each pass
  `FALKORDB_HOST: host.docker.internal` to the MCP; `claude/scripts/check-dev-env-agents.py` checks
  they agree.
- `dev-env/devenv/connections.py:connected` recognizes a container on a network the database is
  attached to by its address in `CLIENT LIST`, so MCP containers stay recognized.
  `devenv/identity.py` matches the substring `--save 300 1` in `REDIS_ARGS`.
- The image entrypoint `/var/lib/falkordb/bin/run.sh` passes `REDIS_ARGS` to `redis-server`.
- The AOF trap (`claude/graph-dba/falkordb-quirks.md`, Ops): a start with `--appendonly yes` over
  an RDB-only directory comes up empty and then overwrites `dump.rdb`. **Opening a `teco` or `tico`
  session runs `dev-env start`**, so a script that simply adds the flag would spring the trap on any
  unconverted volume.
- Docker's port-publishing docs
  (<https://docs.docker.com/engine/network/port-publishing/>): a `nat`-mode port published only on a
  loopback address is not reachable by remote hosts, but one published to any other host address is,
  also directly on the container's address. So the gateway publish opens two paths.

CPG: considered, not relevant — shell, compose and docs; `cpg_falkorchat` does not model them.

## 3. Design

**Conversion is deliberate and per computer.** The new code does nothing different until the runbook
sets two markers, each where its fact lives:

| Marker | Says | Read by |
|---|---|---|
| `~/.config/graphmind-ai-lab/db-private-network`, or the Docker network `graphmind-db` | this computer's database is off the network | `start_falkordb.sh`, `docker-run.sh` |
| `aof-converted` in the data volume | this volume's AOF files are current | `falkordb-entry.sh` |

Without them, a `git pull` leaves the published addresses, the `redis-server` flags and the MCP's
route exactly as today.

### 3.1 Network: a private Docker network for the database and the MCP

A computer is converted, for the main database (`falkordb-dev` on `falkordb-data`) and for the MCP,
when the marker file **or** the `graphmind-db` network exists; the start script writes the file again
when only the network is there. So neither a cleaned `~/.config` nor a `docker network prune` of an
idle network reopens the gateway alone. Nothing on an unconverted computer creates that network:
every path that does needs the marker, and tests and rehearsal use their own names. Other containers
and volumes look at the file only.

On a converted computer:

- A user-defined bridge `graphmind-db`, created by either script when missing, with
  `-o com.docker.network.bridge.host_binding_ipv4=127.0.0.1`.
- `falkordb-dev` joins it and publishes **only** on `127.0.0.1`.
- MCP containers join it and reach `falkordb-dev`.

On an unconverted one, both scripts do what they do today, gateway publish included, and the main
database's start warns that the computer is still exposed and names the runbook.

A new install whose `falkordb-data` volume `start_falkordb.sh` creates gets the marker from that
first start. A volume made by hand (`docker volume create`, for compose) gets none: compose publishes
on loopback only, but a later script start on it is unconverted until the runbook is run.

This removes the exposure at its source, is the same on native Linux, WSL2 and Docker Desktop, and
needs no root.

Rejected:

- **Firewall rule:** needs root, must survive reboots, differs per machine, lives outside the repo.
- **MCP outside Docker:** needs a venv on every machine, gives up the content-hashed image, and
  changes how `dev-env` recognizes MCP clients.
- **MCP with `--network host`:** small change, but gives the container every loopback service and
  behaves differently under Docker Desktop.

### 3.2 AOF: decided by what is on the volume, inside the container

New `falkor-chat/scripts/falkordb-entry.sh` (POSIX `sh`), used as entrypoint by both
`start_falkordb.sh` (which passes its text, `-c "$(cat …)"`, so no new file mount can stop a start)
and compose (which mounts it). With `D=${FALKORDB_DATA_PATH}`:

| State of `D` | Action |
|---|---|
| no `dump.rdb` and no `appendonlydir` (new volume) | create `aof-converted`; AOF on, as in the next row |
| `aof-converted` and a non-empty `appendonlydir/appendonly.aof.manifest` | append `--appendonly yes --appendfsync everysec` to `REDIS_ARGS` |
| anything else | leave AOF off; print a warning naming the runbook |

With `aof-converted` and `FALKORDB_MAXMEMORY` set, it also appends the memory flags (§3.3). If `D`
is empty or not a directory it exits non-zero: it must never mistake a missing mount for a new
volume. Otherwise it `exec`s `${FALKORDB_RUN:-/var/lib/falkordb/bin/run.sh}` (the override is for
tests).

So a leftover `appendonlydir` on an unconverted volume is ignored, as the current code ignores it.
The runbook moves any such folder aside, turns AOF on live, and sets `aof-converted` only after the
gate passes.

**This change is never reverted on `main`.** AOF or the private network is turned off by a new
commit that keeps the entry script. A converted volume run by code without it writes only
`dump.rdb`, and the next start with it loads the older AOF files over those writes, silently. Say so
in `falkor-chat/AGENTS.md` and the script's header. The one limit left: **an older commit checked out
by hand** (or a branch or worktree from before this change) on a converted computer is unprotected,
because old code cannot be changed; move `appendonlydir` aside before going back to the new code.

The design relies on the manifest appearing only once the first rewrite has succeeded. Unit U1
verifies that before anything else is built.

### 3.3 Memory: 2 GB, never evict

`FALKORDB_MAXMEMORY=2gb` (approved by the owner) is a third key in `config/falkordb.env`, applied as
`--maxmemory 2gb --maxmemory-policy noeviction` on converted and new volumes. The budget: data about
0.1 GB, up to 512 MiB of in-flight query memory (8 threads × 64 MiB), and room to grow; an AOF
rewrite's fork may briefly need up to the dataset again. 4.3 GB of RAM is available on this laptop
and `ccg-falkordb` is capped at 2 GB. Over the limit, `GRAPH.QUERY` is refused, reads included.
`graph-dba` checks the value in U1. The host also gets `vm.overcommit_memory = 1` (runbook).

## 4. Implementation

`devops` owns U2 and U3.

**Delivery gate.** Code in the main checkout is live once saved: every session start runs
`start_falkordb.sh` and `docker-run.sh` from it (`teco`/`tico` resolve it through
`~/.claude/agents`), against the live volume. So U2–U4 are done in a separate worktree
(`git worktree add ../graphmind-ai-lab-falkordb-safety -b falkordb-safety`, after the plan and
review are committed), and nothing reaches the main checkout, not even uncommitted, until all of:
U4's rehearsal, the `analyst` review, and runbook step 0 (dated backup). In the worktree,
no agent session is opened on it, `dev-env` is not run from it except its sandbox tests, and every
start script gets its own container name, volume, ports and network.

**U1 — `graph-dba`, on throwaway containers, pinned image. Gate for the rest.**
1. Sample `appendonlydir` during `CONFIG SET appendonly yes`, including behind a `BGSAVE` on a
   dataset large enough to delay the rewrite: no manifest before the rewrite succeeds. If there is
   one, §3.2's test must change (return to `architect`).
2. AOF replay fidelity after `docker kill`: node, edge, index, constraint and vector-index
   inventory; property values written with `timestamp()`, `rand()`, `randomUUID()` compare equal; a
   write made under a raised `QUERY_MEM_CAPACITY` still loads under 64 MiB. A failure here is a
   finding that blocks the runbook (candidate fix: `EFFECTS_THRESHOLD 0`).
3. `CONFIG SET appendonly yes` completes under `CLIENT PAUSE … WRITE`, also after an
   `appendonlydir` that the server saw at start has been moved aside.
4. Check the 2 GB value against the data.

**U2 — database side**
- `scripts/falkordb-entry.sh` (§3.2).
- `scripts/start_falkordb.sh`:
  - Private mode when `$HOME/.config/graphmind-ai-lab/db-private-network` exists, or, for the main
    database, when `FALKORDB_NETWORK` exists (then write the file): create
    `FALKORDB_NETWORK` (default `graphmind-db`, override for tests and rehearsal) if missing
    (`inspect || create || inspect`), `--network` on `docker run` and `docker create`, publish only
    the two loopback addresses, no gateway lookup.
  - Otherwise: today's publish, gateway lookup unchanged; for the main database, add the warning.
  - For a new install, create the marker when the container is `falkordb-dev`, the volume
    `falkordb-data`, and `docker volume ls` succeeds and does not list it. A failed call creates
    nothing. Write it **before** `docker create`/`run`: a failed start can leave the volume behind.
  - Env parser accepts `FALKORDB_MAXMEMORY`, same grammar and precedence, **optional** (another
    env file without it must still start). Pass it with `-e`.
  - Always, in every branch: `--entrypoint /bin/sh <image> -c "$(cat …/falkordb-entry.sh)"`; fail
    if the file cannot be read. `REDIS_ARGS` stays as it is.
- `config/falkordb.env`: add the key and update the header ("Only the two keys").
- `compose.yaml`: the entry script mounted read-only as entrypoint, `FALKORDB_MAXMEMORY: ${FALKORDB_MAXMEMORY:-}`, networks
  unchanged. New overlay `compose.private.yaml`: `falkordb` also on external `graphmind-db` with
  alias `falkordb-dev`; add it to `.dockerignore`. `compose.bridge.yaml` stays for unconverted
  computers; its header says not to use it on a converted one.
- `scripts/falkordb_inventory.sh [port]`: first waits, up to 5 minutes, until no graph has an index
  whose status is not `OPERATIONAL`. Then one line per graph in sorted `GRAPH.LIST` (node and edge
  counts; index and `db.constraints()` counts by status), with `GRAPH.RO_QUERY … timeout 120000`, and
  the sorted key names without the `telemetry{…}` streams, with their number. Exit non-zero on a
  timeout, an error reply or a non-number.
- `scripts/falkordb_aof_gate.sh [container]`: prints each check and exits 0 only when all hold:
  `aof_enabled:1`, `aof_rewrite_scheduled:0`, `aof_rewrite_in_progress:0`, `aof_rewrites` ≥ 1,
  `aof_last_bgrewrite_status:ok`, and the manifest is non-empty and names a `type b` file that
  exists and is non-empty. It writes nothing.
- Test seam: `_Throwaway` in `test_start_falkordb_script.py` gets its own `HOME` and, for private
  mode, its own `FALKORDB_NETWORK`, so no test reads this computer's marker or joins the live network.

**U3 — MCP side.** `cypher-mcp/docker-run.sh` only; the `Dockerfile`, `.mcp.json`, `teco.md` and
`tico.md` stay as they are, and nothing changes under the image's hashed inputs (`image-tag.sh`,
which includes `cypher-mcp/tests/`), so a pull brings no image rebuild and no agent edit.
- Converted when the marker file or the `graphmind-db` network exists. Look for the file under the home from `getent passwd "$(id -u)"`, not `$HOME`: this server runs
  in every project. Keep the script's two invariants (nothing to stdout, forks take `</dev/null`).
- Converted: ensure `graphmind-db` (name **hardcoded**, no override), `--network graphmind-db`,
  no `--add-host`, and pass `FALKORDB_HOST=falkordb-dev` when the caller's value is unset or
  `host.docker.internal`.
- Otherwise: the `docker run` argv is today's.
- README: both routes, the live gate on a named network, the troubleshooting rows.

**U4 — rehearsal (`devops`), then review (`analyst`), both in the worktree.** First the owner takes
step 0's backup (its `SAVE` and `docker cp` block). §6 is **not** run as written: its names, ports and
`dev-env` calls are the live ones. `devops` writes
`falkor-chat/docs/reviews/falkordb-safety-evidence/rehearse.sh`, which:
- holds the container, volume, network, ports, log folder (`FALKORDB_LOG_DIR`) and backup folder in
  variables, passes `-p` on every `redis-cli`, and uses synthetic data;
- sets its own `HOME` for the network marker;
- refuses to start if any value is empty or is `falkordb-dev`, `falkordb-data`, `graphmind-db`,
  `ccg-falkordb`, 6379, 3000, 6390 or the live log folder
  (`~/.local/state/graphmind-ai-lab/db-logs`, whose old logs the start script deletes), and the
  evidence shows that refusal firing once;
- runs the start, save, copy, AOF, gate, shutdown, inventory, probe-write and both rollback commands
  of steps 0 and 3 to 8;
- shows the gate **red** in the `BGSAVE`-then-`CONFIG SET` state and green afterwards, and plants a
  restart that succeeds with wrong data (delete a node after step 6's start) to show step 7 red.

It does not run: step 1's `sudo` lines (host-wide), step 2's `systemctl` and `cypher` stop and
`dev-env` in steps 8 and 10 (they act on the live environment only), step 9 (`docker-run.sh` names the
live network and reads the real home) and step 11 (needs the live publish and a second device). The evidence says so. Record
the output beside the script and correct §6 where it differed.

**U5 — owner runs §6 step 0; `teco` merges the branch; owner runs steps 1 to 11.** The WSL2 computer:
see the end of §6.

**U6 — close** (root `AGENTS.md`): DESIGN §10 persistence and tuning bullets (AOF, `everysec`,
2 GB, `noeviction`, three keys, the entrypoint rule); `falkor-chat/README.md` start, compose and
layout sections; `falkor-chat/AGENTS.md` script row; `dashboard/README.md`'s accepted-risk
sentence; a new backlog item (`wi new`) to remove the unconverted path and `compose.bridge.yaml`
once both computers are converted (the entry script stays); `dev-env/docs/DESIGN.md` §4 "Main database"; quirks entry updates from U1; `HISTORY.md`;
remove both backlog items: K0004 once both computers are converted, D0006 as §7 says.

## 5. Tests

Red-green in `falkor-chat/server/tests/`:

- **Entry script**, temp directory, `FALKORDB_RUN` stubbed: each row of §3.2; marker without
  manifest and manifest without marker (both off); manifest empty; `D` empty or not a directory
  (exit non-zero, nothing started); memory flags only with the marker and a value; an existing
  `REDIS_ARGS` is kept, save rule first.
- **`test_start_falkordb_script.py`**: the existing publish cases stay, as the unconverted mode. With
  a planted marker: no `-p` other than `127.0.0.1` in every branch, `--network`, network created only
  when missing, a create failure stops before `docker run`. Marker created for a new main volume, not
  for an existing one, a throwaway or a failed `docker volume ls`, and before `docker create`. File
  deleted but network present: loopback only and the file written again (main database only). The
  entrypoint is passed in every branch, with or without the marker, and compose passes it too. The new
  key, absent and malformed.
  Compose renders the entrypoint, and the overlay the network.
- **Real image, own names, removed afterwards:** the pull case (RDB-only volume with a stale
  `appendonlydir`, no marker) keeps its data, has AOF off and the same `redis-server` flags as
  before; after conversion a restart has AOF on with equal inventory; a write, 2 s, `docker kill`,
  start: the write is there.
- **Gate and inventory scripts:** stubbed replies, each failing condition on its own.
- **`docker-run.sh`:** host-only tests in `falkor-chat/server/tests/` (not the hashed
  `cypher-mcp/tests/`) on a copy whose `PATH` and home-lookup lines are rewritten to
  a stub `docker` and a temp home (seams no session environment has): with neither file nor
  network the argv equals today's; with either, and `FALKORDB_NETWORK` planted, it still names `graphmind-db` and
  `falkordb-dev`.
- **MCP:** `cypher-mcp` host suite; in-container `-m live` on the throwaway network; the protocol
  probe through `docker-run.sh` after step 6.
- `dev-env/tests/run-dev-env` stays green.

## 6. Runbook (owner)

For this laptop, from the repository root, in one terminal. The app is down from step 2 to step 9.
**Stop at the first result that differs from "Expect".** Do not run it while another agent or test
run is using the database.

### Step 0 — backup, before the branch is merged (no restart)

```bash
B0=$HOME/falkordb-backup.premerge.$(date +%Y%m%d-%H%M); mkdir -m 700 "$B0"; echo $B0
redis-cli SAVE && docker cp falkordb-dev:/var/lib/falkordb/data "$B0/data" && ls -l "$B0/data/dump.rdb"
```
Then ask for the merge. The merge changes nothing that is running.

### Step 1 — checks and the memory setting

After the merge:
```bash
docker version --format '{{.Server.Version}}'     # 28.0.0 or later
df -h ~                                           # at least 2G available
redis-cli CONFIG GET appendonly                   # no
echo 'vm.overcommit_memory = 1' | sudo tee /etc/sysctl.d/99-falkordb.conf
sudo sysctl -p /etc/sysctl.d/99-falkordb.conf     # vm.overcommit_memory = 1
```
If `appendonly` is already `yes`, an earlier run stopped part-way. If `docker port falkordb-dev` still
shows `172.17.0.1`, do rollback A, then begin again. If the database is down after step 5, go on at
step 6.

### Step 2 — stop everything that writes

Close **all** agent sessions and the web console tab, and **open no agent session until step 9**:
opening `teco` or `tico` starts the database by itself, also in the middle of a rollback. Leave ccg running: `dev-env stop` is not used
here because it would discard ccg's graph.
```bash
systemctl --user stop graphmind-main-server graphmind-agents-server graphmind-dashboard
docker ps -q --filter label=cypher-mcp=1 | xargs -r docker stop
redis-cli CLIENT LIST                             # Expect: exactly one line (this command)
redis-cli CLIENT PAUSE 1800000 WRITE              # OK: freezes writes for 30 minutes
```
Abort: `redis-cli CLIENT UNPAUSE`, then step 10.

### Step 3 — inventory and backup

```bash
B=$HOME/falkordb-backup.$(date +%Y%m%d-%H%M); mkdir -m 700 "$B"; echo $B
falkor-chat/scripts/falkordb_inventory.sh > "$B/before.txt" && cat "$B/before.txt"
time redis-cli SAVE                               # OK
docker cp falkordb-dev:/var/lib/falkordb/data "$B/data" && ls -l "$B/data/dump.rdb"
```
Expect one inventory line per graph, then the key names and their number, and a `dump.rdb` of a
similar size to before (about 23 MB).
Write down the value of `B`.

### Step 4 — turn AOF on, live

```bash
docker exec falkordb-dev sh -c 'cd /var/lib/falkordb/data && rm -f aof-converted && { [ ! -d appendonlydir ] || mv appendonlydir appendonlydir.stale.$(date +%s); }'
redis-cli CONFIG SET maxmemory 2gb
redis-cli CONFIG SET maxmemory-policy noeviction
redis-cli CONFIG SET appendfsync everysec
redis-cli CONFIG SET appendonly yes               # each prints OK
falkor-chat/scripts/falkordb_aof_gate.sh falkordb-dev && docker exec falkordb-dev touch /var/lib/falkordb/data/aof-converted && echo CONVERTED
```
Expect every check `ok`, then `CONVERTED`. A "not yet" may be repeated (the last line only) for two
minutes.

**Rollback A** (gate never passes; nothing restarted, nothing lost):
```bash
redis-cli CONFIG SET appendonly no
docker exec falkordb-dev sh -c 'cd /var/lib/falkordb/data && rm -f aof-converted && mv appendonlydir appendonlydir.aborted.$(date +%s)'
redis-cli CLIENT UNPAUSE
```
Then step 10.

### Step 5 — shut down, saving

```bash
redis-cli SHUTDOWN SAVE
sleep 5; docker ps -a --filter name=falkordb-dev --format '{{.Status}}'    # Exited (0)
docker logs --tail 15 falkordb-dev                # contains "DB saved on disk"
docker cp falkordb-dev:/var/lib/falkordb/data "$B/after-shutdown" && ls "$B/after-shutdown/appendonlydir"
```
If it did not exit 0, do not continue: ask for help, with the database left as it is.

### Step 6 — start the new container

The first line marks this computer as off the network.
```bash
mkdir -p ~/.config/graphmind-ai-lab && touch ~/.config/graphmind-ai-lab/db-private-network
falkor-chat/scripts/start_falkordb.sh -d
for i in $(seq 60); do [ "$(redis-cli PING 2>/dev/null)" = PONG ] && break; sleep 1; done
redis-cli PING                                    # PONG; if not, rollback B
redis-cli INFO persistence | grep -E '^(loading|aof_enabled)'   # loading:0, aof_enabled:1
redis-cli CONFIG GET appendfsync                  # everysec
redis-cli CONFIG GET maxmemory                    # 2147483648
docker port falkordb-dev                          # ONLY 127.0.0.1 lines
docker logs falkordb-dev 2>&1 | grep -iE 'append only|overcommit|AOF stays off'
```
Expect "DB loaded from append only file", and neither an overcommit warning nor "AOF stays off".

### Step 7 — nothing lost

```bash
falkor-chat/scripts/falkordb_inventory.sh > "$B/after.txt"
diff "$B/before.txt" "$B/after.txt" && echo SAME
```
Expect `SAME` and no other output. Also confirm the comparison can fail:
`{ cat "$B/before.txt"; echo control; } | diff - "$B/after.txt" || echo CONTROL-OK` must print
`CONTROL-OK`.

**Rollback B** (step 6 or 7 fails; only before step 8). Never `docker stop` here: it would save the
wrong state over `dump.rdb`. The second command restores and starts only if nothing is running on
the data:
```bash
timeout 30 redis-cli SHUTDOWN NOSAVE || docker kill falkordb-dev
[ -z "$(docker ps -q --filter volume=falkordb-data)" ] &&
docker run --rm -v falkordb-data:/d -v "$B":/b --entrypoint sh falkordb/falkordb:v4.18.11 -c \
  'rm -f /d/aof-converted && { [ ! -d /d/appendonlydir ] || mv /d/appendonlydir /d/appendonlydir.rolled-back.$(date +%s); } && cp /b/data/dump.rdb /d/dump.rdb' &&
falkor-chat/scripts/start_falkordb.sh -d          # starts with AOF off
for i in $(seq 60); do [ "$(redis-cli PING 2>/dev/null)" = PONG ] && break; sleep 1; done
falkor-chat/scripts/falkordb_inventory.sh | diff "$B/before.txt" - && echo SAME
```
If nothing was restored because something is still running, find it with
`docker ps --filter volume=falkordb-data`, and ask for help. After `SAME`, do steps 8 and 9: the app
services are still stopped.

**If the new start script itself is what fails** (the data is restored, the start line fails), use
the previous one (commit `3b65ab88`; `teco` confirms it at merge). It **re-opens the network
exposure**:
```bash
mkdir -p "$B/old/scripts" "$B/old/config"
git show 3b65ab88:falkor-chat/scripts/start_falkordb.sh > "$B/old/scripts/start_falkordb.sh"
git show 3b65ab88:falkor-chat/config/falkordb.env > "$B/old/config/falkordb.env"
rm -f ~/.config/graphmind-ai-lab/db-private-network    # these two: the cypher tool goes the old way
docker network rm graphmind-db                         # (stop any cypher container first if refused)
bash "$B/old/scripts/start_falkordb.sh" -d
```

### Step 8 — check the database takes writes, then the apps

```bash
redis-cli GRAPH.QUERY cutover_probe "CREATE (:P)" # Nodes created: 1
redis-cli GRAPH.DELETE cutover_probe              # OK
redis-cli INFO persistence | grep aof_last_write_status    # ok
dev-env/dev-env start                             # every service ready
( cd falkor-chat && ./scripts/verify_workflows.sh && ./scripts/verify_catalog.sh )
```

### Step 9 — the agent tool

Open a new agent session, check `/mcp` shows `cypher` connected, and ask it to list the graphs.
If it fails, the data is unaffected; report it. To go back to the old network way meanwhile (it
**re-opens the exposure**), close all agent sessions, then:
```bash
rm -f ~/.config/graphmind-ai-lab/db-private-network
redis-cli SHUTDOWN SAVE
docker ps -q --filter label=cypher-mcp=1 | xargs -r docker stop
docker network rm graphmind-db
dev-env/dev-env start                             # keeps ccg's graph; AOF stays on
```

### Step 10 — after an abort (rollback A)

`dev-env/dev-env start`, and check every service is ready.

### Step 11 — the network is closed

```bash
ss -ltn | grep ':6379 '                           # only 127.0.0.1:6379
sudo iptables -t raw -S PREROUTING | grep -E 'DROP'
docker inspect falkordb-dev --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}'
```
Expect a `DROP` rule for that address (and for `127.0.0.1` port 6379). If the list is empty, run
`sudo nft list ruleset | grep -B2 -A2 drop` and have the result checked.

**Second device.** There is none for now (owner, 2026-12-31): skip this part (§7). On a computer on the same network (Linux shown). The laptop's address is `192.168.0.11`;
confirm it with `ip -4 -br addr`. On the laptop, get the two Docker subnets and the database's
address:
```bash
docker network inspect bridge graphmind-db --format '{{.Name}} {{range .IPAM.Config}}{{.Subnet}} {{.Gateway}}{{end}}'
```
On the second device, for the default network and then for `graphmind-db` (put its subnet, gateway
and the database's address in place of `S`, `G`, `C`):
```bash
sudo ip route add 172.17.0.0/16 via 192.168.0.11
nc -vz -w5 172.17.0.1 22                          # control: must CONNECT (the route works)
nc -vz -w5 172.17.0.1 6379                        # must FAIL
sudo ip route del 172.17.0.0/16

sudo ip route add S via 192.168.0.11
nc -vz -w5 G 22                                   # control: must CONNECT
nc -vz -w5 C 6379                                 # must FAIL
nc -vz -w5 G 6379                                 # must FAIL
sudo ip route del S
```
A failed control means the test proves nothing.

### Afterwards

Keep `$B` for a week of normal use, then `rm -rf "$B"` (it holds your data).

**Turning AOF off later, without losing data:** `redis-cli CONFIG SET appendonly no`, then
`redis-cli SHUTDOWN SAVE`, move `appendonlydir` aside with the `docker run … mv` line above (without
the `cp`), and start.

**If the database ever refuses to start after a crash** with an AOF error: move `appendonlydir`
aside the same way and start. It loads the last `dump.rdb`, at most about five minutes older. Keep
the moved folder.

After either, AOF stays **off** and the one-second guarantee is gone until step 4 is run again.

### The WSL2 computer

`git pull` whenever you like: nothing changes there, and nothing needs doing first. Its database
start only warns that the computer is not converted.

To convert it, when you choose: check `free -h` with ccg's database running. The 2 GB ceiling was
budgeted on this laptop, with 4 GB available; with less there (5.8 GB VM shared with ccg), stop and
report, since the value is one committed file for both. Then run steps 1 to 11 (step 3 is its
backup). If `systemctl --user` does not work there, in step 2 `kill` the process ids that
`ss -ltnp | grep -E ':(8000|8200|8300) '` shows instead; the `CLIENT LIST` check still applies. Under Docker Desktop, step 1's `sysctl` and step 11's firewall listing do not apply. Report
which engine and Docker version it has.

## 7. Risks and open points

- **Sessions open during the cutover** must be closed (step 2): their MCP route is the old one.
- **An unconverted computer stays exposed**, as today, until converted; the start warns.
- **Losing both the marker file and the network** puts the next start back on the old network way,
  with the warning.
- **The one limit of "nothing to remember":** an older commit checked out by hand on a converted
  computer (§3.2). A pull is safe as long as this change is never reverted on `main`.
- **AOF write failure** (disk full) makes the database refuse writes. Only 6.9 GB is free here;
  the data is small and Redis rewrites the file at twice its size (from 64 MB), but watch the disk.
- **Loss window:** a process crash loses almost nothing; a power cut about one to two seconds.
- **Not verified:** a second device (step 11), the WSL2 computer (engine unknown), and U1's AOF
  behaviour on this build. D0006 stays open until the first two are recorded.
- **Seen, not in scope:** `config/falkordb.env` sets 8 query threads on this 4-CPU machine, against
  `graph-config-defaults-graph.md` §3.2's rule; Samba (139, 445) listens on the network.
- **Owner:** 2 GB approved; no second computer for now; open: when to hold the window, on each computer.
