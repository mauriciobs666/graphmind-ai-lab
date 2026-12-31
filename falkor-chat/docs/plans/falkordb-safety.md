# FalkorDB safety: off the network, and a crash loses about a second

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-I01-D0006, GAL-I02-K0004

## 1. Goal and scope

Nobody else on the network can reach the main database (`falkordb-dev`), a crash loses about one
second of writes instead of up to five minutes, memory has a deliberate ceiling, and no data is lost
getting there. The requirement is the two item bodies in `falkor-chat/docs/BACKLOG.md`.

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

| Client | Route today | After |
|---|---|---|
| `cypher` MCP containers (`cypher-mcp/docker-run.sh`) | `host.docker.internal:6379`, the only user of the gateway publish | private network, `falkordb-dev:6379` |
| falkor-chat `:8000`/`:8200`, `redis-cli`, seed/test scripts, `coordgraph`, dashboard, `claude/*/scripts`, `cypher-mcp/run.sh` | `127.0.0.1:6379` | unchanged |
| `compose.yaml` server | compose service name `falkordb` | unchanged |
| `dev-env` | launches `start_falkordb.sh`; reads loopback publish, `SAVE`, `SHUTDOWN SAVE`, `CLIENT LIST` | no product change; its sandbox tests name a network (U2) |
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
  unconverted volume (this laptop before the runbook, the WSL2 box after a `git pull`).
- Docker's port-publishing docs
  (<https://docs.docker.com/engine/network/port-publishing/>): a `nat`-mode port published only on a
  loopback address is not reachable by remote hosts, but one published to any other host address is,
  also directly on the container's address. So the gateway publish opens two paths.

CPG: considered, not relevant — shell, compose, one Dockerfile line and docs; `cpg_falkorchat` does not model them.

## 3. Design

### 3.1 Network: a private Docker network for the database and the MCP

- A user-defined bridge `graphmind-db`, created when missing with
  `-o com.docker.network.bridge.host_binding_ipv4=127.0.0.1`.
- `falkordb-dev` joins it and publishes **only** on `127.0.0.1`. The gateway detection goes away.
- MCP containers join it and use `FALKORDB_HOST=falkordb-dev`; `--add-host` goes away.
- `compose.bridge.yaml` is deleted; `compose.yaml` attaches its `falkordb` service to the network
  with the alias `falkordb-dev`.

It removes the exposure at its source, is the same on native Linux, WSL2 and Docker Desktop, and
needs nothing on the machine that the repo does not create.

Rejected:

- **Firewall rule:** needs root, must survive reboots, differs per machine, lives outside the repo.
- **MCP outside Docker:** needs a venv on every machine, gives up the content-hashed image, and
  changes how `dev-env` recognizes MCP clients.
- **MCP with `--network host`:** small change, but gives the container every loopback service and
  behaves differently under Docker Desktop.

### 3.2 AOF: decided by what is on the volume, inside the container

New `falkor-chat/scripts/falkordb-entry.sh` (POSIX `sh`), used as entrypoint by both
`start_falkordb.sh` and compose. With `D=${FALKORDB_DATA_PATH}`:

| State of `D` | Action |
|---|---|
| `appendonlydir/appendonly.aof.manifest` non-empty | append `--appendonly yes --appendfsync everysec` to `REDIS_ARGS` |
| no manifest and no `dump.rdb` (new volume) | the same |
| `dump.rdb` but no manifest | leave AOF off; print a warning naming this runbook |

If `D` is empty or not a directory it exits non-zero instead: it must never mistake a missing
mount for a new volume. Otherwise it `exec`s `${FALKORDB_RUN:-/var/lib/falkordb/bin/run.sh}` (the
override is for tests).

The result is that the code is safe to ship before any volume is converted, and conversion is one
deliberate act: `CONFIG SET appendonly yes` on the running database (the runbook). There is no
off switch; turning AOF off means moving `appendonlydir` aside.

One trap remains: if a converted volume is later run **without** this entrypoint (an older checkout,
a hand-typed `docker run`), its `appendonlydir` goes stale and the next normal start loads it over
newer data. Move `appendonlydir` aside first. This goes into `falkor-chat/AGENTS.md` and the README.

The design relies on the manifest appearing only once the first rewrite has succeeded. Unit U1
verifies that before anything else is built.

### 3.3 Memory: 2 GB, never evict

`FALKORDB_MAXMEMORY=2gb` is a third key in `config/falkordb.env`, passed as
`--maxmemory 2gb --maxmemory-policy noeviction`. The budget: data about 0.1 GB, up to 512 MiB of
in-flight query memory (8 threads × 64 MiB), and room to grow; an AOF rewrite's fork may briefly
need up to the dataset again. 4.3 GB of RAM is available now and `ccg-falkordb` is capped at 2 GB.
Over the limit, `GRAPH.QUERY` is refused, reads included. `graph-dba` confirms the value in U1.
The host also gets `vm.overcommit_memory = 1` (runbook).

## 4. Implementation

`devops` owns U2 and U3.

**Delivery gate.** Code in the main checkout is live once saved: every session start runs
`start_falkordb.sh` and `docker-run.sh` from it (`teco`/`tico` resolve it through
`~/.claude/agents`), against the live volume. So U2–U4 are done in a separate worktree
(`git worktree add ../graphmind-ai-lab-falkordb-safety -b falkordb-safety`, after the plan and
review are committed), and nothing reaches the main checkout, not even uncommitted, until all of:
U4's rehearsal, the `analyst` review, and runbook step 0 (network and dated backup). In the worktree,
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
3. `CONFIG SET appendonly yes` completes under `CLIENT PAUSE … WRITE`.
4. Confirm or change the 2 GB value.

**U2 — database side**
- `scripts/falkordb-entry.sh` (§3.2).
- `scripts/start_falkordb.sh`:
  - `FALKORDB_NETWORK` (default `graphmind-db`, for tests and rehearsal); create if missing
    (`inspect || create || inspect`); `--network` on `docker run` and `docker create`.
  - Publish only the two loopback addresses; delete the gateway lookup and its notes. Rewrite the
    header comment and `usage()`.
  - Env parser accepts `FALKORDB_MAXMEMORY`, same grammar and precedence. Required whenever the
    env file is read; with a full `FALKORDB_ARGS` override it applies only if set in the environment.
  - `REDIS_ARGS`: the save rule first (log-folder branch only, unchanged text), then the maxmemory
    flags (both branches).
  - Mount the entry script read-only at `/opt/falkordb-entry.sh`; fail if it is missing on the host;
    `--entrypoint /bin/sh <image> /opt/falkordb-entry.sh`.
- `config/falkordb.env`: add the key and update the header ("Only the two keys").
- `compose.yaml`: same entrypoint, mount and maxmemory (`${FALKORDB_MAXMEMORY:?…}` in
  `REDIS_ARGS`); `falkordb` on `default` and on external `graphmind-db` with alias `falkordb-dev`;
  header gives the `docker network create` line. Delete `compose.bridge.yaml` and its
  `.dockerignore` line.
- `scripts/falkordb_inventory.sh [port]`: first waits, up to 5 minutes, until no graph has an index
  whose status is not `OPERATIONAL`. Then one line per graph in sorted `GRAPH.LIST` (node and edge
  counts; index and `db.constraints()` counts by status), with `GRAPH.RO_QUERY … timeout 120000`, and
  the sorted key names without the `telemetry{…}` streams, with their number. Exit non-zero on a
  timeout, an error reply or a non-number.
- `scripts/falkordb_aof_gate.sh [container]`: prints each check and exits 0 only when all hold:
  `aof_enabled:1`, `aof_rewrite_scheduled:0`, `aof_rewrite_in_progress:0`, `aof_rewrites` ≥ 1,
  `aof_last_bgrewrite_status:ok`, and the manifest is non-empty and names a `type b` file that
  exists and is non-empty.
- Test seams, before any test runs the new script: `_Throwaway` in
  `test_start_falkordb_script.py` sets its own `FALKORDB_NETWORK`; `dev-env`'s sandbox tests add it
  through `cfg.extra_env` for the database and both servers, whose start scripts start a missing
  database (`devenv/launch.py` drops it from the caller's environment), and `tests/guard.py` requires it with the test prefix. Both remove the network after.

**U3 — MCP side.**
- `cypher-mcp/docker-run.sh`: ensure the network exists (all output redirected, stdin from
  `/dev/null`: the script's two invariants), `--network graphmind-db`, drop `--add-host`. The name is
  **hardcoded**: this server runs in every project, and no project's environment may move it to
  another network.
- `cypher-mcp/Dockerfile`: `FALKORDB_HOST=falkordb-dev` (the tag changes, so it rebuilds).
- `.mcp.json`, `teco.md`, `tico.md`: `FALKORDB_HOST: falkordb-dev`; adjust the two literal
  `host.docker.internal` mutants in `check-dev-env-agents.py`. Agent files follow `claude/AGENTS.md`'s
  update rule.
- `cypher-mcp/build.sh` hint and README: live gate uses `--network <name>`; rewrite
  "Why `host.docker.internal`" and the troubleshooting rows.

**U4 — rehearsal (`devops`), then review (`analyst`), both in the worktree.** First the owner takes
step 0's backup (its `SAVE` and `docker cp` block). §6 is **not** run as written: its names, ports and
`dev-env` calls are the live ones. `devops` writes
`falkor-chat/docs/reviews/falkordb-safety-evidence/rehearse.sh`, which:
- holds the container, volume, network, ports, log folder (`FALKORDB_LOG_DIR`) and backup folder in
  variables, passes `-p` on every `redis-cli`, and uses synthetic data;
- refuses to start if any value is empty or is `falkordb-dev`, `falkordb-data`, `graphmind-db`,
  `ccg-falkordb`, 6379, 3000 or 6390;
- runs the start, save, copy, AOF, gate, shutdown, inventory, probe-write and both rollback commands
  of steps 0 and 3 to 8;
- shows the gate **red** in the `BGSAVE`-then-`CONFIG SET` state and green afterwards, and plants a
  restart that succeeds with wrong data (delete a node after step 6's start) to show step 7 red.

It does not run: step 1's `sudo` lines (host-wide), step 2's `systemctl` and `cypher` stop and
`dev-env` in steps 8 and 10 (they act on the live environment only), step 9 (`docker-run.sh` names the
live network) and step 11 (needs the live publish and a second device). The evidence says so. Record
the output beside the script and correct §6 where it differed.

**U5 — owner runs §6 step 0; `teco` merges the branch; owner runs steps 1 to 11.**

**U6 — close** (root `AGENTS.md`): DESIGN §10 persistence and tuning bullets (AOF, `everysec`,
2 GB, `noeviction`, three keys, the entrypoint rule); `falkor-chat/README.md` start, compose and
layout sections; `falkor-chat/AGENTS.md` script row; `dashboard/README.md`'s accepted-risk
sentence; `dev-env/docs/DESIGN.md` §4 "Main database"; quirks entry updates from U1; `HISTORY.md`;
remove both backlog items. D0006 closes only with the second-device and WSL2 checks (§7).

## 5. Tests

Red-green in `falkor-chat/server/tests/`:

- **Entry script**, temp directory, `FALKORDB_RUN` stubbed: the three rows of §3.2; manifest empty;
  `appendonlydir` without a manifest beside `dump.rdb` (off); `D` empty or not a directory (exit
  non-zero, nothing started); an existing `REDIS_ARGS` is kept with the save rule first.
- **`test_start_falkordb_script.py`**: replace the gateway and overlay cases. No `-p` other than
  `127.0.0.1`, in every branch; `--network` present; network created only when missing and a create
  failure stops before `docker run`; the new key's refusals; compose renders the same maxmemory,
  entrypoint and network.
- **Real image, own network name, removed afterwards:** an RDB-only volume keeps its data and has
  AOF off; after conversion and the gate, a restart has AOF on with equal inventory; a write,
  2 s, `docker kill`, start: the write is there.
- **Gate and inventory scripts:** stubbed replies, each failing condition on its own.
- **`docker-run.sh`:** a host-only test on a copy whose `PATH` line is rewritten to reach a stub
  `docker` (a seam no session environment has), with `FALKORDB_NETWORK` planted: the argv still names
  `graphmind-db`.
- **MCP:** `cypher-mcp` host suite; in-container `-m live` on the throwaway network; the protocol
  probe through `docker-run.sh` once the live database is on the network.
- `dev-env/tests/run-dev-env` and `check-dev-env-agents.py --mutants` stay green.

## 6. Runbook (owner)

For this laptop, from the repository root, in one terminal. The app is down from step 2 to step 9.
**Stop at the first result that differs from "Expect".** Do not run it while another agent or test
run is using the database.

### Step 0 — before the branch is merged (no restart)

With no other agent working in the repository:
```bash
docker network inspect graphmind-db >/dev/null 2>&1 || docker network create -o com.docker.network.bridge.host_binding_ipv4=127.0.0.1 graphmind-db
docker network connect graphmind-db falkordb-dev  # "already exists" is fine
docker inspect falkordb-dev --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}'
docker exec falkordb-dev ls /var/lib/falkordb/data
```
Expect `bridge graphmind-db`, and `dump.rdb` but **no** `appendonlydir`. If there is one, stop and
do not merge: a new start would load it over newer data. Then the first backup:
```bash
B0=$HOME/falkordb-backup.premerge.$(date +%Y%m%d-%H%M); mkdir -m 700 "$B0"; echo $B0
redis-cli SAVE && docker cp falkordb-dev:/var/lib/falkordb/data "$B0/data" && ls -l "$B0/data/dump.rdb"
```
Optional but recommended, to make step 11's test meaningful: run the second-device test now.
Today only `nc -vz -w5 172.17.0.1 6379` is expected to **connect**; nothing is published on
`graphmind-db`. Then ask for the merge.

### Step 1 — checks and the memory setting

After the merge:
```bash
docker version --format '{{.Server.Version}}'     # 28.0.0 or later
df -h ~                                           # at least 2G available
redis-cli CONFIG GET appendonly                   # no
echo 'vm.overcommit_memory = 1' | sudo tee /etc/sysctl.d/99-falkordb.conf
sudo sysctl -p /etc/sysctl.d/99-falkordb.conf     # vm.overcommit_memory = 1
```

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
redis-cli CONFIG SET maxmemory 2gb
redis-cli CONFIG SET maxmemory-policy noeviction
redis-cli CONFIG SET appendfsync everysec
redis-cli CONFIG SET appendonly yes               # each prints OK
falkor-chat/scripts/falkordb_aof_gate.sh falkordb-dev
```
Expect every check `ok`. A "not yet" may be repeated for two minutes.

**Rollback A** (gate never passes; nothing restarted, nothing lost):
```bash
redis-cli CONFIG SET appendonly no
docker exec falkordb-dev sh -c 'mv /var/lib/falkordb/data/appendonlydir /var/lib/falkordb/data/appendonlydir.aborted'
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

```bash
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
  '{ [ ! -d /d/appendonlydir ] || mv /d/appendonlydir /d/appendonlydir.rolled-back.$(date +%s); } && cp /b/data/dump.rdb /d/dump.rdb' &&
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
bash "$B/old/scripts/start_falkordb.sh" -d
docker network connect graphmind-db falkordb-dev  # so the cypher tool still works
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
If it fails, the data is unaffected; report it.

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

**Second device** on the same network (Linux shown). The laptop's address is `192.168.0.11`;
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

### The WSL2 box

**Before `git pull`** there, check:
```bash
docker exec falkordb-dev ls /var/lib/falkordb/data    # no appendonlydir; if there is one, do not pull
free -h                                               # with ccg's database running
```
The 2 GB ceiling was budgeted on this laptop only, with 4 GB available. With less there (the VM is
5.8 GB and shared with ccg), stop and report: the value is one committed file for both machines.
Then run step 0, pull, and run steps 1 to 11. A start after the pull is off the network with AOF
still off. Under Docker Desktop, step 1's `sysctl` and step 11's firewall listing do not apply; for
the second-device control use a port that machine does serve. Report which engine it is.

## 7. Risks and open points

- **Sessions open during the cutover** keep the old MCP configuration and must be restarted.
- **Between the merge and step 6**, `falkordb-dev` must stay on `graphmind-db`. If it is re-created
  by the new script meanwhile, it joins by itself, off the network, with AOF still off.
- **AOF write failure** (disk full) makes the database refuse writes. Only 6.9 GB is free here;
  the data is small and Redis rewrites the file at twice its size (from 64 MB), but watch the disk.
- **Loss window:** a process crash loses almost nothing; a power cut about one to two seconds.
- **Not verified:** a second device (step 11), the WSL2 box, and U1's AOF behaviour on this build.
  D0006 stays open until the first two are recorded.
- **Seen, not in scope:** `config/falkordb.env` sets 8 query threads on this 4-CPU machine, against
  `graph-config-defaults-graph.md` §3.2's rule; Samba (139, 445) listens on the network.
- **Owner decisions:** the 2 GB ceiling; running a second-device test; when to hold the window.
