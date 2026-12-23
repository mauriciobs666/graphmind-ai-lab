# Review: FalkorDB and compose published only for local use

> **Status:** active · **Owner:** `analyst` · **Tracks:** `GAL-I01-D0006`

## Scope & verdict

Reviewed: the uncommitted working tree on `7954fdb7` (2026-12-23): nine modified files plus the
untracked `falkor-chat/compose.bridge.yaml`. Goal judged against: FalkorDB (6379, 3000) and the
compose server (8000) must not be reachable from other devices by default, while local use and the
containerized `cypher` MCP keep working, on a laptop that changes networks and on a WSL2 box.
Accepted beforehand and not reported: no database password, `start_demo.sh` on `0.0.0.0`, the
compose stack not started, no second-device test.

**Verdict: needs changes.** One major finding (M1): the bridge-gateway publish leaves 6379
reachable from another device on the same network, and the docs say it is not. No other default
path publishes beyond loopback, and local use works. The change is still much safer than `HEAD`,
which publishes on every interface.

**To close M1:** either remove the path, or have the owner accept the residual exposure and correct
the wording. The rest is minor.

CPG: considered, not relevant — the change is shell, compose, docs and a test that drives a shell script; `cpg_falkorchat` does not model these.

**Run for this review**

- `tests/test_start_falkordb_script.py`: 61 passed. It needs no database and wipes nothing. The
  rest of the server suite was not run: no server code changed.
- 13 mutants on a scratch copy: 12 caught, 1 survived (m3).
- `cpg/infra/tests/test-ccg-falkordb.sh`: 596 passed, 0 failed.
- `docker compose config` for the base and the overlay, and `git diff --check` (clean).
- Read-only checks of the running container (`docker ps`, `ss -ltn`) and one `cypher` MCP call.

## Findings

### Major

**M1. Another device on the same network can still reach 6379 through the bridge gateway address.**
`falkor-chat/scripts/start_falkordb.sh:104`; same exposure with `falkor-chat/compose.bridge.yaml`.

- **Evidence.** Docker's documentation says a port published to a specific host address in `nat`
  mode, with IP forwarding on, "can be accessed via other host interfaces using direct routing to
  the host address"
  ([port publishing](https://docs.docker.com/engine/network/port-publishing/), "Gateway modes").
  Only loopback is exempt. Here `net.ipv4.ip_forward` is 1, the network is the default `nat`
  bridge, `172.17.0.1:6379` is listening, and `ufw.conf` has `ENABLED=no`.
- **How.** A neighbour runs `ip route add 172.17.0.1 via <laptop address>` and connects.
  `172.17.0.1` is Docker's usual default, so it needs no guessing.
- **Why it matters.** The database has no password and accepts writes, and the laptop joins
  networks the owner does not control. It no longer shows up in an ordinary port scan of the
  laptop's address, but it is reachable by anyone who tries this.
- **False claims as a result.** `start_falkordb.sh:6-8` ("this host's loopback only, plus…" with no
  caveat) and `dashboard/README.md:184-185` ("is not on the network … for local use only").
- **Confidence.** Documented behaviour plus matching settings on this host; not exercised from a
  second device. Firewall rules could not be read without root.

Suggested fix, a design choice for `devops`. None of these was run:

1. Put `falkordb-dev` and the `cypher` container on a shared user-defined Docker network and drop
   the gateway publish. `cypher-mcp/README.md:553-556` rejected this because it means re-creating
   the FalkorDB container; this change already requires that. Both launch scripts must create the
   network if missing, and the compose stack needs the same network.
2. Point `.mcp.json` at the existing host path (`cypher-mcp/run.sh`, `127.0.0.1`), then drop the
   gateway publish. Each machine then needs `cypher-mcp/setup.sh` (no venv on this laptop today).
3. Keep the publish and add a firewall rule. It needs root, must survive reboots, and must match
   the original destination, since Docker rewrites it before the `DOCKER-USER` chain.

If the owner accepts the residual instead, state it in the script header, `compose.bridge.yaml` and
`dashboard/README.md`: "a device on the same network that adds a route to the Docker bridge address
can still connect".

### Minor

**m1. A container started before this change stays open on all interfaces, and nothing says so.**
Traced. `start_demo.sh:222-223` and `start_agent_team.sh:188-189` print "Already serving … ok" for
whatever answers on 6379, so on the WSL2 box `falkordb-dev` keeps its old `0.0.0.0` publish until
it is re-created. The new present-tense claim in `dashboard/README.md:184` is false there until
then. This laptop's container is already re-created. Fix: add to `falkor-chat/README.md`, "Start
FalkorDB", that published addresses apply only when the container is created, that
`docker port falkordb-dev` shows them, and that a stop and a new `start_falkordb.sh -d` applies the
change. Re-create the WSL2 container as a rollout step.

**m2. `cypher-mcp/README.md:551-553` is now false, in lines the change left alone.** Read. It says
the MCP "rides the already-published host port that `redis-cli`, `falkor-chat` and `salesperson`
all use, so it adds no new coupling". On a native engine those three use loopback, and the gateway
publish exists only for containers. Its reason for rejecting a shared network is also weaker now
(M1). Fix: rewrite the paragraph with M1's outcome.

**m3. No test protects the IPv4 filter on the gateway lookup.** Run. Deleting the
`grep -E '^[0-9]+…'` stage at `start_falkordb.sh:101` leaves all 61 tests green, because the
`ipv6-gateway` case falls back to loopback either way. The filter matters when the bridge lists an
IPv6 gateway first: without it the script drops the IPv4 publish and the `cypher` MCP loses the
database. Fix: add a case with `STUB_GATEWAY="fd00::1\n172.17.0.1"` that expects the
`172.17.0.1:6379:6379` publish. Tried on a scratch copy: it passes on the current script and fails
with the filter removed. Moot if M1 removes the lookup.

**m4. No `falkor-chat/docs/HISTORY.md` entry.** Read. Root `AGENTS.md` asks for one per delivered
change, and this one alters how every machine is reached. Fix: add it, with the re-create step
from m1.

### Nits

- **n1.** The loopback guarantee depends on Docker 28.0.0 or later. Docker's documentation says
  older releases let hosts on the same network segment reach ports published to localhost. This
  laptop runs 29.9.2. One clause in `falkor-chat/README.md` next to "no other device can reach
  them" would cover it; confirm the version on the WSL2 box.
- **n2.** `falkor-chat/.dockerignore` lists `compose.yaml` but not `compose.bridge.yaml`, so the
  overlay enters the build context. Harmless; add the line.

## What's solid

- **No bare publish is left in the default paths.** The script's ports and all three compose ports
  name an address. The overlay is opt-in, and refuses an unset or empty address. It does accept
  `0.0.0.0` (rendered), which its header warns against.
- **Gateway detection fails safe.** An unreachable daemon, a missing `ip` command, no gateway, a
  wildcard gateway and a gateway that is not a host address all fall back to loopback with a
  NOTE. The match is anchored, so `172.17.0.10` does not pass for `172.17.0.1`. The stubs' output
  matches what the real `docker network inspect` and `ip -4 -o addr show` print here.
- **The tests catch regressions.** Dropping the loopback address on any port, in either launch mode
  or in compose, reddens the suite. So does publishing the console on the gateway, skipping the
  host-address check, or losing the gateway publish.
- **Dependants work.** On this laptop `falkordb-dev` listens on `127.0.0.1:6379`,
  `127.0.0.1:3000` and `172.17.0.1:6379` only; `host.docker.internal` resolves to `172.17.0.1` in
  a running `cypher` container, and the MCP lists its graphs. Host clients in the start scripts and
  the dashboard use loopback. No script in the repo parses `falkordb-dev`'s published address.
- **WSL2 and Docker Desktop, by reading only.** A native engine inside WSL2 has the gateway on
  `docker0`, so it takes the same branch as this laptop. Docker Desktop takes the loopback branch,
  where `host.docker.internal` reaches the host. Neither was run.

## Open questions

1. For the owner: is the remaining path in M1 acceptable on networks they do not control, or should
   it be closed before this is called done?
2. Which engine does the WSL2 box use, native or Docker Desktop, and which version? It decides the
   branch taken and whether n1 applies.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, `## Always check` (addition; source: M1).

- A claim that a service is "not reachable from other devices" is checked per published address, not
  only for `0.0.0.0`: a Docker port published on any non-loopback host address, the bridge gateway
  included, is reachable from the same network by a route to that address when IP forwarding is on.

## Pass 2 (2026-12-23)

**Verdict: approve with suggestions.** Nothing blocks the commit. The stakeholder accepted M1's
remaining exposure for now, so M1 is judged here on whether the text states it truthfully.

CPG: considered, not relevant — still shell, compose, docs and one script test.

**Stakeholder answer (open question 1).** Is M1's remaining path acceptable? → Yes, for now, with a
backlog item: GAL-I01-D0006.

**Earlier findings**

- **M1: accepted, wording fixed.** The script header, `compose.bridge.yaml`, `falkor-chat/README.md`,
  `cypher-mcp/README.md`, `dashboard/README.md`, `HISTORY.md` and GAL-I01-D0006 all say that a device
  on the same network can reach 6379 by routing to the gateway address. The item also says this was
  never tried from a second device. No remaining live text claims the opposite.
- **m1: fixed in the docs.** `falkor-chat/README.md`, "Start FalkorDB", has the check, a save and the
  re-create steps. The WSL2 box still has to be done; `HISTORY.md` says so.
- **m2: fixed.** `cypher-mcp/README.md:551-555` separates the gateway publish from the host clients.
- **m3: fixed.** With the IPv4 filter removed on a scratch copy, the new test fails (1 failed, 61 passed).
- **m4: fixed.** The entry matches the diff. I confirmed its claim that this laptop's network address
  refuses 6379 and 3000; I did not re-check its before-and-after graph counts.
- **n1, n2: fixed.** The Docker 28.0.0 condition is in the README, manual and script header, and the
  overlay is in `.dockerignore`.

**Re-run:** `test_start_falkordb_script.py` 62 passed; `test-ccg-falkordb.sh` 596 passed, 0 failed;
`git diff --check` clean; `wi check` on the changed documents reported nothing.

**New finding**

- **n3 (nit).** `cypher-mcp/README.md:555-558` still says a shared Docker network "was rejected"
  because it means re-creating the FalkorDB container, while GAL-I01-D0006 recommends that same
  option. Whoever picks up the item meets both. Fix: add "reconsidered in GAL-I01-D0006" there.

**Still open:** the WSL2 box's engine and Docker version (open question 2). Until that is known and
its container re-created, assume its database is still published on all interfaces.
