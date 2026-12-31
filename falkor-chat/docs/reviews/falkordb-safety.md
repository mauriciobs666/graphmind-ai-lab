# Review: FalkorDB safety plan (network exposure, AOF, memory)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-I01-D0006, GAL-I02-K0004

## Pass 1 (2026-12-31)

**Scope.** `falkor-chat/docs/plans/falkordb-safety.md` (untracked, first version) against the two
backlog bodies, the requirement given to the architect, the current start scripts, `compose*.yaml`,
`cypher-mcp/`, `dev-env/`, the dashboard's MCP probe, and both `REVIEW.md` files. The live system was
read only (`docker inspect`, `docker image inspect`, `docker network ls`, `ls` and `cat` inside
`falkordb-dev`). No test suite and no throwaway container was run, so the plan's AOF behaviour is not
re-verified here.

**Verdict: needs changes** (1 blocker, 3 major, 5 minor).

**CPG:** considered, not relevant — the change is shell, compose, one Dockerfile line and docs.

**Growth-stops check:** first version, not a revision, so there is no growth to classify. It cites
spec sections and does not restate them.

## Blocker

### B1. The new code is live from the moment it is saved, before rehearsal, review or backup
*Verified by reading the paths.*

- The plan's only gates are "do not commit" (U3) and "after the code is committed and reviewed" (§6).
  Neither holds anything back. `claude/teco/teco.md` runs `docker-run.sh` from the main checkout
  (`readlink -f ~/.claude/agents`), `claude/scripts/start-dev-env.sh` resolves `dev-env` the same way,
  and `dev-env` runs `falkor-chat/scripts/start_falkordb.sh` from that tree. `start_server.sh` and
  `start_demo.sh` do too.
- So from U2's first edit, any session that finds the database down starts it with a half-written or
  unrehearsed start script and entry script, on the live volume. The volume is RDB-only today
  (verified: `dump.rdb`, no `appendonlydir`). One wrong branch in the new `sh` script is the AOF trap,
  which loses every graph. U4 rehearses only afterwards, and the first backup is runbook step 3.
- U3 as worded also breaks the `cypher` tool before any commit: `.mcp.json`, `teco.md`, `tico.md`
  and `docker-run.sh` take effect on save.

**Change.** (a) U2 and U3 are built in a separate git worktree or branch. They reach the main checkout
only after U4, the `analyst` review and runbook step 0. State this as the gate, replacing "do not
commit". (b) Before the merge, the owner takes a dated backup (`SAVE`, `docker cp`). It is
non-destructive and belongs in step 0.

## Major

### M1. Rollback B can be undone by an automatic start
*Verified: `devenv/services.py` launches the start script when the database is not running.*

Between `SHUTDOWN NOSAVE` and the `docker run … mv/cp`, the manifest is still on the volume. A session
opening then runs `dev-env start`, which starts the bad AOF state again. The `mv` and `cp` then act
under a running server, and its next save overwrites the restored `dump.rdb`. `$B` survives, but the
runbook would report a confusing failure at its most dangerous point. Step 2 says to close sessions,
but nothing says to keep them closed until step 8, and nothing checks.

**Change.** Say "open no agent session until step 8". In rollback B, make the restore conditional on
no container running on the volume, and chain it:
`[ -z "$(docker ps -q --filter volume=falkordb-data)" ] && docker run … && start`. Inside the
container use `mv … && cp …`, not `;`. End rollback B with "then steps 8 and 9"; as written the app
services stay stopped.

### M2. Step 8 "check the apps can write" cannot fail on a write problem
*Verified against `falkor-chat/AGENTS.md`, "Key scripts".*

`verify_workflows.sh` and `verify_catalog.sh` are read-only, and `dev-env start` seeds nothing new
that the step inspects. A database refusing writes (AOF write error, `maxmemory`) passes step 8.

**Change.** After step 7, write and remove a probe graph:
`redis-cli GRAPH.QUERY cutover_probe "CREATE (:P)"`, then `redis-cli GRAPH.DELETE cutover_probe`.
Expect `redis-cli INFO persistence` to show `aof_last_write_status:ok`.

### M3. The MCP gains a variable that changes which database it reaches
*Verified: root `REVIEW.md` rule on MCP server overrides, and `docker-run.sh`'s own header.*

U3 writes `--network "${FALKORDB_NETWORK:-graphmind-db}"`. This server is carried into every project
and deliberately ignores the project's `DOCKER_*` and `PATH`. A project that exports
`FALKORDB_NETWORK` would move it to another network, where `falkordb-dev` may be another database.

**Change.** Hardcode `graphmind-db` in `docker-run.sh`, and keep the override in
`start_falkordb.sh` for tests. Where U3's tests need another network, give them a seam that the
environment of an ordinary session cannot set. Add a test with a planted `FALKORDB_NETWORK`.

## Minor

**m1. The rehearsal and inventory are weaker than the standing restart rule.** (`REVIEW.md`, restart
of a shared stateful service; *verified against it*.) U4 says "including both rollbacks" but not that
the rehearsal plants a restart that succeeds with wrong data and shows step 7 red. Add that. The
inventory also omits constraint status, the wait for `status <> 'OPERATIONAL'` = 0 that
`graph-config-defaults-graph.md` §5 step 7 has (counts alone do not show an index still building), and
non-graph keys. Add the status to each constraint and index count, and a `DBSIZE` line.

**m2. Nothing checks that the volume has no old `appendonlydir`, and the entry script fails open.**
*Inferred.* A leftover non-empty manifest would make the first automatic start load stale data over
newer data. It is absent here (verified), and unknown on the WSL2 box. Add an `ls` to step 1 and to
the WSL2 note, run before the pull there. Make the entry script exit non-zero when `D` is empty or not
a directory, instead of falling into the "new volume" row; add that test row.

**m3. Tests would join the real network, and step 0 then stops.** *Verified.* The `real_image` tests
(`test_start_falkordb_script.py`, `_Throwaway`) and `dev-env`'s sandbox tests run the real script
without `FALKORDB_NETWORK`, and `devenv/launch.py` drops it from the environment anyway. They would
create and join `graphmind-db`. Then `docker network create` in step 0 fails, and the runbook says
stop. Set the variable in `_Throwaway`, and make step 0
`docker network inspect graphmind-db >/dev/null 2>&1 || docker network create …`. Say what is done for
the `dev-env` sandbox (an `extra_env` entry).

**m4. The crash-recovery advice silently turns AOF off.** *Verified against §3.2's table.* After
`appendonlydir` is moved aside, the next start sees `dump.rdb` without a manifest, so AOF stays off,
and with `-d` the warning is only in the container log. Say there, and under "Turning AOF off later",
that the one-second guarantee is gone until step 4 is run again.

**m5. Two checks are incomplete.** *Inferred.* (a) Step 11's second-device test has a command for
`172.17.0.1` only, and no control showing the route works; a wrong route also "fails". Write the
container-address commands, and add `nc -vz -w5 172.17.0.1 22` through the same route, which must
succeed. (b) The 2 GB ceiling is budgeted on this laptop only, while the file is committed for both
machines, and the backlog records a 5.8 GB VM shared with ccg. Have the WSL2 note check free memory.
Also give step 6's `until … PONG` loop a time limit, so a container that died does not hang it.

## What is solid

- Deciding AOF from what is on the volume, not from a flag, is the right answer to the trap and to
  automatic starts. The manifest premise is correctly made a gate (U1).
- The private network removes the gateway publish at its source. Docker's port-publishing page
  confirms that a loopback-only publish and direct container addresses are closed to remote hosts by
  default.
- Checked and true: the current container is kept after exit (`AutoRemove=false`), so step 5's
  "Exited (0)" works; `v4.18.11` is present locally with the pinned digest; `run.sh` passes
  `REDIS_ARGS`; `dev-env`'s save-rule sign reads the create-time environment, so the entry script does
  not disturb it; MCP containers on the new network are still recognised by address
  (`connections.py`); the dashboard probe accepts the host name `falkordb-dev`.
- Live `CONFIG SET`, the gate, and saving the shutdown state before the restart follow the known-safe
  order.

## Open questions

None for the owner beyond those in the plan's §7.

## Pass 2 (2026-12-31)

**Scope.** The plan as revised for Pass 1 (385 to 447 lines, about 2,860 to 3,570 words). Every `bash`
block passes `bash -n`; none was executed. `dev-env`'s live configuration was read. Nothing on the
live system was touched.

**Verdict: needs changes** (1 new major, 1 new minor). The Pass 1 findings are fixed. The new major is
a paragraph's work in U4 and leaves the design and the owner's runbook as they are.

**CPG:** considered, not relevant — the change is shell, compose, one Dockerfile line and docs.

### Pass 1 dispositions

| ID | Disposition |
|---|---|
| B1 | Fixed: §4 "Delivery gate" builds in a worktree; step 0 takes a backup before the merge. |
| M1 | Fixed: no session until step 9; rollback B restores only with nothing on the volume, chained. |
| M2 | Fixed: step 8 writes and deletes a probe graph (`GRAPH.DELETE` answers `OK`, per `graph-config-defaults-evidence/graph-dba-r3/maxmemory_probe.txt`) and reads `aof_last_write_status`. |
| M3 | Fixed: network hardcoded in `docker-run.sh`; the §5 planted-variable test turns red if the override returns. |
| m1 | Fixed: status counts, index wait, key names, and a planted wrong-data restart in U4. |
| m2 | Fixed: `ls` in step 0 and before the WSL2 pull; the entry script fails closed, with a test. |
| m3 | Fixed: own network in both test families; step 0 is idempotent. For `dev-env`, pass the variable to the two server services too, not only the database: their start scripts start FalkorDB when it is down. |
| m4 | Fixed in both places. |
| m5 | Fixed: route controls, container-address commands, WSL2 memory check, bounded `PING` loop. |

### Major

**M4. The U4 rehearsal cannot be run as written without reaching the live environment.** *Verified
against `devenv/config.py` (`Config.live`) and `dev-env/dev-env`.*

- U4 says "Run §6 end to end" with throwaway names "in place of every live name". §6 cannot take
  them. `dev-env` fixes `falkordb-dev`, `falkordb-data`, 6379 and the unit names, clears the caller's
  environment, and uses the tree it sits in. Steps 8 and 10 run from the worktree would act on the
  live database and could start it and the app services from unreviewed code.
- Step 2 stops the live units and every `cypher` container. `docker-run.sh` now hardcodes the live
  network, so step 9 cannot be redirected either.
- Every `redis-cli` line defaults to 6379. One missed `-p` sends `SHUTDOWN NOSAVE` or `CONFIG SET` to
  the live database, and U4 runs before step 0 takes the first backup.
- The gate's "no script runs without its own container name…" forbids this but cannot be obeyed, so
  the rehearser is left to improvise.

**Change.** U4 rehearses with a script under the evidence folder that holds every name and port in
variables, passes `-p` on each `redis-cli`, and refuses at its start if any value is `falkordb-dev`,
`falkordb-data`, `graphmind-db`, 6379 or 3000. List the steps it does not run (step 1's `sudo` lines,
step 2's `systemctl` and `cypher` stop, `dev-env` in steps 8 and 10, steps 9 and 11) and why.
Take step 0's `SAVE` and `docker cp` before U4 as well.

### Minor

**m6. Some runbook expectations are wrong, and the runbook says to stop at the first difference.**
*Inferred.* (a) Step 0's optional second-device test says "the 6379 lines should connect today".
Today's publish is on `172.17.0.1` only, so `nc G 6379` on `graphmind-db` will not connect. Name the
`172.17.0.1` line alone. (b) Step 3 says "one inventory line per graph", but the script now also prints
the key list. (c) Step 7's "if an index is still building, wait" is stale: the script waits. (d) U4's
"delete a node after `before.txt`" blocks under step 2's `CLIENT PAUSE WRITE`; say after step 6's
start.

### Growth-stops check

The added text is mostly new required content: the delivery gate, the rollback guard, the write probe,
test seams and second-device commands. It has no finding-to-resolution table and restates no history.
Two small points: "the one-second guarantee is gone until step 4 is run again" now appears in two
adjacent paragraphs under "Afterwards" and can be said once for both, and m6(c) is a sentence the
rework should have removed.

## Pass 3 (2026-12-31)

**Scope.** The plan as revised for Pass 2 (447 to 460 lines, about 3,570 to 3,720 words), read from
§3.3 to the end. Nothing was executed and nothing on the live system was touched.

**Verdict: approve with suggestions.** No blocker, major or minor finding is open; one nit.

**CPG:** considered, not relevant — the change is shell, compose, one Dockerfile line and docs.

### Dispositions

| ID | Disposition |
|---|---|
| M4 | Fixed: U4 rehearses with its own script (variables, `-p` on every `redis-cli`, synthetic data, refusal of live names and ports), lists the steps it skips, and the owner's backup comes first. The gate now states rules that can be obeyed. |
| m3 remark | Fixed: the variable reaches the database and both server services. |
| m6 | Fixed: (a) only `172.17.0.1:6379` expected to connect today; (b) the key list is expected; (c) stale sentence removed; (d) the delete follows step 6's start. |
| Duplicated sentence | Fixed: said once, "After either, …". |

### Nit

**n1.** *Inferred.* U4's refusal of live values has no planted case. Have the evidence show it firing
once (run the script with port 6379), and add the live log folder
(`~/.local/state/graphmind-ai-lab/db-logs`) to the refused values: the start script deletes old logs
in whatever folder it is given.

### Growth-stops check

The growth is new required content (U4's rehearsal script and its skipped steps). Stale and
duplicated sentences were removed in place. No history and no finding-to-resolution table.

### Still unverified

U1's premise that the manifest appears only after the first rewrite succeeds, the second-device
test and the WSL2 box. The plan states all three and gates on them.

## Pass 4 (2026-12-31)

**Scope.** The plan revised for the new requirement: a `git pull` on either computer, at any time,
with no preparation, must lose no data and need nothing remembered (460 to 485 lines, about 3,720 to
4,060 words). Read against `cypher-mcp/image-tag.sh`, `dev-env/tests/support.py`,
`devenv/launch.py` and `git worktree list`. Under `~/.config`, only file names were listed. Nothing
was executed against Docker or the database.

**Verdict: needs changes** (2 major, 4 minor). The marker design does what the requirement asks for
a forward pull of an unconverted computer. The two majors are both about a converted one.

**CPG:** considered, not relevant — the change is shell, compose and docs.

**n1 (Pass 3):** fixed: the live log folder is refused and the evidence shows the refusal firing.

**User decisions folded in:** 2 GB ceiling → approved. Second device → none for now, D0006 stays
open. WSL2 → must be covered, and a pull there cannot be avoided.

### States per computer

N is the network marker in `~/.config`, A is `aof-converted` in the volume. *Traced from the plan's
text, not run.*

| State | Data | Laptop exposure |
|---|---|---|
| Unconverted (no N, no A), pull, any start | safe: AOF off, flags unchanged; a leftover `appendonlydir` is ignored | open, as today |
| Fresh volume | safe: AOF on from the start | closed if `start_falkordb.sh` made the volume (m9) |
| Stopped between steps 4 and 6 (A, AOF on, no N) | safe: the next start loads the current AOF | open |
| Gate never passed, or interrupted before `touch` (no A) | safe: loads `dump.rdb`, at worst as old as today | open |
| Rolled back (rollback A or B) | safe: A removed, AOF files moved aside | B leaves N, so closed |
| Converted (N, A) | safe | closed |
| N lost or `HOME` differs | safe | **open again (M5)** |
| A lost, files present | safe: AOF off, loads `dump.rdb`, up to about 5 minutes old | unchanged |
| A stale: converted volume once run by code without the entrypoint | **lost silently (M6)** | open while the old code runs |

### Major

**M5. Losing one untracked file reopens the exposure by itself.** *Traced from §3.1.* A cleaned
`~/.config`, a new home directory, or a start with another `HOME` (`sudo`, a harness) makes the next
automatic start publish on the gateway again. The only signal is a warning in a log that `-d` hides.
§7 records this as a risk, but it leaves a converted computer open with no action by anyone who
means to open it.

**Change.** For the main database only (`falkordb-dev` on `falkordb-data`, so throwaways are
unaffected), treat the computer as converted when N exists **or** the `graphmind-db` network exists,
and write N again in the second case. Nothing on an unconverted computer creates that network (the
private paths need N, and tests and rehearsal use their own names). Step 9's way back and the
old-script fallback must then remove the network too. Test: N deleted, network present, publish is
loopback only. A stronger witness is a second file in the volume, read by a throwaway container.

**M6. A pull that brings a revert sets the AOF trap on a converted computer.** *Traced from §3.2.*
§3.2 names the trap for "an older checkout" and says to move `appendonlydir` aside first, which is
something to remember. If this change is reverted on `main` (the likely reaction if it misbehaves on
WSL2) and a converted computer pulls, its database runs without AOF and writes only `dump.rdb`. When
the change returns, A and the old manifest are still there, and the old AOF is loaded over the newer
data. Nothing warns.

**Change.** State in §3.2, `falkor-chat/AGENTS.md` and the entry script's header that this change is
never reverted on `main`: AOF or the private network is turned off by a new commit that keeps the
entry script. Add a test that `start_falkordb.sh` and compose always pass the entrypoint. A checkout
of an older commit by hand stays unprotected, since old code cannot be changed; name that to the
owner as the one limit of "nothing to remember".

### Minor

**m7. The pull does rebuild the `cypher` image.** *Verified against `image-tag.sh`.* U3 says "no
image rebuild", but the tag hashes `cypher-mcp/tests/`, where the new `docker-run.sh` tests would go.
The first session after the pull then builds, and the dashboard probe, which never builds, reports
the image missing until then. Put those tests outside `cypher-mcp/tests/`, or state the rebuild.

**m8. An unconverted computer now depends on a new file mount.** *Inferred.* Every start there runs
through the entry script mounted read-only, not yet tried on WSL2 (§7). If the mount fails, the
database does not start, so "the old way keeps working" rests on it. Pass the script's text instead
(`--entrypoint /bin/sh <image> -c "$(cat falkordb-entry.sh)"`, with the matching form in compose), or
test the mount on WSL2 before the merge, which needs no conversion.

**m9. Two gaps in how N is created.** *Inferred.* (a) Say N is written before `docker create`/`run`,
since a failed start can leave the volume behind, after which N is never made. (b) "A new install is
never exposed" holds only when `start_falkordb.sh` creates the volume; a volume made by
`docker volume create` for compose gets no N.

**m10. Runbook gaps on the paths off the happy one.** *Inferred.* (a) Step 9's way back uses
`dev-env stop`, which discards ccg's graph, as step 2 itself says. Use `redis-cli SHUTDOWN SAVE`,
then `dev-env start`. (b) The WSL2 computer runs steps written "for this laptop": say what step 2
does where there is no user manager for `systemctl --user`. (c) A run interrupted after step 4 stops
at step 1 (`appendonly` is `yes`) with no way forward: say "do rollback A, then start again".

### Growth-stops check

The growth is new scope (the stakeholder's requirement: two markers, the unconverted mode, the WSL2
conversion). The earlier text was replaced in place, with no history or disposition table. "D0006
stays open" is said in U6, step 11 and §7; one home is enough (nit).

## Pass 5 (2026-12-31)

**Scope.** The plan as revised for Pass 4 (485 to 514 lines, about 4,060 to 4,440 words), read from §3
to the end, against `start_falkordb.sh`'s gateway detection and `image-tag.sh`'s hashed inputs.
Nothing was executed.

**Verdict: approve with suggestions.** M5 and M6 are closed; one new minor, one nit. Every state in
Pass 4's table is now safe for data, and a converted laptop stays closed unless both the marker file
and the network are lost.

**CPG:** considered, not relevant — the change is shell, compose and docs.

### Dispositions

| ID | Disposition |
|---|---|
| M5 | Fixed: the marker file or the network counts, for the main database and the MCP; the file is written again; both ways back remove the network; tested. |
| M6 | Fixed: never reverted on `main`, a test pins the entrypoint in every branch and in compose, and the hand checkout of an older commit is named to the owner as the one limit. |
| m7 | Fixed: the new tests sit outside the hashed inputs; `docker-run.sh` is not hashed. |
| m8 | Fixed: the script start passes the entry script's text, with no mount. |
| m9 | Fixed: marker written before `create`/`run`; the hand-made volume case is stated. |
| m10 | (a) and (b) fixed. (c) fixed for native Linux; see m11. |

### Minor

**m11. Step 1's resume test does not work under Docker Desktop.** *Verified against
`start_falkordb.sh`: the gateway is published only where it is an address of the host.* "If
`docker port falkordb-dev` still shows `172.17.0.1`" is how an interrupted run is told apart. Under
Desktop an old container never shows that address, so on WSL2 a run stopped after step 4 gets no
instruction.

**Change.** Test the network instead, which holds on every engine: "if `falkordb-dev` is not on
`graphmind-db` (step 11's `docker inspect` of its networks, printing the names), do rollback A and
begin again; if it is, go on at step 7".

### Nit

**n2.** *Inferred.* §3.1 says every path that creates `graphmind-db` needs the marker. The
`compose.private.yaml` overlay needs the network made by hand, and on an unconverted computer that
now converts it. Have the overlay's header say "converted computers only". The same U2 commit should
carry the never-reverted rule into `falkor-chat/AGENTS.md`, not wait for the close.

### Growth-stops check

The growth is rework plus the runbook steps that the Pass 4 fixes need. The earlier mount and
marker-only text was replaced in place, and the three statements about D0006 are down to one home.
§7 repeats §3.2's one limit in two sentences; a pointer would do (not worth a revision on its own).
