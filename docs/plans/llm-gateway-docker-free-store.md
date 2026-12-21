# Keeping the ccg store and cypher MCP usable without the account in `docker`

> **Status:** active · **Owner:** `devops` · **Tracks:** GAL-F0046 · **Extends:** `docs/plans/llm-gateway-hosted-ccg.md`

Prerequisite unit of `docs/plans/llm-gateway-hosted-ccg.md` §6 item 1. The inventory is read-only (`docker ps/inspect`, `redis-cli` reads, file reads); sections 3 to 5 are for the human, and nothing was run against a container or installed. **Unverified** marks a static read, not observed behaviour. Commands that could be probed read-only were (the `id`, `claude mcp add`, shell-syntax, `find`, `wsl.conf` and interop forms), each against a failing control. The `wsl -u root` forms were **not** executed (that is the privileged route itself); they follow the documented `wsl.exe` syntax.

## 1. Inventory (read 2026-12-21)

Docker access is the `docker` group on `/var/run/docker.sock` (`srw-rw---- root docker`). `dockerd` runs as root under systemd (enabled), so containers do not depend on the account being in the group, only on its ability to reach the socket. The account stays in `sudo` (password required). The distro is `Ubuntu` (`$WSL_DISTRO_NAME`).

| Thing | Needs docker for | Without the group |
|---|---|---|
| `ccg-falkordb` (127.0.0.1:6390) | `cpg/infra/ccg-falkordb.sh` (`preflight` runs `docker info`, so `up` and `status` die) | Exited (255) now, restart `no`, no volume. Cannot be started by the account |
| ccg clients (MCP `ccg`, CLI) | nothing: host venv, TCP to `127.0.0.1:6390` | work once a loaded store answers |
| `ccg refresh` | host units (shell, config, markdown): nothing. Code units: `cpg/sandbox/offline-run.sh` pins `/var/run/docker.sock` and runs `docker run` | each code unit fails (`ccg/build.py:143` maps `RuntimeRefused` and anything unlisted to `extract:failed`) and is kept **`stale-kept`** from its last good bundle (`cpg/.ccg-work/bundles/graphmind-ai-lab`, 2,696 files; `ccg/overlay.py:163-171`). **Unverified live** |
| `ccg preview`, `cpg/sandbox/ac8/`, `--throwaway` live tests, toolchain builds, `run_coverage.sh` | docker | do not run as the account |
| `cypher` MCP (`.mcp.json` runs `cypher-mcp/docker-run.sh`) | `docker info`, `docker run` per session | session fails. `cypher-mcp/run.sh` works (`.venv` imports `mcp` and `falkordb`) |
| `falkordb-dev` (6379, 3000) | `falkor-chat/scripts/start_falkordb.sh` | AutoRemove, restart `no`: `wsl --shutdown` **deletes the container**; data stays in volume `falkordb-data` up to the last RDB save (`save 3600 1 300 100 60 10000`, `appendonly no`). Published on `0.0.0.0` and **answers `CONFIG GET` without a password** (probed) |
| dashboard `probe_mcp.py`, teco `ensure-environment.sh`, tank scripts, `falkor-chat` start scripts | docker | dashboard MCP check reads `docker-unreachable`; the rest do not run |
| WSL interop and `/mnt/c` | n/a | `/etc/wsl.conf` holds only `[boot]` and `[user]`; `WSLInterop-late` is enabled, `wsl.exe` is on `PATH`, `/mnt/c` is writable (`C:\Users\Public` was written and removed from WSL). `wsl.exe -u root` from inside the distro is root with no password (documented, not executed). No Yama: `/proc/sys/kernel/yama/ptrace_scope` is absent, so a same-uid process can ptrace any other same-uid process (runbook positive control, `RUNBOOK.md:21`) |

Answering questions needs only the ccg store running and loaded; the load is a TCP write and needs no docker.

## 2. What the end state bars, and what it does not

With block B passing, the end state bars a process of the account from: the docker socket and the `docker` group; `wsl.exe -u root` and any Windows executable from inside WSL (interop off); and the Windows file system (automount off), so no Windows Startup entry or `.wslconfig` edit to be run at the next logon.

It does not bar: (a) the Windows side itself. The Windows user is root over WSL by design, and every privileged step below runs from a Windows terminal. A Windows-side localhost service reachable through mirrored networking (for example a Windows `sshd` with a key the agent can read) would be a root route independent of interop: a theoretical residual, not observed; check what Windows listens on. (b) Root already persisted while the account held the group (the integrity pass, step 7, is optional). (c) A same-uid agent attaching to a shell where the human types a password: with no Yama it can ptrace the human's WSL shell or `sudo`, so the in-WSL `sudo` route is an exposed **fallback** and not the default. (d) A human-run privileged command that executes agent-writable code, which is why privileged steps run only literal `docker` commands and the files below. Hosted-ccg §6 step 3 and runbook step 13c may rely on "no docker-group path, no interop path, no `/mnt/c` write path" only when block B passes. They may not rely on "an agent cannot get root".

**If the owner declines `[automount] enabled=false`** (owner decision pending; the recommended default is to accept it), record in hosted-ccg step 13c, with the owner's name and date: "Accepted residual: a process of the account can write Windows files under `/mnt/c` (a Startup entry or `.wslconfig`); the Windows user is root over WSL, so root is reachable at the next Windows logon. The docker group and interop paths are closed." Cost of accepting automount-off: no `/mnt/c` from WSL at all (the repo, `~/.local/bin/claude` and the venvs are in the WSL file system; LM Studio is reached over mirrored networking, not `/mnt/c`).

## 3. Design

**Restart policy on the store, a Windows-side root terminal for the rare privileged step, host-venv cypher MCP.**

1. **Restart policy.** While in the group, `docker update --restart unless-stopped ccg-falkordb`. After `wsl --shutdown`, systemd starts `dockerd`, which restarts the container (it must be **running** at shutdown). The cap, the `127.0.0.1:6390` binding and the conf bind-mount survive. The store content does not (D7: no persistence), and neither does its **runtime config**: `ccg-falkordb.sh` applies `TIMEOUT_MAX 10000`, `MAX_INFO_QUERIES 0`, `QUERY_MEM_CAPACITY 268435456` with `GRAPH.CONFIG SET` only on a container it just started, and `QUERY_MEM_CAPACITY` is the only memory bound on `raw_query`. So **after every boot, not only this one**, the human runs the config re-apply, the ACL snippet and the refresh of step 10, then block A. It is a recurring checklist; the planned docker-free config verb (section 6) would remove the manual part.
2. **Privileged route, default: the Windows-side root terminal.** A Windows terminal (PowerShell or Windows Terminal) runs `wsl -d Ubuntu -u root`, or a single `wsl -d Ubuntu -u root -- /usr/bin/docker <args>`. It needs no password typed in WSL, and the root shell is uid 0, which a uid-1000 process cannot ptrace, so nothing is left for a same-uid agent to observe or inject. Every privileged step has this form and works with interop off in WSL, because `wsl.exe` is run from Windows, not from inside the distro (steps 7, 8, 10 fallback, 11, block B's inspect line). That `wsl -u root` ignores `/etc/wsl.conf` interop and automount for its own launch is **unverified**. **Fallback, exposed:** a WSL terminal started as `exec env -i HOME="$HOME" TERM="$TERM" PATH=/usr/sbin:/usr/bin:/sbin:/bin bash --norc --noprofile` with `/usr/bin/sudo` typed by full path and `/usr/bin/sudo -K` after each step. It removes rc-file and `PATH` shadowing only; a same-uid ptrace still defeats it, so use it only with no agent running. **Owner decision pending:** `Defaults timestamp_timeout=0` in a root-owned `/etc/sudoers.d/` line (`visudo -f`), relevant to the fallback only.
3. **Literal-command rule.** The privileged shell runs `/usr/bin/docker <args>` and the fixed `wsl.conf`, `gpasswd` and integrity-pass lines, nothing else: never a repo script, never the venv, never `refresh`. Repo scripts, `cpg/ccg`, `cpg/clients` and the venv are same-uid-writable, and a child holding root for its whole run is root if one line changed. A clean-`git diff` check was rejected instead because the venv and extractors are too wide to attest. Consequence, accepted: **after the group leave, code units are not re-extracted.** They stay at step 4's commit as `stale-kept`, until the owner decides at that moment to run a docker-enabled refresh (clean tree at a reviewed commit and a rebuilt venv, or rejoin the group and rotate the key per hosted-ccg §6). Two limits follow and must be stated wherever ccg output is used: a `stale-kept` code unit is **not evidence about current code** (it is as old as step 4's commit), and a code unit added after step 4 is **absent** (`not-mapped`, `manifest:never-built`), not stale. A reviewer must not treat either as current. Block A prints the counts.
4. **`falkordb-dev`** (AutoRemove, no policy): recreated per boot with one literal `docker run` (step 11), a copy of the live container's configuration with the image pinned by digest (`falkordb/falkordb@sha256:2496643c…5d25f`, local image ID `sha256:620a4bff…66525`, both read today; step 0 re-checks the ID). It publishes on `127.0.0.1` only, narrower than today's `0.0.0.0`. Consumers checked before narrowing: `falkor-chat/server/falkorchat/config.py` and its `scripts/*.sh` (default host `127.0.0.1`), `dashboard/dashboard/config.py` (`FALKORDB_DEV_HOST` default `127.0.0.1`), `coordination-graph/coordgraph/config.py` (host `localhost`), the host-venv cypher MCP (this plan, `127.0.0.1`), and the three `host.docker.internal` users: `.mcp.json` (the docker cypher entry, replaced by the local override), `cypher-mcp/docker-run.sh` (needs docker, not running) and `falkor-chat/compose.yaml` (runs its own FalkorDB service). Not checked: other devices on the LAN, which cannot be enumerated from here; drop the `127.0.0.1:` prefixes only if one uses it (owner decision pending). A follow-up (shared script edit, not done) would create the container without `--rm` and with `--restart unless-stopped`.
5. **cypher MCP** through a local-scope server, leaving the tracked `.mcp.json` untouched (local scope outranks project scope per the Claude Code MCP docs; it is keyed by project path, so run it from the repo root in a normal terminal, where `claude` at `~/.local/bin` is on `PATH`; check with `claude mcp get cypher`). The dashboard's `docker-run.sh` probe goes red: expected, not edited here.

Rejected: a `NOPASSWD` wrapper (a standing path from every process of the account, and it cannot create the container); native FalkorDB without a container (no docker at all, but loses the memory cap and ownership gates, library compatibility unproven; the fallback if this design's per-boot cost proves too high); rootless docker/podman (not installed, `offline-run.sh` pins the rootful socket and `name=seccomp,profile=builtin`). Per-boot cost: the Windows-side step 10 fallback only if the store is not up, one root-shell `docker run` for `falkordb-dev`, and the recurring config, ACL and refresh checklist.

## 4. Human commands, in order

**Before pasting any privileged block** (every fence headed `# --- ROOT SHELL ---`, and the same for `llm-gateway/deploy/RUNBOOK.md` step 13c, which is cited here and not edited): this note, `docs/plans/llm-gateway-hosted-ccg.md` and the RUNBOOK are working-tree files an agent can edit. Step 0 of the run is that the human commits this note (and the RUNBOOK change the coder owns) or reads from `git show <full-sha>:<path>`, because today the note is untracked and the RUNBOOK is modified, so the clean-tree rule below fails until then. Confirm they are the reviewed ones: `git status --short -- docs/plans/llm-gateway-docker-free-store.md docs/plans/llm-gateway-hosted-ccg.md llm-gateway/deploy/RUNBOOK.md` empty and `git diff HEAD --stat` of the same paths empty at a commit you made, or read the blocks from `git show <full-sha>:<path>`. Paste with bracketed paste, and first paste the block into `cat -A` in a normal shell: a `^[`, a trailing `\`/`;`, or any `M-` (non-ASCII) byte means stop. Each privileged fence holds bare commands only, starts with `cd /` (the start directory of `wsl -u root` is unverified, and every path below is absolute), and is meant to be pasted whole into the root shell: never prefix a line with a marker, which bash would run as a command with redirections.

**Root shell** = a Windows-side terminal running `wsl -d Ubuntu -u root`, with plain commands inside; `Ubuntu` must equal `$WSL_DISTRO_NAME` (read here: `Ubuntu`), and `default=mauricio` in step 8 must equal `$USER`. A wrong distro name fails closed (an error, no shell; unverified). A single docker command can instead be `wsl -d Ubuntu -u root -- /usr/bin/docker <args>`. Everything else runs in the account's normal shell, in a terminal with no agent attached. **Owner decision pending:** step 7 and the Windows-side check are optional; step 8's interop and automount blocks are the recommended default and **required** before step 9 if the group leave is to protect anything.

Steps 0 to 6 (normal shell, group still held):

```bash
# 0. Orientation (read-only)
cd ~/prg/graphmind-ai-lab
docker ps -a --format '{{.Names}}\t{{.Status}}'; git rev-parse --short HEAD
docker image inspect falkordb/falkordb:v4.18.11 --format '{{.Id}}'     # sha256:620a4bff...66525, else stop and ask

# 1. Start the store (it is Exited(255): `up` removes the exited container and runs a fresh one)
cpg/infra/ccg-falkordb.sh up
cpg/infra/ccg-falkordb.sh status          # running, 127.0.0.1:6390 only, 2 GiB cap, config not drifted

# 2. Restart policy (config change on ccg-falkordb only; re-run it after any script `down` + `up`)
docker update --restart unless-stopped ccg-falkordb
docker inspect ccg-falkordb --format '{{.HostConfig.RestartPolicy.Name}} {{.State.Status}}'   # unless-stopped running

# 3. ACL users (every empty store; rotates the four passwords; prints user names only)
cd cpg && .venv/bin/python - <<'PY'
from pathlib import Path
from ccg.store import loader as L, acl
pw = (Path.home() / ".config/ccg/falkordb-admin.pass").read_text().strip()
print(acl.create_users(L.connect("127.0.0.1", 6390, username=None, password=pw), "graphmind-ai-lab"))
PY

# 4. Full build WITH docker: the last code-unit extraction (section 3 item 3)
CCG_SYSTEM=graphmind-ai-lab .venv/bin/python -m clients.cli.main refresh
cd ..

# 5. Block A (section 5); keep the output

# 6. Save falkordb-dev, then stop it gracefully only once the save is observed (the exit deletes it)
before="$(redis-cli -p 6379 LASTSAVE)"; redis-cli -p 6379 BGSAVE
for i in $(seq 60); do [ "$(redis-cli -p 6379 LASTSAVE)" -gt "$before" ] && break; sleep 1; done
if [ "$(redis-cli -p 6379 LASTSAVE)" -gt "$before" ]; then docker stop -t 60 falkordb-dev; else echo "NOT saved: do not stop"; fi
# ccg-falkordb stays running. Stopping falkordb-dev stops falkor-chat and the cypher MCP: your call.
```

**Quiet the machine (before step 7).** End every agent session, then `ps -u "$USER" -o pid,args | grep -Ei 'claude|opencode|node|resume_' | grep -v grep` must print nothing (it prints 32 lines on this host today, the control). Interop, the docker gid and `/mnt/c` stay live in already-running processes until the shutdown, so run steps 8 and 9 back to back.

```powershell
# 6b. Windows-side persistence check, OPTIONAL (owner decision pending; not run here). In PowerShell, read only.
Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run*'
Get-ScheduledTask | Where-Object { $_.Principal.UserId -match $env:USERNAME -and $_.TaskPath -notlike '\Microsoft\*' }
Get-ChildItem "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup"
Get-Content $PROFILE.CurrentUserAllHosts, $PROFILE.AllUsersAllHosts -ErrorAction SilentlyContinue
Get-Content "$env:USERPROFILE\.wslconfig"          # no kernel=, kernelCommandLine=, or hooks
Get-NetTCPConnection -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess   # mirrored-networking residual, section 2
# Windows Terminal settings.json under %LOCALAPPDATA%\Packages\Microsoft.WindowsTerminal_*\LocalState: diff against a known copy.
# Read-only from WSL on 2026-12-21: Startup holds only desktop.ini, no PowerShell profile dir, .wslconfig has only networkingMode=mirrored, memory, swap, processors, autoMemoryReclaim, sparseVhd.
```

```bash
# --- ROOT SHELL --- step 7, OPTIONAL integrity pass for root persistence created while the group was held
cd /
find / -xdev -type f \( -perm -4000 -o -perm -2000 \) -print0 | xargs -0 dpkg -S 2>&1 | grep 'no path found'
getent passwd | awk -F: '$3==0{print $1}'
ls -la /etc/sudoers.d /etc/cron.d /var/spool/cron /usr/local/sbin /usr/local/bin /etc/systemd/system /root/.ssh
systemctl list-unit-files --state=enabled --no-pager
dpkg -V | head -50
# Expect: only root has uid 0; false positives such as /usr/bin/fusermount3 (usrmerge); dpkg -V is evidence, not proof.
```

```bash
# --- ROOT SHELL --- step 8, REQUIRED (recommended default, owner decision pending). Paste whole, then step 9 at once.
cd /
printf '[boot]\nsystemd=true\n\n[user]\ndefault=mauricio\n\n[interop]\nenabled=false\nappendWindowsPath=false\n\n[automount]\nenabled=false\n' > /etc/wsl.conf
cat /etc/wsl.conf
if grep -qx 'systemd=true' /etc/wsl.conf && grep -qx '\[interop\]' /etc/wsl.conf && grep -qx '\[automount\]' /etc/wsl.conf \
   && grep -qx 'appendWindowsPath=false' /etc/wsl.conf && [ "$(grep -cx 'enabled=false' /etc/wsl.conf)" = 2 ]; then
  echo WSLCONF-OK
  gpasswd -d mauricio docker
  getent group docker
else
  echo "WSLCONF-BAD: group NOT left, do NOT shut down"
fi
```

The group is left only inside the `WSLCONF-OK` branch (the guard also needs `appendWindowsPath=false` and exactly two `enabled=false` lines, so a wrong value is caught, not only a missing section); step 9 proceeds only if `WSLCONF-OK` printed (without `systemd=true`, `dockerd` and the restart policy do not come back) and `getent group docker` shows no member. `default=mauricio` must equal `$USER`. **Costs of automount off** (each read or grepped on 2026-12-21, so the owner decides on the real list): no `wsl.exe`, `cmd.exe`, `powershell.exe`, `explorer.exe` or `clip.exe` from WSL; no `/mnt/c`, so the symlinks `~/.aws`, `~/.azure`, `~/.docker/contexts` and `~/.docker/features.json` (all into `/mnt/c/Users/mauri/…`) dangle and AWS/Azure CLI credentials stop working from WSL (they also stop being readable by an agent); the Windows `lms.exe` (`LMS_CLI` in `falkor-chat/scripts/ensure_demo_models.sh` and `start_demo.sh`, `claude/data-scientist/lm-studio-model-notes.md`) is gone, while LM Studio's HTTP API over mirrored networking is unaffected; `llm-gateway/tests/deploy/deploylib.py:658` loses its `powershell.exe` probe (degrades); a Windows `npm`/`node.exe` reached through the interop `PATH` is gone (`claude/devops/ops-quirks.md`, `falkor-chat/AGENTS.md:155`); `claude/scripts/audit-team.sh` loses its `/mnt/c/Users` scan (degrades). The repo, `~/.local/bin/claude` and the venvs live in the WSL file system and are unaffected.

Steps 9 to 13:

```bash
# 9. Windows-side terminal (PowerShell), right after step 8:    wsl --shutdown      then reopen WSL and wait about 20 s.

# 10. Bring the store back WITHOUT the group (every boot; new session, no docker group, interop and automount off)
cd ~/prg/graphmind-ai-lab/cpg
export REDISCLI_AUTH="$(cat ~/.config/ccg/falkordb-admin.pass)"
redis-cli -h 127.0.0.1 -p 6390 PING               # PONG: the policy brought it up (if not, the next fence)
redis-cli -h 127.0.0.1 -p 6390 GRAPH.CONFIG SET TIMEOUT_MAX 10000
redis-cli -h 127.0.0.1 -p 6390 GRAPH.CONFIG SET MAX_INFO_QUERIES 0
redis-cli -h 127.0.0.1 -p 6390 GRAPH.CONFIG SET QUERY_MEM_CAPACITY 268435456
unset REDISCLI_AUTH
#    then the ACL snippet of step 3, then the refresh of step 4 (no docker, no sudo: code units come back stale-kept).
```

```bash
# --- ROOT SHELL --- step 10 fallback, only if there was no PONG (container missing: stop, this is an owner decision)
cd /
/usr/bin/docker start ccg-falkordb
```

```bash
# --- ROOT SHELL --- step 11, falkordb-dev back (only if you need the cypher MCP, falkor-chat or the coordination graph); literal docker, no repo script
cd /
/usr/bin/docker run --name falkordb-dev -p 127.0.0.1:6379:6379 -p 127.0.0.1:3000:3000 -e FALKORDB_ARGS="THREAD_COUNT 8 OMP_THREAD_COUNT 1 CACHE_SIZE 25 MAX_QUEUED_QUERIES 320 QUERY_MEM_CAPACITY 67108864 ASYNC_DELETE yes TIMEOUT 1000 RESULTSET_SIZE 10000" -v falkordb-data:/var/lib/falkordb/data --rm -d falkordb/falkordb@sha256:2496643cabd67e87fd82458383400c049324daec1fe674ba0db4c5bdaca5d25f
```

```bash
# 12. cypher MCP without docker: NORMAL terminal, repo root (the name comes before -e; the reverse fails with "missing required argument 'commandOrUrl'")
cd ~/prg/graphmind-ai-lab
claude mcp add --scope local cypher -e FALKORDB_HOST=127.0.0.1 -e FALKORDB_PORT=6379 -- "$PWD/cypher-mcp/run.sh"
claude mcp get cypher                             # the run.sh command, scope local

# 13. Block A (cd cpg first), then block B; paste both back.
```

Fallback for any root-shell fence when no Windows-side terminal is at hand (exposed, section 3 item 2): the hygiene shell with `/usr/bin/sudo -H` in front of each command of the same fence, `/usr/bin/sudo tee /etc/wsl.conf` for step 8, `/usr/bin/sudo gpasswd -d "$USER" docker`, and `/usr/bin/sudo -K` after each. Steps 3 and 10 rotate the ACL credentials; the running `ccg` MCP reads the file per call (**unverified**: restart the Claude session on an `ask` auth or `store-error`).

## 5. Proof the human pastes back

Block A (store and answer; the admin password goes through the environment only and is never printed):

```bash
cd ~/prg/graphmind-ai-lab/cpg
export REDISCLI_AUTH="$(cat ~/.config/ccg/falkordb-admin.pass)"
echo "== store"; redis-cli -h 127.0.0.1 -p 6390 DBSIZE; redis-cli -h 127.0.0.1 -p 6390 GRAPH.LIST | head -5
echo "== config"; for k in TIMEOUT_MAX MAX_INFO_QUERIES QUERY_MEM_CAPACITY; do redis-cli -h 127.0.0.1 -p 6390 GRAPH.CONFIG GET $k | tr '\n' ' '; echo; done
unset REDISCLI_AUTH
echo "== answer"; CCG_SYSTEM=graphmind-ai-lab .venv/bin/python -m clients.cli.main ask --request '{"useCase":"impact","anchor":{"kind":"contract","key":"GET /health","contractKind":"http"}}' --format json \
 | .venv/bin/python -c "import json,sys; d=json.load(sys.stdin); print(sorted(d)); print(json.dumps(d.get('staleness'))[:1200])"
echo "== raw"; CCG_SYSTEM=graphmind-ai-lab .venv/bin/python -m clients.cli.main raw --cypher 'MATCH (n:Unit) RETURN count(n)'
```

Expected config: `TIMEOUT_MAX 10000`, `MAX_INFO_QUERIES 0`, `QUERY_MEM_CAPACITY 268435456`. The `staleness` block must be read for the number of `stale-kept` and `not-mapped` units (section 3 item 3): after the leave, every code unit is `stale-kept` at step 4's commit and new ones are `not-mapped`; the answer is not evidence about current code. The `ask` anchor is the one in `cpg/README.md`; the route exists (`falkor-chat/server/tests/test_app.py:886`) but was not checked against the loaded data (the store is down), so an empty answer beside a non-zero `Unit` count is not a store failure.

Block B (the gates; a **normal** WSL shell after step 12, not an `env -i` shell, so the environment checks are real):

```bash
id -nG | tr ' ' '\n' | grep -c '^docker$'                                   # 0
getent group docker                                                         # no member
docker ps 2>&1 | head -1                                                    # permission denied ... /var/run/docker.sock
grep -lx enabled /proc/sys/fs/binfmt_misc/WSLInterop* 2>/dev/null | wc -l   # 0: no interop entry enabled
/mnt/c/Windows/System32/cmd.exe /c ver 2>&1 | head -1                       # No such file or directory (automount off); NOT a Windows version string
ls /mnt/c 2>&1 | head -1                                                    # empty or no such directory: no Windows file system
command -v wsl.exe || echo "wsl.exe: not on PATH"                           # not on PATH
echo "WSL_INTEROP=${WSL_INTEROP:-unset}"                                    # unset
sudo -n true 2>&1 | head -1                                                 # a password is required
command -v claude                                                           # /home/mauricio/.local/bin/claude (normal shell)
cd ~/prg/graphmind-ai-lab && git status --short cpg | head -3
find cpg/.ccg-work ~/.config/ccg ~/.local/state/ccg \( ! -user "$USER" -o ! -group "$(id -gn)" \) | head -3    # empty
```

```bash
# --- ROOT SHELL --- block B, the store container's definition (dockerd restarts it as root at every boot)
cd /
/usr/bin/docker inspect ccg-falkordb --format '{{.State.Status}} {{.HostConfig.RestartPolicy.Name}} {{.HostConfig.Memory}} priv={{.HostConfig.Privileged}} cap={{.HostConfig.CapAdd}} pid={{.HostConfig.PidMode}} net={{.HostConfig.NetworkMode}} mounts={{range .Mounts}}{{.Source}}:{{.RW}} {{end}} image={{.Image}}'
# Pinned values (image ID, conf path under /home/mauricio): a difference is a pin change, not necessarily drift. Expect: running unless-stopped 2147483648 priv=false cap=[] pid= net=bridge mounts=/home/mauricio/.config/ccg/ccg-falkordb.redis.conf:false image=sha256:620a4bff...66525
```

Controls read today in a normal shell (so each line is a real probe, not vacuous): interop entries enabled `1`; `cmd.exe /c ver` runs and prints a Windows banner (interop on); `wsl.exe` resolves to `/mnt/c/Windows/system32/wsl.exe`; `WSL_INTEROP` is `/run/WSL/…_interop`; `id -nG` still lists `docker`; `id -un -g` errors where `sh -c 'id -un; id -gn'` prints two names; the path `/nonexistent/mnt/c/Windows/System32/cmd.exe` gives the same "No such file or directory" text expected after automount is off. The `env -i` shell was dropped for these lines because there `command -v wsl.exe` and `WSL_INTEROP` read as passing with interop still on. Pass reads: block A non-empty, config as expected; block B as annotated. Anything else is a finding to bring back, not to patch around.

## 6. Open points

- **Owner decisions pending:** interop off (recommended default, required); `[automount]` off (recommended default, required, or the residual text of section 2 in 13c); `timestamp_timeout=0` (fallback route only); the step 7 integrity pass; whether `falkordb-dev` stays on `127.0.0.1`; checking what the Windows side listens on.
- **Unverified live:** the docker-less refresh ends with code units `stale-kept` and a loaded store rather than an aborted refresh (block A after step 10 proves it); the `wsl -d Ubuntu -u root` forms; a missing `ccg-falkordb` after boot is unsupported without the group.
- Follow-ups for `devops`, not done: `--restart unless-stopped` plus a docker-free config re-apply verb in `cpg/infra/ccg-falkordb.sh` (with its stubbed-docker test, `cpg/infra/tests/test-ccg-falkordb.sh`); `falkordb-dev` without `--rm`; the dashboard MCP probe's pinned `docker-run.sh`.
- Hosted-ccg §6 step 3's gate test (runbook step 0) checks sockets and `/etc/group`, not interop or `/mnt/c`: block B's lines are the additional assertion.

2026-12-21: pass 3: privileged fences without markers plus wsl.conf assertion, automount cost list, reviewed-text and quiet-machine steps, Windows-side check, fuller container inspect. Pass 2: Windows-side root terminal as default privileged route, automount required, real interop probes, falkordb-dev consumers and digest pin, recurring config re-apply, stale-kept limits.
