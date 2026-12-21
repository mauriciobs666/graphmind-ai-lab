# Review: llm-gateway-docker-free-store (devops draft)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0046

**Scope.** `docs/plans/llm-gateway-docker-free-store.md` (draft, 2026-12-21) against `cpg/infra/ccg-falkordb.sh`, `cypher-mcp/docker-run.sh`, `cypher-mcp/run.sh`, `.mcp.json`, `falkor-chat/scripts/start_falkordb.sh`, `cpg/ccg/build.py`, `cpg/ccg/overlay.py`, `cpg/ccg/store/acl.py`, `cpg/clients/cli/main.py`, `llm-gateway/deploy/RUNBOOK.md`, hosted-ccg §6. Static plus harmless local probes. No sudo, no containers, no group change. Root `REVIEW.md` was read.

**Verdict: needs changes.** One command in the proof fails as written, one setup command fails as written, the restart-policy path silently drops the store's memory/timeout config with nothing in the proof to notice, and the "agent cannot reach docker" end state overclaims (WSL interop; agent-editable scripts run with the docker gid).

CPG: considered, not relevant — shell/ops plan over config and scripts; ccg unavailable: store-error.

## Findings

### 1. Blocker (proof): `id -un -g` errors, so block B cannot print the expected line
`id -un -g` exits 1 with `id: cannot print "only" of more than one choice` (ran it here). Plan line 125 (block B) is the one-command-form check (`sudo -u "$USER" -g docker id -un -g` → `mauricio docker`). It would produce an error, not the expected output, so the paste-back would look like a failed gate. Fix: `sudo -u "$USER" -g docker sh -c 'id -un; id -gn'`. Verified by running; the sudo wrapping itself was not run.

### 2. Major (step 12 fails as written)
`claude mcp add --scope local -e A=1 -e B=2 cypher -- "$PWD/…"`: `-e/--env <env...>` is variadic and swallows `cypher`. Reproduced with a scratch `HOME`: `error: missing required argument 'commandOrUrl'`. The same command with the name first (`claude mcp add --scope local cypher -e A=1 -e B=2 -- /x/run.sh`) succeeds (matches the `--help` example). Fix: name first. It fails safe (nothing is added), but then step 12's `mcp get` shows the docker entry and the MCP session still dies without docker. Local-scope-outranks-project precedence is the documented Claude Code order; I did not check it against a live `claude mcp get` (the plan correctly says to verify). Also note local scope is keyed by project path: run it from the repo root, in the directory Claude Code is opened in (the step's `$PWD` is the repo root only after step 9's `cd ..`).

### 3. Major (restart-policy path loses the store's runtime config; the proof cannot see it)
`ccg-falkordb.sh` sets `TIMEOUT_MAX`, `MAX_INFO_QUERIES`, `QUERY_MEM_CAPACITY` with `GRAPH.CONFIG SET` at runtime, only in `up` on a container it just started (`apply_module_config`, lines 271-278; header: "An instance restarted behind this script's back loses them, and `status` reports that as drift"). A dockerd restart-policy start is exactly that. After step 9 the store runs without the 256 MiB per-query cap (`QUERY_MEM_CAPACITY`, the only bound on `raw_query` memory, documented in the script) and with default `TIMEOUT_MAX`. Step 9 never runs `status` (it needs docker) and block A/B check neither, so the end state is reported green while drifted. `up` on a running drifted container dies and tells you to `down --force` + `up`, which needs the docker form and drops the restart policy again.
Fix: in step 9, after the restart and before the ACL snippet, apply the three values over TCP with the admin password via `REDISCLI_AUTH` (no docker): `GRAPH.CONFIG SET TIMEOUT_MAX 10000`, `MAX_INFO_QUERIES 0`, `QUERY_MEM_CAPACITY 268435456`, and add the three `GRAPH.CONFIG GET` lines to block A. Only then does "passes" mean the same instance as step 1. (Whether `TIMEOUT_MAX` 0 breaks the loader: `loader.py:441` treats 0 as "no timeout", so loads work; the memory cap is the real loss.) Also: `acl.create_users` returns user names only, never passwords (`acl.py:235-270`), so step 3 prints no secret — checked.

### 4. Major (end state overclaims: the agent can still reach docker)
(a) **WSL interop.** `/etc/wsl.conf` has no `[interop]` override; `wsl.exe` is on PATH (`/mnt/c/Windows/system32/wsl.exe`) and `WSLInterop-late` is enabled. From inside WSL, `wsl.exe -u root -- <cmd>` runs as root with no password (standard WSL behaviour; not executed here). So leaving the group and requiring a sudo password does not bar an agent running as the account; "An agent holds no password and cannot pass this gate" (plan line 29) is false on this host. Neither the plan, the runbook step-0 text, nor the in-WSL docker gate test covers it. Fix: either add `[interop] enabled=false` and `appendWindowsPath=false` to `/etc/wsl.conf` (effective after `wsl --shutdown`; costs `explorer.exe`/`clip.exe` use from WSL), or state the end state as "barred from the docker socket, not from root via interop" and carry that into hosted-ccg §6 as a residual. This affects the key-protection claim of hosted-ccg step 13c, so it is for the owner to decide; I did not run `wsl.exe`.
(b) **Agent-writable code run with the docker gid.** The sanctioned forms `sudo -u "$USER" -g docker cpg/infra/ccg-falkordb.sh …`, `…start_falkordb.sh --detach`, and `…-g docker env … .venv/bin/python -m clients.cli.main refresh` execute repo files and the venv that the same-uid agent can edit. An agent that edits one of them (a `-v /:/host` in a `docker run`) turns the human's next one-password run into root. Fix: before each sudo-g run, `git status --short` and `git diff` on those scripts and `cpg/ccg`, `cpg/clients` must be clean and match a known commit (add it to the step text), and keep the venv out of that form where possible (step 11 needs it: say so).
(c) A same-uid agent can also shadow `sudo` via `~/.bashrc`/PATH to capture the password; the plan's `sudo -k`/per-terminal ticket advice does not address that. Mention as residual.

### 5. Minor
- Step 9, line 87: `sudo -u "$USER" -g docker cpg/infra/ccg-falkordb.sh up` is run from `cpg/` (the step `cd`s to `…/cpg`), so the path is wrong; it should be `infra/ccg-falkordb.sh`.
- Step 6: `docker stop falkordb-dev` has the default 10 s grace; a larger dataset can be SIGKILLed mid-save and, with AutoRemove, nothing remains to inspect. Use `docker stop -t 60` and require `LASTSAVE` to have advanced before it (the plan does BGSAVE+LASTSAVE already; make the check a gate, not a read). The group leave itself only happens after step 4 and the BGSAVE: order is correct, and `falkordb-data` is a volume so `--rm` removes the container, not the data (matches `start_falkordb.sh`).
- Block B's `find … ! -user "$USER"` does not catch files created under `-g docker` (group `docker`, same uid). Add `! -group "$USER"`.
- Block A's `ask` anchor (`contract`/`GET /health`/`http`) is not checked against the request schema or the loaded data; run it once before handing it out, since an empty answer reads as a failure of the store.
- Step 1's "Exited (255)" container: `cmd_up` removes a non-running owned container and recreates it (`ccg-falkordb.sh:333-338`), as claimed.

## Facts checked
- `preflight` calls `docker info` (`ccg-falkordb.sh:173`); `up`, `down`, `status` call it first. True. `docker-run.sh` does the same and fails with a fallback hint to `run.sh`. True; `run.sh` needs only `.venv` (present for cypher-mcp per the plan; I checked `cpg/.venv` only).
- `docker.sock` is `srw-rw---- root docker`; the account is in `docker`, `sudo`; systemd is enabled (`wsl.conf`, `systemctl is-enabled docker`). Restart policy `unless-stopped` surviving `wsl --shutdown` with dockerd as a systemd service is standard Docker behaviour, not run here (no container touched). The container's conf bind-mount comes from `~/.config/ccg/ccg-falkordb.redis.conf`, which exists.
- `sudo -u "$USER" -g docker`: the `-g` form needs a sudoers rule allowing the target group. `/etc/sudoers.d` holds only `README`, so it relies on the main `/etc/sudoers` (`%sudo ALL=(ALL:ALL)` on Debian/Ubuntu); I could not read `/etc/sudoers` without root, so this is **unverified**; block B's line would be the first proof of it (once fixed per finding 1).
- Stale-kept: `build.py:143` maps `RuntimeRefused` and anything unlisted to `extract:failed`; `overlay.py:163-171` falls back to the last good live bundle and labels it `STALE_KEPT`. Also, unchanged unit trees are `reuse`d and need no extractor at all. The refresh-without-docker outcome is plausible but not run: the plan labels it unverified, correctly.
- `falkordb-dev`: `start_falkordb.sh --detach` uses `--rm`, no restart policy, volume `falkordb-data`. True.

## What's solid
- Group leave placed after the store is built, bundles captured and `falkordb-dev` saved; nothing in the sequence deletes a volume or the ccg bundles; step 8 restart is the only data-losing event and the plan states the ccg store is rebuilt by design (D7).
- Block A keeps the admin password in `REDISCLI_AUTH` via an assignment prefix, never argv; `create_users` returns names only.
- Option S and rootless docker are rejected with reasons grounded in the scripts; honest "unverified" markers.

## Open questions
1. Is WSL interop to be disabled (finding 4a), or accepted as a documented residual for hosted-ccg §6 / runbook step 0? This decides whether "docker-free" delivers the AC-5 protection at all.
2. Should the restart policy and runtime config (finding 3) be moved into `ccg-falkordb.sh` (`--restart unless-stopped` in `run_container` plus a `reapply-config` verb that needs no docker)? Plan already lists the first as a follow-up.

## Pass 2 (2026-12-21, revised plan)

**Verdict: approve with suggestions on the command set; NOT approvable as a security claim until the two conditions at the end hold.** Executed read-only, each with a control: `id -un -g` errors (rc 1) vs `sh -c 'id -un; id -gn'` prints both names; `claude mcp add --scope local NAME -e .. -e .. -- cmd` parses and adds (scratch `HOME`; reversed order was the pass-1 failure control); `bash -n` of the step 6/7 lines passes, a deliberately broken file fails; `find … \( ! -user .. -o ! -group .. \)` is empty on the real paths and lists `/etc` as control; `env -i … bash --norc --noprofile` resolves only `/usr/bin/sudo` (a shell with a `sudo()` function shows `sudo is a function` as control); `falkordb-dev` `CONFIG GET save` answers with no password (claim confirmed); `/usr/bin/docker`, `/usr/bin/redis-cli` exist; the plan's `FALKORDB_ARGS` equals `THREAD_COUNT 8` + `falkor-chat/config/falkordb.env` module args.

### Dispositions
- F1 `id -un -g`: fixed (block B no longer uses it; control values stated). Not re-run under sudo.
- F2 `mcp add` order: fixed, verified above.
- F3 runtime config lost on policy restart: fixed (step 10 three `GRAPH.CONFIG SET` over TCP; block A reads them back). Consistent with the M-rule: no docker needed.
- F4a interop: fixed in design (step 8 `[interop] enabled=false`, `appendWindowsPath=false`, block B asserts). Residual below.
- F4b agent-writable code under sudo: fixed by the M-rule (literal `/usr/bin/sudo -H /usr/bin/docker …`, nothing else). F4c shadowed `sudo`: partly mitigated, see N1.
- Minors (wrong relative path, `stop -t 60` + observed save, `! -group`): fixed. `ask` anchor: now documented as unchecked; acceptable.

### Judgement: rejecting `sudo -g docker` hygiene — correct
`-g docker` makes the child hold docker access for its whole run, and what it runs (repo scripts, `cpg/ccg`, venv) is same-uid-writable; a clean-`git diff` check cannot attest the venv/extractors. Literal `sudo -H docker <args>` has no agent-writable code in the privileged path, creates no files (no ownership drift) and reads root's docker config. The price (no code-unit re-extraction after the leave; stale-kept) is stated and consistent with steps 4/10. No contradiction found between the M-rule and steps 4/10: the build runs before the leave in the group, the post-leave rebuild and config re-apply need no docker. `ccg-falkordb.sh` is never run after the leave, so the stale `status`/`up` drift checks are simply unavailable; block A's config lines replace them.

### New findings
**N1 Major — the sudo hygiene does not hold against a same-uid process on this host.** `/proc/sys/kernel/yama/ptrace_scope` does not exist (no Yama), and the runbook's own positive control says `PTRACE_SEIZE` of an own-uid process works (`RUNBOOK.md:21`). A same-uid agent can therefore attach to the human's hygiene shell or `sudo` and read the typed password or inject commands; `--norc`/full path/`sudo -K` do not stop that (they stop PATH/rc shadowing only). Section 2(a) says "narrow but not impossible", which understates it. Fix: make the Windows-side `wsl -u root` terminal the primary route for every privileged step (it needs no sudo password, so nothing for a same-uid process to capture; steps 7, 8, 11 and the two `docker start` fallbacks run there as plain `docker …`), and demote the in-WSL sudo shell to fallback with the ptrace caveat stated. Not tested by an actual ptrace (read-only brief); the claim rests on the missing Yama file plus the runbook control.
**N2 Major — interop-off without automount-off leaves a path to Windows root that the plan assigns only to "owner decision pending".** With `/mnt/c` writable, a same-uid agent can drop a file into a Windows Startup folder or similar; the Windows user is root over WSL (section 2(c) says so). Hosted-ccg §6 may then not say "no interop root path" in the sense of AC-5 without that residual. Either make `[automount] enabled=false` part of the required step 8, or require the hosted-ccg §6/runbook text to record `/mnt/c` write as an accepted residual. A decision is needed, not a default left open.
**N3 Minor** — Block A says "run from `cpg/`" but step 12 leaves the cwd at the repo root before step 13; add `cd cpg`. Step 12 runs `claude` (`~/.local/bin`), which is not on the hygiene shell's PATH (`/usr/sbin:/usr/bin:/sbin:/bin`): say step 12 runs in a normal terminal, and block B (hygiene shell) therefore ends with no `claude`. Block B's interop lines read the hygiene shell's env, so `WSL_INTEROP=unset` is true by `env -i` even with interop on; the binfmt and `wsl.exe` lines are the real checks, make `WSL_INTEROP` a normal-shell check.
**N4 Minor** — `falkordb-dev` moves from `0.0.0.0` to `127.0.0.1` only; anything that reaches it as `host.docker.internal` or by LAN (the old `cypher-mcp/docker-run.sh` path, mirrored-network clients on other devices) breaks silently. Name which consumers were checked. The dashboard probe already goes red, as noted.

### Stopping condition (what makes this note approvable)
1. **N1 resolved**: the privileged steps (7, 8, 11, the fallbacks) are specified for the Windows-side root terminal first, with the in-WSL sudo shell marked as exposed to a same-uid ptrace, or the plan shows a measured control that same-uid attach to the hygiene shell fails on this kernel.
2. **N2 resolved**: `[automount]` is either in the required step 8 or recorded as an accepted residual in hosted-ccg §6 step 3 text, with the owner's name on it.
Then N3/N4 as edits. A re-check should find: `grep -n 'sudo' ` shows only `/usr/bin/sudo -H /usr/bin/docker`/`tee`/`gpasswd`/`find`/read-only forms (no repo script, no `-g docker`); block B passes on the host after the run (human paste-back); the docker-less refresh outcome (stale-kept, not aborted) stays unverified until that paste-back.

## Pass 3 (2026-12-21, revision 2)

**Verdict: needs changes (one command-safety finding, P3-1); everything else approve-with-suggestions.** Against my Pass 2 stopping condition: condition 1 (N1) and 2 (N2) are met in the text; P3-1 is new and must be fixed before a human pastes the block.

Executed read-only, each with a control: `bash -n` of steps 0-12 (with `W> ` stripped) and of block B passes, a planted unterminated backtick fails; `grep` of the plan: no `-g docker`, no repo script and no venv under any privileged line (the only `sudo` uses are the fallback paragraph, `sudo -n true` in block B, and a comment); `$WSL_DISTRO_NAME` is `Ubuntu`, matching `wsl -d Ubuntu`; `docker image inspect falkordb/falkordb:v4.18.11` returns ID `sha256:620a4bff…66525` and RepoDigest `…@sha256:2496643c…5d25f`, so the step 11 digest pin and step 0's check match the local image; no leftover probe file in `/mnt/c/Users/Public`; the module args in step 11 equal `falkor-chat/config/falkordb.env`.

### Dispositions (Pass 2)
- N1 (sudo hygiene vs same-uid ptrace): fixed. Default is `wsl -d Ubuntu -u root` from Windows; every privileged step (7, 8, 10 fallback, 11, block B inspect) has a `W>` form; in-WSL sudo is an exposed fallback. The `wsl -u root` forms are unexecuted (stated); the "uid 0 is not ptraceable by uid 1000" reasoning is standard. Steps 0-6 run as the account while still in the group, by design.
- N2 (automount): fixed. `[automount] enabled=false` is in the required step 8, with the declined-residual text for hosted-ccg 13c.
- N3 (cwd, PATH, WSL_INTEROP under `env -i`): fixed. Block B runs in a normal shell; `cd cpg` in block A; step 12 in a normal terminal.
- N4 (falkordb-dev consumers): fixed; consumers listed, LAN named as unchecked; digest pin added.

### New findings
**P3-1 Major — pasting the `W>` markers literally truncates `/etc/wsl.conf`.** In bash `W> printf '…' > /etc/wsl.conf` parses as command `W` with stdout redirected: `W` is not found, but the redirections are still performed. Reproduced in scratch: `bash -c "W> printf '[boot]' > out"` prints `W: command not found`, leaves `out` at 0 bytes and creates a file named `printf`. In the root shell this empties `/etc/wsl.conf` (loses `systemd=true`, so `dockerd` and the restart policy do not come up after step 9) and then `gpasswd` still runs. Other `W>` lines create junk files (`find`, `docker`, `getent`) in root's cwd. Fix: do not use `W>` as an inline prefix inside the runnable fence. Put each privileged step in its own fence headed by a comment line (`# --- root shell ---`) with bare commands, or use a prefix that is a comment (`#W `) plus a note; and make step 8 end with `cat /etc/wsl.conf` and an explicit "must show `systemd=true`, `[interop]` and `[automount]`" assertion before step 9.
**P3-2 Minor — the automount-off cost list is incomplete.** `~/.aws`, `~/.azure`, `~/.docker/contexts` and `~/.docker/features.json` are symlinks into `/mnt/c/Users/mauri/…` (checked with `ls -l`); with automount off they dangle, so AWS/Azure CLI credentials stop working from WSL (also a benefit: the agent can no longer read them). `LMS_CLI=…lms.exe` in `falkor-chat/scripts/ensure_demo_models.sh` and `start_demo.sh` and `llm-gateway/tests/deploy/deploylib.py:656` (degrades to None) also depend on interop/`/mnt/c`. Add these to step 8's "Costs" line so the owner decides with the real list.
**P3-3 Minor** — the `-d Ubuntu` string is hard-coded; say "`$WSL_DISTRO_NAME`, `Ubuntu` here" in step 8's note so a renamed distro does not silently target another one. `default=mauricio` is likewise hard-coded in the printf (acceptable, but must match `$USER`).

### On the author's treatment of security's `-g docker` hygiene
Still correct, and now stronger: with the privileged shell as uid 0 launched from Windows, nothing the agent can edit is executed with elevated rights, and the only same-uid agent-writable inputs (`~/.config/ccg` admin password is account-readable by design) stay in unprivileged steps.

### Stopping condition (current)
Approve once: (1) P3-1 is fixed and step 8 has the explicit `/etc/wsl.conf` content assertion; (2) P3-2 costs are listed (so the owner decision on automount is informed). P3-3 and the unexecuted `wsl -u root` forms are suggestions. The human's paste-back of blocks A and B remains the proof of the end state; the docker-less refresh outcome stays unverified until then.

## Pass 4 (2026-12-21, revision 3)

**Verdict: approve with suggestions.** My Pass 3 stopping condition is met: (1) P3-1 fixed and step 8 has the content assertion; (2) the cost list is present and, checked claim by claim, true. The residual items below are suggestions; the human's paste-back of blocks A/B remains the end-state proof and the docker-less refresh outcome stays unverified until then.

Executed: extracted all 10 bash fences from the plan and ran `bash -n` on each (all pass; a planted unterminated backtick fails as control). The 5 `ROOT SHELL` fences each start `cd /` and contain no `W>` marker, `sudo`, `-g docker`, `.venv` or `cpg/infra` line. Step 8's guard, run on scratch copies of the generated conf: full conf prints `WSLCONF-OK`; the same conf with `systemd=true` deleted prints `WSLCONF-BAD`; today's `/etc/wsl.conf` (no interop/automount sections) prints `WSLCONF-BAD`. The `ps` "32 lines" control reproduces (32). The inspect-line fields (`Privileged`, `CapAdd`, `PidMode`, `NetworkMode`, `Mounts`) exist; the conf bind-mount source file exists.

### Dispositions
- P3-1 (literal `W>` truncating `/etc/wsl.conf`): fixed (marker-free `ROOT SHELL` fences with bare commands, explicit "never prefix a line with a marker", `WSLCONF-OK` guard verified with a failing control).
- P3-2 (cost list): fixed and verified: the four `~/.aws`, `~/.azure`, `~/.docker/{contexts,features.json}` symlinks into `/mnt/c/Users/mauri/…` (`ls -l`); `LMS_CLI`/`lms.exe` in `ensure_demo_models.sh`; `claude/devops/ops-quirks.md:124` (Windows `npm`); `falkor-chat/AGENTS.md:155` (Windows `node.exe`); `claude/scripts/audit-team.sh:289` scans `/mnt/c/Users`; `deploylib.py:658` degrades. One citation is off: "the `model-bench` LM Studio notes" are `claude/data-scientist/lm-studio-model-notes.md:160-164`; `model-bench/modelbench/lmstudio.py` does contain `lms.exe` once, so the reference is acceptable but imprecise (nit).
- P3-3 (hard-coded distro/user): fixed (line 48: `Ubuntu` must equal `$WSL_DISTRO_NAME`, `default=mauricio` must equal `$USER`).

### New findings (all minor)
- **P4-1** — Step 8's fence runs `gpasswd -d` unconditionally after the `WSLCONF-OK/BAD` echo; on `WSLCONF-BAD` the group is already left while the text only says "do not shut down". Harmless to data, but the safe order is `&&`-chaining the leave behind the guard, or moving the `gpasswd` into its own fence after the OK. Also the guard only matches section headers and `systemd=true`: add `grep -qx 'appendWindowsPath=false'` and `[ "$(grep -cx 'enabled=false' /etc/wsl.conf)" = 2 ]`, so a wrong value (not just a missing section) is caught.
- **P4-2** — The new "before pasting" rule (line 46) requires `git status --short` empty for the plan, hosted-ccg and RUNBOOK. Today the plan is untracked (`??`) and `llm-gateway/deploy/RUNBOOK.md` is modified (`M`), so the rule fails until those are committed at a reviewed sha; say that the human commits (or reads `git show <sha>:<path>`) as step 0 of the run, not as an assumption.
- **P4-3** — Block B's expected-output line hard-codes `image=sha256:620a4bff...66525` and a conf-mount path under `/home/mauricio`; correct today, noted so a changed pin is not misread as drift.

### Remaining unverified (stated by the author, concurred)
The `wsl -d Ubuntu -u root` forms (not executed: they are the privileged route); the docker-less refresh yielding `stale-kept` rather than aborting; Windows-side residuals (step 6b is optional and read-only).
