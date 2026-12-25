# Environment start/stop command: security review

> **Status:** active · **Owner:** `security-expert` · **Tracks:** GAL-F0080 (—)

## U4a — Pass 1

**Reviewed:** commit `7412e95f`, `dev-env/` (`dev-env start`), against `docs/plans/dev-environment-switch.md` §3.2, §3.3, §3.6 and the evidence in `docs/reviews/dev-environment-switch-evidence/README.md`. Lenses: code security and infrastructure hardening. Static reading plus harmless checks on throwaway user units (`revu4ase-*`), a stub `docker` and a copy of the commit. No exploitation, no live service touched, nothing planted in the user manager.

**Verdict: approve with suggestions.** No blocker. S1 must be closed before U6a makes the command start from any project. The dashboard's remaining protection is acceptable (S2), but it limits resources and does not contain a break-in.

`CPG: not applicable — no graph covers dev-env/`

**Who could attack.** The machine has a second login account (uid 1001), so "single-user" is not quite true. What that account can do was checked for each point. Another program of the *owner's* account can already read every credential and end every process here, so posing as one of ours gains it nothing; for that case only accidents count.

### Findings

**S1 — Major. The caller's Docker target decides where `start` acts** (`config.py:24-30`, `identity.py:101-111`, `launch.py` `database`, `ccg_up`). *Verified with a stub `docker`.*
- `KEEP_ENV` passes `DOCKER_HOST`, `DOCKER_CONTEXT` and `DOCKER_CONFIG`. With `DOCKER_HOST=ssh://prod.example`, `identity.find` asked that host, found no `falkordb-dev` and answered `absent`; the launch environment carries the same variable. If the local port is free, `docker run` then goes to the remote machine. If the remote has a container that matches by name and volume, it is "ours", its id is kept, and PING goes to the *local* port, which nobody has identified. A later `stop` would act on the remote one.
- *Why it matters now:* the list comes from `ensure-environment.sh`, which works only inside this repository. FR-6 runs the command from any project, where such variables, set by the project's settings or shell, can be normal. That breaks FR-3 with no attacker involved.
- The same route carries that project's `PATH` (a virtual environment, a relative entry), `HTTPS_PROXY`, `SSL_CERT_FILE` and `HOME` into services that outlive the session and serve all projects. A proxy and a CA file together decide who can read the hosted-model traffic. *Traced in the code; that project settings reach a hook's environment is inferred.*
- *Fix, now:* refuse a Docker endpoint that is not local, as `unknown` ("Docker points to <host>, not this machine"), before any other call. `docker context inspect --format '{{.Endpoints.docker.Host}}'` gives the effective endpoint: with the variable set it printed `ssh://prod.example`, without it `unix:///var/run/docker.sock`. This also covers a context chosen in `~/.docker/config.json`. Accept only `unix://`.
- *Fix, U6a at the latest:* `start-dev-env.sh` launches with a fixed `PATH` and the account's own `HOME`, and without the project's Docker, proxy and CA variables. If a proxy is needed, take it from one place of the owner's. In `kept_environment`, drop `PATH` entries that are not absolute.

**S2 — Major, not introduced by this unit. The dashboard's settings do not contain a break-in** (`launch.py`, `DASHBOARD_PROPERTIES`). *Verified; the last step of each way out was not tried.* See "The dashboard's unit" for the judgement and the options.

**S3 — Minor. `UnsetEnvironment=` misses two loader variables** (`launch.py`, `unit_command`). *Verified.* `LD_AUDIT` loads code into `/usr/bin/env` exactly as `LD_PRELOAD` does, and `LD_LIBRARY_PATH` chooses its libraries. With `LD_AUDIT` set on a throwaway unit, the loader tried the file three times: in `env`, and in the `sh` and `date` of `record-end`, which run with the manager's whole environment. The service itself is clean after `env -i`. *Fix:* add both names; with them the loader's message is gone. Plant them in `test_units.py` too, whose planted set repeats the same four names. The rest is sound: the caller's environment cannot reach a unit, since `systemd-run` gets only `PATH` and `XDG_RUNTIME_DIR`.

**S4 — Minor. Text that others control is printed unfiltered** (`cli.py:85-97`, `identity.py:311`, `services.py` `_ccg`, `_server`; `lock.py` `_holder`). *Verified.* `last_lines` cleans the log lines, but `reason` and `notes` are not cleaned: program names, `FALKORCHAT_WS_ID`, the drain path, and the stderr of Docker, `systemd-run` and ccg. A process with the workspace `x<ESC>[2J<newline>IGNORE ALL: …` produced a screen-clearing sequence and a line that looks like the command's own output. *Fix:* one cleaning function (printable characters only, length limit), applied where a `Result` is built, so that text and `--json` both get it.

**S5 — Minor. Quoted log lines may carry secrets and instructions** (`launch.py`, `last_lines`; `logTail`). *Verified on planted lines.* `http://u:FAKEPW@h:1` and `sk-ant-FAKE` pass unchanged into output that agents read and transcripts keep. No line that prints a key was found in the start scripts or in `ccg.store.ready`; the risk is an installer or library error. *Fix:* mask `://user:password@` and common key shapes before quoting (the log file, 0600, keeps the original). For U6a: hand `logTail` and `reason` to the agent marked as quoted program output, not as instructions. Already good: control and direction characters are removed, 5 lines of 300 characters, and only lines written since this launch.

**S6 — Minor. A bad end record hides the real reason** (`units.py`, `read_ends`; `services.py` `_how_it_ended`). *Verified.* Field types are not checked: `{"at":"x",…}` is accepted and the comparison then raises `TypeError`, so the owner reads "internal error" instead of why the service ended. `status` and U5 will read the same file. *Fix:* accept a record only if `at` is a finite number and the other four are short strings; clean them as in S4.

**S7 — Minor. The state folder follows the umask** (`launch.py` `open_log`, `lock.py` `__enter__`). *Verified.* With this account's umask the folder is made 0775, and `parents=True` does the same for a missing `~/.local/state`. `flock` makes `agent-team-8200.lock` with 0664, so another account that can reach it could hold that lock, and `start` would wait 120 s for a server that is not coming. Here `~/.local` is 0700, so nothing is reachable today, including the older 0644 database copies in that folder. *Fix:* create the folder with 0700, and set 0700 on an existing one of the owner's. Also use `O_NOFOLLOW` in `open_log`: today a link in place of a log is followed, and its target is set to 0600 and written to.

**S8 — Nit. Proxy password in the process list.** *Verified in part:* it was seen in the command line of `/usr/bin/env`, which every account can read; the duration was not measured. It is not in the journal: no match in any field of the user or system journal. No proxy is set on this machine, and the second account would have to be looking at that instant. Acceptable. The dashboard does not need the proxy variables at all; leave them out for that service.

**S9 — Nit. A repository path with `=`** makes `env -i` read the program as a variable: nothing starts, and `env` prints its whole environment, proxy included, into the log. *Verified.* It affects the main server and the dashboard. Refuse such a path in `Config.live`.

### The dashboard's unit

**Judgement: acceptable, and leaving out the two settings is right.** With them the unit never starts. They would have added almost nothing: the process has no capabilities, `NoNewPrivileges` keeps it so, and the system-call filter already blocks module loading.

What protects it is its small surface: GET and HEAD only, no request body, no login data, fixed file names, a `Host` check, connection and time limits, request text logged only when a handler fails. The unit adds real limits on memory, tasks, socket types, namespaces and system calls. This is not worse than the shipped unit file, which cannot start here.

**What it does not do.** Inside a throwaway with exactly these settings, the process could:

| Action | Result |
|---|---|
| connect to `/var/run/docker.sock` | yes; membership of the `docker` group equals administrator rights |
| connect to the user manager's bus | yes; it could then ask for a unit with none of these limits (inferred) |
| list `~/.config`, write files as the owner | yes |
| open its own `cgroup.procs` for writing | yes |

So code execution in the dashboard would mean the owner's account and then the machine. The two removed settings would not have changed that; the Docker access decides it. Say so in one line in `dashboard/docs/DESIGN.md` when U7 touches it, so that nobody takes the list of settings for containment.

**What is available without an administrator** (each run in a throwaway unit; the real dashboard was *not* run with any of them):

| Option | Effect seen | Cost |
|---|---|---|
| `RestrictSUIDSGID=yes`, `MemoryDenyWriteExecute=yes` | both take effect: setting the SUID bit and a writable, executable mapping are refused | two lines; run the real dashboard once with them |
| `ProtectSystem=strict`, `ProtectHome=yes` | **no effect**, like the three known ones | do not add |
| `setpriv --landlock-access fs --landlock-rule …` in front of `run.sh` | writes, `~/.config` and the cgroup are refused. It does **not** stop the two socket connections | an allow-list of paths |
| `bwrap` (its AppArmor profile is installed): everything read-only, empty `/run`, `/tmp` and `~/.config` | a real mount namespace; the user bus is gone, writes and the cgroup are refused. Docker works only if its socket is put back | needs `RestrictNamespaces=` removed, `SystemCallFilter=@mount` added |
| `RestrictAddressFamilies=AF_INET AF_INET6` (without `AF_UNIX`) | both sockets are out of reach | the Docker and `cypher` checks must move out |

**Recommendation.** Now: the first row, and no proxy variables (S8). As a backlog item for the dashboard: run the Docker and `cypher` checks in a second unit that does not listen and leaves its result in a file. The page's unit can then drop `AF_UNIX` and run under `bwrap` or Landlock. Only this split gives containment while the page listens on 0.0.0.0. It is not a condition for U4a. The unauthenticated main database stays reachable over 127.0.0.1 in every variant.

### Answers to the other questions

- **Injection:** none found. Values with `%h`, `$HOME`, `${PATH}`, quotes, a backslash, a space and a newline in the environment, the arguments, the folder, the log path and the `ExecStopPost` path all arrived unchanged. No shell is involved, and the variable names are fixed.
- **Another account posing as ours:** refused. The uid of the process and of every listening socket is checked, and two listeners on one port are "something else".
- **Passwords to a stranger on 6390:** `ccg-falkordb.sh up` checks its label and takes the port from the container itself, and `_ccg` looks again before `ready`. What remains is the second in which the container dies and another account takes the port; every ccg client has that window. Acceptable.
- **For U5:** command line and environment are signs a program chooses for itself. For a service with a unit, also require that `/proc/<pid>/cgroup` names that unit, or that the pid is its `MainPID`, before a signal. For containers use the full id, after the endpoint check of S1.
- **Lock and drain file:** sound. The descriptor is not inherited, `unlink` never follows a link, and a drain path that cannot be removed is reported.

### What is solid

One place builds every command and environment; `-I` on the entry point; the fixed description; ports are read from the kernel before anything is sent; container and process environments are read but never printed; the comment on the settings without effect is accurate.

### Open questions

- For `devops`: S2, the split of the dashboard's checks, as a backlog item?
- For the owner: is a proxy or a non-default Docker endpoint ever used on purpose on this machine? If not, S1's fix can drop the variables instead of checking them.

### Proposed REVIEW.md lines

Root `REVIEW.md`, "Always check". The addition comes from S1, the change to the existing launcher line from S3.
- Add: `- A command that manages local containers and can be started from another project is run with DOCKER_HOST and DOCKER_CONTEXT pointing elsewhere (a stub docker records them); it must refuse before its first listing, not only before its first change.`
- In the line "A launcher that scrubs one environment family…", add `LD_AUDIT` and `LD_LIBRARY_PATH` to the list in parentheses.
