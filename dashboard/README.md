# dashboard

A view-only web page for the owner that shows **only problems**, in three areas, in this order:

1. **Waiting on you** — a paused unit with its question; a requirement `Ready for design` with no plan yet; a review with verdict
   "needs changes" whose reviewed document is still open.
2. **Execution** — blocked units and blocked items (needs or depends-on not met), and "Coordination graph is behind the files".
3. **Health** — `falkordb-dev`, `ccg-falkordb`, the falkor-chat server and the `cypher` MCP server, up or down with a short
   reason.

An area with nothing to report shows its heading and one muted line, "Nothing to report". The page polls every 10 s and shows
nothing older than 60 s. It cannot act on anything: no buttons, no forms, GET and HEAD only.

One host process (Python 3.12 stdlib server, one runtime dependency: `falkordb`, plus the in-repo `coordination-graph`),
one port (8300), no login. Requirements and design: `docs/requirements/dashboard.md`, `docs/plans/dashboard.md`.

## Setup and run

```bash
dashboard/setup.sh            # creates dashboard/.venv (Python >= 3.12), installs dashboard[dev] and ../coordination-graph
dashboard/setup.sh --recreate # rebuild the venv from scratch
dashboard/run.sh              # foreground; configure with DASHBOARD_* environment variables
```

`run.sh` resolves everything from its own location (any working directory works), removes every `COORDGRAPH_*` variable
and starts `python -I -m dashboard` (isolated mode: no `PYTHON*` variables, no user site, no working directory on `sys.path`). The service itself refuses to start with a `COORDGRAPH_*` variable set: `coordgraph` reads `COORDGRAPH_WI_ROOT` into `sys.path`, which
would run foreign code inside a LAN-facing process. `run.sh` itself is a bash script, so a `BASH_ENV` or `ENV` inherited
from the starting environment is sourced once before the scrub runs: keep both unset in the user manager or shell that starts it.

Then open `http://127.0.0.1:8300/`. Routes: `/` and `/static/*` (the page), `/api/state` (the JSON snapshot), `/healthz`
(200, or 503 when the snapshot is stale). Any other method than GET/HEAD returns 405.

## Reading the page

- The header shows "Updated hh:mm:ss", the time of the oldest check result behind the page; it advances as cycles complete. A
  full-width banner appears, and every "Nothing to report" line is hidden, when the fetch fails, times out or the snapshot
  is stale: an unreadable source is never shown as clear.
- The page is dark. Every problem row says **Urgent** (▲) or **Routine** (○) in words, not only by colour, and urgent rows come
  first. A row leads with a short title and shows the full path or ref on a smaller line under it; expand it for the detail.
- A count chip next to an area heading is the number of its problems (coral when the area has an urgent one, sand when all are
  routine). The drill-down label reads "N more (K urgent)" when hidden rows are urgent.
- The summary shows at most 8 rows per area; the rest, and the **coverage line** in Execution ("Needs recorded on N of M
  units; Depends on recorded on N of M items"), are in the drill-down. A clear Execution area is only as good as that
  coverage: work with no recorded `Needs`/`Depends on` can never show as blocked.
- A source that cannot be read (coordination graph, work-item registry) is a notice naming it ("Cannot read ..."), counted in
  the area, never a clear.
- Under Health, a finding caused by another (falkor-chat down because `falkordb-dev` is down) sits under its root, muted, marked
  Routine and not counted in the chip.
- Failure reasons are fixed words (`timeout`, `refused`, `bad-reply`, `loading`, `http-5xx`, `image-not-built`,
  `docker-unreachable`, `command-changed`, `invalid-config`, ...). The raw text goes to the service log only.

## Problem guidance

Every problem row, every notice ("Cannot read ...") and the out-of-date banner expands to the facts behind it and then three labelled
sentences: **What it means**, **How to fix it**, **Why it matters**. Where a command fixes it, it is shown as selectable text, to
run from the repo root (a click selects the whole line). The page never runs anything and has no button or link: guidance is read
and copied by hand. The graph-behind-the-files row gets one `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'`
per file, and only for a file whose path the server states it carried unaltered (`paths` in `/api/state`: printable, at most 200
characters, not a parse-error file; at most 20 per row); the rest are described in words, with the one command that brings every
changed, new or stale-parser file up to date (`sync --changed`). A name the page cannot quote safely never gets a command
either: anything outside printable ASCII (so no look-alike or invisible character), a backslash, a leading `-`, a leading or
trailing space, an empty, `.` or `..` segment (`a//b`, `./a`, `a/../b`, a leading or trailing `/`), over 200 characters.

**Where the text lives.** `dashboard/web/guidance.js`, a keyed table of literal entries (no value is ever interpolated into a command
except a whole path, through `syncCommand`). To add or change one:

1. Key by what the page can see: `finding:<source>|<reason>` for a service that is unhealthy (the reason is the fixed class,
   `finding:*|<reason>` covers every source), `finding:<source>|<kind>` for any other finding kind, `notice:<source>|<reason>` or
   `notice:*|<reason>` for an unreadable source, `banner:stale` and `banner:fetch-failed`.
2. Write `means`, `fix` and `why` as plain sentences (all three must be non-empty). `fix` is a list of `{words}` (a paragraph),
   `{cmd}` (one fixed command, shown as selectable text) and, only for the drift row, `{syncPaths, lead, else}`. Put a command in
   `{cmd}` only when the entry presents it as its own instruction; anything that wipes or rebuilds (`down --force`, `reset-p0`,
   `rebuild`) stays in words. Every `*.sh` path named in an entry must exist and be executable (a test checks).
3. A reason a check can produce with no entry fails `tests/test_guidance.py` (the ratchet reads the checks' source); the page itself
   never breaks: a missing, malformed or unknown entry shows "No specific guidance for this kind of problem yet. See
   dashboard/README.md." (this section is that pointer's target). A missing or failing `guidance.js` costs the guidance only.

**`command-changed`.** The `cypher` entry of `.mcp.json` must be exactly `command: "bash"` with `args: ["-c", 'exec
"$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"']`; the probe runs only that shape and reports `command-changed` for anything else
(the `env` block may carry `FALKORDB_HOST` and `FALKORDB_PORT`). If the change is intended (a different launcher), the dashboard no
longer tests what agents run until the expected shape in `dashboard/checks/probe_mcp.py` (`EXPECTED_COMMAND`, `EXPECTED_ARGS`) is
changed deliberately, with its tests, and the restore text in `guidance.js` follows.

## Configuration

Environment only, read once at start, all optional. A **set but blank** value is refused (the service exits 2 with
`dashboard: refusing to start: ...`) for every key except `DASHBOARD_ALLOWED_HOSTS` (blank means no extra names) and
`DASHBOARD_TEST_SEAMS` (anything but `1` is off): omit the line instead of leaving it empty. An unknown `DASHBOARD_*` name is ignored.

| Key | Default | Meaning and bounds |
|---|---|---|
| `DASHBOARD_BIND` | `0.0.0.0` | Listen address |
| `DASHBOARD_PORT` | `8300` | 1-65535, plain integer |
| `DASHBOARD_REPO_ROOT` | the repo containing this component | Repo whose files and `cypher-mcp/` are read and run |
| `DASHBOARD_CYCLE_S` | `15` | Seconds between check cycles, 1-55 |
| `DASHBOARD_CHECK_TIMEOUT_S` | `12` | Per-check timeout in seconds, 1-55 |
| `DASHBOARD_ALLOWED_HOSTS` | none | Comma list of extra `Host` names (see Exposure); blank means none |
| `DASHBOARD_MAX_CONNECTIONS` | `32` | Total connection cap, 1-1024 (the per-source-IP cap is fixed at 12) |
| `DASHBOARD_FALKORDB_DEV_HOST` / `_PORT` | `127.0.0.1` / `6379` | `falkordb-dev` probe |
| `DASHBOARD_CCG_HOST` / `_PORT` | `127.0.0.1` / `6390` | `ccg-falkordb` probe |
| `DASHBOARD_FALKOR_CHAT_URL` | `http://127.0.0.1:8200` | falkor-chat server; `/health` is probed |
| `DASHBOARD_COORD_HOST` / `_PORT` | `127.0.0.1` / `6379` | FalkorDB holding the coordination graph |
| `DASHBOARD_COORD_KEY` | `coordination` | Graph key |
| `DASHBOARD_MCP_CONFIG` | `<repo_root>/.mcp.json` | Read only for the `cypher` server's `FALKORDB_HOST`/`FALKORDB_PORT` |
| `DASHBOARD_DOCKER_HOST` | unset | Passed to the cypher probe's `docker` as `DOCKER_HOST` |
| `DASHBOARD_DOCKER_CONTEXT` | unset | Passed as `DOCKER_CONTEXT` |
| `DASHBOARD_PATH` | `/usr/local/bin:/usr/bin:/bin` | `PATH` of the cypher probe child and of the `git` the Initiatives page runs to date each effort (a `git` outside it makes every last-changed date read "not recorded"; the "git setting" the dashboard names in that notice is this one); absolute existing directories that equal their own realpath (no symlinks: write `/usr/bin`, not `/bin`, where `/bin` links to `usr/bin`); the unset default is not validated |
| `DASHBOARD_TEST_SEAMS` | unset | Test-only, see below |
| `DASHBOARD_CYPHER_COMMAND` / `_CYPHER_ENV` | unset | Test-only; refused unless `DASHBOARD_TEST_SEAMS=1` |

Startup also refuses when `cycle + check timeout + 10 (poll) + 1 > 55`: the budget behind "never older than 60 s". With the
defaults the worst displayed age is 38 s. A `docker` outside `DASHBOARD_PATH` (a snap, `~/.docker/bin`) shows as
`docker-unreachable`, not as a silent false alarm: extend `DASHBOARD_PATH`.

## Exposure (read before opening the port)

- **Bound `0.0.0.0` with no login, by stakeholder decision (FR-9).** Anyone on the local network can read every title the page
  shows: waiting question text, review and requirement paths and slugs, ledger names, blocked item refs, service up/down and
  short failure reasons. It carries no credentials and cannot change anything. It is far smaller than the existing exposure of
  `falkordb-dev` (unauthenticated, writable, `0.0.0.0:6379`).
- **Host allowlist (DNS-rebinding defence).** Every route, `/healthz` and static files included, answers **421** unless the
  `Host` header is an IP literal (IPv4, or bracketed IPv6, with or without port), `localhost`, this machine's hostname (and
  its `.local` form), or a name in `DASHBOARD_ALLOWED_HOSTS`. A router DNS name such as `g15.lan` gets 421 until you add it:
  `DASHBOARD_ALLOWED_HOSTS=g15.lan`. A missing or duplicate `Host`, `localhost.` and look-alikes such as
  `127.0.0.1.evil.example` are refused.
- **Redaction is best effort.** Free text from ledgers and reviews (questions, status text) is stripped of control characters
  and markdown emphasis markers (`**`, `__`, backticks), clipped to 600 characters, and credential-shaped text is replaced by
  `[redacted]`; paths, slugs, refs and ids are never redacted, and whitespace is collapsed first and then only the first 4,000 characters are examined.
  Masked: PEM blocks, `AKIA...` keys (also split by spaces), `sk-...`, `ghp_...`/`xox[abprs]-...` tokens, a JWT
  (`eyJ...eyJ...`), the password of a `scheme://user:pass@host` URL, `Bearer <token>`, `password=`, `api_key=`, `secret=` and
  `token=` values of 4+ characters, the same keys with `:` when the value is 8+ characters mixing letters and digits (the key
  name stays), and runs of 32+ characters that mix letters and digits (this includes 40- and 64-character hex such as a git
  or sha256 hash). **Not masked:** lowercase hyphenated hex such as UUIDs, pure-letter or pure-digit runs, `ASIA...` keys,
  `Basic <base64>`, `Token <value>` headers, a `password: value` that is all digits, all letters or under 8 characters, a keyword preceded by an unbroken run of 41+ word
  characters, and `pass=value` forms. Do not put secrets in
  ledger questions.
- **Docker group and repo code.** The owner runs the service and is in the `docker` group (root-equivalent), so any code
  execution in the process is host root. The service imports `coordgraph` and `wilib` from the repo and runs
  `cypher-mcp/docker-run.sh` from the working tree every cycle: an edit to those runs continuously, not once. That is the
  trust domain agents already hold; breakage shows up in Health.
- **Test seams.** `DASHBOARD_TEST_SEAMS=1` turns `DASHBOARD_CYPHER_COMMAND` into an exec channel. It is for tests only, never
  in `run.sh` or `deploy/`, and while on, Health carries a permanent "Test seams enabled" finding and the log says so.
- **Read-only guarantee, four layers.** (1) The coordination graph is read through `GRAPH.RO_QUERY` only, which the server
  rejects writes on; (2) the code has no write path (a wrapper exposing only `ro_query`, the other probes send only `PING`,
  `GET /health` and two constant MCP queries; the work-item registry is read from files without taking its lock); (3) HTTP is
  GET/HEAD only and the page has no form, button or mutating fetch; (4) static guards and a recording-server test in the suite
  fail on any new write call. This is not a credential-level guarantee (a read-only database user is deferred, see
  `docs/BACKLOG.md`).
- **Failure text never leaves the process:** `/api/state` carries fixed reason classes only; paths in it are repo-relative.

### The `cypher` probe and the stale image

The probe runs `cypher-mcp/docker-run.sh` exactly as an agent session does (one short-lived container, about 2 s, every cycle,
about 5,760 a day; it shows in the `falkordb-dev` query log), with a from-scratch environment and `CYPHER_MCP_NO_AUTOBUILD=1`.
So any edit under `cypher-mcp/` changes the image tag and the probe reports `image-not-built` until `cypher-mcp/build.sh` runs,
where an agent session would silently build it. That is the intended signal, not a dashboard fault.

## Reaching it from the LAN (Windows host, WSL2)

The facts (read from the Windows side, not re-verified here): `.wslconfig` has `networkingMode=mirrored`, the machine is `g15`,
LAN address `192.168.0.65`. In mirrored mode a LAN client reaches a WSL service only if the Hyper-V firewall admits it. **Owner
checklist; AC-7 stays unverified until you record it.**

1. Start the dashboard and confirm inside WSL: `curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8300/healthz` prints `200`.
2. In an **administrator PowerShell**, allow inbound TCP 8300 from the LAN subnet only (use your subnet if not `192.168.0.0/24`):
   `New-NetFirewallHyperVRule -Name "dashboard-8300" -DisplayName "dashboard 8300" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8300 -RemoteAddresses 192.168.0.0/24`
   If still unreachable, the ordinary rule may also be needed (not effective on a Public network profile; switch to Private):
   `New-NetFirewallRule -DisplayName "dashboard 8300" -Direction Inbound -Protocol TCP -LocalPort 8300 -RemoteAddress LocalSubnet -Action Allow -Profile Private`
3. Undo: `Remove-NetFirewallHyperVRule -Name "dashboard-8300"` and `Remove-NetFirewallRule -DisplayName "dashboard 8300"`.
4. From a **different device on the same LAN**, open `http://192.168.0.65:8300`, then `http://g15:8300`. If `g15` does not
   resolve there, that is that device's name resolution: use the IP, or add the router's name to `DASHBOARD_ALLOWED_HOSTS`.
5. A pass: the summary loads in a few seconds, no login prompt, the three areas in order Waiting, Execution, Health, and the
   "Updated" time advances without a reload. `421` means the Host name is not allowed; a timeout means the firewall rule or
   the bind is wrong.
6. Tell `teco` the date, the device and the URL that worked; QA records it as the AC-7 evidence.

## Keeping it running (systemd user unit)

The template is `deploy/dashboard.service`; nothing is installed automatically. It sets all configuration with `Environment=`
lines and deliberately has no `EnvironmentFile` inside the repo (an agent-editable file would steer the service on its next
restart). Edit `ExecStart` if the repo is not at `~/prg/graphmind-ai-lab`, then:

```bash
mkdir -p ~/.config/systemd/user
cp dashboard/deploy/dashboard.service ~/.config/systemd/user/dashboard.service
systemctl --user daemon-reload
systemctl --user enable --now dashboard
loginctl enable-linger "$USER"      # without linger a user unit stops with the last login session
journalctl --user -u dashboard      # the only place a startup refusal (bad config) shows
```

- The unit has `Restart=always`, `RestartSec=5`, `RestartPreventExitStatus=2` (a refused configuration exits 2 and is **not**
  restarted, so it does not loop; fix the setting and `systemctl --user restart dashboard`; until then the unit stays stopped, so check `systemctl --user status dashboard` and `journalctl --user -u dashboard`; exit 1, a watchdog exit or a bind failure, is still restarted) and hardening: `NoNewPrivileges`, `PrivateTmp`,
  `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`, `LockPersonality`, `ProtectKernelTunables`, `ProtectKernelModules`,
  `ProtectControlGroups`, `RestrictRealtime`, `RestrictNamespaces`, `UMask=0077`, `SystemCallFilter=@system-service`, an empty
  `CapabilityBoundingSet` (all tried with the docker CLI and the cypher-mcp probe), `TasksMax=512`, `MemoryMax=512M`,
  `KillMode=control-group` (reaps a leaked `docker run`). Mount-level directives such as `ProtectHome` are not set; `devops`
  verifies each directive against the docker CLI's `~/.docker` reads. Do not set `DASHBOARD_TEST_SEAMS` in it.
- `/healthz` returns 503 when the snapshot is stale, but systemd does not poll HTTP: the process itself **exits non-zero**
  when its oldest result is over 120 s old (a dead poller), and `Restart=always` brings it back. A hung dependency does not
  trigger this: a timed-out check is re-stamped fresh each cycle.
- **Owner step: after a WSL restart, check the service came back** (`systemctl --user status dashboard`). WSL2 idle shutdown
  stops the dashboard with the VM; an open tab shows the stale banner.

## Day-one reading

The real tree is not clean, so the first page is noisy by design and the all-clear needs owner cleanup: needs-changes reviews
whose documents are still open, requirements `Ready for design` with no plan, paused units, and documents not yet `archived`
keep Waiting non-empty until the owner archives or answers them. Execution stays "Nothing to report" only where `Needs` /
`Depends on` are recorded: read the coverage line. Do not trust numbers copied into prose; recompute them from the live tree and
graph, independently of the dashboard's code:

```bash
cd dashboard && .venv/bin/python tests/live/measure_waiting.py --out /tmp/waiting.json            # counts and the shown sets
cd dashboard && .venv/bin/python tests/live/measure_waiting.py --out /tmp/waiting.json --compare  # also checks the code reports the same sets (exit 1 on a mismatch)
```

## Tests

Run from `dashboard/`, never the repo root (the root has no pytest config and would walk into other components):

```bash
cd dashboard && .venv/bin/pytest -q                       # offline suite; the `live` marker is deselected by default
cd dashboard && .venv/bin/pytest -m live tests/live       # needs Docker; starts ephemeral containers only
cd dashboard && .venv/bin/python tests/e2e/measure_latency.py --out FILE   # AC-1 / AC-5 latency, own throwaway containers
cd dashboard && .venv/bin/python tests/live/measure_cypher_probe.py 3      # cypher probe timing against the real wrapper
```
