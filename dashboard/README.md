# dashboard

A view-only web page for the owner with two pages. The **Summary** (the landing page) shows **only problems**, in three areas,
in this order:

1. **Waiting on you** — a paused unit with its question; a requirement `Ready for design` with no plan yet; a review with verdict
   "needs changes" whose reviewed document is still open; a spending warning of the shop (see "Shop spending").
2. **Execution** — blocked units and blocked items (needs or depends-on not met), and "Coordination graph is behind the files".
3. **Health** — `falkordb-dev`, `ccg-falkordb`, the falkor-chat server and the `cypher` MCP server, up or down with a short
   reason.

An area with nothing to report shows its heading and one muted line, "Nothing to report". The second page, **Initiatives**,
lists every registered feature with where it stands (see "The Initiatives page"). The page polls every 10 s and shows
nothing older than 60 s. It cannot change anything: the only controls are the two menu links and the Initiatives page's sort and
filter controls, which change what is shown and nothing else; no form, no action button; GET and HEAD only.

One host process (Python 3.12 stdlib server, one runtime dependency: `falkordb`, plus the in-repo `coordination-graph`),
one port (8300), no login. Requirements and design: `docs/requirements/dashboard.md` with `docs/plans/dashboard.md` (Summary), `docs/requirements/dashboard-initiatives.md` with `docs/plans/dashboard4.md` (Initiatives).

## Setup and run

```bash
dashboard/setup.sh            # creates dashboard/.venv (Python >= 3.12), installs dashboard[dev] and ../coordination-graph
dashboard/setup.sh --recreate # rebuild the venv from scratch
dev-env/dev-env start         # the everyday start, with the other services (see "Keeping it running")
dashboard/run.sh              # by hand, in the foreground; configure with DASHBOARD_* environment variables
```

`run.sh` resolves everything from its own location (any working directory works), removes every `COORDGRAPH_*` variable
and starts `python -I -m dashboard` (isolated mode: no `PYTHON*` variables, no user site, no working directory on `sys.path`). The service itself refuses to start with a `COORDGRAPH_*` variable set: `coordgraph` reads `COORDGRAPH_WI_ROOT` into `sys.path`, which
would run foreign code inside a LAN-facing process. `run.sh` itself is a bash script, so a `BASH_ENV` or `ENV` inherited
from the starting environment is sourced once before the scrub runs: `dev-env start` drops both; keep them unset in a shell that runs it by hand.

Then open `http://127.0.0.1:8300/`. Routes: `/` and `/static/*` (the page), `/api/state` (the JSON snapshot), `/healthz`
(200, or 503 when the snapshot is stale). Any other method than GET/HEAD returns 405. The two pages are one document: the menu
at the top switches between `#summary` and `#initiatives` (an empty or unknown address fragment is the Summary), so the second page
is `http://127.0.0.1:8300/#initiatives` and needs no extra route.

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

## Shop spending

The shop counts its paid model calls in a small SQLite file. Each time the total passes another step (US$5 unless the shop is
told otherwise), or a call's cost could not be known, **Waiting on you** shows a row with the total and the command that
dismisses it, to run from the repo root: `falkor-chat/scripts/shop_spend.sh --dismiss <id>` (the script alone shows the total).
The dashboard only reads the file. A record it cannot read is a notice, not an empty area. With no file at the default path
nothing has been counted; if the shop is given another path (`FALKORCHAT_SPEND_DB`), give the dashboard the same one in
`DASHBOARD_SHOP_SPEND_DB`.

## The Initiatives page

The menu at the top ("Summary", "Initiatives") opens it. It lists **every registered feature** (work item of type feature, not
retired), open ones first, and says for each one where it stands. It is not a list of problems: most rows are ordinary. Each row
shows, on one line under its title: **Stage**, **Progress**, **Blocked by** and **Changed**; expand it for the ID, component, its
documents and the detail.

- **Stage** is the furthest point the files prove the effort has reached, in this order: Requirements (a requirements document
  exists for it), Design (a plan exists), Building (its coordination ledger has had a unit started), Testing (a test plan
  exists), Delivered (its history records a delivery **and** it has no open backlog item and no unit still queued, running or
  paused), Archived (its documents are all archived or superseded, at least one archived). A stage is not lost when a later state
  changes, except Archived, which is read now. A document belongs to an effort when its header names it (`Item:`, `Aliases:`
  or `Tracks:`); a document naming no registered feature belongs to the effort with the same slug.
- **Progress** counts the units of the effort's coordination ledgers: done, in flight, not started (and other, when any).
- **Blocked by** lists what a recorded `Needs` or `Depends on` is still waiting on; "nothing unmet" means a dependency is recorded
  and met.
- **Changed** is the date of the newest commit that touched the effort's documents, or, for a document you have edited but not
  committed, its file time. It needs `git` (see below).
- **"not recorded"** means the files do not say, **not** zero and not "no". An effort with no coordination ledger has no
  progress recorded; one with no `Needs` or `Depends on` anywhere has nothing recorded about what blocks it; work kept only in
  prose has no stage. The coverage line above the list ("Recorded: stage N of M, ...", expand it) says how many efforts each fact is
  recorded for. A "not recorded" is also what you get for a date git cannot vouch for (see below).
- **Markers.** An open effort that is blocked, waits on you (a question, an unplanned requirement, a review that needs changes
  on one of its documents) or has gone **14 days or more** without a change is marked `○ Routine` with its reason (`Blocked`,
  `Waiting on you`, `Stale: N days`) and listed first. Delivered and archived efforts are never marked. An effort changed
  today is not stale.
- **Delivered and archived** efforts sit in a collapsed section "Delivered and archived (N)" that the page never opens itself.

**Controls** (they change only what you see, never any data, and send no request): **Sort** by default order (marked first,
then newest change), stage, component or last change; **Stage** filter (by default only efforts with a recorded stage; "Everything"
and "No recorded stage" show the rest); **Component**; and **Blocked or waiting on me**. When efforts are hidden the page says
how many: "N efforts with no recorded stage hidden (K flagged)" and "M more hidden by your filter"; the shown, the N and the M
always add up to the registered features. Choosing "Everything", "All components" or Default resets a control.

**Remembered view.** Your choices are kept in this browser (`localStorage`, key `dashboard.initiatives.view.v1`) and survive a
reload and the 10-second refresh. Another browser, another device, and another address for the same dashboard (an IP versus a
host name) each keep their own. A blocked or corrupt store silently gives the defaults; a component that no longer exists
resets to "All components". With two tabs open, the last control changed wins and the other tab only catches up on reload.

**The git setting.** "Changed" is read with `git` over your repo, the way `cypher-mcp` is run: with a minimal environment and
only read-only commands. `git` is looked up in `DASHBOARD_PATH` (the "git setting"): a `git` outside it shows the notice "git
unreadable: invalid-config" and every date reads "not recorded". Dates also read "not recorded", with no notice, when the
repo has no `.git`, is a shallow clone, has no commit yet, or `DASHBOARD_REPO_ROOT` is a folder nested inside another repository;
and for one document whose newest commit date is in the future (beyond one hour), before 2000 or unparsable. A date is a commit
date, so a rebase or amend re-dates it. A repository that configures a git filter (git-lfs, for one) has it switched off for
these reads.

**Limits worth knowing.** A feature ID mentioned only inside a backlog item's status text (not as the item's ref or the start
of it) does not make that item the feature's. A requirement that is `Ready for design` and has a plan not named after its slug
is flagged on the Summary but not on its Initiatives row. A registry over 2,000 features, or any value above the page's
caps, makes the Initiatives page (only) say "Cannot show initiatives: unexpected reply". If the page's document scan runs out
of its own time (40% of the check timeout), it says "initiatives incomplete: timeout" and efforts it did not reach read "not
recorded".

## Problem guidance

Every problem row, every notice ("Cannot read ...") and the out-of-date banner expands to the facts behind it and then three labelled
sentences: **What it means**, **How to fix it**, **Why it matters**. Where a command fixes it, it is shown as selectable text, to
run from the repo root (a click selects the whole line). The page never runs anything and a guidance block has no button or link:
guidance is read and copied by hand. The graph-behind-the-files row gets one `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'`
per file, and only for a file whose path the server states it carried unaltered (`paths` in `/api/state`: printable, at most 200
characters, not a parse-error file; at most 20 per row; a credential-shaped file name arrives masked as `[redacted]` and gets no command; the owner finds the real name in the repo); the rest are described in words, with the one command that brings every
changed, new or stale-parser file up to date (`sync --changed`). A name the page cannot quote safely never gets a command
either: anything outside printable ASCII (so no look-alike or invisible character), a backslash, a leading `-`, a leading or
trailing space, the text `[redacted]` (a masked name), an empty, `.` or `..` segment (`a//b`, `./a`, `a/../b`, a leading or trailing `/`), over 200 characters.

**Where the text lives.** `dashboard/web/guidance.js`, a keyed table of literal entries (no value is ever interpolated into a command
except a whole path, through `syncCommand`). To add or change one:

1. Key by what the page can see: `finding:<source>|<reason>` for a service that is unhealthy (the reason is the fixed class,
   `finding:*|<reason>` covers every source), `finding:<source>|<kind>` for any other finding kind, `notice:<source>|<reason>` or
   `notice:*|<reason>` for an unreadable source, `banner:stale` and `banner:fetch-failed`.
2. Write `means`, `fix` and `why` as plain sentences (all three must be non-empty). `fix` is a list of `{words}` (a paragraph),
   `{cmd}` (one fixed command, shown as selectable text) and, only for the drift row, `{syncPaths, lead, else}`. Put a command in
   `{cmd}` only when the entry presents it as its own instruction; anything that wipes or rebuilds (`down --force`, `reset-p0`,
   `rebuild`) stays in words. Every `*.sh` path named in an entry must exist and be executable (a test checks).
   The Initiatives page adds three notice entries: `notice:initiatives|graph-unreadable` (the coordination graph cannot be read:
   check `falkordb-dev`), `notice:initiatives|registry-unreadable` (the work-item registry file cannot be read) and
   `notice:git|invalid-config` (the git setting is invalid: correct `DASHBOARD_PATH`, see "The git setting"). The notice "initiatives
   incomplete: timeout" has its own entry, `notice:initiatives|timeout`; a notice of the shape "<source> incomplete: <reason>" is
   looked up by its exact key only (no wildcard), so one without an entry shows the fallback line.
3. A reason a check can produce with no entry fails `tests/test_guidance.py` (the ratchet reads the checks' source); the page itself
   never breaks: a missing, malformed or unknown entry shows "No specific guidance for this kind of problem yet. See
   dashboard/README.md." (this section is that pointer's target). A missing or failing `guidance.js` costs the guidance only.

**`command-changed`.** The `cypher` entry of `.mcp.json` must be exactly `command: "bash"` with `args: ["-c", 'exec
"$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"']`; the probe runs only that shape and reports `command-changed` for anything else
(the `env` block may carry `FALKORDB_HOST` and `FALKORDB_PORT`). If the change is intended (a different launcher), the dashboard no
longer tests what agents run until the expected shape in `dashboard/checks/probe_mcp.py` (`EXPECTED_COMMAND`, `EXPECTED_ARGS`) is
changed deliberately, with its tests, and the restore text in `guidance.js` follows.

## Configuration

`dev-env start` sets the address, the port and the addresses of the services it checks, and passes no other `DASHBOARD_*`
variable of your shell on: every other key keeps its default. To set one for a single run, use `dashboard/run.sh`; for every
start, it has to be added to the dashboard's settings in `dev-env/devenv/launch.py`.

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
| `DASHBOARD_SHOP_SPEND_DB` | `~/.local/state/graphmind-ai-lab/spend.sqlite3` | The shop's spending record, an absolute path (see "Shop spending") |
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
  short failure reasons; the shop's spending total; and, on the Initiatives page, every registered feature's title, ID and component and the paths of its
  documents. It carries no credentials and cannot change anything. `falkordb-dev` has no password and
  accepts writes. It is not published on the local network's addresses, but a device there that adds a route to the Docker
  bridge gateway address through this host can still reach port 6379: an accepted risk (GAL-I01-D0006, `falkor-chat/docs/BACKLOG.md`).
- **Host allowlist (DNS-rebinding defence).** Every route, `/healthz` and static files included, answers **421** unless the
  `Host` header is an IP literal (IPv4, or bracketed IPv6, with or without port), `localhost`, this machine's hostname (and
  its `.local` form), or a name in `DASHBOARD_ALLOWED_HOSTS`. A router DNS name such as `myhost.lan` gets 421 until you add it:
  `DASHBOARD_ALLOWED_HOSTS=myhost.lan` (see Configuration for where). A missing or duplicate `Host`, `localhost.` and look-alikes such as
  `127.0.0.1.evil.example` are refused.
- **Redaction is best effort.** Free text from ledgers and reviews (questions, status text, an effort's title and its waiting and blocked-by lines) is stripped of control characters, invisible
  characters (format, zero-width and filler characters, variation selectors) and markdown emphasis markers (`**`, `__`, backticks), clipped to 600 characters, and credential-shaped text is replaced by
  `[redacted]`; paths, slugs, refs and ids are never redacted (two exceptions: a document path that looks like a credential is masked in an Initiatives row's document list, and so is every path of the graph-behind-the-files row, in its file list and in the paths a command may be built from), and whitespace is collapsed first and then only the first 4,000 characters are examined.
  Masked: PEM blocks, `AKIA...` keys (also split by spaces), `sk-...`, `ghp_...`/`xox[abprs]-...`/`glpat-...` tokens, a JWT
  (`eyJ...eyJ...`), the password of a `scheme://user:pass@host` URL (the user part may be empty), `Bearer <token>`, `password=`, `api_key=`, `secret=` and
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
  in `run.sh` or among the settings `dev-env start` gives it, and while on, Health carries a permanent "Test seams enabled" finding and the log says so.
- **Read-only guarantee, four layers.** (1) The coordination graph is read through `GRAPH.RO_QUERY` only, which the server
  rejects writes on; (2) the code has no write path (a wrapper exposing only `ro_query`, the other probes send only `PING`,
  `GET /health` and two constant MCP queries; the work-item registry is read from files without taking its lock; the only other
  process is read-only `git`, restricted to a fixed set of read commands); (3) HTTP is
  GET/HEAD only and the page has no control that changes data (the menu and the sort and filter controls only change what is shown)
  and no mutating fetch; (4) static guards and a recording-server test in the suite
  fail on any new write call. This is not a credential-level guarantee (a read-only database user is deferred, see
  `docs/BACKLOG.md`).
- **Failure text never leaves the process:** `/api/state` carries fixed reason classes only; paths in it are repo-relative.

### The `cypher` probe and the stale image

The probe runs `cypher-mcp/docker-run.sh` exactly as an agent session does (one short-lived container, about 2 s, every cycle,
about 5,760 a day; it shows in the `falkordb-dev` query log), with a from-scratch environment and `CYPHER_MCP_NO_AUTOBUILD=1`.
So any edit under `cypher-mcp/` changes the image tag and the probe reports `image-not-built` until `cypher-mcp/build.sh` runs,
where an agent session would silently build it. That is the intended signal, not a dashboard fault.

## Reaching it from the LAN

The dashboard listens on every address of this machine, so another device on the same network reaches it unless a firewall
blocks the port. **Owner checklist; AC-7 stays unverified until you record it.**

1. Confirm on this machine: `curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8300/healthz` prints `200`.
2. Find this machine's address on the network: `ip -4 -br addr` (the Wi-Fi or Ethernet line).
3. Check the firewall: `sudo ufw status`. If it is inactive, nothing is needed. If it is active, admit the local network only (use
   your subnet): `sudo ufw allow from 192.168.0.0/24 to any port 8300 proto tcp`. Undo it with `sudo ufw delete` and the same
   words from `allow` on.
4. From a **different device on the same LAN**, open `http://<address>:8300`, then `http://<hostname>:8300`. If the name does not
   resolve there, that is that device's name resolution: use the address.
5. A pass: the summary loads in a few seconds, no login prompt, the three areas in order Waiting, Execution, Health, and the
   "Updated" time advances without a reload. `421` means the Host name is not allowed; a timeout means a firewall, or a router
   that keeps its devices apart.
6. Tell `teco` the date, the device and the URL that worked; QA records it as the AC-7 evidence.

## Keeping it running

The dashboard does not start by itself, at boot or at login. From the repo root:

```bash
dev-env/dev-env start                     # starts it with the other services; what already runs is left alone
dev-env/dev-env start --only dashboard    # only the dashboard
dev-env/dev-env status                    # what runs; for a dashboard whose last run failed: when, and the last lines of its log
dev-env/dev-env stop                      # stops the whole environment, at a cost (below)
systemctl --user stop graphmind-dashboard # stops only the dashboard
```

- **A full stop** asks first when work is unfinished or other agent sessions are open. It loses ccg's graph (about 36 minutes to
  rebuild, several hours on a busy machine: 3 h 22 min measured once) and the connections of open agent sessions;
  for the dashboard alone, use the last command.
- **A transient unit.** `dev-env start` runs `run.sh` in the systemd user unit `graphmind-dashboard`. No unit file is installed;
  after a stop, a logout or a reboot nothing of the unit remains.
- **Its log** is `~/.local/state/graphmind-ai-lab/dashboard.log`, a startup refusal included. The journal has only systemd's own
  lines about the unit. The file `graphmind-dashboard.ends` beside it has one line for each time the process ended, and why.
- **After a crash** systemd starts it again after 5 s, at most 5 starts in 300 s; then it gives up and the unit is gone. That covers
  a watchdog exit and a taken port (exit 1). A refused configuration (exit 2) is not tried again. When it has given up, read the
  log, correct the cause and run `dev-env start`.
- **A dead poller.** `/healthz` returns 503 when the snapshot is stale, but systemd does not poll HTTP: the process itself **exits
  non-zero** when its oldest result is over 120 s old, and the unit starts it again. A hung dependency does not trigger this: a
  timed-out check is re-stamped fresh each cycle. Run by hand with `run.sh`, nothing starts it again.
- **What its settings protect.** Their one home is `DASHBOARD_PROPERTIES` in `dev-env/devenv/launch.py`. Measured on this machine
  (`docs/reviews/dev-environment-switch-evidence/README.md`): the process and its children cannot gain privileges, use other socket
  families than Unix and IP, create namespaces, or make system calls outside systemd's `@system-service` group; new files
  are private to the owner; it is limited to 512 tasks and 512 MB; and a stop ends every process of the unit, a leaked `docker run`
  included. **No protection here:** `PrivateTmp`, `ProtectKernelTunables` and `ProtectControlGroups` are accepted but have no
  effect, so the dashboard sees the shared `/tmp` like any other program of yours. `ProtectKernelModules` and
  `CapabilityBoundingSet` are left out because the unit would not start with them. None of this limits what the `docker` group
  allows (see Exposure).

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
