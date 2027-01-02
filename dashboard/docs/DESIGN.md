# Dashboard: live specification

> **Status:** active · **Owner:** `coder` · **Tracks:** GAL-F0056

The current behavior of `dashboard/`: a view-only, owner-only web page and JSON snapshot. Page 1 (Summary) shows only problems,
in three areas (Waiting on you, Execution, Health); page 2 (Initiatives) lists every registered feature with its stage. One
Python 3.12 stdlib process, one port, no login. Requirements: `docs/requirements/dashboard.md`,
`docs/requirements/dashboard-initiatives.md`; the plans it was built from: `docs/plans/dashboard.md`,
`docs/plans/dashboard4.md`; setup, exposure and owner steps:
`dashboard/README.md`; agent context: `dashboard/AGENTS.md`. Code symbols below are in `dashboard/dashboard/` unless a path
says otherwise.

## 1. Overview and process model

- Seven sources run as checks (section 4): `falkordb-dev`, `ccg-falkordb`, `falkor-chat`, `cypher-mcp`, `coordination`,
  `shop-spend`, `initiatives`, plus an eighth, `test-seams`, only when the test seams are on. `initiatives` has no area: it feeds page 2 only (section
  2.5). `registry.build_checks` is the one place a check is added (`coordination` and `initiatives` share one
  `ReadOnlyIdentity`); `registry.validate` refuses duplicate sources, a check with empty `areas` (except `initiatives`, whose
  `page` is `"initiatives"`), and a `depends_on` that names itself or closes a cycle.
- A `scheduler.Scheduler` polls the checks and keeps the last `CheckResult` per source. `compose.compose` turns those results
  into the snapshot **per request**, never in the poller. `server.DashboardServer` serves it. `server.Watchdog` exits the
  process when the poller is dead.
- Scheduling, freshness, deadlines and the watchdog read one clock, `time.monotonic`. The dates and ages on page 2 (`last
  changed`, `ageDays`, `stale`) read the wall clock (`time.time`, injectable) in `checks/initiatives.py` and
  `checks/gitdates.py`.
- Until the first cycle finishes there is no result for any source: every area is `unreadable` with "no fresh result from
  <source>" notices, `stale` is true and `/healthz` answers 503.

## 2. Snapshot contract (`GET /api/state`)

Body is `json.dumps` of `model.Snapshot`, `Content-Type: application/json`:

```
{ "schemaVersion": 1, "ageS": <float>, "stale": <bool>, "pollS": 10, "areas": [Area, Area, Area],
  "initiatives"?: Initiatives }                 # present exactly when the `initiatives` check is registered (always in the service)
Area    = { "id", "title", "state", "count", "findings": [Finding], "notices": [Notice], "coverage": [str] }
Finding = { "id", "area", "kind", "title", "detail": {str: str}, "source", "cause": str | null, "paths"?: [str] }
Notice  = { "source", "text" }
```

### 2.1 Areas

Always exactly three, always in this order (`model.AREA_ORDER`, titles `compose.AREA_TITLES`): `waiting` "Waiting on you",
`execution` "Execution", `health` "Health".

- `state`: `unreadable` when the area has any notice; else `problems` when it has any finding; else `clear`. A notice outranks
  findings, which are still listed.
- `count`: findings **without** a `cause`, plus the notices. A `cause`-carrying finding is shown but never counted.
- `coverage`: lines in `execution` only (from `coordination`, when its result is fresh and readable); `[]` elsewhere.
- Finding order in an area is the registry order of the sources (`falkordb-dev`, `ccg-falkordb`, `falkor-chat`,
  `cypher-mcp`, `coordination`, `shop-spend`, `test-seams`), then the order each check emitted them.

### 2.2 Findings

- `id`: `model.finding_id`, the first 12 hex characters of `sha1("kind|source|key")`; stable across cycles.
- `kind`, a closed set (`model.FINDING_KINDS`): `question`, `unplanned-requirement`, `needs-changes`, `blocked-unit`,
  `blocked-item`, `graph-drift`, `spend-warning`, `spend-unknown`, `service-unhealthy`, `source-unreadable`, `test-seams-enabled`. An unknown kind or area
  raises at construction. (`source-unreadable` is reserved: nothing emits it today; failures surface as notices.)
- `title`: one line (whitespace collapsed). `detail`: string-to-string drill-down fields, each value clipped to 600
  characters (`model.DETAIL_CLIP`). `source`: the check's source name.
- `paths` (optional, additive; `schemaVersion` stays 1): the repo-relative paths a `graph-drift` finding carries whole, at most
  20 (`model.MAX_PATHS`), each a string of 1 to 200 code points that is printable (`model.is_whole_path`, the one predicate the
  `Finding` validator and the drift producer share). The key is absent when the list is empty; any other kind carrying
  paths, more than 20, or a non-whole entry raises at construction. The page treats `paths` as the server's statement that a
  name arrived unaltered, and nothing else. A credential-shaped file name is carried masked: the part `redact` recognises
  is replaced by `[redacted]` in `paths` and in `detail.files` alike (section 5.3), so an entry may name `[redacted]`; "unaltered" means
  by clipping or whitespace collapsing, not "equal to the file name". The page offers no command for such a path.
- `cause`: a source name, only ever on a Health `service-unhealthy` finding; a `cause` on any other area raises.
  `compose` attaches it when the finding's check lists, in `depends_on`, a source that is **fresh, readable and itself has a
  `service-unhealthy` finding** and that dependency does not reach the finding's own source through `depends_on`. The first
  matching dependency in declared order wins. Declared dependencies: `falkor-chat` and `cypher-mcp` depend on
  `falkordb-dev`; nothing else depends on anything. Correlation never crosses areas (`coordination` declares none).

### 2.3 Notices and unreadable sources

A source whose result is missing, older than `model.MAX_AGE_S` (45 s), stamped more than 1 s in the future
(`compose.FUTURE_SKEW_S`) or non-finite is "not fresh": one notice per area it feeds, text
`no fresh result from <source>`. A fresh result with `unreadable` set yields one notice per area, text
`<label> unreadable: <reason>`, where `<label>` is the source name except `coordination`, which reads `coordination graph`.
`<reason>` is always a member of the closed reason set (section 6.3). A source's findings are dropped when its result is not
usable. Stale results are never merged: a dead poller cannot produce `clear`. `initiatives` feeds no area: its failures are
notices inside its own section (section 2.5), never in the Summary.

### 2.4 Age and staleness

`ageS` is the largest age over all registered sources: `now - observed_at`, clamped at 0; a source with no result, or an
untrusted stamp (non-finite or more than 1 s ahead), counts as `MAX_AGE_S + 1` (46.0). With no registered source it is 0.
`stale` is `ageS > 45`, so a result aged exactly 45.0 s is fresh. `pollS` is the constant `model.POLL_S` (10).

### 2.5 Initiatives section (`initiatives`)

Additive: `schemaVersion` stays 1, `GET /api/state` stays the only data request, and the Summary ignores the key. The key is
present exactly when the `initiatives` check is registered; it costs every poll roughly 0.4 KB a row.

```
Initiatives = { "state": "ok" | "unreadable", "notices": [Notice], "findings": [Finding],
                "staleDays": 14, "coverage": {"total", "stage", "progress", "blocked", "changed"}, "rows": [Row] }
Row = { "id", "title", "slug": str | null, "component", "state": "open" | "delivered" | "archived",
        "stage": one of the six | null, "progress": {"done","inFlight","notStarted","other"} | null,
        "blocked": {"by": [str]} | null, "waiting": [str], "changed": "YYYY-MM-DDTHH:MM:SSZ" | null,
        "ageDays": int | null, "stale": bool, "flagged": bool, "docs": [str], "docsMore": int }
```

- **Rows.** One per registered, non-retired feature (`F` item of the work-item registry fold), `[]` when `state` is
  `unreadable`. `title` is the registry title, else the slug, else the ID; `component` is the registry `home` (`repo` for the
  root). `state` follows `stage`: `Delivered` is `delivered`, `Archived` is `archived`, anything else, a null stage included,
  is `open`. `ageDays` is `max(0, floor((now - changed) / 86400))` and is null exactly when `changed` is.
  `stale` is true for an open row whose `changed` is known and whose raw elapsed time is at least 14 days
  (`model.STALE_DAYS`, sent as `staleDays`), which is the same as `ageDays >= 14`; the model and the page gate both enforce
  that equality for open rows. `flagged` is true for an open row that is blocked (`blocked.by` non-empty), has a
  `waiting` line, or is stale; the model refuses a row whose `flagged` differs from that rule. Both are false for a delivered
  or archived row. The server owns both so the page needs no
  clock. A null `progress`, `blocked`, `stage` or `changed` is "not recorded", never zero; `blocked.by` may be empty (a
  dependency is recorded and nothing is unmet).
- **Caps.** The server clips a title to 140 characters (the page gate accepts up to 200); `waiting` and `by` entries 200; `waiting` and `by` at most 5 each; `docs` at most 12 whole
  paths of at most 200 characters (`docsMore` counts the rest and any path that cannot be carried whole). A row that breaks a
  cap or a rule above raises at construction; no invalid row reaches `/api/state`.
- **Coverage.** Five integers over all non-retired features, shown or not: `total`, and how many have a stage, a progress, a
  `blocked` fact (a dependency recorded) and a `changed` date.
- **Order.** Rows are sent flagged first, then newest `changed` first, undated last, ties by `id`.
- **Findings and notices.** `findings` repeats the `graph-drift` findings of the `coordination` result (progress, blocked and
  waiting are stale when the graph is behind), `area` unchanged. Notices, all through `compose._notice` or the check:
  `initiatives unreadable: <reason>` (the graph, the registry or anything unexpected failed: `state` is `unreadable`, no
  rows), `no fresh result from initiatives`, `coordination graph unreadable: <reason>` or `no fresh result from coordination`
  (only while `initiatives` itself is readable, so an outage shows once), `git unreadable: <reason>` (rows keep `changed:
  null`) and `initiatives incomplete: timeout` (section 5.6; guidance entry `notice:initiatives|timeout`). Reasons are members of section 6.3.
- **Freshness.** `initiatives` is a source like any other for `ageS`, staleness, the watchdog and the budget.

## 3. HTTP surface (`server.py`)

`DashboardServer` is a `ThreadingHTTPServer` (daemon threads, listen backlog 64); responses are HTTP/1.1 and always close the
connection. It writes no `Server` or `Date` header.

### 3.1 Routes and statuses

Routing uses the path of the request target only (`urlsplit(...).path`); the query string is ignored; there is no
percent-decoding and no trailing-slash tolerance. An absolute-form target (`GET http://h/x`) is routed by its path and still
Host-checked.

| Request | Response |
|---|---|
| `/api/state` | 200, the snapshot, composed for this request |
| `/healthz` | 200 `{"status": "ok"}`; 503 `{"status": "stale"}` when the snapshot is stale |
| `/` | 200, `web/index.html` |
| `/static/<name>` | 200 for a file in `web/`; else 404 |
| `/favicon.ico` | 204, empty body |
| anything else | 404, plain text `Not Found` |

Static rules: a flat name only (`^[A-Za-z0-9_][A-Za-z0-9._-]*$`: no subdirectory, no leading dot, no traversal), an extension
in `.html .js .css .json .svg .ico .png`, and an existing regular file in `web/`; `/static/` alone and anything else is 404.
Content types: `text/html`, `text/javascript` and `text/css` carry `; charset=utf-8`; `application/json`, `image/svg+xml`,
`image/x-icon`, `image/png`.

### 3.2 Methods

Only GET and HEAD route. HEAD gets the GET status and headers (including the GET `Content-Length`) and no body. Every other
method, known or not (POST, PUT, PATCH, DELETE, OPTIONS, an arbitrary token), gets 405 with `Allow: GET, HEAD`; the stdlib's
501 is remapped to 405. The stdlib's own protocol errors keep their status in the same plain-text format (malformed request
line 400, unsupported HTTP version 505, oversized lines 414/431). An unexpected exception in a handler is logged and answered
500 `internal error`.

### 3.3 Headers

Every response, error responses and the 503 busy reply included, carries exactly (`server.SECURITY_HEADERS`):
`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`,
`Content-Security-Policy: default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'`,
`Referrer-Policy: no-referrer`, `Cross-Origin-Resource-Policy: same-origin`, `Connection: close`; plus `Content-Type` and
`Content-Length`. No CORS header is ever sent. Error bodies are the status phrase as `text/plain; charset=utf-8`.

### 3.4 Host allowlist and 421

The Host check runs before routing, for every route and for non-GET methods too (a disallowed Host on a POST gets 421, not
405). Exactly one `Host` header must be present, else 421. A value passes (`server.host_allowed`) when its host part is an
IP literal (IPv4, bracketed IPv6 with or without a port, bare IPv6), or a name in the allowed set, compared case-folded and
exactly: `localhost`, this machine's `socket.gethostname()` (read once at server construction) and that name plus `.local`,
and every name in `DASHBOARD_ALLOWED_HOSTS`. A port, when present, is 1-5 digits in 1-65535 and does not change the verdict.
Refused: whitespace, `, / @ \` anywhere, a missing Host, `localhost.`, and look-alikes such as `127.0.0.1.evil.example`. The
IP test is `ipaddress.ip_address`, never a prefix match.

### 3.5 Connection and time limits

- Total cap `DASHBOARD_MAX_CONNECTIONS` (default 32); per-source-IP cap fixed at 12 (an IPv4-mapped IPv6 address counts as its
  IPv4). A connection over either cap is answered 503 `busy` with `Retry-After: 5` and closed **without a handler thread**
  and without a Host check.
- Reading the request line and headers has a 3 s whole-deadline; the whole request including the response write has 10 s. Both
  are timers that shut the socket, so a client dripping bytes cannot hold a slot.

### 3.6 Watchdog

`server.Watchdog` checks every 5 s. The age of a source is `now - observed_at`, or `now - process start` while it has no
result yet (start is taken before the scheduler starts). When the oldest age exceeds 120 s (`EXIT_AFTER_S`) it logs critical
and ends the process with `os._exit(1)`, so its unit restarts it (section 11; run by hand, nothing does). A check that times out is re-stamped fresh each
cycle (section 4.1), so a hung dependency never trips it; only a dead poller does.

## 4. Check model

A check (`model.Check`) has `source`, `areas`, `depends_on`, `timeout_s` and `run() -> CheckResult`. A `CheckResult` carries
`source`, `observed_at`, `findings`, `unreadable` (`None`, or a reason class) and `coverage`. All checks get
`timeout_s = DASHBOARD_CHECK_TIMEOUT_S`.

| Source | Areas | `depends_on` | Kind of check |
|---|---|---|---|
| `falkordb-dev` | health | none | RESP `PING` |
| `ccg-falkordb` | health | none | RESP `PING`, `-NOAUTH` accepted |
| `falkor-chat` | health | `falkordb-dev` | HTTP `GET /health` |
| `cypher-mcp` | health | `falkordb-dev` | MCP session through `cypher-mcp/docker-run.sh` |
| `coordination` | waiting, execution | none | coordination-graph reads |
| `shop-spend` | waiting | none | read-only SQLite read of the shop's spending record |
| `initiatives` | none (page 2) | none | coordination-graph reads, document scan, read-only `git` |
| `test-seams` | health | none | standing alarm, only when seams are on |

### 4.1 Scheduler and freshness

Each cycle starts one daemon worker thread per check, all together, and waits for each until `timeout_s` after the cycle's
start. A cycle starts every `DASHBOARD_CYCLE_S` (start to start; a slow cycle shortens the sleep, never below zero).

- A finished check stores its result stamped with its own completion time, source overwritten by the scheduler. A check that
  raises or returns a non-`CheckResult` is stored as unreadable `unexpected`; the raw text goes to the log only.
- A check that misses its timeout is **replaced** by an unreadable `timeout` result stamped at that moment (never carried
  over); the worker is abandoned and its late result is discarded.
- Single-flight: a check whose previous worker is still alive is not started again; the cycle stores a fresh `timeout`.
- The poll loop catches every exception and continues.

### 4.2 Budget rule

`config.worst_age_s = cycle + check timeout + POLL_S (10) + RENDER_S (1)` is the longest a displayed fact can be old (38 s with
the defaults). Startup refuses when it exceeds 55 s (`BUDGET_LIMIT_S`). Results older than 45 s are never shown as current
(section 2.3).

## 5. Check rules

All coordination reads go through section 7's read-only handle. A coordination failure of any kind (graph refusing or hung,
registry unreadable, anything unexpected) returns one unreadable result: no findings, one reason class (section 6.3), so
Waiting and Execution both show a counted notice. Mapping (`checks.coordination.reason_for`): a `SourceUnreadable` keeps its own
reason; `TimeoutError` or the redis timeout is `timeout`; `ConnectionError` or any redis error is `graph-unreadable`;
anything else `unexpected`.

### 5.1 Waiting (`checks/waiting.py`)

Only non-archived documents count: a ledger, review or requirement whose graph `docStatus` is `archived` never appears.

- **`question`.** Every unit with `statusToken` `paused` in a non-archived ledger (`views.Q_PAUSED`), ordered by `askedOn`.
  Title `<unit>: <question>` (the question clipped to 140), or `<unit>: paused, no question recorded`. Detail keys:
  `ledger`, `unit`, `component`, `asked on` (or `not recorded`), `question` (or `not recorded`), `status text`.
- **`unplanned-requirement`.** Every requirement with `docStatus` `Ready for design` that has no plan. A plan exists when the
  requirement's `<component>/docs/plans/` directory holds `<slug>.md` or `<slug><digits>.md`. `Interviewing` requirements
  are not reported. Title `<path>: Ready for design, no plan`; detail `requirement`, `status`, `expected plan`, `component`.
- **`needs-changes`.** A non-archived review whose latest verdict class is `needs-changes` and which no ledger has resolved
  (`views.Q_REVIEWS`), counted only while its subject is still open. Detail: `review`, `component`, `pass`, `verdict`,
  `subject`, `subject status`, `found by`; title `<path>: needs changes`.

**Subject resolution** (`waiting.resolve_subject`), first hit wins, `found by` shows the step:

1. `Reviews: header`: the review's own `Reviews:` header field (backticked paths), else documents under the subject
   directories (`requirements`, `plans`, `test-plans`, `manuals` of the repo root and of each top-level component) whose
   `Reviews:` header names this review.
2. `slug rule`: a document in the review's component (then the repo root) whose basename is the review slug, with a role
   suffix (`-ml -graph -rca -impl -report -coordination -security`) and trailing digits stripped or not, plus optional digits.
3. `cited path`: the first backticked `docs/<kind>/x.md` or `<component>/docs/<kind>/x.md` path (subject kinds only, never a
   `-coordination` ledger) in the review's first 15 lines.
4. None: `subject not found`.

**Still-open rule** (`Subject.open`): a review counts when no subject is found, when the subject came from step 3 (a guess can
only keep a review open), or when any step-1/2 subject's header `Status:` is not `archived` or `superseded` (a missing header
counts as open). Header files are read at most 16 KiB; reads that leave the repo root or are not regular files are ignored.

### 5.2 Execution: blocked work (`checks/blocked.py`)

Raises `SourceUnreadable("registry-unreadable")` when the work-item registry cannot be read, because every dependency would
otherwise read as unknown, which is "nothing blocked"; the whole coordination result is then unreadable.

- **`blocked-unit`.** A unit in a non-archived ledger with `statusToken` `queued`, `paused` or `in-flight`, with `Needs`
  recorded, for which coordgraph's own derivation (`needs_view.needs_for`) says `blocked`. Title
  `<unit>: blocked by <unmet reasons>`; detail `ledger`, `unit`, `status`, `status text`, `needs`, `waiting on`.
- **`blocked-item`.** An open backlog item whose marker word is `proposed` or `in-progress`, with a `Depends on` list, where a
  token resolves (`identity.resolve(token, scope)`) to another item that is open and whose marker word is not `rejected`
  (rejected counts as finished; deferred still blocks). The item itself is excluded; the first such blocker per token is
  listed. A token that resolves to no item is unknown, never blocked, and is counted. Title `<ref>: blocked by <blockers>`;
  detail `backlog`, `ref`, `title`, `status`, `depends on`, `waiting on`.
- **Coverage lines** (always, when readable): `Needs recorded on N of M units; Depends on recorded on N of M items`, over
  exactly the units and items the rules evaluate; and, only when nonzero,
  `U unit(s) and T item dependency token(s) could not be resolved (not counted as blocked)`. A clear Execution is only as
  good as this line.

Blocked titles are clipped to 140 characters (ending `…`).

### 5.3 Execution: drift (`checks/drift.py`)

`coordgraph.drift.check` compares each covered file's hash with the graph's `Source` rows (states `changed`, `unsynced`,
`gone`, `stale-parser`; a parse failure is suffixed `, parse-error`, its raw text going to the log). Any drift yields one
`graph-drift` finding in Execution: title `Coordination graph is behind the files (N file[s])`; detail `count` and `files`
(`path (state)` entries, at most 20 and within the 600-character clip, then `+N more`; the text is unchanged by `paths`).
Each path shown, in `files` and in `paths`, is `redact(plain(path, 200))`: a credential-shaped file name is masked
(`[redacted]` in place of the recognised part), as in an Initiatives row's `docs`. `paths` lists, in drift order and at
most 20, the files `_whole` accepts: `is_whole_path`, `plain(path, 200) == path` (so
a name with padded or doubled whitespace, which `files` would collapse, is not offered) and not a parse-error file (a note
starting `does not parse`). A parse-error file is therefore in `files` but never in `paths`, in both findings. When any drifted file is a review,
requirement or ledger, a second `graph-drift` finding goes to Waiting: `Waiting list may be incomplete: the graph is behind
N file[s] it reads`, detail `count`, `files` (states without the parse-error suffix), and `paths` computed the same way over
those files. Sentinel: a graph with no `Source` rows while the tree has covered files is
`graph-unreadable`, never a clear.

### 5.4 Health probes

A probe that ran and got a bad answer yields one finding (`probe_resp.unhealthy_result`): kind `service-unhealthy`, title
`<source> is unhealthy: <reason>`, detail `reason` and a fixed `hint` (`probe_resp.HINTS`; empty for a class without one). A
healthy probe has no finding. A probe never raises. A probe the scheduler had to time out is a notice instead (section 2.3).

- **`falkordb-dev`, `ccg-falkordb`** (`RespProbe`). Connect, send the single inline `PING\r\n`, read one line within 3 s; no
  credential is sent. `+PONG` is healthy. `-LOADING` is `loading`. `-NOAUTH` is healthy for `ccg-falkordb` (an authenticated
  server that answers is alive) and `bad-reply` for `falkordb-dev`. No reply in time is `timeout`; reset or broken pipe after
  connecting is `bad-reply`; any other connection error (refused, unreachable, unresolvable) is `refused`; any other reply
  is `bad-reply`.
- **`falkor-chat`** (`HttpHealthProbe`). `GET <DASHBOARD_FALKOR_CHAT_URL path>/health` over plain `http` (no proxy, no
  redirect following), 4 s whole deadline. 200 is healthy; 5xx `http-5xx`; any other status `bad-reply`; a malformed
  reply `bad-reply`; timeout `timeout`; connection error `refused`; a non-`http` or unparsable URL `invalid-config`.
- **`cypher-mcp`** (`CypherMcpProbe`). Execs `<repo_root>/cypher-mcp/docker-run.sh` directly (no shell) in its own process
  group, cwd `/`, with an environment built from scratch: `PATH` (`DASHBOARD_PATH`), `HOME`, `CYPHER_MCP_NO_AUTOBUILD=1`,
  `FALKORDB_HOST`/`FALKORDB_PORT` from the `cypher` entry of `DASHBOARD_MCP_CONFIG` when present and valid
  (`^[A-Za-z0-9.-]{1,253}$`, port 1-65535), and `DOCKER_HOST`/`DOCKER_CONTEXT` when configured. The config file is a
  tripwire, never an exec source: its `command`/`args` must equal `bash -c 'exec "$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"'`.
  The session speaks newline-delimited JSON-RPC: `initialize`, `notifications/initialized`, `tools/call query` with `GRAPHS`,
  then `RETURN 1` on `coordination` if listed, else the first listed graph. Healthy only when the `GRAPHS` text starts with
  `graphs=` and lists at least one graph, and the `RETURN 1` text starts with `graph=`. The whole protocol is bounded by
  `min(6 s, timeout - 6 s)` (at least 0.1 s); afterwards stdin is closed, 3 s grace, SIGTERM to the group, 2 s, SIGKILL to the
  group. Child output is capped at 1 MiB per line and 8 MiB total.

### 5.5 Test-seams check

With `DASHBOARD_TEST_SEAMS=1`, `test-seams` always reports a Health finding of kind `test-seams-enabled`, title `Test seams
enabled: this service can be steered by environment`, and startup logs a warning.

### 5.6 Initiatives (`checks/initiatives.py`, `checks/efforts.py`, `checks/gitdates.py`)

One cycle opens the graph through `readonly.connect_readonly`, reads the registry without lock or write, and runs in order:
`collect_waiting`, `collect_blocked` (the section 5.1 and 5.2 collectors, run again so a failure here never makes the
Summary unreadable), the unit read (every unit of every ledger, archived included, with its status token and `Needs`), the open
backlog item read, the document scan, the history read and one git pass. A failure of the graph, the registry or anything
unexpected makes the whole section unreadable with one reason class (`checks.coordination.reason_for`; a degraded registry is
`registry-unreadable`); a failed git read does not (section "Last changed" below). Every free-text field passes through
section 7's `free_text`.

**Efforts and documents.** An effort is a registered, non-retired `F` item. Documents are the regular `*.md` files under
`<c>/docs/{requirements,plans,test-plans,test-reports,reviews,manuals}/` of the repo root and of each top-level component
(`node_modules` pruned); the header is parsed from the first 16 KiB, files are opened non-blocking and only when regular, and a
symlink, even one inside the root, is neither read nor counted.

- **Link rule.** A document whose header (`Item:`, `Aliases:`, `Tracks:`) names registered features belongs to exactly those
  efforts; one that names none belongs to the effort whose slug it shares (file stem with at most one role suffix `-ml -graph
  -rca -impl -report -coordination -security` removed, with or without trailing digits). Header tokens resolve through the
  registry in the document's scope; a bare legacy ID that does not resolve there is tried in each home of its namespace and
  counts only when exactly one registered feature owns it; unknown or ambiguous tokens are ignored, never prefix-matched. A
  header naming more than 8 efforts names none (the document falls to the slug rule). A document may belong to several efforts.
- **Ledger.** A matched `plans/<slug>-coordination.md` is a ledger only when its head holds a unit table (`Unit` and `Status`
  columns) or the graph has unit rows for it; otherwise it is an ordinary plan.
- **History files.** `docs/HISTORY.md`, `<top>/docs/HISTORY.md`, `<top>/kaizen/history.md`,
  `<top>/<sub>/kaizen/history.md` and `<top>/<sub>/docs/HISTORY.md`, regular files only; at most 4 MiB of a file is read
  (later headings are unseen) and a line is cut to 8,192 characters before its headings are parsed.
- **Open backlog item.** An open graph item whose ref equals one of the effort's identity strings or is a descendant of one
  (`<ID>-S01`; the hyphen keeps `GAL-F0005` apart from `GAL-F00050`) and whose marker word is not `rejected`. A feature ID cited
  only inside an item's marker text does not make the item the effort's.
- **Live unit.** A unit of a matched, non-archived ledger with token `queued`, `in-flight` or `paused`.

**Stage** is the highest signal present, in the order Requirements < Design < Building < Testing < Delivered < Archived; null
(rendered "not recorded") when none is.

| Stage | Signal |
|---|---|
| Requirements | a matched `requirements/` document |
| Design | a matched `plans/` document that is not a ledger |
| Building | a matched ledger with a unit whose token is `in-flight`, `paused`, `delivered`, `gated` or `accepted` |
| Testing | a matched `test-plans/` document (a test report neither adds nor removes it) |
| Delivered | a delivery-shaped heading (`coordgraph.history.delivery_headings`) in a history file naming the effort through the registry, **and** no open backlog item **and** no live unit |
| Archived | at least one matched document is `archived` and every matched document is `archived` or `superseded` |

Every signal but Archived is monotone (a started unit never returns to `queued`; headings are append-only). Delivered reads the
open items and live units now, so reopening an item moves the effort back; a heading that merely names the feature (a phase
delivery of a larger effort) never hides an open effort. Archived is read now: a new active document returns the effort to its
earlier stage.

**Progress** counts every unit of every matched ledger: `done` = `accepted`; `inFlight` = `in-flight`, `paused`, `delivered`,
`gated`; `notStarted` = `queued`; `other` = `abandoned`, `unknown`. Null without unit rows. **Blocked** is recorded (not null)
when a unit of a matched ledger has `Needs` recorded or an open item of the effort has `Depends on`; `by` holds the `waiting
on` text of the `blocked-unit` findings on the effort's ledgers and the `blocked-item` finding of its open items, at most 5.
**Waiting** holds the title of each `waiting` finding (section 5.1) whose `ledger`, `requirement` or `review` path is one of the
effort's documents, at most 5; a finding about a path no matched document names belongs to no effort. Page 2 drops the
`unplanned-requirement` line for an effort that has a live plan (a matched `plans/` document that is not archived or
superseded, has no role suffix and is not a ledger), while page 1 looks for a plan named after the requirement's slug only and
may still show it.

**Last changed** is the newest commit date of the effort's documents, or, for a document modified, staged or untracked in
the working tree, the newer of its commit date and its file modification time; the effort takes the newest over its
documents. Six read-only git calls per cycle cover the documents' directories (never one call per file); each is an
argv list with no shell, stdin closed, its own process group, `--no-pager --no-optional-locks --no-replace-objects
--literal-pathspecs`, a `--` before the pathspecs, and `-c core.quotePath=false -c core.fsmonitor=false -c
log.showSignature=false -c core.excludesFile=/dev/null`. The verbs are `rev-parse` (`--is-shallow-repository --show-toplevel`,
then `--verify --quiet HEAD`), `config -z --name-only --get-regexp '^filter\.'` (a name listing only), `log --no-renames
--no-ext-diff --format=%x00%cI --name-only`, `ls-files -z -m -o --exclude-standard` and `diff-index --cached --name-only -z
HEAD`; any other verb is refused before a process starts. Every configured `filter.<name>` driver found by the listing is
emptied (`clean`, `smudge`, `process`, `required=false`) on the calls that could run it, because comparing a touched file
would otherwise run the repository's own filter program. The environment is built from scratch (`PATH` = `DASHBOARD_PATH`,
`HOME`, `LC_ALL=C`, `GIT_OPTIONAL_LOCKS=0`, `GIT_TERMINAL_PROMPT=0`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`; never
`os.environ`). One deadline of `min(5, max(0.1, timeout / 2))` seconds covers all calls, and a call's stdout is capped at 4 MiB.
A commit date is the committer date (`%cI`: a rebase or amend re-dates it).

- **Not recorded, with no notice** (the date is null for every document, nothing is guessed): no `.git` entry at the root (a
  worktree's file counts); a shallow repository; `--show-toplevel` not equal to the root after `resolve()` on both sides (a
  copy nested in another repository); no commit yet; a filter name that cannot be neutralised; an unusable wall clock. The reason
  goes to the log.
- **Not recorded per document:** a stamp that is naive, unparsable, non-finite, before 2000-01-01 or more than 3,600 s after
  `wall()` is rejected, never clamped to "now", and one such commit date makes the document not recorded (an older good date
  is not substituted); a bad file time does the same for a dirty document. The newest commit date is the maximum over all its
  commits, not the first in log order.
- **Failure, with the `git unreadable: <reason>` notice:** no `git` on `DASHBOARD_PATH` is `invalid-config`; a timeout is
  `timeout`; a non-zero exit (git's ownership refusal included, since the global configuration that could hold `safe.directory`
  is disabled) or output over the cap is `unexpected`. Rows survive with `changed: null`.

**Own deadline.** The document scan, the history read and the effort loop stop cooperatively at `0.4 x` the check timeout. A cut
scan or history read leaves every effort unrecorded (a partial scan could claim Archived); a cut loop leaves only the efforts
not reached unrecorded. Either adds the notice `initiatives incomplete: timeout`; the git pass keeps its own budget.

**Bounds the page relies on.** More than 2,000 rows, or any field above the caps of section 2.5, fails page 2 only with the
`unexpected reply` text (section 12).

### 5.7 Shop spending (`checks/shop_spend.py`)

The shop (`falkor-chat`) counts its paid model calls in a SQLite file, `DASHBOARD_SHOP_SPEND_DB`. Its contract is
`falkor-chat/server/falkorchat/spend_schema.sql`: `PRAGMA user_version` (1), then the views `spend` and `notices`; money is in
billionths of a US dollar, times in UTC milliseconds. The check computes no total of its own. It opens the file with
`mode=ro` and `query_only`, reads both views in one transaction and waits at most 2 s for a lock.

- **`spend-warning`**, one per open notice of a spending step, lowest step first. Title `Shop spending passed US$<step>, now
  US$<total>`; detail `total at that step`, `passed at`, `calls of unknown cost`, `to dismiss`.
- **`spend-unknown`**, at most one: title `<N> shop call(s) of unknown cost, known total US$<total>`; detail `latest at`,
  `to dismiss`.
- `to dismiss` is `falkor-chat/scripts/shop_spend.sh --dismiss <id>`, run from the repo root; with the path set, it is prefixed
  `FALKORCHAT_SPEND_DB=<quoted path>`, and a path that cannot be shown whole gives words instead of a cut command.
- A file not found at the **default** path, with no broken link on the way, means nothing was counted: no finding. A missing
  file at a **set** path, a non-regular file, another version, a locked or damaged record or a non-conforming value gives the
  notice `shop-spend unreadable: record-unreadable`. A record whose writer was killed while saving stays unreadable until the
  shop or `shop_spend.sh` reads it.

## 6. Failure vocabulary

### 6.1 Fixed classes only

`/api/state` carries no raw failure text: no exception message, stderr, host path or URL. Failure reaches it only as a member
of `model.REASON_CLASSES`; raw text goes to the service log.

### 6.2 Paths

Paths in findings are repo-relative.

### 6.3 Reason classes

`timeout`, `refused`, `bad-reply`, `loading`, `http-5xx`, `image-not-built`, `docker-unreachable`, `command-changed`,
`invalid-config`, `registry-unreadable`, `graph-unreadable`, `record-unreadable`, `parse-error`, `no-fresh-result`, `unexpected`.

`cypher-mcp` specifics: an unreadable or non-object `cypher` entry, a bad host or port is `invalid-config`; a changed
command is `command-changed`; no `docker` on `DASHBOARD_PATH` is `docker-unreachable`; a child that exits or closes stdin is
classified from its stderr (`docker-unreachable`, `image-not-built`, else `bad-reply`); no reply in time `timeout`;
non-JSON, error reply or an exceeded cap `bad-reply`; a tool error or non-conforming text is `refused` when it mentions
`refused`, `unreachable` or `connect`, else `bad-reply`; a `GRAPHS` listing no graph `refused`; a failure to start the process
`unexpected`. Any edit under `cypher-mcp/` changes the image tag, so the probe reports `image-not-built` until
`cypher-mcp/build.sh` runs.

## 7. Text safety and redaction

Every field built from ledger, review or backlog text passes through `waiting.py`:

- `strip_controls`: removes ANSI escape sequences and C0/C1 control characters, and every character that renders as nothing
  or a blank, then collapses all whitespace to single spaces. The invisible class is defined by rule: Unicode category `Cf`,
  `Zl` and `Zp`, the Default_Ignorable_Code_Point set (Hangul fillers, variation selectors, tag characters, Khmer inherent
  vowels, Mongolian selectors, soft hyphen, bidi marks and isolates, zero-width characters, `U+FEFF`), the ideographic space
  and the braille blank; kept are the `Cf` characters that draw a visible mark (Arabic, Syriac and Kaithi number
  signs). Display and redaction share this one view, so an emoji ZWJ sequence or `U+FE0F` loses its joiner or selector.
- `redact`: replaces with `[redacted]` a PEM block (to its end marker, or to the end of the text), `AKIA...`, `sk-...`, `gh[pousr]_...`
  and `xox[abprs]-...` and `glpat-...` tokens, an `AKIA` key split by spaces, the password of `scheme://user:pass@host`, a JWT (`eyJ...eyJ...`), `Bearer <token>`
  (when the value has a digit, or is 8+ characters mixing case or separators), `password|passwd|pwd|api_key|secret|token`
  `=value` forms of 4+ characters and the same keys with `:` when the value is 8+ characters mixing letters and digits (the key
  name stays; at most 40 word characters or hyphens may precede the keyword), and runs of 32+ characters of `[A-Za-z0-9+/_=-]` that mix digits and
  letters unless every separator-delimited segment is a short (at most 24 characters) wordlike token. This includes hex
  hashes that contain a digit.
- `free_text` (controls, redaction, emphasis markers `**x**`, `__x__` and backticks dropped, clipped to 600) is applied to:
  a question, status text, a verdict, a backlog item's title, and, on the Initiatives page, an effort's title, its `waiting`
  lines and its `blocked.by` entries (clipped to their row caps). `plain` (controls and clip only, **never redacted**) is
  applied to paths, slugs, refs, ids and statuses, with two display exceptions that apply `redact` to a credential-shaped
  file name: a document path in an Initiatives row's `docs`, and every path of a `graph-drift` finding (`detail.files` and
  `paths`, section 5.3). Whitespace is collapsed first (at most 100,000 characters read), then at most 4,000 characters are examined.

**Known limits (best effort).** Not masked: UUIDs, runs of only letters or only digits (including an all-letter hex run),
`ASIA...` keys, `Basic <base64>`, `Token <value>`, `pass=value` forms, a bearer value that is a short
plain word, a colon value under 8 characters or of one character class (`password: 12345678`, `password: Abcdefgh`), a keyword preceded by an unbroken run of 41 or more word
characters, and any secret placed in a path, slug or ref. Do not put secrets in ledger questions.

## 8. Read-only guarantee (four layers)

1. **Server side.** The coordination graph is read through `GRAPH.RO_QUERY` only, which FalkorDB refuses for any write.
2. **No write path in code.** `readonly.ReadOnlyGraph` exposes `ro_query` and no other method, is immutable, and passes a
   server-side query timeout of 8 s; `readonly.connect_readonly` opens the connection with 2 s connect and 5 s socket
   timeouts. The other probes send only `PING`, `GET /health` and two constant MCP queries. The spending record is opened
   `mode=ro` (section 5.7). The Initiatives page also reads the
   repo's documents (regular files only, opened non-blocking) and runs read-only `git` over them (section 5.6: a fixed verb
   set, a scratch environment, every configured filter driver neutralised, bounded output and time). The work-item registry is read by
   `identity_ro.ReadOnlyIdentity` from the journal and tracked files with no lock and no write (one retry for a torn read;
   failure degrades to `registry-unreadable`); coordgraph's locking loader is never called. `wilib` is imported from the
   pinned `skills/work-items/scripts` only, its origin asserted at startup.
3. **HTTP.** GET and HEAD only; the page has no control that changes data and no fetch that mutates. The only controls are
   the static menu and the sort and filter controls of the Initiatives page (section 12); none sends a request.
4. **Static guards and wire test** (`dashboard/tests/test_guards_readonly.py`; credential guards `AUTH_GUARD` in `dashboard/tests/test_probe_resp.py` and a no-`AUTH` wire assertion): `subprocess` only in `checks/probe_mcp.py` and `checks/gitdates.py` (whose argv builder refuses any verb outside the pinned set), `falkordb`
   only in `checks/coordination.py` and `readonly.py`, `sqlite3` only in `checks/shop_spend.py`, `wilib` only in `identity_ro.py`, `coordgraph` only under `checks/`
   and `identity_ro.py`; calls and tokens such as `execute_command`, `os.system`, `eval`, `GRAPH.QUERY`, `read_state`,
   `flock` are banned; a recording server asserts only read commands reach the graph.

This is not a credential-level guarantee: the database account itself is not read-only.

## 9. Configuration

Environment only, read once by `config.load`, all optional. Unknown `DASHBOARD_*` names are ignored. A **set but blank** value
(whitespace only) is refused for every text key except `DASHBOARD_ALLOWED_HOSTS` (blank means no extra names) and
`DASHBOARD_TEST_SEAMS` (anything but `1` is off).

| Key | Default | Rule |
|---|---|---|
| `DASHBOARD_BIND` | `0.0.0.0` | listen address |
| `DASHBOARD_PORT` | `8300` | plain ASCII integer, at most 9 digits, 1-65535 |
| `DASHBOARD_REPO_ROOT` | repo containing the component | repo whose files and `cypher-mcp/` are read and run |
| `DASHBOARD_CYCLE_S` | `15` | seconds, 1-55 (`nan` refused) |
| `DASHBOARD_CHECK_TIMEOUT_S` | `12` | seconds, 1-55 |
| `DASHBOARD_ALLOWED_HOSTS` | none | comma list, lowercased, extra Host names |
| `DASHBOARD_MAX_CONNECTIONS` | `32` | integer 1-1024 |
| `DASHBOARD_FALKORDB_DEV_HOST` / `_PORT` | `127.0.0.1` / `6379` | probe target |
| `DASHBOARD_CCG_HOST` / `_PORT` | `127.0.0.1` / `6390` | probe target |
| `DASHBOARD_FALKOR_CHAT_URL` | `http://127.0.0.1:8200` | `/health` of this URL is probed |
| `DASHBOARD_COORD_HOST` / `_PORT` / `_KEY` | `127.0.0.1` / `6379` / `coordination` | coordination graph |
| `DASHBOARD_MCP_CONFIG` | `<repo_root>/.mcp.json` | read for the `cypher` entry only |
| `DASHBOARD_SHOP_SPEND_DB` | `~/.local/state/graphmind-ai-lab/spend.sqlite3` | absolute path of the shop's spending record (section 5.7); whoever moves the shop's `FALKORCHAT_SPEND_DB` sets this too |
| `DASHBOARD_DOCKER_HOST`, `DASHBOARD_DOCKER_CONTEXT` | unset | forwarded to the probe child |
| `DASHBOARD_PATH` | `/usr/local/bin:/usr/bin:/bin` | the `PATH` of the cypher probe child and of the `git` the Initiatives page runs (a `git` outside it gives the `git unreadable: invalid-config` notice); when set, each `:` entry must be an absolute existing directory equal to its own realpath (no symlink, so `/usr/bin`, not `/bin`); the unset default is not validated |
| `DASHBOARD_TEST_SEAMS` | unset | `1` turns seams on |
| `DASHBOARD_CYPHER_COMMAND`, `DASHBOARD_CYPHER_ENV` | unset | whitespace-split argv and `KEY=VALUE ...`; set without seams is refused, even if blank |

Further refusals: any `COORDGRAPH_*` variable in the environment (coordgraph would read `COORDGRAPH_WI_ROOT` into
`sys.path`); `cycle + timeout + 10 + 1 > 55` (cycle 33 with timeout 11 passes at exactly 55; cycle 40 with timeout 12 is
refused); any registry error (duplicate source, empty areas, dependency cycle) or a `wilib` imported from outside the pinned
directory.

## 10. Startup, exit codes and logging

`python -m dashboard` takes no arguments (any argument exits 2). Order: load config, build and validate checks, bind, start
scheduler, watchdog and server. A refusal prints `dashboard: refusing to start: <why>` to stderr.

| Exit | Meaning |
|---|---|
| 0 | stopped by SIGTERM or SIGINT |
| 1 | the port cannot be bound (`dashboard: cannot listen on ...`), or the watchdog exit (section 3.6) |
| 2 | refused configuration, argument, registry, or a check that cannot be built |

Logs go to stderr as `LEVEL logger: message`, with no time. Started by `dev-env`, stderr and stdout are appended to
`~/.local/state/graphmind-ai-lab/dashboard.log`, a startup refusal included, and not to the journal.

## 11. Deployment

- `run.sh` resolves everything from its own location, requires `dashboard/.venv` (else exits 1 pointing at `setup.sh`),
  unsets every `COORDGRAPH_*` variable, and runs `.venv/bin/python -I -m dashboard "$@"` (isolated mode: no `PYTHON*`
  variables, no user site, no working directory on `sys.path`).
- `dev-env/dev-env start` runs `run.sh` in the transient systemd **user** unit `graphmind-dashboard`, and `dev-env/dev-env stop`
  ends it with the other services (`dev-env/docs/DESIGN.md`). No unit file is installed and nothing starts the dashboard at boot or
  login. `run.sh` by hand runs it in the foreground, with no unit around it.
- The unit's environment is built from scratch and holds six `DASHBOARD_*` keys: `DASHBOARD_BIND`, `DASHBOARD_PORT`,
  `DASHBOARD_FALKORDB_DEV_PORT`, `DASHBOARD_COORD_PORT`, `DASHBOARD_CCG_PORT` and `DASHBOARD_FALKOR_CHAT_URL`. Every other key keeps
  its default, whatever the caller's shell sets (so the spending record is read at its default path). `DASHBOARD_TEST_SEAMS` is not among them and does not appear in `run.sh`.
- After a failed end, a watchdog exit or a taken port included, the unit starts the process again after 5 s, at most 5 starts in
  300 s. A refused configuration (exit 2) and a clean end (exit 0) are not restarted. Systemd does not poll `/healthz`; recovery of
  a dead poller is the watchdog exit.
- The unit's sandbox and resource settings have one home, `DASHBOARD_PROPERTIES` in `dev-env/devenv/launch.py`. `PrivateTmp`,
  `ProtectKernelTunables` and `ProtectControlGroups` are set but protect nothing on this system, so the process sees the shared
  `/tmp`. `ProtectKernelModules` and `CapabilityBoundingSet` are left out: the user manager refuses them and the unit would not
  start. `KillMode=control-group` ends every process of the unit at a stop, a leaked `docker run` included.
- The process runs repo code unattended each cycle (`coordgraph`, `wilib`, `cypher-mcp/docker-run.sh`, and `git` over the
  repo with its filter drivers neutralised); the trust domain is
  the one agents already hold. Binding `0.0.0.0` without login is a stakeholder decision; exposure is in `dashboard/README.md`.

## 12. Page contract (`web/`)

Vanilla JS, no framework; every dynamic string is set with `textContent`; no markup is built from data. Two views in one
document (`web/index.html`, `app.js`, `guidance.js`, `initiatives.js`, `style.css`), one poller.

- **Pages and route.** `<header class="top">` holds a `<nav aria-label="Pages">` with two static links, `#summary` and
  `#initiatives` (outside `<main>` and every `<details>`; no script assigns an `href`, no link leaves the origin). The route is
  the URL hash; an empty or unknown hash is the Summary. `app.js` listens to `hashchange`, shows `#areas` or
  `#initiatives-view`, sets `aria-current="page"` on the active link and moves focus to that view's heading. The nav precedes
  the rows in tab order. No server route exists for page 2 (section 3.1 is unchanged).
- **Polling.** `GET /api/state` with `cache: no-store`, `credentials: omit`, an 8 s abort. The next poll is scheduled when a
  request finishes, after `pollS` clamped to 5-60 s (10 s before any data). A new request aborts one in flight. Becoming
  visible again triggers an immediate fetch.
- **`valid()` gate.** A body is drawn only when `schemaVersion` is 1, `stale` is a boolean, `ageS` a finite number >= 0,
  `pollS` a number, and the three areas are present with the expected ids; each area has a known `state`, string-typed
  findings (`area` equals the area id, `cause` null or string, `detail` all strings), notices, `coverage` as strings, and
  `count` equal to uncaused findings plus notices; a finding's `paths`, when present, a list of strings (anything else, including `null` or a non-string entry, fails the gate); `clear` needs no findings or notices, `problems` at least one finding,
  `unreadable` at least one notice. This gate ignores the `initiatives` key. Anything else is the failure `unexpected reply`; a
  render exception drops the data the same way. Failure texts: `server answered <status>`, `unexpected reply`, `no answer within 8 s`, `server unreachable`.
- **Banner** (a full-width `role="alert"` bar above the header, text prefixed `⚠ `): on a fetch failure, `Cannot get current
  data (<why>). What is shown may be out of date.`; when `stale` is true or `ageS > 45` (the flag is not trusted alone), `Data
  is out of date: the oldest check is N s old. Nothing shown is current.` While a banner shows, a `clear` area reads `Status
  not current` instead of `Nothing to report`. Before the first answer the areas read `Loading`, or `No data` after a failure.
- **Theme.** Always dark (`color-scheme: dark`, no `prefers-color-scheme` branch), system sans font stack (plus one monospace stack on `.cmd` only, see Problem guidance), no web font or asset.
  Page 2 uses the same tokens; its own rows use the sans stack only, and the monospace stack appears only on `.cmd` inside the
  guidance of a copied drift finding or notice. Colour is reserved for problems: page, cards, rules and text are near-neutral greys; urgent rows use a coral family,
  routine rows a sand family, the banner amber; the focus ring (3 px `:focus-visible` outline) is the one non-problem accent.
  Each area is a card; a clear area shows only its heading and `Nothing to report` (no label, glyph, chip or accent).
- **Urgency.** Every finding and notice row is urgent or routine. Urgent: `service-unhealthy`, `graph-drift`,
  `test-seams-enabled`, `question`, `spend-warning`, `spend-unknown`, every notice, and any kind the page does not know (fail loud). Routine:
  `unplanned-requirement`, `needs-changes`, `blocked-unit`, `blocked-item`, and any finding carrying a `cause`. The tier is
  never carried by colour alone: each row has a text label (`▲ Urgent` / `○ Routine`, shown in capitals), and urgent rows sort
  first. Within an area the order is urgent roots, then routine roots (original order inside a tier), with each caused
  finding directly under the root whose `source` equals its `cause`.
- **Rows.** A finding row is a `<details>` whose summary reads: disclosure glyph, tier label, a short **lead**, and a
  secondary line. The lead is at most 80 characters (clipped with `…`; a fallback row, shown by its full title, is not clipped); the full path, slug or ref is always on the secondary
  line, unaltered. Leads and secondary lines by kind:

  | Kind | Lead | Secondary line |
  |---|---|---|
  | `service-unhealthy` | the title without its `: <reason>` tail | `reason`, `hint`, and `caused by <source>` when caused |
  | `graph-drift` | the title | `Open for the list of N files` (the list is in the detail) |
  | `test-seams-enabled` | the title | `hint` |
  | `question` | the question text from the title | `<unit> · <ledger>` |
  | `unplanned-requirement` | `Requirement has no plan · <file name without extension>` | `requirement` |
  | `needs-changes` | `Review needs changes · <file name without extension>` | `review` |
  | `blocked-unit`, `blocked-item` | `Blocked work · <unit or ref>` | `<unit or ref> waiting on <waiting on>` |
  | `spend-warning`, `spend-unknown` | the title, whole | none |
  | notice | `Cannot read <source>` | the notice text |

  A question whose text holds a path-shaped token (a word with two or more slashes, or a slash and a file extension) leads
  with `Question from <unit>`; prose such as `A/B` stays. A row whose title or `detail` keys do not match its kind's shape
  (a required key missing or empty) falls back to the full title as the lead with no secondary line, in the kind's tier.
  The expanded detail lists the `detail` rows, then `source`, then `caused by` when set, and a `title` row only when the lead
  was clipped, then the guidance block (see Problem guidance). A notice row is a `<details>` whose summary is the same row
  text and whose body is its guidance block.
- **Count and overflow.** An area heading is the title alone; its count chip is a sibling with `role="img"` and an
  `aria-label` of `N problem(s)` plus `, K urgent` when any, tied to the section by `aria-describedby`. The chip is coral when
  the area holds an urgent row or a notice, sand otherwise, and the count text is the cue. At most 8 rows are listed per
  area, chosen after sorting, so a routine row never hides an urgent one; the rest, and coverage lines, sit in a drill-down
  `<details>` labelled `N more`, `N more (K urgent)` when a hidden row is urgent, plus ` and coverage`, or `Coverage`.
  "Updated" shows the time of the oldest result (now minus `ageS`). Areas appear in id order Waiting, Execution, Health.
- **Pinned visual invariants** (browser tests over the fixtures): every text element and every `::before`/`::after` glyph is
  at least 4.5:1 against its effective background, with no large-text exemption; the chip edge, tier bar and focus ring at least
  3:1; the clear page has no colour beyond near-neutral greys (OKLab chroma under 0.03) and fits 1366x640 without a vertical
  scrollbar, nav included (page 2 scrolls; the fit rule is for the clear Summary); one font family on the clear page (the system sans stack; the monospace stack appears only on `.cmd`, absent there), at most six font sizes (four are used), and every margin, padding and gap a multiple of 4 px;
  the background is dark under both colour-scheme preferences;
  with guidance open, exactly two families: the sans stack everywhere and one monospace stack on `.cmd` only.
- **Fixtures and evidence.** `tests/fixtures/state_kinds.json`, `state_kinds_unreadable.json`, `state_drift.json` and the `state_initiatives*.json` files are produced by
  `tests/gen_fixtures.py` from the real checks' output through `compose`, and a test fails when any differs from a fresh
  run (the page depends on title shapes and `detail` keys the contract does not promise). `tests/qa/screenshots.py` writes
  the sign-off screenshots and a manifest (Chromium version, resolved font) under `docs/test-reports/dashboard-restyle-evidence/`.
- **Problem guidance.** `web/guidance.js` (a plain script loaded before `app.js`, exposing one global, `Guidance`) holds the
  table that says, per problem, what it means, how to fix it and why it matters. Keys: `finding:<source>|<reason or kind>`
  (a `service-unhealthy` finding uses its `detail.reason`, any other finding its `kind`), `notice:<source>|<reason>` (the
  reason parsed from the notice text the producer writes, `compose._notice`, including its source label),
  `banner:stale`, `banner:fetch-failed`. A `*` source (`finding:*|<reason>`, `notice:*|<reason>`) is the wildcard tried after
  the specific key. An entry is `{means, fix: [...], why}`; each `fix` item is `{words}`, `{cmd}` or `{syncPaths, lead,
  else}`. An unknown pair, a malformed entry, or a missing or throwing `Guidance` (`app.js` guards with `typeof Guidance`
  and a try/catch) renders the one line `No specific guidance for this kind of problem yet. See dashboard/README.md.` and
  never costs the row. Every reason a check can produce has an entry or is covered by a wildcard (a test scans the
  checks' source, including `initiatives` and `git` crossed with every reason class, and fails on the fallback for any such
  pair); a new finding kind needs none. Page 2 adds the entries `notice:initiatives|graph-unreadable`,
  `notice:initiatives|registry-unreadable`, `notice:git|invalid-config` and `notice:initiatives|timeout`. A notice of the shape
  `<source> incomplete: <reason>` (the `initiatives incomplete: timeout` notice) is looked up by its exact key only, with no
  `notice:*|<reason>` wildcard, since a wildcard says a source's state is unknown; so `git incomplete: timeout`, which has no
  exact entry, shows the fallback line.
  - **Where it shows.** Inside each finding and notice `<details>`, and inside the banner's `<details>` (the bar's text is
    its `<summary>`, so the alert is announced once and closed guidance is not read). A block is a `<dl>` labelled `What it
    means`, `How to fix it`, `Why it matters`. Open state and focus survive the per-poll rebuild: notice keys are
    `<area>:notice:<source>`, the banner's is `banner`. Expanding or collapsing makes no request.
  - **Commands.** A command is selectable text only: a `<code class="cmd">` (`display: block`, `user-select: all`, monospace)
    inside the block, never run by the page. Inside a row, notice or banner, and in a guidance block, there is no control and
    no link (no button, form, link or input); the only controls on the page are the static menu and the Initiatives controls
    below, outside every expandable row. Fixed commands are nine: the repo scripts `cpg/infra/ccg-falkordb.sh up` and `status`,
    `falkor-chat/scripts/start_falkordb.sh -d`, `falkor-chat/scripts/shop_spend.sh`, `cypher-mcp/build.sh` (which builds an image)
    and `dev-env/dev-env start` (the fix for the agents' chat server); `systemctl --user stop graphmind-agents-server`, only for
    that server when it is stuck, whose text says that it cuts off what the server is still doing; and `docker ps` (twice, one
    filtered to `falkordb-dev`). The scripts exist and are executable; none wipes a store or rebuilds the coordination graph. A `syncPaths` item shows its `lead` and one command per whole path in `paths` (at most 20), and shows its
    `else` words, which describe `sync --changed`, whenever the finding's `detail.count` is not a number, exceeds the commands
    shown, or no command was built.
  - **`syncCommand(path)`** returns `coordination-graph/coordgraph.sh sync --confirm coordination '<path>'`, the path
    single-quoted with each `'` written `'\''`, and returns nothing (words only) when the path: is not a string or is empty;
    exceeds 200 code points; holds any character outside printable ASCII (0x20-0x7e); holds a backslash; contains the literal `[redacted]` (the server's mask token, not a file name); starts with `-`;
    starts or ends with a space; or has an empty, `.` or `..` segment (which also refuses a leading or trailing `/`). Spaces
    inside a name and parentheses are allowed.
  - **Table text.** Plain text: no markdown backtick, no wipe, `down` or rebuild verb next to `--confirm`, `--force` or
    `--yes`; a rebuild is described in words only.
  - **Safety.** Every guidance node is built with `createElement` and `textContent`; untrusted notice text, reason, kind and
    source reach only map lookups.
- **Stability.** The DOM is rebuilt only when the content signature changes (the signature covers the areas, the `initiatives`
  section and the page-2 choices); the set of opened `<details>`, keyed by area and finding id (notices by area and source,
  the banner by `banner`, an effort by `init:<id>`, the folded section by `init:section`, the coverage line by
  `init:coverage`), and keyboard focus survive a rebuild.
- **Initiatives page** (`web/initiatives.js`, a plain script loaded before `app.js`, one global `Initiatives` with `valid` and
  `render`; `app.js` calls it inside `try/catch`, so a missing or throwing module costs page 2 only). `app.js` hands it its
  own helpers as one context (`el`, `details`, `findingItem`, `noticeItem`, `guidanceFor`, `clip`, the open set and a
  `notCurrent` flag that is true while the shared banner says the data is stale or failed); none is duplicated.
  - **Strict gate** (`Initiatives.valid`, run before drawing). Known `state` and `staleDays` (1-3650); at most 2,000 rows with
    unique IDs; every row field of the right type, enum and cap of section 2.5; `state` consistent with `stage`; `ageDays`
    null exactly when `changed` is, and `changed` a UTC stamp; for an open row `stale` equals `ageDays >= staleDays` and
    `flagged` equals blocked, waiting or stale; non-open rows neither stale nor flagged; `coverage` five non-negative
    integers, each equal to the rows' own count; at most 100 findings (each a valid finding, text at most 2,000 characters)
    and 20 notices; an `unreadable` section holds no rows and at least one notice. Otherwise page 2 alone shows `Cannot show
    initiatives: unexpected reply`. A section absent from the reply reads `No initiatives data from the server.`; before data,
    `Loading` or `No data`.
  - **Static controls**, outside rows and never rebuilt (focus and an open menu survive a poll): `Sort` (Default, Stage,
    Component, Last change), `Stage` (`With a recorded stage` default, `Everything`, the six stages, `No recorded stage`),
    `Component` (`All components` plus the components present, repopulated only when that set changes) and a checkbox `Blocked
    or waiting on me`. No button, form or reset: the "All" values reset. They change only what is shown and send no request.
  - **Order and sections.** Default order is the server's (flagged first, newest change first, undated last, ties by ID); an
    explicit sort applies inside each section (Stage in pipeline order, null last; Component A-Z; Last change newest first,
    undated last; ties fall back to the default order). Open efforts are the main list; delivered and archived efforts sit in
    one collapsed `Delivered and archived (N)` section the page never opens. The checkbox filters on a non-empty `blocked.by`
    or a `waiting` line (not on stale).
  - **Hidden count.** With Stage on its default, efforts with no recorded stage are hidden and the line reads `N efforts with
    no recorded stage hidden`, plus `(K flagged)` when K > 0, then `M more hidden by your filter` for every other hidden
    effort (with N = 0 the sentence reads `M efforts hidden by your filter`, and there is no hint), then the hint to choose
    Stage: Everything. A no-stage effort counts in N only when Everything would show it (it
    passes the component and checkbox filters), otherwise in M. Shown (the folded section included) + N + M equals the registered
    features. `Everything` and `No recorded stage` remove the N part.
  - **Coverage line.** A collapsed `<details>` reading `Recorded: stage N of M, progress N of M, what blocks it N of M, last
    change N of M`, which expands to the counts not recorded.
  - **Rows.** A row is a `<details>`: summary = marker (flagged rows only), lead (the title clipped to 80), and a secondary line
    `Stage · Progress · Blocked by · Changed`; the body is a `<dl>` of title (when clipped), ID, component, stage, documents,
    progress, blocked by, waiting on you, changed. A missing fact reads `not recorded` in its slot, never blank or zero (a
    recorded zero reads `0`). `Changed` shows the UTC calendar date and the elapsed age (`today`, `N days ago`). A flagged
    row carries the Summary's routine look (`○ Routine`, a reason `Blocked`, `Waiting on you` or `Stale: N days`, tier bar and
    glyph, never colour alone); delivered and archived rows carry none. Copied drift findings and notices render as on the
    Summary, expandable with guidance. The Summary shows nothing about efforts.
  - **Remembered view.** `localStorage` key `dashboard.initiatives.view.v1`, value `{"v":1,"sort","stage","component","attention"}`,
    written only on a control's change and read at load. Access to `localStorage`, `getItem` and `setItem` are each guarded: a
    blocked store means in-memory defaults. A raw string over 512 characters, non-JSON, a non-object or `v` other than 1 gives
    all defaults; an out-of-set `sort` or `stage` falls back alone; `component` is a lookup key only, kept while data is
    absent and reset to `All components` (stored as `''`, which no component can be named) when it names no current component. The
    record is per origin (another host name or IP has its own) and is rewritten whole by the last tab to change a control; no
    `storage` listener updates another open tab.
- `web/index.html` carries a `<noscript>` notice and has no form, no button, no text input and no inline script. Its static
  elements beyond the Summary are exactly: the two nav links, the three `<select>` controls and the one checkbox. A structural
  allowlist test over every asset (`tests/test_web_page.py`, `html_violations` and `js_violations`) turns red on any other
  element, a duplicate attribute, an off-origin or non-fragment `href`, `ping`/`target`/`download`/`formaction`, `eval`,
  `Function`, `setAttribute` of an event or URL attribute, `window.open`, location navigation, an image or beacon request, a
  non-GET method, or a fetch other than the one poll; a headless-browser inventory checks the same at runtime.
