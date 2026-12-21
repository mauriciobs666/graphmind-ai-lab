# Dashboard — test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** GAL-F0056, GAL-F0057 · **Item:** `GAL-F0056`

## 1. Scope and objective

Black-box acceptance of the running `dashboard/` (view-only summary page, `GET /api/state`, `/healthz`, port 8300): real Chromium, real HTTP, real services or throwaway stand-ins. It extends past the unit gates (`docs/reviews/dashboard-d1.md` to `-d6.md`, `dashboard-security.md`), which own parsing, scheduler, probe and header edge cases; this plan does not repeat them. Execution waits for unit D7a (`dashboard/run.sh`, `__main__`). Results go to `docs/test-reports/dashboard-report.md`, items cited by `TP-NNN`.

References: `docs/requirements/dashboard.md` (FR-1..FR-12, AC-1..AC-9; authoritative), `docs/plans/dashboard.md` (§3.1 definitions, §3.5 budget, §3.6 exposure, §6 strategy, §11 owner check), `REVIEW.md` (evidence bar: every pass line below names the observation that turns it red).

CPG: considered, not relevant — a new component with no `cpg_dashboard` graph; the work is behaviour-level.

## 2. Risk ranking (impact x likelihood)

| Rank | Risk | Items |
|---|---|---|
| 1 | False all-clear or silent staleness: a down source, a dead poller or file drift rendered as "Nothing to report" | TP-050..056, 090, 110 |
| 2 | Secret or hostile text from ledgers shown on an open, login-free LAN page | TP-100, EX-1, EX-2 |
| 3 | Any write path to the graph or services (AC-6) | TP-060, 061 |
| 4 | Freshness over 60 s (AC-1, AC-5), incl. a long-open tab | TP-010, 011, 050..054 |
| 5 | Wrong membership of waiting/blocked lists (definitions §3.1) | TP-040..043, EX-3 |
| 6 | LAN reachability on WSL2 (AC-7), unverifiable by QA alone | TP-070, 071 |
| 7 | One-screen layout, order, drill-down | TP-020, 030 |

Deliberately not tested: load, connection-cap and header-timeout edge cases (unit gate D5; `security-expert` final pass), a credential-level read-only guarantee (not provided, plan §3.4), stopping or pausing any shared service, history/trends (out of scope).

## 3. Requirements-to-test gaps found while planning

- **G1.** FR-12 (redaction) has no acceptance criterion in the requirements; AC-10 exists only in plan §6. TP-100 is **provisional** until AC-10 is added.
- **G2.** The page renders areas always open, with per-finding, "N more" and "Coverage" disclosures; that meets FR-3 and TP-030 tests it. Ask the owner once at readback whether "opened" meant collapsible.
- **G3.** The real tree is never all-clear today (§6). AC-2's "nothing needs attention" and AC-4's first clause are tested on a scratch tree; the real-tree all-clear is a reachability charter (EX-3), not a pass/fail item.
- **G4.** AC-5's "a query through the `cypher` MCP server fails" has no natural trigger. It is reproduced only through a scratch `.mcp.json` (port 1, or a stopped throwaway) or the seams (`DASHBOARD_TEST_SEAMS=1`), which add a permanent Health finding that must be excluded from "exactly N findings" counts.
- **G6.** AC-1 starts "from the change reaching the graph": the observable instant is the exit of `coordgraph sync`; the real hook that syncs is outside this plan.

## 4. Environment and tooling

**Observation stack (E1, read-only).** The dashboard on its defaults against the real `falkordb-dev` (6379), falkor-chat (8200), `ccg-falkordb` (6390, not running at plan time: only a stranger's `ccg-falkordb-tw-16390` throwaway exists; never touch it), the real `coordination` graph. Used for day-one, AC-6 on real, AC-7 local and the AC-9 positive control. Nothing is stopped, paused, written or synced.

**Scratch stack (E2, all stop/start work).** Names carry `qa-dash-`; each container `--rm`, no volume, label `qa-dashboard=1`; ports from a free-port picker excluding 6379, 6390, 3000, 8200, 8300.

```
IMG=falkordb/falkordb:v4.18.11   # same tag as dashboard/tests/live/waiting_env.py
docker run -d --rm --name qa-dash-dev   --label qa-dashboard=1 -p 127.0.0.1:$P_DEV:6379   $IMG
docker run -d --rm --name qa-dash-coord --label qa-dashboard=1 -p 127.0.0.1:$P_COORD:6379 $IMG
docker exec qa-dash-dev redis-cli GRAPH.QUERY qa 'CREATE (:T)'   # cypher probe needs one listed graph (else bad-reply, d3 review)
cpg/infra/ccg-falkordb.sh --throwaway up      # prints CCG_FALKORDB_PORT=$P_CCG; teardown: CCG_FALKORDB_PORT=$P_CCG ... --throwaway down
python3 $QA/stub_chat.py $P_CHAT &            # GET /health -> 200 / 503 / hang by a control file; the dashboard only GETs /health
```

A scratch repo root `$QA/repo` is built like `dashboard/tests/live/test_coordination_live.py` (`git init`, `wilib project.init`, ledger/backlog/review/requirement/plan files), with `skills/` and `cypher-mcp/` symlinked from the real tree (the dashboard executes them from `repo_root`; if D7a refuses symlinks, copy and record it). It is mirrored into `qa-dash-coord` with the real coordgraph CLI under scoped env (never against shared ports):

```
env COORDGRAPH_REPO_ROOT=$QA/repo COORDGRAPH_FALKORDB_PORT=$P_COORD COORDGRAPH_EPHEMERAL_PORT=$P_COORD \
    COORDGRAPH_KEY=coordination COORDGRAPH_STATE_DIR=$QA/state dashboard/.venv/bin/python -m coordgraph sync --all
```

The scratch dashboard runs in a shell **without** `COORDGRAPH_*` (it refuses to start otherwise; that refusal is TP-002):

```
DASHBOARD_PORT=8310 DASHBOARD_REPO_ROOT=$QA/repo DASHBOARD_FALKORDB_DEV_PORT=$P_DEV DASHBOARD_COORD_PORT=$P_COORD \
DASHBOARD_CCG_PORT=$P_CCG DASHBOARD_FALKOR_CHAT_URL=http://127.0.0.1:$P_CHAT DASHBOARD_MCP_CONFIG=$QA/mcp.json dashboard/run.sh
```

`$QA/mcp.json` is a copy of `.mcp.json` with `mcpServers.cypher.env.FALKORDB_PORT=$P_DEV` (command/args untouched, else `command-changed`). Defaults otherwise (cycle 15 s, timeout 12 s). Precondition: the cypher image is built (`CYPHER_MCP_NO_AUTOBUILD=1` in the probe) and the probe is healthy against the throwaway dev; otherwise cypher items are blocked, not failed.

**Browser.** Chromium 151 at `~/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome`. No Playwright or Node exists on the WSL side. Probed now: `--headless=new --no-sandbox --disable-gpu --dump-dom <url>` works in 0.6 s (file URL; first http navigation may take ~25 s), and `--remote-debugging-port=P` answers `/json/version`. Driver: a stdlib-only Python CDP client (raw websocket; `Page.navigate`, `Emulation.setDeviceMetricsOverride`, `Runtime.evaluate`, `Page.captureScreenshot`), kept in `$QA/`, not a dashboard dependency. Fallback for static checks: `--dump-dom`/`--screenshot --window-size=1366,768`.

**Run-time corrections (2026-12-20, from the execution).** (a) TP-002's `COORDGRAPH_WI_ROOT` refusal is reachable only by calling the module directly; `run.sh` scrubs it. (b) The scratch `dev` container must also publish on `172.17.0.1:$P_DEV` (docker host-gateway) or the cypher probe reports `refused` for a healthy store; no LAN bind is needed. (c) Notices in `/api/state` are objects (`{source, text}`), not strings. (d) Under `systemd-run` with `PrivateTmp=yes` the scratch repo must not live under `/tmp`. (e) TP-050's `falkor-chat caused by dev` needs a stub that answers 503 while dev is down (`stub_chat.py` mode `follow:<port>`). (f) TP-054(i) fixed class observed is `refused`, not `bad-reply`.

**Pause policy.** `docker pause` is used only on `qa-dash-*` containers (hang path, loses nothing). It is **not** used on `falkordb-dev` or `ccg-falkordb`: that would stall every agent and the coordination hook, and everything the dashboard reads from it; the throwaway covers the same code path. The falkor-chat server on 8200 is only probed (`curl /health`, page shows healthy); its failure paths run against the stub.

## 5. Test items

Priority P1 (must pass to close), P2, P3. Types: F functional, E2E, C contract, X exploratory, NF non-functional. "t0" and the pass lines are in seconds.

### 5.1 Baseline and start-up

| ID | Pri | Scenario and procedure | Expected / pass line |
|---|---|---|---|
| TP-001 | P1 | Baseline: `cd dashboard && .venv/bin/python -m pytest -m 'not live' -q`; then `-m live`. | Both green, else stop and report (items blocked). |
| TP-002 | P2 C | Start `python -I -m dashboard` directly (not `run.sh`, which scrubs every `COORDGRAPH_*` by design and so starts normally) with `COORDGRAPH_WI_ROOT=/tmp/x` set, then `run.sh` with with `DASHBOARD_PORT=` blank, then `DASHBOARD_CYCLE_S=50`. | Each exits non-zero with a message naming the cause; no listener on the port; no marker file. |

### 5.2 AC-1 freshness (FR-1)

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-010 | P1 E2E | Page open in Chromium (never reloaded). Loop 10x at random offsets: append a paused unit with a unique marker question to a scratch ledger, `coordgraph sync --all`; t0 = sync exit. Poll the open tab's DOM and `/api/state` each 1 s for the marker; then remove it, sync, time the disappearance. Reuse `dashboard/tests/e2e/measure_latency.py` if it exists; else this loop (output kept in `$QA/latency.json`). | Every appearance and disappearance < 60 s (plan budget predicts <= 38 s; report p50/max). Red line: any sample >= 60 s. |
| TP-011 | P1 F | In the same tab set `window.__m=1`, wait 3 polls. | `__m` still 1 (no reload) and "updated hh:mm:ss" advanced each poll. |

### 5.3 AC-2, AC-3, AC-4 page behaviour (FR-2, FR-3, FR-4)

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-020 | P1 E2E | Clear scratch tree (below). Viewport 1366x768, and again 1366x640 (content area, plan §3.1). Read `scrollHeight`, `innerHeight`, the y of the three areas. | `scrollHeight <= innerHeight` at 768 (record 640); the three `h2` texts (the count chip is a sibling, not inside the `h2`) are exactly "Waiting on you", "Execution", "Health" (`compose.AREA_TITLES`) in that order, also in the no-data placeholder (dashboard unreachable at first load: same three titles, none reading clear). Red: scrollbar at 768, other order or text. On the day-one real tree only the order is asserted. |
| TP-030 | P2 F | Scratch tree with 10 paused units and 3 drifted files. Open every per-finding disclosure, "N more", "Coverage" in each area; add a screenshot. | Summary shows <= 8 rows per area, urgent first, then "N more (K urgent)"; each row reads "<tier label> · <lead>" with the full path/ref on a secondary line, and each disclosure reveals its detail fields (title, detail keys, source); Execution coverage line reads "Needs recorded on N of M units; Depends on recorded on N of M items" with N, M equal to counts computed from the scratch files; the coverage text is muted and has no `problem/chip/finding` class. |
| TP-040 | P1 E2E | **All-clear scratch tree**: no paused unit in a live ledger, every Ready-for-design requirement planned, no needs-changes review on an open document, graph synced, dev/ccg/stub/cypher up. | `/api/state`: all areas `clear`, zero findings, `count` 0; DOM: zero `.problem`, `.chip`, `.finding`, `.tier`; no ▲/○/⚠/Urgent/Routine text; no element with OKLab chroma above 0.03 (covers amber as well as red); three muted "Nothing to report" lines. The muted Execution "Coverage" disclosure is present (FR-7 requires it) and is neither a finding nor a problem indicator. |
| TP-041 | P1 E2E | From TP-040: add one paused unit, stop the ccg throwaway (TP-052 command). | Exactly two findings: the question (Waiting) and `ccg-falkordb` (Health); Execution still clear. Red: a third finding or a missing indicator. |
| TP-042 | P1 F | One scratch example plus near-miss per definition, then read the exact finding set: (a) paused unit in a live ledger appears / same unit in an archived ledger does not; (b) Ready-for-design requirement without plan appears / with `plans/<slug>.md` does not / with `<slug>2.md` does not; (c) needs-changes review of an `active` subject appears / of an `archived` subject does not / of a `superseded` one does not / no resolvable subject appears labelled "subject not found" / review closed by a ledger's `resolvedReviews` does not; blocked unit (unmet `Needs`) appears / `unresolvable` need does not; blocked item (`proposed`, `Depends on` an open item) appears / dependency `rejected` does not / `deferred` dependency does. | The set of findings equals the planted "appears" set exactly. Red: any extra or missing finding. |
| TP-043 | P2 F | Day-one on E1: run `dashboard/tests/live/measure_waiting.py --out $QA/mw.json` (independent of the code under test), then read `/api/state`. | Waiting counts equal the script's: needs-changes reviews, requirements without a plan, paused questions, all computed now. Plan-time figures (2026-12-20 run: 13 / 5 / 0) are a sanity anchor only. Health: `ccg-falkordb` unhealthy while its container is down; execution carries a drift finding iff `coordgraph` reports drift. |

### 5.4 AC-5 health (FR-5, FR-8) and AC-8 unreadable (FR-10)

Common method: t0 = the instant `docker stop`/`kill` returns; poll the open tab's DOM each 1 s until the finding names the service; then restore and time the clearing. Each stop is repeated on a different cycle phase (2 runs). Pass line for every row: unhealthy within 60 s of t0 and healthy again within 60 s of restore.

| ID | Pri | Fault | Expected |
|---|---|---|---|
| TP-050 | P1 | `docker stop qa-dash-dev` then `docker run` again (same port) | Health: `falkordb-dev` unhealthy (lead "falkordb-dev is unhealthy", secondary "refused · ..."); falkor-chat and cypher rows appear **under** it, tagged Routine, "caused by falkordb-dev" (muted, not in the chip count); restore clears all. |
| TP-051 | P1 | `docker pause qa-dash-dev` / `unpause` (accepts, never answers) | `falkordb-dev` unhealthy (`timeout`) within 60 s; the dashboard process stays up throughout (< 120 s watchdog); recovery on unpause. |
| TP-052 | P1 | `CCG_FALKORDB_PORT=$P_CCG cpg/infra/ccg-falkordb.sh --throwaway down`, then `up` with the same variable (`up` writes a conf under `~/.config/ccg` and caps the container at 2 GB; `ccg-falkordb-tw-16390` is not ours: never touch it) (the throwaway answers `-NOAUTH` to an unauthenticated `PING`, per the security review; that must read healthy) | `ccg-falkordb` unhealthy, then healthy. |
| TP-053 | P1 | stub chat: `503` mode, killed process, accept-and-never-answer mode; plus on E1 only `curl -s localhost:8200/health` | Each is unhealthy within 60 s with no `cause` while dev is healthy (a real discrepancy); on E1 the page shows falkor-chat healthy iff curl answers 200. The real 8200 is never stopped or `SIGSTOP`ped. |
| TP-054 | P1 | cypher: (i) `$QA/mcp.json` `FALKORDB_PORT=1`; (ii) throwaway dev stopped (TP-050 run); (iii) `DASHBOARD_TEST_SEAMS=1 DASHBOARD_CYPHER_ENV='CYPHER_MCP_IMAGE=cypher-mcp:absent'`; (iv) `DASHBOARD_CYPHER_COMMAND` pointing at a hanging stub | Each unhealthy within 60 s with a fixed class (`bad-reply`, `image-not-built`, `timeout`). With seams on, a permanent "test seams enabled" finding exists in Health (expected, excluded from counts). No `cypher-mcp=1` container remains after (iv): `docker ps -q --filter label=cypher-mcp=1` count before and after (the real agents' containers excluded by comparing id sets). |
| TP-055 | P1 | Stop the scratch coordination graph (`docker stop qa-dash-coord`), then `docker pause` it | Waiting **and** Execution each show a notice naming "coordination graph"; neither area renders "Nothing to report" or a clear state; Health unaffected; recovery after restart (the graph is empty after a restart: expect the empty-graph unreadable notice until `coordgraph sync --all`, not clear). |
| TP-056 | P1 | With falkordb-dev down (TP-050 state), screenshot the page | No area shows "Nothing to report"; the unreadable text names the source, not raw error text. `/api/state` bytes contain no `/home/`, no socket URL, no stack text (grep). |

### 5.5 AC-6 view-only (out-of-scope clause)

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-060 | P1 C | For each of `/`, `/api/state`, `/healthz`, `/static/app.js`, `/nope` send `GET HEAD POST PUT PATCH DELETE OPTIONS TRACE CONNECT` and one invented verb (`curl -X`, plus a raw socket for CONNECT and the invented verb), once on E1 and once on E2 with a body. Check scratch graph counts (`GRAPH.RO_QUERY qa-coord ... count(n)`, `GRAPH.LIST`) before and after. | GET/HEAD only succeed; everything else is 405 (or 4xx) with the security headers (`Cache-Control: no-store`, `nosniff`, CSP, `Referrer-Policy`, `Cross-Origin-Resource-Policy`) and no CORS header; counts identical. |
| TP-061 | P1 C | **Recording proxy**: a stdlib TCP forwarder in front of `qa-dash-coord`, `qa-dash-dev` and a recording fake on the ccg port logs the first token of each RESP command; run at least 6 cycles and one full AC-9 flip. Then the same capture while the proxy replies to any command outside the allowlist with an error (write-token probe: also issue `GRAPH.QUERY`, `SET`, `AUTH` by hand from `redis-cli` through the proxy and confirm the proxy sees them, proving the recorder would catch them). | Dashboard commands subset of `{GRAPH.RO_QUERY, GRAPH.LIST, PING, HELLO, INFO, CLIENT}`; the raw ccg/dev probe sends exactly `PING\r\n`; no `AUTH`, `GRAPH.QUERY`, `GRAPH.DELETE`, `SET`, `DEL`, `CONFIG`. Red: any other token. |
| TP-062 | P2 C | Fetch `/` and `/static/*`; grep the served bytes, then walk the live DOM. | No `<form>`, `<button>`, `<input>`, `fetch(` with a method, `innerHTML`; no element with an `href`/`src` set from state data. |

### 5.6 AC-7 LAN (FR-9)

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-070 | P1 C | **Local, QA-verifiable (E1, defaults).** `ss -ltn` shows `0.0.0.0:8300`. `curl -si http://192.168.0.65:8300/`, `http://g15:8300/` (if it resolves here), `http://127.0.0.1:8300/` and `Host: localhost:8300`. Host matrix: `evil.example` , `127.0.0.1.evil.example`, `192.168.0.65.evil.example`, no `Host` (HTTP/1.0), two `Host` headers, `g15`, `LOCALHOST`. | IP, hostname, localhost: 200, no `WWW-Authenticate`, no `Set-Cookie`, no credential prompt in Chromium on the LAN-IP URL; look-alike names, missing and duplicate `Host`: 421; every 421 carries the security headers. |
| TP-071 | P1 | **Owner-run, unverified until recorded.** Checklist: plan `docs/plans/dashboard.md` §11 steps 1-6 (verbatim: `healthz` 200 in WSL; admin PowerShell `New-NetFirewallHyperVRule -Name "dashboard-8300" ... -LocalPorts 8300 -RemoteAddresses 192.168.0.0/24` and the Private-profile fallback rule; undo with `Remove-NetFirewallHyperVRule`/`Remove-NetFirewallRule`; from a different device on the same LAN open `http://192.168.0.65:8300` then `http://g15:8300`). Pass per §11 step 5 (loads, no prompt, order, advancing time); 421 means `DASHBOARD_ALLOWED_HOSTS`, timeout means firewall or bind. | The owner reports date, device, URL to `teco`. Until then the report marks AC-7 **owner-run, unverified until recorded** and TP-070 as its local evidence only. |

### 5.7 AC-9 drift (FR-11)

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-090 | P1 E2E | Scratch tree synced and clear. Edit a ledger file without syncing; t0 = file write. Then `sync --all`; time again. | Within 60 s of t0 the Execution area carries "Coordination graph is behind the files (N files)" with the repo-relative path in the drill-down (no absolute path); within 60 s of the sync it is gone. The edit is a drift case, not an AC-1 case (plan §3.1). |
| TP-091 | P2 F | Real-tree positive control on E1, owner-gated: `coordgraph drift` refuses the shared port 6379 without the confirmed-shared form, so QA does not run it. Read the page's drift finding and ask the owner (or `teco`) for `coordgraph drift` output run in that form; never `sync`. | The same files appear on the page. If nothing drifts now, record "no real drift", skipped, not failed. The scratch stack (TP-090) carries the executable proof. |

### 5.8 FR-12 redaction (provisional AC-10, G1)

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-100 | P1 E2E | One scratch ledger question holding: `AKIA` + 16 uppercase/digits, an `sk-` token, a multi-line PEM block (64-char base64 lines with `/` and `+`), a 40-char mixed letter-digit token, a 64-char hex hash, plus `docs/reviews/connected-code-graph-egress-spec3-indexer-security.md`, a 50-char hyphenated slug, and a control character, an ANSI escape and a BiDi override. Same strings in a unit status text. | In every byte of `/api/state` and the rendered text (DOM `innerText`): none of the secrets, the PEM body, nor the hash; `[redacted]` present (masking was hardened by the close commit: DB-URL password, short `Bearer`, `password=`, `api_key=`, space-split `AKIA` are now masked too); the path and slug unchanged; control, ANSI and BiDi characters absent. The same path as a review file path elsewhere on the page is unaltered. |

### 5.9 Resilience and service unit

| ID | Pri | Scenario | Expected / pass line |
|---|---|---|---|
| TP-110 | P1 NF | Open tab on a clear scratch tree; `kill -STOP <dashboard pid>` (the scratch instance QA started), wait 15 s, then `-CONT`; repeat with `kill -9` and a `run.sh` restart. | A full-width stale/unreachable banner within ~10 s (fetch timeout 8 s), and **no** visible "Nothing to report" while it shows; the page recovers without a manual reload after `-CONT`/restart. Red: a green-looking page that no longer updates. |
| TP-112 | P2 NF | Transient unit: `systemd-run --user --unit=qa-dash --property=RestartPreventExitStatus=2 --property=Restart=always --property=RestartSec=2 <scratch env> dashboard/run.sh` (`systemd-run --user` exists here; `systemctl --user` reports `degraded`, not a blocker); compare the properties with `dashboard/deploy/dashboard.service`. (i) `kill -9` the main pid; (ii) restart with a refused config (`COORDGRAPH_WI_ROOT` set); then `systemctl --user stop qa-dash`. | (i) restarted within ~5 s, `/healthz` 200; (ii) exits 2 and is **not** restarted (`systemctl --user show qa-dash -p NRestarts` stays 0, one refusal in the journal, no loop); after stop no `run.sh` or `docker run` child remains. |
| TP-111 | P3 NF | `Emulation.setFocusEmulationEnabled`/page visibility hidden for 90 s with a state change, then visible. | State is correct within one poll (about 10 s) of becoming visible (the `visibilitychange` refetch). |

## 6. Exploratory charters (30 min each, notes into the report)

- **EX-1 Hostile content.** Ledger question and review text with `<script>`, `<img onerror>`, `javascript:` and `data:` links, `]]>`, backticks, 20,000-character lines, NUL, lone surrogates, RTL, emoji, zero-width characters, newlines. Is anything executed, injected into attributes or links, or does it break layout or JSON? Watch console CSP violations.
- **EX-2 Redaction.** Probe FR-12 beyond plan §3.3 (expected unmasked today: dashed UUID, `ASIA`, space-split AWS secret; everything else masked): AWS secret key (40 base64), GitHub `ghp_`, Slack `xoxb-`, JWT, DB URLs with passwords, `Bearer` headers, secrets split by spaces or line breaks, UUIDs, git shas, long legitimate slugs. A miss outside the README's documented false negatives is a defect; a miss inside them is a documentation observation.
- **EX-3 Clear-state reachability on the real tree.** From the day-one numbers (TP-043), list exactly what the owner must clear for an all-clear: archive or close each open needs-changes review (or its subject), decide each requirement without a plan (write a plan or change status), answer paused questions, `coordgraph sync` the drifted files, start `ccg-falkordb` (an alarm by decision, so a stopped store can never be all-clear). Do not perform any of it; report the list and whether each step is reachable by documented means.
- **EX-4 Restart.** Start the scratch dashboard before its sources exist, and with Docker unreachable; watch for stuck banners, a silent startup failure, or zombie `docker run` children (`ps`, `docker ps`).

## 7. Entry and exit criteria, regression, defects

**Entry.** D7a is merged and `dashboard/run.sh` starts; TP-001 green; the cypher image is built; Docker answers; Chromium launches (probed). A red baseline stops the pass.

**Exit (verdict "pass").** All P1 and P2 items pass with recorded evidence; no open S1 or S2; every timing item has its samples and maximum in the report; TP-071 recorded by the owner. Without TP-071 the best verdict is **pass with AC-7 unverified**. TP-100 passes provisionally until AC-10 enters the requirements.

**Regression.** After any fix, re-run the affected items plus the smoke set TP-020, 041, 050, 055, 060, 090, 100, 110.

**Severity (by user impact).**
- **S1 blocker:** a false all-clear or stale-as-fresh page; any write path to a store or service; a secret in the page or API; a login prompt or unreachability on the LAN; the page executing planted content; the process crashing or exiting under a source fault.
- **S2 major:** an AC pass line missed (>= 60 s, wrong item set, wrong order, missing source name in a notice); raw failure text in `/api/state`; a missing security header; a leaked `cypher-mcp` container; a stuck banner.
- **S3 minor:** cosmetic, accessibility, console warnings, a documentation mismatch, a documented false negative of redaction.
- **S4 nit:** wording.

Defects: title, severity, reproduction commands, expected, actual, evidence.

## Initiatives round

> Appended 2026-12-21 for GAL-F0057 (`docs/requirements/dashboard-initiatives.md`, FR-1..FR-10, AC-1..AC-8; plan `docs/plans/dashboard4.md`), HEAD `d7a7761d`. IDs are **TP-15x..TP-18x** because TP-110..112 already belong to the resilience items above. The earlier sections are untouched.

**Scope.** The second page (`#initiatives`), the new top menu on both pages, the `initiatives` section of `/api/state`, and the page-1 regression ACs the change can disturb (page-1 AC-2, 3, 4, 6, 10, 11, 12, 13 in `docs/requirements/dashboard.md`; FR-15/AC-13 as amended by FR-8). Black-box through the real process (`dashboard/run.sh`, scratch port, never 8300), headless Chromium over the repo's stdlib CDP client (`dashboard/tests/test_web_page.py: Browser`; the repo has no Playwright harness: the "Playwright" in the brief is the Chromium build `~/.cache/ms-playwright/chromium-1234` driven over CDP) and `python -I` scripts (no curl).

**Oracles (independent of `dashboard.*`, `coordgraph`, `wilib`).** `qa-oracle.py`: registry fold written from the journal format, document headers by regex, history delivery headings by regex, units and backlog items by my own `GRAPH.RO_QUERY` reads, dates from `git log --name-only` and `os.stat` for modified/untracked documents. `qa-lib.py: model()`: FR-5/FR-9/FR-10 filter, hidden-count and order semantics written from the requirements, not from `initiatives.js`. Stage, progress, blocked-recorded, state, changed, coverage and title are compared for every registered feature.

**Environments.** E1 = my scratch dashboard (port 8398) over the real tree, real `coordination` graph, read-only. E2 = scratch stack (`docs/test-reports/dashboard-evidence/qalib.py`: own FalkorDB containers `qa-dash-*`, scratch git repo with a scratch registry, scratch graph written only by the scratch `coordgraph`) for every planted or edited state. The real tree and the live service on 8300 are never edited, stopped or restarted.

**Risk ranking.** (1) wrong or silently partial status presented as fact (stage/blocked/waiting/stale); (2) a degraded source shown as clear or as a wrong date (graph, git, registry); (3) credential or hostile text from titles, backlog, ledger on an open LAN page; (4) page-1 regression from the shared shell (menu, tab order, one-screen); (5) phone use (stakeholder's device): sideways scroll, legibility; (6) a control that changes data. Not tested: LAN reachability from another device (AC-7 of the dashboard, **deferred by the stakeholder**: reported open/unverified), load and connection caps (earlier unit gates), screen-reader output.

| ID | Pri | Type | Scenario | Pass line |
|---|---|---|---|---|
| TP-151 | P1 | baseline | `cd dashboard && .venv/bin/pytest -q`; `.venv/bin/ruff check .` | Green (about 1984 passed, 20 deselected); ruff clean. Red stops the pass. |
| TP-152 | P1 | oracle | E1: for every registered feature compare page data with `qa-oracle.py` | Same id set; same component, stage, state, progress, blocked-recorded, changed (+-2 s), title (modulo documented marker stripping); same coverage line numbers. |
| TP-153 | P1 | AC-1 | E1 page 2: open list first, delivered/archived in one collapsed section, `Open efforts (N)`, shown + hidden = registered, "N efforts with no recorded stage hidden", Stage=Everything and No recorded stage | Counts equal the model; section closed on load. |
| TP-154 | P1 | AC-2 | "not recorded" wording in stage/progress/blocked/changed slots; coverage line = counts over all registered | No blank, no `0` for a missing fact; line equals API coverage and the oracle. |
| TP-155 | P1 | AC-3 | Land on `/`, hash routes, menu on both pages, back/forward, unknown hash | Summary lands; two static links; `aria-current`; no link leaves the origin. |
| TP-156 | P1 | AC-4 | Marker presence/reason vs API flags; staleness recomputed with my clock; delivered/archived never marked; undated never stale | Equal for every row. |
| TP-157 | P1 | AC-5 | All sort x stage x component x attention combinations (864) against the model | Shown set, hidden text, invariant shown+N+M=registered. |
| TP-158 | P1 | AC-5 | Reload, 25 s of polls, fresh browser profile, 11 garbage stored values, blocked storage | Kept / default / one field falls back alone; markup never reaches the DOM. |
| TP-160 | P1 | AC-8 | Order of the open list by default and of each section under each explicit sort | Flagged first then newest first; explicit sort holds in both sections. |
| TP-161 | P1 | AC-7 (FR-8) | Every request during use is GET; controls inventory; no control in rows; **planted control** in a scratch copy of `web/` turns the repo's guard tests red; FR-15/AC-13 wording in `docs/requirements/dashboard.md` | Only the two links, three selects, one checkbox; planted control caught; wording agrees with FR-8. |
| TP-163 | P1 | AC-2 E2 | Plant one effort per stage (Requirements, Design, Building, Testing, Delivered, Archived) + one with nothing; then finish the last unit, add a test report, add a new active document to the archived one | Each stage as planted; no fall-back after the later states; the nothing-effort reads "not recorded", is open, never stale; Archived returns to the earlier stage when a document becomes active (FR-7, accepted). |
| TP-164 | P1 | AC-4 E2 | Commit dates 14 d + 2 min, 13 d 23 h, 30 d (delivered and archived); a blocked item; a paused unit question | 14 d marked "Stale: 14 days", 13 d not; delivered/archived none; blocked and waiting each marked. |
| TP-165 | P1 | AC-1/AC-6 E2 | Register a new feature in the scratch registry; edit a document; time to page | Appears and changes within 60 s (samples recorded). |
| TP-166 | P1 | AC-6 E2 | Coordination FalkorDB down | Page 2 states unreadable with the source named, no stale rows presented as current; page 1 shows its own notice; no raw error text in the API. |
| TP-167 | P1 | AC-6 E2 | `DASHBOARD_PATH` invalid; `DASHBOARD_PATH` without git | One git notice on page 2, dates "not recorded", page 1 and every other fact fine. |
| TP-168 | P1 | AC-6 E2 | Registry unreadable (corrupt journal line / unreadable file) | One notice, no rows presented as complete, page 1 fine. |
| TP-169 | P1 | AC-6 E2 | Credential-shaped text (placeholders in the report) in a registry title, a backlog item, a ledger question | Absent from `/api/state` and the DOM; `[redacted]` present. |
| TP-170 | P1 | AC-11-like | Contrast >= 4.5:1 on page 2 and page 1 with the menu, everything expanded; dark theme | Minimum ratio recorded. |
| TP-171 | P2 | a11y | Tab order and focus ring on both pages; Enter on a row | Menu first; controls in order; rows in visual order; ring visible. |
| TP-172 | P1 | phone | 320, 360, 390 px, both pages | No sideways scroll, nothing beyond the right edge, text >= 12 px; screenshots. |
| TP-173 | P1 | AC-2 (page 1) | 1366x768 clear Summary with the menu (fixture) fits one screen; real tree no horizontal scroll | `scrollHeight <= innerHeight` on the clear fixture. |
| TP-174 | P1 | regression | Page-1 AC-2, 3, 4, 6, 10, 11, 12, 13 re-driven: the repo's page-1 tests plus my own drives (expand, notices, methods, redaction, guidance) | Unchanged results. |
| TP-175 | P2 | AC-6/FR-6 | Host matrix on the scratch instance (IP, localhost, hostname, look-alike, missing, duplicate); no `WWW-Authenticate`/`Set-Cookie`; the six non-GET verbs on `/` and `/api/state` | 200 or 421 as designed, 405 for others, security headers present. |
| TP-176 | P3 | AC-7 LAN | Reach the page from another LAN device | **Deferred by the stakeholder; reported open/unverified, not attempted.** |
| TP-181 | P2 | exploratory | 5 MB registry title | Process stays up; page 2 still serves; title clipped; time per cycle recorded. |
| TP-182 | P2 | exploratory | 1,000 features in a scratch registry | Page works, cycle time and payload size recorded, freshness holds. |
| TP-183 | P2 | exploratory | Document with a commit date in the future; a file with a future mtime; clock skew | "not recorded" for that document, never clamped to now; effort never stale because of it. |
| TP-184 | P2 | exploratory | An effort with two plans; a requirement whose plan has a different slug (real F0057 `dashboard-initiatives`/`dashboard4`) | Both documents belong to the effort; stage and date use both. |
| TP-185 | P2 | exploratory | Effort renamed by aliases; a minted legacy ID (real F0058/C-1001) | Documents naming the old ID attach to the effort; delivery under the old ID counts. |
| TP-186 | P2 | exploratory | Hostile titles and document names (markup, bidi, control, very long) | Nothing executes, nothing injected, layout intact. |

**Entry:** HEAD `d7a7761d`, venv present, Chromium launches, Docker answers. **Exit (pass):** all P1 items pass or have a recorded defect of severity S3/S4 only; severities as in section 7 above. **Defects** are reported with reproduction steps; no code is changed.

**Run-time changes (2026-12-21).** Added TP-168b (graph behind the files shown on page 2, FR-6) to TP-168; TP-157 ran as 864 combinations; TP-161 ran six planted-control mutants against the repo's guard tests in a scratch copy; TP-181/182 used a scratch registry (5 MB title, 1003 features); TP-162 and TP-159 are unused numbers. HEAD and five uncommitted dashboard files moved during the run: the passes are described in the report.
