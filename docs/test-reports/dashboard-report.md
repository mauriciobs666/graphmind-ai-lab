# Dashboard — test report

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0056

Plan: `docs/test-plans/dashboard.md` (run-time corrections added to §4). Evidence: `docs/test-reports/dashboard-evidence/` (re-runnable scripts `tp_*.py` + `qalib.py`, raw JSON, `shots/*.png`). Commit under test `8178b24d`, run 2026-12-20, host `g15` (WSL2), Chromium 151 headless driven over CDP by a stdlib client. Every script is run with `dashboard/.venv/bin/python`.

CPG: considered, not relevant — a new component with no `cpg_dashboard` graph; behaviour-level black-box pass.

**Verdict: PASS with AC-7 unverified** (owner-run, unverified until recorded). All P1/P2 items pass; no S1/S2 defects; 3 minor/nit defects and several observations below. TP-100 passes provisionally (no AC-10 in the requirements yet).

**Counts (28 plan items): 26 pass, 0 fail, 0 blocked, 1 owner-run unverified (TP-071), 1 skipped as owner-gated (TP-091); 4 exploratory charters done (EX-1..4).** Per item below.

Safety: only `qa-dash-*` containers, one `ccg-falkordb-tw-<own port>` throwaway per stack, own stub/dashboard processes and the transient units `qa-dash-unit`/`qa-dash-bad` were started and stopped, each by name/pid. `falkordb-dev`, `ccg-falkordb`, 8200, `ccg-falkordb-tw-16390`, other agents' dashboards (18300) and all real ledgers were only read (E1: GRAPH.RO_QUERY, `/health` GET, `docker run` cypher probe by the dashboard itself). My E1 dashboard (pid 2632247, port 8300) was stopped by pid at the end. One slip of mine: `tp_systemd.py` first run called `os.kill(0, SIGKILL)` (MainPID was 0 because the scratch repo was under `/tmp` and the unit has `PrivateTmp`), killing its own process group; it left two `qa-dash-*` containers and one ccg throwaway, which I removed by name; the already-finished timing jobs were not affected. The script now asserts `pid > 1`.

## Results

| TP | Result | Evidence |
|---|---|---|
| TP-001 | pass | `pytest -m 'not live'`: 777 passed, 106 s; `-m live tests/live`: 19 passed, 18 s (the 20th live test is `tests/test_measure_latency.py`, covered by `measure_latency_repo.json`) |
| TP-002 | pass (plan corrected) | `tp_start.sh`: blank `DASHBOARD_PORT` -> exit 2 "must be a plain integer"; `DASHBOARD_CYCLE_S=50` -> exit 2 "freshness budget exceeded ... 73 s > 55 s"; no listener either time. `run.sh` with `COORDGRAPH_WI_ROOT` set **starts** (it scrubs `COORDGRAPH_*` by design, README); direct `python -I -m dashboard` -> exit 2 "COORDGRAPH_* is set (COORDGRAPH_WI_ROOT)". Plan row edited accordingly |
| TP-010 | pass | 10 samples each way, random 0-15 s pre-delay, tab never reloaded (`__m=alive`): appearance API p50 9.0 / max 13.0 s, **DOM p50 15.6 / max 20.0 s**; disappearance API p50 9.5 / max 18.0, **DOM p50 17.0 / max 25.0 s**. Budget 60. `latency-ac1_ac9.json` |
| TP-011 | pass | `faults.json` `tp011`: `__m` still 1 after 35 s; the "Updated" clock advanced (the first regexp of `clear.json` was 12 h-format blind; rerun in `faults.json`) |
| TP-020 | pass | clear tree 1366x768: `scrollHeight 768 == innerHeight 768`; at 1366x640 also fits (640/640); h2 order "Waiting on you / Execution / Health" (`clear.json`, `shots/tp040-clear-*.png`); no-data placeholder (api blocked at first load) shows the same three titles, "No data", banner "Cannot get current data", 0 visible "Nothing to report" (`defs.json`, `shots/tp020-placeholder.png`). Day-one real tree: order only |
| TP-030 | pass | 10 paused units + 3 unsynced edits: summary shows 8 rows then "7 more"; every disclosure opens to its fields (`shots/tp030-open.png`); coverage "Needs recorded on 14 of 14 units; Depends on recorded on 5 of 5 items" equals my count from the scratch files (14 non-accepted units in live ledgers; 5 proposed items); drift finding lists the 3 repo-relative paths; coverage is a muted `<details class=drill>`, no problem/chip/finding class |
| TP-040 | pass | `/api/state` all `clear`, count 0, 0 findings; DOM 0 `.problem/.chip/.finding`, no red/amber computed colour, three "Nothing to report", muted Coverage present (`clear.json`) |
| TP-041 | pass | paused unit + ccg throwaway down -> exactly 2 findings (question, ccg-falkordb), Execution clear, seen in 9 s |
| TP-042 | pass | found set == planted set exactly (4 waiting: U4, rq1, rv-open, rv-nosubj "subject not found"; 3 execution: U2, a:K-001, a:K-005); near-misses absent: archived-ledger question, rq2 and rq32 with plans, archived/superseded subjects, review closed by an accepted unit citing it, unresolvable need, rejected dependency (`defs.json`) |
| TP-043 | pass | `measure_waiting.py` (independent) 13 needs-changes / 5 unplanned / 0 paused == page 13/5/0 (`mw.json`); health: ccg-falkordb refused while its container is down; drift finding present and the file exists on disk, committed, absent from the graph (see TP-091) |
| TP-050 | pass | 10 samples: stop -> unhealthy API p50 7.0 / max 14.1 s, DOM max 17.0; restart -> clear API max 12.0, DOM max 19.1. `falkordb-dev ... refused`; `falkor-chat` (http-5xx) and `cypher-mcp` (refused) carry `cause: falkordb-dev`, health chip count 1 (`latency-dev.json`, `shots/tp050-dev-down.png`) |
| TP-051 | pass | 10 samples: pause -> unhealthy (`timeout`) API p50 15.6 / max 19.1 s, DOM max 29.2 s; process alive and `/healthz` 200 in all 10; unpause -> clear API max 10.1 s |
| TP-052 | pass | 10 samples: down -> unhealthy API max 14.1, DOM max 22.1; `up` (throwaway answers -NOAUTH to PING) -> healthy API max 10.0, DOM max 19.0 |
| TP-053 | pass | 10 samples (503 x4 `http-5xx`, hang x3 `timeout`, kill x3 `refused`): unhealthy API max 16.1, DOM max 26.1; `cause` null each time (dev healthy); restore API max 16.1. E1: `curl localhost:8200/health` 200 and the page shows no falkor-chat finding. Real 8200 never touched |
| TP-054 | pass | (i) `FALKORDB_PORT=1` edited in the mcp file while running: `refused` in 16 s (the config is re-read each cycle); (ii) dev stopped: covered by TP-050 (`refused`, caused); (iii) seams + absent image: `image-not-built` at 1 s after start, permanent "Test seams enabled" finding present; (iv) hanging command: `timeout` at 10 s, process alive. New `cypher-mcp=1` containers afterwards: none; no leftover `sleep` child (`faults.json` `tp054`). The plan's `bad-reply` is not reachable in these variants (observed class `refused`) |
| TP-055 | pass | coordination container stopped: Waiting and Execution `unreadable`, notice "coordination graph unreadable: graph-unreadable", 9 s, Health unaffected, DOM shows "Cannot read coordination..." and 0 "Nothing to report" in those areas after one poll (14.1 s, `misc.json`); recreated empty container: still `unreadable` (not clear); after `bootstrap`+`sync --all` clear in 13 s; `docker pause`: `unreadable: timeout` in 19.1 s, process alive, recovery after unpause 12 s (`faults.json`, `shots/tp055-*.png`) |
| TP-056 | pass | coordination graph moved onto the dev container, dev stopped: both areas `unreadable` naming the source, 0 "Nothing to report" in DOM; `/api/state` has no `/home/`, no URL/socket, no traceback (`faults.json` `tp056`, `shots/tp056-dev-down.png`) |
| TP-060 | pass | E1 and E2: 5 paths x 10 verbs (incl. raw CONNECT and `QAINVENT`): GET/HEAD 200 (404 on `/nope`), every other verb 405, all 50 rows carry the five security headers, no CORS header (`http-e1.json`, `http-e2.json`). Scratch graph before/after: 28 nodes / 14 edges / graphs `coordination`,`qa` identical (my script's naive equality flagged False only because the "Cached execution/time" lines differ; numbers equal) |
| TP-061 | pass | proxy in front of scratch coord and dev, recording fake on ccg: 98 s (~6.5 cycles) record phase incl. one AC-9 drift flip: tokens `coord:{CLIENT 12, INFO 12, GRAPH.RO_QUERY 44}`, `dev:PING 6`, `ccg:PING 6`; first bytes to dev and ccg exactly `PING\r\n`; deny-by-allowlist phase 97 s: same tokens, 0 outside the allowlist, dashboard stayed healthy/clear. Hand probes `SET`, `GRAPH.QUERY`, `AUTH` through the proxy were recorded and refused (control proves the recorder catches writes); `GET qa` nil. Limitation: the cypher container talks to dev directly (its two constant queries are not in this capture). Deny-phase drift sub-step was void (my script rewrote identical content; the flip is proven in the record phase) (`proxy.json`) |
| TP-062 | pass | served bytes: no form/button/input, no `innerHTML`, one `fetch(API, {method:'GET', credentials:'omit'})`, no href/src assignment; live DOM 0 forms/buttons/inputs/anchors, only `src=/static/app.js` (`clear.json`) |
| TP-070 | pass (local evidence of AC-7 only) | `ss`: `0.0.0.0:8300`; `192.168.0.65`, `g15`, `127.0.0.1`, `localhost`, `LOCALHOST`: 200, no `WWW-Authenticate`, no `Set-Cookie`; `evil.example`, `127.0.0.1.evil.example`, `192.168.0.65.evil.example`, two Host headers, `localhost.`, no Host (HTTP/1.0): 421, each with all security headers. Chromium loads `http://192.168.0.65:8300/` and `http://g15:8300/` with no prompt (`http-e1.json`, `e1-chromium.json`, `shots/tp070-e1-*.png`) |
| TP-071 | **owner-run, unverified until recorded** | checklist = `dashboard/README.md` "Reaching it from the LAN" steps 1-6 (= plan `docs/plans/dashboard.md` §11), reproduced below. Step 1 verified by me from WSL |
| TP-090 | pass | 10 samples: unsynced edit -> "Coordination graph is behind the files (1 file)", API p50 13.6 / max 18.3 s, DOM max 23.1; `sync --all` -> gone API max 13.1, DOM max 20.1. Drill-down path `a/docs/plans/x-coordination.md (changed)`, repo-relative (`latency-ac1_ac9.json`, `shots/tp090-drift.png`) |
| TP-091 | skipped (owner-gated) | real tree shows 1 drift file `docs/reviews/connected-code-graph-td-red-tests.md (unsynced)`; independent read-only check: file exists (committed `36f554c8`) and `MATCH (s:Source {path:...}) RETURN count(s)` on the real graph = 0. `coordgraph drift` itself not run (refuses the shared port without the owner's form) |
| TP-100 | pass (provisional, G1) | AKIA, `sk-`, PEM (single-line, see note), 40-char token, 64-hex: 0 leaks in the API bytes, `innerText`, `textContent`; `[redacted]` x31; the `...egress-spec3-indexer-security.md` path and 50-char slug unchanged in API and DOM; ESC/ANSI/BiDi/C0 characters absent; same strings in the status text redacted; review verdict redacted; the same path elsewhere on the page unaltered (`hostile.json`). Note: a ledger table cell cannot hold a multi-line PEM, so the block was planted space-joined |
| TP-110 | pass | `kill -STOP`: after 16 s banner "Cannot get current data (no answer within 8 s)", 0 "Nothing to report", areas "Status not current"; `-CONT`: auto-recovery in 7 s; `kill -9`: banner "Failed to fetch", no clear text; `run.sh` restart: recovered in 12 s; the same tab never reloaded (`faults.json`, `shots/tp110-*.png`) |
| TP-111 | pass (weak) | tab hidden (`visibilityState=hidden`) 90 s, state changed; after re-activation the marker is shown at 0 s. Headless Chromium keeps timers running in a hidden tab, so the `visibilitychange` refetch is not distinguishable from normal polling (`visibility.json`) |
| TP-112 | pass | transient unit with the template's restart/hardening properties: `healthz` 200 in 2 s; `kill -9` main pid -> new pid, `healthz` 200 in 4 s, NRestarts 1; stop -> inactive, no listener, no `run.sh`/`docker run` of mine left; blank-port config -> `ExecMainStatus=2`, `failed`, **NRestarts 0**, exactly 1 refusal line in the journal (`systemd.json`). The plan's `COORDGRAPH_WI_ROOT` trigger cannot refuse through `run.sh` (see TP-002), blank port used. Both units removed |
| EX-1 | done, no finding | `<script>`, `<img onerror>`, `javascript:`, `data:` text, `]]>`, backticks, RTL, emoji, zero-width, NUL (shown as U+FFFD), 20,000-char line (clipped), review verdict markup, review filenames with `<i>`, `"`, `'`: nothing executed (`__pwn` undefined), 0 images, 1 script, 0 `on*` attributes, 0 anchors, no horizontal overflow (1351 < 1366), no console/CSP events, JSON valid. Not testable: lone surrogates (invalid UTF-8 file), newlines inside a table cell (`hostile.json`, `misc.json`) |
| EX-2 | done, defect D2 | masked: AWS secret 40-char, `ghp_`, `xoxb-`, JWT, 40-hex git sha, undashed UUID. Not masked: DB URL password, short `Bearer`, `password=`, `api_key=`, space-split `AKIA ...`, space-split AWS secret (undocumented), dashed UUID, `ASIA` key (documented), long legitimate path/slug (correct) (`hostile.json` `ex2`) |
| EX-3 | done | to reach an all-clear on the real tree the owner must: (1) resolve 13 needs-changes reviews: 5 have no resolvable subject (`team-learnings-followups`, `mcp-json-edit-bypass-incident`, `kaizen-team-distillation-u1`, `-u4`, `kaizen-inbox-distillation`: archive the review, via `analyst`), 8 have an open subject (archive/supersede the subject or cite the review from an `accepted` unit / archived ledger); (2) decide 5 Ready-for-design requirements without a plan (`claude/.../cobb-implementation-boundary`, `team-engagement-in-other-repos`, `docs/.../agent-team-sandbox`, `falkor-chat/.../agent-import`, `deliverable-provenance`: write the plan or change status); (3) 0 paused questions; (4) `coordgraph sync` for the 1 unsynced file; (5) start `ccg-falkordb` (`cpg/infra/ccg-falkordb.sh up`, an alarm by decision). All reachable by documented means; Execution can never show blocked work today: "Needs recorded on 0 of 3 units; Depends on recorded on 8 of 212 items". Nothing performed |
| EX-4 | done, no finding | dashboard (re)started with coord, dev and chat all down: starts, serves, `/healthz` 200, areas `unreadable`/refused, no banner stuck; `DASHBOARD_DOCKER_HOST` bad: `cypher-mcp: docker-unreachable`; no leftover `docker run` of mine, no defunct child after stop (`misc.json`) |
| Repo `measure_latency.py` | pass | 15.04 / 17.04 / 12.03 / 14.03 s to the API, 26-28 s displayed; independent corroboration (`measure_latency_repo.json`) |

## Latency samples (AC-1, AC-5, AC-9; budget 60 s)

Raw per-sample numbers: `latency-ac1_ac9.json`, `latency-dev.json`, `latency-ccg_chat.json` (re-run: `dashboard/.venv/bin/python docs/test-reports/dashboard-evidence/tp_timing.py <ac1_ac9|dev|ccg_chat> 10`). 10 samples per row, random 0-15 s pre-fault delay to randomise the 15 s cycle phase, one never-reloaded tab polled each second. "DOM" is what a person sees (API plus the page's 10 s poll). The three groups ran concurrently with other stacks on one machine (conservative).

| Item | API p50 / max (s) | DOM p50 / max (s) |
|---|---|---|
| TP-010 appears (t0 sync exit) | 9.0 / 13.0 | 15.6 / 20.0 |
| TP-010 disappears | 9.5 / 18.0 | 17.0 / 25.0 |
| TP-090 drift appears (t0 file write) | 13.6 / 18.3 | 17.6 / 23.1 |
| TP-090 drift clears | 8.1 / 13.1 | 10.1 / 20.1 |
| TP-050 dev stop | 7.0 / 14.1 | 12.6 / 17.0 |
| TP-050 restart clears | 8.0 / 12.0 | 8.0 / 19.1 |
| TP-051 dev pause (hang) | 15.6 / 19.1 | 21.6 / 29.2 |
| TP-051 unpause clears | 8.0 / 10.1 | 9.0 / 10.1 |
| TP-052 ccg down | 5.5 / 14.1 | 14.5 / 22.1 |
| TP-052 ccg up clears | 4.0 / 10.0 | 7.5 / 19.0 |
| TP-053 chat fault (503/hang/kill) | 7.1 / 16.1 | 16.0 / 26.1 |
| TP-053 chat restore clears | 10.0 / 16.1 | 18.0 / 20.1 |

Worst observed displayed latency 29.2 s (plan prediction <= 38 s, red line 60 s). No sample missed.

## AC coverage matrix

| AC | Items | Result |
|---|---|---|
| AC-1 | TP-010, TP-011, repo script | pass (max 25 s displayed, no reload) |
| AC-2 | TP-020 | pass (one screen at 768 and 640, order, placeholder) |
| AC-3 | TP-030 | pass |
| AC-4 | TP-040, TP-041, TP-042, TP-043 | pass (real-tree all-clear is EX-3, not reachable today by design) |
| AC-5 | TP-050..054 | pass (max 29.2 s displayed) |
| AC-6 | TP-060, TP-061, TP-062 | pass (no write path observed; not a credential-level guarantee, plan §3.4) |
| AC-7 | TP-070 local, TP-071 | **owner-run, unverified until recorded**; local evidence passes |
| AC-8 | TP-055, TP-056 | pass |
| AC-9 | TP-090, TP-091 | pass on scratch; real-tree control partial (TP-091) |
| AC-10 (provisional) | TP-100, EX-2 | pass provisionally; see D2 |

## Defects

| ID | Sev | Title | Reproduce | Expected / actual |
|---|---|---|---|---|
| D1 | S4 | Paused-unit "status text" shows raw markdown `**paused**` | scratch ledger row `\| P0 \| coder \| **paused** \| none \| ⏸ "q?" — relayed 2026-12-10 \|`; open the drill-down | expected a clean status word; actual `status text  **paused**` in every paused finding (`shots/tp030-open.png`, `defs.json`) |
| D2 | S3 | Redaction misses credential shapes that README does not list as "Not masked" | plant `postgres://admin:S3cr3tPass@db:5432/prod`, `Authorization: Bearer abc123DEF456`, `password=hunter2`, `api_key=abcd1234efgh5678`, `AKIA ABCDEFGHIJKLMNOP` in a ledger question (`tp_hostile.py`) | expected masked or listed as a known false negative; actual shown verbatim on the open page. README "Not masked" names only UUIDs, pure-letter/digit runs and `ASIA`. Fix either the code or the README list; add AC-10 (G1) |
| D3 | S4 | The count chip sits inside the `h2`, so its text is "Waiting on you19" | any tree with findings; `h2.textContent` | plan/AC wording "exactly the three titles" holds only when clear; accessible name includes the number (`e1-chromium.json`) |

No S1/S2 defect. Not defects: TP-002 plan expectation (fixed in the plan), DOM lag of up to one poll behind the API (by design).

## Coverage and gaps

Covered: every FR path through the real process, browser and real stores/stand-ins. Not covered or weak: the real LAN device (AC-7); `coordgraph drift` on the real tree (TP-091); the cypher container's own queries are outside the proxy capture; the `visibilitychange` refetch is indistinguishable in headless Chromium; lone surrogates and multi-line cells cannot be planted; the real `ccg-falkordb` (6390) was never started (alarm path only); no load or header-timeout tests (unit gate D5, security pass). Residual risk: WSL2 idle shutdown of the service (README owner step), Hyper-V firewall.

## Feedback

- Add AC-10 for FR-12 and decide D2's policy; README says "best effort" but the not-masked list is incomplete.
- A dashboard-level 30 s median freshness is comfortably inside 60 s; the cycle (15 s) plus poll (10 s) dominate, not the checks.
- `run.sh` scrubbing `COORDGRAPH_*` makes the service's own refusal unreachable through the documented entry point; fine, but the README could say so.
- The coordination ledger parse shows `**paused**` raw (D1); one trivial fix in the status-text field.
- For a testable all-clear on the real tree, Execution coverage ("Needs recorded on 0 of 3 units") says that blocked-unit detection is currently blind there.

## Owner must still do (open items)

1. **AC-7 (TP-071)**: run the README checklist and tell `teco` the date, device and URL. Steps: (1) in WSL `curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8300/healthz` prints 200; (2) administrator PowerShell: `New-NetFirewallHyperVRule -Name "dashboard-8300" -DisplayName "dashboard 8300" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8300 -RemoteAddresses 192.168.0.0/24`, and if still unreachable `New-NetFirewallRule -DisplayName "dashboard 8300" -Direction Inbound -Protocol TCP -LocalPort 8300 -RemoteAddress LocalSubnet -Action Allow -Profile Private`; (3) undo with `Remove-NetFirewallHyperVRule -Name "dashboard-8300"` / `Remove-NetFirewallRule -DisplayName "dashboard 8300"`; (4) from a different LAN device open `http://192.168.0.65:8300`, then `http://g15:8300`; (5) pass = loads in seconds, no prompt, order Waiting/Execution/Health, "Updated" advances; 421 = `DASHBOARD_ALLOWED_HOSTS`, timeout = firewall or bind. Until then the best verdict is "pass with AC-7 unverified".
2. **TP-091**: provide `coordgraph drift` output in the owner-confirmed shared form (expect `docs/reviews/connected-code-graph-td-red-tests.md`), or accept my read-only check.
3. Decide D2 (code or README) and whether to add AC-10; ask once whether "opened" in AC-3 meant collapsible areas (plan G2, areas are always open here).
4. The real tree needs the EX-3 cleanup before the page can ever read all-clear.

Re-run: `tp_clear.py`, `tp_defs.py`, `tp_hostile.py`, `tp_faults.py`, `tp_proxy.py`, `tp_misc.py`, `tp_visibility.py`, `tp_timing.py <group> 10`, `QA_DIR=$HOME/.cache/qa-dash-sysd tp_systemd.py` (scratch must be outside `/tmp`), `tp_http.py <port> <label> [lanip]`.
