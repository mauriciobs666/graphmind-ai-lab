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

## Restyle round

Under test: the uncommitted restyle (`dashboard/dashboard/web/{app.js,index.html,style.css}` only; `git diff HEAD --name-only -- dashboard/dashboard` lists exactly those three), plan `docs/plans/dashboard2.md`, FR-13/FR-14/AC-11/AC-12, analyst Pass 3. Baseline moved: HEAD now includes the close commit `e3177403` (bounded redaction, hardened unit), so redaction differs from the first pass (see Regression). Chromium 151.0.7922.34, own CDP driver. Scripts: same `tp_*.py` (results to `$QA_OUT`), new `tp_restyle.py` and `tp_realshot.py` (`docs/test-reports/dashboard-evidence/`); raw JSON and run screenshots `docs/test-reports/dashboard-restyle-evidence/qa-runs/`; the `qa-*.png` set sits one level up (`docs/test-reports/dashboard-restyle-evidence/qa-*.png`). The human's dashboard on :8300 was not touched; my instances used free ports and `qa-dash-*` containers, all stopped by name/pid.

**Verdict: pass for what QA can assert; no defect above S4. "Pleasant" is the stakeholder's call and is not asserted.**

| Item | Result | Evidence (`qa-runs/restyle.json` unless noted) |
|---|---|---|
| AC-2 / TP-020 | pass | clear page fits: scrollHeight 768/768 at 1366x768 and 720/720 at 1280x720, no horizontal overflow; h2 texts exactly "Waiting on you / Execution / Health" (the chip is no longer inside the h2: first-pass defect D3 gone); no-data placeholder: same three titles, banner, "No data", 0 "Nothing to report" (`defs.json`) |
| AC-3 / TP-030 | pass | disclosures still open to the fields (title, detail, source); coverage line unchanged ("Needs recorded on 14 of 14 units; Depends on recorded on 5 of 5 items", `defs.json`); cap 8 + "N more" (label "1 more" for 9 findings; real tree 8 rows + "10 more", `qa-realtree-problems-1366x768.png`). Plan wording to update: the secondary line now shows the path; the old "status text **paused**" row now reads `paused` (first-pass D1 gone) |
| AC-4 / TP-040, 041 | pass | clear: 0 `.tier/.chip/.problem`, no ▲/○/⚠/Urgent/Routine text, three muted "Nothing to report", max OKLab chroma of any colour 0.022 (< 0.03, so no amber/red), `clear.json`; TP-041 exactly 2 findings in 8.0 s |
| TP-050 / TP-051 / TP-010 / TP-090 (DOM, 3 samples each) | pass | DOM max: stop 17.5 s, restart-clear 18.0, pause 17.0, unpause-clear 10.5, question appears 25.5, clears 16.4, drift appears 19.0, clears 10.5 (`qa-runs/latency-*.json`); wording the DOM predicates now match: "<service> is unhealthy" lead + "refused · ..." secondary |
| TP-050 caused rows | pass | dev down: root "falkordb-dev is unhealthy" (Urgent) then `falkor-chat`, `cypher-mcp` rows tagged Routine, muted, "caused by falkordb-dev", chip counts 2 (`restyle.json` `caused`) |
| AC-11 dark | pass | `html`/`body` background rgb(20,23,28), relative luminance 0.0085, identical under emulated `prefers-color-scheme` light and dark (always dark) |
| AC-11 contrast (my method: screenshot pixels, stdlib PNG decode; background = modal pixel in each text rect, foreground = farthest pixel; no large-text exemption) | pass | min ratio: clear 7.28; unreadable, stale banner, failure banner 6.59; no-data 7.28; both 1366x768 and 1280x720; whole page rendered (viewport grown to scrollHeight). Positive control: a planted 4.02:1 element is flagged (`positive_control`). Problems states report 1 rect below 4.5 (ratio 1.1, a `dd` of the opened finding): a harness artifact (trailing-space line rect of a pre-wrap wrapped value; the same text on the neighbouring row and the screenshot `qa-problems-1366x768.png` are legible; every other rect >= 4.5). Chromium's own `Audits.checkContrast` is not in this build (cross-check unavailable). Pixel peaks can under-read thin small text, so the method is conservative. Focus ring: outline rgb(138,180,255) 3 px vs area background rgb(27,31,38) = 7.91:1 (>= 3), `qa-focus-1366x768.png` |
| AC-11 typography | pass | one font family (system stack) in every state; computed text sizes 12/14/16/20 px (4 <= 6); every padding/margin/gap a multiple of 4 px |
| AC-12 | pass | mixed fixture: one Urgent row (question) before eight Routine rows in Waiting; Health urgent; every row (finding and notice) has a lead without `/` and <= 80 chars; the full path/ref is in the secondary line for all 8 requirement/review rows; colour removed (achromatopsia emulation): row text and order identical (`qa-problems-colourless-1366x768.png`); urgency also carried by the "▲ URGENT"/"○ ROUTINE" text. Notice rows: "▲ URGENT · Cannot read coordination · coordination graph unreadable: graph-unreadable". Banners: stale ("no answer within 8 s", `role=alert`, 0 "Nothing to report") and failure ("Failed to fetch") are bars with ⚠, distinct from rows |
| EX-1 page parts | pass | `<script>`, `<img onerror>`, `javascript:`/`data:` text, 20,000-char line, NUL, BiDi/ANSI, hostile review verdict and filenames: `__pwn` undefined, 0 images, 1 script, 0 `on*` attributes, 0 anchors, no horizontal overflow, no console events (`hostile.json`, `misc.json`) |
| EX-2 | pass, better than first pass | now masked: DB-URL password, short Bearer, `password=`, `api_key=`, space-split AKIA (the first-pass D2 set); still unmasked: dashed UUID, `ASIA`, space-split AWS secret (documented or near-miss), long slug (correct) |
| EX-3 | n/a to restyle | real-tree reading unchanged: my own instance (free port, defaults, read-only) shows Waiting 18 (the new `docs/reviews/dashboard.md` needs-changes is among them), Execution 1, Health 1; `realtree.json`, `qa-realtree-problems-*.png` |
| EX-4 / TP-055 DOM | pass | all sources down: starts, `/healthz` 200, Waiting and Execution "Cannot read coordination" Urgent rows, no "Nothing to report" in them (one run showed a transient falkor-chat `timeout` under load from 6 concurrent stacks; recovered, not a finding) |
| TP-111 | pass (weak, as before) | `visibility.json` |

### Regression (data contract, redaction, read-only)

- **Contract:** `git diff HEAD --name-only -- dashboard/dashboard` = the three `web/` files; live `/api/state` top-level, area and finding keys equal `tests/fixtures/state_golden.json` (`schemaVersion` 1); drift finding sample has the golden key set. Pass.
- **Redaction (TP-100, FR-12/AC-10):** no leak of AKIA, `sk-`, PEM body, 40-char token or 64-hex in the API bytes, `innerText` or `textContent`; `[redacted]` 37 in the API and 48 in the DOM (more than the first pass's 31 because the close commit hardened masking, not the restyle); path and 50-char slug unchanged; ESC/ANSI/BiDi/C0 absent; the review path unaltered elsewhere on the page. The dev suite's timing tests are in the full run below. Pass.
- **Read-only/AC-6:** method matrix on a scratch instance: GET/HEAD 200 (404 on `/nope`), 8 other verbs 405 on all 5 paths, all 50 rows carry the five security headers, no CORS header, Host matrix unchanged (127.0.0.1/localhost/LOCALHOST/g15 200; look-alikes, double and missing Host 421 with headers); scratch graph counts identical before/after (28 nodes, 14 edges, same graph list) (`http-e2.json`, `defs.json`). Static served bytes: no form/button/input, no `innerHTML`, one GET `fetch`, no href/src assignment (`clear.json`). Pass.
- **Suite:** `pytest -m 'not live'` from `dashboard/`: 934 passed, 20 deselected, 113 s (the first pass had 777; the rest are the close and restyle tests).

### Plan items that need updating (not edited: test-plan procedure unchanged in intent)

TP-020/TP-030/TP-050 pass lines name finding titles; read them as lead + secondary line now (path/reason are on the secondary line, the old full title is the first drill-down row "title"). TP-040's "no red/amber computed colour" should use the chroma bound (<= 0.03). TP-100/EX-2 expectations move with the close commit's hardened masking.

### What QA cannot assert

"Pleasant", "calm" and "not too dense" (stakeholder sign-off on `qa-*.png`: clear, problems with one row open, stale, unreadable, plus the real-tree page; Chromium 151.0.7922.34, system-ui resolved by the host; clock pinned and `ageS` fixed to 5 s for the frozen shots, banner states show the live "Updated"). The 4.5:1 bound is the product owner's proposal. Observations for the stakeholder: a question whose text contains a path leads with "Question from U4" and the question itself appears only in the drill-down; the problems state scrolls (allowed by FR-2); the ▲/○ glyph and labels are the only non-colour cue besides order.

### Re-run after polish

Current tree: still only `dashboard/dashboard/web/{app.js,index.html,style.css}` differ from HEAD. Same scripts, results in `docs/test-reports/dashboard-restyle-evidence/qa-runs2/`; refreshed frozen-clock `qa-*.png` (incl. real tree from my own instance, never :8300) in `docs/test-reports/dashboard-restyle-evidence/`. **Verdict: pass, no defect.**

- **AC-2/3/4:** clear page fits 768/768 and 720/720; h2 texts exact; 0 `.tier/.chip/.problem`, no glyph or label text, max chroma 0.022; text sizes 14/16/20 px, one font family, spacing multiples of 4. Placeholder: three titles, 0 "Nothing to report". TP-042 set equal to planted set; coverage line unchanged; drift row "Coordination graph is behind the files (3 files)".
- **AC-12 (new lead format "label · subject"):** urgent before routine, leads have no `/` and <= 80 chars (e.g. "Requirement has no plan · rq1", "Blocked work · U2", "Question from U4"), full path/ref on the secondary line for all 8 rows, "1 more" disclosure, identical text and order with colour removed, chips 9/3/1; caused rows Routine under their root, chip counts 2. Real tree: Waiting 19, Execution 1, Health 1; first row "Waiting list may be incomplete: the graph is behind 2 files it reads · Open for the list of 2 files".
- **AC-11:** always dark (luminance 0.0085, both schemes); pixel-method contrast min 7.28 (clear) and 6.59 (every other state, incl. banners, no-data, focus) at 1366x768 and 1280x720, 0 rects below 4.5 (the earlier artifact is gone); planted 4.02:1 flagged; focus ring 7.91:1. My method sees only DOM text, so the new glyph pseudo-elements are covered by the dev tests, not by mine.
- **Regression:** contract keys equal golden; TP-100 clean (API, innerText, textContent), path/slug unchanged, control characters absent; EX-2 unmasked only dashed UUID, `ASIA`, space-split AWS secret; method matrix 8 verbs 405, GET/HEAD 200, 50/50 rows with security headers, no CORS, graph counts identical; static bytes no form/button/input/`innerHTML`; EX-1 nothing executed. `pytest -m 'not live'`: 942 passed alone (a run concurrent with my Chromium scripts showed 1 failure and 41 errors in `test_web_page.py` from load; rerun clean).
- **Latency/hidden tab** not re-measured: page-side only, unchanged poll logic; prior 25.5 s DOM max stands.
- **Test plan rewordings applied** to `docs/test-plans/dashboard.md`: TP-020 (chip not in h2), TP-030 (urgent first, "N more (K urgent)", lead/secondary), TP-040 (no `.tier`, chroma bound instead of red/amber), TP-050 (lead and caused-by wording), TP-100 and EX-2 (hardened masking, expected-unmasked list).
