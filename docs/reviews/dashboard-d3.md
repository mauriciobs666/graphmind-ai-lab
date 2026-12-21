# Dashboard D3 (health probes) — code review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

## Scope and verdict

Unit D3 of `docs/plans/dashboard.md` §5: `dashboard/dashboard/checks/probe_resp.py`, `probe_http.py`, `probe_mcp.py`, `dashboard/tests/test_probe_{resp,http,mcp}.py`, `tests/fakes/`, `tests/live/test_probes_live.py`, `tests/live/measure_cypher_probe.py` (all untracked). Baseline: plan §3.2, §3.3 (including "The cypher probe in detail"), §3.5, §4.2, §5 row D3, §6; `docs/requirements/dashboard.md` FR-5, FR-8, FR-10, AC-5, AC-6; `docs/reviews/dashboard-security.md` M1, M2, m1, m7; `docs/reviews/dashboard-plan.md` Pass 3 N2; `docs/reviews/dashboard-d2.md` (D3 must give each probe its own deadline below 12 s and return unhealthy without raising). Root `REVIEW.md` read and applied. D4a, D4b, D6 files ignored; D1, D2, D5 read only at the interfaces (`config.py`, `compose.py`, `scheduler.py`).

CPG: considered, not relevant — a new, untracked, 400-line stdlib component with no loaded graph; read directly.

**Verdict: needs changes.** One blocker-class gap against the D2 contract (M1: the HTTP probe has no total deadline, so a dribbling `/health` reply is reported as `unreadable: timeout`, not unhealthy, and the worker is stuck for hours), and one major (M2: the cypher probe's 11 s worst case has 1 s of margin and a 12.3 s path exists). Everything else is minor. The design is sound and the security constraints (env from scratch, direct exec, fixed reason classes, no container leak) hold under attack.

Executed:
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q tests/test_probe_*.py`: **100 passed** (12.5 s). D2/D1 suites with `tests/fakes/` present: `test_scheduler.py test_compose.py test_config.py` **179 passed** (the `fakes.py` module wins over the `fakes/` namespace dir; tests reach the new fakes only via `sys.path.insert`, so no clash).
- `pytest -m live tests/live/test_probes_live.py`: **8 passed**, none skipped (real `docker-run.sh`, a throwaway `requirepass` FalkorDB, the live falkordb-dev PING, falkor-chat `/health` on 8200).
- 55 mutants (list in the Appendix) against the three offline files in a scratch copy; 10 survivors, of which m2-m6 are real gaps.
- Attacks listed in the brief, results below.

## Findings

### M1 (major, blocks) — `probe_http.py` has no total deadline; a dribbled reply never returns

`probe_http.py:43-52`: `HTTPConnection(timeout=io_timeout_s)` is a per-socket-operation timeout, and `getresponse()` reads the status line and headers with many `recv`s, each of which resets it. `probe_resp.py` has an overall deadline (`_read_line`, line 90) and a test for it (`test_dribbled_reply_cannot_outlast_the_overall_deadline`); the HTTP probe has neither.

Evidence (run): a server that sends `HTTP/1.1 200 OK\r\n` and then one byte of a header every 2 s. `HttpHealthProbe.run()` was still running when I killed it at 120 s (http.client allows 65 536-byte lines, so the bound is about 36 hours). Under the scheduler this is exactly what D2 review §(2) said D3 must prevent: at 12 s the scheduler stores `unreadable="timeout"`, which compose renders as a notice "falkor-chat unreadable: timeout" (`compose.py:110-112`), not a `service-unhealthy` finding. That meets FR-10 but not AC-5's "reports that service as unhealthy", and it never feeds `cause` correlation. Single-flight then keeps the worker alive and every later cycle records `timeout` without probing, so a recovered service stays "unreadable" until the stuck reply ends. A wedged but accepting falkor-chat (half-written headers) is the realistic trigger; a hostile server is not needed.

Fix: bound the whole exchange. Either connect, `settimeout(remaining)` before each read and raise `TimeoutError` past a monotonic deadline (what `probe_resp` does), or run the request in a helper thread and `join(io_timeout_s + small)`. Add a test next to the RESP one (header byte every 0.2 s, `io_timeout_s=0.6`, assert `timeout` and elapsed < 1.6 s). Red-to-green: the test fails today (hangs).

### M2 (major) — the cypher probe's worst case is 11.0 s against a 12 s timeout, and a 12.3 s path exists; the guarding test is a tautology

`probe_mcp.py:331-348, 365-382`. A hung child (`stub_hang`: ignores TERM and stdin close) measured **11.00 s**: 6 s protocol + 3 s grace + 2 s term. That fits, with 1 s of margin that process start, a loaded host or a slow `proc.wait()` after KILL can spend. A second path measured **12.32 s**: a child that closes its stdout at 5.8 s and then lives on makes `_exit_reason` (`probe_mcp.py:160-165`) wait up to 1.0 s for exit plus 0.5 s for the stderr thread, before `_shutdown` spends 3 + 2 s more. The scheduler then discards the probe's own `bad-reply` and records `unreadable: timeout` (same AC-5 wording problem as M1). The `send()` failure path takes the same detour. The path is contrived (a live wrapper that closes stdout but not itself), but the budget is only valid if it holds on every path.

`test_worst_case_duration_fits_inside_the_check_timeout` (`tests/test_probe_mcp.py:146`) is `protocol_timeout_s + grace_s + term_s < timeout_s` over the constants it checks: it cannot see `_exit_reason`, start-up or any new wait, and it would stay green if `_exit_reason` took 30 s. A check that cannot fail on the thing it names (root `REVIEW.md`, *Always check*).

Fix: make the budget one deadline, not summed constants: `end = start + timeout_s - 1.0` taken in `_probe`; `await_result` deadline = `min(start + protocol_timeout_s, end - grace - term)`; `_exit_reason` and `_shutdown` waits capped by `end - now`. Replace the test with two elapsed-time tests against stubs: the hang stub, and a "close stdout at 80 % of the protocol window then ignore TERM" stub, both asserting `elapsed < timeout_s - 0.5` and a `service-unhealthy` result (red today for the second: 12.3 s). Reducing `protocol_timeout_s` to 5 s is the cheap alternative but still leaves the test blind.

### m1 (minor) — a dead FalkorDB behind the real wrapper is classed `bad-reply`, not `refused`

Run with the real wrapper and a scratch `.mcp.json` copy with `FALKORDB_PORT=1`: result `service-unhealthy`, reason `bad-reply` ("unexpected reply") after 1.6 s. The server answers `GRAPHS` with `graphs=0\n(none loaded)` instead of an error (`cypher-mcp/server.py:826`), so `_pick_graph` raises `bad-reply("GRAPHS listed no graph")` before `classify_tool_error` is reached. AC-5 and `cause` correlation are unaffected (finding exists; compose attached `cause: falkordb-dev` to cypher-mcp and falkor-chat in my run, Health count 1). The shown hint is misleading for the most common cause of a failing cypher probe. Fix: when `GRAPHS` returns `graphs=0`, raise `refused` (or a new class `no-graphs`, which must be added to `REASON_CLASSES` in D1), and add the live case to `test_probes_live.py`.

### m2 (minor) — host validation lets a trailing newline through

`probe_mcp.py:41,100`: `re.match(r"^...$")` accepts `"host.docker.internal\n"` (run: `read_mcp_env` returned it unchanged and it would reach `docker run -e FALKORDB_HOST=...\n`). The plan §3.3 states the validator as an exact pattern and security m1 asked for strictness; no injection results (env value, no shell), but the check does not do what it says. Fix: `re.fullmatch` (both regexes), plus a parametrized case `"ok.example\n"` in `test_invalid_host...`. The `[0-9]+` port-regex mutant survived because `int()` and the range check back it up; equivalent.

### m3 (minor) — `tests/fakes/fake_tcp.py` hides the `//health` regression

Mutant `parts.path + "/health"` (drops the `rstrip("/")`) **survived** `test_trailing_slash_in_the_base_url_does_not_double_up`: Python 3.12's `BaseHTTPRequestHandler` collapses a leading `//` to `/` before `self.path` (run: a raw `GET //health` is recorded as `('GET', '/health')`). The test passes whether or not the code is right. Fix: record `self.requestline` (the raw request line) in `FakeHttp.requests` and assert on `"GET /health HTTP/1.1"`.

### m4 (minor) — protocol and shutdown mutants that survive

Surviving offline mutants with a behavioural meaning: (a) `proc.stdin.close()` removed (a healthy probe would take the 3 s grace plus a TERM instead of ~1.5 s; no test asserts a healthy probe's duration or that TERM is not needed), (b) the `SIGTERM` to the group removed (the docker CLI loses its orderly container stop; only the SIGKILL path is exercised), (c) the `id == request_id` check removed (no test sends a reply with a foreign id), (d) the `notifications/initialized` send removed (the stub does not require it; the live test is the only guard), (e) `errors="replace"` removed (no non-UTF-8 stdout/stderr test; I verified by hand that hostile non-UTF-8 stderr is handled), (f) `extra_env` dropped (offline tests do not use the seam; the live `image-not-built` test does), (g) the `command` half of the tripwire dropped (`entry.get("command") != EXPECTED_COMMAND`; only a changed `args` is tested), (h) the 512-byte reply cap in `probe_resp.py:94`. Fix, one test each: healthy probe `< 3 s` with the ok stub; a stub that exits only on TERM and records it; a stub that answers id 99 first; a stub that fails the call unless `initialized` arrived; non-UTF-8 bytes on both pipes; `command: "sh"` with correct args; a 4 KB reply with no newline. (h) and (b) are the least important.

### m5 (minor) — unbounded memory from a newline-free child stream

`_pump_out`/`_pump_err` (`probe_mcp.py:128-145`) iterate `for line in pipe`, so one line without `\n` is read whole before anything is dropped. Run: a stub writing 256 MB of `A` with no newline raised the dashboard process to **533 MB** peak RSS within the 6 s window (probe verdict `timeout`, 9.2 s). The only writer is the repo's own wrapper (the plan's stated trust domain), so this is hardening, not exploitation: read with `pipe.read(4096)` chunks and cap the buffered line (the stderr tail already caps total size at 16 KB, but only once a line completes).

### m6 (minor) — the AUTH guard scans `probe_*.py` only

`tests/test_probe_resp.py:157-159` globs `PKG.glob("probe_*.py")`; plan §3.3 says the guard runs over `dashboard/` sources. An unfiltered grep of `dashboard/` for `\bAUTH\b|requirepass|\.config/ccg` (run now) has **no hit**, so nothing is wrong today. Widen the glob to `rglob("*.py")` (the positive control already exists) or leave it to D4a's `test_guards_readonly.py` and say so.

### n1 (nit) — `-NOAUTH` masks `-LOADING` on the authenticated store

An authenticated Redis-compatible server answers the auth check before the loading check, so `ccg-falkordb` loading its data reads healthy. This is inferred from Redis's command-processing order, not run. It matches the plan's "alive and serving" intent and "an empty store after a restart is not an FR-8 matter", so no change; the README line about NOAUTH could say it.

## The brief's specific attacks

| Attack | Result |
|---|---|
| Planted `.mcp.json` in a scratch copy | Command/args changed: `command-changed`, nothing executed (tests plus own run); extra `env` keys never reach the child; host `a\nCYPHER_MCP_IMAGE=evil` refused. Only gap: trailing newline accepted (m2). |
| Hostile `docker-run.sh` stderr (ANSI, 1 MB line, NUL, `\xff\xfe`, `sk-`-shaped and `AKIA` strings, `/home/...`, socket URL) | Run against a stub command: result is a closed-class finding, `repr(result)` contains none of the markers; classifier still picked `docker-unreachable` from the last line; 16 ms. Held. |
| Dribble forever, per protocol | RESP: bounded (existing test). MCP: bounded by the 6 s queue deadline (a dribbled JSON line never completes, `timeout`). HTTP: **unbounded** (M1). |
| 11 s worst case vs 12 s scheduler timeout | 11.00 s measured; 12.32 s on the stdout-closed path (M2). Past 12 s the scheduler stores `unreadable: timeout` (`scheduler.py:111-116`, `compose.py:110-112`): a notice, not the AC-5 "unhealthy" finding, and no cause correlation. |
| falkor-chat `/health` 503 when FalkorDB is down | `falkor-chat/server/falkorchat/app.py:497-509` returns 503 on a failed `services.ping`. Probe gives `http-5xx`. With a dead `falkordb-dev` probe, a 503 server and the cypher probe composed through D2's `compose`: Health `problems`, count 1, `falkor-chat` and `cypher-mcp` carry `cause: falkordb-dev`. Held. |
| `-NOAUTH` | ccg-falkordb accepts it, falkordb-dev gives `bad-reply`; both observed live against the throwaway `requirepass` store (live test passed, raw reply asserted `-NOAUTH`). Mutants "noauth always" and "ccg noauth off" are killed. |
| Container leak, real wrapper | 20 consecutive probes (1.45-1.73 s each, all healthy): set of `label=cypher-mcp=1` container ids identical before and after (3 of other sessions untouched). `killpg(SIGKILL)` of the probe's group after a new container was observed, and `SIGKILL` of the dashboard process itself at the same moment: no new container remains in either case. Also 40 fake probes and 20 timeouts: file descriptors 4 -> 4, threads 1 -> 1. Held. No existing container was stopped, paused or written to. |

## What is solid

- Env built from scratch, direct argv exec, `cwd="/"`, own session: mutants "env from `os.environ`", "drop NO_AUTOBUILD", "drop cwd", "no new session", `docker_host`/`docker_context`, `from_mcp_json` dropped are all killed; the BASH_ENV control test proves the harness would have fired the hook.
- Reasons are a closed class set with fixed hints; the stderr-leak test has a positive control in the log.
- The group kill escalation works against a descendant that survives TERM, and the live leak gates use a unique `FALKORDB_PORT` marker so they never touch other sessions' containers.
- The RESP probe deadline is overall, not per recv, and tested; `NOAUTH`/`LOADING` classification and the per-service port/host factories are pinned by killed mutants.
- Redirects are not followed and the proxy environment is ignored (`http.client`, tested).

## Decision on the D3-reported open item: `Config.path` (`DASHBOARD_PATH`)

Required, and a small follow-up, not a D3 blocker. `config.py:20-60` has no `path`, and `CypherMcpProbe.from_config` (`probe_mcp.py:254-263`) does not pass `path=`, so the plan's `PATH is DASHBOARD_PATH` (§3.3) is unreachable: a docker in `~/.docker/bin` or a snap yields a permanent `docker-unreachable` with no owner-side remedy, and the log line `docker not found on DASHBOARD_PATH=...` names a key that does nothing. Where it lands: **D7** (wiring and README, the unit that documents the env keys), as one small change to the committed `config.py`: `path: str` (default `/usr/local/bin:/usr/bin:/bin`, `_get(env, "PATH", ...)` so a blank value is refused, each entry required to be an absolute directory, no empty or `.` entry because a blank PATH element means the working directory), `from_config(... path=cfg.path)`, and a test in `test_config.py` plus `test_probe_mcp.py` that `DASHBOARD_PATH` reaches the child env and the `which` check (mutant: drop the pass-through). It must land before the README documents the key. The same follow-up should pass `home`: `from_config` also leaves `HOME` to `expanduser("~")`, which is correct today.

## Open questions

None needing the owner. If the team prefers a shorter M2 fix, lowering `protocol_timeout_s` to 5 s is acceptable provided the elapsed-time tests replace the tautological one.

## Appendix: mutants run

Scratch copy, offline files only, `-x`. Killed (45): env from `os.environ`; drop `NO_AUTOBUILD`; drop `cwd`; no new session (timeout); drop final group KILL (timeout); graph pick; protocol 10 s; grace 6 s; host regex loosened; port range; `args` check dropped; `isError` ignored; `GRAPHS` header; tool-error classifier; `docker_host`; `docker_context`; `which docker`; the five stderr classifier branches; grace wait; `from_mcp_json` dropped; `+PONG` loosened; NOAUTH always; `-LOADING` dropped; RESP deadline; reset class; ccg NOAUTH off; ccg host; dev port; HTTP `<400`; HTTP `<300`; 5xx class; chat `depends_on`; scheme check; HTTP timeout; `POST`; `Connection: close`. Survived (10, two no-ops): drop group TERM; port regex `[0-9]+` (equivalent); `command` check dropped; no `initialized`; `errors="replace"` dropped; `extra_env` dropped; foreign-id check dropped; error-reply check (equivalent: the `result` isinstance check backs it); notification skip (equivalent); `stdin.close()` dropped; 512 B reply cap; finding key (equivalent: id includes `source`); trailing-slash `rstrip` (m3).

## Pass 2 (fix pass, re-run against the real classes)

**Verdict: approve with suggestions.** M1 and M2 are fixed and re-attacked; no blocker or major remains. One new minor (N1) and the test-flake judgement (N2) below. Re-run: `tests/test_probe_*.py` 119 passed three times idle; `pytest -m live tests/live/test_probes_live.py` 9 passed, none skipped; no container left over by my runs.

| Pass 1 | Disposition (evidence re-run) |
|---|---|
| M1 HTTP dribble | **Fixed.** Same attack (1 byte per 2 s): verdict `timeout` at 4.0 s (was unbounded). Worker thread is released: 100 dribbled probes leave threads 1 and fds 4. Mutants "no deadline", "join x100", "exception swallowed" killed. |
| M2 12.32 s path | **Fixed.** Same child (stdout closed at 5.8 s, stays alive): 11.0 s, `bad-reply` (was 12.32 s). Matrix of 5 failure modes (close stdout / close stdin / leader exits with a descendant holding the pipes / slow `initialize` reply / close all fds) at 0, 2, 4, 5.5, 5.9, 6.5 s: **worst 11.00 s**, every other path 6.0-10.5 s. The tautological test is replaced by elapsed-time tests (stubborn, closeout, shrinking-deadline); mutants "limit ignores shutdown", "exit wait uncapped", "settle uncapped", "end margin" killed. |
| M2 consequence under D2's real `Scheduler` | Confirmed: `Scheduler([probe], 15).run_cycle()` with the closeout (5.8 s), close-all (5.9 s) and slow-reply stubs stores `unreadable=None` and a `service-unhealthy` finding (`bad-reply`, `bad-reply`, `timeout`); composed Health state `problems`, never `unreadable`. |
| m1 dead DB class | **Fixed.** Real wrapper with `FALKORDB_PORT=1`: `refused` in 1.7 s (was `bad-reply`); a live DB: 5 of 5 healthy, median 1.57 s; compose still attaches `cause: falkordb-dev` to falkor-chat and cypher-mcp, count 1. |
| m2 newline host | **Fixed** (`fullmatch`); host and port `match` mutants killed. |
| m3 `//health` | **Fixed**; "slash" mutant killed. |
| m4 survivors (8) | **All killed**: group TERM, `command` tripwire, `initialized`, decode strict on both pipes, `extra_env`, foreign id, stdin close, 512-byte cap. |
| m5 memory | **Fixed.** 256 MB newline-free flood: `bad-reply` in 3.0 s, peak RSS 21 MB (was 533 MB at 9.2 s). `_MAX_LINE`/`_MAX_TOTAL` mutants survive singly (see N1b). |
| m6 AUTH guard | **Fixed**: `rglob("*.py")` over the package; an unfiltered grep over `dashboard/` still has no hit. |
| Hostile stderr, planted `.mcp.json`, leak (20 probes, group kill, process kill) | Unchanged result, held (hostile stderr run again: no marker in the result). |

### N1 (minor) — the socket shutdown in `probe_http.py` is load-bearing and untested

Mutant: replace `sock.shutdown(socket.SHUT_RDWR)` with `pass` **survives all 119 tests**, yet against a reply dribbler (one byte per 50 ms) 100 probes leave **101 threads and 104 fds** (real code: 1 and 4): each probe's worker keeps reading forever, one per cycle, about 5,760 a day (single-flight does not apply because the probe itself returns on time). Fix: a test that runs a dribbling server, calls `run()` several times and asserts `threading.active_count()` and `/proc/self/fd` return to the baseline within a second (red against the mutant). Also: `conn.close()` is skipped on the timeout path; harmless today because the worker's own exception ends the connection, but close it after the shutdown.

N1b (nit): `_MAX_LINE` and `_MAX_TOTAL` each survive when mutated alone (the other one cap-stops the flood test), so the total cap is untested against many short lines; `graphs=` prefix check and the overflow sentinel survive as behaviour-equivalent (same class by another route). Add a many-short-lines flood if the total cap is wanted.

### N2 (judgement) — the probe_mcp test that fails under load is a timing flake in the tests, not a race in the probe

I could not reproduce it: 3 runs idle, 3 at 16 CPU burners and 3 at 48 burners all gave 83/119 passed; the only failure seen in a loaded full-suite run (`-x`, 32 burners) was `tests/test_web_page.py::test_contract_violation_...[clear_with_notice]` (D6, a `null.hidden` DOM read), not a probe test. Reading the code finds no race that changes a verdict: `_err` has one writer thread and is read after a bounded join, the queue carries a terminal `None` or overflow sentinel, and every wait is capped by one monotonic `limit`. What can flake are absolute elapsed bounds that include the stub's interpreter start-up and handshake: `test_a_healthy_probe_closes_stdin_and_does_not_wait_out_the_grace` (`elapsed < 1.5`), the three budget tests (`elapsed < 3.0 - 0.5`, a 0.5 s slack on a design whose own margin is 1.0 s) and `0.9 <= elapsed` in the shrinking-deadline test, plus the `elapsed < 4.0` flood test. Make them robust by asserting the property, not a wall-clock constant: (a) healthy: set `grace_s=10` and assert `elapsed < 5` (still red if `stdin.close()` is dropped, because the mutant waits the whole grace); (b) budget tests: assert `elapsed < timeout_s` (the actual contract; the 1 s reserve is already inside the code) rather than `timeout_s - 0.5`; (c) drop lower bounds that only prove the stub was slow, or assert them on the probe's own `limit`; (d) pre-start the stub's interpreter cost out of the budget by using a larger `timeout_s` (6 s) in these tests so spawn jitter is small against it. If it fails again, record the test id, `-v` output and the elapsed value: a failure at `elapsed` just over a bound confirms this; a wrong reason class would not.

### Proposed REVIEW.md lines

None. The recurring class (a per-operation socket timeout mistaken for a total deadline; a cleanup step whose removal no test notices) is covered by the existing "check that can both fail and pass" line and the process-tree-stop line.
