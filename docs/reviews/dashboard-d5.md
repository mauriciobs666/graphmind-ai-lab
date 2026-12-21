# Dashboard D5 (server) — code review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

**Scope:** `dashboard/dashboard/server.py` (383 lines), `dashboard/tests/test_server.py`, `dashboard/tests/test_server_integration.py`, against `docs/plans/dashboard.md` §3.5, §3.6, §4.2, §4.3, §5 row D5; `docs/requirements/dashboard.md` (FR-1, FR-9, FR-10, AC-1, AC-6, AC-7); `docs/reviews/dashboard-security.md` (m3, m4, m5, M4); `docs/reviews/dashboard-plan.md` (n4, N3, N5). Root `REVIEW.md` applied; no component `REVIEW.md` for `dashboard/`. D2's `compose.py`/`scheduler.py` read only where D5 depends on them.

**Verdict: needs changes** (one blocker-class availability defect against the stated m5 control, one major).

CPG: considered, not relevant — new, untracked component with no loaded `cpg_dashboard`; the review is a socket-level run of a small stdlib server.

**Executed:** `PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q tests/test_server.py tests/test_server_integration.py` from `dashboard/`: 125 passed. A real `DashboardServer` (real `Scheduler` + `compose`, fake check) on 127.0.0.1 was attacked with raw sockets (script: `/tmp/claude-1000/s/633203830962/scratchpad/atk.py`); about 60 request shapes, every response checked for the six §3.6 headers.

## Findings

### B1 (blocker). No total deadline: one LAN client holds connection slots indefinitely (answers question 1)
`server.py:236-244`: `setup()` sets `settimeout(header_timeout_s)` (3 s), and `StreamRequestHandler` reads the head with `rfile.readline`, so the 3 s is a **per-`recv`** timeout. Reproduced: a socket sent `GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n` then one header line (`X: a\r\n`) per second for 40 s; the server never dropped it (the loop ended on my own 40 s cap, not on a close). The head-size limits do not bound this (`http.server` caps a line at 65536 bytes and 100 headers, and a client can drip a byte per 2.9 s for hours). This is exactly the case m5 exists for ("re-armable indefinitely"): 12 such sockets from one IP take the per-IP quota, three source addresses take all 32 slots, and the owner's dashboard is unreachable. Per-IP keys are exact addresses (`_client_key`), so one host with several IPv6 privacy addresses needs no accomplices. The plan's "header-read timeout 3 s, full request 10 s" reads as a deadline; the code has neither.
The two timeout tests (`test_silent_connection_is_dropped...`, `test_partial_head_is_dropped...`) send nothing after the first bytes, so they cannot tell a per-recv timeout from a deadline. They stay green with the defect, so they are checks that cannot fail for this defect.
**Fix:** enforce a monotonic deadline across the head read: for example override `handle_one_request` or read the head through a wrapper `rfile` whose `readline` recomputes `settimeout(min(remaining, ...))` and raises on exhaustion, with `deadline = clock() + header_timeout_s` set in `setup()`. Keep 3 s total for the head (a browser sends it in one segment). The same applies to the "full request" 10 s, which is currently dead code after `parse_request` (`:241-244`): nothing reads after the head, the body is never read, and the 10 s only governs writes (`wfile.write`). Either drop it or make it a whole-connection deadline (a slow reader of the response is the same slot-holding shape). **Required test (red now):** drip a header every 0.2 s with `header_timeout_s=0.5` and assert the server closes by about 0.5 s plus slack; mutant: restore the per-recv timeout. Add the second axis the plan's coverage axes imply: a client that connects, sends a full head, and never reads a large static response (use a file bigger than the socket buffer) is dropped by the response deadline.

### M1 (major). The watchdog thread can die silently, disabling the exit rule (answers question 2, part)
`server.py:366-374`: `loop()` calls `self.check()` with no `try/except`. `store.latest()`, `sources()` or an `on_expire` that raises ends the thread; the process then has no exit rule while the poller may be the thing that died, which is the one failure it exists to catch. A dead watchdog is also invisible: nothing reports it. **Fix:** wrap the body in `try/except Exception: log.exception(...)` and continue (fail toward checking), with a test where `store.latest` raises once and a later expiry still fires. Mutant: drop the guard.

### m1 (minor). Watchdog age is an independent re-implementation of compose's age; consistent today, unpinned
Read both: compose `_age` = `now - observed_at`, missing = constant 46 (`compose.py:34,44-47`); watchdog = `now - min(observed_at or start)` (`server.py:348-353`). They agree on the plan's N5 contract: a missing result reads stale at once in `/healthz` (503 at startup, intended) but the watchdog measures from `start`, so a slow first cycle does not restart-loop; a timed-out check is re-stamped fresh by the scheduler every cycle (`scheduler.py` `_store(source, "timeout")` stamps `self._clock()`, including the single-flight branch), so a docker-pause hang keeps ages near zero and a dead poller lets them grow. Tests `test_watchdog_ignores_a_hung_dependency...` and the 120 s/oldest/start cases pin it. Residual: `start` and the store's `observed_at` must share a clock (`time.monotonic`); `Watchdog(start=...)` is a bare float with no default, so D7 passing `time.time()` would exit at once or never. State this in D7's brief (and have D7 pass `time.monotonic()` taken before the scheduler starts). Sources in `results` but absent from `sources` also count (`:352`), a safe widening.
`os._exit(1)` (`:380-383`) is acceptable: `logging.shutdown()` flushes handlers first, and the point of the rule is a wedged process where a graceful exit may never run; journald stdout is unbuffered. The only gap is the log line itself under a full pipe, a non-issue.

### m2 (minor). The `/static` contract is narrower than the plan states and nothing tells D6/D7
(question 3) Verified: `web/index.html` references `/static/style.css` and `/static/app.js`, `app.js` fetches `/api/state` (`const API`), `test_web_page.py` serves `/static/app.js` and `/static/style.css`. These match the server (`GET /` serves `index.html`; `/static/<name>`). The server's unstated rules: one flat directory (`_STATIC_NAME` forbids `/`), no leading dot, extension allowlist `.html .js .css .json .svg .ico .png` (`.map`, `.woff2`, `.webp`, `.txt` are 404), no favicon route (a browser's `/favicon.ico` 404s; harmless and header-complete, but `/static/favicon.ico` would need a `<link>`). §3.6/§4.2 say only "`/static/*`". Add one sentence to the plan §4.2 (or server docstring, which is closer to D6's reader) listing these three rules. No code change.

### n1 (nit). Absolute-form request targets are routed by the path alone
`GET http://evil.com/api/state` with `Host: 127.0.0.1` returns 200 (RFC 9112 says the target's authority supersedes `Host`). Not exploitable for rebinding (the browser sets `Host` to the attacker's name and gets 421; verified `GET http://127.0.0.1/... Host: evil.com` → 421), so no change needed; note only. `Host:  127.0.0.1` (leading space) is accepted because the header parser strips it; `host_allowed`'s whitespace refusal is therefore dead for that case, harmless.

### n2 (nit). Unread request bodies on 405
`POST` with a body is answered 405 without draining; close with unread data can RST and lose the response on some stacks. Observed fine locally. Ignore unless a LAN client reports it.

## Answers to the specific questions
1. **Deadline:** no, see B1. Idle sockets are dropped at 3 s; a dripping one is held without bound.
2. **Watchdog:** consistent with `/healthz`, compose and §3.5/N5 (m1); `os._exit` acceptable; thread-death gap is M1.
3. **Assets:** paths match D6's files; contract partly unstated (m2).
4. **HEAD:** correct. `HEAD /`, `/api/state`, `/healthz`, `/nope`: status as GET, zero body bytes, `Content-Length` equals the GET body length (state JSON length varies by a byte or so between calls because `ageS` is a float; benign), all six headers present.
5. **Disclosure:** none found. Every error body is the status phrase (`Not Found`, `Misdirected Request`, ...) written by the overridden `send_error` (no `explain`, no echo of the target); `500` is the constant `internal error`; `Server`/`Date` are absent; exception text goes only to the log (`log.exception`, `handle_error` at debug). 414/431/400/505 all went through the same path (checked).
6. **Write paths:** none. Only `do_GET`/`do_HEAD` route; POST/PUT/PATCH/DELETE/OPTIONS/TRACE/unknown verbs → 405 (`Allow: GET, HEAD`), with Host check first (421 for a foreign Host); store methods used are `latest`/`sources`; the only I/O is `read_bytes` on a regex-vetted flat name. A planted symlink inside `web/` would be followed (`is_file`), but that needs write access to the repo, already the trust domain (§1).

## Probe results (all headers present on every response, including 400/404/405/414/421/431/503/505)
- Host: `127.0.0.1`, with port, `[::1]`, `[::1]:80`, bare `::1`, `localhost`, `LOCALHOST`, `g15`, `g15.local` → 200. Refused 421: `localhost.`, `127.0.0.1.evil`, `localhost.evil.example`, `evil:8300@127.0.0.1`, `192.168.0.65:99999`, `[::1]x`, `127.0.0.1:`, `0x7f.1`, `2130706433`, missing (1.1 and 1.0), duplicate (also with a hostile second value), non-ASCII.
- Paths: `//etc/passwd` 404; `//api/state` 200 (stdlib collapses the leading slashes, same route); `/static/..%2f..`, `/static/../`, `/static/%2e%2e/`, `/static/.hidden.js`, `/static/a/b.js`, `/static/app.js%00.png`, `/static/` all 404; `/api/state/` and `/api/state;x` 404.
- Pipelined requests and chunked-body GET: one response, connection closed, no second response (no smuggling). Huge request line 414, huge header 431, 150 headers 431, TLS bytes 400, `HTTP/2.0` 505. Idle socket closed at 3.0 s with no bytes.

## What's solid
Host check precedes routing on every verb; `ipaddress`-based literal test with `rpartition` and a validated port; single `_respond`/`send_error` path gives headers everywhere; caps are enforced in `process_request` before a thread exists with correct release on all paths (`process_request_thread` finally, and on start failure); IPv4-mapped IPv6 keys normalised; `/healthz` and `/api/state` share one `snapshot()`; tests are broad and the Host table is explicit.

## Open questions
None blocking. Whether the whole-connection deadline should be 3 s (head) plus a separate response write deadline, or one 10 s ceiling, is the implementer's call; either closes B1 provided the drip test is red first.

## Pass 2

**Verdict: approve.** Scope: the fix in `dashboard/dashboard/server.py` (per-connection daemon `threading.Timer` that calls `socket.shutdown`; `setup()` arms the head deadline, `parse_request()` re-arms the request deadline, `finish()` cancels it). Run: `PYTHONDONTWRITEBYTECODE=1 pytest tests/test_server.py tests/test_server_integration.py` gives 132 passed.

- **B1 fixed.** I re-ran the slow-drip attack against a real server. One header per second was dropped at 5.8 s; one every 0.2 s at 3.2 s; both were held for the full 40 s before. A response the client never reads (40 MB file, 4 KB receive buffer) released its slot at 10.1 s, so the deadline covers the write. 200 mixed aborts (silent, half request line, full request, RST with a large body pending) left `_total=0`, `_per_ip={}` and the thread count at baseline (2), also after 12 s. I did not re-run the cap tests as a separate step; they are in the 132.
- **M1 fixed.** The watchdog loop catches `Exception` and logs. Narrowing the catch to `ZeroDivisionError` turns `test_watchdog_thread_survives_store_and_callback_exceptions` red.
- **m2 fixed.** The docstring states the static rules. n1 and n2 are unchanged and are not defects.
- **Whole attack list re-run, unchanged.** All 62 probes return the same verdicts as Pass 1, with all six headers present. That covers the Host variants including IPv6 and duplicate/missing Host, `127.0.0.1.evil`, absolute-form, `//etc/passwd`, encoded traversal, HEAD (no body, correct length), OPTIONS, huge request line and header, pipelined, and chunked GET.
- **Mutants** (each restored; the file is byte-identical to before):
  - Drop the request-deadline re-arm: red.
  - Timer ×100: red.
  - Make `expire` a no-op: red.
  - Drop the `finish()` cancel: red (`test_deadline_timers_are_cancelled_when_a_request_finishes`).
  - A `sed` with `\n` in the pattern matched nothing, so that attempt was a no-op; the `finish()` cancel was covered by the separate mutation above.
- **Timer race review.**
  - Timer after a normal finish: `finish()` cancels it. The socket is closed and `socket.shutdown` on a closed Python socket raises `OSError`, which `expire` swallows. The fd is not reused under that object because Python sets it to -1 on close.
  - Timer firing mid-response: this is the intended abort. The write fails with `OSError`, which `_respond` logs at debug, and the slot is released by the existing `finally`.
  - Exceptions in the timer thread: only `OSError` is expected and caught. Anything else would print to stderr and leave the connection to the socket timeout, so nothing leaks a slot.
  - Residual (nit, not blocking): a timer already inside `shutdown` when `close()` runs could in theory hit a recycled fd. The window is microseconds and `cancel()` cannot stop a callback already running. Timer threads are bounded by the connection cap (32).
