# Dashboard — live-spec check against the shipped code (feature close, step 3)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0056

**Scope.** `dashboard/docs/DESIGN.md` (untracked, 413 lines, 12 numbered sections) checked against the committed code at `6e0180b7` (which includes the QA fixes: broader credential masking, emphasis stripped, heading holds the title only), plus `dashboard/AGENTS.md`'s pointer to it and the README's redaction list. Baseline is the code, not the plan (root `REVIEW.md`). Every claim group below was run, not only read: snapshot, routes, config, probes, redaction, exit codes, page gate. Not re-run: the 769-test suite (unchanged since Pass 2 of `docs/reviews/dashboard-d7.md`), live Docker tests, the Windows/LAN steps.

**CPG:** considered, not relevant — a new component with no `cpg_dashboard` graph; the spec describes behaviour that was exercised directly.

**Verdict: approve with suggestions.** No blocker and no contradiction of the code found in any contract the spec states; this is not "needs changes", so the close is not stopped by this review. Three small corrections (S1, S3, S4) should be applied before the `HISTORY.md` entry; none changes a contract.

## Spec-rule check (root `AGENTS.md`)

Header block present, `Status: active`, no `Version:`, no revision note, no `archived`; sections 1-12 are numbered; no change history or "fixed on" prose (the two "reserved/today" clauses in §2.2 state a present fact); citations are backticked paths (S2 for one prefix). A fact stated twice is consistent in both copies: 45 s in §2.3/§2.4/§4.2, 120 s in §3.6/§10, the 55 s budget in §4.2/§9, reason classes in §2.3/§6.3 (run: `REASON_CLASSES` has exactly the 14 listed; `FINDING_KINDS` the 9 in §2.2).

## Verified by execution

- **Snapshot (§2).** Live `/api/state`: `schemaVersion 1`, `pollS 10`, three areas in order with titles `Waiting on you`/`Execution`/`Health`, `count` = uncaused findings + notices, coverage only in Execution (`Needs recorded on 0 of 3 units; Depends on recorded on 8 of 212 items`, and the unresolved-tokens line). The page gate (§12) matches `valid()` in `web/app.js` clause by clause (state/count/notice rules, area id, `cause` null-or-string, poll clamp 5-60, 8 s abort, `credentials: omit`, failure texts).
- **HTTP (§3).** Routes and statuses as tabled: `/static/` and `/static/.x`, `/static/a/b.js`, `/static/../x`, `/static/%61pp.js`, `/api/state/` all 404; query string ignored; `/favicon.ico` 204; HEAD carries the GET `Content-Length`; POST 405 with `Allow: GET, HEAD`; a POST with a bad Host 421; HTTP/9.9 505, garbage 400, unknown verb 405; no `Server`/`Date`; **six** security headers on 204, 421, 405, 404, static, state and HEAD responses; over-cap connection 503 `busy` with `Retry-After: 5`, without Host check, and a silent socket closed at the 3 s header deadline; SIGTERM exit 0. `host_allowed` matrix (22 values: `localhost.`, ports 0/65536/6 digits, `@ , / \` whitespace, IPv6 forms, `08300`) all as §3.4.
- **Health (§5.4).** `falkor-chat`: `/health` under a path prefix; 200 healthy, 404/302/204/418 `bad-reply`, 500/503 `http-5xx`, `ftp://`, `http://`, text `invalid-config`, closed port `refused`. RESP: `+PONG` healthy, `-LOADING` `loading`, `-NOAUTH` `bad-reply` on a plain probe, garbage/`-ERR`/reset `bad-reply`, a never-answering server `timeout` at 3.0 s (three runs). The cypher paths (env pinned, direct exec) were run in `docs/reviews/dashboard-d7.md`.
- **Config and exit codes (§9, §10).** Port: plain ASCII integer, 10 digits refused, full-width digits refused; `nan`, `0.5`, `56` refused; cycle 33 + timeout 11 starts, 11.5 refused (`= 55.5`), cycle 40 refused; `DASHBOARD_PATH=/bin` refused (symlink), `/usr/bin` accepted; blank `ALLOWED_HOSTS` and `TEST_SEAMS=`/`=yes` accepted (seams stay off), blank `BIND` and `DOCKER_HOST` refused; `CYPHER_COMMAND=`/`CYPHER_ENV=x` refused without seams; exit 2 for refusals and arguments, 1 for a bound port, 0 on SIGTERM. `run.sh` execs `-I -m dashboard`; the unit has `RestartPreventExitStatus=2` (§11 is accurate).
- **Redaction (§7).** `waiting.free_text` run over 29 planted shapes: masked PEM (with and without end marker), `AKIA` (also split by spaces), `sk-`, `ghp_`, `ghs_`, `xoxb-`, URL password, `Bearer` with a digit or mixed case, `password=`, `api_key=`, 40- and 64-hex, mixed 32+ run, and a wordlike long slug is left alone; **not masked:** `ASIA...`, `xoxe-...`, UUID, hyphenated hex, all-letter and all-digit runs, an all-letter hex run, `Basic <b64>`, `Token <v>`, `password: v`, `pass=v`, `Bearer abcdefgh`, `secret=abc`. Emphasis `**x**`, `__x__`, backticks dropped; zero-width, bidi and ANSI stripped; `plain` leaves `**x** AKIA...` untouched. This is exactly §7's mask list and "Known limits" list.
- **Read-only (§8).** The import allowlist in `tests/test_guards_readonly.py` and the `COORDGRAPH_HOMES` rule match item 4; a planted `# AUTH foo` in a scratch copy turns `test_package_sources_never_mention_auth_or_credential_files` red (see S1).

## Ruling on the AUTH/requirepass guard

**The guard is in the tree; the gap is a plan-versus-spec wording matter, not a security defect.** Two guards exist: (1) `tests/test_probe_resp.py` `AUTH_GUARD = \bAUTH\b|requirepass|\.config/ccg`, scanning `SRC.rglob("*.py")` (every dashboard source, widened after D3's m6 in `docs/reviews/dashboard-d3.md`), with a positive control (`test_auth_guard_regex_has_a_positive_control`); I mutated a copy and the scan went red. (2) `tests/test_guards_readonly.py:266-284`: the recording server asserts no `AUTH` command and no `AUTH` byte in a full waiting cycle, and a planted `AUTH` and `GRAPH.QUERY` sent around the wrapper are seen by the recorder (the security review's m2 control). So the security review's NOAUTH/recording requirement is met. What is missing is the **spec's** mention (S1): §8 item 4 lists the guards but not this one.

## Findings

### Minor

**S1. DESIGN §8 item 4 omits the credential guard.** The section describes the static guards and the wire test but not that no source file may mention `AUTH`/`requirepass`/`~/.config/ccg` (`tests/test_probe_resp.py`) nor that the wire test asserts no `AUTH` is sent. §5.4 says "no credential is sent", so the claim is right but its guard is unnamed. Add one clause naming both tests. (Verified by the mutation above.)

**S2. One citation lacks its component prefix** (§8 item 4: `tests/test_guards_readonly.py`; it should be `dashboard/tests/test_guards_readonly.py`). The sentence "Code symbols below are in `dashboard/dashboard/`" does not cover test paths. Same for §12's bare `web/`: covered by that sentence, fine.

**S3. README overclaims one token family and AGENTS.md summarises a stale list.** README line 93 says `xox*-...` tokens are masked; `xoxe-1234567890-abcdefghij` is not (run), and §7 correctly says `xox[abprs]-`. Fix the README to `xox[abprs]-...` (and `gh[pousr]_...`). `dashboard/AGENTS.md`'s redaction bullet says `free_text` does "controls stripped, redacted, clipped to 600" and names only three unmasked classes; it omits emphasis stripping and `Basic`/`Token`/`password:`/`pass=`. One clause citing `docs/DESIGN.md` §7 replaces the list (one home for a fact).

**S4. The unit template's example `DASHBOARD_PATH` is refused by the service.** `deploy/dashboard.service:24` suggests `#Environment=DASHBOARD_PATH=/usr/local/bin:/usr/bin:/bin`; run on this host it exits 2 (`/bin` is a symlink to `usr/bin`), which `DESIGN.md` §9 states correctly. An owner who uncomments the example gets a refused unit. Fix the example to `/usr/local/bin:/usr/bin` (code owner `coder`); the spec needs no change.

### Nit

- `dashboard/model.py:115` still says an unreadable result "yields one source-unreadable finding"; compose emits a notice and §2.2/§2.3 say so. Reword the comment.
- Plan-versus-code differences the writer listed, ruled: **45 s versus 60 s** is not a difference (45 s is the maximum result age, 60 s the end-to-end bound of 38 s worst case; §2.4/§4.2 are correct); **notice versus finding** — the code emits notices, the spec matches the code; **second `graph-drift` Waiting finding** — present in `checks/drift.py:85-88`, spec §5.3 matches; **`source-unreadable` never emitted** — true in code, §2.2 says reserved. The code wins in all four; none needs a spec change, and the plan is archived by the close.

## What is solid

Every behaviour contract in §§2-12 that I exercised held, including the numeric edges (cycle 33/11 passing at exactly 55, the 3.0 s RESP deadline, the 421-before-405 order, the six headers on every status class). The spec states current behaviour only, with its limits ("Known limits", "not a credential-level guarantee") stated rather than hidden.

## Proposed `REVIEW.md` lines

Target: root `REVIEW.md`, "Always check". All three are **additions that widen a check; none narrows** (no `cobb` gate needed), and no existing line is now enforced elsewhere, so no prune is proposed. Sources are named per line.

1. (source: `docs/reviews/dashboard-d2.md` M1; the budget case is its M2) "A staleness or freshness check that clamps a negative or non-finite age to zero is fed a future stamp, NaN, inf and a stamp from the wrong clock (wall versus monotonic), and must report 'not fresh' for each; a test that pins the clamp is a check that cannot fail."
2. (source: `docs/reviews/dashboard-d4a.md` B1, M1) "A subject or owner resolved by a heuristic over free text may only keep an item visible, never hide it; run it over the whole real corpus and list every item it closes. A planted test for a known-wrong case is built from the real files' shape (read them), not from the plan's description of them."
3. (source: `docs/reviews/dashboard-d7.md` m1, run: a planted `PYTHONPATH` replaced the real package in the service; `-I` fixed it) "A launcher that scrubs one environment family from an unattended or network-facing process is checked against every other variable that decides what code the interpreter or loader runs (`PYTHONPATH`, `PYTHONSTARTUP`, `LD_PRELOAD`, `BASH_ENV`, `ENV`), one planted value each, and the scrub of the named family alone is a bound, not proof." Note for the applier: `-I` covers the `PYTHON*` variables; `LD_PRELOAD` is inferred, not run, to remain inherited.

The D3, D4b, D5, D6 and plan/requirements reviews proposed none.

## Open questions

None. The close may proceed on this review's verdict once S1, S3 and S4 are applied or consciously deferred; the stopping signal is unchanged: no close on "needs changes", and this review does not say that.
