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

## Pass 3 — re-gate of the redaction-bound fix and the unit hardening (uncommitted diff)

Scope: `git diff` of `dashboard/checks/waiting.py`, `tests/test_text_safety.py`, `tests/test_deploy_guard.py`, `deploy/dashboard.service`, `README.md`, `docs/DESIGN.md`. Pass 2's S1-S4 and the two nits: fixed in the tree before this diff (DESIGN §8 names both credential guards with `dashboard/` prefixes; README/DESIGN say `xox[abprs]-`; AGENTS.md carries emphasis stripping; the unit example reads `/usr/local/bin:/usr/bin`; checked by grep). CPG: considered, not relevant.

**Verdict: needs changes** — one blocker (P3-1, a one-line spec omission under the standing rule "a contract the shipped diff changed that the live spec omits is a blocker"). The fix itself is sound; nothing else blocks.

Executed:
- **Timing, my own harness** (`a-`, `ab-`, `/`, `=`, `:`, `a=`, `a:`, base64, hex, spaces, `**a `, `__a `, backticks, `a://`, `http://a:`×N, `\x1b[`/`\x1b]`×N, control bytes, `AKIA `×N, and each of 16 keywords as repeat, with a hyphen prefix, as a long prefix, and followed by `=`, `:` or spaces; 14 redaction/strip regexes plus both emphasis patterns, applied raw). N=4,000: no regex over 0.05 s. N=20,000: `_EMPH0` 0.74 s (`**a `×N), `_EMPH1` 0.72 s, `_URL_PASSWORD` 0.12 s: quadratic on their own, so **the bound is the defence for these, not the `{0,40}`**. Through the public entry points (`free_text`, `plain`, `redact`) at N=200,000 the worst over all inputs is **0.029 s**; every call site in `checks/` goes through those (grep: no direct regex use). Raw `strip_controls` at 2 M characters: 0.01-0.11 s (linear).
- **Masking and false positives** (43 shapes): masked with the secret part gone: JWT (3-segment, 2-segment, in text), `key=value` bare, spaced, quoted, JSON, prefixed (`db_password=`), `x-api-key:`, `key: value` with 8+ mixed alphanumerics (also quoted, no space). Unchanged: prose with the words (`token is rotated weekly`, `secret: none`, `token: (n/a)`, `token: 12:30:45 UTC`, `token: sqlite3`), paths and slugs through `free_text` and `plain`, `https://example.com/token: x`. Over-masking accepted: `secret: abc12345 is a placeholder` is masked.
- **Mutants on a copy** (real tree untouched; baseline there has one failure from the copy's missing real corpus, so "red" means beyond it): `{0,40}`→`*` 35 failures; `MAX_SCAN` 4,000→400,000 hangs the suite until my 100 s timeout; `redact` slice removed 20 failures (74 s); JWT pattern disabled and the colon rule removed each add a failure. All killed.
- **Unit as a whole:** `systemd-run --user` transient with all fifteen properties of the template (the eight new ones included, `CapabilityBoundingSet=` empty) running the real `run.sh` on a scratch port: `/healthz` 200, `/api/state` Health shows only `ccg-falkordb` (down on this host); the `cypher-mcp` probe through `docker-run.sh` is healthy under the filter, so the docker path works. Stopped by name; nothing installed. `systemd-analyze --user verify` clean earlier; README's `BASH_ENV` note is true of a `#!/usr/bin/env bash` script.

### Findings

**P3-1 (blocker, spec) DESIGN §11 lists the unit's directives and now omits eight of them.** The sentence enumerates `NoNewPrivileges ... KillMode=control-group`; the unit also sets `ProtectKernelTunables`, `ProtectKernelModules`, `ProtectControlGroups`, `RestrictRealtime`, `RestrictNamespaces`, `UMask=0077`, `SystemCallFilter=@system-service` and an empty `CapabilityBoundingSet`. The README was updated, the spec was not (the DESIGN diff touches §7 only). Fix: add the eight names to §11 (or say "and the directives of `deploy/dashboard.service`" and cite the file). The guard test already pins them.

**P3-2 (minor) Slicing before collapsing leaks a partial secret at the boundary.** `free_text` slices `[:MAX_SCAN]` before `strip_controls` collapses whitespace, so a secret that starts inside the last characters of the slice is cut and the cut part no longer matches any pattern: `" "*3,990 + "AKIAABCDEFGHIJKLMNOP"` → `AKIAABCDEF`; `" "*3,969 + <40-hex sha>` → its first 31 characters; `ghp_a1a1a1`. The same hole existed at 20,000; the lower bound makes it likelier only by lowering the padding needed. I ran the reorder: collapse first (linear), then slice `[:MAX_SCAN]` and redact — both inputs came out `[redacted]`. Fix in `free_text`/`plain`: `strip_controls(str(text)[:200_000])[:MAX_SCAN]` (or cut back to the last whitespace). Pin with the two inputs above.

**P3-3 (nit) The documented limits are narrower than the behaviour.** DESIGN §7 and README say "a plain-word `password: value`" is unmasked. Also unmasked (run): `password: 12345678`, `password: Abcdefgh`, any colon value under 8 characters, and `pass=abc123`; and a keyword preceded by 41+ word characters with a pure-letter value (`ANTHROPIC_API_KEY_FOR_PRODUCTION_DEPLOYMENT_TOKEN=hunterhunter`) is unmasked, a consequence of the `{0,40}` bound that §7 states but the limits list does not. Say "a colon value under 8 characters or without both letters and digits".

**P3-4 (nit) A regression of the bound hangs the suite rather than failing it.** The timing test has no hard limit: `MAX_SCAN` at 400,000 ran until my timeout killed pytest. Run the worst-case inputs in a subprocess with `timeout` (or pytest-timeout) so a regression is one red test.

### Dispositions

- Security Pass 2 major (quadratic `_KEY_VALUE` prefix): **fixed** — prefix bound, `MAX_SCAN` 4,000, `redact` slicing its own input; three layers, each removable-by-mutant and killed.
- JWT mask, colon form, §7/README lists: **match the code** (checked shape by shape) except P3-3.
- The unit's eight added directives: **work as a whole** (run), but **spec omits them** (P3-1).

## Pass 4 — re-check of P3-1..P3-4 (same reviewer, by execution)

**Verdict: approve with suggestions. The close may proceed.** No blocker or major remains, and the live spec now matches the shipped contract: DESIGN §11 no longer enumerates the unit's directives and cites `deploy/dashboard.service` as their one home (the file carries all fifteen, run under `systemd-run --user` in Pass 3), §7 states the 4,000-character bound, the `{0,40}` prefix, the JWT and colon rules, and the limits list now matches behaviour (N1 below). CPG: considered, not relevant.

- **P3-1 fixed.** `docs/DESIGN.md` §11 cites the unit file; no list left to drift. The guard test still pins the eight directives.
- **P3-2 fixed.** `_bounded` = `strip_controls(text[:PRE_SCAN])[:MAX_SCAN]`. My straddle probes (AKIA, 40-hex, `ghp_`; padding of newline, space and `\x01`; offsets 10, 21, 31, 41 from the cut) all return `[redacted]`; none leaves a fragment. `strip_emphasis` and `redact` also slice their own input.
- **P3-3 fixed, one wording nit (N1).** README now says "all digits, all letters or under 8 characters" and the 41+-character keyword prefix; checked: `password: 12345678`, `password: Abcdefgh` and the 43-character `..._TOKEN=hunterhunter` stay unmasked, `token: 1234567x` is masked.
- **P3-4 fixed.** The worst-case inputs now run in a forked child with a hard deadline: on a copy, `MAX_SCAN` 400,000 gives 28 failures in 43 s and `{0,40}`→`*` 36 failures in 19 s, instead of a hang. The test file alone: 159 passed (1 failure on the copy is the real-corpus test, which needs the real tree; same as Pass 3).
- **Re-run, my own set:** timing harness N=4,000 none over 0.05 s; N=20,000 raw `_EMPH0`/`_EMPH1` 0.72-0.74 s and `_URL_PASSWORD` 0.12 s as before (the bound protects them); through `free_text`/`plain`/`redact` at 200,000 the worst is 0.033 s. Full suite run alone: **918 passed, 20 deselected, 330 warnings** (108 s).

New, minor:
- **N1 (nit) DESIGN §7 limits example is mislabelled.** It lists `password: 12345678` and `password: Abcdefgh` under "a colon value under 8 characters"; both are exactly 8 characters (all digits, all letters). Say "a colon value under 8 characters, all digits or all letters". README's wording is right.
- **N2 (minor) The 330 `DeprecationWarning`s are a defect worth a one-line fix, not a blocker.** `popen_fork.py:66: This process is multi-threaded, use of fork() may lead to deadlocks in the child`: Python 3.12 warns because earlier tests leave scheduler/server threads alive. Two effects: the suite's own summary is noise that can hide a real warning, and a forked child can inherit a held lock (logging, import) and hang, which the parent's deadline would report as a false "timeout" failure of the redaction test. Use `multiprocessing.get_context("forkserver")`, or run the child as `python -I -c` under `subprocess.run(timeout=...)`, or at least `@pytest.mark.filterwarnings("ignore:.*fork\\(\\)")` on that test with a comment saying why.
- **N3 (note, not a finding) One flake seen under load.** `tests/test_server.py::test_one_source_cannot_lock_out_another` failed once (`ConnectionResetError`) during a full run that overlapped my CPU-heavy mutant runs; alone the file passed three times (133) and the whole suite passed (918). Consistent with the root rule to run timing tests under oversubscription before calling them stable: it is the D5 gate's test, not part of this diff; mention it to whoever owns the next D5 revision.

## Pass 5 — feature close, guidance round: `dashboard/docs/DESIGN.md` §2.2, §5.3, §12 against `f14fa489..HEAD -- dashboard` (5 commits, uncommitted spec diff)

**Verdict: needs changes (two small spec fixes, B1 and B2; then the close may proceed).** CPG: not applicable — a documentation check against a diff. No `Version:` or revision note, no change history, numbering kept (the diff touches only §2.2, §5.3, §12).

Checked statement by statement against `model.py`, `checks/drift.py`, `web/guidance.js`, `web/app.js`, `web/style.css`, `web/index.html`. Full `dashboard` suite run: 1056 passed, 20 deselected, 175 s. Confirmed true: the `paths` contract (optional, absent when empty, at most 20, `is_whole_path`, kind-gated raise, `plain(path, 200) == path`, parse-error exclusion in both findings, `files` text unchanged); the guidance keys, wildcard order, entry shape, fallback sentence and `typeof Guidance`/try-catch guard; the `syncCommand` refusal list (read line by line against the code) and the `else` condition; the `<details>` for notices and banner, open-state keys `<area>:notice:<source>` and `banner`; the CSS claims for `.cmd`; no `innerHTML`/button/form/link/input anywhere in `web/` (grep); the five fixed commands name real executable files (`ls -l`); `/static` allowlist needs no change (`guidance.js` is a flat `.js` name); "nothing to expand" is gone from §12.

- **B1 (blocker, spec) §12 states the font invariant twice, in contradiction.** Line 455 still says `one font-family, at most six font sizes ...`; the added clause in the same sentence says `two font families on the page`. The test (`test_web_page.py::test_type_and_spacing_follow_one_scale`) asserts exactly two on the kinds page with every `<details>` open; the clear page has no `.cmd`, so it has one. The old clause was left and the new one appended. Fix: replace in place, e.g. `at most two font families (the system sans stack; one monospace stack on `.cmd` only, so a page with no command shows one)`. The §12 *Theme* bullet's `system font stack, no web font or asset` also needs `, plus one system monospace stack for commands` (still true: no web font).
- **B2 (blocker, contract) §12 `valid()` gate omits `paths`.** The gate sentence (`findings (`area` equals the area id, `cause` null or string, `detail` all strings)`) is the page's contract with the server; the diff added `f.paths === undefined || strList(f.paths)` (`app.js:375`), so a present non-list or non-string `paths` makes the whole body `unexpected reply`. Fix: add `paths` absent or a list of strings`. (The count, 20, and whole-path rules are enforced server-side only; say so by citing §2.2 rather than restating.)
- **m1 (minor) Fixtures bullet omits `state_drift.json`.** `gen_fixtures.py` now also writes `tests/fixtures/state_drift.json` (hostile file names in `paths`), and `test_drift.py:314` fails when it differs from a fresh render, the same property the bullet states for the two `state_kinds*` files. Say `three fixtures` and name it.
- **n1 (nit) Fixed-commands wording.** `docker ps` is not an executable file of the repo, and `cypher-mcp/build.sh` builds an image, so `name existing executable files and never wipe or rebuild` reads wrong on a literal check (the test is about the store wipe and graph rebuild). Say `name existing executable files (or `docker ps`) and never wipe the store or rebuild the code graph`.

### Proposed `REVIEW.md` additions

None. B1 and B2 are already covered by the *Always check* lines on a spec update's unchanged lines (a contradiction with the diff) and on a validator's description fed every optional property the writer can emit. Both were found by those lines, not by a gap in them.

## Pass 6 — re-check of B1, B2, m1, n1 (uncommitted `dashboard/docs/DESIGN.md`)

**Verdict: approve. The close may proceed.** CPG: not applicable.

- **B1 fixed.** The font invariant is stated once (§12 line 455: one family on the clear page, the monospace stack only on `.cmd`, absent there) and the Theme bullet says sans stack plus one monospace on `.cmd` only; no `two`/`one` contradiction remains (grep `font famil|font-family`). Matches `style.css` (`* { font-family: inherit }`, one `font-family` on `.cmd`) and the test's two-family assertion on the kinds page.
- **B2 fixed.** The gate sentence says `paths`, when present, is a list of strings and that `null` or a non-string entry fails; `app.js:375` (`undefined || strList`) agrees, and `null` fails `strList`.
- **m1 fixed.** Three fixtures named; `test_drift.py:314` pins `state_drift.json`.
- **n1 fixed, and "seven commands" is true.** `guidance.js` has nine `c(...)` calls, seven distinct strings: `ccg-falkordb.sh up`, `ccg-falkordb.sh status` (three uses), `start_falkordb.sh -d`, `docker ps --filter name=falkordb-dev`, `start_server.sh`, `docker ps`, `cypher-mcp/build.sh`. The sentence's split (five scripts incl. `up`/`status`, `docker ps` twice) matches; the scripts are executable (Pass 5 `ls -l`) and none wipes a store.
- **Cross-check of the four against each other and the neighbours:** no new contradiction; the 600-char/20-path statements, the Fixtures bullet and the gate sentence agree with §2.2. Not rerun: the suite (spec-only change since Pass 5's 1056 passed).
- Residual nit, not a finding: "one family on the clear page" is true by CSS but no test pins it (the test measures the kinds page only).
