# Review: Dashboard plan

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056 · **Item:** `GAL-F0056`

## Scope & verdict

Scope: `docs/plans/dashboard.md` (architect, untracked, first revision) against `docs/requirements/dashboard.md` (FR-1..FR-11, AC-1..AC-9), `docs/reviews/dashboard.md` (requirements review; not edited), root `AGENTS.md` and root `REVIEW.md`. The plan's factual claims were checked against `coordination-graph/`, `cypher-mcp/docker-run.sh`, `.mcp.json`, `cpg/infra/ccg-falkordb.sh`, `falkor-chat/docs/SERVER.md`, `skills/work-items/scripts/wilib/store.py`, and the live `coordination` graph (read-only Cypher) and host (`ss`, `docker ps`, `curl`). Nothing was built, so the plan's own tests were not run. No `-impl` scope.

**Verdict: approve with suggestions.** No blocker. Five majors (M1..M5) are cheap to fold into the plan and should be folded before D3/D4 are dispatched, because each changes a unit's interface or a done-condition.

CPG: considered, not relevant — a new component with no existing code under change; the review reads library call paths directly.

## Verified claims (the plan's section 2 facts)

| Claim | Result |
|---|---|
| Every coordgraph read goes through `ro_query`; `views.ro`, `needs_view`, `drift.check` importable | **Confirmed.** `grep ro_query/.query(` over views, needs_view, drift, identity, commands_propose: no `.query(`. I ran `drift.check`, `Q_PAUSED`, `Q_REVIEWS`, `Q_REQUIREMENTS` against the live graph through a wrapper with only `ro_query`: they ran (drift 0.11 s), and `wrapper.query` raised AttributeError. `identity.load_identity` is the exception, see M1. |
| No open `Item` has `dependsOn`, no `Unit` has `needs` | **Confirmed**: 231 items (all `open=true`, 0 with `dependsOn`); 1366 units, 0 with `needs` (plan says 550 in five statuses; same conclusion). |
| 13 needs-changes reviews | **Confirmed** (13 rows, all `active`; list in Appendix). |
| 5 requirements without a plan | **Confirmed**, by a filesystem check using the plan's own rule: `cobb-implementation-boundary`, `team-engagement-in-other-repos`, `agent-team-sandbox`, `agent-import`, `deliverable-provenance` (plus `dashboard` until this plan landed). Note `views.Q_REQUIREMENTS` does *not* implement this (it joins a ledger by slug, returns all 13); the plan correctly defines its own. |
| Drift positive control | **Confirmed**: one `unsynced` file `docs/reviews/connected-code-graph-td-red-tests.md`. |
| Ports | `falkordb-dev` 0.0.0.0:6379 and :3000 confirmed; falkor-chat listens on **127.0.0.1:8200** (`GET /health` returned `200`, SERVER.md:261 says `RO_QUERY RETURN 1`); 6390 is not listening (ccg-falkordb down, as stated); 8300 is free. |
| ccg-falkordb answers `NOAUTH` | **By source only** (`cpg/infra/ccg-falkordb.sh:232, :495`): the store is down, so I could not observe it. Stock Redis behaviour for an inline `PING`; accept, but the live test must prove it against `--throwaway`. |
| `.mcp.json` cypher entry | Confirmed, matches section 2 (`bash -c exec "$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"`, `FALKORDB_HOST`/`PORT` env). |

## FR/AC coverage

| FR / AC | Design element | Test that can fail | Note |
|---|---|---|---|
| FR-1 / AC-1 | 3.5 budget, scheduler, page poll | injected-clock tests + `measure_latency.py` | Arithmetic checks (15+12+10+1 = 38; I re-derived the worst case). Gaps: M4, m3. |
| FR-2 / AC-2 | 4.3 page | fixture render, QA Chromium | ok |
| FR-3 / AC-3 | `<details>` | fixture render | ok |
| FR-4 / AC-4 | 3.1 Alarm, area states | `state_clear.json` computed-style test | combined case flawed, M5 |
| FR-5 | registry | n/a | ok |
| FR-6 a/b/c | 3.1 defs | one example + near-miss each | ok; (b) is filesystem, not graph |
| FR-7 | blocked unit/item defs | examples + near-miss | dormant on real data (Q1); item rule invented, m1; identity degrade, M1 |
| FR-8 / AC-5 | 3.3 probes | fakes + QA stop procedures | cypher probe, M3/m2 |
| FR-9 / AC-7 | bind 0.0.0.0 | config test + QA from another device | exposure, M2 |
| FR-10 / AC-8 | unreadable notices | refuse/hang/error connection test | cross-area cause conflicts, M5 |
| FR-11 / AC-9 | `drift.check` | live scratch-ledger edit | ok |
| AC-6 | 3.4 layers | wrapper/405/static guard | claim "no data written anywhere" is false, M1 |

## Findings

### Major

**M1. The coordination check's identity step writes and locks, contradicting AC-6's design and the plan's "no data is written anywhere" (3.4, section 10).** *Verified by reading.*
`checks/coordination.py` needs an `Identity` for `needs_for` and `make_resolver`; the plan names `identity.load_identity(repo_root)`. That calls `wilib.store.Store(...).read_state()` (`skills/work-items/scripts/wilib/store.py:169`), which takes an **exclusive `flock`** on the work-items lock (`_locked`, `:109-116`, `mkdir(parents=True)`), runs `git rev-parse` (and `git for-each-ref`/`git show` per ref when the journal is empty), and `_reconcile` **appends missing events to the git-common-dir journal** (`:127-130`, `_append`). So every 15 s cycle the dashboard contends for the lock agents use to allocate IDs, and in a fresh worktree/clone it writes `journal.jsonl`. The ReadOnlyGraph wrapper and the static guard (`.query(`, `bootstrap`, ...) see none of this because it lives in `wilib`, not `dashboard/`.
Second, `load_identity` "never raises": on any failure it returns a degraded `Identity` (`registry None`, `why=...`, `identity.py:81-95`). Every `Needs` then resolves `unresolvable`, which the plan's blocked-unit rule drops silently, so FR-7 would read "clear" with the registry broken, which is the false all-clear FR-10 forbids.
Fix: (a) build the identity once per process start, or per cycle from a lock-free read of the tracked registry (`Store.read_tracked()` plus `events.fold`; decide with the implementer whether `unflushed` matters, which I did not run), never `read_state`; (b) if `identity.registry is None`, return `unreadable` for the Execution area naming "work-item registry"; (c) add a guard test that the process creates no file and no lock under `.work-items/` or the git common dir (snapshot the tree before/after one cycle in a scratch repo; mutant: swap in `read_state`); (d) rewrite the "no data is written anywhere" sentence to what holds.

**M2. DNS rebinding is not excluded by "GET only", and the AC-7 test asserts the vulnerable behaviour (3.6, section 6).** *Inferred from the design; standard attack.*
The plan treats a read-only GET service as immune. Rebinding is a read attack: a web page the owner opens resolves its own name to the dashboard's LAN/loopback address and, now same-origin, reads `/api/state` (every title, path, question text, service status). The no-CORS header does not help once the origin matches. The test row for AC-7 requires "no 401/403 for a request with a foreign `Host`", which locks that exposure in.
Fix: reject requests whose `Host` is not an IP literal, `localhost`, or a name in `DASHBOARD_ALLOWED_HOSTS` (421/403); keep "no login prompt" for legitimate hosts (AC-7 is about credentials, not about arbitrary Host values). Test: foreign `Host: evil.example` is refused, `Host: 192.168.x.y:8300` and `localhost` pass; mutant: remove the check. Record in the exposure note.

**M3. The cypher probe executes whatever `.mcp.json` says, every 15 s, from a restarted service (3.3).** *Inferred; precedent in `docs/reviews/mcp-json-edit-bypass-incident.md`.*
`.mcp.json` is an agent-reachable config file and the repo has a recorded incident about edits to it bypassing a guard. The dashboard turns it into an unattended, auto-restarted exec channel on the owner's account, and the security pass is scheduled only after D7. Reading the command is also unnecessary: the wrapper path is fixed.
Fix: either hard-code the expected argv (`bash -c 'exec "$REPO/cypher-mcp/docker-run.sh"'`) and read only `env.FALKORDB_HOST/PORT` from `.mcp.json`, or refuse to run when the parsed command differs from that shape (probe reports `unreadable: .mcp.json command changed`). Move the `security-expert` pass ahead of D3, or at least give it the D3 design now. Test with a planted `.mcp.json` whose command is `touch <marker>`: marker must not appear.

**M4. The seam between D2, D5 and D6 is undefined, and who guarantees "never a stale all-clear" is ambiguous (4.2, 5).** *Verified by reading the step table and 4.2.*
D2 owns `scheduler.py`/`compose.py`, D5 `server.py`, and they start in parallel with only `model.py` fixed by D1. 4.2 defines `Check`, `CheckResult`, `Finding` and the JSON, but no `Snapshot`, no `compose(results, now)` signature, no scheduler accessor the server calls. 3.5 says the server computes `ageS`/`stale` "at request time" while the max-age synthesis (45 s to `unreadable`) is listed under D2 and "composer". If composition runs in the poller thread, a dead poller leaves `areas[].state = "clear"` in the JSON (only `stale:true` and the page banner protect the reader); `curl`/other consumers read all-clear. Also `/healthz` returns 200 regardless, so systemd (`Restart=always`) never restarts a dead poller.
Fix: put `Snapshot`, `compose(results, now) -> state` (pure, run on every request over the stored last `CheckResult`s) and the scheduler read method in D1's `model.py`/protocol; D5 then needs only that. Make the poller loop catch-all so it cannot die silently, and make `/healthz` return 503 when the oldest result is older than the max age. Add mutants: poller thread stops, expect `/api/state` areas not `clear`, `/healthz` 503.

**M5. Cause correlation conflicts with FR-10/AC-8 and the AC-4 combined test uses the wrong instance (3.3, 6).** *Inferred; traced through the plan.*
(a) A caused finding "renders indented and muted under the root finding", but the root (`falkordb-dev`) is in the Health area while falkor-chat/cypher/coordination findings sit in other areas (coordination in Waiting and Execution). When `falkordb-dev` is down, Waiting and Execution have `count 0`, no chip, and a muted line; that is the "area looks empty or healthy" state AC-8 forbids. (b) The AC-4 combined case (one paused unit plus "one stopped fake FalkorDB") cannot happen on the real stack for `falkordb-dev`: stopping it also removes the question. The only independent real pair is a question plus `ccg-falkordb` stopped.
Fix: keep unreadable notices for the coordination areas uncorrelated (full problem style, counted) and apply `cause` only inside Health; or render a cross-area pointer that is itself a problem-style row. Rewrite the AC-4 combined test on `ccg-falkordb`, and add a test that stopping the fake `falkordb-dev` leaves no area rendering "Nothing to report". Add the correlation mutants (drop `depends_on` on one check; attach `cause` when the dependency is healthy) to the section 6 list.

### Minor

**m1. The blocked-item rule is the plan's invention, and it mishandles `rejected`.** FR-7 says "as the coordination tooling derives it"; for units that is `needs_for`, for items there is no derivation (the nearest is `propose.py`'s dependency kinds: internal/external/delivered/unknown). The plan's rule treats `open=true` as unfinished, but 20 items carry marker `rejected` with `open=true` (measured), so a dependency on a rejected item shows "blocked" forever. Decide: treat `rejected` as finished-or-unknown, state it in 3.1, add the near-miss. Mention in Q1 that the item rule is plan-defined.

**m2. "Same path an agent uses" is not true for a stale image.** With `CYPHER_MCP_NO_AUTOBUILD=1` (`docker-run.sh:80`), any edit under `cypher-mcp/` changes the content-hash tag and the probe goes red until someone runs `build.sh`, while a new agent session would silently autobuild. Surface the wrapper's last stderr line as the reason ("image ... not built"), and say this in the README. Also unverified: that SIGKILL of the probe's `docker run -i` leaves no container (the stdin-EOF path should reap it; my own attempt to test it was blocked by the auto-mode classifier). Add a leak test that counts containers with label `cypher-mcp=1` before/after a killed hung probe, using a unique `CYPHER_MCP_IMAGE`-independent marker (a stub image run), and prefer SIGTERM first so `--init` forwards it.

**m3. Browser-side staleness.** A hidden tab is timer-throttled (Chromium: about once a minute after a few minutes), so FR-1's "updates itself" fails invisibly on the all-day open tab. Add a `visibilitychange` immediate refetch and an `AbortController` timeout (about 8 s) on the fetch so a hung connection produces the banner. Test with a fixture where the fetch never resolves.

**m4. A listed guard cannot pass as written.** 3.3 says a test fails if the code names `AUTH`; `probe_resp.py` must contain `NOAUTH`. Match `\bAUTH\b|requirepass|\.config/ccg` and plant `AUTH foo` as the positive control.

**m5. D4 is sized as one unit but carries most of the logic.** Three waiting definitions, two blocked definitions, identity, resolver, drift, coverage line, two new Cypher reads. It is under the 5-file bound but is the critical path; split `waiting.py` (a, b, c) from `blocked.py` + `drift` so the two can be gated separately, or state that the unit gets a double gate on its own.

**m6. Unbounded server threads.** `ThreadingHTTPServer` with a 10 s socket timeout lets a LAN client hold unlimited threads open. Cap concurrent connections (semaphore, 503 over the cap). Low stakes, one test.

**m7. Ops notes.** `systemctl --user` units stop when the last session ends unless `loginctl enable-linger` is set; D7 should state it and verify after a WSL restart. Config names missing: the coordination graph key (`coordgraph`'s `Config.key`) is not in section 4.2's config list; startup refusal (budget > 55) is visible only in `journalctl`; say so.

**m8. The plan cites an ephemeral path.** Line 5 cites the probe at `/tmp/claude-1000/.../scratchpad/probe_cypher_mcp.py`, which will not survive; copy the script under `dashboard/tests/live/` (it is the D3 live test's basis) or drop the citation.

### Nits

- 3.3 says `depends_on` lives in `registry.py`, 4.2 puts it on `Check`; pick one (it is a `Check` attribute).
- 4.2 `observed_at` is monotonic: define `ageS` and `stale` explicitly (age of the oldest result among areas, or per source).

## Stakeholder questions (8)

- **Q1 (FR-7 dormant): sane default, tell the stakeholder.** It is not a requirement conflict, but "blocked reads empty regardless of reality" is the kind of fact the owner needs before sign-off; keep the coverage line and ask once. Add that the items rule is plan-defined (m1).
- **Q2 (FR-6 literal, 13 + 5 rows forever): default is right for the build, but the stakeholder must be told, and the build should expose the narrowing as one config/predicate.** FR-6(c) and AC-4 "nothing needs attention" are unreachable on the real tree today (13 needs-changes + 5 unplanned + 1 drift + `ccg-falkordb` down). That is a requirement-vs-reality conflict for the owner, not an architect default; present it with the 13-row list (Appendix). Note that Q2's suggested alternative (non-terminal documents only) needs a signal the graph lacks for reviews.
- **Q3 (ccg-falkordb intentionally off): literal alarm is spec-conformant (FR-5, AC-5 say "stopped" alarms), so the default stands, but the opt-out should not be silent.** If ever built, an opted-out service must still render a muted "expected down" row so an opt-out cannot become the false all-clear FR-10 forbids.
- **Q4 (WSL2 networking): correct to ask the owner; cannot be defaulted** (`devops` consult). AC-7 stays unverifiable until answered; D7/D8 must not close without it.

## Test strategy and mutants

Behaviours are well chosen and mapped to ACs; the time-bounded probe cases (hang, refuse, non-JSON, descendant surviving first signal, measured grace) meet the root `REVIEW.md` bar. Gaps in the mutant list: add the M1 (`read_state`), M2 (Host check removed), M3 (command read from `.mcp.json` unvalidated), M4 (poller dead, `/healthz`), M5 (cause attached when dependency healthy; `depends_on` dropped) mutants; the `innerHTML` guard needs a positive control (planted `el.innerHTML=` must fail it); `ReadOnlyGraph` rejection of write text through `ro_query` is already specified and is right.

## What's solid

- Tooling decision and the rejected-option table are proportionate; one stdlib process fits the stated scope, and the JSON snapshot is a real seam.
- Definitions in 3.1 resolve the requirements review's M-a..M-d; each has an example plus near-miss in section 6.
- Layered read-only enforcement (server-side `RO_QUERY`, no-`query` wrapper) is real, and I confirmed the wrapper approach works against the live graph.
- Budget arithmetic is correct and the startup refusal makes it enforced, not aspirational; single-flight bounds thread leaks; a timed-out check's result is replaced, never carried over.
- Honest measurements and open questions; probe uses no credential for `ccg-falkordb`.

## Open questions

1. M1(a): is a lock-free registry read acceptable for `Needs` resolution (does `unflushed` matter to `needs_status`)? Implementer to answer before D4; I did not run it.
2. Should Q2 be put to the stakeholder before D4 (it changes what the owner sees on day one) or after the first deployed look? My recommendation: before.

## Growth-stops check (root `REVIEW.md`)

First revision of a new plan, so there is no prior text to grow. Rework markers: none (no finding-to-resolution table or disposition list; findings cited by ID only in 3.1 header, which is permitted). One restated fact: the section 2 and section 11 Q1 numbers repeat (measured counts) and section 10 repeats the day-one noise counts; make 11 cite 2. Live spec: none exists for `dashboard/`, so the "restates spec" check does not apply. Open feature dependency: the plan depends on `coordination-graph/` internals; no open feature there changes them (checked `docs/plans/` listing), so no citation is missing.

## Appendix

The 13 `needs-changes` reviews counted by `Q_REVIEWS` (all `active`): `falkor-chat/docs/reviews/workflows.md`, `docs/reviews/connected-code-graph-p3-test-map-rework.md`, `...-egress-spec3-security.md`, `docs/reviews/team-learnings-followups.md`, `...connected-code-graph-fixtures.md`, `docs/reviews/mcp-json-edit-bypass-incident.md`, `model-bench/docs/reviews/small-model-benchmarking.md`, `docs/reviews/connected-code-graph-p3-a8-join.md`, `...-egress-spec3-indexer-security.md`, `docs/reviews/kaizen-team-distillation-u1.md`, `...-u4.md`, `falkor-chat/docs/reviews/embedding-migration-manual.md`, `docs/reviews/kaizen-inbox-distillation.md`.

Item markers (measured): proposed 199, rejected 20 (all `open=true`), deferred 6, in-progress 5, none 1.

## Pass 2 (plan rev 2)

Scope: rev 2 of `docs/plans/dashboard.md`, read in full, with the identity claim and cross-fix interactions executed against the tree. **Verdict: approve with suggestions.** No blocker, no major remaining; the minors below should be folded at D1/D4/D5 dispatch.

CPG: considered, not relevant — a new component; library call paths read and run directly.

### Dispositions of Pass 1

- **M1 fixed; the architect's counter-design confirmed, my tracked-file-only fix refuted.** I ran `Store.read_journal()`+`read_tracked()` and `wilib.events.fold` on the real tree (3 ms, journal and tracked each 162 events, 161 items, files byte-identical before and after). `fold` dedups by `evid` (read from `wilib/events.py`), so `fold(J+T)` equals the `_reconcile` union. I built `Identity(Registry(state, load_namespaces, unflushed))` as `identity_ro` would and compared with `load_identity` on five tokens (GAL-F0056, GAL-F0053, K-050, an unknown token, GAL-I01): same state and candidates for all. Allocations append to the journal first (`_write_path`), so tracked alone would miss an unflushed ID; my Pass 1 suggestion was wrong. Residual: see n3. Registry-degraded now yields `unreadable` (3.1, 3.4).
- **M2 fixed** (Host allowlist, 421, AC-7 rewritten, mutant listed). See n4 for reach.
- **M3 fixed in part**: argv is pinned, `.mcp.json` is only a source of `FALKORDB_HOST/PORT`, seams need `DASHBOARD_TEST_SEAMS=1`, security pass moved before D3, planted-`.mcp.json` test. Residual: n2.
- **M4 fixed**: `ResultStore`/`compose`/`Snapshot` in D1, compose per request, poller catch-all, `/healthz` 503 when stale, mutants. New: n1, n5.
- **M5 fixed**: correlation confined to Health, Waiting/Execution notices counted, AC-4 combined case moved to `ccg-falkordb`, AC-8 asserts no "Nothing to report" with `falkordb-dev` stopped, mutants added.
- **m1 fixed** (rejected does not block, marked plan-defined, in Q1). **m2 fixed** (stale-image behaviour documented, wrapper stderr line shown, leak test; SIGTERM then SIGKILL). **m3 fixed** (`visibilitychange`, 8 s banner). **m4 fixed in intent, see n6.** **m5 fixed** (D4a/D4b, separate gates). **m6 fixed** (connection cap 32). **m7 fixed** (linger, journalctl, `COORD_KEY`). **m8 fixed** (re-runnable `tests/live/measure_cypher_probe.py`).
- **Q1-Q4**: Q2 now flagged a requirement-versus-reality conflict with a before-D4 recommendation (agree). Q4 is partly answerable from the host: `.wslconfig` has `networkingMode=mirrored`, `hostname` is `g15`, LAN address 192.168.0.65. What remains for the owner is the Windows firewall (inbound 8300), then the separate-device AC-7 run.

### New findings (from the fixes)

- **n1 (minor). D5 is declared dependent on D1 only, but it calls `compose`, which D2 implements.** The fake `ResultStore` covers `latest()` not composition. Either D1 ships a trivial `compose` stub and D5 injects the function, or D5 depends on D2 for its integration test. Also `compose` is `(results, now)` in 3.5 and `(results, checks, now)` in 4.2; use the latter.
- **n2 (minor). The pinned argv still executes `cypher-mcp/docker-run.sh`, a repo file an agent can edit, as the owner, every 15 s under `Restart=always`; and `FALKORDB_HOST/PORT` from `.mcp.json` are forwarded unvalidated.** `.mcp.json` is no longer an exec source, but the script is the residual. Validate host (hostname/IP charset) and port (digits) before forwarding, and put the script-is-repo-code residual in the `security-expert` brief (it already runs before D3).
- **n3 (minor). `identity_ro` omits `_reconcile`'s empty-journal branch** (`_ref_events`, IDs from other branches' registry copies), so in a fresh clone or worktree an ID known only on another branch resolves unknown. It degrades safely (not blocked), but say so in 3.4 and count such tokens in the coverage line, not silently.
- **n4 (minor). Host allowlist reach.** Allowed: IP literals, `localhost`, `gethostname()` (`g15`) and `.local`. A router DNS name (for example `g15.lan`) gets 421 for a legitimate LAN user, which reads as a broken AC-7. README must say to set `DASHBOARD_ALLOWED_HOSTS`; add tests for a bracketed IPv6 literal and for a `Host` with and without port.
- **n5 (nit). `/healthz` 503 has no consumer.** systemd does not poll HTTP; the plan says "owner-run check". Either state that, or let the process exit non-zero after the oldest result exceeds a hard limit so `Restart=always` acts.
- **n6 (minor). The AUTH guard regex is written in grep-BRE form (`\bAUTH\b\|requirepass\|\.config/ccg`).** Run in Python `re` (I ran it), `\|` is a literal pipe, so it matches nothing, including the planted `AUTH foo`: a guard that cannot fail. Write `\bAUTH\b|requirepass|\.config/ccg` and say which engine; I confirmed the alternation form matches `AUTH foo` and not `-NOAUTH`.
- **n7 (minor). D4a's "no-write tree snapshot" can only cover `identity_ro`; the cycle-level snapshot (whole `coordination` check, one cycle) belongs in D4b's done-condition.**

### Cross-fix consistency

Host allowlist vs AC-7: consistent (AC-7 now asserts IP, hostname, `localhost` pass; foreign name refused). Pinned argv vs M3: consistent except n2. Compose-per-request vs staleness: consistent (dead poller gives non-`clear` areas and 503) except n1. Cause correlation vs AC-8 and AC-4: consistent; stopping `falkordb-dev` leaves counted notices in Waiting/Execution and a muted caused row only in Health. D4a/D4b file ownership: disjoint (`readonly.py`, `identity_ro.py`, `waiting.py` vs `blocked.py`, `drift.py`, `coordination.py`); D4b reads D4a's files, so serial dependency is stated; `checks/__init__.py` stays D1's. A `checks/drift.py` next to `coordgraph.drift` is safe with absolute imports; keep it that way.

### Stopping condition

Pass 3 is warranted only if the next revision changes one of: the `Check`/`ResultStore`/`compose` signatures, the identity read path, the pinned-argv rule, or the Host rule. A fold of n1-n7 that touches none of those needs no re-gate; the implementers' D1/D4/D5 gates check them. Falsifiable test: if a fold-in introduces a new write path under `.work-items/` or the git common dir, a new exec source, or an area that can render `clear` with a result older than 45 s, the no-write snapshot test, the planted-`.mcp.json` test, or the dead-poller test respectively goes red; if none of these can be made red by a mutant, the claim in the plan is unbacked and a third pass is owed.

### Growth-stops check

Rev 2 is about 5,700 words. The growth is new scope that findings required (identity read path, Host rule, argv pinning, `compose` interface, D4 split, mutants); I found no finding-to-resolution table or disposition list in the plan, and findings are cited by ID only once (AC-6 row, "the no-write tree snapshot of M1": replace with the design statement). Restated facts: the Day-one counts appear in 2, 10, 11 (section 11 should cite 2 only). Section 3.4's M1 rationale is design reasoning, acceptable. No live spec exists, so no spec-restatement finding.

## Pass 3 (plan rev 3, with `docs/reviews/dashboard-security.md` folded in)

Scope: rev 3 of `docs/plans/dashboard.md` (about 6,960 words), the direct-exec/explicit-env cypher probe executed, the new controls checked against each other and against real data. **Verdict: approve with suggestions; the plan is buildable.** D1, D2, D3, D5, D6 can start now. One major (N1) must be folded before D4a starts; it touches only the redaction rule.

CPG: considered, not relevant — a new component; library paths and the wrapper were run directly.

### Dispositions of Pass 2

- **n1 fixed**: D5 "integration test after D2"; `compose(results, checks, now)` in 3.5 and 4.2 (grepped).
- **n2 fixed**: host `^[A-Za-z0-9.-]{1,253}$` and port 1-65535 validated, else unreadable; repo-code-executed residual stated (3.3) and the unit hardened.
- **n3 fixed**: empty-journal branch named as not replicated, tokens counted in the coverage line.
- **n4 fixed**: README note on `DASHBOARD_ALLOWED_HOSTS`, bracketed IPv6 with and without port, `localhost.` and `localhost.evil.example` refused (3.6).
- **n5 fixed**: process exits non-zero when the oldest result exceeds 120 s; `/healthz` documented as having no automatic consumer (see N5 for startup).
- **n6 fixed**: pattern is now stated as Python `re`, `\bAUTH\b|requirepass|\.config/ccg`, with the planted `AUTH foo` control (I ran the alternation form in Pass 2: matches `AUTH foo`, not `-NOAUTH`).
- **n7 fixed**: D4b has the cycle-level no-write snapshot with the `read_state` mutant.

### Direct exec, run

Run with `subprocess.Popen([".../cypher-mcp/docker-run.sh"], env={PATH=/usr/local/bin:/usr/bin:/bin, HOME, CYPHER_MCP_NO_AUTOBUILD=1, FALKORDB_HOST=host.docker.internal, FALKORDB_PORT=6379}, cwd="/", start_new_session=True)`: no `CLAUDE_PROJECT_DIR`, no inherited environment. `initialize`, `GRAPHS` and `RETURN 1` on `coordination` all returned `isError: False`, **1.98 s total** (init 1.41 s), exit code 0 on stdin close. The wrapper resolves its own location, so the claim holds. Absent image (`CYPHER_MCP_IMAGE=cypher-mcp:absent`) exits 1 with the "not present locally" message. Removing `PATH` entirely produces `dirname: command not found` and "docker not on PATH" (the wrapper does not set one), so the explicit `PATH` is load-bearing; it covers `/usr/bin/docker` here (the host's `docker` is `/usr/bin/docker`, current context `default`).

### New findings

- **N1 (major). The credential-redaction filter would blank a quarter of the real identifiers the dashboard exists to show.** Plan 3.3 / D4a: default-on redaction of `[A-Za-z0-9_-]{32,}` in "displayed free text". I ran that regex over the repo's real `docs/reviews/*.md` and `docs/requirements/*.md` paths: **137 of 515** contain a 32+ character run (for example `docs/reviews/connected-code-graph-egress-spec3-indexer-security.md`, whose file stem is 50 characters), and an ordinary sentence naming such a slug matches too. If the filter reaches `path`/`title`/slug fields, or a question that cites a review, the drill-down shows `[redacted]` where the owner needs the path, and AC-4's per-definition examples (needs-changes review path, requirement slug) would fail on real data. Fix: apply the filter only to the free-text fields (question, status text), never to paths, slugs, refs or ids; require a secret-like shape (a run mixing digit and letter and not made of hyphen-separated lowercase words, plus the `AKIA`/`sk-`/PEM patterns) instead of a bare length; D4a's done-condition adds a corpus test with zero hits over all 515 paths (computed by the independent regex run above, not by the function) plus planted-secret positive controls. State in Q5 that redaction is best-effort and which fields it covers. (Verified by execution.)
- **N2 (minor). Reason classes cannot be mapped "from exit status" for the cypher probe.** `docker-run.sh` exits 1 for image absent, daemon unreachable, docker missing and build failure alike (I ran the first; the script reads show the rest). Distinguishing `image-not-built` from `docker-unreachable` needs matching the wrapper's stderr internally and emitting only the class. Say so in 3.3, and make the leak test (`/home/x/.docker/config.json`, a socket path, a token-shaped string in stub stderr) also assert the classifier still picks the right class. If `docker` lives outside the fixed `PATH` (a snap, `~/.docker/bin`) the probe reports `docker-unreachable` falsely; document `DASHBOARD_PATH` or a check of `shutil.which("docker", path=...)` at start that logs the cause.
- **N3 (minor). Per-IP cap of 4 versus AC-7 from one device with several tabs.** *Inferred, not run.* A browser opens parallel and speculative sockets per page load (page, script, style, API, favicon); an idle one holds a slot until the 3 s header-read timeout, so one phone or laptop with two or three tabs can draw a 503 on load, which reads as an AC-7 failure. The planned test (32 silent sockets from one address, another address still answers) shows isolation but not tolerance. Raise the default (about 12) or exempt established requests, and add a test: three simulated tabs with six sockets each, two silent, all real requests succeed.
- **N4 (minor). Startup refusal on any `COORDGRAPH_*` does not name its home.** No such variable is set in this session or the user systemd environment (checked), so the unit starts clean; but `run.sh` from a developer shell that has one (the coordgraph hook sets `COORDGRAPH_SHARED_CONFIRM` for its own process) will refuse, visible only in that terminal. Decide: `run.sh` scrubs `COORDGRAPH_*` (`env -u`), the service refuses; or refuse only the variables `default_wi_root`/`Config` actually read. State the choice and test both entry points.
- **N5 (minor). The 120 s exit needs a startup definition and a test against the AC-5 hang.** Before the first cycle completes there is no result; define the age from process start so a slow first cycle does not loop-restart. Add the test the claim needs: `docker pause falkordb-dev` for under two minutes (the AC-5 hang) must not restart the dashboard, because timed-out checks are re-stamped fresh each cycle; only a dead poller may. Mutant: stamp `observed_at` only on success.

### Do the new fixes conflict?

Fixed reason classes vs the coverage line and drift notices: no conflict (coverage is counts only; drift paths are drill-down fields, `does not parse` maps to `parse-error`, raw text goes to the log). Exit after 120 s vs `Restart=always`: consistent (non-zero exit restarts; `KillMode=control-group` reaps a leaked `docker run`), subject to N5. Redaction vs AC-4: **conflicts** on real data (N1). Per-IP cap vs AC-7: tension (N3). `COORDGRAPH_*` refusal vs `run.sh`: gap (N4). Direct exec vs the pinned `.mcp.json` tripwire: consistent (tripwire only compares the file's shape; the child never reads it).

### Stopping condition for a Pass 4

None is owed if the fold of N1-N5 changes none of: the child-process environment dict, the closed `ReasonClass` set, the redaction field scope, the connection-cap defaults, or the 120 s exit rule. Falsifiable checks the implementers' gates carry: (1) the corpus test, zero redaction hits over every real review/requirement path; (2) the from-scratch-env probe test succeeds (re-run by `tests/live/measure_cypher_probe.py`); (3) a stub-stderr secret never reaches any `/api/state` byte; (4) a multi-tab client succeeds against the cap; (5) `docker pause` for 100 s does not restart the process. If any of these cannot be made red by its listed mutant, the claim is unbacked and a Pass 4 is owed.

### Growth-stops check

Rev 3 grew from about 5,700 to about 6,960 words. The growth is new scope required by the security review (reason classes, unit hardening, Host and cap rules, recording-server guard, Q5); I found no finding-to-resolution table or disposition list in the plan, and the review is cited by path once in the header. Restated facts to prune at the next ordinary revision: the `.wslconfig`/hostname/LAN facts appear in 3.6 and Q4; the day-one counts in 2, 10 and 11; 3.4's M1 rationale is design reasoning and acceptable. Section 3.3 row for `cypher` has become a very long table cell (over 2,000 characters); split it into a short table row plus a paragraph. No live spec exists for `dashboard/`, so no spec-restatement finding.

## Pass 4 (plan rev 4: diff of `docs/plans/dashboard.md` against HEAD; requirements commit 2acf221d)

Scope: the 27-line diff only (FR-6(c) narrowing, FR-7 coverage line, FR-12 and AC-10, section 11 owner checklist). **Verdict: approve with suggestions; still buildable.** No blocker, no major. Pass 3's N1 (redaction field scope) is fixed in 3.3 and D4a (field-scope rule, 137/515 cited, corpus test with independent count); N2-N5 are not in this diff and remain open as minors.

CPG: considered, not relevant — a new component; the subject rule was executed against the real documents.

### 1. FR-6(c) subject derivation, executed

I implemented the rule as written (strip one closed-role suffix, strip a trailing ordinal, look for `<c>/docs/{requirements,plans,test-plans,manuals}/<stem>.md`, read the `Status:` token) and ran it over the 13 `Q_REVIEWS` rows. Independent probe: the same 13 files against an inverse index of every non-review document's `Reviews:` header.

- **Counts match the plan: 6 resolve, 7 do not; all 6 resolved subjects are `active`** (so the narrowing removes none today). Resolved: `workflows` (to a test-plan and a manual, both active), `p3-test-map-rework`, `egress-spec3-security` (family of an active and a `superseded` spec, any-rule counts it), `fixtures`, `p3-a8-join`, `small-model-benchmarking`. Unresolved: `team-learnings-followups`, `mcp-json-edit-bypass-incident`, `egress-spec3-indexer-security`, `kaizen-team-distillation-u1`, `-u4`, `embedding-migration-manual`, `kaizen-inbox-distillation`.
- **Mis-resolution (1, likely 2).** `model-bench/docs/reviews/small-model-benchmarking.md` resolves only to `model-bench/docs/manuals/small-model-benchmarking.md` (active) because the rule is component-local, while the requirement and plan of that topic live at the repo root and the root plan is `archived` (`Status: archived`). Component-local lookup therefore reports the review as open on the wrong subject. `workflows` resolves to a test-plan and a manual, neither obviously what that review judged. The `Reviews:` header probe corroborates only 4 of the 13 (p3-test-map-rework, egress-spec3-security, fixtures, p3-a8-join), and finds `workflows` and `small-model-benchmarking` in no header.
- Four of the seven unresolved reviews name their subject in the first 25 lines (for example `egress-spec3-indexer-security` cites `docs/plans/connected-code-graph-egress-spec3.md`; `embedding-migration-manual` cites `falkor-chat/docs/manuals/embedding-migration.md`), so a cheap better edge exists.
- **Is falling back to the review's own `docStatus` sound?** Yes as a conservative default (a review never vanishes silently, labelled "subject not found", and the owner can clear it by archiving the review, which `Q_REVIEWS` already excludes). It is not a faithful reading of "document still open": it errs toward showing, which is the safe direction for an owner-waiting list. Keep it, but state it is a fallback, not a derivation.
- **Reachable all-clear?** On a fixture tree yes. On the real tree not until the owner archives or closes the reviews: 13 reviews remain, 6 resolved ones are `active`. FR-6(c)'s stated purpose ("so the summary can reach all-clear") is therefore not served today, and the plan says so (section 2). Tell the stakeholder that plainly; it is a result, not a defect. The all-clear fixture is meaningful only if built from the real check code over a scratch tree (the plan says so: "fixture tree"); require that it fails when any one of the seven conditions is planted back (mutant per condition), otherwise a hard-coded empty JSON passes.

**Fixes (minor, M-A):** resolve the subject with, in order, (a) the inverse `Reviews:` header index, (b) the slug rule searched at the review's component *and* at the repo root `docs/`, (c) the first backticked `docs/{requirements,plans,test-plans,manuals}/*.md` path in the review's header or scope paragraph, then fall back to the review's own status. Add to D4a's corpus test: the 13 above with expected resolved/unresolved from an independent script, and the `small-model-benchmarking` case as the planted wrong-subject (expected: resolves to the archived root plan, review does not count).

### 2. FR-7 coverage line

Wording is testable (fixture with `Needs` on 2 of 5 units; all-zero fixture still shows it). Two gaps (minor, M-B): the plan does not define M. Non-archived ledgers hold 152 units today (97 accepted, 42 delivered, 11 gated, 1 queued, 1 in-flight), but the blocked rule evaluates only queued/paused/in-flight (2). "0 of 152" would overstate what is covered; define N and M over the same set the blocked rule evaluates, for items the evaluated markers (proposed/in-progress), not all 231 open items (20 are `rejected`, 6 `deferred`). And assert that the coverage text in a *clear* area sits inside the drill-down and carries none of the `problem`/`chip`/`finding` classes, or AC-4's no-indicator check fails on it.

### 3. AC-10 and FR-12

The row is testable and consistent with the N1 scope rule: planted `AKIA`, `sk-`, PEM header, and a 40-character mixed token in a question beside a 50-character slug and a long review path; absence in every `/api/state` byte and rendered text; mutants for path-field redaction, bare length, disabled. Gaps (minor, M-C): (i) a PEM *body* is the real leak, and base64 contains `/` and `+`, which split runs; I ran a 64-character base64 line: it still matched (52-character run), but add a multi-line body with `/`-dense lines as a planted case, and state that best-effort means a bare PEM header line is masked, the body is not guaranteed. (ii) The mixed-run rule also masks 40- and 64-character hex hashes in ledger text (I ran it: a git sha1 and a sha256 both match). Today 3 full 40-character shas occur across 107 coordination ledgers; acceptable, but name it in the README so a masked sha is not read as a bug. (iii) AC-10 is "proposed": `docs/requirements/dashboard.md` has FR-12 but no AC-10, so the plan row cites an AC that does not exist; `tico` owns adding it before the plan's gate closes.

### 4. Q4 owner checklist (section 11)

Checked against Microsoft Learn (fetched `New-NetFirewallHyperVRule` and the WSL networking page) and the host; nothing run on the Windows side.
- `New-NetFirewallHyperVRule -Name -DisplayName -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8300` matches Microsoft's own WSL example, including the GUID. **`-RemoteAddresses` does exist** (string array, accepts `192.168.0.0/24`); the plan's note that it is "not shown there" is wrong but harmlessly cautious: the parameter page lists it. `-Action` defaults to Allow, `-Direction` to Inbound. `Remove-NetFirewallHyperVRule -Name` exists. The ordinary-rule fallback (`New-NetFirewallRule ... -RemoteAddress LocalSubnet -Profile Private`) is valid; if the network profile is Public the rule will not apply (say so).
- Host facts hold: `.wslconfig` has `networkingMode=mirrored` under `[wsl2]` (required section, checked), WSL shows `192.168.0.65/24` on `eth1` (so `192.168.0.0/24` is the right subnet) and hostname `g15`. Microsoft's alternative `Set-NetFirewallHyperVVMSetting ... -DefaultInboundAction Allow` is broader (all ports) and correctly not recommended.
- Honestly marked unverified: yes (facts "not re-run by the architect", step 2 flags the parameter). Update that flag to cite the parameter page. Step 4's `g15` name test and step 5's pass criteria are checkable.

### Cross-checks and stopping condition

The new text does not conflict with the Pass 3 controls: coverage counts are not failure text; masking is on free text only; the owner checklist changes no code. N2-N5 from Pass 3 remain open minors for the implementers' gates.

No Pass 5 is owed unless a revision changes the subject-resolution rule's inputs (beyond M-A), the coverage definition, the redaction field scope, or adds a Windows-side step the checklist does not state. Falsifiable gates: (1) the subject corpus test over the real 13 reviews with the expected split from an independent script, including the `small-model-benchmarking` wrong-subject case; (2) the all-clear fixture goes red when any one of seven conditions is planted; (3) AC-10 plus the real-path corpus test (zero hits over 515 paths). If (2) cannot be made red by a planted condition, the all-clear claim is unbacked.

### Growth-stops check

Net diff +27/-18: new scope (FR-6(c) rule, FR-12, AC-10, checklist) plus a good prune (Q1-Q5 replaced by one owner item, "WSL2 reachability" bullet collapsed to a pointer). No finding-to-resolution table. Restated: the day-one counts still appear in sections 2 and 10, and the WSL facts in 3.6 and 11 are now one copy plus a pointer (good). Section 3.3's failure-text paragraph is now over 3,000 characters; split it into the reason-class list and the free-text rule.
