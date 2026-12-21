# Dashboard D2 (scheduler and compose) — code review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

## Scope and verdict

Unit D2 of `docs/plans/dashboard.md` §5: `dashboard/dashboard/compose.py`, `scheduler.py`, `dashboard/tests/test_compose.py`, `test_scheduler.py`, `fakes.py` (untracked). Baseline: plan §3.1, §3.5, §4.2, §5 row D2, §6 and `docs/requirements/dashboard.md` (FR-1, FR-4, FR-10, AC-1, AC-4, AC-5, AC-8). D1's model was read as the interface. D3, D4a, D5 and D6 files were read only where they touch the interface.

**Verdict: approve with suggestions.** There are no blockers. The scheduler is sound. `compose` never returned `clear` for a declared area whose source was down, stale, missing or unreadable in 20,000 fuzzed inputs, with one fail-open exception: a future, NaN or infinite `observed_at`, or a `now` from the wrong clock (M1). It is cheap to fix and must be fixed before D7 wires the clocks. M2 is a test gap that lets the plan's budget guarantee regress unnoticed.

CPG: considered, not relevant — new greenfield component, no loaded `cpg_dashboard`.

Evidence run (cwd `dashboard/`, `PYTHONDONTWRITEBYTECODE=1`):
- `pytest -q tests/test_compose.py tests/test_scheduler.py` gave **44 passed**.
- The scheduler tests were repeated 10 times, 20 passed each time, 1.38 to 1.40 s.
- Under load (8 and then 40 CPU-spinner processes on an 8-core host), 20 passed each time, 1.7 to 2.3 s. The tightest bounds are `0.15 <= elapsed < 1.5` and `< 0.9`, so there is wide margin.
- Mutation: 33 mutants, run in a scratch copy, so the tree stays untouched. 24 were killed; the 9 survivors are in M2, m1 and m2.
- Fuzz: `/tmp/claude-1000/s/633203830962/scratchpad/fuzz.py` (20,000 random snapshots over 3 sources, random areas, dependencies, ages, findings and unreadable states) asserts that every declared area of a down, stale or missing source is not `clear`. It found no violation. It did find the self-cause case (m4). The edge probes behind M1 are in the Appendix.

## Specific questions

**(1) Can compose return `clear` while the source is down, stale, missing or unreadable?** Only in these cases, none reachable with a correct wiring and clocks:
- `observed_at` in the future of `now`, NaN or inf. See M1.
- A check with `areas=()` and no result: `stale` is true but all three areas are `clear`. A registry concern (D7 must refuse empty `areas`). Nit.
- A result whose source has no entry in `checks`. It is ignored, by design (`test_results_for_unknown_sources_are_ignored`). D5's `oldest_age` still counts it.

**(2) Does `unreadable="timeout"` satisfy AC-5/FR-10?** It satisfies FR-10 and AC-8: the area goes `unreadable`, is counted, and names the source. It does **not** satisfy AC-5's wording ("reports that service as unhealthy"). The notice reads "falkor-chat unreadable: timeout", it is a notice rather than a `service-unhealthy` finding, and it never triggers `cause` correlation. Plan §3.1 already settles this: "A probe that ran and got ... a timeout or a refusal returns **unhealthy**; unreadable is for code that could not run." So the scheduler timeout is only a backstop, and D3 must guarantee:
- every probe has its own deadline strictly below `timeout_s` and converts refused, timeout and bad-reply into a `service-unhealthy` finding, never an exception;
- a stopped service therefore reports within one cycle plus the probe's own deadline. With the plan's numbers, 15 + 3 or 4 s + 10 s poll is well inside 60 s.

D3's current files match this: `probe_resp.py` has `io_timeout_s=3.0`, `probe_http.py` has `io_timeout_s=4.0`, and `probe_mcp.py` has `protocol_timeout_s=6.0`, each below 12 s. The cypher probe's AC-5 route (`docker pause`, a hung `initialize`) is the one to verify live: its docker spawn and its group kill must fit under 12 s, or AC-5 degrades to "unreadable: timeout" for that service. Single-flight makes it worse: a probe stuck past 12 s reports `timeout` every cycle until it returns.

**(3) Threads, resources, clocks.**
- A worker that never returns: one leaked daemon thread per check at most, because single-flight records `timeout` without spawning (mutant `sf` killed). With five checks the cap is five. It is never reclaimed, and the same check reads `timeout` forever. That is acceptable and documented in the plan.
- Daemon threads: yes, but nothing tests it (m1).
- `stop()` joins the poller for `cycle_s + 5` s and does not interrupt an in-flight cycle. A cycle can last `max(timeout_s)` = 12 s, below 15 + 5. Edge: `stop()` followed at once by `start()` while the old poller is still finishing its cycle returns early from `start()` because `alive` is true, and the old loop then exits, so the poller is dead. Not reachable in D7's one-start flow (nit).
- Clocks: the scheduler stamps with its injectable `clock` (default `time.monotonic`) and paces with `time.monotonic`. `compose`'s `now` must come from the same clock. D5's `server.py:152,338` defaults to `time.monotonic`, so the defaults agree. D7 must pass the scheduler's clock to the server explicitly or not at all. Neither `Scheduler` nor `ResultStore` exposes its clock, so the agreement is by convention only (M1 turns a mismatch from silent to loud).
- Stamp lag: `_store` stamps `observed_at` when the main thread collects the outcome, not when the check finished (m3).

**(4) `cause` vs §3.1.** It matches: it appears only in Health on a `service-unhealthy` finding, only when a dependency's *fresh, readable* result also holds a Health `service-unhealthy` finding, and it is never counted. A forged preset `cause` is overwritten (test and mutant killed). The caused finding stays in the list. Defects: a dependency cycle or self-dependency (m4), and three unpinned conditions (m2).

**(5) Interface fit.** `compose` matches `ComposeFn`, `Scheduler` satisfies `ResultStore` (`latest()` returns a copy, `sources()` too), and the JSON is `json.dumps` round-trippable (tested). D5's `compose(store.latest(), store.sources(), clock())` and its watchdog fit as-is. Two gaps for D5/D7 to know:
- an empty area never shows "Nothing to report" text, since compose carries no flag for it; D6 derives it from `state == "clear"`;
- the page's `title` strings are pinned by nothing (m1).

## Findings

### Major

**M1. The negative-age clamp turns a clock mix-up, NaN or inf into a permanent fresh result** (`compose.py:_age`, `max(0.0, now - result.observed_at)`). Executed (Appendix, probe A):
- wall-clock stamp (`1.7e9`) with a monotonic `now` (`5e5`) gives every area `clear`, `stale: false`, `ageS: 0.0`, forever;
- an `observed_at` of NaN or inf, or a NaN `now`, gives the same result, because `max(0.0, nan)` is `0.0`;
- the opposite mix (monotonic stamp, wall `now`) fails safe, since the age is huge.

So the one unit invariant ("never `clear` with a missing or old result") has a fail-open edge. `test_future_observed_at_gives_zero_age` pins the clamp as intended behaviour, and mutant `clampage` is killed only by that test.

Fix: treat a non-finite age, or an `observed_at` more than a small tolerance (say 1 s) beyond `now`, as "no fresh result" (the `result is None` path, so the notice is the same and `ageS` is `NO_RESULT_AGE_S`). Replace the pinned test with one asserting that a future stamp is unreadable, add NaN, inf and "wall stamp, monotonic now" cases, and keep the existing small-skew case (`observed_at == now + 0.5`, tolerated) if you want a tolerance.

**M2. A mutant that sums the per-check timeouts instead of sharing the budget survives** (`scheduler.py:run_cycle`). Replacing `check.timeout_s - (time.monotonic() - t0)` with `check.timeout_s` is green (44 passed). The plan §3.5 budget (worst displayed age 38 s) assumes the cycle blocks for at most `max(timeout_s)`. With five checks hanging at 12 s the mutant takes 60 s, which breaks AC-1/AC-5. `test_a_hanging_check_does_not_delay_a_quick_one...` has one hanging check and cannot see it.

Fix: add a test with two or three hung checks (`timeout_s=0.3` each) and assert the cycle returns in under about 0.6 s, below the sum. Run it over a mix of timeouts as well (0.3 and 0.1), so the per-check-from-start rule is pinned. The mutant is `check.timeout_s` as the `remaining` value.

### Minor

**m1. Three silent arguments are unpinned.**
- The area titles (`AREA_TITLES`): "Waiting on you", "Execution" and "Health" mutated to other words, 3 survivors. Title text is the display contract with D6 and the requirements' wording. Add one assertion of the three titles with the literal strings from `docs/requirements/dashboard.md`.
- `daemon=True` on the worker thread (mutant `daemon=False`, survived). A non-daemon hung worker blocks process exit, which defeats the systemd restart path. Assert `thread.daemon`, and the poller's too.
- `_Worker`'s `source=source` stamping (mutant `replace(outcome,` without it, survived): a check that returns a result with another `source` string is overwritten. Add a test where the check returns `result("other", ...)`.

**m2. `cause` conditions and state priority are not pinned** (3 survivors in `compose.py`):
- dropping the `kind == "service-unhealthy"` gate;
- dropping the `area == "health"` gate (a non-health `service-unhealthy` finding gets a `cause`; the model permits any kind in any area);
- swapping state priority so `problems` beats `unreadable` in the *same* area. Both findings and notices are present in that case (cypher-mcp times out while falkordb-dev is unhealthy, both in Health). Which wins is a design choice; make it explicit with a test. `unreadable` first is the safer reading of FR-10.

**m3. `observed_at` is stamped when the scheduler collects the outcome, not when the check finished** (`scheduler.py:_store`, called after `done.wait` in check order). A fast check that finishes at t=0 is stamped at up to 12 s later, if an earlier check in the list hangs. Compose then reports the result up to 12 s fresher than it is, so effectively the 45 s ceiling is up to 57 s. Fix: record `self._clock()` in `_Worker._run` right after `run()` returns, and use it in `_store` for the success path (the timeout path keeps stamping "now").

**m4. A self-dependency or a dependency cycle makes a Health area `problems` with `count: 0`** (fuzz output: `problems with count 0 health [('a', 'a')]`). For `depends_on=("a",)` on `a`, or A and B depending on each other and both unhealthy, every finding is "caused", so none is counted and the chip reads 0. The area reads as `problems` and nothing is counted (FR-4, AC-5: a red area with no number). The real registry is acyclic, so this is a configuration trap. Fix: in `_attach_cause` skip `d == source`, and require the cause finding's service to be a root (not itself caused, i.e. drop cycles by a single pass that never lets two findings cause each other), or have D7's registry validation refuse a cyclic `depends_on`; add a test either way.

### Nits
- A check with empty `areas` and no fresh result yields no notice and `clear` areas (while `stale` is true). D7's registry should refuse empty `areas`.
- The stale-result notice text ("no fresh result from coordination") does not use the `SOURCE_LABELS` form ("coordination graph unreadable: ...") used for an unreadable result, so the same source is worded two ways. AC-8 wants it to name the source, and both do.
- `test_scheduler.py` reaches into `s._workers[...]` (`# noqa: SLF001`) twice. Acceptable.
- A `BaseException` (not `Exception`) in a worker leaves `outcome` as `None` and is recorded as `timeout` rather than `unexpected`. It still fails safe.

## What's solid

- `compose` is pure and total, with the notice-per-declared-area construction (`test_compose_is_pure_and_deterministic`, mutation of the input findings caught by the "not mutated" assert).
- The freshness boundary is exact: 45 is fresh, 45.5 is not (mutants `fresh_le`, `stale_gt` and the missing-result age constant all killed).
- A timeout is replaced, not carried over (mutant `carry` killed); single-flight (`sf`, `sfstore`); exception to `unexpected` with no raw text (`exc`, and the `"secret" not in repr(r)` assertion); the poller survives a cycle exception (`loopexc`); `stop()` joins (`stopjoin`); checks run concurrently (`parallel`).
- Coverage placement, the count rule and the coverage-only-in-Execution rule are each pinned (`coverageArea`, `covall`, `countcause`, `countnotice`).
- The dead-poller end-to-end test (`test_dead_poller_yields_stale_not_clear`) composes the real scheduler with the real `compose`.

## Open questions

None that block. For the owner of D7: confirm the scheduler and the server share one clock, and validate `depends_on` (no self, no cycle) and non-empty `areas` at startup.

### Proposed REVIEW.md lines

Target `REVIEW.md`, "Always check". Source: M1 (and `docs/reviews/dashboard-d2.md` M2 for the budget case).

- Add: a staleness or freshness check that clamps a negative or non-finite age to zero is fed a future stamp, NaN, inf and a stamp from the wrong clock (wall versus monotonic), and must report "not fresh" for each; a test that pins the clamp is a check that cannot fail.

## Appendix

Probe A (`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python`, `compose({"a": result("a", at)}, {"a": FakeCheck("a")}, now)`):

| `observed_at` | `now` | areas | stale | ageS |
|---|---|---|---|---|
| NaN | 100.0 | all `clear` | false | 0.0 |
| inf | 100.0 | all `clear` | false | 0.0 |
| 1.0 | NaN | all `clear` | false | 0.0 |
| 1.7e9 (wall) | 5e5 (monotonic) | all `clear` | false | 0.0 |
| 5e5 (monotonic) | 1.7e9 (wall) | health `unreadable` | true | 1.6995e9 |

Mutants that survived (scratch copy, 9 of 33): `AREA_TITLES` x3, `causekind`, `causearea`, `statepri` (compose); `daemon=False` and the `source=source` removal and the `budgetshare` mutant (scheduler). The 24 others were each killed by a named test.

## Pass 2

Re-gate of the fixes against the working tree (`PYTHONDONTWRITEBYTECODE=1`, cwd `dashboard/`).

**Verdict: approve.** No blockers or majors remain; three minors and nits are below.

Evidence: `pytest -q tests/test_compose.py tests/test_scheduler.py` gave **63 passed**. The scheduler tests (25) passed 10 of 10 repeats and 3 of 3 under 40 CPU spinners on 8 cores (2.8 to 3.1 s). Pass 1's 20,000-input fuzz was rerun unchanged and found **0 violations**; the earlier `problems` with `count 0` self-cause cases are gone. Mutation was run in a scratch copy, with the working tree untouched.

Dispositions of pass 1:

| Finding | Disposition |
|---|---|
| M1 clamp fail-open | Fixed. `_age` returns `NO_RESULT_AGE_S` for a non-finite age or a stamp more than `FUTURE_SKEW_S` = 1.0 s ahead. Probed: NaN, inf, -inf, NaN `now`, and wall stamp with monotonic `now` are each `unreadable`, `stale: true`, `ageS: 46`. A 0.9 s and 1.0 s skew is clear, 1.1 s is unreadable. Mutants killed: non-finite check removed (4 tests red), `age != age` variant (2 red), `NO_RESULT_AGE_S` replaced by 0 (7 red), skew widened to 5 s. |
| M2 shared budget | Fixed. The `budgetshare` mutant is now killed. |
| m1 titles, daemon, source stamp | Fixed. All three titles, `daemon=False` on both the worker and the poller, and the dropped `source=` are each killed. |
| m2 `cause` gates and state priority | Partly fixed. The `kind` gate and `statepri` are killed. The `area` gate (`causearea`) **still survives**; see m5. |
| m3 stamp lag | Fixed. `_Worker._run` records `finished_at` in `finally`, and `_store(..., worker.finished_at)` uses it. Mutants killed: ignoring `finished_at` (1 red), a constant 0.0 `finished_at` (3 red), a hard-coded 0.0 default (3 red). |
| m4 self- or cyclic `depends_on` | Fixed. Self, two-cycle and chain probes give counts 1, 2 and 1 with every finding counted at least once. A cycle member's cause is `None`. The chain `a`, `b`, `c` gives causes `None, a, b`. |

**Your focus: does `finished_at` keep single-flight and the `timeout` re-stamp correct, and can a hung worker's late result look fresh? No, on the code path and by execution.**
- The only writers of `_results` are `_store` calls inside `run_cycle`, on the poller thread. A worker never stores anything itself; it only sets its own `outcome`, `finished_at` and `done`.
- A worker that misses its deadline gets a `timeout` result stamped with `self._clock()` (now). Its late outcome is never read, because the next cycle sees `prev.is_alive()` false and builds a fresh worker. A late `finished_at` can therefore never reach a stored result.
- A worker that is still alive on the next cycle takes the single-flight path, which stamps `timeout` with the current clock. Mutants `sfstamp` (stamp 0.0 there) and `timeoutstamp` (stamp 0.0 on the reason-class path) are killed, and `sf` and `carry` stay killed.
- A worker that finishes in time is stamped with its real finish time, which is at or before the collection time. That makes the result honest, or older, and never fresher than it is.
- `finished_at` is set in `finally`, so it is set for the exception and non-`CheckResult` paths too. A `BaseException` still leaves `outcome` as `None`, which is recorded as `timeout` stamped now.

**Surviving mutants and new findings**
- **m5 (minor). `causearea` survives.** Dropping `f.area == "health"` from `_attach_cause` is green. With a dependency unhealthy and a non-health `service-unhealthy` finding, the mutant calls `replace(f, cause=...)`, which `Finding.__post_init__` rejects, so `compose` would raise instead of returning a snapshot. Add a test with such a finding and an unhealthy dependency, asserting `cause is None` and no exception.
- **m6 (minor). The `seen` guard in `_reaches` is unpinned.** Removing `cur in seen` (keeping `cur not in checks`) stays green. The tests only use cycles through the target, which terminate anyway. A cycle that does not include the target (`a` depends on `b`, and `b` and `c` depend on each other) would loop forever and hang every `/api/state` request. Add that case with a timeout.
- **Nit.** The exact skew boundary is unpinned: widening the tolerance to 2 s (`skew_gt`) and making it inclusive (`skew_ge`) both survive. Add `observed_at = now + 1.0` (clear) and `now + 1.1` (unreadable) assertions.
- Equivalent survivors, accepted: `finat_before` (setting `finished_at` after `done.set()` can only give `None`, which falls back to now), `to_stamp` (the timeout path passing `worker.finished_at` is `None` or earlier than now, harmless) and `lateres` (checking `outcome` before waiting is the same decision).

Open questions: none. D7 still owes the registry checks (shared clock, non-empty `areas`).
