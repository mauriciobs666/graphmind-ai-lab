# Dashboard D4a (Waiting and read plumbing): implementation gate

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0056

## 1. Scope and verdict

Unit D4a of `dashboard/` against `docs/plans/dashboard.md` §2, §3.1 (Waiting a/b/c), §3.3, §3.4, §5 row D4a, §6 and `docs/requirements/dashboard.md` (FR-4, FR-6, FR-10, FR-12, AC-4, AC-6, AC-8). Constraints checked: `docs/reviews/dashboard-plan.md` Pass 2 M1, Pass 3 N1, Pass 4 M-A/M-C; `docs/reviews/dashboard-security.md` M2, M3, m2, m8. Files: `dashboard/dashboard/{readonly,identity_ro}.py`, `checks/waiting.py`, the six D4a test files, `tests/graphfakes.py`, `tests/live/{test_waiting_live,waiting_env,measure_waiting}.py`, `waiting_day_one.json`. D3 probes and D6 web ignored. Root `REVIEW.md` applied; no component `REVIEW.md` exists for `dashboard/`.

**Verdict: needs changes.** One blocker (B1: step 3 of the subject rule can close a review on a path the review never evaluated, a false all-clear). The read-only plumbing, the identity read, the redaction and the failure-to-raise behaviour are sound.

CPG: considered, not relevant — no `cpg_dashboard` graph is loaded (the only code graph is `cpg_falkorchat`), and the unit is new untracked code.

Execution: D4a offline files 125 passed; live `test_waiting_live.py` (`-m live`, throwaway container) 5 passed; `measure_waiting.py --compare --out <scratch>` exit 0, `compare_differences: []`. Docker containers other than the test's own were not touched. Mutants were run on a scratch copy of the package plus copied docs trees (never the working tree).

## 2. Findings

### B1 (blocker). Step 3 ("first cited path in the first 15 lines") closes reviews on a path that is not their subject

Evidence: `checks/waiting.py:290-295` takes the first backticked `docs/<kind>/x.md` in the first 15 lines, and `Subject.open` (`:218-221`) lets that path's status close the review. I verified the two cases independently:
- `docs/reviews/kaizen-team-distillation-u1.md` header cites `docs/plans/kaizen-team-distillation-coordination.md`, and line 12 says "I did not evaluate `docs/plans/kaizen-team-distillation-coordination.md` itself (only used it for scope confirmation)". `-u4` cites it only as a Tracks pointer and in "out of scope". The ledger is `archived` and does not cite either review (0 grep hits), so neither is closed by the graph's ledger rule. Both reviews have verdict "needs changes" and both are hidden.
- The step is a heuristic over free prose, and a review that names a plan as baseline or context routinely does not review it. Run over all 459 real review files, step 3 resolves 189 and **closes 144 of them** (mostly `-impl`, `-ml`, `-security` reviews whose real subject is code or a diff). Here the two kaizen reviews are the only needs-changes ones affected, but the next needs-changes `-impl` review of an archived plan vanishes the same way.

Why it matters: a hidden item is a false all-clear (FR-4, AC-4), and the owner cannot see why. The same conclusion is probably true for these two (the ledger is archived, so the work shipped), but it is reached by an unsound inference.

Fix (asymmetric, cheap): step 3 may only keep a review open. In `Subject.open`, `return True` when `step == 3`; keep reporting its path and status in the drill-down ("found by: cited path"). The owner clears the entry by archiving the review. Also exclude `-coordination` ledgers from step-3 candidates (they are never a reviewed document). Steps 1 and 2 may still close (an explicit header, or the family naming rule that root `AGENTS.md` requires). Expected real-tree result: 13 shown instead of 11. Tests: (a) a planted review citing an archived plan in its first lines but reviewing a diff must still appear (mutant: step 3 closes it); (b) a planted review whose only cited path is an archived `-coordination` ledger appears; (c) update `waiting_day_one.json` and the corpus expectation (`measure_waiting.py` `independent_counts` must apply the same rule, computed by its own code, not imported).
Alternative if the architect wants step 3 to close: require the cited path to be the review's declared subject (the path in the `Reviewed:`/Scope line), which needs a parse the corpus cannot currently verify. I do not recommend it for this unit.

### M1 (major). The planted wrong-subject test asserts a scenario the real tree does not have, and the real case has no test

Plan §3.1/§5 say `model-bench/docs/reviews/small-model-benchmarking.md` "resolves by the slug rule to a manual ... while the plan it reviews is archived at the repo root; step (1) or (3) must pick the plan". Verified against the files: the review's title is "Manual Review (extension pass)" and its Scope is `model-bench/docs/manuals/small-model-benchmarking.md`; the root plan's `Reviews:` header names `docs/reviews/small-model-benchmarking.md` (the root review, a different file), and `reviews_index` has no entry for the component review. So the implementer is right and the plan's claim is wrong: the slug rule finds the active manual (plus the archived plan and requirement), `any open` counts it, and the review correctly stays visible (`Subject(step=2, ... ('active','archived','archived'))`, run on the real tree). The root review resolves at step 1 to the archived plan and closes.

The test `test_wrong_subject_case_the_archived_root_plan_that_names_the_review_wins` (`tests/test_waiting.py:335`) plants a root plan whose header names the *component* review, which does not exist, and asserts the review closes: it encodes the opposite of the real outcome and would pass a rule that closes the review on the plan alone. Fix: replace the case with the real shape (root plan header naming the root review `docs/reviews/<slug>.md`; component review with the same basename; active component manual) and assert (i) component review counts via step 2 with the manual among the subjects, (ii) root review closes via step 1; mutant: first-hit-only-one-path or `all` instead of `any`. Architect to correct plan §3.1/§5 wording and §2's counts (plan says subject found for 6 / 7 unresolved; the real tree gives 10 / 3, which I reproduced: 4 by header, 2 slug, 4 cited path; 13 rows, 11 shown, 2 closed).

### M2 (major). The "bounded timeouts" that make a hung server surface as an exception are not pinned by any offline test

`readonly.py:19-21,48-53`. Mutants on a scratch copy that survived all 125 tests: `socket_timeout=SOCKET_TIMEOUT_S` removed; `socket_connect_timeout=CONNECT_TIMEOUT_S` removed; `SOCKET_TIMEOUT_S = 500`; `QUERY_TIMEOUT_MS = 800000` (the test compares against the constant itself, `test_readonly.py:18`). Without the socket timeout a silent peer hangs the cycle, which is exactly the AC-8 / §3.5 budget case ("a hung source must not yield a clear area"), and the root `REVIEW.md` rule on silent plumbing arguments applies. Fix: a unit test with a listening socket that accepts and never replies; `connect_readonly(...)` then `ro_query` must raise within `SOCKET_TIMEOUT_S + 1` s (assert elapsed), and a pin that the second `ro_query` positional is `8000` as a literal. D4b's "connection-hung gives unreadable" cannot substitute: it will stub this layer.

### m1 (minor). Waiting alone returns `[]` for an existing but empty or half-synced graph

A missing graph key raises (`ResponseError: Invalid graph operation on empty key`, run on a throwaway container), so a restarted `ccg`-style store without persistence is fine. But coordgraph's per-source replace is delete-then-create, and a poll between the two (or a graph holding zero sources) makes `collect_waiting` return a clear Waiting area. This is D4b's to close: `coordination.py` must refuse `clear` when the graph holds no `Review`/`Ledger`/`Requirement` nodes or drift reports `unsynced`, and carry a test for it. Noting it here so D4b's gate checks it.

### m2 (minor). Plain-field redaction is only tested for review/path fields

Mutant `unit = free_text(...)` instead of `plain(...)` (`waiting.py:342`) survives. The test at `test_waiting.py:407` covers the path fields of the review and requirement findings but not the question finding's `unit` and `ledger`. Add the secret-shaped `unit` and ledger path to that planted case.

### m3 (minor). Residual false negatives of the redaction rule, to state in the README

I ran redaction on 23 shapes. Masked: AKIA, `sk-`, `sk-ant-`, `ghp_`/`gho_`, `github_pat_`, `xox*`, JWT (each of its three segments), PEM (whole, header-only, unterminated, slash-dense body), 40/64-hex, Google `AIza`, Stripe `sk_live_`, AWS secret key. Kept (not masked): all-lowercase hyphen/underscore-separated mixed runs of 32+ with each segment 24 or fewer characters (a lowercase-hex UUID-form key), 32+ pure-letter or pure-digit runs, `password=hunter2`, `ASIA...` temporary keys. These are inside the declared best-effort scope; list them in the README's redaction note. False positives over the real tree: all 964 free-text values reachable through the graph (Unit.statusText 158, Review.latestVerdict 417, Item.title 231, others) gave 3 hits, all hex digests (a sha1 and two md5/sha-like), the stated cost; none is an identifier. `free_text` is applied exactly to question, status text and verdict, and `plain` to paths, slugs, ids (mutants swapping either direction are killed). Hostile inputs of 20 000 characters (`-----BEGIN` x3000, long runs, ANSI floods) take under 2 ms.

### m4 (minor). Smaller items

- `ReadOnlyGraph` docstring says the writable handle is "not stored", but `_ro_query` is a bound method whose `__self__` is the full graph; in-process only, no remote path. Reword, or keep it as the declared structural layer.
- `_docs_dirs` hidden-directory filter (`waiting.py:159`) can be removed with no test noticing; harmless today, pin it or drop it.
- `MAX_SCAN` (20 000) is untested (mutant to 20 000 000 survives); add a 1 MB hostile-text case that asserts the output length and time.
- `reviews_index` keys a component document's `docs/reviews/x.md` token under both the root and the component path (`:195-196`). Today no basename exists at both homes with a cited header (checked: `llm-provider-config`, `salesperson-query-graph-data` exist only in `falkor-chat/`), so it is latent; a root review with a colliding basename would be closed by another component's header. Prefer the component path when that file exists.
- `tests/live/measure_waiting.py` writes `waiting_day_one.json` next to itself by default, overwriting the committed fixture on a casual run; make `--out` required or default to the scratch dir.

## 3. Answers to the specific questions

1. **Real-tree numbers: verified, and the plan's are stale.** 13 needs-changes reviews, subject found for 10 (4 header, 2 slug, 4 cited path), 3 unresolved, 2 closed (u1, u4), 11 shown, 5 unplanned requirements; reproduced by `measure_waiting.py --compare` (exit 0) and by my own `resolve_subject` run per file. Step 3 is not a sound closer (B1); recommended rule: step 3 only keeps open, never closes.
2. **`small-model-benchmarking`: the implementation is right, the plan's claim is wrong** (M1). The test the case needs is the real-shaped tree, not the planted header.
3. **Wire allowlist.** `INFO` is a read (server info, connection-time sentinel check by the falkordb client) and is correctly added; `HELLO`, `PING`, `CLIENT SETINFO/SETNAME` set connection-local metadata only; `GRAPH.LIST` and `GRAPH.RO_QUERY` read, the latter server-refused for writes (live test passes: a `CREATE` through the wrapper fails, node count unchanged). No allowed command writes data or leaks it. The guard matches command **names**, not arguments (for example `CLIENT SETNAME` value, `INFO` section); acceptable because none of those can write, and `AUTH` is checked on raw bytes. The positive control (`GRAPH.QUERY` and `AUTH` sent around the wrapper are flagged) works. Tight enough.
4. **`ReadOnlyIdentity`.** On the real repo I snapshotted `.work-items/` and the whole git common dir (names, sizes, mtimes, sha256, directory listing, excluding objects) before and after a load: identical, no new file, `.lock` untouched, `git status .work-items` clean. `wilib` is imported from `skills/work-items/scripts` and its `__file__` asserted. Neither `read_journal`, `read_tracked` nor `alloc.load_key` takes the flock (grep: `flock` only inside `Store._lock`/transaction). Mutants killed: `read_state` (fresh-clone test), tracked-only fold, `unflushed = 0`, no retry, raw failure text in `why`. In a scratch repo a corrupt registry, an empty registry and a missing `.work-items` each gave `Identity(None, why=<class>)`, never a raise and never a registry: unreadable, not clear. Two mutants in the scratch copy survived (origin assertion removed; `append` instead of `insert(0)`) only because `run_python` (`test_identity_ro.py:200`) starts a subprocess that imports the installed original package, not my scratch copy; I verified by hand that removing the assertion lets a pre-imported foreign `wilib` through, so the assertion and the planted-env test do the work and they are real tests of the original.
5. **Redaction:** see m3. Field scope is exact; no false positive on the live tree besides digests; no false negative among the requested shapes.
6. **Hung or failed source giving `clear`:** within D4a, none. Graph errors, a missing graph key and a hung server (once M2 pins the timeouts) raise out of `collect_waiting`; file-tree failures degrade toward more items (`_safe_file`/`_read_head` None means open, `_listing` failure means no plan, so a requirement shows). Residual: the empty or half-synced graph (m1, D4b) and, until M2 lands, an unpinned timeout.

## 4. What is solid

- `ReadOnlyGraph`: slots, no passthrough, immutable, public surface exactly `{ro_query}`, timeout forwarded; write text rejected through the double (not a passthrough to the write method). Three layers (wrapper, AST/import guard with planted violations, recording RESP server with positive control) each go red on their mutant.
- `identity_ro`: byte-identical tree on the real repo, journal-only IDs resolve, torn-read retry, class-only `why`, origin assertion.
- Corpus tests compare against an independent grep/glob script with expected values computed apart from the function; mutants on the 15-line limit, `any`/`all`, `superseded`, role suffix, ordinal strip, root home, header size and the component-relative index key are all killed.
- Waiting (b): five unplanned requirements agree between graph, disk and the script.

## 5. Open questions

None blocking. Decision for the architect: confirm B1's asymmetric rule (step 3 keeps open only), since it changes the plan's §3.1 step (3) wording and the §2 day-one counts (13 shown).

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check" (source: B1, M1 of this review). "A subject or owner resolved by a heuristic over free text may only keep an item visible, never hide it; run it over the whole real corpus and list every item it closes. A planted test for a known-wrong case is built from the real files' shape (read them), not from the plan's description of them."

## Pass 2

**Verdict: approve with suggestions.** B1, M1, M2, m1 (carried to D4b), m2 and the m4 items are fixed; no new blocker or major.

Executed: D4a offline files 137 passed (the count grew with the D4b files in the same run set; D4a files unchanged in role); live `test_waiting_live.py` on a throwaway container 5 passed; `measure_waiting.py --compare --out <scratch>` exit 0, `compare_differences: []`.

Dispositions:
- **B1 fixed.** `Subject.open` returns True for step 3 and `-coordination` tokens are skipped (`waiting.py:218-224`, `:295`). u1 and u4 now resolve to "subject not found" and show. Mutants killed: step 3 allowed to close (`test_a_review_of_a_diff_that_cites_an_archived_plan_still_appears`), exclusion disabled (`..._archived_ledger_appears_as_not_found`).
- **M1 fixed** (real-shaped tests; the real component review still counts via step 2, subjects active/archived/archived). Plan §3.1/§5/§2 wording remains the architect's to correct.
- **M2 fixed.** Mutants killed: socket timeout removed or 500 s, connect timeout removed or 200 s, `QUERY_TIMEOUT_MS` 800000 (literal pin).
- **m2 fixed** (unit and ledger mutants to `free_text` killed); **m4**: `MAX_SCAN` and hidden-directory mutants killed; `--out` now required. **m3** (README redaction limits) and the docstring wording stay owed to the docs unit. **m1** is D4b's gate item.
- Survivors re-run: the earlier survivors are now all killed. New silent mutants, all killed: `all` for `any` in the open rule, `superseded` dropped from the closed set, no-header status treated as closed.

**The 14 versus my 13.** Rule difference zero, one new row: `docs/reviews/dashboard-d4a.md` (this review, Pass 1 "needs changes", step 3 cites `docs/plans/dashboard.md`, active) entered the graph. Independent recount from `wd2.json`: 14 rows, 14 shown, 0 closed; 13 pre-existing plus this one. It leaves the list when this Pass 2 syncs (latest verdict now approve), which leaves 13.

**Is the all-clear reachable under keep-open-only?** Yes, by owner action, and each of the 13 is actionable: nine have a found subject, all `active`, one of them this review itself (the other eight: five CCG reviews spec3-indexer-security, spec3-security, fixtures, p3-a8-join, p3-test-map-rework; `embedding-migration-manual`; `workflows`; `small-model-benchmarking` by step 2), and five have none (`kaizen-inbox-distillation`, `kaizen-team-distillation-u1`, `-u4`, `mcp-json-edit-bypass-incident`, `team-learnings-followups`; shown as "subject not found"). 8 + 5 = 13 once this review's row leaves. The owner clears a reviewed-document row by getting the review's verdict resolved (a new pass with a non-"needs changes" verdict), or archiving the subject where it is a closed family (steps 1/2), and clears a "subject not found" or step-3 row by archiving the review file itself (its own `Status:` to `archived`, by `analyst`) or by a ledger citing it as resolved (`resolvedReviews`). None is unclearable, so the all-clear is reachable; it is a cleanup of mostly historic reviews, as the plan's §2 already states.
