# Connected code graph P3, increment A (code to data): implementation review (A7)

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001 (P3 A)

## 1. Scope and verdict

Diff-scoped review of A1-A6 against `docs/plans/connected-code-graph-p3.md` (§3.1, §4.0, §4.1, §5), the method note
`docs/plans/connected-code-graph-p3-ml.md` and the requirements (AC-3, AC-5 data, AC-6). Commits as briefed: A1 fe52a84e, A2 de4608ad,
A3 b2ff0639, A4a 8bda296b/3556780f/7bebc95a, A4b 93311356, A5 612d8121 (+ its `answer.py`/`clients/common.py` hunks, now in a49ba13b), A6
a352c3dd/0f6355e8. Read from the commits, not the working tree (other sessions have uncommitted C1 edits in `packrt/`, `assemble/rows.py`).
Root `REVIEW.md` applied; `cpg/REVIEW.md` does not exist.

**Verdict: needs changes.** Two blockers (B1, B2), four majors (M1-M4), minors in §3. Neither blocker is in the scorer's arithmetic, which
is sound; both are in what the build lists.

CPG: considered, not relevant — the unit under review is the CPG tooling itself (`cpg/ccg`, `cpg/eval`); read directly, no `cpg_*` graph queried.

Isolation: I read no path under `~/.local/share/ccg-eval`, no held-out item, and not the P1 miss-triage note. I read the committed dev key
(`cpg/eval/dev/ac5-data.jsonl`) and the manifest (counts and hashes only).

Run (all my own, in `/tmp` scratch copies or a throwaway store on 127.0.0.1:16437, stopped after; 6379/6390/16390/16400 untouched):
the A-suites (428 passed, 1 skipped = the Joern-live env test) on the working tree; 43 mutants (below); live Joern probes of about 150
planted shapes (Python, env, shell, parser); a Python-only whole-repo Joern extraction at HEAD packs (single pass, not the per-unit refresh); `data_score.py ask`/
`score` against a planted world loaded on the throwaway. Not run: the full suite, the Docker tier, the real `refresh`.

## 2. Findings, ranked

### B1 (blocker, verified) No SQL query-site pack exists, so every `table:` item is unreachable and "zero dev misses" cannot be met

- `git grep "language: sql" cpg/packs` is empty; `DEFAULT_PACKS` has `graph-clients` (Cypher) only. A Joern-live probe of
  `conn.execute("SELECT * FROM sqltab23")` and `conn.execute("INSERT INTO sqltab24 ...")` gives no fact at all (not even unresolved).
- The dev key holds 6 of 90 items on `table:reservations` (`llm-gateway/src/llmgateway/ledger.py`, `Ledger.window_total/run_total/reserve/
  settle/keep/release`, all `self._db.execute("SELECT ... FROM reservations ...")`). On the whole-repo extraction none has a fact. Plan §3.1
  ("Keys: `table:<name>`"), §5 AC-3 ("label or table") and Q1 (basic SQL tables) require them; no A step owns the pack
  (A3 lists `graph-clients/pack.yaml` only). `records.py` (`executescript(_SCHEMA)`) is the same shape.
- Consequence: the A8 dry run fails on a build-side omission, a gate failure that says nothing about the design.
- **Closed when:** (a) a pack in `DEFAULT_PACKS` with `language: sql` over `execute`/`executemany`/`executescript` (positional and keyword
  text), with a golden fixture shaped like `ledger.py`; (b) a coverage probe over the axes the call varies on: receiver (`self._db`, local
  `conn`, cursor), text form (literal, module constant, `+`, f-string with a parameter table, multi-statement script), call kind, `await`;
  each gives a fact, an unreadable text gives `data:unresolved`, a table taken from a parameter is never `confirmed`; (c) the 6 dev items
  each have a static fact on the gate build; (d) removing the pack reddens (a)-(c).

### B2 (blocker for the gate, decision needed; the arithmetic is mine, the counts are measured) The noise bound cannot be met by a faithful build

- Design (§3.1): every label/type/table answer lists all unresolved sites ("a label ... answer lists all of them"). Live check on the
  throwaway: the answer for `label:B`, which has no writer, lists the unresolved writer `U` and, through it, `RC` (reader of `label:C`),
  both `possible`; `data_score export` marks 3 of 9 listed items "to label".
- Measured population (whole-repo Python extraction + the 27 expected shell scripts, HEAD packs): unresolved functions **28 census, 53
  test, 34 `docs/`, 22 shell = 137**. (Sites: 34 / 70 / 69; the plan's risk row said 38 / 32 / 48.)
- Note §4 gates the **pooled** wrong-possible per real, tests and `docs/` included, folded members expanded. Dev has 10 names and 90
  items, 6 of them runtime items. Wrong-possible >= 10 x 137 - 6 ~ 1,360, real listed ~ 90-130: about 10-15 per real against a bound of
  4 (a labeller calling 20 more sites real would not change the order). Census code alone gives ~3, but only the pooled figure is gated (note §4).
- So A8's dry run fails by construction; the held-out list stays unspent (designed fallback), but AC-5 data is "not measured" and increment
  A closes only AC-3 and AC-6. Resolving more sites cannot close a gap of this size (the 53 + 34 test and docs functions are not A1's).
- **Closed when:** a decision is recorded and implemented before A8, not by me: either (i) the note's §4 changes how the
  `runtime-built-access` group enters the figure (stakeholder-confirmed; the scorer reports both figures, with a test on a synthetic answer
  with a 100-member group that fails the old rule and passes the new), or (ii) the A8 brief states "expected NO-GO on the pooled bound"
  with the arithmetic above so the stakeholder spends nothing on a foregone run. Either way the dev report carries the group-member count
  per answer and per class.

### M1 (major, verified) "Same snapshot" does not mean "the build that passed"

- `require_dev_result` compares `snapshotId` and the dev key hash only. `snapshotId` hashes `ASSEMBLY_CODE` (`ccg/assemble/snapshot.py:30`):
  `ccg/engine/*`, `ccg/answer.py`, `ccg/front/*`, `clients/*` and `eval/tools/data_score.py` are not in it. Note §4 requires "the build that
  passed, with no code change between". B4, C5b and D2 edit exactly those files, and plan §4's one-writer list schedules them.
- **Closed when:** the dev report records a fingerprint of the ask path (sha256 over `ccg/engine/**`, `ccg/answer.py`, `ccg/front/**`,
  `clients/**`, `eval/tools/{data_score,gate,gate_run,match_keys}.py`, plus `git rev-parse HEAD` and a clean-tree flag for `cpg/`), the gate
  run refuses on a difference, and a test plants one changed byte in an engine file between a GO dev report and `--gate-run`.

### M2 (major, verified) The held-out "recall without a disputed key error" figure has no owner and cannot be derived afterwards

- Note §4 requires both figures; A6's ledger row says "left unbuilt"; A6 and A8 rows in the plan do not name it, and the note was not
  changed. In a gate run the report holds counts only (no per-item outcome), so nobody can compute it by hand.
- **Closed when:** either the note drops the figure (stakeholder-confirmed), or the scorer takes `--disputed <itemIds file under custodian>`
  and writes `recall.asRun` (the verdict) beside `recall.withoutDisputed`, items listed only in a custodian-side per-item file; a test on
  a synthetic key with one disputed miss shows the verdict unchanged and the second figure higher; the A8 row names it.

### M3 (major, mutant) The scorer's blocking path is untested

- Mutant "`why += [f"blocked: ..."]` removed" (`data_score.py:395`) survives all 32 tests: harness errors, engine defects and void items
  would not stop a GO. (The other 23 scorer mutants I planted, covering thresholds, the `<`/`<=` edges, replay of `READS`/`WRITES`, the
  group fallback, label leakage in `export`, custodian refusals, snapshot/key hash checks, once-only marker, are all killed.)
- **Closed when:** three tests, one each for a planted harness error (`edgeType` outside the allow-list), a void item (stamp mismatch) and
  an engine defect (`subject-qname`), each ending `NO-GO` with the matching `blocked:` reason, and the mutant above reddens them.

### M4 (major, probes) "No query site disappears" is checked for shell files only

- A4a's expected-scripts test sweeps `*.sh`; the Python side has planted shapes and no sweep. Joern-live probes of shapes with no fact at
  all: an alias (`run = g.query; run("...")`), `getattr(g, "query")(...)`, `g.execute_command(*parts)`, `g.execute_command(verb, "k", q)`
  with a variable verb, `g.call_procedure(...)`, and (shell) `bash -c "redis-cli GRAPH.QUERY ..."`, `ssh h "redis-cli ..."`,
  `python3 -c "...g.query(...)"`. A grep finds none of them in today's census, so the cost today is zero and the guard is missing.
- Env twin (same gap, AC-13's element): `"X" in os.environ` and `name in os.environ` (12 `git grep` hits outside tests), `dict(os.environ)`,
  `env=os.environ`, `m=os.environ` as a parameter default then `m.get("E")`: no fact, not even `env:unresolved`.
- **Closed when:** on the gate build, a store query lists every `CallSite` whose callee is `query`, `ro_query`, `execute_command`,
  `execute`, `executemany` or `executescript` (census, tests, `docs/`) without a `READS`/`WRITES` edge, and each is in a checked-in
  exception list with a reason ("names no label, type or table"; today `RETURN 1` and `CALL db.indexes()` in `repository.py:230,890`);
  the list is empty otherwise; planted: delete `graph-clients` and the sweep reddens. The shapes above are either given a fact or named
  as accepted limits in `extractors/joern/README.md`.

## 3. Rulings on the deviations, and minors

Rulings (item 3 of the brief):

- **A2 partial reads keep triples plus `data:unresolved`:** approve (probed: `MATCH (a)-[:{rt}]->(b:B)` gives `label:B` and unresolved).
- **`SET`/`REMOVE`/`DELETE` write the labels bound to their variables:** approve; inflates writers of a label that only gets properties
  set, which only adds listed functions. Known limit stays: `DETACH DELETE a` reports no removed relationship type (probed).
- **`db.idx.*` reads, `DROP`/`ALTER`/`TRUNCATE` write:** approve (probed; `COPY t FROM` is ignored, minor, SQL only).
- **A4a-2 `language: env-name` through `embedded`:** approve; probes give lifted `_env_int("X")` confirmed, `os.environ[n]` and `_env("E"+n)`
  on `env:unresolved`. The rule-pack schema gained `argAfter` and `env-name`, which plan §3.5 does not list (plan says "no pack-format change").
- **Bare compose `- NAME` is now a write:** approve. The extra row in `tests/data/config/expected/repo1.json` is additive, nothing hash-pins
  that file (`git grep`), and the test computes the value hash independently. I read it; I did not mutate it.
- **A3 text built from a caller's literal (`"X" + n`):** checked with live Joern on a pass-through `run(g, q)`: `"MATCH (n:Lab01"+sfx+")"`,
  `"MATCH (n:"+pfx+"Lab02)"` and a prefix-unknown text give only `data:unresolved`, never `confirmed Lab01`; a value-position hole
  (`"... n.id = " + x`) stays `confirmed` as §3.1 says. The helper itself keeps an unresolved site when any caller is unreadable.
- **A5:** `DEFINED_BY` not walked is not a hole against AC-3/AC-5 (note §2: creating an index or table is not an item, so listing
  definers would be labelled wrong), but nothing owns it: see m1. Depends-on of a point anchor has no rows: the answer is empty and
  resolved with no notice (m2). I found no removed V17 rule in the committed `answer.py` diff (it widens the 1.2 checks to `_FROM_1_2`
  and adds the 1.3 notice rule); the ledger's phrase "V17 rule dropped" is unexplained: name the rule or delete the phrase.
- **P1 record `p1_05_5d_self_audit_draw.json` restamp:** an append (a `restamps` array, original fields untouched), the test accepts original
  or latest stamp; the record's meaning is preserved. Weakness: the test compares the `check` block with the record's own fields
  (`test_a_restamp_records_a_check...`), so no test can fail on a changed population; the same-ids claim rests on the builder (m5).
- **`query_script_exceptions.yaml` (one entry):** `skills/joern-cpg/scripts/test-stamp-wiring.sh` read in full around its hits: `run_case`
  argument strings, `case` patterns, `printf` strings, and a fake `redis-cli` written by `cat <<'FAKE'`; no real query. Accepted. The test
  also reddens if a site appears there later.

Minors (one line each):

- m1 `DEFINED_BY` has no walker and `eval/tools/gate.py` types it class X (a hop would be a harness error): a plan line or backlog item owns it.
- m2 Depends-on of a data point returns an empty resolved answer, indistinguishable from "no writers": refuse or add a notice (probed).
- m3 `_accesses`/`_env_write` count drops (`cp-unindexable`, `access-site-missing`, `env-name-unreadable`) instead of using `data:unresolved`; rare (names over 4 KB or edged by whitespace).
- m4 Mutant "heredoc `%` keeps its literal" survives (`shell/extract.py`, `_py_pieces`); safe direction (more unresolved), add one case.
- m5 `cpg/eval/superset_dev.py` and `tests/test_superset_dev_tool.py` are pinned by the append-only P1 `-tool` line in `eval/preregistration.jsonl`; A4a-1 edited both with no restamp line. State in the P1 record that it is closed, or restamp as for the draw record.
- m6 The A-ledger rows carry no mutation evidence (B1 and B3a rows do); the figures above are mine.
- m7 `cpg/README.md` owes, at A's exit: a `graph-clients` row, `ccg/embedded.py`, algorithm 1.4/schema 1.3, the front forms, `eval/tools/data_score.py`.
- m8 `answer.py` V17 docstring still says "a resolved `1.1` or `1.2` one"; 1.3 is in `is_1_1_or_later`.

## 4. What is solid

- The scorer: hit rule reused from `gate.py` (H1-H4 and chain replay), `READS`/`WRITES` replayed so a fabricated hop is a miss, the group
  fallback is reported separately, `export` leaks no status (mutants killed), held-out paths and key hashes refused outside the gate run,
  once-only marker. Live `ask` (never run by the builder) works: on a planted world with real contract-point ids, `data_score ask` asked 3
  names, `score` replayed 6/6 hits (5 by name, 1 by the unresolved group), no defects, `NO-GO: no labels` as designed.
- Walk and answer: 7 of 7 walk mutants (one-per-chain, every-point, unresolved-root, anchor roots, first hop `possible`, writer
  reaching other writers, hop cost) reddened the A5 tests, as did 11 of 12 in the parser, pack runtime, assembly and shell extractor (survivor: m4); the plan's three-site scenario (A's writer, unknown-verb site writing C, B's reader) holds.
- Parser: keys and verbs match §3.1 on about 80 Cypher/SQL probes (union, labels `|`/`:`, backticks, `exists {}`, pattern predicates, comprehensions,
  `CALL {}`, CTEs, `INSERT ... SELECT`, `MERGE INTO`); an interpolated value stays readable.
- Shell: wrappers, variable and defaulted verbs, `$R`, array commands, `docker exec`, `-h/-p` flags, heredoc Python, `.ro_query` read-only all
  give facts; a file tree-sitter cannot parse keeps one site per naming line (mutant killed). Of the 100 lines naming a query command in the
  27 expected scripts, none of the 50 without a fact on the line is an unlifted call (wrapper definitions with facts at their callers, `echo`
  strings, comments).
- A1 count: 124 query calls in `repository.py`, 122 carry a fact on their line; the two without are `RETURN 1` and `CALL db.indexes()`.

## 5. Open questions

1. B2: which of (i)/(ii) does the stakeholder take? Q4 anticipated a failed dry run, not one that fails before any key item is considered.
2. M2: keep the "without a disputed key error" figure (then build it) or drop it?

## 6. Growth-stops check

This review is Pass 1, a new document. The plan (v3) and the method note were not revised by this review; I found no revision of either since
their gates. Only the `-coordination` ledger changed (exempt kind). No growth to report.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check". Source: B2 and M4.

- Add: "A gate threshold over a population that a design rule repeats per answer (a group listed in every answer) is checked by measuring the population on the built corpus and doing the arithmetic (answers x group size / real items) before the gate is scheduled."
- Add: "A 'no X disappears' claim for a language is checked by a sweep over that language's own call sites on the built store (every call of the named callees has a fact or a listed exception), not by planted shapes alone; a sweep for one language (`*.sh`) is a bound for the others."

## Appendix: measured counts

Python-only whole-repo extraction at HEAD (`git ls-files '*.py'` minus `cpg/`, `deprecated/`; 544 files; one Joern pass, packs from `DEFAULT_PACKS`):
1,598 data facts, 120 env facts; unresolved data sites by class census 34 (falkor-chat 25, coordination-graph 10, cypher-mcp 5, salesperson 1, as
functions: 28), test 70 (53 functions), docs 69 (34 functions); shell (the 27 expected scripts through `extract_shell` + packs): 22 unresolved
functions. Dev items with no static Python fact: 10 of 82 `.py` items (6 SQL = B1; 4 are callers of an unresolved helper and may be reached
at distance 2).

## Pass 2

Scope: fixes at `e65b9850` (B1), `66739819` (M1-M3), `82e7fe1c` (M4), revised `docs/plans/connected-code-graph-p3-ml.md` §4 and plan row 339 (B2), judged from commits (`git archive HEAD` copy). Not run: the full `cpg/tests` suite and a fresh whole-repo extraction (the machine rebooted twice under them); the data-score suite (51 passed) and the sweep suite (20 passed, 1 archive-layout failure) ran. **Verdict: approve with suggestions; N1 must close before A8.**

Dispositions
- **B1 fixed.** Own Joern extraction of `llm-gateway/src/llmgateway` with the committed packs: all six `table:reservations` items have confirmed facts (`window_total`, `run_total` READS; `reserve`, `release` READS+WRITES; `settle`, `keep` WRITES). 18 further shapes probed (chained cursor, class constant, `INSERT OR REPLACE`, CTE, `INSERT..SELECT`, multi-line, quoted and schema-qualified names, `ALTER`, `CREATE INDEX`, variable text -> unresolved read+write possible): all give the expected fact. Removing the pack reddens `test_removing_a_pack_makes_the_sweep_list_its_sites`. One shape gives nothing and is not named as a limit: `asyncio.to_thread(self._db.execute, "...")` (no call site; the census holds none, `git grep`) — name it in the README (nit).
- **B2 closed in decision; the cap is N1.** Group items are out of both counts as decided; in `listed_items` an item listed both ways stays an item (items first), so the exclusion cannot hide a wrong plain item — but that order is untested (N2).
- **M1 fixed.** Fingerprint = hash of `ccg/engine`, `answer.py`, `front`, `clients`, three `gate*` tools, the scorer, plus `HEAD` and a clean flag of `cpg/`; gate run refuses on any difference. Mutants: no clean check, bytes ignored, sha-only compare all killed. The file list is hand-made (N3).
- **M2 fixed.** `recall.asRun` / `withoutDisputed`, `--per-item`, both refused outside the custodian area; unknown id is bad input; applied-disputed and unknown-ok mutants killed.
- **M3 fixed.** Three `blocked:` tests (harness error, void item, defect); `blocking`-ignored mutant now killed.
- **M4 fixed with minors (N4).** Sweep, exact-count exception list, planted delete-pack test, `argAfter.unreadable` facts (7 golden shapes, all unresolved), README limits. The sweep over the real store passed against the stored Dec-15 bundles.
- Minors m1-m8 not rechecked (not in the closure list), except m4/m6 untouched.

**N1 (major). The group cap is a hard-coded 28 that is not derived from E, and cannot fail on the build it was measured on.** `data_score.py` `GROUP_CENSUS_CAP = 28`; plan row 339 and §4 say "the census-code unresolved functions at E". My count of 28 was Python only (census 28, test 53, docs 34 functions); shell added 22 unresolved functions in the expected scripts, some of them census. If shell census members are listed (the note says shell is census code), the real count can exceed 28 and the gate is unreachable by construction; if not, the cap equals the group's own size and only ever reddens when extraction adds unresolved sites. It does not bound recall bought: up to 28 census functions per answer are free hits at zero noise cost, and `hitsByUnresolvedGroupOnly` is reported, not gated. Fix: compute the count from the store at E (a custodian-side figure written into the dev report and compared per answer), add a test where the cap is exceeded by shell members, and have the dev report give group-only hits as a share of items; if the stakeholder wants recall-by-group bounded, that is a number to decide, not to infer. I could not measure the share (fresh extraction killed); on the stale Dec-15 bundles it was not meaningful (374 unresolved functions, old extractor facts).

**N2 (minor). Three scorer mutants survive.** `group-sum-not-max` (cap summed across answers), `item-over-group-order` (group members first: a function listed both ways loses its gating — the cheap-exclusion hole), `confirmed-upgrade-dropped` (a possible group member later confirmed stays possible, so precision misses it). Add one test each (two answers; an item also in the group; a confirmed duplicate).

**N3 (nit). The fingerprint's file list is hand-made.** The ask path also loads `ccg/change.py`, `previews.py`, `store/acl.py`, `store/loader.py`, `render/*`, `eval/tools/snapshot_export.py` (closure computed in a fresh interpreter), none hashed. `HEAD` equality plus the clean flag still pins them, so the gate is sound; the cost is that any commit by any session between the passing dev report and the held-out run refuses it. Say so in the A8 row (freeze, dev run last), or copy the `ASSEMBLY_CODE` import-closure test.

**N4 (minor). Exception list.** 72 entries (not 36). Reasons hold: `GRAPH.CONFIG/CONSTRAINT/INFO` and `CALL db.labels()/indexes()` name no item; `RETURN 1` ok; SQLite `PRAGMA`/`BEGIN`/`COMMIT`/`ROLLBACK` ok. Wrong or overstated: (a) `RecordStore.columns` runs `PRAGMA table_info(attempts)` (`records.py:246`), which names a table and sits under "names no table" — in the proving repo; give it a READS fact or restate the reason; (b) `GRAPH.EXPLAIN` "never runs it" ignores that its argument names labels (evidence script, not census); (c) "pass-through helper: the site that passes it carries the fact" holds for 30 of 37 helpers; for 7 callers (`bisect`->`ok`, `coverage.bisect`->`run`, `live_proof.ok`->`run`, `test_repository._one`/`test_storefront._one`->`_probe`) the argument is the caller's own parameter, so the site disappears two levels deep with no fact (all tests/docs/evidence code, none census). Name the depth-1 limit in the README. The real-store sweep is skipped unless `CCG_SWEEP_BUNDLES` is set, so the A suite never runs it: A8's row must name it as a required run on the gate build's bundles.

Falsifier (units since A5): `rows.py` (+148, C1/SQL), `packrt/run.py`, `match.py`, `extract.py`, B3b/B4/C2b all sit in `ASSEMBLY_CODE` (hashed in `snapshotId`) or in the fingerprint's `HEAD`, so none can change what A8 scores without the dev report becoming unusable; nothing found that A8 depends on and the fixes bypass. The condition is procedural: the dev report must be made at the final `HEAD` with a clean `cpg/` (today `cpg/` is dirty from B5 work).

Stopping condition: Pass 3 is not needed if (1) the cap is derived from the store at E with a test where it is exceeded, (2) the three mutants above die, and (3) the A8 row names the real-store sweep run and the dev report at final `HEAD`. Any other new finding from those edits reopens this.
