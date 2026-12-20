# Review: connected code graph P3 plan

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001

## Pass 1 (2026-12-17)

**Scope.** `docs/plans/connected-code-graph-p3.md` (uncommitted, HEAD `261d1eaf`) against
`docs/plans/connected-code-graph.md` §3.7-§5, the requirements, `docs/BACKLOG.md` C-1001, the eval
protocol §3.7 and the code under `cpg/`. Root `REVIEW.md` applied; `cpg/` has none. No suite was run
and no store or container was touched. Growth-stops check: not applicable, this is the first
version, not a revision.

**Verdict: needs changes.** 4 blockers, 9 majors, and the stakeholder questions need rewording
before they go to the user. The increment shape and order are sound.

CPG: considered, not relevant — the change lands in `cpg/ccg` and `cpg/extractors`, read directly; no graph was queried.

## Stakeholder questions

| Q | Premise | Real decision? | AC or requirement narrowed or left open | What to change before asking |
|---|---|---|---|---|
| Q1 data claim = Cypher | True (recounted: 2 SQL tables in one component, no cache use found) | Yes | FR-3 (SQL columns and migrations, NoSQL, caches). No P3 AC. **AC-7 and AC-5's OpenTelemetry strata**: architecture §4 P2 row says that stratum "uses the P3 packs" | Say so, and name the phase that now owns the packs (M7). Deferred to a named phase: no requirements change. Dropped: `tico`. Note that Cypher itself is not fully covered (B1) |
| Q2 light data gate | True that P1's process is costly | Yes | AC-5 says at least 75; the plan sets floor 35. "One run, no re-gate" defers the fix-and-re-run clause. One isolated writer is compatible with S36 only **with the stakeholder's spot-check**, which "audited sample" does not name. It does depart from architecture §5.2 (two writers, capture-recapture) | State: a stratum result under 75 cannot close any part of AC-5 as written; it is re-run at P5 (architecture §4). Name who audits |
| Q3 same-component data joins count | Half true. Recounted: 10 labels and 6 types in more than one component | Yes | Redefines AC-5's "cross-boundary" for data items | Give both precedents (eval protocol §3.7): `http`/`mcp` count always because they cross a contract boundary; `flow` counts **only across units** (stakeholder, 2026-10-29). Argue from the contract point, not from "otherwise too few". A label anchor has no unit, so say how the rule is applied. Record the answer in the decision log (`tico`) |
| Q4 gate AC-14 only with runtime data | "Static cannot promise zero in Python" is reasonable | Yes | **Narrows AC-14.** "Lists every test that exercises the changed functions, with none missing" is unconditional; only the runtime *half* is conditional on data. Also narrows FR-8 | Needs a requirements change (`tico`), or keep AC-14 and gate static-only zero misses on the planted change (architecture §5.2), reporting the real-repo miss rate. Whether static-only passes the planted set is unmeasured. Say that with Q5, TS and shell tests are never gated under the current recommendation. See B2 |
| Q5 runtime for Python only | Not checked (Vitest) | Yes | The architecture row (TS importer, lcov, Cobertura). AC-14 "when per-test data is supplied, it is merged": a supplied lcov or Cobertura file would not be | Say that, what happens to such a file (refused, stated in the answer), and which phase owns it |
| Q6 drop PR adapter and K4 hedge | True: the adapter is optional in FR-17; the hedge is non-closing | Yes, two decisions | No AC. But architecture §4.1 names the hedge as one of three early warnings accepted with "P2 last" (stakeholder, 2026-11-01) | Split in two; say the hedge is a mitigation the stakeholder was shown. The P3 AC-8 re-run then adds no PR path |
| Q7 data first or review first | True | Yes | None | Fine |

Missing questions: AC-14 risk without security relevance, and plain-language review through the model
(both in M6).

## Findings

### Blockers

**B1. Increment A would close AC-3 with silent misses.** Verified by reading and counting.
- Shell data access is not planned. §3.1/A3 cover Python client methods and env reads; A4's shell
  lifting is DDL only. 11 non-test, non-`docs/` shell scripts run labelled Cypher (8 under
  `falkor-chat/scripts/`, `skills/joern-cpg/scripts/pipeline.sh` and `git-provenance.sh`,
  `claude/teco/hooks/ensure-environment.sh`). AC-3 says "in any component".
- The doubt rule links an unreadable query only to names **the same file** accesses.
  `falkor-chat/scripts/embedding_migration.py` has 5 interpolated-label sites and no literal name,
  so all of it vanishes. That breaks FR-8 and AC-6 ("each is shown as possible").
- A1's fix is out of scope for the hard cases. Of 124 `query`/`ro_query` calls in
  `repository.py` (Python `ast`), 105 pass a plain literal; 6 are class attributes, 6 `.format()`
  calls, 3 concatenations, 3 f-strings, 1 a local. "Literal concatenation" cannot reach 95%.

Fix: add a step (and pack rules) for shell Cypher; give the doubt rule a fallback when a file names
nothing (link to every `data_entity`, or list the site as an unresolved accessor in every data
answer); name class-attribute and `.format` resolution in A1/A3, with what happens below 95%. Plant
a shell reader and a dynamic-only file in the AC-3/AC-6 fixtures.

**B2. The AC-14 runtime gate cannot fail.** Traced in §3.3 and §5. Tests-for-a-change is
`static union RAN`; the gate is "with data supplied: none missing", planted and on C4 data. If truth
is the same coverage file the importer loaded, only an importer mapping bug can redden it, and the
static engine is never gated. E1 is asked for "AC-14 truth" but nothing requires it to be
independent. Fix: the gating assertion is the static list on the planted change (expected rows
written first); any runtime-based check takes its truth from a route that does not go through the
importer or `ownedRegions` (for example an injected failure in the changed function and the tests
that then fail).

**B3. B1 cannot be built with the helper it names.** Read in `cpg/ccg/gitsafe.py`: `READ_ONLY` holds
no `clone`, `apply` or `commit`, and `_checked` refuses any other subcommand. (An execution probe
was blocked by auto mode and not retried; this is from the source.) A patch anchor needs a
write-capable git path over hostile repository content, with identity, hooks and filters decided. An
implementer would either widen the security helper unreviewed or bypass it. Fix: design that path in
the plan (where it lives, allowed verbs, hardening, its tests, a `security-expert` or `analyst`
check), or drop `patch` from B and say which part of FR-17 "diff" stays open.

**B4. Change anchors assume the live snapshot is at `base`.** Read in §3.2 and `refresh.py` (builds
at each repository's `HEAD` at refresh time). B1 walks diff line numbers over the live snapshot's
`ownedRegions`; if it was built at another commit, lines map to the wrong symbols with no signal.
B2 rebuilds only units changed `base..head` and reuses the rest, so a preview can mix commits. Fix:
define changed lines and reused bundles against each unit's `builtCommit`; when `base` differs,
rebuild the base side or refuse and say so. Also say how symbols that exist only in `head`, or are
deleted, are reported in B1 without preview. Plant a stale-snapshot case.

### Majors

**M1. A4's schema facts have no way out of a pack.** The rule-pack schema's `emission` object allows
`provides, consumes, reads, writes, test, mark, finding, launches` (read). "Shell DDL lifting in a
pack" cannot produce a `schemaEntry` record or `DEFINED_BY`. A4 needs either a versioned pack-format
and schema change, or the extractor to do it; say which, and list `rulepack.py` or the extractor.

**M2. B3 builds a preview nobody can ask for.** §3.5 has no command or MCP tool that creates one,
B3 lists no `clients/` or `engine/reader.py` file to query an overlay key, and nothing says what a
`change` request does when no overlay exists. "Retire the oldest idle" needs last-use tracking, but
`ccg_engine_<s>` may only `ro_query`, `explain`, `info` (`ccg/store/acl_users.txt`), so it cannot
record use or renew `EXPIRE` (architecture §3.9). Name the entry point, who runs the Joern rebuild,
how an ask selects the overlay, and who records use.

**M3. The review delta is not wired or persisted.** D1 creates `ccg/delta.py` from "base and preview
rows, both in memory", but no step calls it from `pipeline.py`/`overlay.py` or writes `overlayState`
and removed points with their old consumers into the overlay graph. D2 reads the graph. Architecture
§3.9 and graph note §6.4 materialize it at overlay build; a delta computed only in memory also has no
`raw_query` recipe (FR-19). Make D1 own the wiring and the loader change, with a done-condition that
queries the loaded overlay.

**M4. The held-out data set is contaminated before it exists.** §7 and the table let A1 and A2 start
before E2. A1 builds `falkor-chat/server`, counts and fixes its query sites: that is developing on
the source of 293 of the 361 pairs. AC-5 requires the list frozen "before the system sees it, never
used for development". E2's "before A3" is too late. Order E2 before A1 (A2 written only from
synthetic strings), or state the contact and apply the eval protocol's forced-to-dev rule (E6).

**M5. "Config-value shared state" has no producer.** §3.1 declares `ConfigEntry -WRITES-> env_var`
and §3.4 reports config `WRITES`/`READS`, but no step derives env names from config, Compose,
Dockerfile or shell entries (A3 lists Python-side pack rules and `rows.py`). Env reads are Python
only (`os.environ`, `os.getenv`); shell and TS reads are not covered and this is not listed as
deferred. Add the step, or list the gap with what AC-13's config element then shows.

**M6. Three things stay open without saying so.**
- AC-14 risk score: security relevance is always zero. The rule-pack format already has
  `mark: {as: sensitive|auth-check|...}`, no pack emits one, and the architecture row expects "from
  pack marks". Either add marks or record the factor as open to P5.
- AC-11 / FR-10: the model interpreter is untouched. Its schema knows `code-review` and
  `test-coverage`, `front/draft.py` lists both as unbuilt, and D3 edits only the parser path, so a
  free-prose review or test question still says "not built". Add the step or state what stays open.
- TS tests: C2 only gets the files into the bundle. A vitest `it()` body is an anonymous callback;
  C1's done-condition covers Python only, and nothing checks that a TS test is ever labelled or
  reached. Give C1 (after C2) a TS done-condition.

**M7. §1's "left open" column is incomplete.** NoSQL/cache omits AC-7 (see Q1). The importer and PR
rows name no later phase. Nothing adds the deferrals to `BACKLOG.md`, which is where they would
survive the plan. Give each row a phase and put the items in an exit step.

**M8. The step table has false parallelism.**
- "A4 parallel with A5": A5 walks and answers `DEFINED_BY`/`SchemaEntry`, whose shape A4 decides.
  A4 also edits `rows.py` and is missing from that file's serialized list.
- "B (B1, B2) with A4-A8": B1 and A5 both edit `ccg/answer.py` and its schema, which the next
  sentence serializes.
- B4 gives `devops` Python changes in `clients/cli/main.py` and `refresh.py`.
- Too large for one unit: B3 (overlay build, store lifecycle, stamp, entry point once M2 is added).

**M9. C4's data will be stale and is never validated against its consumer.** Units carry the
repository `HEAD` as `builtCommit`, so in this monorepo any commit, docs included, makes every run
`stale`. C4 is "at any time", yet C6 needs fresh data: C6 must build at C4's commit, or C4 must run
in the gate. C4's done-condition must also load its three suites' files through C3's importer
(root `REVIEW.md`, produced-record round trip), so C4 goes after C3.

### Minors

- §2.1 is wrong: a `reads`/`writes` emission is not silently lost, `_apply` raises
  `UnsupportedSubject` (run: all of `reads`, `writes`, `test` raise). So A3's "no emission is dropped
  silently" already holds; replace it with a done-condition that can fail.
- A1's done-condition "the figure is in the report" cannot fail; state the pass value.
- §3.3 risk needs an in-window change **count** (ML §8.4); §2.1 lists only `lastChangedAt`.
- B5, C6, D5 run `qa-engineer` before `analyst`; review first, or a fix re-runs the gate.
- §5's AC-5 row omits the by-distance-band report the requirement asks for.

## Supply counts (independent method)

Python `ast` and text matching over `git ls-files`, excluding `cpg/`, `deprecated/`, `docs/`, tests.

| Supply | Plan | Recount |
|---|---|---|
| Labels / relationship types | 35 / 34 | 35 / 33 |
| (name, function) pairs | 220 + 141 = 361 | 219 + 140 = 359 |
| Names in 3+ functions | 22 / 23 | 22 / 23 |
| `falkor-chat` / `repository.py` share | 306 / 293 | 306 / 293 |
| Names in more than one component | 10 / 6 | 10 / 6 |
| Interpolated sites (chat / coordgraph / skills) | 5 / 3 / 2 | 8 / 2 / 1 (strings in any script, `embedding_migration.py` included) |
| Env names read / also set / pairs | 66 / 30 / 39 | 54 / 26 / 34 (narrower regex) |
| `def test_` | about 7,900 | 7,913 |
| `salesperson` TS test files | 28 `*.test.*` | 26 `.test.` + 2 `.spec.` |
| `coverage`/`pytest-cov` in venvs | 0 of 7 | 0 of 7 |

No conclusion in §2.3 changes. Confirmed by reading: the walk has no `READS`/`WRITES`/`DEFINED_BY`/
`RAN` rows; `rows.py` loads no `testMarker`, `schemaEntry` or `fieldAccess`; TS test paths are
skipped (`units.py:is_test_path`).

## What's solid

- Four increments, data first, preview before review: the dependencies are real.
- One name space across stores is stated with its cost and a measurement.
- Stale coverage never merged, unmapped changed lines listed, security "not analysed" said in the
  answer.

## What ends this review

Pass 2 checks only: B1-B4 and M1-M9 answered in place, the reworded questions, and defects those
edits introduce. Minors do not need a pass. Past that, remaining detail (walk-row semantics, parser
verbs, overlay store mechanics) is better found by each increment's tests than by more plan review.

## Open questions

None for the caller beyond the plan's own.

## Pass 2 (2026-12-17)

**Verdict: needs changes.** No blockers left. 8 majors: M3 (part) and N1-N7. All are local edits.

**Scope.** Plan v2 against the tree at `261d1eaf`, by reading and counting; no suite, store or git
write. Growth-stops check: 4090 to 4958 words. The growth is design that was missing (scratch commit,
preview access, shell pack) and the split questions; one revision line, no disposition table. No
finding.

### Earlier findings

| ID | Disposition |
|---|---|
| B1 | Fixed for the three cases (shell pack, `data:unresolved`, class constants). Residue: N1-N3. On the script count: `git-provenance.sh` only defines the Cypher that `pipeline.sh` runs, so 10 scripts run it and 11 hold it |
| B2 | Fixed: static list gated with no runtime data; truth by injected raise does not use the importer. See N4 |
| B3 | Fixed: `gitscratch.py`, B3a, `security-expert` review. `gitsafe._git_dir` accepts a bare repository (read); the recipe was not executed |
| B4 | Fixed: `builtTree` match, `base-not-built`, both sides assembled, planted stale snapshot |
| M1 | Fixed: the extractor emits `.sql` schema entries, the parser returns `defines` |
| M2 | Fixed: `preview` command and MCP tool, B4, last use in a state file |
| M3 | **Part open (major).** D1 now writes the overlay with a done-condition. But `raw_query` reads only the live key (`clients/common.py:476`, `live_key`), and no step changes it, so an answer from a preview still has no re-runnable recipe (FR-19, B and D). Give B4 an `overlay` argument on `raw_query` and a done-condition that replays a preview recipe |
| M4 | Fixed: E2 before A1; A2 synthetic only |
| M5 | Fixed for Compose, env files, Dockerfile, `.mcp.json`; shell and TS deferred (see N7) |
| M6 | Fixed: Q6, D3/C5b model route, C2b with a stop condition |
| M7 | Fixed: owner column; `teco` adds the rows to `BACKLOG.md` |
| M8 | Fixed for A4/A5 and the serialized files; the new order causes N5. `ccg/units.py` (A4b, C2a) is still unlisted (minor) |
| M9 | Fixed: C4 after C3 with a load check; C6 runs at one commit |

Minors of Pass 1: folded in.

### New findings

**N1 (major). Unreadable sites vanish from impact that starts at code.** §3.1 moves them to one
point, `data:unresolved`, and lists them only in "label, relationship or table" answers. The walk
follows edges. A changed function that writes `label:X` therefore never reaches a dynamic reader
(its edge is on `data:unresolved`), and a function with a dynamic write reaches no literal reader of
anything. Graph note §6.4's same-file edges did connect some of these; FR-8 does not allow the loss.
Traced from §3.1. State the walk rule: reaching any `data_entity` point also lists the unresolved
readers as `possible`, and say what an unresolved writer reaches. Plant both directions in B1's
four assertions.

**N2 (major). The unresolved group is far larger than §6.1 assumes, so AC-5 data is set up to
fail.** Python `ast` over built scope (`ccg/system.yaml` excludes only `cpg/`, `deprecated/` and
this feature's docs): `query`/`ro_query`/`execute` calls whose first argument is not a literal or
module constant number 27 in source, 24 in tests and 48 in review-evidence scripts under `docs/`.
A1 removes perhaps a dozen (inferred), and shell sites add to it. Against "perhaps 10 to 20" and a
4:1 bound on about 5 real functions per name, the gate fails by construction and every label answer
is mostly noise. Count the sites on the real build before E1 and E2 spend the held-out list, and
decide what is scoped out or shown only as a counted, collapsed group (E1 decides how it scores).

**N3 (major). A4a's done-condition cannot pass, and misses a real case.** `git grep -lE
'GRAPH\.(RO_)?QUERY' -- '*.sh'` returns `cpg/` files (`cpg/infra/ccg-falkordb.sh`,
`cpg/tests/data/shell/gquery.sh`, others) that `system.yaml` excludes, so they can never have edges.
It does not return `falkor-chat/scripts/seed_catalog.sh`, which runs `graph.query("... MERGE
(p:Product ...")` inside a Python heredoc: neither pack reads it, so it is not even "unresolved",
and AC-3 misses it silently. `load_test.sh` sends Cypher through `GRAPH.PROFILE`, which the pattern
also omits. Name the expected set from the built files with its pattern, add `GRAPH.PROFILE`, and
either read Python heredocs or list such a script as unresolved.

**N4 (major). The planted static AC-14 row with "an HTTP test client" cannot pass.** The one Python
HTTP consumer pack says it does not cover `TestClient.get` (`packs/python-http-client/pack.yaml`,
header comment; seeds require a `requests`/`httpx` import), and no step adds it. Static reach from a
changed handler then never reaches the test. Add the `TestClient` consumer shape to C1 (read, not
run).

**N5 (major). Q7 offers a choice the step table forbids.** B1 is "After A5", B3b is after B1, so
nothing of B beyond B2 and B3a can precede increment A. A user who answers "review first" gets
nothing sooner. Either make B1 depend on B2 only and serialize `answer.py` with A5, or withdraw Q7
and say B follows A.

**N6 (major, questions). The deferred parts of AC-14 are owned by no gate.** The proposal's P2 and
P5 rows do not list AC-14, so "Python only" (to P2) and "security factor zero" (to P5) leave it
partly open with nothing that re-runs it. Put the two re-checks in the deferred table and
`BACKLOG.md`, and say in Q5 and Q6 that AC-14 stays open until then.

**N7 (major, questions). One narrowing is put to no question.** Shell and TS env reads and writes
are deferred in §1, which leaves shell exports and start scripts out of AC-13's and FR-13's "config,
start-script and Compose entries that reference what changed". D's exit claims AC-13. Add a
question, or fold it into Q1.

### Stakeholder questions

| Q | Verdict |
|---|---|
| Q1 | Accurate. Deferred, no requirements change. Fold in N7 |
| Q2 | Accurate on S36 and on departing only from the proposal |
| Q3 | Both precedents accurate; a log entry is admitted. "A 'no' leaves too few items" is unsupported: the rule for a label anchor, which has no unit, is unstated. Recount: 142 pairs belong to names used in more than one component, 26 to functions outside the name's main one (floor 35). State the rule or drop the sentence |
| Q4 | Accurate on the AC-5 clause; no requirements change. Add that the noise bound, not only a miss, is likely to fail (N2) |
| Q5 | AC narrowed is stated. Add that nothing re-checks it (N6) |
| Q6 | "Close P3's test map" reads as closing AC-14; it stays open (N6). Also say the proposal expected a partial factor from pack marks in P3, not only P5's rules |
| Q7 | False as planned (N5) |
| Q8 | Accurate |
| Q9 | Accurate |

No "yes" to Q1-Q9 as now worded needs a `tico` requirements change beyond Q3's log entry, provided
the deferred items do get a gate (N6, N7); dropping them would need one.

**What ends this review.** N1-N7 and M3 answered in place. The question edits can go to the user as
soon as N5-N7 are folded in; a further pass need check only those eight.

## Pass 3 (2026-12-17)

**Verdict: needs changes.** No blockers. 3 majors (P3-1 to P3-3), 1 minor (P3-4), all local. Each has
a done-condition below that closes it without another review. Q1-Q3 and Q5-Q9 can go to the user
now; Q4 and Q10 after the edits for P3-1 to P3-3.

**Scope.** The open Pass 2 items and the v3 edits for them, against the tree at `261d1eaf`, by reading
and counting; no suite, store or git write. A different reviewer from Passes 1-2. Growth-stops check:
4958 to 5808 words; missing design and one new question, one revision line, no disposition table. No
finding.

CPG: considered, not relevant — the change lands in `cpg/ccg` and `cpg/extractors`, read directly; no graph was queried.

### Earlier items

| ID | Disposition |
|---|---|
| M3 | Fixed: `raw_query` takes `overlay`; the raw ACL role covers `__ov_*` (`ccg/store/acl_users.txt`); B4's replay condition can fail |
| N1 | Both directions stated and planted. The stated rule chains without limit: P3-1 |
| N2 | Not closed: P3-2 |
| N3 | Fixed: the command, run verbatim, lists 27 files outside `cpg/` and `deprecated/`, 13 under `docs/`, with `seed_catalog.sh` and `load_test.sh` |
| N4 | Fixed: `TestClient` lifting in C1, with a fixture-built client in the done-condition |
| N5 | Fixed: B1 is after B2. It removed D1's only route to A5: P3-4 |
| N6 | Fixed: both re-checks in the deferred table, Q5, Q6 |
| N7 | Q10 added. Its "Python reads" promise is not true: P3-3 |
| Q1, Q2, Q5, Q8, Q9 | Accurate, narrowing stated |
| Q3 | Rule now stated; recount 149 and 26 (of 371, plan 373). Optional: say that counting all 149 is a third rule, above the floor |
| Q4 | AC stated. The no-go outcome is missing: P3-2 |
| Q6 | Accurate on the factor. "Until a re-check at P5's exit" is wrong if Q5 is also yes, since P2 runs later: say "P5 re-checks this factor" |
| Q7 | Fixed: true now that B1 follows B2; narrows nothing |
| Q10 | Narrows FR-13 and part of AC-13 as stated; understates: P3-3 |

### New findings

**P3-1 (major). The unresolved rule makes every data answer reach every reader.** Traced from §3.1;
inferred for the built walk, which does not exist yet. A site with unknown text and unknown verb is
on `data:unresolved` by both `READS` and `WRITES`. Each label answer lists it; "the walk continues
from those readers as from any other", so its write reaches "the readers of every `data_entity`
point". The same follows from any literal writer. `DEFAULT_DEPTH_BOUND` is 2, which does not stop a
two-hop chain. AC-5's 4:1 bound then fails by construction.
**Done when:** §3.1 says that a function reached only through `data:unresolved` has no further data
hops (its callers are still walked), and the answer says so; A5 plants a literal writer of label A,
an unknown-verb unresolved site and a literal reader of unrelated label B, with expected rows where
the impact of A's writer and of `label:A` list the site and not B's reader; Q4 says that a chain
through two unreadable queries is not followed (narrows FR-8).

**P3-2 (major). The go/no-go can pass on a build that then fails.** §4.0 E1 and A8 count unresolved
*sites*; the run scores what the walk *lists*, including everything reached from those sites (P3-1).
It also passes a build that silently drops sites on the proving repo, since fewer sites look better,
and the held-out list is then spent on a certain miss.
**Done when:** E1 and A8 replace the site count with a dry run: the gate scorer on E2's dev items, on
the gate build; the held-out list is spent only with zero dev misses, confirmed precision at least
0.95 and pooled wrong-possible at most 4 per real, counted over every listed item. Q4 adds: "if the
dry run on development names fails, the hidden list is not used and you are asked".

**P3-3 (major). Env reads through a helper vanish, and nothing lists them (FR-8).** The claim holds.
`ccg/packrt/run.py:_default_mode` is `drop` for anything but `CONSUMES`, and `_one` then writes a
diagnostic and no edge. The rule-pack spec §1.4 says `partial` for `reads`, which would give a keyless
fact, but §3.1 gives only data an unresolved point. Python `ast` finds 7 non-test env reads with a
non-literal name; `falkor-chat/server/falkorchat/config.py` (`_env_flag`, `_env_int`, `_env_csv`) and
`cypher-mcp/server.py` (`_env_int`) read literal names through them, `FALKORDB_PORT` among them, which
`.mcp.json` sets. So the §1 row and Q10, "Python reads are listed", are false for these, and a removed
env key shows no such consumer.
**Done when:** A4a (which already extends `lift.py`) lifts env reads to the helper's literal callers,
a planted `_env_int("X", 1)` giving `READS env:X`; a name still unreadable is listed `possible` on one
`env:unresolved` point, a planted `os.environ[name]` showing it. If instead it stays dropped, Q10 and
the §1 row must say "Python reads with a literal name at the call only" and name FR-8.

**P3-4 (minor). D1 no longer waits for A.** §4.4: D1 is after B6 only. B1 used to follow A5; it now
follows B2, so D1's table/label done-condition, a dynamic reader of a removed label, can be scheduled
before data facts exist. **Done when:** D1's "After" reads `B6, A5`.

## Pass 4 (2026-12-19)

**Verdict: needs changes.** No blockers; 5 majors (P4-1 to P4-5), 4 minors. Each has a done-condition. P4-1 and
P4-5 include a decision that is not the architect's (AC-11 reading; AC-8 harness scope): see Open questions.

**Scope.** The uncommitted Part D revision (`git diff docs/plans/connected-code-graph-p3.md`: §3.4, §3.5 rows, D1-D5,
"One writer at a time") against `cpg/` at the working tree, the requirements (FR-13, AC-8, AC-10, AC-11, AC-13), the
rework plan §2.4, `docs/reviews/connected-code-graph-p3-b-impl.md`, `docs/test-reports/connected-code-graph-p3-b-report.md`
and the coordination ledger's carried list. Read by code, plus two probes: a scratch repository under the scratchpad
(built with plumbing; the recipe run there, never in the project tree) and `ccg.change.parse_diff` over its output. No suite,
store, build or git write on the project. Growth-stops: +689 words, -83; new scope except the "What exists" bullet
(P4-9).

CPG: considered, not relevant — the change lands in `cpg/ccg` and `cpg/clients`, read directly; no graph was queried.

### Revision claims, as checked

| Claim | Result |
|---|---|
| 1.4 adds only `review`, the section, `showExisting`; the five 1.3-only checks | The five exist where cited (`answer.py:104, 949, 1044, 1102, 1176`; no sixth `"1.3"` comparison in `ccg/`). `_FROM_1_1` and `_FROM_1_2` derive from `ANSWER_SCHEMA_VERSIONS[1:]`/`[2:]`, so appending `"1.4"` joins them. The writers `answer_build.py:425`, `tests_map.py:429` stay `"1.3"`; `front/__init__.py:39` (asking documents) may stay. Not enough as written: P4-4 |
| V22 with `securityNotAnalysed: true` | Holds as a schema `const`; the narrowing (security, P4/P5) is Q6 |
| `delta.py` and delta rows absent | True: no `ccg/delta.py`; `overlayState` occurs only in earlier plan and spec text, in no code or DDL |
| B3b-B9 give D1 both sides | True: `PreviewResult.base`/`.head` are `SideResult` with `.rows` (`overlay.py:80-100,267`); `previews.base_id`, the flat stamp with `overlayChangedUnits` (`overlay.py:249-251`), `changed_units` (`:183`), `Client._ask_change_on_preview` (`common.py:659`) exist |
| Snapshot id | `ddl_v1.cypher` and `ccg/assemble/**` are in `ASSEMBLY_CODE` (`assemble/snapshot.py:30-52`), so D1 moves every id again, as T1 did; `loader.py` and `overlay.py` are not in it (the brief's premise). No literal live id is pinned (`tests/test_answer.py:508` is a fixture literal); A8 is spent, as the ledger says. `delta.py` must not be imported by assembly code (a test fails on a loaded `ccg.*` module missing from the list) |
| Test use cases with `overlay` in D's scope | Right: `common.py:622` is the refusal being lifted; AC-13 ("tests that exercise the changed code") and Part D's own row ("test map at QA dispatch") need it; it widens, narrows no AC. `deleted` already carries a symbol the head lost (`common.py:675`). Qualify the runtime half: P4-7 |
| `code-review` -> `review`, grammar enum in D3 | `test-coverage` alias exists (`draft.py:18`, `resolve.py:362`); enum in two places (`interpret.json:8,45`). Hashes are computed from the files, not pinned: P4-6 |
| D4 recipe | Index and working tree unchanged (md5 of `.git/index` and `git status --porcelain` equal before and after, with a staged-only path and an ignored file present). New text and new binary files are carried. `parse_diff` accepts the `--binary` output (new file `old_path=None`; binary `binary=True`; `GIT binary patch` body skipped), and `git apply --cached` (what `gitscratch._commit` runs) applies it. Gaps: P4-8 |
| D5 harness | Cannot do what the row says: P4-5 |

### New findings

**P4-1 (major). A plain-language review has no route to a change or a preview.** `Client._ask_front` calls
`front(question, reader=self._reader())`: the live reader, no `overlay` (`common.py:744`); the CLI says `--overlay` is "structured
request only" (`cli/main.py:107`); the front has no `change` anchor (`parsers.py` has no branch or range word; a pasted diff
is `Surface("diff", "code-review")`, refused). §3.4 and D3 add parser words `review branch X`, `range a..b` and a model
`review` use case, but a question names no repository, creates no preview, and a review "needs a preview". As written D3's
done-condition ("parser words ... bytes equal across the clients"; AC-11 row "parser forms answered") cannot be met by a
change of the front's parsers alone.
**Done when:** §3.4 says what a free-text review does: either (a) a typed `not-built` error naming `preview create` and the
structured request (the front stays live-graph only), and AC-11's review row is the structured request saved as Markdown, or (b)
the front resolves a repository, a base and head, and an overlay (a new input of `ask`) with its own tests. (a) narrows
AC-11 for review: stakeholder's call, below.

**P4-2 (major). D1's files and done-condition miss the closed node set.** `loader.NODE_ORDER`, `EDGE_ORDER` and `ID_PROP`
are copies of `ccg/assemble/rows.py` and `tests/test_loader_unit.py:103-104` pins equality and `len(EDGE_ORDER) == 39`;
`_preflight` refuses a label outside `NODE_ORDER` (`loader.py:311`) and wants an id property per label. A delta label in the head rows
therefore needs `assemble/rows.py` (and its test parity), which is not in D1's files and is the shared file of the
"One writer" list (A3 to C5a). Naming the label in the DDL alone fails the load.
**Done when:** D1's files add `ccg/assemble/rows.py` and its tests, "One writer" lists it with D1, and the done-condition adds a
check that fails when the three sets diverge (the parity test, extended to the new labels) and a live-load row-count check that
holds no delta node. `graph-dba` reviews the label and edge shape before the code (it is in the row's owner cell already).

**P4-3 (major). "New or worse", `existing` and `changed` are undefined.** FR-13 and AC-13 hide "a pre-existing issue" and list
only what the change introduces or worsens. §3.4 says "only new or worse items otherwise" and gives `existing`, but with security
out of P3 it never says what is pre-existing for each section: a consumer of a key that had no provider in `base`; impacted code
no test reached in `base`; a wiring entry that already pointed at nothing. `testImpact` is computed on the head graph only, so
"worse" (code tests reached before is no longer reached, FR-13) cannot be derived. D1 uses `changed` with no definition beside
`removed`.
**Done when:** §3.4 states, per section, the rule that separates new from existing (a comparison of the two sides' rows, as for
the contract points, or "no base comparison: `testImpact` lists head facts, nothing is hidden, FR-13's 'worse' is not
met"), and defines `changed` or drops it. D2's done-condition plants one pre-existing item per section and a mutant that
shows it under `existing` only with `showExisting`, and absent without (the row's current check is one item moving).

**P4-4 (major). Schema 1.4 and V22 are more than the five checks.** `Request` and the document root are `additionalProperties:
false` (`answer-v1.schema.json`), so `useCase` needs `review` in its enum, `Request` needs `showExisting`, the root needs `review`,
and `answerSchemaVersion` needs `"1.4"`; `parse_request` rejects any key outside `useCase, anchor, overlay` (`common.py:301`).
`_check_test_map` (V21) reads document-level `request.useCase`, `doc["items"]`, `doc["groups"]`, `request["anchors"]` and the
version, so a `testImpact` nested in a review document (items present, use case `review`) fails it as written; "its version check
relaxed" is the least part of the change: V21 must be refactored to check a `testMap` object against an anchor list, with the
top-level test answers unchanged. The merge also requires one label across the walks (`merge_answers`), so the review is built
from `impact`-question walks and then relabelled, with `useCase` rewritten to `review` after the merge: say it.
**Done when:** D2 lists the schema file, `parse_request` and the V21 refactor; its done-condition names negative controls that
turn red: a `"1.3"` document carrying `review`; a `"1.4"` one without `securityNotAnalysed`, with it false, or with
`existing` while the request lacks `showExisting`; a `"1.4"` document carrying the unreadable notice with no unresolved group
(the 1044 check extended), and a `runtime-built-access` member at a data point (the 1176 extension); the golden answer bytes of an
impact and a test answer equal before and after. Carried R5 (V21 looser than the answer rules in three places) is settled in
the same refactor, or stays carried by name.

**P4-5 (major). The AC-8 re-run cannot add a `preview create`.** The harness drives with `docker exec` into the component
containers (`run.sh:386-401`: `front`, `answer`), image `python:3.12-slim` with only `ccg` and `clients` and no git or toolchain
(`sandbox/ac8/component/Dockerfile`); `preview create` needs git (`gitsafe`), the build stage and the `build` credential, and the
real run's host-side build (`build_witness.py`) "stops there (no link, assemble, load or swap: the store is not reachable from
the host)". `ask --overlay` also needs an overlay key in the harness store (`provision.py` loads one graph as `build`; no
overlay) and a preview record under a read-only container (`_reader` touches `previews`). `--drive` "already covers CLI, free prose and
MCP" is true of the old surface, not of a preview or a `change` anchor.
**Done when:** D5 either gets a harness unit before it (owner `coder` or `devops`, not `qa-engineer`: extend `provision.py` to
load a head overlay and its record, add `drive_step` rows for `ask --overlay` and for the new review/test-map prose, and say how
the build and git steps of a preview are witnessed, if at all), or the row states the narrower AC-8 claim ("the new model route
and `ask --overlay` read-only paths, no preview build in the window"). The second is a scope reading of AC-8 (below).

**P4-6 (minor). D3's pin list is wrong and short.** The prompt and grammar hashes are `sha256` of the files (`interpret.py:65-70`;
the tests recompute them), so no literal "pin" moves; the cache keys move at run time and AC-24's dev records
(`eval/results/ac24-dev2`, `promptHash`) go stale, which §3.4 may say. The tests that do fail on the change:
`test_front_prompt.py:215` (enum equals `[BUILT_USE_CASE, *UNBUILT_USE_CASES]`, so the constants in `draft.py` change first),
`test_front_interpret.py:413-427` (`code-review` "not built", `built == [impact, tests-for-change, test-map]`),
`test_front_parsers.py:61,99`, `test_front_documents.py:132` (`code review x.py` and the diff surface), `test_front_resolve.py`
(`directions`). **Done when:** D3 names these and each flips with the use case it concerns; a `security` or `root-cause` question is
still `not-built` (the control). D3's files also omit `clients/common.py` that P4-1(b) would edit; the "One writer" line says D2 only.

**P4-7 (minor). "Runtime half unavailable" is true for a patch preview, not for every preview.** Rework §2.4 says a run whose
commit is not the side's built commit is stale; a `--head <commit>` preview whose coverage run is at that commit is `merged` (V21
allows it). §3.4: "stale unless a run is at the head commit; always for a patch".

**P4-8 (minor). D4's recipe has a base race and an unnamed owner for its test.** `read-tree HEAD`, `diff --cached HEAD` and
`--base HEAD` each read `HEAD`, and the ledger says other sessions commit to this tree: a commit between them gives
`PatchDoesNotApply`. Take `BASE=$(git rev-parse HEAD)` once and pass it to all three and to `--base`. Also: `git add -A` writes blob
objects into the repository (index and tree are untouched, objects are not: say "index and working tree"); `_read_patch` refuses
non-UTF-8 text (a Latin-1 source file in the patch gives `bad-request`) and `MAX_DIFF_BYTES` is 16 MiB, which `--binary` over an
untracked data file can pass: the seam says what the gate does then. The seam test has no stated home or owner (`cobb`
authors prompts, not `cpg/tests`); name the path and who writes it. Its mutant: a recipe without `GIT_INDEX_FILE` turns the
`git status --porcelain` check red.

**P4-9 (minor, growth-stops). Restated fact.** The "What exists" bullet restates `ccg/overlay.py`'s docstring and
`common.py`'s `ask_change` docstring; a plan states the change and cites them. The D4 and D2 cells carry design prose (recipe,
flag list) that belongs in §3.4 or the skill. **Done when:** the bullet is a one-line citation.

### Carried from C (ledger)

| Item | Disposition |
|---|---|
| `test-coverage` alias | Already present (`draft.py:18`); the plan's routing sentence is accurate. The ledger says "owed to D2", the plan puts it in D3 with the enum: consistent, the ledger line is stale |
| Prompt line "not built yet" | In D3, with the pin tests: P4-6 |
| R5 (V21 looser in three places) | Not in the plan: P4-4 |
| R4, R6, R7 | Not D's; stay with T8 / the importer |
| T-rework before D1/D2 | True: T1-T6 are committed (`coverage_roots`, `check_coverage_files` in `overlay.py:212`); "After" correct |

### Open questions (not mine to decide)

1. **AC-11 for a review.** If P4-1(a), a plain-language review question answers `not-built` with a pointer, and AC-11's review
   row is met by the structured request saved as Markdown. That narrows AC-11 ("for each use case, a plain-language question
   returns a grouped answer") for one use case until the front can name a change and a preview. Stakeholder or `tico`.
2. **AC-8 with a preview.** If P4-5's second branch, AC-8 is shown for the model route and the read paths, not for a preview build.
   Stakeholder, with `security-expert`'s view on whether the preview build's `--network none` sandbox needs its own witness.

## Pass 5 (2026-12-19)

**Verdict: needs changes.** No blockers; 2 majors (P5-1, P5-2), 2 minors. All five Pass 4 majors are closed in the text; the two
majors below are new and local. **Stopping condition:** Pass 6 approves when (a) D2's done-condition names the review's
`recipe.queries` check with a mutant, and (b) D4b states where the preview record lives in the container and the pin test's
assertions; nothing else is open.

**Scope.** The plan revised twice since Pass 4 (§3.4, D1-D5, new D4a and D4b, "One writer", §5 AC rows 346-347) against the
code, the requirements decision log (`docs/requirements/connected-code-graph.md:840-841`) and the sandbox harness. Read only; no suite,
store, build or git write. Growth-stops: +20/-24 lines net; the "What exists" bullet is gone (replaced by a cited "Input" bullet);
the rest is the two decisions and the new rows, new scope.

CPG: considered, not relevant — the change lands in `cpg/ccg`, `cpg/clients` and `cpg/sandbox`, read directly; no graph was queried.

### Earlier items

| ID | Disposition |
|---|---|
| P4-1 | Closed by the stakeholder decision (log 840), recorded in §3.4 and §5 AC-11 row. Code: a front `NotBuiltAsk` already becomes `NotBuilt` with `detail` in `Client._ask_front` (`common.py:745`), so D3 needs no `common.py` edit, and the files list no longer has it. D3's done-condition can fail (answered or fallback-to-impact is a red test) |
| P4-2 | Closed: D1 files add `assemble/rows.py` and `tests/test_loader_unit.py`; the parity test (`test_loader_unit.py:103-104`) and the live zero-delta check are in the done-condition; "One writer" lists `rows.py` with D1; `delta.py` is not in the assembly set (`snapshot.py:30-52`) |
| P4-3 | Closed: new-versus-existing rule stated per section against the base graph; `changed` dropped (a repointed endpoint is `removed`); D2 plants one pre-existing item per section with a mutant. New gap from it: P5-1 |
| P4-4 | Closed: schema file, `parse_request`, the V21 section refactor, the five checks and the named negative controls are in D2 |
| P4-5 | Closed in scope by the decision (log 841); D4b added. Open points: P5-2 |
| P4-6 | Closed: D3 names the five test files and a `security`/`root-cause` control; hashes stated as computed |
| P4-7 | Closed: §3.4 states patch versus `--head` |
| P4-8 | Closed: D4a takes `BASE` once, has the index checksum and `git status` checks with a named mutant, the UTF-8 and size refusals; D4 owner `cobb` has a grep check |
| P4-9 | Closed |

### Revisions against each other

- **Files and one-writer list.** D1 (`overlay.py`, `loader.py`, `rows.py`, `ddl_v1.cypher`), D2 (`answer.py`, schema, `common.py`,
  `engine/review.py`), D3 (front, MCP, CLI, render), D4a (new script and test), D4b (`sandbox/ac8/`) share no file out of order. The
  list still names D3 as a writer of `answer.py` and of the schema; D3 edits neither (nit: drop it).
- **Decision log versus §5.** AC-11 row (346) and AC-8 row (347) match log 840-841. D5's row (318) matches. Section 1's row D (line 20) still reads
  "AC-11 (review), AC-8 re-run" with no narrowing: P5-3.
- **Preview build entry, confirmed in code (the architect did not).** `Client.preview_create` calls `overlay_mod.build_preview`
  (`common.py:829`) with no `steps`; `build_preview(steps: Steps = Steps())` (`overlay.py:192`) passes it to `_build_side` and
  `pipeline.assemble`, which calls `steps.build_units` (`pipeline.py:146`); `Steps.build_units` defaults to `ccg.build.build_units`
  (`pipeline.py:22,116`). `refresh.py:579` builds its own `Steps` and is not on the preview path. The harness witness calls the same
  `ccg.build.build_units` (`build_witness.py:45,65`). So the pin is real, but a test that patches `ccg.build.build_units` by name does
  not reach it: `Steps` binds the function at class definition.

### New findings

**P5-1 (major). The review's recipe is not stated (FR-19).** Every answer lists the queries it ran (`recipe.queries`), and a
`raw_query` must reproduce it. A review reads the delta nodes, the base graph's impact and test map (§3.4 "both sides"), and
`merge_answers` merges only walk docs (it refuses a `testMap`). Nothing says how `testImpact` (head, base and the new/existing
split), `brokenContracts` and `configWiring` enter `recipe.queries` or what V22 asserts of it.
**Done when:** D2's done-condition says the review's `recipe.queries` contains the delta read and both sides' test-map reads, and a
mutant that drops the delta read, or the base test-map read, turns V22 or a recipe-replay test red; §3.4 names how the section's
facts are produced from the two graphs (which side's `testMap` is `testImpact`, which feeds `existing`).

**P5-2 (major). D4b's done-condition leaves the two hard parts open.** (a) `ask --overlay` records a use: `_reader` calls
`self._previews.touch(...)` (`common.py:532`), which returns `False` (then `preview-expired`) without an entry in the work root's
preview state. The component containers are `--read-only` with only `/tmp` as tmpfs (`run.sh:355-357`), so a record written by a
host `provision.py` is not in the container unless a work root is mounted or written with `docker exec`; the row says "a preview
record" and not where. (b) The pin test is described by purpose only; as written it can be satisfied by a name check that never
fails.
**Done when:** D4b says where the record lives (a mounted work root, or the exec that writes it into `CCG_WORK_ROOT` on `/tmp`) and
that `ask --overlay` over it answers (a deleted record gives `preview-expired`, the control). The pin test asserts
`Steps().build_units is ccg.build.build_units`, that `build_preview`'s default `steps` is `Steps()`, and runs `build_preview`
with the stub `build` harness of `tests/test_overlay_preview.py` and a `Steps` whose `build_units` records the call; the mutant
is `Steps.build_units` set to a wrapper or `build_preview` given another default.

**P5-3 (minor). Section 1 and the deferred table.** Row D (line 20) should read "AC-11 (review by structured request)" and
"AC-8 re-run (model route, read paths)". The deferred table has no row for the two carries to P5 (the front's branch/base/head/overlay
input; a witnessed preview build with its security review), which are narrowings the table exists to list. Add both, owner P5, one
home each, citing log 840-841.

**P5-4 (minor). D3's parser word `review`.** A bare `review` or `range a..b` word in a parser must not capture a question that
merely contains the word (a symbol `review_handler`, "the review of X"). Add one planted near-miss to D3's tests, answered as
impact.

### Open questions

None for the stakeholder. P5-1's choice of side for `testImpact` is the architect's.

## Pass 6 (2026-12-19)

**Verdict: needs changes.** No blockers; 2 majors (P6-1, P6-2) and 1 minor (P6-3), all in the new text. The stopping
condition of Pass 5 is met in form (D2 names the recipe check and a mutant; D4b names the record's place and the pin's assertions) but
not in substance: the recipe mutant cannot turn red as written and one name is refused by the schema. **Stopping condition for
Pass 7:** the three edits below, each checkable by one run: the name matches the schema pattern, the base-read mutant fails, D4b's
container run sets `CCG_WORK_ROOT` to an existing 0700 directory.

**Scope.** The plan's changes since Pass 5 against `ccg/answer.py` (`merge_answers`, Recipe schema), `ccg/schemas/answer-v1.schema.json`,
`clients/common.py:206-218`, `sandbox/ac8/run.sh`. Read only; one regex run. Growth-stops: the new text is the recipe sentence, the
D4b cell and two table rows; no restated history.

CPG: considered, not relevant — read directly; no graph was queried.

### Earlier items

| ID | Disposition |
|---|---|
| P5-1 | Addressed in form: four named reads, V22, a replay test and a mutant. Does not hold: P6-1, P6-2 |
| P5-2 | Addressed in form: record under `CCG_WORK_ROOT` on `/tmp` written by `docker exec`, `preview-expired` control, the pin test's two assertions plus the recording-`Steps` run and two mutants (I recheck against `pipeline.py:22,116`, `overlay.py:192`: the assertions are true now and fail on the named mutants). Missing the work-root variable: P6-3 |
| P5-3 | Fixed: row D reads "review by the structured request" and "model route and read paths"; the deferred table has both P5 rows citing the log and the security review |
| P5-4 | Fixed: D3's done-condition has the `review_handler` and "the review of x.py" near-miss answered as impact |

### New findings

**P6-1 (major). The delta read's name is refused by the schema.** `recipe.queries[].name` must match `^[a-z_]+(:[A-Za-z]+)?$`
(Recipe schema); `review-delta` has a hyphen. Run: the pattern rejects `review-delta` and accepts `review_delta`. D2's V22 and replay
would fail on the first valid document. **Done when:** the name is `review_delta` (or the plan lists a pattern change under "Schema 1.4
adds exactly").

**P6-2 (major). The base test-map mutant cannot go red.** A query record is `{name, cypher}` only; it names no graph. The head and the
base `build_test_answer` run the same reads, so the same names and text, and `recipe.queries` is "the union by name" (as in
`merge_answers`): the base side's reads collapse into the head's. V22 "the head and base test-map read names are present" is therefore
satisfied by the head alone, so dropping the base read leaves V22 green; and a replay has no per-query graph to run a query on, so it cannot
tell the sides apart either. This is a check that cannot fail (root `REVIEW.md`).
**Done when:** `review.py` names the base side's reads distinctly (a `base_` prefix fits the pattern, e.g. `base_callers`, and V22 requires every
head test-map read to have its `base_` twin), the replay runs `base_*` on `recipe.baseOverlay` and the rest on `recipe.overlay`, and the
mutant "drop the base test-map read" is red at V22. State the rule in §3.4's recipe sentence.

**P6-3 (minor). D4b's record needs a work-root variable and a mode.** `ask` takes its work root from `CCG_WORK_ROOT`, default
`cpg/.ccg-work` (`common.py:206`); the component run (`run.sh:355-359`) sets no such variable and the default is under the
read-only `/srv/repo/cpg`. A root not named `.ccg-work` must already exist as a real directory of mode 0700 owned by the caller
(`common.py:218`). **Done when:** D4b says the component containers get `-e CCG_WORK_ROOT=/tmp/.ccg-work` (a name the client creates private)
or an existing 0700 directory made by the same `docker exec`, and that the exec runs before the measured window (the harness's own action,
not the product's), with the record written by the preview store's own API, not a hand-built file.

### Checked and fine

The "four reads" against D2's files (`engine/review.py`, `answer.py`, schema, `common.py`) and the one-writer list: no overlap, D2 owns
all four; D4b touches only `sandbox/ac8/` and one test, after D3. The `docker exec` record fits the read-only model: `/tmp` is the writable
tmpfs and `touch` writes only the preview state there. The decision-log rows (log 840-841), §5 rows 346-347, section 1 row D and D5 agree.

## Pass 7 (2026-12-19)

**Verdict: approve with suggestions.** No blockers or majors open. The Pass 6 stopping condition holds on all three points; one minor
(P7-1) below. Part D may go to implementation.

**Scope.** The plan's changes since Pass 6 (§3.4 recipe sentence, D2, D4b, deferred rows, D5) against the Recipe schema, `ccg/previews.py`
and the preview security review's verdict. Read only; one regex run. Growth-stops: the additions replace the Pass 6 gaps and add two
deferred rows citing the security review; no restated history.

CPG: considered, not relevant — read directly; no graph was queried.

### Earlier items

| ID | Disposition |
|---|---|
| P6-1 | Fixed: the name is `review_delta` in §3.4 and D2; the schema pattern `^[a-z_]+(:[A-Za-z]+)?$` accepts it (run) |
| P6-2 | Fixed: base reads carry a `base_` prefix (matches the pattern), V22 requires each head test-map read's twin and `review_delta`, the replay runs `base_*` on `baseOverlay` and the rest on `overlay`; the two mutants (no rename, dropped base reads) now change the name set V22 checks, so they can fail. At implementation the V22 test must assert the twin set computed from the head names, not read from the builder |
| P6-3 | Fixed: D4b creates a 0700 directory under `/tmp`, passes `-e CCG_WORK_ROOT=<dir>` (the `common.py:206-218` rule), writes the record by `docker exec` before the window |

### Checks asked for

- **`ccg.previews.Previews`** exists (`previews.py:88`) with the methods a record needs: `begin` (146), `finish` (180), `register` (133),
  `touch` (247), `forget` (257). D4b names the class and no method; accept, but see P7-1.
- **Deferred rows and D5 against the security review.** Its verdict is "approve with suggestions" with F1 (no memory/CPU/disk limit) and F2
  (host-side parsing next to the credential) as majors; the stakeholder answer is "own work only, document the residual". The deferred table has an F1 row and an F2 row (owner P5, with the
  witnessed preview build) and D5 says "documented as known limits, not fixed, in P3"; both cite the review's finding IDs. They agree.

### New finding

**P7-1 (minor).** (a) D4b should say which `Previews` calls write the record (`begin` then `finish` with the planted overlay's id), since
`touch` returns `False` for any id without an entry, and the `preview-expired` control is the same `forget`. (b) The residual is documented
only in plan tables; the operator-facing text that tells someone to build a preview of a patch (D4's `teco.md` / `skills/cpg-analysis/SKILL.md` seam) should say
previews are for your own un-merged work, because an outside patch is the case F1 and F2 are majors for. **Done when:** D4b's cell names the two calls and D4's
done-condition's grep check includes that sentence in the skill.

## Pass 8 (2026-12-19)

**Verdict: needs changes.** No blockers; 2 majors (P8-1, P8-2), 2 minors. The D1 review's F4 is correctly moved off the delta, but
the replacement reads would return no `stillWired` row for the very case the plan plants, and the key hand-off between the graphs uses a
helper that does not exist. **Stopping condition for Pass 9:** (a) a D2 test builds the planted endpoint removal through the real
`link()` and `build_rows` (a Compose entry stays in head) and asserts the row `stillWired: true`; a hand-written `rows` fixture does
not count; (b) every query in `recipe.queries` passes `assert_read_only` and is run by `CypherReader.read` from `QUERIES`; its parameters, not
literals, carry the keys.

**Scope.** §3.4 (Broken contracts and Config wiring bullets, the recipe sentence) and row D2, against `ccg/delta.py`,
`ccg/assemble/rows.py:1060-1115`, `ccg/linker/link.py`, `ccg/engine/reader.py`, `ccg/answer.py` and the D1 review. Read only; no run.
Growth-stops: +628/-25 words, nearly all the F4 design (new scope); two points in P8-4.

CPG: considered, not relevant — read directly; no graph was queried.

### Earlier items

| ID | Disposition |
|---|---|
| P7-1 | Not touched by this revision; still open as written in Pass 7 (minor) |
| D1 review F1-F3, F5 | Folded: "Broken contracts" bullet states the D1 collapse and the zero-row base query (F2, F3). F1 (no test feeds real assembler output) is not answered: it is P8-1's control |
| D1 review F4 | Moved off the delta, correctly (consumers are `CallSite` only, `delta.py:_CONSUMER_GROUPS`); the replacement does not work: P8-1 |

### New findings

**P8-1 (major). `review_wiring_head` finds nothing for a removed provider.** The plan's own premise is that a config entry reaches a
point through `(Link)-[:BOUND_BY]->(ConfigEntry)` and `(Link)-[:ON]->(ContractPoint)`, "a link that goes with its provider". It does: `link()`
runs `_add` only for a (consumer, candidate provider) pair or an `unmapped` binding (`link.py:366-374`); a consumer whose key matches no provider
gets no `Link`, and `BOUND_BY` is evidence on a link (`rows.py:1111`). `ON` takes the **provider's** key (`link.py` docstring "Keys"). So in `head`
no link is `ON` a removed point (a head provider of it would make it not removed), and part (a), "head entries bound through a Link ON a point whose
`(kind, key)` is a removed one", returns zero rows. The remaining class of part (a), "bound through a link with no `TO`", is an
`unmapped`/never-built-unit link, not a removal. The D2 case "endpoint with a bound config entry that stays in head -> `stillWired: true`" passes
only on hand-built rows; with the real linker it is empty, which is F4 again.
**Done when:** `stillWired` is derived from the entry itself: `base_review_wiring` lists the base entries wired to each removed key (that half is
sound: base has the provider and the link), and a head read answers, by `(repoId, path, keyPath)`, whether each such entry is still a head
`ConfigEntry` (a `$entries` parameter). The head-link rule for `existing` is restated as what the linker can emit (an unmapped link) or dropped.
D2's wiring done-condition is the stopping condition (a).

**P8-2 (major). The embedded-literal helper does not exist, and the engine refuses literals.** The plan embeds the key list
"as escaped literals (the helper the other recipe reads use)". No such helper is in `ccg/` (searched `engine/`, `answer.py`, `tests_map.py`): every
recipe read is a named text in `reader.QUERIES` with `$params`, recorded without values (`reader._once` stores `text`). `assert_read_only` runs on
each text and rejects a double quote and any string literal outside `ALLOWED_LITERALS` (`confirmed`, `resolved-call`, `intra-flow`) (`reader.py:176-198`),
and `CypherReader.read` accepts only a name in `QUERIES`. A key list built from the head result cannot be embedded without a new exemption in
the read-only guard, which is the safety control (a key with a quote is the injection case). `raw_query` takes text only (`common.py:942`,
`ro_query(cypher, None, ...)`), so a replay supplies values itself.
**Done when:** `base_review_wiring` and the head entry read take `$keys` and `$entries` (the pattern of `$ids`, `$pairs`), are added to `QUERIES`, and
the recipe holds their text with the parameter; the replay test runs `review_delta`, feeds its rows as `$keys`, and so on in order, each on
its graph. If a literal path is wanted instead, §3.4 names the guard change and its test (a key with `'`, `"`, `\` and a newline stays one string).

**P8-3 (minor). V22's twin rule and a reason code.** "every head test-map read and `base_review_wiring` has its `base_` twin or is one" is not
checkable as written: `review_wiring_head` has no `base_` twin and `base_review_wiring` has no head one. Say: V22 asserts the names `review_delta`,
`review_wiring_head`, `base_review_wiring`, each head test-map read's `base_` twin, and `baseOverlay`; a mutant dropping `base_review_wiring` is
added to D2's mutants (only the drops of `review_delta` and `review_wiring_head` are named). The wiring row's `reason` `entry-unwired` is not in
`registry/reasons.yaml` or the minted codes of `answer.py:39`; say where it is declared and which check rejects another value.

**P8-4 (minor, growth-stops). Restated and long.** The "Broken contracts" bullet restates `delta.py`'s docstring (the direct/dynamic collapse,
the fan-out); cite `ccg/delta.py` and keep only what D2 does with it. Row D2's done-condition cell is about 450 words; the wiring and recipe checks are
design and belong in §3.4, the cell naming each test and its mutant once.

## Pass 9 (2026-12-19)

**Verdict: approve with suggestions.** Both Pass 8 stopping conditions are in D2's done-condition and the Pass 8 majors are closed. No blocker, no
major; two minors and one question. The fixes agree with each other (files, one-writer list: `reader.py` now lists D2; names in §3.4, V22 and D2).

**Scope.** §3.4 (recipe, Broken contracts, Config wiring), D2, D4, D4b and the one-writer line against `reader.py`, `linker/link.py`, `assemble/rows.py`,
`ids.py`, `reasons.yaml`. Read only; no store. Growth-stops: about +740/-160 on the uncommitted diff, nearly all the wiring design (new scope); D2's cell
is about 400 words again (design that §3.4 holds; name each test and mutant once).

CPG: considered, not relevant — read directly; no graph was queried.

### Earlier items

| ID | Disposition |
|---|---|
| P8-1 | Fixed: wiring read from base, `stillWired` from the entry itself; D2 (a) is the real `link()` + `build_rows` test with `stillWired: true` and a `false` control. Rechecked against `link.py:366-374` and `rows.py:1111` |
| P8-2 | Fixed: `$pairs` parameters, texts in `reader.QUERIES`, nothing embedded; D2 (b) says every query passes `assert_read_only` and runs by name through `CypherReader.read` |
| P8-3 | Fixed: V22 names the four reads; the reason is the base link's registry code (`key-match` and `binding-confirmed` are valid `on: Link` in `reasons.yaml`), none minted |
| P8-4 | Partly: Broken contracts bullet now cites `delta.py`; D2's cell still long |
| P7-1 | Fixed in D4 (grep of the own-work sentence) and D4b (`begin` then `finish`; `touch` is `False` without an entry) |

### Checks asked for

- **Dropping `existing` from `configWiring` is sound against the real linker.** A head link for a removed key does not exist (no provider, so no `Link`;
  only an unmapped binding gives a providerless link, and that is a never-built target, not a removal). Nothing in the requirements text for the
  config element (FR-13) asks for one; AC-13's planted pre-existing issue is met by another section. It narrows nothing by itself: see P9-2.
- **`_mask_key_path` and identity.** `entryId = tuple_id(["configEntry", repoId, path, rawKeyPath])` (`ids.py:133`): independent of the value and
  stable across base and head, while the stored `keyPath` is masked (`rows.py:318`), so two entries differing only in a screen-failing segment
  share `(repoId, path, keyPath)`. See P9-1.

### New findings

**P9-1 (minor). Match the head entry by `entryId`, and prove the Cypher live.** (i) `review_wiring_head` takes `(path, keyPath)` pairs; the masked
`keyPath` can collide, giving a false `stillWired: true`, while the exact identity is already returned by the base read. Pass the base `entryId`s as
`$ids` (the form of `bound_of_link`) and test a collision plant. (ii) The architect's unverified `UNWIND $pairs AS q MATCH (...{kind: q[0], key: q[1]})`:
the only precedent is `lifted_of` (`reader.py:129`), which puts `q[0]` in the map and `q[1]` in `WHERE`. Use that form. (iii) D2 (b)'s "rows equal the
section's facts" can pass offline on a fake client, and `assert_read_only` proves nothing about Cypher semantics: state that the replay runs on a
throwaway store (`@pytest.mark.live`, `CCG_REQUIRE_LIVE`) at least once before D2 closes.

**P9-2 (minor). What `existing` holds.** §3.4 still says a consumer of a key with no provider in `base` is `existing` (Broken contracts), but
`review_delta` excludes such points by construction (`delta.py`) and no read produces them; D2 plants a pre-existing item only "per code and test
section", and the code section's pre-existing problem is undefined. **Done when:** §3.4 says `existing` holds the test-impact items only (an impacted
function no test reached in `base`), drops the Broken-contracts sentence, and D2 plants exactly that. Also add the mutant "drop
`base_review_wiring_writes`" (the env-key case; only `_bound` is named).

### Question for the caller

If `existing` is test impact only (P9-2), AC-13's "a planted pre-existing issue ... appears under show existing" is met by an untested impacted
function. Confirm that reading is recorded in the requirements decision log; it narrows nothing the stakeholder decided, but it is the whole of what "pre-existing"
means in P3.
