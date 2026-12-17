# Review: connected code graph P3 plan

> **Status:** active · **Owner:** `analyst` · **Tracks:** C-1001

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
