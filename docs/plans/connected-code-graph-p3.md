# Connected code graph P3: data, tests, change, review

> **Status:** archived · **Owner:** `architect` · **Tracks:** C-1001 (`docs/requirements/connected-code-graph.md`) · **Version:** 3 · **Reviews:** `docs/reviews/connected-code-graph-p3.md` · **Extended by:** `docs/plans/connected-code-graph-p3-test-map-rework.md`

_Revision 2026-12-17 (v3): revised after review Pass 2._

Scope source: the P3 row of `docs/plans/connected-code-graph.md` §4 (the proposal). Sections cited as
"proposal §n" are that file's, "graph note §n" is `docs/plans/connected-code-graph-graph.md`.

## 1. Goal and scope

**Goal.** Add to the delivered impact engine: code to data links, a view of an un-merged change, a
test map, and a review answer. Four increments, each usable alone and each a stopping point.

| Order | Increment | Usable result | ACs at its exit |
|---|---|---|---|
| A | Code to data | "Who reads or writes this label or table?", and a rename of one is listed | AC-3, AC-6 (runtime-built query), AC-5 data stratum (closed only at 75 items or more) |
| B | Change and preview | Impact of a diff, patch, commit range or branch, including other repositories | AC-19, AC-17 (branch), AC-9a |
| C | Test map | Untested code, tests a change reaches, ranked untested functions | AC-14 (stays open for the parts deferred below), AC-11 (test map) |
| D | Review | One review answer at the `teco` analyst gate; test map at QA dispatch | AC-13 (P3 kinds, no security, no shell or TS env), AC-10 (review, QA), AC-11 (review by the structured request), AC-8 re-run (model route and read paths) |

**Why this order.** A closes an AC by itself, needs no new store mechanics, has the largest
evaluation supply (§2.3), and D's table/label contract kind needs it. C's change input is B's. D's
broken contract is a base-to-preview difference.

**Out of scope (deferred).**

| Deferred | Left open | Owned by |
|---|---|---|
| NoSQL/cache packs | FR-3 (NoSQL, caches); AC-7 and AC-5's OpenTelemetry strata, which the proposal expected to use P3 packs | P2 |
| SQL column-level links, migration ordering | FR-3 "columns, migrations" | P2 |
| lcov and Cobertura import, TS per-test runtime | AC-14 runtime half outside Python; a supplied lcov or Cobertura file is refused and the answer says `coverage-format-unsupported` | P2, whose gate re-checks AC-14 |
| Security relevance in the risk score | That factor of AC-14's score is zero; the answer says so | P5, whose gate re-checks AC-14's security factor |
| Env reads and writes in shell and TS | Config-value shared state for them; for a changed env variable, the FR-13 and AC-13 config element lists Compose, env-file, Dockerfile and `.mcp.json` entries and Python reads, not shell exports, start scripts or TS reads | P2, whose gate re-checks AC-13's config element |
| PR adapter | The optional part of FR-17 | P2 |
| Kafka second-author hedge (K4) | A pack-format flaw is found only at P2 | P2 (AC-23) |
| Security findings, verdicts, access control | As in the proposal | P4, P5 |
| Plain-language review input | The front names no branch, base, head or overlay, so AC-11's review row is met by the structured request (`docs/requirements/connected-code-graph.md` decision log) | P5 |
| Preview sandbox limits (F1) | The sandbox has no memory, CPU, tmpfs or output-disk limit; documented as a known limit: P3 previews are built from the operator's own un-merged work (stakeholder decision; `docs/reviews/connected-code-graph-p3-preview-security.md` F1) | P5, with the witnessed preview build |
| Host-side parsers of a patch (F2) | Shell, config and markdown units are parsed in the process holding the store credential; documented as a known limit under the same decision (`docs/reviews/connected-code-graph-p3-preview-security.md` F2) | P5, with the witnessed preview build |
| Witnessed preview build | AC-8 is not re-witnessed for a preview build; it is carried with the preview-build security review `docs/reviews/connected-code-graph-p3-preview-security.md` (verdict approve with suggestions), whose recommended `build_witness.py --preview` mode it should use | P5 |

## 2. Context and findings

CPG: considered, not relevant — the change lands in `cpg/ccg` and `cpg/extractors`, read directly; no store was queried (off limits for this unit).

### 2.1 What the code does today (read, not run)

- **Packs cannot emit data facts.** `cpg/ccg/packrt/run.py:_EDGES` holds only `provides` and
  `consumes`; a `reads`, `writes` or `test` emission raises `UnsupportedSubject`, as does `embedded`.
  The pack format declares them. It has no emission for a schema entry.
- **The walk ignores data.** `ccg/engine/bfs.py:ROWS` has no `READS`, `WRITES`, `DEFINED_BY` or `RAN`
  row. The directions are designed (graph note §6.2).
- **Assembly drops test and schema facts.** The bundle schema defines `testMarker`, `schemaEntry` and
  `fieldAccess`; `ccg/assemble/rows.py` loads none. Symbols carry `complexity`, `lastChangedAt` and
  `ownedRegions`, not a change count.
- **Query text.** `packrt/extract.py:value_alternatives` folds concatenation and templates.
  `extractors/joern/extract.sc:ex` turns a method call such as `.format()` into unknown and cuts
  trees at depth 6. Of 124 `query`/`ro_query` calls in `falkor-chat/.../repository.py`, 105 pass a
  plain literal, 6 a class attribute, 6 a `.format()` call, 3 a concatenation, 3 an f-string, 1 a
  local. What survives export is **unverified**; step A1 measures it.
- **Shell and dynamic access.** Scripts under `falkor-chat/scripts/`, `skills/joern-cpg/scripts/` and
  `claude/teco/hooks/` run Cypher through `redis-cli` or wrappers. `embedding_migration.py` builds
  every label it queries at run time and names none literally.
- **Tests.** Python test files are ordinary source in the bundles. TS tests are not mapped:
  `jssrc2cpg` ignores `*.test.*`, `*.spec.*`, `__tests__`, `e2e` (`extractors/joern/skipped.py`,
  `ccg/units.py:is_test_path`).
- **Change and preview.** `ccg/gitsafe.py` runs only read-only subcommands (no `clone`, `apply`,
  `commit`). `refresh` builds each repository at its `HEAD`. `ccg/sysname.py:overlay_key`, the ACL
  patterns for `ccg_<s>__ov_*` and `Policy.preview_cap` exist; nothing builds a preview. The engine
  role may only `ro_query`, `explain`, `info` (`ccg/store/acl_users.txt`).
- **Surfaces.** A request is `{useCase: impact|depends-on, anchor}`. The model interpreter already
  names `code-review` and `test-coverage`; `front/draft.py` lists both as unbuilt. Diffs raise
  `NotBuiltAsk`. The answer schema is 1.2; its rule V19 forbids a `DEFINED_BY` hop.

### 2.2 Constraints

- Facts are computed at assembly; queries only traverse (proposal §3.1).
- The system never runs the repository's tests. Coverage files are inputs.
- Cost: **one** specialist note, no other sub-specifications; **one** `analyst` review per increment
  (plus one for the `-ml` note), run **before** its gate; no second round unless the verdict is
  "needs changes".

### 2.3 Evaluation supply (counted)

`git ls-files` at HEAD `261d1eaf`, without `deprecated/`, `cpg/`, `docs/` directories and tests.
Upper bounds from text matching, not engine output.

| Supply | Count | How counted | Verdict |
|---|---|---|---|
| Cypher labels / relationship types | 35 / 34 | Python `ast`: literals holding `MATCH|MERGE|CREATE` and a label pattern | enough |
| (name, enclosing function) pairs | 220 + 141 = 361 | same; a module-level literal counts once per file | enough |
| Names used by 3 or more functions | 22 labels, 23 types | same | enough for a split by name |
| Concentration | 306 of 361 in `falkor-chat`; 293 in `repository.py` | same | weak generality |
| Names in more than one component | 10 labels, 6 types | same; some are different graphs sharing a name | thin |
| Interpolated-label sites in Python literals | 5 `falkor-chat`, 3 `coordination-graph`, 2 `skills` | `:{}` in an f-string | enough with fixtures |
| SQL | 2 tables (7 and 4 functions), one component | statement regex | **too thin** |
| NoSQL / cache | 0 Redis key operations; 1 `localStorage` wrapper | `git grep` | **none** |
| Env-name shared state | 66 names read; 30 also set in wiring files; 39 (name, reading file) pairs | regex both sides | fixtures and dev only |
| Tests | about 7,900 `def test_`; 28 TS test files in `salesperson/` | `git grep`, tests included | enough |
| Per-test runtime data | none; coverage tooling in 0 of 7 venvs | site-packages | produced by C4 |

## 3. Design

### 3.1 Data (increment A)

- **Facts.** `PackFacts` gains `accesses`. The runtime evaluates `reads`, `writes` and `embedded`;
  `embedded` sends the argument's string alternatives to a new `ccg/embedded.py:parse(text,
  language)`, which returns `(kind, key, "reads"|"writes"|"defines")` triples, or `unparsed`. Keys:
  `label:<Name>`, `rel:<TYPE>`, `table:<name>`, contract kind `data_entity`. A tokenizer over
  clauses, not a grammar. An unreadable argument of `reads`, `writes` or `embedded` is a keyless
  fact on an unresolved point, never `drop` (today `packrt/run.py:_default_mode` drops it).
- **Verbs.** `CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `INSERT`, `UPDATE` write; other clauses
  read; both for one name give both edges. `CREATE INDEX` and `CREATE TABLE` define. A literal
  holding no query clause is ignored.
- **Query text.** Class-level constants and `"...".format()` (as a template) resolve like other
  strings. An interpolation in a value position leaves a site readable; only an unknown text, or an
  unknown label, type or table name, makes it unreadable.
- **Shell.** A shell pack matches any command with the argument `GRAPH.QUERY`, `GRAPH.RO_QUERY` or
  `GRAPH.PROFILE`, whatever the command word (`redis-cli`, `$R`, `"${RCLI[@]}"`) and also as a
  parameter default (`"${2:-GRAPH.QUERY}"`), and, by role lifting extended to an `embedded`
  argument (`packrt/lift.py`), the wrappers around it. `extractors/shell/extract.py` reads a Python
  heredoc with `ast` and emits each `query`/`ro_query` call as such a site.
- **Doubt: no query site disappears.** A site whose text or name cannot be read is attached to one
  contract point, `data:unresolved`, by `READS` or `WRITES` where the verb is known (`ro_query`
  reads) and by both where it is not. These sites are listed `possible`, `runtime-built`, in the
  existing folded `runtime-built-access` group:
  - a label, relationship or table answer lists all of them;
  - impact from code: a walk that reaches any `data_entity` point by a write also lists the
    unresolved readers; a walk that reaches `data:unresolved` by a write lists the readers of
    every `data_entity` point, its own included;
  - depends-on mirrors both: any reader also reaches the unresolved writers, and an unresolved
    reader reaches the writers of every point;
  - **one unreadable query per chain.** A chain that has passed through `data:unresolved` never
    passes through it again (in impact, no write into it is followed; in depends-on, no read from
    it). Calls and readable data hops continue under the depth bound. The mark is part of the walk
    state, so a function also reached another way is expanded in full. An answer that lists an
    unresolved site says that a chain through two unreadable queries is not followed.

  This replaces graph note §6.4's same-file rule, which drops a file that names nothing and a
  second label in a mixed file.
- **Schema.** A `defines` fact from a query site, and `schemaEntry` records that
  `extractors/config/` emits for `.sql` files (`ccg/units.py` must classify them), give
  `ContractPoint -DEFINED_BY-> SchemaEntry`. No pack-format change.
- **Env values.** Compose `environment`, env files, Dockerfile `ENV` and `.mcp.json` `env` entries
  `WRITES` `env:<NAME>`; Python `os.environ`/`os.getenv` `READS` it. Names only, never values.
  A read through a helper (`_env_int("X", 1)`) is lifted to the helper's callers by a pack lifting
  (`lift.py:lift_role`, role `env_var`). Subscript reads (`os.environ["X"]`) are operator calls,
  which `extract.sc` does not emit as call sites: it must. A name still unreadable is `READS` on one
  `env:unresolved` point, listed `possible` in every env answer and, for depends-on, reaching every
  env writer.
- **One name space.** A key carries no store identity (the graph name is chosen at run time), so one
  label in two graphs is one contract point. This over-lists; the gate measures it.
- **Walk.** Rows per graph note §6.2: the contract column lists readers and writers; from a writer,
  reach goes to readers, never to other writers; depends-on goes reader to point to writers. The
  unresolved hops above are rows of the same table.
  Algorithm `1.5`; answer schema 1.3; V19 releases `DEFINED_BY`. Schema numbers here and in §3.5
  assume A lands before B; each change takes the next free number.
- **Plain language.** `front/parsers.py` accepts `label X`, `relationship X`, `table x`, `env X`.

### 3.2 Change and preview (increment B)

- **Change input.** Anchor `{"kind": "change", "repo", "base", "head"}` or `{..., "patch"}`; a branch
  is `base = merge-base`. Anchors are the symbols whose `ownedRegions` meet changed lines. A changed
  line owned by no mapped symbol is listed as "not mapped".
- **The base must be what was built.** A unit matches a commit when its bundle's `builtTree` equals
  the unit's tree there (a commit that does not touch the unit changes nothing).
- **Without preview (B1, no git write):** walk the old side on the live snapshot. If a changed unit
  does not match `base` (for a patch: its context lines differ from the built blobs), refuse with
  `base-not-built`, naming refresh or preview. Deleted symbols are walked. Added files and symbols are
  listed as "new, not analysed without a preview"; lines added inside a symbol anchor that symbol.
- **With preview (B3, B4):** assemble `head` in full and `base` in full; each unit's bundle is reused
  only if it matches that side's commit, otherwise built. Changed lines map to old regions in `base`
  and new regions in `head`. Load `head` into `ccg_<s>__ov_<id>` (id from both trees).
- **Patch to commit (new `ccg/gitscratch.py`, the only git write path).** Copy the source
  repository's `objects`, packs and refs as **files** into a fresh bare repository that has only our
  configuration; then `read-tree base`, `apply --cached`, `write-tree`, `commit-tree` with a private
  index and a fixed identity, under `gitsafe`'s environment and `-c` hardening. No checkout, so no
  filter or hook runs; the source's config is never copied; alternates, symlinks in the object
  store and a `.git` file are refused as in `gitsafe`; `gitsafe.READ_ONLY` is unchanged. Tests: a
  hostile source (hooks, filter attributes, `core.fsmonitor`) runs nothing and stays byte-identical; a
  patch that does not apply, or names a path outside the tree, is a typed error. Reviewed by
  `analyst` and `security-expert`.
- **Entry point.** `ccg preview create --change ...` and `ccg preview drop`, and an MCP `preview`
  tool. The client process rebuilds with the build credential, as `refresh` does. An ask selects the
  preview by `overlay: <id>`; a change ask without it takes the B1 path and says no preview was used.
  `raw_query` takes the same `overlay` id (`sysname.overlay_key`; the raw ACL role already covers
  these keys) and reads the live key without it. A preview answer's recipe names the id (FR-19).
- **Lifecycle.** The engine cannot write, so the client records each preview's last use in a state
  file under the work root and retires the oldest idle one beyond `preview_cap`. `EXPIRE` is set at
  creation and not renewed (a narrowing of proposal §3.9); an expired id is a typed error.
- **Shared assembly.** `ccg/pipeline.py:assemble_and_load` is extracted from `refresh._run`.
- **Stamp** gains `overlay: {id, baseSnapshotId, changedUnits, builtAt}`.
- **Triggers.** `ccg refresh` plus `--if-stale <commits>` and `--trigger
  schedule|ci|staleness|demand`, recorded in the report. A cron line and a CI script; no daemon.

### 3.3 Test map (increment C)

- **Test symbols.** A test-framework pack (pytest; vitest/playwright; shell `test*.sh` by path) emits
  `test`, giving label `Test` and `testKind`: `e2e` by path or framework; else `integration` by a
  marker or when static reach crosses a `Link`; else `unit`.
- **Pytest fixtures** are wired by parameter name: assembly adds `CALLS_NAME` from a test or fixture
  to the same-named fixture in scope.
- **TS tests.** The staging copy renames test files and directories to names the frontend accepts and
  maps paths back before anything enters the bundle. Every function symbol of a TS test file is
  `Test` (a vitest body is an anonymous callback).
- **Tests-for-a-change** = reverse reach from the changed symbols **without the default depth bound**
  (bounded by `LEVEL_GUARD`), filtered to `Test`, union the tests with a `RAN` edge to them; each
  marked `static`, `runtime` or `both`; reach only through `possible` hops is `possible`.
- **Runtime importer** `cpg/importers/coveragepy/`: coverage.py JSON with `show_contexts` plus a
  sidecar `{repoId, commit, collectedAt, tool}`; manifest key `coverage`. Lines map to symbols by
  `ownedRegions`, contexts to tests; `Test -RAN {runId}-> Symbol`, node `CoverageRun`. A run whose
  commit differs from the unit's built commit is `stale`: listed, never merged. In this monorepo any
  commit makes a run stale, so coverage is produced at the commit that is then refreshed.
- **Aggregates:** `coverageState`, static/runtime disagreements, and the untested-function risk score
  of `docs/plans/connected-code-graph-ml.md` §8.4 with each factor shown. The change count is the
  number of distinct in-window commits among the symbol's blamed lines (a lower bound), a new optional
  symbol field.

### 3.4 Review (increment D)

- **Input.** A preview of the change (`ccg.overlay.build_preview`, `Client._ask_change_on_preview`; shipped in B) is the review's only input. A `change` anchor with `overlay` is a structured request; a plain-language review has no route to a change or a preview (the front reads the live graph only), so a free-text or parser-word review request returns a typed `not-built` answer whose message points to `preview create` and the structured request (`ask` with a `change` anchor and `--overlay`). The structured request's review is saved as Markdown. AC-11 is met for the review use case by that structured request, not by a plain-language question; the branch, base, head and overlay input for the front is carried to P5.
- `ccg/delta.py` is a pure function of the preview's `base` and `head` rows (`PreviewResult.base.rows`, `.head.rows`). It emits one `removed` point per contract point that has a provider, writer or definer in `base`, none in `head`, and consumers or readers left in `head` (a repointed endpoint is the old key `removed`; no `changed` kind). For a table or label the unresolved readers are among the consumers, `possible`. Kinds: endpoint, MCP tool, table/label, env key. The preview build writes those points with their consumers into the **head overlay graph only**, as new node and edge groups in `ddl_v1.cypher`, `ccg/assemble/rows.py` and `store/loader.py` (the loader keeps closed copies of the node and edge tables, `_preflight` refuses a label outside them, and `tests/test_loader_unit.py` pins the copies equal and the edge-group count). `graph-dba` reviews the label and edge shape before code. `ccg.assemble.*` never imports `delta.py`.
- **New and existing, per section.** An item is `existing` exactly when the same problem holds in the base graph for the same matching key (`repoId`, `path`, `qname` for code; the key for a contract point); anything else is new, which includes worse. Both sides' graphs are read (`previews.base_id`). Broken contracts: a `removed` point is always new, and a base-dangling key is not in the delta, so this section has no `existing` group. Test impact: impacted code that no test reaches on `head` is `existing` when no test reached it on `base` either, new when a base test reached it or the code is new; the test map is built on both graphs (`tests_map.build_test_answer` per side). Config and wiring: an entry that was wired to a `removed` point in `base` is always new; the section has no `existing` group (see Config wiring). `existing` therefore holds test impact only. Security: out of P3, stated.
- `useCase: "review"` takes a `change` anchor with `overlay`. The answer is built from impact-question walks merged with `merge_answers(sides=True)` (one label across the walks), then relabelled: `useCase` `review`, `answerSchemaVersion` `"1.4"`. It carries impacted code (`items`, `groups`) and the top-level `review` section: `brokenContracts` each with its old consumers, `testImpact` (a `testMap` object), `configWiring` (rows of Config wiring), `securityNotAnalysed: true`, and `existing` only when the request sets `showExisting`. Schema 1.4 adds exactly: `"1.4"` in the version enum, `review` in the `useCase` enums, `showExisting` on `Request`, `review` at the root (each object is `additionalProperties: false`), and V22; `parse_request` accepts `showExisting`. V21 is refactored into a section check (a `testMap` object, an anchor list, the version) called by the test answers unchanged and by V22 for `testImpact`. R5 (V21 looser than the answer rules in three places) stays carried.
- **Review recipe (FR-19).** `merge_answers` refuses a `testMap` document (`answer.py`, "never merged"), so `engine/review.py` builds the review from four reads and assembles `recipe.queries` itself. (1) The impact walks, merged with `sides=True`: head first, so the recipe names `overlay` (head) and `baseOverlay` (base). (2) The head side's `tests_map.build_test_answer`: its `testMap` object is `testImpact`, and its recipe queries are added under their own names. (3) The base side's `build_test_answer`: not shown; it only decides `existing` (impacted code no base test reached). A query record is only `{name, cypher}` and names no graph, so each base read is renamed with a `base_` prefix (a query name must match `^[a-z_]+(:[A-Za-z]+)?$`, schema `answer-v1`), else it collapses into its head twin under the union by name. (4) The delta and wiring reads: `review_delta` on `overlay` (`MATCH (r:RemovedPoint)-[e:WAS_CONSUMED_BY]->(c:CallSite)`, with `r.dynamicOnly`; no parameter), which alone produces `brokenContracts`; and the wiring reads of Config wiring. Every recipe read is a named text in `reader.QUERIES` with `$params` (`reader.py`; `assert_read_only` rejects any string literal outside `ALLOWED_LITERALS`, so no value is ever embedded in a text; the recorded `recipe.queries` hold texts, not values). `engine/review.py` renames a base-graph read `base_<name>` when it records it, as for the test map. `recipe.queries` is the union by name of all the reads (V2: names unique), sorted as `answer.py` does. V22 asserts the names `review_delta`, `review_wiring_head`, `base_review_wiring_bound` and `base_review_wiring_writes`, the `base_` twin of the three test-map-only reads (`symbol_facts`, `ran_in`, `coverage_runs`) and of every base-side reverse-reach read (`calls_in`, `name_in`, `to_in`, `via_in`, `provides_out`: a finite list pinned by a test to the names `tests_map.py` reads, because they share names with the walk's reads and a union by name would collapse them), and that `baseOverlay` is set; the replay runs `base_*` queries on `baseOverlay` and the rest on `overlay`, in dependency order, each read with its parameters taken from the previous read's rows (Config wiring): `review_delta` -> `$pairs` of `(kind, key)` for the two `base_review_wiring_*` reads -> `$ids` of the entries for `review_wiring_head`.
- **Broken contracts.** One `brokenContracts` entry per `RemovedPoint`, `{kind, key, dynamicOnly, consumers}`, the consumers being its `WAS_CONSUMED_BY` edges as `ccg/delta.py` writes them (one per site and access; D2 does not dedupe) with `access`, `status`, `reason`, `unresolved`. A `dynamicOnly` point goes in its own group, every consumer `possible`. D2 verifies live that `MATCH (:RemovedPoint)` on a graph without the label (the base graph, a head with no removal) returns zero rows, and that the `raw_query` role (no label allow-list of its own) reads `RemovedPoint`: the recipe replay runs `review_delta` on both overlays.
- **Config wiring (F4 of `docs/reviews/connected-code-graph-p3-d1.md`).** The delta edges end at call sites, and the linker emits a `Link` only for a (consumer, candidate provider) pair or an unmapped binding (`link.py`), with `ON` carrying the provider's key and `BOUND_BY` as link evidence (`rows.py`); a removed point has no provider in head, so no head link is `ON` it and no head read through links finds its entries. `configWiring` is therefore read from base, and `stillWired` from the entry itself; D1's files are not reopened (a delta edge to `ConfigEntry` fails the same way for an entry removed with its provider). Three reads in `engine/review.py`, texts in `reader.QUERIES`, parameters `$pairs` or `$ids` (chunked by the reader): `review_wiring_bound` and `review_wiring_writes` on `baseOverlay`, given `(kind, key)` of each `review_delta` point, return the base entries wired to it (`(ContractPoint {kind, key})<-[:ON]-(Link)-[:BOUND_BY]->(ConfigEntry)` with the link's `status`, `reason`; `(ConfigEntry)-[:WRITES]->(ContractPoint)`), with the entry's `entryId`, `repoId`, `path`, `line`, `keyPath`; `review_wiring_head` on `overlay`, given `$ids` (the base entries' `entryId`), returns the head `ConfigEntry` ids present. An entry is `stillWired` when its `entryId` is returned: the id is `ids.config_entry_id(repoId, path, rawKeyPath)`, value-independent and unmasked, where the stored `keyPath` is masked and two entries could collide on it. The two base reads seek the point on its indexed `keyNorm` (equal to `key` for a contract point), `UNWIND $pairs AS q MATCH (cp:ContractPoint) WHERE cp.kind = q[0] AND cp.keyNorm = q[1]`, the bound read adding `WITH q, cp` so the planner starts at the point and not at a scan of every `ConfigEntry`. A row of `configWiring`: `{kind, key, entry {entryId, repoId, path, line, keyPath}, via (bound or writes), stillWired, dynamicOnly, status, reason}`; `status` and `reason` are the base link's (a registry code; a `writes` row `confirmed`, `key-match`), `possible` for a `dynamicOnly` point; no new reason code is minted. Every row is new (a removed point is always new); `stillWired: true` is the finding (a head entry still configured for a target the change removed), `false` the entry gone with the point. `configWiring` has no `existing` group: a base-dangling wiring entry would need a head link the linker does not emit for a removal.
- **Test map of a preview is in D.** AC-13 asks for tests that exercise an un-merged change and D4's QA seam passes a patch before it is committed. D2 lifts the `not-built` refusal in `Client.ask_change` for `tests-for-change` and `test-map` with `overlay`: head anchors on the head reader; a symbol the head lost is under `deleted`. Its runtime half is unavailable for a patch preview (the coverage run is stale on the patched repository, `docs/plans/connected-code-graph-p3-test-map-rework.md` §2.4) and follows the run's status for a `--head` preview, merged when a run is at that commit.
- **Routing.** `test-coverage` already aliases to `test-map` (`front/draft.py:USE_CASE_ALIASES`). D3 maps `code-review` and the parser words `review`, `review branch X` and `range a..b` to the typed `not-built` error with the pointer above (`front/parsers.py`, `front/__init__.py`), and widens the grammar enum (`grammar/interpret.json`, two places) with `tests-for-change`, `test-map` and `review`; `prompts/interpret.txt` stops calling code-review and test-coverage "not built yet" (root-cause and security stay). The prompt and grammar hashes are computed from the files (no literal pin), so the interpretation cache keys and AC-24's dev records (`promptHash`) go stale; free-prose accuracy stays with AC-24 and AC-11's gate uses a stub model.

### 3.5 Interfaces that change

| Interface | Change | Increment |
|---|---|---|
| Pack runtime, `PackFacts`, lifting | `reads`, `writes`, `embedded`, `test`; `accesses` | A, C |
| Walk | data rows (1.5). The tests column is not a walk column: `ccg/engine/tests_map.py:reverse_reach` is a reverse call-reach over call, name and link hops with no flow gate, bounded only by a level guard that errors | A, C |
| Answer schema | 1.3 (data hops; the optional top-level `testMap` document and the recipe algorithm id `tests-reach-v1`, additive and optional as B4's `recipe.overlay` was, so the label stays 1.3); 1.4 (the `review` use case and its top-level `review` section; the `change` anchor and the overlay stamp shipped under 1.3), owned by D2; only a `review` document carries the label 1.4 | A, B-D |
| Request | anchor kind `change` and `overlay` (shipped); `showExisting` and use case `review` (D2) | B-D |
| Bundle schema, manifest | symbol `changeCount`; `coverage` | C |
| Store | indexes for `SchemaEntry`, `Test`, `CoverageRun` | A, C |
| CLI, MCP | `preview`; `refresh --if-stale --trigger`; `raw_query` gains `overlay` | B |

Every walk or schema change leaves P1's live rows a version further behind; increments re-run the
fixture gates, not the P1 evaluation.

## 4. Steps

Test first where the owner is `tdd-engineer`; paths are under `cpg/`; done includes the offline suite
green (`cd cpg && .venv/bin/python -m pytest -q`). Live checks use a throwaway store and Joern from
`devops`, never ports 6379, 6390, 16390 or 16400. Each increment's exit also owes, by `teco`: a
`HISTORY.md` entry, `cpg/README.md` lines, and that increment's §1 deferred rows in
`docs/BACKLOG.md` with their phase and the AC re-check that phase's gate owes.

### 4.0 Before A

| Step | Owner | Inputs | Files / sub-steps | Done when | After |
|---|---|---|---|---|---|
| E1 method note | `data-scientist`, reviewed by `analyst` | §2.3, §5; eval protocol | `docs/plans/connected-code-graph-p3-ml.md`, at most 150 lines: item and hit rule, name split, key method and spot-check, the dev dry run before the held-out run (every listed item counts, folded or not; wrong-possible unless labelled real, by someone who wrote none of the code), AC-6 shapes, AC-14 planted set, truth sample and test-kind sample | review approves; answers to Q1-Q3 folded in; the go/no-go is stated: A6's scorer on E2's dev items, on the gate build, with zero dev misses, confirmed precision at least 0.95 and pooled wrong-possible at most 4 per real | Q1-Q3 |
| E2 data keys | isolated key writer named by E1, never an A builder | E1; a new frozen commit | split names; write held-out items in the custodian root; stakeholder spot-check (S36); commit dev items (`eval/dev/ac5-data.jsonl`) and a hash manifest | manifest committed; held-out unread by builders | E1 |

**No builder works on the proving repo's query sites before E2.** A2 is written from synthetic
strings only.

### 4.1 Increment A: code to data

| Step | Owner | Inputs | Files / sub-steps | Done when | After |
|---|---|---|---|---|---|
| A1 query text | `coder` | §3.1 | `extractors/joern/extract.sc`, `normalize/assemble_bundle.py`: class constants, `.format`, concatenation; if still short, read literals with Python `ast` there | golden tests per shape; at least 118 of the 124 `repository.py` calls give their text | E2 |
| A2 parser | `tdd-engineer` | §3.1 keys and verbs | `ccg/embedded.py` and tests | table tests incl. define, unparsed, interpolated, non-query literal | none |
| A3 Python facts | `tdd-engineer` | A1, A2 | `ccg/packrt/run.py`, `packs/graph-clients/pack.yaml`, `ccg/assemble/rows.py` (`READS`/`WRITES`, `data:unresolved`), `ccg/refresh.py:DEFAULT_PACKS`, `ccg/packrt/lift.py` | a `reads` emission yields its edge; every planted query site, incl. a dynamic-only file, is an edge or unresolved; a planted Python pass-through helper given a module-constant query lists its caller, `confirmed`, and not itself | A1, A2 |
| A4a shell and env reads | `tdd-engineer` | A3, §3.1 | `packs/graph-clients-shell/pack.yaml`, `packs/python-env/pack.yaml`, `ccg/packrt/lift.py`, `extractors/shell/extract.py`, `extractors/joern/extract.sc` (env subscripts), `ccg/refresh.py:DEFAULT_PACKS` | planted reader, wrapper, variable command word, defaulted verb, `GRAPH.PROFILE` and Python heredoc are listed; planted `_env_int("X", 1)` and `os.environ["Y"]` give `READS` `env:X`, `env:Y`, and `os.environ[name]` is on `env:unresolved`; the expected-scripts check below passes | A3 |
| A4b schema and env writers | `coder` | A3 | `ccg/units.py`, `extractors/config/`, `ccg/assemble/rows.py` (`DEFINED_BY`, env `WRITES`), `ccg/store/ddl_v1.cypher` | fixture `schema.sql`, an index statement and a Compose `environment` give their edges | A4a |
| A5 walk and answer | `tdd-engineer` | A4b, graph note §6.2 | `ccg/engine/bfs.py`, `reader.py`, `ccg/answer.py` + answer schema, `front/parsers.py` | B1's four assertions (proposal §5.1) pass; a planted literal writer lists a planted dynamic reader and a planted dynamic writer lists a literal reader, both `possible`, and depends-on mirrors both; with a literal writer of label A (which also has a literal reader), an unknown-verb unresolved site that also writes literal label C, a reader of C and a literal reader of unrelated label B, impact of A's writer and of `label:A` list the site and C's reader and not B's reader; unresolved group and the two-query notice present in data answers, the `env:unresolved` site in env answers; 1.5 pinned | A4b |
| A6 scorer | `coder` | E1 | `eval/tools/` (reuse `gate.py`, `match_keys.py`) | on a synthetic key and answer, a fabricated `READS` or `WRITES` hop scores a miss; a `runtime-built-access` group member chained from `data:unresolved` scores a hit and an ungrouped item so chained a miss; it exports the items to label without their `confirmed`/`possible` status; from a labels file it returns confirmed precision over all listed `confirmed` items and pooled wrong-possible per real listed, with the breakdowns of `-p3-ml.md` section 4; held-out paths are refused outside the gate run | E1 |
| A7 review | `analyst` | A1-A6 diff | one review | verdict not "needs changes" | A5, A6 |
| A8 gate | `qa-engineer` | A7, E2 | AC-3 and AC-6 fixture rows; E1's dev dry run on the gate build; only if it passes, one data-stratum run on that build; report in `docs/test-reports/` | §5 verdicts recorded; on a failed dry run the held-out list is unspent, AC-5 data is "not measured" and the stakeholder is asked | A7 |

**A4a's expected scripts** are the `*.sh` files, manifest exclusions applied (scripts under `docs/`
are built), listed by:

```
git grep -lE 'GRAPH\.(RO_)?(QUERY|PROFILE)|\.(ro_)?query\(' -- '*.sh'
```

Each must have a site with a `reads`, `writes` or `defines` fact, or on `data:unresolved`. The only
way out is a checked-in exception list, each entry saying that the file names the command only in a
comment or string, or that its queries name no label, type or table; A7 reviews every entry. Today,
leaving out `cpg/` and `deprecated/`, the command lists 27 files, 13 of them under `docs/`.

### 4.2 Increment B: change and preview

| Step | Owner | Inputs | Files / sub-steps | Done when | After |
|---|---|---|---|---|---|
| B1 change anchors | `tdd-engineer` | §3.2 | `ccg/change.py` (diff, patch parsing, merge-base via `gitsafe`), `ccg/engine/anchors.py` (several symbols), `clients/common.py`, `ccg/answer.py` | range and patch answered on the live snapshot; a planted stale snapshot is refused; new and deleted symbols reported | B2 |
| B2 shared assembly | `coder` | `refresh._run` | `ccg/pipeline.py`, `ccg/refresh.py`; no behaviour change | refresh tests unchanged and green | none |
| B3a scratch commit | `tdd-engineer` | §3.2 | `ccg/gitscratch.py` and hostile-repository tests | §3.2's tests pass; `security-expert` review recorded | none |
| B3b preview build | `tdd-engineer` | B1, B2, B3a | `ccg/overlay.py`, `ccg/store/loader.py`, stamp | both sides coherent when the live snapshot is at neither commit; 3-repository fixture | B1, B2, B3a |
| B4 preview access | `coder` | B3b | `clients/cli/main.py`, `clients/mcp/server.py`, `clients/common.py` (incl. `raw_query` `overlay`), `ccg/engine/reader.py`, `ccg/answer.py` recipe (create, drop, select, last use, cap) | a preview is created and queried through CLI and MCP; third one retires the oldest idle; a preview answer's recipe, replayed by `raw_query` with its overlay id, returns the same facts, on a planted change where the live graph gives different ones | B3b |
| B5 triggers | `coder` then `devops` | §3.2 | `clients/cli/main.py`, `ccg/refresh.py` (flags, `coder`); `infra/` cron and CI scripts (`devops`) | each of four triggers starts a refresh, shown in its report | B4 |
| B6 review, then gate | `analyst`, then `qa-engineer` | B5 | AC-19, AC-17 branch, AC-9a; preview build time recorded | review and report | B5 |

### 4.3 Increment C: test map

| Step | Owner | Inputs | Files / sub-steps | Done when | After |
|---|---|---|---|---|---|
| C1 Python and shell tests | `tdd-engineer` | §3.3 | `packs/test-frameworks/pack.yaml` (also an HTTP consumer lifting for `TestClient`, which `python-http-client` does not cover: external targets `*testclient.py:*TestClient*` per verb, and unresolved verb calls with a `/` path in files importing `fastapi.testclient` or `starlette.testclient`), `ccg/packrt/run.py`, `ccg/assemble/rows.py` (fixture names, `Test`, `testKind`) | fixture tests labelled; a fixture-injected path is reached; a planted handler is reached from a test that builds its `TestClient` and from one that takes it from a fixture in the same file | A5 |
| C2a TS staging | `coder` | §3.3 | `extractors/joern/run.py:stage_unit`, `skipped.py`, `ccg/units.py`, javascript normalizer path map | TS tests in the bundle under real paths | none |
| C2b TS test facts | `tdd-engineer` | C1, C2a | test pack, `rows.py`, fixtures | a planted vitest test is labelled and reached from a changed function; if it cannot be, stop and report TS tests "not mapped" | C1, C2a |
| C3 importer | `tdd-engineer` | §3.3 | `importers/coveragepy/`, `ccg/manifest.py` + schema, `rows.py` (`RAN`, `CoverageRun`, stale), `ddl_v1.cypher` | fresh run merged, stale run listed, other format refused | C2b |
| C4 coverage script | `devops` | `llm-gateway/`, `model-bench/`, `falkor-chat/server` suites | script with scratch venvs and `pytest-cov`, sidecars; `falkor-chat` on a throwaway store | the three files load through C3's importer with no unmapped context; no component dependency changed | C3 |
| C5a change count | `coder` | §3.3 | javascript and python normalizers, `bundle-v1.schema.json`, `rows.py` | golden count test | C3 |
| C5b operators | `tdd-engineer` | C3, C5a | `ccg/engine/tests_map.py`, `ccg/answer.py` + schema, `clients/common.py`, `ccg/render/`, `front/draft.py` | both use cases answer via MCP, CLI and plain language; same input, same order | B1, C5a |
| C6 review, then gate | `analyst`, then `qa-engineer` | C4, C5b | run C4 and refresh at one commit; AC-14, AC-11 (test map) | review and report | C4, C5b |

### 4.4 Increment D: review

| Step | Owner | Inputs | Files / sub-steps | Done when | After |
|---|---|---|---|---|---|
| D1 delta | `tdd-engineer` (label and edge shape reviewed by `graph-dba` first) | §3.4 | `ccg/delta.py`, `ccg/overlay.py`, `ccg/store/loader.py`, `ccg/store/ddl_v1.cypher`, `ccg/assemble/rows.py`, `tests/test_loader_unit.py` | a query on the **loaded** overlay returns each planted kind (endpoint, MCP tool, label or table, env key) with its old consumers, a dynamic reader of a removed label among them, a consumer of a key dangling in base absent; the loader-versus-assembler table parity test covers the new labels and fails when they diverge; a live load has zero delta nodes; a preview that removes nothing holds none; the snapshot id moves (`ddl_v1.cypher` and `assemble/**` are in the assembly-code set; `loader.py` and `overlay.py` are not) and no pinned test reacts | T-rework (T1-T6), B6, A5 |
| D2 operator | `tdd-engineer` | D1, C5b | `engine/review.py`, `engine/reader.py` (`QUERIES`: the four reads of §3.4), `answer.py` (`ANSWER_SCHEMA_VERSIONS`; the five `"1.3"`-only checks at `answer.py:104, 949, 1044, 1102, 1176` extended to 1.4; V21 refactored to a section check; V22), `ccg/schemas/answer-v1.schema.json`, `clients/common.py` (`parse_request` key list, `ask_change`: review, test use cases with `overlay`) | (a) a planted endpoint removal built through the real `link()` and `build_rows` (not hand-written rows) with a Compose entry staying in head gives a `configWiring` row `stillWired: true` (and `false` for an entry deleted with the provider); (b) every query in `recipe.queries` passes `assert_read_only` and runs through `CypherReader.read` by name from `QUERIES` with the §3.4 parameters, once against a fake client and once as a live replay on a throwaway store (chained in order, `base_*` on `baseOverlay`), rows equal to the section's facts; a planted change of each kind validates as `"1.4"`; a removal of each kind yields its `brokenContracts` entry, `dynamicOnly` in its own group as `possible`; `MATCH (:RemovedPoint)` on the base overlay is zero rows; an impacted function untested in base is under `existing` only with `showExisting`, tested-in-base and untested-in-head is new; golden bytes of an impact and a test answer unchanged; `tests-for-change` with `overlay` is answered on the head graph; red mutants: `configWiring` read from `review_delta`; dropping `review_delta`, `review_wiring_head`, `base_review_wiring_bound` or `base_review_wiring_writes`; the base test answer without the `base_` rename; `existing` without the flag; a `"1.3"` document with `review`; a `"1.4"` one without `securityNotAnalysed` or with it false; the unreadable notice with no unresolved group; a `runtime-built-access` member at a data point | D1, T3 and C6b (the rework's `answer.py`, schema and `tests_map.py` edits) |
| D3 clients | `coder` | D2 | `clients/mcp/server.py`, `clients/cli/main.py`, `ccg/front/resolve.py`, `front/draft.py` (the use-case constants change first), `front/parsers.py`, `front/__init__.py`, `front/grammar/interpret.json`, `front/prompts/interpret.txt`, `ccg/render/` (no `change` anchor input for the front and no `clients/common.py` `_ask_front` overlay plumbing: carried to P5) | review by MCP and CLI as a structured request, bytes equal across the clients; a plain-language review (free text, `review`, `review branch X`, `range a..b`, `code-review`) returns the typed `not-built` error with the `preview create` and structured-request pointer, and a test fails if it is answered or silently falls back to impact; the model route with a stub emits `test-map` and `tests-for-change`, and a model-emitted `review` maps to the same typed `not-built`; Markdown shows each section; these tests flip with their use case and nothing else: `tests/test_front_prompt.py:215` (the enum equals `[BUILT_USE_CASE, *UNBUILT_USE_CASES]`), `test_front_interpret.py:413-427` (`code-review` "not built"; the built list), `test_front_parsers.py:61,99`, `test_front_documents.py:132` (`code review x.py` and the diff surface), `test_front_resolve.py` (`directions`); a `security` or `root-cause` question stays `not-built` (the control); a near-miss with the word inside a symbol or a sentence (`review_handler`, "the review of x.py") is answered as impact, not refused | D2 |
| D4a patch recipe | `tdd-engineer` | §3.4 | `cpg/clients/ccg-patch.sh`, `cpg/tests/test_patch_recipe.py` | the script takes `BASE=$(git rev-parse HEAD)` once and uses it for `GIT_INDEX_FILE=<tmp> git read-tree`, `git add -A` and `git diff --cached --binary`, and prints it for `--base`; on a tree with a staged-only path, an untracked text file, an untracked binary file and an ignored file, the real index (checksum) and `git status --porcelain` are unchanged, the patch carries the new files, and `parse_diff` accepts it; a copy without `GIT_INDEX_FILE` fails the index check; a non-UTF-8 file or a patch over `MAX_DIFF_BYTES` (16 MiB) makes the script exit with a named reason (the CLI refuses both) | D3 |
| D4 `teco` seam | `cobb` | proposal §3.13 table, D4a | `claude/teco/teco.md`, `claude/teco/playbooks/ccg-impact-brief.md`, `skills/cpg-analysis/SKILL.md`: the seam calls `ccg-patch.sh`, `ccg preview create --repo R --base BASE --patch FILE`, `ccg ask --request ... --overlay ID`, `ccg preview drop`, and the gate flags `--manifest`/`--work-root`/`--repo-root`; when the script refuses (non-UTF-8, over the limit) the brief says no review or preview test map is available for that change | review at the analyst gate, test map at QA dispatch; every command and flag in the text exists in `ccg --help` (a grep check), and the `teco.md` and `skills/cpg-analysis/SKILL.md` text says a preview is for your own un-merged work, not an outside patch (the same grep check) | D4a |
| D5 review, then gate | `analyst`, then `qa-engineer` | D4, D4b, and the verdict of `docs/reviews/connected-code-graph-p3-preview-security.md` (D5 starts after that review's verdict) | AC-13, AC-10, AC-11 (review: the structured request saved as Markdown; test map: the free-prose row TP-032 with the broker running), AC-8 re-run (`sandbox/ac8/`) for the model route and the read paths including `ask --overlay` over the provisioned overlay; AC-8 is NOT re-witnessed for a preview build, which is carried to P5 together with the security review (its majors F1 and F2 are documented as known limits, not fixed, in P3: previews are built from the operator's own work) | review and report | D4b |
| D4b AC-8 harness | `coder` | D3 | `sandbox/ac8/provision.py` (load a head overlay and a preview record), `sandbox/ac8/run.sh` `drive_step` rows (`ask --overlay`, the review and test-map prose), and a new code test `cpg/tests/test_ac8_preview_entry.py`. The preview record that `ask --overlay` touches (`Client._reader`, `common.py:538`; the answer does not depend on it, `preview-expired` comes from an absent overlay graph; `patch_sha` and `preview create` use the record) lives in the component container's `CCG_WORK_ROOT`, a directory under `/tmp` (the only writable path of the `--read-only` container, `run.sh:355`) that must exist with mode 0700 owned by the caller, because a work root not named `.ccg-work` is refused otherwise (`common.py:206-218`); `run.sh` does not set `CCG_WORK_ROOT` today, so D4b makes `provision.py` or `run.sh` create it and pass `-e CCG_WORK_ROOT=<dir>`. The record is written through the preview store's own API (`ccg.previews.Previews`: `begin`, then `finish` with the planted overlay's id; `touch` is `False` for an id with no entry) by a `docker exec` after the container starts and before the measured window, not from the host. The pin test asserts `Steps().build_units is ccg.build.build_units` (the function `sandbox/ac8/build_witness.py --real-build` witnesses) and that `build_preview`'s default `steps` is `Steps()`, then runs `build_preview` with the stub `build` of `tests/test_overlay_preview.py` and a `Steps` whose `build_units` records its call. A test that patches `ccg.build.build_units` by name proves nothing, because `Steps` binds the function at class definition | the harness drives `ask --overlay` over the provisioned overlay and record and gets an answer (an overlay id that was never provisioned gets `preview-expired`, the control: the code raises it when the overlay graph is absent, `touch` of a missing record changes nothing), and drives the test-map prose, with no connection outside the allow-list; no preview build runs in the witnessed window; the pinning test is red for two mutants: `Steps.build_units` set to a wrapper, and `build_preview` given a different default `steps` | D3 |

**Can run now:** A2, B2, B3a, C2a, and B1 after B2 (no answers needed). Everything else follows
its "After" column.
**One writer at a time:** `ccg/answer.py` and schema (A5, B1, B3b, B4, C5b, D2);
`assemble/rows.py` (A3, A4b, C1, C2b, C3, C5a); `clients/common.py` (B1, B4, C5b);
`engine/reader.py` (A5, B4, D2); `clients/common.py` also D2 (D2 before D3); `engine/tests_map.py` and `answer.py` also the rework steps (they precede D2); `units.py` (A4b, C2a); `refresh.py` (A3, A4a, B2, B5); `overlay.py` and
`loader.py` (B3b, D1); `assemble/rows.py` also D1.

## 5. AC gating

"Planted" means a change under `fixtures/system1` with expected rows written before the code.

| AC | Measured | Data | Pass |
|---|---|---|---|
| AC-3 | functions listed for a rename of a label or type | planted: cross-repository reader and writer, shell reader and wrapper, dynamic-only file; held-out names (E2) | zero missed; unreadable sites listed `possible` |
| AC-5 data | each (name, function) item listed with its chain | E2 held-out: target 75, floor 35, at least 10 names; one run | every item listed; confirmed precision at least 0.95; census-code wrong-possible at most 4 per real, group excluded, group-only hits on non-runtime real items at most 5% of real items (tests, `docs/` and the group are reported, not gated), also by distance band. A miss is "not met". Under 75 items closes nothing of AC-5 |
| AC-6 | runtime-built query or label | at least 3 planted shapes, one in a file naming no label | all `possible`/`runtime-built`, none `confirmed` |
| AC-19 | impact of an un-merged change | planted change in `fx-svc` against `fx-web`, `fx-job`, with the live snapshot at another commit | every expected item in another repository listed; live snapshot unchanged |
| AC-17 | branch starting point | planted branch | answered without naming component or graph |
| AC-9a | four triggers | B5 scripts | each starts a refresh |
| AC-14 map | untested code, incl. reachable only across a boundary | planted | expected set exact |
| AC-14 tests-for-change, static | exercising tests listed with **no runtime data** | planted change incl. fixture injection, parametrize, an HTTP test client, a TS test | none missing |
| AC-14 tests-for-change, with data | same, merged | 20 sampled real functions: inject a raise in a scratch copy (by `ast`, not `ownedRegions` or the importer) and take the failing tests as truth | none missing. The static-only miss rate on the same sample is reported, not gated |
| AC-14 kinds, risk, stale | accuracy and confusion matrix on about 50 tests; score order; stale run | hand labels per E1; planted | accuracy reported; order as stated; stale not merged; security factor stated zero |
| AC-13 | each kind: consumers, tests, untested impact, config/wiring, pre-existing hidden | planted: endpoint, label or table, MCP tool | all lists present; security stated absent (shell and TS env: §1) |
| AC-10 | review and QA briefs carry the answer | one observed `teco` run with a stand-in model | observed, unobserved behaviours listed |
| AC-11 | test-map questions in plain language and a review by the structured request, saved as Markdown; a plain-language review returns the typed `not-built` pointer | parser forms; model route exercised with a stub | parser forms answered; free-prose accuracy stays with AC-24 |
| AC-8 | existing scenario plus the model route and `ask --overlay` over a provisioned overlay; no preview build in the window | `sandbox/ac8/` | no connection outside the allow-list; a preview build is not re-witnessed (carried to P5) |

Also: the `raw_query` recipe reproduces the new hops (FR-19). Edge cases: a label read and written by
one query; a query built in a helper; two graphs with one label; renamed or deleted files in a diff; a
preview whose unit build fails (`stale-kept`, stated); a coverage file for a foreign repository.

## 6. Risks and open questions

### 6.1 Risks

| Risk | Effect | Response |
|---|---|---|
| Query text does not survive export | AC-3 fails at the source | A1's pass figure, with the `ast` fallback |
| The unresolved group is large. `query`/`ro_query`/`execute` calls whose first argument is neither a literal nor a module constant: 38 in source, 32 in tests, 48 in scripts under `docs/` (Python `ast`, `cpg/` and `deprecated/` out; an upper bound, before A1 folds any and counting non-Cypher `execute`), plus shell sites. Each label answer lists what stays unresolved | AC-5 data breaks the 4:1 noise bound against about 5 real functions per name; impact answers from code fill with `possible` readers | resolve more sites; drop none, since AC-3 says "in any component"; A8's dry run keeps the held-out list from being spent on a failing build |
| The held-out data is mostly one file | The claim does not generalize | stated in the report |
| Builders must read the measured source | Tuning toward held-out names | E2 first; dev output shows dev names only; one spend |
| One label in two graphs | False `confirmed` items | measured; if precision fails, cross-component hits become `possible` |
| Static reach misses dynamic test wiring, e.g. a `TestClient` fixture in `conftest.py` used by a file that imports no test client, or a call shape Joern types differently (unverified) | A planted static AC-14 row fails, or a real test is missed | fixture and lifting rules; report the failing shape, do not remove the row |
| TS renaming or callback labelling does not work | TS tests stay "not mapped" | C2b's stop condition; AC-14 then stays open for TS |
| Preview builds are slow (a full build once took 29.5 min) | Slow review dispatch | reuse matching bundles; B1 answers without a preview; B6 records the time |
| A write path over hostile repositories | Code execution on the build host | §3.2's tests and `security-expert` review |
| `raw_query` has no memory cap; previews add graphs, two each (head and `-base`) | Store OOM; cap 2 bounds four graphs | cap stays 2; rebuild recovers; B6 records `used_memory` with two previews |

### 6.2 Stakeholder decisions (2026-12-17)

No question is open. "Deferred" means moved to a named phase. Q3 and Q4 are also in the requirements
decision log.

| Q | Decision |
|---|---|
| Q1 | P3's data links cover the graph database and basic SQL tables; NoSQL, caches, SQL columns, migrations and AC-7's demo packs are deferred to P2 |
| Q2 | One isolated agent writes the hidden answer key; an independent agent spot-checks it in the stakeholder's place (changed by the stakeholder the same day; S36 for this key) |
| Q3 | For AC-5 every function that reads or writes a label or table is a cross-boundary impact, within one component too |
| Q4 | One held-out data run, after a passing dry run on development names; a failure is "not met" and re-run on new items at P5. A chain through two unreadable queries is not listed |
| Q5 | Per-test coverage import for Python only; TypeScript, lcov and Cobertura are deferred to P2 |
| Q6 | The risk score's security factor is empty in P3; deferred to P5 |
| Q7 | Data links (A) have priority over change preview (B) |
| Q8 | The pull-request adapter is deferred to P2 |
| Q9 | The second-author Kafka pack test is deferred to P2 |
| Q10 | Shell and TypeScript environment variables are deferred to P2 |

## 7. Ready to implement

A2, B2, B3a, C2a and E1 can start now, B1 after B2. Order of exits: A, B, C, D; stop after
any.
