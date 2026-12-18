# ccg P3 A8 stage 1: diagnosis of the dev dry-run failures (F-2, F-3)

> **Status:** active · **Owner:** `tdd-engineer` · **Tracks:** C-1001 (P3 A8)

Source of the failures: `docs/test-reports/connected-code-graph-p3-a-report.md` (F-2: 1 dev miss; F-3: group-only g = 6, limit 4 at n = 90).
Nothing under `cpg/` was edited. The store was not read. Method: the dev key and per-item outcomes, the code at the cited lines, and a
replay of the `graph-clients` pack (`ccg.packrt.run_packs`) over the stored gate-build bundles (`A8/eng/cpg/.ccg-work/bundles/graphmind-ai-lab`, read only; 2708 files, 19282 symbols,
104460 call sites), with each fix simulated as a monkeypatch of the replay and the facts diffed. Scratch scripts: `/tmp/claude-1000/s/545725601446/scratchpad/diag/`.

## 1. Summary

| Id | Row(s) | Cause | General fix | Layer | Bundle change |
|---|---|---|---|---|---|
| F-2 | `label:Chunk` at `CypherFetcher._run` (miss) | a Python program held in a module string constant, never parsed | D: parse a string constant that is Python and holds `query`/`ro_query` calls; attribute the sites to the functions that name it | builder (`assemble_bundle`, reuses the shell extractor's `_python_queries`) | yes (33-minute rebuild) |
| F-3a | `label:Chunk` at `Observer.observe` | `self._rows(CONST, ..)` stays unresolved, so the pass-through helper `_rows` never lifts to its caller | B: a same-class, same-file, single-definer name-linked caller counts as a caller for lifting | packrt (`Corpus.callers_of` / `lift_role`) | no |
| F-3b | `rel:HAS_ITEM` at `analyse` | the helper builds `prefix + cypher`: two unknown parts read as "readable", so lifting stops at the helper | A: a text with no literal character (markers only) is wholly unresolved | packrt (`lift_text`) | no |
| F-3c | `label:Item`, `label:Source`, `rel:HAS_ITEM` at `orphan_sweep` (3 rows) | the text is a loop variable over a module tuple of strings; no value is recorded | C: record a module collection of strings and bind a loop variable over it | extractor (`extract.sc`) | yes |
| F-3d | `label:Source` at `replace_source` | `REPLACE[kind]`, a dict built at import by a function that fills f-strings | none worth building | | |

Smallest change set: **A + B bring g from 6 to 4** (`20*4 = 80 <= 90`) with the miss still open; **A + B + D** also close the miss. C would give g = 1 but costs an extractor change for a shape that occurs once. Recommended: **A + B + D in one rebuild**; hold C and F-3d (section 4).

## 2. F-2: the one dev miss

**Why there is no edge and no group membership.** `FETCH_SNIPPET` is a 28-line string constant that holds a program; `_run` passes it as `subprocess.run([py, "-c", FETCH_SNIPPET])`. Three things stack:

1. The Cypher is text inside a string that is itself code. Joern sees one string literal; no `ro_query` call exists in the Python graph of `pwq_kb.py`. The `graph-clients` pack matches calls, so nothing matches.
2. `_run` holds no record of the constant: the list literal `[py, "-c", FETCH_SNIPPET]` has no value set (only a `data` flow from a list-literal result), and no value set anywhere in the bundles mentions `FETCH_SNIPPET`. A packrt rule could therefore not even attribute the text to `_run`; the builder has to.
3. The group (`runtime-built-access`) lists functions that make an *unreadable* access (`data:unresolved`). `_run` makes no access at all, so it is not a member. Not even a "doubt" site exists for it: the sweep's no-site-disappears list (`tests/test_query_sweep.py`) cannot see it either, because the callee is not one of its six and the `-c` limit pattern is matched in `*.sh` only.

**General or one-off?** A narrow shape, repeated twice. Over all stored bundles, string constants that contain `.query(`, `.ro_query(`, `GRAPH.QUERY`, `GRAPH.RO_QUERY` or `redis-cli` are: the two snippet constants (`pwq_kb.py` `FETCH_SNIPPET`, `check_content_loss.py` `LIVE_FETCH_SNIPPET`, which is also passed after `"-c"`), prompt and message constants that only mention the words, and shell test text. No inline (non-constant) string or template holds a `.query(` call in Python source. Elsewhere in Python source no function shells out to a graph client (the one `redis-cli` caller samples `GRAPH.INFO`, which is no query). Shell `python -c`, `bash -c` and `ssh` forms: the sweep's own limit patterns find none in the built scope; the shell heredoc form is already handled (`extractors/shell/extract.py:_heredoc_sites`, `ast`, never run).

**Rule D (most general without noise).** At bundle assembly, for each module-level string constant whose text `ast.parse`s as a module and holds at least one call to `query` or `ro_query` (the shell extractor's `_python_queries`, which already folds a literal, a concatenation and a name bound once, and gives a site with no text when the body does not parse but holds `.query(`):

- emit one `callsite` record per inner call, named `query`/`ro_query`, with a value set for `a0` (the folded text), attributed to every function of the same file that names the constant (an `ast` `Name` load), at the line of that reference (for the key row: line 675, the `subprocess.run` line, as the key says);
- no change to `packs/graph-clients/pack.yaml`: the sites are ordinary `query`/`ro_query` calls to it. Status `confirmed` when the text names a label (the function carries the program); a body that does not parse gives the `data:unresolved` site, so nothing disappears.

Not gated on the `-c`, heredoc or `exec` consumer: finding the consumer needs list-literal tracking Joern does not give here, and the constant test is enough on this repository.

**Sites touched (estimate, from the bundles):** 2 constants, 2 functions, both in `claude/cobb/scripts/`, none in tests or `docs/`; the second one is in no dev key row. Noise: none expected (0 wrong-possible; the `docs/` and test areas gain nothing). Test fixtures that plant a snippet as a string constant would match too, but none exists in the repository.

**Cost.** A builder change (`extractors/joern/normalize/assemble_bundle.py`, plus moving `_python_queries` to a module both extractors import), golden tests (a constant with a literal text, a concatenated one, one that does not parse, one never referenced), a determinism check of the new call-site ids (`ids.callsite_id(sid, name, k)`), and the bundle changes, so **the gate build is repeated (33 minutes)**; the sweep gains the new sites as facts (check that the exception list does not go stale). The shape is rare: if the stakeholder prefers not to pay for it, the alternative is a `DISPUTE` of that one row, which is a ruling for the key writer and is not recommended: the Cypher is statically readable in the file, which is what the flag `"runtime": false` says.

## 3. F-3: the six group-only rows (non-runtime rows, hit only through the group)

Per-item outcomes: `A8/dry/per-item.jsonl`; every row below has `"runtime": false` in `cpg/eval/dev/ac5-data.jsonl`. "Reach" is the stored-bundle replay.

| # | Row (name, function, key line) | Why the asked name does not reach it | Class |
|---|---|---|---|
| 1 | `label:Chunk`, `Observer.observe` (`kbsync.py`), 217 | `self._rows(OBSERVE, {...})` has no target (`unresolved`, `name-match`). `_rows` is a pass-through (`self.graph.ro_query(statement, params)`), and `OBSERVE` is a readable module constant, so lifting would list the caller with `Chunk` and `HAS_CHUNK`, but a lift climbs only through *resolved* callers. The builder's `self` rule (`_self_rule`, clause ii) refuses because `_rows` has two definers in the unit: `Observer._rows` and a test helper `LiveUnits._rows` in another file; `definers` counts every class of the unit. | fixable: B |
| 2 | `label:Item`, `orphan_sweep` (`sync.py`), 145 | `graph.query(q)` where `q` comes from `for label, _rel, q in ORPHAN_SWEEPS` in a dict comprehension, `ORPHAN_SWEEPS` a module tuple of tuples of strings. The value of `q` is "point-derived unknown"; the constant is not recorded (its right side is not a string). The site is an unreadable read and write, hence a group member only. | fixable: C |
| 3 | `label:Source`, `orphan_sweep`, 145 | same as 2 | fixable: C |
| 4 | `rel:HAS_ITEM`, `orphan_sweep`, 145 | same as 2 | fixable: C |
| 5 | `label:Source`, `replace_source` (`store.py`), 362 | `graph.query(REPLACE[kind], params)`; `REPLACE = {kind: _replace_statement(kind) ...}` is a dict comprehension calling a function that fills f-strings from the dict `KINDS`. The argument has no value record at all (a subscript of a constant), so the site is the unresolved group. The label `Source` is in the text twice: in the constant `_DELETE_OLD` and in the f-string `CREATE (s:Source:{label})`. | no general rule worth building; see below |
| 6 | `rel:HAS_ITEM`, `analyse` (`cart_outcome_analysis.py`), 391 | the call is `g.ro(ws, "<literal>")`; `Graph.ro` is a *resolved* helper that runs `execute_command("GRAPH.RO_QUERY", graph, prefix + cypher)`. Its text slot is `concat[unknown, unknown]` (the local `prefix` and the parameter). `lift_text` asks `is_wholly_unresolved(alternative)`, which is true only for exactly one marker (`ccg/packrt/httpkey.py`: `\x01\x01` "is, and is not wholly unresolved"), so the slot reads as readable, the climb to the callers stops at the helper, and the helper stays a group member while its caller gets nothing. | fixable: A |

**Fix A (`lift_text`: a text with no literal character is wholly unresolved).** Replaying the pack with `is_wholly_unresolved(a) = not a.strip("\x00\x01")` inside `ccg.packrt.lift` only: 10 new facts, all `confirmed`, all `READS`, all on 4 call sites of one function (`analyse`; the row's `HAS_ITEM` among them); 0 facts lost; no new `possible`. The change is local to the lift (the http keys read `\x01/\x01` and are unaffected). Noise: none expected; the helper's own doubt site stays. Packrt only: the bundles do not change.

**Fix B (a name-linked same-class caller lifts).** In `Corpus`, a callsite that is `unresolved` and whose name is a method defined exactly once in the caller's own class **and file** counts as a caller of that method for `lift_role`. Replay: 404 such sites in the whole corpus gain a caller edge; the facts that change are all in `coordination-graph/coordgraph/kbsync.py` (38 new facts: 32 `confirmed` over the sixteen call sites of `_rows` and `_fenced` that pass a constant, 6 `possible` unresolved; 5 old unresolved facts replaced, 3 of them in the same file, 2 in a test double named like the helper). Every new fact is a real constant query. Noise: the 404 sites are not new call edges (the bundles and the `CALLS` rows do not change), only the lift reads them; the risk is a subclass override that the single-definer-in-file test does not see (the builder's rule counts the whole unit for that reason). To keep the same safety: weaken the lifted status to `possible` / `name-match` when the class has a subclass in the unit by name, or when the definer count over the unit is above 1 (as in row 1): then row 1 is still hit by name, with `possible`. I recommend the weak status: row 1 counts as a hit, the `confirmed` precision is not exposed to an override, and the 38 facts all sit in one file. Packrt only: the bundles do not change. (The alternative, relaxing `_self_rule` clause ii in the builder, would make 404 `CALLS` edges `confirmed` repository-wide and force a rebuild; not recommended.)

**Fix C (extractor).** Record a module constant whose right side is a tuple/list/dict of strings (nested allowed) and give a loop or comprehension variable bound over it the union of the strings as its value. Sites in the repository (a source scan, `ast`, `query`/`ro_query`/`execute*` first argument): 1 in census code (`orphan_sweep`), 0 in tests, 0 in `docs/`. It closes rows 2 to 4 (g from 6 to 3 alone). It needs `extract.sc` and a bundle change, so a rebuild, and it touches one site: low risk, low yield, and a general rule that would cost more than the three rows.

**Row 5, judged.** The same scan finds the subscript-of-a-built-constant shape at 1 census site (this one) and 2 in `docs/`, and the call-of-a-module-function shape at 3 sites, all in `docs/`. A static rule would have to evaluate `_replace_statement` (a function with an f-string over a dict): partial evaluation, no general gain. The label `Source` is, however, statically visible in the text, and the key flags its two sibling names in the same function (`label:Item`, `rel:HAS_ITEM`) as `"runtime": true`, because they come from the `KINDS` substitution; so the key writer drew a line by name, and `label:Source` on the non-runtime side of it is defensible. I do not recommend a relabel: the evidence (the literal `Source` in `_DELETE_OLD` and the f-string head) says the name is present in the text. If the key writer rules the row runtime (the statement is assembled by a function at import time, so no reader finds it by the name), g drops by one with no code change; that is theirs to rule on, I propose nothing in the key file.

## 4. Recommendation

1. **A and B** (packrt only, replayed): g 6 to 4, `20*4 <= 90`. Both are reversible one-function changes; both can be checked by replaying the stored bundles (about two minutes each) before any rebuild.
2. **D** for the miss (builder, bundle change). Without D the dry run stays NO-GO (zero misses are required); with D the 33-minute rebuild is spent once, so A and B ride on the same rebuild (A and B alone do not need one: question for teco and QA whether an assemble-and-load over stored bundles may stand in for the gate build when only packrt changes; the gate report says the gate build is repeated "if F-2 is fixed by an engine change").
3. Hold **C** and row 5. g = 4 leaves no slack on the dev draw (limit 4.5); if the stakeholder wants margin, C is the next change (g = 1), at one extractor change for one site.

Order of work if approved (red first for each): a packrt test for A (a helper with `prefix + text` whose caller passes a literal lists the caller, and a two-markers-only text is unresolved, a text with a literal still is read where it stands); a packrt test for B (single definer in class and file lifts, two definers or a subclass in the unit gives `possible`, a different class does not); a builder test for D (the four golden shapes above); then the rebuild and the dev re-score (`ask` 1m50s).

Noise bound (census-code wrong-possible at most 4 per real): A adds 10 `confirmed`; B adds 32 `confirmed` or `possible` (weak) real facts in one file and removes 3 unresolved; D adds the facts of 2 programs; none adds a wrong-possible expected. The group shrinks (fewer unreadable sites), which lowers the 300-member census group the report's F-4 asks about.

## 5. Not done and limits

- No store query (port 17601 is QA's); the effect on the answers (which items list, at which distance) is inferred from the facts, not measured. The replay covers the `graph-clients` pack only; the shell, SQL and env packs were not run.
- The estimates use the bundles of E (`afae5365f`); the report's F-1 notes that HEAD moved since.
- Fix B's recommended weak status is a design choice; confirmed would also pass the dry run.
