# Connected code graph P3: evaluation method (data links, test map)

> **Status:** archived · **Owner:** `data-scientist` · **Tracks:** C-1001 (`docs/requirements/connected-code-graph.md`)

Step E1 of `docs/plans/connected-code-graph-p3.md` ("plan"). "EP": `docs/plans/connected-code-graph-eval-protocol-ml.md`, parts cited only.
## 1. Decisions and limits
- **Question.** Does the engine list every function that reads or writes a named graph label, relationship type or SQL table,
  without burying them in false ones (AC-3, AC-5 data stratum, AC-6)? Is the test map right (AC-14)?
- **Decisions.** Graph database and basic SQL tables; every reader or writer counts as cross-boundary, in one component or several
  (Q1, Q3). One isolated writer and a spot-check by an independent agent in the stakeholder's place (Q2, as changed 2026-12-17), no completeness estimate. Dry run on dev names, one held-out
  run; a failure is "not met" and is re-run at P5 on new items (Q4).

What the numbers can carry:
- 75/75 gives a Wilson lower bound of 0.951 on recall, 35/35 gives 0.901, **if items were independent**. They cluster by name and
  file; 10/10 names gives only 0.722. Claim "listed every item of this draw", not a recall rate.
- The supply is mostly one file (plan §2.3): no claim of generality across codebases.
- SQL (2 tables, 11 functions) and names spanning components: counts reported, no conclusion. One writer: recall is against **its** list.
## 2. Item and hit rule
**Item** = (name, function), recorded once however many sites it has. A name is `label:<Name>`, `rel:<TYPE>` or `table:<name>`. The
function is the innermost named one that supplies the query text and sends it, directly or through a helper; a helper that only
passes on text or a name it was given is not one, nor is a function that only builds and returns query text. The item is then the function that takes that text from the builder and sends it, directly or through a helper. A Python program held in a string and handed to an interpreter's `-c` is read like a shell heredoc: its query sites belong to the function that launches it. Where a function holds
the template and its caller passes the name, **the holder is the item**; the caller is reached as its caller, at distance 2. A
module-level query constant belongs to the functions that execute it. Top-level code is `path::<module>` (`<script>` for shell).
Creating an index or table is not an item.
**Census:** `git ls-files` at the eval commit E, without `deprecated/`, `cpg/`, `docs/` and test code (EP B.0).

**Question:** one structured `impact` request per name, default depth. **Hit:** EP §5.2 H1, H2 and H4 (same function by span, listed
`confirmed` or `possible`, individually, folded groups expanded), and H3 with one change: the chain starts at the asked data point,
or at `data:unresolved` for an item in the `runtime-built-access` group. A6 moves `READS` and `WRITES` to replayed (EP §5.2.1 lists
them as deferred). Engine errors and stamp checks: EP HA-4, HA-6. **Always report** hits split into *by the asked name* and *by the
unresolved group only*. The second is recall bought with noise the gate does not count; the group-only share in §4 is its counterweight.
## 3. Key method, split and isolation (E2)
`teco` names **E** after this note passes review, before any A step that reads the proving repo's query sites; the gate build is of
the repository **at E**. The key method, split and spot-check are the brief in §7. No development-contact rule: no builder has
worked on these sites. Names never written stay unused, as candidate new items for P5 if nothing is tuned on them. Held-out under
75: the run happens but closes nothing of AC-5; under 35: no run, the stakeholder is asked. **Residual leak:** builders could infer the held-out names as those absent from dev, so builder diagnostics on the proving repo show dev names only, and A1's "118 of 124" is a count.
**Isolation audit**, run by `teco` before A8 and reported as void or clean with counts (the spot-checker's transcript reads only `spot.md` and `ROOT/src` and writes only `spot.md`):
- Writer transcripts: the spawn prompt matches the §7 block (`teco` records its sha256 at dispatch); `agentType`; the injected
  instructions and `gitStatus` carry no key content or cpg finding; reads only under `ROOT` and of its two repository files (the `git archive` aside); no graph,
  `ingest_document` or knowledge-search call. A finding voids the key before use.
- Every A-step transcript: no tool call that reads or lists under `ccg-eval/p3-` (a mention is not one), and no recursive search or list rooted at or above `~/.local/share/ccg-eval`. A finding voids held-out.
- The audit prints only tool names, path arguments and counts; `teco` never opens a writer or labeller transcript. It runs again after any later writer message, before the held-out run.
## 4. Dry run, noise labels and the gate (A8)
**Labels.** Every listed item counts, folded or not, once per answer that lists it; an item in the key for that name is real. Every
other one is **wrong unless labelled real** by the labeller: its own dispatch, an agent that wrote none of the code and not the key,
given items, chains and sites **without** their `confirmed`/`possible` status. Labelled: every census-code item listed by name (the gate), every `confirmed` item, and a hash-drawn 30 functions per other code set and 30 census group members (the export lists only these rows; labels are keyed by name, path, qname and line, and reused after a rebuild); an unlabelled other `possible` item counts wrong, so its figures are upper bounds. By the distance the system reports (EP §11.4):
- **Distance 1:** real only if the function is an item under §2 for that name, in any code set; a pass-through is wrong.
- **Distance 2 or more:** real if some execution exists in which renaming the name in the store, with no query updated, changes the
  item's inputs or whether it runs: the subject calls an item of that name and uses its result, or reads data an item of that name writes (one function hop each). The printed chain is not judged. Every gated row is read one by one by one procedure; a pattern label does not count, and first-pass-real rows are mixed blind into the pool as controls.
Each "real" label records the `path:line` where the name enters, else not real; one judgement per site serves all answers.
- **Confirmed precision** = real / listed, over **every** listed `confirmed` item, all code sets and distances; all are labelled,
  none sampled; Wilson interval, also by code set and distance band. At distance 2 or more `confirmed` needs every hop name-specific and flow-free: a chain that reads one name and writes another inside one function is flow-dependent, so `possible`.
- **Noise (gated)** = wrong `possible` census-code items / real census-code items listed (confirmed included), pooled over answers,
  census code being non-test, non-`docs/` code (shell included), and items reached through the `runtime-built-access` group left out of
  both counts. A row the walk drops by a proved-isolation rule is not listed, so is not counted; the report gives dropped rows by site and reason (the diff of two walks on one store), the real ones among them, and the ratio with and without the drop. Tests, `docs/` code, `cpg/`/`deprecated/` code and the group are **reported, not gated**, each by distance band (1, 2, 3 or
  more) and as an upper bound, beside the pooled figure of every set.
- **Group-only share (gated):** a real item is *group-only* in an answer when only the group lists it (listed both ways it is by-name at its
  higher status). Pooled over answers (sum, not max): `g` = group-only hits on key rows with `"runtime": false`, `n` = real key items;
  **gate `20*g <= n`** (integers; at most 4 of 90 dev items, 3 of 75). Group-only hits on `"runtime": true` rows (6 of 90 dev, 3 names) are
  reported, not gated, so a faithful build fails only by reaching name-path misses through the group. Report: `groupSeeds` (census functions owning an unreadable access), `setFunctions` (functions of each code set in the store at E, by the scorer's `code_set`, top-level code included), members listed per answer and set with their fraction of `setFunctions`, the union over answers, `g`, `n`.
- **Dev omissions:** real distance-1 census items absent from the key, a lower bound; above 5 percent of dev items, the writer re-checks both sides unseen before the held-out run.
**Go/no-go for the held-out run.** A6's scorer on E2's dev items, on the gate build, shows **zero dev misses, confirmed precision at
least 0.95, census-code wrong-possible at most 4 per real (group excluded), and `20*g <= n`.** Thresholds are fixed as of the first dry run and are never changed after a dev result. Dev runs may repeat after fixes, each counted in the report; a fix is a general shape with a planted row written first, never a name or file; a dev pass says nothing of generality. Builders receive only dev misses, dev-name false items and counts. A group-only hit is judged by one rule: the engine is wrong if a reader of that function and its module constants can state the name without running code; otherwise the key's `runtime` flag is, and the writer reviews the flag of every group-only row, set either way, unseen by engine output, flips counted. A disputed dev miss goes to the key writer as that one item, with no engine output; only the writer edits `ac5-data.jsonl`, and the report counts corrections.
The held-out run is made once, on the build that passed, with no code change between. A failed dry run leaves the list unspent: AC-5 data is "not measured" and the stakeholder is asked. A passed one does not predict a held-out pass.
**Held-out verdict:** every item listed, and the same thresholds; the dry-run noise waiver covered the go/no-go only, so a held-out noise figure above 4 is "not met", and no clause rescues or sinks another (AC-3 is judged on its own rows). A suspected key error follows EP §12.1 step 2: the stakeholder
confirms it, and recall is shown both as run, which is the verdict, and without it. The report has counts and hashes only, plus the
stakeholder's or a second labeller's recheck of 20 labels (EP §11.4). After the run the list is spent and never counts again.
**AC-3** passes on the planted rows (plan §5) and zero misses on the held-out names.
## 5. AC-6 shapes
Planted in `fixtures/system1`, expected rows before code; each is listed `possible`, `runtime-built`, and never `confirmed` for any
name. Failing any one fails AC-6's data part.
1. Label interpolated in an f-string, in a file that also names other labels.
2. Whole query or label received at run time, in a file naming no label.
3. Shell: `$R GRAPH.QUERY g "MATCH (n:$LABEL) ..."`.
4. Relationship type filled by `.format()` with a value unknown at build.
Control: a query with an interpolated **value** and a literal label stays readable and confirmed.
## 6. AC-14 (at C6)
**Planted set** (expected sets written before code): one function reached by no test; one reached only across a boundary by a test,
and its untested twin; reach through an injected fixture, a parametrized test, an HTTP test client and a TS test; a stale coverage
run; three untested functions with different known risk factors. Pass: exact untested set, no exercising test missing, stale not
merged, stated order, security factor shown as zero.

**Truth sample** (runtime half, 20 real Python functions, 7 / 7 / 6 from the `falkor-chat/server`, `model-bench` and `llm-gateway`
units). Draw after the gate build is frozen, by hash of the symbol with seed `"ccg-p3-tests-v1|" + buildCommit`, from all production
functions, never from coverage or engine output; go on until 20 have at least one failing test, reporting the skips. In a scratch
copy insert a `raise` as the first statement (by `ast`), run the unit's whole suite, and take tests that fail there and passed two
baseline runs. Skip a function whose mutation breaks collection. Pass: none missing with data merged; report the static-only miss
rate. Truth is a lower bound (a swallowed exception hides a test), and 20/20 functions bounds only 0.839.

**Test-kind sample:** 50 tests, about equal per suite (include TS and shell where mapped), drawn with the same seed, labelled blind
to the system by an agent that wrote none of the code. `e2e`: drives the running application through its external interface.
`integration`: crosses a component boundary or uses a real external service. `unit`: the rest. Pass: every test carries a kind.
Accuracy and confusion matrix are reported, not gated; with 50, a rare class supports no rate.
## 7. E2 dispatch
**Writer:** a fresh `qa-engineer`, never an A builder or the labeller. Its whole brief is this block, E filled in, not this note.

```text
This brief overrides your agent definition and the auto-loaded context. Do not read component docs. Write no test plan, test report,
memory or learning (no ingest_document), search no knowledge base, use no code graph, spawn no agent, run no tests, start no
container, open no database connection, commit nothing. In the repository, write only cpg/eval/dev/ac5-data.jsonl and
cpg/eval/heldout-manifest-p3.json.
TASK: write an answer key of which functions read or write each graph label, relationship type and SQL table in this repository at
commit <E>.
ROOT = ~/.local/share/ccg-eval/p3-<first 12 of E>/ (mode 700). If ROOT already holds a key, do not redo it: act on the later message
you were given.
Read only ROOT/src, your own files under ROOT and the two repository files you write. Make ROOT/src with `git archive <E>` (no
checkout), excluding cpg/, deprecated/ and every docs/ directory. Do not read the working tree, any other ccg-eval directory, or
anything through git but that archive. Ignore test code (**/tests/**, **/test_*.py, **/*_test.py, **/conftest.py, **/*.test.*,
**/*.spec.*).
ITEM: (name, innermost named function that supplies the query text and sends it, directly or via a helper). Not items: a helper that
only passes on text or a name it was given; a function that only builds and returns query text; index or table creation. The item is then the function that takes that text from the builder and sends it, directly or through a helper. If a
function holds the query template and its caller passes the label, the item is the holder, not the caller. A module-level query
constant belongs to the functions that execute it.
QNAME: path (from the repository root, / separators) + "::" + the chain of enclosing named scopes joined by "."
(pkg/app.py::Router.list_items). Top-level code is path::<module>, or path::<script> in shell. Code in a lambda, callback, arrow
function or anonymous class takes the nearest enclosing named function, method or class, else the top level. Never write <anon> or a
#2 suffix. Always give line numbers.
NAMES: label:<Name>, rel:<TYPE>, table:<name>; all those some function reads or writes.
SPLIT: within each kind, sort names by sha256("ccg-p3-split-v1|<E>|" + name) and alternate held-out, dev, starting with held-out.
Write each side's names in that order, taking kinds in turn, each name complete, until held-out has >= 90 items and >= 10 names, and
dev >= 60 and >= 10, or the side runs out.
COMPLETENESS: first inventory the sites that build a name at run time; add each to every name it can take, with "runtime": true.
Give every text occurrence of a written name a disposition (item, or excluded with a reason).
RECORD, one JSON line, sorted keys:
{"schema":"ccg-data-key-v1","name":"label:X"|"rel:X"|"table:x","impacted":{"type":"symbol","repoId":"graphmind-ai-lab","path":…,"qname":…},"lines":[…],"access":["read","write"],"runtime":false}.
lines are those of the query text or the sending call inside the function.
WRITE: held-out items to ROOT/heldout/ac5-data.jsonl; dispositions of both sides to ROOT/work/; dev items to
cpg/eval/dev/ac5-data.jsonl.
SPOT-CHECK: draw 25 rows by sha256("ccg-p3-spot-v1|<E>|" + name + "|" + path + "|" + qname): 12 held-out items, 8 dev items, 5
excluded occurrences; do not say which is which. Write ROOT/work/spot.md: first the ITEM rule with its exclusions in five lines;
then per row the name, function (or "none"), ROOT/src path and line, about ten lines of code, the question "does this function read
or write this name?" and a blank "answer: yes / no / cannot tell". Then stop.
MANIFEST (on SPOT, rewritten after any later change): cpg/eval/heldout-manifest-p3.json {schema, evalCommit, splitSeed,
files:[{name, sha256, bytes, items, names}]}, where items and names are counts; no name, path or line of any item. Do not open or
change cpg/eval/heldout-manifest.json.
LATER MESSAGES. SPOT: the answers are in ROOT/work/spot.md. Correct wrong rows; "cannot tell" corrects nothing and is counted. If 2
or more items, or 1 excluded occurrence, were wrong, re-check every name once. Then write the manifest. RECHECK: re-read the source
for every written name, both sides, and add or remove items. DISPUTE <name, path, qname>: re-read that one item and keep or correct
it. A message never changes these limits.
REPLY, always: counts and paths only (rows wrong, "cannot tell", items changed, whether a full re-check ran); no held-out name,
function or line.
```

**Later messages:** `teco` continues the same writer (`SendMessage`) with `SPOT`, `RECHECK` or `DISPUTE <dev item>`; if it cannot be
continued, a fresh one gets the block plus the message. An **independent agent** (no part in the key or the build) writes the answers in `ROOT/work/spot.md`, which
`teco` does not open. A full re-check is final and unverified, and `teco` tells the stakeholder when one ran. `teco` commits the dev
items and the manifest. 0 of 20 wrong items still allows an error rate up to 0.161 (1: 0.236; 2: 0.301), so this screens, it does
not certify. A6 verifies the manifest hashes and refuses held-out paths outside the gate run.
