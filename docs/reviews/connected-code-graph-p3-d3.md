# ccg P3 Part D, gate D3 (D3a front, D3b renderer, MCP and CLI)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 D3)

## Scope and verdict

Reviewed the uncommitted diff under `cpg/` against `docs/plans/connected-code-graph-p3.md` section 3.4 (Routing), row D3 of 4.4, and the "For D3" lists of `docs/reviews/connected-code-graph-p3-d2a.md` and `-d2b.md`. D3a: `ccg/front/{draft,parsers,resolve,__init__}.py`, `grammar/interpret.json`, `prompts/interpret.txt`, the `test_front_*.py` edits and new `test_front_review.py`. D3b: `ccg/render/{__init__,common,markdown,text}.py`, `clients/mcp/server.py`, `clients/cli/main.py` (help text), `test_render.py` and new `test_render_review.py`. No `REVIEW.md` exists at the root or under `cpg/` (checked). Nothing was edited in the tree. Mutants ran on a scratch copy only.

**Verdict: approve with suggestions.** No blocker. The routing is correct on every phrasing I tried, and the fencing held under hostile input. Two real weaknesses sit in D3b: a wrong "not measured" caveat on a measured function (F1), and the `stillWired` wording is not pinned to the right row (F2). D3a's plan-named prompt change has no test that fails if it is reverted (F3). Fix F1 and F2 before D3 closes.

CPG: considered, not relevant — a small uncommitted diff read directly and exercised by running it; no call-graph question arose.

Checks run (cwd `cpg/`, one pytest process at a time): front files (`test_front_review/parsers/prompt/interpret/resolve/documents/testmap`) 311 passed; render files (`test_render`, `_review`, `_testmap`, `test_answer_review`) 292 passed; clients and front-client files 231 passed. I did not run the full suite or any live store.

## Findings

### F1 (major): the stale-run caveat tells a measured function that it was "not measured"

`ccg/render/common.py:486`, `caveat()`: `STALE_RUN_TEXT if e["repoId"] in stale else (None if e["runtimeData"] else NOT_MEASURED_TEXT)`. Two faults, both executed.

1. **Order.** The stale test comes before `runtimeData`. A repository can list a merged run and a stale run (`read_runs`, `engine/tests_map.py:105-123`, one row per `CoverageRun`, nothing makes the repo unique). I built a valid doc (`validate` passed) with `runs=[merged roots=svc, stale]` and an untested entry `svc/m.py` with `runtimeData: true`. Output: `svc/m.py::measured ... ; not measured: the coverage run of its repository is stale and was not merged`. The merged run did measure it, so "untested" is the true and useful answer and the line reverses it.
2. **Fixture is unreachable.** `test_a_stale_head_run_puts_the_stale_caveat_beside_an_untested_entry_that_has_runtime_data` plants `runtime_data=True` with a stale-only repository. A `neither` entry has no `RAN` edge, and `runtime_data()` (`answer.py:581`) gets `True` only from a merged run of that repo, so that state cannot occur. The test pins the one branch where the code is wrong. D2b's instruction was the reverse: stale run beside `runtimeData: false` entries.
3. **Scope is the whole repository.** Mutant R2 (`if e["repoId"] in stale` replaced by `if stale`, so a stale run in repo A marks repo B) survives all 217 render tests: no test has two repositories.

Fix: `None if e["runtimeData"] else (STALE_RUN_TEXT if e["repoId"] in stale else NOT_MEASURED_TEXT)`. Rewrite the test to a `runtime_data=False` entry beside a stale run. Add (a) a repo with a merged run and a stale run whose measured untested entry carries no note, and (b) a second repository without a stale run whose entry carries `NOT_MEASURED_TEXT`, not the stale text. Name the assertions that go red: (a) the swap mutant R1, (b) mutant R2.

### F2 (major): no test pins `stillWired` to the right row

Mutant R4 (swap the two strings in `STILL_WIRED_TEXT`) survives. `test_still_wired_says_the_entry_is_still_present...` renders one `still=True` and one `still=False` row and asserts only that both phrases occur somewhere, so an inverted mapping passes. This is the exact wording D2b F4 asked for. Fix: tell the two rows apart (the helper's `tag="e2"` already gives a different entry id; give them different `keyPath` or `line`) and assert each phrase is on its own row's line.

### F3 (major): the plan-named prompt change, and the readings-level grammar enum, are untested

Plan 3.4 Routing requires `prompts/interpret.txt` to stop calling code-review and test-coverage "not built yet" (root-cause and security stay). On the scratch copy with `eval/` restored (the dev-leak tests need it), these survive 311 front tests: F7 (revert the sentence to "a code review ... not built yet"), F8 (drop the `"test-map"` guidance), F9 (drop the `"tests-for-change"` guidance), and F6 (drop `"review"` from the `readings[].useCase` enum, the second of the plan's "two places"). `test_the_prompt_names_every_kind_hint_and_every_unbuilt_use_case` loops over `[BUILT, *UNBUILT]` only (now `impact`, `root-cause`, `security`), and `test_the_grammar_is_valid...` (`test_front_prompt.py:215`) reads the top-level enum only.
Fix: in `test_front_prompt.py`, assert `'"review"'`, `'"test-map"'`, `'"tests-for-change"'` are in `PROMPT`, that `"code-review"` is not described as "not built yet" there, and that `props["readings"]["items"]["properties"]["useCase"]["enum"]` equals the top-level enum. The prompt edit itself is safe: the replacement example (`root-cause` reading, PT) keeps the "an unbuilt use case in readings" and PT/EN axes tests meaningful (`test_the_examples_cover_the_axes...` passes through `root-cause`), and the dev-leak n-gram tests pass. The grammar top-level enum, `DRAFT_USE_CASES` and the prompt agree (8 values, same set); I found no other copy of the list in `cpg/` outside tests.

### F4 (minor): `summary_input` mislabels a count and leaves one unpinned

`ccg/render/__init__.py:51`: `untested tests listed: {len(rv['testImpact']['tests'])}` counts the tests the review lists (`testImpact.tests`), not untested ones; the model-bound summary reads "untested tests listed: 1". Rename to `tests listed`, and consider adding the untested-function count, the review's main figure. Mutant R21 (drop the `existing untested` line) survives; assert it.

### F5 (minor): output details with no pinning assertion

Surviving mutants, all in `tests/test_render_review.py`: R15 (drop the `[:-1]` in `review_counts_line`, which yields "2 untested.; 0 existing", a stray period), R18 (consumer reason dropped), R19 (`; dynamic access only` on a wiring row dropped), R23 (`via bound/writes` dropped), R24 (`CONSUMES`/`READS` dropped). D2b asked that a `bound` row's status and reason come from the base link, and reason is not asserted. R12 and R13 (drop the F-4 `contract_kind` / `keyPath` masking in the review lines) also survive: the planted values pass the token screen, so a review-side mask is untested. Add one exact-string assertion for the counts line and one wiring row, and plant a value that fails the screen in a wiring `keyPath`.

### F6 (minor, bound): free-text review routing is guaranteed only for what the parser and a model reply decide

Executed against `Front.precheck` with no interpreter wired: `review m.py::A`, `code review m.py::A`, `m.py::A review`, `review: m.py::A`, bare `review`, `code-review`, `review branch x`, `review branch --help`, `range v1.2.3..v1.2.4`, `review range a....b`, case variants and a pasted diff all return the typed `not-built` with the preview pointer. Free prose (`review my changes`, `can you review this diff`, `code review of branch x`, `peer review`, `reviewed by m.py::A`, `please review m.py::A`) returns `not-built` too, but with the "needs the interpreter" message and no pointer; with a model wired, the outcome is the model's (pointer when it emits `review` or `code-review`, impact when it emits `impact`). The plan accepts this (free-prose accuracy is AC-24), and `test_a_sentence_with_the_word_is_answered_as_impact_through_the_model` is a stub that returns impact, so it proves only that the front does not refuse an impact reply. State that bound where the row's "a test fails if it is silently answered as impact" is read: no deterministic test can cover free prose.
Near-misses answered as impact: `impact review()`, `impact review.handler`, `review.py`, `review/m.py::A`, `review.py::A`, `m.py::review`, `impact m.py::review`. `review m.py::review` and `m.py::review review` are reviews (the word plus an anchor named `review`), as intended. `RCA`, `Security m.py::A` stay `root-cause`/`security`, without the pointer.

### F7 (minor, carried from D2): the renderer emits one line per consumer, unbounded

`_broken_lines` has one line per `WAS_CONSUMED_BY` edge, and neither `engine/review.py` nor the schema caps `consumers` (`minItems: 1` only; D2 does not dedupe). A removed endpoint with thousands of call sites gives a report of that many lines, in the MCP result and the saved Markdown. The 500-character fence bounds each value, not the count. Consider a cap with a disclosed remainder ("N more consumers not shown") as `possibleTestsNotListed` does, or record it as a known limit.

### Nits

- `_render_review` (both renderers) leaves a digit-leading line unbulleted, so "0 existing untested functions not shown ..." is the only unbulleted line in its section.
- "1 broken contracts" (`review_counts_line`) has no singular form.
- `question.strip().rstrip("?.!")` in `parsers.py:197` is dead for the ref regex (`\S+` eats a trailing mark; mutant F11 survives and is equivalent). Harmless.
- Plan row D3 names `test_front_resolve.py` (`directions`) as flipping. `directions` did not change; the flipped test is the forced `...with_a_review_reading_is_not_built...` one. Every other flipped test is one the plan names (`test_front_prompt.py:215`, `test_front_interpret.py:413-427` both loops, `test_front_parsers.py:61,99`, `test_front_documents.py:132`); nothing unnamed flipped.

## Verification of the brief's points

- **D3a routing and controls:** done above (F6). Control: `security` and `root-cause` stay "not built in this phase" without the pointer, in the parser, resolver and model routes (`test_security_and_root_cause_stay_not_built...`; mutants F1, F3, F4, F5, F10, F12, F13 are all killed).
- **Grammar consistency:** both `useCase` enums, `DRAFT_USE_CASES`, and the prompt agree; the readings copy is not pinned (F3). Cache keys: the prompt and grammar hashes come from the files, no literal pin exists in tests, so the keys change as the plan says.
- **D3b sections in both renderers:** every section is present in Markdown and text (R10, R11, R16, R17, R22 killed). Output read in full: heading, counts line, broken (direct, then dynamic group apart with its "built at run time" sentence), test impact (all test-map sections prefixed), wiring, existing (count always, list on `showExisting`), security.
- **F-3 fencing:** I planted, into every one of the six review data fields (kinds `mcp_tool`/`data_entity`, unmasked): backtick runs, CRLF with `# H` and `- b`, `a|b`, `<script>`, `<b>`, `[click](http://evil) ![i](u)`, a 10,000-character value, right-to-left and zero-width characters. All render inside one code span with escaped control characters, longer fences for backticks, and the 500-character cut (`...[+9500]`); no raw markup outside a span, in either renderer. `http` keys and `keyPath` are rejected by validation (V12) before they reach the renderer when hostile. `REVIEW_FIELDS` is gone from `tests/` and `ccg/`, and `test_every_data_field_occurs_in_the_output...` now asserts `set(planted) == DATA_FIELDS - TEST_MAP_FIELDS` over a `rich()` document that carries the six review fields, and passes, so the exemption is really removed.
- **Caveat logic:** F1. **`stillWired` wording:** correct text, unpinned (F2). **`dynamicOnly` group, `existing`/`existingCount`:** correct and pinned (R5, R14, R17 killed). **summary_input:** counts only, no key or path (tested); label fault F4.
- **MCP bytes equal CLI bytes:** `test_a_review_by_mcp_and_by_cli_is_the_same_bytes...` runs both with and without `showExisting`, and the `showExisting`-outside-a-review and review-without-overlay errors are identical at both; I read the test and it asserts byte equality of the success text and the error text.
- **D-9 sentence:** "Untested is unproven where tests run out of process (a subprocess or another service): coverage does not measure them." matches `docs/test-reports/connected-code-graph-p3-c2-report.md` D-9 ("out-of-process execution is not measured", "process-launching tests may exercise code unmeasured"); "another service" is a mild extension of "out-of-process". It appears once, in the Runtime data section (R9 killed). The report's D-9 is about missing tests in `tests-for-change` with cause "partly unresolved", so the sentence states only the part the report confirmed.
- **Mutants:** 14 front (11 killed; F6, F7, F8, F9 survive, F11 equivalent) and 24 render (15 killed; R2, R4, R12, R13, R15, R18, R19, R21, R23, R24 survive). Builders' counts (10 and 20) are consistent with a set that left the survivors above unprobed.
- **Tests that pass for the wrong reason:** the stale-caveat test (F1), the `stillWired` test (F2), `test_a_sentence_with_the_word_is_answered_as_impact_through_the_model` (F6).

## What is solid

The typed-refusal design: one `REVIEW_POINTER`, one canonical alias map applied in one place (`_canonical` in `refuse_unbuilt`), so the parser words, the diff surface, a model-emitted `review` or `code-review`, and a `review` reading beside a built use case all end in the same error before any read. Fencing is uniform (every value goes through `data()`/`fence_data`) and survived every hostile value I tried. The shared `_tm_sections` refactor leaves the test-answer renderers byte-for-byte as before (all 292 render tests, including the test-map ones, pass). The prompt edit is minimal and keeps the examples' axes intact.

## Open questions

None that block. Decision for the owner: F7 (cap or document unbounded consumers) is a D2 carry-over; this review leaves it with `teco` to route.

### Proposed REVIEW.md lines

None. (F2 and F5 are instances of the existing "mutate each element alone" and silent-argument bars.)
