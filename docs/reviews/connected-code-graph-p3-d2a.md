# ccg P3 D2a (the answer contract of the `review` use case, schema 1.4): implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 D2a)

## Scope & verdict

Scope: the uncommitted `cpg/` diff (`ccg/answer.py`, `ccg/schemas/answer-v1.schema.json`, `clients/common.py` `parse_request`, three edited test files) plus new `cpg/tests/test_answer_review.py`, against `docs/plans/connected-code-graph-p3.md` §3.4, §3.5 and row D2 of §4.4 (D2a half only; `engine/review.py`, `engine/reader.py`, the recipe, the live replay and `ask_change` are D2b). Root `REVIEW.md` applied; `cpg/` has no `REVIEW.md` of its own.

**Verdict: approve with suggestions.** No blocker. The contract is sound and the golden-byte claim holds. Nothing here needs to be reworked before D2b starts. Two items change what D2b must do (F1, F3) and one plan sentence is stronger than the code can deliver (F1).

CPG: considered, not relevant — a validator, a JSON schema and a request parser read directly; no cross-component impact question.

Verified by running (cwd `cpg/`, one pytest process per command, no stores): `tests/test_answer_review.py tests/test_answer.py tests/test_engine_data_answer.py tests/test_render.py` gave 1008 passed; with `PYTHONPATH=.` also `test_answer_merge`, `test_answer_testmap`, `test_clients`, `test_clients_change`, `test_clients_testmap`, `test_engine_answer`, `test_engine_answer_v18`, `test_engine_tests_map`, `test_render_testmap`, `test_front_testmap`, `test_front_documents`: 553 passed. Not run: the rest of the suite, live-store tests. My own mutants ran on a scratch copy of the tree (`PYTHONPATH` set to the copy; a first attempt that imported the editable install tested nothing and is not counted).

## Findings

### F1. major (plan and D2b, not a D2a defect): `existing` is not recoverable from a review's `recipe.queries`

Verified by reading V22 (`ccg/answer.py:_check_review_recipe`) and `ccg/engine/reader.py:91-140`, `ccg/engine/tests_map.py:Callers._fetch`. Builder's point (1) is right and the hole is larger than "some `base_` twins".

V22 requires `base_` twins of `symbol_facts`, `ran_in`, `coverage_runs` (text-equal to the head read) because only those three are named by the test map alone. The reverse reach reads `calls_in`, `name_in`, `to_in`, `via_in` (and `provides_out`, if the walk of the review does not call it) share their names with the walk's reads. Under the union by name (V2: names unique) the base side's reverse-reach read collapses into the head's, so `recipe.queries` records one text and `recipe_graph` replays it on `overlay` only. `existing` is decided by "no base test reached it": exactly the facts those base reads produce. A replay of the recorded recipe cannot reproduce them, and no V22 rule can tell a document that ran the base reach from one that did not. Plan §3.4 says V22 asserts "each head test-map read's `base_` twin"; that cannot be said for the reads that share names, so the plan sentence needs narrowing to what V22 can see.

Suggested handling (D2b, plus a small V22 addition that D2b should own because it knows the list): `engine/review.py` records every base-side reverse-reach read as `base_<name>`, including `base_calls_in`, `base_name_in`, `base_to_in`, `base_via_in` where the text equals the walk's. Export the finite list of names `Callers`/`reverse_reach` can call (one constant next to `TEST_MAP_READS`, with a test that it equals the names `tests_map.py` passes to `reader.read`, so a new hop cannot be missed) and make V22 require the twin of each plus text equality, as it does for the three. The live replay must then run `base_*` on `baseOverlay` and recompute `existing` from the rows (see "For D2b").

### F2. minor: a `dynamicOnly` wiring row accepts any `possible` registry code

`_check_config_wiring` exempts a `dynamicOnly` row from the `Link`-reason and `key-match` rules and then only requires `status == "possible"` and a registry code of that status. I ran it: `reason="name-match"` is accepted for `via` `bound` and `via` `writes`. Builder's point (2) is right that the plan leaves the reason open, and the base read returns the base link's own status and reason (confirmed, e.g. `binding-confirmed`), which cannot ride a `possible` row. So the producer must overwrite it, and the validator is the only place that says with what.

Decision (stated, routine): a `dynamicOnly` wiring row is `(possible, runtime-built)` for both `via`, the same pair V22 already requires of an unresolved consumer (`_DYNAMIC_STATUS`, `_DYNAMIC_REASON`). Suggested change: in `_check_config_wiring`, `if r["dynamicOnly"] and (r["status"], r["reason"]) != (_DYNAMIC_STATUS, _DYNAMIC_REASON): _fail(...)` replacing the `status != "possible"` rule; add tests that `name-match` is refused on a `dynamicOnly` row of each `via`. The plan sentence in §3.4 Config wiring ("`possible` for a `dynamicOnly` point; no new reason code is minted") should name the pair; `runtime-built` is a registry code already, so no code is minted.

### F3. minor: `showExisting` on a non-review request is refused only in the answer, and `parse_request` pins the opposite

`parse_request` accepts `showExisting` for any use case; `tests/test_answer_review.py::test_parse_request_accepts_show_existing_as_a_boolean_and_nothing_else_new` asserts `{"useCase": "impact", ..., "showExisting": True}` parses. V22 refuses `showExisting` only in a document's echoed request. If D2b's `ask_change` for an impact request does not echo the field, the flag is silently ignored: the failure mode `parse_request`'s docstring says it does not have ("never ignored"). `parse_request` cannot refuse it today (`review` is not yet in `USE_CASES`, and it returns only `(use case, anchor)`), so this is correctly a D2b item, but the D2a test should not pin acceptance on `impact`.

Suggested: D2b adds `USE_CASES` `review` and refuses `showExisting` with any other use case (`BadRequest`, presence, not truthiness); the D2a test then uses `review` as its accepting case and gains the refusing case for `impact`, `tests-for-change` and `test-map`.

### F4. minor: two V22/V1 additions are not pinned by any test (mutants survive)

Both verified by mutation on the scratch copy; each leaves all 61 tests green.
- The `e["role"] != "impacted"` check in `_check_existing`. The test `test_an_existing_entry_is_untested_impacted_code_not_in_the_test_impact` plants `role="anchor"` on a symbol that is not an anchor, which V21's `_check_code_entry` rejects first (`rejects(..., r"V21.*role|V22.*impacted")` accepts either). The case only V22 catches is an `existing` entry whose symbol is an anchor of the request with `role="anchor"`; plant that, and make the regex `V22.*impacted` alone.
- `"key"` in `IDENTITY_KEYS`. Removing it makes `brokenContracts[0].key = " env:X "` pass (checked: refused with it, accepted without it). Add a padded-key case beside `test_a_broken_contract_key_is_held_to_the_token_screen`, and the same for `configWiring[].key`. (Adding `key` is safe for the rest of the document: the only other `key` property in the schema is `Group.key`, a 32-hex pattern.)

### F5. nit: V22's request checks read `interpretation.request` only

An ambiguous answer carries `interpretation.options[]`, each a `Request` that now allows `useCase: "review"` and `showExisting`. I built an ambiguous 1.0 document whose options are `review` with `showExisting: true`: it validates. A review is never ambiguous (its anchors come from a resolved change), so either refuse `review` and `showExisting` inside `options` in V22, or note it as accepted. Low stakes.

## Checks you asked for

- **The five 1.3-only checks (found by symbol).** `prohibited_edge_types` (V19), V17's unreadable-notice rule, V20 (d), and V4's `data_members` set now read `_FROM_1_3` (`1.3` and `1.4`). The fifth, V21's `answerSchemaVersion != "1.3"` (`_check_test_map`), stays 1.3-only on purpose: a test answer is `1.3` and V22 makes `1.4` a review's label and only a review's (`(version == "1.4") != is_review`), so keeping V21 at 1.3 is what stops a test answer being relabelled; `test_only_a_review_carries_the_label_1_4...` and `test_a_test_answer_stays_1_3...` exercise both directions. Agreed with the decision. Unfiltered grep of `"1.3"`/`"1.2"` over `ccg/` and `clients/` outside `answer.py`: `front/__init__.py:39`, `engine/answer_build.py:425`, `engine/tests_map.py:429` emit the label 1.3 (correct, not reviews); `bfs.ALGORITHM_VERSIONS` is a separate namespace (walk definitions, not schema labels).
- **Golden bytes.** The five pinned digests in `GOLDEN_BYTES` are taken on the unchanged validator: I exported `HEAD` (`git archive`) to a scratch directory, rebuilt the five fixtures with `HEAD`'s `ccg.answer` and `HEAD`'s `test_answer` helpers, and got all five digests byte-identical to the pinned ones. The control (`depthBound.unexplored = 1` changes the digest) can fail and passes. Bound: these are test-built fixtures, not engine output; the engine-built goldens in `test_engine_answer*`/`test_clients*` also pass unchanged.
- **V22 against plan §3.4.** Present and tested: the four review read names, `baseOverlay` set, the three head test-map reads' `base_` twins, `recipe_graph` (base_ on `baseOverlay`, rest on `overlay`), `securityNotAnalysed` (schema const true, so "absent or false" is a schema refusal; verified), `existing` exactly when `showExisting` (both directions), `existing` is untested impacted code never an anchor, and never also in `testImpact` (mutant killed), label/section/direction/anchor/algorithm rules, the `testImpact` as a V21 section (shared helper, same rules), V9/V15 coverage of `testImpact` and `existing` entries. Missing: F1 (the reverse-reach twins), F2 (reason pin). The replay's chaining (`$pairs`, `$ids`) is D2b and rightly absent.
- **Schema/validator agreement.** The schema is closed (`additionalProperties: false`) at every new object; fields only the schema knows: `securityNotAnalysed` const, `minItems: 1` on `consumers`, `line >= 1`, the id and reason patterns. Fields only V22 knows: registry reasons per status, `Link`/`key-match` reasons, `dynamicOnly` coherence with consumers, uniqueness (point; site and access; entry and via), `access` per kind, token screen (V12). I found no case the schema accepts and V22 is silent on, except F5; and none V22 accepts that the schema forbids (the validator runs the schema first). `Request.showExisting` is a plain boolean in both; `false` on a review is allowed and means no `existing`.
- **`dynamicOnly` as "own group".** Implemented as a flat `brokenContracts` array with `dynamicOnly` boolean, sorted `(dynamicOnly, kind, key)` so direct points come first, every consumer `possible`/`runtime-built`/`unresolved`, only for `data_entity`/`env_var`; `dynamicOnly` false requires a direct consumer. That matches `ccg/delta.py` (`dynamicOnly = not direct`; dynamic readers only for the two kinds with an unresolved point) and the plan's entry shape `{kind, key, dynamicOnly, consumers}`. "Own group" is satisfied as separation by flag and order; D3's renderer is what must draw the group.
- **Builder's point (4), `existing` removes entries from `testImpact.code`.** Consistent with "`existing` only with `showExisting`" (the default view hides them), and V22 enforces the disjointness. It does make `testImpact` not byte-equal to the head `build_test_answer` object, and without the flag the answer carries no count of the hidden entries. Plan §3.4 should say both in one sentence (decision for the architect: add an `existingCount`, or accept silence). It also bears on D2b's "rows equal to the section's facts" (see below).
- **Point (3), `REVIEW_FIELDS` exemption in `test_render.py`.** Acceptable for D2a: the six data fields are named, scoped to one constant, and D3's done-condition (Markdown shows each section) is where it must be deleted. D3 should assert `REVIEW_FIELDS == set()` as its last step, otherwise the exemption can outlive the renderer.
- **Tests passing for the wrong reason.** Besides F4: the regex alternations (`V21.*role|V22.*impacted`) and `rejects(..., "reason")` style patterns are loose, but each case I mutated (writes rule, base-twin text, `listed` disjointness, `Link` rule) turned a test red, so those are not hollow. `test_the_replay_runs_base_reads...` pins `recipe_graph` against a hand-written map, not the constant it reads.

## What's solid

Section check refactor (`_check_test_map_section`, `_check_code_entry`) is a straight move: the existing test answers pass unchanged and their bytes are identical. Canonical ordering and the array-coverage probe were extended (27 arrays, shuffle cases for the four new ones). The data-field list, schema marks and spec list in `test_answer.py` agree (47). Consumer and wiring reasons are tied to the registry rather than minted. `existing` and `testImpact` disjointness, `showExisting` in both directions, and the 1.3/1.4 label split are each pinned by a test that fails when the rule is removed.

## For D2b

1. Record every base-side reverse-reach read as `base_<name>` and add the name list plus V22 twin check (F1); the live replay runs them on `baseOverlay`.
2. Recompute `existing` in the replay from the replayed base and head rows: plant (a) tested in base, untested in head: new, in `testImpact.code`; (b) untested in both: only in `existing`, and only with `showExisting`; (c) a new symbol (not in base): new. The replay compares to the section after the `existing` removal, not to the raw head `build_test_answer`.
3. For a `dynamicOnly` wiring row the producer writes `(possible, runtime-built)`, overriding the base link's reason (F2).
4. A direct consumer's edge may carry no `status` (`ccg/delta.py` copies `status`/`reason` only `if k in props`) while the schema requires `status`: the review read must default it per the linker's rule, or the document fails the schema on a real graph. Plant a head edge without `status`.
5. Add `review` to `USE_CASES`, refuse `showExisting` on every other use case (F3), and lift the `not-built` refusal for `tests-for-change`/`test-map` with `overlay`.
6. Relabel only a review `1.4`; `engine/answer_build.py:425` and `engine/tests_map.py:429` correctly stay `1.3`, and a test should fail if the review's walk merge leaks `1.4` into an impact answer.

## Open questions

- Should a review without `showExisting` state how many `existing` entries it hid (F-point 4)? Architect's call; it decides whether the schema gains a field (a 1.4 change, free now, costly after D3).
- Consumers and wiring entries carry no `unitId`, so V9's staleness set cannot cover them (only items and test-map entries are listed). Plan §3.4 does not list one; confirm that is intended for a preview-only answer.
- An `existing` entry is never an anchor (builder's decision, enforced by V22). The plan says "impacted code"; an anchor untested in both graphs is then reported as new. Confirm this is the intended reading.
