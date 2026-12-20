# Dashboard problem guidance: implementation gates

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0056 · **Item:** `GAL-F0056`

Per-unit implementation gates of the guidance round (plan `docs/plans/dashboard3.md` §5; plan review `docs/reviews/dashboard-guidance-plan.md`).

## G1

### Scope and verdict

Commit `45ff3eb6` (`dashboard/dashboard/model.py`, `checks/drift.py`, tests, fixtures, `gen_fixtures.py`) against plan §5 G1 and §6 G1 tests (1)-(10), requirements FR-15/AC-13 (`paths` clause). `REVIEW.md` read (root; no `dashboard/REVIEW.md` checked). The dirty G2 files in the working tree (`web/*`) are out of scope.

**Verdict: approve with suggestions.** No blocker, no major. The contract holds under execution; one plan test (10) is a value pin, not an identity check (m1).

CPG: not applicable — a small Python unit gated by execution and mutation, no graph consulted.

Checks run: full suite `dashboard/.venv/bin/python -m pytest -q` from `dashboard/`: **984 passed, 20 deselected** (live). Mutants ran on a copy under the scratchpad (siblings symlinked), never on the tree.

### Findings

**m1 (minor) — test (10) does not test "the one constant".** `test_the_listing_cap_and_the_validator_cap_are_one_constant` asserts `dash_drift.MAX_LISTED == model.MAX_PATHS == 20` (`tests/test_drift.py`). Mutant `MAX_LISTED = 20` (literal, `drift.py:28`) over `tests/test_drift.py`, `test_model.py`, `test_web_page.py`, `test_compose.py`: **188 passed, survives**. The implementer's "M13 killed by a different test" is right: the kills I reproduced are value pins (`MAX_PATHS=21` reddens that test and `test_paths_limits_are_the_documented_numbers`; `MAX_LISTED=19` reddens four tests). Together they pin both numbers to 20, which is a real guard against drift today, but it is a pair of values, not identity, and a literal 20 stays green until someone changes one number. Identity cannot be proved by value; either say so in the test's name (`..._are_both_20`) or assert on source (`inspect.getsource` / AST: `MAX_LISTED` assigned from `MAX_PATHS`). Low stakes: the two caps cannot diverge unnoticed because each value is pinned.

**m2 (minor) — validator and producer disagree on padded whitespace; the docstring says they do not.** `_whole` docstring: "validator's own predicate" (`drift.py:41`). Executed (`is_whole_path` vs `_whole`, 2,352 single-character probes plus length edges): they agree everywhere except **U+0020 at the start/end or doubled** — `"a  b.md"`, `" x.md"`, `"x.md "` are `is_whole_path` True (printable) and `_whole` False (the extra `plain(...) == path` leg, which collapses whitespace). That leg is what excludes plan test (6)'s "two spaces", so it is needed and correctly killed (`no-plain-eq` mutant reddens `[two-spaces]`). The consequence is only that the validator is weaker than the producer: a directly constructed `Finding(paths=("a  b.md",))` is accepted, and no test says whether that is intended. The page receives only producer output, so no live failure. Fix: word the docstring as "stricter than the validator: also whole-word (no padded or doubled spaces)", and add one `test_model` case documenting that the validator accepts `"a b (c); d'e.md"` but leaves collapsed-whitespace to the producer (partly there already).

**m3 (minor) — `tests/test_web_page.py` one-line edit: justified, slightly loose.** `assert set(f) - {"paths"} == set(gfinding)` is outside the plan's G1 file list, but required: regenerated `state_kinds.json` now carries `paths`, and that test would otherwise be red with G1 alone (the plan's own done-condition regenerates it). Judged acceptable and flagged to G2's owner (that file is G2's). It loosens the golden-schema test: `paths` may appear on any finding. Suggest G2 tighten to `if "paths" in f: assert f["kind"] == "graph-drift" and isinstance(f["paths"], list) and all(isinstance(p, str) ...)`. `test_model.py`'s golden-shape edit (`optional = {"paths"}`, `finding_keys - optional`) is sound: the final `finding_keys == fields(Finding)` and `test_finding_json_declares_paths_as_not_required` still guard the declaration; a nit is that `optional` is hand-listed rather than read from `FindingJson.__optional_keys__`.

**n1 (nit) — `_paths` builds the whole tuple before slicing** (`drift.py:50`): `tuple(... for d in drifts if _whole(d))[:MAX_LISTED]` calls `plain` for every drift (thousands after a mass change). Linear and cheap, but `itertools.islice` stops at 20.

**n2 (nit) — `json-trunc` mutant (`list(f.paths)[:3]` in `finding_to_json`) is killed only by the fixture-freshness test.** `test_json_omits_paths_when_empty_and_carries_them_otherwise` uses two paths; use 20 so a unit test owns it. Other `finding_to_json` mutants (always-emit) are killed by three tests.

### Checks by execution (all passed unless noted)

- **Three-way agreement:** `is_whole_path`, the `Finding` validator and `_whole`, over U+0000-U+02FF plus U+00AD, U+200B, U+202E, U+2066, U+E000, U+FEFF, U+2028/9, U+0085, U+00A0, U+3000, U+1F600, U+D800/DFFF, U+FFFE, U+10FFFF in three positions each: validator == predicate on all; `_whole` differs only on padded U+0020 (m2). Length: 199/200 whole, 201 not; 200 two-byte code points whole (code points, not bytes). U+00AD, U+E000 and lone U+D800 are absent from `paths` and `collect_drift` does not raise; the words keep them via `plain`.
- **Parse-error in BOTH findings:** mutant dropping the `does not parse` leg reddens `test_a_parse_error_file_is_absent_in_both_findings`; the exclusion is in `_whole`, so one place serves both findings. Unfiltered-per-finding mutants (execution only: `test_paths_stay_repo_relative_and_controls_are_stripped`; waiting only: `test_the_waiting_finding_counts_and_lists_only_the_sources_waiting_reads`) are each killed. The prefix `startswith("does not parse")` matches the producer's only wording (`coordination-graph/coordgraph/drift.py:81`, and `drift.py:35` for the words).
- **Waiting variant:** carries `paths` from `behind` only; mutant `_paths(report.drifts)` is killed (`..._from_the_sources_it_reads_only`). It never touches `_state` (it reads `d.state` directly; `_state` is only used in the execution words).
- **Cap and ordering:** cap after filter (mutant slicing first is killed); 25 files give 20 paths, `count` 25, `files` ends `; +5 more`; 700-character list: `paths` unclipped (mutant deriving `paths` from the clipped listing is killed).
- **Validator mutants:** kind guard, cap guard and entry guard each removed alone: each reddens its own `test_model` test; tuple conversion removed: `test_a_finding_built_directly_holds_paths_as_a_tuple` red; `isprintable` dropped: `[soft-hyphen]` red; `PATH_MAX=201`: red.
- **Byte identity:** `git diff HEAD~1 HEAD --stat -- tests/fixtures` lists only `state_drift.json` (new) and `state_kinds.json` (+20 lines, only `paths` arrays on the two `graph-drift` findings). `state_golden.json` and `state_kinds_unreadable.json` untouched; `test_snapshot_json_matches_golden` green and reddens when `paths` is always emitted.
- **`schemaVersion` honest:** stays 1; `paths` is `NotRequired`, absent when empty, and `app.js:356` gates on `=== 1` without rejecting extra finding keys, so old and new pages interoperate. No change to a required key or type. `server.py:331` uses `json.dumps` default `ensure_ascii`, so a lone surrogate in the words serializes (checked; `ensure_ascii=False` would raise, but the fixture generator only uses it with surrogate-free names).
- **Redaction and leak:** `paths` entries equal `plain(path, 200)` by construction, so they equal what the words show and are never redacted — consistent with `waiting.plain` ("never redacted") and FR-12 paths. Not "nothing the clipped text did not": `paths` deliberately carries up to 20 whole names where the 600-character `files` clip would show fewer (plan test 4). Same data class (repo-relative names the words already list), same authenticated surface; no objection, but state it as design rather than as "no leak" in G5's brief.

### What's solid

- One filter site (`_whole`) feeds both findings; cap applied after it; `MAX_LISTED` re-derived from `MAX_PATHS`.
- The `plain(...) == path` leg is a genuine, mutation-killed guard, not decoration.
- Fixture regeneration is gated by `test_the_drift_fixture_is_what_the_real_check_produces_now`; golden byte-identical.

### Open questions

None blocking. For G2/G5: should the page treat `paths` entries beginning `-` as words-only (plan says yes; the producer deliberately passes `-x.md`, pinned by `test_a_leading_dash_name_is_whole_server_side`)?
