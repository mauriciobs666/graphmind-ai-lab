# Review: connected code graph P3 test-map rework (pre-implementation gate)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3 C)

## Scope and verdict

Reviewed `docs/plans/connected-code-graph-p3-test-map-rework.md` against `docs/test-reports/connected-code-graph-p3-c-report.md` (D-1..D-7, Coverage and gaps, Recommendations), `docs/plans/connected-code-graph-p3.md`, `docs/plans/connected-code-graph-p3-ml.md` §5-§6, `docs/requirements/connected-code-graph.md` AC-14/AC-11, `docs/reviews/connected-code-graph-p3-c-impl.md`, and the code the plan changes (`cpg/ccg/engine/tests_map.py`, `ccg/answer.py` V21, `ccg/pipeline.py`, `ccg/overlay.py`, `ccg/manifest.py`, `ccg/assemble/rows.py` and `snapshot.py`, `ccg/refresh.py`, `clients/common.py`, `importers/coveragepy/`, `run_coverage.sh`). Root `REVIEW.md` applied; there is no `cpg/REVIEW.md`. Baseline run from `cpg/`: `tests/test_coverage_pipeline.py tests/test_coverage_manifest.py tests/test_engine_tests_map.py` = 57 passed. I ran one probe (below, F4) from the scratchpad; nothing in the repository was edited.

**Verdict: needs changes.** No single finding is data-destroying, but F1, F3, F4 and F5 each change what a step must build, and F2 leaves an AC-14 narrowing undecided. The structure of the plan (experiments first, additive schema, refuse-before-build) is sound.

CPG: considered, not relevant — a plan over `cpg/ccg/` code that has no loaded `cpg_ccg` graph; every claim was read from source or probed.

## Findings

### F1 (major, verified) — D-2: a root that is a component directory still produces false `static-only`

`run_coverage.sh:123,157` measures `--cov=<component dir>` with `omit = */tests/*, */site-packages/*`, and the plan's T5 sets roots to `llm-gateway`, `model-bench`, `falkor-chat/server`. Under those roots there are files coverage never measures, so V21's new rule gives `runtimeData: true` for code no run measured, which is the D-2 defect again on a smaller scale:
- 24 non-`test_*` helper modules under `tests/` (`llm-gateway/tests/service_harness.py`, `gwstandin.py`, `conftest.py`, ...), omitted by the rc. A helper that a test statically reaches is listed `static-only`. Several are launchers, so their code runs out of process, where coverage does not measure it.
- Python directories that are not packages: `llm-gateway/bin`, `model-bench/scripts`, `model-bench/packs/*/tools` (`find` with an `__init__.py` check). Coverage's `source=<dir>` only lists unimported files of package directories.
- The plan's justification (§2.1 table, §6 risk) says a test-reached function in an unimported file "was necessarily imported". That fails for `possible` reach: `Callers._fetch` adds `name_in` hops as possible with no import requirement, and `_code_entries` sets `static-only` for any `state == "static"` regardless of `staticStatus`.
- The rejected option's cost is unsupported: "thousands of paths". There are 83 non-test `.py` files under the three roots (`find`), about 5 KB as a property.

Fix: T5 writes package roots (`llm-gateway/src/llmgateway`, `model-bench/modelbench`, `falkor-chat/server/falkorchat`), which drops tests, scripts and bin by construction. Add to T1 that the importer refuses a root that no report file lies under, and requires normalized roots (`posixpath.normpath(p) == p`, as the manifest does for repository paths; `.`, `x/`, `x//y` are refused). T2's planted rows add a helper under `tests/` and a script in a non-package directory with a name-matched reach. Reconsider the per-file list: 83 paths is small enough to be the exact answer and removes the whole class.

### F2 (major, design) — D-3: the cap narrows AC-14 "none missing" and is decided unilaterally; its gate cannot fire

- AC-14 says the question "lists every test that exercises the changed functions, with none missing". Capping `possible` tests at 200 (7355 possible in the report, so 97 percent are cut for the hub anchors) is a narrowing. §2.2 records it as "flagged not blocking", while T7's smaller narrowing is correctly routed to the stakeholder. Same kind of change, opposite handling. Either route the cap to the stakeholder before T3, or state in AC-14's re-gate that the row is "met with a disclosed cap".
- "A truth test cut by the cap counts as missing, reopens the cap" (§2.2, T8) cannot fire on the planned sample: the raise-injection truth is a test that fails when the function raises, which executed it, so in the three measured suites it has a `RAN` edge and is `confirmed`, never capped. The cap only bites unmeasured suites (TS, shell, `claude/`, `coordination-graph/`), and the sample draws only from llm-gateway, model-bench, falkor-chat/server. State that the sample does not test the cap, and name what does (a TS or shell anchor with more than 200 possible tests, planted).
- V21 "listed possible tests are at most `possibleTestsCap`" reads the cap from the document it validates, so a mutant that raises the constant passes V21. The pin is T3's planted 1000-test case; say so, and do not count V21 as a guard of the constant.
- The 0.6 MB bound is arithmetic from the report and holds for the figures it cites (3.09 MB / 7437 = 415 bytes; (285 + 200) x 415 = 0.2 MB). But 285 is `_dir_problem`'s count (TP-012), which is not one of the five named anchors; the report gives confirmed counts only for `ConfigSource.get` (268) and `render_cell` (82). "Confirmed never capped" has no size bound for a hub with thousands of confirmed tests; say the bound is empirical for the five.
- A runtime-edge test cannot land in the cut set: `_test_entries` sets `confirmed` when `rt` is non-empty, and the cap is applied after (verified in `tests_map.py:286-305`).

### F3 (major, verified) — D-1: E2 inspects the wrong artifact and its premise is wrong

- §1 says js2cpg transpiles JSX before `jssrc2cpg`. The repository's own sources say otherwise: `extractors/joern/astgen.sc:1-10` and `javascript.py:1-8` show `jssrc2cpg` parses with `astgen` (Babel) and the normalizer already reads the Babel AST (imports, type spans). A `JSXOpeningElement` is available there regardless of what the Joern export holds.
- E2 dumps "the bundle records of `ChatView.tsx`". Those are the normalizer's output, which by D-1 contain no edge; they cannot show whether the export carries a tag. The decisive dump is the raw facts (`facts["c"]` call records) plus the astgen JSON for `ChatView.tsx`. The stop condition ("if the export does not carry it, stop and state the limit") is therefore premature: absence from the CPG routes to the Babel AST, which exists. Narrow the stop to "neither the facts nor the Babel AST carry a tag name".
- T7 omits what a normalizer change needs: `NORMALIZER_VERSION` (`assemble_bundle.py:34`, "bumped with each registered delta of `tests/slice/test_normalize_equivalence.py`") and that equivalence-test delta. Preview reuse is by `builtTree` only (`overlay._reusable`; `refresh._gate` checks no normalizer version), so a preview after T7 reuses pre-T7 bundles until a refresh. Add both to T7's files and done-condition.
- Emitting a reference for each JSX tag needs a rule for intrinsic tags (`<div>`) and for member tags (`<Foo.Bar>`); the done-condition tests one planted TSX test only.

### F4 (major, verified) — D-5: the cause is right, E1 as written cannot separate it, and the refusal would be swallowed

- I reproduced it end to end offline (scratchpad probe on `tests/test_overlay_preview.py`'s `World`, two repositories, a `coverage` key on one whose files are untracked in the live checkout): `build_preview` with a **patch** raises `RefreshError: coverage (r2): coverage-sidecar-unreadable`; the same manifest with `head=<commit>` builds. So the cause in §1 is confirmed. Correction: the first unreadable file is the **sidecar** (`_sidecar` is read before the report in `read_run`), not `coverage-report-unreadable`.
- E1 as specified calls `pipeline.read_coverage` with the scratch path as the checkout. That only shows that a missing file is refused; it passes whatever `build_preview` passes. A valid E1 goes through `build_preview` (the stub-`build` harness exists) with a patch change, and the control is the `head=` change. T4's done-condition already says "an offline `build_preview`"; fold E1 into it and drop the separate `read_coverage`-only form. Also, the real test file is `tests/test_coverage_pipeline.py`; `tests/test_pipeline_coverage.py` does not exist. No existing preview test sets a `coverage` key (grep), which is why this shipped.
- The new refusal is lost in the client. `clients/common.py:812-822` maps `RefreshError` to `PreviewFailed("the preview failed (RefreshError)")`, dropping the message, which is exactly the D-5 symptom, merely earlier. Only `PreviewError` surfaces (as `BadRequest("unusable change: ...")`, a misleading code for a missing file). T4 says "`RefreshError`/`PreviewError`": choose a typed error and have the Client map it with its message; done-condition: a `Client.preview_create` test asserts the surfaced code and the repository and path in the message.
- `check_coverage_files` repeats the escape check of `read_coverage` (`pipeline.py:76-79`). Have both call one helper, or the security property exists in two copies.

### F5 (major, verified) — T6: the override is not a two-variable change and one half would touch live state

- The plan says `Client` "already takes `work_root`" so only the manifest lacks an override. `Client._work_root` is used only by the preview (`common.py:801`, `previews`); `Client.refresh` calls `refresh_mod.refresh(self.system, scope, target=..., swap_result=..., trigger=...)` with no `work_root` and no `manifest` (`common.py:726`), and the preview's `build(...)` passes no `manifest`. With `CCG_WORK_ROOT` set, a gate's refresh would still write bundles and take the single-flight lock in the live `cpg/.ccg-work` (`refresh.py:109`). T6 must pass both through `Client.refresh` and the preview.
- `_manifest_repo_path` (`common.py:233-236`) derives the repository root as `DEFAULT_MANIFEST.parent.parent.parent`, while `refresh`/`build_preview` use `CPG.parent`. With a manifest copy elsewhere, `repo_paths` resolves to the wrong directory for `change` anchors. T6 needs an explicit repo root (or keeps `CPG.parent` and says so) and a done-condition that asserts the resolved path, not only "uses that manifest".
- Trust: a manifest copy supplies repository paths, egress policy and exclusions. The env var is set by whoever launches the server, the same trust as editing `system.yaml`, so I find no new boundary, provided the MCP tools cannot set it (they take `system` only). Say that, and that a copy keeping the live `system` name shares keys and ACL users (`atrest.hmac_key`) with the live system; the gate's isolation is the store port plus the work root, which is why the work-root half must be real.
- The coverage escape check stays intact in the plan as written (`read_coverage` unchanged). `cpg/.ccg-work/coverage` is ignored (`git check-ignore`: `cpg/.gitignore:10`). A preview discovers units from commits, not a work tree (`overlay.py` docstring); I did not trace refresh's unit read and mark that inferred. T5 must delete or replace the script's `--out must be outside the repo` refusal (`run_coverage.sh:51`); it would reject the new default.

### F6 (major, plan accuracy) — steps: parallel units share files, and two couplings are missed

- §3 Order says T2, T3, T4, T5, T6 "in any order". T2 and T3 both edit `ccg/engine/tests_map.py`, `ccg/answer.py`, the answer schema and `render/common.py`; the parent plan's own rule (`docs/plans/connected-code-graph-p3.md` §4, "One writer at a time: `ccg/answer.py` and schema") forbids it. T1 and T4 share `ccg/pipeline.py`. Serialise T2 then T3.
- T1 changes the `coverage_runs` query to width 8 (`reader.py:140`), and `read_runs` rejects any width but 7 (`tests_map.py:110`), and the query text is pinned in `tests/test_engine_reader.py:92` and the live EXPLAIN test. T1's tree is red until T2 lands; move the reader change and `read_runs` into one step, with the live reader parity row.
- A graph built before T1 has no `measuredRoots` (null). The plan does not say what `read_runs`/V21 do. Required: a run with no roots is a run with unknown scope, so `runtimeData: false`, stated in the Markdown, never an error that blocks every test answer until the next 35 minute refresh.
- T9's done-condition "rows match code" cannot fail; name the check (a grep of the README rows for each key and constant).

### F7 (major, scope) — AC-11 test-map half cannot be re-gated by this plan

The goal says the plan lets "the test-map half of AC-11" be re-gated. TP-032 (free prose) was blocked by the missing egress broker and, per the report, by the interpreter prompt and grammar having no `tests-for-change` (D2, carried in §7). No step here changes that. State that AC-11 test-map free-prose stays partial and who owns it, or add the dependency.

### F8 (major, test design) — the unrun AC-14 checks: ownership, seed, and timing

- Planted exact set (§4 row 1): the fixture and offline test are owned by the same `tdd-engineer` who implements T2 and T3. The ml note (§6) requires expected sets "written before code". Put the expected sets in a round before T2/T3 (qa-engineer or a second author) and make the later steps' obligation to satisfy them part of their rows; written inside the step, the expectations can only follow the code. The row also drops four planted cases of ml §6: injected fixture, parametrized test, HTTP client test, TS test.
- Seed: the note says `"ccg-p3-tests-v1|" + buildCommit` (with the pipe); the plan writes `"ccg-p3-tests-v1" + buildCommit`. A different string draws a different sample.
- Timing: the note draws "after the gate build is frozen" and the seed contains the build commit, so `qa-engineer` cannot "run the draw and the baselines while T1 to T7 are in review" (§4 last paragraph). Only the baselines of a fixed function set can overlap the T8 refresh, after the draw on the frozen commit.
- Trivially satisfiable: with data merged, the truth tests are runtime-evidenced by construction (F2), so "none missing" mostly measures the importer. The informative number is the static-only miss rate, which has no threshold anywhere. State that the gated figure is runtime-dominated and give the static miss rate a reporting threshold or say it is reported, not gated.
- Confusion matrix: owner and blindness are right (fresh `analyst`, no system output, same seed). Nit: the analyst who gates T1-T7 and the labeller must be different instances.

### Minor

- Snapshot id (§1): not "may". `ccg/assemble/rows.py` and `ccg/manifest.py` are in `ASSEMBLY_CODE` (`snapshot.py:30-52`); any edit moves `codeHash`, `manifestHash` and `snapshotId`. The two pinned tests compare two builds, so none reddens (verified: no literal hash). The consequence is `data_score.require_dev_result` refusing a held-out run on a different id (A8 join review F10), moot while the held-out list is spent. State "will move" and "no pinned test reacts".
- The header says D-4 and D-7 "go to the `tdd-engineer` separately": both are already in HEAD `a01a4181`. Update the sentence.
- Roots are stored on stale runs too (`rows._coverage` builds `node` before the stale branch): say T1 sets the property before the branch.
- Plan's `Extends:` pointer: the parent plan should gain `Extended by:` (header metadata; the one permitted edit).
- Run id: adding sorted roots to the id tuple (§2.1) is not needed for deduplication (the report hash already differs per report) and changes every run id; keep the tuple, or say why.

## What is solid

- Every `file:line` I checked in §1 matches the source (`tests_map.py:329`, `answer.py:1071`, `pipeline.py:65-84`, `manifest.py:58`, `overlay.py` head path, `common.py` lines 62/177/189/199/233, `render/common.py:407-412`). D-2, D-3 and D-6 causes are read correctly.
- Refuse-before-build, and reading coverage from the live checkout so a patched head lists the run `stale`, is the right shape (probe: the base side and the `head=` change pass).
- Experiments ahead of code with a stop route, additive-only schema fields, the cap applied after status, and the mutation list (root boundary, suffix, `>`/`>=`, tiebreak) are well chosen. No-op refresh and hub collapse correctly stay out.
- Figures: 415 bytes per entry, 0.2 MB and the "jump at distance 5" derive from the report's numbers.

## Open questions

1. Stakeholder: accept a disclosed cap on `possible` tests as meeting "none missing" (F2), or route it like T7's fallback?
2. Per-file measured list (83 paths) or package roots (F1)? Either closes it; the plan should pick one.
3. Who owns the AC-11 free-prose re-gate (F7)?

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, "Always check". Source: F4. "An experiment that claims to isolate a cause in a caller must run through the caller; an offline test of the callee alone passes whatever the caller passes. Name the control (the same call with the other argument shape) that makes it fail."

## Pass 2

Re-reviewed the revised plan (in place) against the code. Re-verified by reading, not from the revision text: `tests/test_normalize_name_linked.py:233`, `tests/test_self_audit_draw.py:35`, `clients/common.py:726,738,812-822`, `refresh.py:477-482`, `atrest.py:165-180`, `atrest.sweep_stale_tmp`, model-bench and llm-gateway script imports, and a `find` of non-package directories. Targeted tests were not rerun (no code changed).

**Verdict: needs changes (narrow).** Two new majors (N1, N3) are step-spec defects; everything else from pass 1 is fixed.

### Dispositions of pass 1

- F1 fixed. Package roots (verified present: `llm-gateway/src/llmgateway`, `model-bench/modelbench`, `falkor-chat/server/falkorchat`), normalised roots, a root with no report file refused, null roots as unknown, T2 planted rows for `tests/` helpers and non-package scripts. The per-file fallback has a stated trigger. See N1 for a gap the roots open.
- F2 fixed. Stakeholder answer recorded; V21 reads the constant `answer.TESTS_POSSIBLE_MAX`; the sample is stated not to test the cap; 268 replaces 285 (415 x (268+200) = 0.19 MB, holds).
- F3 mostly fixed. E2 inspects facts and the Babel AST; the stop is narrowed; tag rules added; version bump added. The bump's reach is incomplete: N3.
- F4 fixed. E1 goes through `build_preview` with the `head=` control; `CoverageInputError(RefreshError)` is mapped before the generic fall-through at `common.py:822` (the refresh side already surfaces text, `common.py:738`); one escape helper; the file name is right.
- F5 fixed with two gaps: N4.
- F6 fixed. Strict sequence T0..T6 removes the shared-file overlaps (T2/T3 on `answer.py`/schema/render, T1/T4 on `pipeline.py`, T4/T6 on `clients/common.py`); the width break and `read_runs` are one step; null roots specified; T9 is a grep. See N2 for T2's live row.
- F7 fixed (goal and §7 state AC-11 free prose stays partial, owner D phase).
- F8 fixed. T0 writes expected sets before code (all four ml §6 planted cases listed); seed has the pipe; draw after the frozen commit; the static-only miss rate is reported, not gated, and the plan says why. Nit: T0 says "committed before T1"; subagents do not commit, so `teco` commits (say so).
- Minors fixed: snapshot-id wording, D-4/D-7, stale-run roots, run id tuple unchanged. Open: the parent plan still lacks `Extended by:` (header metadata, parent's owner).

### New findings

**N1 (major, inferred from code) — files the report lists outside the package roots get a run edge but `runtimeData: false`.** `coveragerc` has `--cov=<component dir>`; model-bench tests import `model-bench/scripts/*` (`test_import_decision_pack.py:47`, `_SCRIPTS_DIR`) and llm-gateway tests launch `bin/*`. In-process, those files are in the report and `rows._coverage` writes `RAN` edges to their symbols (`filesUnmapped` counts only files with no symbol). With package roots, such a symbol has `runtimeData: false`, yet `coverageState: runtime` and a `runtime-only` disagreement (V21's `want` for `state == "runtime"` does not read `runtimeData`), and `unmeasuredAnchors` would name an anchor that has runtime-confirmed tests. Fix, in T1/T2: `runtimeData` is true when a merged run of the repository measured the path (root) **or** the symbol has a `RAN` edge; V21 states both; plan one planted row (a symbol outside every root with a `RAN` edge). Closed when a real report's file list is probed against the roots and the result is stated (paths outside `∪ roots`, with counts).

**N2 (minor) — T2's done-condition "live reader parity row passes on real rows"** needs a graph carrying `measuredRoots`, which only a 35-minute build (T8) produces. Also the A8 join review recorded that list-valued node properties through `SET e = r.p` were never run on FalkorDB. Say the T2 row is a small synthetic load into a throwaway store (a `CoverageRun` with a list property, one with none) and that T8 re-runs it on real rows.

**N3 (major, unfiltered grep) — T7's `NORMALIZER_VERSION` bump breaks a pin the plan does not list.** `tests/test_self_audit_draw.py:35` asserts `DRAW["normalizerVersion"] == assemble_bundle.NORMALIZER_VERSION`, and `tests/data/p1_05_5d_self_audit_draw.json` holds `"0.7"` (the draw is a frozen P1 gate sample; line 65 of that test pins its predecessor at `"0.6"`, so it moves with each bump). The plan lists only `test_normalize_name_linked.py:233` and the equivalence delta. Add the draw to T7's files, decide who redraws (owner and whether the old draw is archived beside the new), or state that the bump is not made and previews reuse stale bundles until a refresh (a documented limit). An unfiltered `grep -rn 'NORMALIZER_VERSION\|normalizerVersion\|"0\.7"'` over `cpg/` lists the full set; T7's done-condition should include that grep with each hit mapped.

**N4 (minor) — T6.** (a) `system_repos` and `system_preview_cap` (`common.py:189,199`) read the manifest too; the done-condition names only `resolve system` and `repo_paths`. (b) A work root not named `.ccg-work` is treated as a key area whose root must itself be mode 0700 (`atrest._is_work`, `_check_chain(check_root=not _is_work)`); say `CCG_WORK_ROOT` is refused unless private, or must be named `.ccg-work`. (c) The coverage escape check stays per checkout, so `CCG_REPO_ROOT` does not weaken it; `refresh`'s sweep touches only bundle temp files, so the in-tree `cpg/.ccg-work/coverage` is not swept (both checked).

### Growth-stops check

The revision replaces text in place; there is no finding-to-resolution table and no dated narrative. New scope accounts for the growth (T0, overrides, V21 constant, package roots, typed error). Two nits: §1 and §2.1 cite "the reviewer reproduced it" and "which is why it shipped" (history prose; a plan states the current design, findings by ID at most); §2.1 table row 3 restates §1's D-2 text rather than citing it only.

### Stopping condition

Three of the four new findings (N1, N2, N4) come from the fixes (package roots, the width step, the overrides); N3 is a sweep I should have run in pass 1. The next pass is the last one on this plan if every point below holds, and otherwise the plan goes back to the architect with a reduced scope, not a fourth pass: (1) N1 and N3 closed by text that names the probe or grep and its result; (2) no new major in the steps T1, T2, T4, T6 that a fix of N1-N4 introduces, tested by the mapping of every hit of the two unfiltered greps (`NORMALIZER_VERSION`; `\.coverage\b` plus `runtimeData` over `cpg/`) to a step; (3) a pass-3 finding that is a major caused by a pass-2 fix ends the loop and is returned to `teco` as a design question.

## Pass 3

Closing round under the pass-2 stopping condition. Re-verified by reading and by running greps myself: `tests_map.py:321-335`, `rows._coverage`, `tests/test_self_audit_draw.py` (whole), the draw file's keys and its `restamps`, `tests/slice/test_normalize_equivalence.py:176-200,440-480,570-590`, `ccg/schemas/bundle-v1.schema.json:749`, the probe output `/tmp/claude-1000/s/545725601446/scratchpad/probe_roots.out`, and the two unfiltered greps. No code changed, so no test was rerun.

**Verdict: needs changes (narrow), loop ends here.** One major, N5, is caused by a pass-2 fix (the "no redraw, restamp" decision for N3); per the stopping condition it is returned to `teco` as a design question rather than a fourth pass. N1-N4 are otherwise closed; N6 is a one-sentence fix for the implementer's first read.

### Dispositions

- Pass-2 remark on the parent's `Extended by:` was wrong: `docs/plans/connected-code-graph-p3.md` line 3 carries it. Retracted; that minor is closed.
- **N1 closed (rule verified, one contradiction found: N6).** `coverageState` is `runtime` or `both` exactly when `rt` is non-empty, `rt` being the `ran_in` tests whose `testKind` is set (`tests_map.py:326-328`); `rows._coverage` writes `RAN` only from a resolved `Test` symbol to a non-test owner of the same repository and only for a merged run (stale writes no edge). So V21's "`coverageState` in {runtime, both}" is the same set as "a `RAN` edge from a test exists". The probe output matches the plan's figures (llm-gateway 21 and model-bench 28 and falkor-chat 31 = 80; 5 outside, all model-bench `scripts/` and `packs/*/tools`, each with contexts). Suggestion, not a finding: with 80 paths the exact per-file list (the plan's own fallback) now looks simpler than roots plus an edge clause.
- **N2 closed.** T2's live row is a synthetic throwaway load (list property and none), T8 reruns it on real rows.
- **N3 closed for mapping, open for the record (N5).** My unfiltered `grep -rn 'NORMALIZER_VERSION'` over `cpg/` gives 11 hits, the plan's count, and every hit is mapped (frozen `spikes/` x2 untouched; `assemble_bundle.py:34,629`; `test_normalize_name_linked.py:233`; `test_self_audit_draw.py:35`; equivalence 187, 356, 580, 583; README:125). The other `normalizerVersion` hits are fixtures with their own values, `ccg/build.py` (extractor hash for non-code units) and a schema that types it as a plain string, so none breaks.
- **N4 closed.** `system_repos`/`system_preview_cap`, the work-root name and mode rule, and the escape-check statement are in the plan.
- **Second grep, mapped.** `\.coverage\b` over `cpg/*.py`: 4 hits (`pipeline.py:71`, `test_coverage_manifest.py:26,30,52`), all in T1. `runtimeData` unfiltered: 12 hits in 6 files (`answer.py:1071,1072,1074`, schema 1996/2037, `tests_map.py:330`, `render/common.py:409`, `test_engine_tests_map.py:133,144,345`, `test_answer.py:143,1925`), all named in T2. `test_engine_tests_map.py:345` asserts every `runtimeData` is false; T2's implementer must check it against the new edge clause.

### New findings

**N5 (major, caused by a pass-2 fix) — the `restamps` entry for 0.8 would record a check nobody ran.**
- `test_a_restamp_records_a_check_that_found_the_drawn_population_unchanged` says a restamp "holds what a fresh parse at `builtCommit` gave"; the existing restamp's `check.method` is "the draw's Python units staged and parsed afresh". The plan's decision is no redraw and no reparse, resting on the equivalence test ("I, shown by that test"). The test only compares each stored bundle with the normalizer's output, and the draw's `check` fields are copied from the draw itself, so the restamp check can be written to pass and cannot fail (root `REVIEW.md`).
- The plan says "the test reads the latest" restamp. Today it does not: line 35 and line 48 compare `DRAW["normalizerVersion"]` (top level). A 0.8 restamp fails line 48 until the test is edited, which T7 lists; say that the edit loosens a pin and keep it to the version fields.
- Design question for `teco`/`data-scientist` (owner of the audit draw): (a) run the existing check method on the draw's Python units (the honest restamp), (b) write the restamp with a distinct method text and a key that says "inferred from equivalence, not reparsed", or (c) do not bump, and document that previews reuse stale bundles until a refresh. I do not choose.
- A wording point on the same text: "Python slices stay byte-equal (only TS tags carry a delta)" is not exact. `apply_deltas` sets `tools.normalizerVersion` on every tag's expected header, so every expected bundle's header changes to 0.8; the records stay equal. Say "records".

**N6 (minor, caused by the N1 fix) — the null-roots rule contradicts the edge clause.** §2.1 says a run with no roots gives `runtimeData: false` "for every entry" (the graph-before-T1 bullet and T2's planted row), while the V21 rule and the new clause make an entry with a `RAN` edge `true`. In a graph built before T1 such entries exist. Reword: false for every entry **without a `RAN` edge**, and give T2's null-roots row one entry with an edge.

### Growth-stops check

Replace-in-place holds; there is no finding table and no dated narrative. Two nits: the plan cites a scratchpad file path (`/tmp/claude-1000/.../probe_roots.out`, also `.../c4/`, `.../c6/cov/`), which will not exist for a later reader, so keep the result (80/75/5 and the five paths) and drop the path; and §2.3's T7 bullet carries a grep-hit inventory with line numbers (11 hits, line numbers) that belongs in T7's closure report and drifts; the done-condition already says to rerun the grep and map each hit.

### Stopping

Pass 3 is the last on this plan. Of the four pass-2 findings, N1, N2 and N4 closed; N3's mapping closed and its record is N5. N5 (major) is caused by the pass-2 decision, so per the stopping condition it goes back to `teco` as a decision, not to a fourth review pass; N6 and the nits are for the architect's next edit, with no re-gate needed beyond the implementer's tests.
