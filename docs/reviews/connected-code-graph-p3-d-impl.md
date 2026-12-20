# ccg P3 Part D as a whole: cross-unit implementation review (gate before D5's QA)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** C-1001 (P3, increment D)

## Scope and verdict

Reviewed: the committed Part D units on `main` (D1 `34bc11b5`, D-8 `16c8de7e`, D2a `79e24e1a`, D4a `62302d4f`, D2b `2c212929`, D3 `46f566f5`, CLI patch bytes `d2be2f8e`, D4b `6c537239`) as one change, against `docs/plans/connected-code-graph-p3.md` §3.4 and rows D1-D5 of §4.4, and `docs/requirements/connected-code-graph.md` (FR-13, AC-13, AC-10, AC-11, AC-8, the 2026-12-19 decision-log entries). Per-unit gates were not repeated; this review holds what exists only across units. The D4 text (`claude/teco/teco.md`, `skills/cpg-analysis/SKILL.md`) was read, not re-gated: it is already committed (`b85a0df7`, after the brief was written). A later commit `76e5bc82` (the decision-log entry for D-9) was read too. Root `REVIEW.md` read and applied; there is no `cpg/REVIEW.md`.

Ran (cwd `cpg/`, one pytest process at a time, `-m "not live"`, no store, no docker): 18 files (`test_delta`, `test_review`, `test_answer_review`, `test_clients_review`, `test_render_review`, `test_front_review`, `test_cli_patch_bytes`, `test_patch_recipe`, `test_ac8_preview_entry`, `test_loader_unit`, `test_loader_overlay_unit`, `test_overlay_preview`, `test_coverage_rows`, `test_coverage_pipeline`, `test_clients_testmap`, `test_answer`, `test_render`, `test_clients_change_preview`): **1648 passed**. Seam probes ran as throwaway test files under `<scratchpad>/seam/` importing the repo's test helpers (nothing in the repo was touched).

**Verdict: approve with suggestions.** The units compose: no field one unit writes is dropped or renamed by the next. Four majors (F1 to F4) are gaps a reader or QA will trip on rather than defects in what was built; F3 and F4 must be closed or owned before the P3 close. Nothing blocks D5's start.

CPG: considered, not relevant — the question is cross-unit behaviour of a new operator, which was settled by executing the helpers and the clients, not by a call-graph read.

## What the seam run showed (check 1, by execution)

Probe: the planted two-repository change of `tests/test_clients_change_preview.py`, extended in place with one removed endpoint (`GET /gone`, provider `m.D` deleted, one consumer left in head), two config entries bound to it (one kept in head, one deleted with the provider) and a removed-point edge; driven through `Client.ask_change` -> `build_review_answer` -> `answer.validate` -> the MCP `ask` tool and the CLI `ask`, in `json`, `markdown` and `text`.

| Boundary | Observed |
|---|---|
| delta rows -> `review_delta` read | `RemovedPoint {kind, key, dynamicOnly}` plus edge `{access, status, reason, unresolved?}` come back as the 12 columns `broken_contracts` checks; a direct edge with no `status` is `confirmed` (`coalesce` in the text, pinned by `test_review.py`). |
| engine -> validator | The built review validates as `"1.4"`; `recipe.queries` names `review_delta`, `review_wiring_head`, `base_review_wiring_bound`, `base_review_wiring_writes` and a `base_` twin of every base-side read (37 names in my run). |
| validator -> MCP and CLI | `ask` by MCP and by CLI (json) are byte-identical (`out == text`, with `showExisting` too); the body is `{"answer", "change"}`. |
| answer -> renderers | Markdown and text show, in this order: Review counts line, Broken contracts, dynamic-only group (own heading, "possible, not confirmed"), Test impact (Tests, Untested code, Code a test reaches, Coverage runs, Runtime data incl. the out-of-process sentence), Configuration wiring, Existing untested code (only with `showExisting`), Security, then the impact items, then the change report. |
| `existingCount` | 1 in the document, in the counts line ("1 existing untested functions") and as the group heading when shown; with a merged head run the same input is new (0), with a stale one existing (1): both directions run. |
| stale-run caveat | `PlantedReview(base_ran=True, head_run="stale")`: each untested entry says "not measured: the coverage run of its repository is stale and was not merged", the runs section lists the run as "stale, listed and not merged ... the build is at ..."; with `"merged"` neither line appears. |
| `dynamicOnly` | `label:Old` is drawn in its own group; its wiring rows are `possible`, `runtime-built`, "dynamic access only". |
| security | "Security not analysed: a review does not look for security flaws." is in both renderings, and `securityNotAnalysed: true` is in the document. |
| plain-language review | `review`, `review branch main`, `range a..b` return the typed `not-built` with the `preview create` pointer (CLI exit 2, same JSON on MCP); `built` lists `impact, tests-for-change, test-map` (the front's own list, not the structured one). Free prose such as "please review the change to m.A" goes to the model route; with no model it is `model-unavailable`. |

Two small renderer observations, not findings: the counts line says "1 broken contracts" (no singular), and two wiring rows can share a `keyPath` (two files), told apart only by the path in the line.

## Findings

### F1 (major, executed): `ask --fail-on` accepts a review and judges only its impact `items`

`clients/cli/main.py:44-46` refuses `--fail-on` when `"testMap" in doc` ("a test-map answer has none, so it would always pass"). A review keeps its test map under `review.testImpact`, so that guard does not fire; `fail_on_tripped` then reads `items` only. I ran `fail_on_tripped` on the document of `test_render_review.full_review()` (2 broken contracts, a dynamic-only one, 2 wiring rows, 1 item): `any` -> trips on the one item, `possible` -> **False**; with `items` emptied, `any` -> **False** with the broken contracts still listed. A gate script that runs `ask --fail-on any` on a review therefore exits 0 on a review that lists broken contracts whenever the impact walk found no item. No unit's gate saw this (`grep fail-on docs/reviews/connected-code-graph-p3-d*.md` is empty).
Fix: refuse `--fail-on` for a document with a `review` section, with the same `BadRequest` as the test-map case (test: a review document with `--fail-on any` and `possible` is exit 2; positive control: the impact document still trips). Otherwise define it (a removed point or a `stillWired` row trips) and say so in `--help`.

### F2 (major, executed): a top-level `overlay` argument to the MCP `ask` tool is silently ignored and the live graph answers (C2 O-1, still open)

`ask(request, question, cacheBypass, system)` (`clients/mcp/server.py:105`) has no `overlay` parameter and the tool schema takes extra arguments without complaint. I called it with a symbol-anchored impact request and a top-level `"overlay": "aaaa1111"`: the call succeeded, the reader factory was opened for `[None, None]` (the live key), and the answer's `recipe.overlay` is absent. A review with the same top-level argument fails with a clear typed error only because the review needs the request field. For every other use case the caller asked for a preview and got the live graph, the failure `AC-19` exists to prevent ("never reads the wrong key"), with no signal. The INSTRUCTIONS and docstring now say "request field overlay", which describes the right call but does not stop the wrong one.
Fix: give `ask` an `overlay: Any = None` parameter that raises `bad-request` ("overlay goes inside request") when given, or merges it into the request as the CLI does (`cli/main.py:142-147`, including the equality check). Test: the call above is `bad-request` (or answered on the overlay), plus the live call unchanged.

### F3 (major): the items the stakeholder decisions "carried to P5 (backlog)" are in no backlog

`docs/requirements/connected-code-graph.md` (2026-12-19, AC-14 entry; and `docs/plans/connected-code-graph-p3.md:39-41`) say a request flag to lift the 200-test cap, a way to list the cut `possible` tests, out-of-process coverage measurement with a raise-injection re-run, the witnessed preview build with the sandbox limits (F1, F2 of the preview-security review), and the plain-language review's branch/base/head/overlay input are carried to P5. `docs/BACKLOG.md` has none of them: an unfiltered `grep -i` for `raise-injection`, `lift`, `out-of-process`, `plain-language review`, `witnessed preview`, `preview-security`, `showExisting` returns 0 lines in it (and `HISTORY.md` has no P3 D entry yet). They live only in a decision log and a ledger, so nothing owns them. Owed backlog items (owners by the repo's table): the cap-lift flag and the cut-tests listing (`architect`/`tdd-engineer`, with D-9's measurement), out-of-process coverage design (`architect`, `data-scientist`), the witnessed preview build with `build_witness.py --preview` (`security-expert`, `devops`), the front's change input (`architect`, `tico` for the requirement), the MCP/O-1 fix if F2 is not taken now, O-2 (helper functions in test files listed as tests; not re-verified here, taken from the T8 ledger), and "head-only provisioned overlay" (F5 below).

### F4 (major): `cpg/README.md` states things Part D made false and omits what it added

Specifics, each checked against the code or a passing test:
- Line 121: "a `change` anchor works for the test use cases, **not with `overlay`: `not-built`**" is false since D2b (`test_clients_review.py::test_the_test_map_of_a_preview_is_answered_on_the_head_graph...` passes); the same row lists the use cases as `impact|depends-on|tests-for-change|test-map` and omits `review`.
- Line 184: "Folding the report into the answer is D2 (schema 1.4)": D2 shipped schema 1.4 for the review and did **not** fold the change report; `ask` still prints `{"answer", "change"}` (seam run above). Replace with the present fact.
- Line 181 (D1 text): the edge is described "per old consumer"; `ccg/delta.py`'s own docstring and `compute()` list **every** consumer left in head, including one first added in head.
- Missing: a row for `ccg/delta.py`, `ccg/engine/review.py` (four reads, `base_` renaming, `split_existing`, `existingCount`), `clients/ccg-patch.sh`; the review use case with `showExisting`, schema 1.4, `recipe.baseOverlay`; the plain-language review `not-built`; the `render/` row still says "the Markdown impact report" (D3 added the review sections); the `sandbox/ac8/` row has no D4b (`ask --overlay` over a provisioned head overlay, the `expect`/`driveExpect` verdict, `--overlay-id` in `provision.py`); and the "own un-merged work only" limit of the preview (documented in `teco.md`, `SKILL.md`, `ccg-patch.sh` and the plan, not in the README an operator reads).
No literal snapshot id appears anywhere (see check 3), so the README needs no id edit.
Fix: one documentation pass at the P3 close (owner: `teco` to assign) (the close owes the whole-component spec after P2 anyway, `docs/BACKLOG.md` C-1001 header), but the false line 121 and line 184 should be corrected now: an agent reading line 121 will conclude a preview test map cannot be asked.

### F5 (minor): the head-only provisioned overlay bounds what the AC-8 re-run can say (carried from the D4b gate, F5)

`sandbox/ac8/component/provision.py` loads only `ccg_<s>__ov_<ID>`, not the `-base` key or a `patchSha`. The drive therefore covers `ask --overlay` for a non-change anchor only (`common.py` one `_reader(overlay)`); a change-anchor review over an overlay, and `preview drop`, are not driven. The 2026-12-19 AC-8 entry narrows the claim to "the read paths, including `ask --overlay` over a provisioned overlay", which this matches; QA must not report "review read path witnessed". Owner needed (F3).

### F6 (minor): AC-13's narrowings are in the plan, not in the requirements decision log

The plan's row (§1) narrows AC-13 to "P3 kinds, no security, no shell or TS env", §3.4 makes `existing` hold test impact only (no `existing` group for broken contracts or wiring), and the kinds are four (endpoint, MCP tool, label/table, env key; topic and library-signature carried to P2, decision 2026-11-01). The 2026-12-19 entries cover AC-11 (review by structured request), AC-8 and AC-14 only. AC-13 reads "any security finding the change introduces" and "a planted pre-existing issue ... appears under show existing". Before the closure report calls AC-13 anything, either a decision entry records the three narrowings with the stakeholder's answer, or the report says "met in part" with them listed. Consequence for QA: a pre-existing *dangling consumer* or *wiring entry* is invisible in a review, with or without `showExisting`; only a pre-existing untested function can be the planted "existing" item.

### F7 (minor): the `teco` recipe never says how the review is saved as Markdown

AC-11's review half is "the structured request saved as Markdown" and the CLI does it with `--format markdown` (verified in the seam run). `claude/teco/teco.md:119-122` and `skills/cpg-analysis/SKILL.md` step 3 end in `ccg ask --overlay ID --request -` (JSON). Add `--format markdown` where a saved report is wanted, or D5's QA executes it by hand and the recipe stays unproven for AC-11.

### N1 (nit)
The summary line "1 broken contracts"; the `built` list in the review's `not-built` detail omits `depends-on` (it is the front's list, so correct, but a reader may read it as "depends-on is not built").

## Acceptance criteria, item by item (check 2)

| AC and element | Code | Test (offline) | Unproven offline |
|---|---|---|---|
| AC-13 consumers of the old contract, four kinds (http, mcp_tool, data_entity, env_var) | `delta.compute` -> `RemovedPoint` + `WAS_CONSUMED_BY`; `review.broken_contracts`; `review_delta` | `test_delta.py` (each kind, dynamic reader, fan-out, row order), `test_review.py` (valid 1.4, dynamic-only group), seam run | the Cypher of `review_delta` against a real overlay: `tests/test_review_live.py` (needs a store) |
| AC-13 tests that exercise the change; impacted code no test reaches | `tests_map.build_test_answer` on head -> `testImpact`; `base_anchors`/`split_existing` | `test_review.py` (new vs existing, merged vs stale head), `test_clients_review.py` (deleted symbol under `deleted`) | runtime half on a patch preview is "not measured" by design; out-of-process tests unmeasured (D-9) |
| AC-13 config/wiring | `read_wiring`: base reads `bound`/`writes`, head `review_wiring_head`; `stillWired` by `entryId` | `test_review.py::test_a_compose_entry_that_stays...` (real `link()` and `build_rows`); seam run (E1 stays, E2 deleted) | live Cypher (`test_review_live.py`); shell/TS env reads are not wired (plan §1) |
| AC-13 security finding | `securityNotAnalysed: true`, rendered | `test_answer_review.py`, `test_render_review.py` | **not built** (F6) |
| AC-13 pre-existing left out, shown with `showExisting` | `existing` group + `existingCount` | `test_review.py`, `test_render_review.py`, `test_clients_review.py` | test impact only (F6) |
| AC-10 the review reaches `teco`'s analyst gate; test map at QA | recipe in `teco.md`, `SKILL.md`; `ccg-patch.sh`; CLI patch bytes | `test_patch_recipe.py` (index untouched, binary/untracked/ignored, refusals), `test_cli_patch_bytes.py`, D4 gate greps | a real `teco` run of the recipe on this repository (the build took 1,984 s in T8); not exercised by any test |
| AC-11 review by structured request, Markdown | CLI `--format markdown`, renderer | `test_render_review.py` (MCP == CLI bytes, each section, fences) | the saved-file step (F7) |
| AC-11 plain-language review typed `not-built` | `front/parsers.py`, `front/draft.py` | `test_front_review.py` (control: `security`/`root-cause` still `not-built`; near-miss `review_handler` is impact), my 6-question run | the model route's own wording (free prose) |
| AC-11 test map free prose (TP-032) | model route emits `test-map`, `tests-for-change` | stub-model tests only | TP-032 with the broker and a model loaded (D5) |
| AC-8 narrowed (model route, `ask --overlay` over a provisioned overlay, no preview build in the window) | `sandbox/ac8/run.sh`, `provision.py --overlay-id`, `assertions.py` `_DRIVE_EXPECTED`, `_DRIVE_STEPS` | `test_ac8_preview_entry.py` (the `Steps` pin; D4b's mutants) | the real run (F5): `load_overlay` under the real ACL, `preview-expired` from `GraphMissing`, broker rows for the prose steps |

## Check 3: the snapshot id

`ccg.assemble.snapshot.code_hash()` is now `38093e76ba05e276142c96af319c76b73882cd96d52e6d9675673b821b513fe3`; recomputed on a `git archive` of the commit before D1 it is `1c88b6547dd3...`; it moved because `ccg/assemble/rows.py` (D1, D-8) and `ccg/store/ddl_v1.cypher` (D1) are in `ASSEMBLY_CODE`. `loader.py`, `overlay.py`, `delta.py`, `pipeline.py` and `engine/review.py` are not, as the plan row says. Unfiltered sweep of the tree (`grep -rIl` for both hash prefixes, excluding `.venv` and `.git`): **no hit**: no pinned test, fixture or doc holds a literal id. The codeHash is an input of `contentSnapshotId`, which the dev-gold probe refuses on a different code state (`cpg/eval/preregistration.jsonl` `probeIdentity`); that is the same consequence as the T1 move and is the P5 re-run's cost, not new. `cpg/README.md` says nothing about the id moving and states the delta label correctly except the "per old consumer" wording (F4). One residual: D-8 edited `ccg/pipeline.py` (outside the set) to pass `repo_heads` into `build_rows`; the id moves only because `rows.py` moved with it, so a future pipeline-only change to what is passed would not move the id.

## Check 5: stakeholder decisions against what was built

| Decision | Built |
|---|---|
| Own-work-only preview (plan:39, preview-security F1/F2 accepted as documented limits) | Stated in `teco.md`, `SKILL.md`, the `ccg-patch.sh` header and the plan. **Not enforced** anywhere in code (a preview builds any patch) and **not in the README** (F4). Consistent with the decision, which was to document. |
| Review met by the structured request (2026-12-19) | `ask` with a `change` anchor + `--overlay` -> review; Markdown by `--format markdown`. Matches. |
| Plain-language review typed `not-built` with the pointer | Matches (6 questions run; control kinds unchanged). |
| AC-8 narrower claim with a pinning test | Matches; the pin covers `build_preview`'s `Steps`, not `Client.preview_create`'s default builder (D4b F3, accepted as a bound). |
| AC-14 met in part (D-9) | The renderer carries the out-of-process sentence in the runtime section of every review (seen in the seam run); the carries are unowned (F3). |

## Check 4: documents the Part D change invalidates or extends

- `cpg/README.md`: F4 list (lines 119/121/181/184, rows for `delta.py`, `engine/review.py`, `ccg-patch.sh`, `render/`, `sandbox/ac8/`, own-work-only limit).
- Root `AGENTS.md`, `cpg/` bullet: "P1 answers impact and depends-on only" is no longer true (`tests-for-change`, `test-map`, `review` are shipped); rewrite the sentence at the P3 close, not appended; the bullet is also where the decision to name the live spec as owed after P2 stays.
- `docs/BACKLOG.md` (C-1001): F3 items; the header "What remains: P3 increments B to D" needs the P3 close rewrite (a delivered increment does not stay as a status line).
- `docs/HISTORY.md`: a P3 increment C and D entry (none yet), citing the gate reviews and F1-F7 here.
- `docs/requirements/connected-code-graph.md`: F6 decision entry (or "met in part" in the report); the AC-10/AC-11 rows' closure wording waits for D5.
- `docs/plans/connected-code-graph-p3.md`: row D5's brief should add the QA hand-off items below; no plan text is wrong for D as built (checked §3.4 against `review.py`/`delta.py`: the read names, parameters, `existingCount`, `showExisting`, schema 1.4 and the typed `not-built` all match).
- No live spec exists for `cpg/` (root `AGENTS.md`), so there is no spec-update check yet.

## Check 6: open items not owned by any unit

1. D-9 out-of-process tests unmeasured (87 of 1,024 raise-injection tests missing from `tests-for-change`); only the sentence in the renderer. Unowned in the backlog (F3).
2. Cut `possible` tests (cap 200) not listable; no lift flag (`possibleTestsCap` is stated in the test map, nothing more). Unowned.
3. Head-only provisioned overlay in the AC-8 harness (F5). Unowned.
4. MCP top-level `overlay` ignored (O-1): confirmed open, wrong-graph answer (F2).
5. Helper functions in test files listed as tests (O-2): from the T8 ledger, not re-verified.
6. `showExisting` has no counterpart for broken contracts and wiring (F6); `ask` on a committed range uses `existing` the same way, no extra work.
7. `--fail-on` on a review (F1), the saved Markdown step (F7).
8. Plain-language change input and `_ask_front` overlay plumbing: carried to P5 by the plan; unowned in the backlog (F3).
9. The own-work-only limit is not enforced in code (documented residual).
10. Limit of this review's seam: the offline seam never runs the Cypher texts; `tests/test_review_live.py`, `test_overlay_live.py`, `test_preview_access_live.py` need a store and were not run here.

## What's solid

- Every unit boundary I executed held: delta columns -> reads -> validator -> renderers -> MCP/CLI bytes; the counts, ordering (direct before dynamic-only, then kind and key), `existingCount`, the stale and merged head cases, `stillWired` both ways, and the not-analysed security sentence.
- The snapshot id moved with the assembly files and nothing pins a literal; the delta is confined to overlay graphs (the loader refuses it live, tests pass).
- Plain-language review is refused with a typed error and a pointer and never falls back to impact; the control use cases did not change.
- The D4 recipe and the shipped CLI agree on the anchor shape and patch bytes (M1/N1 of the D4 gate show as fixed in `b85a0df7`; `test_cli_patch_bytes.py` passes).

## QA hand-off for D5 (`qa-engineer`)

Run from `cpg/` (ccg = `.venv/bin/python -m clients.cli.main`), one process at a time, a throwaway store; the real `ccg` store (`127.0.0.1:6390`) has no persistence, so do not point a destructive run at it.

1. **Offline baseline** (the 18 files above, `-m "not live"`): expect 1648 passed. Then the live ones with a throwaway store: `tests/test_review_live.py`, `tests/test_overlay_live.py`, `tests/test_preview_access_live.py` (per their module docstrings).
2. **AC-13 end to end** on a planted change per kind (endpoint, MCP tool, label or table, env key): `BASE=$(clients/ccg-patch.sh --repo <R> --out <FILE outside the repo>)`; `ccg preview create --repo <repoId> --base "$BASE" --patch FILE`; build the request with the `python3 -c` one-liner of `SKILL.md` step 3 (`useCase: review`, optionally `showExisting: true`) piped to `ccg ask --overlay <ID> --request - --format markdown`; then `ccg preview drop <ID>`. Check: broken contracts with the old consumers; `dynamicOnly` group for a label read only dynamically; wiring rows with `stillWired` true for an entry that stays and false for one deleted with its provider; untested impacted code; the Security line; `existingCount`. Plant a pre-existing **untested function** for the "existing" element (a pre-existing dangling consumer will not appear: F6). Expect the preview build to take tens of minutes (T8: 1,984 s); run it in the background.
3. **Negative and control rows**: the same request with `--fail-on any` (F1: today exit 0 on a review with broken contracts and no items; expected after the fix, exit 2); MCP `ask` with a top-level `overlay` on an impact request (F2: today the live graph answers); `preview-expired` for an absent id; a non-UTF-8 file and an over-limit patch (script exit 5); a CRLF file through the whole recipe (patch bytes, `base-not-built` if altered).
4. **MCP and CLI equality**: the same review request by `mcp__ccg__ask` and by the CLI `--format json`: bytes equal.
5. **AC-11**: the review saved as Markdown (`--format markdown > file`), each heading present; plain-language `review`, `review branch X`, `range a..b`, `code-review` each exit 2 `not-built` with the pointer; TP-032 ("which tests cover X", "what is untested in X") with the broker and a chat model loaded: routed to `test-map`/`tests-for-change` or a typed refusal, reported honestly (accuracy is AC-24's).
6. **AC-8 narrowed**: `sandbox/ac8/run.sh run --real --id <id>` (a chat model loaded). The verdict is the exit code plus the `expect` lines plus `driveExpect` in `facts.json` (D4b F1 is fixed: `assertions.py` `_DRIVE_EXPECTED`; confirm `report.json` shows `cli-ask-overlay` and `cli-ask-overlay-expired`); read `drive/cli-ask-prose-review.txt` by hand (recorded, not judged). Do not claim a change-anchor review or `preview drop` was witnessed (F5), nor a preview build (carried to P5).
7. **Report** AC-13 as met in part unless F6 is settled, and list F1-F4 outcomes.

## Open questions

None blocking; I decided: F1 and F2 are majors, not blockers, because neither affects a review's content and both have one-line fixes; F4 is a major rather than a spec-update blocker because `cpg/` has no live spec yet.

### Proposed REVIEW.md lines

None. F1 is a class (a guard keyed on a document shape that a new document kind moves into a sub-object); it is covered by the standing "mutate each field" and "guard enumerates a schema" lines only loosely, but one occurrence is not a recurring class.
