# Connected code graph P3 increment D (change review): D5 acceptance gate, test plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P3 D5, QA half)

## 1. Scope and objective

Verify by execution, against the committed Part D code (HEAD `7f34899d5ffc4f83e876a5d0a417e52ec0f99dd6`), the rows increment D owns: **AC-13** (review of an un-merged change), **AC-10** (the review reaches the operator's gate by the `teco` recipe, executed as written), **AC-11** (review by structured request saved as Markdown; plain-language review typed `not-built`; test-map free prose TP-032) and **AC-8 narrowed** (model route and read paths including `ask --overlay` over a provisioned overlay, no preview build in the witnessed window). Stakeholder decisions are fixed and tested against, not re-argued: review is met by the structured request; plain-language review is `not-built` with the `preview create` pointer; a preview is built from the operator's own work; AC-14 is met in part (D-9, not in scope here).

Narrowings stated up front, for the stakeholder to confirm in the report (AC-13): no security finding (`securityNotAnalysed: true`); `existing` holds test impact only; four contract kinds (endpoint `http`, `mcp_tool`, label/table `data_entity`, `env_var`); topic and library-signature carried to P2.

## 2. References

`docs/reviews/connected-code-graph-p3-d-impl.md` (QA hand-off, F1-F7), `docs/reviews/connected-code-graph-p3-d4b.md` (what only a real AC-8 run proves), `docs/reviews/connected-code-graph-p3-d4.md`; `docs/plans/connected-code-graph-p3.md` §3.4, row D5 §4.4; `docs/requirements/connected-code-graph.md` AC-13/10/11/8 and the 2026-12-19 decision-log entries; seam text `claude/teco/teco.md` and `skills/cpg-analysis/SKILL.md` (review and test map of an unmerged change); format and scratch conventions: `docs/test-reports/connected-code-graph-p3-c2-report.md`.

## 3. Strategy and risk

Risk is highest where code was never run against a real store and real source: the Cypher of `review_delta` and the wiring reads over a real overlay, the preview build on a patch, the CLI patch bytes through the whole recipe, and the AC-8 sandbox run. Offline tests (about 1,650) already cover the pure logic; this plan extends past them.

**System under test for AC-13 (decision, stated):** a full-size preview on this repository costs about 33 min each (C2: 1,984 s for a one-line change) and a base refresh about 36 min; the harness has crashed twice under load. The repository's own **fixture system** (`cpg/fixtures/system1`: `fx-svc`, `fx-web`, `fx-lib`, `fx-job`, which holds every contract kind with real consumers) is used instead, copied to four scratch git repositories under the scratchpad and driven through `CCG_MANIFEST`, `CCG_REPO_ROOT`, `CCG_WORK_ROOT` (the documented overrides), on a throwaway store I name. No real preview on the full repository is run; that is a declared limit (the real-size cost of a preview, memory, and the repository's own coverage run are not exercised here).

Prioritisation: (1) the planted-change review per kind and the controls; (2) the recipe as written; (3) negative rows; (4) MCP equals CLI; (5) AC-8; (6) free prose TP-032. Not tested: security findings (not built), Joern parse of TS/shell env (plan §1), out-of-process coverage (D-9, carried), preview resource quotas (preview-security F1/F2, documented limit), the P5 witnessed preview build.

## 4. Environment and data

- Throwaway store: `CCG_FALKORDB_PORT=<free> CCG_FALKORDB_NAME=ccg-falkordb-tw-<port> cpg/infra/ccg-falkordb.sh --throwaway up`, down by exact name at the end. Never port 6390, never `ccg-falkordb-tw-16390`, never `falkordb-dev`, never the container `kind_payne`.
- ACL users created with `ccg.store.acl.create_users` under a scratch `CCG_CONFIG_DIR`.
- World: `<scratch>/world/{fx-svc,fx-web,fx-lib,fx-job}`, each `git init` with one commit `base`; manifest `cpg/fixtures/system1/system.yaml`.
- Scratch root: `/tmp/claude-1000/s/545725601446/scratchpad/d5/`. No edit of repository files; mutation only on a scratch copy of `cpg/`.
- One heavy step at a time; one pytest process.

## 5. Test items

| ID | Title | Steps (abridged) | Expected | Prio | Type |
|---|---|---|---|---|---|
| TP-D01 | Offline baseline | 18 files of the hand-off, `-m "not live"`, one process | all pass (review counted 1,648 at its commit) | P0 | regression |
| TP-D02 | Live suites on a throwaway store | `test_review_live`, `test_overlay_live`, `test_preview_access_live` with `CCG_REQUIRE_LIVE=1` | pass; a skip is reported as unrun | P0 | integration |
| TP-D03 | Base build of the fixture system | `refresh` with the three overrides | exit 0; graph holds the contract points | P0 | setup |
| TP-D04 | Planted change, all kinds, through the recipe AS WRITTEN | `ccg-patch.sh --repo fx-svc --out F` -> `preview create` -> the SKILL.md one-liner request -> `ask --overlay ID --format markdown` -> `preview drop` | review answer: broken contracts for the removed endpoint, MCP tool, env key, table and (dynamic-only) label, each with its old consumers; counts line; Security-not-analysed line | P0 | e2e |
| TP-D05 | dynamic-only group | the label whose remaining readers are dynamic | own group "possible, not confirmed", rows `possible`, `unresolved` | P0 | functional |
| TP-D06 | Config wiring | an entry wired to a removed point that stays in head; an entry removed with its provider | `stillWired` true for the first, false for the second | P0 | functional |
| TP-D07 | Test impact and existing | an impacted function with no test, pre-existing; with and without `showExisting` | counted in `existingCount`; listed only with `showExisting`; a new (base-tested) one is never `existing` | P0 | functional |
| TP-D08 | Control: change that removes nothing (CRLF file, new function) | full recipe | zero broken contracts, no `RemovedPoint` rows, valid answer, CRLF patch bytes accepted | P0 | control |
| TP-D09 | Control: unpatched/other overlay | review request with a patch other than the overlay's | typed `base-not-built`; absent id `preview-expired` | P0 | negative |
| TP-D10 | Plain-language review | `review`, `review branch main`, `range a..b`, `code-review` via `ask --question` | each exit 2, `not-built`, pointer to `preview create` | P0 | negative |
| TP-D11 | `--fail-on` on a review | `any` and `possible`, review with and without items | refused, exit 2 (F1); impact still trips | P1 | negative |
| TP-D12 | MCP top-level `overlay` | `mcp__ccg__ask` with a top-level `overlay` on an impact request | refused (F2) or answered on the overlay; never the live graph silently | P1 | negative |
| TP-D13 | Patch script exits | non-UTF-8 file, over-limit, nothing changed, detached HEAD, path with `:` | exits 5, 5, 4, 3, 6 | P1 | negative |
| TP-D14 | MCP equals CLI | same review request by the MCP tool and CLI `--format json` | bytes equal | P0 | contract |
| TP-D15 | AC-11 Markdown headings | the saved Markdown of TP-D04 | every section heading present in the documented order | P0 | acceptance |
| TP-D16 | TP-032 free prose | "which tests cover X", "what is untested in X" with the broker and a loaded chat model | routed to `test-map`/`tests-for-change` or a typed refusal, reported honestly | P1 | acceptance |
| TP-D17 | AC-8 narrowed | `cpg/sandbox/ac8/run.sh run --real --id <id>` from `cpg/` | exit 0; `expect` lines ok; `driveExpect` for `cli-ask-overlay` and `cli-ask-overlay-expired` in `facts.json`/`report.json`; prose rows read by hand | P0 | e2e |
| TP-D18 | Mutation of a silent argument | on a scratch copy of `cpg/`, corrupt one argument whose effect is silent; rerun the targeted tests and a live probe | caught by a test or the probe, else a gap | P1 | mutation |
| TP-D19 | Teardown | stop my store(s) by exact name | nothing else touched | P0 | hygiene |

## 6. Entry and exit

Entry: the repository at the HEAD above; git tree not modified by me; Docker and LM Studio reachable. Exit: every P0 item has a result with evidence, or is blocked with the reason; all containers I started are down.

## 7. Out of scope

AC-14 (decision D-9), security findings, full-size preview timing, a plain-language change input (carried to P5), `preview drop` under the AC-8 sandbox (not driven there; F5), resource quotas of a preview build.
