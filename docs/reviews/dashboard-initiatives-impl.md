# Review: Dashboard initiatives page, implementation (`docs/plans/dashboard4.md`)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0057

Later units append their own `## U<n>` section below.

## U1 (contract: rows, coverage, compose, registry page rule, fixtures)

### Scope & verdict

Commit `8e8e80cc` (U1) against `docs/plans/dashboard4.md` §2.1, §3 U1, §5, `docs/requirements/dashboard-initiatives.md` (FR-4, FR-6, FR-7, AC-2, AC-4, AC-6), root `REVIEW.md` (no `dashboard/REVIEW.md` exists). HEAD has since moved by one ledger-only commit; the U1 commit is `HEAD~1`.

**Verdict: approve with suggestions.** No blocker for U1 as a contract unit. Two majors (M1, M2) must be owned by a named later unit or fixed before U4 builds on the model.

CPG: not applicable — a dashboard contract unit reviewed from the diff, the plan and executed probes; no code-graph question was asked.

Checks run (all executed):

- **Baseline.** The real working tree has U2's untracked files (`efforts.py`, `test_efforts.py`, `effortfakes.py`), so it collects 1162. I ran the **committed tree** from `git archive` in scratch: 1105 passed, 8 failed, 20 deselected. All 8 are `test_main.py` tests that run `run.sh`, which needs `.venv`, absent from the archive. That is 1113 collected, matching the expectation. In the real tree one browser test failed per run, a different one each time (`test_guidance.py` `[None]` param, then `test_a_throwing_guidance_costs_the_guidance_never_the_rows`). `test_guidance.py` passed fully in the archive run, so I read this as Chromium flake under load, not U1. Inferred, not isolated.
- **Existing fixtures.** `git show 8e8e80cc --name-status -- dashboard/tests/fixtures` lists only two `A` lines (the new `state_initiatives*.json`). `state_golden.json` and every older fixture are untouched, so byte-identical. Verified.
- **`schemaVersion`.** It stays `1`, and the section is `NotRequired` and emitted only when the check is registered. Honest per the plan's additive precedent. Mutant `SCHEMA_VERSION = 2` is killed. A test also pins that the older fixtures carry no `initiatives` key.
- ruff is clean on the U1 files. mypy is not installed, so typing was not checked.

Mutants (applied to a scratch copy, run against `test_model.py`, `test_compose.py` and `test_registry.py`): 32 run. 29 killed. 3 survived: two were my own no-op controls, and one is the real survivor N3. Killed: drop the state-follows-stage check, drop the only-open check, caps `140→141`, `200→201`, `5→6`, `12→13`, `STALE_DAYS 15`, `schema 2`, drop the `changed` regex, drop `ageDays` iff `changed`, drop stale-needs-`changed`, drop coverage-above-total, drop the progress-keys check, drop the docs whole-path check, drop the title clip, drop the rows-type check, emit the section always, copy all coordination findings, drop either coordination notice, add a duplicate coordination notice in the unreadable and missing branches, drop the check's own notices, change the "unexpected" text, `staleDays 0`, registry: no empty-areas check, `getattr` default `initiatives`, truthy page, case-folded page.

### Findings

**M1 (major, verified): a malformed notice in a report makes `compose` raise, which takes down `/api/state` and with it page 1.**
`InitiativesReport.notices` is stored as `tuple(dict(n) ...)` with no shape check (`model.py`, `InitiativesReport.__post_init__`). `compose._initiatives` then does `n["source"]`, `n["text"]` and copies the text unclipped. I ran `notices=[{"source": "git"}]` and got `KeyError: 'text'` out of `compose`. `Server.snapshot()` calls `compose` directly (`server.py:175`, with callers at `:314` and `:316`) and has no guard. A U4 bug in a notice would therefore blank the Summary page, the opposite of §2.1's reason for a separate source ("degrades one fact on page 2 and never makes the Summary unreadable"). Also, a 100 001-character notice text with a control character passes through untouched.
Fix: validate notices in `InitiativesReport.__post_init__`. Require `source` and `text` as `str`, clip `text` (200), strip controls, and cap the count. Add a test with a missing key, a non-str value and an oversized text. This is the same producer-validator discipline the plan gives `InitiativeRow`.

**M2 (major, verified): FR-6 credential masking lives nowhere in U1, and the model backstop is absent. State where it must live.**
`InitiativeRow` clips and collapses whitespace but does not redact. Probes: a title of `token=sk-ABCDEF…`, and a waiting line with `password: …` plus an `AKIA…` key, are both ACCEPTED and serialised verbatim by `row_to_json`. Per the plan this belongs to **U4**: title, `waiting` and `blocked.by` pass through `waiting.free_text` (§2.1 row table, §2.4), which redacts, then clips, in that order. Clip-before-redact would let a clipped prefix escape the pattern, so keep that order. U1 cannot be faulted for it, but nothing in U1 or U4's plan row makes the leak red at the egress point.
Fix: (a) U4's done-condition must feed a planted credential in an effort title, a question, a `Needs` reason and a ledger unit text through the **real check** and assert the masked form in `compose` output (plan §5.2 item 5 already says this; keep it per field, one mutant each: drop `free_text` at each of the three call sites). (b) Preferably also add a backstop in `InitiativeRow.__post_init__` that redacts `title`, `waiting` and `blocked.by`. `redact` currently sits in `checks/waiting.py` and `model` cannot import `checks`, so move `redact` or `free_text` into `model` or a small shared module. Then no future producer can leak. If the architect declines (b), record it as an explicit no-change ruling.

**m1 (minor, verified): validator gaps vs the plan's row table.**
- `id`, `slug`, `component` have no type, length, control-character or printable check (`id="x"*5000` and `id="a\x1b[31mb"` are accepted), though §2.1 says "strings clip at 200". Apply `is_whole_path`-style bounds or `clip(plain)`.
- `waiting="abc"` and `docs="abc"` are accepted and silently become `['a','b','c']`. Add an `isinstance(..., (list, tuple))` check. `blocked={"by":"abcdef"}` is refused only by the length-6 accident. `blocked` with extra keys is accepted and the extras are dropped.
- `changed` is checked by regex only, so `2026-13-45T99:99:99Z` is accepted. Parse it with `datetime.strptime`.
- `stale` and `flagged` are not tied to anything. `stale=True, flagged=False`, `flagged=True` with no `blocked.by`, `waiting` or `stale`, and `stale=True` with `ageDays=0` all construct. For an open row with a known `changed`, `floor(raw/86400) >= 14` is exactly `raw >= 14*86400`, so `stale <=> ageDays >= 14` holds and can be asserted. That is not "deriving stale from ageDays", it is a consistency check, and it catches a U3/U4 write-site bug. `flagged` should equal `bool(blocked.by) or bool(waiting) or stale` for open rows. A row with `stage=None` can never be stale (FR-7 / AC-2), which is not enforced either.
If the architect wants these left to the producer, say so. The plan only requires "unknown stage, negative count, over-cap list raise", and U1 meets that.

**m2 (minor, verified): the registry rule accepts a misconfigured paged check silently.**
`validate` accepts empty `areas` for any check whose `page == "initiatives"`, whatever its `source`. `compose` shows the section only for source `initiatives`. I built a check `foo` with `page="initiatives"`, `areas=()` and an unreadable result: `validate` passes, and neither an area nor the section shows the failure, because `initiatives` is not in the snapshot. That is the "failure with nowhere to show it" the rule exists to prevent. Fix: in `validate`, accept empty `areas` only when `check.source == "initiatives"` (the `INITIATIVES_SOURCE` constant) and `page == "initiatives"`. Add the `foo` case as a red test. The getattr default is safe: a missing `page`, `None`, `""`, `"Initiatives"` and `"summary"` are all refused (tests and my `getattr-default` mutant). A `page` that is a raising property raises `RuntimeError` out of `validate` at startup, which is loud and acceptable. `Check` (the Protocol) does not declare `page`, so a typo such as `pages =` fails only through the `no areas` error. Declare `page: str = "summary"` in the Protocol or document it.

**m3 (minor, verified): compose's handling of an `initiatives` result's own `findings`.**
The generic loop in `compose` still routes `res.findings` of the `initiatives` check into the page-1 areas, and `coverage` into Execution. U4's check should return `findings=()` and `coverage=()`. Add a test (or a compose guard) so a stray finding does not appear on page 1 unintended. Currently unpinned.

**N1 (nit, verified): `ageDays` and the freshness-clamp rule.**
The row layer rejects a negative `ageDays` and does no clamping, so it does not violate the REVIEW.md clamp rule. The clamp rule bites where `ageDays` is computed (U3/U4: `max(0, floor(...))`) and where a future or NaN stamp must become `changed: null`, not `ageDays: 0` (plan §5.2 item 6 covers it). Carry to U3: assert a +3601 s stamp yields `changed is None`, not `ageDays == 0`.

**N2 (nit, verified): `state` follows `stage` is correct for FR-7's "Archived is read now".**
State is recomputed from stage on every cycle and rows are not stored across polls, so an archived effort that regains an active document simply produces a new row at its earlier stage. The validator forbids no legitimate transition. Plan §2.1 (`state` "from stage") and FR-4 (only open rows are stale or flagged) agree with the constructor rules, so neither is an undocumented implementer addition. The plan's row table lists them, though its §5.2.1 test list omits state-follows-stage. The tests added cover it.

**N3 (nit, verified): surviving mutant `empty-coverage-alias`.**
`"coverage": dict(EMPTY_COVERAGE)` vs the module dict itself: no test notices the aliasing, so a consumer that mutates a snapshot would corrupt later unreadable sections. Add one test that composes twice with a mutation in between, as `test_the_section_does_not_mutate_its_inputs` does for docs. Low stakes.

### Answers to the brief's specific questions

- **Compose on the three failure paths:** missing or old result gives `no fresh result from initiatives`, a failed check gives `initiatives unreadable: <reason>`, and a readable result without a report gives `...: unexpected`. All give `state: "unreadable"` and `rows: []`, with zero coverage and no coordination notice. Verified by tests and mutants, and by the generated `state_initiatives_unreadable.json`, which has one `initiatives` notice and the Waiting and Execution coordination notices on page 1.
- **Coordination-drift copy rule:** only `kind == "graph-drift"` is copied, and only when `coordination` is fresh and readable. Otherwise one notice is added, and only while `initiatives` is readable. Never duplicated. Matches plan §2.1. Page 1 keeps its own copy. The `copy-all-coordination` and both duplicate-notice mutants are killed.
- **Registry `page` rule:** see m2. The rule accepts only the exact string, with a `summary` default.
- **Redaction and clipping:** clipping (title 140, others 200, lists 5, docs 12) is enforced in the model with boundary tests. **Redaction is not in U1; it must be in U4 through `free_text`, with a backstop in the model preferred** (M2). Note the credential-masking rule is FR-6 / AC-6, not FR-12, which belongs to page 1.
- **`ageDays` rules vs the clamp rule:** see N1.

### What's solid

- Additive section: existing fixtures, golden and `schemaVersion` untouched, section present iff the check is registered, `NotRequired` in `Snapshot`.
- The fixtures are generated through the real `compose`, and a byte-equality test against the generator pins them. Each stage, the stale row, the flagged row, the undated rows, the hidden-count rows and the hostile title are all present. The unreadable fixture shows one notice per outage.
- Constructor tests use boundary values (cap, cap+1) and are mutation-robust, as the 29 kills show.
- Isolation of the new source from the Summary is verified for unreadable and missing results (areas stay `clear`, count 0), apart from M1.

### Open questions

1. M2(b): does the architect want the redaction backstop in the model (move `redact` out of `checks/waiting.py`), or accept producer-only redaction with U4's per-call-site mutant tests?
2. m1: are the `stale`/`flagged`/`ageDays` consistency checks wanted in the row validator, or left to U3/U4 producers and their tests?

### Proposed REVIEW.md lines

None proposed. M2's class ("a free-text field validated for length but not masked at the single egress") is a one-off until U4 shows whether it recurs.

## U2 (efforts: registered features, header-first document link, stage signals, Delivered rule)

### Scope & verdict

Commit `c3f2af08` (`dashboard/dashboard/checks/efforts.py`, the additive `waiting._docs_dirs(root, kinds)`, `tests/effortfakes.py`, `test_efforts*.py`, the frozen `efforts_corpus.json.gz`, `tests/live/measure_efforts.py`, `snapshot_efforts_corpus.py`) against `docs/plans/dashboard4.md` §2.2 to §2.4, §3 U2, §5.2 items 3, 4; `docs/requirements/dashboard-initiatives.md` FR-1, FR-2, FR-7, FR-10, AC-1, AC-2; plan gate `docs/reviews/dashboard-initiatives-plan.md`; root `REVIEW.md` (no `dashboard/REVIEW.md`).

**Verdict: needs changes.** One blocker (B1: an open effort can read Delivered through an open story item). Two majors (M1, M2), both latent on today's tree. The rest of the unit is solid: the link rule, stages and Delivered rule match the plan, and 25 of 25 mutants I applied were killed.

CPG: not applicable — a pure-Python file-reading unit reviewed by execution against the real tree, the real registry and the live `coordination` graph; no code-graph question was asked.

Checks run (all executed by me; the implementer's `tests/live/measure_efforts.py` was not used for any figure below):

- **Baseline.** Working tree: 1342 passed, but it carries uncommitted U3 files (`gitdates.py`, `test_gitdates.py`, a `test_guards_readonly.py` edit) and is not U2's HEAD. Committed tree (`git archive HEAD` into scratch, `.venv` symlinked): **1251 passed, 20 deselected**, as expected. A copy without the `.venv` fails 8 `test_main.py` run.sh tests (environment, as in U1).
- **Own measurement on the real tree** (registry fold, `coordination` graph rows via `Q_ALL_UNITS`/`Q_ITEMS`, my own glob and regex for documents and headers): 991 documents scanned, equal to my glob of the six kinds; 913 name no registered effort, 78 name exactly one, none more than one. My header regex gives the same per-effort sets as `scan_docs` for all 13 efforts that have header-linked documents (F0001 4, F0002 11, F0003 5, F0028 2, F0036 3, F0039 2, F0046 9, F0047 1, F0053 10, F0054 1, F0055 1, F0056 23, F0057 6). The slug fallback fires for no document today, so on the real tree "header only" and "header, then slug" give identical counts and only planted tests tell them apart. Stages today: None 44, Archived 3 (F0001, F0002, F0028), Delivered 3 (F0036, F0039, F0056), Requirements 3, Building 2 (F0046, F0057), Design 1 (F0003), Testing 1 (F0053). F0046 stays Building though its units are only `accepted`/`delivered`: "ever started" works, a current-state reading would say Design.
- **Delivered over real data.** My grep of every `##`+ heading naming a registered ID in the tracked history files: delivery-shaped hits only for F0001, F0028 (both Archived), F0036, F0039, F0056. F0002 ("Feature close") and F0053 ("built and verified") have no delivery-shaped heading, so they read Archived and Testing: the safe direction. The 239 open items have 57 whose ref equals a registered feature ID; none belongs to a Delivered effort.
- **Planted probes** (real `wilib` registry in tmp repos through `effortfakes`, my own scenarios): see B1, M1, M2 and "Answers" below.
- **Mutants** (copy of the committed tree, run against the three efforts test files): heading-only Delivered, no live-unit check, no open-item check, live units counted in archived ledgers, `paused` dropped from live, Archived without "all closed", Archived without `superseded`, monotone Archived, slug-only matching, header-and-slug, header-only, `gated`/`accepted` dropped from Building, `queued` added to Building, test report counts as Testing, a rejected item counts as open, history cap 16 bytes, ledgers count as Design, ref matched by suffix, history scope dropped, header scope dropped, any type of resolved item links, `Tracks` ignored, `Aliases` ignored, retired features kept as efforts: **25 run, 25 killed** (1 to 34 red tests each). Widening `_docs_dirs`'s default to six kinds is killed only by the new `test_docs_dirs_default_is_still_the_four_subject_kinds`; `test_waiting.py` stays green, so the additive-default pin lives in the new file alone.
- Read-only guard: `test_guards_readonly` walks `SRC.rglob`, so it sees `efforts.py`. Planted `import subprocess`, `import falkordb`, `from wilib import alloc`, `os.system(...)` each turn it red (see m2 for what does not).

### Findings

**B1 (blocker, verified): an open story item does not keep a heading-delivered effort open.**
`efforts.py:_open_items` matches `i["ref"] in effort.candidates` only (exact string). FR-7 says "no open backlog item" of the effort; AC-2/plan §2.3 say partial-delivery headings "never hide an open effort". The real backlog parser emits `ref='GAL-F0057-S01'` for a `### GAL-F0057-S01 — a story` heading (run: `parse_backlog` gives `('GAL-F0057-S01', True, '🔵 proposed')`). Planted in `effortfakes`: feature `alpha` with heading `<id> delivered` and `item_row(<id>-S01)` reads **Delivered**; `<id>` with `item_row(<id>)` reads open. Stories (`S`, allowed under `F`, `skills/work-items/SKILL.md`) have not been minted in this registry yet (0 of 162 events), so no real effort is wrong today; the first story under a feature with any partial-delivery heading is. The same blind spot already exists in kind on the real tree: `teco:K-016` is `🟡 in-progress (GAL-F0053)`, an open item that names F0053 only in its marker text.
Fix: count an open item as the effort's when its ref equals a candidate or is a registered descendant (`ref.startswith(candidate + "-")`; the hyphen boundary keeps `GAL-F0005` apart from `GAL-F00050`). Add the planted story item as a red test (and a `GAL-F0057-AC1`-shaped ref, which the parser also accepts if cited as a heading). Whether to also honour a feature ID cited in the marker is a design call: say so in the plan, or leave K-016-style items as a known limit stated in `efforts.py`.

**M1 (major, verified): `history_files` finds 23 of the 24 tracked history files, and the corpus test cannot notice.**
`git ls-files '*HISTORY.md' '*history.md'` gives 24; `efforts.history_files(root)` gives 23. Missing: `skills/work-items/docs/HISTORY.md` (a `<top>/<sub>/docs/HISTORY.md`), which holds `## 2026-11-10 — Work-item numbering delivered (GAL-F0001)`. Plan §2.2 says "24 here" and the corpus test "enumerates them independently with `git ls-files`". `tests/test_efforts_corpus.py:226` instead compares with `measure_efforts.history_paths`, a regex over the same four shapes the code has, plus `>= 20`; `test_efforts_pinned.py:59` pins 23 histories. So the check passes because both sides share the same shape list: a check that cannot fail on this class. Effect today: none visible (F0001 reads Archived). Direction is safe (a missed heading means fewer Delivered), but any future effort whose delivery is recorded in a component under `skills/` or another second-level docs tree stays undelivered silently.
Fix: also probe `<top>/<sub>/docs/HISTORY.md` (or `os.walk` to depth 3 for the two file names); make the corpus test compare with `git ls-files` for the two names, equality not `>= 20`; regenerate the fixture (its 23 becomes 24).

**M2 (major, verified): a bare legacy ID in `claude/docs/**` never links, so a minted legacy effort loses its documents.**
`_doc_scope` gives `claude` for every `claude/docs/...` file (it is the repo-wide agent directory, not a component with the `K-` namespace). `identity.resolve("K-030", "claude")` is `unknown`; `...("K-030", "falkor-chat")` is `unminted`. With `cobb:K-030` minted (the pinned fixture does this), 16 documents whose header says `Tracks: K-030 ...` (for example `claude/docs/reviews/agent-knowledge-base-strategy4-stage7.md`, `falkor-chat/docs/plans/agent-team-ingestion-graph.md`) name no effort, fall to the slug rule, and only those sharing the stem are kept: 15 documents instead of 15 + up to 16 more. My count of documents whose header text holds `K-030` is 16 that the code does not claim and 0 that it does by header. `test_efforts_pinned.py:74` pins `== 15` and calls it "by header"; the independent `measure_efforts.scope_of_path` uses the same `claude` scope, so the corpus test shares the blind spot. Today no registered effort is a minted legacy item, so nothing is wrong yet; plan §7 expects such efforts to be registered, and then Archived can be read from a partial document set (every claimed document archived while an unclaimed active one exists) and `changed` misses documents.
Fix: when a bare legacy token is `unknown`/`unminted` in the document's scope, try it once as `<home>:<token>` for each home of its namespace and accept it only when exactly one resolves to a registered feature (ambiguity still ignored, never prefix-matched). Pin it with the `K-030` case from real headers and correct the "by header" comment.

**m1 (minor, verified): `Doc.is_ledger` is a file-name test and misreads a plan whose slug ends in `-coordination`.**
`docs/plans/cross-initiative-coordination.md` is F0003's plan (`Status: active`, `Item: GAL-F0003`) but `is_ledger` is true, so it is listed in `Assessment.ledgers` and does not count as a Design signal. F0003 reads Design only because the superseded `cross-initiative-coordination-ids.md` plan exists; archiving or deleting that one at milestone close drops F0003 to Requirements. The `coordination` graph makes the same mistake (that path is a `:Ledger` with 0 units), so the dashboard is consistent with its source, which is why this is minor. Fix: treat a matched `-coordination.md` as a ledger only when the graph holds unit rows for it or its first table has the ledger shape; otherwise as a plan. A planted test with slug `x-coordination` and no unit rows.

**m2 (minor, verified): guard does not see file writes or the store.**
`x=open('/tmp/x','w')` and `from coordgraph.store import Store` appended to `efforts.py` leave `test_guards_readonly` green (only imports of `subprocess`/`falkordb`/`wilib` outside their homes, `os.system` and listed tokens are caught). `efforts.py` is the first checks module that walks and opens the whole repository, so a write mode is the new risk. Fix: an AST rule banning `open(..., mode)` with a write/append mode, `Path.write_text/write_bytes/unlink/rename` under `dashboard/checks/`, with a planted positive per form and a near-miss (`open(p, "rb")`, a variable named `write_text`).

**m3 (minor, verified): FR-7 and the code disagree on archived ledgers.**
FR-7 says Delivered needs "none of its ledger's units is queued, in flight or paused"; the code and plan §2.3 count units of non-archived ledgers only, pinned by `test_a_queued_unit_of_an_archived_ledger_is_not_live` (an archived ledger with a `queued` row reads Delivered; a `superseded` one stays open, verified). 18 real `queued` rows sit in archived ledgers (none of an effort today). The choice is defensible (an archived ledger is closed work), but the requirement was confirmed by the stakeholder in its wording: amend FR-7 (decision-log line) or change the code.

**n1 (nit, verified): an in-root symlink to a document is counted as a second document.** `docs/plans/h6.md -> h2.md` appears beside `h2.md` (resolved inside the root, so `_safe_file` accepts it). Symlinks outside the root are ignored and tested; the in-root case is not. Skip symlinked entries with `os.scandir`'s `is_symlink()` in `_listing` for efforts, or document it.

**n2 (nit, verified): no cap on how many efforts one header may claim.** A header with 10,000 IDs is cut at the 16 KiB read, resolved in 0.13 s total, but it can still claim ~1,400 IDs, so up to all 57 efforts: the document would block their Archived stage and set every effort's `changed`. The real maximum is 1 effort per document. Optional: a document naming more than, say, 8 efforts names none (stated in the plan).

### Answers to the brief's specific questions

- **Delivered rule, planted on my own cases:** alias heading `C-1001 delivered` with minted `cpg:C-1001`: Delivered when no item is open, open when `cpg:C-1001` is open. Bare legacy heading in another component's history (`a/docs/HISTORY.md`): no effort delivered. Heading for a longer ID (`C-10010`): none. Rejected item (`⚪ rejected`, `rejected`, `❌ rejected`, any case): does not keep open; `proposed`, `deferred`, `in-progress`, empty and null markers do. `superseded` ledger with a queued row: stays open. Archived ledger with a queued row: Delivered (m3). Open story item: Delivered (B1).
- **Archived read-now and superseded:** archived requires one `archived` and every matched document `archived` or `superseded`; a headerless one blocks it (my parse probe: `Archived`, backticked, with a parenthetical and upper case all canonicalise to `archived`; a BOM is stripped by `_read_head`). A new active document sends it back; the monotone-Archived mutant is killed by 6 tests.
- **Testing and Building:** Testing is a test plan, a report adds nothing (matches FR-7's final wording; the decision-log line that said "no report yet" is overturned by "furthest ever"). Building tokens in `efforts.py:BUILDING_TOKENS` are `in-flight, paused, delivered, gated, accepted`, produced by `coordgraph`'s `statusToken`; real rows hold `accepted, delivered, gated, in-flight, paused, queued, abandoned, unknown`, so `unknown` (106 rows, all archived ledgers, no effort) never proves Building. A ledger whose units were all delivered still proves Building (F0046, F0056, tested). An effort whose ledger file is deleted loses Building: units are read per matched ledger path, which the plan lists under "Stays unrecorded"; acceptable, and the same holds for any document signal ("only deletion loses it").
- **Link rule:** header first, slug fallback, a document naming a story or defect falls back to the slug family (tested, killed by the `type-any` mutant); unminted and ambiguous tokens are ignored; `dashboard4*` resolves to F0057, `dashboard-coordination.md` to F0056 on the real tree. See M2 for bare legacy tokens.
- **`waiting._docs_dirs`:** additive, default `_SUBJECT_DIRS` unchanged, `test_waiting.py` and the whole suite green.
- **Hostile content:** 16 KiB head read, 3 MB single-line header, binary file, CRLF header, symlink to `/etc/passwd` (ignored), 10,000-ID header: all handled, 0.13 s. A history file over the 16 MiB cap is read to the cap; histories put the newest heading first, so the cut loses the oldest headings, which can only unmake a Delivered, never make one. A 20 MiB file takes 0.45 s; a heading straddling the cap and a multibyte cut both read as not delivered. Full real-tree assessment: 0.2 s.
- **Frozen fixture:** 990 documents and 23 histories (the live tree has one more document today; and the history miss is M1). I reparsed every one of the 990 stored header lines with `parse_header` and compared `doc_status`, `Item`, `Aliases`, `Tracks` against the real file: 0 differences. No credential-shaped text (patterns for `sk-`, AWS, `ghp_`, `xox`, private-key blocks, `password=`, `api_key=`, `/home/`, email) found in the 552 KB uncompressed JSON; it holds headers, headings, the tracked registry and graph-shaped rows, all already committed. 67 KB is fine. It cannot rot silently against the live tree (it is frozen); it can break loudly through `wilib.legacy.mint`/`links.set_attr` changes. Its exact figures are only as independent as the code that produced them: see M1, M2.

### What's solid

- Pure functions over plain rows; no subprocess, no write, no connection in `efforts.py`; reads are capped (16 KiB heads, 16 MiB history).
- The Delivered rule has three independent legs and each is killed by its own mutant; archived and superseded ledger handling, rejected-item handling and longer-ID handling behave as planned.
- Header linking agrees with my independent regex on every real effort; the two dashboard rounds resolve apart.
- Mutation resistance is high (25 of 25).

### Open questions

1. B1: honour a feature ID cited only in an item's marker text (`teco:K-016 ... (GAL-F0053)`), or state it as a known limit?
2. M2: is a bare legacy ID in `claude/docs/**` meant to resolve through the namespace's homes, or must such documents carry the `cobb:K-030` form?
3. m3: amend FR-7 to "non-archived ledger", or change the code to count archived ledgers too?

### Proposed REVIEW.md lines

Target `REVIEW.md`, heading "Always check" (source: U2 M1): add "A corpus test's 'independent' enumeration of tracked files is checked against `git ls-files` for the whole file class (equality of the two sets), not a regex over the shapes the code under test already knows; a `>= N` bound is a check that cannot fail on a missed shape." The existing line "A parser of free-text documents ... is run over the whole real corpus" stays; this one adds the enumeration leg.

## U3 (git last-changed dates: `checks/gitdates.py`, `tests/test_gitdates.py`, guard allowlist; commit `173f6bc5`)

### Scope & verdict

Reviewed `git show HEAD` against `docs/plans/dashboard4.md` 2.5, 3 U3, 5.2 item 6, the plan gate (M4, M5, P2-4), FR-2/FR-4, root `REVIEW.md`. Everything below was run on scratch repos under the session scratchpad (git 2.43); the real repository was only read.

**Verdict: approve with suggestions.** No blocker: no call writes, no hostile repo-local config ran a program, no stamp is forged or clamped, and processes and fds do not leak. Three majors (M1 to M3) should be closed before U4 consumes the result; M1 changes what the page says about active work.

CPG: not applicable — no code graph in this component's scope; the review is by execution on scratch repos.

Baseline: `test_gitdates.py` + `test_guards_readonly.py` 149 passed (91 + guards). The first full run gave 1340 passed, 3 failed, 20 deselected: the 3 are `test_efforts_corpus.py`, which pass alone (9 passed). Another agent is editing U2 files and fixtures in the working tree (`efforts.py`, `efforts_corpus.json.gz`, `test_guards_readonly.py` show modified), so the failures are concurrent churn, not U3. I did not get a clean full-suite run.

### Findings

**M1 (major, reproduced): staged-but-uncommitted documents are not detected, so active work still reads stale or "not recorded".**
`ls-files -m -o` lists worktree changes against the *index*, not against HEAD. Planted: a committed doc (2026-03-01) edited and `git add`ed, plus a new doc `git add`ed. `last_changes` returns the old commit date for the first and `None` for the second; `git ls-files -m -o --exclude-standard` prints nothing. This is the M5 case (active uncommitted work looks stale) for anyone who stages before committing, which the agents here do. Plan 2.5 says "modified or untracked in the working tree"; staged is neither.
Fix: add one more read-only call, `git diff-index --cached --name-only -z HEAD -- <dirs>` (checked: it lists both planted files, exit 0, writes nothing), add `diff-index` to `ALLOWED_VERBS`, and union its output into `dirty`. Test: the planted staged edit and staged new file, each with a file time inside bounds. Note a fresh repo with no HEAD makes `diff-index` fail; fall back to `git ls-files -s` or treat the failure as "no staged set" explicitly and test it.

**M2 (major, reproduced): `refs/replace` hijacks commit dates; neither the env scrub nor the flags cover it.**
Planted `git replace -f <c1> <fake>` where `fake` carries committer date 2026-12-01 over the same tree. Result: `docs/plans/a.md` reads 2026-12-01; `git --no-replace-objects log -1 --format=%cI -- a.md` says 2026-03-01. The env scrub removes `GIT_REPLACE_REF_BASE` and `GIT_NO_REPLACE_OBJECTS` but the *repo* holds the refs. A replace ref is a local, silent edit of history that this "not recorded, never a guess" module then reports as a date. Fix: add `--no-replace-objects` to `build_argv` (global option, also stops `.git/info/grafts`). Test by the same planted ref, expected date computed from the commit's own `GIT_COMMITTER_DATE`.

**M3 (major, reproduced by mutation): two checks cannot fail, and the environment test reads its expectation from the function it checks.**
- `test_a_gitignored_untracked_file_has_no_date` passes with `--exclude-standard` removed (mutant `ls-no-excl` survives): the planted file has mtime of the real now (2026-12-21) while the test clock is 2026-06-01, so the stamp is rejected as "future" and `None` results for the wrong reason. With the real clock the mutant returns the date (checked). Fix: `os.utime` the ignored file to `WALL - 3600`, as the sibling untracked test does.
- `test_the_environment_is_exactly_the_scrubbed_set` compares the recorded env to `git_env(...)` itself, so any key added to `git_env` passes (mutant adding `LANG` survives). Fix: pin the literal key set (`{PATH, HOME, LC_ALL, GIT_OPTIONAL_LOCKS, GIT_TERMINAL_PROMPT, GIT_CONFIG_NOSYSTEM, GIT_CONFIG_GLOBAL}`) in the test.
- Surviving mutants with no detecting test: `stdin-inherit` (drop `stdin=DEVNULL`) and `no-ext-diff` (drop `--no-ext-diff`). The second is inert (`log` without `-p` runs no diff driver; checked below), so keep it or drop it; the first needs a test that git sees an empty/closed stdin (the recorder can `cat /proc/self/fd/0` or `test -t`/read to EOF).

**m1 (minor, reproduced): "newest commit date" is really "first commit listed".**
Docstring and plan say newest; the code takes the first commit in `git log` order. A history with a newer commit that has an older committer date (clock skew, `--date`) reports the older date (planted: 2026-05-01 then 2026-02-01 committed after it reads 2026-02-01). The real tree is unaffected: over all 1026 tracked documents under the six docs kinds, first == max committer date for every one, and the result equals per-path `git log -1` for every non-dirty one (0 mismatches). Accept the behaviour and say "first listed" in the docstring and DESIGN bound next to the `%cI` rebase bound, or take the max over the listed commits (cheap: dates are already parsed).

**m2 (minor, reproduced): user-level ignore file still read.**
`GIT_CONFIG_GLOBAL=/dev/null` does not stop `$HOME/.config/git/ignore`; with `u.md` listed there an untracked doc reads `None`. The failure is toward "not recorded", never a wrong date. Pass a throw-away `HOME` (nothing in these three calls needs the real one) or document it. `home` is already a parameter.

**m3 (minor, reproduced): a non-finite `wall()` is a `git` failure, not "not recorded".**
`wall = nan` or `inf` raises in `_in_bounds` (`datetime.fromtimestamp`), caught by the blanket handler: result is `failure="unexpected"` with a logged traceback and every date `None`. The mtime path checks `math.isfinite(now)`, the commit path does not. Harmless (fails closed) but it raises a `git` notice for a clock fault; guard `now` once at the top of `_last_changes`.

**n1 (nit): names that git quotes read `None`.** A document whose name contains a newline, tab, `"` or `\` is printed in quotes by `log --name-only` (only non-ASCII is unquoted by `core.quotePath=false`) and never matches: `None`, fail-safe. Could use `-z` for `log` too (the format then needs a different separator); not needed for the real corpus.

### Answers to the brief

- **Does any of the three calls write?** No. `.git` tree hash (every file's bytes and mtime, index included) identical before/after on a repo with a dirty and an untracked doc, a hostile config and `gc.auto=1`, `gc.autoDetach=false`; no `packed-refs`, `FETCH_HEAD` appeared. The committed test compares bytes only (no mtimes), a bound.
- **Hostile repo-local config:** planted one executable that logs its invocation, wired to `core.fsmonitor`, `core.pager`, `core.sshCommand`, `core.hooksPath`, `core.editor`, `core.askPass`, `core.gitProxy`, `core.attributesFile`, `log.showSignature`+`gpg.program`, `diff.external`, `diff.textconv`, `diff.d.textconv/command`, `filter.f.clean/smudge/process` (with `.gitattributes` using them), `include.path` (to a file setting `core.fsmonitor`), `alias.log`, `uploadpack.packObjectsHook`, `safe.directory=*`, `gc.auto`. Under `last_changes` nothing ran (marker never created). Positive control: a naive `git status` / `git log -p` on the same repo fired it. Mutant check: removing `-c core.fsmonitor=false` makes it fire (test killed it too), so that `-c` is load-bearing; the others are inert for these verbs (no diff, no checkout, no network, no commit). `--no-pager` mutant is killed. Residual: `.git` as a *file* with `gitdir:` pointing elsewhere is followed, and the compare of `--show-toplevel` with root catches a mismatch only by path; accepted.
- **Env scrub vs variables git/libc read:** the env is built from scratch, so `GIT_CONFIG_COUNT/KEY/VALUE`, `GIT_CEILING_DIRECTORIES`, `GIT_DISCOVERY_ACROSS_FILESYSTEM`, `GIT_NAMESPACE`, `GIT_SHALLOW_FILE`, `LD_*`, `TZ`, `LANG`, `XDG_CONFIG_HOME` are absent (test plants 40+; a parent `GIT_DIR` etc. is killed by the `env-os` mutant). `LC_ALL=C` and a different parent `TZ` (Pacific/Auckland) do not change `%cI` parsing: `2026-03-01T10:00:00+02:00` gives 08:00 UTC. Not covered by the scrub: repo contents (`refs/replace`, M2) and `$HOME/.config/git/{ignore,attributes}` (m2).
- **Future/naive/bounds:** +3600 s accepted, +3601 rejected (mutants `future-le`, `future-plus1` killed); naive and pre-2000 rejected; `clamp-commit`/`clamp-file` mutants killed (the clamp rule holds). Dirty file with a bad mtime reads `None`, not the older commit (mutant killed); this is the implementer's deviation and it matches P2-4. The deviation is sound but note a forgotten dirty file with a *future* mtime then hides the effort's date entirely.
- **Parsing hostile input:** subject and author are not in the format; the stream is split on NUL, which neither a path nor a date can contain. Planted a commit message containing newlines, a date-lookalike line and a path-lookalike line: no effect. Planted names with newline, tab, quote, backslash, dash prefix, space, non-ASCII: the first four quoted and read `None` (n1), the rest dated correctly. The format cannot be forged by a name or a message.
- **Timeout, process group, leaks:** 200 runs against the real tree, 0.10 s each, fds 4 to 4, threads 1 to 1, no children. 20 timeouts against a fake git that backgrounds `sleep 30` and sleeps (0.2 s budget): all returned `timeout`, fds 4 to 4, no `sleep` left. Mutants `no-killpg`, `kill-proc-only`, `no-newsession` are killed. Bound: a descendant that leaves the session (`setsid`) would hold the pipe and `stdout.close()` could block on the reader's lock; git does not do this and the hostile-config run showed nothing spawned.
- **Output cap:** `cap-off` and `pump-nolimit` killed; the real tree's log is about 0.5 MB against 4 MiB.
- **Topologies:** symlinked root, linked worktree (`.git` is a file), full clone, nested copy, shallow, no `.git`, merge history all dated or rejected as planned (merge-only conflict resolutions are not listed by `log --name-only`, the same as `git log -1`). Grafts: `.git/info/grafts` did not change the planted result; covered anyway by M2's flag.
- **Deviations:** (a) directory pathspecs: sound; mutant `dirs-from-paths` killed, real-tree 0.15 s for 542 docs; (b) first listed commit, no fallback: sound for no-fallback (`fallback-older` killed), see m1 for "first"; (c) bad dirty mtime `None`: sound.
- **Guard change:** `IMPORT_ALLOWLIST` is keyed by the path relative to the package (`checks/gitdates.py`), so another module cannot borrow it; a planted `import subprocess` in `checks/efforts.py` is caught and the allowed-homes test accepts the new home. Pre-existing bound, not new: the guard names module imports, so `asyncio.create_subprocess_exec`, `os.popen`, `os.spawn*` and `pty` anywhere are not refused. Whether to widen it is U3-independent; mention for the DESIGN layer-4 sentence.
- **Real-tree cost:** one pass over 542 matched documents 0.15 s (plan: 0.26 s for the plan's tree); 1026 documents of the six kinds repo-wide agree with independent per-path `git log -1` in 0 of 1026 mismatches, and one dirty document (`claude/docs/reviews/coordination-graph-guard.md`) is dated by file time. 20 000 distinct directory pathspecs timed out rather than failed on argv; not reachable from real registry paths.

### What's solid

- Argv builder is the single place verbs are named; literal pathspecs and `--` are pinned by real-repo tests (`a[1].md`, a dash-leading name) and by mutants.
- The clamp rule is respected on both stamp paths; "not recorded" is never replaced by a guess.
- Failure handling reaches a closed `ReasonClass`, raw text stays in the log, and `invalid-config` and `timeout` are separate.
- Process handling: group kill in `finally`, bounded reads, one shared deadline. No leak in 200 cycles.

### Open questions

1. M1: is staged-only work meant to count as "uncommitted" for FR-2? The plan's wording says working tree; I read the intent (M5) as including the index.
2. m1: keep "first listed" (matches `git log -1`) or take the max committer date?

### Proposed REVIEW.md lines

None proposed. M3's class (a "future-stamp rejected" test passing because the planted file's real mtime is already rejected, hiding a mutant) is already covered by the "a check that can fail and pass" line; this is one instance.

## U3 Pass 2 (gate fixes, commit `a0ae6f88`)

### Scope & verdict

Re-ran on scratch repos (git 2.43) every Pass 1 finding against `a0ae6f88`, mutated the new code on copies (15 mutants), and re-planted the hostile configuration with the added `diff-index` call. CPG: not applicable (execution on scratch repos). `test_gitdates.py` passes on a copy (101 passed).

**Verdict: needs changes.** One blocker, and it is a correction to my own Pass 1: **B1**, a repo-configured filter driver runs a program under `ls-files -m`. Pass 1 reported "nothing ran" for filter drivers; that plant did not reach the code path (see B1), so that line of Pass 1 is withdrawn. All three Pass 1 majors are fixed.

### Disposition of Pass 1 findings

- **M1 fixed.** A staged edit and a staged new file are both dated by file time (planted, wall=real); `diff-index --cached` lists them, a staged `rm` keeps its commit date; mutants `drop-diffindex-union` and `diffindex-no-cached` killed. Residual n2.
- **M2 fixed.** The planted `refs/replace` now reads 2026-03-01 (was 2026-12-01); mutant `no-replace` killed.
- **M3 fixed.** Mutants `exclude-std`, `stdin` and `home-leak` (a `LANG` key) are now killed. `no-ext-diff` still survives, inert as Pass 1 said (nit, leave it).
- **m1 fixed.** Max over listed commits: the skewed history (May then February) reads 2026-05-01; real tree: 1026 documents, 0 mismatches against per-path `git log -1`, 0 `None`.
- **m2 fixed.** `core.excludesFile=/dev/null` beats both `$HOME/.config/git/ignore` and a repo-config `core.excludesFile` (planted both: both documents dated). Repo-local `.git/info/exclude` still hides a document (`None`, fail-safe; acceptable).
- **m3 fixed.** A NaN/inf clock now returns all `None` with a quiet note instead of a traceback and a `git` notice; mutant `clock-guard` killed.
- **n1 unchanged** (quoted names read `None`).

### Findings

**B1 (blocker, reproduced): `ls-files -m` executes a repo-configured filter driver.**
To decide whether a tracked file is modified, git compares content when the index entry's stat data is ambiguous (a racily-clean entry, i.e. a file staged or checked out in the same second as the index write). That comparison runs the file's `clean` conversion. Planted: `.gitattributes` `*.md filter=f`, `.git/config` `[filter "f"] clean=smudge=process=<logging program>`, one doc staged and unchanged. The built argv (`build_argv(.. "ls-files","-z","-m","-o","--exclude-standard")` under `git_env()`) ran the program (marker written) and exited 128 (`the remote end hung up unexpectedly`, the process filter failing), so the dates all read `None` with an `unexpected` notice. Same call with `-c filter.f.clean= -c filter.f.process= -c filter.f.smudge=` ran nothing. `--attr-source=<empty tree>` did **not** help (worktree attributes still read; marker fired). `log`, `rev-parse` and `diff-index --cached` ran nothing in the same repo (each checked alone). The `core.fsmonitor`, pager, hooks, diff and textconv plants from Pass 1 remain inert; my Pass 1 filter plant used a modified file whose size differed, which git decides without reading content, so it never reached the conversion.
Impact: a checkout whose config declares a filter (git-lfs does, by design) runs that program on every 15 s cycle inside the dashboard process's identity; without one, no effect. This repo has no `filter.*` config today (`git config --get-regexp '^filter\.'` empty), so today it is latent; the requirement that the read neutralise repo-local config does not hold.
Fix, implementer's choice, each needs the planted test (racy staged file, clean-only and process filters, a driver name containing a dot): (a) list the configured drivers with one more read (`git config -z --name-only --get-regexp '^filter\..*\.(clean|smudge|process)$'`) and force each to empty with `-c`, or refuse (`None`, note) when any is configured; (b) detect modified files without content conversion, e.g. by comparing the index entry stat with `lstat` in Python from `ls-files --debug -z`. A passing test must go red when the `-c` list is emptied (the existing `fsmonitor` mutant shows the pattern).

**m4 (minor, mutant survives): the poisoning rule is tested in one order only.**
`_parse_log` poisons a path when any listed date is untrustworthy. Mutant "a later bad date keeps an earlier good one" (`no-poison`) survives all 101 tests: only the bad-listed-first order is pinned. Add the planted case (good newer commit, then an older pre-2000 or future commit for the same path) and assert `None`.

**m5 (minor, design, reproduced): poisoning is broader than its reason.**
A pre-2000 date can never exceed a good date, so poisoning on it discards a known-good newest date; one such commit (an epoch-0 import, a rebase artefact) makes every document it touched "not recorded" for good, as does one future-dated bulk commit (>3600 s of skew) over every document it touched. Planted: `a.md` with a 1999 commit then a 2026 commit reads `None`. Real tree: not hit (earliest commit 2025-11-15, none in the future), so this is a judgement call: if "never a guess" is the rule, keep it and state it in DESIGN; otherwise ignore pre-2000 stamps when a good one exists, and poison only on future/naive/unparsable. Poison does not leak to sibling documents (checked) and a dirty document with a good file time is dated by that time, which is right (an edit is newer than any commit).

**n2 (nit, reproduced): a repository with no commit yet fails.** `log` and `diff-index ... HEAD` exit 128 on an unborn HEAD, so a fresh repo with staged documents yields an `unexpected` notice, as before the fix for `log`. Harmless for this lab; say so or treat it as "not recorded".

### Interactions and measurements

- **Fixes against each other:** the max rule and poisoning compose as stated (m4/m5); the clock guard runs before any call, so a bad clock cannot reach the bounds code; a dirty path overrides poison with a good mtime and `None` for a bad mtime, with the bound check unchanged; `--no-replace-objects` leaves the shallow and top-level checks as they were (cases pass).
- **Fourth call vs the shared deadline:** `diff-index` takes the same deadline as the others; the budget is `min(5, timeout/2)` = 5 s for a 10 s check.
- **Read-only:** `.git` hash (bytes and mtimes, index included) identical before and after `last_changes` with a staged file, dirty file, hostile config and `gc.auto=1`; no `packed-refs`/`FETCH_HEAD`. `diff-index --cached` reads the tree and index only.
- **Cost on the real tree:** 1026 documents, four calls: 0.34 to 0.37 s per cycle (5 runs); 200 runs of a 20-document set 6.4 s, fds 4 to 4, no child left.
- **Mutants run (15):** killed 13; survivors `no-poison` (m4) and `no-ext-diff` (inert).

### What's solid

- Staged-file handling, replace-ref immunity, excludes neutralisation and the clock guard are each pinned by a test that goes red under its own mutant.
- The environment test now pins literal keys; the verb allowlist is mutation-checked (`status` added turns a test red).
- Cost and leaks unchanged in kind by the fourth call.

### Open questions

1. B1: option (a) or (b)? (a) keeps git as the single source; (b) removes the exposure entirely.
2. m5: keep strict poisoning or ignore pre-2000 stamps when a good one exists?

### Proposed REVIEW.md lines

Source: B1 (this review; Pass 1 plant missed it).
- Under "Always check", add: "A claim that a git call (or any tool that reads repo-local configuration) runs nothing from a hostile repository is checked with a plant that reaches each execution path, not only a config key being set: for git, a filter driver with a racily-clean staged file (content comparison), a `clean` and a `process` driver, a driver name containing a dot, alongside fsmonitor, pager, hooks, textconv and gpg; with a positive control that the plant fires on a naive call."

## U2 Pass 2 (gate fixes, commit `278af8b2`)

**Verdict: approve with suggestions.** B1, M1, M2, m1, m2, n1 and n2 are fixed and re-verified by execution; no blocker or major remains. m3 stands as a requirements-wording matter for the caller. CPG: not applicable (same basis as the U2 pass).

Checks run: committed tree (`git archive HEAD`, `.venv` symlinked) **1390 passed, 20 deselected**. Real tree re-measured (the registry has since gained F0058 to F0063, so the stage counts moved: None 44, Requirements 12, Archived 3, Delivered 3, Building 3, Testing 2, Design 1). 14 mutants run against the efforts and guard tests, **14 of 14 killed**: exact-ref-only items, no hyphen boundary, sub-history probe dropped, namespace fallback without the exactly-one rule, namespace fallback off, cap off, ledger-by-name, ledger without graph rows, ledger without the table test, in-root symlink check off, and three originals (heading-only Delivered, no live-unit check, monotone Archived, slug-only matching).

Dispositions:
- **B1 fixed.** `_owns` accepts a candidate or `<candidate>-...`; planted `<id>-S01` and `<id>-FR1` items now keep a heading-delivered feature open, and `alpha`'s item no longer matches `alpha0` (hyphen boundary). The marker-text case is now a stated limit in the module docstring (`teco:K-016 ... (GAL-F0053)`); it should reach the live spec at close.
- **M1 fixed.** `history_files` gives 24, includes `skills/work-items/docs/HISTORY.md`, and a test compares with `git ls-files` for the two names (the `no-subhistory` mutant is killed by it and by the per-shape test).
- **M2 fixed.** My own count over the frozen fixture: `K-030` 31 documents (30 whose header names it plus 1 slug-family), `C-1001` 253 (248 plus 5 slug-family); no header-naming document is unclaimed for either. Own planted cases: with `cobb:K-030` and `a:K-030` both features, a bare `K-030` in `claude/docs` is unresolved; a longer `K-0300` links nothing.
- **m1 fixed.** `cross-initiative-coordination.md` now has 0 ledgers and is a plan on the real tree (F0003 Design with 5 documents). A coordination-named plan is a ledger with a unit table in its head or with graph unit rows. Checked against the Delivered live-unit rule: a ledger with a table in its head and a `queued` graph row stays open; a ledger whose table lies past 16 KiB is still a ledger when the graph has its rows, so its queued units still hold the effort open (planted). A late-table ledger with no graph rows reads as a plan, but then no unit rows exist either, so nothing is lost.
- **m2 fixed.** Appended to `efforts.py` and run through `test_guards_readonly`: `open` with `'w'`, `mode='ab'`, `'r+'`; `Path.write_text`, `.unlink`, `.mkdir`, `.touch`, `.open('w')`; `os.remove`, `os.rename`, `os.makedirs`, `os.symlink`, `os.open(O_WRONLY)`, `shutil.rmtree`, `io.open('w')`; `coordgraph.store` in three import forms: all red. `open(p, 'rb')`, `import tempfile` stay green.
- **m3 stands** for the caller: FR-7 versus the plan on archived ledgers (code unchanged, pinned by test).
- **n1 fixed.** An in-root symlinked document and a symlinked directory are not counted (planted both, one document remains).
- **n2 fixed.** A header naming 9 or more efforts names none and falls back to the slug family (planted 8, 9 and 10: 8 claims 8, 9 claims only the slug effort, 10 claims none by an unrelated stem).

New findings, all nits (no action needed to close the unit):
- **n3.** A bare legacy ID unresolved in the document's scope is claimed by the one registered *feature* among its namespace homes even when another home holds the same ID as a non-feature item (`a:K-030` a `K` item, `cobb:K-030` the feature: a `claude/docs` header `K-030` links to the feature). The "several owners" rule counts features only. Matches the repo's convention that `claude/docs` K- IDs are cobb's; say so in the docstring or require no other registered owner of any type.
- **n4.** The write guard does not see a non-literal open mode (`m='w'; open(p, m)`), `os.utime` or `os.chmod`; `import shutil` and `import tempfile` alone pass (their write calls are caught). Low value; the module has no such call.
- **n5.** The cap of 8 drops a legitimately wide document (a review tracking 9 features) from all of them; it keeps the slug family. Stated limit; fine.

Fix-versus-fix interactions checked: namespace fallback feeds the cap (the fallback resolves first, the cap counts resolved features, so one fallback token cannot widen a document past 8); ambiguous or two-feature fallbacks resolve to no uid and therefore leave the document to the slug family; the ledger discriminator (`unit_paths` comes from all unit rows, ledger paths from matched documents) leaves the Delivered live-unit rule and the dashboard ledgers (F0056, F0057 still show progress and ledgers) unchanged.

## U3 Pass 3 (Pass 2 fixes, commit `7d57b8c7`)

Re-run by execution on scratch repos (git 2.43). CPG: not applicable. `test_gitdates.py` + `test_guards_readonly.py` 176 passed; I did not re-run the full suite. Note: the shared scratchpad directory `mut/` was overwritten by another session mid-run; I redid the mutants in my own copy (`m3/`).

**Verdict: approve with suggestions.** B1 is fixed; no new blocker or major.

### Dispositions

- **B1 fixed.** Plant: committed repo, one doc staged just before the call (racy index entry), then the config and attributes planted. Under `last_changes` the program never ran in any of: clean-only; process-only; `required=true` with clean; dotted name (`a.b.c`); a name that looks like a variable (`x.clean`); non-ASCII/bracket name; a quote and a backslash in the name; filter only via `include.path`; only via `includeIf gitdir:`; `.gitattributes` in `docs/plans/`; `.git/info/attributes`; `config.worktree`; subsection case `Evil`; variable case `CLEAN`; section `FILTER`; old-style `[filter.Evil]` (git lowercases it; with attribute `evil` the naive call fires and the guarded one does not). Positive control: the naive `ls-files -m -o` fired in each of those. Exceptions where the control did not fire (smudge-only, a name with a space the attribute parser cannot carry, attribute case that git itself does not match) prove nothing and are not counted. The enumerated name matches the case git uses at lookup, because `--name-only` prints the subsection verbatim and git compares the subsection case-sensitively.
- **The `config` call** (`-z --name-only --get-regexp ^filter\.`) with hostile `include.path` (including a missing file), `includeIf onbranch`, `includeIf hasconfig:remote.*.url`, and `core.fsmonitor`/`pager`/filter programs: nothing ran, the `.git` hash (bytes and mtimes) was identical after three runs. A broken config file gives `unexpected` (exit 128), fail-closed. `build_argv` checks only the first three args, so `config -z --name-only --get-regexp ^filter --unset-all` passes the guard; I ran it (also `--unset`, `--remove-section`): git applies the get action and writes nothing (value still set). Not reachable (the one call site is constant); nit n3.
- **Name refusal.** A driver name containing `=` (planted `filter "a=b"`) makes every date `None` with a quiet note and no notice: fail-safe, but the operator sees only "not recorded" everywhere. Nit n4: say so in the note or raise the `git` notice.
- **m4 fixed** (mutant `poison-order` killed). **m5** kept strict by decision (docstring says so). **n2 fixed**: an unborn repo returns quiet "no commit yet" (planted: no failure, no notice).
- **Mutants on the new code (13):** all killed, including `no-process`, `no-clean`, `no-required`, rpartition-to-partition (dotted names), `=` allowed, config call skipped, `ok_codes` widened, unborn check removed, config guard removed, overrides dropped from `log`.

### Interactions and cost

Six calls now (rev-parse, rev-parse HEAD, config, log, ls-files, diff-index) share the one deadline. Real tree, 1026 documents: 0.33 to 0.34 s per cycle (5 runs), unchanged from Pass 2 (0.34 to 0.37 s); 0 `None`, no failure. 200 runs: 6.2 s, fds 4 to 4, no child left. The override list is built once per cycle and passed to `log`, `ls-files` and `diff-index`; the two `rev-parse` calls and `config` run without it, and none of them compares content (checked: marker never fired from them).

### New findings

None above nit: n3 (guard prefix-only, unreachable), n4 (silent refusal note). 

### Proposed REVIEW.md lines

None beyond the Pass 2 proposal (B1), which stands.

## U4 (assembly: `checks/initiatives.py`, shared `ReadOnlyIdentity`, guidance entries; commit `aca5ee6f`)

**Verdict: approve with suggestions.** No blocker. One major (a cluster of unpinned behaviours: eight behaviours of the new check survive mutation), four minors, three nits. CPG: not applicable (`dashboard/` is outside the loaded graphs; evidence is execution on scratch copies).

Scope: `initiatives.py`, `registry.py`, `guidance.js`, `coordfakes.py`, `measure_initiatives.py`, the new tests, against `docs/plans/dashboard4.md` 2.1, 2.4, 3 (U4), 5, 6 and FR-3..FR-9, AC-1..AC-8. The U3 gate-fix commits (`7d57b8c7`, now HEAD `17fe79e5`) landed while I worked; they touch `gitdates.py` and its tests only, so the U4 findings stand. Checks run (all scratch, nothing under the working tree touched):
- Suite: `git archive` of `aca5ee6f` (with a `git init` for the corpus tests): **1443 passed, 20 deselected**. The same on HEAD `17fe79e5`: **1460 passed, 20 deselected**. `ruff check` on the touched files: clean.
- Real tree, read-only (the check from the archive against the real repo and the `coordination` graph on `falkordb-dev`): 68 registered features. Check wall time over 10 cycles **0.62 / 0.64 / 0.71 s** (min / median / max; the default budget is 12 s). Stages: none 44, Requirements 12, Building 3, Delivered 3, Archived 3, Testing 2, Design 1; open 62, delivered 3, archived 3; flagged 13, stale 11, blocked recorded 0, waiting 7. Coverage `{total 68, stage 24, progress 10, blocked 0, changed 24}`. `initiatives` section **26,869 bytes** (the plan said about 21 KB for 57 rows). Composed body with only `initiatives` and `coordination` populated: **35,808 bytes** (the four probes add notices or nothing; I did not start them). Row worst case is about 4.5 KB (12 paths x 200, 10 lines x 200, title), so 68 rows stay under about 310 KB.
- 54 mutants of `initiatives.py` against `test_initiatives.py` + `test_registry.py`: **38 killed, 16 survived** (13 of the survivors are real gaps, listed in M1; 3 are equivalent or by-contract, below: `stale` via `ageDays`, the `slug` plain-fallback, the `component` fallback).
- Hostile planting through the real `compose`: credential shapes (`sk-`, `ghp_`, `AKIA`, `Bearer`, `password=`, JWT, `postgres://user:pass@`) in registry titles, a paused question, unit labels, status text, a needs token, a document file name and a document `Tracks:` value; hostile exception messages (`Exception`, `ConnectionError`, `TimeoutError`, redis `ConnectionError`/`TimeoutError`/`ResponseError`, `OSError`, `KeyError`, each carrying a credential string); a corrupted registry file carrying one; a fake `git` printing one on stdout and stderr and exiting 128; a fake `git` that sleeps; no `git` on the path.

### Findings

**M1 (major, verified by mutation): eight behaviours of the new check are pinned by no test.** Each mutant below survives `test_initiatives.py` + `test_registry.py`; I ran each in a copy.
- `_by`: blocked-item findings attributed to **every** effort (`f.kind == "blocked-item"` with no key test), and attribution by `ref` only (the backlog path ignored). The existing attribution test plants units only; I ran the correct code on a planted item for `alpha` and none for `beta` (alpha `{'by': ['a:K-2 (a/docs/BACKLOG.md)']}`, flagged; beta `None`), so the code is right and unguarded.
- `_waiting`: the `review` key and the `requirement` key are each droppable (`WAITING_PATH_KEYS` minus one) with every test green. Only the `ledger` path is tested.
- Caps: removing the `[:ROW_LIST_MAX]` slice in `_waiting` (or `_by`) survives. Executed consequence: 8 waiting findings on one ledger make `InitiativeRow` raise and the **whole page 2 reads `initiatives unreadable: unexpected`** (rows 0). The slice is the only thing between one chatty effort and an empty page; it needs a planted 6+ case for both lists.
- `_whole_docs`: the whole filter and, separately, its `plain(p) == p` half can be removed unnoticed. The code is right today (planted a 230-character name, a name with a newline, a tab and a bidi override: all four dropped and counted in `docsMore`), but no test says so.
- `coverage.changed` counted over open efforts only survives (no delivered or archived effort with a date in any coverage test; the plan says every registered feature).
- Default order: the tie on `id` is unpinned (dropping it and reversing it both survive; FR-9 / AC-8 in the plan say "tie on `id`"). The existing order test has no two efforts with equal flag and date.
- Title fallback to the slug when the title is empty (`or e.slug`) survives; the existing test covers only "no slug, no title".
- `_utc` without `astimezone(UTC)` survives: every test passes a UTC stamp. `GitDates` documents UTC, so this is defence, but the conversion is the module's own claim.
Fix: one planted test per bullet (two efforts, one item for one of them; a review-path and a requirement-path waiting finding for one of two efforts; 6 waiting and 6 blocked entries expecting 5 and a readable page; a hostile name expecting it absent from `docs`; a delivered dated effort in coverage; two efforts with equal date and flag in id order; slug-only title; a `+05:00` stamp expecting the UTC string).

**m1 (minor, verified): a title that sanitises to nothing reads blank.** A registry title of `\x07\x07` or `U+200B` gives `title == ""` (the `or slug or id` fallback runs *before* `free_text`). The page shows an empty lead, against FR-2 "never blank", and the page gate's string check may refuse it. Fix: compute the fallback after sanitising, `free_text(title) or free_text(slug) or id`; plant `\x07` and `\u200b`.

**m2 (minor, verified on the real tree): F0057 is flagged "Waiting on you" wrongly.** `docs/requirements/dashboard-initiatives.md: Ready for design, no plan` is on F0057's row (and on page 1) although `docs/plans/dashboard4.md` exists: the reused `waiting` collector looks for a plan named after the requirement's slug (`dashboard-initiatives*.md`). The plan chose reuse "unchanged" (2.4), so this is inherited, but it is the page's own effort and the same false flag appears on any effort whose plan has a different slug than its requirement. Either accept and say so in DESIGN 5.6, or drop an `unplanned-requirement` line when the effort has a matched non-ledger plan document (the row already knows: stage reaches Design). Owner call.

**m3 (minor, verified): the guidance enumeration for page 2 is a hand-kept module list.** `PAGE2_NOTICES["initiatives"]` names five modules; the check also runs `waiting.py`, `readonly.py`, `identity_ro.py`. Planted `raise SourceUnreadable("loading")` in `waiting.py`: the page-2 guidance tests stay green (12 passed); the same plant in `efforts.py` is red (2 failed). Plan U4 said the enumeration "derives from code every notice reason page 2 can produce". Fix: derive the module list from the imports of `initiatives.py` (transitively under `checks/`), or add a test that every `checks/*.py` is either listed or named as not producing. Also: deleting each of the three new entries is red (3 failed each, the new assertion works), but **rewording** an entry's `fix` and `why` is green (72 passed), so the wording in the caller's table is not pinned by anything (page 1 has the same property; stated for the record).

**m4 (minor, verified): the fixture-parity test is structure only, and weaker than the plan's item 7.** `test_the_real_checks_section_has_exactly_the_fixtures_shape` compares top-level keys, the row key set and the Python type of each row field. Not compared: the nested keys of `progress`, `blocked` and `coverage` values' meaning, the shape of `notices` and `findings` entries, the enums, and **the `state_initiatives_unreadable.json` fixture at all** (never loaded by the test). Plan 5.2 item 7 asks for equality with both committed fixtures. It is enough to catch a renamed or retyped row field (the drift test regenerates the fixtures from the same model, so a model change is caught there); it is not enough to claim parity for the unreadable section. Fix: compare nested key sets for `progress`/`blocked`/`coverage`/notice/finding, and add the unreadable section through a graph-down run.

**n1 (nit, verified): `docs` paths are `plain`, never redacted.** A document named `a/docs/plans/ghp_ABC...0123.md` reaches the page in `docs` unmasked, while the same path inside a `waiting` title is masked. By design (paths are `plain` everywhere); state it in 7 or accept. Every other planted credential (title, question, unit label, status text, needs reason, `postgres://u:pw@`, JWT, Bearer, `AKIA`) was masked, and a doc-header `Tracks:` value never reaches the page.

**n2 (nit): the cross-module private import.** `initiatives.py` imports `efforts._open_items` and re-derives each effort's items that `assess_efforts` already computed. Both use the same function so they cannot diverge today; expose the item keys on `Assessment` (or make the helper public) so the dependency is not on a private name. Same for the identity guard: `AGENTS.md` says never call `load_identity`, but `test_guards_readonly.py` bans only `read_state` (a planted `load_identity(r)` call in `initiatives.py` stays green; `read_state` and `graph.query` and `open(p, "w")` and `import subprocess/falkordb/wilib` are red). Pre-existing, not U4's; worth a line in the guard.

**n3 (nit): an invisible character survives `free_text`.** A soft hyphen (U+00AD) in a question reaches the waiting line; zero-width and BOM are stripped. Cosmetic.

### Verified clean (what I falsified and could not)

- **Rules vs FR-3..FR-9.** 14 days exactly is stale (`>`-mutant, `13 d`-mutant, no-open-guard mutant: all killed); stale never for delivered or archived; flagged = open and (blocked `by` non-empty, or waiting, or stale), never on a recorded-but-empty `blocked`; coverage counts all 68 including delivered, archived and null-stage (stage/progress/blocked mutants killed; `changed` is the exception in M1); order flagged, then newest, undated last (three order mutants killed; id tie in M1); missing facts are `null` (progress, blocked, changed, ageDays, stage), never `0` or empty. `stale uses ageDays` survives and is equivalent (`floor(x) >= 14` iff `x >= 14`); so is `docs[:12] or docs` (an empty list stays empty; I reasoned it, did not run it), and the `slug`/`component` fallbacks are guaranteed by the registry. The implementer's `docs[:12]` claim holds for that form; the plain `docs=docs` mutant is **killed** by the 14-document test.
- **Attribution.** Planted two efforts with their own ledgers: each `by` lists only its own units (a mutant attributing all blocked-unit findings is killed); a waiting finding on another effort's file belongs to no row; an archived effort lists its question and is never flagged. The blocked-item and review/requirement halves are M1.
- **Exception mapping and no raw text.** Every hostile exception above maps to a closed class (`unexpected`, `graph-unreadable`, `timeout`; a real connect to a closed port gives `graph-unreadable`), the page-2 notice is `initiatives unreadable: <class>`, and none of the planted credentials reached the body. Fake `git` that printed a credential on stdout and stderr and exited 128: `git unreadable: unexpected`, rows survive, no leak. Sleeping `git`: `git unreadable: timeout` after **5.00 s** (the deadline `min(5, 12/2)`), rows survive (the child group was gone two seconds later). No `git` on the path: `invalid-config`. Corrupted registry file or a missing `.work-items`: `registry-unreadable` on both pages' sources.
- **One-notice rule.** A graph outage gives page 2 exactly one notice (`initiatives unreadable: graph-unreadable`) while the Summary keeps its own coordination notice (test plus my run); with `initiatives` readable and the coordination check failing, the coordination notice is added once; a git failure adds one `git` notice, never two.
- **Degraded states still compose.** In every scenario above `compose` returns the three Summary areas and a valid section (`state` ok with rows, or `unreadable` with empty rows and the zero coverage); a chmod-000 docs directory or document degrades to "not recorded" for that effort, silently (stage `null`), which is truthful.
- **Read-only.** `ro_query` only through `ReadOnlyGraph`; `ScriptedGraph.ro_query` rejects write words (it dispatches `Q_ALL_UNITS` after that check) and the test asserts `write_calls == []`. One `ReadOnlyIdentity` shared by both checks: `load()` builds a fresh `Identity` each call and the lazy `Store` build is idempotent, so two scheduler threads cannot corrupt each other; `build_checks` still constructs it before any probe so a wilib-origin refusal stays a startup failure.
- **Guidance wording.** The three new entries match the caller's table character for character (compared by script; no backticks).
- **Check can fail:** the new "fallback is not accepted" assertion: deleting `notice:git|invalid-config`, `notice:initiatives|registry-unreadable` or `notice:initiatives|graph-unreadable` from `guidance.js` is red in the unit test and in the browser test; a planted `_Failure("loading")` in `gitdates.py` and `SourceUnreadable("loading")` in `efforts.py` are red. It cannot fail only for a producer outside the listed modules (m3).

### Open questions

1. m2: accept the inherited false "Waiting on you" on an effort whose plan has a different slug, or filter it on page 2?
2. n1: are file names with credential-shaped text in scope for AC-6? (I assume not.)

### Proposed REVIEW.md lines

Source: M1 (this unit; also U2 Pass 2 mutant results).
- Under "Always check", add: "A function that caps or clips a list a validating model rejects when over (a `[:N]` slice before a constructor that raises) is mutated by removing the slice; the caller pays the whole record when no test plants N+1."

## U4 Pass 2 (gate fixes, commit `c6c85c69`)

**Verdict: approve with suggestions.** M1, m1, m3, m4, n1 and n3 are fixed and re-verified by execution; m2 is fixed with a defect of its own (N1, minor); no blocker or major remains. CPG: not applicable (same basis as the U4 pass).

Checks run: `git archive HEAD` (`dadea649`, the code is `c6c85c69`) **1479 passed, 20 deselected**. 26 mutants of `initiatives.py` against `test_initiatives.py` + `test_registry.py`: **22 killed, 4 survived** (the 13 earlier survivors are all killed or ruled equivalent; the 4 are below). Probes on scratch trees through the real `compose`.

Dispositions:
- **M1 fixed.** `by: all blocked-item`, both `review` and `requirement` waiting keys, a third mutant dropping the `ledger` key, both caps, `_whole_docs` (the whole filter, each half, and `is_whole_path` alone), `coverage.changed` open-only, id tie-break absent and reversed, title slug fallback, id fallback, `_utc`: **all killed**. The implementer's claim holds: `item match on ref only` survives and is **equivalent** (`_open_items` owns by `ref` alone and every finding's own row is in `items`, so `(backlog, ref) in items` is true exactly when `ref` is owned). My extra mutant **`item path only`** (finding's backlog path in the effort's item paths) survives: see N2.
- **m1 fixed.** `\x07\x07`, `U+200B` and `U+00AD` titles read the slug, then the ID (mutants `slug fallback dropped`, `id fallback dropped`, `no sanitise-then-fallback`: killed).
- **m2 fixed, with N1 below.** The filter drops only `unplanned-requirement` lines (mutants `drops all waiting kinds`, `ignores kind`, `always False`, `always True`, `any docs dir`: killed); a shared plan naming two efforts clears both; a plan of another effort alone does not clear this one; a `test-plans/` document alone does not (run).
- **m3 fixed in part.** Wording is now pinned (rewording `why` goes red). The module list is derived (`checks/*.py` minus `probe_*`, `gitdates*`, `__init__`); the `waiting.py` plant is red, a plant in a new `checks/newmod.py` is red. See N3 for what still fools it.
- **m4 fixed.** The ok fixture is compared by nested key paths and types (renaming `inFlight` in the committed fixture goes red); the unreadable section has its own test, shape only (a changed `staleDays` value in that fixture stays green, which a shape test is allowed to do).
- **n1 fixed.** `docs` are `redact`ed after the whole-path filter: the planted `ghp_…` file name now reads `[redacted].md`, nothing else leaks (probe over all seven credential shapes: no hit). `redact` over all 1,322 real `.md` paths of the tree changes **none**. Two secret-named files would show as two identical `[redacted].md` entries (cosmetic).
- **n2 not fixed** (private `_open_items`; the `load_identity` guard gap): both stated no-change by the caller's list, unchanged.
- **n3 fixed, additive.** `_INVISIBLE` gains `U+00AD` only; it applies to `plain` and `free_text` everywhere, so page 1 changes for text containing a soft hyphen and for nothing else. The fixture diff is exactly two files, `state_drift.json` and `state_initiatives.json`, each only the `a<U+00AD>b.md` display string becoming `ab.md` (two entries then read alike in the drift list). Reverting the character turns 4 tests red (`test_text_safety`, the drift fixture test, the compose fixture test, the title test), so nothing pins the wrong value. A path with a soft hyphen is still dropped from `paths` and `docs` (raw `is_whole_path` is false), so no command can name a stripped, different file.

### New findings

**N1 (minor, verified): the plan-aware filter hides a requirement that is still waiting.** `planned` is true for any matched `plans/` document that is not a ledger, whatever its status or role. Run, requirement `Ready for design`: a lone `superseded` plan, a lone `archived` plan, a lone `alpha-ml.md` specialist note, and a `alpha-coordination.md` with no unit rows each give `waiting == []`, not flagged. Page 1 still lists the first three. Fix: count a plan only when its status is not archived or superseded and it is not a role-suffix note (`Assessment` carries paths only, so carry the matched documents' status, or reuse the stage rule's plan test); plant the four cases. Two filter conditions are unpinned: `d not in a.ledgers` (mutant `planned counts ledgers`) and the exact `plans` directory (mutant `test-plans too`) both survive.

**N2 (minor, verified by mutation): an unrelated blocked item in the same backlog is attributed to the effort by path.** `item path only` survives. Plant two open items in one backlog file, one owned by `alpha` with `Depends on` recorded, one foreign and blocked: no test requires the foreign one to stay out of `alpha.by`. The code is right today; the attribution test needs this case.

**N3 (minor, verified): the derived guidance list is still fooled.** Planted `SourceUnreadable("loading")`: in `dashboard/readonly.py` and in `dashboard/identity_ro.py` (outside `checks/`, both on the initiatives path): green; in a new `checks/probe_helper.py` and `checks/gitdates_extra.py` (excluded by prefix): green; through a module constant (`R = "loading"; SourceUnreadable(R)`) or a differently shaped producer: green (the scanner's pre-existing shape bound). Only a new `checks/<other name>.py` is red. Fix: scan the modules `initiatives.py` imports transitively, plus a test that names every `checks/` module excluded and why; the shape bound stays stated.

### Fixes against each other

The title chain, the `redact` of `docs`, the plan filter and the soft-hyphen change do not interact: `redact` runs after the `plain(p) == p` filter so `docsMore` stays `len(a.docs) - shown`; the soft hyphen leaves `plain` before `is_whole_path` matters because `is_whole_path` reads the raw name; the plan filter changes `waiting` before `flagged` is computed, so a filtered line also un-flags the row (intended; N1 is its edge).

### Proposed REVIEW.md lines

None beyond the U4 proposal, which stands.

## U5 (page shell: nav, hash route, static controls, remembered view; commit `c55c7401`)

**Verdict: needs changes** (one major: M1, a regression of page 1 on phones; the rest are minor). CPG: considered, not relevant — no `cpg_dashboard` graph is loaded; the unit is vanilla JS/CSS/HTML read by file.

Scope: `c55c7401` against its parent, `web/index.html`, `app.js`, `style.css`, `tests/test_router.py` (new), the edits to `test_web_page.py` and `test_guidance.py`; against plan `docs/plans/dashboard4.md` 2.6, 3 (U5), 5.2 items 8-9, requirements FR-1/FR-8..FR-10, AC-5..AC-8, `docs/requirements/dashboard.md` FR-15/AC-13, root and `dashboard/AGENTS.md`. Run on copies (scratch `repo/dashboard`, `DASHBOARD_TEST_WEB_DIR` pointing at mutated copies of `web/`); nothing in the tree edited.

Checks run: whole suite at the working tree = commit: **1532 passed, 20 deselected** (187 s), `ruff check .` clean. 42 mutants of `web/` (below); 18 probe tests of my own (viewports, route, back/forward, 12 bad sections, ~40 stored values, hostile names); a geometry diff of page 1 against the parent commit.

### M1 (major, verified by execution): the nav makes page 1 scroll sideways on every phone width below 412 px

Parent `c55c7401^`, `clear` mode, `scrollWidth`/`innerWidth`: 320 -> 320/320, 360 -> 360/360, 390 -> 390/390. This commit: 320, 360, 375, 390 -> **407**/viewport (412 -> 412 fits). The header grows from 62 to 102 px, and at 320 the nav links themselves cross the right edge. Cause: `.top` (`style.css:32-39`) is `display:flex` with no wrap, `h1 + nav(flex:1) + .updated` need 407 px, and the `<p class="updated">` overflows. Same on page 2 and in every fixture mode. Desktop is untouched: at 1366x768 and 1366x640 the clear page fits and the header is 62 px; the geometry of every element under `main` (318 elements in `problems`, 550 in `kinds`, all `details` open: rect, colour, font size, outline) is identical to the parent. No test runs below 1366 px, so 1532 green hides it. The user's own report in this session is a phone that could not open the dashboard; the first thing it will show now is a scrolling header.
Fix: `.top { flex-wrap: wrap }` and `.top nav { flex: 1 1 auto }` (or let `.updated` drop to its own line below 480 px). Add a Chromium test at 320, 360 and 390 px, both routes, asserting `documentElement.scrollWidth <= innerWidth` and header height; mutant: remove the wrap, it goes red (I only measured the failure, not that suggested CSS: the implementer runs it).

### m1 (minor, verified by mutation): the scoped control scan misses a control in the banner outside its `<details>`

`IN_DETAILS` (`test_guidance.py` 1041-1044) counts controls only under `details`. Mutant J13, `banner.replaceChildren(d, el('button', null, 'go'))` (`app.js:317`): **the whole U5 suite stays green (208 passed)**; the parent commit's `test_guidance.py` is red on it in 4 modes (`kinds`, `kinds_unreadable`, `drift`, ...). Reason: `test_router`'s stray scan runs in `kinds` mode only, where the banner is empty. The plan sanctioned the scoping (3, U5), so the gap is the interim state until U7, but it is cheap to close now and the stale and failed banner are exactly where a control would hide. Fix: keep the document-wide count and exclude only the allowed places, in the same five parametrised modes: `[...document.querySelectorAll(CONTROLS)].filter(e => !e.closest('header nav') && !e.closest('#initiatives-view .controls'))` must be empty; the planted-button test then keeps `IN_DETAILS`-style red. Mutants J1-J4, J10, J14 (control in the "Nothing to report" line, red in the `503` mode) show the other regions are covered.

### m2 (minor, verified): `main h2` scoping lets an `<h2>` outside `main` through

`test_web_page.py:505` and `:963` changed `h2` to `main h2` so page 2's own heading does not count. Mutant H13 (`<h2>Extra</h2>` in the header): the parent's two tests (`test_clear_shows_no_alarm...`, `test_heading_is_the_title_only...`) are **red** on it, the U5 versions **green**. Fix: `h2:not(#initiatives-h)` keeps the exclusion to the one known heading. (An earlier red of H13 in my first batch was a flake under 3 parallel browsers, rerun alone: green; stated so the table is not misread.)

### m3 (minor): the storage key differs from the plan, and the one place this matters is before anyone stores a value

`app.js:518` `dashboard.initiatives.v1`; plan 2.6 `dashboard.initiatives.view.v1`. The plan is the design of record, the code comment cites it, and nothing records the change. Nothing depends on the shorter name today: `test_router.py:34` holds its own literal (equal to the code), no doc or other file names either key (unfiltered grep over `*.md`, `*.py`, `*.js`), and `Initiatives.render` receives prefs through `ctx`, not the key. Renaming after an owner has stored a choice silently resets it, so decide now: align the constant and `KEY` to the plan (my preference: it leaves room for a second record under `dashboard.initiatives.*`), or amend plan 2.6 once.

### m4 (minor, verified by mutation): shell styling that the plan states is not pinned

Surviving CSS mutants (U5 suite green): C1 drop `a:focus-visible` (nav links fall back to the UA ring; only `select` and the summaries are asserted 3 px), C2 drop `input:focus-visible` (the checkbox ring), C4 select text `#4a525c` on `--row` (the contrast routine measures only elements with an own text node; a `<select>`'s text is in its `option`s, which have no client rects), C5 nav `:hover` colour `#3a4048` (no test hovers), C9 checkbox `accent-color: #ff0000` (the chroma scan reads text, background and border colours only). I computed the shipped values (nav and labels 7.28:1 worst on page 2, ring `rgb(138,180,255)` 3 px on both nav links and the summaries) so none is wrong today. Fix in `test_page_2_shell_meets_contrast...`: assert the computed outline on the first nav link and on the checkbox after Tab; compute the select's own `color` against its background; add `Input.dispatchMouseEvent` hover for a nav link; include `accentColor` in the chroma list.

### m5 (minor, verified): a remembered component is overwritten by any control change made before the data arrives

Stored `{"v":1,"component":"<real>"}`, server answering 503, change Sort: storage becomes `{"v":1,"sort":"stage",...,"component":"all",...}` (`onControlChange`, `app.js:567-575`, reads `ctlComponent.value`, which still holds only "All components"). Plan 2.6 says the component is "kept unrendered before" the data. The same happens during an `unreadable` section with no rows. Fix: when the select does not yet hold `app.prefs.component` (no data, or an empty set), write `app.prefs.component` through instead of the select's value; one test: the stored component survives a sort change taken while the server answers 503.

### m6 (minor, interim): what the static scan and the runtime scans still let through, for U7's list

No scan reads `<a>`, `<input>`, `<select>`, `<textarea>` in the source (`GUARDS` has `form`/`button` only); the new runtime test replaces that. Mutants that **survive** the whole suite: H4 `<a ... ping="/x">` (a POST on click), H7 a second `<select>` inside `.controls`, H8 a second checkbox there, J6 `window.open('/api/state')`, J8 `fetch('/static/app.js', {method:'GET'})`. `target="_blank"` (H3) and `download` (H19) are red only by accident (the keyboard test's Enter then opens a window / downloads), J7 `location.assign` turns the harness into an error, J9 `new Image().src` by a 404 console entry. Plan 5.2 item 10 already lists second `<select>`, `<form>`, `<a href=external>`, `el('button')`; add `ping`/`target`/`download`/`formaction`, `window.open`, `location.assign|replace`, and a GET to any URL but the one poll (the plan says "no network call outside app.js's one GET"), and an allowlist count of selects and checkboxes (3 and 1), not just ids.

### Nits

- **n1 (verified):** the stored record is last-writer-wins as a whole, with no `storage` listener: tab A sets stage and attention, a stale tab B then changes Sort and rewrites A's fields back. By plan ("read at load"); worth one line in DESIGN 12 at close.
- **n2:** `ctx` carries an eighth key, `notCurrent` (`app.js:490`), that plan 2.6 (b) does not list; `test_router` pins eight. Amend the plan so U6 does not re-derive it.
- **n3:** a component literally named `all` has the sentinel's value (`<option value="all">`) and would read as "All components". Registry components do not use that name; a one-line `valid()` refusal in U6 would settle it.
- **n4:** the 3-Tab loop in `test_contrast_meets_aa_in_every_state` does not weaken the order check: the SUMMARY tag assertion stays, and `test_router`'s first-Tab test pins `A:#summary, A:#initiatives, SUMMARY`; mutants H12 and H18 (extra link, extra select in the nav) are red.

### Verified clean (what I tried to break and could not)

- **Route.** `""`, `#`, `#summary`, `#nope`, `#Initiatives`, `#initiatives2`, `#__proto__`, `#toString`, `#%00`, `#/initiatives`: Summary, `aria-current` on Summary, no focus move, clean console. Deep link `#initiatives` at load: page 2 shown, focus untouched. `hashchange` moves focus to `#initiatives-h` / `#areas`; back and forward over `#initiatives, #nope, #initiatives` retrace both ways (six steps, run); nav click keeps `scrollY` 0; a stale snapshot banner shows on both routes.
- **Page 2 fails alone.** Section absent, string, number, array, `{}`, `__proto__` object, a finding with no `area`, `coverage` a string, rows as an object: page 2 shows the note or `Cannot show initiatives: unexpected reply`; page 1 renders its three areas, banner hidden, console clean in every case. A throwing `Initiatives.render` stub is contained (test). 3000 rows: no failure.
- **Storage.** About 40 raw values (every field set to number, true, null, array, object, a 300-character string, `__proto__`; duplicate keys; own `__proto__: null`; a 5 MB string; a 201-character component; NUL in a name): only the valid ones change a control, each field falls back alone, no console entry; `Object.prototype` pollution is not read (test, run); blocked `localStorage` and a throwing `setItem` leave the page working (tests, run). Written only on `change`; one key only (J12 mutant, a second key written, is red).
- **DOM safety.** No `innerHTML`, `insertAdjacentHTML`, `eval`, `new Function`, `.href =` anywhere in `web/*.js` (unfiltered grep; the guards also red on the planted J11). Hostile component names (`<img onerror>`, `</option><script>`, a 5000-character name, a bidi override, `__proto__`, `constructor`) become option text and value only: 0 `img`, 0 inline `script`, console clean, and the stored copy is only the lookup string. CSP `default-src 'self'` unchanged (`server.py:46-49`); no inline script, style or handler in `index.html` (guards, H16 red).
- **Page 1 behaviour.** First Tab: Summary link, Initiatives link, first summary; 3 px `--focus` ring on both links; 10 s poll unchanged (2 `GET /api/state` in 25 s); four control changes issue no request; one-screen fit at 1366x768 and 1366x640 with the nav; area headings unchanged; the shared banner and `aria-current` work. Contrast 4.5:1 and chroma on page 2 and the nav pass in the suite (worst text 7.28:1).
- **FR-15 amended wording vs the shell.** Nav (two static `#` links, no external, no target), three `select`s and one checkbox; `onControlChange` writes only to `localStorage` and calls `refresh()` (render, no fetch). Nothing changes data. The `ping`/`window.open` gaps are in m6, not in the shell as shipped.

### Mutant table (scratch copies of `web/`; each run through `test_web_page.py` (guard first), `test_router.py`, `test_guidance.py`; red by the named test)

| Result | Mutants |
|---|---|
| Red (26) | H1/H2/H15 external, `/api/state`, `//evil` href (static-nav test); H5 form, H6 button, H9 text input, H10 textarea, H11 select in header, H14 checkbox in header, H17 submit input (stray scan); H12 duplicate link; H16 `onclick` (guard); H18 select in nav (Tab order); J1 helper `el('button')`, J2, J3 inside `details()`, J4 `createElement('a')`+`setAttribute`, J10 checkbox via `el` (stray scan); J5 an `a` in the note (the note-text test); J11 `innerHTML` (guard); J12 second storage key; J14 select in "Nothing to report" (`503` mode); C3 nav colour, C6 accent chroma, C8 label colour (page-2 shell test); C7 drop `main[hidden]` (route state) |
| Red by accident (4) | H3 `target=_blank`, H19 `download` (keyboard test); J7 `location.assign` (harness error); J9 `new Image().src` (404 console entry) |
| Survived (12) | H4 `ping`, H7 second `select`, H8 second checkbox, H13 `h2` in header (m2), J6 `window.open`, J8 other GET, J13 button in banner (m1), C1, C2, C4, C5, C9 (m4) |

### Open questions

1. m3: align the code to the plan's key, or amend plan 2.6? Needs a decision before an owner stores a value.
2. M1: is a 320 px viewport in scope or 360 only? The fix and test above cover both; the regression exists at both.

### Proposed REVIEW.md lines

Source: M1 and m1 of this unit.
- Under "Always check", add: "A change to a header or a row of controls shared by every page is run at 320, 360 and 390 px against the parent commit, for horizontal scroll (`scrollWidth > innerWidth`) and for a taller header; the plan's desktop fit is a bound, not proof."
- Under "Always check", add: "A unit that narrows a document-wide scan to a subtree (`details *` instead of the page) plants a control in every region the narrowing drops (the banner outside its `<details>`, the empty-state line) and runs the old and new test against it."

## U5 Pass 2 (gate fixes, commit `1dfd742c`)

**Verdict: approve with suggestions.** M1 and m1-m5 are fixed and re-verified by execution; m6 is fixed except three bypass shapes of a regex scan (n1). No blocker or major remains. CPG: considered, not relevant (same basis as the U5 pass).

Checks run: the working tree already carried the U6 work in flight (`initiatives.js`, `index.html`, `style.css`, two test files), so I reviewed `git archive 1dfd742c` in scratch. In the real tree, whole suite: **1596 passed, 5 failed** (1601 tests, the implementer's count): the five are `test_router.py` tests that U6's uncommitted edits change (`NOT_YET` note, `window.__seen` stub); `ruff check .` clean. In the scratch archive the browser files (`test_web_page`, `test_router`, `test_guidance`) pass (261 passed on every surviving mutant run); its 18 other failures are corpus/`test_main` tests that read the repo's own git, which the scratch lacks (not a finding). 35 mutants of `web/`, probes through `compose`-shaped fixtures.

Dispositions:
- **M1 fixed.** 80 cases (five data sets, both routes, eight viewports: 320x640, 360x740, 375x667, 390x844, 412x915, landscape 667x375, 1366x768, 1366x640): `scrollWidth <= innerWidth` in all 80. The data sets include a 200-character unbroken component name, a 195-character name of words, a 200-character title and 190-character page-1 finding titles. Header height: 87 px at 360-412, 114 px at 320, 62 px at 667 and above. Desktop against the **parent** `c55c7401^` (my own capture: every element under `main`, all `details` open, rect, colour, font size, outline): `clear`, `problems`, `kinds` at 1366x768 and 1366x640, all six identical (16, 318, 550 elements), header 62, `scrollHeight` 768/640 fits. The mutant "remove `flex-wrap`" (N1) is red in `test_neither_page_scrolls_sideways_on_a_phone[kinds--320]`.
- **m1 fixed.** J13 (button in the banner outside its `<details>`) is red in `test_both_pages_hold_exactly_the_allowed_controls...[-stale]`.
- **m2 fixed.** H13 (`<h2>` in the header) is red in both heading tests (rerun alone: `test_clear_shows_no_alarm...`, `test_heading_is_the_title_only...`).
- **m3 fixed.** Key `dashboard.initiatives.view.v1`; a value under the old key is ignored (controls stay default); N13 (key reverted) red.
- **m4 fixed.** C1, C2, C4, C5, C9 all red in `test_the_shell_focus_rings_text_and_accent_are_pinned_by_computed_style` (ring 3 px `rgb(138,180,255)` on nav link, checkbox, select; select text; hover via a real `mouseMoved`; accent chroma).
- **m5 fixed.** Stored component `claude`, server 503: a Sort change then a checkbox change both keep `"component":"claude"`; when the data arrives the select shows it; an explicit "All components" writes `""`; a stored component that vanished from the data becomes `""` on the next change (as designed). N14 (revert) red.
- **m6 fixed.** H4 `ping`, H7 second select, H8 second checkbox, J6 `window.open`, J8 fetch of another URL: all red now. Your extra forms: `<a href="javascript:...">` (N2), `<form>` in the view (H5), `<iframe>` (N3), `<meta http-equiv=refresh>` (N4, harness error on navigation), `<link rel=prefetch>` (N5), `<img src>` (N6), `<script src>` to another path (N7), `fetch(API + '/x')` (N9), an aliased `fetch` (N10), `top.location =` (N16), `document.location.replace` (N18), `ping` glued after a quote (N21), `<a/ping=...>` (N22): **all red** (N3, N6, N7, N9, N10 by a console 404 or the hostile-name test rather than a named check; the planted forms of the new tests are the named ones).
- **Sentinel `''`.** Observed on the committed page: nothing stored, stored `""`, stored `"all"` with no such component: All components. Stored `"all"` with a component literally named `all`: that option is selected (its text `all`), and a real All choice stores `""`. Stored `" "` with a component named `" "`: selected and restored after reload (choosing it stores `" "`). A component `""` in the data (the model forbids it; I fed it) adds no option and reads All. No console entries in any case.
- **Fixes against each other.** Wrap vs focus order: Tab gives `A:#summary, A:#initiatives, SUMMARY` at 320 and 360 px (nav wraps to its own line, DOM order unchanged); one-screen fit at 1366x640 and 768 with a 62 px header. The stricter GET inventory vs the poll: three `visibilitychange` refetches plus both routes and every control gave 4 `GET /api/state`, requests only for `/`, `/static/{app.js,guidance.js,style.css}`, `/api/state`; inventory empty, `_requests_ok` true.

### New findings

**n1 (nit, verified): three bypass shapes of the regex scan survive the whole suite.** N11 `const u = '/x'; open(u);` (the second `window.open` alternative needs a string literal), N12 `window['open']('/x')`, N23 `a['ping'] = '/x'` (`.ping =` needs a dot). The runtime inventory does not see them either: a popup is blocked in headless Chromium, and a `ping` property on a non-link element sends nothing. The scan is a bound by nature (alias and bracket forms); name the three shapes in its comment or accept. N24 (`history.replaceState`) survives and changes no data.

**n2 (nit): the phone test does not pin the long-name case.** It uses ordinary fixture names; my 200-character component and title cases pass today. One `PHONES` case with `rows[0]["component"] = "c" * 200` (the model allows 200) would keep it so.

### Proposed REVIEW.md lines

None beyond the U5 proposals, which stand.

## U6 (page 2 view: `initiatives.js`, commit `c9c546b2`)

**Verdict: approve with suggestions.** No blocker and no major. Three minor findings (one test-protection gap the U6 test edits opened, one misleading sentence, two surviving mutants) and a few nits. CPG: considered, not relevant — no `cpg_dashboard` graph is loaded; vanilla JS read by file.

Scope: `c9c546b2` against `docs/plans/dashboard4.md` 2.6, 3 (U6), 5.2 items 8-9, and requirements FR-1..FR-10, AC-1..AC-8; my own U5 sections. The working tree has since moved (U7 and security fixes uncommitted), so I ran `git archive c9c546b2` in scratch; the real tree was only used to produce the live data. Mutants and their results: `/tmp/claude-1000/s/633203830962/scratchpad/u6_mutants.txt` (script `mut4.py`).

Figures: the four browser files (`test_web_page`, `test_router`, `test_guidance`, `test_initiatives_page`) at the commit: **400 passed** (207 s). I could not run a clean full suite (the real tree carries U7 work in flight; the scratch lacks the repo's git, so the corpus tests cannot run there); the implementer's 1740 is unverified by me. 57 mutants of `web/`: **54 red, 3 survive** (V17, V32, S5 below). Real data: a scratch dev server on `127.0.0.1:8391` (`DASHBOARD_PORT`, never 8300; stopped by PID afterwards) running the committed tree's six checks; and the same check through `compose` into `real_section.json`.

### Findings

**m1 (minor, verified by mutation and run): the module-absent protection of the shell's own gate was lost in the U6 test edits.** U5's `test_a_bad_section_fails_page_2_only_and_page_1_still_renders` ran with no `initiatives.js`, so it exercised `validInitiativesShape` (`app.js`). U6 loads the module, so `Initiatives.valid` answers first and the shell gate is shadowed. Mutant S5 (shell gate `true ||`) **survives all 247 tests**. In a page without the module (a 404 on `/static/initiatives.js`) plus a bad section, S5 makes the whole page fail: I ran rows-object, rows-string, a numeric id, `coverage: null` and a `null` section; each gives the "No data" banner on page 1 instead of a page-2-only note. The shipped code is right; nothing now pins it. Plan 2.6: "a missing or throwing module costs page 2 only". Fix: run that parametrised test under `_no_module(server)` as well (expect `Cannot show initiatives: unexpected reply`, three areas, banner hidden); S5 then goes red.

**m2 (minor, verified by run): "N efforts with no recorded stage hidden" ignores the other filters, so the sentence promises more than "Stage: Everything" shows.** With the default Stage and Component = `dashboard` on the real data: `52 efforts with no recorded stage hidden. 24 more hidden by your filter. Show them with Stage: Everything.`; choosing Everything shows **8** efforts, not 52 (44 of the 52 belong to other components). The partition itself is right: over all **864** combinations (4 sorts x 9 stages x 12 component values x checkbox) of the real 76 rows, `shown + N + M = 76` held in every one, and the expected order, folded split and sentences (computed by my own Python oracle from the plan text) matched in all 864 (0 mismatches), so no combination hides an effort without a count and no overlap makes a count wrong against the plan's definition. The defect is the plan's definition: N counts null-stage efforts even where Component or the checkbox would hide them anyway. Fix (one place, `select()`): put a null-stage effort in N only when it passes the component and attention filters, otherwise in M; the invariant still holds, "(K flagged)" and the hint then match what Everything reveals; update the oracle in `test_every_filter_combination...`. Or keep the plan and reword the hint to "Stage: Everything (with your other filters)".

**m3 (minor, verified by mutation): two shown details are not pinned.** V17 (`progress` drops the `, N other` clause) survives; real `GAL-F0001` has `other: 1` (19 done, 6 in flight), so the real tree would read 25 of 26 with no explanation. V32 (lead not clipped to 80 characters) survives; 6 real titles exceed 80 (longest 109). Fix: one planted row with `other > 0` and one with a 100-character title (lead ends clipped, the `title` row in the details holds the whole text).

### Nits

- **n1:** the coverage line reads `Recorded: stage 24 of 76, ...`; plan 2.6 words it `Recorded for N of M efforts: stage ..., progress ...`. Same facts, same counts (24, 10, 8, 24 equal my independent count over the 76 rows); align the plan or the line.
- **n2:** `Changed: 2026-12-20 (today)` for a change 20 hours ago: the date part is the UTC date, the age is elapsed time. Correct, may read oddly just after midnight.
- **n3:** a registry above 2000 features (or any field above the model's caps) turns page 2 into the generic `unexpected reply`, with nothing saying why. Today 76 rows. State the bound in DESIGN 2.5.
- **n4:** `staleDays` is read from the payload, so the gate recomputes `stale` against whatever the server states; it is self-consistent, not an independent 14. Fine while the server owns FR-4.
- **n5:** component sort compares code units (`Z` before `a`); real components are all lower case.

### Answers to the questions put

- **Every FR-3..FR-9 rule on the real data (76 registered: 24 with a stage, 52 without; 70 open, 3 delivered, 3 archived).** Stage, progress, blocked, changed: all 76 rows' summary lines and details rows were compared with my own formatting of the JSON: 0 mismatches (each missing fact reads `not recorded`, a recorded empty `by` reads `nothing unmet`, `0` only where recorded). Stale: open rows only, `ageDays >= 14` iff `stale` over all 70 (0 violations; ageDays against my own recomputation from `changed`: all within a day); 11 stale, 6 waiting, 12 flagged (6 flagged for staleness alone); the three delivered/archived efforts aged 27-41 days carry no marker. Default order: flagged first, then newest, undated last, ties by id (matches the oracle). Folded: `Delivered and archived (6)` collapsed, never opened by the page (V14 red). No-stage fold: `52 efforts with no recorded stage hidden. Show them with Stage: Everything.` (no `(K flagged)` because none of the 52 is flagged; the planted case is pinned and V11 is red). Coverage numbers: server 24/10/8/24 of 76 = page = my count.
- **Remembered state:** a stage set to Everything persisted into the next page load (saw it by accident in my own run); every control survives three polls with changing data (V28 red).
- **Marking never colour alone:** every flagged row has the text label `○ Routine`, a reason (`Blocked`, `Waiting on you`, `Stale: N days`), the glyph and the bar; only two hues exist on page 2, `rgb(168,133,86)` and `rgb(220,181,130)`, the Summary's sand routine look. Folded rows carry none (V20 red).
- **Contrast and focus:** with every row, the coverage block and the folded section open (1,499 text nodes) the worst text is **6.59:1**; ring 3 px `rgb(138,180,255)` on the selects, checkbox, coverage summary and every row summary (36 of 40 Tab presses landed on a `summary`, in DOM order after the four controls); Enter toggles a row.
- **Keyboard and the "show them" affordance:** it is the Stage select (reachable, second control) plus the hint sentence; there is no extra control, as FR-10's "an option in the filter" asks. "Stage: Everything" matches the option label `Everything`.
- **Default shows the first row expanded?** Not observed: with cleared storage, 1366x768, no `details` is open on load (first row `Connected code graph`, flagged, collapsed); screenshot `u6_default.png`. A row opens only when the owner opens it.
- **Hostile data:** bidi override, NUL/BEL, a 200-character value, `<img onerror>`, `</summary><script>`, `"><svg onload>`, `javascript:`, template strings in title, component, docs, waiting and `by` of nine rows: all appear as text, 0 `img`/`svg`/`script` nodes, no handler ran, console clean, no `a`/`form`/`button`/`input` in the view. Duplicate id, a row whose stage disagrees with its state, delivered-and-stale, `ageDays` null with a date, wrong `stale`, wrong `flagged`, an extra progress key, a bad stamp, an empty component, coverage off by one, `unreadable` with rows: each is refused (23 of 24 planted cases as expected; the 24th, `staleDays: 7`, was my wrong expectation: no real row is 7-13 days old). 2000 rows render and a stage change takes 72 ms, a sort change 55 ms; 2001 rows fail page 2 only (page 1 intact).
- **Gate caps against real values:** the server's own caps are the gate's (title 140, other text 200, lists 5 and 12, paths 20). Real maxima on the live tree: title 109, slug 32, component 18, id 9, document 68, waiting 85, `by` none (list lengths 3 waiting, 12 documents). A legitimate value cannot exceed the model's clip, so none trips the gate; `Initiatives.valid` on the real section is `true`, and on the live server's whole `/api/state` the page rendered 24 rows with the Summary at 18 problems and a clean console.
- **Coverage cross-check:** `_coverage(rows)` counts the same list the rows come from, with no truncation, so a legitimate snapshot cannot disagree (the definitions are identical: `stage`, `progress`, `blocked`, `changed` each "not null"; `changed` over all rows, which the U4 gate settled). Mutants G5 and G9 (drop the `changed` and `stage` checks) are red. It would disagree only if the server later capped or filtered rows; then page 2 fails closed (n3).
- **Documents:** `GAL-F0058` lists 12 and says `and 241 more` = 253, the figure my U2/U4 corpus pass gave for that effort; `docsMore` is `len(all) - len(shown)`, so entries dropped as not whole paths count in it (honest).
- **Phones (real data, every row open):** `scrollWidth <= innerWidth` at 320, 360, 390 and 667x375; the shell's `flex-wrap` mutant (S1) is red in `test_long_unbroken_values_never_scroll_page_2_sideways[320]`.
- **U6 edits to existing tests:** the route, `NOT_YET` and stub tests moved onto module-less scratch copies and still protect the module-absent note, the component list and the stub contract (mutants S2, S3, S4, S6-S10 red); the one loss is m1. The calm-row contrast/chroma test replaced the old module-less page with a real row and still reddens on a colour change.

### Mutant summary (full list in `u6_mutants.txt`)

Red (54): gate G1-G9 (flagged/stale rule, `>=`, duplicate id, state/stage, non-open flags, empty component, coverage checks, row cap); order V1-V6 (flag order, newest first, undated last, id tie, null stage last, component order); filters V7-V12 (attention, none, component, no-stage fold, K, M); folding and wording V13-V16, V18-V31 (archived fold, section never opened, tier label, reason, `not recorded` as `0`, docs count, delivered marker, coverage fields, today, hint, singular, date, state kept, notCurrent); source guards W1-W6 (a button in a row, an `a` with `.href`, `fetch`, `innerHTML`, a select outside rows, `setAttribute('href')`); shell S1-S4, S6-S10. Survivors: V17, V32 (m3), S5 (m1; the mutant is equivalent while the module loads).

### Proposed REVIEW.md lines

Source: m1.
- Under "Always check", add: "A unit that loads a module which re-validates input that an earlier layer already validated moves the earlier layer's tests onto a page without the module (or keeps both configurations in the parametrisation); the earlier gate is mutated with the module absent."

## U7 (structural allowlist scan, AC-13 over both views, evidence screenshots; commit `ede2b50d`)

**Verdict: approve with suggestions.** No blocker. One major (M1, the scanner goes blind after a common regex form) and five minors; the commit meets its own plan items 9 to 11 and every U5 m6/n1 shape is red. CPG: not applicable (static page assets and test code).

**Scope.** Read `git archive` of `ede2b50d` in scratch; ignored the working tree. Run: all 65 planted `SHAPES`, the clean tree, about 150 shapes of my own (JS, HTML, CSS), planted-and-removed guidance and CSS mutants through `DASHBOARD_TEST_WEB_DIR`, the screenshot script, the full suite. Suite in the scratch copy (no `.venv`, not a git repo): **1804 passed, 20 deselected**; 8 failures all in `test_main.py` (they need `run.sh`'s `.venv`, absent in the archive) and `test_efforts_corpus.py` (needs a git tree) skipped. Not a finding about the commit; the in-tree total was not re-run (others' work in flight).

### M1 (major, verified): `split_js` loses sync after `return /…'…/` and blanks everything after it
`_REGEX_AFTER` holds punctuation only, so a `/` after a keyword (`return`, `typeof`) or after `)` is read as division and the quote inside the regex opens a "string". Planted: `function f(s){ return /'/.test(s); }` then `history.pushState(null,'','/x');` gives `[]` (violations); with `/a/` instead of `/'/` it gives `['history API']`. `if (x) /'/.test(y);` and `typeof /'/` behave the same. Every bare-text ban (history, open, transport, aliases, `location`, the createElement/fetch counts) is then blind from that point to the next quote, and the suite stays green. The real tree has none of these forms today (checked: the two regexes in `app.js:96` and `guidance.js:273` follow `(`), so this is a latent hole that an ordinary edit can open, not a current miss.
Fix: treat a preceding keyword (`return`, `typeof`, `case`, `in`, `of`, `delete`, `void`, `throw`, `else`, `do`, `yield`, `await`) as a regex context, track `last` as the last identifier, not only the last character; and add a **tripwire**: if `split_js` ends inside an unterminated string or the code/bare lengths differ, raise (a clean tree never does). Plant `return /'/.test(s)` followed by a sink as a SHAPES row, red for the sink's reason.

### m1 (minor, verified): the HTML allowlist reads the last duplicate attribute; browsers use the first
`dict(attrs)` keeps the last. `<a href="/api/state" href="#initiatives">` in the nav, `<script src="https://x" src="/static/app.js">`, `<link rel=stylesheet href=x href=/static/style.css>` and `<input type="text" type="checkbox">` all return `[]` from `html_violations`; the browser follows the first. The old guards catch only an absolute `https?://`. The runtime inventory catches the nav case (`getAttribute('href')` reads the first, `nav hrefs`), but it is skipped without Chromium; the scripts/stylesheet cases have no second net. Fix: record each start tag's attribute names as a list and report any duplicate; plant one row.

### m2 (minor, verified): three shapes the helper rule and the sinks miss, all absent from `BLIND`
`ctx['el']('button')` and `ctx?.['el']('button')` (the name is inside a blanked string) pass; the runtime `STRAY` check would catch the button after expansion. `a.setAttribute.call(a,'href',x)` and `Element.prototype.setAttribute.call(...)` pass (the count regex needs `setAttribute(`). `(0,eval)(x)`, `const e = eval; e(x)` and `const F = Function; F(...)` pass (the old guards need `eval(` / `Function(`). None changes data on its own, but the file's claim is "everything else is a violation". Cheapest closing: ban the bare tokens `eval`, `Function`, `setAttribute` outside the exact literal-call form, and `\[\s*['"`]el['"`]` in code; or list these under `BLIND` with the runtime net that covers each.

### m3 (minor, verified): AC-13 runs only on guidance pairs the fixtures render, so two page-2 entries are never checked for agent names
Planted in a scratch copy: a backtick in `notice:initiatives|graph-unreadable` and an agent name (`tico`) in its `why`: **red** (`initiatives_unreadable`); an agent name in `finding:coordination|question`: red (page 1 run). Planted `teco` in `notice:initiatives|registry-unreadable` and `cobb` in `notice:git|invalid-config`: **green**, because no fixture mode renders those notices; the static `table_text_problems` covers backticks only. The derived list is right: `AGENT_RX` has the 13 dirs of `claude/` that hold `<name>/<name>.md` (analyst, architect, cobb, coder, data-scientist, devops, frontend-engineer, graph-dba, qa-engineer, security-expert, tdd-engineer, teco, tico). Fix: add the agent-name pattern to `table_text_problems` (it already sees every entry), so the whole table is checked, rendered or not.

### m4 (minor, verified): the `BLIND` pin cannot go stale as claimed
The module says each blind shape is "pinned by a test". `test_the_shapes_a_text_scan_cannot_see_are_still_named_as_blind` asserts `webscan.BLIND` is non-empty and that two shapes pass; entries 2 to 4 have no shape, and an entry can be deleted or added unnoticed. Entry 2 (`const w = self; w[k]`) is partly stale: `self[` is a ban and `self.fetch/open/history` are caught. Entry 3 cites "the inventory (`[ping]`)": true, `test_router.py:602` has `[ping], [download], [formaction], [target]`. Fix: key `BLIND_SHAPES` by the `BLIND` keys and assert the sets are equal.

### n1 (nit): CSS and the phone test
`css_violations` misses `\75rl(x)` (escaped `url`), `src('x')`, `image('x')`; `style.css` is owner-authored, so low stakes. The phone test is red on the right mutant: removing `overflow-wrap` from `dd` (where `component` renders) fails it; removing it from `.lead`, `.secondary` or `.view .drill > summary` stays green because the 200-character value is only the component. A 200-character title or id is not exercised; add the same plant to `title`.

### Checks that held
- **Planted shapes:** all 65 `SHAPES` red for their named reason (`pytest -k bypass`: 65 passed); N11, N12, N23 of the U5 n1 list are rows (`open through a variable`, `window['open']`, `ping through brackets`). The clean tree returns `[]` for all five assets, and `split_js` keeps 14,114 / 24,571 / 19,796 non-blank characters of the three scripts (it does not pass by blanking the code).
- **New JS shapes caught:** `Reflect.set`, `Object.assign(a,{href})`, template-literal tag names (`el(\`button\`)`, `el(\`${t}\`)`), `import()` (old guard), `new Function` (old guard), `setTimeout('x')` (old guard), `createRange().createContextualFragment`, `DOMParser`, `srcdoc` (property and `setAttribute`), `window['eval']`, `self.fetch`, `new Request`, `new Worker`, `createElementNS`, destructured/aliased/`.call`/`.apply` `el`, `el('P')`, `el(' a')`. Missed (benign or covered at run time): `node['hr'+'ef']` (in `BLIND`), `cloneNode`, `form.submit()`, `a.click()`, `dispatchEvent`, `setTimeout(var)`.
- **New HTML shapes caught:** `<svg><a href>`, `<use href>`, `<template>`, `formaction` on `<select>` and `<option>`, `href` on a `<label>`, `<img>`, `<video>`, `<input type=image|hidden>`, a second nav link, `<style>`, inline `style`, `contenteditable`, `accesskey`, `on*`, a `type` on `<script>`, an inline script in mixed case. The allowlist is keyed by exact file name plus `SCRIPTS` equality in `index.html`, so a new module must edit the pinned script list to load; a module renamed to `guidance.js`/`app.js` is not possible without changing `index.html`, which fails `scripts are`.
- **CSS:** `@import`, `url(`, `URL(`, `content: url()`, `image-set`, `-webkit-image-set`, `@namespace url()` red.
- **AC-13 over both views:** `_check_blocks` fails on a planted backtick and a planted agent name in a rendered page-2 notice (above) and the planted `button` in an effort row (`test_a_planted_button_in_an_effort_row...`); the runtime inventory (`test_router.py:600`) is stricter than the static scan for controls.
- **Screenshot script:** its output goes to its `outdir` argument only (re-run with `--fixtures` into scratch: 8 PNGs plus `manifest.json`, no stray file); the real-data mode starts `run.sh` on a free port (asserts not 8300) and stops that one process (`run.sh` `exec`s, so `terminate` reaches Python); `localStorage` is cleared after each size. Default outdir is the committed evidence directory, so a bare re-run overwrites it with new real data (by design; the manifest names the source). The `Chromium` processes I saw were not mine and not touched.
- **PNGs (8, viewed 7 of them, including the 360 filter, 360 no-stage, 1366 default, no-stage and page 1):** dark theme, text legible at both sizes, nothing clipped except by the viewport edge (page 2 at 360 wraps correctly), menu present in all with the active page underlined, the hidden-count sentence visible in both filter shots ("52 efforts with no recorded stage hidden. 19 more hidden by your filter. Show them with Stage: Everything."), no-stage rows ("Stage: not recorded ...") visible in both show-no-stage shots. No credential-shaped text in the screenshots or the manifest (effort titles, file paths and counts only; the 360 page-1 shot is below the fold on page 2's rows, which the page shows from the real tree). Manifest figures: Chromium 151.0.7922.34, dpr 1, hidden lines match the shots.

### Open question
M1's tripwire (raise when the scanner ends inside an open string) turns a scan defect into a red test instead of silence; confirm that is wanted, or accept the keyword list alone.

### Proposed REVIEW.md lines
Source: M1.
- Under "Always check", add: "A hand-written lexer behind a security scan is checked for **desync**: plant one common-idiom construct that could confuse its string/regex state (`return /'/…`, a quote inside a template expression) before a known sink, and require the sink to stay red; the lexer must also fail loudly when it ends in an open string."
