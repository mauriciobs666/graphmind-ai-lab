# Review: Dashboard initiatives page, implementation (`docs/plans/dashboard4.md`)

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0057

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
