# Kaizen — Change History: qa-engineer

> Dated log of actual changes to the `qa-engineer` agent. Most recent first.

## 2026-12-28 — GAL-F0063 U3b: working in another project

- **What:** `Project: <KEY>` capture sentence and the sentence on where `claude/…`, `skills/…`, `cpg/…` paths resolve (`audit-team.sh` check 22).
- **Why:** team engagement in other repos, `claude/docs/plans/team-engagement-in-other-repos.md` §3.3, §3.4 (FR-5, FR-5a).
- **Plan items:** —

## 2026-12-18 — plan.md: K-007 closed (three `falkor-chat` gotchas documented)

- **Evidence (re-checked):** commit `a1355822` adds to `falkor-chat/docs/SERVER.md` §1.7 the nested `{"input": {...}}` body bullet, the `@mention`-run-is-untraced bullet (`app.py` builds `WorkflowTrigger(` with no `trace=`, confirmed by grep), and the `ModelGateway.from_env()` note; `falkor-chat/config/opencode.example.json` no longer carries the `openai` block (grep finds only `openai-compatible`), which moved to `opencode.cloud.example.json`.
- **Plan items:** K-007 closed.

## 2026-11-10 — `Python/web/test gotchas` pointer (D7)

- **What:** extended retrieval quote.
- **Why:** docs/plans/python-web-quirks-kb.md D7 (S15b1).
- **Plan items:** —

## 2026-11-06 — Distillation 4: raw entries dispositioned

- **What:** Entry swept (dispositioned, not deleted): `9f9c7e1e`. WDDM-counter half doc'd in the single-model fit report (Instrument caveat); the `pkill -f` self-kill half promoted to `skills/agent-standards/claude-code.md` after reproducing it (exit 144).
- **Why:** distillation 4 (`docs/reviews/team-learnings-distillation4-sweep.md`); each row there carries the evidence.
- **Plan items:** none.

## 2026-11-06 — Distillation 3: 7 raw entries dispositioned

- **What:** `69d50ac7`, `6eca9311`, `605a44a9`, `2fa57985`: merged into one `data-scientist/lm-studio-model-notes.md` section, marked single-source (fault injection not re-run).
  - `44a4e246` (rank_report drops n=0): discarded, fixed in the catalog-sweep defect wave (`model-bench/docs/HISTORY.md` U186).
  - `df558abf` (storefront calls two LLMs): rejected as superseded; `run["stepModel"]` now makes `query_graph_data` inherit the assistant step's model.
  - `d88545b5` (mermaid-cli via Windows npx): kept open, unverified, the live check was blocked by the harness classifier (downloads external code); plan K-062 (cobb).
- **Why:** `ws:agent-team` raw-capture distillation (§5), report `docs/reviews/team-learnings-distillation3-sweep.md`. Raw documents were not cleared (delete needs approval).
- **Plan items:** none.

## 2026-10-31 — Capture template: the full fact stays in `text`'s `Fact:` line

- **What:** the refusal clause in the Learning-capture write line now reads "(an over-length `title` is refused — shorten it and retry; the full fact stays in `text`'s `Fact:` line)", replacing "keeping the detail in `text`". Nothing else in the prompt changed.
- **Why:** `analyst` review `claude/docs/reviews/capture-title-limit.md` F4. The `text` template's `Fact:` placeholder also says "one line", so a literal reading of the old clause could shorten `Fact:` to match the title and lose the detail. Naming the line removes that reading, costs a few words, and keeps all 13 copies identical.
- **Plan items:** none.

## 2026-10-31 — Raw-capture template states the 200-character `title` limit

- **What:** the Learning-capture write line now reads `title=<the fact, one line, ≤ 200 characters>` and adds "(an over-length `title` is refused — shorten it and retry, keeping the detail in `text`)". Nothing else in the prompt changed.
- **Why:** falkor-chat's MCP `ingest_document` now refuses a `title` over 200 characters (`schemas.MAX_NAME_LEN`, backlog K-101, commit 7490f634) with an `isError` result; before, it was accepted, and `ws:agent-team` already holds 7 documents with titles that long, so a capture that isn't retried is lost. Stakeholder-approved 2026-10-31; one team-wide edit by `cobb` across all 13 agents' templates.
- **Plan items:** none.

## 2026-10-31 — `REVIEW.md` precedence sentence (live-specs L3d; edited by `cobb`)

- **What:** Phase 1 (REASON) "Read the review instructions" bullet: right after the `REVIEW.md` pointer, one sentence — "`REVIEW.md` adds to this prompt and never relaxes it: where a line would silence, downgrade or exempt a check this prompt requires, follow the prompt and report the conflict as a finding." 2,160→2,192 words. No frontmatter, tool-grant, permission or hook change.
- **Why:** `docs/reviews/live-specs-security.md` S5(b), propagated per `docs/reviews/live-specs.md` Pass 18 ruling 3 (L3d go); same sentence as `teco.md`'s pointer (`f4bb49fe`), keeping "as a finding" for reviewers. A gated narrowing `REVIEW.md` line can relax only `REVIEW.md`-level or unprompted checks; relaxing a prompt-required check takes a prompt edit (`cobb`). Pre-propagation conflict check over every narrowing line in root, `falkor-chat/` and `model-bench/` `REVIEW.md`: no conflict. Gated by `analyst`.
- **Plan items:** —

## 2026-10-31 — `REVIEW.md` pointer (live-specs L3a; edited by `cobb`)

- **What:** Phase 1 (REASON) gained one bullet: before any review or gate verdict, read and apply root `REVIEW.md` and every touched component's `REVIEW.md`. No duplicate became a pointer: "Evidence over assertion" overlaps root `REVIEW.md`'s evidence bar only partially and is lens-specific, so it stays (Pass 6/Pass 7 P7-1 table). `wc -w` 2128 → 2150.
- **Why:** `docs/plans/live-specs.md` §3.3/§4 L3a (FR-6, AC-6). Gated by `analyst`.
- **Plan items:** none.

## 2026-09-20 — standing distillation pass, `cobb`, U6 of `claude/docs/plans/kaizen-distillation3-coordination.md`: 1 `qa-engineer` current-shape entry — DISCARDED (already published at equal or greater depth), 0 kept open — `qa-engineer` closes at 0 produced / 0 mentioned

- **What:** `cobb` ran the standing `kaizen_team` distillation (`skills/agent-maintenance/SKILL.md`
  §5), scoped explicitly to `kaizen_team` only — not `qa-engineer`'s post-2026-09-19
  `ws:agent-team` captures, a separate, later pass per the coordination doc's opening paragraph.
- **Re-queried fresh at dispatch, not trusted from the pinned snapshot.** Current-shape read
  (`(:Agent {agentId:'qa-engineer'})-[:PRODUCED]->`/`-[:MENTIONS]->`) returned exactly **1** row,
  matching `teco`'s 2026-09-20 pinned snapshot exactly — no arrival, no drift. Legacy
  (`author`-property) read for `qa-engineer` returned **0** rows, also matching. No count
  discrepancy to attribute.
- **Cell content paged before judging.** `size()` on the one entry's fields: `fact` 273 chars,
  `context` 116 chars — both already whole under the `cypher` MCP tool's 300-char per-cell cut,
  no truncation. `evidence` was 372 chars and *was* truncated on the plain read (`…(+72 chars)`);
  paged via `substring(k.evidence,0,300)`/`substring(k.evidence,300,300)` and confirmed the
  full text before dispositioning.

### 1. `a1f3c2e4-7b6d-4e9a-9c1f-6d8b2a5e7f31` (2026-09-18) — DISCARDED (already published, greater depth)
- **Fact:** an ad hoc regex language classifier distinguishing Portuguese from Spanish must
  prioritize diacritics (ã/õ/ç) and language-exclusive vocabulary over shared Ibero-Romance
  filler words (e.g. "por favor", "que") — the shared words alone can outvote a genuine
  Portuguese signal.
- **Context:** K-065 Mitigation D live re-verification — building a scratch harness
  (`language_salience_probe.py`) to measure per-turn language adherence for a 3-way concurrent
  en/pt-BR/es storefront test. `suggestedHome`: knowledge base.
- **Verified — re-derived directly against the actual test report, not taken on the entry's
  word.** Read `falkor-chat/docs/test-reports/salesperson-language-salience-report.md` in full.
  The report's own "Protocol" section (¶"A defect in the harness's own first-cut classifier...")
  and "Feedback & recommendations" item 3 state the identical mechanism the entry captures — the
  original heuristic let shared filler words ("por favor", "que") outvote a genuine Portuguese
  diacritic signal, misclassifying 5 genuinely-Portuguese replies as `es` (with the actual
  flagged example quoted verbatim: *"Por favor, informe o endereço de entrega completo para que
  eu possa processar seu pedido corretamente"*) — caught by manually reading every flagged
  reply's raw text. Feedback item 3 states the entry's fact as an explicit, forward-looking
  technique note in the report's own words: "when building an ad hoc language classifier for
  pt-BR vs. es specifically, prioritize diacritics (ã/õ/ç) and language-exclusive vocabulary over
  words the two languages share, and always manually read every classified reply... before
  trusting the aggregate."
- **Grepped for prior publication before deciding.** `falkor-chat/docs/test-reports/
  salesperson-language-salience-report.md` is the fact's own committed home — it was written by
  this same agent, in this same K-065 Mitigation D pass, as a **standing, explicit technique
  recommendation** (Feedback item 3), not merely an incidental mention. Its treatment is *deeper*
  than the raw kaizen entry: it also carries the worked misclassification example, the
  discipline that caught it (spot-reading every reply, not just the flagged ones), and the
  scope-corrected framing ("pt-BR vs. es specifically"). Also checked `claude/qa-engineer/
  qa-testing-techniques.md` (no existing section on language classification — confirms nothing
  there duplicates or needs updating) and `falkor-chat/docs/BACKLOG.md`/`HISTORY.md`'s K-065/K-066
  entries (no restatement of this specific classifier mechanism — they cover the wrong-language-
  reply and dead-turn findings, a different layer). Same disposition class as U2/U4: already
  published, no separate KB or prompt promotion adds anything the committed report doesn't
  already say more fully.
- **No `MENTIONS` tag** — this is qa-engineer's own live-QA finding about its own scratch harness,
  not substantively about another agent's domain.
- **Dedup check:** grepped `plan.md` and this file for the entry's id before writing — it appears
  nowhere; no prior distillation pass opened an item for it.
- **Graph:** entry carried exactly 1 `PRODUCED` edge, 0 `MENTIONS` ⇒ `otherRemaining = 0` ⇒
  full-node `DETACH DELETE`, run only after this file edit was confirmed on disk. Post-clear:
  `qa-engineer` PRODUCED ∪ MENTIONS → 0 rows (re-verified read-only, both legacy and current-shape
  reads).
- **Docs touched:** this file only — no promotion needed. `falkor-chat/docs/test-reports/
  salesperson-language-salience-report.md` was read, not edited (already carries the fact in full).

## 2026-09-18 — `kaizen_team` distillation pass 2, unit U4: 2 entries — both promoted (1 to `model-bench/AGENTS.md`, 1 to this file), 1 corrected on re-derivation

- **What:** `cobb` ran `agent-maintenance` skill §5 over the 2 `qa-engineer`-produced entries
  pinned by `teco`'s brief (`docs/plans/kaizen-team-distillation2-coordination.md`, U4):
  `c2e40890-5f35-45cb-9c6c-9501f93e3959` (model-bench stored run records never persist raw reply
  text; `compare --negative-control` duplicates one record) and
  `5a2b5130-8c8a-4ca3-af19-e16f1dbec024` (a hand-reclassification spot-check's corrected estimate
  predicts the eventual measured rate). Both current-shape (`PRODUCED` edges only; legacy read not
  needed). Both cells paged past the MCP tool's 300-char truncation before dispositioning
  (`c2e40890`'s `fact` was 614 chars, `evidence` 393; `5a2b5130`'s `fact` was 353 chars — none of
  the truncated tails changed the disposition, but the negative-control mechanics half of
  `c2e40890`'s tail is exactly where the correction below lives).
- **`c2e40890` → promoted to `model-bench/AGENTS.md`'s "Load-bearing invariants" section, two
  paragraphs — one claim corrected on re-derivation, not carried verbatim.** Re-confirmed
  directly: read both stored `chat-responder-grounded-answers` run JSONs in full — `items[].detail`
  carries only `{abstained, checklistPass, wordCount}`, no `message`/`content`/`reply` field
  anywhere, and `results.py`'s `RunResult`/`ItemResult` schema has no reply-text field either. The
  "auditing after the fact needs a fresh live call" half promoted as stated. **The `_select_arms`
  half was wrong as stated, and the error was not the entry's own invention — it echoes
  `docs/test-reports/small-model-benchmarking-s7-report.md:78`'s claim that `--negative-control`
  "selects the newest matching stored record."** Ran `_select_arms` directly (`.venv/bin/python3`,
  live import) against the real 4-record `chat-responder-grounded-answers` history using the exact
  invocation the S7 acceptance test itself used (`--session s7-live`, no `--models`) and got the
  **oldest** of the two matching records (`...T18:19:18Z`, not `...T18:19:41Z`) —
  `results.load_history` sorts `directory.glob("*.json")` ascending by filename/timestamp, and
  `_select_arms` takes unfiltered `candidates[0]` unchanged whenever no `--models` filter runs.
  Only when `--models` is given does the dict-comprehension dedup (`by_key = {r.modelKey: r for r
  in candidates}`) pick the **last-stored** (newest) run for that key — confirmed by running that
  case too (`...T21:04:47Z`, the newest of all four). The promoted text states both branches
  instead of the single "newest" claim the source report and the graph entry both got wrong. Same
  defect class as the U1 gate's finding on the `analyst` chunk (a citation read as verbatim when it
  misdescribes the code) — here the entry's own cited source carried the error, so confirming the
  citation existed (rather than re-running the function) would have shipped a false absolute into
  `AGENTS.md`.
- **`5a2b5130` → promoted to `claude/qa-engineer/qa-testing-techniques.md`** (new section, end of
  file): a hand-reclassification spot-check's corrected estimate is a good predictor of the
  eventual measured rate. Both figures re-derived against `model-bench/docs/HISTORY.md`'s S7
  close-out entry ("2026-09-17 — U165–U178 — S7 closed"), not trusted from the graph entry: item 5
  states the original spot-check reclassified 9 of 15 `groundingRate` failures to estimate "closer
  to 24/30 (0.80) than the reported 15/30 (0.500)"; item 7 states the fresh live re-run (U178)
  measured `groundingRate` 23/30 (0.767) — matching the entry's own arithmetic exactly (24
  estimated vs. 23 measured, "within one item"). Kept in this agent's own KB rather than promoted
  to project docs — it's a QA methodology technique with no code claim about model-bench itself.
  Read the entry's own `suggestedHome: prompt` as "the technique KB, not the always-loaded prompt
  file" — the prompt bar (changes behavior/routing in *most* sessions) isn't met by a technique
  used only when a full re-score is infeasible.
- **No `MENTIONS` tags** — both are qa-engineer's own live-QA findings; neither is substantively
  about another agent's behavior.
- **Dedup check:** grepped `plan.md` and this file for both entry ids before writing — neither
  appears; no prior distillation pass opened an item for either.
- **Graph:** both entries carried exactly 1 `PRODUCED` edge, 0 `MENTIONS` ⇒ `otherRemaining = 0`
  for each ⇒ full-node `DETACH DELETE`, run only after both file edits above were confirmed on
  disk. Post-clear: `qa-engineer` `PRODUCED` → 0 rows (re-verified read-only).
- **Docs touched:** `model-bench/AGENTS.md` (2,035→2,244 w) · `claude/qa-engineer/
  qa-testing-techniques.md` (3,027→3,210 w) · this file. `HISTORY.md`/`BACKLOG.md` in either
  component untouched — record-of-work only, not applicable to either promotion.
- **Plan items:** none opened — both entries had a direct, concrete promotion target; nothing kept
  open.

## 2026-09-16 — standing distillation pass, scoped to `qa-engineer` only: 7-entry inbox, 4 promoted, 3 discarded (U5)

- **What:** `cobb` ran the standing kaizen-graph distillation over all 7 `qa-engineer`-produced
  `kaizen_team` entries (dated 2026-09-13/09-14/09-17), per the stakeholder's request to dispatch
  one producing agent per turn (`docs/plans/kaizen-team-distillation-coordination.md`, this is
  U5). Fresh count at dispatch was 7, not the 5 estimated before dispatch — processed what was
  actually there. Legacy (`author`-property) read returned 0 rows — every entry used the current
  `PRODUCED`-edge shape. Every `fact`/`evidence` cell was paged past the MCP tool's 300-char
  truncation before dispositioning. `qa-engineer.md` untouched — no entry warranted the
  always-loaded-prompt bar.
- **Promoted (4), all into `qa-testing-techniques.md`** (verified against current repo state):
  - `c1f2a6b4-3d7e-4b1a-9e2f-6a8d4c9e0b71` → *"`/v1/models` confirms a model is present, not that
    it's loaded with adequate context…"*. The specific incident (`opencode/agents/tank` DEF-1) is
    already fully written up in `opencode/docs/test-reports/devops-opencode-headless-report.md`,
    including an as-yet-unactioned recommendation to add the check to that README's Prerequisites
    (outside `cobb`'s write remit, and not this agent's file to edit either) — promoted here as
    the reusable cross-project technique so a *different* component's QA pass finds it without
    having read that archived report.
  - `d31967e9-d688-4b85-8725-ca729a61ea36` + `d2e8f7d3-7c9b-4b2f-8a3c-6f3d4a1f8b22` → merged into
    one section, *"`model-bench attest`/`run`: non-interactive re-attestation needs `--set` for
    every field, and a stale-attestation refusal can be the backend engine, not the app"*. Both
    re-verified directly against current source: `modelbench/cli.py`'s `_gather_attested_fields`
    still falls back to `input()` per unset field (confirming the non-interactive-hang claim), and
    `modelbench/hostinfo.py`'s `check_attestation_staleness` "compared" branch still keys on
    observed `runtimeName`/`runtimeVersion`/`residencySource`, never the operator-attested app
    version (confirming the backend-engine-vs-app-version claim). The second entry's specific
    external version numbers (a `~/.lmstudio/.internal/…` CUDA-engine bump, machine-local, outside
    the repo, un-checkable from here) were dropped rather than promoted verbatim — the general
    mechanism is what's kept.
  - `2e047063-d12e-4da7-bfbf-e31ecf4180aa` → *"An adversarial 'totality contract' test must vary
    the dispatch key itself, not just the argument values fed through it"*. The cited bug is
    already fixed in current `packs/tool-caller-shop-assistant/tools/sim.py` (`dispatch()` now
    uses `safe_name` throughout) — promoted the test-design lesson, not the (closed) bug.
- **Discarded (3):**
  - `3b9a1d4c-6e2f-4a8b-9c3d-0f7e2a1b5d92` (falkor-chat `FALKORCHAT_USER_ID`/`Agent`-id
    `MemberIdCollisionError` at boot) — already fully documented, essentially verbatim including
    the workaround and the "plausibly intentional, not filed as a defect" judgment, in
    `falkor-chat/docs/test-reports/document-ingestion2-report.md` Finding 3 (this entry's own
    cited source). Nothing to add.
  - `7c1c9f3e-2b7a-4f6a-9b2e-1a3d5e8f9c01` (RediSearch fuzzy-query metacharacter crash in
    `find_update_shortlist`/`fusion._fuzzy_query`) — already fixed in current
    `falkor-chat/server/falkorchat/repository.py`: `_escape_fuzzy_token` strips the exact
    metacharacter class named here, and its own docstring cites this same QA defect and test
    report as its origin. Re-verified live against current source, not taken on the entry's word.
  - `c1c7e6c2-6b8a-4a1e-9a2b-5f2c3f0e7a11` (`mistralai/ministral-3-3b` rejecting a second
    `role:"system"` message) — already fixed in current `model-bench/modelbench/convo.py`
    (`_prologue_system_message` collapses both pieces into one system message,
    `convo.py:379-396`) **and** already documented near-verbatim, including the same "unit U159"
    context, in `claude/data-scientist/lm-studio-model-notes.md`'s "A chat template can reject a
    SECOND system-role message outright" section. A clean duplicate of an existing knowledge-base
    entry, not a gap.
- **Graph state confirmed:** re-ran both the legacy and current-shape reads for
  `agentId: 'qa-engineer'` after clearing all 7 entries — zero rows both ways.

## 2026-09-10 — `kaizen_team` distillation: 1 entry, promoted (routed to `data-scientist`, not this agent's own KB) (U47)

- **What:** U47 of `claude/docs/plans/kaizen-distillation2-coordination.md` — `qa-engineer`'s
  inbox, re-queried at dispatch and confirmed to hold exactly the one entry cited in the brief. A
  fresh arrival (didn't exist at U45's close), verified on its own merits rather than assumed
  stale or mis-scoped.
- **`a1c2e9d4-7b3f-4e2a-9c1d-2f6b8a0e5d17` (2026-09-10) — promoted, but not here.** Three bundled
  facts about the real `/api/v0` LM Studio server on this box, captured from a live-test unit
  (three `-m live` tests, R-1/`loadedContextLength` probes): (1) an unrecognized `model` string
  gets HTTP 400 `"No models loaded"` rather than a JIT-load attempt; (2) `GET /api/v0/models`
  reorders the just-loaded model to index 0; (3) this config holds exactly one model resident —
  loading a second evicts the first.
- **Routed to `claude/data-scientist/lm-studio-model-notes.md`, not `qa-testing-techniques.md`.**
  All three facts are about **LM Studio server/API behavior**, not a testing method or tooling
  workaround — they land beside that file's own existing JIT-auto-load bullet (added across
  U7/U7b/U15), the natural companion content, not this agent's environment/tooling-technique KB
  (whose charter is WSL2 browser fallback, TUI driving, CLI health-check gotchas — mechanics of
  *running tests here*, not facts about the model server's own contract). `qa-engineer`'s
  live-QA context produced the observation; it doesn't make the fact qa-engineer's to own.
- **Re-derived live on this box, not confirmed from the citation — and the re-derivation narrowed
  fact (1) to a scope the entry never stated.** The entry's own evidence quote ("curl … with
  model=\"\<a model already loaded by the operator\>\" -\> 400") reads as contradictory taken
  literally, so it was not trusted; re-ran the three scenarios directly instead:
  - **Unrecognized id, nothing loaded** (`lms ps --json` → `[]`): `POST /api/v0/chat/completions`
    with a bogus `model` → HTTP 400 `"No models loaded…"`, immediately, no load attempt. Confirms
    the entry as stated — **for this one precondition.**
  - **Unrecognized id, something already loaded** (not tested by the entry at all): the same bogus
    `model` string against a server with `prism-ml/bonsai-27b` loaded returned **HTTP 200**, served
    by `bonsai-27b`, with the response's own `model`/`model_info` naming the model actually used,
    not the one requested. `/api/v0/chat/completions` does **not** validate `model` against the
    catalog when anything is resident — it just answers from whatever's loaded.
  - **Valid catalog id, nothing loaded:** correctly JIT-loads and serves — the entry's fact 1 is
    not a general "no JIT" claim, only the no-catalog-match-and-cold-start case.
  - This is the pass's recurring shape once more: a true fact stated as if precondition-free. The
    corrected, promoted form states the split explicitly and adds the QA-relevant consequence the
    entry itself never drew: a live test asserting "unknown model → 400" only holds from a cold
    start, and silently passes against the *wrong* model instead of catching the intended
    validation if an earlier test in the same run left something resident — assert on the response
    body's `model` field, not just the status code, when cross-test residency isn't controlled.
  - Facts 2 and 3 reproduced exactly as stated: reloading a different model moved it to index 0 of
    `GET /api/v0/models` and dropped the previously-loaded model to `not-loaded`, no explicit
    unload call.
- **No prior mention of any of the three facts anywhere in the repo** — grepped both
  `lm-studio-model-notes.md` and `qa-testing-techniques.md` for JIT/400/reorder/index/resident/
  evict language before writing; none present.
- **Graph:** 1 `PRODUCED` (`qa-engineer`) / 0 `MENTIONS` ⇒ `otherRemaining = 0` ⇒ full-node
  `DETACH DELETE`, run only after both this entry and `data-scientist`'s matching history entry
  landed.
- **Docs touched:** `claude/data-scientist/{lm-studio-model-notes.md,kaizen/history.md}` (the
  promotion target) · `claude/qa-engineer/kaizen/history.md` (this entry).
- **Plan items:** none opened for `qa-engineer` — fully promoted, no follow-up needed here.

## 2026-09-09 — `TestClient`'s default `raise_server_exceptions=True` promoted to `python-web-quirks`; the skill's audience line corrected to name `qa-engineer` (U35)

- **What:** U35 of `claude/docs/plans/kaizen-distillation2-coordination.md` — the `qa-engineer` inbox, exactly one entry. **1 promoted, 0 discarded, 0 kept open.**
- **`7f3c9a21-5e84-4b1d-9c62-0a8f16d4b3e7` (2026-09-09) — promoted to `skills/python-web-quirks/SKILL.md`,** one new section placed immediately after the existing `TestClient`-teardown section.
- **Re-derived by execution, not by citing the entry or falkor-chat's own test** — a standalone Starlette app (no falkor-chat code, no server, no FalkorDB), one route raising an unhandled `RuntimeError`, a `/ok` control returning 200 in every arm. Observed: `TestClient(app)` raised `builtins.RuntimeError` **into the calling test** with no response object; `TestClient(app, raise_server_exceptions=False)` returned `500` / `text/plain; charset=utf-8` / `'Internal Server Error'`; and — the half the entry only asserted — a real `httpx.Client` against the same app under a live uvicorn server received **byte-identical** `500` / `text/plain; charset=utf-8` / `'Internal Server Error'`. starlette 1.6.0, httpx 0.28.1, uvicorn 0.52.1, CPython 3.12.3.
- **The re-derivation sharpened the entry rather than merely confirming it.** Reading the mechanism (`starlette/testclient.py:348-363`) showed the flag does not *construct* the 500 — `ServerErrorMiddleware` sends it before re-raising, and the default discards the already-captured response. So the client-parity is the middleware's, not the flag's. Probed the boundary: against a **bare ASGI callable** with no `ServerErrorMiddleware`, `raise_server_exceptions=False` falls to the transport's synthesized fallback and yields `content-type = None`, `body = ''`, where the live server still returns `text/plain; charset=utf-8` / `Internal Server Error`. The entry's advice ("pass the flag when the question is what a client gets") is therefore true for a real Starlette/FastAPI app and **false as an absolute** — promoted with that bound stated, so nobody asserts on a body outside the middleware's reach.
- **The `fastapi` half verified separately,** since fastapi is installed in no venv here: `fastapi/testclient.py` read out of the fastapi 0.141.1 wheel is the single line `from starlette.testclient import TestClient as TestClient`, so the starlette-only reproduction covers both import paths.
- **Home: the skill, not this agent's own `qa-testing-techniques.md`.** That knowledge base's header scopes it to *"this lab's environment"* — WSL2 browser stack, `tmux`, this repo's MCP surface — and every section in it is machine- or repo-specific. This fact is portable and version-pinned, which is `python-web-quirks`' stated charter verbatim. Routing it here would have made a fifth copy of a fact that belongs in one place.
- **Two sections, not one merged `TestClient` section.** The neighbour is about the portal's *teardown* cancelling tasks; this is about *exception propagation* — different mechanisms, different consequences, different fixes (assert on app-produced state vs. pass a constructor flag). They are bound instead by a shared opening line naming the class (`TestClient` is not a real client; each convenience is separately opt-outable). The accretion risk is real and is tracked as `cobb` K-026, not left to chance.
- **Audience ruling — the list was stale, and it is the only routing surface left.** `SKILL.md` named `coder, tdd-engineer, architect, analyst`; `qa-engineer` produced this entry from its documented core mode (black-box driving of a running app). Decisive evidence: `git log -S` shows `6b0a401 chore(claude): trim agent frontmatter descriptions` removed the reciprocal `python-web-quirks` routing clause from **all four** consumer prompts, and `grep` confirms no agent prompt names the skill today — so the skill's own `description` is now the sole signal any router sees. An agent absent from it has no route to the file. The list was stated in **four** places (`SKILL.md` description, `skills/README.md`, root `AGENTS.md`, and per-agent sentences in `claude/README.md`); all four now name `qa-engineer` — checking a bound means checking every place it is stated. **Caveat found while verifying that fix:** Claude Code truncates the skill listing at 1,536 chars and this description is 4,584, so the frontmatter half of the fix sits past the cut and does not reach a router; the three prose catalogs are unaffected and carry it. Filed as `cobb` K-028.
- **Graph:** 1 `PRODUCED` (`qa-engineer`) / 0 `MENTIONS` ⇒ `otherRemaining = 1 + 0 - 1 = 0` ⇒ full-node `DETACH DELETE`, run only after this entry landed.
- **Docs touched:** `skills/python-web-quirks/SKILL.md`, `skills/README.md`, `AGENTS.md`, `claude/README.md`, `claude/qa-engineer/kaizen/history.md`, `claude/cobb/kaizen/{history.md,plan.md}`.
- **Plan items:** none opened for `qa-engineer` (the fact is fully promoted and needs no follow-up here).

## 2026-09-09 — `qa-testing-techniques.md`: a survivor-by-label done-condition cannot catch an over-broad delete (inbound `MENTIONS` promotion, U31)

- **What:** U31 of `claude/docs/plans/kaizen-distillation2-coordination.md` — the **orphan-backlog** unit, the first shaped by *edge* rather than by producer. The 11 nodes it covers carry **0 `PRODUCED` edges** and are alive only on `MENTIONS`; every earlier unit was organised by producer, so none of them could ever have been reached. This closes the `qa-engineer` deferral the coordination doc has carried since U7 (*"the pass should not be declared closed while it is outstanding"*).
- **`b7d5e214-0a93-4c68-9f37-1e4c8a06b2d9` (2026-09-02) — promoted to `claude/qa-engineer/qa-testing-techniques.md`.** `architect`'s U7 promoted the `ws:acme`-census half to its own `plan.md` K-005 (routing to `falkor-chat/AGENTS.md`, still open) and tagged this **test-design corollary** to `qa-engineer`; nothing had reached this file — `grep -rniE 'acme|survivor|WS_ID' claude/qa-engineer/` returned only an unrelated 2026-09-07 history line.
- **Re-derived, not re-read.** Live label census on `ws:acme` (read-only, 2026-09-09) reproduces the entry's figures **exactly, all eight, seven days on**: 544 `Entity`, 87 `Chunk`, 52 `Message`, 29 `Document`, 2 `Channel`, 2 `Thread`, 1 `User`, 1 `ReadCursor` — plus 78 `StepRun`, 29 `Step`, 21 `WorkflowRun`, 13 `TraceEvent`, 11 `WorkflowDefSnapshot`, 1 `Agent`, which the entry did not list. The rule itself is structural and needs no probe: a check that asserts each label is non-empty cannot distinguish "spared the right rows" from "deleted them and left the target-adjacent ones", so it passes under a total over-delete.
- **Promoted with its bound stated:** the `ws:acme` warning is **not** in `falkor-chat/AGENTS.md` yet (K-005 open), so the section says to pin the workspace explicitly rather than implying the context file will warn you. Generalised past graphs — tenant-scoped SQL `DELETE`, S3 prefix wipe, Redis key pattern — with the operative test written as *what would this check report if the delete took everything?*
- **Graph:** 0 `PRODUCED` / 1 `MENTIONS` ⇒ `otherRemaining = 0` ⇒ full-node `DETACH DELETE`.
- **Budget:** `qa-testing-techniques.md` **2,156 → 2,468 w**, one new section.
- **Docs touched:** `claude/qa-engineer/{qa-testing-techniques.md,kaizen/history.md}`.

## 2026-09-07 — `qa-testing-techniques.md` gains the markdown extract-and-execute shape-assertion rule (inbound promotion from `graph-dba`'s distillation, U6)

- **What:** one new section at the end of the knowledge base — an extract-and-execute check over a
  markdown document proves the code runs, not that the document delivers it, so a loop that pulls
  code out of markdown must assert extraction **shape** (block count, max block length, table
  count, every named canonical block individually reachable), not just that the extracted text
  executes. Mechanism: a closing code fence glued to the last line of code is not a valid
  CommonMark closing fence, so the block stays open to the next *opening* fence and silently
  swallows the prose, tables and `##` sections in between.
- **Why here:** the durable rule is a verification-design one, squarely `qa-engineer`'s
  discipline, and it sits in the same family as the existing "a clean static/diff gate is
  necessary, never sufficient" section — a green check measuring something other than the
  acceptance criterion. It is not a FalkorDB fact and had no home in `graph-dba`'s
  `falkordb-quirks.md`.
- **Origin:** raw `:KaizenEntry` `f6b21d84-70ce-4e39-9a52-1c8d4f0b3e77` (produced by `graph-dba`
  2026-09-02 as a blocker finding on a 1043-line design note whose Cypher blocks were meant to be
  copied verbatim by an implementer), promoted by `cobb` in the `kaizen_team` distillation pass
  U6. Fully dispositioned here rather than `MENTIONS`-tagged onto `qa-engineer`, per the U2
  precedent. Full disposition reasoning: `claude/graph-dba/kaizen/history.md`, 2026-09-07 entry.
- **Verified 2026-09-07 by re-derivation, not by re-reading the citation** — `markdown-it-py`
  3.0.0 with the table rule enabled, on a freshly built minimal two-block document: correct file
  parses to 2 fenced blocks and 1 table; re-gluing exactly one closing fence gives **1** fenced
  block of 12 lines (containing the prose, the table and a section heading) and **0** tables, with
  the second code block no longer extractable. The entry's field figures on the real document
  (6 blocks/13 tables → 4 blocks/9 tables, a 513-line block across four sections) are retained as
  the at-scale evidence.
- **Plan items:** none opened.

## 2026-09-07 — `kaizen_team` distillation (pass 2, unit U4): 7 entries — 2 promoted to the knowledge base, 2 discarded as already documented, 3 kept open under K-007, 0 `MENTIONS` tags
- **What:** `cobb` processed all 7 outstanding `qa-engineer` entries in the shared `kaizen_team`
  graph (agent-maintenance skill §5). All 7 were current-shape (`PRODUCED` edges, post-M8); zero
  legacy entries remained anywhere in the graph, so the legacy read was skipped. Five of the seven
  were claims about `falkor-chat/server/`, a component under active development, so each fact was
  **re-derived from the current source** rather than having its citation confirmed — which changed
  one entry's bottom line outright.
  - **`d7a92e5f` (2026-08-28) → promoted to `claude/qa-engineer/qa-testing-techniques.md`**
    (new section): the shared `~/.config/opencode/opencode.json` `lmstudio` provider points at a
    LAN-host address, not `localhost`, and that address can be unreachable from this WSL2 box while
    LM Studio is up — every live call then fails `ProviderCallError`/connection-refused and the run
    lands in `failed`, looking like a defect in whatever was under test. **Re-verified live
    2026-09-07:** `curl localhost:1234/v1/models` → `200`; the configured LAN address → `curl`
    exit 7, ten days after the original observation, with the shared file still unchanged.
    Promoted as a QA technique (probe with `curl` first; fix for the pass only via
    `FALKORCHAT_OPENCODE_CONFIG` pointed at a scratch copy; never edit the shared file) rather than
    as the raw incident. The WSL2 networking half is already covered by the user-scope
    `severino-wsl-lmstudio` memory, which the new section cites instead of restating.
  - **`b3f4a1c2` (2026-08-28) → promoted to `qa-testing-techniques.md`** (new section): a finding
    from deep inside one long `@mention` conversation is confounded evidence — the model fabricated
    catalog facts from turn 5 on (2/2 same-thread reruns) while the identical question as turn 1 of
    a fresh thread was correct 3/3, so accumulated context, not the tool-call path, was the cause.
    Promoted as the durable technique (re-ask in a fresh thread before writing anything up as a
    mechanism defect; prefer one short thread per test item), against the entry's own
    `suggestedHome: project docs` — the transferable content is *how to read live-conversation
    evidence*, which is testing method, not a fact about falkor-chat. Checked that the
    model-specific half has not gone stale: `qwen/qwen3-4b-2507` is still the default `agent` and
    `step` role in `falkor-chat/config/models.json`, so it is kept as an illustrative parenthetical.
  - **`a7e3f8c1` (2026-08-29) → discarded, already documented, both halves.** "The server binds to
    exactly one workspace" is `docs/SERVER.md` §1.3 (`get_context()` returning
    `CallContext(ws=WS_ID, …)`, shown as code) plus §1.7's "`config.py` resolves its env vars once
    at *import* time (FR-15, no reload path)" — the restart-uvicorn consequence is one step from
    two published facts, and §1.3 additionally rules out a second workspace variable by design.
    "`Message` carries a queryable `threadId`" is `docs/DESIGN.md` §5.1 (lines 61, 196, 225, 601),
    including the deliberate absence of an index. Re-derived both against the code first
    (`config.py:223-231`, `repository.py:397`).
  - **`e1c3a6d2` (2026-08-29) → discarded, already documented.** Mention resolution needing no
    `MEMBER_OF` edge is `docs/QUERIES.md` §"Participant mentions — how the mention block works
    (live-verified)", which publishes the exact Cypher (`OPTIONAL MATCH (mu:User {userId: mid})` /
    `(ma:Agent {agentId: mid})`, no membership predicate anywhere) plus an explainer covering
    index-anchored resolution and free unknown-skip. Re-derived against
    `repository.py:390-391/432-433/521-522/579-580` — still exactly as documented in all four write
    paths. The QA corollary ("a fresh channel/thread needs no `MEMBER_OF` seeding") is a direct read
    of that section, below the bar for a second copy in a private knowledge base.
  - **`7f3d2a1c` (2026-08-29), `b2f6a3e1` (2026-08-30), `a3f0f6c2` (2026-08-31) → kept open as
    `plan.md` K-007.** All three re-verified still true, and all three belong in `falkor-chat/docs/`
    (SERVER.md §1.7's QA-gotchas list) where every agent sees them — not hoarded in this agent's
    knowledge base, which is for environment/tooling technique rather than for what an endpoint
    expects. That path is outside `cobb`'s write remit, so K-007 carries all three in ready-to-paste
    form with the source `entryId`s recorded for a future pass's dedup grep.
    - `7f3d2a1c` — `POST /workflow-runs/{runId}/input` needs `{"input": {…}}`; the flat shape parses
      to `input={}` (no `extra="forbid"` on `SubmitWorkflowInputIn`) and 400s with a
      workflow-state-sounding error. Re-derived: `schemas.py:275-283`, `services.py:2149`.
    - `b2f6a3e1` — `config/opencode.example.json` is unusable verbatim without `OPENAI_API_KEY`.
      Re-derived the *mechanism*, not just the symptom: `modelconfig._build_providers` (line 556)
      builds a spec for **every** catalog provider eagerly, and `_build_provider_spec` (line 501)
      `_substitute`s each one's `apiKey` — so an unused provider's `{env:…}` ref still kills
      startup. K-007 routes this to a fix of the example file rather than a doc bullet: an example
      config no fresh box can run is itself the defect.
    - `a3f0f6c2` — **corrected on re-derivation, and this is the pass's main catch.** The entry
      claimed a "REST/HTTP-driven workflow run writes zero `TraceEvent`s" and prescribed building
      an in-process `trace=True` harness. `POST /workflow-runs` in fact accepts `trace: true`
      (`schemas.StartWorkflowRunIn.trace`, shipped 2026 with K-024 U3, `670474a` — two months
      *before* the entry was written) and `GET /workflow-runs/{runId}/trace` reads the events back
      black-box (`api.py:435`, added as the "AC-5 observability seam" precisely so QA need not
      reach into Cypher). The true, narrower fact is that the **chat/`@mention` trigger path** is
      hardwired untraced: `app.py:545` builds `WorkflowTrigger` with no `trace=` kwarg (default
      `False`, `trigger.py:44`) and `config.py` has no trace setting at all. K-007 carries the
      corrected form; the heavy in-process harness is needed only when the pass must exercise the
      trigger path itself. A verbatim promotion would have shipped a false absolute into the
      component's docs *and* taught every future QA pass an unnecessary workaround.
  - **No `MENTIONS` tags** — all seven are qa-engineer's own live-QA observations (its testing
    method, or facts it hit driving falkor-chat black-box); none is substantively about another
    agent's behavior.
- **Why:** `teco`-coordinated team-wide distillation pass 2, unit U4
  (`claude/docs/plans/kaizen-distillation2-coordination.md`).
- **Docs touched:** `claude/qa-engineer/qa-testing-techniques.md` (two new sections) ·
  `claude/qa-engineer/kaizen/plan.md` (K-007 opened, `Last reviewed` bumped).
- **Graph:** all 7 entries cleared from `kaizen_team` — each carried exactly one `PRODUCED` edge
  and no `MENTIONS` edge, so `otherRemaining == 0` for every one and each was cleared as a whole
  node (`DETACH DELETE`), not a bare edge resolve.
- **Plan items:** K-007 opened.

## 2026-08-25 — `kaizen_team` distillation (unit U5): 4 entries, all promoted to project docs/knowledge base, 0 discarded, 0 kept open, 0 `MENTIONS` tags
- **What:** `cobb` processed all 4 outstanding `qa-engineer` entries in the shared `kaizen_team`
  graph (agent-maintenance skill §5) — 1 legacy (`author` property, no edges) + 3 current-shape
  (`PRODUCED` edges, post-M8). Re-derived each fact against the live system before disposing, not
  just re-checked the citation.
  - **`b6f3e1a2` (legacy, 2026-08-21) → promoted to `claude/qa-engineer/qa-testing-techniques.md`**
    (new section): proving a *manual* `POST /workflow-runs/due` sweep resumed a run, not the
    automatic periodic task racing it — fire the manual call immediately after the due moment,
    read `runId` out of that call's own `resumed` list rather than the run's eventual state.
    Re-verified live against `services.py`/`app.py`: the opt-in periodic sweep task
    (`asyncio.create_task`, K-028 §3.6) and the manual endpoint still both call the same
    `Services.sweep_due_workflow_runs`, so the race is still real.
  - **`31797a17` (current, 2026-08-22) → promoted to `cypher-mcp/README.md`** (new paragraph after
    the existing "session-lifetime container" note): a running (not dead) session's MCP connection
    keeps talking to its pre-rebuild image indefinitely after `build.sh` produces a new tag — no
    version marker in any tool response reveals the mismatch. Re-verified: `docker-run.sh` only
    resolves/launches once per session start, and `grep -n version cypher-mcp/server.py` confirms
    no version string appears in any response. Distinct from the README's existing "dead process,
    not auto-reconnected" note (line ~678) — this is the *live-but-stale* case, not the *dead*
    case.
  - **`b3f2a1d4` (current, 2026-08-25) → promoted to `falkor-chat/docs/SERVER.md` §1.7
    "QA/acceptance-testing gotchas"**: `start_server.sh`'s `--reload` default watches the whole
    `falkor-chat/` tree, so any file write during a live pass (including your own
    `docs/test-plans/`/`docs/test-reports/` writes) restarts the worker and silently kills
    in-flight background daemon threads (ingestion extraction/embedding, `mcp.py`'s fire-and-forget
    thread). Re-verified: `grep -n threading.Thread` across `falkorchat/*.py` confirms the daemon
    threads exist (`mcp.py:131`, `tools.py:497`); `--reload`'s default is exactly
    `UVICORN_ARGS="${UVICORN_ARGS:---reload}"` at `start_server.sh:104`.
  - **`d7c9e2f6` (current, 2026-08-25) → promoted to the same SERVER.md §1.7 section, plus a
    3-line comment directly at `start_server.sh:104`** (the point of use): `UVICORN_ARGS=""` does
    NOT suppress `--reload` — bash `${VAR:-default}` treats an empty string the same as unset, so
    only a genuinely non-empty override (e.g. `--timeout-keep-alive 5`) works. Re-verified the
    exact line still reads `UVICORN_ARGS="${UVICORN_ARGS:---reload}"` — standard bash semantics,
    not a bug, but non-obvious enough to bite a QA pass that assumes an empty override disables the
    default.
  - **No `MENTIONS` tags** — all four are squarely qa-engineer's own testing-domain observations
    (a testing technique, a shared-tool infra quirk, two project-script gotchas), not substantively
    about another agent's behavior.
  - **No discards, no kept-open items** — every entry had a direct, concrete, still-true promotion
    target; nothing needed a `plan.md` backlog item.
- **Why:** `teco`-coordinated team-wide distillation pass, unit U5
  (`claude/docs/plans/kaizen-distillation-coordination.md`).
- **Docs touched:** `claude/qa-engineer/qa-testing-techniques.md` (new section) ·
  `cypher-mcp/README.md` (new paragraph) · `falkor-chat/docs/SERVER.md` §1.7 (two new bullets) ·
  `falkor-chat/scripts/start_server.sh` (3-line comment at the `UVICORN_ARGS` line).
- **Graph:** all 4 entries cleared from `kaizen_team` (1 legacy `DETACH DELETE`; 3 current-shape
  `PRODUCED`-edge resolutions, each the entry's last remaining edge so each cleared the whole node).
- **Plan items:** none opened — every entry resolved to a concrete promotion this pass.

## 2026-08-25 — K-005 + K-006 closed — phase-2 lead-in re-pointed, phase-3 baseline rule split into branches
- **K-005.** C5 made phase 4's report path absolute by removing *", or the component's convention"*, leaving phase 2's lead-in pointing at *"the project's naming conventions (discover them — don't impose)"* — the one dimension that is no longer negotiable at all, and the first thing a skimming agent reads. `:38`'s exception clause is m17-certified and was left untouched and unaided, as K-005 required.
- **My first fix created a second contradiction, and the gate caught it.** I re-pointed the lead-in at *"test-item structure and backlog-ID form"* — but `:39` **prescribes** the test-item structure in seven named fields and `:41` prescribes the ID form, so the lead-in now told the agent to discover and not impose the one thing the section dictates. `"naming conventions"` never collided that way; the swap moved the term onto the section's own prescription. Corrected to name exactly what `:38`'s "Detect the convention first" bullet actually inspects: **where the component keeps its docs, and how it forms backlog IDs.**
- **K-006.** Phase 3 bullet 2 was one ~60-word compound sentence carrying four rules; split into three labeled sub-bullets (**Green** / **Already red** / **Can't run here**), modelled on `tdd-engineer` step 3. +30 w.
- **The split silently dropped a rule, which is the lesson of this unit.** The original was one conditional with **two disjuncts and a shared consequent** — *"if it's already red, **or** can't run …, stop, report, propose, and ask (as a subagent, mark the items blocked and return the request to the caller)."* The parenthetical governed **both** disjuncts; after the split it landed only under **Can't run here**. So a delegated `qa-engineer` meeting a red baseline could follow the new branch correctly and still return a report with unmarked items — and `blocked` is one of this agent's four defined per-item outcomes (`:48`), with nothing else in the file supplying it for a red baseline. Restored. **A compound sentence's shared consequent is the highest-risk thing to split:** the split silently converts "applies to both" into "applies to whichever branch it lands under."
- **Verified:** `audit-team.sh` PASS; `cobb` §7 lint 2 majors + 1 minor, all fixed in-commit.

## 2026-08-24 — Prompt-waste compression, Stage C5: three cuts, one of them a staleness fix against the repo-wide filename grammar
- **What:** Unit C5 of `claude/docs/plans/prompt-waste-reduction.md` (with `tdd-engineer.md` and
  `data-scientist.md` as one commit). **2,094 → 2,071 w (−23, −1.1%).** Three edits, one pass.
- **The file's citation habit (plan finding 9 — name it before cutting): the doc-convention override
  clause and its exception — and it turned out to be a *certified keep*.** The habit-first method
  therefore produced almost no inventory here, which is itself the finding this unit contributes
  (see the plan's finding 12). The file's real residual comes from its **phase structure** instead:
  a four-phase loop deliberately restates cross-cutting rules at each phase where they fire.
- **Removed:**
  1. **(class 6)** the script filename from the destructive-ops guardrail — "(A harness `PreToolUse`
     hook — `qa-engineer/hooks/guard-destructive-ops.sh` — backstops this…)" → "(A harness
     `PreToolUse` hook backstops this…)". Implementation provenance the agent cannot act on.
     Enforcement parity survives: `agent-maintenance` §4 item 4 requires the hook be *described*,
     not named, the frontmatter remains the greppable ground truth, and `audit-team.sh` checks the
     frontmatter path and never the body. `tdd-engineer.md`, `data-scientist.md`, **and this file's
     own second hook bullet** all already describe without naming.
  2. **(class 7)** the second hook bullet's trailing "— this hook never escalates, it only ever
     skips a redundant prompt on the two paths that are always yours" → ". This hook never
     escalates." The cut clause restated the bullet's own bolded lead. Gate (b): the removed wording
     is already on record **verbatim in this file at the 2026-08-21 enforcement-parity entry**
     ("this hook only ever skips a redundant prompt, it never escalates").
  3. **(staleness, and a deliberate rule change — see below)** ", or the component's convention"
     from phase 4's test-report path.
- **On edit 3 — this was a rule change, not compression, and it was flagged as such before the
  lint.** A report filename **is** filename grammar, which root `AGENTS.md` fixes repo-wide
  (`<component>/docs/<kind>/<topic-slug>[-<role>].md`, closed role set including `-report`, family
  rule 2 binding the report's slug to the plan's) and which **this prompt already states twice** is
  not component-negotiable. The clause predates that hardening
  (`docs/reviews/doc-reference-convention.md` N2a/m17) and contradicted it from 14 lines above. Read
  as a rule diff: the rule went from "path P, or whatever the component does" to "path P" — strictly
  narrower, and the removed half was never validly exercisable. `cobb`'s re-read found **two further
  effects, both beneficial and neither anticipated**: it also resolved a second intra-file
  contradiction (the manual-verification paragraph already stated the report path as an absolute, so
  pre-edit the file disagreed with itself across 31 lines *in addition* to the phase-2/principle
  contradiction), and it aligned the prompt with root `AGENTS.md` where it had previously conflicted.
  It is a deletion, so the commit still reverts cleanly.
- **One tension it creates, logged where it belongs, not here:** the removed clause was the only
  textual license for five non-conforming filenames already sitting in
  `falkor-chat/docs/test-reports/`, while the agent is separately told to learn from the corpus. The
  prompt is now the correct side, and the case those files represent (a second run of one test plan)
  is answered by root `AGENTS.md` collision rule 5, which is auto-loaded — so no words were needed.
  Recorded in `kaizen/plan.md`'s parking lot as a corpus item for whoever next reconciles
  `falkor-chat/docs/`.
- **Gate (a) inventory — all preserved:** the four-phase loop (REASON/PLAN/EXECUTE/REPORT) with
  every bullet; the `tdd-engineer` and `analyst` boundary statements; the whole manual-verification
  paragraph including the match-the-manual's-size rule and the `analyst`-owns-the-factual-claims
  boundary; the doc-convention override **in both places, with its exception intact**; the test-plan
  and test-report structures and the `TP-NNN` ↔ report traceability contract; both "Open the
  document with the header block" instructions; the verbatim three-form `CPG:` line contract with
  its `not applicable` scoping clause; all six Principles; Workflow steps 1–5; all six Guardrails
  including both hook descriptions, the never-mutate-the-environment rule with its subagent
  fallback, and the interactive-commit grant with its full never-list and delegated-subagent
  carve-out; the Cypher capture template and call line with "(defects belong in the test report, not
  here)". Audit check-8 tokens verified present after the edits.
- **Considered and rejected — judged keeps, all upheld by the lint** (full reasoning recorded in
  `kaizen/plan.md` so no future sweep re-litigates them): the m17-certified doc-convention override
  pair; the environment-mutation rule + subagent fallback stated in both phase 3 and Guardrails (the
  strongest candidate at 22 w, and protected by `agent-maintenance` §4 check 3); "Never report a
  pass you didn't observe" vs. "never invent a passing run" (the one genuine same-moment duplicate
  in the file — kept because anti-fabrication is the last category to thin for 7 words); "Match the
  component's existing framework…" vs. "Match the project"; the enumerated destructive shapes in the
  hook parenthetical; and "(discover them — `pytest` + the `server/tests/` layout in falkor-chat)"
  — plan finding 10 does **not** fire on it (no standing self-refresh instruction, no rot history,
  and this agent is project-scoped, not user-scoped; `cobb` re-verified the fact is current).
- **Residual after this unit: 40 w, all class-7 keeps; class-6 = 0 w.** `cobb`'s measurement — the
  first file in this plan to land **above** the 22–34 w floor band, and the cause is structural
  rather than residue (see the plan's finding 12). Two accuracy nits noted-not-fixed, in
  `kaizen/plan.md`.
- **Verified:** gates (a)–(e) green. `./claude/scripts/audit-team.sh` **PASS**. `cobb` §7 lint:
  **0 blockers, 0 majors, 0 findings introduced by the edits** (2 pre-existing minors → K-005/K-006,
  2 nits recorded). Orphan-phrase grep across the repo clean.
- **Plan items:** **K-005 and K-006 opened.** Neither fixed here — one is a rule change, the other a
  restructure; bundling either would make this commit non-revertible as a pure waste-reduction change.

## 2026-08-23 — Prompt-waste Stage B wave 2: three boilerplate blocks compressed to pilot shapes
- **What:** CPG-freshness clause, interactive-commit-grant bullet, and learning-capture intro/tail compressed to the pilot-validated wordings in `architect.md`/`coder.md` (`claude/docs/plans/prompt-waste-reduction.md` v4, §3 doctrine + Stage B), including wave 2's uniform freshness form ("when a `teco`-issued brief states the graph's freshness, take it as given").
- **Removed (class 5/6, already on record):** the grant's "same as before. Stakeholder decision, 2026-08-21 — see `kaizen/history.md`" — this file's 2026-08-21 grant entry; the tail's inbox-replacement sentence + ", exactly like the old inbox was" — this file's 2026-08-21 inbox-deletion entry; the freshness clause's "(2026-08-19)" date and "without re-deriving staleness yourself" restatement — this file's 2026-08-19 freshness-centralization entry; the intro's ":Agent node it's `PRODUCED`-linked to" mechanics restatement (mechanics live in the Cypher template below); the grant parenthetical's "— not spawned via `Agent`/`Task` as an isolated delegate" (moved into the carve-out sentence).
- **Gate (a) inventory — all preserved:** grant scope and objects (test plan/report or authored test file, explicit path), full never-list, delegated-subagent carve-out + audit check-8 tokens, freshness rule both branches, per-agent variation "(defects belong in the test report, not here)", Cypher template + call line verbatim, "raw capture: `cobb` promotes; never edit your own definition".
- **Verified:** `audit-team.sh` PASS; cobb §7 lint pass.

## 2026-08-21 — Interactive-mode commit grant added (team-wide stakeholder decision)
- **What:** New Guardrails bullet: when running interactively (`claude --agent qa-engineer`, a
  human present turn-by-turn — not a delegated subagent), may `git add`/`git commit` its own
  verified deliverable(s) from the session (the test plan/report, or an authored test file), by
  explicit path, never bulk-staged/pushed/reset/rebased/amended; the grant does not apply when
  spawned as a delegated subagent.
- **Why:** Direct stakeholder ruling, 2026-08-21, after `tico` hit exactly this gap closing out a
  Mode-3 verification pass (its own commissioned artifacts left uncommitted, since only
  `tico`/`teco` had any commit authority). Rather than pin the fix to those two, the stakeholder
  ruled the exception should reach every agent, gated by invocation mode, not identity — full
  rationale, the `claude/AGENTS.md` rewrite, and the `audit-team.sh` check-8 redesign in
  `claude/cobb/kaizen/history.md`, 2026-08-21 entry.
- **Verified:** `bash claude/scripts/audit-team.sh` — clean, all 13 agents pass check 8.
- **Plan items:** none opened — direct implementation of an explicit stakeholder decision.

## 2026-08-21 — `CPG:` line gained a `not applicable` vs. `considered, not relevant` disambiguation (C-408)

- **What:** `cobb` added one clause to this agent's `CPG:` evidence-trail sentence (§ "Summary"): `not applicable` is now explicitly scoped to a task with no code-level component at all, distinct from `considered, not relevant` (a code-level task in a component that simply has no loaded CPG). See `claude/cobb/kaizen/history.md`'s matching 2026-08-21 entry for the full reasoning and the defect this closes (`docs/BACKLOG.md` C-408, DEF-4).
- **Why / Verified / Plan items:** see the master entry above.

## 2026-08-21 — `kaizen/inbox.md` deleted (content already fully captured elsewhere)

- **What:** `cobb` deleted this agent's frozen `kaizen/inbox.md` (git history retains it in full, unaltered) as part of a team-wide cleanup of all 12 agents' frozen inboxes.
- **Why:** user-directed — "no point keeping [it] since it's already git history." Verified lossless first: `kaizen_team` (the shared graph every agent's raw capture routes through since 2026-08-20) was confirmed completely empty before any deletion — every entry any agent ever wrote there (including this agent's own distillation, immediately below) has already been distilled and cleared — and this file's own pre-migration content was already imported into the graph system verbatim back on 2026-08-20 (see that date's entry). Full rationale and verification method: `claude/cobb/kaizen/history.md`, 2026-08-21 entry.
- **Verified:** see `cobb`'s entry (cross-agent verification, not repeated per file).
- **Plan items:** none opened — pure cleanup, no behavior change.

## 2026-08-21 — `kaizen_team` distillation: 10 entries — 7 promoted, 2 discarded as already-covered/self-flagged, 1 discovered a stale doc claim and fixed it
- **What:** `cobb` processed all 10 `author:'qa-engineer'` entries in the shared `kaizen_team`
  graph (agent-maintenance skill §5). Verified each against the live system before disposing;
  fields were read via single-column `substring()` paging per entry `a1b2c3d4`'s own finding
  (below) rather than a multi-column table read, to avoid the corruption it describes.
  - **Promoted (5) → new sections in `claude/qa-engineer/qa-testing-techniques.md`:**
    - `1cb831d4` — a twice-verified prompt-compliance gate (plan + diff, both `analyst`, zero
      findings) still failed 3 different ways across 3 live dispatches (`cpg-agent-adoption` M4
      U6, DEF-1/2/3); static gates on prompt wording are necessary, never sufficient, when
      acceptance criteria are prompt-compliance claims — budget live-dispatch sampling as its own
      test layer. Folded `fe00857c` into the same section (a "confirm N defects closed" re-pass
      surfaced a 4th, previously-masked defect — read full output, not just the targeted clause).
    - `3f55c37b` — a `pytest -m live` suite with ~50 sequential local-LLM calls ran 175.92s, past
      Bash's 120s foreground default; expect it and use `run_in_background`/`Monitor` proactively.
    - `1fd61032` — `claude mcp list`/`claude mcp get <name>` via `Bash` is a fresh CLI process,
      independent of the session's own (possibly stale) MCP-client binding — verifies a rename/
      reconfig without a session restart.
    - `c92f6a18` — a first-attempt `mcp__cypher__query` write blocked by Auto-Mode's classifier,
      with an identical retry succeeding immediately, is a harness false start, not a defect
      signal by itself — retry once before concluding the write path is broken.
    - `a1b2c3d4` — cross-referenced (full writeup landed in `cypher-mcp/README.md`, next bullet).
  - **Promoted (2) → project docs (facts about the shared MCP tool, not qa-engineer-private):**
    - `a1b2c3d4` → `cypher-mcp/README.md` "Result format and truncation": a multi-column chunking
      query with 2+ long-string columns can render corrupted/duplicated text in the chat
      transcript even though `format_result()` is a plain deterministic join and the underlying
      data is fine (verified via `size()`/`substring()` on the raw field) — page long fields one
      `substring()` per query, single `RETURN` column, never several long chunks in one row.
    - `75167f4d` → `skills/cpg-analysis/references/freshness.md` Limits section: a `.git`-less
      scratch-copy build isn't necessarily stuck on raw-age-only — a dispatch that independently
      confirms the real repo-relative source path from task context can still validly run the
      stronger `git log` check; flagged the adjacent trap (the marker's literal `sourcePath` run
      through `git log` silently returns a spurious "zero commits" instead of erroring).
  - **Verified live and found *more* than it originally claimed — `13d8e8eb`:** re-tested with a
    real `CREATE`/`DETACH DELETE` round trip against `kaizen_team` (2026-08-21). The entry's claim
    (write-result counters render as floats, e.g. `nodes_created=1.0`) still holds — **and** it
    directly contradicted `cypher-mcp/README.md`'s own text, which claimed (with a specific,
    plausible-sounding citation to the pinned client's source) these render as plain `int`s. Fixed
    the README to state the live-verified behavior and note the contradiction, rather than
    promoting the entry into a knowledge base that would have sat beside an already-wrong doc.
  - **Discarded (2):**
    - `cda51378` — self-flagged in its own `fact` field as a Q1 acceptance-check test entry, "not
      a durable team learning, safe to skip in distillation."
    - `b7a1e4d2` — the curator-clear space-requirement fact it reports is already documented in
      `cypher-mcp/README.md`'s "Writing through this tool" section (per the entry's own evidence,
      the README was fixed in the same pass that produced this entry) — promoting again would
      duplicate, not add.
  - **Docs touched:** `claude/qa-engineer/qa-testing-techniques.md` (5 new sections) ·
    `cypher-mcp/README.md` (write-result float correction + multi-column rendering caution) ·
    `skills/cpg-analysis/references/freshness.md` (Limits section addition).
- **Why:** User-requested distillation pass ("let's work on qa-engineer's inbox").
- **Plan items:** none opened — every actionable entry had a direct, concrete promotion target;
  nothing here needed to wait as a `plan.md` backlog item.

## 2026-08-21 — Enforcement-parity fix: Guardrails now describes the new doc-write guard (team certification, §4 judgment half)

- **What:** The `guard-qa-doc-writes.sh` hook below (same 2026-08-21 rollout) shipped without a
  matching Guardrails line — the destructive-ops hook was already documented, but the *second*
  hook (added the same day) was silent machinery from this file's own perspective. Added one new
  Guardrails bullet describing it accurately: `docs/test-plans/*`/`docs/test-reports/*` writes are
  auto-approved (no prompt), everything else falls through unmediated to the ambient permission
  flow — this hook only ever skips a redundant prompt, it never escalates.
- **Why:** Caught during a user-requested full team-coherence certification
  (`claude/cobb/kaizen/history.md`, 2026-08-21 certificate entry) — enforcement parity is one of
  §4's five judgment-checklist items. Same root cause, same day, as the matching fixes on
  `tdd-engineer.md` and `cobb.md` (both hooks landed without their prompts being updated).
- **Verified:** `bash claude/scripts/audit-team.sh` clean (113 PASS / 2 pre-existing, unrelated
  FAILs, unchanged by this fix).
- **Plan items:** none opened — direct fix from a live certification finding.

## 2026-08-21 — Added a `Write|Edit` doc-write guard for test-plans/test-reports (agent-permission-friction FR-3)

- **What:** `qa-engineer` previously had no `Write`/`Edit` guard at all — only its pre-existing
  `Bash`-scoped destructive-ops guard. Added `claude/qa-engineer/hooks/guard-qa-doc-writes.sh`, a
  second `PreToolUse` hook (frontmatter now carries two matcher entries under one `hooks:` block,
  same pattern `security-expert` already uses) over the shared `claude/scripts/guard-doc-writes.sh`
  core, allowlisting `docs/test-plans/*`/`docs/test-reports/*` (component-relative variants too,
  each doubled for an absolute `file_path`). Deliberately uses the core's new `on_mismatch="pass"`
  mode, **not** the default `ask`: qa-engineer's remit is its two doc kinds *plus* whatever
  source/test files phase-3 execution needs, so a non-matching write (e.g. an authored test file)
  falls through to the ambient permission flow exactly as before instead of newly escalating —
  verified this is load-bearing via mutation test (temporarily dropped the `pass` arg, confirmed a
  test-file write started wrongly escalating, then restored and reconfirmed silent pass-through).
- **Why:** Requirements doc `claude/docs/requirements/agent-permission-friction.md` (FR-3,
  instance 4): a manual confirmation was firing on `qa-engineer` writing its own versioned test
  plan/report, squarely in-remit. Same root cause as cobb's FR-1 entry above/below (see design doc
  `claude/docs/plans/agent-permission-friction.md` §1, `analyst`-reviewed, verdict approve) — an
  explicit hook `"allow"` is the mechanism that actually suppresses the prompt.
- **Plan items:** —

## 2026-08-20 — Learnings capture migrated to a working-memory graph (`kaizen_qa-engineer`), mirroring `graph-dba`
- **What:** The "Learning capture" closing-protocol section now writes a `:KaizenEntry` node
  directly into `kaizen_qa-engineer` (FalkorDB, via `mcp__cypher__query`) instead of appending to
  `kaizen/inbox.md`. `kaizen/inbox.md` is now a frozen historical snapshot — its 6 pre-existing
  entries were parsed out programmatically and imported into the graph verbatim (entryId
  assigned, `author: 'qa-engineer'`), preserving every field; its own header explains the freeze
  and gives the live-read query. The "defects belong in the test report, not here" distinction
  was kept.
- **Why:** User-directed team-wide redesign ("I will migrate all agents to write their learnings
  to the graph like graph-dba"), reversing yesterday's file-based Learning-capture dedup (entry
  below) — the user determined the whole team should follow `graph-dba`'s existing graph-based
  capture pattern instead of the file-based inbox convention.
- **Plan items:** —

## 2026-08-19 — Learning-capture paragraph de-duplicated against the inbox's own header
- **What:** Trimmed the "Learning capture" paragraph: dropped "(fact, evidence, suggested home; format in the file header)" and "The inbox is raw capture — the team maintainer verifies and promotes entries into prompts, knowledge bases, or project docs" — both already stated verbatim in `kaizen/inbox.md`'s own header template (agent-maintenance skill §5), which the agent necessarily opens to append. Kept: the discipline-specific fact-kind clause, the inbox path, "skip task-specific details (defects belong in the test report, not here)," and "never edit your own agent definition" (no write-guard clause — qa-engineer has no doc-scoped write guard). Behavior unchanged.
- **Why:** User-directed prompt-verbosity reduction, item 1 of the parked diagnosis (`cobb/kaizen/plan.md`) — the mechanics were literally duplicated (prompt + inbox header say the same thing), not just similar boilerplate; pointing at the file's own header removes the duplication without losing information, since the agent reads that file to act anyway.
- **Plan items:** —

## 2026-08-19 — Freshness-check clause removed (centralized on teco)
- **What:** Dropped the CPG freshness-check paragraph from the CPG-orientation step — still checks whether a relevant CPG exists and uses it via `cpg-analysis`, but no longer queries the `:CpgBuildInfo` freshness marker itself. That responsibility is now `teco`'s alone (`docs/plans/cpg-agent-adoption2.md`, extending the archived `cpg-agent-adoption.md`); running standalone (no `teco`-issued brief), staleness is simply not checked.
- **Why:** User-directed prompt-verbosity reduction: the freshness paragraph was ~130 words, byte-identical across six agent files. Stakeholder chose full centralization over a per-agent dedup, accepting the standalone-run capability loss.
- **Plan items:** —

## 2026-08-16 — U7 fix round: freshness-check sequencing hardened, `CPG:` line anchored (DEF-1/DEF-2/DEF-3)
- **What:** Two wording tightenings per `docs/plans/cpg-agent-adoption-coordination.md` unit U7,
  following this agent's own U6 live-dispatch acceptance pass
  (`docs/test-reports/cpg-agent-adoption-report.md`), applied here to `qa-engineer`'s own wiring
  by `cobb` as U7's fix. (1) The freshness-check sentence now reads "query the freshness check …
  in that same tool call/step, before deciding whether the result needs further
  cross-verification — this is not a separate, optional judgment call" (previously "also run the
  freshness check … as part of that same step") — closes DEF-2 (`architect` reasoned its way past
  the check with a grep/CPG-agreement substitute that doesn't rule out "stale but coincidentally
  consistent"). (2) The `CPG:` line instruction now reads "written verbatim and required in all
  three cases including when the CPG isn't relevant — not paraphrased, not dropped" — closes
  DEF-1 (`coder`, loose prose instead of the literal line) and DEF-3 (`tdd-engineer`, dropped
  entirely on the not-relevant branch). `qa-engineer` itself was not one of the three live-tested
  dispatches in U6, but carries the same near-verbatim wiring pattern, so the fix is applied
  identically here rather than assumed unnecessary — the report explicitly flags that untested
  agents' compliance shouldn't be assumed by extension.
- **Why:** U6's acceptance pass found the M4 wiring (U4b/U4b-2) was correctly worded but didn't
  survive contact with a real dispatched agent's own judgment calls — all three live-tested
  dispatches failed a different way (format, skip, silence). Design intent
  (`docs/plans/cpg-agent-adoption.md` §2.3, §3) unchanged: still agent judgment on staleness
  threshold, still no self-triggered rebuild, still a suggestion not a hard rule about *when*
  something counts as stale — only the sequencing and the anchoring got tightened.
- **Plan items:** none new; closes U7.
- **Same-day addendum (U8 diff-gate follow-up):** `analyst`'s U8 diff gate
  (`docs/reviews/cpg-agent-adoption.md`, Pass 3 — approve with suggestions, zero blockers)
  flagged two minors and a nit against this same freshness sentence: (a) `frontend-engineer.md`
  was missing the "tool call/" qualifier the other five files carried, undercutting the U7
  ledger row's and commit message's "identically" claim; (b) the trailing "this is not a
  separate, optional judgment call" had an ambiguous pronoun referent — a literal reading could
  bind "this" to the cross-verification *decision* rather than the freshness *query itself*,
  exactly the room DEF-2's `architect` dispatch used to reason past a softer version of this
  sentence; (c) nit — "query the freshness check" mismatched a reference-doc noun with a query
  verb, when the actual queried object is the `:CpgBuildInfo` marker (the report's own
  recommendation said "marker"). Fixed all three: the sentence now reads "…query the freshness
  marker (per `skills/cpg-analysis/references/freshness.md`) in that same tool call/step, before
  you decide whether the CPG's answer needs further cross-verification — running the freshness
  check itself is not optional, and skipping it in favor of a substitute check (e.g. grep
  agreement) doesn't satisfy this." — byte-identical across all six files now. The `CPG:`-line
  wording from the original U7 pass was untouched (U8 raised no finding against it).

## 2026-08-16 — M4 cpg-agent-adoption: discovery wording defaulted, freshness-check bundled, evidence-trail line added
- **What:** Three edits per `docs/plans/cpg-agent-adoption.md` §2.4/§3 (U4b). (1) Frontmatter
  `description` reworded from "With a loaded Joern CPG, uses the `cpg-analysis` skill for
  test-gap analysis (production code no test reaches)" to "Checks whether a relevant CPG exists
  as part of its normal orientation and, when one does, uses the `cpg-analysis` skill for
  test-gap analysis (production code no test reaches)" — conditional → default-orientation
  framing. (2) Phase 1 REASON's "Read the sources of truth" bullet gained a sentence: check
  whether a relevant CPG exists for the code under test (first guess `cpg_<component>`, per
  `skills/cpg-analysis/SKILL.md` §1) — useful here for test-gap analysis specifically — and when
  one is found and used, also run the freshness check
  (`skills/cpg-analysis/references/freshness.md`) as part of the same step, noting what it says
  in the report and surfacing a refresh suggestion — not a silent rebuild — if it looks stale.
  (3) The test report's "Summary" section gained the one-line `CPG:` evidence-trail convention
  (`CPG: used <graph> — <clause>` / `CPG: considered, not relevant — <clause>` / `CPG: not
  applicable — <clause>`).
- **Why:** M4 (`cpg-agent-adoption`) widens CPG discovery from a conditional check to a default
  orientation step across the three already-wired consumers (`analyst`, `architect`,
  `qa-engineer`), bundles the freshness recipe into that same step (FR-6's surfacing half), and
  adds a spot-checkable `CPG:` evidence trail (AC-2). Per `docs/plans/cpg-agent-adoption.md`
  §2.1-2.3, §3, §6 step 2.
- **Plan items:** none.

## 2026-08-11 — Inbox distillation: 15 entries — new `qa-testing-techniques.md` knowledge base (3 entries), 2 to falkor-chat/AGENTS.md, 5 to falkor-chat/DESIGN.md §14.7, 4 folded into graph-dba/cpg-analysis work already in flight, 1 discarded as already covered elsewhere

- **What:** `cobb` processed all 15 entries in `qa-engineer/kaizen/inbox.md` (§5).
- **Promoted:**
  - New on-demand knowledge base `claude/qa-engineer/qa-testing-techniques.md` (pointed to from
    `qa-engineer.md`'s opening section): the WSL2-no-native-browser-automation / Windows Chrome +
    raw CDP fallback, `tmux` for driving a genuinely interactive TUI, and "doctor"/health-check
    subcommands not being guaranteed read-only.
  - `falkor-chat/AGENTS.md`: the `ENABLE_AGENT`/`WORKFLOW_ENABLED` flag-dependency trap, and the
    `pytest -m live` vs. default-run `reference`-wipe marker distinction.
  - `falkor-chat/docs/DESIGN.md` §14.7: **five** new "QA/acceptance-testing gotchas" bullets — a
    `verify_workflows.sh` `reference`-MISSING FAIL not blocking live execution, a `waitsForHuman`
    run resuming on *any* next thread message (not just an `@mention`), `/input`'s response not
    carrying its own failure's `error` reason, **MCP `send_message` never scheduling the
    responder/workflow trigger (only the REST route does)**, and `ModelGateway` requiring an
    explicit `baseURL` with no implicit per-package default. (A prior version of this entry said
    "four" and left the MCP one unnamed — caught by `analyst`'s review, M-1/m-3 in
    `docs/reviews/kaizen-distillation-2026-08.md`.) The MCP `send_message` asymmetry is a product
    gap, not just a testing gotcha — it is already tracked as **K-041** in
    `falkor-chat/docs/BACKLOG.md:1242`, delivered 2026-08-01, so no new backlog item was filed.
  - The `RESULTSET_SIZE` silent-cap finding (this entry corroborated `graph-dba`'s independent
    capture of the same mechanism) and the `METHOD.CODE`-is-narrow / `redis-cli --no-raw` flat-
    stream-parsing / boolean-quoting-not-casing entries (3 more) → folded into `skills/cpg-analysis/
    SKILL.md` and `cypher-mcp/README.md` as part of the same edit that processed `graph-dba`'s
    matching entries (see that agent's 2026-08-11 history entry for the full list).
- **Discarded — already covered elsewhere (1):** the Bash-tool backgrounding entry
  ("`cmd &` backgrounded manually inside a Bash call can stall the tool for its full timeout, and
  its `cd` doesn't persist to the next call") — already landed in
  `skills/agent-standards/claude-code.md`. Missed in the first pass of this entry; added here on
  `analyst`'s review (M-1).
- **Skipped (folded into the KB instead, not a project-doc target):** the `kiro-cli doctor`
  mutation note's suggested project-doc target (`kiro/docs/plans/kiro-demo-agent.md` §2.3) is now
  `Status: archived` — per the repo's doc convention, an archived document is immutable except for
  header-pointer metadata, so this fact was captured only in the new `qa-testing-techniques.md`
  knowledge base instead.
- **Verified:** `bash claude/scripts/audit-team.sh` clean.
- **Docs touched:** `claude/qa-engineer/{qa-engineer.md,qa-testing-techniques.md,
  kaizen/{history,inbox}.md}` · `falkor-chat/AGENTS.md` · `falkor-chat/docs/DESIGN.md`.

## 2026-07-29 — New verification target: a tico-authored user manual's walkthroughs
- **What:** `tico` gained a new doc kind, user manuals (`<component>/docs/manuals/<slug>.md`), and the team certification pass flagged manuals as the one doc kind with no independent-review gate. User decision: split the review — `qa-engineer` drives the running app through the manual's walkthroughs (the behavioral half), `analyst` checks the rest. Added a short section after the intro paragraph: the manual's own walkthroughs *are* the spec, each step is a test item, scale the test plan/report to the manual's size (not full feature-QA ceremony), same topic slug as the manual. Explicitly excludes the manual's factual/architectural claims — `analyst`'s half, don't duplicate. Frontmatter `description` updated to name the new target and the analyst/qa-engineer split.
- **Why:** user ruling following the 2026-07-29 team certification's open observation (logged in `cobb/kaizen/plan.md`, now resolved). Routed through `teco`'s existing "independent review" default (its own kaizen carries the matching entry).
- **Plan items:** none — no prior plan item covered this; not adding one since it's already implemented.

## 2026-07-27 — Unpinned from `model: opus` (team-wide)
- **What:** Removed the `model: opus` frontmatter line. The field is now absent, so the agent runs on Claude Code's default — `model` **defaults to `inherit`** (re-verified 2026-07-27 against `code.claude.com/docs/en/sub-agents`), i.e. the model the session/system default selects. No other frontmatter or body change.
- **Why:** User no longer wants the team locked to Opus. Model choice belongs at the session level (one decision, changeable with `/model`), not duplicated across 13 frontmatter files where it silently overrides whatever the user picked.
- **Plan items:** —

## 2026-07-27 — Doc convention: `archive/` move rule dropped, filename grammar made non-negotiable, header block required (step 1 of `docs/plans/doc-reference-convention.md`)
- **What:** Four prompt edits. (1) The PLAN phase's "detect the convention first" bullet lost its `docs/archive/<same-subdir>/` sentence — under D4 a frozen document no longer moves, it gets `Status: archived` in its own header — and lost the `/milestone` half of *"named for the feature/milestone under test"*, which licensed exactly the `m<n>-` filename prefix the new grammar prohibits. (2) That bullet's *"if a component uses a different convention, follow that"* escape, and the same escape in the **Match the project** principle 26 lines below, are now subordinated: the filename grammar is repo-wide (root `AGENTS.md`) and **not component-negotiable**. (3) The test-plan and test-report structures each gained the canonical line *"Open the document with the header block from root `AGENTS.md`."* — a pointer, not an inlined template, because root `AGENTS.md` is already in every agent's context via the root `CLAUDE.md` `@AGENTS.md` import.
- **Why:** `docs/plans/doc-reference-convention.md` v1.4 §12 step 1 (decisions D1/D4/D6, two analyst review rounds plus a spot-check). Both `AGENTS.md` files flip in the same change: leaving the prompt's *"never into `archive/`"* against a rule with no `archive/` destination is the contradiction the step exists to prevent. `claude/README.md` row 16 re-checked — it cites write paths, not the archive rule, so no catalog edit was needed.
- **Plan items:** none opened or closed; K-002's 2026-07-11 closure note is annotated in `plan.md` because the convention it recorded has been superseded.

## 2026-07-25 — CPG read path moves to `mcp__cypher__query`; catalog row updated (M3 / C-304)
- **What:** `claude/README.md` row 16 now records that the `cpg-analysis` test-gap work queries the graph through the **`mcp__cypher__query`** MCP tool, and that this agent inherits the tool automatically because it declares no `tools:` allowlist. **No frontmatter change** — deliberately: adding an allowlist here to "declare" the MCP tool would newly restrict every other tool the agent inherits.
- **Why:** M3 replaces the CPG read path with a single MCP tool (`docs/plans/cpg-query-access.md` S5). Recording the *reason* this agent needed no edit, while `analyst` and `architect` did, is the point of the entry — the asymmetry is a property of their allowlists, not of their capabilities. `redis-cli GRAPH.QUERY` remains the documented fallback and is the only path under OpenCode/Kiro.
- **Plan items:** none.

## 2026-07-24 — Description slimmed further (second team-wide token-cost pass)
- **What:** Frontmatter `description` compressed 798 → 663 chars (-16%): tightened phrasing, dropped restated detail, kept every routing/boundary clause. `claude/scripts/audit-team.sh` boundary-pair symmetry (qa-engineer↔analyst, qa-engineer↔tdd-engineer) re-verified green. No body/catalog change.
- **Why:** All 13 agents' descriptions are auto-injected into every session and subagent spawn; the roster grew to 13 (graph-dba, joern added) since the first pass on 2026-07-11, and per-agent `/context` output showed room to cut further. User-requested via a `/context` token audit.
- **Plan items:** none.

## 2026-07-24 — Frontmatter: `permissionMode: acceptEdits`
- **What:** Added `permissionMode: acceptEdits` to the frontmatter, matching the same-day change to `coder`/`tdd-engineer`/`frontend-engineer`/`architect`. File-edit/write approvals are session-scoped in Claude Code (unlike Bash approvals, which persist permanently per repo+command), so users otherwise have to re-grant write permission every session even with a global `Edit`/`Write` allow rule in `~/.claude/settings.json`.
- **Why:** Verified against current Claude Code docs (`hooks-guide.md` "Hooks and permission modes") that this doesn't weaken `qa-engineer`'s own guard: its `guard-destructive-ops.sh` hook matches Bash command patterns (`GRAPH.DELETE`, `FLUSHALL`/`FLUSHDB`, volume wipes, `docker rm -f`), unrelated to `acceptEdits` (which only covers Edit/Write and common filesystem commands) — and `PreToolUse` hooks fire before any permission-mode check regardless, so a hook `"ask"` decision would survive even if the two overlapped.
- **Plan items:** none.

## 2026-07-19 — CPG test-gap capability wired into the routing description (M2 / C-207)
- **What:** Frontmatter `description` gained one clause: for test-gap analysis over a loaded Joern CPG in FalkorDB, the qa-engineer uses the `cpg-analysis` skill (graph-dba-owned) to find production code no test structurally reaches. `claude/README.md` catalog entry updated to match. No body change (skill is progressively disclosed).
- **Why:** M2 delivered the `cpg-analysis` skill; `qa-engineer` is the named consumer of the test-gap recipe (FR-13, structural reachability — not runtime coverage). C-207 makes the routing contract advertise it. Wired by cobb as part of Gate-2b (skill passed the standards vet).
- **Plan items:** none.

## 2026-07-12 — Learning-capture loop: kaizen inbox + closing protocol
- **What:** Added `kaizen/inbox.md` (append-only learnings inbox, seeded empty) and a "Learning capture" closing-protocol section to the prompt: durable, non-obvious environment facts discovered during runs are appended as dated, evidence-backed inbox entries; the agent never promotes its own entries.
- **Why:** Team-wide self-improvement loop (agent-maintenance skill §5, added the same day): capture is cheap and unreviewed during runs, promotion is curated — cobb periodically verifies each entry and routes it to the prompt, an on-demand knowledge base, or project docs. Requested by the user.
- **Plan items:** none.

## 2026-07-11 — Destructive-ops guard + tdd-engineer boundary in description (certification fixes)
- **What:** (1) Frontmatter now wires a `PreToolUse` Bash guard — `qa-engineer/hooks/guard-destructive-ops.sh`, a thin wrapper over the new shared core `scripts/guard-destructive-ops.sh` — escalating `GRAPH.DELETE`/`FLUSHALL`/`FLUSHDB`/volume wipes/container force-removal to human approval; the "never mutate the environment" guardrail now names it as the harness backstop (enforcement parity). (2) The `description` now routes unit-level test-first implementation to `tdd-engineer` (the boundary was previously stated only in the body and on qa's side of the pair); `tdd-engineer:qa-engineer` added to `audit-team.sh` `BOUNDARY_PAIRS`. Catalog row updated.
- **Why:** Team-coherence certification (2026-07-11): the agent drives running apps against the shared live FalkorDB with unrestricted Bash, but its no-mutation rule was prompt-only hope while devops had the harness gate; and the qa↔tdd altitude boundary was asymmetric at the description (routing-contract) level.
- **Plan items:** implements cobb K-011 on this agent's side.

## 2026-07-11 — Module docs convention updated (kaizen→BACKLOG, archive/ rule)
- **What:** The PLAN phase's "detect the convention first" bullet now cites backlog IDs from `docs/BACKLOG.md` (modules no longer have `kaizen/plan.md`) and adds the `docs/archive/<same-subdir>/` rule: completed-milestone docs are frozen there — new test plans/reports go to the active `docs/test-plans/`/`docs/test-reports/` dirs, never into `archive/`. This closes K-002's intent from the other side: the convention is now defined once in the root `AGENTS.md` (module documentation convention) rather than only inferred.
- **Why:** Repo-wide docs unification (2026-07-11, see `falkor-chat/docs/HISTORY.md`): module-level `kaizen/{plan,history}.md` retired into `docs/{BACKLOG,HISTORY}.md` + `docs/archive/`. Agent-folder kaizen pairs (this file) are unchanged.
- **Plan items:** K-002 effectively resolved by the root-`AGENTS.md` convention + `falkor-chat/AGENTS.md` key-docs rows.

## 2026-07-11 — Description slimmed (team-wide token-cost pass)
- **What:** Frontmatter `description` compressed from 844 to 575 chars: capability lists tightened, reciprocal boundary prose reduced to short route-away clauses that still name the counterpart agents (audit check 6 boundary symmetry preserved — full pass green), and "how I work" detail dropped from the description since the prompt body already carries it. Routing semantics unchanged; no body/catalog changes needed.
- **Why:** All 12 agents' descriptions are auto-injected into every session and into every subagent spawn that carries the `Agent` tool; team-wide they cost 12,609 chars (~3.1K tokens) per injection. The pass cut them to 7,036 chars (~44%), saving ≈1,400 tokens per session/spawn with the same routing contract.
- **Plan items:** none.

## 2026-07-09 — analyst boundary clause (description + intro)
- **What:** Frontmatter `description` and the intro's deferral paragraph now route *static* judgment — reviewing a plan, diff, or module by reading and reasoning, without executing the system — to `analyst`, mirroring analyst's new clause routing new black-box/acceptance execution here. The pair is mechanically enforced by `claude/scripts/audit-team.sh` check 6 (boundary-pair description symmetry). Catalogs synced (`claude/AGENTS.md`, `claude/README.md`, root `AGENTS.md`).
- **Why:** Description-symmetry sweep after teco's roster→routing-table restructure (same day): qa-engineer named tdd-engineer but not analyst, leaving the static-review vs. executed-verification boundary invisible to routers.
- **Plan items:** none.

## 2026-07-09 — Subagent-awareness lines (teco interface review)
- **What:** Three clauses added during the teco interface review: workflow step 1's "ask one sharp question", the EXECUTE-phase "ask before installing or mutating the environment" bullet, and the never-mutate-the-environment guardrail now all say what to do when running as a subagent (e.g. delegated by teco) — return the sharp question / approval request as the result (marking affected items blocked) instead of trying to ask mid-run, which subagents can't do. Catalog entry (`claude/AGENTS.md`) updated. In the same change, **teco itself gained the K-003 loop**: its roster now includes qa-engineer (with the `docs/test-plans/` / `docs/test-reports/` path-handoff conventions), its pipeline ends in a QA pass when warranted, and its integrate-&-verify step encodes defect → re-brief implementer with the report path → re-run failed items.
- **Why:** The agent's "ask" phrasing assumed an interactive session; under teco delegation that would stall or misfire. The teco-side change closes the orchestration half K-003 anticipated.
- **Plan items:** K-003's teco side is now in teco's prompt; K-003 stays open pending a live orchestrated defect→fix→re-run cycle.

## 2026-07-01 — true delegated run confirmed (auto-routing works)
- **What:** after the session reloaded its subagent registry, invoked `qa-engineer` for real via the `Agent`/Task tool (`subagent_type: qa-engineer`) on a focused follow-up pass against falkor-chat M1 (residual gaps: room-wide `read_messages`, DEF-1 regression). The subagent ran its own playbook end-to-end and **appended** to the existing plan + report (didn't overwrite): TP-026 + TP-027 both PASS, baseline 57/57, DEF-1 still reproduces.
- **Why:** close the loop on the K-004 registry-reload gotcha — prove the agent is routable and behaves correctly under genuine delegation, not just as a cobb proxy.
- **Result:** ✅ auto-routing works; the agent honored the self-contained brief (subagents don't share context), respected the append-don't-overwrite instruction, obeyed the environment pre-authorization, started/stopped the server itself, and left the environment clean. Confirms the K-004 gotcha is purely a session-start registry-load timing issue.
- **Docs touched:** falkor-chat test-plan + report (appended by the subagent).

## 2026-07-01 — first spin (proxy-run) against falkor-chat M1
- **What:** exercised the agent's four-phase playbook end-to-end on the falkor-chat M1 server (REST + MCP). Produced `falkor-chat/docs/archive/test-plans/m1-chat-mcp.md` and `.../test-reports/m1-chat-mcp-report.md`. Result: 22/22 functional+contract items passed on a 57/57 baseline; found DEF-1 (MCP endpoint 405s at `/mcp`, only `/mcp/` works — README/DESIGN mismatch).
- **Why:** validate the new agent's methodology yields a usable strategy → plan → execute → report cycle.
- **Run mode:** **proxy** — run by cobb following the qa-engineer prompt, NOT via Task delegation. Reason: Claude Code loads the subagent registry at **session start**, so the freshly-symlinked `qa-engineer` was not yet routable in the session that created it (`Agent(subagent_type='qa-engineer')` → "agent type not found"). Expected behavior; a new session picks it up.
- **Playbook validation (what worked):** the "verify before asserting" rule caught a wrong hypothesis (assumed `ServiceError`→500 because `api.py` lacks handlers; actually `app.py` maps them 404/400). Evidence-over-assertion produced a clean, reproducible defect. Doc-convention detection (`docs/test-plans/` + `docs/test-reports/`, kebab per feature) worked. Environment-approval guardrail behaved (needed cobb's explicit pre-authorization to touch the shared DB).
- **Docs touched:** falkor-chat test-plan + report (new); `falkor-chat/docs/HISTORY.md` note.
- **Plan items:** validated K-001 need (templates would have sped the plan/report authoring); added K-004 (first-run smoke-eval + document the registry-reload gotcha in the agent README/testing notes).

## 2026-07-01 — created
- **What:** authored the `qa-engineer` subagent — a QA / functional-testing specialist that (1) reasons about risk to build a test strategy, (2) writes it to a versioned test plan following the component's doc conventions (`docs/test-plans/<kebab>.md`), (3) executes it by authoring automated functional/acceptance tests, running existing suites, AND driving the running app black-box, and (4) writes a test report (`docs/test-reports/<kebab>-report.md`) with results, defects, and feedback. `model: opus`, inherits all tools (needs Write/Edit/Bash to author tests, run suites, and drive apps).
- **Why:** user asked for a functional-testing agent that reasons → plans → executes → reports. Fills the behavior/acceptance-altitude gap next to `tdd-engineer` (unit, test-first) and `coder` (implementation).
- **Design decisions (user-confirmed):** execution mode = "both — author, run, and drive"; artifact location = per-component `docs/` dirs (detect each component's convention). Name `qa-engineer` chosen by cobb (user went idle on the name question) to match the role-named technical specialists (`tdd-engineer`, `graph-dba`, `coder`, `architect`).
- **Boundaries drawn:** does NOT fix code under test unless asked (defers to coder/tdd-engineer); never mutates the shared FalkorDB environment without approval; evidence-over-assertion; extends past the unit layer rather than duplicating it.
- **Docs updated:** `claude/README.md` (catalog + kaizen list), `claude/AGENTS.md` (agent context), root `AGENTS.md` (repo catalog). Deployed via `~/.claude/agents/qa-engineer` → `claude/qa-engineer` symlink.
- **Plan items:** seeded K-001 (reusable plan/report templates), K-002 (pin artifact-location convention in component AGENTS.md), K-003 (defect→fix→re-run handoff).
