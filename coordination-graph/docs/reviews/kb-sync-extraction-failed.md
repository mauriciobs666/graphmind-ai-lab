# Review: kb-sync keeps an embedded document whose extraction failed (GAL-I01-D0005, unit U1)

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-I01-D0005

## Scope and verdict

Reviewed: `git diff 7c6cb0c4 -- coordination-graph/coordgraph coordination-graph/tests` plus the untracked `tests/test_live_fixture.py`, against the behaviour contract in `coordination-graph/docs/plans/kb-sync-extraction-failed-coordination.md`, root `REVIEW.md` (no `coordination-graph/REVIEW.md` exists), `coordination-graph/AGENTS.md`, `docs/DESIGN.md` §9 and the two "KB failed-retry" passes of `claude/docs/reviews/coordination-graph-impl.md`. The falkor-chat side was read, not changed. Nothing ran against 6379 or 8200.

**Verdict: needs changes.** The core of the fix is right: contract points 1, 3 and 4 hold in every case run. Point 2 does not: a POST that falkor-chat commits and then answers with an error is no longer counted, so the loop is unbounded where the baseline bounded it (M1). M2 needs an owner decision and a small message fix. The rest is minor.

CPG: considered, not relevant — no graph is loaded for this component; one module, read directly and executed.

## Findings

### M1 — major (verified: run on the fakes and on a real socket). An error after the commit is refunded, so the loop is unbounded

- `_sync_locked` (`coordgraph/kbsync.py`, the `if not posted and not exc.timed_out` branch) gives the attempt back with the comment "nothing was accepted". `KbHttpError.timed_out` is false for more than that. `KbHttp` run against a local socket returns `timed_out=False` for a connection closed after the request was sent, an HTTP 500, and a 201 with an unreadable body.
- falkor-chat can commit first: `api.py` `ingest_document` commits in `services.ingest_document`, then calls `list_document_chunks` and `start_document_progress` before it answers. An exception there has no handler, so it becomes a 500 with the document stored and no job scheduled (this step is read, not reproduced).
- Ten syncs of a mapped `failed-doc` section, POST commits then 500, backoff elapsed each time: **baseline 3 posts and a hold; now 10 posts, 11 stored documents, no hold**. New and edited texts, and `kb-reconcile` of a missing document, behave the same way. Each post leaves an unmapped `kb-mirror` document.
- Fix, run on a copy: refund only when nothing can have been accepted. Give `KbHttpError` a `not_accepted` flag, true for `ConnectionRefusedError` and for a 4xx, and test that instead of `not exc.timed_out`. The case above then stops at 3 posts. Count everything else, and use the "outcome unknown" note for it too.
- Tests to change: `test_falkor_chat_being_down_never_consumes_the_budget` must raise the flagged error. `test_an_outage_between_two_attempts_…` uses a 503, which `POST /documents` never returns by design; make it a refused connection. Add a commit-then-500 test: with `QUICK` it expects 3 posts, fails on the current code and passes with the fix.
- Not decided here: a 4xx stays unbounded under this fix (one cheap request per sync, nothing stored). The baseline counted it for a mapped document.

### M2 — major (verified: run). An embedder outage locks healthy texts out, and the message names only "edit the section"

- With a sync every 15 minutes, a section whose embeds fail reaches the limit after **120 minutes and 4 posts**. When the embedder is healthy again, `kb-sync` still answers `retry limit reached (3); edit the section to start over`. At the baseline the next sync repaired a new or edited text.
- Contract point 2 asks for this bound, so the bound is not the defect. The defect is that the text is healthy and the only advice is to change it. `_report` also still prints "retried by the next `kb-sync`", which is false at the limit.
- It costs most where the claim has already left search. For a **renamed heading**, or **two headings that exchange claims**, a failing embed takes the claim from 1 searchable document to 0. The baseline does that too, but healed on the next healthy sync; now it stays at 0.
- Partly mitigated: `commands_hook._sync_kb` checks the embedding endpoint's `/models` before posting, so a stopped LM Studio spends nothing through the hook. A server that is up but fails its embeds, and a `kb-sync` run by hand, do spend it.
- An operator route exists: `COORDGRAPH_KB_RETRY_MAX=4 COORDGRAPH_KB_RETRY_BACKOFF_S=0` for one run. The engine with those values recovered the section and cleared the record. With `RETRY_MAX=4` alone it first waits out a 2 h backoff.
- Suggested: name that route in the hold text and in `_retry_note`, and correct the `_report` line. Whether to go further (for example one slow retry a day after the limit) is the owner's decision.

### m1 — minor (verified: mutant survives). The guard that stops `kb-finish` deleting everything is not tested

`_finish_one` uses `submission_state(seen) if ids else "embedding"`. Without the `if ids`, an empty submission reads `ready`. All of `test_kbsync.py` and `test_kb_cli.py` stay green on that mutant. Planted case: A is mapped, a sync of B crashes after `MARK`, then `kb-finish` runs. The shipped code answers `pending` and A stays searchable; the mutant answers `synced` and deletes A, leaving 0 documents. Add that case as a test.

### m2 — minor (verified: run). A spent count survives a recovery made outside the engine

`falkor-chat/scripts/reembed_unembedded_chunks.py --apply` can embed the chunks of a `failed` document. The section then reads `degraded`, but `retryCount=3` stays for that text. If the document later goes missing, `kb-reconcile` refuses to re-ingest it (`retry limit reached`); the baseline re-ingested it. `kb-sync` says `unchanged` and `kb-status` prints no line, so only `kb-reconcile` shows the hold.

Fix, run on a copy: on the early return, clear the record when every mapped document exists and is ready. The re-ingest then works. Do not clear it whenever nothing needs a retry: a missing document also takes that path, and clearing there would reset `kb-reconcile`'s bound. With the fix as stated, eight interleaved `kb-reconcile` and `kb-sync` runs still cost 4 posts.

### m3 — minor (verified: run). The per-run cap makes recovery from a failed first fill slow

One full run submits everything uncapped; if all of it fails, each later run re-submits 4 sections. Measured: 20 sections need 5 runs, 100 need 25. The registered corpus today is 201 sections in 19 files, so about **51 full runs**, against 1 at the baseline. `COORDGRAPH_KB_RETRY_RUN_CAP=1000` recovers 100 sections in one run. Acceptable, because the cap protects a saturated embedder and the variable exists, provided U2 documents this use next to it.

### n1 — nit (verified: run). A crash before the first POST counts as an attempt

`RETRY` is written before `MARK`. Repeated crashes between the two reach the limit with 0 posts, and the hold then says "the last submission of this text failed". This is the safe direction; no change needed.

### Already known, confirmed

The two mutants on which ids a `degraded` outcome names (`_wait_embedded`, `_finish_one`) both survive.

## Answers to the brief's questions

1. **Premise: true for falkor-chat's own jobs.** Embeds run one after another, before all extracts. A job reports only its final outcome, and `failed` is never left (`report_document_job_done`). After one chunk fails for good its siblings can still be embedded, but that chunk cannot, so the document never becomes complete. Two exceptions, both outside a new submission: the repair script (m2), and a document ingested over MCP and later adopted, whose jobs run in parallel threads. Neither makes the engine delete a searchable new document. The `submission_state` docstring is correct for the documents it judges.
2. **Matrix: 240 cells on the fakes.** {no document, one mapped document unsearchable, replaced, one mapped document missing} x {whole, split} x {ready, degraded, embed failed, partly embedded, vanished, cap, POST error, POST error after commit, timeout after commit, timeout with nothing seen} x {sync, finish, reconcile}, 3-chunk documents, 8 rounds.
   - The searchable count never fell below its start.
   - Posts exceeded the bound only for the two POST-error rows. The plain one stores nothing and is intended; the other is M1.
   - Lock-out: M2.
3. **Counter.** Right after a crash following `RETRY`, `MARK` or `RECORD`, after a lost lease, for A->B->A, for a mode change and for a row written by the old code. Two actors are serialised by the lease and every counter write is fenced (read, plus the lost-lease test). Exceptions: M1, m2, n1.
4. **Cap:** m3.
5. **The six changed tests: right, none hides a regression.** Each planted `status = failed` on a fully embedded document, which the contract now calls `degraded`. The old test file run on the new code fails in exactly those six. The new plant (`embed_failed`) is what each test's name describes, and the assertions are unchanged.
6. **Fakes and live test.**
   - Multi-chunk and job outcomes match falkor-chat for the states the engine reads. Missing: a POST that commits and then errors, which is why M1 was not seen.
   - The live test can fail for its stated reason: with `failed` tested before `ready`, both variants go red. A `SWAP` that does not clear the new fields survives offline but turns the embed-failure live test red.
   - The scratch server cannot reach a real provider or a shared store by any path found: both config files name only the fake, `HOME` is replaced, credentials are dropped, and host and port are explicit with the shared ports refused (read; the environment part is pinned by `test_live_fixture.py`).
7. **Sentences the change makes wrong (for U2, not counted here):**
   - `docs/DESIGN.md` §9, *Failed documents*: the bound is per section **text**, and also covers new and edited texts.
   - §9, *`kb-finish`*: "a failed or vanished new document … deletes the submission" is wrong when the document is embedded; the outcome can be `degraded`.
   - §9, *`kb-reconcile`*: a re-ingest can be held by the limit or end `degraded`.
   - §9, *`kb-status`*: `stale` and `unmirrored` lines can now carry the retry budget too.
   - `docs/FORMATS.md` §9, *Retry*: `retrySectionHash` and `retryMode` are missing, the meaning of `retryCount` changed, and another text also clears the record.
   - `README.md`, rows `kb-sync`, `kb-status`, `kb-reconcile`; `AGENTS.md`, the *KB retry* bullet; the `kb_retry_max` and `kb_retry_run_cap` comments in `coordgraph/config.py`.
   - `docs/BACKLOG.md` GAL-F0038: the first edge (a refused section burning a retry) is settled and tested. The second (an embed still in flight) is settled for documents posted by `kb-sync`. The third and fourth remain.
   - `skills/agent-maintenance/SKILL.md`: the advice to run `kb-sync <file>` for `stale` and `unmirrored` now has a limit.

**The pre-existing losses.** Neither breaks contract point 4, which covers a replaced section's old document; a separate backlog item is right.
- An edit during a pending first submission drops a document that was never mapped.
- A renamed heading is a removed section plus a new one.
- There is a **third** to add to that item: two headings that exchange claims while embeds fail (both claims go from 1 to 0, at the baseline too).
- M2 makes the last two permanent, so the item deserves priority.

## What is solid

- One function, `submission_state`, decides at both sites, so `kb-sync` and `kb-finish` cannot drift apart.
- Tying the count to hash and mode, written before the POST, covers crash, lost lease and give-up with one mechanism.
- 25 mutants run offline: 20 killed. Survivors: m1, the two known ones, the `SWAP` clearing (killed live), and stamping `lastRetryAt` on a first submission, which changes no decision.

## Checks run

- Offline suite: 1387 passed, 1 failed (`test_migrate.py`, the known one). Live `tests/test_kb_live.py`: 15 passed.
- Mutants, probes and trial fixes ran on copies outside the tree. In the copy two live tests fail without any mutant, because they read repository files the copy lacks; they are not counted.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check* (source: M1): "A retry counter that is given back when a remote write fails is checked against every error the client can raise after the server has committed (a 5xx, a connection closed before the response, an unreadable body), not only a timeout; a test double commits and then raises each one, and the attempt must stay counted."

## Open questions

1. M2: is naming the environment route enough, or should a text at its limit get a slow automatic retry?
2. M1: should a 4xx count as an attempt? The suggested fix leaves it uncounted.

## Pass 2 (2026-12-23)

**Scope:** the reworked diff (same command), including the changes to `commands_kb.py`, `config.py` and `tests/test_kb_cli.py`. **Verdict: approve with suggestions.** No blocker or major is open.

CPG: considered, not relevant — no graph is loaded for this component; one module, read directly and executed.

### Earlier findings

- **M1: fixed.** Commit-then-500 costs 3 posts from a mapped `failed-doc` and 4 from every other start, then holds. A refused connection and a 4xx are refunded, as decided.
- **M2: fixed** for `kb-sync`, `kb-status` and `kb-reconcile`. The hook message is n2.
- **m1: fixed.** The new test kills the mutant.
- **m2: fixed, and the implementer is right: my rule was unsafe.** I had checked it only with a missing document. With a mismatched hash and alternating `kb-reconcile` and `kb-sync`, my rule gives 8 posts in 8 rounds; the shipped rule gives 4. The stricter rule tests the same two conditions `_verify` uses to re-ingest, so it cleared no record that still bounds a re-ingest. No new lock-out or loop was found.
- **m3: open for U2** (document the run-cap setting). **n1 (Pass 1): accepted.** The two known id mutants are now killed.

### New findings

- **m4 — minor (verified: mutant survives).** `intact` needs *every* mapped document. Changing `all(` to `any(` keeps `test_kbsync.py` and `test_kb_cli.py` green. On a split section with one missing document, that mutant posts 8 times in 8 rounds; the shipped code posts 4. Add that case to `test_kb_sync_between_reconciles_never_resets_the_bound_of_a_failing_reingest`.
- **n2 — nit (verified: run). The hook's closing line is wrong for a held KB section.** It says "retried automatically, or run `coordgraph sync <file>`". The first half is false at the limit. The second does nothing for a KB file: `sync` answers `skipped`, exit 0. The line above it carries the correct route, so this does not block. It is still the same defect as the `_report` line fixed in this round, so I would fix it here: append one line when a reason contains `kbsync.RETRY_LIMIT`, naming `coordgraph kb-sync <file>`. Tried on a copy: the hook tests stay green and an ordinary failure prints as before. The wrong command for KB files in general is older and can go to the backlog.
- **n3 — nit (verified: mutant survives).** No test pins that a `URLError` other than a refused connection is counted: `not_accepted=True` for all of them stays green. The code is right; a connection reset while the request is being sent is counted. A test with `urlopen` raising `URLError(ConnectionResetError())` would pin it.
- **n4 — nit (verified: run). "Repaired … healthy again" is not true of search.** After a failed retry the mapped document has been superseded by that retry, so embedding its chunks later leaves 0 searchable copies. `kb-sync` and `kb-status` still say "still searchable", and nothing re-posts it. The baseline does the same (GAL-F0038, third edge), and Pass 1 should have said so. Here, only correct the comment and the test wording. In the backlog, raise that edge: running the repair script after a failed retry always ends in it, and the retry settings named at the limit are the better route.

### Checks asked for

- **Classification of POST errors: complete for what falkor-chat can send.** 27 raw answers (cut, malformed, oversized, slow, redirected), two connection resets and seven address or encoding cases. Only refused connections and 4xx answers came back as `not_accepted`; one of those was a redirect to a dead port, which falkor-chat does not send. Two inputs still escape as other types: a 200,000-level nested JSON body and a redirect to a malformed address. falkor-chat sends neither, and the count is written before the POST, so it stands. falkor-chat's 4xx on this route are all decided before anything is stored (read).
- **240 cells re-run:** the searchable count never fell below its start. The only cells over the bound are plain refusals, which are refunded by decision.
- **Fixes against each other.** Refund, clear and run cap do not overwrite each other in any case run. With 10 texts at the limit, three runs with the named settings repair all of them (4, 4, 2). Between those runs the capped lines say "the next run retries", which holds only if the settings are given again; a plain run is held at the limit.
- **The named settings, followed literally** with the real commands on an ephemeral store and scratch server: `kb-sync` ends `synced`, exit 0; `kb-reconcile` ends `re-ingested`, exit 0. A hold printed by `kb-reconcile` must be rerun with `kb-reconcile`: `kb-sync` with the same settings answers `unchanged`, and `kb-status` shows nothing for a missing document (older behaviour). U2 should say so.
- **Suites:** offline 1420 passed and the known failure; live `tests/test_kb_live.py` 15 passed. 16 mutants, 13 killed; survivors are m4, n3 and dropping `o.ready` from `intact`, for which I found no case that changes a retry decision.

### For the backlog (older, not this unit)

A document stored by a POST that then answered 500 has no embed job. `kb-reconcile` can adopt it for a section without a document; `kb-sync` then says `unchanged` and `kb-status` is clean, with 0 searchable copies. The baseline does the same (run on the fakes).
