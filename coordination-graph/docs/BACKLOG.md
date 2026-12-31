# coordination-graph — Backlog

Living backlog, per the module documentation convention (root `AGENTS.md`) — forward-looking only:
delivered work leaves this file and is recorded in `HISTORY.md`. Items carry scheme IDs (`GAL-F00NN`) minted by `wi`.

## Open items

### GAL-F0035 — `retry-failed` exits 0 on a guard refusal

- **Status:** 🔵 proposed — defaulted; owner confirms status

`retry-failed` always exits 0, including when the guard refuses the endpoint (it prints the refusal,
paces `retry-due` 60 s ahead and leaves the failure state), so a caller cannot tell a refused retry
from a settled one. What remains: decide the exit status for a refusal (`hook-sync` exits 2 for the
same case) and pin it in `coordination-graph/docs/DESIGN.md` §8.4.

### GAL-F0003 — Cross-initiative coordination

- **Status:** 🔵 proposed — defaulted; owner confirms status

Planned in `docs/plans/cross-initiative-coordination.md` (requirements `docs/requirements/cross-initiative-coordination.md`); of it only
the per-unit needs classification is built (`unit --needs`, `docs/DESIGN.md` §6.2). What remains is §3.2 to §3.5: `Touches` parsing
(`parse/touches.py`), the overlap predicate (`overlap.py`), the `ready` view (`coordgraph ready`, one slice: the ready-now list and
its overlap flags), `coordgraph overlaps`, the Coordinations block in `inflight`, and the extra `lint` checks.

- 2026-12-18: the `ready` view must reconcile `docs/plans/cross-initiative-coordination.md` §3.4 (an unresolvable need wins over unmet) with
  `identity.needs_status`, where an unmet need wins (one unmet and one unresolvable need read `blocked`); stakeholder chose unmet wins.

### GAL-F0037 — Engine cleanup for KB sections of files dropped from `kb-files.txt`

- **Status:** 🔵 proposed — defaulted; owner confirms status

A file removed from the registry before its headings are emptied leaves `:KbSection` rows and
falkor-chat documents behind; `kb-status` lists them as `unregistered` and no command clears them.
What remains: a `kb-sync --prune` or `retire <path>` that deletes the documents and mapping of a
section whose file is no longer registered.

### GAL-F0038 — KB failed-document retry minors

- **Status:** 🔵 proposed — defaulted; owner confirms status

Four edges of how `coordgraph/kbsync.py` judges a mapped document (rules: `docs/DESIGN.md` §9). What remains: decide and
fix each, or record it as accepted.

- **A superseded document reads "still searchable".** `_mapped_state` and `status` do not read `currentVersion`. After a
  failed retry the mapped document is superseded, so running `falkor-chat/scripts/reembed_unembedded_chunks.py` on it
  always ends here: `degraded` in `kb-sync` and `kb-status`, retry count cleared, 0 searchable copies, no re-post. Only
  `kb-reconcile` shows it (`non-current`). Until fixed, the retry settings named at the limit are the better route.
- **An adopted document can have no embed job.** A POST that stores the document and then answers 500 schedules no
  jobs (read in `falkor-chat/server/falkorchat/api.py`, not reproduced). `kb-reconcile` can adopt that document for a section without one, because `_adopt` does not check that it is
  embedded; `kb-sync` then says `unchanged` and `kb-status` prints no line, with 0 searchable copies.
- **An embed still in flight can read as a final failure.** The jobs of a document ingested over MCP run in
  parallel, so once adopted it can be `failed` while an embed is still coming, and `kb-sync` re-posts it. Documents
  posted by `kb-sync` are not affected (all embeds run before the extracts).
- **A held section fails its whole file in the hook.** Every edit of that file reports it as not synced, and
  `retry-failed` keeps trying the file (backoff up to 15 minutes), although nothing is posted.

### GAL-F0084 — KB mirror: what a kept or moved document still leaves open

- **Status:** 🔵 proposed — defaulted; owner confirms status
- **Depends on:** none

Gaps around the documents `coordgraph/kbsync.py` moves or keeps (rules and known loss cases: `docs/DESIGN.md` §9;
evidence: `docs/reviews/kb-replacement-searchable.md` and
`docs/reviews/kb-replacement-searchable-impl.md`). What remains: fix each, or record it as accepted.

- **A waiting section does not repair a document deleted from outside.** It has no `sectionHash`, so `kb-reconcile`
  skips it and `kb-sync` keeps its documents by claim hash: the claim stays out of search for as long as the wait
  lasts. Fix pointer (m5 of the review): in `_sync_locked`, before `make_plan`, add `_to_reingest` of the observed
  documents to `bad_ids` when the row has no `sectionHash`, with the review's probe as a test. A `failed`, unembedded
  document would still not be retried while waiting (inferred).
- **A moved document keeps its old title.** After a heading rename its title is out of date; after a move to another
  family file, the sibling lookup by title prefix (`skills/agent-kb-retrieval/SKILL.md`) also misses it. A new title
  needs a re-post or a falkor-chat change.
- **A move makes the old section re-post what it has in flight.** `MOVE` clears the source's `pendingSectionHash`, even
  when only a mapped document moved, so its next sync deletes a still-embedding document and posts the same text again.
  Waste, not loss: fix, or accept.
- **A submission that fails in part loses its embedded documents.** `_abort` and the `kb-finish` give-up delete them
  with the failed one, though they were searchable.
- **A document no section maps can be superseded.** After a lost POST answer or record, a later POST of the same text
  retires it before the new copy embeds; only `kb-reconcile` adopts or reports it.
- **Minor: a claim that moves while its first submission is not embedded fails the receiving section.** When the
  receiver is synced before the old section (earlier in the same file, or `kb-sync` or the hook on its file only), its
  POST retires the old section's pending document and the receipt check rejects that victim: `failed`, with no action
  named, and the next try counts against the retry budget. If the retired document then embeds, `kb-finish` maps it to
  the old section, and the claim has no searchable document until the next sync. A renamed heading is not affected.
  No fix prototyped; a test should cover both orders.
- **The KB maintainer's procedure does not say "add first, then remove"** for a claim moved by hand
  (`skills/agent-maintenance/SKILL.md`, owner `cobb`).

### GAL-F0040 — Discovery classes a role-suffixed topic slug as a ledger

- **Status:** 🔵 proposed — defaulted; owner confirms status

A plan whose topic slug ends in a role token (`docs/plans/cross-initiative-coordination.md`) matches
the `*-coordination.md` ledger glob and is mirrored as a ledger. What remains: an owner-approved rule
plus a rename, or a `not-ledgers` registry beside `kb-files.txt`; `lint` is not to change.
Owners: `architect` / `cobb`.

### GAL-F0041 — Symlinks: CLI discovery follows them, the hook does not

- **Status:** 🔵 proposed — defaulted; owner confirms status

`discover` and `sync <path>` follow a symlink to a file outside the repo and mirror it, while the hook's
`find -type f` never sees it. Exploiting it needs write access to the repo. What remains: reject
symlinks (or paths whose realpath leaves the root) in discovery and `sync`, matching the hook.

### GAL-F0042 — BOM-unsafe direct text reads

- **Status:** 🔵 proposed — defaulted; owner confirms status

The parsers decode through `parse.source.decode` (BOM removed), but `cli.py`, `migrate.py`, `lint.py`
and `history.py` read files with `read_text` and keep a leading BOM. What remains: route those reads
through the one decoder.

### GAL-F0043 — Hook go-live and the unmeasured real-backend KB round trip

- **Status:** 🔵 proposed — defaulted; owner confirms status

The hook's firing contexts were probed 2026-11-21 (`coordination-graph/docs/hook-settings.md` §6);
still unverified: permission modes other than `auto` and teammate sessions. Live constraint: a failed
Edit fires no hook event. The KB round trip against the real falkor-chat and embedder has not been
measured. These are operator steps, not code.

### GAL-F0044 — Fast-path budget holds only on an idle machine

- **Status:** 🔵 proposed — defaulted; owner confirms status

The hook's no-change path is about 20 ms on an idle machine and about 105 ms median under eight
busy CPU loops, against a 50 ms target stated without a load condition. What remains: state the
condition in `README.md`, or restrict the `find` to the source directories.

### GAL-F0045 — Test doubles forward `ro_query` to `query` and accept writes

- **Status:** 🔵 proposed — defaulted; owner confirms status

`MemGraph.ro_query` (and the `ProposeGraph` and `ReadOnly` wrappers) forward to `query`, so a view that
issued a write through `ro_query` would pass the offline tests; production is safe because the server
rejects writes on `RO_QUERY`. What remains: make `MemGraph.ro_query` reject write statements, with a test.
Also: `propose`, `drift` and `query` on an absent mirror print the server's raw error rather than the
`no synced mirror` hint that `inflight`, `unit` and `planned` give.
