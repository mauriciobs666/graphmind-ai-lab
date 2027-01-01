# Backlog — falkor-chat

> **Status:** active · **Owner:** `teco` · **Tracks:** K-016…K-103

> **How to read this.** Forward-looking only — what is proposed but unbuilt. *When* something
> changed and *what* it involved live in [`HISTORY.md`](./HISTORY.md), one dated entry per
> delivered item — **a delivered item is not kept here at all, not even as an index row**
> (root `AGENTS.md`). Design lives in [`DESIGN.md`](./DESIGN.md), whose §1 is the standing
> decision register; the query library in [`QUERIES.md`](./QUERIES.md). Completed plan
> documents stay where they are, marked `Status: archived` (root `AGENTS.md`); `archive/` holds
> frozen documents from the previous convention.
>
> **Status of an *open* milestone is authoritative here.** A closed one's record is
> `HISTORY.md`; DESIGN §12's roadmap is the shape of the work, not a status board.
>
> Status markers: 🔵 proposed · 🟡 in-progress · ✅ delivered (→ `HISTORY.md`) · ⚪ rejected/deferred.
> Item IDs keep the `K-` prefix from the former `kaizen/plan.md`.

## Active

Nothing currently active — **M6 (business entities in workflows) closed 2026-08-30**: all four
sibling capabilities (K-052 catalog lookup, K-053 cart/orders, K-054 durable profile, K-055
natural-language query generation) delivered and proven live together inside the combined
`salesperson@v4` demo agent; see `HISTORY.md` for the five closing entries and
`docs/plans/workflow-salesperson-demo-coordination.md` (archived) for the full multi-session trail.

Everything open is a follow-up filed out of a closed milestone (`## Open follow-ups`) or the
deferred M2.5 hardening track.

## Milestones still open

<!-- coordgraph:milestone-map -->
| Milestone | Reaches ✅ when | Items |
|---|---|---|
| **M2.5 — Hardening** ⚪ *(deferred)* | Real auth, transport-level agent path, real-time push | K-016 → K-017, K-018 |
<!-- /coordgraph:milestone-map -->

Follow-ups filed out of a closed milestone are **not** green-gates for it; they are listed under
`## Open follow-ups`.

## Open follow-ups

Each was filed out of a closed milestone's gates or a later investigation; none gates M5.

### GAL-I01-D0006 — FalkorDB is reachable from the same network through the Docker bridge gateway

- **Status:** 🔵 proposed — `docs/reviews/falkordb-network-exposure.md` M1, 2026-12-23. The stakeholder accepted the risk for now.

> `scripts/start_falkordb.sh` publishes 6379 on loopback and on the Docker bridge gateway address,
> which the containerized `cypher` MCP needs. By Docker's documented routing behaviour, another
> device on the same network can reach that address by routing to it through the host. FalkorDB has
> no password, so such a device could read and change every graph. This has not been tried from a
> second device. The opt-in `compose.bridge.yaml` has the same exposure.
- **Until fixed:** use networks you trust.
- **Options:** a private Docker network shared by FalkorDB and the `cypher` MCP (the stakeholder-facing
  recommendation, untried); running the MCP outside Docker; a per-machine firewall rule. The choice is
  a design decision.
- **Done when:** another device that routes to the bridge gateway address cannot reach 6379, and the
  `cypher` MCP, the `:8200` server and host clients still work on the laptop and on the WSL2 box.
- **Owner:** `devops`.

### GAL-I01-D0006-T01 — Check from a second device that the database cannot be reached

- **Status:** 🔵 proposed — filed 2026-12-31
- **Priority:** medium
- **Depends on:** none
- **Touches:** none

The stakeholder has no second computer at present. Once the change for GAL-I01-D0006 is applied, run the
second-device test of `docs/plans/falkordb-safety.md` from another computer on the same network, with its
control connections. The change can be applied without it; GAL-I01-D0006 stays open until this check
passes. The plan's optional run of the test before the change is skipped if no computer turns up in time.

- **Owner:** stakeholder.

### GAL-I01-D0011 — The shop's join screen can fail without a message, or send a language it does not show

- **Status:** 🔵 proposed — `docs/reviews/shop-reset-language-step-impl.md` m-1 and m-4, 2026-12-24

> Three faults in `JoinScreen` and `useJoin`, all older than the GAL-I01-D0008 fix. (a) The ordinary
> join form shows nothing when joining fails with a 500, a rejected fetch or a 422 on `language`.
> (b) When the health call failed, the language menu after a reset shows English while "Continue"
> sends the previous language. (c) When the browser reports it is offline, the button waits on
> "Joining…" with no message. Failing at once instead (`networkMode: 'always'`) would make the
> ordinary form hit (a), so (c) must land together with (a). The storefront redesign (GAL-F0081,
> `docs/requirements/cyber-storefront.md`) may replace this screen; check it first.
- **Done when:** every failed or offline join shows one message and can be retried on both forms, and
  the language shown is the one sent.
- **Depends on:** nothing
- **Priority:** low
- **Touches:** `salesperson/src/routes.tsx`, `salesperson/src/api/hooks.ts`

### GAL-I02-K0002 — Live-verify the K-102 embed-timeout retry on the MCP ingest path

- **Status:** 🔵 proposed — `docs/test-reports/embed-order-swaps-report.md`, 2026-11-20

> K-102's `retry_timeouts=True` on `EMBED_CHUNK_RETRY` is covered by unit tests and the diagnosis,
> but no live run has shown it preventing a failure: the REST A/B measurement saw zero embed
> timeouts in every arm, including the old-code baseline. The failures happened on the MCP
> `ingest_document` path (per-job threads, `ws:agent-team`), which that run did not exercise.
- **Done when:** an ingest through the MCP path, with an LM Studio model swap forced mid-ingest
  (one-model-at-a-time host: no foreign model resident), either reaches `ready` with at least one
  logged embed retry, or shows the failure still occurs and what blocks the retry.
- **Owner:** `qa-engineer`.

### GAL-I02-K0003 — A thread-reply resume returns no `error` on a step-budget failure

- **Status:** 🔵 proposed — `docs/reviews/step-budget-reporting-impl.md` F3, 2026-11-20

> A reply in a thread with a parked run resumes it (`trigger.maybe_trigger` rule 2 →
> `services.resume_workflow_run`), and that method answers `{runId, status}` with no `error`
> (SERVER.md §1.4, "Step-budget exhaustion is not a fault"). The two REST routes report a budget
> failure's reason by reading the run back (`Services._drive_and_report`); this path does not.
> The storefront is chat-driven, so every turn after the first is a resume, and
> `storefront.py`'s failed-turn log (`_run_turn`, the `status == "failed"` branch) records
> `error=None` for a budget failure on any of them. The reason is visible only through
> `GET /workflow-runs/{runId}`.
- **Done when:** a budget failure on a thread-reply resume returns `error` equal to the graph's
  own `ctx.error` note, and the storefront failed-turn log records it; a `done`/`waiting` resume
  and a CAS miss (`None`) are unchanged; SERVER.md §1.4's thread-reply sentence updated at close.
- **Owner:** `tdd-engineer`. The change is in `services.py`, outside the locked `_drive_loop`.
- **Risks:** `resume_workflow_run` lets a drive fault propagate to `background._safe_run_workflow`
  (`executor._drive`'s docstring), so it needs `_drive_and_report`'s read-back alone, not
  `_drive_or_fault`'s fault catch — a design choice that needs its own pin. One extra `get_run` on
  a `failed` drive only. `maybe_trigger`'s return is read by `storefront.py` (`_run_turn`) and
  discarded by `background.py`; the envelope gains a field and loses nothing.
- **Test strategy:** red first, a resume that exhausts the budget asserting `error` equals the
  graph's note (with a monkeypatched `_fail_budget` probe note, as the K-096 tests do); a test that
  a drive fault still propagates; a storefront turn test asserting the logged `error`.

### GAL-I02-K0004 — Turn on AOF and a deliberate `maxmemory` for FalkorDB without losing the data

- **Status:** 🔵 proposed — split out of K-098, `docs/plans/graph-config-defaults-graph.md` §8

> DESIGN §10 states "RDB snapshots + AOF" and a deliberate `maxmemory` that never evicts graph
> keys. `falkordb-dev` runs neither: `appendonly no` (RDB `save 3600 1 300 100 60 10000` only) and
> `maxmemory 0`. Done in the wrong order, either change can lose every graph on the instance.
- **Owner:** `devops` (runbook, applying it) with `graph-dba` (values, gate conditions); the
  stakeholder runs the runbook.
- **Scope:** AOF on (`appendfsync everysec`, RPO about 1 s) and `maxmemory` with `noeviction` on
  `falkordb-dev`, then made durable in `start_falkordb.sh`/`compose.yaml` via `REDIS_ARGS`; host
  `vm.overcommit_memory = 1` (every start logs `Memory overcommit must be enabled!`, and the
  BGSAVE/AOF-rewrite fork can fail without it). `maxmemory` must fit the data, K-098's in-flight
  query memory (`THREAD_COUNT` × `QUERY_MEM_CAPACITY`, 512 MiB at 8 threads) and an AOF rewrite's
  fork, which transiently needs up to the dataset's size again. `falkordb-dev` has no container
  memory limit and shares a 5.8 GB VM with the `ccg-falkordb` containers, so size it against the
  VM's free RAM after them.
- **Constraints, verified on this image:** the three Redis 8.6.3 persistence entries in
  `claude/graph-dba/falkordb-quirks.md` (Ops): enabling AOF by start flag over an RDB-only dir
  comes up empty and then overwrites `dump.rdb`, so the safe order is `CONFIG SET appendonly yes`
  live and restart only after the rewrite has run, and the "rewrite done" flags lie behind a
  BGSAVE; above `maxmemory`, `GRAPH.QUERY` is refused even for reads; a SIGTERM stop persists
  whatever is in memory. Evidence: `docs/reviews/graph-config-defaults-evidence/`.
- **Done when:** the volume is copied aside before any restart and kept until the inventory check
  passes; the restart is gated on `aof_rewrite_scheduled:0`, `aof_rewrite_in_progress:0`,
  `aof_rewrites` ≥ 1, `aof_last_bgrewrite_status:ok` and `appendonlydir/appendonly.aof.manifest`
  present, with the gate shown red on a throwaway in the BGSAVE-then-`CONFIG SET` state; the
  restart follows the save/copy/inventory/rollback procedure of
  `docs/plans/graph-config-defaults-graph.md` §5 Step 4, every graph's inventory diffing to 0; and
  DESIGN §10's persistence bullet states what shipped (or "AOF off" if declined).

### GAL-I02-K0005 — `quotedId` is written but read back only by `get_message`; surface it on `read_thread` and the §9 reads, plus an MCP read-back

- **Status:** 🔵 proposed — `docs/plans/message-quoting.md` §3.5, 2026-11-20

> A post can quote a same-thread message (REST `quotedId`, MCP `send_message` `quoted_id`), and
> `GET /messages/{mid}` returns it, but `read_thread` and the QUERIES §9.1/§9.2 since-reads carry
> no `quotedId`, and MCP has no tool that returns it. So an MCP agent can quote and cannot see a
> quote. These are the hot reads, and adding a column changes their row contract, so the change
> needs one `GRAPH.PROFILE` pass over all three. The web UI's quote rendering needs `read_thread`
> anyway, so that UI change is the natural carrier.
- **Scope:** `quotedId` (the `REPLY_TO` target's `msgId`, or `null`) on `read_thread`, §9.1 and
  §9.2, through REST and MCP `read_messages`; QUERIES §4/§9 and SERVER §1.4/§2.2 updated at close.
- **Done when:** a quoted message read through each of the three reads (REST and MCP) carries
  `quotedId`, an unquoted one carries `null`, and a profile shows each read still index-anchored
  with no added scan.
- **Owner:** `architect` (plan), then `tdd-engineer`.

### GAL-I02-K0006 — A detached FalkorDB start that aborts on a bad env value is reported as a 30 s timeout

- **Status:** 🔵 proposed — `docs/reviews/graph-config-defaults-impl.md` m3, 2026-11-20

> `start_server.sh` (`:173`), `start_demo.sh` (`:221`) and `start_agent_team.sh` (`:195`) start
> FalkorDB with `start_falkordb.sh -d`. When `config/falkordb.env` holds a value the engine refuses
> (an unknown module-arg key inside `FALKORDB_MODULE_ARGS`, a boolean written `1`), the server aborts inside the container, but `docker run
> -d` has already exited 0, and `--rm` removes the container together with its abort log. Each
> caller then reports only `FalkorDB did not respond … after 30s`, which points at the network,
> not the config.
- **Owner:** `devops`.
- **Scope:** in `start_falkordb.sh`'s `-d` branch, poll for a few seconds after `docker run`; if the
  container is gone or not running, exit non-zero with "container exited during start: run without `-d` to see
  the log". The three callers then fail on that exit status.
- **Done when:** a bad env value under `-d` exits non-zero with that message, pinned by a stubbed
  `docker inspect` reporting the container missing and, separately, not running; a good start under `-d` is unchanged; the
  three callers surface the failure instead of the 30 s timeout.

### GAL-I01-D0002 — Shell harness: `| grep -q` under `pipefail` can false-fail, and `test_queries.sh` masks a bootstrap failure

- **Status:** 🔵 proposed — low — surfaced by the SIGPIPE helper fix `8d629cad`, 2026-11-20

> Under `set -o pipefail`, `printf … | grep -q` can fail even when the pattern matches, because
> `grep -q` exits on the first match and `printf` takes SIGPIPE on a large enough input. The
> assertion helpers in `scripts/test_queries.sh` were fixed for this (here-string grep), but three
> sites of the same shape remain: `scripts/verify_catalog.sh:77` and `:82`, and
> `scripts/start_demo.sh:289`. Separately, `test_queries.sh:114` runs `bootstrap_schema.sh … |
> grep -E "done:|ERROR" || true`, so a failed bootstrap does not stop the run. The failures surface
> later, as unrelated assertion failures.
- **Owner:** `tdd-engineer`.
- **Scope:** rewrite the three sites as here-string greps (the `8d629cad` pattern), and let a
  bootstrap failure in `test_queries.sh` exit non-zero, using its own exit status rather than the
  filter's.
- **Done when:** each site is reproduced first, with an input large enough to SIGPIPE `printf` and
  a bootstrap stub that fails, and each reproduction goes green after the fix. Run the
  `test_queries.sh` change through `docs/reviews/test-queries-sigpipe-evidence/probe.sh` per
  `falkor-chat/REVIEW.md`.

### GAL-I01-D0003 — QUERIES §5's channel-scoped full-text variant walks `HEAD|NEXT*` back to the thread (🔵 proposed, low — `docs/reviews/hybrid-search-bounded.md` close-check sweep, 2026-11-21)

> QUERIES §5 documents a channel-scoped library variant of `search_messages` that inserts
> `MATCH (t:Thread)-[:HEAD|NEXT*0..]->(m)` after the full-text `YIELD`. That is the walk `d4471e22`
> removed from `hybrid_search`: its cost grows with each hit's depth in its thread. No code runs it
> today. `Repository.search_messages` is workspace-wide only, and the `test_queries.sh` §5 cases
> don't use it. But anyone who builds channel-scoped search from the spec inherits the walk.
- **Owner:** `graph-dba` (canonical Cypher).
- **Scope:** rewrite the variant in QUERIES §5 the way QUERIES §6 finds a thread: `MATCH (t:Thread {threadId: m.threadId}) WITH m, score, t MATCH (c:Channel {channelId: $channelId})-[:HAS_THREAD]->(t)`. Check each variant's plan with EXPLAIN (`falkor-chat/REVIEW.md`), and keep the `threadId` precondition stated. If channel-scoped search should never ship, delete the variant instead.
- **Done when:** QUERIES §5 carries no `HEAD|NEXT*` walk. If the variant is kept, EXPLAIN on it shows `Node By Index Scan | (t:Thread)`, and a `test_queries.sh` case pins it.

### K-082 — Storefront demo: optional long-conversation KV stress rerun

- **Status:** 🔵 proposed — carried from K-066, closed 2026-10-22

> The demo runs on `ministral-3-3b` (`-c 8192 --gpu max`) plus the 0.6B embedder, and
> `start_demo.sh` now ensures exactly that set is resident (`docs/HISTORY.md` 2026-10-22). Two
> optional measurements remain. (1) A long-conversation stress variant of the TP-007 probe: the
> n=75 run saw 0 context overflows, but U0's three concurrent ~3.1k-token requests still exceed the
> shared 8,192-token KV pool (`docs/test-reports/salesperson-single-model-fit-report.md`). (2) A
> clean `TURN_WORKERS` measurement: `start_demo.sh` now defaults to 2 concurrent turns, because a
> 3-way overlap overflows the pool (`docs/reviews/salesperson-cart-product-id-rca.md` DEF-1); at 2
> the worst in-flight total was 5,871 of 8,192 (`docs/test-reports/salesperson-cart-product-id2-report.md`).
> Raising it needs a bigger pool, not a rerun.
- **Owner:** `qa-engineer`.
- **Test strategy:** TP-007 protocol with `salesperson/scripts/language_salience_probe.py`; residency
  via `salesperson/scripts/qwen_watch.sh` and `lms ps`.

### K-084 — One-off embedder scripts still default to the shared `opencode.json`; custom-identifier listing unverified

- **Status:** 🔵 proposed — `docs/reviews/demo-opencode-config.md`, 2026-10-22

> `seed_eval_corpus.sh` and `migrate_embeddings.sh` embed through the `lmstudio` baseURL of the
> shared `opencode.json`, which is unreachable on the usual dev box, so they fail unless
> `FALKORCHAT_OPENCODE_CONFIG` is exported. The bring-up scripts resolve through
> `scripts/shlib/opencode_config.sh` instead (K-083). Stakeholder call: adopt that helper here too,
> or keep the shared default on purpose (the scripts' comments currently say it is deliberate).
> Also: `ensure_demo_models.py` assumes `/api/v0/models` lists an instance under its custom
> `--identifier`, on the evidence of one unsaved live probe — re-probe and record the result.
- **Owner:** stakeholder decision, then `devops`.

### K-100 — A message longer than the embedder's window is embedded by its head only; chunk it rather than cap it

- **Status:** 🔵 proposed — `docs/reviews/embedder-context.md` Pass 2 Q5, 2026-10-31

> Agent/LLM replies write through `Services.post_agent_answer` (responder, workflow `post_message`
> tool), which K-099's `MAX_TEXT_LEN` cap deliberately does not touch; the responder self-embeds its
> answer. LM Studio silently truncates an over-context embed to its leading tokens
> (`docs/test-reports/embedder-context-report.md`), so a message past the embedder's ~2,048-token window is stored whole and
> full-text-searchable but its vector covers only the head — semantic/hybrid search misses the tail.
> **Decided (stakeholder, 2026-10-31):** don't cap a model's reply; chunk it for embedding instead —
> and, with the embedder at 2048 (K-099), chunk **every** message longer than the embedder's window
> (human, agent and AI replies), not only AI replies. At 2048 the window holds ~9.7k chars of prose
> but only ~5.7k of URL-dense text, so a `MAX_TEXT_LEN` (8,000) message can exceed it. Open: how a
> multi-vector message ranks in message search (one hit per message, not per chunk), and whether the
> chunker already used for documents is reused.
- **Owner:** `architect` (design), then an implementer.

### K-103 — `extraction.normalize_name` keeps zero-width characters (U+200B), so names differing only by one don't fuse

- **Status:** 🔵 proposed — `docs/reviews/salesperson-cart-product-id2-impl.md` Learnings, `docs/reviews/team-learnings-distillation4-sweep.md` row 13, 2026-11-07

> `normalize_name` is `_WHITESPACE_RE.sub(" ", name.strip()).casefold()` with `\s+`, and neither
> `str.strip()` nor `\s` treats U+200B as whitespace. Reproduced offline (`falkor-chat/server`
> venv): `normalize_name('Foo\u200bBar')` returns `'foo\u200bbar'` (not equal to `normalize_name('FooBar')`
> = `'foobar'`); a leading or trailing U+200B survives; U+200D and U+FEFF survive too. NBSP and
> U+3000 become a plain space (`'foo bar'`), so they are not a gap. The helper is the one shared
> key for `Entity.nameNormalized` writes, stub repair, `Product.nameNormalized`/`categoryNormalized`
> and NLQ value normalization, so such names get distinct keys and don't fuse or match. Open: strip
> only U+200B or the whole zero-width/format class (U+200C/D, U+2060, U+FEFF), and whether already
> stored `nameNormalized` values need a backfill.
- **Owner:** `architect` (scope), then an implementer.

### K-079 — Storefront fabricated-price detection: remaining RCA fixes F4, F5

- **Status:** 🟡 in-progress — F1/F3 delivered 2026-10-22/23, F2 2026-10-28, `docs/reviews/salesperson-fabricated-prices-rca.md`

> RC-1's direct cause, names and prices returned as separate unlabelled lists, is removed: F2 makes
> every `query_graph_data` row carry its identity column (`HISTORY.md` 2026-10-28). What remains
> is the RCA's detection work, numbered as in the RCA's fix list. **F4:** the K-056 grounding
> signal counts only price-grounding tools, so it misses a reply that is grounded on an unrelated
> tool call. **F5:** the probe analysis needs a catalog name→price consistency metric and a
> non-`$` symbol count. S7's hand sweep found 0 wrong of 126 pairs; the re-run saw 2 pt-BR `R$`
> replies with correct amounts.
- **Owner:** `coder` (F4), `qa-engineer` (F5).

### K-085 — es storefront doubles an item already in the cart when the next message adds a different one

- **Status:** 🔵 proposed — `docs/test-reports/salesperson-cart-product-id2-report.md` DEF-3, 2026-10-26

> On "Agrega 1 Wireless Mouse Pro" → "También agrega 1 Portable SSD 1TB", es re-added the mouse in
> 8/24 conversations (en and pt-BR 0/24). The off-turn guard holds the re-add, which is a slug guessed
> from history; then the model's own `lookup_product_fact` grounds the id and the add dispatches.
> The guard is working as designed: this is the residual risk the stakeholder accepted when K-078
> chose provenance grounding. The model rebuilds the cart from conversation history it can't
> check. Rejected in the K-078 review: hold an id already in the cart unless the message names
> it (text grounding again, which fails for es/pt-BR) and keep an id held for the rest of the turn
> (breaks the guess → held → lookup → add recovery that en and confirmation turns depend on). Lead
> candidate: show the previous turn's cart in the `CONTEXT` block (~30–60 tokens per call, grounds
> no ids, no def bump, effect unmeasured). The customer does see the doubled quantity.
- **Owner:** `architect`, then an implementer; live re-measure (C1 + C2) by `qa-engineer`.

### K-088 — A product-type question that reaches `query_graph_data` gets a misleading count

- **Status:** 🔵 proposed — `docs/test-reports/salesperson-query-graph-data-report.md` DEF-2 and "DEF-2 counterfactual probe", 2026-10-28

> **The failure.** On "Vocês têm algum mouse?", the agent sometimes rephrases the question and
> sends it to `query_graph_data` rather than looking the product up.
> - In 4/12 turns, querygen mapped "mouse" onto `category = "Peripherals"` with `count(p)` and got
>   4. The reply then said "temos 4 modelos de mouse"; the catalog has one mouse.
> - Another phrasing gets `filters: []` and a count of 15.
>
> **Not a regression.** The probe shows the pre-K-086 prompt was also wrong on the same inputs,
> returning "no matching data found" (the model reached for an unsupported `LIKE`) or a count of
> 0. It never returned product names. Querygen is deterministic at `temperature: 0`, so each
> internal phrasing is effectively pass/fail.
>
> **Three structural causes** (`docs/plans/salesperson-query-graph-data.md` §11.1, facts F4, F5
> and F7; these are not the RCA's F4/F5 in K-079):
> - the querygen DSL has no substring operator, so "products that are a mouse" is
>   inexpressible;
> - a `count` over an empty match returns one row, so D7 and every abstention path miss it;
> - the NLQ golden set has no product-type-word pair.
>
> **Remaining work** (plan §11.5):
> - (a) a shape rule appended to D6's block, "a kind of product that is not itself a category →
>   its containing category, return `p.name`, never `count`" (§11.3 Candidate B). Validate it with
>   an offline querygen string-set probe before any live run. Narrowing the mapping instead
>   (Candidate A) is rejected.
> - (b) give an aggregate-only result over an unknown category or name D7's finding and hint;
> - (c) add 2–3 type-word golden pairs, and have `refire_probe.py` record the step trace.
>
> The cost of verifying this is in §11.4. The `browse` B2/B3 margins are thin (21/24, 2/24), so
> any D6 change re-runs `browse`.
- **Owner:** `architect` (the shape of (a) + (b)), then an implementer; `qa-engineer` for the
  probes and the live re-measure.

### K-089 — Storefront replies mistranslate exact catalog product names

- **Status:** 🔵 proposed — `docs/test-reports/salesperson-query-graph-data-report.md` DEF-1, 2026-10-28

> **The failure.** `query_graph_data` returns the exact English names, but the `assistant` step on
> ministral renders them as different products. "Gaming Mouse Pad XL" becomes
> "Pantalla para juegos XL" (a gaming screen) in es, 10/12, and "Mouse de Gaming XL" in pt-BR,
> 7/12. So in most browse lists the mouse pad reads as another item.
>
> **Scope.** This is a reply-layer issue that predates K-086; K-086 only made the lists appear.
> Under a strict reading of "lists the 4", it would fail that run's B2.
>
> **Remaining.** Decide whether the reply keeps catalog names verbatim, for example through an
> instruction in the `salesperson` prompt, which needs a def bump. Then re-measure with
> `refire_probe.py --schedule browse`. The mitigation is untested.
- **Owner:** `architect` (prompt vs other lever), then an implementer; `qa-engineer` to re-measure.

### K-090 — Two `query_graph_data` shape classes compile but fail at execution and kill the turn

- **Status:** 🔵 proposed — `docs/plans/salesperson-query-graph-data.md` §9 R7, `docs/reviews/salesperson-query-graph-data.md` Pass 2, 2026-10-28

> **The failure.** `querygen.compile()` accepts two shape classes that FalkorDB rejects:
> - an aggregate with an `order_by` outside `returns` ("ORDER BY cannot reference variables not
>   projected or grouped");
> - `avg()` over a string property, e.g. `avg(v.category)` ("Type mismatch").
>
> The error is not a `ServiceError`, so `QueryGraphDataTool.run` lets it escape. The executor's
> fault net then kills the turn.
>
> **Evidence.** The review's execution sweep found 14,860 + 2,072 of 44,323 probe cases failing.
> The failures are identical before and after F2, so they predate it.
>
> **Remaining.** Choose one of two fixes:
> - `run` abstains on an execution error, with "no matching data found";
> - `compile()` rejects both shapes.
- **Owner:** `architect` (pick the seam), then `tdd-engineer`.

### K-087 — Side effects of the storefront `Customer:` speaker label: `Assistant:` leaks into replies; the en greeting claims the profile name

- **Status:** 🔵 proposed — `docs/test-reports/salesperson-cart-product-id2-report.md` DEF-A/DEF-B, 2026-10-26

> 266 of 1,125 replies (23.6%) begin with a visible `Assistant:`/`Assistente:`, all on turns 2–4,
> and none in 2-turn runs, so it grows with history depth. The model likely continues the
> `Customer: …` / `Assistant: …` transcript pattern. There is no baseline: S7's raw replies are gone.
> Separately, 66/75 en turn-0 replies say "My name is LSP-…": with the name gone from the
> customer's lines, the bare profile name from `get_profile` has no owner. Probe names are
> slug-shaped; a real name may fare differently.
- **Owner:** `architect` (transcript rendering), then an implementer.

### K-080 — Model kind `extraction` sits outside `modelconfig.KINDS`, so a workspace override can't reach it

- **Status:** 🔵 proposed — `docs/reviews/salesperson-single-model.md` Pass 4 R5, 2026-10-22

> `IngestionPipeline` resolves kind `extraction`, which is absent from `modelconfig.KINDS` and
> `_KIND_TO_OVERRIDE_KEY`. `SERVER.md` §1.8's "four closed consumer kinds" is therefore false, and
> `agentModelOverride`-style workspace overrides do not apply to extraction. Pre-existing.
- **Owner:** `architect` (add the kind vs. document it as deliberate), then `tdd-engineer`.

### K-081 — NLQ: ministral answers an entity-type question with the `Product` label (`nlq-27`)

- **Status:** 🔵 proposed — `docs/test-reports/salesperson-single-model-report.md` Q2, 2026-10-22

> "Can you list all the Product-type entities?" (knowledge_base) should match `Entity {type:'Product'}`;
> ministral emits `label: "Product"`, gets the catalog, and finds nothing. qwen passes it, so the
> knowledge_base subset is 12/19 vs 13/19. Catalog is 21/21 on both. Not on the storefront path
> (the shop asks catalog questions only). A tool-prompt fix would follow R3 in
> `docs/plans/salesperson-single-model.md`. The candidate mechanism is K-086's category listing
> (D6), generalised through `schema.facets` to list `Entity.type`
> (`docs/plans/salesperson-query-graph-data.md` §4.1).
- **Owner:** `data-scientist` (whether to fix by prompt), then an implementer.

### K-077 — Language-salience probe harness: classifier false negatives, a blind trial-level table, and untested `run_participant`

- **Status:** 🔵 proposed — `docs/reviews/salesperson-language-salience.md` Pass 2, F1–F7, 2026-10-20

> **Why it exists.** `salesperson/scripts/language_salience_probe.py`, the committed TP-007 harness,
> was reviewed before the 2026-10-20 rerun and approved with suggestions. Its fixes were deferred so
> they would not touch the live window. They gate nothing: no 2026-10-20 figure depended on them,
> because every reply was hand-read and every F4 trigger counted zero
> (`docs/test-reports/salesperson-language-salience2-report.md`, Feedback item 5). The next run of
> the protocol would rely on them, though. The open findings: **F1** the v2 lexicon has false
> negatives in the dangerous direction (`con`/`en`/`una` vote for nobody; `in` matches the catalog
> name `USB-C Hub 7-in-1`, so a Spanish reply can score `en`; `do` is in both `EN_WORDS` and
> `PT_WORDS`). **F2** the trial-level table ignores `unknown` replies. **F3** `run_participant` has
> no coverage, and 7 of 9 planted mutants survived. **F4** abnormal paths (timeout, poll/read error,
> transport `-1`) misattribute a reply to the next turn, and `aggregate` hides them. **F5** scoring
> the joined turn misses code-switching. **F6** two exceptions escape `http_json` and abort the
> run. **F7** dead lexicon entries, and `--resume` ends one trial short.
- **Owner:** `tdd-engineer` (failing test first).
- **Scope:** the review's suggested fix for each finding (Pass 2, "Findings"). That includes F1's
  coverage-probe corpus with a `CLASSIFIER_VERSION` bump to `v3`, rather than a lexicon edit alone,
  and a fake storefront on stdlib `http.server` that kills every F3 survivor. Re-scoring the stored
  2026-10-20 JSONL with `v3` is optional; it cannot change that run's hand-read headline.
- **Risks/RAM:** none. The harness is an offline-testable dev script with no runtime consumer. A
  `v3` classifier is not comparable with the v2 figures, so report both on the next run.
- **Test strategy:** the 21 offline tests stay green. Add the fake-storefront tests for
  `run_participant`, the F1 coverage probe, and aggregate fixtures with an `es` participant, an
  `unknown` reply, a multi-row reply and a 409/timeout record. Re-run the review's mutants
  (Appendix B) to confirm they are killed.

### K-060 — `salesperson@v5` sometimes silently drops a genuine match when `filter_products` returns a mixed-category result

- **Status:** 🟡 in-progress — root-caused at n=75, low base rate, no fix warranted yet, 2026-08-31

> **Why it exists.** Live-verifying K-057's wording fix (`docs/HISTORY.md` 2026-08-31,
> `docs/reviews/salesperson-tool-reliability-ml.md` §11) at n=20 found every one of the 4/20
> remaining wrong replies traced to a third mechanism, distinct from both §11 diagnosed: when
> `filter_products` is called with no `category` argument (a mixed-category result set), the model
> sometimes silently drops a genuinely-matching item from its synthesized reply — not a rounding
> error, not a self-contradiction, a synthesis-time omission on an unfiltered result set. A
> larger, isolated diagnosis pass (`ml.md` §14, n=75 across 4 conditions) confirms the mechanism is
> real and reproduces exactly as filed, but finds it **rarer and more self-mitigated than the
> original n=4/20 disclosure implied**: the model spontaneously self-corrects via a second,
> category-scoped `filter_products` call in 66.7% of single-`category`-omitting reps, and that
> self-correction is 100% protective; within the true at-risk population (the ~1-in-3 reps with no
> self-correction), the rate is 10.0% (pooled with the original disclosure sample, 5/50, Wilson 95%
> CI 4.3-21.4% — down from the original 20% point estimate, though the two samples' CIs still
> overlap, most plausibly because `mistralai/ministral-3-3b` — the pinned `assistant`-step model —
> has no `temperature` entry in `config/models.json`, unlike `qwen/qwen3-4b-2507`'s pinned `0`, so
> exact reproducibility run-to-run isn't expected). Item-level mechanism (position/category-
> diversity/list-length) remains genuinely unclear at this n — the one fresh confirmed occurrence
> dropped the cheapest, first-by-price item, a hypothesis worth a future pass's attention, not yet
> a finding.
- **Two independent, reasonable-looking wording attempts already failed to fix this before the
  §14 diagnosis pass — still worth weighing before a third.** A `category`-parameter nudge
  (encouraging the model to always pass `category` when the customer names one) plus a
  `systemPrompt` synthesis-time "check every returned item, never drop a match" safety net were
  live-tested together at n=20: the model still never passed `category` (0/20) and net wrong-reply
  rate went **up** (30% vs. the shipped fix's own 20%), while also suppressing the same
  self-correction pattern §14 later found to be 100% protective on its own. Reverted, never
  shipped.
- **A payload-restructuring lever (an explicit per-item index/flag, or a restructured JSON shape,
  as an alternative to wording) is plausible but not live-tested — the measured rate is too low
  and too compounded (33% opportunity × 10% defect) to power a live A/B affordably through the
  full conversation harness (would need ~150-200 conversations per variant, `ml.md` §14.6).** A
  cheaper design is specified for whoever picks this up next: a **fixed-context, synthesis-only**
  comparison that replays a captured single-call, no-category tool result and drives only the
  final completion twice (shipped payload vs. a restructured candidate) — ~3-5x cheaper per rep,
  affordable at a well-powered n=40-60/arm, but its absolute rate is a payload-shape **delta**
  only, not a substitute for the full-conversation rate (no tool-selection/self-correction
  variance).
- **Owner:** no fix owner yet — `data-scientist` next if a further rate-tightening pass or the
  §14.6 synthesis-only payload comparison is picked up; `tdd-engineer`/`coder` only once a fix
  shape is actually chosen. Per `ml.md` §14.7: acting on a fix now (wording or payload) would
  repeat this thread's own already-learned lesson (guessing a fix shape ahead of a stable rate
  estimate) — the rate just narrowed materially and a third wording attempt is explicitly not
  recommended.
- **Risks/RAM:** none — diagnosis only so far, no graph/schema surface.
- **Test strategy:** if picked up again, the cheapest next step is **not** another full-conversation
  live pass at the isolated condition — `ml.md` §14.6's fixed-context synthesis-only harness design
  (replays a captured tool result, drives only the final completion) is both cheaper per rep and
  the right seam for a payload-shape A/B, should one be attempted. A further n≈30-40 full-conversation
  pass at Condition A's exact prompt would also narrow the pooled CI (currently 4.3-21.4%) if a
  payload-agnostic rate estimate is wanted first.
- **Closed, not open — no further action needed:** the `analyst`-flagged `minPrice` "more than $X"
  regression gap (`docs/reviews/salesperson-tool-reliability-impl3.md`) is now confirmed live at
  100% (11/11, CI 74.1-100%, `ml.md` §14.5) — the shipped K-057 fix's inclusive-bound guidance
  holds symmetrically in both price directions.

### K-062 — `salesperson@v5` sometimes states the wrong reason for a correctly-held write call, even though the correct reason was handed back to it

- **Status:** 🟡 in-progress — both candidate fix levers evaluated live and rejected (one no-effect, one actively harmful); no fix shipped, closed pending only a re-worded lever (a), 2026-08-31

> **Why it exists.** Originally found at 2/24 (8.3%, Wilson CI 2.3-25.8%) in K-061's diagnosis
> pass: the model telling the customer an unrelated `add_to_cart` call was held because the
> product "was not recognized as a product" / "not recognized in the catalog" — factually wrong;
> the product is real and correctly catalogued, and K-058's guard's own held-call result
> (`executor.py:1030-1045`) states the *actual* reason verbatim back to the model ("was not
> mentioned anywhere in this turn's own message"). The model had the accurate explanation
> available and substituted a plausible-sounding wrong one. Distinct from K-061 (which is about
> the cart *state* being wrong); here the cart state is correct throughout and only the
> customer-facing explanation is wrong.
- **Rate history across four independent samples of the identical 3-turn script** (all
  `ml.md`, every candidate reply read in full, never regex-matched): 2/24 (8.3%, original
  disclosure) → 8/25 (32.0%, §15.4 re-screen) → round-5 dedicated diagnosis (§16, n=28): **strict**
  1/28 (3.6%, CI 0.6-17.7%), **broader** 5/28 (17.9%, CI 7.9-35.6%) → lever-eval's own fresh
  baseline arm (§18.3, n=28, run after the `temperature: 0` pin below): strict 0/28 (0.0%),
  broader 5/28 (17.9%) — a fourth independent sample landing on the *same* broader point estimate
  as the third by coincidence of sampling, not by design (same n, same taxonomy — the CI is
  exactly as wide). **`teco` reads the strict/broader split as the more load-bearing fact than any
  single point estimate**: no sample in this whole thread has ever produced the original exact
  filed phrasing at meaningful volume (0/28 in all three of §16's, and §18's own three arms'
  strict counts) — the true, currently-actionable rate is the broader one, high-single-digits to
  high-teens, still too wide to pin further without a fifth dedicated pass, which is not currently
  recommended (see Owner below).
- **A definitional gap contributes to the spread, not fully resolved:** strict vs. broader differ
  2-5x on the same samples. §15.4's own re-screen named its screen as "the §12.5 pattern" without
  re-stating the phrasing threshold, so which definition the 8.3%/32.0% figures actually used
  isn't fully recoverable. **This entry tracks both, explicitly, going forward.**
- **The precondition-occurrence rate (a K-058 hold firing on the held product at all) swings
  large and unpredictably, session-to-session *and* arm-to-arm within one pinned-temperature
  session** — this is now a load-bearing caution for reading any rate in this script family, not
  just K-062's own. Five independent measurements: §12.6 (unpinned) 14/24 (58.3%); §16.3
  (unpinned) 27/28 (96.4%); §18's own three arms, all under the **identical** pinned
  temperature/model/script, differing only in `systemPrompt` text: baseline 15/28 (53.6%), lever
  (a) 5/28 (17.9%), lever (b) 17/28 (60.7%) — baseline vs. lever (a) alone is non-overlapping
  (Fisher exact p≈0.011) despite sharing every variable except prompt wording. **The `temperature:
  0` pin (shipped this round, see below) did not narrow this swing** — §18.7 leaves open whether
  the driver is backend-level float nondeterminism surviving the pin, or a genuine causal effect
  of prompt length/content on turn-3 tool-call behavior; neither is resolved. Practical
  consequence for any future pass in this family: an occurrence-rate difference between two
  sessions or two prompt variants cannot by itself be read as evidence about the variable under
  test without a same-session, same-config comparison at higher n than 28, and even then only
  cautiously — this is why every rate in this entry is reported **conditional on occurrence**
  where that framing is available, not just unconditionally.
- **Mechanism lead — re-checking `view_cart` after a hold correlates with a correct reply —
  replicated a second time, independently, and still only correlational.** Round-5's original
  finding (§16.4, one-sided Fisher p≈0.010, 0/13 vs. 6/14) reproduced cleanly in the lever eval's
  own fresh baseline arm (§18.3, Fisher p≈0.0070, 0/8 defects when the model rechecked vs. 5/7 when
  it didn't) — two independent samples, same association, still not causally tested.
- **Both named candidate levers were evaluated live (`ml.md` §18, U2, n=28/arm, 84 replies read in
  full) and rejected — ship neither:**
  - **Lever (a) (`view_cart`-recheck nudge):** no detectable improvement in the
    conditional-on-occurrence broader-defect rate (40.0%, n=5, vs. baseline's 33.3%, n=15 — CIs
    overlap, Fisher p≈0.42 on the unconditional table). Its own mutation-tested compliance rate —
    whether the model actually rechecks `view_cart` after being told to — is weak: 40.0% (2/5).
    The eval is under-powered on this arm specifically (its own precondition-occurrence rate came
    in far lower than baseline's, 17.9% vs. 53.6%, itself part of the swing finding above), not
    flatly negative — a stronger, more directive wording is the one live option left (see Owner).
  - **Lever (b) (`systemPrompt` line naming the scenario):** actively **worse**. Conditional
    broader-defect rate rises from baseline's 33.3% to **88.2%** (n=17, Fisher p≈0.0028 on a
    same-occurrence-rate — therefore unconfounded — comparison). The added line supplies the model
    a correct-reason template it sometimes applies to the *wrong item pair* (4/15 defects: a novel
    item-swap confabulation not seen in baseline or lever (a)), and even where the reason-sentence
    lands correctly, the itemized cart-contents list immediately following it still omits the held
    item in most cases (10/15 defects) — getting the reason right did not fix the list. **Lever
    (b)'s general approach (name the scenario in prose) should not be retried with different
    wording** — the failure mode is the template-misapplication mechanism, not a wording accident.
- **The reproducibility fix is shipped, but its effect turned out narrower than expected:**
  `config/models.json` pins `temperature: 0` for `lmstudio/mistralai/ministral-3-3b`, mirroring
  the existing `qwen/qwen3-4b-2507` entry — confirmed via `ResolvedModel.params` resolution and
  204 green offline tests. It does **not**, on its own, reliably pin the precondition-occurrence
  rate (see the swing finding above) — narrower payoff than this entry originally expected, though
  still worth keeping (it removes temperature-sampling as *a* variable, even if not the dominant
  one) and still likely relevant to sibling defects in this script family (K-057/K-060/K-061).
- **Owner:** no fix owner right now — closed as "no fix warranted from current evidence," same
  shape as K-060. The only live option, if picked up: a **re-worded lever (a)** naming `view_cart`
  as the *first* required action after any `HELD` event (rather than "before your final reply"),
  with its own fresh targeted eval — not a larger-n rerun of this pass's own wording, and not a
  third wording guess ahead of that eval. Lever (b)'s prose-template approach is explicitly not to
  be revisited without a structurally different intervention.
- **Risks/RAM:** none — diagnosis and eval only, no shipped behavior change beyond the config pin.
- **Test strategy:** if a re-worded lever (a) is picked up, a targeted eval isolating its own
  effect on the `HELD`-then-reply path (both the unconditional and, more importantly, the
  conditional-on-occurrence rate), scored under both the strict and broader definitions above,
  before shipping — `tdd-engineer`/`coder` → `analyst` gating applies to the implementation once a
  lever earns a positive eval, not before.

### K-029 — Converge the seed def sources into `proof_defs.py` (+ the symmetric `decision` publish invariant)

- **Status:** 🔵 proposed — filed out of K-024, open item O-5 / gate m-9 / nit n-3

> **Why it exists.** The two seeded defs use **two different source conventions**, deliberately for
> the K-024 slice: `access-request@v1`'s spec is imported from `server/falkorchat/proof_defs.py`
> (so the seed script and the offline acceptance test provably cannot drift), while **`triage@v1`'s
> literal is still inline in `scripts/seed_workflows.sh`**. Moving `triage`'s def *during* K-024 was
> declined with a reason, since corrected by **K-034**: at the time, published defs were believed
> **create-only** (`MERGE … ON CREATE SET`) end to end, so a byte-diff introduced while relocating a
> **live** def was assumed silently swallowed. As of K-034 that is only true for a **property**-only
> byte-diff (e.g. a `config` field reformatted during the move) — it still silently no-ops, so K-029's
> planned before/after equality check remains load-bearing for that half. A **topology**-changing
> byte-diff (e.g. a retargeted transition introduced while relocating the literal) is now **rejected**
> (`409 WorkflowDefConflictError`, nothing written) rather than swallowed — safer, but a `409` mid-
> deploy is still worse than catching it in a pre-flight check, so the equality check stays this item's
> load-bearing safeguard either way. `reference`/`ws:<id>` can still go stale independently whenever
> one side was never re-published/re-materialized at all. That is a split-brain risk to take on its
> own, with its own verification, not as a rider on a feature slice.
- **Owner:** **`coder`**, with an explicit before/after equality check on the published def subgraph
  (not just "the script ran").
- **Scope:** (1) move `triage@v1`'s inline literal into `proof_defs.py` beside `ACCESS_REQUEST_DEF`,
  leaving `seed_workflows.sh` a pure driver over the service layer for **both** defs; (2) prove the
  move is byte-identical *in the graph*, which given create-only semantics means either verifying
  against a freshly published `reference` or bumping `triage`'s version in lockstep with
  `config.TRIGGER_DEF_KEY`/`TRIGGER_DEF_VERSION` (note `start_server.sh` neither forwards nor exports
  those two vars today — a version bump also needs a script change); (3) fold the `n-A` warning
  (`ACCESS_REQUEST_DEF`'s key set **is** `publish_workflow_def`'s keyword signature) into whatever
  shape both defs end up sharing.
- **Also carries nit n-3 — the symmetric `decision` publish invariant.** K-024 enforces
  "a `human`/`wait` step must declare `config.waitsForHuman: true`" at publish, but **not** its
  mirror: **a `decision` step whose outgoing transitions are *all* conditional and which does not
  declare `waitsForHuman` self-loops until the step budget fails the run.** It is documented as a
  warning in `falkor-chat/AGENTS.md` and deliberately left unenforced because the symmetric check
  would **retro-reject existing test fixtures** (`server/tests/test_services.py`) — the same
  blast-radius problem B-2 caused in K-024, which is precisely why it belongs in an item that can
  budget for the fixture edits.
- **Risks:** touching a live published def is the risk; there is no new graph surface and no RAM cost.
- **Test strategy:** a test that both defs come from importable constants; a publish-equality check
  over the def subgraph; if n-3 is implemented, one ordering pin (it must run **last**, like the other
  three invariants) plus the fixture edits it forces.

### K-030 — Allow zero-transition (single-step) workflow defs; guard the `UNWIND` instead of rejecting

- **Status:** 🔵 proposed — filed out of K-024 re-gate findings r-1/r-2

> **Why it exists.** `repository._PUBLISH_CYPHER` ends in a bare `UNWIND $transitions AS tr …
> RETURN …`. With `$transitions = []` the row stream **collapses** — after the `WorkflowDef`, its
> `Step`s and the `START` edge have already been written — so the caller's `res.result_set[0]` raises
> `IndexError` on a **partially written** def. Because publish is `MERGE … ON CREATE SET`, retrying
> the corrected spec on the same `(key, version)` is a **silent no-op on the half-written def**: the
> version is permanently wrong and cannot be repaired by re-publishing. This is the same empty-`UNWIND`
> class that `AGENTS.md` documents as *guarded* for the §4 mention write-block; this path was not
> guarded. K-024 U4b **closed the reachable route** with a `_validate_def_spec` rule (running last)
> that rejects a transition-less spec **before any repository call** — prevention, not a nicer
> exception.
- **What is still open (re-gate r-1):** the fix is **publish-only**. `services.materialize_def` →
  `repository.materialize_snapshot` (`repository.py:1397`) **reuses the same query shape** and performs
  **no** spec validation, so a def poisoned before U4b — or any zero-transition subgraph read back by
  `read_def_subgraph`, which returns `transitions: []` rather than `None` — is still an unguarded
  `IndexError`/500 on materialize. Low likelihood (materialize is fed by publish, now guarded), but the
  guard is **asymmetric**, and the docs/tests currently imply it isn't:
  `server/tests/test_services.py:916` seeds a `FakeRepo` def with `"transitions": []` and asserts
  materialize **succeeds** — true of the fake, and exactly the shape the real query rejects.
- **Accepted limitation to remove (re-gate r-2):** the U4b rule also **rejects a legitimate shape** —
  a genuine single-step def. All four doc sites state the workaround ("a terminal outcome is a step
  with no *outgoing* transition, never a def with none") but none records it as **debt**. Without a
  `K-` number the next person needing a one-step def will either fight the rule or bypass validation.
- **The known cheap remedy:** guard the trailing `UNWIND` in `_PUBLISH_CYPHER` (and therefore
  `materialize_snapshot`, which reuses it) with the **§4 empty-`UNWIND` `CASE` pattern** this codebase
  already relies on and documents as load-bearing — `UNWIND (CASE WHEN $transitions = [] THEN [null]
  ELSE $transitions END) AS tr` with a `FOREACH` that never filters — then **relax**
  `_validate_def_spec`'s rule, and drop the `transitions=[]` mitigation comments in `proof_defs.py`
  and `tests/test_process_input.py`.
- **Owner:** **`graph-dba`** (the query change needs a gate + a re-PROFILE: the guard must not turn the
  index-anchored publish plan into a scan) → **`coder`** for the service-layer relaxation and the
  fixture/doc cleanup.
- **Risks/RAM:** none — no new node, index or property; a query-shape change only. The risk is plan
  regression, which is what the re-PROFILE is for.
- **Test strategy:** a publish and a materialize of a genuine single-step, zero-transition def, both
  asserted to succeed *and* to leave a complete subgraph (steps + `START` + the returned row); the
  existing ordering pins for the other publish invariants must stay green.

### K-032 — Materialize the workflow def's **data-dependence overlay** (CPG-style READS/WRITES) for publish-time static analysis

- **Status:** 🔵 proposed — from a design conversation, 2026-07-22

> **The framing (Code Property Graph lens).** The def graph is already a control-flow graph:
> `(:Step)-[:TRANSITION {guard, order}]->(:Step)` is a guarded CFG, `HAS_STEP` is one-level AST
> containment, and `(:StepRun)-[:NEXT]->` is an executed CFG path. **What's missing is the
> data-dependence layer (DDG):** which `ctx`/`output` keys each step *reads* (via its `cmp`/`llm`
> guards and, for a `decision`/`human`, the keys it branches on) and which it *writes* (a `human`/
> `wait` step's `config.expects`, a step's declared outputs). That information is **not missing —
> it's trapped inside the opaque `guard`/`config` strings**, and `services._validate_def_spec` +
> `guards.validate_cmp` already walk the `cmp` guard tree at publish, so ~90% of the extraction pass
> exists and is currently thrown away. Materialize it as real edges and three otherwise-impossible
> checks become one-hop Cypher.
- **Why it's worth doing (the payoff).** Publish-time (not live-run) detection of:
  1. **Dangling read** — a guard reads a `ctx`/`output` key no upstream step writes. This is exactly
     the **un-enforced n-3 hazard** AGENTS.md documents (a `decision` step with all-conditional
     outgoing transitions and no `waitsForHuman` **self-loops to budget exhaustion**) — today a live
     discovery, turned into a `WorkflowDefSpecError` at seed time. Overlaps K-029's symmetric-invariant
     proposal; this is the graph-shaped way to get there.
  2. **Unreachable step / dead branch** — plain CFG reachability from `START`.
  3. **Change-impact / blast radius** — "I changed `submit`'s output shape; which downstream guards
     read it?" This matters **specifically because published defs are topology-immutable (K-034) and
     property-create-only**: a def edit costs a version bump + snapshot republish + a
     `reference`↔`ws:{id}` split-brain risk, so knowing the blast radius *before* the bump has real
     value here.
- **Hard constraints (fall out of locked decisions — non-negotiable in any plan):**
  - **Derive at publish, never parse in Cypher.** Rule 8 (`ctx`/`config`/`guard` opaque, never
    filtered in Cypher) holds *iff* publish is treated as a compile step — `joern-parse` builds
    overlays once, queries traverse edges; same contract. Extraction runs app-side in the publish
    validator; only the resulting edges hit the graph.
  - **Overlay edges built inside `_PUBLISH_CYPHER` and `materialize_snapshot`, same query.** A
    separately-written overlay on a `MERGE … ON CREATE SET` def is a **new split-brain axis** on top
    of the `reference`-vs-snapshot one — and per the K-030 note the materialize path still `IndexError`s
    after a partial write, so the overlay must ride the existing atomic publish, not a follow-up write.
  - **Static-only, on the def — never on `StepRun`.** The def graph is tens of nodes (overlay edges
    are single-digit multiples → RAM non-issue, the inverse of a repo CPG where AST/CFG/REACHING_DEF
    fan-out dominates). The run graph is thousands of nodes and RAM-bound; "why did *this run* branch
    here" is a join through `RAN`, not a second copy of the layer.
  - **Honest `READS_UNKNOWN` for what can't be derived statically** — an `agent`/`llm`-guard node
    whose reads aren't extractable gets an explicit marker (Joern marks indirect calls the same way).
    A **feature**: it says precisely which parts of a flow are analyzable vs. trust-the-model. Do
    **not** attempt a probabilistic DDG — an unsound dependence edge produces confident-wrong impact
    answers, worse than none.
- **Owner:** **`graph-dba`** gates the FalkorDB model first (the overlay labels/edge types, whether a
  `CtxKey`-style node is per-def or shared, indexes) → **`architect`** designs the publish-time
  extraction pass + the three validations → **`coder`**/**`tdd-engineer`**. A CPG-model design note
  would land at `falkor-chat/docs/plans/<slug>-graph.md` (graph-dba convention).
- **Scope sketch (to be designed, not decided here):** first slice = extract read/write sets from
  `cmp` guard paths (`ctx.`/`output.` roots) + `config.expects` at publish → materialize
  `(:Step)-[:READS]->` / `(:Step)-[:WRITES]->` a key node → add the **dangling-read** and
  **unreachable-step** publish validations (closes n-3 the graph way). `llm`-guard reads and the
  change-impact query are follow-on slices. No DDL beyond one node label + its index; no rule-8
  violation; no run-side cost.
- **Relationship to neighbours:** complements **K-031** (that exposes def *structure* for reading;
  this *analyzes* it), and overlaps **K-029**'s symmetric-`decision` invariant (K-029 proposes the
  rule; K-032 proposes the graph mechanism that could enforce it). Not an M3-green gate — M3 is ✅.
- **Risks/RAM:** negligible on the def side (see the static-only constraint). Real risk is *scope
  creep* toward a general expression/data-flow engine — the `expr` seam stays a `NotImplementedError`;
  this rides the existing closed `cmp` family only.
- **Test strategy:** offline contract tests — a published def reads back with the exact READS/WRITES
  overlay for its guards/`expects`; a def with a guard reading an unwritten key is **rejected at
  publish**; an unreachable step is **rejected at publish**; a step whose reads can't be derived
  carries `READS_UNKNOWN` rather than silently claiming zero reads.

### K-033 — Make `maxSteps` an exact cap (`>` → `>=` in `_drive_loop`)

- **Status:** 🔵 proposed — filed out of K-031, stakeholder decision OQ-1 "document now, fix later", 2026-07-24

> **Why it exists.** `maxSteps` does not mean what its name says. `executor._drive_loop` records a
> step and *then* checks `rec["stepCount"] > max_steps` — at `executor.py:734` (OUTCOME A, a guard
> fired) and `:751` (OUTCOME C, a legitimate self-loop). With `maxSteps: 2`: step 1 → `1 > 2` false;
> step 2 → `2 > 2` false; **step 3 runs**, `3 > 2` → fail. So the budget means *"at least N, then one
> more"*, and a run executes at most **`maxSteps + 1`** steps. Confirmed by reading and **pinned by a
> passing test** — `tests/test_executor.py:159`, `assert len(trail) == 4  # maxSteps=3 → the 4th
> advance trips the guard`. Harmless for the two proof defs (8/6/6 steps against `maxSteps: 24`), but
> it makes `maxSteps` unusable as an SLA or a cost budget, which is exactly what a caller reaches for
> it for. The real semantics are documented per the binding stakeholder decision: the rule in
> DESIGN §6.2 ("What `maxSteps` actually means"), plus two restatements, QUERIES §12.5's italic
> `stepCount > maxSteps` sentence and the `schemas.py:265-266` comment. This item is the **fix**.
- **The change is two characters, in two places** — `>` → `>=` at `executor.py:734` and `:751`.
  Everything else about this item is ceremony, and the ceremony is the reason it was deferred out of
  an observability slice rather than the difficulty of the edit.
- **Both sites are *inside* the SHA-locked `_drive_loop`** (`6cd35d650b5d` at `c0eeb348` —
  recompute with the DESIGN §6.2 recipe; earlier records quote `71055f756280`, the value before
  K-056). Landing it therefore costs:
  - a lock break + **re-lock ceremony**: recompute the SHA, then re-quote it everywhere it is
    asserted. Scope it with `grep -rn 6cd35d650b5d` rather than a count here — the number only
    grows;
  - **records that assert the SHA was unchanged during their own work must not be rewritten** —
    every `archived` plan/review that quotes it is a historical claim about its own delivery, true
    when written. The re-lock has to be expressed as *"as of K-033 the lock is `<new>`; earlier
    records quote the pre-K-033 value"* — as K-056's re-lock already left two values in the
    record. **Decide that framing before editing**; it is the item's only real design question.
  - **test edits**: `tests/test_executor.py:143-159` (the pinned count 4 → 3, and its explanatory
    comment), plus a sweep of `tests/test_process_flow.py`'s step accounting and the
    `access-request@v1` `maxSteps: 24` headroom;
  - **behavioural blast radius**: every existing run's effective budget shrinks by one.
- **There is no bundling opportunity left — settled 2026-08-25.** This item was filed hoping to
  ride the next change that legitimately broke the `_drive_loop` lock, plausibly K-027 item 2 (the
  terminal-node-must-post engine contract). K-027 closed 2026-08-21 and **item 2 shipped without
  breaking the lock** — it was implemented at `_run_agent_node`, outside it, exactly as this item's
  original scepticism predicted. K-033 now pays the full re-lock ceremony on its own, or the honest
  `maxSteps + 1` prose stays in its three places indefinitely. That is the decision to make; nothing is
  waiting on anything else.
- **Also decide (part of the item, not a separate one):** whether the *park* path (OUTCOME B,
  `executor.py:739-747`) and the terminal path stay deliberately unchecked. They are unchecked today
  by design — a parked run cannot self-drive — and K-031's documentation says so explicitly, so
  changing that is a second semantic decision, not a consequence of `>=`.
- **Owner:** **`tdd-engineer`** (a behaviour change pinned by an existing passing test is the
  test-first shape: flip the assertion red, then the operator) — with an **`architect`** call first
  **only** on the re-lock framing above, if the coordinator wants the archive-document question
  settled before code moves. No `graph-dba` gate: no Cypher, no DDL, no index.
- **Risks/RAM:** **none** — no new node type, label, property, index or vector dimension; no query
  changes. The risk is purely behavioural (every run's budget shrinks by one) and procedural (the
  lock/archive framing).
- **Test strategy:** flip `tests/test_executor.py:143-159` to assert exactly `maxSteps` advances
  (3, not 4) and watch it go red before the fix; add the boundary case at `maxSteps = 1`; assert the
  park path is still **not** budget-checked (a parked run at `stepCount == maxSteps` must stay
  `waiting`, not fail); re-run `tests/test_process_flow.py` and the `access-request@v1` acceptance
  flow to confirm the `maxSteps: 24` headroom still covers it.

### K-038 — `refreshRunPanel` has no mutex against overlapping poll-tick/submit-response invocations

- **Status:** 🔵 proposed — filed out of K-036's Wave 3+4 analyst re-review gate, `docs/reviews/web-api-coverage-impl.md` Pass 3, findings m6/m7, 2026-07-29

> **Why it exists.** Pass 3 fixed M1 (the destructive every-tick `renderWaitingForm` rebuild) and,
> while deep-tracing the fix per the task's own request, found two narrower, non-blocking races in
> the same run-panel poll/submit machinery — recorded there rather than chased at gate time, and
> filed here as this item per the K-036 close-out plan.
- **m6 — unordered concurrent `refreshRunPanel` calls; a stale response can transiently overwrite
  a fresher one.** `refreshRunPanel` (`web/app.js`) is not mutex-protected against overlapping
  invocations, and both `startRunPolling`'s periodic tick and `submitRunInput`'s post-submit call
  invoke it independently. If a tick's `refreshRunPanel` is still in flight
  (`Promise.all([GET run, GET step-runs])` awaiting) at the moment a submit resolves and triggers
  its own `refreshRunPanel`, both fetches race against the same `runId`, and whichever's
  `Promise.all` resolves *last* wins the render — regardless of which is fresher. A stale
  (pre-submit) response landing after the fresh one briefly shows an already-superseded step.
- **m7 — the same-step-key rebuild guard can't distinguish "still the same wait" from "revisited
  after an externally-driven round-trip this session's poll never observed."** The
  `state.runWaitingKey` guard (M1's fix) only resets when *this session's own* render observes a
  non-`waiting` status. If some other actor completes a full `waiting → running → waiting`
  round-trip on the *same* `atStepKey` entirely between two of this session's poll ticks, the key
  still matches on the next tick and the box stays hidden behind the early-return guard even
  though it's a genuinely new visit to that step.
- **Non-blocking, self-healing — carry this framing accurately.** Both require timing conditions
  well outside normal single-operator, human-typing-speed form use (a sub-`POLL_MS`, i.e. <3s,
  window for m6; an external actor plus a round-trip faster than one `POLL_MS` for m7), and both
  self-heal within one more `POLL_MS` (≤3s) tick — the next poll fetches true current state again
  and forces a correct rebuild either way. Neither loses user-entered input (unlike M1); neither is
  a permanent inconsistency.
- **Owner:** **`frontend-engineer`**, `web/app.js`.
- **Scope sketch (to be designed, not decided here):** m6 — a request-sequence token (stamp each
  `refreshRunPanel` call with an incrementing counter, ignore a response whose stamp is behind the
  latest issued) would close it; m7 — needs a server-supplied, monotonically-changing identifier
  per wait-instance (not just `atStepKey`) to distinguish "unchanged wait" from "revisited wait",
  which is a server-side surface change, not JS-only.
- **Risks/RAM:** none — web-only, no server/graph surface touched by m6; m7's full fix would need a
  new/changed field on the run-detail response, scoped by whoever picks this up, not decided here.
- **Test strategy:** a DOM-stub harness (the same shape Pass 2's fix verification used) driving two
  overlapping `refreshRunPanel` promises resolving out of order, asserting the later-issued one
  always wins regardless of resolution order (m6); an injected-clock or mocked-response test
  simulating an external round-trip between two ticks, asserting the panel still rebuilds (m7).

### K-040 — `POST /workflow-runs`'s request field is `version`, not `defVersion` — decide whether to rename for consistency

- **Status:** 🔵 proposed — found during a `tico` manual-verification pass, 2026-07-31

> **Why it exists.** `StartWorkflowRunIn` (`server/falkorchat/schemas.py:198-202`) declares the
> field as `version`, while the rest of the def/snapshot vocabulary — `WorkflowRun.defVersion`
> (DESIGN §6.2), the `GET /workflow-defs/{key}/versions/{version}` path segment name notwithstanding,
> and the general "def key + version" phrasing throughout `DESIGN.md` §14.4/§12 — uses `defVersion`.
> The mismatch is easy to get wrong by pattern-matching the graph model rather than the actual
> schema: it produced a real `422 Unprocessable Entity` in a first draft of
> `falkor-chat/docs/manuals/workflows.md`'s API walkthrough, caught only because a `qa-engineer`
> verification pass actually called the endpoint rather than composing the example from the schema
> next to the design doc. Already fixed in the manual (`docs/manuals/workflows.md`, 2026-07-31); this
> item is about the underlying inconsistency, not the doc.
- **The actual decision, not pre-judged here:** either (a) rename `StartWorkflowRunIn.version` →
  `defVersion` for consistency with the rest of the surface — a live API contract change, so it
  needs an assessment of what currently depends on `version` (the web UI does not call this route
  today per `docs/manuals/workflows.md`'s Walkthrough 4 note that it's API-only; MCP tools don't
  cover workflow runs either per DESIGN §15.2 — so the blast radius may be small, but that needs
  confirming, not assuming) — or (b) leave the field as-is and treat this as a documented,
  intentional naming divergence (a one-line callout at `DESIGN.md` §14.4 / `QUERIES.md` §12.12 would
  suffice). Both are legitimate; this item exists so the choice is made deliberately rather than by
  the next person guessing again.
- **Owner:** **`architect`** — assess the rename's blast radius and decide (a) vs (b); if (a),
  **`coder`**/`tdd-engineer` implements + updates every call site and doc reference.
- **Scope:** grep every caller of `POST /workflow-runs` (tests, scripts, docs, the manual) before
  deciding; if renaming, land the schema change, the `test_process_flow.py`/`test_services.py` call
  sites, and the `docs/manuals/workflows.md` example in the same change.
- **Risks/RAM:** none — no graph/DDL surface; purely a request-schema field name. The only risk is a
  silently-missed caller if the rename is chosen without the grep above.
- **Test strategy:** if renamed, flip the existing `test_process_flow.py` start-run assertions to the
  new field name (should go red first, confirming the old name is actually gone) plus a negative test
  that the old `version` name is rejected, not silently ignored.

### K-043 — `compose.yaml`/`Dockerfile` never verified against a real `docker build`/`docker compose`

- **Status:** 🔵 proposed — filed out of K-042 close, 2026-08-11

> **Why it exists.** K-042 Landing 1's L1-5 unit updated `compose.yaml` (the two config-file paths,
> a read-only bind mount of the shared overlay file, `host.docker.internal:host-gateway`) and
> `Dockerfile`-adjacent run instructions on the strength of static review only — no Docker toolchain
> was available anywhere in the coordination pipeline (agents, gates, or the QA acceptance pass), so
> the change was never exercised by an actual `docker build` / `docker compose up`. The risk is
> narrow (a bind-mount path typo or a missing `host.docker.internal` extra_hosts entry would only
> surface in a real container run) but real, and it's the one surface in K-042 that shipped unverified.
- **Owner:** **`devops`** — build the image, bring the stack up via `compose.yaml`, and confirm the
  server inside the container can resolve both config-file paths and reach LM Studio on the host via
  `host.docker.internal`.
- **Scope:** `docker build` against `falkor-chat/Dockerfile`; `docker compose up` against
  `falkor-chat/compose.yaml`; confirm the bind-mounted shared overlay file is readable at the path
  the container expects, and that a chat request round-trips to the host LM Studio instance.
- **Risks/RAM:** none — verification only, no design change expected unless the run surfaces a defect.
- **Test strategy:** a live manual run is the test; if it surfaces a defect, file a fix as its own
  follow-up rather than folding it into this item.

### K-072 — Per-request "provider down" short-circuit for REST batch ingestion

- **Status:** 🔵 proposed — filed out of K-067, `docs/plans/extract-transient-retry.md` §6 follow-up F-3 / review Pass 1 m-2, 2026-10-15

> **Why it exists.** `api.ingest_documents` puts every document's jobs on one sequential
> `BackgroundTasks` chain. In an outage, the K-067 liveness gate bounds the cost **per document**,
> not per request: each document's first faulting job burns its full retry budget before the gate
> can trip, so a 19-document batch costs ≈ 13–19 min of one worker token asleep, with every later
> document stuck in `processing` (review m-2; plan §6 R-4). The named option is one shared flag per
> chain: after one job exhausts its budget on a transient kind, later documents in the same chain
> make one attempt and no sleeps, turning the outage cost into one budget per request (plan F-3).
> Worth doing only if batch latency matters.
- **Owner:** `architect` (design) → `coder`/`tdd-engineer`.
- **Scope:** the REST batch chain only; the MCP path's per-job threads are unaffected.
- **Risks/RAM:** none in graph terms.
- **Test strategy:** an offline test with an always-transient fake provider over a multi-document
  batch, asserting one full budget per request, not per document.

### K-073 — Jobs of an already-failed document still make their first provider call, because the liveness gate is read only between attempts

- **Status:** 🔵 proposed — filed out of the D-3 review, `docs/reviews/extract-transient-retry2.md` O-1, 2026-10-17

> **Why it exists.** Once one job fails a document (K-051: one failure fails it), every remaining
> job of that document still runs attempt 1: `_safe_*` has no status check, and the K-067 liveness
> gate (`Repository.chunk_document_is_processing`) is read only before and after each retry sleep
> (`docs/plans/extract-transient-retry.md` §3.5). Each of those calls is wasted, and under LM
> Studio's one-model-at-a-time JIT swapping each one adds a swap — the trigger of the failures in
> the first place. The 2026-10-17 re-drive log shows such jobs failing transiently and then
> abandoning at the pre-sleep gate read (review O-1). Not a defect: it is the specified design.
> The review's candidate is one gate read before attempt 1. The finding is **inferred** from the
> code; the log cannot show how many of those calls began after the document had failed.
- **Owner:** `architect` (decide whether the pre-attempt read is worth it) → `tdd-engineer`.
- **Risks/RAM:** a pre-attempt read moves the gate onto the success path — one more indexed read
  per job, where today it costs nothing until a job fails (plan §6 R-7).
- **Test strategy:** an offline test where a sibling has already failed the document: the job
  makes no provider call and still reports exactly once.

### K-076 — Entity fuzzy query: symbol-only names make junk suggestions, and `\`-escaped punctuation misses its own name

- **Status:** 🔵 proposed — `docs/reviews/fusion-fuzzy-escape.md` Pass 2, P2-1/P2-2, 2026-10-17

> **Why it exists.** Two minor gaps left by K-068's `fusion._fuzzy_query`, both measured live and
> deliberately not fixed in that change. (1) A name with no letter or digit but non-ASCII symbols
> (`∅`, `…`, `→`) builds a one-character fuzzy term: in `ws:agent-team` such a term matches 802
> entities, and for the real `Concept` `∅` the top candidate is `Auth ✔`, so a junk pending
> `SAME_AS` suggestion is written. Not a regression — the pre-K-068 code sent the same `%∅%`.
> (2) The builder deletes every `\`, but the index keeps `\<punct>` as a literal inside the term,
> so `a\-b`, `re\.compile` and `a\%b` miss their own stored name. Zero real misses today.

- **Owner:** `tdd-engineer` (failing test first).
- **Scope:** (1) drop tokens with no letter or digit — trades recall on symbol-only names for no
  junk suggestions, so confirm the trade first; decoy test: seed `∅` plus a same-type `Auth ✔`
  and assert `Auth ✔` is not returned. (2) keep a `\` that precedes ASCII punctuation, delete any
  other; add an `aa\<p>bb` axis to the live coverage test. The review's probes and a tested patch
  for each are in the review's Pass 2.
- **Risks/RAM:** none — query-construction change only.

### K-064 — `find_update_shortlist`'s title-fuzzy signal uses implicit-AND token combination, far narrower than its own docstring implies

- **Status:** 🔵 proposed — filed out of `document-ingestion2` Stage E QA pass, `docs/test-reports/document-ingestion2-report.md` Defect 2, 2026-09-13

> **Why it exists.** `repository.find_update_shortlist`'s title-fuzzy RediSearch query joins one
> `%token%` term per title word with a space, which RediSearch combines via implicit AND — a
> candidate's title must fuzzy-match **every** token of the new document's title to surface at
> all. Live-confirmed: a document titled `"Beta Doc"` was never shortlisted against a query title
> of `"Beta Doc v2 clean title"`, even though both share two distinctive words. Any ordinary
> revision suffix ("v2", "Draft", "Final", "Updated") defeats the signal for its own predecessor
> unless the predecessor's title happens to already contain that exact word. This is narrower than
> plan §3.4's complementary title signal implies, and `Repository.find_update_shortlist`'s docstring
> says only "One `%token%` fuzzy term per title word" and does not say the terms are AND-ed — a
> reasonable reader expects any shared distinctive word to shortlist a candidate for the precise
> Jaccard check to then judge.
>
> **It is the complementary signal, not the only one.** The LSH band lookup is the primary net and
> title-fuzzy the complement (ML note §4.1). The ingest write stores every new document's bands
> (QUERIES §14.9), so the band lookup can shortlist a near-duplicate whatever its title; a document
> ingested before that carries bands only once `scripts/backfill_document_lsh_bands.sh --apply`
> has run on its workspace, and until then title-fuzzy alone can shortlist it. So this narrowness
> costs recall where a revision's text has drifted too far to share a band but its title still
> shares words — and, before the backfill, on every older predecessor. Stage E's live AC-2 passes
> (report TP-04, TP-07) reused the predecessor's title and predate stored bands, so they exercised
> only the title lookup.
>
> **The decision is a design call, not a mechanical fix**: explicit-OR the per-token fuzzy terms
> (`%tok1%|%tok2%|...`) trades recall up against precision down (a title sharing just one common
> word, e.g. "Report", would now shortlist against unrelated documents; the exact-Jaccard check
> downstream re-filters the shortlist, but it is not zero-cost, and the shortlist's `LIMIT` can
> crowd out the true predecessor); dropping to a smaller, more distinctive token
> subset is the other named option. Route to `data-scientist` for a method opinion (RAG/candidate-
> generation recall/precision trade-off, squarely its lane) before `coder`/`tdd-engineer`
> implements — this is exactly the "reviewer's suggested fix is a finding to judge, not an
> instruction to apply" case: the QA report's own two options are plausible, not a decided answer.
>
> **Related:** the entity-name path (`fusion._fuzzy_query`) no longer crashes on punctuation
> (K-068, `HISTORY.md` 2026-10-17). It now builds its terms the way the index tokenizes the name,
> so it adds terms only where the index holds them too. The title path still strips per token
> (`_escape_fuzzy_token`, `HISTORY.md` 2026-09-13); like the entity path, it drops
> underscore-only tokens (K-075, `HISTORY.md` 2026-10-17). Both paths still AND their terms.
> One input for the OR-vs-subset call, if it is ever extended to fusion: a stored glued name (`modelbench`) can be missed by a punctuated new name (`model-bench`)
> under index-aligned tokens, though stripping would have found it.
- **Owner:** **`data-scientist`** (method note) → **`coder`**/**`tdd-engineer`** (implementation).
- **Scope:** `falkor-chat/server/falkorchat/repository.py`'s `find_update_shortlist` title-fuzzy
  branch only; `fusion._fuzzy_query` (entity-name matching) shares the same implicit-AND shape but
  is out of this item's scope — note it as a related, unaddressed instance if picked up.
- **Risks/RAM:** none — query-construction change only, no schema/index change.
- **Test strategy:** a live-driven regression case with a title carrying an ordinary revision
  suffix (mirroring Stage E's `"Beta Doc"` / `"Beta Doc v2 clean title"` pair) must shortlist the
  predecessor after the fix; a hard-negative case (two titles sharing only a common stopword-ish
  term) should not flood the shortlist — both belong in `test_repository.py` plus a
  `test_queries.sh` addition per the plan's own "every new Cypher shape raises the baseline" rule.

Filed from the Cyber storefront build (`GAL-F0081`), highest priority first (`GAL-I01-D0017` to
`GAL-I02-K0114`). A change to the shop agent's prompt, checks, tools or model needs a new full paid run
before the measured result holds again.

### GAL-I01-D0017 — The shop: the agent removes a product when asked which one is cheapest

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-report.md` (defects 7 and 10)
- **Priority:** high
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/proof_defs.py`, `falkor-chat/server/falkorchat/shop_turn.py`

Asked in Portuguese which product in the cart is the cheapest, the agent removes a product, and the
dearest one; the reply says "Removed: …" and an order placed afterwards goes without it. Seen once in the
216 conversations of the measured run, which is once in its 18 long chats that ask this. The same question
otherwise gets the whole cart with its prices and no product name. Any change to the shop agent's prompt,
checks, tools or model voids that run's result, which only a new paid run restores.

- **Done when:** a question about the cart changes nothing in it, and "which is the cheapest in my cart?" is answered with the product's name, in English, Portuguese and Spanish.
- **Owner:** `architect`, then `coder`.

### GAL-I01-D0018 — The shop: a visitor's answer to a question of the shop can end with nothing done

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-report.md` (defect 5) and `docs/reviews/cyber-storefront-impl.md` (AP-1, AP-5, TB-5)
- **Priority:** high
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/shop_turn.py`, `falkor-chat/server/falkorchat/shop_refusals.py`

- After a "yes" to an offer the agent can offer or announce the same again instead of adding. The shop
  sends such a message back once in a turn, and only if the agent marks it as an offer; a second repeat
  reaches the visitor with nothing added.
- A partial answer counts as an answer for every product that the question names: after "Shall I add
  …, … and …?", "only the hub" leaves the agent free to add the others.
- An addition that the shop holds back to ask about is lost without a word if the same turn also calls
  for the order, while the text given to the agent says that the shop will ask.
- Common phone ways of saying no to the order question are not recognised and stay with the agent:
  "No thx", "No 😊", "dont", "i dont want it", "não, deixa", "déjalo".

- **Done when:** each of the four has a test: the agreed product is added or the visitor is told that it was not, only the products the answer picks can be added, a held addition is asked about or reported, and the listed phrases hold the order.
- **Owner:** `tdd-engineer`.

### GAL-I02-K0113 — The shop asks for a second yes on most requests to add

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-report.md` (beside the limits) and `docs/plans/cyber-storefront-coordination.md` (F6)
- **Priority:** high
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/proof_defs.py`, `falkor-chat/server/falkorchat/shop_turn.py`, `falkor-chat/server/falkorchat/shop_replies.py`

In the measured run 161 of 270 requests to add something (60%) got "Shall I add …?" or "Add … more?"
and needed a second "yes": English 68 of 90, Portuguese 45 of 90, Spanish 48 of 90. The rules count no
fault for it; a demo audience notices it. The order has a similar doubled step: the shop says "I will
place the order once I have it" about the address, and after receiving it asks "Shall I place this
order?". An order without the visitor's agreement stays impossible. How seldom the shop should ask is
the stakeholder's decision.

- **Done when:** the stakeholder has decided when the shop asks before adding; the share of requests that need a second "yes" is measured against that decision without more wrong cart changes; and the address question promises no order that still needs a "yes".
- **Owner:** `tico` (decision), then `architect`.

### GAL-I01-D0019 — The shop: the question which product to take out does not say what it holds

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-acceptance-report.md` and `docs/reviews/cyber-storefront-impl.md` (CY-13, CY-14)
- **Priority:** medium
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/shop_turn.py`, `falkor-chat/server/falkorchat/shop_replies.py`, `falkor-chat/server/tests/test_shop_alone.py`

- An order held for an unanswered "which one should I remove?" is answered only with "Do you mean … or
  …?". It does not say that this is about removing, or that nothing is ordered yet.
- The visitor removes one of the two by a click and then adds one of them in chat: the answered question
  comes back and holds the next order once. The cart is compared only after the addition, which has
  filled the gap; `_open_which` does not compare it at the turn's start.
- No test holds that adding another product leaves the question open, or that a later word for removing
  turns a repeated question into a wish.

- **Done when:** the reply that holds an order says that nothing was ordered and what the question is about, in the three languages; the click-then-add sequence asks nothing; and the two missing tests exist.
- **Owner:** `tdd-engineer`.

### GAL-I01-D0020 — The shop: some replies do not fit what the visitor asked

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-report.md` (defects 3, 4, 8 and 9) and `docs/test-reports/cyber-storefront-acceptance-report.md` (D8)
- **Priority:** medium
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/proof_defs.py`, `falkor-chat/server/falkorchat/shop_turn.py`

- A closing question that does not fit: "Which product do you mean?" after a greeting or a complete
  list, "Which address should I save?" after a question on delivery days, an offer to add after a
  question about a product. A "yes" to "Add 1 more?" there would add one that nobody asked for.
- A lead-in ends with a colon and nothing follows ("Here they are:" below the list it means).
- "What was the very first thing I asked you?" gets the cart.
- "Do you have any periféricos?" in an English chat can list all 15 products, because the agent asks the
  catalogue for no category; its own sentence below names the right four.

- **Done when:** replays of these cases show no closing question that offers or asks what the visitor did not raise, no reply ending on a bare lead-in, an honest answer to the question about the first message, and a list of only the peripherals for the mixed-language question.
- **Owner:** `architect`, then `coder`.

### GAL-I01-D0021 — The shop pages: reset during a slow answer, unnamed conversation, order-line order

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/plans/cyber-storefront-coordination.md` (F-1, F-2), `docs/reviews/cyber-storefront-impl.md` (the message id and `visit`, AP-6) and the acceptance report (D3)
- **Priority:** medium
- **Depends on:** none
- **Touches:** `salesperson/src/api/endpoints.ts`, `salesperson/src/chat/shopFacts.ts`, `falkor-chat/server/falkorchat/storefront_api.py`, `falkor-chat/server/falkorchat/storefront.py`

- "Reset my session" while the model is silent: the page gives up after 20 s and the server waits up to
  30 s. Early in the silence nothing is reset; later the page says "could not confirm" and the reset
  still comes, removing what was added in between.
- An order lists its products in another order than the cart did. Amounts are right.
- `POST /shop/api/messages` carries no `visit` and no message id. A message sent just as another tab
  resets the session lands in the new conversation, and the page cannot repeat a lost one safely.
- The page takes some sentences of the agent ("How many of each would you like?") for the shop's, which
  only changes the note shown below a failed turn.

- **Done when:** the page and the server agree on whether a reset happened; receipt and order page list products as the cart did; a message from before a reset is refused and a repeated one is stored once; the note below a failed turn is right for the quoted sentences.
- **Owner:** `frontend-engineer` (pages), `coder` (server).

### GAL-I01-D0024 — The shop: one visitor message can get two replies

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-acceptance-report.md` (D6)
- **Priority:** low
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/shop_turn.py`, `falkor-chat/server/falkorchat/executor.py`

The agent can ask to post a message twice in one turn, and each one is posted: the sentence about the
catalogue appeared twice, the second time with a wrong number of products. Seen in 1 of 1,538 paid
messages. Replies about cart and order are written once by the shop, so only the agent's own sentences
are concerned.

- **Done when:** a turn in which the agent posts twice shows the visitor one reply, and nothing the shop has to show is lost with the second.
- **Owner:** `tdd-engineer`.

### GAL-I01-D0025 — The shop: the agent's words below the product list miscount, rename or repeat it

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/test-reports/cyber-storefront-acceptance-report.md` (D7, D9, D10)
- **Priority:** low
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/proof_defs.py`, `falkor-chat/server/falkorchat/shop_turn.py`, `falkor-chat/server/falkorchat/shop_checks.py`

Under the shop's exact list, asked "What products do you have?", the agent's own sentences can:

- give a wrong number of products ("14" for 15);
- call products by everyday words ("ratón, teclado, webcam, alfombrilla"), which the stakeholder's
  decision of 2026-12-27 does not allow there (FR-16, AC-16);
- name all 15 again, as a second list or inside a sentence.

The shop drops only lines that copy its own list, and its checks pass the wrong number and the everyday
words.

- **Done when:** under a list from the shop the visitor reads no count that differs from it, no product under another name and no second listing, in English, Portuguese and Spanish.
- **Owner:** `architect`, then `coder`.

### GAL-I01-D0022 — The shop: the agent's add has no upper limit and a huge cart slows the reply checks

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/reviews/cyber-storefront-impl.md` (RG-5)
- **Priority:** low for the demo, high before strangers use the shop
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/tools.py`, `falkor-chat/server/falkorchat/shop_checks.py`

A click adds at most 20; `add_to_cart`, the agent's tool, takes any positive quantity. The amount check
builds a set of every multiple up to the quantity in the cart, so with 3,000,000 of one product each
checked sentence takes seconds and hundreds of megabytes, and a larger number can exhaust the machine.

- **Done when:** the chat cannot put more of a product in the cart than the page allows, or a stated higher limit, and a check over the largest allowed cart costs about what it costs for a small one.
- **Owner:** `coder`.

### GAL-I01-D0023 — The shop's sentence checks reject right sentences and leave an untrue remainder

- **Status:** 🔵 proposed — filed 2027-01-01 from `docs/reviews/cyber-storefront-impl.md` (RG-6 to RG-10) and `docs/plans/cyber-storefront-coordination.md`
- **Priority:** low
- **Depends on:** none
- **Touches:** `falkor-chat/server/falkorchat/shop_checks.py`

Rejected although right: the former fee ("You no longer pay the $15 for shipping"), "over $150" said of
a total above it, "two cameras and the mouse", a suggested list with quantities and no heading, and
"$2000" for a visitor's "até 2 mil". After a cut comparison a sentence such as "It costs less than the
mouse." can stay with nothing to refer to. The checks are known to miss their limits in both directions
(report, "The automatic checks miss their limits"); this item covers only these cases.

- **Done when:** the quoted sentences are tests that pass, and no cut leaves a sentence that begins by referring to the one removed.
- **Owner:** `tdd-engineer`.

### GAL-I02-K0114 — The shop: small gaps in the load, rehearsal and reading tools

- **Status:** 🔵 proposed — filed 2027-01-01 from the acceptance report (D2), `docs/reviews/cyber-storefront-impl.md` (TB-6) and `docs/plans/cyber-storefront-coordination.md`
- **Priority:** low
- **Depends on:** none
- **Touches:** `salesperson/scripts/load_demo.py`, `salesperson/scripts/dry_run.py`, `salesperson/scripts/agent_run.py`, `salesperson/scripts/facts_blocks.py`, `salesperson/scripts/paid_run.py`

- `load_demo.py` clicks nothing and detects mixed-up visitors only by name. The script that does both,
  `visitors.py`, is only in the build's work folder, not in the repository.
- `dry_run.py` reads every result starting "Not sent." as a request to rewrite; when the agent then acts
  instead of writing, rehearsal case 45 reports a difference.
- `agent_run.py` counts a sentence shortened at its end as cut "from a sentence on".
- `owed` in `facts_blocks.py` reports a missing question after a clear "no" when the agent only looked at
  the cart, although the shop rightly asks nothing.
- By a reviewer's reading, not reproduced for this item: the paid runner stops on a right order after
  order held, checkout button, a turn without reply and "yes".

- **Done when:** each point is fixed with a test, or dropped with a reason.
- **Owner:** `coder`.

## Deferred — M2.5 hardening track

Auth + real-time. Not on the M5 path; no scheduled start.

### K-016 — Real auth/tenancy replacing the hardcoded `get_context` seam

- **Status:** 🔵 proposed — M2.5, deferred
- **Milestone:** M2.5
- **Owner:** **`architect`** (design pass — designs the auth mechanism *per* the authoritative-identity decision, now
  resolved: the `identity` graph is authoritative/standalone, DESIGN §1.2) → **`tdd-engineer`** (implement the resolved `get_context`).
- **Inputs/prereqs:** the identity source-of-truth is **decided** (identity graph authoritative/standalone; DESIGN §1.2) —
  K-016 no longer needs the user for that axis; it implements per that decision. Localized by design — only
  `config.get_context` changes (`config.py:43`); everything below already parameterized on `ws`/`actor`.
- **Scope:** token → (user, workspace claim) resolution replacing hardcoded `ws=acme/user=u1`; wire the `identity`
  graph per the §1.2 authoritative-identity decision; keep or replace MCP's `frm`-ignoring rule with authenticated agent identity.
- **Done-condition:** `get_context` resolves a real principal from a credential; multi-tenant isolation test; pytest green.
- **Risks/RAM:** `identity` graph nodes (small). First real trust boundary — MCP endpoint is currently unauthenticated (§15.3).
- **Test strategy:** service/api tests with injected auth contexts; a cross-tenant isolation test.

### K-017 — Transport-level agent-actor path (K-007 QA carry-over)

- **Status:** 🔵 proposed — M2.5, deferred · depends on K-016
- **Milestone:** M2.5
- **Owner:** `qa-engineer` (+ small `tdd-engineer`/`coder` fold-in if MCP must express an authenticated agent actor).
- **Scope:** with auth able to express an *agent* principal, drive an external agent authoring over MCP/REST (the M1
  hardcoded seam couldn't) and verify authorship/role/provenance end-to-end.
- **Done-condition:** the K-007 QA carry-over closed — a report showing an externally-authenticated agent authoring
  first-class over the transport.
- **Risks/RAM:** none new. **Test strategy:** black-box over MCP with an agent credential.

### K-018 — Real-time push (Redis Pub/Sub → WebSocket/SSE)

- **Status:** 🔵 proposed — M2.5, deferred
- **Milestone:** M2.5
- **Owner:** **`architect`** (design: Pub/Sub fan-out topology; resolve the DESIGN §13 Bolt-vs-RESP gateway question
  here since it touches the transport) → **`coder`/`tdd-engineer`**.
- **Inputs/prereqs:** K-012/K-014 web client (swap polling → push).
- **Scope:** Redis Pub/Sub on message write → WebSocket/SSE endpoint on the same FastAPI process (§14.1: "slots onto
  the same service layer, no schema change") → web client subscribes instead of polling.
- **Done-condition:** a posted message appears in another client without a poll; graceful fallback to polling.
- **Risks/RAM:** no graph RAM; Pub/Sub is transient. Publish *after* the guarded §4 write commits, never inside it (atomicity rule).
- **Test strategy:** integration test of publish-on-write + a WebSocket client receiving it.
- **Related work (client-side polling alternative):** `mcp-monitor/` (`mcp-monitor/docs/requirements/mcp-monitor.md`) has shipped as a separate, polling-based watcher that detects MCP tool-result changes and launches commands — a distinct, complementary approach to K-018's server-side push. K-018 remains its own open item.

## Plan docs still to author

Every other plan named by a delivered item now exists; this is what is left.

| Path | For | Scope |
|---|---|---|
| `docs/plans/auth-tenancy.md` | K-016 (deferred) | Real auth replacing the `get_context` seam, per the §1.2 identity-authoritative decision. |
| `docs/plans/realtime-push.md` | K-018 (deferred) | Pub/Sub → WebSocket/SSE, resolving DESIGN §13's Bolt-vs-RESP question. |

> Both slugs were previously listed as `m2-auth-tenancy.md` / `m2-realtime.md`. Renamed here before
> creation: root `AGENTS.md`'s filename grammar forbids a new document's basename beginning with
> `m<digit>`, and neither topic *is* a milestone.

## Parking lot / ideas

### GAL-F0029 — Verify the K-009 GitHub Action goes green on first push

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

The workflow is path-filtered
(`.github/workflows/falkor-chat.yml`) and uses a FalkorDB service container. Note the CI baseline echoes in its comments (75/92) predate K-007/K-010's 110/126 — the suites
themselves are the source of truth. (K-019 fixes the README/DESIGN body numbers; the CI comments are separate.)

### GAL-F0030 — File upstream FalkorDB issues (K-007 OQ6, recommended to the user)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

File upstream FalkorDB issues (K-007 OQ6, recommended to the user): `GRAPH.MEMORY USAGE` under-reports vector-index
memory; one-shot instant-timeout anomaly after a long override run.

### GAL-F0031 — Per-endpoint response schemas (QA, recommended three times now)

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

Per-endpoint response schemas (QA, recommended three times now): full-thread / since-reads / search each carry a
different field subset (all documented/intentional) — a declared schema per endpoint would make the contract testable
and stop accretion. **The repo is deliberately on a mixed convention today.** The three §11 structure/diff routes
declare `response_model=` (`WorkflowDefStructureOut` / `WorkflowDiffOut`, `schemas.py`) with exact-key-set contract
tests; no pre-existing route does. The non-retrofit is deliberate, not pending — FastAPI's `response_model` *filters*
undeclared fields, so a wrong model silently drops a field the web client reads, which makes a bulk retrofit riskier
than the accretion it would stop. The §11 routes are the worked precedent for an eventual per-route retrofit.

### GAL-F0032 — Opportunistic nit — re-slug the K-031 implementation review

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

(recorded, **not** scheduled work).
It is filed under the slug `k031-structure-read-impl`, while the rest of its family — the plan and
the plan review — uses `workflow-def-structure-read`. The filename grammar's family rule (*the same
slug across several kinds **is** the family; a downstream document inventing a new slug is a
defect*) is therefore broken by one member. Correcting it to `workflow-def-structure-read-impl`
spans **four files** as of 2026-08-25 (this backlog, `docs/HISTORY.md`,
`docs/plans/m3-followups-coordination.md`, `docs/plans/workflow-republish-semantics.md`) — check
with `grep -rln k031-structure-read-impl docs/` rather than trusting that count. Fold it into a
change that already opens them; it does not earn a change of its own, and renames in this repo are
forward-only by ruling.

### GAL-F0033 — DESIGN §13 open questions — resolve as their milestones arrive

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

DESIGN §13 open questions — resolve as their milestones arrive: message/embedding retention
under the always-in-RAM constraint, and cross-workspace analytics (app-layer fan-out vs. an
`analytics` rollup graph). Both are homed here, not as items, because neither has a trigger or an
owner yet; promote one to a `K-` item when a workspace's size or a reporting need forces it. Of the
other two §13 questions, the push gateway's transport has an item (K-018), and the `GRAPH.CONFIG`
values are resolved (DESIGN §10; `docs/HISTORY.md` 2026-11-20, K-098).

### GAL-F0034 — WSL2 memory cap for the 16GB host

- **Status:** 🔵 proposed — parking-lot origin; owner confirms status

(parked, not applied per user 2026-07-18) — WSL2 runs uncapped at its 8GB
default (50% of the 16GB host) with `autoMemoryReclaim` off, overcommitting host RAM alongside Windows-side LM Studio;
likely root cause of the recent memory-overload crashes. Parked fix: set `memory=6GB` + `swap=4GB` +
`autoMemoryReclaim=gradual` in `C:\Users\<winuser>\.wslconfig` (keep `networkingMode=mirrored`), then `wsl --shutdown`.
Full diagnostic + apply procedure: `docs/plans/wsl2-memory-diagnostic.md`. Un-park (apply) if the crashes recur —
verdict was confirmed-by-defaults, not reproduced live (FalkorDB was down during the diagnostic).
