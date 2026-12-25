# Cyber storefront graph queries: review

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0081

## Scope and verdict

Reviewed: `docs/plans/cyber-storefront-graph.md` (uncommitted, G1 to G8), against `docs/plans/cyber-storefront.md` (version 5, and the version 6 interfaces that landed during this review), FR-4, FR-8, FR-13, FR-14 with their ACs, and today's `repository.py`, `services.py`, `storefront.py`, `tools.py`, `executor.py` at `f799d87b`.

**Verdict: needs changes.** There is no blocker: every query does what its result table says. But U3 would build three gaps from this text (M-1 to M-3): a second order on one confirmation, an order whose answer is lost, and an order at a price that was not shown. G1 is ready for U2 part 2 once m-1 is in the text.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and the callers were read in the source.

How it was checked: all 18 Cypher blocks were taken from the note by script and run on `ws:u1a-review` and `reference-u1a-review` (module `41811`, bootstrapped by `bootstrap_schema.sh`, both deleted afterwards). Concurrent runs were started while a slow write held the graph. No pytest suite was run, because there is no code yet.

## Findings

### Major

**M-1. One confirmation can place two orders (G4). Verified.**
The query checks that the lines are in the cart, not that the confirmation is still unused. Run: cart 2 × A with a summary; order 2 × A gives `placed`; the visitor clicks "+2"; the same lines under a new `orderId` give `placed` again. Two orders, one "yes". The plan's rule does not stop it either: it compares the live cart with "the summary stored before this turn", which the turn holds in memory, and the cart is again 2 × A. A second call in one turn does reach the service: the executor's repeat guard covers only the tools in `_WRITE_TARGET_ARG`, and `place_order` is not one (`executor.py`, `_handle_tool_call`). It needs a repeated call and a click in between, so it is rare, but the query already clears the summary and can check it at no cost.

Replace in G4:
```cypher
     (NOT replayed AND size($lines) > 0 AND heldCount = size($lines)
      AND ($shown IS NULL OR coalesce(cart.shownSummary = $shown, false))) AS ok
```
Add `$shown` to the header line: `// $shown: the stored summary text the visitor agreed to; null only when ordering the live cart`. Add to "Checked in the query": "`Cart.shownSummary` is still `$shown`. Placing the order clears it, so one summary allows one order." Run with this change: first `placed`, second `cart_changed`, the first `orderId` again `replayed`; another or a cleared summary gives `cart_changed`; the index scans stay the same. The summary text survives `json.loads` and `json.dumps` unchanged if one helper writes both (checked with quotes, accents and `null`). One consequence to accept: if the agent posts a *new* summary earlier in the same turn, the order is refused and asked again.
Test for U3: the sequence above; it fails without the added line.

**M-2. An order whose answer is lost has no defined handling (G4). Verified for the query, traced for the service.**
The note says that a repeated call "must reuse the same `$orderId`", but the service creates that id inside `place_order`, so no caller can repeat it. The connection has a 10-second timeout and no automatic retry (`config.py`, `db.py`; the client's retry count is 0). Run: the client got `TimeoutError`, and the order was written and the cart emptied. A second call with a new id then gives `cart_changed` (as `lines=None`: `empty`), so the shop would say that nothing was ordered. The same id gives `replayed`.

Replace "If the call is ever repeated after a lost answer, it must reuse the same `$orderId`." by:
> If the query raises a redis `TimeoutError` or `ConnectionError`, `place_order` sends it once more with the same parameters, `$orderId` included. `placed` and `replayed` both mean that the order exists. If the second attempt also fails, the error is raised. The `order` returned is always read back with `get_order($orderId)`, never built from the lines: a `replayed` order holds the lines and prices of the first attempt.

Test for U3: a graph double that commits and then raises; the result is `placed`, with one order.

**M-3. A changed price is ordered without being shown (G4, "What is not atomic"). Verified for the query, traced for the rest.**
The service takes `[{productId, quantity}]` and prices it "from the catalogue now", so the shown price is lost before the last check. The query stores any price it is given. The note's reason, "only by re-seeding", carries less weight than before: today's seed sets the price only when it creates a product (`seed_catalog.sh`, `ON CREATE SET`), while the G1 seed updates it on every run. The turn's comparison with the summary narrows the gap to moments, but nothing in this note says it compares prices.

Replace the bullet "`lines` given: …" by:
> With a summary: its lines, `[{productId, quantity, unitPrice}]`, one entry per product. Name and price are read from the catalogue now. If a product is gone, or its price differs from the shown `unitPrice`, return `cart_changed` without running the query.

Replace in "What is not atomic": "An order takes the price read just before it" by "An order from a summary is refused if the price is no longer the one shown; the time between that read and the write remains". M-1 and M-3 together change the interface: `place_order(ctx, *, shown: dict | None = None)`, where `shown` is the stored summary, instead of `lines=None`. That is the `architect`'s to put in plan §4.

### Minor

**m-1. The G1 constraint check has no owner and no end. Order verified, the rest inferred.**
"Before the seed relies on it, … must show `OPERATIONAL`" does not say who waits, or what to do if it failed. A `reference` graph that was bootstrapped before this change has neither index nor constraint, and `seed_catalog.sh` run alone would seed it without protection. Add after that sentence:
> `seed_catalog.sh` checks this before it writes: it polls for up to 10 seconds, and stops with "run `bootstrap_schema.sh` first" if the `ProductText` row is missing, `FAILED` or still pending.

Also replace "Other numbers mean a repeated id in the file." by "Other numbers mean a repeated id, or a product without texts (it is written but not counted)." Run: one product with `texts: []` returns `0, 0`.

**m-2. `badge: ""` returns only the products without a badge (G1). Verified: 11 of 15.**
Models have sent `""` for "any" before; `repository.filter_products` treats a blank category as omitted for that reason. `"New"` finds nothing. Add below the filter query:
> The repository sends `$badge` stripped and in lower case, and `null` when it is blank, as it does for `category`.

**m-3. G2 can answer `applied` when nothing was written. Verified.**
With `$opId` `null` and at least one stored `opId`, `null IN [...]` is `null`: nothing is written, but the answer is `applied`. On a cart without `opId`s the query raises an error instead. An `$op` other than `add` acts as `remove` (tried with `"set"` and `null`), and a negative or fractional quantity is stored. Replace the last lines by:
```cypher
RETURN CASE WHEN NOT sameVisit THEN 'other_visit'
            WHEN seen THEN 'repeat'
            WHEN go THEN 'applied'
            ELSE 'invalid' END AS outcome,
       CASE WHEN go THEN after ELSE before END AS quantity
```
Replace "Values outside 1 to 20 are a `422`." by "Before the query, `click_cart` raises `ValueError` unless `op_id` is a non-empty string of at most 64 characters, `op` is `add` or `remove`, and `quantity` is a whole number from 1 to 20 (`null` only with `remove`). The route answers `422` for the same cases. `invalid` is a programming error." Run: `null` now gives `invalid`; applied, repeat, other visit and whole-line removal are unchanged.

**m-4. The 20-`opId` limit counts the visitor's clicks, but a page only sees its own. Verified for the query, inferred for the browser.**
The credential is in `localStorage`, so two tabs share one cart. Plan version 6 withdraws "Try again" after a later click *of that page*; 20 clicks in another tab still let a retry apply twice (run: quantity 2 instead of 1). Replace `[-20..]` by `[-200..]`, and the "Only the last 20" bullet by:
> **Only the last 200 `opId`s are known;** a click retried after 200 newer ones is applied again. The page withdraws "Try again" as soon as a later click is answered (plan §3.2), so this could only come from clicks in another tab.

Run with 200: the oldest is still a `repeat`, under 6 ms per click. The plan's "20" changes with it.

**m-5. A catalogue row without texts breaks the whole catalogue (G1). Verified for the query, inferred for the service.**
`specs` is then `null` and `json.loads(None)` raises, so `GET /catalog` fails for all products. That is the state of a graph after the code is updated and before it is re-seeded. Replace "The service turns `specs` into a list with `json.loads`." by "The service turns `specs` into a list with `json.loads`, and `null` into `[]`."

**m-6. "What is not atomic" is incomplete. Traced.** Besides M-2 and M-3, add these rows:

| Steps | If something happens in between |
|---|---|
| checkout or a language change reads the cart and `language_state`, then G5 or G6 writes text and summary | a click in between leaves both showing the older cart. "Yes" then finds another cart, shows it and asks again |
| a click, then `get_cart` for the answer | the cart may already hold a later change; it is right, and may differ from the query's `quantity` |
| `place_order` without a summary reads the cart, then orders | an addition stays in the cart; a removal gives `cart_changed` |

**m-7. The note and plan version 6 now disagree on interfaces. Verified.**
`rewrite_opener` returns `{outcome, openerMsgId}` in the plan, not a boolean. In G6, remove the `True`/`False` column and the sentence "Because `False` has several meanings, …". In "Changes to the plan's interfaces", keep only what the plan does not have yet. G8 is no longer "optional", and the intro should say "G1 to G8".

**m-8. For the plan: `PlaceOrderTool` has no reply for `cart_changed`. Verified.**
U3's row asks for "the same replies as today", but today's tool knows only "empty" and a receipt (`tools.py`, `PlaceOrderTool.run`). Between U3 and U5b a model reads whatever U3 invents. Suggested wording for the plan's U3 row: "`cart_changed` answers: `Nothing was ordered: the cart changed just now. Call view_cart and ask the customer to confirm.`"

## What is solid

All verified by the runs above unless marked otherwise.

- **G2.** Eight equal clicks at once: 1 applied, 7 repeats, 20 of 20 rounds; without the `opId` check the quantity is 8. Against `reset_participant`, 30 rounds in both orders: the cart is always empty and the retry is refused; without the thread check the click lands in the new cart. Against `reset_all_participants`, 30 rounds: nothing is left. A line may exceed 20 (20 + 20 gives 40, no cap), as with the agent.
- **G4.** Refused, with the graph identical: the same product twice (alone, or beside other lines), quantity 0, negative or `null`, a `null` line, an empty list, a missing customer, 21 of 20 held. An order against "+1" and "-1", 30 rounds each: nothing lost, no order for a removed item. Three orders at once: one placed. Three with the same id: one placed, two replayed. `$lines` `null` gives no row, so the service must never send it.
- **G5 and G6.** Against the visitor's message, 30 rounds each with an opener: all values written or none. On an empty thread, 30 rounds each: the visitor's text was never touched. Every status has its own value. `null` as language deletes the property, so the route's check matters.
- **G7.** Read back exactly at 1.7 kB, 175 kB and 8.7 MB. No row after a reset. A late write into a new cart is stored, but names an old message and so does not count.
- **G8.** Through today's methods with the two fields added: with `null` the graph, status and thread are identical; with values, a repeated message id writes nothing, and G5 and G6 replace or remove both.
- **G1.** The constraint before its index fails with the quoted message. 15 and 45 from the real `catalog.json`, twice, with an identical graph; a bad row writes nothing.
- **Plans.** `GRAPH.EXPLAIN` on each block of G1 to G7 shows exactly the index scans in the note's tables, and no label or all-node scan. The note's timings and row counts were not repeated.

## Open questions

None for the stakeholder.

### Proposed REVIEW.md lines

From m-3, for `falkor-chat/REVIEW.md`, "Always check":

- A query that answers with a status string is run once with `null` for each parameter. A status that says "written" while the graph is unchanged, or that is reached only through a `CASE … ELSE`, is a finding.

## Pass 2 (2026-12-25): revised note, with plan version 6

**Verdict: approve with suggestions.** U3 can start from the two documents. P2-1 to P2-3 are one-clause additions; without them U3 has to guess in three small places.

Method: the blocks were taken from the revised note again. The five service steps of G4 were written as a small program around the note's query, and each event below was put between a first attempt and its resend.

### Earlier findings

| Finding | Outcome | Rechecked |
|---|---|---|
| M-1 | fixed | same summary again after "+2": `cart_changed`, one order; a new summary orders again |
| M-2 | fixed | first attempt saved or never arrived: always one order, `placed`. Open detail: P2-1 |
| M-3 | fixed | changed price: `cart_changed`; changed between attempts: the shown price |
| m-1 | fixed | duplicate ids give `FAILED`; after correcting one, the same DDL gives `OPERATIONAL` |
| m-2 | fixed | text |
| m-3 | fixed | `$opId` `null` gives `invalid`; the `ValueError` conditions are stated |
| m-4 | fixed | after 199 newer clicks `repeat`, after 200 applied again; plan §3.2 also says 200 |
| m-5 | fixed | text |
| m-6 | fixed | rows present |
| m-7 | fixed | outcomes, `Opener` fields and `no_visitor` are the same in both documents |
| m-8 | fixed | wording in the plan's U3 row |

### The order fixes together (verified)

| Between the first attempt and the resend | First attempt saved | First attempt never arrived |
|---|---|---|
| nothing; a "+1" click; a price change | `placed`, one order, the click stays | the same |
| a new checkout summary | `placed`, one order; the new summary and the added item stay | `cart_changed`, nothing ordered |
| a second order from a new summary | both orders, each once | only the second order |
| a reset | `cart_changed`, no order | the same |
| a reset, the same cart, a new summary | `cart_changed`, new cart untouched | the same |

- Only a byte-identical summary would let the resend order from a new cart after a reset. The message id prevents that. Without a summary it does happen, as the note says; the reset waits for the turn, so it cannot occur there.
- Five writers at once (two resends of one id, a second id, "+2" and a new summary), 25 rounds: one order or none, and no click lost.
- After G5 or G6 has rewritten the summary, the old one no longer orders.

### New findings (all minor)

**P2-1. Reading the order back: the documents differ, and "no row" is missing. Verified.** The plan says the order is "always read back by its id". The note returns the order from the parameters if the read *fails*. A reset between the two gives no row, which is not a failure. Replace in G4 step 5 "so if the read fails, return" by "so if the read raises a redis `TimeoutError` or `ConnectionError`, or finds no row, return". Replace in plan §3.2 "The order returned is always read back by its id." by "The order returned is read back by its id (details: graph note, G4 step 5)."

**P2-2. `PlaceOrderTool` cannot give "the same replies as today" after a placed order. Verified in the source.** Today's reply is `{orderId, created, lineCount, lines, total}`, with `total` without shipping. The new `order` is `{orderId, status, placedAt, updatedAt, lines, subtotal, shipping, total}`. Replace in the plan's U3 row "adapted to the new return value with the same replies as today, plus one for `cart_changed`" by "adapted to the new return value: `placed` returns `order` as JSON, `empty` today's sentence, and `cart_changed`".

**P2-3. `cart_totals(lines)` does not say which key it sums. Verified.** Cart lines carry `price`; summary and order lines carry `unitPrice`. Today's `compute_line_total` silently skips a line without `price`, so summary lines passed to it total 0.0 instead of 20.0. Add to plan §3.2 after the signature: "it sums `lineTotal`, which cart, summary and order lines all have, and raises if one is missing".

### Growth-stops check

The note grew from about 4,950 to 5,650 words. The growth is design that was missing (service steps, results of the combined cases, G8 inside G5 and G6), not history; there is no list of findings or answers. One restated fact: the last two order paragraphs of plan §3.2 repeat G4's steps, and they have already drifted apart (P2-1). At its next revision the plan should keep the rule and cite G4 for the steps.

Not repeated: the note's own round counts, timings and `PROFILE` figures. No pytest suite was run.
