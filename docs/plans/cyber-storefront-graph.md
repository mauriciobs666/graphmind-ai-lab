# Cyber storefront: graph queries (G1 to G8)

> **Status:** active · **Owner:** `graph-dba` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

The queries behind `docs/plans/cyber-storefront.md` §3.1 to §3.6, G1 to G8, for the interfaces of its §4. It changes `falkor-chat/docs/DESIGN.md` §5.1 and §7.2 and `falkor-chat/docs/QUERIES.md` §4, §10.1, §15, §16 and §18; anything not named here stays as those sections say. Every query below ran on the pinned build (module `41811`) through `falkordb-py`, on throwaway graphs made by `bootstrap_schema.sh`. The result tables show what it returned.

Conventions, as in the existing repository methods:
- Each block is one `GRAPH.QUERY`, sent as written. `//` lines are comments. Every parameter named in the header line is always sent, `null` included; a missing one raises `Missing parameters`. The queries do not check for `null` where this note does not name it: for example, `$language` `null` deletes the language and still answers `changed`. The service sends such parameters only with a value.
- Reads use `ro_query`, writes `query`.
- `$participantId` and `$customerId` are the same value: `User.userId`.
- `$now` is `services`' clock, in milliseconds.

## G1. Product texts

### Schema (`reference`)

```
(:Product {productId, name, nameNormalized, category, categoryNormalized, price,
           badge, featuredRank, relatedIds})          // the last three are new
(:Product)-[:HAS_TEXT]->(:ProductText {productTextId, productId, locale, categoryLabel,
                                       tagline, description, specs, imageAlt})
```

`relatedIds` is a list of strings. `specs` is a JSON string. `badge` and `featuredRank` are absent, not empty, when a product has none.

### DDL, in this order (`bootstrap_reference`)

1. Index, with the other indexes:
   ```cypher
   CREATE INDEX FOR (n:ProductText) ON (n.productTextId)
   ```
2. Constraint, with the other constraints:
   ```
   GRAPH.CONSTRAINT CREATE <graph> UNIQUE NODE ProductText PROPERTIES 1 productTextId
   ```

Without step 1, step 2 fails with `missing supporting exact-match index`. It answers `PENDING` and works in the background. Before the seed relies on it, `CALL db.constraints() YIELD label, status` must show `ProductText` as `OPERATIONAL`. `seed_catalog.sh` checks this before it writes, polling for up to 10 seconds. It stops with "run `bootstrap_schema.sh` first" if there is no `ProductText` row or it stays pending. `FAILED` means that two texts share an id: the script says so, and once one of them is removed, `bootstrap_schema.sh` creates the constraint. No index on `ProductText.productId` or `locale`: texts are only reached from their `Product`, which has three. `badge` and `featuredRank` need none either, for 15 products.

### Seed (`seed_catalog.sh`)

```cypher
// $rows = [{productId, name, nameNormalized, category, categoryNormalized, price,
//           badge, featuredRank, relatedIds,
//           texts: [{productTextId, locale, categoryLabel, tagline, description,
//                    specs, imageAlt}]}]
UNWIND $rows AS row
MERGE (p:Product {productId: row.productId})
SET p.name = row.name, p.nameNormalized = row.nameNormalized,
    p.category = row.category, p.categoryNormalized = row.categoryNormalized,
    p.price = row.price, p.badge = row.badge,
    p.featuredRank = row.featuredRank, p.relatedIds = row.relatedIds
WITH p, row
UNWIND row.texts AS tx
MERGE (t:ProductText {productTextId: tx.productTextId})
SET t.productId = row.productId, t.locale = tx.locale,
    t.categoryLabel = tx.categoryLabel, t.tagline = tx.tagline,
    t.description = tx.description, t.specs = tx.specs, t.imageAlt = tx.imageAlt
MERGE (p)-[:HAS_TEXT]->(t)
RETURN count(DISTINCT p) AS products, count(DISTINCT t) AS texts
```

- Returns `products` 15 and `texts` 45. Other numbers mean a repeated id, or a product without texts (it is written but not counted).
- `badge`, `featuredRank` and `relatedIds` must be keys of every row, `null` where a product has none. Setting `null` removes the property, so a badge taken out of the file also leaves the graph.
- `nameNormalized` and `categoryNormalized` come from `extraction.normalize_name`, `productTextId` is `<productId>:<locale>`.
- It does not delete products or texts that are no longer in the file. `verify_catalog.sh` finds those through its counts.
- **Guard before the write:** `productId` and `productTextId` must be non-empty, without leading or trailing whitespace, and at most 4,096 bytes. A value that breaks this can crash the whole server on a unique property (`claude/graph-dba/falkordb-quirks.md`).

| Run | Result |
|---|---|
| on 15 products as today's seed leaves them | 15 and 45; 60 nodes, 45 edges, new properties present |
| same rows again | 15 and 45; graph identical |
| one tagline changed, one badge removed | that text changed, that property gone; still 60 nodes, 45 edges |
| a product with `texts: []` | written; not counted |
| a second `ProductText` with an existing id | refused, `unique constraint violation` |

### Catalogue in one language (`services.catalog`)

```cypher
// $language
MATCH (p:Product)
WHERE p.price >= -1.0
OPTIONAL MATCH (p)-[:HAS_TEXT]->(t:ProductText)
  WHERE t.locale = $language
RETURN p.productId AS productId, p.name AS name, p.category AS category,
       p.price AS price, p.badge AS badge, p.featuredRank AS featuredRank,
       p.relatedIds AS relatedIds, t.categoryLabel AS categoryLabel,
       t.tagline AS tagline, t.description AS description, t.specs AS specs,
       t.imageAlt AS imageAlt
ORDER BY p.price ASC, p.productId ASC
```

`$language` is a locale of the file (`en`, `pt-BR`, `es`); the route checks it, because an unknown one returns all 15 products with empty texts, not an error. The service turns `specs` into a list with `json.loads`, and `null` into `[]`, so a graph that has not been re-seeded still gives a catalogue. The order is by price, then id; the pages apply their own.

### One product with its text (`services.product_details`)

```cypher
// $nameNormalized $language
MATCH (p:Product {nameNormalized: $nameNormalized})
WITH p ORDER BY p.productId LIMIT 1
OPTIONAL MATCH (p)-[:HAS_TEXT]->(t:ProductText)
  WHERE t.locale = $language
RETURN p.productId AS productId, p.name AS name, p.category AS category,
       p.price AS price, p.badge AS badge, t.categoryLabel AS categoryLabel,
       t.tagline AS tagline, t.description AS description, t.specs AS specs
```

Parameters: `$nameNormalized` from `normalize_name(name)`. No row: no such product, return `None`. `badge` can be `null`.

### Filter with a badge (`services.filter_products`)

```cypher
// $categoryNormalized $minPrice $maxPrice $badge (each null = no filter) $limit
MATCH (p:Product)
WHERE p.categoryNormalized = coalesce($categoryNormalized, p.categoryNormalized)
  AND p.price >= coalesce($minPrice, -1.0)
  AND p.price <= coalesce($maxPrice, 1000000000.0)
  AND coalesce(p.badge, '') = coalesce($badge, p.badge, '')
RETURN p.productId AS productId, p.name AS name,
       p.category AS category, p.price AS price
ORDER BY p.price ASC
LIMIT $limit
```

This is `falkor-chat/docs/QUERIES.md` §15.2 with one more condition. Copying the category form, `p.badge = coalesce($badge, p.badge)`, would be wrong: it drops every product without a badge, because `null = null` is not true.

The repository sends `$badge` stripped and in lower case, and `null` when it is blank, as it does for `category`. Sent as they are, `""` finds only the products without a badge and `"New"` finds none.

| Call | Result |
|---|---|
| catalogue, each of three languages | 15 rows, all in that language |
| catalogue, `fr` | 15 rows, texts `null` |
| details, known and unknown name | 1 row, 0 rows |
| filter without conditions; category only | 15 rows; 4 rows |
| filter `new`; `new` and `cameras`; unknown badge | 2 rows; 1 row; 0 rows |

### Plans

| Query | Clause | Operator |
|---|---|---|
| Seed | both `MERGE` on a node | `Node By Index Scan \| (p:Product)`, `Node By Index Scan \| (t:ProductText)` |
| Catalogue | anchor | `Node By Index Scan \| (p:Product)`, then `Conditional Traverse \| (p)->(t:ProductText)` |
| Details | anchor | `Node By Index Scan \| (p:Product)`, then the same traverse |
| Filter, with and without a badge | anchor | `Node By Index Scan \| (p:Product)`, then `Filter` |

## Workspace schema changes

```
(:Cart {customerId, createdAt, updatedAt,
        opIds, shownSummary})                      // new: list of strings, JSON string
(:Message {…, shopFacts, agentText})               // new: strings, only on the shop's agent messages
(:Order {orderId, status, placedAt, updatedAt,
         shipping})                                // new: number, in dollars
```

No new index or constraint in `ws:*`: every query starts from a property that `bootstrap_schema.sh` already indexes, and the new properties are only read from a node already found. Existing workspaces need no migration; an absent property reads as described below.

## G2. One click

```cypher
// $participantId $threadId $opId $productId $op ('add' | 'remove')
// $quantity (null only with 'remove': the whole line) $now
MATCH (u:User {userId: $participantId})
WHERE u.tokenHash IS NOT NULL
OPTIONAL MATCH (k0:Cart {customerId: $participantId})
OPTIONAL MATCH (k0)-[:HAS_ITEM]->(i0:CartItem)
  WHERE i0.productId = $productId
WITH i0, coalesce(i0.quantity, 0) AS before,
     coalesce(u.threadId = $threadId, false) AS sameVisit,
     $opId IN coalesce(k0.opIds, []) AS seen
WITH i0, before, sameVisit, seen, (sameVisit AND NOT seen) AS go,
     CASE WHEN $op = 'add' THEN before + $quantity
          WHEN $quantity IS NULL OR $quantity >= before THEN 0
          ELSE before - $quantity END AS after
FOREACH (_ IN CASE WHEN go THEN [1] ELSE [] END |
  MERGE (c:Customer {customerId: $participantId})
    ON CREATE SET c.createdAt = $now
  MERGE (c)-[:HAS_CART]->(k:Cart {customerId: $participantId})
    ON CREATE SET k.createdAt = $now
  SET k.updatedAt = $now,
      k.opIds = (coalesce(k.opIds, []) + [$opId])[-200..]
  FOREACH (__ IN CASE WHEN i0 IS NULL AND after > 0 THEN [1] ELSE [] END |
    CREATE (k)-[:HAS_ITEM]->(:CartItem {customerId: $participantId,
                                        productId: $productId, quantity: after,
                                        addedAt: $now, updatedAt: $now}))
)
FOREACH (i IN CASE WHEN go AND i0 IS NOT NULL AND after > 0 THEN [i0] ELSE [] END |
  SET i.quantity = after, i.updatedAt = $now)
FOREACH (i IN CASE WHEN go AND i0 IS NOT NULL AND after = 0 THEN [i0] ELSE [] END |
  DETACH DELETE i)
RETURN CASE WHEN NOT sameVisit THEN 'other_visit'
            WHEN seen THEN 'repeat'
            WHEN go THEN 'applied'
            ELSE 'invalid' END AS outcome,
       CASE WHEN go THEN after ELSE before END AS quantity
```

| Answer | `click_cart` outcome | HTTP |
|---|---|---|
| no row | `no_visitor` | `401` |
| `other_visit` | `visit_reset` | `409 visit_reset` |
| `repeat` | `repeat` | `200`, `applied: false` |
| `applied` | `applied` | `200`, `applied: true` |
| `invalid` | none: a programming error, raise | `500` |

`quantity` is what the line holds afterwards, 0 if there is none. The response cart comes from `get_cart` after the query.

**What the service does first**
- *Unknown product.* The catalogue is in another graph, so the query cannot check it: with an unknown id it adds an unpriced line that no page shows. `click_cart` calls `lookup_product_by_id` first, for `add` and `remove`, and returns `unknown_product` (`404`) without running the query. Products are never deleted while the shop runs, so the gap between the two does not matter.
- *Parameters.* `add` without a quantity means 1; the route fills it in. `click_cart` raises `ValueError` unless `op_id` is a non-empty string of at most 64 characters, `op` is `add` or `remove`, and `quantity` is a whole number from 1 to 20 (`null` only with `remove`). The route answers `422` for the same cases. The query itself treats any `$op` but `add` as `remove`, and stores whatever quantity it is given.
- *Conversation.* `$threadId` is the thread in the visitor's record whose hash equals `visit`. If the hash differs, the service answers `visit_reset` at once. The query compares again, because a reset can happen in between.

**Behaviour to rely on**
- `remove` of a product that is not in the cart, or of more than the line holds, is `applied` with quantity 0. It records the `opId`, creating the cart if needed. Otherwise a late retry could remove something added after the first attempt.
- `opIds` stays when the cart is emptied or an order is placed, so a click saved before an order and retried after it is a `repeat`. A reset deletes it, and then the thread check stops the retry.
- **Only the last 200 `opId`s are known.** A click retried after 200 newer ones is applied again. The page withdraws "Try again" once a later click is answered with `200` (plan §3.2), so this could only come from clicks in another tab.

| Situation | Result |
|---|---|
| visitor without cart, without customer; first click `add` or `remove` | `applied`; exactly one customer and one cart |
| same `opId` again, also after the cart was emptied or ordered | `repeat`, graph identical |
| old thread, another visitor's thread, `null` thread | `other_visit`, graph identical |
| unknown visitor; user without a token | no row, graph identical |
| remove 1 of 2; 5 of 1; whole line; product not in the cart | 1 left; line gone; line gone; quantity 0 |
| 200 stored `opId`s: the oldest again; a 201st; the evicted one again | `repeat`; `applied`, 200 stored; `applied` |
| `$opId` `null` | `invalid` or an error, graph identical |

**Two at once.** Each pair or group was started while a slow write held the graph, so all of them waited in the queue together.

| Concurrent | Rounds | Result, every time |
|---|---|---|
| 8 times the same `opId` | 20 | 1 `applied`, 7 `repeat`, quantity 1 |
| 8 different `opId`s | 20 | 8 `applied`, quantity 8 |
| 2 first clicks, no customer | 20 | both `applied`, one customer, quantity 2 |
| *control:* read `opIds`, then write in a second query | 20 | doubled |
| click against `reset_participant` | 40 | cart empty; the click, sent again, is `other_visit`. The click ran first in 27 rounds, second in 13 |
| click against `reset_all_participants` | 40 | no customer, cart or line left; the click, sent again, has no row (26 first, 14 second) |

With the thread check removed, the retry after a reset lands in the new cart; with the `opId` check removed, a retry doubles.

## G3. Remove a whole line

```cypher
// $customerId $productId $now
MATCH (cart:Cart {customerId: $customerId})-[:HAS_ITEM]->(item:CartItem)
WHERE item.productId = $productId
WITH cart, item, item.quantity AS removedQuantity
SET cart.updatedAt = $now
DETACH DELETE item
RETURN removedQuantity
```

Used by `remove_cart_item` when no quantity is given, in place of `read_cart` followed by `adjust_cart_item`. With a quantity, `falkor-chat/docs/QUERIES.md` §16.4 stays.

One row: `{"removed": True, "quantity": 0}` as today. No row: `{"removed": False}`; the line, cart or customer does not exist and nothing was written. Run: 3 of a product removed in one call, the other line untouched; a second call, an unknown product and an unknown customer give no row and leave the graph identical.

## G4. Orders

### Place an order

```cypher
// $customerId $orderId $now $shipping
// $shown: the stored summary text the visitor agreed to; null only to order the live cart
// $lines = [{productId, name, unitPrice, quantity, lineTotal}], one per product
OPTIONAL MATCH (cust:Customer {customerId: $customerId})
OPTIONAL MATCH (cust)-[:HAS_CART]->(cart:Cart)
OPTIONAL MATCH (dup:Order {orderId: $orderId})
WITH cust, cart, (dup IS NOT NULL) AS replayed
UNWIND (CASE WHEN $lines = [] THEN [null] ELSE $lines END) AS line
OPTIONAL MATCH (cart)-[:HAS_ITEM]->(held:CartItem)
  WHERE held.productId = line.productId AND held.quantity >= line.quantity
    AND line.quantity > 0
WITH cust, cart, replayed, count(DISTINCT held) AS heldCount
WITH cust, cart, replayed,
     (NOT replayed AND size($lines) > 0 AND heldCount = size($lines)
      AND ($shown IS NULL OR coalesce(cart.shownSummary = $shown, false))) AS ok
FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END |
  CREATE (cust)-[:PLACED]->(o:Order {orderId: $orderId, status: 'placed',
                                     shipping: $shipping,
                                     placedAt: $now, updatedAt: $now})
  FOREACH (l IN $lines |
    CREATE (o)-[:HAS_LINE]->(:OrderLine {productId: l.productId, name: l.name,
                                         unitPrice: l.unitPrice,
                                         quantity: l.quantity,
                                         lineTotal: l.lineTotal}))
  SET cart.updatedAt = $now, cart.shownSummary = null
)
WITH cart, replayed, ok
UNWIND (CASE WHEN ok THEN $lines ELSE [null] END) AS line
OPTIONAL MATCH (cart)-[:HAS_ITEM]->(item:CartItem)
  WHERE item.productId = line.productId
WITH replayed, ok, item, (item.quantity - line.quantity) AS remaining
FOREACH (i IN CASE WHEN ok AND remaining > 0 THEN [item] ELSE [] END |
  SET i.quantity = remaining, i.updatedAt = $now)
FOREACH (i IN CASE WHEN ok AND remaining = 0 THEN [item] ELSE [] END |
  DETACH DELETE i)
RETURN DISTINCT CASE WHEN replayed THEN 'replayed'
                     WHEN ok THEN 'placed'
                     ELSE 'cart_changed' END AS outcome
```

Always one row.

| Answer | Meaning | `place_order` outcome |
|---|---|---|
| `placed` | order written, quantities subtracted, summary cleared | `placed` |
| `replayed` | `$orderId` already exists; nothing written | `placed` |
| `cart_changed` | the summary is no longer `$shown`, or a line is missing or holds less than asked; also no cart or customer. Nothing written | `cart_changed` |

**What the service does, with a summary** (`shown`, as stored; fields in plan §4)
1. No lines: return `empty`.
2. Read name and price of each line from the catalogue. If a product is gone, a price differs from the shown `unitPrice`, or `cart_totals` gives another `total` than the shown one, return `cart_changed` without the query. The last case is a shipping rule changed by a new release.
3. Run the query with the shown lines, `$shipping` from `cart_totals`, a new `$orderId`, and `$shown` as the text of the summary (G7).
4. If the query raises a redis `TimeoutError` or `ConnectionError`, send it once more with **the same parameters**: same `$orderId`, no new price check. If that fails too, raise the error.
5. On `placed` or `replayed`, read the order with `get_order($orderId)` and return `placed`. The order exists whatever happens to this read, so if the read raises a redis `TimeoutError` or `ConnectionError`, or finds no row, return the order built from the parameters sent. An `$orderId` is only ever sent with one set of parameters, so both are the same.

**Without a summary** (`shown=None`, today's tool until U5b): read and price the live cart; empty returns `empty`; otherwise steps 3 to 5 with `$shown` `null`. This orders without any confirmation, so the policy of U5b must not call it when no summary is stored.

`ensure_customer` is no longer called here (plan §3.2), and the `RuntimeError` for a missing customer goes too. `$lines` is never `null`: the query would then return no row.

**Checked in the query:** each line is present with at least the quantity asked. More is allowed; the rest stays in the cart. Two entries for one product, a quantity of 0 and an empty list all give `cart_changed`. `Cart.shownSummary` is still `$shown`; placing the order clears it, so one summary allows one order. If a new summary is stored earlier in the same turn, the order is refused and asked again.

| Situation | Result |
|---|---|
| cart 3 + 1, order 2 + 1 | `placed`; 1 left; this visitor's summary gone, another visitor's cart and summary untouched |
| line gone; 4 asked of 3; duplicate product; quantity 0; no lines; no customer; after a reset | `cart_changed`, graph identical |
| same `$orderId` again, also with other lines | `replayed`, graph identical |
| 15 lines, 7 of them partly | `placed`, 15 order lines, 7 lines left |

The service steps above, run as a small program around the query:

| Situation | Result |
|---|---|
| order 2, click 2 more in, order again with the same summary | `placed`, then `cart_changed`; one order, 2 in the cart. *Control:* without the summary condition, two orders |
| summary cleared, or a newer one stored | `cart_changed`, graph identical; the newer one works |
| price changed, product gone, or shipping rule changed since it was shown | `cart_changed`, graph identical |
| order saved, answer lost (either error) | second attempt `replayed`; result `placed`, one order, cart empty |
| same, and in between: the same product clicked in; or the price changed | `placed`, one order at the shown price; the new item stays in the cart |
| same, and in between a reset, also with the same cart filled again | `cart_changed`; no order, new cart untouched |
| first attempt never arrived; price changed before the second | `placed` at the shown price |
| real client timeouts behind a slow write, 15 rounds (4 timed out) | always `placed`, one order |
| read of the order fails after the resend | `placed`, with the order sent |

One case is protected only by the turn: **without** a summary, a reset and an equal new cart between the two attempts lead to an order from the new cart. The reset waits for the turn to end, so this cannot happen while that wait stays.

| Concurrent, 40 rounds unless noted | Result |
|---|---|
| "+1" click against an order for the 2 in the cart | always `placed` for 2, always 1 left (20 times each order) |
| "-1" click against the same order | click first (18): `cart_changed`, no order, 1 left. Order first (22): `placed`, cart empty |
| two orders for the same cart, 20 rounds | one `placed`, one `cart_changed` |
| order against `reset_participant`, 30 rounds | no order left; `placed` and then deleted, or `cart_changed` |

### Read an order

`get_order`:

```cypher
// $orderId
MATCH (o:Order {orderId: $orderId})
OPTIONAL MATCH (o)-[:HAS_LINE]->(l:OrderLine)
RETURN o.orderId AS orderId, o.status AS status, o.placedAt AS placedAt,
       o.updatedAt AS updatedAt,
       collect({productId: l.productId, name: l.name, unitPrice: l.unitPrice,
                quantity: l.quantity, lineTotal: l.lineTotal}) AS lines,
       coalesce(o.shipping, 0) AS shipping
```

`get_customer_current_order`:

```cypher
// $customerId
MATCH (cust:Customer {customerId: $customerId})-[:PLACED]->(o:Order)
WITH o ORDER BY o.placedAt DESC, o.orderId DESC LIMIT 1
OPTIONAL MATCH (o)-[:HAS_LINE]->(l:OrderLine)
RETURN o.orderId AS orderId, o.status AS status,
       o.placedAt AS placedAt, o.updatedAt AS updatedAt,
       collect({productId: l.productId, name: l.name, unitPrice: l.unitPrice,
                quantity: l.quantity, lineTotal: l.lineTotal}) AS lines,
       coalesce(o.shipping, 0) AS shipping
```

The queries no longer return `total`. The service returns `{…, lines, subtotal, shipping, total}`: `subtotal` is the sum of `lineTotal` in cents, `total` is `subtotal` plus the **stored** `shipping`. It must not call `cart_totals` for an order, or a later change of the shipping rule would change old orders. An order without `shipping` reads as 0. As today, an order without lines gives one entry with only `null`s, which the repository filters out.

Run: both queries return the same row for the newest order; shipping 15, 0 and, on an order without the property, 0; unknown order and a customer without orders give no row.

## G5. Language

### Change it

```cypher
// $participantId $threadId $language $now
// $openerText $shopFacts $agentText $summary (all null when the thread has no opener)
MATCH (u:User {userId: $participantId})
WHERE u.tokenHash IS NOT NULL
OPTIONAL MATCH (t:Thread {threadId: $threadId})-[:HEAD]->(h:Message)
OPTIONAL MATCH (h)-[:POSTED_BY]->(a:Agent)
OPTIONAL MATCH (h)-[:NEXT]->(n:Message)
OPTIONAL MATCH (cart:Cart {customerId: $participantId})
WITH u, t, h, cart, coalesce(u.threadId = $threadId, false) AS sameVisit,
     (h IS NOT NULL AND (a IS NULL OR n IS NOT NULL)) AS locked
WITH u, t, h, cart, sameVisit, locked,
     (h IS NOT NULL AND $openerText IS NULL) AS textMissing
WITH u, t, h, cart, sameVisit, locked, textMissing,
     (sameVisit AND NOT locked AND NOT textMissing) AS go
FOREACH (_ IN CASE WHEN go THEN [1] ELSE [] END |
  SET u.language = $language)
FOREACH (m IN CASE WHEN go AND h IS NOT NULL THEN [h] ELSE [] END |
  SET m.text = $openerText, m.shopFacts = $shopFacts, m.agentText = $agentText,
      t.updatedAt = $now)
FOREACH (k IN CASE WHEN go AND h IS NOT NULL AND cart IS NOT NULL
                   THEN [cart] ELSE [] END |
  SET k.shownSummary = $summary)
RETURN CASE WHEN NOT sameVisit THEN 'other_visit'
            WHEN locked THEN 'locked'
            WHEN textMissing THEN 'opener_text_missing'
            ELSE 'changed' END AS outcome,
       u.language AS language, h.msgId AS openerMsgId
```

| Answer | Meaning | Written |
|---|---|---|
| no row | no such visitor | nothing |
| `changed` | language stored; if there is an opener, its text, its two parts and the summary too | yes |
| `locked` | the visitor has written; `language` is the current one | nothing |
| `other_visit` | a reset gave the visitor another thread | nothing |
| `opener_text_missing` | the thread has an opener but `$openerText` is `null` | nothing |

- `openerMsgId` is only meaningful with `changed`.
- The caller first reads `language_state`. If that gives an `openerMsgId`, it builds an `Opener` in the new language from the live cart, with a summary that carries the same message id. Otherwise it passes no opener, and all four opener parameters are `null`.
- `opener_text_missing` and `other_visit` cannot happen while the visitor's turn is booked (plan §3.4). If one does, the route does as plan §3.4 says.
- With an opener, text, `shopFacts`, `agentText` and summary are replaced together. `null` for a summary or a part removes it; with no summary nothing can be ordered until a new one is shown. Without an opener, all four are ignored.
- The message keeps its id and `createdAt`. The full-text index follows the new text. A vector would not, but the storefront does not embed (plan §3.8). A page that polls messages with `since` greater than 0 would miss the rewrite; today's page always sends 0 and must keep doing so.

### Read language and lock

```cypher
// $participantId $threadId
MATCH (u:User {userId: $participantId})
WHERE u.tokenHash IS NOT NULL
OPTIONAL MATCH (t:Thread {threadId: $threadId})-[:HEAD]->(h:Message)
OPTIONAL MATCH (h)-[:POSTED_BY]->(a:Agent)
OPTIONAL MATCH (h)-[:NEXT]->(n:Message)
RETURN u.language AS language,
       (h IS NOT NULL AND (a IS NULL OR n IS NOT NULL)) AS locked,
       CASE WHEN a IS NOT NULL AND n IS NULL THEN h.msgId END AS openerMsgId,
       coalesce(u.threadId = $threadId, false) AS sameVisit
```

No row: no such visitor. `openerMsgId` is set only for a thread that holds just an opener. `sameVisit` is false when `$threadId` is no longer the visitor's thread; then `locked` and `openerMsgId` do not describe the current conversation, and the caller reads the visitor again.

**What counts as locked,** in G5 and G6 alike: the thread has a first message, and either no agent wrote it or a second message follows it. That is "the visitor has written", because the only message the agent posts unasked is the opener, and a second checkout rewrites it. It reads at most two messages, however long the thread is.

## G6. Rewrite the opener

```cypher
// $participantId $threadId $text $shopFacts $agentText $summary $now
MATCH (u:User {userId: $participantId})
WHERE u.tokenHash IS NOT NULL
OPTIONAL MATCH (t:Thread {threadId: $threadId})-[:HEAD]->(h:Message)
OPTIONAL MATCH (h)-[:POSTED_BY]->(a:Agent)
OPTIONAL MATCH (h)-[:NEXT]->(n:Message)
OPTIONAL MATCH (cart:Cart {customerId: $participantId})
WITH t, h, cart, coalesce(u.threadId = $threadId, false) AS sameVisit,
     (h IS NOT NULL AND (a IS NULL OR n IS NOT NULL)) AS locked
WITH t, h, cart, sameVisit, locked,
     (sameVisit AND h IS NOT NULL AND NOT locked) AS go
FOREACH (m IN CASE WHEN go THEN [h] ELSE [] END |
  SET m.text = $text, m.shopFacts = $shopFacts, m.agentText = $agentText,
      t.updatedAt = $now)
FOREACH (k IN CASE WHEN go AND cart IS NOT NULL THEN [cart] ELSE [] END |
  SET k.shownSummary = $summary)
RETURN CASE WHEN NOT sameVisit THEN 'other_visit'
            WHEN locked THEN 'locked'
            WHEN h IS NULL THEN 'no_opener'
            ELSE 'rewritten' END AS outcome,
       h.msgId AS openerMsgId
```

| Answer | Meaning | Written |
|---|---|---|
| no row | no such visitor | nothing |
| `rewritten` | text, `shopFacts`, `agentText` and summary replaced | yes |
| `no_opener` | the thread is empty | nothing |
| `locked` | the visitor has written | nothing |
| `other_visit` | a reset gave the visitor another thread | nothing |

`openerMsgId` is only meaningful with `rewritten`. In both methods, no row is the outcome `no_visitor`.

### Results for G5 and G6

| Situation | G5 change | G6 |
|---|---|---|
| empty thread | `changed`; opener values ignored | `no_opener`, graph identical |
| one agent message | `changed`: language, text, both parts and summary; id and time kept | `rewritten`: text, both parts and summary; still one message |
| same, `$openerText` `null` | `opener_text_missing`, graph identical | — |
| opener then visitor's answer; also with the agent's reply after it; visitor wrote first | `locked`, graph identical | `locked`, graph identical |
| old thread; another visitor's thread | `other_visit`, graph identical | same |
| unknown visitor | no row, graph identical | same |
| after a reset, with the new thread | `changed` | `no_opener` |
| against the visitor's first message, 30 rounds each | either `changed`, everything written, or `locked`, none written (18 and 12) | `rewritten` or `locked` (20 and 10), text and summary always from the same version |

The message was posted in all 60 concurrent rounds. With the second-message check removed, the opener is rewritten after the lock.

## G7. What was shown

Write:

```cypher
// $customerId $summary (JSON string; null clears it)
MATCH (cart:Cart {customerId: $customerId})
SET cart.shownSummary = $summary
RETURN cart.customerId AS customerId
```

Read:

```cypher
// $customerId
MATCH (cart:Cart {customerId: $customerId})
RETURN cart.shownSummary AS summary
```

- **One helper turns a summary into text:** `json.dumps(summary, sort_keys=True)`, used for the write here, in G5 and G6, and for `$shown` in G4. The comparison is on text, so any second way of writing it would make every order fail. Keep the default escaping: with `ensure_ascii=False`, an address holding half an emoji cannot be sent. Values must not be rewritten between reading and passing them on (15 and 15.0 are different texts).
- It is stored as text and never searched.
- Write, no row: there is no cart, nothing stored, and none is created. One row: stored.
- Read, no row or `null`: nothing was shown.
- The summary survives an emptied cart. `reset_participant` and `reset_all_participants` delete it with the cart, without a change to either query. `place_order` and G5/G6 write it in their own query.

Run: read, passed on and matched in G4 with quotes, accents, line breaks, a NUL character, half an emoji, 20,000 characters, no address, and the keys in another order. Another visitor's stays `null`. After a reset there is no row.

## Plans, G2 to G7

Taken with `GRAPH.PROFILE` on a graph with 2,002 visitors, 4,004 cart lines and 4,001 messages. No query had a label scan or an all-node scan, and no operator produced more than 4 rows. Median time per call through the client was under 7 ms for each.

| Query | Index scans |
|---|---|
| G2 | `(u:User)`, `(k0:Cart)`, `(c:Customer)` |
| G3 | `(cart:Cart)` |
| G4 place | `(cust:Customer)`, `(dup:Order)` |
| G4 by id; current | `(o:Order)`; `(cust:Customer)` |
| G5 change, G6 | `(u:User)`, `(t:Thread)`, `(cart:Cart)` |
| G5 read | `(u:User)`, `(t:Thread)` |
| G7 write, read | `(cart:Cart)` |

Each is `Node By Index Scan`. Lines, orders and messages are reached by `Conditional Traverse` from there. U3's plan tests assert the scans in this table on the text the repository sends.

## What is not atomic

Each query is all or nothing, and writes to one graph run one after another. Between queries:

| Steps | If something happens in between |
|---|---|
| product looked up in `reference`, then click or order in `ws:*` | an order from a summary is refused if the price is no longer the one shown. If it changes between that check and the write, the order still has the shown price |
| checkout or a language change reads the cart and `language_state`, then G5 or G6 writes text and summary | a click in between leaves both showing the older cart. "Yes" then finds another cart, shows it and asks again |
| a click, then `get_cart` for the answer | the cart may already hold a later change; it is right, and may differ from the query's `quantity` |
| `place_order` without a summary reads the cart, then orders | an addition stays in the cart; a removal gives `cart_changed` |
| checkout posts a **new** message, then stores the summary (G7) | the message stands without a valid summary, because an older one names an older message. "Yes" then shows the cart and asks again; nothing is ordered |
| the visitor's message is written, then the language is read | plan §3.4 covers it |
| the agent's `add_to_cart` runs three queries (customer, cart, line), unchanged | in 7 of 20 rounds a reset in between left a cart behind. Today the reset first waits for the agent's turn to end, and that wait must stay. A click needs no such wait |
| a client timeout on a write | the server still completes it. A click is repeated with the same `opId`; an order is sent again with the same `$orderId` (G4) |

The engine can do everything the plan asks for, with one exception: no query can check a product id against `reference`, so the service does (G2).

## G8. Facts and own words on agent messages

For plan §3.6 (e). `shopFacts` and `agentText` are plain, unindexed properties, read only from messages already reached. The text index stays on `text` alone, so search results do not change. G5 and G6 above already replace them.

**1. Writing.** The agent's messages, the opener included, go through `post_agent_answer` and `post_agent_answer_first` (`falkor-chat/docs/QUERIES.md` §10.1), not through the §4 queries, which stay as they are. In both, the `CREATE` of the message gains two entries:

```cypher
CREATE (m:Message {msgId: $msgId, text: $text, role: $role,
                   createdAt: $createdAt, threadId: $threadId,
                   shopFacts: $shopFacts, agentText: $agentText})
```

Both parameters are always sent, `null` by default. A `null` creates no property, so a message written without them is identical to today's.

**2. Reading.** `read_thread` (§4) returns two more columns at the end:

```cypher
       m.shopFacts AS shopFacts, m.agentText AS agentText
```

The repository adds the keys to a row only when `shopFacts` is not `null`. Rows of other messages, and the developer route that returns them as they are, then stay as today. `read_thread_since`, which feeds the page, does not change.

**Rules for the values**
- Both or neither. A message with facts but no words stores `agentText` as `""`, not `null`.
- `null` for both removes them in a rewrite, and the message is then read whole.

| Situation | Result |
|---|---|
| both writes without the fields, first and later message | graph identical to today's method |
| with fields; with `""` as words | stored and read back exactly |
| same message id again with other values | nothing written |
| thread mixing visitor, new and old agent messages | fields on the new ones, `null` on the others; all of today's columns identical |
| G5 and G6 with an opener | text and both fields replaced together; `null` removes them |
| G5 and G6 when locked | graph identical |

The changed queries keep their operators: `(t:Thread)` by index, and in the writes also the message, author, mention and source lookups.
