# Cyber storefront: implementation plan

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081` · **Version:** 6 (2026-12-25: one order per confirmation, history split, recording of measured runs, acceptance set, and interfaces and amounts aligned with the graph and method notes) · **Reviews:** `docs/reviews/cyber-storefront.md`

## 1. Goal and scope

Turn `/shop` into the "Synthwire" storefront: front page, product list and product pages in the design of `cyber-shop-demo/`, with the salesperson agent's chat beside every page and one cart shared by clicks and the agent. Requirements: `docs/requirements/cyber-storefront.md` (FR/AC numbers below are its own).

Out of scope: that document's list, plus accepting the shop on any model other than `anthropic/claude-haiku-5-5` (choosing one later is configuration, §3.8) and changing the order lifecycle.

Two notes belong to this plan: `docs/plans/cyber-storefront-graph.md` ("graph note": the queries G1 to G8) and `docs/plans/cyber-storefront-ml.md` ("method note": how the agent is measured, and all numbers and limits for that).

Builds on two committed fixes to today's shop:

- **`GAL-I01-D0008`** (`5ceb07a9`), the language step after a reset (`salesperson/src/routes.tsx`, `routes.test.tsx`). This feature removes that step (§3.4); its test for "carry on after a reset with the same name" is kept, adapted.
- **`GAL-I01-D0009`** (`f7e39ae1`), the failing 11th message (F6), in `executor.py`. §3.5 says how the opener relies on it.

## 2. Findings

CPG: considered, not relevant — `cpg_falkorchat` resolved the caller of only one of nine methods asked for, so callers were read and searched in the source; no graph covers `salesperson/`.

All paths are under `falkor-chat/server/falkorchat/` or `salesperson/src/` unless rooted. Verified in the source, except where marked *inferred*.

- **F1. Cart writes are single queries that add or subtract** (`repository.add_to_cart`, `adjust_cart_item`), so two writers do not overwrite each other. Two gaps lose changes:
  - `services.place_order` reads the cart, then `repository.place_order` deletes *every* `CartItem`. A click between the two is deleted without being ordered.
  - `services.remove_cart_item` without a quantity reads the line, then subtracts what it read.
- **F2. The total is price × quantity, unrounded** (`pricing.compute_line_total`). An order stores no total; `get_order` and `_CURRENT_ORDER_CYPHER` sum its lines. Shipping has no place yet.
- **F3. `Product` nodes are create-only** (`scripts/seed_catalog.sh`, `ON CREATE SET`): new properties never reach the live `reference` graph by re-seeding. `query_graph_data` exposes an allowlist (`querygen.CATALOG_SCHEMA`), so new properties stay hidden from it.
- **F4. The agent's language is copied into the run when the run starts** (`Storefront._run_turn`, `run_ctx`), that is, at the visitor's first message. A reset ends the run, and so does a failed turn; the next message then starts a new run with the stored language. This already matches FR-8, provided the language stored at that moment is the latest.
- **F5. The whole last-20-message thread, plus the run context, is sent on each model call** (`executor._read_thread_context`, `_assemble_messages`). Nothing tells the agent what the cart holds, so it rebuilds it from the conversation (K-085).
- **F6. The small local model rejects a conversation that starts with an agent message** (HTTP 400; confirmed offline for the published build, `docs/reviews/cyber-storefront.md` Pass 3). A 20-message window reaches that state at the visitor's 11th message, and a thread opened by the agent (FR-13) at once. `f7e39ae1` prevents it: a window that would open on an agent message starts one message earlier, and if it still opens on one, a neutral turn `...` goes in front. Whether Haiku rejects such a conversation is not known.
- **F7. How the model is chosen.** `modelconfig.resolve` takes the first of: the workspace override (`WorkspaceConfig.agentModelOverride` for agent steps), the step's `config.model`, the overlay's `defaults.step`. On this machine:
  - `ws:demo` has the override `anthropic/claude-haiku-5-5`, and `~/.config/graphmind-ai-lab/models.json` names the same model as `defaults.step`.
  - `salesperson@v9` names `lmstudio/mistralai/ministral-3-3b`, so v9 in a workspace *without* the override would call a model that is not here.
  - Every `StepRun` stores `resolvedModel` and `modelSource`. The query generator inside `query_graph_data` resolves the same way.
  - `ensure_demo_models` looks for LM Studio models derived from `config.model` and ignores the override, so `start_demo.sh` needs `DEMO_ENSURE_MODELS=0` here.
- **F8. All replies go through one point:** `executor._handle_tool_call` with `post_message`, also for the implicit fallback. That is where a reply can be checked or rewritten.
- **F9. The HTTP surface is gated by tables.** Every `/shop/api` route needs a `ROUTE_CLASSES` row, `responses={…}` and the per-route contract tests in `tests/test_storefront_api.py`; the `Services` methods reached are pinned as a set. New routes must extend these, not bypass them.
- **F10. The SPA shell** is a phone layout with four sheets (`layout/`, `components/sheets/`). The header, with the name "Storefront", is shared with the presenter page.
- **F11. The demo's design** is 336 lines of plain CSS with tokens, 3:2 image frames, and self-hosted Latin fonts (which cover Portuguese and Spanish). The demo has four categories; the agent's catalogue has eight, four of them with one product, so "same category" does not give enough related products.
- **F12. Haiku is called through Anthropic's OpenAI-compatible endpoint** by the unchanged client. No temperature is sent (Haiku refuses any value below 1), so replies vary between runs. Thinking is on by default. That endpoint has no prompt caching (`https://platform.claude.com/docs/en/api/openai-sdk`). An interactive turn does not retry a `429`; it fails. The server discards the token counts in each answer, and nothing records what the shop's calls cost.
- **F13. `cpg/tests/golden/system-units.json` lists `cyber-shop-demo`** as a unit, so deleting the folder breaks that test until the file is regenerated.

## 3. Design

### 3.1 Product content (FR-1, FR-2, FR-5, FR-6, FR-11)

One source file, `falkor-chat/scripts/data/catalog.json`, holds the 15 products. `seed_catalog.sh` loads it into `reference`. The page and the agent both read it from the graph, so they cannot disagree.

| Where | Fields |
|---|---|
| `Product` (extended) | existing fields, plus `badge` (`"bestseller"`, `"new"` or absent), `featuredRank` (integer or absent), `relatedIds` (three product ids, chosen by hand) |
| `ProductText` (new label, 45 nodes) | `productTextId` (`<productId>:<locale>`, unique), `productId`, `locale`, `categoryLabel`, `tagline`, `description`, `specs` (JSON string: ordered `[{"label","value"}]`), `imageAlt` |

`(Product)-[:HAS_TEXT]->(ProductText)`. The seed becomes `MERGE … SET`, so re-seeding updates. Names, categories and prices stay as they are now; `verify_catalog.sh` checks 15 products, 45 texts and content equal to the file.

*Why a separate node per language:* one read returns exactly one language, which keeps the model's input short, and a fourth language needs no schema change. Rejected: per-language properties on `Product` (every query names every language) and text files in the SPA (the agent could not read them).

**Context cost rule.** Only `lookup_product_fact` returns details, for one product, in the conversation's language. Lists and "not found" results stay as short as today. Limits per product and language: tagline 60 characters, description 280, five specifications of 45 characters each. That is about 200 to 300 tokens per lookup (*estimated*; measured in U5b).

### 3.2 Cart, shipping and orders (FR-4, FR-14)

**Shop rules** are constants in `pricing.py`: free shipping from $150, $15 otherwise, returns within 7 days of delivery, 2-year warranty. One function computes money, in cents: `cart_totals(lines) -> {subtotal, shipping, total}`; it sums `lineTotal`, which cart, summary and order lines all have, and raises if one is missing; shipping is 0 for an empty cart. Everything that shows a total uses it: the cart, the order, the agent's tools and its messages. The prompt text and the catalogue response read the same constants.

- `services.get_cart` returns `{items, subtotal, shipping, total}`.
- `Order` gains `shipping`, stored when placed. Both order reads return `{…, subtotal, shipping, total}`; an order without `shipping` reads as 0.
- Money is written `$1,234.56` everywhere, in all three languages, so page and chat match (`i18n/format.ts` stops varying by locale).

**Clicks send changes, never a new quantity.** If a visitor sees 1 and presses "+" while the agent adds 1, "set to 2" loses a change and "add 1" does not.

**One click is one query**, starting from the visitor's `User` node. It creates the customer and cart if missing, changes the line and records the click's `opId` (the cart keeps the last 200; a repeat changes nothing). It does nothing unless the visitor still exists *and* still has the conversation the click came from. So a click that meets a reset leaves no half-made cart, no cart without a visitor, and nothing in the new, empty cart. To recognise the conversation, `/state` and `/session` return an opaque `visit` value, a hash of the current thread id, and each click sends it back.

**A click stays pending until its result is known.** Definite answers are `200`, `401`, `404`, `409` and `422`. Anything else, including a dropped connection, a `503` or a `504`, is retried with the same `opId`, with growing pauses for up to 30 seconds. Then the page says the change is not confirmed and offers "Try again", still with the same `opId`; that product's buttons stay disabled meanwhile. **"Try again" is withdrawn as soon as a later click is answered with `200`.** That answer shows the real cart, so the product's buttons work again and the notice becomes "Please check the quantity of …". A retry therefore never comes after a newer applied click of that page. The 200 remembered `opId`s leave room for clicks in another tab, which this page does not see. Starting a reset drops pending clicks.

**An order is only placed for a cart the visitor has just been shown.** Each time the shop or the agent asks for confirmation, the shop stores what was shown (lines with unit prices, totals, address, message id; fields in §4) in `Cart.shownSummary`. This includes a rewritten opener and a turn where the agent's own question replaces the server's. The summary counts only while that message is the agent's latest one. A **new** message and its summary are two writes; if the second fails, the message stands and any older summary names an older message, so a "yes" shows the cart and asks again. When `place_order` is called:
- The live cart, with today's prices, equals the summary stored before this turn, and the address is the one shown: the order is placed, and the summary is cleared.
- The same, but the address was missing and was saved in this turn: the order is placed only if the saved address appears in the visitor's message (ignoring case, spacing and punctuation). Otherwise the shop shows the saved address and asks.
- Anything else, a changed price included: nothing is ordered. The shop shows the current cart and asks again, or asks for the missing address.

The order query itself requires every shown line to still be in the cart, then subtracts exactly those quantities. A removal at that moment stops the order and shows the new cart. An addition at that moment stays in the cart. Removing a whole line becomes one query.

**A summary authorises one order.** The policy passes the stored summary to `services.place_order`. It never calls it without a stored summary: `shown=None` orders the live cart without any confirmation. The service returns `cart_changed` if a product is gone, or if a price or the total is no longer the one shown (a new release can change the shipping rule). The order query itself requires that the cart still holds exactly this summary, and clears it with the order, so a repeated call cannot order again. After a placed order, the policy also holds any further `place_order` in the same turn.

**An order whose answer is lost** (redis `TimeoutError` or `ConnectionError`) is sent once more with the same `orderId` and parameters. If the first attempt was saved, the query says so and writes nothing; both answers mean "placed". The order returned is read back by its id (details: graph note, G4 step 5). If the second attempt fails too, the error is raised and the turn fails. The shop then does not say that nothing was ordered; the order page shows what is true. A reset keeps waiting for the turn to end, as today, so it never falls between the two attempts.

`services.place_order` no longer calls `ensure_customer`, which would write a customer for a visitor who has just been reset. An order's total is the sum of its lines plus its **stored** shipping, never `cart_totals`, so a later change of the shipping rule leaves old orders as they were.

### 3.3 HTTP contract (`/shop/api`, live spec `falkor-chat/docs/SERVER.md` §1.4)

| Route | Cred | Class, op | Contract |
|---|---|---|---|
| `GET /catalog?language=` (changed) | **none** | reads-only | `{products: [{productId, name, category, categoryLabel, price, imageUrl, imageAlt, badge, featuredRank, relatedIds, tagline, description, specs}], policies: {freeShippingFrom, shippingCharge, returnDays, warrantyYears}}`; `422` unknown language |
| `POST /cart` (new) | participant | writes, `cart` | `{opId, visit, productId, op: "add"\|"remove", quantity?: 1–20}`; `remove` without quantity removes the line. `200` cart plus `applied` (false for a repeat); `401`; `404 unknown_product`; `409 visit_reset`; `422` |
| `PUT /language` (new) | participant | writes, `language` | `{language}` → `200 {language, languageLocked: false}`; `409 language_locked` with the current `language`; `409 turn_in_progress`; `401`; `422` |
| `POST /checkout` (new) | participant | writes, `checkout` | `200` the agent's posted message; `409 cart_empty`; `409 turn_in_progress`; `401` |
| `POST /order/advance` (changed) | participant | writes, `order` | `{orderId, transition: "fulfill"\|"deliver"\|"cancel"}`, with the order the page shows. `409 order_not_current`, nothing changed, unless that is the visitor's current order; the write itself decides this, so no newer order can come in between. An unknown order, another visitor's and an older one get the same answer. Also: `409 order_transition_refused` with the current `status`; `404 no_current_order`; `401`; `422` |
| `GET /state` (changed) | participant | reads-only | adds `language`, `languageLocked`, `visit`; `cart` and `order` as in §3.2 |
| `GET /presenter/spend`, `POST /presenter/spend/ack` (new) | presenter | no-graph | §3.9: `{counting, total, unknownCalls, notices: [{id, total, at, calls}]}`, with `total` and `unknownCalls` null if the record cannot be read; ack takes the `{id}` that was shown (`"10"`, `"unknown:<at>"`); `401`, `403` as the other presenter routes; ack: `422` no such notice, `503` record not writable |
| `POST /session` (changed) | none | writes, `join` | request unchanged; the response gains `visit` and loses `welcome` (the SPA greets in the current language) |

The cross-cutting `503`/`504 <op>_state_unknown` answers follow from the class; on `/cart` the SPA treats a `503` as unknown too, because the write may have been saved. All other routes keep their contracts. The catalogue is the only read without a credential. It holds no visitor data; this replaces the "no unauthenticated read" stance of `docs/plans/salesperson-ui.md` §4.9 for that route only.

### 3.4 Visitor, language and reset (FR-7, FR-8, FR-9)

- **Before a name** there is no participant and nothing is polled. The language is in `localStorage` (default `en`, never guessed from the browser). Cart, order and profile show their empty state.
- **First "Add to cart" or first opening of the chat** shows a name dialog in the current language. After joining, the pending action runs with the *new* credential. Closing the dialog cancels the action.
- **Language after joining** lives on the participant. It is locked exactly when the conversation contains a message from the visitor; no separate mark is stored, so the two cannot disagree, and a reset unlocks it by starting a new conversation.
- **`PUT /language`** changes the language only while it is unlocked, and rewrites a checkout opener (text, the two parts of §3.6 e, and summary) in the same query. If the cart has been emptied since, the opener says so and the summary is cleared. If the query answers that the conversation or opener is no longer the one read, the route reads the visitor again and tries once more. It books the visitor's turn while it runs, so it cannot overlap a checkout or a first message.
- **`POST /messages`** writes the message, then reads the language again and passes that to the agent's turn. If that read fails, the message stands, the language is locked and no reply comes. The page shows today's "no reply" notice, and the visitor's next message works normally.
- **Agent openers do not lock**, because they are not the visitor's.
- **Reset:** the visitor stays on the page with the same name and language, an empty cart and chat, and a working language menu. The "choose your language" step is deleted.
- **After "reset everyone"**, the next poll gets `401`: the SPA clears the session, returns to the front page and starts in English.

### 3.5 The agent speaks first (FR-13)

`POST /checkout` posts a message as the agent, in **fixed wording written by the server** from the live cart: lines, subtotal, shipping and total. With an address on file it shows it and asks whether to place the order. Without one it asks for the address and says the order will be placed once it has it. No model is involved.

- It books the visitor's turn while it runs. If the agent is still replying, the SPA opens the chat and retries when the turn ends.
- Before the visitor's first message, a second checkout rewrites the opener and its summary in one query. The route reads `language_state` first, because the summary carries the opener's message id.
- Otherwise checkout posts a new message, or none if the last message is already identical, and then stores the summary in both cases. If storing fails, the route answers `503`. The message stands and nothing can be ordered on it (§3.2); the next checkout finds it identical and stores the summary.
- The visitor's answer starts the normal turn.

**A conversation the agent opened** reaches the model starting on the visitor's side, for any window size and without dropping a visitor's message: the opener begins with a `Shop` line (§3.6 e), and `f7e39ae1` covers an agent message without one. U4 tests the opener followed by "yes" with today's assembly, U5b with the split.

### 3.6 Exact names, carts and totals (FR-6, FR-16, AC-18)

The server writes the facts, then the agent's own words follow. The storefront passes one object, `ShopTurnPolicy` (new `shop_turn.py`), to `WorkflowExecutor`; without it, workflows behave as today.

**(a) The agent sees the cart.** Each turn's CONTEXT block gains the current cart (name, quantity, total; no ids, so it cannot authorise a write) and, when an order awaits confirmation, what was asked. It is not stored in the run. It also says what the visitor changed in the cart by clicking since the agent began its last reply, with exact names and quantities: `cartChangedByCustomer`, "Note from the shop: … removed 1 × Wireless Mouse Pro; changed Mechanical Keyboard K200 from 2 to 1 …". The note calls itself information, not a request, and says not to correct or apologise for earlier words about the cart because of such a change; so does the prompt, which adds that a real mistake is corrected. It stands outside the visitor's message, which the guards read, so it can neither authorise a write nor name a product for (b).
- *How the shop knows:* each reply stores the cart of its turn's start with the agent's own changes and orders applied (`lines` in `agentCart`, (e)); the next turn compares that with the live cart. A click during a reply is therefore named in the next turn. After a change whose answer was lost, the live cart is stored instead. A checkout message stores none; its summary (§3.2) is compared.
- *Clicks stay known* as long as the messages around them are in the window. The first reply of a turn also stores what its note named (`clicked` in `agentCart`), because two stored carts differ by the agent's changes as well, so the clicks cannot be worked out from them. For each such reply in the window, the model gets one line on the visitor's side, before the message that the reply answers: "Shop (note, not from the customer): … the customer changed the cart on the shop's page: … CONTEXT has the cart as it is now." `ShopTurnPolicy.notes` returns these lines by message id and `executor._assemble_messages` places them. They are no messages: the window does not count them, and the guards never see them.
- *No note:* nothing changed, a new conversation, a reply without the property, or a last message that is not the agent's (its turn failed or still runs, so the difference may be the agent's doing).
- *Known limits:* clicks around a failed turn, and between a reply and a checkout message, are never named. A click that the agent's own removal in the same turn takes back is named with less or not at all. If a turn posts a message, then changes the cart, and neither its last message nor `finish` can be saved, the next note names that change as the visitor's.

The thread window becomes a setting, `FALKORCHAT_STOREFRONT_THREAD_WINDOW`, default 12 messages (method note §7.1): cheaper on Haiku, and short enough for a small local model. When the window cuts the thread, CONTEXT also has `"earlierMessagesNotShown": true`; otherwise the key is absent.

**(b) An item already in the cart is not added again by guesswork.** `add_to_cart` for a product that was in the cart when the turn started is held unless:
- the visitor's message names it: after removing the full names of other products, a word of three or more letters of its name remains; or
- the agent's previous message is the server's question about exactly this product.

A held call tells the model not to add it. If the turn changed nothing else in the cart, the reply ends with the server's question: "You already have 1 × Wireless Mouse Pro. Add 1 more?" The K-085 case is blocked. Two gaps remain. "Add the gaming pad for my mouse" shares a word with the mouse in the cart, so a wrong re-add would pass; U6 includes such a script. And a product that the visitor removed by a click can be put back unasked: only the prompt and the notes of (a) forbid it. *Rejected:* holding such an addition unless the message names the product, because "put it back" or "the cheaper one, then" names nothing and would be held. Any addition of a product that an earlier note names as removed is looked at when the replies are read.

**(c) Facts blocks.** A reply is every facts block its tool results call for, then the agent's own words, then at most one server question. Blocks add up; none replaces the agent's words, except below a plain order (see there).

| Tool result in the turn | Facts block |
|---|---|
| `add_to_cart`, `remove_from_cart`, `clear_cart` done (each returns the live cart after the change, as `view_cart` does) | what changed, then the live cart with subtotal, shipping and total |
| `view_cart` | the live cart with totals |
| `place_order` placed | receipt: lines, subtotal, shipping, total, address; then "what changed" and the live cart only if items are left in it |
| `place_order` not confirmed, or cart changed | the live cart with totals; question: "Shall I place this order?" with the address |
| `place_order` without an address | the live cart with totals; question: the delivery address |
| `place_order` on an empty cart | "Your cart is empty." |
| `filter_products` with rows | list: exact name and price of each; none if the turn also changed the cart line of a product in that list (the agent was only looking it up). The visitor's price limit holds for it, see below |
| `query_graph_data` rows that name products | the same list under the same rule, with prices read from the catalogue |
| `lookup_product_fact` found | exact name and price, unless that product is already in a "what changed" line |
| `query_graph_data` counts, other rows or no match; `filter_products` without rows; `lookup_product_fact` not found; `get_profile`; `save_profile` | none |
| held re-add, with no other cart change | none; question: (b) |
| other held or refused calls | none |

- **Combinations.** Blocks appear in the order receipt or cart, lists, products. The cart appears once, as it is at posting time. A product appears once across lists and lookups. If several questions apply, the last `place_order` result wins, then the held re-add. The server's question is left out only if the agent's own words already ask for the same thing (an address, or placing the order) and pass the checks. The address line stays in either case, below the agent's question, because a yes orders to that address.
- **A list keeps to the visitor's price limit (FR-16).** The limit is the one the agent gave to `filter_products` in this turn, before or after the list. Every list, also one from `query_graph_data` or from a search without a limit, loses the products outside it. Several limits add up ("under $25 or over $300"). A limit used with an existing category does not hold for a search in another one, also when nothing in the first fitted. A product that the visitor calls by its full name stays, and so does one that was looked up. The tool results, counts and averages are not cut: the agent may answer about the whole shop. *Known limits:* if the agent gives no limit to `filter_products`, the shop does not know one. After a limit without a category, or before a `query_graph_data` for something else, products of another request of the message are left out too ("peripherals under $30, and all your headphones"). The agent is not told what the shop leaves out. *Rejected:* cutting the results of `query_graph_data`, which would falsify "the most expensive product", and reading the limit from the visitor's words.
- **Ordering from the chat.** The prompt tells the agent to call `place_order` when the visitor wants to order. Unless the message just before showed the cart and the address and asked for this order, that call never orders: it shows the cart and asks. The question may be the shop's own or a plain one of the agent; a question of the agent counts only in a closed list of forms, as the only question and without an offer before it. So the visitor always gets the summary and the question, whichever tools the agent also used.
- **A plain order is answered by the shop alone.** If `place_order` was held in the turn, so that the shop shows the cart and asks for the yes or the address, the agent's words are left out and not checked, provided that the visitor's message asked for the order and nothing else. `shop_order_message.py` holds the closed forms, one set for all three languages: wanting to order, or place, confirm or complete the order or purchase, or check out; the address on file, word for word; a yes, if every question and offer of the agent's last message is in a closed list of forms that ask whether to place this order or for the address ("Would you like two in your order?" and "… the order without the speaker?" are not); and greetings, "please", "thanks" and the like beside them. The words stay if any other word is left over, if the message has more than 40 words, if the agent used a tool other than `place_order`, `save_profile`, `get_profile` and `view_cart`, or if the visitor's message before has no answer yet. "What is the total? I'd like to order" keeps them. *Known limit:* "order it" is not recognised.
- **Cart tools tell the agent the result.** Their `cart` holds clicks made meanwhile. If it cannot be read after the change, `cartNotRead` says instead that the change was made and that `view_cart` shows the cart.
- **Every fact is posted once, whatever happens to the agent.** At the end of the turn, `finish` posts all facts not yet posted, with the question if one is due. That covers an agent that said nothing, one that posted first and changed the cart afterwards, and a model call that failed after a change or an order. In the last case `finish` runs before the error is passed on.
- **A second message in the same turn** carries only new facts and new words. If the shop's question is still open, it is asked again below them, with the cart for an order or an address, because a yes counts for the latest message only.

**(d) Five checks on the agent's own words.** Before posting, `shop_checks.py` tests each sentence:

| Check | Fault |
|---|---|
| Name | Names spelled exactly as in the catalogue are removed first. Then a fault is: (1) a whole name in any other case, dashes or spacing, except the names that method note §3.1 allows in lower case in running text, because they are also the ordinary words for the thing; (2) a remaining model mark ("XL", "K200", "X3", "Series 5", "7-in-1") in any case or dashes, "Pro" only with a capital (Portuguese "pro" means "para o"), or another distinctive word of a name ("Wireless", but not "4K", which is also an ordinary description) written with a capital inside a sentence; (3) a capitalised, bold or listed phrase with a product word (a per-language list in `catalog.json`: mouse, *ratón*, *teclado*, *fones*…). (2) and (3) do not apply to a phrase that the visitor's message or this turn's product text also contains, *after exact names are removed there too*. So a specification line such as "Stand: Adjustable height" passes, and so does a category name from a closed list per language, alone on a list line ("- Pantallas") or before a colon and an exact name ("- Teclados: Mechanical Keyboard K200"); (4) in a turn whose tools returned a list of products, or two or more looked up and not put in the cart: words that say which products the shop has or has found, with everyday words instead of the exact names (`shop_selections.py`: "We have three options: a mouse, …", "There are four peripherals: a mouse pad, …", "These are a speaker and a pair of headphones", "I only found one product: the fitness band"). Only closed forms per language are judged, with an article or as many words as products; one product without such a count only as the answer to an open question. Known limits: other announcing verbs ("our peripherals include a …", "the Audio category has a …") and "We have four: mouse pad, mouse, …" pass; "the first is a good mouse" after "I found three options" and "the only option for calls is the webcam" are rejected; a lookup that found nothing is no selection. Kinds of goods, categories, comparisons, questions, carts, orders, changes just made and any sentence with an exact name are left alone. In such a turn the message to the model offers no ordinary words; (5) in any turn, below a heading that says what the shop has, found or suggests ("We have these products:", "Some ideas:"), a line holds exact names, section names and facts of the named product; any other product word is a fault; (6) all parts of a name together in another language, in any order or case, even if the visitor said them first. Exempt are the four names that are also ordinary words, and words of the product's page |
| Amount | with one exact product name in the sentence: not that product's price or a multiple of it, up to its cart quantity or 20. Otherwise: not a price in this turn's results or a multiple, a cart figure, a shop rule, the amount missing for free shipping, or an amount the visitor wrote |
| Count (`shop_counts.py`) | A number of items or products said of the visitor's present cart, in digits or words, that is not the cart's own at posting time: items, articles and units are the quantities added up; different products are the lines. "You have 1 left in your cart" may also mean the units of one line. A count of the cart is compared with the cart only, also when it is empty after an order; one of the order with the cart and the visitor's orders; one joined to an amount ("3 items for $289.96") with the cart or order whose subtotal or total the amount is (with any other amount it counts the whole cart only if the words say so, as in "your 3 items"); a count with a price of its own ("3 items at $29.99 each") is not joined to the total. The count in a question to place the order ("Shall I place the order for 3 items?") and in words on free shipping for all items is judged too, unless the same question would first change the cart ("Should I leave out the speaker and …?"). The message to the model gives the right figures and names what they describe, the cart or the latest order. A quantity beside an exact product name ("2 Smart Home Hub", "Smart Home Hub (2)") must be that line's; one beside ordinary words ("2 of these", "2 hubs") is not checked, so only the reading by hand finds an error there. "Your cart is empty" is a fault when it is not. A sentence is judged only in the closed forms that say this. "That makes 5 items" is one if the sentence before speaks of the cart as it is or the visitor asked how many items it holds; "5 items in total" also below the shop's own cart. "We have 15 products" is about the shop. A sentence about a list, a category, a group of goods named first ("Of the hubs, there are 2 in your cart"; after an exact name the count must be that line's), a condition, a past or later cart, or what was just added is left alone. *Contents:* a list of what the cart or an order holds, in a sentence or in lines, must name products that are there, in their quantities, and all of them unless it is marked as a part; names that follow later in the reply are not missing |
| Comparison (`shop_comparisons.py`) | A product is said to be the only item under or over an amount, or the cheapest or most expensive item, in the visitor's present cart, and by the price of one piece at posting time it is not. "Under" and "over" exclude the amount itself; of two equal prices each is the cheapest. The sentence must say itself that it compares items of the cart, or the visitor's message must be a plain question about the whole cart, in words from a closed list, in a turn in which no tool returned a product outside the cart; after a question with an amount, only "the only one" under or over that amount is judged. "It" means the one product of the sentence before. For the cheapest and the most expensive the message to the model gives the right product to say instead; for "the only one" it lists the products and asks to leave the comparison out. Everything else is left alone, such as a narrower question or noun ("the cheapest peripheral"), the shop, a list, an order, a denial, a condition, the price of a whole line, and a product that is not clear |
| Shipping (`shop_shipping.py`) | A remark that shipping is free, costs something or is still to become free, or that the order is over, at or under the limit, does not fit the live subtotal, or that of the order meant. The shop's rule and conditions pass, except that a rule led up to by a change just made ("with this product the subtotal goes up and shipping is free from $150") counts as said of the cart. The message to the model asks to leave the remark out |

These are the kinds of fault recorded so far. The name check catches every wrong name in `falkor-chat/docs/test-reports/salesperson-query-graph-data-report.md` (DEF-1), such as "Pantalla para juegos **XL**", also when the visitor wrote the product's exact name.

On a fault:
1. The agent is told which sentence is wrong and why, and writes it again: once per turn, and only if the loop has an iteration left. This also continues the loop when the agent answered in plain text instead of calling `post_message`.
2. If a fault remains, the faulty sentences are removed, and with them what says nothing alone: the short answers right before an untrue statement (amount, count, comparison, shipping), such as "Yes, it is!", "Not yet." or "Nothing!", and a "That's because …" or "That means …" right after any. A faulty *question* is replaced by the server's question for the state of the turn: the address, placing the order, the re-add, or else "Do you mean …?" with this turn's products.
3. If nothing is left to post, the visitor gets the live cart if a wrong count of it, a wrong comparison of its items or a wrong remark on its shipping was removed, else a fixed "I could not answer that. Could you ask it another way?".

If the check itself fails, the agent's words are not shown and not written again. The visitor gets the facts of the turn, that fixed sentence (unless the turn has already posted a message) and the shop's question if one is due; the error is logged and recorded.

A line that merely repeats a facts line is dropped without a retry. The checks read the words before that, so a list of the cart is judged as a whole; a fault on a dropped line does not count. If a list loses the line of a product, its other lines that give no more than a product of the shown cart or order, its quantity and price go too, and the heading with the last of them. Copied `Shop (` labels are handled before the checks, by method note §7.2. In a measured run all of this is recorded (§3.10).

Claimed actions ("I added it") are *not* checked: ordinary correct sentences look the same ("your order was placed" can be about yesterday). U6 reads every reply by hand; if it finds such faults, a check that compares with the live cart and order is added then.

*Prevention.* The prompt says the shop already shows names, prices and the cart above the agent's words, so it should answer the question, say "it", "this one" or "these", and ask what it needs to ask; when it says which products there are or were found, it uses the exact names.

*Rejected:* prompt instructions alone (no guarantee), and dropping the agent's words on factual turns in general (loses its answers and questions).

**(e) Earlier replies are sent back in two parts.** A model continues what its own earlier turns look like, so facts blocks in them would invite it to write such lines itself. Past facts therefore reach it as one `Shop` line on the visitor's side, before the agent's turn with its own words. The line's format and the special cases are method note §7.2; the queries are G8.

*Stored* on the agent's `Message`, in the same query as `text`, which stays the full visible reply:

| Property | Content |
|---|---|
| `shopFacts` | the short form of the message's facts blocks, without the label |
| `agentText` | the agent's own words as posted, then the server's question; `""` if there are neither |
| `agentCart` | for the notes in (a), a JSON object: `lines`, the cart as `productId`, `name`, `quantity`; `clicked`, what the visitor had changed, only if anything; on every reply of the agent, not on checkout messages |

`shopFacts` and `agentText` are both set, or neither. A reply without facts gets neither, because its text already is the agent's part. A message without these two is sent whole, as today. They never reach the visitor's page, which reads other queries.

| Written by | Content | Unit |
|---|---|---|
| opener: posted, rewritten, or translated by a language change | the cart's short form and its question | U4 |
| every reply with facts | from `compose` | U5b |
| `finish` | facts, and the question if there is one | U5b |

U3 builds the storage and the reading (§4). U5b builds the split in `executor._assemble_messages`; it acts only on messages that have the fields, so other workflows are unchanged.

*Rejected:* parsing the parts out of the stored text (breaks when wording changes, in three languages); a marker in the agent's own turn (the form a small model imitated before).

**Prompt and tools, `salesperson@v10`** (`proof_defs.SALESPERSON_DEF`; same topology; no `config.model`, §3.8; wording not tuned to one model):
- product details come from `lookup_product_fact`; if they do not contain the answer, say so. This replaces v9's "never claim not to know";
- if CONTEXT says earlier messages are not shown, a question about them gets the answer that the agent cannot see them any more;
- what CONTEXT says the customer changed on the page is no request, and what the agent said about the cart before needs no correction or apology;
- names stay exactly as in the catalogue, also when the agent says which products there are below the shop's list; shipping, returns and warranty from the constants;
- call `place_order` when the customer wants to order or agrees to the order shown; save an address first if they give one;
- `lookup_product_fact` returns `badge`, tagline, description, specifications and "this is everything the shop knows about this product"; `filter_products` gains an optional `badge` argument, finds a category by any name the pages show for it, in any language, and answers an unknown one with all categories beside the product list.
- **Categories have the page's name in the chat's language in every tool result**, never the stored English one: search rows, product pages, each column of `query_graph_data` that holds a category, also grouped, and every list of categories. `query_graph_data` offers its inner model the same names and turns a page's name in a filter into the stored one. A result that found nothing because a word did not match, or because no search was made, does not deny anything: it has the full list of categories and the products' names, and says how to go on; so for goods that the shop lacks no search of everything is needed, whose list would stand above the answer. An inner query for two categories at once counts as no search. If a price, a badge or another condition leaves nothing of an existing category, both tools name it and say that it exists and that nothing in it fits, also beside a count of 0; the text offers nothing outside the limit. The categories of a result count as this turn's product text for the name check (d), so "a seção Relógios" is no fault. A run without a language, which the shop did not start, keeps the stored names and the older answers.

### 3.7 Front end (FR-1, FR-3, FR-9, FR-10, FR-12)

- **Routes:** `/`, `/products?cat=&sort=`, `/product/:productId`, `/cart`, `/order`, `/profile`, all under `StoreLayout`; `/presenter` under `PresenterLayout`; anything else shows a "not found" page.
- **Style:** the demo's CSS moves to `src/styles/synthwire.css`, scoped under `.sw`, the class of `StoreLayout`. The presenter page keeps its Tailwind styles and header, with the name changed and its four icons linking to the new pages.
- **Header:** brand, "All gear" and the four categories with two or more products, language menu, chat, order, profile and cart with its count. At 720px and below the demo's menu applies, and the language menu stays visible outside it. All eight categories appear as front-page tiles and as list filters.
- **Front page:** hero with Mechanical Keyboard K200, category tiles, four featured products, spotlight on Action Camera 4K, and a footer. Badges: "Best seller" on Noise Cancelling Headphones X3 and Smartwatch Series 5, "New" on the hero and spotlight products.
- **Chat:** one `ChatDock` in `StoreLayout`, so it survives navigation. On PC it is a 420px side panel that does not block the page; at 720px and below it fills the screen. After 15 seconds of a turn it adds that this takes longer than usual; the time counts from the moment the tab sees the agent at work, not in the queue, and goes on over a reload. A failed turn (`lastTurn`) gets a note about its last message: none stands there, no answer came; it is only the shop's facts (§3.6), that the agent could not say more, and that a change or an order in them is done; words of the agent, nothing. `/state` does not name the message that failed, so the note waits until `/state` and then the messages have been read once more after the newest message was known; that happens at once. The page knows the shop's facts by their sentences (`chat/shopFacts.ts`), because `/messages` does not mark them.
- **Cart state:** clicks run one after another, in one queue per page load outside React that also repeats them while the tab is in the background and can drop waiting ones, and each response replaces the cached cart after cancelling a poll in flight, so an older poll cannot undo what is shown. Unclear failures follow §3.2; `apiFetch` lets a dropped connection through as a plain exception, which the cart code must treat as one of them.
- **Order page:** "Cancel order" asks first, in place, naming the order by its number and total; "no" comes first. The question belongs to one order and goes away when that order is shipped or a newer one is placed. The demo controls ask nothing.
- **Text:** product text from the catalogue response, everything else from `src/locales/`. All output stays plain text, never markup.

### 3.8 Choosing the model (FR-18, AC-19)

`salesperson@v10` names no model. The shop's model is an **explicit choice per workspace**: the workspace override, set with the new `scripts/set_shop_model.sh <provider/model>` (`--show`, `--clear`; it keeps the other overrides, which `write_model_overrides` would otherwise clear). `ws:demo` already has Haiku; each test workspace gets it in its setup. `start_demo.sh` stops with that instruction if there is no override, because the fallback, `defaults.step`, serves every workflow and names a different model in the shipped overlay. A server started by hand without an override logs a warning naming the model. *Rejected:* naming Haiku in v10, because a published definition cannot change, so another model would need a new version.

To use another model later:
1. Declare it in the provider file the server reads (`FALKORCHAT_OPENCODE_CONFIG`), with its settings, and its price if it is paid, in the overlay.
2. Set it with `set_shop_model.sh`.
3. Set `FALKORCHAT_STOREFRONT_TURN_WORKERS`, and the thread window if needed.
4. Run the §6 checks on it before a demo. Every live script requires `--expect-model` and rejects a turn whose `StepRun.resolvedModel` differs.

`ensure_demo_models` resolves the model the way the server does, override included. If it is not an LM Studio model, the LM Studio checks are skipped with a notice (the storefront never embeds). `start_demo.sh` prints the model, refuses a paid one without a known price, and defaults to 2 turn workers for an LM Studio model and 16 for a hosted one.

**Failures of a hosted model.** A call that is silent for 45 seconds is given up (`models.<ref>.timeout` in the overlay, also for the call inside `query_graph_data`) and not repeated; local models keep 180. A per-machine overlay replaces the shipped file, so it needs the same line. For the shop's turns, each model call is retried up to twice (after about 2 and 8 seconds) when `retry.is_transient` says so. A model call changes nothing in the shop, so this is safe. After that the turn fails as today, with its facts posted.

### 3.9 Spending record and warnings (FR-19, AC-20)

**What is recorded.** With the storefront enabled, every model call to an address that is not on this machine or a private network gets one row in a small SQLite file, `~/.local/state/graphmind-ai-lab/spend.sqlite3` (`FALKORCHAT_SPEND_DB`): time, component `shop`, model, tokens, cost, status. No text, no credentials. A wrapper around the transport in `modelconfig._build_llm` writes it, so the agent's calls, retries and the query generator are all covered. The row is written *before* the call and completed afterwards:

| Outcome | Recorded as |
|---|---|
| answer with token counts, price known | its cost |
| `4xx` except `408`; connection refused or address not found | no cost |
| everything else: `408`, `5xx`, timeout, connection lost, unreadable answer, error inside a `200`, no token counts, process died, no known price | **unknown** |

A call still running is not unknown yet: an open row counts as unknown after 10 minutes. An answer can still come later, because the 180-second limit applies to each wait for data, not to the whole call. It then completes the row, and a known cost takes the call out of the unknown ones. The exception type alone does not separate these cases (`kind="connection"` also covers a connection lost while sending), so the wrapper looks at the status and the underlying error.

Haiku's price is a dated constant in the new `spend.py`; the overlay's `models.<ref>.price` sets or changes a price without code. `ModelGateway._resolve_element` must remove that key, as it does `timeout` and `dim`, or it is sent to the provider.

**The record's contract** is one file, `falkor-chat/server/falkorchat/spend_schema.sql`, owned by U0a:
- *Units:* money in whole billionths of a dollar, times in whole UTC milliseconds.
- *Tables:* `calls` (what is recorded above, plus `started_at`, `overdue_at`, `finished_at`, `unknown_at`, `dismissed_at`) and `warnings` (step, total at that step, `at`, `dismissed_at`).
- *Views:* `spend` (total, number of calls, number of unknown calls, highest cost of one call), `unknown_calls` (id, `unknown_at`, `dismissed_at`) and `notices` (what is not dismissed: id, total, `at`, number of calls). They hold the only definition of a total, an unknown call and an open notice. The presenter route, `shop_spend.sh`, the live scripts and the dashboard read these views, never `calls`.
- *Unknown call:* a finished row without a cost that is not free, or an open row past its `overdue_at` (written plus 10 minutes). An open row dated more than 10 minutes in the future, after a clock change, also counts; a smaller step back does not, or every running call would raise a false notice. `unknown_at` is the moment the call became unknown, and does not change when it finishes late. For an entry written late after a write failure (below), it is the moment of writing, so a notice shown before cannot cover it.
- *Version:* `PRAGMA user_version` = 1, raised only when an existing reader would break. Readers check it first.
- *Writes:* every write uses `BEGIN IMMEDIATE`, so two processes wait for each other instead of failing.

`spend.py` uses only the standard library, so scripts and tests can load it by path.

**The warnings.** Completing a row adds up the total and inserts one `warnings` row for each multiple of US$5 (`FALKORCHAT_SPEND_WARN_USD`) newly reached, in the same transaction, with the multiple as key. So neither two processes nor a restart can lose or repeat one. Unknown calls share one notice of their own, which does not wait for a US$5 step. Its id carries the latest `unknown_at` shown. Dismissing it marks the calls that were unknown up to that moment, so any other unknown call brings the notice back, and a marked call that finishes late does not.

| Place | What the owner sees |
|---|---|
| Presenter page | a notice until dismissed: "The shop's paid calls have passed US$10. Total so far: US$10.03, plus 2 calls of unknown cost." |
| Server terminal | the same text as a warning line, once per notice, and again when another unknown call joins; at start, one line with the total and the notices still open |
| Dashboard | the same notices in its Summary, view only |
| `scripts/shop_spend.sh` | total, unknown calls and notices at any time, each notice with its command: `--dismiss 10`, `--dismiss unknown:<at>` |

`--dismiss` refuses an id that was never a notice; one already cleared is reported, not an error.

**A check every minute** in the server (`app.py`, beside the sweep loop, and once more at shutdown after the last turns) reads the notices, prints new ones and writes what is still waiting (below). It is what announces a call that becomes unknown by the clock, also when the server that made the call was killed and restarted within the 10 minutes.

Dismissing in one place clears the notice in all of them. **Without a presenter key** there is no presenter page. The other three work the same, and `start_demo.sh` says so and names the dismiss command.

A warning never stops the shop. **If the record cannot be written**, the shop also continues, and the presenter page and the terminal say that calls are not being counted. The server keeps each unwritten entry in memory under its call's id and writes it at the next minute check, or at shutdown, so a visitor's call never waits for the backlog; a step passed by such calls is announced then: a call whose outcome is known by then gets that outcome (cost, free or unknown), and one still running gets an open row. An entry whose row already exists completes that row, so no call counts twice. Only when nothing is waiting does the message go away. A server that ends before that loses these entries; the terminal has then already said how many calls were not counted.

**Dashboard part.** A new check, `dashboard/dashboard/checks/shop_spend.py`, source `shop-spend`, area "Waiting on you". FR-19 is the authority for adding this source to the dashboard's closed list.
- *Place in the list:* registered after `coordination`, so that spending rows never push the owner's questions out of the visible rows.
- *Findings:* one `spend-warning` per undismissed US$5 step (title "Shop spending passed US$10, now US$10.03"; detail: total at that step, unknown calls, when) and one `spend-unknown` for undismissed unknown calls (number of calls and total in the title). The identity of a row is the step, or `unknown`, so it stays the same row while the total changes. Both are urgent, the page's default for a new kind. With nothing to dismiss the area shows nothing, as its rules require. A spending total without a warning is not a problem and is not shown.
- *Clearing:* the dashboard has no button. The check puts the whole command, from the repo root, into the finding's details as `to dismiss` (`falkor-chat/scripts/shop_spend.sh --dismiss 10`). It is built only from the step number or, for unknown calls, the `<at>` number of the notice. When `DASHBOARD_SHOP_SPEND_DB` is set, it starts with `FALKORCHAT_SPEND_DB=<quoted path>`, so that it acts on the record shown. The guidance entry says in words to run it, because its own commands are fixed text. The row goes within 60 seconds of dismissal anywhere.
- *Reading:* `sqlite3` with `mode=ro` and `PRAGMA query_only`, and a 2-second lock wait. The record therefore uses SQLite's rollback journal, not WAL, whose readers need to write a side file. Path: `DASHBOARD_SHOP_SPEND_DB`, absolute, same default as the shop's, escaped in the SQLite address (`#`, `?`). If the shop's path is changed, this one must be too.
- *Failure:* a record that exists but cannot be read, or has an unknown version, gives the notice `shop-spend unreadable: record-unreadable` (new reason class), never an empty area. A writer killed while saving can cause this until something next *reads* the record through a writable connection: the server does so every minute, and `shop_spend.sh` always. A missing file means the shop never ran with counting on and shows nothing; missing is only what the file system reports as "not found". Any other error, a broken link on the path, and a missing file at a path set explicitly, is unreadable. That the shop cannot *write* its record is visible to the dashboard only if the file is unreadable too.
- *Guards:* the import guard in `tests/test_guards_readonly.py` allows `sqlite3` in this one file, with a planted violation. A test compares the folder's files and bytes before and after a check on a healthy record, on one left by a killed writer, and with no record.

**Other paid tools later.** The gateway's own record (`docs/requirements/simple-hosted-key.md`) can join the total once it is finished, by adding its sum per `component`. This plan changes none of its files. *Rejected:* storing rows in FalkorDB, because test runs use throwaway workspaces and one total must span them all.

**Paid test runs.** The live scripts read the same record:
- They do not start if the record is unreadable or the model has no price.
- Before each new conversation they require `counting: true` from `GET /presenter/spend`; otherwise calls that still wait to be written could take the run past a step or the budget.
- After each conversation they check that the record gained rows for it, and stop if not. This catches a failing record, another `FALKORCHAT_SPEND_DB`, or counting switched off.
- After each US$5 step they finish the conversation, report total, turns done and faults so far, and exit. They continue only with `--resume`, after the coordinator has seen the report.
- They exit for good when the next conversation could pass `--budget` (§4). Unknown calls count at the highest cost seen for one call.
- A load run is not interrupted, which would spoil its waiting times. It starts only if its upper cost fits before the next step.

### 3.10 Recording a measured run

No setting records complete turns today: `app.py` builds the trigger without `trace`, and traces cut texts to 200 characters and are written only after a step has succeeded. U5b adds a separate recorder, `turn_record.py`.

- **Setting:** `FALKORCHAT_TURN_RECORD`, an absolute path to a JSON Lines file outside the repository. Unset, the default, nothing is recorded. It is on in every paid run of U5b, U6, U7c and U8.
- **Content:** one line per event, written at once and uncut, so a turn that fails halfway leaves what happened before. Each line carries a turn id, the thread and the id of the visitor's message. Together the lines hold every value of method note §7.3:

| Line | Written by | Values |
|---|---|---|
| `server` | `app.py` at start | process id, time, commit, spending record in use and whether it is a test record |
| `turn_start`, `turn_end` | executor; cart, orders and address from the policy | time, visitor's message; cart, orders and address at that moment; failure, if any |
| `request` | executor, before each model call | number of thread messages, id of the first, window cut or not, role of the first turn, stand-in added or not |
| `answer` | a wrapper around the transport in `modelconfig._build_llm`, for any address | model that answered, tokens, cost, status; also for the query generator's calls and for each retry |
| `tool` | executor | name, arguments, full result; held or refused, with the reason |
| `check`, `reply` | policy | original text, faults with their sentences, rewrite asked for and its text, removed sentences and labels, replaced question, `leftOut`, the agent's words left out below a plain order, and `error`, what a failed check raised; then message id, facts blocks, own words and question separately, and which question is open, whoever asked it: `orderQuestionOpen` (cart and address shown, a yes orders them) or `addressQuestionOpen` (cart shown, the missing address asked for); never both, and neither if storing the summary failed or its answer was lost (in that last, rare case the answer can order all the same) |

- **Shared turn:** the current turn is kept in a `ContextVar`, set at the start of a turn and reset in a `finally`, because turns run on reused threads. So the wrapper needs no new parameter. The wrapper records neither headers nor addresses, because headers carry the key.
- **Cost** uses the price function of `spend.py`. For each conversation the runner compares the sum with the growth of the spending record (§3.9), whose contract does not change.
- **If a line cannot be written**, the server logs an error and the shop continues. The runner notices the missing line.
- **Privacy:** the file holds chat texts. It is created readable by its owner only, holds invented visitors, and is deleted by the coordinator after the feature's close.

**The runner**, `salesperson/scripts/agent_run.py`, plays the method note's scripts, compares cart and orders with the graph, and contains the loader that reads the file. It refuses a paid run unless the file's latest `server` line belongs to a running process, and stops after the first conversation if the loader misses a value.

**Test spending record.** The stub model runs on this machine, and calls to this machine are not counted (§3.9), so the money rules would first run with real money. A spending record whose file name ends in `.test.sqlite3` is therefore a test record, and the name is the only switch:

| `FALKORCHAT_SPEND_DB` | Calls to local addresses | Calls to all other addresses |
|---|---|---|
| any other name, or not set | not counted, as in §3.9 | counted, as in §3.9 |
| `….test.sqlite3` | counted by the same rules | **refused before anything is sent**, without a row |

Test calls cannot enter the real total, because they are only ever counted in a file of another name. Paid calls cannot hide in a test record, because the shop makes none while one is in use. Left on by accident, it stops the agent visibly: every reply fails, and the server says at start "Test spending record: paid models are blocked". U5b builds it in `spend.py` and `modelconfig._build_transport`, embedders included; the schema and the views do not change. The runner refuses a paid run on a test record, and a dry run on any other. *Rejected:* a separate on/off variable, which could stay set beside the real record.

**Dry run before any paid call:** S12 on the stub model with a test spending record, with a price for the stub in the overlay. The loader reads back every value of method note §7.3 and compares it with what the stub sent. The stub's script includes a fault, a rewrite, a held call, a copied label and a tool result of more than 8,000 characters.

*Rejected:* switching on today's trace. Its limits would have to change for all workflows, it loses failed steps, and a reset deletes it.

## 4. Build units

Order: U0a, U1a, U1b → U0b, U0c, U2, U3 → U4, U5a → U5b offline → **cost gate** → U5b paid → U6 → U8 → U9 → U10. The acceptance set is written beside U5a. U7a and U7b start once U4 is in, U7c once U5b's offline part is in. Each file below has one owner at a time. Each unit leaves its component's suite green and is reviewed by `analyst`. A unit starts only on files with no uncommitted work of another session.

| Unit | Owner | Work | Done when |
|---|---|---|---|
| **U0a** spending record | `tdd-engineer` | §3.9 without the page: `spend_schema.sql`, `spend.py`, the minute check in `app.py`, wrapper and `price` key in `modelconfig.py`, `config.py`, the two presenter routes in `storefront_api.py`, `scripts/shop_spend.sh`; `tests/conftest.py` points `FALKORCHAT_SPEND_DB` at a temporary file for every test | AC-20 passes with simulated calls (4 to 11, restart, two processes, one call that passes two steps); one test per outcome in §3.9's table; `price` never reaches the request; a call left open by a killed server is announced in the terminal after a restart (rows written with an older clock, since the views use SQLite's); dismiss, late answer, new unknown call: the notice returns; a writer killed while saving: `shop_spend.sh` without options makes the record readable again; a write failure before and after the call: each call counted once, then the message clears |
| **U0b** notice | `frontend-engineer` | needs U0a. The notice on today's presenter page | component tests: shown, dismissed, still dismissed after reload, unknown calls alone, "not counted" |
| **U0c** dashboard | `coder` | needs U0a. §3.9's dashboard part: the check, `registry.py`, `config.py`, `model.py` (two kinds, one reason), `web/guidance.js`, regenerated fixtures; deliberate edits in `tests/`: `test_guards_readonly.py`, `test_registry.py`, `test_config.py`, `test_model.py`, `test_guidance.py`, `test_web_page.py` | dashboard suite green; the check is tested on a record written by U0a's real `spend.py`, not a hand-made one; AC-20's sequence shows and clears; tests for missing, unreadable, locked and unknown-version records; reading works while the shop writes |
| **U1a** graph note | `graph-dba` | `docs/plans/cyber-storefront-graph.md`: live-verified queries for G1–G8 below | each query runs on a throwaway `ws:` graph, with plan output for the index scans |
| **U1b** method note | `data-scientist` | `docs/plans/cyber-storefront-ml.md` (§5.1) | numbers fixed before any measured run |
| **U2** content | `coder` | `scripts/data/catalog.json` (15 products, three languages); DDL in `bootstrap_schema.sh`; `seed_catalog.sh`, `verify_catalog.sh`; length limits in a test | seeding twice into `reference-test` gives 15 + 45 nodes; a text edit is picked up; `analyst` has read all three languages |
| **U3** all graph and service work | `tdd-engineer` | every change to `repository.py`, `services.py` and `pricing.py` for G1–G8, including those U4 and U5b use; `PlaceOrderTool` in `tools.py`, adapted to the new return value: `placed` returns `order` as JSON, `empty` today's sentence, and `cart_changed`: "This call placed no order, because the cart or a price changed. Look at the cart again and ask the customer."; until U5b it calls `place_order` without a summary; `test_queries.sh` copies; own fixtures for product texts | service methods below exist and the interleaving tests of §5.2 pass; a message written without the two parts is identical to today's, and `read_thread` rows of such messages too |
| **U4** routes | `tdd-engineer` | needs U2 and U3. §3.3 to §3.5 in `storefront.py`, `storefront_api.py`; `shop_replies.py` with the opener and its two parts, cart block and money format; gate tables; `salesperson/scripts/load_demo.py` follows the new catalogue | contract tests cover all 16 routes; opener then "yes" gives a valid request |
| **U5a** checks | `tdd-engineer` | needs U2 and U1b. First the development set (method note §5.1, §5.2), then `shop_checks.py` alone (§3.6 d) and the word lists in `catalog.json`; `falkor-chat/scripts/check_set.py`, which validates and scores a set file and prints only counts per language and class | the command accepts the development set and refuses the three broken copies of method note §5.2; the developer commits the check as ready; then the coordinator runs the acceptance set, and the check meets the limits of method note §5.3. What follows from a miss is stated there |
| **U5a-set** acceptance set | author `qa-engineer`; second labels `analyst`; kept and run by the coordinator | needs U2's reviewed texts, beside U5a. Written, separated from U5a's developer and labelled by method note §5.1 and §5.2, **outside the repository** | half A labelled, validated and hashed as method note §5.1 asks, before it is run |
| **U5b** agent | `tdd-engineer` | needs U0a, U4 and U5a. §3.6, §3.8 and §3.10 in `shop_turn.py`, `turn_record.py`, `shop_replies.py`, `executor.py`, `tools.py`, `proof_defs.py`, `config.py`, `modelconfig.py`, `spend.py` (test record only), `app.py`, `ensure_demo_models.*`, `set_shop_model.sh`; v9 → v10 in `seed_salesperson.sh`, `verify_salesperson.sh`, `start_demo.sh` (also its message for a shop without a presenter key, §3.9); in `salesperson/scripts/`: the run rules of §3.9 in the live scripts, `agent_run.py` with script S12, and scripted tool calls in `stub_llm_server.py` | §5.2 tests pass offline, **including the dry run of §3.10**; then, after the cost gate, prompt trials and the measurements of §5.3 |
| **U6** early agent reading | `qa-engineer` | test plan `docs/test-plans/cyber-storefront.md`; the remaining scripts and questions as a data file, the reading sheets, planted replies and comparison in `salesperson/scripts/` (method note §2, §4, §10), reviewed by `analyst` before the first paid call; then, after the cost gate, **up to six batches, their number set by method note §8**, over the API, no UI needed | report with counts per language; **decision point, §6** |
| **U7a** shell | `frontend-engineer` | `StoreLayout`, `PresenterLayout`, styles, fonts with licences, routes, session and language, name dialog, API client (`endpoints.ts`, `hooks.ts`, `dispatch.ts`) | AC-7 flow works against a real server |
| **U7b** pages and photos | `frontend-engineer` | front page, list, product page; 15 CC0 photos, 3:2, at least 1200x800, in `public/products/`; `salesperson/PHOTO_SOURCES.md` with source and terms of each | AC-1, AC-2, AC-5, AC-11 checks pass |
| **U7c** chat, cart, order, profile | `frontend-engineer` | `ChatDock`, cart page, order and profile pages, reset; delete `layout/SheetContext.tsx`, `components/sheets/`, `CatalogPanel`, `LanguageChooser` and `JoinScreen` | AC-3, AC-4, AC-9, AC-13 pass in Playwright on the stub model; then one check by hand on Haiku, within the budget |
| **U8** acceptance | `qa-engineer` | build the page and start the server from the same commit (a new page on an old server can cancel another order than the one shown), here and whenever the shop is put into use; every AC in §5.2, load test, final agent checks on the finished shop; after the second cost approval | `docs/test-reports/cyber-storefront-report.md` |
| **U9** design approval | stakeholder | AC-1 on a PC, beside the demo | recorded in the report |
| **U10** close | `coder`, then `teco` | delete `cyber-shop-demo/`; regenerate `system-units.json` (`python -m ccg.units --golden`, from `cpg/`); whole-component live spec `salesperson/docs/DESIGN.md`; `salesperson/AGENTS.md` and `README.md` (docs tree, structure, photos); root `AGENTS.md` (`salesperson/` entries, and what `dashboard/` reads); `falkor-chat/AGENTS.md` and `README.md` (v10, seed scripts, spending record); `dashboard/docs/DESIGN.md` §1, §2.1, §2.2, §4, §5, §6.3, §8, §9 and §12, `dashboard/AGENTS.md` and `README.md` (new source); in `falkor-chat/docs/`: `DESIGN.md` §5.1, §6.1 and §7.2, `SERVER.md` §1.3, §1.4, §1.7 (tool arguments of a triggered run can now be seen), §1.8 (transport wrappers), §1.9 (CONTEXT, history split) and §1.11, `QUERIES.md` §4 (`read_thread`), §10.1 (`post_agent_answer`, both forms), §15, §16 and §18; replace K-085 and K-089 in the backlog by one item: both are closed on Haiku, and the §6 checks are due before a local model is used; `HISTORY.md` | AC-17 passes; `analyst` confirms the specs match the code |

U10 runs only after U9, because the demo is the reference until then.

**Demos during the build.** From U3 until U7c, the shop on `main` is not fit for a demo: from U3 on, totals include shipping that today's page does not show; from U4 on, the catalogue response no longer fits the page. `teco` records the last commit before U3 in the ledger. A demo in that time runs from a separate `git worktree` of that commit, with its own build. The new product data does not disturb it, and v9 stays published.

**Cost gate.** No paid call is made before U0a, U0b and U0c are merged. The stakeholder has approved **up to US$15 in total** for the first four rows below, started by agents. A repeat of U6, and U8, need a new approval with the measured costs.

| Run | Size | Expected: cost, total so far, US$5 steps | Upper: cost, total so far, US$5 steps |
|---|---|---|---|
| 1. U5b prompt trials | method note §6 | $0.28, $0.28, none | $0.93, $0.93, none |
| 2. U5b measurements | method note §6 | $0.30, $0.58, none | $1.00, $1.93, none |
| 3. U6, reserve included | method note §2, §4, §8 | $3.64, $4.22, none | $12.09, $14.02, 5 and 10 |
| 4. U7c check by hand | method note §8 | $0.14, **$4.36**, none | $0.47, **$14.49**, none |
| *Approved up to here* | | | |
| U6 again, only if the checks are changed | as 3 | $3.64, $8.00, 5 | $12.09, $26.58, 15 to 25 |
| U8: agent checks again (as 3), two 50-visitor load runs (500 turns) | 1,800 turns | $5.04, **$13.04**, 10 | $16.74, **$43.32**, 30 to 40 |

Without a second U6, the expected total is $9.40, and the US$5 step falls early in U8.

**Staying inside US$15.** The upper estimate leaves about US$0.50, so the runs are ordered by the value of their evidence:
- *Prompt work starts on the stub model*; the trials on Haiku are capped.
- *After the measurements*, the real cost per turn decides how many batches U6 runs, before it starts (method note §8). Each batch covers all three languages. The same section settles the re-run after a program defect, and below which number U6 does not start.
- *Budgets:* the scripts of U5b and U6 use `--budget 14.50`, on the record's whole total, so any other paid use of the shop in this period counts too. The last US$0.50 are for U7c's hand check, which ends at US$15; whoever does it reads `shop_spend.sh` after each conversation.
- *At US$15 everything stops*, whatever is left. The remaining checks are reported as not done and need a new approval.

*Basis of the estimates:*
- *Price:* method note §8.
- *Expected (assumed, not measured):* 4 calls per turn, 5,000 input and 400 output tokens per call; about 93 million input and 7.5 million output tokens in all. *Upper:* 6 calls, 8,000 and 1,500.
- *Limits:* no spending limit in this repository covers these calls. The owner is advised to set one in the Claude Console.

**Queries for U1a** (all parameterised, each a single query):
- **G1** `ProductText` index then unique constraint in `reference`; catalogue read for one language; one product with its text.
- **G2** one click as in §3.2: from `User` with the expected thread; must tell "applied", "repeat", "other conversation" and "no such visitor" apart.
- **G3** remove a whole line in one query.
- **G4** `place_order` for given lines, only while `Cart.shownSummary` is still the one passed (if one is), with a "cart changed" answer that writes nothing, a repeat with the same `orderId` that writes nothing, clearing `Cart.shownSummary` when it succeeds, and `Order.shipping`; both order reads.
- **G5** change the language and rewrite an opener with its summary, only while unlocked: the thread is empty, or holds exactly one message and an agent wrote it. Also the read of language and lock state for `/state`.
- **G6** rewrite the opener and its summary under the same condition.
- **G7** write and read `Cart.shownSummary` (JSON string); a reset deletes it with the cart.
- **G8** `shopFacts` and `agentText` (§3.6 e): written with a new agent message, replaced by G5 and G6, returned by `read_thread`. `agentCart`: written with a new agent message and returned by `read_thread`.

**Interfaces fixed before U2 and U3 start:** the §3.3 table, and

```python
# services.py (U3)
catalog(ctx, *, language) -> list[dict]                 # the products of GET /catalog, without imageUrl
product_details(ctx, *, name, language) -> dict | None
filter_products(ctx, *, category, min_price, max_price, badge=None, limit=20) -> list[dict]
get_cart(ctx) -> {"items", "subtotal", "shipping", "total"}
click_cart(ctx, *, op_id, thread_id, product_id, op, quantity) -> {"outcome", "cart"}
    # "applied" | "repeat" | "visit_reset" | "no_visitor" | "unknown_product"
place_order(ctx, *, shown: dict | None = None) -> {"outcome": "placed" | "cart_changed" | "empty", "order"}
    # shown: the stored summary, unchanged. None: the live cart, no summary checked (today's tool, until U5b)
    # summary = {"messageId", "lines": [{"productId", "name", "quantity", "unitPrice", "lineTotal"}],
    #            "subtotal", "shipping", "total", "address": str | None}   # None: no address was on file
    # one helper turns it into text for every write and for the comparison in G4
save_shown_summary(ctx, *, summary) -> bool             # False: no cart, nothing stored
get_shown_summary(ctx) -> dict | None
language_state(ctx, *, thread_id) -> {"language", "locked", "openerMsgId", "sameVisit"} | None   # None: no such visitor
set_language(ctx, *, thread_id, language, opener: Opener | None) -> {"outcome", "language", "openerMsgId"}
    # "changed" | "locked" | "other_visit" | "opener_text_missing" | "no_visitor"
rewrite_opener(ctx, *, thread_id, opener: Opener) -> {"outcome", "openerMsgId"}
    # "rewritten" | "no_opener" | "locked" | "other_visit" | "no_visitor"
@dataclass(frozen=True)
class Opener: text: str; shop_facts: str; agent_text: str; summary: dict | None   # always replaced together
post_agent_answer(..., shop_facts: str | None = None, agent_text: str | None = None,
                  agent_cart: str | None = None)   # facts and text: both or neither, else ValueError
read_thread(...)   # a row has "shopFacts", "agentText" and "agentCart" only if the message has them

# executor.py (U5b): WorkflowExecutor(..., turn_policy=None, thread_window=20, turn_record=None)
@dataclass(frozen=True)
class Post: text: str; shop_facts: str | None; agent_text: str | None; agent_cart: str | None = None
class TurnPolicy(Protocol):
    def start(self, ctx, run_ctx, thread_msgs, *, window_cut) -> TurnState: ...   # cart and summary at turn start
    def context(self, state) -> dict: ...                             # added to CONTEXT
    def before_call(self, state, call) -> Hold | dict | None: ...     # hold with reason, or server-side arguments (place_order: `shown`)
    def after_call(self, state, call, result) -> None: ...            # collects facts
    def compose(self, state, text, *, can_retry) -> Post | Retry: ... # (c) and (d); never Retry when can_retry is False
    def posted(self, state, post, msg_id) -> None: ...                # first marks the facts as posted, then stores shownSummary; a failure there is logged, not raised
    def finish(self, state) -> Post | None: ...                       # facts not yet posted; also called before a model error is re-raised
```

`compose` runs for every `post_message`, including the implicit one, where a `Retry` continues the loop. The policy keeps nothing between turns. The executor hands the two parts of a `Post` to `PostMessageTool` through the tool's `run` argument, never through the arguments the model writes.

**Publishing v10.** `config` is create-only, so v10 may be published to `reference` or `ws:demo` only once its prompt is final. Until U5b's review passes, use a throwaway workspace and `FALKORCHAT_REFERENCE_GRAPH`. A prompt change after that is v11.

## 5. Tests

### 5.1 Method (U1b)

The method note owns the numbers, scripts, fault definitions, limits and decision rules of every measured run: AC-18 (§2, §3), AC-6 (§4), the labelled sets for the checks (§5), U5b's measurements (§6), the history the model sees and what a run records (§7), money (§8), repeats (§9) and hand reading (§10). It is fixed before the first paid call. AC-4, AC-14 and AC-16 are checked inside the AC-18 conversations.

### 5.2 Tests per criterion

| AC | Check | Unit |
|---|---|---|
| AC-1 | Playwright: elements present, filter and sort work; stakeholder's judgement on a PC | U7b, U9 |
| AC-2 | catalogue response equals `catalog.json` and the agent's `filter_products` rows | U4, U8 |
| AC-3 | Playwright: send, change page, conversation still there, on all six pages | U7c |
| AC-4 | pytest: a click injected between the agent's cart read and write, before and after `place_order`, during a running turn; same `opId` twice; a failure raised *after* the write was saved, then the retry; a click overlapping each reset, and one retried after it (cart empty, no customer without a visitor); component test: dropped connection, `503`, `504`, and "Try again" withdrawn after a later click; live: click then ask, chat then click, click then ask for another product | U3, U5b, U6, U8 |
| AC-5 | test over all 15 products and three languages: no empty field | U2, U7b |
| AC-6 | live run per method note §4, in each language | U6, U8 |
| AC-7 | component tests: every page without a session makes no participant call; pending add and pending chat complete after the name | U7a |
| AC-8 | locale files have the same keys; no English left in pt-BR and es pages, dialog and errors; the Spanish → Portuguese sequence, live; pytest: `PUT /language` just before, during and after the first message, with an opener present; the language read failing after the message is saved | U4, U7a, U8 |
| AC-9 | Playwright: cancel after the question, and nothing changed without a "yes" or for an order that is no longer the current one; shipped, delivered, own reset without reload, reset everyone, presenter functions | U7c, U8 |
| AC-10 | text check on every route; `index.html` title | U7a |
| AC-11 | 15 files, 3:2, each with a row in `PHOTO_SOURCES.md`; `qa-engineer` looks at each | U7b, U8 |
| AC-12 | Playwright at 1440x900 and 390x844: no horizontal scroll, image ratio kept; screenshots in three languages | U7b, U7c |
| AC-13 | opener content in three languages; language still changeable after it; click "+" after the summary, then "yes": nothing is ordered and the new total is shown; a question in between, then "yes": asked again; an address the model altered: shown and asked; **one confirmation, one order:** order, click the same quantity in again, order with the same summary: refused, one order (fails without the check in the query); a second `place_order` in the turn is held; **changed price:** the price changes after the summary: nothing is ordered, the new price is shown and asked, both when the policy sees it and when only the service does; **lost answer:** a graph double that saves and then raises: `placed`, one order, with the saved lines and prices; one that raises twice: the error is raised and no reply says that nothing was ordered; the summary failing to store after the message is posted: "yes" orders nothing, and the next checkout repairs it; a language change with an opener and an emptied cart; full orders from the button *and* from the chat, with and without an address, live | U3, U4, U5b, U8 |
| AC-14 | `cart_totals` at 149.99, 150.00 and 150.01; the same figure on page, in chat and in the order; returns and warranty questions, live | U3, U8 |
| AC-15 | `load_demo.py` with 50 visitors, clicks and catalogue reads added: response times, no crossed data | U8 |
| AC-16 | the `refire_probe.py` cases `distinct-immediate` and `browse`, as scripts S6 and S7 of the method note, all languages: no doubling, no wrong name | U6, U8 |
| AC-17 | folder gone; `cpg` tests green; `git grep -l cyber-shop-demo` lists only `.work-items/registry.jsonl`, `docs/requirements/cyber-shop-demo.md`, this feature's own `docs/**/cyber-storefront*` files, `docs/reviews/connected-code-graph-p3-tests-recall.md`, `claude/docs/requirements/frontend-engineer-design-quality.md` and `HISTORY.md` files | U10 |
| AC-18 | §6; separately, exact cart and order views against the graph on every turn | U6, U8 |
| AC-19 | every live run rejects turns not answered by the expected model; pytest: two stub models chosen by override, overlay and `set_shop_model.sh`, with no code or page change | U5b, U8 |
| AC-20 | tests in U0a, U0b and U0c, one sequence seen in all three places, and without a presenter key; in U8, the record compared with the Claude Console, read by the owner, for a period in which only the shop used the account (falkor-chat's document extraction is also set to Haiku here), or with a key of its own | U0a, U0b, U0c, U8 |

Also:
- **Reply rules, generated, not listed:** every ordered pair of the result kinds in §3.6 (c), in each language. For each pair: all facts present and exact, the agent's own words present, at most one server question, and an order asked for in this turn always ends with a receipt or a question. The same pairs run with own words that contain each kind of fault.
- **Failure paths (§3.6 c, d):** the model fails right after `place_order` and right after a cart change; a fault on the last iteration; a fault in a plain-text answer; the agent posts, then changes the cart; a `429` twice, then success.
- **Checks:** table tests with the recorded wrong names, with and without the exact name in the visitor's message, "under $50", two of a product, a real price beside the wrong product, and an address with numbers.
- **Run rules (§3.9), offline on the stub model and a test spending record (§3.10):** stop at a US$5 step; refuse to go on without `--resume`; stop when rows stop arriving; stop at the budget; refuse a model without a price or an unexpected model.
- **Long chat:** script S12 works end to end on the stub model, starting with an opener.
- **History split (§3.6 e):** every special case of method note §7.2; the window cut on a second opener, after a reply with and without facts; `earlierMessagesNotShown` present only after a cut; both fields replaced when an opener is rewritten or translated; the page's responses never contain them; a workflow without the policy sends exactly what it sends today.
- **Test spending record (§3.10):** a local call is counted; a call to a hosted address, chat or embedding, leaves nothing on the wire and no row; with an ordinary record both behave as in §3.9; the runner refuses each kind of run on the wrong kind of record.
- **Recording (§3.10):** the dry run; a call outside a turn is recorded without a turn id, also on a thread that has just run a turn; off by default, nothing written; no header value in the file; a failed turn keeps its earlier lines; the runner refuses to start without a current recording and stops on a missing value.

### 5.3 Measurements in U5b, on Haiku

Runs, sizes, what is reported and what follows from it: method note §5.4 and §6. The measured cost replaces the assumptions in §4 before U6 starts. An input above 4,000 tokens is reported, because it would not fit the small local model with two turns in parallel (K-082); it does not block acceptance.

## 6. AC-18: can it be met?

**Probably for the facts; for what the agent does and says, unknown until U6.** Nothing has been measured on Haiku. This machine holds five Haiku turns with today's shop, all in English, with correct names and amounts: too few to conclude anything.

| Part of the reply | Can it be wrong? |
|---|---|
| Names, amounts and cart written by the shop | not against the shop's data; a failure is a program error |
| What the agent did to the cart | yes: a wrong product or quantity. The reply states the cart correctly, but it is not what was asked |
| The agent's own words | yes, when a fault slips past the checks: a fully translated name written as ordinary words, a right price described wrongly, an untrue statement about the cart, which is not checked |

**Earlier figures are not evidence about Haiku.** Every recorded fault and success rate, such as the doubled items (K-085), the translated names (K-089) and the 75 correct additions per language, comes from small local models. They show which faults to look for, not how often Haiku makes them. The design does not depend on Haiku being better: the shop writes the facts for any model.

**How AC-18 is judged.** On Haiku, the whole visible reply counts. The shop's own parts, orders without agreement and wrong changes to cart, order or address allow no fault; in the agent's own sentences AC-18 (2) sets the limit. Faults and verdict: method note §3.1 and §3.3; stops and batch 1: §2.2.
- Facts and cart: compared automatically with the graph after every turn, and with what the visitor asked for.
- The agent's own words: **every one is read by hand** against that turn's facts, because the checks cannot reveal what they miss (method note §10).
- Reported separately, per language: the fault rate before the checks, retries, removed sentences and replaced questions. Many removals mean poor answers even when AC-18 passes.

**Chance of passing:** method note §1, for several true fault rates. Which of them is closest to Haiku is not known. A pass on Haiku says nothing about another model; that needs its own run (§3.8).

U6 measures this before the pages are finished. If faults remain:

| Option | Effect | Cost |
|---|---|---|
| A. Tighten the checks, or add the quantity and action checks, for the faults found | removes that kind of fault | more correct sentences rejected; a new, equally long run (about $4) |
| B. Shop-only wording on cart and order replies | removes own-word faults where they matter most | reverses part of the stakeholder's decision |
| C. A larger chat model | fewer wrong actions and names | changes FR-18; higher price per token |
| D. The stakeholder accepts a stated rate | none technical | the requirement changes |

Recommended: A once. If faults remain after that, take the measured rate to the stakeholder with B, C and D.

## 7. Risks and open questions

| # | Risk | Handling |
|---|---|---|
| R1 | The checks reject correct sentences, so answers get slower (one extra model call) or shorter | limits of method note §5.3, met in U5a; rates on Haiku in U5b and U6 |
| R2 | Paid runs cost more than estimated, or a script loops | cost gate and run rules (§3.9, §4) |
| R3 | A wrong prompt is published under v10 | publishing rule, §4 |
| R4 | 50 visitors chatting at once. *Waiting:* with 50 messages at one moment, the last answer came after 42 s with 4 turns in parallel and 14 s with 16 (running shop, recorded call times). *Rate limits:* the visitors decide the amount, not the number of parallel turns: a turn uses about 15,800 input tokens, so 50 people who write about once a minute use about 0.75 million a minute with 4, 16 or 50 turns in parallel. The published limit of the lowest standard tier is 2 million (`https://platform.claude.com/docs/en/api/rate-limits`), reached at about 127 messages a minute. Not known: the account's own limits, requests per minute, and the separate limit for a sudden rise. *Silence:* if the provider does not answer anybody, each call holds its place for 45 s | 16 workers for Haiku, 2 for a local model; retries (§3.8); queue position stays visible; the owner checks the account's limits in the Console before U8; AC-15 reports waiting time and every `429` |
| R5 | `place_order` and the click query are the riskiest queries | G2 and G4 verified live first; reset-scope tests stay green |
| R6 | Free photos may not exist for every product (USB-C hub, smart home hub) | a photo of the same kind of product is enough (FR-11); report any gap, do not substitute |
| R7 | Machine translation of 15 × 3 texts reads badly | `analyst` reading in U2; stakeholder sees Portuguese in U9 |
| R8 | Ordering from the chat takes one more message than today, because the first request only shows the cart and asks | intended: nobody is charged a total they have not seen |
| R9 | The agent calls `place_order` after a summary although the visitor did not agree (asked something else in the very next message). The shop checks *what* is ordered, not whether "yes" was said; today's shop has a wider gap | U6 includes a question about returns right after the summary; an order there is an AC-18 fault |
| R10 | The agent copies the shop's facts layout into its own words | past facts are sent as the shop's lines (§3.6 e); a copied label and repeated facts lines are removed; other copies are counted in U5b and U6 |
| R11 | The shop depends on the internet, the provider and the account's credit; without them there is no agent | browsing, cart and order pages keep working; the chat shows its failure notice. A fallback model is configuration once one is available |
| R12 | The open catalogue read is a new public route | static data only, no parameter but language; the rest keeps its credential check |
| R13 | What visitors write in the chat, including names and addresses, goes to Anthropic, as it does today | FR-15 rules out real customer data; the demo audience is told to use invented addresses |
| R14 | The recorded cost is an estimate: the price constant can go out of date, and calls of unknown cost are not in the sum | dated constant, unknown calls shown beside every total, comparison with the Console in U8 |
| R15 | The dashboard has no login, so anyone on the local network can see the shop's spending total | same exposure as its other content, accepted by the stakeholder (`docs/requirements/dashboard.md` FR-9) |

**Going back.** The server change is additive (new properties, one new label, new def version). Reverting means running the previous commit with `salesperson@v9`; stored orders keep working, without shipping. v9 needs the workspace override to run on Haiku. Do not mix the old SPA with the new server, because the catalogue response changed.

**Open questions:** none for the stakeholder now. U6 may raise one (§6).

## 8. Ready to implement

Build order, gate and budget: §4. Everything before the cost gate is free of charge. U6 is the decision point for AC-18.
