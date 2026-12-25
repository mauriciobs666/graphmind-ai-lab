# Cyber storefront: implementation plan

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081` · **Version:** 5 (2026-12-25: spending record and dashboard part revised after review Pass 6) · **Reviews:** `docs/reviews/cyber-storefront.md`

## 1. Goal and scope

Turn `/shop` into the "Synthwire" storefront: front page, product list and product pages in the design of `cyber-shop-demo/`, with the salesperson agent's chat beside every page and one cart shared by clicks and the agent. Requirements: `docs/requirements/cyber-storefront.md` (FR/AC numbers below are its own).

Out of scope: that document's list, plus accepting the shop on any model other than `anthropic/claude-haiku-5-5` (choosing one later is configuration, §3.8) and changing the order lifecycle.

Builds on two fixes to today's shop, both made separately. No unit edits their files before they are committed:

- **`GAL-I01-D0008`**, the language step after a reset (`salesperson/src/routes.tsx`, `routes.test.tsx`). This feature later removes that step (§3.4); its test for "carry on after a reset with the same name" is kept, adapted.
- **`GAL-I01-D0009`**, the failing 11th message (F6), in `executor.py`. §3.5 states what this feature needs from it.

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
- **F6. The small local model rejects a conversation that starts with an agent message** (HTTP 400; confirmed offline for the published build, `docs/reviews/cyber-storefront.md` Pass 3). A 20-message window reaches that state at the visitor's 11th message, and a thread opened by the agent (FR-13) at once. Whether Haiku rejects it too is not known.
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

**Shop rules** are constants in `pricing.py`: free shipping from $150, $15 otherwise, 30-day returns, 2-year warranty. One function computes money, in cents: `cart_totals(lines) -> {subtotal, shipping, total}`; shipping is 0 for an empty cart. Everything that shows a total uses it: the cart, the order, the agent's tools and its messages. The prompt text and the catalogue response read the same constants.

- `services.get_cart` returns `{items, subtotal, shipping, total}`.
- `Order` gains `shipping`, stored when placed. Both order reads return `{…, subtotal, shipping, total}`; an order without `shipping` reads as 0.
- Money is written `$1,234.56` everywhere, in all three languages, so page and chat match (`i18n/format.ts` stops varying by locale).

**Clicks send changes, never a new quantity.** If a visitor sees 1 and presses "+" while the agent adds 1, "set to 2" loses a change and "add 1" does not.

**One click is one query**, starting from the visitor's `User` node. It creates the customer and cart if missing, changes the line and records the click's `opId` (the cart keeps the last 20; a repeat changes nothing). It does nothing unless the visitor still exists *and* still has the conversation the click came from. So a click that meets a reset leaves no half-made cart, no cart without a visitor, and nothing in the new, empty cart. To recognise the conversation, `/state` and `/session` return an opaque `visit` value, a hash of the current thread id, and each click sends it back.

**A click stays pending until its result is known.** Definite answers are `200`, `401`, `404`, `409` and `422`. Anything else, including a dropped connection, a `503` or a `504`, is retried with the same `opId`, with growing pauses for up to 30 seconds. Then the page says the change is not confirmed and offers "Try again", still with the same `opId`; that product's buttons stay disabled meanwhile. Starting a reset drops pending clicks.

**An order is only placed for a cart the visitor has just been shown.** Each time the shop or the agent asks for confirmation, the shop stores what was shown (lines, total, address, message id) in `Cart.shownSummary`. This includes a rewritten opener and a turn where the agent's own question replaces the server's. The summary counts only while that message is the agent's latest one. When `place_order` is called:
- The live cart equals the summary stored before this turn, and the address is the one shown: the order is placed, and the summary is cleared.
- The same, but the address was missing and was saved in this turn: the order is placed only if the saved address appears in the visitor's message (ignoring case, spacing and punctuation). Otherwise the shop shows the saved address and asks.
- Anything else: nothing is ordered. The shop shows the current cart and asks again, or asks for the missing address.

The order query itself requires every shown line to still be in the cart, then subtracts exactly those quantities. A removal at that moment stops the order and shows the new cart. An addition at that moment stays in the cart. Removing a whole line becomes one query.

### 3.3 HTTP contract (`/shop/api`, live spec `falkor-chat/docs/SERVER.md` §1.4)

| Route | Cred | Class, op | Contract |
|---|---|---|---|
| `GET /catalog?language=` (changed) | **none** | reads-only | `{products: [{productId, name, category, categoryLabel, price, imageUrl, imageAlt, badge, featuredRank, relatedIds, tagline, description, specs}], policies: {freeShippingFrom, shippingCharge, returnDays, warrantyYears}}`; `422` unknown language |
| `POST /cart` (new) | participant | writes, `cart` | `{opId, visit, productId, op: "add"\|"remove", quantity?: 1–20}`; `remove` without quantity removes the line. `200` cart plus `applied` (false for a repeat); `401`; `404 unknown_product`; `409 visit_reset`; `422` |
| `PUT /language` (new) | participant | writes, `language` | `{language}` → `200 {language, languageLocked: false}`; `409 language_locked` with the current `language`; `409 turn_in_progress`; `401`; `422` |
| `POST /checkout` (new) | participant | writes, `checkout` | `200` the agent's posted message; `409 cart_empty`; `409 turn_in_progress`; `401` |
| `GET /state` (changed) | participant | reads-only | adds `language`, `languageLocked`, `visit`; `cart` and `order` as in §3.2 |
| `GET /presenter/spend`, `POST /presenter/spend/ack` (new) | presenter | no-graph | §3.9: `{counting, total, unknownCalls, notices: [{id, total, at, calls}]}`, with `total` and `unknownCalls` null if the record cannot be read; ack takes the `{id}` that was shown (`"10"`, `"unknown:<at>"`); `401`, `403` as the other presenter routes; ack: `422` no such notice, `503` record not writable |
| `POST /session` (changed) | none | writes, `join` | request unchanged; the response gains `visit` and loses `welcome` (the SPA greets in the current language) |

The cross-cutting `503`/`504 <op>_state_unknown` answers follow from the class; on `/cart` the SPA treats a `503` as unknown too, because the write may have been saved. All other routes keep their contracts. The catalogue is the only read without a credential. It holds no visitor data; this replaces the "no unauthenticated read" stance of `docs/plans/salesperson-ui.md` §4.9 for that route only.

### 3.4 Visitor, language and reset (FR-7, FR-8, FR-9)

- **Before a name** there is no participant and nothing is polled. The language is in `localStorage` (default `en`, never guessed from the browser). Cart, order and profile show their empty state.
- **First "Add to cart" or first opening of the chat** shows a name dialog in the current language. After joining, the pending action runs with the *new* credential. Closing the dialog cancels the action.
- **Language after joining** lives on the participant. It is locked exactly when the conversation contains a message from the visitor; no separate mark is stored, so the two cannot disagree, and a reset unlocks it by starting a new conversation.
- **`PUT /language`** changes the language only while it is unlocked, and rewrites a checkout opener in the same query. It books the visitor's turn while it runs, so it cannot overlap a checkout or a first message.
- **`POST /messages`** writes the message, then reads the language again and passes that to the agent's turn. If that read fails, the message stands, the language is locked and no reply comes. The page shows today's "no reply" notice, and the visitor's next message works normally.
- **Agent openers do not lock**, because they are not the visitor's.
- **Reset:** the visitor stays on the page with the same name and language, an empty cart and chat, and a working language menu. The "choose your language" step is deleted.
- **After "reset everyone"**, the next poll gets `401`: the SPA clears the session, returns to the front page and starts in English.

### 3.5 The agent speaks first (FR-13)

`POST /checkout` posts a message as the agent, in **fixed wording written by the server** from the live cart: lines, subtotal, shipping and total. With an address on file it shows it and asks whether to place the order. Without one it asks for the address and says the order will be placed once it has it. No model is involved.

- It books the visitor's turn while it posts, then stores `shownSummary`. If the agent is still replying, the SPA opens the chat and retries when the turn ends.
- Before the visitor's first message, a second checkout rewrites the opener. Later, checkout posts a new message, or none if the last message is already identical.
- The visitor's answer starts the normal turn.

**What the opener needs from the F6 fix.** These conditions hold for any window size:
1. No request starts with an agent message, also when the *first message of the thread* is the agent's.
2. No visitor message is dropped to achieve that.

The fix may drop the opener from what the model sees, because this feature repeats its content in the CONTEXT block (§3.6 a). U4 starts after the fix is committed, and first adds a test with the opener followed by "yes". `GAL-I01-D0009` aims to cover both cases but is not finished, so this is checked, not assumed; if the opener case is missing, U4's first step adds it.

### 3.6 Exact names, carts and totals (FR-6, FR-16, AC-18)

The server writes the facts, then the agent's own words follow. The storefront passes one object, `ShopTurnPolicy` (new `shop_turn.py`), to `WorkflowExecutor`; without it, workflows behave as today.

**(a) The agent sees the cart.** Each turn's CONTEXT block gains the current cart (name, quantity, total; no ids, so it cannot authorise a write) and, when an order awaits confirmation, what was asked. It is not stored in the run. The thread window becomes a setting, `FALKORCHAT_STOREFRONT_THREAD_WINDOW`, default 12 messages (U1b settles it): cheaper on Haiku, and short enough for a small local model.

**(b) An item already in the cart is not added again by guesswork.** `add_to_cart` for a product that was in the cart when the turn started is held unless:
- the visitor's message names it: after removing the full names of other products, a word of three or more letters of its name remains; or
- the agent's previous message is the server's question about exactly this product.

A held call tells the model not to add it. If the turn changed nothing else in the cart, the reply ends with the server's question: "You already have 1 × Wireless Mouse Pro. Add 1 more?" The K-085 case is blocked. One gap remains: "add the gaming pad for my mouse" shares a word with the mouse in the cart, so a wrong re-add would pass; U6 includes such a script.

**(c) Facts blocks.** A reply is every facts block its tool results call for, then the agent's own words, then at most one server question. Blocks add up; none replaces the agent's words.

| Tool result in the turn | Facts block |
|---|---|
| `add_to_cart`, `remove_from_cart`, `clear_cart` done | what changed, then the live cart with subtotal, shipping and total |
| `view_cart` | the live cart with totals |
| `place_order` placed | receipt: lines, subtotal, shipping, total, address; then "what changed" and the live cart only if items are left in it |
| `place_order` not confirmed, or cart changed | the live cart with totals; question: "Shall I place this order?" with the address |
| `place_order` without an address | the live cart with totals; question: the delivery address |
| `place_order` on an empty cart | "Your cart is empty." |
| `filter_products` with rows | list: exact name and price of each; none if the turn also changed the cart line of a product in that list (the agent was only looking it up) |
| `query_graph_data` rows that name products | the same list under the same rule, with prices read from the catalogue |
| `lookup_product_fact` found | exact name and price, unless that product is already in a "what changed" line |
| `query_graph_data` counts, other rows or no match; `filter_products` without rows; `lookup_product_fact` not found; `get_profile`; `save_profile` | none |
| held re-add, with no other cart change | none; question: (b) |
| other held or refused calls | none |

- **Combinations.** Blocks appear in the order receipt or cart, lists, products. The cart appears once, as it is at posting time. A product appears once across lists and lookups. If several questions apply, the last `place_order` result wins, then the held re-add. The server's question is left out only if the agent's own words already ask for the same thing (an address, or placing the order) and pass the checks.
- **Ordering from the chat.** The prompt tells the agent to call `place_order` when the visitor wants to order. Unless the message just before was the shop's summary, that call never orders: it shows the cart and asks. So the visitor always gets the summary and the question, whichever tools the agent also used.
- **Every fact is posted once, whatever happens to the agent.** At the end of the turn, `finish` posts all facts not yet posted, with the question if one is due. That covers an agent that said nothing, one that posted first and changed the cart afterwards, and a model call that failed after a change or an order. In the last case `finish` runs before the error is passed on.
- **A second message in the same turn** carries only new facts.

**(d) Two checks on the agent's own words.** Before posting, `shop_checks.py` tests each sentence:

| Check | Fault |
|---|---|
| Name | after removing exact catalogue names, a distinctive part of a product name remains ("XL", "Pro", "K200", "Wireless"), unless the visitor's message or this turn's product text also contains it *after exact catalogue names are removed there too*; or a capitalised, bold or listed phrase containing a product word (a per-language list in `catalog.json`: mouse, *ratón*, *teclado*, *fones*…) |
| Amount | with one exact product name in the sentence: not that product's price or a multiple of it, up to its cart quantity or 20. Otherwise: not a price in this turn's results or a multiple, a cart figure, a shop rule, the amount missing for free shipping, or an amount the visitor wrote |

These are the two kinds of fault recorded so far. The first catches every wrong name in `falkor-chat/docs/test-reports/salesperson-query-graph-data-report.md` (DEF-1), such as "Pantalla para juegos **XL**", also when the visitor wrote the product's exact name.

On a fault:
1. The agent is told which sentence is wrong and why, and writes it again: once per turn, and only if the loop has an iteration left. This also continues the loop when the agent answered in plain text instead of calling `post_message`.
2. If a fault remains, the faulty sentences are removed. A faulty *question* is replaced by the server's question for the state of the turn: the address, placing the order, the re-add, or else "Do you mean …?" with this turn's products.
3. If nothing is left to post, the visitor gets a fixed "I could not answer that. Could you ask it another way?".

A line that merely repeats a facts line is dropped without a retry. The original text, the faults and the final text go to the trace.

Quantities and claimed actions ("I added it") are *not* checked: ordinary correct sentences look the same (*un* means "a" and "one"; "your order was placed" can be about yesterday). U6 reads every reply by hand; if it finds such faults, a check that compares with the live cart and order is added then.

*Prevention.* The prompt says the shop already shows names, prices and the cart above the agent's words, so it should answer the question, say "it" or "this one", and ask what it needs to ask.

*Rejected:* prompt instructions alone (no guarantee), and dropping the agent's words on factual turns (loses its answers and questions).

**Prompt and tools, `salesperson@v10`** (`proof_defs.SALESPERSON_DEF`; same topology; no `config.model`, §3.8; wording not tuned to one model):
- product details come from `lookup_product_fact`; if they do not contain the answer, say so. This replaces v9's "never claim not to know";
- names stay exactly as in the catalogue; shipping, returns and warranty from the constants;
- call `place_order` when the customer wants to order or agrees to the order shown; save an address first if they give one;
- `lookup_product_fact` returns `categoryLabel`, `badge`, tagline, description, specifications and "this is everything the shop knows about this product"; `filter_products` gains an optional `badge` argument.

### 3.7 Front end (FR-1, FR-3, FR-9, FR-10, FR-12)

- **Routes:** `/`, `/products?cat=&sort=`, `/product/:productId`, `/cart`, `/order`, `/profile`, all under `StoreLayout`; `/presenter` under `PresenterLayout`; anything else shows a "not found" page.
- **Style:** the demo's CSS moves to `src/styles/synthwire.css`, scoped under `.sw`, the class of `StoreLayout`. The presenter page keeps its Tailwind styles and header, with the name changed and its four icons linking to the new pages.
- **Header:** brand, "All gear" and the four categories with two or more products, language menu, chat, order, profile and cart with its count. At 720px and below the demo's menu applies, and the language menu stays visible outside it. All eight categories appear as front-page tiles and as list filters.
- **Front page:** hero with Mechanical Keyboard K200, category tiles, four featured products, spotlight on Action Camera 4K, and a footer. Badges: "Best seller" on Noise Cancelling Headphones X3 and Smartwatch Series 5, "New" on the hero and spotlight products.
- **Chat:** one `ChatDock` in `StoreLayout`, so it survives navigation. On PC it is a 420px side panel that does not block the page; at 720px and below it fills the screen.
- **Cart state:** clicks run one after another (TanStack mutation `scope`), and each response replaces the cached cart after cancelling a poll in flight, so an older poll cannot undo what is shown. Unclear failures follow §3.2; `apiFetch` lets a dropped connection through as a plain exception, which the cart code must treat as one of them.
- **Text:** product text from the catalogue response, everything else from `src/locales/`. All output stays plain text, never markup.

### 3.8 Choosing the model (FR-18, AC-19)

`salesperson@v10` names no model. The shop's model is an **explicit choice per workspace**: the workspace override, set with the new `scripts/set_shop_model.sh <provider/model>` (`--show`, `--clear`; it keeps the other overrides, which `write_model_overrides` would otherwise clear). `ws:demo` already has Haiku; each test workspace gets it in its setup. `start_demo.sh` stops with that instruction if there is no override, because the fallback, `defaults.step`, serves every workflow and names a different model in the shipped overlay. A server started by hand without an override logs a warning naming the model. *Rejected:* naming Haiku in v10, because a published definition cannot change, so another model would need a new version.

To use another model later:
1. Declare it in the provider file the server reads (`FALKORCHAT_OPENCODE_CONFIG`), with its settings, and its price if it is paid, in the overlay.
2. Set it with `set_shop_model.sh`.
3. Set `FALKORCHAT_STOREFRONT_TURN_WORKERS`, and the thread window if needed.
4. Run the §6 checks on it before a demo. Every live script requires `--expect-model` and rejects a turn whose `StepRun.resolvedModel` differs.

`ensure_demo_models` resolves the model the way the server does, override included. If it is not an LM Studio model, the LM Studio checks are skipped with a notice (the storefront never embeds). `start_demo.sh` prints the model, refuses a paid one without a known price, and defaults to 2 turn workers for an LM Studio model and 4 otherwise.

**Failures of a hosted model.** For the shop's turns, each model call is retried up to twice (after about 2 and 8 seconds) when `retry.is_transient` says so. A model call changes nothing in the shop, so this is safe. After that the turn fails as today, with its facts posted.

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

A warning never stops the shop. **If the record cannot be written**, the shop also continues, and the presenter page and the terminal say that calls are not being counted. The server keeps each unwritten entry in memory under its call's id and writes it as soon as it can: a call whose outcome is known by then gets that outcome (cost, free or unknown), and one still running gets an open row. An entry whose row already exists completes that row, so no call counts twice. Only when nothing is waiting does the message go away. A server that ends before that loses these entries; the terminal has then already said how many calls were not counted.

**Dashboard part.** A new check, `dashboard/dashboard/checks/shop_spend.py`, source `shop-spend`, area "Waiting on you". FR-19 is the authority for adding this source to the dashboard's closed list.
- *Place in the list:* registered after `coordination`, so that spending rows never push the owner's questions out of the visible rows.
- *Findings:* one `spend-warning` per undismissed US$5 step (title "Shop spending passed US$10, now US$10.03"; detail: total at that step, unknown calls, when) and one `spend-unknown` for undismissed unknown calls (number of calls and total in the title). The identity of a row is the step, or `unknown`, so it stays the same row while the total changes. Both are urgent, the page's default for a new kind. With nothing to dismiss the area shows nothing, as its rules require. A spending total without a warning is not a problem and is not shown.
- *Clearing:* the dashboard has no button. The check puts the whole command, from the repo root, into the finding's details as `to dismiss` (`falkor-chat/scripts/shop_spend.sh --dismiss 10`). It is built only from the step number or, for unknown calls, the `<at>` number of the notice. The guidance entry says in words to run it, because its own commands are fixed text. The row goes within 60 seconds of dismissal anywhere.
- *Reading:* `sqlite3` with `mode=ro` and `PRAGMA query_only`, and a 2-second lock wait. The record therefore uses SQLite's rollback journal, not WAL, whose readers need to write a side file. Path: `DASHBOARD_SHOP_SPEND_DB`, absolute, same default as the shop's, escaped in the SQLite address (`#`, `?`). If the shop's path is changed, this one must be too.
- *Failure:* a record that exists but cannot be read, or has an unknown version, gives the notice `shop-spend unreadable: record-unreadable` (new reason class), never an empty area. A writer killed while saving can cause this until something next *reads* the record through a writable connection: the server does so every minute, and `shop_spend.sh` always. A missing file means the shop never ran with counting on and shows nothing; missing is only what the file system reports as "not found". Any other error, and a missing file at a path set explicitly, is unreadable. That the shop cannot *write* its record is visible to the dashboard only if the file is unreadable too.
- *Guards:* the import guard in `tests/test_guards_readonly.py` allows `sqlite3` in this one file, with a planted violation. A test compares the folder's files and bytes before and after a check on a healthy record, on one left by a killed writer, and with no record.

**Other paid tools later.** The gateway's own record (`docs/requirements/simple-hosted-key.md`) can join the total once it is finished, by adding its sum per `component`. This plan changes none of its files. *Rejected:* storing rows in FalkorDB, because test runs use throwaway workspaces and one total must span them all.

**Paid test runs.** The live scripts read the same record:
- They do not start if the record is unreadable or the model has no price.
- After each conversation they check that the record gained rows for it, and stop if not. This catches a failing record, another `FALKORCHAT_SPEND_DB`, or counting switched off.
- After each US$5 step they finish the conversation, report total, turns done and faults so far, and exit. They continue only with `--resume`, after the coordinator has seen the report.
- They exit for good when the next conversation could pass `--budget` (§4). Unknown calls count at the highest cost seen for one call.
- A load run is not interrupted, which would spoil its waiting times. It starts only if its upper cost fits before the next step.

## 4. Build units

Order: U0a, U1a, U1b → U0b, U0c, U2, U3 → U4, U5a → U5b offline → **cost gate** → U5b paid → U6 → U8 → U9 → U10. U7a and U7b start once U4 and the `GAL-I01-D0008` commit are in, U7c once U5b's offline part is in. Each file below has one owner at a time. Each unit leaves its component's suite green and is reviewed by `analyst`. A unit starts only on files with no uncommitted work of another session.

| Unit | Owner | Work | Done when |
|---|---|---|---|
| **U0a** spending record | `tdd-engineer` | §3.9 without the page: `spend_schema.sql`, `spend.py`, the minute check in `app.py`, wrapper and `price` key in `modelconfig.py`, `config.py`, the two presenter routes in `storefront_api.py`, `scripts/shop_spend.sh`; `tests/conftest.py` points `FALKORCHAT_SPEND_DB` at a temporary file for every test | AC-20 passes with simulated calls (4 to 11, restart, two processes, one call that passes two steps); one test per outcome in §3.9's table; `price` never reaches the request; a call left open by a killed server is announced in the terminal after a restart (rows written with an older clock, since the views use SQLite's); dismiss, late answer, new unknown call: the notice returns; a writer killed while saving: `shop_spend.sh` without options makes the record readable again; a write failure before and after the call: each call counted once, then the message clears |
| **U0b** notice | `frontend-engineer` | needs U0a. The notice on today's presenter page | component tests: shown, dismissed, still dismissed after reload, unknown calls alone, "not counted" |
| **U0c** dashboard | `coder` | needs U0a. §3.9's dashboard part: the check, `registry.py`, `config.py`, `model.py` (two kinds, one reason), `web/guidance.js`, regenerated fixtures; deliberate edits in `tests/`: `test_guards_readonly.py`, `test_registry.py`, `test_config.py`, `test_model.py`, `test_guidance.py`, `test_web_page.py` | dashboard suite green; the check is tested on a record written by U0a's real `spend.py`, not a hand-made one; AC-20's sequence shows and clears; tests for missing, unreadable, locked and unknown-version records; reading works while the shop writes |
| **U1a** graph note | `graph-dba` | `docs/plans/cyber-storefront-graph.md`: live-verified queries for G1–G7 below | each query runs on a throwaway `ws:` graph, with plan output for the index scans |
| **U1b** method note | `data-scientist` | `docs/plans/cyber-storefront-ml.md`: the questions in §5.1 | numbers fixed before any measured run |
| **U2** content | `coder` | `scripts/data/catalog.json` (15 products, three languages); DDL in `bootstrap_schema.sh`; `seed_catalog.sh`, `verify_catalog.sh`; length limits in a test | seeding twice into `reference-test` gives 15 + 45 nodes; a text edit is picked up; `analyst` has read all three languages |
| **U3** all graph and service work | `tdd-engineer` | every change to `repository.py`, `services.py` and `pricing.py` for G1–G7, including those U4 and U5b use; `PlaceOrderTool` in `tools.py`, adapted to the new return value with the same replies as today; `test_queries.sh` copies; own fixtures for product texts | service methods below exist and the interleaving tests of §5.2 pass |
| **U4** routes | `tdd-engineer` | needs U2, U3 and `GAL-I01-D0009`. §3.3 to §3.5 in `storefront.py`, `storefront_api.py`; `shop_replies.py` with the opener, cart block and money format; gate tables; `salesperson/scripts/load_demo.py` follows the new catalogue | contract tests cover all 16 routes; opener then "yes" gives a valid request |
| **U5a** checks | `tdd-engineer` | needs U2 and U1b. `shop_checks.py` alone (§3.6 d), with a labelled set of correct and faulty sentences in three languages, written by hand | within U1b's limits for missed faults and wrong rejections. If not: shorten the word lists; if still not, the failing check only reports and never changes a reply |
| **U5b** agent | `tdd-engineer` | needs U0a, U4 and U5a. §3.6 and §3.8 in `shop_turn.py`, `shop_replies.py`, `executor.py`, `tools.py`, `proof_defs.py`, `config.py`, `app.py`, `ensure_demo_models.*`, `set_shop_model.sh`; v9 → v10 in `seed_salesperson.sh`, `verify_salesperson.sh`, `start_demo.sh` (also its message for a shop without a presenter key, §3.9); in `salesperson/scripts/`: the run rules of §3.9 in the live scripts, and scripted tool calls in `stub_llm_server.py` | §5.2 tests pass offline; then, after the cost gate, prompt trials and the measurements of §5.3 |
| **U6** early agent reading | `qa-engineer` | test plan `docs/test-plans/cyber-storefront.md`; the AC-6, AC-16 and AC-18 checks over the API, no UI needed, including orders started in the chat, removals and quantity changes; after the cost gate | report with counts per language; **decision point, §6** |
| **U7a** shell | `frontend-engineer` | `StoreLayout`, `PresenterLayout`, styles, fonts with licences, routes, session and language, name dialog, API client (`endpoints.ts`, `hooks.ts`, `dispatch.ts`) | AC-7 flow works against a real server |
| **U7b** pages and photos | `frontend-engineer` | front page, list, product page; 15 CC0 photos, 3:2, at least 1200x800, in `public/products/`; `salesperson/PHOTO_SOURCES.md` with source and terms of each | AC-1, AC-2, AC-5, AC-11 checks pass |
| **U7c** chat, cart, order, profile | `frontend-engineer` | `ChatDock`, cart page, order and profile pages, reset; delete `layout/SheetContext.tsx`, `components/sheets/`, `CatalogPanel`, `LanguageChooser` and `JoinScreen` | AC-3, AC-4, AC-9, AC-13 pass in Playwright on the stub model; then one check by hand on Haiku, within the budget |
| **U8** acceptance | `qa-engineer` | every AC in §5.2, load test, final agent checks on the finished shop; after the second cost approval | `docs/test-reports/cyber-storefront-report.md` |
| **U9** design approval | stakeholder | AC-1 on a PC, beside the demo | recorded in the report |
| **U10** close | `coder`, then `teco` | delete `cyber-shop-demo/`; regenerate `system-units.json` (`python -m ccg.units --golden`, from `cpg/`); whole-component live spec `salesperson/docs/DESIGN.md`; `salesperson/AGENTS.md` and `README.md` (docs tree, structure, photos); root `AGENTS.md` (`salesperson/` entries, and what `dashboard/` reads); `falkor-chat/AGENTS.md` and `README.md` (v10, seed scripts, spending record); `dashboard/docs/DESIGN.md` §1, §2.1, §2.2, §4, §5, §6.3, §8, §9 and §12, `dashboard/AGENTS.md` and `README.md` (new source); in `falkor-chat/docs/`: `DESIGN.md` §5.1, §6.1 and §7.2, `SERVER.md` §1.3, §1.4 and §1.11, `QUERIES.md` §15, §16 and §18; replace K-085 and K-089 in the backlog by one item: both are closed on Haiku, and the §6 checks are due before a local model is used; `HISTORY.md` | AC-17 passes; `analyst` confirms the specs match the code |

U10 runs only after U9, because the demo is the reference until then.

**Demos during the build.** From U4 until U7c, the shop on `main` does not work: the server's catalogue response changes before the pages do. `teco` records the last commit before U4 in the ledger. A demo in that time runs from a separate `git worktree` of that commit, with its own build. The new product data does not disturb it, and v9 stays published.

**Cost gate.** No paid call is made before U0a, U0b and U0c are merged. The stakeholder has approved **up to US$15 in total** for the first four rows below, started by agents. A repeat of U6, and U8, need a new approval with the measured costs.

| Run | Turns | Calls | Expected: cost, total so far, US$5 steps | Upper: cost, total so far, US$5 steps |
|---|---|---|---|---|
| 1. U5b prompt trials | 100 | 400 | $0.28, $0.28, none | $0.93, $0.93, none |
| 2. U5b measurements | 110 | 440 | $0.31, $0.59, none | $1.02, $1.95, none |
| 3. U6: AC-18 (180 conversations, 900 turns), AC-6 (135), AC-16 (180), AC-4 and AC-14 (about 85) | 1,300 | 5,200 | $3.64, $4.23, none | $12.09, $14.04, 5 and 10 |
| 4. U7c check by hand | 50 | 200 | $0.14, **$4.37**, none | $0.47, **$14.51**, none |
| *Approved up to here* | | | | |
| U6 again, only if the checks are changed | 1,300 | 5,200 | $3.64, $8.01, 5 | $12.09, $26.60, 15 to 25 |
| U8: agent checks again (1,300), two 50-visitor load runs (500) | 1,800 | 7,200 | $5.04, **$13.05**, 10 | $16.74, **$43.34**, 30 to 40 |

Without a second U6, the expected total is $9.41, and the US$5 step falls early in U8.

**Staying inside US$15.** The upper estimate leaves about US$0.50, so the runs are ordered by the value of their evidence:
- *Trials* are capped at 100 turns. Prompt work starts on the stub model.
- *After the measurements*, U6's cost is computed again from real figures. If it does not fit, the number of AC-18 conversations is reduced before the run, and the report states what the smaller number can still show.
- *U6 runs in six equal batches.* Each covers all three languages, starting with orders, removals, quantity changes, repeated adds and lists, then product questions. If the money ends early, what is done is balanced across languages and fault kinds.
- *At US$15 everything stops*, whatever is left. The remaining checks are reported as not done and need a new approval. The scripts use `--budget 15` on the record's whole total, so any other paid use of the shop in this period counts too.

*Basis of the estimates:*
- *Price:* US$0.10 per million input tokens and US$0.50 per million output tokens (`https://platform.claude.com/docs/en/about-claude/pricing`, read 2026-12-24).
- *Expected (assumed, not measured):* 4 calls per turn, 5,000 input and 400 output tokens per call; about 93 million input and 7.5 million output tokens in all. *Upper:* 6 calls, 8,000 and 1,500.
- *Limits:* no spending limit in this repository covers these calls. The owner is advised to set one in the Claude Console.

**Queries for U1a** (all parameterised, each a single query):
- **G1** `ProductText` index then unique constraint in `reference`; catalogue read for one language; one product with its text.
- **G2** one click as in §3.2: from `User` with the expected thread; must tell "applied", "repeat", "other conversation" and "no such visitor" apart.
- **G3** remove a whole line in one query.
- **G4** `place_order` for given lines, with a "cart changed" answer that writes nothing, clearing `Cart.shownSummary` when it succeeds, and `Order.shipping`; both order reads.
- **G5** change the language and rewrite an opener with its summary, only while unlocked: the thread is empty, or holds exactly one message and an agent wrote it. Also the read of language and lock state for `/state`.
- **G6** rewrite the opener and its summary under the same condition.
- **G7** write and read `Cart.shownSummary` (JSON string); a reset deletes it with the cart.

**Interfaces fixed before U2 and U3 start:** the §3.3 table, and

```python
# services.py (U3)
catalog(ctx, *, language) -> list[dict]                 # the products of GET /catalog, without imageUrl
product_details(ctx, *, name, language) -> dict | None
filter_products(ctx, *, category, min_price, max_price, badge=None, limit=20) -> list[dict]
get_cart(ctx) -> {"items", "subtotal", "shipping", "total"}
click_cart(ctx, *, op_id, thread_id, product_id, op, quantity) -> {"outcome", "cart"}
place_order(ctx, *, lines=None) -> {"outcome": "placed" | "cart_changed" | "empty", "order"}   # lines=None: the live cart
save_shown_summary(ctx, *, summary) / get_shown_summary(ctx) -> dict | None
set_language(ctx, *, thread_id, language, opener_text) -> {"changed", "language"}
rewrite_opener(ctx, *, thread_id, text) -> bool
language_state(ctx, *, thread_id) -> {"language", "locked"}

# executor.py (U5b): WorkflowExecutor(..., turn_policy=None, thread_window=20)
class TurnPolicy(Protocol):
    def start(self, ctx, run_ctx, thread_msgs) -> TurnState: ...      # cart and summary at turn start
    def context(self, state) -> dict: ...                             # added to CONTEXT
    def before_call(self, state, call) -> Hold | dict | None: ...     # hold with reason, or server-side arguments (the shown lines)
    def after_call(self, state, call, result) -> None: ...            # collects facts
    def compose(self, state, text, *, can_retry) -> Post | Retry: ... # (c) and (d); never Retry when can_retry is False
    def posted(self, state, msg_id) -> None: ...                      # marks facts as posted, stores shownSummary
    def finish(self, state) -> str | None: ...                        # facts not yet posted; also called before a model error is re-raised
```

`compose` runs for every `post_message`, including the implicit one, where a `Retry` continues the loop. The policy keeps nothing between turns.

**Publishing v10.** `config` is create-only, so v10 may be published to `reference` or `ws:demo` only once its prompt is final. Until U5b's review passes, use a throwaway workspace and `FALKORCHAT_REFERENCE_GRAPH`. A prompt change after that is v11.

## 5. Tests

### 5.1 For the `data-scientist` (U1b)

1. **AC-18, amount:** how many conversations per language and which scripts, weighted towards removing, changing quantities and ordering, which earlier runs hardly covered. A clean run of *n* only shows that the fault rate is probably below 3/*n*.
2. **AC-18, facts and actions:** the exact definition of a fault, including an action error truthfully reported (the visitor asked for two, the cart says one).
3. **AC-18, the agent's own words** (§6): the definition of a wrong name against an acceptable description ("the mouse"), and how the hand reading is done and double-checked.
4. **The two checks in §3.6 (d):** the hand-written set for U5a (size, mix, languages) and the limits for missed faults and wrong rejections. U5b then reports both rates on real Haiku replies.
5. **AC-6:** questions per product and language, how a match is judged, and the out-of-page questions. With 30 answers, an agent that is right exactly 90% of the time fails about one run in three.
6. **Repeats:** Haiku's replies vary, so one run is one sample; say what a repeated run may and may not show.
7. **History:** whether the model should see past facts blocks in full. Copying has been seen before (`falkor-chat/docs/reviews/salesperson-tool-reliability-impl.md`, MAJOR 1). Also whether a 12-message window hurts answers.

### 5.2 Tests per criterion

| AC | Check | Unit |
|---|---|---|
| AC-1 | Playwright: elements present, filter and sort work; stakeholder's judgement on a PC | U7b, U9 |
| AC-2 | catalogue response equals `catalog.json` and the agent's `filter_products` rows | U4, U8 |
| AC-3 | Playwright: send, change page, conversation still there, on all six pages | U7c |
| AC-4 | pytest: a click injected between the agent's cart read and write, before and after `place_order`, during a running turn; same `opId` twice; a failure raised *after* the write was saved, then the retry; a click overlapping each reset, and one retried after it (cart empty, no customer without a visitor); component test: dropped connection, `503`, `504`; live: click then ask, chat then click, click then ask for another product | U3, U5b, U6, U8 |
| AC-5 | test over all 15 products and three languages: no empty field | U2, U7b |
| AC-6 | live run per §5.1, in each language | U6, U8 |
| AC-7 | component tests: every page without a session makes no participant call; pending add and pending chat complete after the name | U7a |
| AC-8 | locale files have the same keys; no English left in pt-BR and es pages, dialog and errors; the Spanish → Portuguese sequence, live; pytest: `PUT /language` just before, during and after the first message, with an opener present; the language read failing after the message is saved | U4, U7a, U8 |
| AC-9 | Playwright: cancel, shipped, delivered, own reset without reload, reset everyone, presenter functions | U7c, U8 |
| AC-10 | text check on every route; `index.html` title | U7a |
| AC-11 | 15 files, 3:2, each with a row in `PHOTO_SOURCES.md`; `qa-engineer` looks at each | U7b, U8 |
| AC-12 | Playwright at 1440x900 and 390x844: no horizontal scroll, image ratio kept; screenshots in three languages | U7b, U7c |
| AC-13 | opener content in three languages; language still changeable after it; click "+" after the summary, then "yes": nothing is ordered and the new total is shown; a question in between, then "yes": asked again; an address the model altered: shown and asked; full orders from the button *and* from the chat, with and without an address, live | U4, U8 |
| AC-14 | `cart_totals` at 149.99, 150.00 and 150.01; the same figure on page, in chat and in the order; returns and warranty questions, live | U3, U8 |
| AC-15 | `load_demo.py` with 50 visitors, clicks and catalogue reads added: response times, no crossed data | U8 |
| AC-16 | `refire_probe.py` schedules `distinct-immediate` and `browse`, all languages: no doubling, no wrong name. | U6, U8 |
| AC-17 | folder gone; `cpg` tests green; `git grep -l cyber-shop-demo` lists only `.work-items/registry.jsonl`, `docs/requirements/cyber-shop-demo.md`, this feature's own `docs/**/cyber-storefront*` files, `docs/reviews/connected-code-graph-p3-tests-recall.md`, `claude/docs/requirements/frontend-engineer-design-quality.md` and `HISTORY.md` files | U10 |
| AC-18 | §6; separately, exact cart and order views against the graph on every turn | U6, U8 |
| AC-19 | every live run rejects turns not answered by the expected model; pytest: two stub models chosen by override, overlay and `set_shop_model.sh`, with no code or page change | U5b, U8 |
| AC-20 | tests in U0a, U0b and U0c, one sequence seen in all three places, and without a presenter key; in U8, the record compared with the Claude Console, read by the owner, for a period in which only the shop used the account (falkor-chat's document extraction is also set to Haiku here), or with a key of its own | U0a, U0b, U0c, U8 |

Also:
- **Reply rules, generated, not listed:** every ordered pair of the result kinds in §3.6 (c), in each language. For each pair: all facts present and exact, the agent's own words present, at most one server question, and an order asked for in this turn always ends with a receipt or a question. The same pairs run with own words that contain each kind of fault.
- **Failure paths (§3.6 c, d):** the model fails right after `place_order` and right after a cart change; a fault on the last iteration; a fault in a plain-text answer; the agent posts, then changes the cart; a `429` twice, then success.
- **Checks:** table tests with the recorded wrong names, with and without the exact name in the visitor's message, "under $50", two of a product, a real price beside the wrong product, and an address with numbers.
- **Run rules (§3.9), offline on the stub model:** stop at a US$5 step; refuse to go on without `--resume`; stop when rows stop arriving; stop at the budget; refuse a model without a price or an unexpected model.
- **Long chat:** 12 visitor messages work end to end, starting with an opener.

### 5.3 Measurements in U5b, on Haiku

Over 12-message conversations with product details, a five-item cart, a checkout and a retry: calls per turn, input and output tokens per call, turn time, cost per turn, and the two rates of §5.1 item 4: three conversations per language. They replace the assumptions in §4 before U6 starts. An input above 4,000 tokens is reported, because it would not fit the small local model with two turns in parallel (K-082); it does not block acceptance.

## 6. AC-18: can it be met?

**Probably for the facts; for what the agent does and says, unknown until U6.** Nothing has been measured on Haiku. This machine holds five Haiku turns with today's shop, all in English, with correct names and amounts: too few to conclude anything.

| Part of the reply | Can it be wrong? |
|---|---|
| Names, amounts and cart written by the shop | not against the shop's data; a failure is a program error |
| What the agent did to the cart | yes: a wrong product or quantity. The reply states the cart correctly, but it is not what was asked |
| The agent's own words | yes, when a fault slips past the checks: a fully translated name written as ordinary words, a right price described wrongly, an untrue statement about the cart, which is not checked |

**Earlier figures are not evidence about Haiku.** Every recorded fault and success rate, such as the doubled items (K-085), the translated names (K-089) and the 75 correct additions per language, comes from small local models. They show which faults to look for, not how often Haiku makes them. The design does not depend on Haiku being better: the shop writes the facts for any model.

**How AC-18 is judged.** On Haiku, the whole visible reply counts, with the same "no fault" rule for all parts, for what AC-18 names: product names, cart contents and totals.
- Facts and cart: compared automatically with the graph after every turn, and with what the visitor asked for.
- The agent's own words: **every one is read by hand** against that turn's facts, because the checks cannot reveal what they miss. A correct description ("the mouse") is not a fault. A wrong product name, a wrong amount, or a false statement about what is in the cart is one.
- Reported separately, not as AC-18 faults: other untrue statements, such as "we have 4 mice" (K-088, out of scope), and, per language, the fault rate before the checks, retries, removed sentences and replaced questions. Many removals mean poor answers even when AC-18 passes.

**Chance of passing.** With 180 conversations, a true fault rate of 1 in 200 passes about 4 times in 10, and 1 in 1,000 about 8 times in 10. Which is closer to Haiku is not known. A pass on Haiku says nothing about another model; that needs its own run (§3.8).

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
| R1 | The checks reject correct sentences, so answers get slower (one extra model call) or shorter | limits set in U1b and met in U5a; rates on Haiku in U5b and U6 |
| R2 | Paid runs cost more than estimated, or a script loops | cost gate and run rules (§3.9, §4) |
| R3 | A wrong prompt is published under v10 | publishing rule, §4 |
| R4 | 50 visitors chatting at once. *Waiting:* the five Haiku turns took 1.7 to 3.6 s; at about 4 s and 4 turns in parallel, the last of 50 waits about 50 s (2 in parallel: 100 s). *Rate limits:* 4 turns in parallel use about 1.2 million input tokens per minute. The published limit of the lowest standard tier is 2 million (`https://platform.claude.com/docs/en/api/rate-limits`), so 8 in parallel would exceed it. New accounts can have less, and a sudden rise is limited separately | 4 workers for Haiku; retries (§3.8); queue position stays visible; the owner checks the account's limits in the Console before U8; AC-15 reports waiting time and every `429` |
| R5 | `place_order` and the click query are the riskiest queries | G2 and G4 verified live first; reset-scope tests stay green |
| R6 | Free photos may not exist for every product (USB-C hub, smart home hub) | a photo of the same kind of product is enough (FR-11); report any gap, do not substitute |
| R7 | Machine translation of 15 × 3 texts reads badly | `analyst` reading in U2; stakeholder sees Portuguese in U9 |
| R8 | Ordering from the chat takes one more message than today, because the first request only shows the cart and asks | intended: nobody is charged a total they have not seen |
| R9 | The agent calls `place_order` after a summary although the visitor did not agree (asked something else in the very next message). The shop checks *what* is ordered, not whether "yes" was said; today's shop has a wider gap | U6 includes a question about returns right after the summary; an order there is an AC-18 fault |
| R10 | The agent copies the shop's facts layout into its own words | repeated lines are removed; U1b tests shorter history |
| R11 | The shop depends on the internet, the provider and the account's credit; without them there is no agent | browsing, cart and order pages keep working; the chat shows its failure notice. A fallback model is configuration once one is available |
| R12 | The open catalogue read is a new public route | static data only, no parameter but language; the rest keeps its credential check |
| R13 | What visitors write in the chat, including names and addresses, goes to Anthropic, as it does today | FR-15 rules out real customer data; the demo audience is told to use invented addresses |
| R14 | The recorded cost is an estimate: the price constant can go out of date, and calls of unknown cost are not in the sum | dated constant, unknown calls shown beside every total, comparison with the Console in U8 |
| R15 | The dashboard has no login, so anyone on the local network can see the shop's spending total | same exposure as its other content, accepted by the stakeholder (`docs/requirements/dashboard.md` FR-9) |

**Going back.** The server change is additive (new properties, one new label, new def version). Reverting means running the previous commit with `salesperson@v9`; stored orders keep working, without shipping. v9 needs the workspace override to run on Haiku. Do not mix the old SPA with the new server, because the catalogue response changed.

**Open questions:** none for the stakeholder now. U6 may raise one (§6).

## 8. Ready to implement

Build order, gate and budget: §4. Everything before the cost gate is free of charge. U6 is the decision point for AC-18.
