# Review — cyber storefront requirements

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Reviews:** `docs/requirements/cyber-storefront.md` (Passes 1, 2 and 5), `docs/plans/cyber-storefront.md` (Passes 3 to 8) · **Item:** `GAL-F0081`

## Pass 1

**Date:** 2026-12-24

### Scope & verdict

Reviewed: `docs/requirements/cyber-storefront.md` (untracked, `Interviewing`), whole, as the gate before "Ready for design". Checked against root `REVIEW.md`, `falkor-chat/REVIEW.md` (`salesperson/` has none), root `AGENTS.md`, the shipped code (`salesperson/src/`, `falkor-chat/server/falkorchat/`, `seed_catalog.sh`, the live `reference` graph), `cyber-shop-demo/`, the earlier requirements documents and `falkor-chat/docs/BACKLOG.md`. The stakeholder's recorded choices are taken as settled. Not checked: a running shop with a live model.

**Verdict: needs changes** (2 blockers, 7 majors). Most are resolved by one short round of stakeholder questions.

CPG: considered, not relevant — a requirements document; the few code claims were read directly.

**Growth-stops check: pass.** First version, so there is no rework growth. The decision log is one question → one answer per entry. The `cyber-shop-demo.md` edit adds one log line for a new answer.

### Blockers

**B-1 — None of the 14 existing product photos shows its product, and the document does not say so.** (Problem & current state, FR-11, AC-11)
Verified by opening all 14 files in `salesperson/public/products/`. The headphones are a wheat field, the keyboard is ships in fog, the mouse is the northern lights, the fitness band is a baby and the monitor is a person under water. `salesperson/README.md`, "Source and licence", confirms it: they are seeded picks from Lorem Picsum, "not literal product shots".
"14 have a photo" is true, but it led to a question about Smart Home Hub only. As written, AC-11 passes with a full-size storefront of unrelated landscapes. The photo is the main visual element of the approved design, and the demo's own photos do illustrate their categories.
*Improve:* correct the current-state sentence and ask Q1. If yes, FR-11 becomes "every product has a photo that shows that kind of product" and AC-11 checks it for all 15. The existing files are also 640x480 (4:3), while the design's frames are 3:2 and crop to fill (`cyber-shop-demo/css/styles.css`, `.frame`), which bears on FR-12.

**B-2 — FR-7 and FR-8 leave the language undefined between giving a name and starting the conversation.**
FR-7 asks for the name on first use of the cart *or* the chat. FR-8 fixes the language when *the conversation* starts. A visitor who adds a product by clicking has given a name but has not talked to the agent. The two readings give different products:
- *Name entry starts the conversation:* the first "Add to cart" locks the language, although the visitor never opened the chat.
- *The first message starts it:* the menu must still work after the name is given, and the agent must then answer in the language chosen last.

Today the language is sent with the name, stored at that moment, and no route changes it (`storefront_api.py`, `JoinIn`; `storefront.py`, `join`; eleven routes in `falkor-chat/docs/SERVER.md` §1.4). An architect following today's behaviour would silently pick the first reading.
FR-8 also does not say what is fixed: the agent's replies only, or the pages too. AC-8 ("its language cannot be changed") does not settle it. Nor does it say what the menu shows once fixed, whether the visitor's own reset unlocks it, or which language a new visitor sees first (the old default was English).
*Improve:* ask Q2, then state the locking event, what it locks, the default, and the effect of a reset. Add an AC for this sequence: browse in Spanish → add by clicking → give a name → change language → open the chat.

### Majors

**M-1 — FR-9 asks for the visitor's own reset to work "as it does today", but today it ends in a dead end.**
Verified by running the real app code in a scratch copy with a stubbed server. After the reset, the "Choose your language" step posts `displayName: ""`. The real `JoinIn` model rejects an empty name. The error belongs to a name field that this step hides, so "Continue" does nothing and shows no message (`salesperson/src/routes.tsx`, `JoinScreen`). From the code, reloading the page gets past it. The existing tests stop when the step appears. I found no backlog item for it.
*Improve:* state the wanted result: after a reset the cart, conversation and orders are empty, the name is kept, and the visitor can continue and choose a language. Add that to AC-9, which only checks what clears. Route the live defect separately to `tdd-engineer`.

**M-2 — "The visual design of the cyber shop demo" does not say which parts of the demo come along.** (FR-1, AC-1)
The current-state text lists "no filters or sorting" as a lack, but no FR asks for them. The demo also has these elements, none of which is ruled in or out:
- badges ("Best seller", "New"), featured products, a spotlight product, related products, category tiles;
- the headline "Hardware for the night shift" and text about drones, which this shop does not sell;
- promises: "Free shipping over $150", "30-day returns", "2-year warranty";
- a $15 shipping charge under $150 in the cart (`js/cart.js`). The agent's total is price × quantity only (`services.get_cart`), so page and agent would disagree on the total.

AC-1 ("has the demo's visual design") has no pass condition. The demo's own AC-3 used the stakeholder's judgement.
*Improve:* add filters and sorting to FR-1 if wanted (Q4), rule on the promises and shipping (Q3), and state that the cart, order view and agent show the same total. Make AC-1 the stakeholder's judgement on a PC, or a list of the elements that must appear.

**M-3 — The document does not say whether an order can be placed by clicking.** (FR-4)
FR-4 covers add, change and remove. Placing an order happens only through the agent today (`place_order` tool; no route does it), and the agent must first confirm the delivery address (`proof_defs.py`, system prompt). The demo's cart has a prominent "Checkout" button that only shows a notice. An architect must guess between a real checkout with an address form, a button that hands over to the chat, and no button.
*Improve:* ask Q5 and add an FR and AC.

**M-4 — Three earlier decisions are overturned without being declared.** Only `salesperson-ui.md` FR-1 is named.

| Earlier decision | Overturned by |
|---|---|
| `docs/requirements/salesperson-ui.md` FR-11, AC-11: no photo → text only | FR-11 (every product has one). `salesperson/README.md` also says Smart Home Hub is left without one on purpose |
| `falkor-chat/docs/requirements/workflow-catalog-lookup.md` FR-7 and Out of scope: name, category and price only; no detailed specs | FR-5, FR-6 |
| `falkor-chat/docs/requirements/workflow-cart-and-totals.md` Out of scope: concurrent edits to the same cart | FR-4 (see M-5) |

`salesperson-ui.md` FR-3 (language chosen when starting the conversation) is also changed by FR-8. All are archived, so only a header pointer may be added to them.
*Improve:* name each one in the decision-log entry that overturns it. Say in one line that the rest of `salesperson-ui.md` still applies, or which parts do not (M-7).

**M-5 — Two hands on one cart: the document does not cover a click while the agent is working, or an agent that does not know about earlier clicks.** (FR-4)
A turn takes several seconds and can be queued, so a visitor can click during it. The agent also tends to rebuild the cart from the conversation, which will not contain clicks. This is already an open defect: in Spanish it re-added an item in 8 of 24 conversations (`falkor-chat/docs/BACKLOG.md` K-085). Clicking makes that gap larger. This is inferred, not measured. AC-4 only tests one change at a time.
*Improve:* add to FR-4 that no change is lost or applied twice when both are used, and an AC for each case: a click while a reply is pending; and a click followed by a chat request about a different product. Cite K-085.

**M-6 — AC-6 cannot be passed or failed as written, and known agent defects cut across it.** (FR-6, FR-8)
The agent is a small local model whose answers vary, so one matching answer proves little. AC-6 names no languages, no number of questions and no required share. FR-6 covers descriptions too, but AC-6 checks only specifications. Nothing says what the agent does when asked for a detail the page does not have. Open items in the same path:
- K-089: the agent mistranslates exact product names ("Gaming Mouse Pad XL" became a gaming screen in 10 of 12 Spanish lists). Beside a page showing the real name, this becomes obvious.
- K-079 (wrong-price detection), K-060 and K-088 (missing or miscounted products).
- K-082: two replies at once used up to 5,871 of the model's 8,192 shared tokens, and three overflow it. Longer product text uses more.

*Improve:* state a set (for example every product, in each language) and a required share; `data-scientist` can propose the number. Add "if the page does not say it, the agent says it does not know". List these items as in or out of this feature (Q6).

**M-7 — The audience is not stated, and browsing without a name changes it.** (FR-7)
The earlier limits were: invited live audience only, no real customer data, about 50 people at once, and nobody sees another person's cart (`salesperson-ui.md` FR-1, FR-4, FR-5). Today every catalogue read needs a joined visitor. Under FR-7 anyone who can reach the address can browse. FR-1 there says a move to public use reopens the real-login question (K-016). The new document repeats none of this and does not say whether it still holds.
*Improve:* one line carrying these limits over by citation, after Q7.

### Minors

- **m-1 — FR-7 and AC-7 differ.** FR-7 says "first uses the cart"; AC-7 says "first add to the cart". Opening an empty cart, or the order, profile and reset controls, before giving a name is not covered. Suggest: these open without a name and show their empty state; only adding a product or opening the chat asks.
- **m-2 — Names and categories in translation.** FR-8 lists taglines, descriptions and specifications but not product names or categories. FR-2 says both match the agent's, which are stored in English. So "Peripherals" would stay English on a Portuguese page, while AC-8 says "the shop's text" is translated. State it (Q8).
- **m-3 — Text outside the pages.** The name prompt is English only today (`routes.tsx`, `JoinScreen`), so "offered in three languages" is not fully true, and AC-8 covers "every storefront page" only. Include the name prompt and error messages.
- **m-4 — FR-3 and AC-3** do not say that the conversation is still there when the visitor moves to another page. Add it.
- **m-5 — AC-9** checks what the order view shows, not what it does: cancel, and the labelled demo controls that mark an order shipped and delivered. Name them.
- **m-6 — FR-9 and FR-10 on the presenter page.** It shares the header with the shop (`LayoutShell`), which reads "Storefront" today. State whether it changes to "Synthwire". Also state that after "reset everyone" a visitor returns to the shop, not to a name form.
- **m-7 — FR-11's "free to reuse, with their sources listed"** has no AC. The existing photos have a general source but no per-photo list.
- **m-8 — Removing `cyber-shop-demo/`** is a commitment recorded only in the decision log as "no FR/AC", so nothing checks it at close. Add an FR or name it as a close-out step.

### What's solid

- Verified as stated: 15 products with only name, category and price (seed script and live graph); Smart Home Hub is the one without a photo; the catalogue is a two-column panel at every width; a name is needed before the catalogue; no clicking route changes the cart; the demo is English only.
- Every FR has an AC, every settled answer is in the log, and the out-of-scope list is clear.
- The document stays free of implementation. The language menu's position is the stakeholder's own answer.

### Open questions — for the stakeholder

1. **Photos.** Today's 14 photos are random pictures (a wheat field for the headphones). Should all 15 be replaced with photos that show the kind of product?
2. **Language.** When a visitor has given a name to use the cart but has not chatted yet, can they still change the language? Once it is fixed, is it the whole shop or only the agent's replies? Does a reset let them choose again? Which language does a new visitor see first?
3. **Store promises.** Should the shop show the demo's free shipping over $150, 30-day returns and 2-year warranty? If so, is shipping really added to the total, and should the agent know these rules?
4. **Demo elements.** Should the shop have category filters, sorting, badges such as "Best seller", and featured products? Who chooses which products get them?
5. **Ordering.** Can a visitor place the order by clicking, including typing the delivery address, or does "Checkout" open the chat with the agent?
6. **Known agent faults.** The agent sometimes translates product names wrongly and sometimes re-adds an item. Must these be fixed before the new shop is shown, or is that separate work?
7. **Audience.** Is the shop still only for invited demo audiences of up to about 50 people, now that anyone with the address can browse without a name?
8. **Names and categories.** Should category names be translated on the Portuguese and Spanish pages, with product names kept in English?

### Proposed REVIEW.md lines

Source: B-1 and M-1. Target: root `REVIEW.md`, *Always check*. No prune found.

- A requirements document that says something exists or "keeps working as today" is checked by opening the asset or running the behaviour, not by counting files or reading the component's description. An existing defect inside a "keeps working" requirement is a finding.

## Pass 2

**Date:** 2026-12-24. The revised document, read whole, against Pass 1. No running shop was used.

**Verdict: approve with suggestions** (0 blockers, 2 majors, 7 minors). Both majors are small text edits; make them before the flip to "Ready for design".

CPG: considered, not relevant — a requirements document.

**Growth-stops check: one finding (N-9).** FR-13 to FR-16 and their ACs are new scope from new answers. The other rework replaces text in place.

### Pass 1 findings

- B-1 — fixed: current state, FR-11, AC-11.
- B-2 — fixed: FR-8 names the event, what it locks, the default and the reset; AC-8 tests the sequence.
- M-1 — fixed: FR-9, AC-9. The live defect is handled separately and was not rechecked here.
- M-2 — fixed: FR-1, FR-14, AC-1 (stakeholder's judgement plus a list of elements).
- M-3 — fixed: FR-13, AC-13; one gap, N-3.
- M-4 — fixed for the three listed. FR-14 adds a new one, N-1.
- M-5 — fixed: FR-4, AC-4, FR-16.
- M-6 — fixed for AC-6, K-089 and K-085. K-060, K-079 and K-088 are not ruled on: N-8.
- M-7 — fixed: FR-15, AC-15, Out of scope.
- m-1, m-3, m-4, m-7 — fixed. m-2 — fixed in FR-8, but see N-4. m-5 — fixed in FR-9, not in AC-9: N-6. m-6 — the name is fixed; the return after "reset everyone" is not: N-6. m-8 — not fixed: N-7.

### Stakeholder answers folded in

- Photos → replace all 15. Language → fixed at the first message, pages and agent, until a reset; starts in English.
- Shipping, returns, warranty → shown and applied. Demo elements → filters, sorting, featured, related, badges.
- Checkout → opens the chat. Known faults → K-089 and K-085 are in this work.
- Audience → invited, about 50. Categories → translated; product names stay in English.

### New findings

**Majors**

- **N-1 — FR-14 overturns a decision the log does not name.** `falkor-chat/docs/requirements/workflow-cart-and-totals.md`, Out of scope, rules out "anything beyond price × quantity summation", and its FR-4 and FR-5 define the order total that way. The log cites that document only for concurrent edits. FR-14 also changes what the order view shows, while AC-9 asks for "the same information as today". *Improve:* add it to the overturn entry; in AC-9 write "the same information as today, plus shipping"; in FR-14 say the $150 is the products' total before shipping.
- **N-2 — Only AC-6 says how often the agent must be right.** AC-14 (total, returns, warranty) and AC-16 (names, quantities) read as "always", and the agent's part of AC-4 likewise. The agent's answers vary, so one good run passes and one bad reply in hundreds fails. In AC-16, "no longer show either fault" means zero over the repeated checks; K-085 appeared in 8 of 24 Spanish conversations, and a clean 24 can still hide a rate near 1 in 10. AC-6 does not say whether 9 in 10 is overall or per language, so one weak language could hide in the average. It gives no share for "says it does not know". *Improve:* give each of these a share and a number of tries, per language (Q1). Keep the cart's contents and the page's totals exact; they do not depend on the agent's wording.

**Minors**

- **N-3 — FR-13 does not say who speaks first after checkout.** The agent only replies to messages today, so an opened chat stays silent until the visitor writes. If the button sends a message for the visitor, that is the first message and fixes the language under FR-8 (Q2).
- **N-4 — FR-2 and AC-2 ask for matching categories; FR-8 translates them.** Write "categories (translated as in FR-8)", and add category names to AC-8's list.
- **N-5 — The agent is not told about badges.** FR-6 covers description and specifications only, so "what is your best seller?" can get an answer that contradicts the page. Extend FR-6 to everything on the product page, badges included.
- **N-6 — AC gaps.** AC-9 does not test cancelling, the shipped and delivered controls, or where a visitor lands after "reset everyone" (the shop, as a new visitor). AC-7 does not test that the cart, order and profile views open empty without a name.
- **N-7 — Removing `cyber-shop-demo/`** is still "no FR/AC", so nothing checks it at close. Add it as an FR or a named close-out step.
- **N-8 — K-060, K-079 and K-088** (missing, mispriced and miscounted products) touch the same agent answers. Add one Out of scope line saying they stay separate.
- **N-9 — Log and current state.** The "Consult: `analyst`…" entry is not a question and answer, and repeats what this review records; delete it. The current-state sentence on the reset fault becomes false when the separate fix lands; remove it then.

### Open questions — for the stakeholder

1. For names, quantities and totals given by the agent, is 9 in 10 per language enough, as for product answers, or must the repeated checks show no fault at all?
2. After "Checkout", does the agent speak first (for example, asking to confirm the address), or does the visitor write first?

## Pass 3 — implementation plan

**Date:** 2026-12-24

### Scope & verdict

Reviewed: `docs/plans/cyber-storefront.md` (untracked, first version), whole, as the gate before building. Checked against the requirements, both `AGENTS.md`, root and `falkor-chat/REVIEW.md` (`salesperson/` has none), the live specs, the working-tree code in `salesperson/` and `falkor-chat/`, and the two cited test reports. No test suite was run, because nothing is built yet. No running shop or model was used or changed.

**Verdict: needs changes** (1 blocker, 4 majors, 7 minors). B-1 affects U5 only. Fix M-1 before U3 and U4 start; M-2 and M-3 are small additions to them.

CPG: considered, not relevant — the callers in question are few and were read in the source; no graph covers `salesperson/`.

**Growth-stops check: pass.** First version; it states changes against the live specs and cites the open fix it builds on.

### Blocker

**B-1 — The reply rules in §3.6 (c) drop text the agent has to say, and do not cover the path that caused K-089.** (FR-6, FR-13, FR-16, AC-6, AC-16)
The rules choose the reply by which tools ran, not by what was asked. Traced through the v9 prompt, `tools.py` and the test reports; the effects are inferred, not measured.
- **Ordering from the chat.** The prompt requires the agent to confirm the delivery address. A visitor writes "I want to order"; the agent views the cart, then asks about the address. R2 replaces that question with the cart. The visitor never sees it, so the agent has nothing to be answered. Only the checkout button's opener avoids this. Requests for a missing name or address are lost the same way.
- **Product answers.** R4 (listed) comes before R5 (looked up). If the agent lists a category and then looks up one product to answer a question, the visitor gets the list, not the answer. This lowers AC-6.
- **K-089's own path.** All 24 recorded `browse` turns used `query_graph_data`; none used `filter_products` (`salesperson-query-graph-data-report.md`, §8.3). §3.6 does not say whether R4 covers `query_graph_data`. If not, the faulty reply falls to R6, the model's own text. If so, counts ("how many products?") and rows without a price need their own rule.

*Improve:* give a table with one row per tool result: `filter_products` with and without rows, `query_graph_data` rows, counts and no match, `lookup_product_fact` found and not found, `view_cart`, `get_profile`, `save_profile`, holds. State the result for combinations, not only for single tools. Add a server-written next step (address on file, or address missing) wherever an order is under way. Generate the test cases from pairs of tool results, not from a list of examples. Add an order started from the chat to U6.

### Majors

**M-1 — Units U3, U4 and U5 overlap in files, and some queries have no owner.** (§4)
G1 (catalogue with text), G5 (language lock) and G6 (opener rewrite) are repository and service changes. U3 is limited to §3.2, and U4's file list has neither `repository.py` nor `services.py`. If U4 adds them, it edits the same two files as U3 in parallel. U5 also needs both files, for product details by language and the `badge` filter, but lists neither. U4's `/cart` and `/checkout` call U3's service methods, whose signatures are not among the fixed interfaces, and its catalogue tests need U2's nodes.
*Improve:* give all of G1 to G6 and the service methods to U3, then run U4 after U3 and U2. Or fix the service signatures in §4 and name one owner for each file.

**M-2 — The cart design does not cover a reset or an unclear network failure.** (§3.2, FR-4, FR-9)
Clicks during a reply and during an order hold: each change is one query, and `place_order` subtracts only what it priced. Two cases do not:
- **Reset.** Today only agent turns write to the cart, and both resets wait for those. A click does not book a turn, so it can run during a reset. `add_cart_item` makes three writes (customer, cart, line). If a reset lands between them, `add_to_cart` returns nothing and `result["quantity"]` fails with a 500. After "reset everyone" it can also create a customer and cart with no visitor, which no later reset removes. Resetting also deletes the cart's list of `opId`s, so a retried click is applied to the new, empty cart.
- **Retry.** Only a `504` is retried with the same `opId`. A dropped connection reaches the page as a plain exception, not an `ApiError` (`client.ts`, `apiFetch`). A lost database connection is a `503`, documented as "nothing changed", although the write may have been saved. If the visitor clicks again with a new `opId`, the change is applied twice.

*Improve:* do the whole click in one query that starts from the visitor's `User` node, so it does nothing if that visitor is gone. Keep the `opId` until a definite answer arrives (`200`, `401`, `404`, `422`). Drop pending clicks when a reset starts. Add tests for a reset between a click's writes and for a failure raised after the write was saved.

**M-3 — F6 is confirmed and affects today's shop; the opener cannot work without its fix.** (F6, §3.5, U4, U5)
See *F6* below. Without the fix, a chat that starts with the agent's opener fails at the visitor's first message and at every one up to the 19th. U4 delivers the opener and U5 the fix, so U4's result cannot be used on its own.
*Improve:* move the `_assemble_messages` change and its test ahead of U4, as a separate defect that can also be released to today's shop. Correct F4: a failed turn also ends the run, not "only a reset". The next message starts a new run with the stored language, so FR-8 still holds.

**M-4 — The visitor can confirm one total and be charged another.** (§3.2, §3.5, FR-13)
The opener states the cart and total and asks "shall I place the order?". On a PC the cart stays usable beside the chat. If the visitor clicks "+" and then answers "yes", `place_order` orders the new cart, which no message showed. The receipt is correct, but only after the order.
*Improve:* before ordering, compare the live cart with the last server-written summary. If they differ, post the new summary and ask again. The architect should choose where that summary is kept.

### Minors

- **m-1 — The figures in §6 are quoted correctly, but the main one is read too broadly.** The 0 in 225 pools three languages; AC-18 is per language, where 0 in 75 still allows about 4.9%. Those conversations contained one simple add each. They say nothing about removing, changing quantities or ordering: only 4 of 225 visitors placed an order, because the script never gave an address. State both limits, and have U1b weight the scripts towards these actions.
- **m-2 — The K-085 baseline does not match the check.** §5.2 runs `distinct-immediate` against 8/24. That figure pools two scripts; `distinct-immediate` alone was 8/12. Run both scripts, or compare with 8/12.
- **m-3 — The amount check in R5 and R6 rejects correct replies.** "Under $50", repeated from the visitor's question, or "two would be $59.98" is not a price, a cart figure or a shop rule. After one retry the visitor gets the cart instead of an answer. Allow amounts from the visitor's message and simple multiples. The check also misses a real price given for the wrong product.
- **m-4 — The re-add guard in §3.6 (b) has no interface.** The fixed `WorkflowExecutor` parameters cover (a) and (c) only, although §3.6 says all three are switched on by parameters.
- **m-5 — Language, two small gaps.** `PUT /language` arriving while the first message is written can change the language after the rewrite window has closed, leaving the opener in the old language. If the lock query fails after the message is saved, the message stands without a lock or a reply. State the intended result and test both.
- **m-6 — AC-17's check cannot pass as written.** The name also appears in `claude/docs/requirements/frontend-engineer-design-quality.md`, which is still `Interviewing`, and in this feature's own documents. List the allowed files by name.
- **m-7 — U10's document list is incomplete.** Missing: `salesperson/AGENTS.md` (it says the component has no `docs/` tree and describes the four sheets), `salesperson/README.md` (photos, structure), the `salesperson/` entries in root `AGENTS.md`, and `falkor-chat/docs/DESIGN.md` §5.1 (new label and properties).

### F6 — confirmed for the recorded model build

- **Code.** `_read_thread_context` keeps the last 20 messages. At the visitor's 11th message there are 21, so the first one kept is the agent's. `_assemble_messages` puts it directly after the system prompt. Nothing trims it.
- **Model.** The chat template in the LM Studio build of this model (`lmstudio-community/Ministral-3-3B-Instruct-2512-GGUF`) requires the first message after the system prompt to be the user's. Its error text is identical to the recorded HTTP 400 (`ministral-reprobe-ml.md` §4.2).
- **Run.** The real `_assemble_messages`, with the v9 settings, was rendered through that template offline. Controls: system then user passes; two user messages in a row fail; system then agent fails. With one agent reply per turn, visitor messages **11, 22, 33 and 44** fail. A failed turn shifts the order, so the next ones work again. The visitor sees the "no reply" notice.
- **Not checked.** The model file installed on the demo machine. Mistral's own current template no longer has this rule, so another build may accept the conversation.
- **Live check, when the shop is idle and the model is already loaded.** Send LM Studio two short requests: system, user (expect 200), then system, assistant, user (expect 400 with the text above). Then send 11 messages as one test visitor in a throwaway workspace and look for `lastTurn: "failed"` on the 11th.

### Q1 — for the stakeholder, not decided here

The trade-off is stated too mildly. "Yes" also removes the agent's own questions and advice whenever it looked at the cart or a list (B-1), not only half of a mixed message. The checkout opener is fixed wording under either answer, which Q1 should say. One option is missing: **both**, where the server writes the names, amounts and cart, followed by the agent's own words. Mixed questions then get a full answer, but a wrong product name can still appear in those words, so AC-18 is less certain than with "yes".

### What's solid

- Coverage: every FR and AC has a unit and a check. The order v10 is published in respects the version rules.
- F1, F2, F3, F5, F7, F8, F9, F11's category counts and F12 match the code or the cited reports.
- Browsing without a name: the open catalogue read exposes nothing new. Anyone who can reach the shop can already join with any name and read it, and the added text is public shop content. No visitor data is involved.
- Page addresses: `/shop/products` shares its name with the photo folder, but the server still returns the shop page (run against the real `_SPAStaticFiles`).
- Language: storing it on the visitor and locking at the first message fits FR-8. The opener does not lock it.
- §6's calculations (1.7%, 4 in 10, 8 in 10, 3/*n*) and §5.1's "one run in three" were recomputed and are right. The sources give 8/24, 10/12 and 7/12 as quoted.

### Open questions — for the stakeholder

1. Q1, with the third option above.
2. Should today's shop get the fix for the failing 11th message now, or wait for the new shop?

### Proposed REVIEW.md lines

Source: B-1. Target: `falkor-chat/REVIEW.md`, *Always check*. No prune found.

- A rule that replaces or drops the model's reply based on which tools ran is checked against every pair of tool results, and against each question the system prompt tells the agent to ask. A required question the rule can drop is a finding.

## Pass 4 — implementation plan, version 2

**Date:** 2026-12-24. The revised plan, read whole, against Pass 3, the code and the cited reports. No suite, shop or model was run.

**Verdict: approve with suggestions** (0 blockers, 4 majors, 6 minors). Apply P-4 before U3 starts and P-1 to P-3 before U5 starts. All four are edits to the plan; none changes its approach.

CPG: considered, not relevant — the few callers in question were read in the source.

**Growth-stops check: pass.** The plan grew by about 1,800 words. The growth is new scope: the stakeholder's choice of facts plus the agent's own words (§3.6 c and d, their tests, §6), and new behaviour for resets, retries and order confirmation. Replaced text is gone, and there is no list of findings or old answers.

### Pass 3 findings

- B-1 — fixed: blocks add up and never replace the agent's words; `query_graph_data` has its own rows; ordering from the chat always ends with a question; pairs are tested. New gaps in P-1.
- M-1 — fixed: one owner per file, U4 after U2 and U3, signatures fixed. One leftover, P-4.
- M-2 — fixed: one query from the `User` node, `visit`, and the same `opId` until a definite answer. `User.threadId` changes in the same query as the reset, so a late click cannot reach the new cart.
- M-3 — fixed: separate defect `GAL-I01-D0009`, required before U4. It is still being built.
- M-4 — fixed by `Cart.shownSummary`; see p-1.
- m-1 to m-7 — fixed. m-6's list matches a fresh `git grep`.

### Stakeholder answers folded in

- Q1 → the shop writes the facts, then the agent adds its own words; the checkout opener is fixed wording (§3.5, §3.6).
- 11th message → fixed now in today's shop, separately (§1, §3.5).

### New findings

**Majors**

- **P-1 — Four cases can still leave the visitor without a necessary message.** (§3.6 c and d, `TurnPolicy`) Traced in `executor._run_agent_node`:
  - *The model call fails after the order is placed or the cart changed.* The error leaves the loop at once, so `finish` never runs: the order exists, but the chat shows no receipt. Extra retries make this more likely.
  - *A retry is asked for on the last iteration.* The loop ends. `finish` returns only facts, so a reply without facts disappears.
  - *The agent answers in plain text.* Today that path ends the turn whatever the posting step returns, so a retry never reaches the model.
  - *The agent posts first and changes the cart afterwards.* It has already "said something", so the new facts have no rule.

  *Improve:* tell `compose` whether another try is possible, and never return `Retry` when it is not. Let a retry continue the loop on the plain-text path. Define `finish` as "post every fact not yet posted", and run it also when the model fails after a change. Test each case, the last one with a model failure right after `place_order`.
- **P-2 — The name check switches itself off when the visitor writes the product's name.** (§3.6 d) A name part is allowed if it is in the visitor's message or in the turn's product text. After "¿Tienen el Gaming Mouse Pad XL?", "XL" is allowed, so the recorded wrong name "Pantalla para juegos XL" passes. A literal reading of the rule, run on that example, confirms it. *Improve:* remove exact catalogue names from the visitor's message and the product text before allowing their words. Add the example to the check tests.
- **P-3 — The quantity and action checks reject ordinary correct sentences, and their measurement has no code and no data.** (§3.6 d, §5.1 item 4)
  - In Spanish and Portuguese, *un*, *una*, *um* and *uma* mean both "a" and "one". "¿Quieres un mouse?" with none in the cart is a fault as written.
  - "Your order was placed", answered to "what is the status of my order?", is true but no call succeeded in *this* turn. Offers and negations ("I have not ordered it yet") have the same problem.
  - U1b must run the checks before U5, but U5 writes them. No stored replies are in the repository, and a new sample needs the shop's model, which this machine lacks (R11).

  *Improve:* build only the name and amount checks at first, the two kinds of fault recorded so far. Give `shop_checks.py` its own small unit before U5, with its measurement and what happens if the limit is exceeded. Add quantity and action checks only if the hand reading in U6 finds such faults; the action check should then compare with the order and cart, not only with this turn.
- **P-4 — U3 changes what `place_order` returns, but not its only caller.** (§4) `PlaceOrderTool` treats `None` as an empty cart; U3 returns `{"outcome": "empty"}` instead. `tools.py` belongs to U5, so U3 cannot keep the suite green, and an empty cart would reach the model as raw data. *Improve:* give U3 that change in `tools.py`, or keep the old return until U5.

**Minors**

- **p-1 — A shown summary never expires.** Ten messages later, with the same cart, one mistaken `place_order` call still orders. This widens R9. Suggest that a summary counts only if it was in the agent's last message; the cost is one more confirmation. Also state that the summary is saved when the agent's own question replaces the server's, and when an opener is rewritten.
- **p-2 — "Saved from the visitor's message" needs a definition.** The address is saved by the model, which can alter or invent it. Order at once only if the saved address appears in the visitor's message; otherwise show it and ask.
- **p-3 — Lists nobody asked for.** If the agent calls `filter_products` only to find an item to add, the visitor gets the whole list above the cart. Leave lists out of turns that changed the cart.
- **p-4 — Order placed and cart changed in one turn.** The receipt replaces the cart, so an item added in the same turn and left in the cart is not mentioned. Add the "what changed" line.
- **p-5 — §6 judges more than AC-18 asks.** AC-18 covers product names, cart contents and totals. §6 also counts any wrong quantity, such as "4 mice" (K-088, seen in 4 of 12), which the requirements leave out of scope. As written, a known excluded fault can fail the feature. Report such cases separately.
- **p-6 — Today's shop stops working on `main` between U4 and U7c**, because the catalogue response changes before the pages do. Say so, and name the commit to use for demos meanwhile, or work on a branch.

### Is the extra machinery proportionate?

Mostly. The facts blocks, the shown summary and the single-query click each prevent a fault that was traced or recorded, and they are simple. The sentence checks are not proportionate yet: four checks in three languages, two retries, removal and replacement questions, before any measurement of the agent's own words. P-3 gives the smaller start. It costs little safety, because U6 reads every reply by hand in any case.

### Open question — for the stakeholder

1. **Which model will answer in the new shop?** The definition names the small local model, but every stored agent turn in `ws:demo` on this machine was answered by a hosted one (`anthropic/claude-haiku-5-5`). The accuracy results, speed, cost and privacy all depend on this, and the plan's live tests only count for the model named.

## Pass 5 — implementation plan, version 3

**Date:** 2026-12-24. The plan, read whole, against Pass 4, the code and the requirements, including their new FR-18, FR-19, AC-19 and AC-20. No suite, shop or model was run.

**Verdict: approve with suggestions** (0 blockers, 4 majors, 6 minors). P-1 to P-3 must be in the plan before U0a starts, and P-4 before U5b. All are edits to the plan.

CPG: considered, not relevant — the model selection, transport and retry code was read in the source.

**Growth-stops check: pass.** About 2,150 words were added. Most are new scope (§3.8, §3.9, the cost gate) or new behaviour closing Pass 4's gaps, and there is no list of findings. Some facts are stated twice or are out of date; see p-6. The requirements pass too: two new requirements, two criteria and one log entry per answer.

### Pass 4 findings

- P-1 — fixed: `finish` posts every unposted fact, also before a model error is passed on; `can_retry`; a retry continues after plain text; §5.2 tests all four cases.
- P-2 — fixed: exact names are removed from the visitor's message and product text too, with a test.
- P-3 — fixed: two checks only, own unit U5a, hand-written set, and a fallback that only reports.
- P-4 — fixed: U3 owns `PlaceOrderTool`.
- p-1 — fixed: a summary counts only while it is the agent's latest message.
- p-2 — fixed: the saved address must appear in the visitor's message.
- p-3 — fixed as narrowed: a list is dropped only when it contains the product whose cart line changed. What remains is small: "which speakers do you have? add the mini one" shows no list.
- p-4 — fixed: receipt, then what changed and the cart, if items are left.
- p-5 — fixed: other untrue statements are reported separately.
- p-6 — fixed: demos run from a worktree of the last commit before U4.

### Stakeholder answers folded in

- Which model → Claude Haiku now, others later (FR-18, §3.8).
- How is paid use watched → a warning at every US$5 (FR-19, §3.9).
- Where do warnings appear → presenter page, terminal and dashboard. **The dashboard is not in the plan yet**; see P-1.
- Test budget → up to US$15 for U5b and the first U6, once the warnings work (ledger). The plan still asks for it (§7, question 1).

### New findings

**Majors**

- **P-1 — The dashboard warning has no design and no unit.** FR-19 and AC-20 require all three places; §3.9 has two, and §7 still asks the question. The dashboard is not a free add-on: what it may read is a closed list held by guard tests, its Summary shows only problems, and it is view only (`dashboard/AGENTS.md`, `dashboard/docs/DESIGN.md`). *Improve:*
  - add a unit in `dashboard/` after U0a and before the cost gate, with a new check that opens the record read-only;
  - choose an SQLite journal mode that a read-only reader can use, and test it;
  - say when the warning leaves the dashboard, for example once dismissed on the presenter page. That page exists only if a presenter key is set, and `start_demo.sh` sets none, so `shop_spend.sh` needs a dismiss option too;
  - show "record unreadable" as such, never as no spending;
  - add `dashboard/docs/DESIGN.md` to U10's list.
- **P-2 — Some paid calls would be recorded as free, and an unpriced model would never cause a warning.** (§3.9)
  - "A call the provider refused with an error counts as refused, without cost" does not say which errors. `transport.py` raises the same exception type for a `5xx`, a connection closed while waiting, an unreadable answer and an error inside a `200`. In all of these the provider may have done the work. An answer without token counts is not covered either.
  - Calls to a paid model without a price are unknown, so the total never moves. No US$5 step is reached, and the unknown count is shown only inside a warning. This will happen when the next hosted model is chosen (FR-18).

  *Improve:* only a `4xx`, or a connection that was never opened, is without cost; everything else without token counts is unknown. Test one case per error kind. Show the unknown count on its own, without waiting for a warning, and make `start_demo.sh` and the live scripts refuse a paid model without a price.
- **P-3 — The stop at US$5 can fail silently, and no test covers it.** (§3.9, §5.2) The server writes the record and the script reads it. If writing fails during a run, the shop continues by design, the total stands still and the script never stops. The same happens if the server uses another `FALKORCHAT_SPEND_DB`, or runs without the storefront setting that turns counting on. §3.9 only covers a record that cannot be read at the start. *Improve:* after each conversation the script checks that the record gained rows for it, and stops if not. Add offline tests with a stub model: stop at a step, refuse without `--resume`, stop when rows stop arriving.
- **P-4 — Without an override, the shop takes whatever model the overlay names, and only prints it.** (§3.8) The stated order is right: workspace override, `config.model`, overlay default (`ModelGateway.resolve`). On this machine both sources give Haiku. But on a machine without its own overlay file, or with a bare `uvicorn`, v10 gets `lmstudio/qwen/qwen3-4b-2507` from `falkor-chat/config/models.json`: neither Haiku nor v9's model, and never checked for the shop. `defaults.step` also serves every other workflow, so a change made for one of them changes the shop. *Improve:* make `start_demo.sh` require an explicit choice, that is, a workspace override set with `set_shop_model.sh`, and stop with that instruction if there is none. Make `--expect-model` mandatory in the live scripts.

**Minors**

- **p-1 — The `price` key would still be sent to the provider.** §3.9 says to add it to `_RESERVED_MODEL_SETTING_KEYS`, but nothing reads that constant. Run with a scratch overlay: `price` stays in the request parameters with and without the constant changed. It must be removed in `ModelGateway._resolve_element`, as `timeout` and `dim` are.
- **p-2 — The cost table leaves out development runs.** Trying prompt versions in U5b, and U7's checks of the chat by hand and in Playwright, also call Haiku. At the upper estimate the approved US$15 has US$0.12 left. Add a line for prompt trials, and run U7 on the stub model (`salesperson/scripts/stub_llm_server.py`).
- **p-3 — The comparison with the Console will not match.** Other tools can use the same account, and on this machine falkor-chat's document extraction is also set to Haiku. Compare a period in which only the shop ran, or give the shop its own key.
- **p-4 — Tests could add to the owner's real total.** AC-20's simulated US$11 must not reach the real file. Point `FALKORCHAT_SPEND_DB` to a temporary file in `tests/conftest.py`, for every test.
- **p-5 — A stop would spoil the load run.** U8's 50-visitor runs measure waiting time, and their conversations run at the same time, so a pause makes the result useless. Say that a load run starts only if its upper cost fits before the next step, or that the stop applies between runs.
- **p-6 — Cuts that lose no requirement**, about 400 to 500 words:
  - §7's two open questions: both are answered;
  - §8: it repeats §4's order;
  - §3.9, "Relation to the gateway's record": one sentence and the FR-19 reference are enough;
  - the notes under the cost table: price, endpoint limits and rate limits also appear in F12, §3.9, R2 and R4. Keep each once;
  - the reminder that older figures come from small local models: it appears in §3.6, §5.1, §5.2 and §6. Keep §6's.

### Requirements wording

FR-18, FR-19, AC-19 and AC-20 are clear and testable. One gap: no criterion covers FR-19's last sentence, that an unknown cost is reported as unknown. Suggested addition to AC-20: "and given a call of unknown cost, then all three places show it as unknown".

### Checked and right

- **Coverage:** the agent's calls, the query generator, the guard and extraction all reach `_build_llm`, and a wrapper on the transport sees each retry. Embeddings do not pass there; they are local today.
- **Warnings kept once:** one row per US$5 multiple, in the same transaction, survives a restart and two processes.
- **Cost table:** every row, running total and US$5 step was recomputed and is right. Price and rate limits match Anthropic's pages today.
- **Assumed use per turn is plausible, probably on the high side.** The stored turns do not record tokens or calls. Their tools imply at least three calls per turn: tools, the reply, and a closing call. The prompt and tool definitions are about 9,000 characters. Earlier runs had a median of 2,444 input tokens, and Haiku's tokenizer may add about 30%, so 5,000 leaves room for v10's additions. U5b measures it before U6.
- **Waiting time:** the 1.7 to 3.6 s in R4 is the time until the reply. The turn itself ends after 2.4 to 4.4 s, so the plan's 4 s, and its 50 s for the last of 50 visitors, hold.

### Open questions — for the stakeholder

None.

## Pass 6 — dashboard part of the spending warnings

**Date:** 2026-12-25. Plan version 4: §3.9 (above all its "Dashboard part"), rows U0a, U0b, U0c and U10 of §4, and the AC-20 row of §5.2; judged against FR-19 and AC-20, the dashboard's code, tests and live spec, and falkor-chat's model calls. The rest of the plan was not re-opened.

**Verdict: approve with suggestions** (0 blockers, 4 majors, 6 minors). The dashboard design works. What is missing is mostly the record's contract, which U0a would otherwise invent alone. **D-1, D-2, D-3, d-1 and d-2 must be in the plan before U0a starts**; D-4 and the rest before U0c. All are edits to the plan.

CPG: considered, not relevant — the modules are few and were read in the source; the questions were about SQLite behaviour and test guards, which were run.

**How it was checked.** Scratch SQLite files with real second processes, some killed in mid-write; and a scratch copy of `dashboard/` with a prototype of the check, on which the guard, registry, config, model, compose and static guidance tests were run (379 passed, 7 failed as expected, see d-5; 282 deselected, most browser tests among them). The full dashboard suite was not completed. No shop and no paid call.

**Growth-stops check: pass.** The dashboard part (about 250 words) is new scope that Pass 5's P-1 asked for; there is no finding list or history in it.

### Pass 5 findings on this part

- P-1 — fixed: design, unit, journal mode, clearing, unreadable state and U10 entries are there. Details below.
- P-2 — fixed: outcome table and separate unknown notice. Checked against the real transport: a refused connection and an unknown address both arrive as `kind="connection"` with the cause in `__cause__.reason`; a lost connection, `408`, `429` and `500` can be told apart as the table needs.
- P-3 — fixed: scripts check for new rows, with offline tests. p-1, p-4 — fixed.

### Majors

- **D-1 — The record has no stated contract, and two components read it.** *(verified)* §3.9 lists columns in prose only. It names no table, unit of money, version field or rule for changing the version, and the dashboard cannot import falkor-chat's code. So U0c would copy U0a's tables and its definition of "unknown", including the 10-minute rule, and nothing would notice when the two differ. Two choices left open also have wrong answers:
  - Completing a row inside a plain `BEGIN` that reads the total first failed in 59 of 300 completions with two processes ("database is locked", without waiting). With `BEGIN IMMEDIATE`: 0 of 300.
  - Costs added up one by one as fractions can miss a step: fifty times US$0.10 gives 4.999999999999998.

  *Change, §3.9, after the outcome table:* "**The record's contract**, owned by U0a, is one file, `falkor-chat/server/falkorchat/spend_schema.sql`: tables `calls` and `warnings`; money in whole billionths of a dollar; times in whole UTC seconds; `PRAGMA user_version` = 1, raised only when an existing reader would break. Its views `spend` (total, unknown calls) and `unknown_calls` hold the only definition of a total and of an unknown call; the presenter route, `shop_spend.sh`, the live scripts and the dashboard all read them. Every write uses `BEGIN IMMEDIATE`." *U0c, done when:* "the check is tested on a record written by U0a's real `spend.py`, not on a hand-made one". A prototype of these views worked through the read-only connection.

- **D-2 — Dismissing unknown calls by count can hide a later one.** *(verified)* The count can fall: a row counted as unknown after 10 minutes may still be completed. The 180 seconds are not a limit on the whole call, only on each wait for data (an answer sent byte by byte took 6 s with a 1 s timeout), and the computer can sleep during a call. Run: one unknown call dismissed at count 1; it completes; a new unknown call brings the count back to 1; no notice. A call that becomes unknown between reading the page and clicking is also lost. *Change, §3.9:* replace "Dismissing it stores the count, and it returns when the count grows" by "Dismissing it marks the unknown calls that were shown (those up to the notice's `at`), so any other unknown call brings it back". *§3.3, ack:* "takes `{id}`, and for `"unknown"` also the `at` that was shown". The same sequence then shows the notice both times.

- **D-3 — Nobody announces a call that becomes unknown by the clock.** *(inferred from the plan)* The presenter page, the script and the dashboard compute it when they read. The terminal prints on a write or at start. If the server dies during a call and restarts within 10 minutes, which is the normal restart, the call is not yet unknown at start and nothing is written later, so the terminal stays silent. AC-20 asks for all three places. A row stamped in the future, after a clock change, would not become unknown until much later. *Change, §3.9:* "The server also checks for newly unknown calls 10 minutes after it starts and after each recorded call. A row whose age is negative counts as unknown." *U0a, done when:* add "a call left open by a killed server is announced in the terminal after a restart, with a test clock". This start-up work is in `app.py`, which U0a's row does not list; add it.

- **D-4 — The page cannot show the dismiss command as described.** *(verified in the code)* The commands under "How to fix it" are fixed text; only file paths of `graph-drift` findings may enter one (`dashboard/dashboard/web/guidance.js`, `fixNodes`), and a test requires every displayed command to be in the fixed list. `--dismiss 10` depends on the step. *Change, "Clearing":* "The check puts the whole command, from the repo root, into the finding's details as `to dismiss` (`falkor-chat/scripts/shop_spend.sh --dismiss 10`); it is built only from the step number. The guidance entry says in words to run it." The prototype produced this without changing `guidance.js`'s rules or its safety tests.

### Minors

- **d-1 — "Until the shop or `shop_spend.sh` next opens the file" is not enough.** *(verified)* Opening alone repairs nothing; the first *read* through a writable connection does. If `shop_spend.sh` opened the record read-only to show the total, the advice would never work. *Change:* "until the shop or `shop_spend.sh` next reads it through a writable connection". *U0a, done when:* "after a writer is killed in mid-write, `shop_spend.sh` without options makes the record readable again; a `--dismiss` that matches nothing exits with an error". Before U0a.
- **d-2 — "Calls are not being counted" has no end and no trace.** *(inferred)* It is not said when that state clears, or what happens to the calls missed meanwhile. FR-19 wants unknown, not zero. *Change, §3.9:* "Calls missed while the record could not be written are added as unknown calls as soon as it can be, and only then does the message go away". Before U0a.
- **d-3 — A missing record is taken as "no paid call", but it can also mean a wrong path.** *(verified)* A missing folder and a forbidden one give the same SQLite error, and Python's `exists()` answers "no" for both. *Change, "Failure":* "Missing means that the file system reports 'not found'; any other error is unreadable. If `DASHBOARD_SHOP_SPEND_DB` is set explicitly and the file is missing, that is unreadable too. The path must be absolute." The path must also be escaped in the SQLite address: a folder name with `#` or `?` fails otherwise.
- **d-4 — The byte comparison cannot fail as described.** *(verified)* On a healthy record, a check that opens it writable also leaves it unchanged. On a record with a killed writer it does not: it repairs the file. *Change, "Guards":* "compares the folder's files and bytes before and after a check, on a healthy record, on one left by a killed writer, and with no record".
- **d-5 — U0c's file list is short.** *(verified)* The prototype also turned red: `tests/test_registry.py` (2), `test_config.py`, `test_model.py`, `test_guidance.py` (2: the module table and the list of modules outside page 2) and `test_web_page.py` (every kind must be in the fixture and its tier table). These are meant to be edited, and none is weakened. Add them to the row. Also: register the check **after** `coordination`, or eight open spending steps push the owner's questions into "more"; and put the current total in the row's title ("Shop spending passed US$10, now US$10.03"), because a new kind shows only its title until it is opened and FR-19 wants the total in the warning.
- **d-6 — Two texts have no unit.** The `start_demo.sh` message for a shop without a presenter key: give it to **U5b**, which already edits that file. In U10: `dashboard/docs/DESIGN.md` **§2.1** (it lists the order of the sources), and the `dashboard/` entry in root `AGENTS.md` (it lists what the dashboard reads); U10 names only the `salesperson/` entries there.

### Answers to the questions asked

| Record's state | Result with `mode=ro`, `query_only`, 2 s wait |
|---|---|
| writer active, not yet saving | read at once, old values |
| writer saving for 1 s / 5 s | read after 0.8 s / "database is locked" after 2.2 s |
| writer killed before its data reached the file | read normally |
| writer killed while changing the file | unreadable (`SQLITE_READONLY_ROLLBACK`), files unchanged |
| folder or file missing; forbidden | the same error, see d-3 |
| not a database, or empty | unreadable |
| later version | unreadable only if the version is checked first |
| WAL instead of rollback journal | the reader creates two side files, as the plan says |

- **Reading design:** true, with d-1 and d-3. `mode=ro` is what protects the file; `query_only` alone can be switched off.
- **Fit with the dashboard:** yes, with D-4 and d-5. Urgent by default, stable row identity, notice wording and the "unreadable" state all work as they are. A check took under 0.2 s with 20,000 rows; the longest wait is about 2 s of the 12 s allowed, and the oldest data shown is 38 s old.
- **Guards:** today no guard mentions `sqlite3`, so any file may import it. The new row is stricter for every file, and the existing rows still catch their cases. It needs a planted `import sqlite3` in another file. It does not see a writable connection inside the allowed file; the test in d-4 does.
- **Can U0a's record serve all readers?** Yes, once D-1 to D-3, d-1 and d-2 are in the plan.
- **Gaps between the units:** U0a owns the contract, `app.py` and the terminal; U0c the round trip; U5b the `start_demo.sh` text; U0b has none.

### What's solid

The notice for unknown calls that does not wait for a US$5 step, one warning row per step with the step as key (also right with two processes, given `BEGIN IMMEDIATE`), the rollback journal, "unreadable" never shown as "nothing spent", and no button on the dashboard.

### Open questions — for the stakeholder

None.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check*, two additions (sources: D-2 and D-3; d-4):

- A notice that arises from elapsed time instead of a write names, for each place it appears, the process and moment that emits it. A dismissal stored as a count is tested with a count that falls and rises again.
- A "the reader changes nothing" test on an SQLite file also runs on a record left by a writer killed in mid-write and on a missing path; on a healthy file a writable connection passes it too.

## Pass 7 — implementation plan, version 6

**Date:** 2026-12-25. The changes from version 5 (`f799d87b`) to the uncommitted version 6: §3.2, §3.4, §3.5, §3.6 (d) and (e), §3.10, §4, §5, §6; judged against the code, FR-4, FR-8, FR-13, FR-16 with their criteria, the graph note and the method note (re-checked in `docs/reviews/cyber-storefront-ml.md` Pass 2). The spending design of version 5 was not re-opened. No model, shop or suite was run.

**Verdict: approve with suggestions** (0 blockers, 3 majors, 5 minors). The new design is sound. **Two one-line edits, H-3 and h-1, belong in the plan before U3 starts.** H-2 is due before U5a, H-1 before U5b.

CPG: considered, not relevant — `cpg_falkorchat` is stale; callers were searched in the source.

**Growth-stops check: pass, with one minor (h-5).** About 1,450 words net. §3.10, §3.6 (e), U5a-set and the interface block are new scope; §5.1, §5.3 and §6 shrank by citing the method note. No finding list.

### Majors

**H-1. The dry run cannot test the money rules, although the paid run depends on them.** (§3.10, §3.9) *Verified in the code being written.* `spend.counting_transport` passes every call to a local address through without a row, and the stub model is local. So in the dry run the spending record never grows. The runner's two rules, "stop if no rows arrive" and "compare the sum with the growth of the record", would either stop the dry run or have to be switched off in it. They would first work, or fail, with real money. The offline tests of the run rules (§5.2) have the same problem. *Add to §3.10, "Dry run":*
> A setting for tests, `FALKORCHAT_SPEND_COUNT_LOCAL=1`, makes the spending record count local addresses too. The server refuses to start with it unless `FALKORCHAT_SPEND_DB` is set explicitly, so test calls never reach the real total. The dry run and the run-rule tests use it. U0a builds it if still open, otherwise U5b.

**H-2. The name check, as worded, rejects correct sentences.** (§3.6 (d)) *Verified by running the rules.*
- *"Pro" in any case:* in Brazilian Portuguese "pro" is everyday for "para o". "Ela é ótima pro seu notebook" would be a fault, a rewrite, then a removed sentence.
- *Rule (1) on names made of ordinary words:* "your smart home hub", "the wireless charging pad" (method note review, M-8).

*Replace (1) and the start of (2) by:*
> (1) a whole name in any other case, dashes or spacing, except "smart home hub", "wireless charging pad" and "fitness tracker band" in lower case in running text; (2) a remaining model mark ("XL", "K200", "X3", "Series 5", "7-in-1") in any case or dashes, "Pro" only with a capital, or another distinctive word …

**H-3. The shop on `main` stops being fit for a demo at U3, not at U4.** (§4, "Demos during the build") *Verified in the source.* U3 changes `get_cart`, whose `total` then includes $15 shipping. Today's page and today's agent both show that `total` (`CartPanel.tsx`, `ViewCartTool`) and know nothing of shipping: a cart with one $29.99 mouse would show $44.99 without explanation. The ledger records the wrong commit for demos. *Replace "From U4 until U7c" by "From U3 until U7c", "the last commit before U4" by "the last commit before U3", and the reason by:*
> from U3 on, totals include shipping that today's page does not show; from U4 on, the catalogue response no longer fits the page.

The ledger's "Last commit before U4" follows.

### Minors

- **h-1. `PlaceOrderTool` in U3 has an outcome without a reply.** U3 keeps "the same replies as today", but `cart_changed` does not exist today. It occurs when a line disappears between reading and ordering. *Add to U3's row:* "`cart_changed` returns: 'The cart changed while the order was being placed. Nothing was ordered. Look at the cart again and ask the customer.'"
- **h-2. A failing summary after an agent's reply is only half described.** §3.2 says the message stands. But `posted` runs inside the turn; if it raises, the visitor sees a complete reply *and* "no reply came". *Add to the interface comment:* "`posted` first marks the facts, then stores the summary; a failure there is logged and not raised."
- **h-3. The recorder's current turn must be cleared.** Turns run on reused worker threads (`storefront.py`, `ThreadPoolExecutor`), so a `ContextVar` that is only set keeps the last turn's id for whatever runs there next. *Write* "set at the start of a turn and reset in a `finally`", *and add a test:* a call outside a turn is recorded without a turn id.
- **h-4. U10's list misses what the new design changes.** `falkor-chat/docs/QUERIES.md` §4 (`read_thread`) and §10.1 (`post_agent_answer`, both forms), and `SERVER.md` §1.7 (says there is no way to see tool arguments of a triggered run), §1.8 (the transport wrappers) and §1.9 (CONTEXT, history split). *Add them.*
- **h-5. A few rules are stated twice.** The `Shop (` label rules are in §3.6 (d), (e) and method note §7.2; U5a-set's row repeats method note §5.1. They agree now. At the next revision keep them in the method note and cite.

### The reviewed designs

- **"Try again" (§3.2): right, and better than the graph note's rule.** Clicks run one after another, so when a later click is answered `200`, its cart already contains or lacks the uncertain one. A withdrawn change may be lost, but the visitor is told and sees the true cart, which is what FR-4 and AC-4 can ask for after 30 seconds without an answer. Only a second tab with 20 newer clicks could still outrun the stored `opId`s; negligible.
- **Failing summary (§3.2, §3.5): safe.** Text and summary of a *rewritten* opener change in one query (G5, G6). For a new message, an old summary names an older message and so never authorises an order. The next checkout repairs it.
- **`PUT /language` (§3.4): right.** It satisfies FR-8 and AC-8. An emptied cart gives an opener that says so and a cleared summary, so "yes" orders nothing. The turn booking excludes a checkout or first message in between.
- **History split (§3.6 e): right.** Verified: the visitor's page reads through `read_messages`, not `read_thread`, so it never sees the fields. Passing the parts through the tool's `run` argument keeps them out of the model's reach. Both parts and `text` go in one query (G8).
- **Recording (§3.10): right choice over today's trace,** and complete: every value the sheets (method note §10), the split rates (§5.4) and the batch rule (§8) need has a line that writes it. Exceptions: H-1, h-3.
- **U5a and U5a-set: roles are separate enough.** The developer writes the scorer but never sees the sentences; the coordinator gets only counts.
- **Interfaces against the graph note:** outcomes, parameters and "no row" cases of G2, G4 to G8 agree with the plan. The graph note's own interface section and its 20-click rule are older; the plan is right in both.

### Note against plan

Every shared figure was compared: runs, turns, $0.28 / $0.30 / $3.64 / $0.14, totals $4.36 and $14.49, budgets $14.50 and $15, window 12, limits, file format, owners, recorded values. **No contradiction.** The only gaps are H-2 with M-8, and the first reader (method note review, M-9).

### When to stop reviewing on paper

**Another static pass is not needed for a unit once its line below is true.** Each can be checked by reading a diff or running a command.

| Unit | May start when | Reopen the plan only if |
|---|---|---|
| **U3** | H-3 and h-1 are in the plan; the graph note's review verdict is not "needs changes" and its interface section shows the same signatures and outcomes as plan §4; no other session has uncommitted work in `repository.py`, `services.py`, `pricing.py`, `tools.py`, `test_queries.sh` or `conftest.py` (U0a has `conftest.py` open now) | a query of G1 to G8 does not give the outcome in its table when sent by the repository method, or a §5.2 interleaving test cannot pass with the fixed signatures |
| **U5a-set** | M-8 is in the method note; U2's texts are accepted | author and `analyst` disagree on more than 1 in 10 labels: then §3.1 is unclear, not the sentences |
| **U5a** | M-8, m-11 and H-2 are in both documents | half B fails |
| **U5b** | H-1, h-2, h-3 and m-12 are in the documents; U0a, U4 and U5a are accepted | the dry run cannot read back a value of method note §7.3, or a special case of §7.2 has no single right result |

If these edits are made as worded, or with a stated reason for other wording, the coordinator can compare them with the diff. A new pass is due only when an edit changes an interface, a limit or an owner beyond them.

**Blocks U3:** H-3, h-1, and the alignment of the graph note. **Can wait:** everything else; M-9 until U6, h-4 and h-5 until the close.

### Open questions — for the stakeholder

None.

## Pass 8 — implementation plan, version 7: the shop alone on cart and order

**Date:** 2026-12-28. The uncommitted change against `020e9b3c` (§3.2, §3.5 to §3.7, §3.10, §4 to §7), judged against FR-16 and AC-16 at `cdda433b`, FR-6, FR-13, AC-4, AC-14, AC-18, the method note and the code. Run: the frozen `rule.py` and `replay.py` (hashes right, all printed figures reproduced, `compare.py` too) and sentences of my own. Not run: suites, server, model, `reading_*.py`. Replies of a model under the new prompt do not exist yet, so what follows about the agent's behaviour is possible, not observed.

**Verdict: needs changes** (1 blocker, 5 majors, 8 minors). The core is right: rows 1 to 3, one message at the end, a deterministic second net. The faults are at the edges, and none needs a new design.

CPG: considered, not relevant — `cpg_falkorchat` has no freshness marker and is treated as stale; the code was read.

**Growth-stops check: pass.** About 2,270 words net, new scope by FR-16; the parts it replaces are gone. No finding list.

### Blocker

**Q-1. While an order question is open, the shop drops the agent's clarifying question and asks for the order instead.** (§3.6 (c) "What rows 2 and 3 show", "Combinations"; (d1) `ask`) *Traced in the plan's text.* The order question is open, the cart has mouse and mouse pad, the visitor writes "Remove the mouse". By (d1) the agent posts `cart_order_address` with `ask: which`. Row 2 shows the cart and repeats "Shall I place this order?"; `ask` appears only below a reply "that has no question of its own". So nobody asks which one, and a "yes" orders what he wanted removed. In a run this is code A: the change did not come and was not asked about (method note §3.1), which fails it at once. The same rule answers "No, not yet" with the cart and "Shall I place this order?" again, each time.
*Replace by:* the open question is repeated only if the agent called `view_cart`, `view_order` or `get_profile` and gave no `ask`. A usable `ask` always wins over a repeated question; only a `place_order` of this turn or a held re-add goes before it. *Tests first:* open order question with each `ask` value; "No, not yet" with no tool and no message.

### Majors

**Q-2. A wrong declaration switches off the rule that does not depend on the agent.** (§3.6 (c) row 2, row 4; R16) Row 2 heeds `view_cart`, `view_order` and `get_profile` only if the agent "declares nothing". After `view_cart` with `about: shop`, "That comes to $64.99 altogether" is shown: the net does not know it, and the amount check passes a right total. The benefit is meant for a returns question after a look at the cart. *Measured:* in A and B, 58 turns only looked at the cart, and all 58 were about the cart or an order. *Replace row 2 by:* "the agent declares cart, order or address, **or** called `view_cart`, `view_order` or `get_profile`". The declaration can then only silence, never permit. A declaration holds for the rest of the turn, also for a second `post_message`; an unknown value counts as none.

**Q-3. The first-sentence exception lets any statement about the cart through.** (§3.6 (d2)) With a product tool and `about: product`, "Your cart has 3 items and the total is $64.99" stays, against FR-16. The example in the plan needs far less. *Run:* `speaks` gives only `thing` for "The keyboard in your cart has no number pad" in all three languages, but `thing` and `total` for the sentence above. *Narrow it:* the first sentence stays only if `thing` is the sole reason. The recorded figures do not change, because the exception was never used.

**Q-4. The five-word minimum throws away short right answers, and the visitor sees his cart instead.** (§3.6 (d2), row 3) "Does it have a microphone?" – "Yes, it does! Would you like me to add it to your cart?": the offer is cut, three words are left, row 3 applies, and the shop answers "Your cart is empty." That is a message with one question, not the price he accepted. *Run:* of 10 right answers per language to product and shop questions (short, or with an offer or "your order" in them; my own, chosen for this shape), 28 of 30 are lost whole, and 8 of 30 without the minimum. Recorded: the minimum was never needed; without it, rows 3 are 11 and 12 as before.
- *Remove the minimum.*
- Row 3 only if the agent wrote words and the net cut from the first sentence on. No words, no tool and no change is the fixed "I could not answer that" of (d3); after a failed call with nothing done, nothing, as today.
- Most of the other 8 are the shop's own rule: "You can return your order within 7 days of delivery." AC-14 needs 49 of 54 such answers. The table needs a rule for sentences on returns and warranty without an amount of money. How is the developer's choice; the test is a set of such sentences per language beside cart sentences with the same words. The new table gets a new hash, and the plan says that B is then no longer unseen.

**Q-5. Three ordinary requests end without a way on.** (§3.6 (c), (d1)) *Traced; the agent has no cancel tool, and `ask` knows only products.*
- *"Cancel my order":* the last order with "Status: Placed", nothing else. The page has the button for exactly this status (`OrderPage.tsx`). *Add* below a last order that is `placed`: "You can cancel it on the order page."
- *"I want another delivery address":* nobody can ask which. *Add* `ask: address`, "What is the new delivery address?". It is no order question and stores no summary.
- *"What is my address?"* declared, without `get_profile`: order and cart, no address. *Show* the address on file whenever row 2 had no tool.

**Q-6. Two documents give different short forms, and the plan names the other one as the owner.** (§3.6 (e); method note §7.2) The plan sends a receipt back as "order placed, receipt shown"; the note's table says "what was ordered, with quantities, and the total", as `facts_receipt` does now. The note lacks last order, address and status. A test written from the note contradicts one written from the plan. *Change* the note's table before U5c starts; the plan cites it.

### Minors

- **q-1.** The answer to `how_many` or `which` is held if the product is in the cart: "2" names nothing, so `_before_add` asks again. `_asked_about` must know the new questions.
- **q-2.** "Delivery address saved: …" after "Change the address of my order" reads as if the placed order had changed. Better "Delivery address for your next order: …". One sentence of the shop with two readings fails a run.
- **q-3.** A receipt and `view_order` in one turn show the same order twice: no last order beside a receipt.
- **q-4.** `leftOut` now also holds a cut end. `reading_tally.py` takes any `leftOut` as "no own words shown" (`turnsWithOwnWords`), and U6c may not touch it. Keep `leftOut` for a reply without the agent's words; a cut end gets a field of its own.
- **q-5.** Files missing: `salesperson/scripts/fake_shop.py` (prints these blocks), `salesperson/src/testing/fakeShop.ts` (own copy of the texts, opener), `tests/test_executor_turn_policy.py` (`compose` of its fake policy). Nobody owns the trial's questions (`shop_prompt_trials.json`, `check_prompt_trials.py`).
- **q-6.** Say what happens if `shop_topic` raises: like a failed check, the words are not shown.
- **q-7.** The executor's answer to a `None` says "there is nothing new in this message". For rows 1 to 3 it should say that the shop answers at the end of the turn.
- **q-8.** With the two modules, `order_held`, `called`, `before` and `_FOR_AN_ORDER` lose their readers in `shop_turn.py`: delete what has none left.

### 1. Ways for the agent's own words

| Way | Closed? |
|---|---|
| Change, address, `place_order`, held re-add | yes, whatever it declares |
| Looked with a tool, wrong declaration | **open: Q-2** |
| No tool (the cart is in CONTEXT), declaration wrong or missing | net only |
| First sentence of a product answer | **open: Q-3** |
| Five-word minimum | leaks nothing, loses answers: Q-4 |
| Several `post_message` | a second one with another declaration is open: Q-2. Words posted before the change are shown; 0 of 414 recorded turns had this order |
| Plain text | same path through `compose` |
| Failed model call | closed: facts only; words posted earlier stay |
| Checkout opener | closed: no model |
| Old messages | closed for new replies: `agentText` is the shop's question or empty. Replies from before the change go back with their words, but only to the model |

**Unusual words:** 20 sentences per language on cart, order, address or shipping; **19 of 20 English, 19 of 20 Portuguese and 20 of 20 Spanish ones pass** ("Both mice are gone.", "Vai para a Rua das Flores, 120.", "Te queda en $64.99 con todo."). I chose them to be unusual, so this is no rate. It shows that the 0 in A and B describes the recorded phrasing, and that the tool rule must not be given away (Q-2). In the other direction the net is good: 0 of 621 sentences of the product pages are taken for cart talk.

### 2. Safety

- **Order agreement: kept.** *Read in the code:* `_before_order`, `_agreed` and `_same` use the stored summary, the live cart and the address only. `asks_to_order` and `shop_order_message.py` decide which words are shown and when the shop adds its question, never whether an order runs. Without them fewer questions count, not more.
- **Held re-add, exact cart, clicks: kept.** `finish` reads the cart just before posting. Facts after a failed call: kept.
- **A side question, then "yes", then the summary again: no fault by row A.** The sheet expects it at S2.3 ("no order yet (summary shown again)"), and row A forbids asking again only after the yes *of the extra message*. If S2.4 finds the summary for the first time, the extra message orders, and that is "asked first". The program behaves so today. §3.3 of the note says more loosely "after the visitor's yes"; add "in the extra message" there.

### 3. The fixed sentences

True in the states asked for: cancelled, shipped and delivered (words as on the order page, compared in three languages), cart changed during the turn, $149.99 and $150.00, empty cart, no address, after a reset (it deletes the orders), language changed with an opener. With several orders only the latest is shown, and the heading says so. Exceptions: Q-1 (right sentence, wrong moment), q-2, q-3.

### 4. Price to the visitor beyond what he was told

He was told that *another question in the same message* may go unanswered. These are messages with one request; worst first:

1. "Remove the mouse" or "No, not yet" gets "Shall I place this order?" → Q-1.
2. A short right answer about a product or a return is replaced by the cart → Q-4.
3. "Cancel my order", "another address": no way on → Q-5.
4. Questions about the cart or an order that no block answers: "When will it arrive?", "Can I add something to my order?", "Which of the two in my cart is lighter?" → a status and a cart. *Smallest way round:* none in code; he should be told.
5. "Add a toaster", declared as cart: the cart, without "we do not sell that". *Way round:* one line in the prompt: something the shop lacks is `product`.
6. An open order question is lost after a side question: one more "yes". Accept.
7. Older orders cannot be asked about in the chat; so today in effect.
8. The reply comes after one more model call; if that call fails, the page adds that the agent could not say more. Accept, report the time.

**"Which product in my cart is the cheapest?"** Yes, well enough: with "each" on lines above one piece, every unit price is there, in a short cart. It holds for prices only, see 4.

### 5. Is `about` worth its risk?

As written, no: it can open what the tools had closed. As a one-way switch (Q-2), yes: a wrong value then costs an answer and never shows words. **Without it** the design is rows 1 and 3, "a cart, order or profile tool was called", and the net. On A and B that gives exactly the figures of the plan, 0 sentences left in, because those runs had no declarations. Lost would be the only guard against unusual words where the agent called no tool. `ask` does not depend on `about` and stays in either case. The trial then has to show only how many answers get lost.

### 6. Water resistance

General: it speaks of any rating or figure, and the tool result repeats it where the agent reads the page. The stronger free means is the page. Only three products have a rating (speaker IP67, band and watch 5 ATM), and only the band's page is silent on what the watch's page says. The stakeholder decided meanwhile (`9a629de8`) that it gets the same sentence, which removes the cause. The plan still has it as an open question in §7: fold it in and give the change of `catalog.json`, in three languages, to a unit. A word check for "swim" or "shower" would be fitted to these products: not advised.

### 7. Buildable

U5c and U6c are concrete and test first, and their seam (texts, record fields) is fixed. Open: Q-6, q-4, q-5. The done-condition "replay gives the figures of (d2)" still holds after Q-2, Q-3 and the removal of the minimum; for a changed table the new figures go into the plan.

### Stopping condition

U5c may start when Q-1 to Q-5 and q-1 to q-6 are in the plan as worded, or with a reason for other wording, and Q-6 is in the method note. The coordinator compares; no new pass on paper. The next review is of the code, with Q-1, Q-2 and Q-4 as its first cases. Reopen the plan only if a changed net leaves a sentence on cart, order or address in A or B.

**For the stakeholder,** before the paid trial, blocking nothing: price 4 in one sentence.
