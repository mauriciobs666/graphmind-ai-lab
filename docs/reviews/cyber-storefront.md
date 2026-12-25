# Review — cyber storefront requirements

> **Status:** active · **Owner:** `analyst` · **Tracks:** — · **Reviews:** `docs/requirements/cyber-storefront.md` · **Item:** `GAL-F0081`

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
