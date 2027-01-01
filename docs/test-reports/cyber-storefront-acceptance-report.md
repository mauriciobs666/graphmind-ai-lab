# Cyber storefront: acceptance of the finished shop

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

**Verdict on the free part: no blocking defect.** Everything a visitor can do on the pages works in all three languages, on a PC screen and on a phone screen. Two small defects are open (D2, D3); D1, D4 and D5 are fixed. With 50 visitors at once the shop kept answering and mixed nobody up. Not decided yet: how Claude Haiku answers, how long it takes with 50 visitors, the look compared with the demo, and the removal of the demo.

Run on commit `0d0ec3af` on 2027-01-01 for all that the program's last change touches; the rest on earlier commits of 2026-12-30 and 31, see below: page and server of the same source, real database (`ws:u8-four`, before that `u8-three`, `u8-two` and `u8-main`), Chromium. Only the model was a stand-in, a script that calls the shop's tools as told; no paid call was made. So the replies about cart, order and address are the shop's real ones, and nothing here says how well Haiku talks. Plan: `docs/test-plans/cyber-storefront.md` §9.

**Which commit a result comes from.** All of them hold for `0d0ec3af`.

| Run on | Results | Why they hold for `0d0ec3af` |
|---|---|---|
| `0d0ec3af` | "ask first", a yes to an offer, the shop's questions, saying no, sentences of the agent, the whole way with order, "Cancel order" and reset (English and Spanish at 1440x900, Portuguese at 390x844), totals above $150, a click after the summary, errors and lost connections, `live-shop.spec.ts`, 50 visitors | — |
| `994ea265` | the whole way in the other three combinations | the page did not change since, and the program's change was tried in all six by the other chats |
| `9c8bcb85` | "Send" and Enter in the chat (D1, D5), the notes at 15 and 45 s | on the page only the list of the shop's sentences (`shopFacts.ts`) changed since; the server's waiting times did not |
| `9439584c` | every page in three languages and two sizes, the presenter page, D4 | no page, style, text, photo or catalogue file changed since |
| `ed28e669` | photos looked at, database against catalogue | neither changed since |

A later change of the program or the page needs the parts it touches again.

CPG: considered, not relevant — the shop was tested from outside.

## Results by criterion

"6 runs" means three languages at 1440x900 and 390x844 each.

| AC | Result | What was seen | Open |
|---|---|---|---|
| AC-1 | pass, its first half | filters, sorting by price, four featured products, related products, both badges, 6 runs | the stakeholder's judgement (U9) |
| AC-2 | pass | database, catalogue response and page agree on all 15 products | — |
| AC-3 | pass | question and answer on all six pages, conversation kept, 6 runs; with a silent model the notes came after about 15 and 45 s (at most 47.6 s), a change made before stood once, the next message was answered, 3 languages. "Send" opens only when the answer is on the page; Enter before that gives a note, keeps the text and sends nothing later; a turn that fails then shows its end instead of that note | with Haiku (TP-208) |
| AC-4 | pass, for the shop | clicks and chat change one cart; a click while the agent answers is neither lost nor doubled | the agent (U6) |
| AC-5 | pass | tagline, description and 5 specifications on 15 pages, 6 runs. The Fitness Tracker Band's page says in each language that it can go in the pool | — |
| AC-6 | not tested | — | U6 |
| AC-7 | pass | all pages without a name and without a request for visitor data; the waiting click is completed after the name, also after a lost connection | — |
| AC-8 | pass | no English left on any page, in the name dialog or in the errors tried; Spanish, Portuguese, first message: fixed until the reset | Portuguese answer by Haiku (TP-208) |
| AC-9 | pass | see "Cancelling an order" below; shipped, delivered, own reset without a reload, roster, wrong key, "Reset everyone" with three visitors back on the front page | — |
| AC-10 | pass | every page and the presenter page | — |
| AC-11 | pass | 15 photos looked at, each of its kind, 1500 x 1000, each with source and licence. The laptop stand is an upright holder, while its text describes a folding one that lifts the laptop; brand names are readable on several | the stakeholder may want to look (U9) |
| AC-12 | pass | no sideways scrolling, no stretched photo on 10 addresses, 6 runs | — |
| AC-13 | pass, for the shop | the agent speaks first, in the page's language, which can still be changed; the order holds the same products. A click after the summary, then "yes": not ordered, the new total is shown and asked about. A clear no: see "Saying no" below. With the shop's "which one?" unanswered, the order is held once, see "Ask first" below | with Haiku (TP-208) |
| AC-14 | pass, for the shop | cart page, chat, receipt and order page show one total: $15 shipping below $150, free above | returns and warranty answers (U6) |
| AC-15 | pass, for the shop | see "50 visitors at once" below | waiting times with Haiku (TP-209) |
| AC-16 | pass, for the shop | replies about cart, order and address hold only the shop's text | the agent (U6) |
| AC-17 | at the close | — | U10 |
| AC-18 | not tested | — | U6 |
| AC-19 | not tested | — | U6 |
| AC-20 | warnings shown earlier | `docs/test-reports/cyber-storefront-warnings-report.md` | comparison with the Console, by the owner (TP-207) |

**Cancelling an order,** 6 runs: the question names the order's number and total. "No", Escape and leaving the page change nothing. On the PC "Yes" was given with the keyboard, on the phone by tapping. With the question open for an order that was no longer the newest, "Yes" cancelled nothing and the page said "A newer order had already been placed, so nothing was changed."

**The shop's question about adding,** 6 runs of 25 messages with the page's text compared word for word and the amounts worked out by hand:

| Case | The shop asks (English) | Then |
|---|---|---|
| one product | Shall I add 1 × Wireless Charging Pad to your cart? | yes: added |
| two | Shall I add 2 × Smart Home Hub and 1 × Laptop Stand Aluminum to your cart? | no: cart unchanged, not asked again |
| three, with 2, 1 and 3 | all three with their numbers | "Rather one of each.": asked again with 1, 1 and 1; yes: added |
| one in the cart already | You already have 1 × Wireless Charging Pad. Add 2 more? | yes: 3 in the cart |
| one in the cart, one new | You already have 3 × …. Shall I add 1 more × … and 2 × Wireless Mouse Pro to your cart? | yes: both added |
| the agent gives no number, or 1 where the visitor wrote 4 | goes back to the agent once, unseen by the visitor; then asked with the right number | no: cart unchanged |
| the visitor wrote "My friend has 5 …. I want just one.", the agent says 1 twice | asked with 1 | no: cart unchanged |
| the agent gives no right number twice (none, 0, "2", 1.5) | …: how many would you like? For two products: … and …: how many of each would you like? | "3", "2 and 1": added |
| the agent adds a product of the cart without asking | You already have 1 × USB-C Hub 7-in-1. Add 1 more? | yes: added |

Nothing was added before the answer, and each message got one reply. Products with prices, the agent's words and the shop's question stand in paragraphs of their own. The cart of 9 products and 17 items was then ordered for $789.83, free shipping.

**Ask first,** 6 runs, two products in the cart, an address on file, and a stand-in model that calls for the order at every yes:

| The visitor | Seen |
|---|---|
| "Take one of them out.", checkout, "Yes, please do it." | asked which; then held: the same question again, no order, cart unchanged |
| then checkout and the same yes | ordered with both, $64.98 |
| the same, with the page reloaded after the question and again before the yes, and the server restarted after the checkout | held all the same |
| names the product after the hold, checkout, yes | it is taken out; ordered, $34.99 |
| "Leave it, just order." | ordered at once, both |
| takes it out by a click, checkout, yes | ordered, $34.99 |
| takes one out by a click while the yes is being answered, before or after the agent calls for the order | no order; the new cart is shown and asked about; yes: ordered, $44.99 |
| "No, not yet." | no order, cart, no question; a later "Place my order." shows the cart and asks |

The reply that holds the order is only "Do you mean Wireless Mouse Pro or Gaming Mouse Pad XL?". It does not say that this is about taking out, or that nothing was ordered yet.

**A yes to the shop's offer,** 6 runs:

| The agent, after the yes | Seen |
|---|---|
| offers the same again, one product, or two after "Yes, both." | goes back to the agent unseen; added once with the right numbers, not asked again |
| insists on the offer | asked again, nothing added; the next yes, after a restart of the server, adds it once |
| adds a product and offers it in the same turn | not offered; with another product, only that one is |
| adds 1 where the visitor wrote 2, and offers 1 more | "You already have 1 × Portable SSD 1TB. Add 1 more?" |

**Saying no,** 3 languages: checkout, then "No, not yet.", with the stand-in model calling for the order all the same. No order was placed, the cart stayed and was shown, and nothing was asked, with and without a saved address. A later "Place my order." asked again and the yes ordered, once. "No problem, go ahead." is not taken for a no.

**Sentences of the agent:** "The shop does not sell toasters, so I can't add one to your cart." is shown as its first half, and an answer on returning "my order" is shown whole, 3 languages.

**50 visitors at once,** two runs one after the other, 3 s for each call of the stand-in model, 16 answers at a time:

| | Browse, click, chat, check out, order (`visitors.py`) | before, on `ed28e669` | Chat, 5 messages each (`load_demo.py`) | before, on `ed28e669` |
|---|---|---|---|---|
| Messages answered | 150 of 150 | 150 of 150 | 250 of 250 | 250 of 250 |
| Wait for an answer: middle, 95%, longest | 26.5, 34.8, 36.4 s | 28.0, 34.2, 37.4 s | 18.2, 24.4, 26.6 s | 18.6, 22.7, 24.9 s |
| of it the answer itself, middle (the rest is the queue) | 9.1 s, 3 model calls | 9.3 s | 6.1 s, 2 model calls | 6.2 s |
| Reading the state: middle, 95%, longest | 15, 26, 75 ms | 31, 141, 606 ms | 20, 85, 166 ms | 35, 124, 232 ms |
| Click in the cart | 13, 35, 53 ms | 162, 396, 472 ms | none | none |
| Catalogue | 10, 23, 34 ms | 39, 288, 332 ms | 14, 27, 36 ms | 37, 77, 79 ms |
| Photo | 6, 32, 43 ms | 395, 507, 593 ms | none | none |
| Sending a message (`load_demo.py`: also joining) | 14, 32, 47 ms | 60, 252, 425 ms | 33, 329, 354 ms | 61, 628, 665 ms |
| Joining | 7, 20, 28 ms | 253, 342, 361 ms | see above | see above |
| Checkout | 29, 54, 65 ms | 66, 300, 360 ms | none | none |
| `429`, other refusals, errors, failed answers | none | none | none | none |
| Crossed data | none: every cart, message list and order was exactly the visitor's own; 50 orders with 50 numbers | none | none, by name | none |

AC-15 asks that the shop keeps responding and that nobody sees another's data; it sets no number for the times. Nothing failed, and the longest wait stayed below the 45 s after which the shop gives up on a silent model. "Reset everyone" with the 50 still there took 0.6 s (before: 1.0 s). The shorter times come from the computer, not from the shop: it was 29% busy on average now and 97% then. The waits hardly differ, because the 3 s per call and the 16 places decide them; they say how the queue behaves, not how long Haiku takes. As a control on `ed28e669`, two visitors were given one credential: `visitors.py` reported it. No provider was called, so its own `429`s could not appear.

## Defects

| ID | Severity | Criterion | What happens | Steps |
|---|---|---|---|---|
| D5 | fixed in `9c8bcb85` | AC-3 | A new visitor who sent a first message within about 2 s of the chat's opening was told that the salesperson was still answering, and had to send again (16 of 40 on `9439584c`). Now 40 of 40, Enter 0 to 1.5 s after the opening, were sent at once and once. With the messages slowed by 0.7 s, 16 of 16 got the note that the chat was not ready, and a second Enter sent once. A page reloaded in the middle of a turn still says "still answering", rightly | — |
| D1 | fixed in `9439584c` | AC-3 | Enter in the first moment after the chat opens did nothing and said nothing. Now a note says that the chat was not ready, nothing is sent later by itself, and a second Enter sends once (6 of 6 with a slowed connection; the old page, as control, gave no note) | — |
| D2 | low, test tool | AC-15 | `salesperson/scripts/load_demo.py` clicks nothing and looks for mixed-up visitors only by name; `docs/plans/cyber-storefront.md` §5.2 expects clicks. `visitors.py`, used for TP-206, does both but is not in the repository | read `run_participant` |
| D3 | low | AC-14 | An order lists its products in another order than the cart did; amounts are right | 27-inch 4K Monitor, then Laptop Stand Aluminum; order; receipt and order page may begin with the stand |
| D4 | fixed in `9439584c` | AC-12 | In Spanish the tile "Almacenamiento" was too narrow for its count. At 1440, 1280 and 390 px every count now stands inside its tile, 3 languages | — |

## Items

| Item | Result | Evidence |
|---|---|---|
| TP-201 | pass | `run2/walk.log`, `run/graph.json` |
| TP-202 | pass | in `run5/`: `w-*.log` (ask first, a yes to an offer), `q-*.log`, `flow-*.log`, `free.log`, `stale.log`; `run4/flow-*.log`; `run2/presenter.json` |
| TP-203 | pass, free part | `run2/walk.log` (lines "same as English"), `run5/errors.log` |
| TP-204 | pass | `shots/photos.png` |
| TP-205 | pass | `run3/silent.log` |
| TP-206 | pass | in `run5/`: `load-visitors-0113.json`, `load-demo-0113.json`, `load-vmstat.log`; before: `run/load-*-2108.json`, `run/load-crossed.json`; scripts `load/run5.sh`, `load/visitors.py` |
| Saying no, sentences of the agent | pass | `run5/refuse.log` |
| Repair of D1, D4 and D5 | pass | `tiles.mjs`; in `run3/`: `d5-a.log`, `d5-b.log`, `d5slow.log`, `enter.log`, `enter2.log`, `silent.log`, `reload.log` |
| `tests/e2e/live-shop.spec.ts` | 30 of 30 on the real server | `run5/pw-live.log` |
| TP-207 to TP-210 | open | — |

The logs are in `run5/` (`0d0ec3af`), `run4/` (`994ea265`), `run3/` (`9c8bcb85`), `run2/` (`9439584c`) and `run/` (`ed28e669`), the screenshots in `shots5/`, `shots4/`, `shots2/` and `shots/`, the scripts in `two/`. All under `/home/mauricio/.local/state/graphmind-ai-lab/cyber-storefront-build/scratch/u8/`. The three "FAIL" in `reload.log` are the script's own: it counted the messages without the greeting. The one "FAIL" in `walk.log` is the spotlight photo, cut to a square with the camera whole.

## Not covered

- A restart of the server in the middle of an answer, and a wish to take something out in words that the program does not know (a known limit, `docs/plans/cyber-storefront.md` §3.2).
- Real phones, Safari, Firefox and screen readers: only Chromium, with a simulated phone.
- Errors of the server itself on the pages, beyond a busy agent, a lost connection and a newer order: the units' own tests have them.

## Still to do, and its cost

| Item | Messages | Estimated cost |
|---|---|---|
| TP-208, the page with Haiku | 43 | US$0.08 |
| TP-209, 50 visitors with Haiku | 101 | US$0.18 |
| together | 144 | US$0.25, stop at US$0.40 |

The approval is US$0.50. A second full agent test for U8 would cost about US$2.27 and does not fit; as long as the program stays the same, U6 counts for the finished shop.
