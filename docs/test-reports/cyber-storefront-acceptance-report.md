# Cyber storefront: acceptance of the finished shop

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

**Verdict on the free part: no blocking defect.** Everything a visitor can do on the pages works in all three languages, on a PC screen and on a phone screen. One defect of medium severity is open: a new visitor who writes at once may be told that the salesperson is still answering, which is untrue, and has to send again (D5). D2 and D3 are open and small; D1 and D4 are fixed. With 50 visitors at once the shop kept answering and mixed nobody up. Not decided yet: how Claude Haiku answers, how long it takes with 50 visitors, the look compared with the demo, and the removal of the demo.

Run on commit `9439584c` on 2026-12-31, after a first full run on `ed28e669` on 2026-12-30: page built and server started from the same clone, real database (`ws:u8-two`, before that `ws:u8-main`), Chromium. Only the model was a stand-in, a script that calls the shop's tools as told; no paid call was made. So the replies about cart, order and address are the shop's real ones, and nothing here says how well Haiku talks. Plan: `docs/test-plans/cyber-storefront.md` §9.

**Which commit a result holds for.** `9439584c`: everything below but the two exceptions; the visitor's whole way with order, "Cancel order" and reset was repeated in English and Spanish at 1440x900 and in Portuguese at 390x844, the pages and `live-shop.spec.ts` in full. `ed28e669` only: the 50 visitors, and the whole way in the other three combinations of language and size. The photos and their list did not change between the two. A later change of the program or the page needs the parts it touches again.

CPG: considered, not relevant — the shop was tested from outside.

## Results by criterion

"6 runs" means three languages at 1440x900 and 390x844 each.

| AC | Result | What was seen | Open |
|---|---|---|---|
| AC-1 | pass, its first half | filters, sorting by price, four featured products, related products, both badges, 6 runs | the stakeholder's judgement (U9) |
| AC-2 | pass | database, catalogue response and page agree on all 15 products | — |
| AC-3 | pass, but D5 | question and answer on all six pages, conversation kept, 6 runs; with a silent model the notes came after about 15 and 45 s (at most 47.6 s), a change made before stood once, the next message was answered, 3 languages. "Send" opens only when the answer is on the page; Enter before that gives a note, keeps the text and sends nothing later; a turn that fails then shows its end instead of that note | with Haiku (TP-208) |
| AC-4 | pass, for the shop | clicks and chat change one cart; a click while the agent answers is neither lost nor doubled | the agent (U6) |
| AC-5 | pass | tagline, description and 5 specifications on 15 pages, 6 runs. The Fitness Tracker Band's page says in each language that it can go in the pool | — |
| AC-6 | not tested | — | U6 |
| AC-7 | pass | all pages without a name and without a request for visitor data; the waiting click is completed after the name, also after a lost connection | — |
| AC-8 | pass | no English left on any page, in the name dialog or in the errors tried; Spanish, Portuguese, first message: fixed until the reset | Portuguese answer by Haiku (TP-208) |
| AC-9 | pass | see "Cancelling an order" below; shipped, delivered, own reset without a reload, roster, wrong key, "Reset everyone" with three visitors back on the front page | — |
| AC-10 | pass | every page and the presenter page | — |
| AC-11 | pass | 15 photos looked at, each of its kind, 1500 x 1000, each with source and licence. The laptop stand is an upright holder, while its text describes a folding one that lifts the laptop; brand names are readable on several | the stakeholder may want to look (U9) |
| AC-12 | pass | no sideways scrolling, no stretched photo on 10 addresses, 6 runs | — |
| AC-13 | pass | the agent speaks first, in the page's language, which can still be changed; the order holds the same products. A click after the summary, then "yes": not ordered, the new total is shown and asked about. A clear no: see "Saying no" below | with Haiku (TP-208); an unanswered "which one?" before the checkout was not tried |
| AC-14 | pass, for the shop | cart page, chat, receipt and order page show one total: $15 shipping below $150, free above | returns and warranty answers (U6) |
| AC-15 | pass, for the shop | see "50 visitors at once" below | waiting times with Haiku (TP-209) |
| AC-16 | pass, for the shop | replies about cart, order and address hold only the shop's text | the agent (U6) |
| AC-17 | at the close | — | U10 |
| AC-18 | not tested | — | U6 |
| AC-19 | not tested | — | U6 |
| AC-20 | warnings shown earlier | `docs/test-reports/cyber-storefront-warnings-report.md` | comparison with the Console, by the owner (TP-207) |

**Cancelling an order,** 6 runs: the question names the order's number and total. "No", Escape and leaving the page change nothing. On the PC "Yes" was given with the keyboard, on the phone by tapping. With the question open for an order that was no longer the newest, "Yes" cancelled nothing and the page said "A newer order had already been placed, so nothing was changed."

**Saying no,** 3 languages: checkout, then "No, not yet.", with the stand-in model calling for the order all the same. No order was placed, the cart stayed and was shown, and nothing was asked, with and without a saved address. A later "Place my order." asked again and the yes ordered, once. "No problem, go ahead." is not taken for a no.

**Sentences of the agent:** "The shop does not sell toasters, so I can't add one to your cart." is shown as its first half, and an answer on returning "my order" is shown whole, 3 languages.

**50 visitors at once** (on `ed28e669`), two runs one after the other, 3 s for each call of the stand-in model, 16 answers at a time:

| | Browse, click, chat, check out, order (`visitors.py`) | Chat, 5 messages each (`load_demo.py`) |
|---|---|---|
| Messages answered | 150 of 150 | 250 of 250 |
| Wait for an answer: middle, 95%, longest | 28.0 s, 34.2 s, 37.4 s | 18.6 s, 22.7 s, 24.9 s |
| of it the answer itself, middle (the rest is the queue) | 9.4 s, 3 model calls | 6.2 s, 2 model calls |
| Reading the state: middle, 95%, longest | 31, 141, 606 ms (2,086) | 35, 124, 232 ms (2,288) |
| Click in the cart | 162, 396, 472 ms (250) | none |
| Catalogue | 39, 288, 332 ms (200) | 37, 77, 79 ms (50) |
| Photo | 395, 507, 593 ms (150) | none |
| Sending a message | 60, 252, 425 ms (150) | joining and sending: 61, 628, 665 ms (300) |
| Joining; checkout | 253, 342, 361 ms (50); 66, 300, 360 ms (50) | see above |
| `429` | none | none |
| Other refusals, errors, failed answers | none | none |
| Crossed data | none: every cart, message list and order was exactly the visitor's own; 50 orders with 50 numbers | none, by name |

"Reset everyone" with the 50 still there took 1.0 s. As a control, two visitors were given one credential: `visitors.py` reported it. The computer was busy with other work: 4 processors 97% in use on average, load 9 to 12, so an idle one should be faster. The waits say how the queue behaves, not how long Haiku takes: they follow the 3 s per call set for the test. No provider was called, so its own `429`s could not appear.

## Defects

| ID | Severity | Criterion | What happens | Steps |
|---|---|---|---|---|
| D5 | medium | AC-3 | A new visitor opens the chat, gives a name, writes and presses Enter or "Send" within about 2 s: the message is not sent, and the page says "Your message was not sent, because the salesperson was still answering. Send it after the answer." Nobody was answering, and no answer will come. The text stays, and "Send" opens within 1.9 s, but the note stands until the visitor types or sends again. 16 of 40 new visitors who sent within 1.5 s of the chat's opening; none of 8 after 2.5 s, none of 24 who had already put something in the cart. Two of the 30 tests of `live-shop.spec.ts` fail by it now and then. New since the fix of D1: the page takes "messages not read again since the shop's state is known" for "still answering" (`handleSend` in `chat/Chat.tsx`; read from the code) | front page, "Chat", name, Enter, "Hello", Enter, all within 2 s; a few tries |
| D1 | fixed in `9439584c` | AC-3 | Enter in the first moment after the chat opens did nothing and said nothing. Now a note says that the chat was not ready, nothing is sent later by itself, and a second Enter sends once (6 of 6 with a slowed connection; the old page, as control, gave no note) | — |
| D2 | low, test tool | AC-15 | `salesperson/scripts/load_demo.py` clicks nothing and looks for mixed-up visitors only by name; `docs/plans/cyber-storefront.md` §5.2 expects clicks. `visitors.py`, used for TP-206, does both but is not in the repository | read `run_participant` |
| D3 | low | AC-14 | An order lists its products in another order than the cart did; amounts are right | 27-inch 4K Monitor, then Laptop Stand Aluminum; order; receipt and order page may begin with the stand |
| D4 | fixed in `9439584c` | AC-12 | In Spanish the tile "Almacenamiento" was too narrow for its count. At 1440, 1280 and 390 px every count now stands inside its tile, 3 languages | — |

## Items

| Item | Result | Evidence |
|---|---|---|
| TP-201 | pass | `walk.log`, `graph.json` |
| TP-202 | pass | `flow-*.log`, `free.json`, `stale.json`, `presenter.json` |
| TP-203 | pass, free part | `walk.log` (lines "same as English"), `errors.json` |
| TP-204 | pass | `shots/photos.png` |
| TP-205 | pass | `silent.log` |
| TP-206 | pass | `load-visitors-2108.json`, `load-demo-2108.json`, `load-crossed.json`, `load-vmstat.log`; scripts `load/run.sh`, `load/visitors.py` |
| Saying no, sentences of the agent | pass | `refuse.log`, `refuse-es.log` |
| Repair of D1 and D4 | pass, D5 found | `enter.log`, `enter2.json`, `newcomer-b.log`, `newcomer-c.log` |
| `tests/e2e/live-shop.spec.ts` | 28 of 30 on the real server; both failures are D5 | `pw-live.log` |
| TP-207 to TP-210 | open | — |

The logs are in `run2/`, the screenshots in `shots2/`, the scripts in `two/`; those of the first run, with the load test and the photos, in `run/` and `shots/`. All under `/home/mauricio/.local/state/graphmind-ai-lab/cyber-storefront-build/scratch/u8/`. The one "FAIL" in `walk.log` is the spotlight photo, cut to a square with the camera whole.

## Not covered

- Real phones, Safari, Firefox and screen readers: only Chromium, with a simulated phone.
- Errors of the server itself on the pages, beyond a busy agent, a lost connection and a newer order: the units' own tests have them.

## Still to do, and its cost

| Item | Messages | Estimated cost |
|---|---|---|
| TP-208, the page with Haiku | 43 | US$0.08 |
| TP-209, 50 visitors with Haiku | 101 | US$0.18 |
| together | 144 | US$0.25, stop at US$0.40 |

The approval is US$0.50. A second full agent test for U8 would cost about US$2.27 and does not fit; as long as the program stays the same, U6 counts for the finished shop.
