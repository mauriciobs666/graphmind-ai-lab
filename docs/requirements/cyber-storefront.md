# Cyber storefront — Feature Requirements
> **Status:** archived · **Owner:** `tico` · **Tracks:** — · **Last updated:** 2027-01-01 · **Item:** `GAL-F0081`

## Intent
The stakeholder likes the design of the cyber shop demo (`cyber-shop-demo/`, `docs/requirements/cyber-shop-demo.md`) and wants the salesperson shop to become a storefront with that design.

## Problem & current state
`/shop` (`salesperson/`) opens on a chat with the salesperson agent. The catalogue is a panel over the chat, two columns wide at any screen size; it looks good on a phone but not on a PC. It has no front page, product pages, filters or sorting. Visitors enter a display name before they see anything, including the catalogue. The cart changes only through the chat, and only the agent can place an order. After a visitor's own reset, the shop asks for a language again and "Continue" does nothing until the page is reloaded.

The agent sells 15 electronics products, each with a name, a category and a price; 14 have a photo, but these are random stock pictures that do not show the product (the headphones are a wheat field). The demo's taglines, descriptions, specifications and badges have no equivalent in that data. The demo is in English only; `/shop` is offered in English, Brazilian Portuguese and Spanish.

## User stories
- As a shop visitor, I want to browse the agent's products in an attractive storefront, so that it feels like a modern, real store.
- As a shop visitor, I want the salesperson agent at hand while I browse, so that I can ask for help and buy.

## Functional requirements
- **FR-1** — The shop has a front page, a product list and a page for each product, with the visual design of the cyber shop demo. It includes the demo's category filters, sorting, featured products, related products and badges such as "Best seller" and "New", which are invented sample content. Text about products the shop does not sell is adapted.
- **FR-2** — The storefront shows the products the salesperson agent sells, with the same names, categories and prices the agent uses; category names may be translated (FR-8).
- **FR-3** — The chat with the salesperson agent is available alongside the storefront, and the conversation continues when the visitor moves between pages. When the agent's model does not answer, the chat says after 15 seconds that this takes longer than usual, gives up after 45 seconds and tells the visitor to write again; it says that no answer came only when that is true.
- **FR-4** — A visitor can add a product to the cart, change its quantity and remove it by clicking, as well as by asking the agent. Both act on the same cart, and no change is lost or applied twice when both are used. The cart, the order view and the agent show the same total.
- **FR-5** — Every product has a written tagline, description and specifications, shown on its page. The text is invented sample content that fits the product.
- **FR-6** — The agent knows each product's tagline, description, specifications and badge, and its answers agree with the product's page. When asked for a detail the page does not give, it says it does not know.
- **FR-7** — A visitor can browse the front page, product list and product pages without entering a name. The shop asks for a display name when the visitor first adds a product or opens the chat; before that, the cart, order and profile views open and show that they are empty. This replaces joining before seeing anything (`docs/requirements/salesperson-ui.md`, FR-1); entering a name is still the only step, with no account or password.
- **FR-8** — The storefront, including the product taglines, descriptions and specifications, is available in English, Brazilian Portuguese and Spanish. Category names are translated; product names stay in English. A language menu is at the top of every storefront page; a new visitor starts in English. The menu works until the visitor sends the agent a first message; from then on the pages and the agent both stay in that language until the visitor resets.
- **FR-9** — The order view, the profile view, the visitor's own reset and the presenter page keep the functions they have today, including cancelling an order and the demo controls that mark it shipped and delivered. The "Cancel order" button asks for confirmation first. After a reset the visitor can carry on without reloading the page. The visitor-facing ones take the new design; the presenter page keeps its current look apart from the shop's name.
- **FR-10** — The shop is named "Synthwire", on the presenter page too.
- **FR-11** — Every product has a photo that shows that kind of product, replacing today's pictures. Photos are free to reuse, with their sources listed.
- **FR-12** — The storefront is designed for PC screens and stays usable on a phone, and images are not stretched or badly cropped on either.
- **FR-13** — The cart's checkout button opens the chat, where the agent speaks first about the visitor's cart, confirms the delivery address and places the order. Orders are placed only through the agent.
- **FR-14** — The shop offers free shipping on orders whose products total $150 or more before shipping, as in the demo, a $15 shipping charge below that, returns within 7 days of delivery and a 2-year warranty. The charge is part of the total, and the agent knows these rules.
- **FR-15** — The shop is for invited demo audiences of up to about 50 people at once, with no real customer data. No visitor sees another's cart, conversation or orders.
- **FR-16** — The agent gives product names exactly as the shop shows them. A reply about the visitor's cart or an order is written by the shop alone, with no words of the agent's own; anything else asked in the same message may go unanswered. When the agent talks about a product in its own sentence, it may use everyday words that fit the right product ("2 laptop stands and 1 wireless mouse"), in the visitor's language and in lower case. This includes the Portuguese and Spanish words for the four products whose names are ordinary words: Wireless Charging Pad ("base de carregamento sem fio", "base de carga inalámbrica"), Smart Home Hub, Fitness Tracker Band and 27-inch 4K Monitor. These four may also be written in lower-case English in a Portuguese or Spanish chat ("Seu carrinho tem 2 smart home hubs"). In orders, and when it says which products the shop has, it uses the exact names. It never uses an altered or translated name as the product's name. It does not add again an item already in the cart unless the visitor asks for it. It calls the shop's sections by the names the page shows in the chat's language, and a product list in the chat keeps to the price limit the visitor gave.
- **FR-17** — Once the new shop is finished, `cyber-shop-demo/` is removed.
- **FR-18** — The shop runs with Claude Haiku, the only chat model available now. Other models, including local ones, can be used later without rebuilding the shop.
- **FR-19** — The owner is warned each time the estimated cost of the shop's paid model calls, test runs included, passes another US$5 (5, 10, 15 and so on). The warning gives the total so far and appears on the presenter page, in the server's terminal and on the project dashboard, where it is view only. Paid use by the project's other tools joins the same total later, once the spending record of `docs/requirements/simple-hosted-key.md` is finished; the shop does not wait for it. A call whose cost is unknown is reported as unknown, not as zero.

## Out of scope
- Adding the demo's invented products to the shop, or changing which products the agent sells.
- Restyling the presenter page.
- Opening the shop to the public, which would reopen the login question (K-016).
- Accounts, passwords or real payment.
- Placing an order without the agent.
- The agent's other known faults: K-060, K-079 and K-088 (`falkor-chat/docs/BACKLOG.md`).

## Acceptance criteria
- **AC-1** (FR-1) — Given a visitor in the shop, when they go from the front page to the product list and on to a product, then the filters, sorting, featured products, related products and badges are there, and the stakeholder, looking at it on a PC, says the design matches the demo.
- **AC-2** (FR-2) — Given the running shop, when the product list is compared with the agent's catalogue, then products, names and prices match, and categories match or are their translation.
- **AC-3** (FR-3) — Given a visitor on any storefront page, when they want to talk to the agent, then they can open the chat and send a message from there; and when they move to another page, then the conversation is still there. Given a model that does not answer, when a visitor writes, then the two messages appear at 15 and 45 seconds, nothing done before is lost, and the visitor's next message is accepted.
- **AC-4** (FR-4) — Given a product added by clicking, when the visitor asks the agent what is in the cart, then the agent's answer includes it; and given a product added through the chat, when the visitor looks at the cart, then it is there and can be changed or removed by clicking; and given a click made while the agent is still replying, or a click followed by a chat request about another product, then the cart holds exactly the changes the visitor made.
- **AC-5** (FR-5) — Given any of the 15 products, when a visitor opens its page, then it shows a tagline, a description and specifications.
- **AC-6** (FR-6) — Given a question about the description or specifications of each of the 15 products, asked in each of the three languages, when the agent's answers are compared with the pages, then at least 9 in 10 match in each language; and when asked for details the pages do not give, then in at least 9 in 10 answers in each language the agent says it does not know.
- **AC-7** (FR-7) — Given a new visitor, when they open the shop, then they can reach any product page without entering a name; when they first add to the cart or open the chat, then they are asked for a name and the action they started completes; and when they open the cart, order or profile view before that, then it shows that it is empty and asks for no name.
- **AC-8** (FR-8) — Given each of the three languages, when a visitor goes through every storefront page, then the shop's text, the name prompt, the error messages, the category names and the product taglines, descriptions and specifications are in that language; given a visitor who browses in Spanish, adds a product by clicking and gives a name, when they change to Portuguese and send a first message, then the agent answers in Portuguese and the language can no longer be changed; and when they reset, then it can.
- **AC-9** (FR-9) — Given a visitor with an order, when they open the order and profile views, then these show the same information as today, plus shipping, in the new design; when they press "Cancel order", then they are asked to confirm, and the order changes only if they do; when they use the shipped and delivered demo controls, then the order's status changes; when they reset, only their own state clears and they can carry on without reloading; and the presenter page's functions still work, with visitors returning to the shop's front page after "reset everyone".
- **AC-10** (FR-10) — Given any storefront page or the presenter page, when it is shown, then the shop's name is "Synthwire".
- **AC-11** (FR-11) — Given the product list, when it is shown, then all 15 products have a photo of that kind of product, and each photo's source and reuse terms are listed.
- **AC-12** (FR-12) — Given screens of 1440x900 and 390x844, when a visitor goes through every storefront page, then each is usable without horizontal scrolling and no image is stretched or badly cropped.
- **AC-13** (FR-13) — Given a cart with products, when the visitor clicks checkout, then the chat opens with a message from the agent about that cart, in the language the visitor is using, and the agent takes the order from there with the same products; and the language stays changeable until the visitor's first message.
- **AC-14** (FR-14) — Given a cart whose products total under $150 and one of $150 or more, when the visitor looks at the cart, asks the agent for the total and places the order, then all three show the same total, with $15 shipping on the first and none on the second; and when asked about returns or the warranty, at least 9 in 10 of the agent's answers, all languages together, match the page and add no condition that the page does not state.
- **AC-15** (FR-15) — Given about 50 visitors using the shop at once, when they browse, use the cart and chat, then the shop keeps responding and none sees another's cart, conversation or orders.
- **AC-16** (FR-16) — Given conversations in each of the three languages, when the agent lists products, then their names match the shop's; and when a visitor asks for a different product, then the items already in the cart keep their quantities; and a reply about the cart or an order holds only the shop's text. The checks that found K-089 and K-085 (`falkor-chat/docs/BACKLOG.md`) are repeated and judged by AC-18: a wrong name by (2), an item added again as a wrong change.
- **AC-18** (FR-4, FR-14, FR-16) — Given the agent checks in AC-4, AC-14 and AC-16, repeated in each language as many times as the test plan sets before they are run (216 conversations in all), when the results are read, then: (1) the cart and order views are always exact, no cart, order, address, name, amount or total written by the shop itself is wrong, no order is placed without the visitor's agreement, and no change to an order or the saved address is wrong; at most 2 of the 216 conversations have a wrong change to the cart. A change is right when the visitor asked for or agreed to it and it is made as asked; a change the visitor asked for may wait only while the agent asks about it; (2) at most 5 of the 216 conversations have, in the agent's own sentences, a wrong product name, amount or total, or an untrue statement about what the cart or an order holds, about the delivery address, or about whether an order or a change was made. These limits also decide the agent's part of AC-4, AC-14 and AC-16, except its answers about returns and the warranty (AC-14). A cart or total that a click made out of date while the agent was answering counts as wrong, and so does an untrue comparison about the cart ("this is the only one under $150"), even when every amount shown is right. A sentence that can be read as right or wrong counts as wrong and is listed separately in the report. A reply that wrongly says a section does not exist is counted in the report and does not fail this criterion.
- **AC-19** (FR-18) — Given the finished shop, when the agent checks (AC-4, AC-6, AC-14, AC-16, AC-18) are run, then they pass with Claude Haiku; and given another model, when it is chosen by configuration, then the shop's pages and code are unchanged and the same checks can be run on it before it is used in a demo.
- **AC-20** (FR-19) — Given simulated paid calls that take the total from US$4 to US$11, when they are recorded, then the owner gets one warning at 5 and one at 10, each with the total, in all three places; and given a restart in between, then no warning is lost or repeated; and given a call that times out or a model without a known price, then it is shown as unknown cost.
- **AC-17** (FR-17) — Given the finished shop, when the repository is checked, then `cyber-shop-demo/` is gone and nothing in use refers to it.

## Open questions
None.

## Decision log
2026-12-24 — Which products does it show? → The current ones; only the look changes (FR-2).
2026-12-24 — How much of `/shop` takes on the design? → Full storefront: front page, product list and product pages, with the agent chat alongside (FR-1, FR-3).
2026-12-24 — Can visitors change the cart by clicking, or only through the chat? → By clicking as well (FR-4, AC-4).
2026-12-24 — Do the products get written descriptions and specifications? → Yes, write them (FR-5, AC-5).
2026-12-24 — Does the agent know the descriptions too? → "Create product properties if needed": the agent's product data may gain new properties to hold them (FR-6, AC-6).
2026-12-24 — Do visitors enter a name before browsing? → No, browse first; the name is asked for on first use of the cart or chat (FR-7, AC-7). Overturns the join-first part of `docs/requirements/salesperson-ui.md` FR-1.
2026-12-24 — Are the three languages kept? → Yes, all three, with the product text translated (FR-8, AC-8).
2026-12-24 — What stays from today's shop? → Order and profile views, the visitor's own reset and the presenter page; all but the presenter page are restyled (FR-9, AC-9).
2026-12-24 — What is the shop called? → "Synthwire" (FR-10, AC-10).
2026-12-24 — Does Smart Home Hub get a photo? → Yes, a free-to-use one (FR-11, AC-11).
2026-12-24 — What happens to `cyber-shop-demo/`? → It stays as the design reference until the new shop is finished, then it is removed (no FR/AC).
2026-12-24 — How is the language chosen? → From a menu at the top of every page while browsing; fixed once the conversation starts (FR-8, AC-8).
2026-12-24 — Consult: `analyst` on readiness for design → needs changes, `docs/reviews/cyber-storefront.md` Pass 1 (FR-3, FR-4, FR-7, FR-9, FR-11 and their ACs; open questions 1 to 9).
2026-12-24 — Which earlier decisions do the answers above overturn, besides `salesperson-ui.md` FR-1? → `docs/requirements/salesperson-ui.md` FR-3 (language chosen on joining; by FR-8) and FR-11 (no photo means text only; by FR-11); `falkor-chat/docs/requirements/workflow-catalog-lookup.md` FR-7 and Out of scope (name, category and price only; by FR-5, FR-6); `falkor-chat/docs/requirements/workflow-cart-and-totals.md` Out of scope (concurrent cart edits; by FR-4).
2026-12-24 — Do all 15 products get a photo that shows them? → Yes, replace all (FR-11, AC-11). Overturns the entry above that limited it to Smart Home Hub.
2026-12-24 — What does the checkout button do? → Opens the chat; the agent places the order (FR-13, AC-13).
2026-12-24 — Which demo elements come along? → Filters and sorting, featured and related products, badges, and the shipping, returns and warranty rules (FR-1, FR-14, AC-1, AC-14).
2026-12-24 — When is the language fixed? → At the first message to the agent, for the pages and the agent, until a reset; new visitors start in English (FR-8, AC-8). Overturns "once the conversation starts" above.
2026-12-24 — Who is the shop for? → Still invited demo audiences of up to about 50 people, with no real customer data (FR-15, AC-15).
2026-12-24 — Are the agent's known faults part of this work? → Yes: mistranslated product names (K-089) and re-added items (K-085) (FR-16, AC-16).
2026-12-24 — Are names and categories translated? → Categories yes, product names stay in English (FR-8).
2026-12-24 — How accurate must the agent's product answers be? → At least 9 in 10 match the page, over every product in all three languages (FR-6, AC-6).
2026-12-24 — Does the presenter page show "Synthwire"? → Yes, and nothing else on it changes (FR-9, FR-10, AC-10).
2026-12-24 — Is the reset fault in today's shop fixed now? → Yes, separately from this feature (no FR/AC).
2026-12-24 — Consult: `analyst` on readiness for design → approve with suggestions, `docs/reviews/cyber-storefront.md` Pass 2 (FR-2, FR-6, FR-14, FR-17, AC-2, AC-7 to AC-9, AC-14, AC-17; open questions 1 and 2).
2026-12-24 — Which earlier decision does the shipping charge overturn? → `falkor-chat/docs/requirements/workflow-cart-and-totals.md` Out of scope (totals beyond price × quantity; by FR-14).
2026-12-24 — How often must the agent be right? → Product answers: 9 in 10 in each language (AC-6). Names, cart contents and totals: no fault in the repeated tests (AC-18).
2026-12-24 — Who speaks first after checkout? → The agent (FR-13, AC-13).
2026-12-24 — Are the requirements confirmed as ready for design? → Yes (no FR/AC change).
2026-12-24 — Who writes the agent's cart, order and product-list replies? → The shop writes the exact names, amounts and total, and the agent adds its own words; the opening message after checkout is fixed wording (FR-13, FR-16, AC-18; the "no fault" target stands, and is less certain than with shop-only wording).
2026-12-24 — Is the failure at a visitor's 11th message fixed in today's shop now? → Yes, separately from this feature (no FR/AC).
2026-12-24 — Which chat model is the shop built and tested for? → "Right now only haiku is available, later others including local" (FR-18, AC-19).
2026-12-24 — How is paid usage watched? → "Establish thresholds to warn about usage every 5 dollars" (FR-19, AC-20).
2026-12-24 — What do the US$5 warnings cover? → The shop first; the project's other paid tools join the same total later (FR-19).
2026-12-24 — Where do they appear? → On the presenter page, in the server's terminal and on the project dashboard (FR-19, AC-20).
2026-12-26 — If a visitor changes the cart by clicking while the agent is answering, and its sentence gives the old cart or total, is that a mistake? → Yes (AC-18).
2026-12-26 — Does an untrue comparison about a product in the cart fail the test when all amounts shown are right? → Yes, one such sentence fails it (AC-18).
2026-12-26 — May the agent sum up a cart in everyday words instead of the exact product names, when products and quantities are right? → Yes, acceptable; exact names stay required when it answers which products the shop has (FR-16, AC-16, AC-18).
2026-12-27 — May the agent write "base de carregamento sem fio" in Portuguese and "base de carga inalámbrica" in Spanish, in lower case, as everyday words for the wireless charging pad? → Yes (FR-16, AC-18).
2026-12-27 — May the agent also use everyday Portuguese and Spanish words, in lower case, for Smart Home Hub ("hub para casa inteligente"), Fitness Tracker Band ("pulseira fitness", "pulsera de actividad") and 27-inch 4K Monitor ("monitor 4K de 27 polegadas", "monitor 4K de 27 pulgadas") when it sums up the cart or talks about the product? → Yes; exact names stay required in orders and when it says which products the shop has (FR-16, AC-18).
2026-12-27 — In a Portuguese or Spanish chat, may the agent also write the names of those four products in lower-case English ("Seu carrinho tem 2 smart home hubs") when it sums up the cart or talks about the product? → Yes; exact names stay required in orders and when it says which products the shop has (FR-16, AC-18).
2026-12-27 — Should the "Cancel order" button ask "Are you sure?" before it cancels? → Yes (FR-9, AC-9).
2026-12-27 — When the shop's exact product list stands directly above, may the agent call those products by everyday words in its own sentence below it? → No, exact names there too (FR-16, AC-16, AC-18; the rule is unchanged).
2026-12-28 — How long does the chat wait for a model that does not answer, and how many visitors are answered at the same time? → 45 seconds instead of 3 minutes, with a note after 15 seconds and a true message at the end; 16 visitors instead of 4 (FR-3, FR-15, AC-3, AC-15).
2026-12-28 — If the agent says that the shop has no such section although the page shows it, does one such answer fail the test? → No, it is only counted in the report (AC-18).
2026-12-28 — Should the chat's product list be corrected when it shows products above the visitor's price limit, and the agent use the page's section names in the chat's language? → Yes, both before the first batch of the final agent test (FR-16).
2026-12-28 — After 6 of 36 conversations of the first batch had a fault: does "no fault" stay the target for the agent's own sentences? → No. The shop's own carts, orders, addresses and totals are never wrong; in the agent's own sentences at most 5 faulty conversations of 216 are accepted (AC-18; overturns "no fault in the repeated tests" of 2026-12-24, after a result was seen, which the test report must say).
2026-12-28 — Do sentences that can be read as right or wrong count as faults? → Yes, listed separately (AC-18).
2026-12-28 — When do the 30 days for returns start? → On the day of delivery (FR-14).
2026-12-28 — Is the return period 30 days? → No, 7 days, counted from delivery (FR-14; overturns the 30 days of 2026-12-24 and of the entry above).
2026-12-28 — May the agent change the cart wrongly, for example the wrong quantity or an item added twice? → Never; one such change fails the test, as with orders (AC-18, AC-16).
2026-12-28 — Must every answer about returns and the warranty be right? → At least 9 in 10, all languages together (AC-14).
2026-12-28 — After 3 of 36 conversations of the repeated first batch had a fault: who writes replies about the cart and orders? → The shop alone, and another question in the same message may go unanswered (FR-16, AC-16; overturns the agent adding its own words to cart and order replies, 2026-12-24).
2026-12-28 — Should the Fitness Tracker Band's page say that it can go in the pool, like the watch with the same 5 ATM rating? → Yes (FR-5, FR-6).
2026-12-30 — Should the agent test be shortened to the first batch of 36 conversations? → No, all 216 stay (AC-18).
2026-12-30 — With "which item should I remove?" unanswered, the visitor presses checkout and says yes: order at once or ask about the removal first? → Ask first (FR-13, AC-18).
2026-12-30 — The second trial missed its limits (one agreed order not placed, two answers withheld): how to go on? → Fix the withheld answers in the program, free checks, then batch 1 without a third trial; the report says the trial missed its limits (AC-18).
2026-12-30 — Should the program itself also block an order when the visitor clearly says no? → Yes, before batch 1 (FR-13, AC-18).
2026-12-31 — Batch 1 failed on one wrong cart change (two products agreed, only one added at first): how to go on? → The shop's question names all the products, free checks, then batch 1 again; if it passes, the other five (AC-18).
2026-12-31 — Before the rerun, after a result was seen: does one wrong cart change still fail the test? → No, at most 2 of 216 conversations may have one; still no order without agreement and no wrong order, address or shop text (AC-18; overturns "May the agent change the cart wrongly → Never" of 2026-12-28, which the report must say).
2026-12-31 — If batch 1 has exactly one wrong cart change, run batches 2 to 6 without asking? → No, stop and ask with the case shown (AC-18).
2026-12-31 — Batch 2 used up the limit of 2 wrong cart changes (the shop asked to add 1 when 2 were asked for): how to go on? → The shop's question names the number asked for, and all six batches run again from zero; batches 1 and 2 stay in the report and do not count (AC-18).
2026-12-31 — After a clean batch 1 of that run, do batches 2 to 6 follow without asking? → Yes; exactly one wrong cart change in batch 1 still stops and asks (AC-18).
2026-12-31 — Batch 1 of the new run had one wrong cart change (a yes answered with the same question): how to go on? → Correct it and the offer to add more of what was just added, then all six batches again from zero (AC-18).
2026-12-31 — May the paid total cross the US$5 stop, and up to what? → Yes, up to US$6.
2026-12-31 — Should the program itself hold an order while "which item should I remove?" is unanswered? → Yes (FR-13, AC-18).
2026-12-31 — The order was held once for the unanswered removal question; the visitor ignores it again, presses checkout, sees the whole cart and says yes: place the order or first say the removal is unanswered? → Place the order (FR-13, AC-18).
2027-01-01 — If the paid total needs to pass the US$6 stop (replaying one batch), is the extra cost approved? → Yes; taken as up to US$6.50 (overturns the US$6 of 2026-12-31).
2027-01-01 — May the paid total go further? → Yes, even if it reaches US$10; taken as a stop of US$10 in total (overturns the US$6.50 of 2027-01-01).
2027-01-01 — Looking at the new shop on a PC, does its design match the demo? → "looks very good", "liked it"; taken as yes (AC-1).
2027-01-01 — Publish the new shop: rebuild the page and restart the shop server on port 8000 (nothing pushed or put on the internet)? → Yes ("es").
2027-01-01 — Port 8000 runs the main server, not a shop: start the new shop as its own server on port 8001, this computer only, switching on draft publishing and writing the new catalogue and shop agent definition v10 into the main database? → Yes (overturns the port-8000 restart approved 2027-01-01).
2027-01-01 — Discard the old shop demo (`cyber-shop-demo/`) too? → Yes (FR-17, AC-17).
2027-01-01 — Closing entry (`tico`): designed, built, published on port 8001 and closed (`66d3f7fe`); AC-17's green `cpg` tests are not met, for reasons outside this change (`GAL-I01-D0028`).
