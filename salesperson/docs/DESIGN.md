# Synthwire storefront: live spec

> **Status:** active · **Owner:** `coder` · **Tracks:** GAL-F0081

What the online shop does now, as a visitor, the presenter and the server see it. The code wins where this document and the
code differ. The HTTP contract, the server's configuration and the agent's tools are in `falkor-chat/docs/SERVER.md` (§1.3,
§1.4, §1.11), the agent's turn in `falkor-chat/docs/DESIGN.md` §6.1, the queries in `falkor-chat/docs/QUERIES.md`. They are
cited here, not repeated.

## 1. The product and where it runs

Synthwire is a demo shop of PC hardware with a salesperson agent in a chat beside the pages. There is no account, password,
payment or delivery. It is a static single-page application (React, Vite, TypeScript) served under `/shop` by a `falkor-chat`
server process, which also serves its API under `/shop/api`: one origin, no CORS.

**The shop is a deployment of its own**, started by `falkor-chat/scripts/start_demo.sh` (workspace `demo`; port 8000 and
`--host 0.0.0.0` unless `UVICORN_ARGS` says otherwise). `dev-env`'s main server also uses port 8000 and does not serve the
shop: it starts `start_server.sh`, which leaves `FALKORCHAT_STOREFRONT_ENABLED` off. The two cannot run at the same time on
one port. A page reload on any address under `/shop` opens that page. The server reads the built pages from `dist/` on disk,
so a rebuild is live at once while the API changes only with a restart: restart the server with every build.

## 2. Pages

| Address (under `/shop`) | Page |
|---|---|
| `/` | Front page: hero (the mechanical keyboard), shop rules, category tiles, four featured products, a spotlight (the action camera) |
| `/products?cat=&sort=` | Product list. `cat` is the category's untranslated name, so a link means the same in every language; `sort` is `featured` (default), `price-asc`, `price-desc` or `name`. An unknown category says so and offers all products |
| `/product/<productId>` | Photo, badge, price, quantity and "Add to cart", shop rules, description, specifications, related products |
| `/cart` | Lines with photo, +, − and remove; order summary, distance to free shipping, "Checkout", continue shopping |
| `/order` | The order placed last (section 6) |
| `/profile` | Name, language, delivery address; "Reset my session" |
| `/presenter` | The presenter's page (section 8), without the shop's header |
| anything else | "Page not found" |

The header carries the shop's name, "All gear" and every category with two or more products, the language menu, the chat
button, links to order and profile, and the cart with its number of pieces. On a phone (up to 45em wide) categories, order
and profile move into a menu, and the chat button moves to a corner of the screen. The footer states that this is a demo
without real payments or deliveries.

The pages work without a name. After moving to another page the focus goes to its heading. A control that is temporarily
off keeps the focus (`aria-disabled`).

## 3. Catalogue, languages and money

- The catalogue is 15 products from `GET /shop/api/catalog?language=`, the one read that needs no credential. The seed is
  `falkor-chat/scripts/data/catalog.json` (texts in `en`, `pt-BR`, `es`; product names are English everywhere).
- Photos are `public/products/<productId>.jpg`, 1500×1000 (sources and licences: `PHOTO_SOURCES.md`). A product without
  one shows "No photo yet".
- Every price and total reads `$1,234.56` in all three languages.
- Shop rules, as the server states them: free shipping from $150, else $15; returns within 7 days of delivery; 2-year
  warranty.
- The languages are English (default), Brazilian Portuguese and Spanish. The browser's settings are never used. Before a
  name the choice is this browser's (`localStorage` `salesperson.language`); from joining on it is the visitor's on the
  server, which the agent uses too, and every tab follows it.
- **The language is fixed from the visitor's first chat message until a reset.** The menu then names the reason and offers no
  other language.
- A catalogue that cannot be read shows an error with "Try again" in place of the products.

## 4. Visitor and reset

The first "Add to cart" or opening of the chat asks for a name (up to 60 characters); "Not now" cancels the action. The
server answers with the visitor's credential, kept in `localStorage` `salesperson.participant`: one visitor per browser,
shared by its tabs, and kept over restarts.

**Reset my session** (profile page, after a question) clears cart, orders, delivery address and conversation; the name,
language and page stay. Clicks and a checkout still on their way are dropped. A request that belongs to the conversation
before a reset changes nothing. A visitor the server no longer knows (for example after the presenter's "Reset everyone")
is forgotten by the browser: it returns to the front page in English.

## 5. Cart

- One click changes 1 to 20 pieces. A typed quantity outside that, or no whole number, is corrected in the field and not
  sent until the visitor presses again. Without `quantity`, "remove" takes the whole line.
- Clicks are sent one after another and outlive the page they were made on. Each has an id, so the server counts a repeat
  once. While a product's click is unanswered, that product's buttons are off.
- The number in the cart is what the server has confirmed. Per product the page says when a change was refused, when it
  could not be confirmed (the same click is repeated for up to 30 s, then offered as "Try again"), or when the quantity
  should be checked because a later click overtook an unconfirmed one.
- Cart, order and profile pages show what `GET /shop/api/state` (every 2 s) last said, and say so when the shop cannot be
  reached.
- An order may take the cart's lines away while the page is open; the cart page then links to the order.

## 6. Checkout and order

- **"Checkout" orders nothing.** It waits for the cart clicks on their way and for the agent's current answer, then asks the
  shop to post the cart, the address and its question into the chat as the salesperson, without a model, and opens the chat.
  Only the agent places an order, from the chat, and the shop holds its call unless the cart and the address are exactly what
  the agent's latest message showed with that question and the visitor did not say no (`falkor-chat/docs/DESIGN.md` §6.1).
  "Checkout" does not start while a cart change is unconfirmed, and it says when the cart is empty or the shop did not take it.
- A placed order takes exactly the ordered quantities out of the cart.
- The order page shows the latest order: lines, totals with shipping, number, time and status (Placed, Shipped, Delivered,
  Cancelled). A placed order can be cancelled after a confirmation. "Demo controls" stand in for the warehouse: mark a
  placed order shipped, a shipped one delivered. A change names the order it is for, so it is never applied to a newer one,
  and the page says when the order had already changed or the change could not be confirmed.

## 7. Chat

- The chat is a panel beside the page on a PC and covers the screen on a phone, where Back closes it. Closed, it keeps the
  half-written text and the position.
- The salesperson greets first: by a fixed line in the chat, or with the checkout's message when that came first.
- A message has up to 2000 characters; Enter sends, Shift+Enter breaks the line. **One message at a time, and never sent
  twice.** Without a usable answer the page reads the conversation and the turn's state until two readings agree whether it
  arrived, also after a reload.
- While the agent is answering, or before the chat is ready, "Send" sends nothing and says why; the text stays and is not
  sent later by itself.
- The status line shows "answering", the place in the queue, "taking longer than usual" after 15 s, a lost connection, and,
  after a turn that failed, what the shop did (the cart changed, the order was placed) or that no answer came.
- The conversation is read every 2 s while the chat is open.
- What the visitor reads about the cart, an order or the address is written by the shop from its own data, not by the model.
  The page tells such a report from an agent answer by the shop's fixed sentences (`src/chat/shopFacts.ts`; a test holds
  them equal to `falkor-chat`'s `shop_replies.py`).

## 8. Presenter

`/presenter` asks for the presenter key (`FALKORCHAT_STOREFRONT_PRESENTER_KEY`; unset, no key works), which is exchanged for
a token kept in `localStorage` `salesperson.presenter`, independent of the visitor's credential. It shows:

- the participants' names and languages, never their cart or orders;
- **Reset everyone**, after a confirmation, naming any participant whose state could not be cleared;
- the shop's spending notices: one per US$ step passed and one for calls of unknown cost, each until dismissed, plus a
  message while calls are not counted or the record cannot be read (`falkor-chat/docs/SERVER.md` §1.4).

## 9. Build and test

`./build.sh` writes `dist/` (base path `/shop/`; never committed). `npm test` runs the unit and component tests (Vitest),
`npm run test:e2e` Playwright at 1440×900, 360×740 and 390×844 against a running server (`SALESPERSON_E2E_BASE_URL`, default
`http://127.0.0.1:8000/shop/`); only `tests/e2e/live-shop.spec.ts` needs a real shop behind it. Versions and setup:
`README.md`.
