# Synthwire — cyber shop demo

A design trial of a PC-first cyber hardware shop (`docs/requirements/cyber-shop-demo.md`, GAL-F0055).
Static HTML/CSS/JS: **no backend, no build step, no dependencies**. Products and cart are sample data;
the cart persists in `localStorage`. Separate from `salesperson/` (`/shop`).

## Open it

- **Double-click `index.html`**, or from WSL: `explorer.exe "$(wslpath -w index.html)"`.
- Or serve it: `python3 -m http.server 8080` in this folder, then open <http://localhost:8080/>.

Pages (hash routes): `#/` front page · `#/products[?cat=drones&sort=price-asc]` · `#/product/<id>` · `#/cart`.

## Screenshots

`screenshots/` holds every view at 1440×900 (`pc-*`) and 390×844 (`phone-*`), plus the phone menu open (`phone-08`, `phone-09`). Regenerate by driving `index.html` with Playwright; they are full-page captures except the two menu shots.

## Tests

`node --test tests/*.test.js` (Node 18+) — cart logic and catalogue integrity.

## Layout

`index.html` · `css/styles.css` (tokens, components, breakpoints 1100/920/720) · `js/data.js` (catalogue) ·
`js/cart.js` (pure cart logic) · `js/app.js` (router + views) · `assets/` · `SOURCES.md` (photo and font credits).
All product photos are 3:2 and shown in 3:2 frames, so they are not stretched.
