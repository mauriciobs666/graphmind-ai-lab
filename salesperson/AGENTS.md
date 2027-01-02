# salesperson — agent context

Static SPA of the Synthwire shop, for the workflow-engine-backed `salesperson` agent. Read
`salesperson/README.md` first for what it is and how to build it; this file carries the parts an
agent working *inside* the component needs.

**The live spec is `salesperson/docs/DESIGN.md`** (pages, behaviour, where the shop runs); the HTTP contract and the agent are
`falkor-chat`'s (`falkor-chat/docs/SERVER.md` §1.4, `DESIGN.md` §6.1). Requirements and plans stay at the repo root
(`docs/requirements/cyber-storefront.md`, `docs/plans/cyber-storefront.md`, which build on the `salesperson-ui` pair). This
component's `docs/` holds the live spec only: delivery entries and the backlog go to `falkor-chat/docs/HISTORY.md`/`BACKLOG.md`
(root `docs/HISTORY.md`/`BACKLOG.md` are the CPG component's).

The shop runs as its own deployment (`falkor-chat/scripts/start_demo.sh`); `dev-env`'s server on port 8000 does not serve it.

## Hard constraints

1. **`vite.config.ts`'s `base: "/shop/"` is a contract with the server**, not a preference.
   `falkor-chat`'s FastAPI app mounts this bundle at `/shop`; every hashed asset URL is emitted
   under that prefix. Changing it breaks the deployment. `build.sh` asserts the built
   `index.html` still contains `/shop/` and fails the build if it does not.
2. **`dist/` is gitignored and never committed**. `./build.sh` is the only supported
   way to produce it. `falkor-chat/scripts/start_demo.sh` invokes it during
   bring-up; `./build.sh` run by hand and the server pointed at `dist/` by hand is the alternative
   for iterating on the SPA alone (`README.md`, "Running the demo").
3. **No secrets in the bundle.** Everything Vite inlines is public. The participant bearer token
   is issued by the server at join time and lives in browser storage — it is never a build-time
   value, and no `VITE_*` variable may carry a credential.
4. **Never render agent or participant output as markup.** React writes every text as text;
   there is no `dangerouslySetInnerHTML` anywhere in this tree.
5. **Node is a build-time dependency only.** Nothing here may require a Node process at runtime;
   the demo is one Python process.

## The toolchain trap on this dev box

`node` is **not** on `PATH` on the usual WSL2 dev box, but `npm` **is** — the Windows one at
`/mnt/c/Program Files/nodejs/npm`. Running that `npm` installs Windows-native binaries that a
Linux Vite build cannot load, and it fails later with an error that does not look like a
toolchain problem.

- Provision with `./scripts/install_node.sh` (per-user, no sudo, checksum-verified).
- `./build.sh` resolves the toolchain itself, in order: `$NODE_BIN_DIR` → `$NODE_PREFIX/current/bin`
  (default `~/.local/node/current/bin`) → whatever is on `PATH`. It rejects a `node` resolved
  under `/mnt/` outright.
- For an ad-hoc `npm`/`npx`, prepend the bin dir: `export PATH="$HOME/.local/node/current/bin:$PATH"`.
  *Prepend* — appending leaves the Windows shim winning.

Pinned `v24.20.0`; minimum supported major is `22` (`package.json` `engines`, and `build.sh`'s
floor). The two differ on purpose: an existing Node 22 is acceptable, we just don't install one.

## Application overview

One stylesheet and one layout per half: the shop (`StoreLayout`, `src/styles/synthwire.css`, all of
it under `.sw`) and the presenter page (`PresenterLayout`, `src/views/Presenter*`, Tailwind).
`src/App.tsx` puts the providers around the router; `src/routes.tsx` lists every page.

| Folder of `src/` | What is there |
|---|---|
| `api/` | requests (`endpoints.ts`, `catalogue.ts`), what a failed one means (`dispatch.ts`), hooks (`hooks.ts`, `useShownState.ts`) |
| `session/`, `visitor/` | the two credentials in browser storage; the name dialog (`useVisitor().asVisitor`) |
| `layout/` | header, language menu, chat dock, presenter header |
| `pages/`, `components/` | the pages of the shop and their parts |
| `cart/` | every cart click, sent one after another by one queue (`clickQueue.ts`) |
| `checkout/` | the "Checkout" button's request (`checkout.ts`) |
| `chat/` | the conversation: `useConversation` reads it, `useSendMessage` sends |
| `i18n/`, `locales/` | the three languages; every text is in all three files, or a test fails |
| `testing/` | a shop in memory with the server's contract, for unit and browser tests |

What bites:

- **`/state` has one poll**, in `StoreLayout`. Pages read it with `useShown()` or `useShownState()`;
  `useShopState()` would start a second one.
- **`visit` names a conversation.** A reset gives a new one. Whatever goes on over a pause (a click,
  a checkout, a message) must end when `visit` changes, or it lands in the new cart.
- **A message is never sent twice**, because a "yes" orders. A cart click carries an `opId` and a
  checkout is rewritten in its place, so those two are repeated after a lost answer.
- **`chat/shopFacts.ts` repeats the sentences of `falkor-chat`'s `shop_replies.py`** and the form of
  its messages, to tell the shop's own report from an answer of the agent. A test compares both
  with the server's source and tests; changed only there, the note after a failed turn disappears.
- **On a phone the open chat is an entry of the browser's history.** Do not `navigate` right after
  `open()` or `close()` of `useChatDock()`.
- **`.sw__page` is a CSS container**: the content follows the width that the open chat leaves
  (`@container page`); only header and dock use `@media`.
- **Buttons are `aria-disabled`, not `disabled`**, where they can be off with the focus on them.

No `VITE_*` configuration: what the client needs is public or read at run time from `/shop/api`.

`tests/e2e/` holds the Playwright specs. Most answer `/shop/api` themselves (`fakeShop.ts`) and need
only the served bundle; `live-shop.spec.ts` needs a real server — see `README.md`, "Test" / "Running
the demo".

## Conventions

- TypeScript strict-ish flags come from `tsconfig.app.json` as Vite generated them, including
  `noUnusedLocals` / `noUnusedParameters` / `verbatimModuleSyntax` — `tsc -b` runs as part of
  `npm run build`, so an unused import breaks the build, not just the lint.
- Unit tests sit beside their subject as `src/**/*.{test,spec}.{ts,tsx}`; that glob is what
  Vitest includes, and `tests/e2e/**` is explicitly excluded so the two runners never overlap.
- Lint is `oxlint` (`.oxlintrc.json`), as Vite's scaffold set up. It is not wired into the build.
