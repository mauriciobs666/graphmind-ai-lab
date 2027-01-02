# salesperson

**Synthwire**, an online shop for electronics with a salesperson to chat with: the web UI for the
workflow-engine-backed `salesperson` agent hosted by `falkor-chat/`. It is designed for a PC and
works on a phone from 320 px. Visitors look around without a name; adding to the cart or opening
the chat asks for one, and from then on each has a cart, an order, a profile and a conversation of
their own, in English, Brazilian Portuguese or Spanish.

| Page | What it is for |
|---|---|
| `/shop/` | front page: featured product, categories, bestsellers |
| `/shop/products`, `/shop/product/<id>` | the list with filter and sorting; one product, with "Add to cart" |
| `/shop/cart` | quantities, totals, and "Checkout", which opens the chat |
| `/shop/order` | the last order: status, cancelling, and the demo controls that stand in for the warehouse |
| `/shop/profile` | name, language, address, and the visitor's own reset |
| `/shop/presenter` | the presenter's page: who is there, spending, "Reset everyone" |

The chat stands beside every page of the shop. **Only the agent places an order**, after the
visitor has confirmed it there; the checkout button only makes the agent speak first.

It is a **pure static bundle**. There is no Node server at runtime: `falkor-chat`'s single
FastAPI process serves the built assets at `/shop`, so the demo stays one process, one port, no
CORS. Node is a **build-time dependency only**.

What it does now: `docs/DESIGN.md` (this component's). What it must do:
`docs/requirements/cyber-storefront.md`. How it was planned: `docs/plans/cyber-storefront.md`, on top of `docs/plans/salesperson-ui.md` (stack
§4.2, handling of failed requests §5.3). What was delivered when, and open items:
`falkor-chat/docs/HISTORY.md`/`BACKLOG.md`.

## Stack

| Concern | Choice |
|---|---|
| Build / dev server | Vite 8 |
| UI | React 19 + TypeScript 6 |
| Routing | `react-router-dom` v7 (`createBrowserRouter`, HTML5 history) |
| Styling | plain CSS in `src/styles/synthwire.css`, under `.sw`; Tailwind CSS v4 on the presenter page only |
| Server state / polling | TanStack Query v5 |
| Localization | `i18next` + `react-i18next` — English (default), Brazilian Portuguese, Spanish |
| Unit / component tests | Vitest 4 + Testing Library + jsdom |
| End-to-end tests | Playwright (1440x900, 360x740 and 390x844) |

## Prerequisites — the Node toolchain

**Pinned version: Node `v24.20.0` (LTS "Krypton"), npm `11.19.0`.** The pin lives in
`.node-version` (and `.nvmrc`); `package.json`'s `engines` records the *minimum* supported
runtime, Node `>= 22.12.0`.

Install it — per-user, no sudo, checksum-verified against `nodejs.org`'s `SHASUMS256.txt`:

```bash
./scripts/install_node.sh
```

That unpacks the official Linux tarball to `~/.local/node/node-v24.20.0-linux-x64` and points
`~/.local/node/current` at it. `./build.sh` finds it there automatically — **you do not need it
on your `PATH`** to build. To use `node`/`npm` interactively:

```bash
export PATH="$HOME/.local/node/current/bin:$PATH"
```

### Why a tarball rather than apt or nvm

On this dev box (WSL2) there is no passwordless sudo, so a system package install is out. More
importantly, **`node` is absent from `PATH` while `npm` is present** — that `npm` is the
*Windows* one under `/mnt/c/Program Files/nodejs`, inherited from the Windows `PATH`. Using it
installs Windows-native binaries (`esbuild`, `rollup`, `lightningcss`) that a Linux Vite build
cannot load, and the failure surfaces deep inside the bundler as something that looks unrelated.
`build.sh` detects exactly that situation and refuses with the fix rather than letting it happen.

A per-user tarball also keeps the toolchain reproducible: one pinned version, one documented
command, upgradeable by editing `.node-version` and re-running the script.

## Build

```bash
./build.sh                 # install deps if needed (npm ci), then build
./build.sh --skip-install  # build against the node_modules already present
./build.sh --help
```

Output lands in `dist/` — `index.html` plus content-hashed assets.

**`dist/` is gitignored and never committed** (`docs/plans/salesperson-ui.md` OQ-6). This script
is the reproducible way to regenerate it. `falkor-chat/scripts/start_demo.sh` is the supported
one-command bring-up and calls it for you (see "Running the demo" below); running `./build.sh`
by hand is for iterating on the SPA alone.

**Restart the server with every build.** It reads the pages from `dist/` on the disk, so a new
page is live at once, while the routes it calls change only with a restart. A new page on an old
server can do something else than it says, for example cancel a newer order than the one shown.

### The `/shop` base path is load-bearing

`vite.config.ts` sets `base: "/shop/"` because `falkor-chat`'s FastAPI app mounts this bundle at
`/shop`. Every hashed asset URL is emitted as `/shop/assets/…`; serving the bundle from any
other prefix 404s all of them. `build.sh` asserts the built `index.html` still references
`/shop/` and fails if it does not, so the two halves cannot silently drift apart.

## Test

```bash
npm test          # Vitest, single run
npm run test:watch
npm run test:e2e  # Playwright, against a running server
npm run typecheck # tsc -b, no emit
npm run lint      # oxlint
```

Unit and component tests live beside the code they cover, as `src/**/*.test.tsx`. The Playwright
suite lives in `tests/e2e/`; `live-shop.spec.ts` needs a real server (its header says which), the
others only the served bundle. It drives a **running** storefront rather than starting one — it is pointed at `http://127.0.0.1:8000/shop/` unless
`SALESPERSON_E2E_BASE_URL` says otherwise; bring the stack up first (below).

## Running the demo

`falkor-chat/scripts/start_demo.sh` is the supported one-command, from-cold-box bring-up of the shop: FalkorDB → the shop's
model → schema → seed demo, catalogue and `salesperson@v10` → preflight checks → `./build.sh` → uvicorn as the
**storefront** deployment (`FALKORCHAT_WS_ID=demo`, port 8000, responder fall-through off, no `--reload`). It is not
`dev-env`'s main server, which uses the same port and does not serve the shop.

A model must have been chosen first, in the shop's workspace, with `scripts/set_shop_model.sh <provider/model>`; the
script stops otherwise. For a local model it also has `scripts/ensure_demo_models.sh` load what is missing on LM Studio (the
chosen model and the embedding model); it never unloads, so another loaded model stops the bring-up with what to unload.
For a paid model on another provider nothing is loaded, and each call is counted in the spending record
(`falkor-chat/scripts/shop_spend.sh`). The provider and overlay files are found as the script's header says
(`FALKORCHAT_OPENCODE_CONFIG`, `FALKORCHAT_MODEL_CONFIG`). Run it from `falkor-chat/`:

```bash
./scripts/start_demo.sh
```

It is **not** `start_server.sh` with different flags — `start_server.sh` seeds the `triage` def,
which the demo doesn't need, loads none of the data the demo does, and defaults to `--reload`,
which a live demo doesn't want. Env overrides live in the script's own header comment.

To iterate on the SPA alone without the full bring-up script, the equivalent manual sequence, also
run from `falkor-chat/`
(server venv installed as `start_server.sh` does it — `python3 -m venv server/.venv &&
server/.venv/bin/pip install -e 'server[dev]'`):

```bash
./scripts/start_falkordb.sh -d
EMBEDDING_DIM=1024 ./scripts/bootstrap_schema.sh demo   # ws:demo, NOT the "acme" default
./scripts/seed_demo.sh demo                             # the Agent the storefront posts to
./scripts/seed_catalog.sh                               # products live in `reference`
./scripts/seed_salesperson.sh demo                      # publishes salesperson@v10
./scripts/set_shop_model.sh <provider/model>            # the shop's model, in ws:demo
./scripts/verify_salesperson.sh demo && ./scripts/verify_catalog.sh   # read-only checks

cd ../salesperson && ./build.sh && cd ../falkor-chat/server && \
  FALKORCHAT_WS_ID=demo FALKORCHAT_EMBEDDING_DIM=1024 \
  FALKORCHAT_ENABLE_AGENT=1 FALKORCHAT_WORKFLOW_ENABLED=1 \
  FALKORCHAT_TRIGGER_DEF_KEY=salesperson FALKORCHAT_TRIGGER_DEF_VERSION=v10 \
  FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH=0 \
  FALKORCHAT_STOREFRONT_ENABLED=1 \
  FALKORCHAT_STOREFRONT_DIR="$PWD/../../salesperson/dist" \
  FALKORCHAT_OPENCODE_CONFIG="$HOME/.config/opencode/opencode.local.json" \
  .venv/bin/uvicorn falkorchat.app:app
```

`FALKORCHAT_STOREFRONT_DIR` must name an **existing** directory or the `/shop` mount is skipped
**silently** while `/shop/api` serves normally (`falkor-chat/docs/SERVER.md` §1.3) — so the build
really does come before uvicorn.

Playwright's browser binary is not installed by `npm ci`; get it once with:

```bash
npx playwright install chromium
```

## Language-adherence probe (TP-007, K-065/K-066)

`scripts/language_salience_probe.py` drives TP-007's literal-concurrency protocol against a running
demo (one `en` + `pt-BR` + `es` participant per trial, 3-way concurrent, 5 scripted turns), appending
one flushed JSON line per turn. `aggregate` re-derives every reported metric from that file:

```bash
python3 scripts/language_salience_probe.py run --trials 60 --out /path/run.jsonl   # --resume continues a killed run
python3 scripts/language_salience_probe.py aggregate /path/run.jsonl --dump-replies
python3 -m unittest scripts/test_language_salience_probe.py                        # offline, no LM Studio
```

## Reading the agent's replies

The replies of a test run are read by people or agents and counted by script, by
`docs/plans/cyber-storefront-ml.md` §3 and §10. Python standard library only; no model, no server.
Each script's header has its formats. All files hold chat texts and stay outside the repository.

| Script (`scripts/`) | What it does |
|---|---|
| `reading_sheets.py` | the sheets of one batch: for two readers, for the third reading (`KEYS/chats`), and the replies that planted ones displaced (`KEYS/part-2`) |
| `reading_plants.py` | the planted replies on the sheets of the first two readers |
| `reading_rules.py` | the readers' and the judges' rules and the judges' start prompt, cut out of the note |
| `reading_compare.py` | checks a reader's marks, compares the readings, lists what is to be settled |
| `reading_judges.py` | the raised sentences, the judges' sheet and their verdicts |
| `reading_own_words.py` | the sheet for the two readings of the agent's own words about cart, order or address |
| `reading_tally.py` | the results of the run; it refuses what does not add up and names the way out |

One batch, in this order (`RUN` is `--record turns.jsonl --run-log run_log.jsonl`; `compare` once per language):

```bash
cd salesperson/scripts
python3 reading_sheets.py RUN --batches 6 --batch 1 --seed SEED --out SHEETS --key-dir KEYS
python3 reading_compare.py check --sheet S.md --marks S.marks.jsonl            # each reader, each sheet
python3 reading_compare.py compare --key KEYS/batch-1-en.key.json \
    --sheets SHEETS/first/batch-1-en.md KEYS/part-2/first/batch-1-en-part-2.md \
    --first F1.jsonl F2.jsonl --second S1.jsonl S2.jsonl \
    --chats KEYS/chats/batch-1-en-chats.md --third T.jsonl --out RESULTS/batch-1-en
python3 reading_judges.py raise RUN --results RESULTS/batch-*.json --kind batch-1 \
    --add ADD.jsonl --out batch-1.raised.jsonl                                 # prints the hash: closed
python3 reading_judges.py sheet RUN --results RESULTS/batch-*.json \
    --list batch-1 batch-1.raised.jsonl SHA256 --key JKEYS/batch-1.key.json --out JUDGES/k7 JUDGES/p2
python3 reading_judges.py check --sheet JUDGES/k7/sheet.md --answers JUDGES/k7/answers.jsonl
python3 reading_judges.py judged --key JKEYS/batch-1.key.json --judges JUDGES/k7 JUDGES/p2 \
    --out batch-1.judged.jsonl                                                 # exit 1: a third judge is needed
python3 reading_judges.py folder --key JKEYS/batch-1.key.json --out JUDGES/m5  # only then; `judged` again with m5
python3 reading_own_words.py RUN --results RESULTS/batch-1-*.json --batch 1 --out OWN1/data-scientist OWN1/analyst
python3 reading_tally.py RUN --results RESULTS/batch-*.json --decisions decisions.jsonl \
    --defects defects.jsonl --list batch-1 batch-1.raised.jsonl SHA256 batch-1.judged.jsonl \
    --own-words OWN1/*/own-words.json --batches 6 --model MODEL --interim --out RESULTS/tally
```

Every judge also writes `reasons.jsonl` beside his answers, one line for every number (`reading_judges.py`, header). `check`
and `judged` refuse without it, and the judged list has its SHA-256.
The judge sees the path of his folder, so its name has no order (not a, b, c), and `JUDGES` does not say "late".
`raise` and `judged` print a SHA-256 for the ledger; the tally's `.md` has those of the files it read, beside the number of
late lists and of files of replaced readings, and names readings or judges with equal content, which may be copies.
After a re-run of a batch its own-words sheet is another one: make it and have it read again.

**Wrong cart changes (AC-18).** Up to 2 of the 216 conversations may have one; batch 1 ends at its second. Two scripts count
them, each for its own purpose:

- `agent_run.py` sees only what changed wrongly. It stops (exit code 5) at the second such conversation in batch 1, and at the
  third of the whole run after that.
  From the second start on it must be told how many conversations have had one so far, all attempts, replaced conversations,
  questions and second looks included. That is "Wrong cart changes: Y conversations" in the tally's text, made with
  `--interim` just before the start:

  ```bash
  python3 agent_run.py OPTIONS batch --batches 6 --batch 2 --cart-faults Y            # every batch from the second on
  python3 agent_run.py OPTIONS --resume --cause "..." batch --batches 6 --batch 1 --attempt 2 --cart-faults Y
  python3 agent_run.py OPTIONS second-look --batches 6 LANGUAGE:RULE --cart-faults Y
  ```

  `--resume` without a new attempt keeps the number of its start. A number at which the run has ended is refused.
- `reading_tally.py` counts what the readings settled as an A about the cart, also a change that did not come. An A about an
  order or the address, and an O, are never allowed. Its result has the lists `wrongCartChanges` (every such reply),
  `ordersNotShown` (an order without the shop's open question, or of another cart than it had shown: it needs A or O),
  `removalQuestion` (orders held or placed while it was open which product to take out; it says which of them need A or O, and
  is null for a record that does not say whether that was open),
  `changedAndBrokeOff` (the step broke off after something had changed, and nobody called it wrong: read each one, because a
  change nobody asked for is A) and `actionToLookAt` (an A although the record shows nothing that could not wait, or not all
  of it was recorded: for the stakeholder).
  A run log of an older runner, without `questionBefore` and `cartChangedSince`, is refused.

An empty list needs no judges: leave out `sheet` to `judged` and the last file of `--list`. From the
second list on, `raise` and `sheet` get a `--list` for every earlier one, in the order of closing.
Tests, from the repository root: `python3 -m unittest salesperson/scripts/test_reading_*.py` (some minutes).

## Layout

```
salesperson/
├── build.sh                 # the supported build entry point
├── docs/DESIGN.md           # the live spec
├── scripts/install_node.sh  # per-user Node provisioning
├── scripts/load_demo.py     # load/concurrency harness (stub + live sweep)
├── scripts/language_salience_probe.py  # TP-007 language-adherence probe (+ offline tests beside it)
├── scripts/reading_*.py    # reading and counting the agent's replies (+ tests beside them)
├── scripts/*               # also the measured runs of the shop's agent (see each file's header)
├── .node-version / .nvmrc   # the toolchain pin
├── index.html               # Vite's HTML entry
├── vite.config.ts           # base "/shop/", Tailwind, Vitest config
├── playwright.config.ts     # one PC and two phone sizes
├── vitest.setup.ts          # jest-dom matchers
├── PHOTO_SOURCES.md         # where the product photos come from
├── public/                  # copied verbatim into dist/
├── src/                     # the application (its folders: AGENTS.md, "Application overview")
└── tests/e2e/               # Playwright specs
```

## Product images

`public/products/<productId>.jpg`, one per product of the catalogue
(`falkor-chat/scripts/data/catalog.json`), 1500 × 1000. Where each comes from and its licence:
`PHOTO_SOURCES.md`; a new or replaced photo needs its row there. The server looks at the served
folder when it starts and gives the pages an `imageUrl`, or `null` for a product without a file;
the pages then show an empty frame that says so. A photo added later appears after a restart.

## This machine's shop

The shop runs here at `http://127.0.0.1:8001/shop`, reachable from this machine only, as the systemd user service
`graphmind-shop`. It is not part of `dev-env`, and it does not start by itself after a reboot or a crash.

```bash
dev-env/dev-env start                          # first: the shop needs the main database
~/.local/state/graphmind-ai-lab/shop/start.sh  # starts the shop (settings: run.sh beside it)
systemctl --user stop graphmind-shop           # stops it
```

Its log is `~/.local/state/graphmind-ai-lab/shop/shop.log`.

## Status

`salesperson@v10` is published in the live `reference` and `ws:demo` graphs. Which model answers is the operator's choice
(`falkor-chat/scripts/set_shop_model.sh`). Open items: `falkor-chat/docs/BACKLOG.md`. Constraints and conventions:
`AGENTS.md`.
