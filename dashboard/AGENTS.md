# dashboard — context for AI agents working here

View-only, owner-only web page (Python 3.12 stdlib server, one process, port 8300): the Summary shows only problems in three
areas (Waiting on you, Execution, Health); the Initiatives page (`#initiatives`, same document and poll) lists every registered
feature with its stage. User-facing setup, the `DASHBOARD_*` table, exposure and owner steps: `README.md`. Requirements
`docs/requirements/dashboard.md`, `docs/requirements/dashboard-initiatives.md`; design `docs/plans/dashboard.md`,
`docs/plans/dashboard4.md`; open items `docs/BACKLOG.md`; record `docs/HISTORY.md`.
Live spec: `docs/DESIGN.md` (the code wins where plan and code differ).

## What is true now

- **Run everything with `dashboard/` as the working directory**, `.venv/bin/pytest -q` (venv from `setup.sh`). From the repo root
  pytest ignores this component's `testpaths` and walks into other components. The default run deselects `-m live`; live tests
  and `tests/live/measure_*.py` need Docker and start ephemeral containers only, never `falkordb-dev` or `ccg-falkordb`.
- `tests/`, `tests/live/` and `tests/fakes/` have no `__init__.py`, and `tests/fakes/` must not get one: tests import helpers
  as top-level modules (`from fakes import FakeCheck` resolves to `tests/fakes.py`; `tests/fakes/` holds the fake MCP/TCP
  servers, `fake_tcp` imported after a `sys.path` insert, `fake_mcp.py` run by path). Adding an `__init__.py` makes that directory shadow the module.
- **The shop's spending record** (`checks/shop_spend.py`, source `shop-spend`) is another component's SQLite file, read `mode=ro`;
  its contract is `falkor-chat/server/falkorchat/spend_schema.sql`, whose views hold the only definition of a total.
- **Page 2 state and controls.** The remembered view is the one `localStorage` key `dashboard.initiatives.view.v1` (read at load,
  every field checked against its control's set); the controls are static HTML outside rows. `index.html` and the scripts are held
  to an exact structural allowlist (`tests/webscan.py`, run by `tests/test_web_page.py`): a new element, link, control or request
  path is a deliberate edit of that allowlist and the live spec's section 12. `Initiatives.valid` is a strict gate (2,000 rows,
  field caps); a row field added in `model.py` needs the gate, the fixtures and `docs/DESIGN.md` section 2.5.
- **The page tests drive headless Chromium** (`tests/test_web_page.py`, skipped when none is found; the first navigation takes ~25 s,
  so one browser is shared per module). `tests/fixtures/state_kinds*.json` and `state_initiatives*.json` are generated: after changing a check's title or
  `detail` keys run `.venv/bin/python tests/gen_fixtures.py` and review the diff (a drift test fails otherwise); the page's lead and
  secondary lines depend on those shapes (`docs/DESIGN.md` §12). `tests/qa/screenshots.py`, `screenshots_guidance.py` and `screenshots_initiatives.py` regenerate the sign-off images.
- **No `COORDGRAPH_*` in the environment**: `config.load` refuses to start with one (it would put foreign code on `sys.path`),
  and `run.sh` unsets them. Tests that need a clean env must not set one either.
- Plain `ruff check .` only; **do not run `ruff format .` across the tree** (it reformats files outside your change; some
  files carry `# fmt: skip`). Format only files you touch.
- Layout: `dashboard/config.py` (env only, the single budget formula), `model.py` (interfaces, `schemaVersion: 1`),
  `registry.py` (the one place a new `Check` is added; `initiatives` is the one check with no area), `scheduler.py` (single-flight checks, a hung check is replaced by an
  unreadable result, never carried over), `compose.py` (per request: a result older than 45 s or missing is an unreadable
  notice, never a clear), `server.py` (Host allowlist, caps, headers, `Watchdog`), `identity_ro.py`, `readonly.py`,
  `checks/*` (`initiatives.py` builds page 2's rows from `efforts.py`, pure stage/link rules, and `gitdates.py`, last-changed
  dates), `web/*` (vanilla JS, `textContent` only; `initiatives.js` is page 2's gate and view). It starts with `dev-env/dev-env start` in
  the transient user unit `graphmind-dashboard`, whose settings live in `dev-env/devenv/launch.py` (`DASHBOARD_PROPERTIES`; tests in `dev-env/tests/unit/`): no unit file, nothing
  starts by itself. Log: `~/.local/state/graphmind-ai-lab/dashboard.log`, not the journal. It stops with `dev-env/dev-env stop`.
- **Read-only is structural and guard-tested**: only `checks/probe_mcp.py` and `checks/gitdates.py` (read-only `git` verbs pinned in
  `ALLOWED_VERBS`, scratch environment, configured filter drivers neutralised, `git` found on `DASHBOARD_PATH`) may import `subprocess`, only `checks/coordination.py` and `readonly.py` `falkordb`, only `checks/shop_spend.py` `sqlite3`, only `identity_ro.py` `wilib`.
  The read surface is the graph, the work-item registry, the spending record, the repo's documents (opened non-blocking, regular files only) and `git` history. Never call `coordgraph.identity.load_identity`/`Store.read_state`
  (it takes the work-items flock and may write); `identity_ro.py` reads the journal and tracked file. A planted violation turns
  each guard red: when you add a legitimate use, extend the allowlist in the guard test deliberately.
- **Failure text never reaches `/api/state`**: only the fixed reason classes in `model.py`; raw stderr and exceptions go to the
  log. Free text (questions, status) goes through `waiting.free_text` (controls stripped, redacted, clipped to 600);
  paths/slugs/ids through `waiting.plain` (never redacted). Emphasis markers are stripped. Redaction is best effort (UUIDs, pure-letter/digit runs, `ASIA`
  keys, `Basic <base64>`, `Token <value>` and `password: value` are not masked; list in `README.md`).
- `DASHBOARD_TEST_SEAMS=1` plus `DASHBOARD_CYPHER_COMMAND`/`_CYPHER_ENV` make the cypher probe exec an arbitrary command. They
  must never appear in `run.sh` (a guard test greps it) or in what `dev-env start` passes (it passes exactly six `DASHBOARD_*` keys, tested there; any other key keeps its default); a seams-on service shows a permanent Health finding.
- The cypher probe builds its child environment from scratch (`PATH`=`DASHBOARD_PATH`, whose set entries must be their own realpath: no symlinks, so `/usr/bin` not `/bin`; `HOME`, `CYPHER_MCP_NO_AUTOBUILD=1`,
  host/port from `.mcp.json`); never forward `os.environ`. Any edit under `cypher-mcp/` makes it `image-not-built` until
  `cypher-mcp/build.sh` runs.
- The process exits non-zero when its oldest result is over 120 s old (dead poller; its unit restarts it, 5 starts in 300 s at most). A timed-out check is
  re-stamped fresh each cycle on purpose; stamping only on success would restart the service on a hung dependency.
- The imports of `coordgraph`/`wilib` internals (`views.Q_*`, `needs_view.needs_for`, `drift.check`, `identity.Registry`,
  `wilib.events.fold`) are confined to `checks/` and `identity_ro.py`; the live tests run them against the real package. A
  public API is deferred (`docs/BACKLOG.md`).
- **Mutation-test on copies, never the tree**: copy `dashboard/` to a scratch directory (or `git stash`-free equivalent) to
  prove a test goes red; stale `.pyc` can hide an edit, so remove `__pycache__` in the copy.
- AC-7 (reaching the page from another LAN device) is an owner step recorded by `teco`/QA; it is
  not covered by any test here.
