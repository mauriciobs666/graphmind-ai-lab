# dashboard — context for AI agents working here

View-only, owner-only web page (Python 3.12 stdlib server, one process, port 8300) showing only problems in three areas: Waiting
on you, Execution, Health. User-facing setup, the `DASHBOARD_*` table, exposure and owner steps: `README.md`. Requirements
`docs/requirements/dashboard.md`; design `docs/plans/dashboard.md`; open items `docs/BACKLOG.md`; record `docs/HISTORY.md`.
Live spec: `docs/DESIGN.md` (the code wins where plan and code differ).

## What is true now

- **Run everything with `dashboard/` as the working directory**, `.venv/bin/pytest -q` (venv from `setup.sh`). From the repo root
  pytest ignores this component's `testpaths` and walks into other components. The default run deselects `-m live`; live tests
  and `tests/live/measure_*.py` need Docker and start ephemeral containers only, never `falkordb-dev` or `ccg-falkordb`.
- `tests/`, `tests/live/` and `tests/fakes/` have no `__init__.py`, and `tests/fakes/` must not get one: tests import helpers
  as top-level modules (`from fakes import FakeCheck` resolves to `tests/fakes.py`; `tests/fakes/` holds the fake MCP/TCP
  servers, `fake_tcp` imported after a `sys.path` insert, `fake_mcp.py` run by path). Adding an `__init__.py` makes that directory shadow the module.
- **The page tests drive headless Chromium** (`tests/test_web_page.py`, skipped when none is found; the first navigation takes ~25 s,
  so one browser is shared per module). `tests/fixtures/state_kinds*.json` are generated: after changing a check's title or
  `detail` keys run `.venv/bin/python tests/gen_fixtures.py` and review the diff (a drift test fails otherwise); the page's lead and
  secondary lines depend on those shapes (`docs/DESIGN.md` §12). `tests/qa/screenshots.py` regenerates the sign-off images.
- **No `COORDGRAPH_*` in the environment**: `config.load` refuses to start with one (it would put foreign code on `sys.path`),
  and `run.sh` unsets them. Tests that need a clean env must not set one either.
- Plain `ruff check .` only; **do not run `ruff format .` across the tree** (it reformats files outside your change; some
  files carry `# fmt: skip`). Format only files you touch.
- Layout: `dashboard/config.py` (env only, the single budget formula), `model.py` (interfaces, `schemaVersion: 1`),
  `registry.py` (the one place a new `Check` is added), `scheduler.py` (single-flight checks, a hung check is replaced by an
  unreadable result, never carried over), `compose.py` (per request: a result older than 45 s or missing is an unreadable
  notice, never a clear), `server.py` (Host allowlist, caps, headers, `Watchdog`), `identity_ro.py`, `readonly.py`,
  `checks/*`, `web/*` (vanilla JS, `textContent` only). `deploy/dashboard.service` is a template, never installed by code.
- **Read-only is structural and guard-tested**: only `checks/probe_mcp.py` and `checks/gitdates.py` (read-only `git` verbs, scratch
  environment) may import `subprocess`, only `checks/coordination.py` and `readonly.py` `falkordb`, only `identity_ro.py` `wilib`.
  The read surface is the graph, the work-item registry, the repo's documents (opened non-blocking, regular files only) and `git` history. Never call `coordgraph.identity.load_identity`/`Store.read_state`
  (it takes the work-items flock and may write); `identity_ro.py` reads the journal and tracked file. A planted violation turns
  each guard red: when you add a legitimate use, extend the allowlist in the guard test deliberately.
- **Failure text never reaches `/api/state`**: only the fixed reason classes in `model.py`; raw stderr and exceptions go to the
  log. Free text (questions, status) goes through `waiting.free_text` (controls stripped, redacted, clipped to 600);
  paths/slugs/ids through `waiting.plain` (never redacted). Emphasis markers are stripped. Redaction is best effort (UUIDs, pure-letter/digit runs, `ASIA`
  keys, `Basic <base64>`, `Token <value>` and `password: value` are not masked; list in `README.md`).
- `DASHBOARD_TEST_SEAMS=1` plus `DASHBOARD_CYPHER_COMMAND`/`_CYPHER_ENV` make the cypher probe exec an arbitrary command. They
  must never appear in `run.sh` or `deploy/` (a guard test greps both); a seams-on service shows a permanent Health finding.
- The cypher probe builds its child environment from scratch (`PATH`=`DASHBOARD_PATH`, whose set entries must be their own realpath: no symlinks, so `/usr/bin` not `/bin`; `HOME`, `CYPHER_MCP_NO_AUTOBUILD=1`,
  host/port from `.mcp.json`); never forward `os.environ`. Any edit under `cypher-mcp/` makes it `image-not-built` until
  `cypher-mcp/build.sh` runs.
- The process exits non-zero when its oldest result is over 120 s old (dead poller; systemd restarts it). A timed-out check is
  re-stamped fresh each cycle on purpose; stamping only on success would restart the service on a hung dependency.
- The imports of `coordgraph`/`wilib` internals (`views.Q_*`, `needs_view.needs_for`, `drift.check`, `identity.Registry`,
  `wilib.events.fold`) are confined to `checks/` and `identity_ro.py`; the live tests run them against the real package. A
  public API is deferred (`docs/BACKLOG.md`).
- **Mutation-test on copies, never the tree**: copy `dashboard/` to a scratch directory (or `git stash`-free equivalent) to
  prove a test goes red; stale `.pyc` can hide an edit, so remove `__pycache__` in the copy.
- AC-7 (reaching the page from another LAN device through the Windows firewall) is an owner step recorded by `teco`/QA; it is
  not covered by any test here.
