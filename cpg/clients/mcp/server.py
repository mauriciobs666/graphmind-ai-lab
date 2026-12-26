"""The ``ccg`` MCP server (C-1001 P1-25b, P3 B4): stdio, the five tools ``ask``, ``resolve``, ``refresh``, ``raw_query``, ``preview``.

    cd cpg && .venv/bin/python -m clients.mcp.server

**Which system answers.** A tool's optional ``system`` argument, else the system of the project the session was opened in: ``CLAUDE_PROJECT_DIR``, looked up in ``ccg.projects`` (never the
server's working directory, which is this repository in every session). A project of no system is the typed error ``no-graph-for-project``, for all five tools, naming the systems that exist.
Only when ``CLAUDE_PROJECT_DIR`` is not set (other clients, tests) does ``CCG_SYSTEM`` apply (default: the default manifest's ``system``). A known system is read and rebuilt with its own manifest and root.

The rest of the configuration is the environment the client reads (``clients/common.py``): ``CCG_FALKORDB_HOST``/``CCG_FALKORDB_PORT``
(default ``127.0.0.1:6390``; 6379 is refused), ``CCG_MANIFEST``, ``CCG_REPO_ROOT`` and ``CCG_WORK_ROOT`` (manifest file, the directory its repository paths join to, and the work root for bundles,
preview records and the refresh lock; defaults ``ccg/system.yaml``, the monorepo root, ``cpg/.ccg-work``; a work root not named ``.ccg-work`` must be mode 0700), and the credentials directory of ``ccg.store.acl``. A configuration the client refuses stops the server at start, exit 2, with the typed error on stderr.

Each tool is a thin wrapper over :class:`clients.common.Client` (one per system, kept for the server's life: the interpretation cache of the plain-language front lives in it) (``docs/plans/connected-code-graph-p1-answers.md`` P1-25 (1)-(9)); no rule is re-implemented here:

* **Previews** (P3 B4): ``preview`` creates (``change``: ``{repo, base, head | patch}``) or drops (``drop``: the id) one; ``ask`` reads one through its request's ``overlay`` field, ``resolve``
  and ``raw_query`` through an ``overlay`` argument. A preview that is gone is the typed error ``preview-expired``.
* ``ask`` returns the canonical answer bytes (``ccg.answer.dumps``) as its one text content, validated first (``render_answer``), so ``notices`` is in it (``-answer-spec2.md`` §5.1).
* ``resolve``, ``refresh`` and ``raw_query`` return :func:`clients.common.dump_json` of the client's result: the bytes the CLI prints, without its newline.
* A typed failure is a tool error (``isError``) whose one text content is the CLI's error payload ``{"error": {"code", "message", "detail"?}}``; an invalid answer is
  ``invalid-answer`` and anything unanticipated is ``internal-error`` naming only the exception type. Nothing leaves as a traceback.
* **The arguments are declared ``Any``**, so FastMCP does no type coercion (``timeoutMs: true`` never becomes 1, ``cacheBypass: "yes"`` never becomes ``True``) and
  ``Client`` is the one validator: a wrong type is the typed ``bad-request``. Two FastMCP behaviours remain: a missing required argument (``anchor``, ``cypher``) is
  FastMCP's own error text, and an argument sent as a JSON *string* holding an object or array is parsed first (FastMCP's ``pre_parse_json``; a scalar string is not).
* The transport is stdio only: the server opens no listening socket (``-egress-spec3.md`` §10.1; ``tests/test_no_network.py``).
"""
from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

from ccg import answer, projects
from clients import common
from clients.common import BadRequest, Client, ClientError

NAME = "ccg"
INSTRUCTIONS = ("Connected code graph: impact, depends-on, tests-for-change, test-map and review answers over the local store. ask takes a structured request {useCase, anchor} "
                "(useCase impact, depends-on, tests-for-change, test-map or review; the two test ones answer a testMap section, not items; a review is asked of a change anchor with the overlay of its preview, "
                "optional showExisting, and answers the impact walk plus a review section); resolve lists an anchor's candidates; refresh rebuilds the system; raw_query runs read-only Cypher as the "
                "ccg_raw_<system> role; preview builds a preview of a change (or drops one), which ask (request field overlay), resolve and raw_query (argument overlay) "
                "then read instead of the live graph. A call without system answers for the project the session was opened in; no-graph-for-project means ccg serves none there and names the systems it "
                "does serve: pass one as the system argument only to ask about it on purpose. Results are canonical JSON; errors are {\"error\": {code, message}}.")

ClientFactory = Callable[[str | None], Client]
#: the most systems whose client the server keeps (a tool's ``system`` argument is caller-chosen); past it the least recently used goes. The interpretation cache each client holds is
#: bounded on its own (``ccg.front.cache.MAX_ENTRIES``).
MAX_CLIENTS = 8
#: the folder the session was opened in (Claude Code sets it for the servers it starts)
PROJECT_DIR = "CLAUDE_PROJECT_DIR"


class NoGraphForProject(ClientError):
    """The session's project belongs to no system ccg serves. ``detail`` names the project and the systems that exist."""
    code = "no-graph-for-project"


class UnknownSystem(ClientError):
    """The call names a system ccg does not serve. ``detail`` names it and the systems that exist."""
    code = "unknown-system"


def project_system() -> str | None:
    """The system of a call that names none: the one of the session's project, or ``None`` when no project directory is set (the client then takes ``CCG_SYSTEM``)."""
    directory = os.environ.get(PROJECT_DIR)
    if directory is None:
        return None
    if not os.path.isabs(directory):
        raise BadRequest(f"{PROJECT_DIR} is not an absolute path")
    try:
        found = projects.find(directory)
        systems = [p.system for p in projects.known()]
    except projects.ProjectsError as exc:
        raise BadRequest(f"the project's system cannot be looked up from {PROJECT_DIR}: {exc}"[:300]) from None
    if found is None:
        raise NoGraphForProject(f"ccg has no graph for this project; the systems that exist: {', '.join(systems)}. To ask about one of them on purpose, name it in the system argument.",
                                detail={"project": directory, "systems": systems})
    return found.system


def client_of(system: str | None) -> Client:
    """The client of ``system`` (``None``: ``CCG_SYSTEM``, else the default manifest's), reading a known system's own manifest and root. A name no manifest has is
    :class:`UnknownSystem`, except the configured ``CCG_SYSTEM``: a process that only answers needs the graph and not the manifest."""
    name = common.resolve_system(system)
    try:
        known = projects.known()
    except projects.ProjectsError as exc:
        raise BadRequest(f"the systems ccg serves cannot be read: {exc}"[:300]) from None
    project = next((p for p in known if p.system == name), None)
    if project is None and system is not None and system != os.environ.get("CCG_SYSTEM"):
        systems = [p.system for p in known]
        raise UnknownSystem(f"ccg serves no system {name!r}; the systems that exist: {', '.join(systems)}", detail={"system": name, "systems": systems})
    return Client(name) if project is None else Client(name, manifest=project.manifest, repo_root=project.root)


class _Clients:
    """One client per system for the life of the server, so the plain-language front's in-memory interpretation cache survives between calls (a client per call would
    never hit it). Nothing else of a client is call state: each ``ask`` opens its own reader and model run. A factory that raises memoizes nothing."""

    def __init__(self, factory: ClientFactory, limit: int = MAX_CLIENTS):
        self._factory, self._limit = factory, limit
        self._lock = threading.Lock()
        self._clients: dict[str | None, Client] = {}

    def __call__(self, system: Any) -> Client:
        if not (system is None or isinstance(system, str)):
            return self._factory(system)                        # the client refuses it (bad-request); an unhashable value is never a key
        with self._lock:
            client = self._clients.pop(system, None)           # popped and re-inserted: a hit is the newest, so the least recently used goes first
            if client is None:
                client = self._factory(system)
            self._clients[system] = client
            while len(self._clients) > self._limit:
                del self._clients[next(iter(self._clients))]
            return client


def _overlay_kw(overlay: Any) -> dict[str, Any]:
    """``{"overlay": value}`` only when the caller sent one: the live-graph call keeps the P1 call shape (the client validates the value)."""
    return {} if overlay is None else {"overlay": overlay}


def _ok(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=False)


def _error(payload: dict[str, Any]) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=common.dump_json(payload))], isError=True)


def _call(produce: Callable[[], str]) -> CallToolResult:
    """Run one client operation and map every failure to the typed error payload the CLI prints (same codes, same value-free messages)."""
    try:
        return _ok(produce())
    except ClientError as exc:
        return _error(exc.payload())
    except answer.AnswerError:
        return _error({"error": {"code": "invalid-answer", "message": "the answer does not validate; nothing was returned"}})
    except Exception as exc:  # noqa: BLE001 - the backstop: a tool never answers with a traceback or a driver's text
        return _error({"error": {"code": "internal-error", "message": f"unexpected failure ({type(exc).__name__})"}})


def build_server(client_factory: ClientFactory = client_of) -> FastMCP:
    """The FastMCP server whose five tools use ``client_factory(system)`` (default: :func:`client_of`, configured from the environment), built once per system and kept
    (:class:`_Clients`). ``system`` is the tool's argument, else :func:`project_system`."""
    server = FastMCP(NAME, instructions=INSTRUCTIONS)
    clients = _Clients(client_factory)

    def client_for(system: Any) -> Client:
        return clients(project_system() if system is None else system)

    @server.tool()
    def ask(request: Any = None, question: Any = None, cacheBypass: Any = False, overlay: Any = None, system: Any = None) -> CallToolResult:  # noqa: N803 - the answer spec's field name
        """Answer a structured request {"useCase": "impact" | "depends-on" | "tests-for-change" | "test-map" | "review", "anchor": {...}} or a plain-language question (exactly one). A question in free prose is read by a model, which can cost money when the owner chose a hosted one: put no source code into it, or use a structured request, which needs none. Returns the canonical
        answer JSON; for a change anchor (repo + base/head or patch; request field overlay: a preview of that change) it returns {"answer", "change"}: the change report (anchors, deleted, new, notMapped, the preview used) beside the answer. A tests-for-change or test-map request on a symbol or location anchor may carry possibleTestsWindow {offset, limit} (limit 1 to 2000) to page the possible tests the default answer cuts at 200 (the answer then carries possibleTestsTotal). A review (change anchor, request field overlay: the change's preview, optional showExisting: true) is a schema 1.4 answer with a review section. cacheBypass (default false) is for the question path and has no effect on a structured request. A top-level overlay argument is refused (bad-request): the preview id goes inside request. An anchor that is not exactly one candidate is
        the typed error anchor-ambiguous/anchor-unresolved carrying the candidates; another use case, or a request scope, is not-built."""
        if overlay is not None:                                                      # not an ask argument: it would be dropped and the live graph would answer
            return _error({"error": {"code": "bad-request", "message": "overlay is not an argument of ask: put the preview id in the request's overlay field"}})
        if common.is_change_request(request) and question is None:                  # P3 B6: the change report beside the answer
            return _call(lambda: common.render_change_ask(*client_for(system).ask_with_change(request), "json"))
        return _call(lambda: common.render_answer(client_for(system).ask(request, question=question, cache_bypass=cacheBypass), "json"))

    @server.tool()
    def resolve(anchor: Any, overlay: Any = None, system: Any = None) -> CallToolResult:
        """List the candidates of an anchor with their ids. The anchor is {"kind": "symbol", "repo", "qname"}, {"kind": "name", "name", "repo"?},
        {"kind": "location", "repo", "path", "line"? | "symbol"?}, {"kind": "contract", "key", "contractKind"?} or {"kind": "config", "repo", "path", "keyPath"?}. overlay (optional) is a preview id: resolve in it, not in the live graph."""
        return _call(lambda: common.dump_json(client_for(system).resolve(anchor, **_overlay_kw(overlay))))

    @server.tool()
    def refresh(scope: Any = None, system: Any = None) -> CallToolResult:
        """Rebuild the system from its local clones; scope is a list of repoIds to rebuild (default: all). Returns the refresh summary."""
        return _call(lambda: common.dump_json(client_for(system).refresh(scope)))

    @server.tool()
    def raw_query(cypher: Any, timeoutMs: Any = None, overlay: Any = None, system: Any = None) -> CallToolResult:  # noqa: N803 - camelCase like every request field
        """Read-only Cypher (GRAPH.RO_QUERY) on the live graph as the ccg_raw_<system> role; the database refuses a write. timeoutMs defaults to the pinned
        TIMEOUT_MAX and the server refuses a larger one; a time limit bounds wall time, not memory. Available to the local OS user in P1 (access control is P4). overlay (optional) is a preview id, the one an answer's
        recipe.overlay names: the query then runs on that preview's graph, not the live one (replaying a preview answer's recipe)."""
        return _call(lambda: common.dump_json(client_for(system).raw_query(cypher, timeout_ms=timeoutMs, **_overlay_kw(overlay))))

    @server.tool()
    def preview(change: Any = None, drop: Any = None, system: Any = None) -> CallToolResult:
        """Build or drop a preview (exactly one argument). change is {"repo", "base", "head"} or {"repo", "base", "patch"} (patch: the text of a unified diff applied to base):
        both sides are assembled in full and the head side is loaded into its own graph; the result holds its id, to pass as ask's request field overlay (or resolve's and
        raw_query's argument). The build can take many minutes. At most two previews are kept per system: a third retires the least recently used. drop is a preview id."""
        def run() -> str:
            if (change is None) == (drop is None):
                raise common.BadRequest("preview takes change (create) or drop, one of them")
            client = client_for(system)
            return common.dump_json(client.preview_create(change) if change is not None else client.preview_drop(drop))
        return _call(run)

    return server


def main() -> int:
    try:
        try:
            system = project_system()
        except NoGraphForProject as exc:             # still served: each call gets the error, or names a system on purpose
            system = exc.detail["systems"][0]
        client_of(system)                           # validate the configuration (system, endpoint) before serving; opens no connection
    except ClientError as exc:
        sys.stderr.write(common.dump_json(exc.payload()) + "\n")
        return 2
    build_server().run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
