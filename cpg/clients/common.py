"""What every ``ccg`` client shares (C-1001 P1-25a): system and endpoint resolution, the asker's identity, the four client operations, and the one raw connection.

Contract: ``docs/plans/connected-code-graph-p1-answers.md`` P1-25 behaviours (1)-(5), (8), (9); ``-answer-spec2.md`` §2 (``cacheBypass``), §4.1 (no depth bound),
§5.1 (the flow notice is never dropped); ``-egress-spec3.md`` §10.1 (this is the one client module that opens ``raw_query``'s ``ccg_raw_<s>`` connection).
The CLI (``clients/cli/main.py``) and the MCP server (``clients/mcp/server.py``) are thin wrappers over :class:`Client`; neither re-implements a rule below, and both print
:func:`dump_json` for every result that is not an answer.

* **Structured request.** ``{"useCase": "impact" | "depends-on" | "tests-for-change" | "test-map", "anchor": {...}}`` (:func:`parse_request`; ``scope`` and a depth bound are not part of P1). The anchor is one of
  ``{"kind": "symbol", "repo", "qname"}``, ``{"kind": "name", "name", "repo"?}``, ``{"kind": "location", "repo", "path", "line"? | "symbol"?}``,
  ``{"kind": "contract", "key", "contractKind"?}`` or ``{"kind": "config", "repo", "path", "keyPath"?}``. Any other key, use case or kind is a typed error, never a default.
  An anchor that does not resolve to exactly one candidate is a typed ``anchor-ambiguous``/``anchor-unresolved`` error carrying the candidates (``resolve`` lists them);
  the answer's own ambiguous/unresolved documents belong to the plain-language front (P1-26).
* **Plain-language question.** :meth:`Client.ask` takes ``question=`` and hands it to the ``front`` seam, ``front(question, reader=..., cache_bypass=...) -> canonical answer``.
  ``front=`` injects one; by default the client builds ``ccg.front.Front`` (imported lazily, P1-26) over the default manifest's repoIds (:func:`system_repos`), whose builder
  opens a fresh engine reader. A front's ``precheck(question)``, when it has one, runs before any reader opens. The front's ``NotBuiltAsk`` (a diff, a stack trace,
  an unbuilt use case, a scope, two anchors) is the typed ``not-built`` error with the front's ``detail`` (the request
  echoed); free prose goes to the interpreter through the egress broker, and a model that cannot be reached (no broker, a latched one, a refusal) is the typed ``model-unavailable``. The front builds the ``ambiguous`` and ``unresolved`` documents (``options`` with ``rank``). ``cache_bypass`` reaches the front and has no effect on a
  structured request, nothing records it there (spec2 §2).
* **Validate first, render only a valid document** (8): :meth:`Client.ask` validates what the builder or the front returned before it leaves, and :func:`render_answer` validates
  before it calls a renderer.
* **The flow notice is never dropped** (9): the canonical document is returned unchanged, so ``notices`` is in it; the text and Markdown forms are ``ccg.render.render_text`` and
  ``render_markdown``, which print it.
* **raw_query** (4): ``GRAPH.RO_QUERY`` on the live graph as ``ccg_raw_<system>`` and no other credential; the database, not this module, refuses a write (the role holds no
  ``GRAPH.QUERY`` or ``GRAPH.PROFILE``). A time limit is sent on every call (default ``ccg.engine.config.QUERY_TIMEOUT_MS``, the pinned instance's ``TIMEOUT_MAX``); the server refuses
  a larger one, and the raw role cannot read ``TIMEOUT_MAX`` to check. The connection's socket timeout is the limit plus :data:`SOCKET_MARGIN_S`, so the server's own timeout
  answers first; a reply of ``RESULTSET_SIZE`` rows may have been cut short by the server and is a typed error, never presented as complete. A time limit bounds wall time, not memory.
* **Previews** (P3 B4, ``docs/plans/connected-code-graph-p3.md`` §3.2): :meth:`Client.preview_create` / :meth:`Client.preview_drop` build and remove one as the ``build`` user; a request's ``overlay`` (``ask``) or an
  ``overlay`` argument (``resolve``, ``raw_query``) reads that preview's graph instead of the live one, and an answer's ``recipe.overlay`` names it. The record (state, last use, cap = the manifest's ``previewCap``, expiry) is ``ccg.previews``, made before the build;
  a preview absent from the store is :class:`PreviewExpired`. A change-anchor ask with an overlay is answered from the preview's base and head graphs (:meth:`Client.ask_change`); the clients print its change report beside the answer.
* **Overrides** (P3 T6): ``CCG_MANIFEST`` (the system manifest, default ``ccg/system.yaml``), ``CCG_REPO_ROOT`` (the directory every manifest repository ``path`` is joined to, default the monorepo root)
  and ``CCG_WORK_ROOT`` (the bundle store, the preview records and the single-flight lock, default ``cpg/.ccg-work``); the CLI's ``--manifest``/``--work-root``/``--repo-root`` set them for one run.
  :meth:`Client.refresh`, :meth:`Client.preview_create`, ``resolve_system``, :func:`system_repos`, :func:`system_preview_cap` and the change anchor's repository path all read the same three.
  Unset behaves as before; a set-but-empty variable or flag is a ``bad-request``, never the default. A work root not named ``.ccg-work`` is a key area and is refused unless it is an existing directory of mode 0700 owned by the caller (:func:`work_root_path`).
* **Identity** (5): the asker is the launching OS user (:func:`asker`). Access control is P4 (FR-24): in P1 ``raw_query`` is open to the local user.
* **Network** (7): the client opens a socket to FalkorDB only (``CCG_FALKORDB_HOST``/``CCG_FALKORDB_PORT``, default ``127.0.0.1:6390``; port 6379 is refused).
* **Store failures are typed and value-free:** an unreachable store is ``store-error`` naming the exception type only; a refused credential (the driver's
  ``AuthenticationError``) is ``store-auth`` naming the role, so an operator checks the credentials, not the network. Neither carries the driver's text.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pwd
import stat
import threading
import time
from pathlib import Path
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ccg import answer, atrest, previews, sysname
from ccg import change as change_mod
from ccg.engine import anchors as A
from ccg.engine import config, review
from ccg.engine import tests_map
from ccg.engine.answer_build import build_answer
from ccg.engine.reader import CypherReader, GraphMissing, ReaderError
from ccg.manifest import ManifestError, load_manifest
from ccg.render import render_markdown, render_text
from ccg.staleness import TRIGGERS
from ccg.store import acl
from ccg.store import loader as L

#: the default system manifest (where ``ccg.refresh`` takes it from); ``ccg.refresh`` itself is imported inside :meth:`Client.refresh` so the clients load no broker module at run time
DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "ccg" / "system.yaml"
#: the monorepo root, where each manifest repository ``path`` is joined by default (``ccg.refresh``'s ``CPG.parent``); fixed by this file's location, never by a manifest's
MONOREPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 6390
#: the structured use cases: the two walk columns, the two test-map ones (P3 C5b; ``ccg.answer.TEST_USE_CASES``, answered by ``ccg.engine.tests_map``) and the review of a preview (P3 D2b,
#: ``ccg.engine.review``: a ``change`` anchor with ``overlay`` only)
USE_CASES = ("impact", "depends-on", *answer.TEST_USE_CASES, answer.REVIEW_USE_CASE)
FORMATS = ("json", "text", "markdown")
_ANCHOR_KEYS = {
    "symbol": ({"repo", "qname"}, set()),
    "name": ({"name"}, {"repo"}),
    "location": ({"repo", "path"}, {"line", "symbol"}),
    "contract": ({"key"}, {"contractKind"}),
    "config": ({"repo", "path"}, {"keyPath"}),
}
#: seconds added to the query time limit to form the raw connection's socket timeout (the server's timeout must fire before the socket's)
SOCKET_MARGIN_S = 5


class ClientError(RuntimeError):
    """A typed, value-free failure every client reports the same way: ``code`` is the machine-readable kind, ``detail`` extra JSON-able context."""

    code = "client-error"

    def __init__(self, message: str, *, detail: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.detail = dict(detail or {})

    def payload(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": str(self), **({"detail": self.detail} if self.detail else {})}}


class BadRequest(ClientError):
    code = "bad-request"


class NotBuilt(ClientError):
    """A use case, input or surface P1 does not build. Never answered with an empty answer."""
    code = "not-built"


class AnchorNotResolved(ClientError):
    """The anchor is not exactly one candidate; ``detail`` lists the status and the candidates (what ``resolve`` returns)."""

    def __init__(self, message: str, *, status: str, detail: Mapping[str, Any]):
        super().__init__(message, detail=detail)
        self.code = f"anchor-{status}"


class StoreError(ClientError):
    code = "store-error"


class StoreAuthError(ClientError):
    """The store refused a role's credential (wrong or rotated password, disabled user): an operator checks the credentials, not the network. Value-free."""
    code = "store-auth"


class NoCredentials(ClientError):
    code = "no-credentials"


class ModelUnavailable(ClientError):
    """The model behind the plain-language front could not be called: no broker, a latched broker, an egress refusal, an unusable endpoint. There is no direct fallback."""
    code = "model-unavailable"


class RawRefused(ClientError):
    """The database refused the raw query (a write, ``GRAPH.QUERY``, ``GRAPH.PROFILE``, a permission, a time limit above ``TIMEOUT_MAX``)."""
    code = "raw-refused"


class ResultTooLarge(ClientError):
    """The reply filled the server's ``RESULTSET_SIZE``, so it may be truncated (as ``CypherReader`` treats it); narrow the query or add ``LIMIT``."""
    code = "result-too-large"


class RefreshFailed(ClientError):
    code = "refresh-failed"


class RefreshRunning(ClientError):
    """Another refresh of this system holds the single-flight lock; nothing was run. Scripts match the code (the CLI exits 75)."""
    code = "refresh-running"


class BaseNotBuiltError(ClientError):
    """The live snapshot was not built from the base of a change (a unit's tree at the base, or a patch's old lines, differ from the built ones). ``detail['units']`` names
    the units; refresh the system or build a preview (B3/B4); nothing is answered from the old side."""
    code = "base-not-built"


class PreviewExpired(ClientError):
    """The preview is not in the store: its ``EXPIRE`` passed, it was dropped or retired, or it was never created. Build it again (``preview`` create)."""
    code = "preview-expired"


class PreviewFailed(ClientError):
    """A preview could not be built or loaded (``detail`` is empty: the message names the failure class, never a path or a value read)."""
    code = "preview-failed"


class NoChangedSymbols(ClientError):
    """A change that meets no analysed symbol: there is nothing to walk. ``detail["change"]`` is the report of what it found (new, not mapped, ...)."""
    code = "no-changed-symbols"


# --------------------------------------------------------------------------------------------- system, endpoint, identity

ENV_MANIFEST, ENV_WORK_ROOT, ENV_REPO_ROOT = "CCG_MANIFEST", "CCG_WORK_ROOT", "CCG_REPO_ROOT"


def _override(env: Mapping[str, str], var: str) -> str | None:
    """The value of override ``var``: ``None`` when it is unset (the default applies); a set-but-empty value is :class:`BadRequest`, never the default, so a gate with an accidentally empty
    variable cannot fall back to the live manifest, checkouts or work root."""
    value = env.get(var)
    if value is not None and not value.strip():
        raise BadRequest(f"{var} is set but empty; unset it to use the default")
    return value


def manifest_path(env: Mapping[str, str] | None = None) -> Path:
    """The system manifest: ``CCG_MANIFEST`` when set (empty is refused), else :data:`DEFAULT_MANIFEST`. Not read here: ``load_manifest`` validates it (schema, relative normalised repository paths)."""
    value = _override(os.environ if env is None else env, ENV_MANIFEST)
    return Path(value).absolute() if value is not None else DEFAULT_MANIFEST


def repo_root_path(env: Mapping[str, str] | None = None) -> Path:
    """The directory repository ``path``s are joined to: ``CCG_REPO_ROOT`` when set (it must be an existing directory), else the monorepo root (what ``ccg.refresh`` defaults to).
    Never derived from the manifest's location, so a manifest copy elsewhere still reads the real checkouts."""
    value = _override(os.environ if env is None else env, ENV_REPO_ROOT)
    if value is None:
        return MONOREPO_ROOT
    root = Path(value).absolute()
    if not root.is_dir():
        raise BadRequest(f"{ENV_REPO_ROOT} is not an existing directory")
    return root


def work_root_path(env: Mapping[str, str] | None = None) -> Path:
    """The work root: ``CCG_WORK_ROOT`` when set, else ``atrest.WORK_ROOT``. A root not named ``.ccg-work`` is a key area to ``ccg.atrest`` (its own root is checked, not only what is under it),
    so it is refused here unless it is an existing real directory of mode 0700 owned by the caller; a root named ``.ccg-work`` is as the default is (created private on first use)."""
    value = _override(os.environ if env is None else env, ENV_WORK_ROOT)
    if value is None:
        return atrest.WORK_ROOT
    root = Path(value).absolute()
    if root.name != atrest.WORK_ROOT.name:
        try:
            st = os.lstat(root)
        except OSError:
            raise BadRequest(f"{ENV_WORK_ROOT} must be named {atrest.WORK_ROOT.name!r} or be an existing directory of mode 0700") from None
        if not stat.S_ISDIR(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o700 or st.st_uid != os.getuid():
            raise BadRequest(f"{ENV_WORK_ROOT} must be named {atrest.WORK_ROOT.name!r} or be a directory of mode 0700 owned by the caller")
    return root


def resolve_system(explicit: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """The system the client works on: the explicit name, else ``CCG_SYSTEM``, else the default manifest's ``system``. Always a name ``check_system_name`` accepted."""
    env = os.environ if env is None else env
    if explicit is not None and (not isinstance(explicit, str) or not explicit):     # "", {}, 0 are a caller's mistake, never "use the default"
        raise BadRequest("system is a non-empty string")
    name = explicit or env.get("CCG_SYSTEM")
    if not name:
        try:
            name = load_manifest(manifest_path(env)).system
        except (ManifestError, OSError) as exc:
            raise BadRequest(f"no system given and the default manifest is unusable ({type(exc).__name__})") from None
    try:
        return sysname.check_system_name(name)
    except sysname.SystemNameError as exc:
        raise BadRequest(f"invalid system name ({exc})"[:200]) from None


def system_repos(system: str, manifest: str | Path | None = None) -> tuple[str, ...]:
    """The repoIds of ``system`` from ``manifest`` (default: :func:`manifest_path`, the one ``ccg.refresh`` builds from), or ``()`` when that manifest is unusable or names another system."""
    try:
        manifest = load_manifest(manifest if manifest is not None else manifest_path())
    except (ManifestError, OSError):
        return ()
    return tuple(r.repo_id for r in manifest.repos) if manifest.system == system else ()


def system_preview_cap(system: str, manifest: str | Path | None = None) -> int:
    """``policy.previewCap`` of ``manifest`` (default: :func:`manifest_path`) for ``system``: the smallest over its repositories (the cap bounds memory, so the strictest repository wins), or
    :data:`previews.DEFAULT_CAP` when that manifest is unusable or names another system."""
    try:
        manifest = load_manifest(manifest if manifest is not None else manifest_path())
    except (ManifestError, OSError):
        return previews.DEFAULT_CAP
    caps = [r.policy.preview_cap for r in manifest.repos]
    return min(caps) if manifest.system == system and caps else previews.DEFAULT_CAP


def endpoint(env: Mapping[str, str] | None = None) -> tuple[str, int]:
    """``(host, port)`` of FalkorDB from ``CCG_FALKORDB_HOST``/``CCG_FALKORDB_PORT`` (default ``127.0.0.1:6390``); port 6379 (``falkordb-dev``) is refused."""
    env = os.environ if env is None else env
    host = env.get("CCG_FALKORDB_HOST") or DEFAULT_HOST
    raw = env.get("CCG_FALKORDB_PORT") or str(DEFAULT_PORT)
    try:
        port = int(raw)
    except ValueError:
        raise BadRequest("CCG_FALKORDB_PORT is an integer") from None
    if not 1 <= port <= 65535:
        raise BadRequest("CCG_FALKORDB_PORT is a port number")
    if port == L.FORBIDDEN_PORT:
        raise BadRequest(f"port {L.FORBIDDEN_PORT} is falkordb-dev; ccg never connects to it")
    return host, port


def asker() -> str:
    """The launching OS user (P1's whole identity model; access control is P4, FR-24)."""
    uid = os.getuid()
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return f"uid:{uid}"


def _manifest_repo_path(repo_id: str, manifest: str | Path | None = None, root: str | Path | None = None) -> Path:
    """The local clone of ``repo_id``: ``manifest``'s repository path under ``root`` (defaults :func:`manifest_path` and :func:`repo_root_path`, as ``ccg.refresh`` resolves it; the root is never
    taken from the manifest's location). ``KeyError`` for an unknown id."""
    mf = load_manifest(manifest if manifest is not None else manifest_path())
    for r in mf.repos:
        if r.repo_id == repo_id:
            return (Path(root) if root is not None else repo_root_path()) / r.path
    raise KeyError(repo_id)


# --------------------------------------------------------------------------------------------- request parsing

def parse_request(request: Any) -> tuple[str, dict[str, Any]]:
    """``(use case, anchor spec)`` of a structured request, strictly: unknown keys, use cases and anchor kinds are errors (never ignored, never defaulted)."""
    if not isinstance(request, Mapping):
        raise BadRequest("a structured request is an object")
    unknown = set(request) - {"useCase", "anchor", "overlay", "showExisting", "possibleTestsWindow"}
    if "scope" in unknown:
        raise NotBuilt("a request scope is not built in this phase")
    if unknown:
        raise BadRequest("a structured request holds useCase, anchor and optionally overlay, showExisting and possibleTestsWindow only")
    use_case = request.get("useCase")
    if not isinstance(use_case, str):
        raise BadRequest("useCase is a string")
    if "showExisting" in request:
        if use_case != "review":
            raise BadRequest("showExisting belongs to a review request")
        if not isinstance(request["showExisting"], bool):
            raise BadRequest("showExisting is a boolean")
    if use_case not in USE_CASES:
        raise NotBuilt(f"the use case {use_case[:40]!r} is not built in this phase", detail={"built": list(USE_CASES)})
    spec = request.get("anchor")
    if not isinstance(spec, Mapping):
        raise BadRequest("anchor is an object")
    return use_case, dict(spec)


def check_window(request: Mapping[str, Any], use_case: str, spec: Mapping[str, Any]) -> dict[str, int] | None:
    """The request's ``possibleTestsWindow`` (``{"offset": int >= 0, "limit": 1..TESTS_WINDOW_MAX}``, nothing else), ``None`` when absent. It belongs to a ``tests-for-change`` or ``test-map``
    request on a symbol or location anchor; any other use case or anchor kind, and any malformed value, is :class:`BadRequest`."""
    if "possibleTestsWindow" not in request:
        return None
    if use_case not in answer.TEST_USE_CASES or spec.get("kind") not in ("symbol", "location"):
        raise BadRequest("possibleTestsWindow belongs to a tests-for-change or test-map request on a symbol or location anchor")
    w = request["possibleTestsWindow"]
    ints = isinstance(w, Mapping) and all(isinstance(w.get(k), int) and not isinstance(w.get(k), bool) for k in ("offset", "limit"))
    if not ints or set(w) != {"offset", "limit"} or w["offset"] < 0 or not 1 <= w["limit"] <= answer.TESTS_WINDOW_MAX:
        raise BadRequest(f"possibleTestsWindow is {{offset: a whole number from 0, limit: a whole number from 1 to {answer.TESTS_WINDOW_MAX}}}")
    return {"offset": w["offset"], "limit": w["limit"]}


def check_overlay(overlay: Any) -> str | None:
    """``overlay`` (a preview id) as given, ``None`` for none; anything that is not an overlay-id token is :class:`BadRequest`."""
    if overlay is None:
        return None
    try:
        sysname.overlay_key("x", overlay)
    except ValueError:
        raise BadRequest("overlay is a preview id (alphanumerics with single '-' separators)") from None
    return overlay


def _resolve_anchor(reader, spec: Mapping[str, Any]) -> A.Resolution:
    kind = spec.get("kind")
    if kind not in _ANCHOR_KEYS:
        raise BadRequest(f"anchor kind is one of {sorted(_ANCHOR_KEYS)}")
    need, may = _ANCHOR_KEYS[kind]
    keys = set(spec) - {"kind"}
    if not need <= keys or keys - need - may:
        raise BadRequest(f"a {kind} anchor holds {sorted(need)} and optionally {sorted(may)}")
    try:
        if kind == "symbol":
            return A.resolve_symbol(reader, spec["repo"], spec["qname"])
        if kind == "name":
            return A.resolve_symbol_by_name(reader, spec["name"], spec.get("repo"))
        if kind == "location":
            return A.resolve_location(reader, spec["repo"], spec["path"], spec.get("line"), spec.get("symbol"))
        if kind == "contract":
            return A.resolve_contract(reader, spec["key"], spec.get("contractKind"))
        return A.resolve_config(reader, spec["repo"], spec["path"], spec.get("keyPath"))
    except A.AnchorError as exc:
        raise BadRequest(f"unusable anchor: {exc}"[:200]) from None


def _resolve_file(reader, spec: Mapping[str, Any]) -> A.Resolution:
    try:
        return A.resolve_file_symbols(reader, spec["repo"], spec["path"])
    except A.AnchorError as exc:
        raise BadRequest(f"unusable anchor: {exc}"[:200]) from None


def anchor_json(anchor: Any) -> dict[str, Any]:
    """One resolved candidate as a plain JSON object with its ids (``type`` is the answer's anchor type)."""
    kind = {A.SymbolAnchor: "symbol", A.ContractAnchor: "contract", A.ConfigAnchor: "config"}[type(anchor)]
    body = dataclasses.asdict(anchor)
    return {"type": kind, **{_camel(k): v for k, v in body.items()}}


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(p.capitalize() for p in rest)


def resolution_json(res: A.Resolution) -> dict[str, Any]:
    out: dict[str, Any] = {"status": res.status, "candidates": [anchor_json(a) for a in (res.anchors or res.options)]}
    if res.status == "ambiguous":
        out["candidatesTotal"] = res.options_total
    for key, value in (("state", res.state), ("unitId", res.unit_id), ("reason", res.reason), ("via", res.via), ("detail", res.detail)):
        if value is not None:
            out[key] = value
    return out


# --------------------------------------------------------------------------------------------- render

def dump_json(value: Any) -> str:
    """A non-answer result (``resolve``, ``refresh``, ``raw_query``, an error payload) as the one JSON form every client prints: sorted keys, compact, UTF-8 text."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def render_answer(doc: dict, fmt: str) -> str:
    """``doc`` as ``json`` (the canonical bytes), ``text`` (``ccg.render.render_text``) or ``markdown``. The document is validated FIRST: an invalid one raises ``AnswerError``
    and no renderer runs. The notice is in every form (JSON: the field; text/markdown: the renderers' notice)."""
    answer.validate(doc)
    if fmt == "json":
        return answer.dumps(doc).decode("utf-8")
    if fmt == "text":
        return render_text(doc)
    if fmt == "markdown":
        return render_markdown(doc)
    raise BadRequest(f"format is one of {list(FORMATS)}")


def is_change_request(request: Any) -> bool:
    """A structured request whose anchor is a ``change`` (its clients print the change report beside the answer)."""
    return isinstance(request, Mapping) and isinstance(request.get("anchor"), Mapping) and request["anchor"].get("kind") == "change"


def render_change_report(report: Mapping[str, Any], fmt: str) -> str:
    """The change report as ``text`` or ``markdown``: the preview used (or ``no preview used``), then one heading per part (Changed symbols, Deleted, New, Not mapped)."""
    mark = "## " if fmt == "markdown" else ""
    used = f"preview {report['preview']}" if report.get("preview") not in (None, "none") else "no preview used"
    where = ", ".join(f"{k} {report[k][:12]}" for k in ("base", "head") if report.get(k))
    out = [f"{mark}Change ({used}{'; ' + where if where else ''})", ""]
    sym = lambda a: f"{a['qname']} ({a.get('path')}:{a.get('lineStart')}){' [' + a['side'] + ']' if a.get('side') else ''}"       # noqa: E731
    parts = (("Changed symbols", [sym(a) for a in report.get("anchors", [])]), ("Deleted", [sym(a) for a in report.get("deleted", [])]),
             ("Added", [sym(a) for a in report.get("added", [])]),
             ("New, not analysed without a preview", [f"{n['path']} ({n['kind']}, {n['count']} lines{', after line ' + str(n['afterLine']) if n['afterLine'] else ''})"
                                                      for n in report.get("new", [])]),
             ("Not mapped", [f"{n['path']}: {n['state']}{' (' + n['reason'] + ')' if n.get('reason') else ''}{' lines ' + ','.join(map(str, n['lines'])) if n.get('lines') else ''}"
                             f"{' [' + n['side'] + ']' if n.get('side') else ''}" for n in report.get("notMapped", [])]))
    for title, rows in parts:
        if rows:
            out += [f"{mark}{title}", *(f"- {r}" for r in rows), ""]
    return "\n".join(out)


def render_change_ask(doc: dict, report: Mapping[str, Any], fmt: str) -> str:
    """A change ask's output: ``json`` is ``{"answer": <the canonical answer bytes>, "change": <the report>}``; ``text``/``markdown`` the answer's rendering, then the report's."""
    body = render_answer(doc, fmt)
    if fmt == "json":
        return '{"answer":' + body + ',"change":' + dump_json(dict(report)) + "}"
    return body.rstrip("\n") + "\n\n" + render_change_report(report, fmt)


# --------------------------------------------------------------------------------------------- the raw connection (the only one a client opens)

def _open_raw(host: str, port: int, *, username: str, password: str, socket_timeout: float = config.QUERY_TIMEOUT_MS / 1000 + SOCKET_MARGIN_S):
    """A falkordb-py client for ``raw_query``: one connection, zero retries, ``socket_timeout`` (``raw_query`` passes the query time limit plus :data:`SOCKET_MARGIN_S`).
    Port 6379 is refused before any socket exists."""
    if port == L.FORBIDDEN_PORT:
        raise BadRequest(f"port {L.FORBIDDEN_PORT} is falkordb-dev; ccg never connects to it")
    from falkordb import FalkorDB
    return FalkorDB(host=host, port=port, username=username, password=password, socket_timeout=socket_timeout, socket_connect_timeout=10, retry=L.zero_retry())


def _plain(value: Any) -> Any:
    """A result cell as plain JSON data: scalars and lists as they are, a node/edge/path as an object, anything else as its text."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if hasattr(value, "labels") and hasattr(value, "properties"):
        return {"labels": list(value.labels or []), "properties": _plain(value.properties)}
    if hasattr(value, "relation") and hasattr(value, "properties"):
        return {"relation": value.relation, "properties": _plain(value.properties)}
    if hasattr(value, "nodes") and hasattr(value, "edges") and callable(value.nodes):
        return {"nodes": _plain(value.nodes()), "edges": _plain(value.edges())}
    return str(value)


def _safe(value: object, cap: int = 120) -> str:
    """``value`` as one printable-ASCII token (control characters and non-ASCII backslash-escaped), cut at ``cap``; same rule as ``ccg.refresh.safe_text``."""
    text = str(value).encode("unicode_escape", "backslashreplace").decode("ascii")
    return text if len(text) <= cap else text[:cap - 3] + "..."


def _is_auth_failure(exc: BaseException) -> bool:
    """Whether ``exc`` is the driver's authentication refusal (redis-py's ``AuthenticationError``, matched by class name so ``redis`` stays a lazy import)."""
    return any(cls.__name__ == "AuthenticationError" for cls in type(exc).__mro__)


def _auth_error(system: str, roles: str) -> StoreAuthError:
    return StoreAuthError(f"the store refused the {roles} credential of {system!r}; check the ccg credentials of the system, not the network")


def _credential(system: str, role: str) -> str:
    try:
        return acl.read_credentials(system)[role]
    except (OSError, atrest.AtRestError, acl.AclError, KeyError) as exc:
        raise NoCredentials(f"the {role} credential of {system!r} is not readable ({type(exc).__name__})") from None


# --------------------------------------------------------------------------------------------- the client

class Client:
    """The four operations of one system. Everything that opens a connection or builds an answer is injectable, so a test runs offline.

    ``reader_factory(system, host, port) -> Reader`` (default: ``CypherReader.for_system``, the ``ccg_engine_<s>`` role); ``connect`` opens the ``build``/``verdict``
    connections of a refresh (default ``ccg.store.loader.connect``); ``raw_connect`` opens ``raw_query``'s (default :func:`_open_raw`); ``builder`` is ``build_answer``;
    ``front`` is the plain-language seam (module docstring)."""

    def __init__(self, system: str | None = None, *, host: str | None = None, port: int | None = None, env: Mapping[str, str] | None = None,
                 reader_factory: Callable[..., Any] | None = None, connect: Callable[..., Any] | None = None, raw_connect: Callable[..., Any] | None = None,
                 builder: Callable[..., dict] | None = None, front: Callable[..., dict] | None = None,
                 repo_paths: Callable[[str], Path] | None = None, work_root: str | Path | None = None, preview_cap: int | None = None,
                 manifest: str | Path | None = None, repo_root: str | Path | None = None,
                 preview_builder: Callable[..., Any] | None = None, clock: Callable[[], float] = time.time, test_builder: Callable[..., dict] | None = None):
        self.system = resolve_system(system, env)
        env_host, env_port = endpoint(env) if host is None or port is None else (host, port)
        self.host, self.port = host or env_host, port or env_port
        if self.port == L.FORBIDDEN_PORT:
            raise BadRequest(f"port {L.FORBIDDEN_PORT} is falkordb-dev; ccg never connects to it")
        self._reader_factory = reader_factory or self._engine_reader
        self._connect = connect or L.connect
        self._raw_connect = raw_connect or _open_raw
        self._builder = builder or build_answer
        self._test_builder = test_builder or tests_map.build_test_answer
        self._front = front
        self._manifest = Path(manifest) if manifest is not None else manifest_path(env)       # the overrides: explicit, else CCG_*, else the defaults (module docstring)
        self._repo_root = Path(repo_root) if repo_root is not None else repo_root_path(env)
        self._repo_paths = repo_paths or (lambda repo_id: _manifest_repo_path(repo_id, self._manifest, self._repo_root))
        self._work_root = Path(work_root) if work_root is not None else work_root_path(env)
        self._previews = previews.Previews(self._work_root, cap=system_preview_cap(self.system, self._manifest) if preview_cap is None else preview_cap)
        self._preview_builder = preview_builder
        self._clock = clock
        self._default = None
        self._default_lock = threading.Lock()

    def _engine_reader(self, system: str, host: str, port: int, overlay: str | None = None):
        return CypherReader.for_system(system, host, port, overlay=overlay)

    def _reader(self, overlay: str | None = None):
        """A fresh reader of the live graph, or of preview ``overlay`` (probed: an absent preview is :class:`PreviewExpired`; a use is recorded for the cap)."""
        reader = self._open_reader(overlay)
        if overlay is not None:
            try:
                found = reader.read("snapshot")
            except GraphMissing:
                raise PreviewExpired("the preview is not in the store: expired, dropped, retired or never created") from None
            except ReaderError as exc:
                raise StoreError(str(exc)) from None
            if not found:
                raise PreviewExpired("the preview is not in the store: expired, dropped, retired or never created")
            self._previews.touch(self.system, overlay, now=self._clock())
            reader = self._open_reader(overlay)                  # the probe's read is not a read of the walk: the recipe lists the walk's only
        return reader

    def _open_reader(self, overlay: str | None):
        kw = {} if overlay is None else {"overlay": overlay}
        try:
            return self._reader_factory(self.system, self.host, self.port, **kw)
        except ReaderError as exc:
            raise StoreError(str(exc)) from None
        except (atrest.AtRestError, acl.AclError, FileNotFoundError) as exc:
            raise NoCredentials(f"the engine credential of {self.system!r} is not readable ({type(exc).__name__})") from None
        except Exception as exc:  # noqa: BLE001 - an unreachable or refusing store (redis/falkordb errors are not ReaderErrors): typed, value-free, never a traceback
            if _is_auth_failure(exc):
                raise _auth_error(self.system, "engine") from None
            raise StoreError(f"the store is not reachable ({type(exc).__name__})") from None

    # (2)
    def resolve(self, anchor: Mapping[str, Any], *, overlay: str | None = None) -> dict[str, Any]:
        """The candidates of ``anchor`` with their ids (code location, symbol name or qname, contract point, config entry), whatever their number; in preview ``overlay`` when given."""
        if not isinstance(anchor, Mapping):
            raise BadRequest("anchor is an object")
        overlay = check_overlay(overlay)
        try:
            return resolution_json(_resolve_anchor(self._reader(overlay), anchor))
        except ReaderError as exc:
            raise StoreError(str(exc)) from None

    # (1)
    def ask(self, request: Mapping[str, Any] | None = None, *, question: str | None = None, cache_bypass: bool = False) -> dict:
        """The validated canonical answer to a structured ``request`` or a plain-language ``question`` (exactly one). ``cache_bypass`` is for the question path."""
        if (request is None) == (question is None):
            raise BadRequest("ask takes a structured request or a question, one of them")
        if not isinstance(cache_bypass, bool):
            raise BadRequest("cacheBypass is a boolean")
        if question is not None:
            if not isinstance(question, str) or not question.strip():
                raise BadRequest("a question is a non-empty string")
            doc = self._ask_front(question, cache_bypass)
        else:
            use_case, spec = parse_request(request)
            overlay = check_overlay(request.get("overlay"))
            window = check_window(request, use_case, spec)
            kw = {} if window is None else {"window": window}                              # absent: the builder is called exactly as before
            if use_case == answer.REVIEW_USE_CASE and spec.get("kind") != "change":
                raise BadRequest("a review is asked of a change anchor (with the overlay of its preview)")
            if spec.get("kind") == "change":
                return self.ask_with_change(request)[0]
            try:
                if use_case in answer.TEST_USE_CASES and spec.get("kind") == "location" and "line" not in spec and "symbol" not in spec:
                    res = _resolve_file(self._reader(overlay), spec)                          # a file is asked of all its symbols (C6 D-7)
                    if res.status != "resolved":
                        raise AnchorNotResolved(f"the file is {res.state or res.status}", status=res.status, detail=resolution_json(res))
                    doc = self._test_builder(self._reader(overlay), list(res.anchors), question=use_case, **kw)
                else:
                    res = _resolve_anchor(self._reader(overlay), spec)
                    if res.status != "resolved":
                        raise AnchorNotResolved(f"the anchor is {res.status}; resolve it to pick one candidate", status=res.status, detail=resolution_json(res))
                    doc = self._build(self._reader(overlay), res.anchors[0], use_case, **kw)     # a fresh reader: ``recipe.queries`` lists the walk's reads, not the resolver's (it is in ``facts_bytes``, AC-16)
            except ReaderError as exc:
                raise StoreError(str(exc)) from None
        try:
            answer.validate(doc)
        except answer.AnswerError as exc:
            raise StoreError(f"the answer does not validate ({str(exc)[:80]})") from None
        return doc

    def _build(self, reader, anchor, question: str, **kw) -> dict:
        """The answer to ``question`` (a walk column or a test use case) for one resolved anchor. A test use case is asked of symbols only (:class:`NotBuilt` otherwise)."""
        if question not in answer.TEST_USE_CASES:
            return self._builder(reader, anchor, question=question)
        if not isinstance(anchor, A.SymbolAnchor):
            raise NotBuilt(f"{question} is asked of a symbol (or a change); a contract or config anchor is not built in this phase")
        return self._test_builder(reader, [anchor], question=question, **kw)

    def ask_with_change(self, request: Mapping[str, Any]) -> tuple[dict, dict]:
        """``(answer, change report)`` of a ``change`` anchor; a change that meets no analysed symbol is :class:`NoChangedSymbols` and its ``detail["change"]`` is the report. The
        clients print both, side by side, until schema 1.4 folds the report into the answer (D2)."""
        out = self.ask_change(request)
        if out["answer"] is None:
            raise NoChangedSymbols("the change meets no analysed symbol; the report says what it found", detail={"change": out["change"]})
        return out["answer"], out["change"]

    def ask_change(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """``{"answer", "change"}`` for a ``change`` anchor (P3 B1): the answer of every symbol the change meets (one walk each, merged: ``ccg.answer.merge_answers``; ``None`` when no
        analysed symbol is met) and the report (``base``, ``head``, ``anchors``, ``deleted``, ``new``, ``notMapped``, ``preview``).

        Without ``overlay`` the old side is walked on the live snapshot (``preview``: ``"none"``); a snapshot that is not what the change is a change of is
        :class:`BaseNotBuiltError`. With ``overlay`` (a preview of this change) the old-side lines are mapped on the preview's base graph and the added lines on its head graph, a
        symbol the head lost is walked on the base, the rest on the head; the live key is never read; the report adds ``added`` and a ``side`` per anchor and per not-mapped entry."""
        use_case, spec = parse_request(request)
        if spec.get("kind") != "change":
            raise BadRequest("ask_change takes a change anchor")
        overlay = check_overlay(request.get("overlay"))
        check_window(request, use_case, spec)                      # a change anchor never takes one: BadRequest
        if use_case == answer.REVIEW_USE_CASE and overlay is None:
            raise BadRequest("a review reads a preview of the change: build one (preview create) and ask with its overlay")
        repo, files, base, head, base_matches, head_matches = self._change_input(spec)
        if overlay is not None:
            if "patch" in spec:                                      # a patch's head side cannot be matched against a graph: the preview must be the one built from this very patch
                built = self._previews.patch_sha(self.system, overlay)
                if built is None:
                    self._reader(overlay)                            # a preview that is gone (dropped, retired, never built) is expired, whatever the anchor
                if built is None or built != hashlib.sha256(spec["patch"].encode("utf-8")).hexdigest():
                    if self._previews.expired(self.system, overlay, now=self._clock()):          # the record outlived its graph (the keys' EXPIRE): decided without a read
                        raise PreviewExpired("the preview is not in the store: expired, dropped, retired or never created")
                    raise BaseNotBuiltError("the preview was not built from this patch (a patch is held against the preview it was created from); build a preview of it",
                                            detail={"units": []})
            return self._ask_change_on_preview(use_case, overlay, repo, files, base, head, base_matches, head_matches, show_existing=request.get("showExisting", False))
        matches = base_matches
        try:
            res = A.resolve_change(self._reader(), repo, files, matches)
        except A.BaseNotBuilt as exc:
            raise BaseNotBuiltError(str(exc), detail={"units": [{"unitId": u, "rootPath": r} for u, r in exc.units]}) from None
        except A.AnchorError as exc:
            raise BadRequest(f"unusable anchor: {exc}"[:200]) from None
        except ReaderError as exc:
            raise StoreError(str(exc)) from None
        report = {"preview": "none", "base": base, "head": head, "anchors": [anchor_json(a) for a in res.anchors], "deleted": [anchor_json(a) for a in res.deleted],
                  "new": [{"path": n.path, "kind": n.kind, "afterLine": n.after_line, "count": n.count} for n in res.new],
                  "notMapped": [{"path": n.path, "state": n.state, **({"reason": n.reason} if n.reason else {}), **({"lines": list(n.lines)} if n.lines else {})}
                                for n in res.not_mapped]}
        if not res.anchors:
            return {"answer": None, "change": report}
        try:
            if use_case in answer.TEST_USE_CASES:
                doc = self._test_builder(self._reader(), list(res.anchors), question=use_case)      # one answer for every changed symbol: a test of two is listed once
            else:
                docs = [self._builder(self._reader(), a, question=use_case) for a in res.anchors]
                doc = answer.merge_answers(docs)
        except ReaderError as exc:
            raise StoreError(str(exc)) from None
        except answer.AnswerError as exc:
            raise StoreError(f"the answer does not validate ({str(exc)[:80]})") from None
        return {"answer": doc, "change": report}

    def _ask_change_on_preview(self, use_case, overlay, repo, files, base, head, base_matches, head_matches, *, show_existing: bool = False) -> dict[str, Any]:
        base_ov = previews.base_id(overlay)
        try:
            head_reader, base_reader = self._reader(overlay), self._reader(base_ov)
            res = A.resolve_change_sides(base_reader, head_reader, repo, files, base_matches, head_matches)
        except A.BaseNotBuilt as exc:
            raise BaseNotBuiltError("the preview was not built from this change (a unit's tree or a patch's old lines differ); build a preview of it",
                                    detail={"units": [{"unitId": u, "rootPath": r} for u, r in exc.units]}) from None
        except A.AnchorError as exc:
            raise BadRequest(f"unusable anchor: {exc}"[:200]) from None
        except ReaderError as exc:
            raise StoreError(str(exc)) from None
        side = lambda a, s: {**anchor_json(a), "side": s}                                          # noqa: E731
        not_mapped = [{"path": n.path, "state": n.state, **({"reason": n.reason} if n.reason else {}), **({"lines": list(n.lines)} if n.lines else {}), "side": s}
                      for s, group in (("base", res.not_mapped), ("head", res.not_mapped_head)) for n in group]
        report = {"preview": overlay, "base": base, "head": head, "anchors": [side(a, "head") for a in res.head] + [side(a, "base") for a in res.base],
                  "deleted": [anchor_json(a) for a in res.deleted], "added": [anchor_json(a) for a in res.added], "new": [], "notMapped": not_mapped}
        if not (res.head or res.base):
            return {"answer": None, "change": report}
        try:
            if use_case == answer.REVIEW_USE_CASE:
                doc = review.build_review_answer(lambda: self._reader(overlay), lambda: self._reader(base_ov), res.head, res.base, show_existing=show_existing,
                                                 builder=self._builder, test_builder=self._test_builder)
                return {"answer": doc, "change": report}
            if use_case in answer.TEST_USE_CASES:                                          # the head graph answers: a symbol the head lost is under ``deleted`` and has no test map
                if not res.head:
                    return {"answer": None, "change": report}
                return {"answer": self._test_builder(self._reader(overlay), list(res.head), question=use_case), "change": report}
            docs = [self._builder(self._reader(overlay), a, question=use_case) for a in res.head] + [self._builder(self._reader(base_ov), a, question=use_case) for a in res.base]
            doc = answer.merge_answers(docs, sides=True)
        except ReaderError as exc:
            raise StoreError(str(exc)) from None
        except answer.AnswerError as exc:
            raise StoreError(f"the answer does not validate ({str(exc)[:80]})") from None
        return {"answer": doc, "change": report}

    def _change_input(self, spec: Mapping[str, Any]):
        """``(repo, files, base sha | None, head sha | None, base_matches, head_matches)`` of a change anchor: a range (``base``, ``head``; ``mergeBase`` takes the merge base of the two as the
        base, a branch) or a ``patch``. Bad input is :class:`BadRequest`."""
        keys = set(spec) - {"kind"}
        range_keys, patch_keys = {"repo", "base", "head"}, {"repo", "patch"}
        if keys >= range_keys and keys <= range_keys | {"mergeBase"}:
            mode = "range"
        elif keys == patch_keys:
            mode = "patch"
        else:
            raise BadRequest("a change anchor holds repo and base and head (and optionally mergeBase), or repo and patch")
        repo = spec["repo"]
        if not isinstance(repo, str):
            raise BadRequest("repo is a string")
        try:
            path = self._repo_paths(repo)
        except (KeyError, ManifestError, OSError):
            raise BadRequest("the repo has no local clone in the system manifest") from None
        try:
            if mode == "patch":
                if not isinstance(spec["patch"], str):
                    raise BadRequest("patch is the text of a unified diff")
                files = change_mod.parse_diff(spec["patch"])
                return repo, files, None, None, lambda root, built, fs: all(change_mod.patch_matches(path, built, f) for f in fs), lambda root, built, fs: True
            merge = spec.get("mergeBase", False)
            if not isinstance(merge, bool):
                raise BadRequest("mergeBase is a boolean")
            head = change_mod.resolve_commit(path, spec["head"])
            base = change_mod.merge_base(path, spec["base"], head) if merge else change_mod.resolve_commit(path, spec["base"])
            files = change_mod.range_changes(path, base, head)
            return (repo, files, base, head, lambda root, built, fs: change_mod.unit_matches(path, base, built, root),
                    lambda root, built, fs: change_mod.unit_matches(path, head, built, root))
        except change_mod.ChangeError as exc:
            raise BadRequest(f"unusable change: {exc}"[:200]) from None

    def _default_front(self):
        """``ccg.front.Front`` over the system's repoIds, building over a fresh engine reader per answer (``recipe.queries`` lists the walk's reads only, AC-16).
        Imported here, not at module level: a client that is never asked a question loads no front module."""
        from ccg import front as front_mod
        repos = system_repos(self.system, self._manifest)

        def model():
            from ccg.front import interpret                       # the broker client loads here, at the first free-prose question
            return interpret.Interpreter(), interpret.run_factory(self.system, repos)
        return front_mod.Front(repos, lambda anchor, question: self._build(self._reader(), anchor, question), model_loader=model)

    def _ask_front(self, question: str, cache_bypass: bool) -> dict:
        from ccg.front import ModelError, NotBuiltAsk
        if self._front is None:
            with self._default_lock:                              # two concurrent first questions build one front
                if self._default is None:
                    self._default = self._default_front()         # kept: its interpretation cache lives as long as the client
        front = self._front if self._front is not None else self._default
        try:
            precheck = getattr(front, "precheck", None)
            if precheck is not None:
                precheck(question)                              # a question this build cannot answer is refused before any reader opens
            return front(question, reader=self._reader(), cache_bypass=cache_bypass)
        except NotBuiltAsk as exc:
            raise NotBuilt(str(exc)[:300], detail=exc.detail) from None
        except ModelError as exc:
            raise ModelUnavailable(str(exc)[:300], detail=exc.detail) from None
        except ReaderError as exc:
            raise StoreError(str(exc)) from None
        except answer.AnswerError as exc:
            raise StoreError(f"the answer does not validate ({str(exc)[:80]})") from None

    # (3)
    def refresh(self, scope: Sequence[str] | None = None, *, trigger: str = "demand", if_stale: int | None = None) -> dict[str, Any]:
        """Rebuild the system from its local clones (``ccg.refresh.refresh``) as the ``build`` and ``verdict`` users; ``scope`` is a list of repoIds to rebuild (None: all).

        ``trigger`` (one of ``ccg.staleness.TRIGGERS``: ``schedule``, ``ci``, ``staleness``, ``demand``) is recorded in the report. ``if_stale`` (commits, at least 1) first runs
        ``ccg.refresh.check_stale`` (the stored builds are read from the live graph through a read-only engine-role connection, the work directory is only a cache) and refreshes
        only when some repository is that far behind (or never built): otherwise it returns ``{"refreshed": false, ...}`` having read no ``build``/``verdict`` credential.
        A refresh that ran says so (``"refreshed": true``). Another refresh of the system in flight is :class:`RefreshRunning` (code ``refresh-running``); nothing was run."""
        if scope is not None and (isinstance(scope, str) or not all(isinstance(s, str) for s in scope)):
            raise BadRequest("scope is a list of repoIds")
        if trigger not in TRIGGERS:
            raise BadRequest(f"trigger is one of {list(TRIGGERS)}")
        if if_stale is not None and (isinstance(if_stale, bool) or not isinstance(if_stale, int) or if_stale < 1):
            raise BadRequest("if_stale is a whole number of commits, at least 1")
        from ccg import refresh as refresh_mod                    # lazy: a client that never refreshes loads no broker module (``-egress-spec3.md`` §2.1)
        from ccg.store.swap import SwapResult
        extra: dict[str, Any] = {}
        if if_stale is not None:
            try:
                check = refresh_mod.check_stale(self.system, if_stale, manifest=self._manifest, repo_root=self._repo_root)
            except (refresh_mod.RefreshError, ValueError, OSError) as exc:
                raise RefreshFailed(f"the staleness check failed ({type(exc).__name__})") from None
            extra = {"threshold": if_stale, "behind": check.behind}
            if not check.stale:
                return {"system": self.system, "trigger": trigger, "refreshed": False, "snapshotId": None, "scope": list(scope) if scope else None, "units": [],
                        **extra, "report": [f"refresh {_safe(self.system)}: skipped, nothing is {if_stale} commit(s) behind", *check.lines()]}
        creds = {role: _credential(self.system, role) for role in ("build", "verdict")}
        swapped = SwapResult()
        try:
            build_db, verdict_db = (self._connect(self.host, self.port, username=sysname.acl_user(role, self.system), password=creds[role]) for role in ("build", "verdict"))
            report = refresh_mod.refresh(self.system, scope, target=refresh_mod.Target(L.LiveStore(build_db, self.system), build_db, verdict_db),
                                         swap_result=swapped, trigger=trigger,
                                         manifest=self._manifest, repo_root=self._repo_root, work_root=self._work_root)
            return {"system": report.system, "snapshotId": report.snapshot_id, "scope": list(report.scope) if report.scope else None,
                    "units": [{"unitId": u.unit_id, "repoId": u.repo_id, "language": u.language, "status": u.status, "failReason": u.fail_reason} for u in report.units],
                    "trigger": report.trigger, "refreshed": True, **extra, "report": report.lines()}
        except BaseException as exc:  # noqa: BLE001 - once ``RENAME`` was sent an interrupt too must be told what happened to the live graph
            if swapped.renamed is not False:
                raise self._replaced_error(exc, swapped.renamed) from None
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, refresh_mod.RefreshRunning):
                raise RefreshRunning("refresh-running: another refresh of this system holds the lock; nothing was run") from None
            if isinstance(exc, (refresh_mod.RefreshError, L.LoadError)):
                raise RefreshFailed(str(exc)[:200]) from None
            if _is_auth_failure(exc):                              # a connection or server failure of the refresh: typed, value-free
                raise _auth_error(self.system, "build or verdict") from None
            raise StoreError(f"the refresh failed against the store ({type(exc).__name__})") from None

    def _replaced_error(self, exc: BaseException, renamed: bool | None) -> ClientError:
        """A refresh that failed after ``RENAME`` (``renamed`` None: after sending it, with no reply): never the old graph, never a success."""
        state = "has been replaced" if renamed else "may have been replaced"
        advice = f"the live graph {state}; treat it as unverified and run refresh again"
        if _is_auth_failure(exc):
            return StoreAuthError(f"{_auth_error(self.system, 'build or verdict')}; {advice}")
        return RefreshFailed(f"the refresh failed during or after the swap ({type(exc).__name__}): {advice}")

    # P3 B4: the preview lifecycle
    def preview_create(self, change: Mapping[str, Any]) -> dict[str, Any]:
        """Build and load a preview of ``change`` (``{"repo", "base", "head"}`` or ``{"repo", "base", "patch"}``: ``patch`` is the text of a unified diff applied to ``base``) as the
        ``build`` user, and record it. Returns ``{"overlay", "changedUnits", "built", "reused", "ttlS", "retired", "seconds"}``; ``retired`` lists the previews dropped to stay
        within the cap (expired ones, then the least recently used). The id is the argument of ``overlay`` in ``ask`` and ``raw_query``."""
        if not isinstance(change, Mapping):
            raise BadRequest("a preview change is an object")
        keys = set(change)
        if keys not in ({"repo", "base", "head"}, {"repo", "base", "patch"}):
            raise BadRequest("a preview change holds repo and base and exactly one of head and patch")
        if not all(isinstance(change[k], str) and change[k] for k in keys):
            raise BadRequest("repo, base, head and patch are non-empty strings")
        from ccg import overlay as overlay_mod                      # lazy, as refresh: the build path loads the broker modules
        from ccg.change import ChangeError
        from ccg.gitscratch import ScratchError
        from ccg.pipeline import CoverageInputError
        spec = overlay_mod.Change(change["repo"], change["base"], head=change.get("head"),
                                  patch=change["patch"].encode("utf-8") if "patch" in change else None)
        build = self._preview_builder or overlay_mod.build_preview
        db = store = None
        recorded: list[str] = []                                    # the id once it is recorded ``building``: everything after that is cleaned up on failure
        retired: list[str] = []
        current: list[list[str]] = []

        patch_sha = hashlib.sha256(change["patch"].encode("utf-8")).hexdigest() if "patch" in change else None

        def on_id(ov_id: str) -> None:
            """Called by the build the moment the id is known, before a byte of the preview exists: record it, hold the cap, reconcile what a crash left, or stop on a current one."""
            now = self._clock()
            begun = self._previews.begin(self.system, ov_id, now=now, ttl_s=overlay_mod.DEFAULT_TTL_S, patch_sha=patch_sha)
            if begun.current and not self._preview_keys_present(store, ov_id):
                self._previews.forget(self.system, ov_id)           # recorded but gone from the store: build it again
                begun = self._previews.begin(self.system, ov_id, now=now, ttl_s=overlay_mod.DEFAULT_TTL_S, patch_sha=patch_sha)
            if not begun.current:
                recorded.append(ov_id)
            if begun.replaced:                                      # the same change was built in the other form: its two graphs and area go, the id is built again
                for k in (ov_id, previews.base_id(ov_id)):
                    store.delete(sysname.overlay_key(self.system, k))
                previews.remove_area(self._work_root, ov_id)
            retired.extend(v for v in begun.victims if self._retire(store, v))
            self._reconcile(store, now, keep=ov_id)
            if begun.current:
                current.append(begun.changed)
                raise overlay_mod.PreviewCurrent(ov_id)

        result = None
        try:
            db = self._connect(self.host, self.port, username=sysname.acl_user("build", self.system), password=_credential(self.system, "build"))
            store = L.LiveStore(db, self.system)
            try:
                result = build(self.system, spec, store=store, manifest=self._manifest, repo_root=self._repo_root, work_root=self._work_root, on_id=on_id)
            except overlay_mod.PreviewCurrent as stop:
                return {"overlay": stop.args[0], "changedUnits": current[0], "built": {"base": 0, "head": 0}, "reused": {"base": 0, "head": 0},
                        "ttlS": overlay_mod.DEFAULT_TTL_S, "retired": retired, "seconds": {}, "current": True}
            if not self._previews.finish(self.system, result.overlay_id, now=self._clock(), changed=list(result.changed_units), ttl_s=overlay_mod.DEFAULT_TTL_S, patch_sha=patch_sha):
                raise PreviewFailed("the preview was retired while it was being built (the preview record changed); build it again")
        except BaseException as exc:  # noqa: BLE001 - the record is made before the build, so every way out (an interrupt too) must undo what was written
            if recorded and not self._retire(store, recorded[0]):
                self._previews.abandon(self.system, recorded[0])
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, (overlay_mod.PreviewError, ChangeError, ScratchError)):
                raise BadRequest(f"unusable change: {exc}"[:200]) from None
            if isinstance(exc, ClientError):
                raise
            if isinstance(exc, previews.PreviewBusy):
                raise PreviewFailed(str(exc)[:200]) from None
            if isinstance(exc, (L.LoadError, CoverageInputError)):         # value-free by construction: repository and manifest-relative path
                raise PreviewFailed(str(exc)[:200]) from None
            if _is_auth_failure(exc):
                raise _auth_error(self.system, "build") from None
            raise PreviewFailed(f"the preview failed ({type(exc).__name__})") from None
        return {"overlay": result.overlay_id, "changedUnits": list(result.changed_units), "built": {"base": len(result.base.built), "head": len(result.head.built)},
                "reused": {"base": len(result.base.reused), "head": len(result.head.reused)}, "ttlS": overlay_mod.DEFAULT_TTL_S, "retired": retired,
                "seconds": {k: round(v, 3) for k, v in sorted(result.seconds.items())}}

    def preview_drop(self, overlay: str) -> dict[str, Any]:
        """Remove preview ``overlay``: its key (if the store still has it), its bundle area and its record. Dropping an id that is gone is not an error."""
        overlay = check_overlay(overlay)
        if overlay is None:
            raise BadRequest("drop takes a preview id")
        if overlay.endswith(previews.BASE_SUFFIX):                  # a preview is one thing: dropping its base graph's id drops the preview
            overlay = overlay[:-len(previews.BASE_SUFFIX)]
        try:
            db = self._connect(self.host, self.port, username=sysname.acl_user("build", self.system), password=_credential(self.system, "build"))
        except Exception as exc:  # noqa: BLE001
            if _is_auth_failure(exc):
                raise _auth_error(self.system, "build") from None
            raise StoreError(f"the store is not reachable ({type(exc).__name__})") from None
        if not self._retire(L.LiveStore(db, self.system), overlay):
            raise StoreError("the preview key could not be removed; it expires on its own")
        return {"overlay": overlay, "dropped": True}

    def _preview_keys_present(self, store, overlay: str) -> bool:
        try:
            return all(store.exists(sysname.overlay_key(self.system, i)) for i in (overlay, previews.base_id(overlay)))
        except Exception:  # noqa: BLE001 - an unreadable store: rebuild rather than trust the record
            return False

    def _reconcile(self, store, now: float, keep: str | None = None) -> None:
        """What a crash or a lost record left: an area directory no record names (its two keys are deleted too, best effort: an absent key is a no-op) and a dead build's scratch directory."""
        for ov_id in self._previews.orphan_areas():
            self._retire(store, ov_id)
        self._previews.sweep_scratch(now=now, except_id=keep)

    def _retire(self, store, overlay: str) -> bool:
        """Delete ``overlay``'s key, area and record; ``False`` (record kept, so the next create retries) when the store refused."""
        try:
            store.delete(sysname.overlay_key(self.system, overlay))
            store.delete(sysname.overlay_key(self.system, previews.base_id(overlay)))
        except Exception:  # noqa: BLE001 - the key's EXPIRE bounds it anyway
            return False
        previews.remove_area(self._work_root, overlay)
        self._previews.forget(self.system, overlay)
        return True

    # (4), (5)
    def raw_query(self, cypher: str, *, timeout_ms: int | None = None, overlay: str | None = None) -> dict[str, Any]:
        """``GRAPH.RO_QUERY`` of ``cypher`` on the live graph, or on preview ``overlay`` when given (its id as an answer's ``recipe.overlay`` names it), as ``ccg_raw_<system>``,
        with a time limit (default ``config.QUERY_TIMEOUT_MS``). A write is refused by the database; a preview that is not in the store is :class:`PreviewExpired`."""
        if not isinstance(cypher, str) or not cypher.strip():
            raise BadRequest("cypher is a non-empty string")
        overlay = check_overlay(overlay)
        timeout_ms = config.QUERY_TIMEOUT_MS if timeout_ms is None else timeout_ms
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 1:
            raise BadRequest("the time limit is a positive integer number of milliseconds")
        password = _credential(self.system, "raw")
        try:
            db = self._raw_connect(self.host, self.port, username=sysname.acl_user("raw", self.system), password=password,
                                   socket_timeout=timeout_ms / 1000 + SOCKET_MARGIN_S)
            key = sysname.live_key(self.system) if overlay is None else sysname.overlay_key(self.system, overlay)
            result = db.select_graph(key).ro_query(cypher, None, timeout_ms)
        except ClientError:
            raise
        except Exception as exc:  # noqa: BLE001 - the server's refusal arrives as whatever the driver raises; it is classified below, never swallowed
            if overlay is not None and "empty key" in str(exc).lower():
                raise PreviewExpired("the preview is not in the store: expired, dropped, retired or never created") from None
            raise self._raw_error(exc, timeout_ms) from None
        if overlay is not None:
            self._previews.touch(self.system, overlay, now=self._clock())
        if len(result.result_set) >= config.RESULTSET_SIZE:
            raise ResultTooLarge(f"the reply filled RESULTSET_SIZE ({config.RESULTSET_SIZE}) and may be truncated; narrow the query or add LIMIT")
        return {"asker": asker(), "system": self.system, **({"overlay": overlay} if overlay is not None else {}), "timeoutMs": timeout_ms, "columns": [h[1] for h in result.header],
                "rows": [[_plain(c) for c in row] for row in result.result_set]}

    def _raw_error(self, exc: Exception, timeout_ms: int) -> ClientError:
        if _is_auth_failure(exc):
            return _auth_error(self.system, "raw")
        text = " ".join(str(exc).split())[:200]
        low = text.lower()
        if "timeout_max" in low or "timeout parameter" in low:
            return RawRefused(f"the time limit of {timeout_ms} ms is above the server's TIMEOUT_MAX", detail={"server": _safe(text)})
        if "timed out" in low:
            return StoreError(f"the query timed out after {timeout_ms} ms")
        if any(s in low for s in ("read-only", "readonly", "noperm", "no permission", "not allowed", "permission")):
            return RawRefused("the database refused the query for the raw role", detail={"server": _safe(text)})
        return StoreError(f"the raw query failed ({type(exc).__name__})", detail={"server": _safe(text)})
