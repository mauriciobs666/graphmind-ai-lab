"""The ``ccg`` command line (C-1001 P1-25a): ``ask``, ``resolve``, ``refresh``, ``raw``, and (P3 B4) ``preview create|drop``.

    cd cpg && .venv/bin/python -m clients.cli.main ask --request '{"useCase": "impact", "anchor": {"kind": "symbol", "repo": "r", "qname": "m.py::A"}}'

Output is canonical JSON on stdout (``ask --format text|markdown`` prints ``ccg.render.render_text``/``render_markdown`` instead). The rules live in ``clients/common.py``; this
module parses arguments, prints, and chooses the exit code (``docs/plans/connected-code-graph-p1-answers.md`` P1-25 (1), (8), (9)):

* ``3`` with ``--fail-on`` given, the document is ``ambiguous`` or ``unresolved`` (output printed; neither success nor tripped: a gate never reads "could not understand or locate" as clean; plan P1-25 (8b)). Without ``--fail-on`` such a document exits 0.
* ``0`` success; ``1`` ``--fail-on`` tripped (the output is still printed); ``2`` a typed error (``{"error": {"code", "message"}}`` on stderr, nothing on stdout) or a usage error; ``75`` a ``refresh`` that found another refresh of the system running (error code ``refresh-running``, printed as any typed error; nothing was run).
* ``--fail-on possible`` trips when any item (a folded member included) is ``possible``; ``--fail-on any`` when the answer lists any item. A ``notices`` entry never changes the
  code (``-answer-spec2.md`` §5.1, §9 Q-1): the exit code keeps meaning "items of that status exist".
* The document is validated before it is printed or rendered; an invalid one prints nothing.
* **Previews** (P3 B4, ``docs/plans/connected-code-graph-p3.md`` §3.2): ``preview create --repo R --base B (--head H | --patch FILE)`` builds one and prints its id (``--patch -`` reads
  standard input); ``preview drop ID`` removes it. ``ask --overlay ID`` (it sets the request's ``overlay`` field), ``resolve --overlay ID`` and ``raw --overlay ID`` read that preview
  instead of the live graph; a preview that is gone is the typed error ``preview-expired``.
* **Refresh triggers** (P3 B5, §3.2; FR-7, AC-9a): ``refresh --trigger schedule|ci|staleness|demand`` records what started the refresh (``demand``, the default, is a person, an agent or ``teco``;
  a cron line passes ``schedule``, a CI step ``ci``); ``refresh --if-stale N`` refreshes only when some repository's local head is N or more commits past its stored build (or a unit was never built)
  and otherwise prints ``"refreshed": false`` with the per-repository ``behind`` counts and exits 0 without reading a credential or opening a connection. ``--if-stale`` alone means the ``staleness``
  trigger. Scripts read ``refreshed``, ``trigger`` and ``report`` from the JSON; the exit code is the usual 0 / 2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any, TextIO

from ccg import answer
from ccg.render.common import all_items
from ccg.staleness import TRIGGERS
from clients import common
from clients.common import BadRequest, Client, ClientError, RefreshRunning

EXIT_OK, EXIT_FAIL_ON, EXIT_ERROR, EXIT_UNRESOLVED = 0, 1, 2, 3
EXIT_REFRESH_RUNNING = 75                                  # EX_TEMPFAIL: another refresh of the system holds the lock; nothing was run
FAIL_ON = ("possible", "any")


def fail_on_tripped(doc: dict, level: str | None) -> bool:
    """Whether ``doc`` makes ``--fail-on level`` exit 1. Only items count; ``notices`` and every other field are ignored."""
    if level is None:
        return False
    if "testMap" in doc:
        raise BadRequest("--fail-on judges the items of an impact or depends-on answer; a test-map answer has none, so it would always pass")
    if "review" in doc:
        raise BadRequest("--fail-on is not defined for a review: it judges the items of an impact or depends-on answer, not a review's broken contracts, wiring or test impact")
    items = list(all_items(doc)) if doc.get("interpretation", {}).get("status") == "resolved" else []
    if level == "any":
        return bool(items)
    if level == "possible":
        return any(i["status"] == "possible" for i in items)
    raise BadRequest(f"--fail-on is one of {list(FAIL_ON)}")


def _json(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise BadRequest(f"{what} is not valid JSON") from None


def _text_arg(value: str) -> str:
    """``-`` reads standard input."""
    return sys.stdin.read() if value == "-" else value


def _overlay(args: argparse.Namespace) -> dict[str, str]:
    """``{"overlay": id}`` when ``--overlay`` was given, else nothing: the live-graph call is the P1 call, unchanged."""
    return {} if args.overlay is None else {"overlay": args.overlay}


def _read_patch(path: str) -> str:
    """The text of a diff file (``-``: standard input); an unreadable or non-UTF-8 file is a typed bad request, never a traceback."""
    try:
        if path == "-":
            return sys.stdin.buffer.read().decode("utf-8")            # bytes, strict: a CR is never translated
        with open(path, encoding="utf-8", newline="") as f:      # newline="": the patch's own CR/LF bytes reach the preview (and its sha) unchanged
            return f.read()
    except (OSError, UnicodeDecodeError):
        raise BadRequest("the patch file cannot be read as UTF-8 text") from None


def _commits(text: str) -> int:
    """``--if-stale`` value: a whole number of commits, at least 1."""
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError("a whole number of commits, at least 1")
    return n


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ccg", description="Connected code graph client (impact, depends-on, tests-for-change, test-map and review over the local store).")
    p.add_argument("--system", help="system name (default: $CCG_SYSTEM, else the default manifest's)")
    p.add_argument("--manifest", help="system manifest file (default: $CCG_MANIFEST, else ccg/system.yaml)")
    p.add_argument("--work-root", help="work root for bundles, preview records and the refresh lock (default: $CCG_WORK_ROOT, else cpg/.ccg-work); a root not named .ccg-work must be mode 0700")
    p.add_argument("--repo-root", help="directory the manifest's repository paths are joined to (default: $CCG_REPO_ROOT, else the monorepo root)")
    sub = p.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="answer a structured request or a plain-language question")
    src = ask.add_mutually_exclusive_group(required=True)
    src.add_argument("--request", help="structured request as JSON ('-': stdin)")
    src.add_argument("--question", help="plain-language question; free prose is read by a model, which can cost money; none is needed when it names the anchor (path:line, path::symbol, 'VERB /route', A.b), "
                                        "optionally with 'impact', 'depends-on', 'tests-for-change' or 'test-map'")
    ask.add_argument("--cache-bypass", action="store_true", help="plain-language ask: neither read nor write the interpretation cache (no effect on a structured request; the cache is in memory, so a one-process CLI ask never hits it, only the MCP server's long-lived process does)")
    ask.add_argument("--overlay", help="ask a preview (its id from 'preview create'), not the live graph; structured request only (a review of a change anchor needs it)")
    ask.add_argument("--format", choices=common.FORMATS, default="json")
    ask.add_argument("--fail-on", choices=FAIL_ON, help="exit 1 when the answer lists a possible item / any item")
    res = sub.add_parser("resolve", help="list the candidates of an anchor, with their ids")
    res.add_argument("--anchor", required=True, help="anchor as JSON ('-': stdin)")
    res.add_argument("--overlay", help="resolve in a preview, not the live graph")
    ref = sub.add_parser("refresh", help="rebuild the system from its local clones")
    ref.add_argument("--scope", nargs="+", metavar="REPO_ID", help="repoIds to rebuild (default: all)")
    ref.add_argument("--trigger", choices=TRIGGERS, help="what started this refresh, recorded in its report (default: staleness with --if-stale, else demand)")
    ref.add_argument("--if-stale", type=_commits, metavar="COMMITS", help="refresh only when some repository's local head is at least COMMITS commits past its stored build, or "
                                                                           "a unit was never built; otherwise print {\"refreshed\": false, ...} and exit 0, touching no store")
    raw = sub.add_parser("raw", help="read-only Cypher as the ccg_raw_<system> credential (GRAPH.RO_QUERY)")
    raw.add_argument("--cypher", required=True, help="query text ('-': stdin)")
    raw.add_argument("--timeout-ms", type=int, help="time limit; the server refuses one above its TIMEOUT_MAX")
    raw.add_argument("--overlay", help="read a preview (the id an answer's recipe.overlay names), not the live graph")
    prev = sub.add_parser("preview", help="build or drop a preview: both sides of a change assembled, the head side loaded into its own graph")
    psub = prev.add_subparsers(dest="preview_command", required=True)
    pc = psub.add_parser("create", help="build a preview of a change; prints its id")
    pc.add_argument("--repo", required=True, help="the changed repository's repoId")
    pc.add_argument("--base", required=True, help="the base revision of --repo")
    head = pc.add_mutually_exclusive_group(required=True)
    head.add_argument("--head", help="the head revision of --repo")
    head.add_argument("--patch", metavar="FILE", help="a unified diff applied to --base ('-': stdin)")
    pd = psub.add_parser("drop", help="remove a preview")
    pd.add_argument("id", help="the preview id")
    return p


def _dump(value: Any) -> str:
    return common.dump_json(value) + "\n"


def run(args: argparse.Namespace, client: Client, out: TextIO) -> int:
    if args.command == "ask":
        request = _json(_text_arg(args.request), "the request") if args.request is not None else None
        if args.overlay is not None:
            if not isinstance(request, dict):
                raise BadRequest("--overlay goes with a structured --request")
            if request.get("overlay", args.overlay) != args.overlay:
                raise BadRequest("--overlay and the request's overlay differ")
            request = {**request, "overlay": args.overlay}
        if common.is_change_request(request):                      # P3 B6: the change report beside the answer
            doc, report = client.ask_with_change(request)
            text = common.render_change_ask(doc, report, args.format)
        else:
            doc = client.ask(request, question=args.question, cache_bypass=args.cache_bypass)
            text = common.render_answer(doc, args.format)
        if args.fail_on and doc.get("interpretation", {}).get("status") in ("ambiguous", "unresolved"):
            code = EXIT_UNRESOLVED
        else:
            code = EXIT_FAIL_ON if fail_on_tripped(doc, args.fail_on) else EXIT_OK       # may refuse (typed error): decided before anything is printed
        out.write(text)
        return code
    if args.command == "resolve":
        out.write(_dump(client.resolve(_json(_text_arg(args.anchor), "the anchor"), **_overlay(args))))
    elif args.command == "refresh":
        trigger = args.trigger or ("staleness" if args.if_stale is not None else "demand")
        out.write(_dump(client.refresh(args.scope, trigger=trigger, if_stale=args.if_stale)))
    elif args.command == "preview":
        if args.preview_command == "drop":
            out.write(_dump(client.preview_drop(args.id)))
        else:
            change = {"repo": args.repo, "base": args.base}
            if args.head is not None:
                change["head"] = args.head
            else:
                change["patch"] = _read_patch(args.patch)
            out.write(_dump(client.preview_create(change)))
    else:
        out.write(_dump(client.raw_query(_text_arg(args.cypher), timeout_ms=args.timeout_ms, **_overlay(args))))
    return EXIT_OK


def _overrides_env(args: argparse.Namespace) -> dict[str, str]:
    """The process environment with ``--manifest``/``--work-root``/``--repo-root`` laid over ``CCG_MANIFEST``/``CCG_WORK_ROOT``/``CCG_REPO_ROOT``: a flag is the same override, validated by the same code."""
    env = dict(os.environ)
    for flag, var in ((args.manifest, common.ENV_MANIFEST), (args.work_root, common.ENV_WORK_ROOT), (args.repo_root, common.ENV_REPO_ROOT)):
        if flag is not None:
            env[var] = flag
    return env


def main(argv: Sequence[str] | None = None, *, client_factory: Callable[[str | None], Client] | None = None,
         stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    out, err = stdout or sys.stdout, stderr or sys.stderr
    args = _parser().parse_args(argv)
    try:
        client = client_factory(args.system) if client_factory else Client(args.system, env=_overrides_env(args))
        return run(args, client, out)
    except ClientError as exc:
        err.write(_dump(exc.payload()))
        return EXIT_REFRESH_RUNNING if isinstance(exc, RefreshRunning) else EXIT_ERROR
    except answer.AnswerError:
        err.write(_dump({"error": {"code": "invalid-answer", "message": "the answer does not validate; nothing was printed"}}))
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - the backstop: exit 1 means --fail-on and nothing else, so no failure may escape as a traceback
        err.write(_dump({"error": {"code": "internal-error", "message": f"unexpected failure ({type(exc).__name__})"}}))
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
