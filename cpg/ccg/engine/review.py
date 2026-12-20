"""The review operator (C-1001 P3 D2b): ``useCase: "review"``, schema ``"1.4"``.

Plan: ``docs/plans/connected-code-graph-p3.md`` §3.4 and row D2 of §4.4; the contract it builds to is ``ccg.answer`` V22 (``docs/reviews/connected-code-graph-p3-d2a.md``).
A review reads a preview's two graphs (head: ``overlay``, base: ``baseOverlay``) and is built from:

1. the impact walks of the changed symbols, head first, merged with ``merge_answers(sides=True)`` (a symbol the head lost is walked on the base); only this module relabels the result ``"1.4"``;
2. the head side's test map (``tests_map.build_test_answer``, ``test-map``), whose object is ``testImpact``;
3. the base side's test map, never shown: it decides ``existing``, the untested impacted code that no base test reached either, matched by ``(repoId, path, qname)`` (a signature change moves the
   ``symbolId``). Its reads, and the reverse-reach reads it shares by name with the walk, are recorded as ``base_<name>``: a recipe is the union by name of every read, and a base read left under its
   head twin's name would be replayed on the head graph, so ``existing`` could not be recomputed from the recipe;
4. ``review_delta`` (head): the removed contract points with their old consumers, which alone produce ``brokenContracts``; then the base wiring reads ``review_wiring_bound`` and
   ``review_wiring_writes`` given ``$pairs`` of each point's ``(kind, key)``, then ``review_wiring_head`` given ``$ids`` of the entries those found: ``stillWired`` is an entry the head still holds.
   A head link is never ``ON`` a removed point (it has no provider), so the wiring is read from the base.

Every read goes through ``Reader.read`` by name from ``ccg.engine.reader.QUERIES``, with parameters only. A read with nothing to ask (no removed point, no entry) is not run, so the recipe does not
name it (``answer.WIRING_FEEDS``). Rows are untrusted: each is checked against the shape its query promises and refused otherwise (:class:`GraphDataError`).
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from ccg import answer
from ccg.engine import answer_build as AB
from ccg.engine import anchors as A
from ccg.engine import config
from ccg.engine import staleness as ST
from ccg.engine import tests_map as TM
from ccg.engine.reader import GraphDataError, Reader

BASE = answer.BASE_PREFIX
_HEX32 = re.compile(r"[0-9a-f]{32}")
_REPO = re.compile(r"[a-z0-9._-]+")
_ACCESS = ("CONSUMES", "READS")
_STATUS = ("confirmed", "possible")


def _bad(query: str) -> GraphDataError:
    return GraphDataError(f"query {query!r} returned a malformed row")


def _int(v: Any) -> bool:
    return type(v) is int


def _entry_ok(entry_id: Any, repo: Any, path: Any, line: Any, key_path: Any) -> bool:
    return (isinstance(entry_id, str) and _HEX32.fullmatch(entry_id) is not None and isinstance(repo, str) and _REPO.fullmatch(repo) is not None and isinstance(path, str)
            and _int(line) and line >= 1 and isinstance(key_path, str))


# ---------------------------------------------------------------------------------------------
# The sections, from rows.
# ---------------------------------------------------------------------------------------------

def broken_contracts(rows: Iterable[tuple]) -> list[dict[str, Any]]:
    """``brokenContracts`` of the rows of ``review_delta``: one entry per removed point (``{kind, key, dynamicOnly, consumers}``), each consumer one ``WAS_CONSUMED_BY`` edge as
    ``ccg.delta`` wrote it (one per call site and access; not deduplicated here). The result is in the answer's order: direct points first, then ``dynamicOnly`` ones, by kind and key."""
    points: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if len(row) != 12:
            raise _bad("review_delta")
        kind, key, dynamic, site, repo, path, line, callee, access, status, reason, unresolved = row
        if not (kind in answer.REVIEW_KINDS and isinstance(key, str) and key and type(dynamic) is bool and isinstance(site, str) and _HEX32.fullmatch(site)
                and isinstance(repo, str) and _REPO.fullmatch(repo) and isinstance(path, str) and _int(line) and line >= 1 and isinstance(callee, str)
                and access in _ACCESS and status in _STATUS and (reason is None or (isinstance(reason, str) and reason)) and unresolved in (None, True)):
            raise _bad("review_delta")
        point = points.setdefault((kind, key), {"kind": kind, "key": key, "dynamicOnly": dynamic, "consumers": []})
        if point["dynamicOnly"] != dynamic:
            raise _bad("review_delta")
        consumer = {"callSiteId": site, "repoId": repo, "path": path, "line": line, "calleeName": callee, "access": access, "status": status}
        if reason is not None:
            consumer["reason"] = reason
        if unresolved:
            consumer["unresolved"] = True
        point["consumers"].append(consumer)
    return sorted(points.values(), key=lambda b: (b["dynamicOnly"], b["kind"], b["key"]))


def _rank(status: str, reason: str) -> tuple[int, str]:
    return (0 if status == "confirmed" else 1, reason)


def config_wiring(points: Sequence[dict[str, Any]], bound: Iterable[tuple], writes: Iterable[tuple], held: set[str]) -> list[dict[str, Any]]:
    """``configWiring``: a row per (removed point, entry, way). ``bound`` and ``writes`` are the rows of the two base reads, ``held`` the entry ids the head still holds
    (``review_wiring_head``). A ``bound`` row takes the base link's status and reason (the best of several links), a ``writes`` row is ``confirmed``, ``key-match`` (the read returns only
    confirmed writes), and every row of a ``dynamicOnly`` point is ``possible``, ``runtime-built`` (what is wired to a point only a dynamic reader still names is no more certain)."""
    dynamic = {(p["kind"], p["key"]): p["dynamicOnly"] for p in points}
    out: dict[tuple, dict[str, Any]] = {}

    def add(row: tuple, via: str, width: int, status: str, reason: str) -> None:
        if len(row) != width:
            raise _bad(f"review_wiring_{'bound' if via == 'bound' else 'writes'}")
        kind, key, entry_id, repo, path, line, key_path = row[:7]
        if (kind, key) not in dynamic or not _entry_ok(entry_id, repo, path, line, key_path):
            raise _bad(f"review_wiring_{'bound' if via == 'bound' else 'writes'}")
        if dynamic[(kind, key)]:
            status, reason = answer.DYNAMIC_STATUS, answer.DYNAMIC_REASON
        ident = (kind, key, entry_id, via)
        row_out = {"kind": kind, "key": key, "entry": {"entryId": entry_id, "repoId": repo, "path": path, "line": line, "keyPath": key_path}, "via": via,
                   "stillWired": entry_id in held, "dynamicOnly": dynamic[(kind, key)], "status": status, "reason": reason}
        if ident not in out or _rank(status, reason) < _rank(out[ident]["status"], out[ident]["reason"]):
            out[ident] = row_out

    for row in bound:
        if len(row) != 9 or row[7] not in _STATUS or not (isinstance(row[8], str) and row[8]):
            raise _bad("review_wiring_bound")
        add(row, "bound", 9, row[7], row[8])
    for row in writes:
        add(row, "writes", 7, "confirmed", "key-match")
    return [out[k] for k in sorted(out)]


def read_wiring(head: Reader, base: Reader, brokens: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """``configWiring`` of the removed points ``brokens``, in the order of the chain: the base wiring reads given ``$pairs`` of ``(kind, key)``, then ``review_wiring_head`` given ``$ids`` of the
    entries they found. A read with nothing to ask is not run."""
    pairs = [[b["kind"], b["key"]] for b in brokens]
    bound = base.read("review_wiring_bound", {"pairs": pairs}) if pairs else []
    writes = base.read("review_wiring_writes", {"pairs": pairs}) if pairs else []
    entry_ids = sorted({row[2] for row in (*bound, *writes) if len(row) > 2 and isinstance(row[2], str)})
    held = {row[0] for row in head.read("review_wiring_head", {"ids": entry_ids})} if entry_ids else set()
    return config_wiring(brokens, bound, writes, held)


def split_existing(head_tm: dict[str, Any], base_tm: dict[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(the code that stays in testImpact, the existing code)``. An entry is existing when it is untested impacted code in the head and the base test map holds the same
    ``(repoId, path, qname)`` as untested code too; the base holding it as tested, or not at all (new code, or code the change newly impacts), makes it new. An anchor is never existing.

    One more case is existing: the head entry has ``runtimeData: false`` and the base held it with runtime evidence (``runtime`` or ``both``). On a patch preview the head's coverage run is stale and
    writes no ``RAN`` edge, so the head could not see what the base's run saw: not measured is not a regression, and it is counted existing. A ``--head`` preview (a merged run at the head
    commit, ``runtimeData: true``) measured the head, so the same input there is new."""
    base = {(e["repoId"], e["path"], e["qname"]): e["coverageState"] for e in base_tm["code"]} if base_tm else {}
    kept, existing = [], []
    for e in head_tm["code"]:
        was = base.get((e["repoId"], e["path"], e["qname"]))
        unproven = was == "neither" or (was in ("runtime", "both") and not e["runtimeData"])
        same = e["role"] == "impacted" and e["coverageState"] == "neither" and unproven
        (existing if same else kept).append(e)
    return kept, existing


# ---------------------------------------------------------------------------------------------
# The base side.
# ---------------------------------------------------------------------------------------------

def base_anchors(base: Reader, head: Sequence[A.SymbolAnchor], gone: Sequence[A.SymbolAnchor]) -> list[A.SymbolAnchor]:
    """The symbols of the change as the base graph holds them: ``gone`` (met on the base) and each ``head`` symbol the base holds at the same ``(repoId, path, qname)``, with the base's own id and lines
    (the test map verifies an anchor against the graph it reads). A symbol the base does not hold (new code) is not in the list. In id order."""
    out = {a.symbol_id: a for a in gone}
    for a in head:
        for row in base.read("symbol_by_qname", {"repo": a.repo_id, "qname": a.qname}):
            if len(row) != 6 or not (isinstance(row[0], str) and isinstance(row[1], str) and isinstance(row[2], str) and _int(row[3]) and (row[4] is None or _int(row[4]))):
                raise _bad("symbol_by_qname")
            if row[2] == a.path:
                out.setdefault(row[0], A.SymbolAnchor(row[0], a.qname, a.repo_id, row[2], row[1], row[3], row[4]))
    return [out[k] for k in sorted(out)]


def _probe(reader: Reader, symbol_ids: Sequence[str]) -> list[dict[str, Any]]:
    """The reads a test map makes for any symbol (facts, runtime tests, runs, the first three reach reads), for ids the graph does not hold: the review's recipe names them on both
    graphs whatever the change, so it can be replayed by the same rule. Returns the graph's runs."""
    ids = sorted(set(symbol_ids))
    TM.read_facts(reader, ids)
    TM.read_runtime_tests(reader, ids)
    TM.Callers(reader).of(ids)
    return TM.read_runs(reader)


# ---------------------------------------------------------------------------------------------
# The builder.
# ---------------------------------------------------------------------------------------------

def build_review_answer(head_reader: Callable[[], Reader], base_reader: Callable[[], Reader], head: Sequence[A.SymbolAnchor], gone: Sequence[A.SymbolAnchor], *, show_existing: bool = False,
                        builder: Callable[..., dict] = AB.build_answer, test_builder: Callable[..., dict] = TM.build_test_answer) -> dict[str, Any]:
    """The validated, canonical ``review`` answer for the symbols a change touches in a preview: ``head`` are walked on the head graph, ``gone`` (met on the base, lost by the head) on the base
    graph. ``head_reader`` and ``base_reader`` return a fresh reader of the head and the base overlay each (the recipe lists each reader's own reads); ``show_existing`` adds the ``existing`` group
    (the count is always stated).

    Only the four review sections replay from the recipe. The impact walks of ``gone`` anchors run on the base reader but are recorded under head names (the collapse of ``merge_answers(sides=True)``), so
    ``recipe_graph`` sends them to the head overlay: ``items`` and ``groups`` of a gone symbol are not replayable, the sections are."""
    head, gone = list(head), list(gone)
    if not (head or gone):
        raise ValueError("a review needs at least one changed symbol")
    walks = [builder(head_reader(), a, question="impact") for a in head] + [builder(base_reader(), a, question="impact") for a in gone]
    doc = answer.merge_answers(walks, sides=True)
    hr, br = head_reader(), base_reader()
    head_overlay, base_overlay = getattr(hr, "overlay", None), getattr(br, "overlay", None)
    if head_overlay is None or base_overlay is None:
        raise ValueError("a review reads a preview's head and base graphs")
    # (2) the head test map
    if head:
        tdoc = test_builder(hr, head, question="test-map")
        tm, test_units, stamp = tdoc["testMap"], tdoc["staleness"]["units"], tdoc["stamp"]
    else:
        runs = _probe(hr, [a.symbol_id for a in gone])
        tm, test_units, stamp = {"reachBound": config.LEVEL_GUARD, "tests": [], "code": [], "runs": runs, "possibleTestsCap": answer.TESTS_POSSIBLE_MAX}, [], ST.stamp(hr)
    lost = sorted(a.symbol_id for a in gone if not answer.runtime_data(tm["runs"], a.repo_id, a.path or "", False))      # the symbols the head lost are anchors the request asked about too
    if lost:
        tm["unmeasuredAnchors"] = sorted({*tm.get("unmeasuredAnchors", ()), *lost})
    # (3) the base test map, which only decides ``existing``
    banchors = base_anchors(br, head, gone)
    if banchors:
        btm = test_builder(br, banchors, question="test-map")["testMap"]
    else:
        _probe(br, [a.symbol_id for a in head])
        btm = None
    ST.stamp(br)                                                                                   # the base's stamp and units are read for every review (V22 requires their twins)
    gone_units = {a.unit_id for a in gone if a.unit_id}                                            # met on the base: it holds them, a missing row is a graph defect
    ST.unit_entries(br, gone_units, may_lack={a.unit_id for a in head if a.unit_id} - gone_units)  # a head symbol's unit may exist only at head (a per-file unit of an added file)
    kept, existing = split_existing(tm, btm)
    tm["code"] = kept
    # (4) the removed points, their wiring in the base and what the head still holds
    brokens = broken_contracts(hr.read("review_delta"))
    wiring = read_wiring(hr, br, brokens)
    # the document
    shown = existing if show_existing else []
    queries = {q["name"]: q for q in doc["recipe"]["queries"]}
    queries.update({q["name"]: q for q in hr.recipe_queries()})
    queries.update({BASE + q["name"]: {"name": BASE + q["name"], "cypher": q["cypher"]} for q in br.recipe_queries()})
    units = {u["unitId"]: u for u in doc["staleness"]["units"]}
    needed = {e["unitId"] for e in (*tm["tests"], *tm["code"], *shown)}
    for u in test_units:
        if u["unitId"] in needed:
            units.setdefault(u["unitId"], u)
    request = doc["interpretation"]["request"]
    request["useCase"] = answer.REVIEW_USE_CASE
    if show_existing:
        request["showExisting"] = True
    doc["answerSchemaVersion"] = answer.REVIEW_VERSION
    doc["stamp"] = stamp
    doc["recipe"] = {**doc["recipe"], "overlay": head_overlay, "baseOverlay": base_overlay, "queries": list(queries.values())}
    doc["staleness"] = {**doc["staleness"], "units": list(units.values())}
    if answer.unmeasured_tests_notices(tm["runs"]):
        doc["notices"] = sorted([*doc.get("notices", ()), *answer.unmeasured_tests_notices(tm["runs"])], key=lambda n: n["code"])
    doc["review"] = {"brokenContracts": brokens, "testImpact": tm, "configWiring": wiring, "securityNotAnalysed": True, "existingCount": len(existing)}
    if show_existing:
        doc["review"]["existing"] = {"code": shown}
    doc = AB.clean(doc)
    try:
        answer.validate(doc)
        return answer.canonicalize(doc)
    except answer.AnswerError as exc:
        raise AB.BuildError(f"the built review does not validate ({str(exc)[:120]})") from None
