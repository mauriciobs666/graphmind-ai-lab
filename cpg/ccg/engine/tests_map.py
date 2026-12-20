"""The test-map operator (C-1001 P3 C5b): ``tests-for-change`` and ``test-map``.

Plan: ``docs/plans/connected-code-graph-p3.md`` §3.3 and §4.3 C5b; the score is ``docs/plans/connected-code-graph-ml.md`` §8.4. Both answer with the one ``testMap`` section of
``ccg.answer`` (schema ``"1.3"``, direction ``impact``, ``recipe.algorithm`` ``tests-reach-v1``, ``items`` and ``groups`` empty; V21 holds what the schema cannot say).

* **The reach** (:func:`reverse_reach`). Whether a test exercises a function is a question about calls, not about data flow: the **reverse call reach** of a symbol, over the reads the impact walk
  already uses (``calls_in``, ``name_in``, ``to_in`` and ``via_in`` through a link, ``owner_of:CallSite``), **without the default depth bound** (``config.LEVEL_GUARD`` is the only bound; more
  levels than that is an error, never a truncation). A caller found by a ``confirmed`` call or link is ``confirmed`` at the smallest distance over confirmed paths; one found only through a name
  match, an unverified link or a possible call is ``possible`` at the smallest distance over all paths. A ``prompt-mention`` edge asserts no call and is not followed. Each call or link hop is one.
  (The impact walk is not used for this: it follows data flow, so a test that calls a wrapper whose result the changed function never reaches would be missed.)
* **tests-for-change.** The reach of each anchor symbol, filtered to the symbols that carry a ``testKind``, unioned with the tests that have a ``RAN`` edge to an anchor (merged runs only: a stale
  run writes no edge). Each test is ``static``, ``runtime`` or ``both``; a static test reached only through possible hops is ``possible``; a runtime one is ``confirmed``. ``distance`` is the smallest over anchors.
* **test-map** adds the code the anchors impact: the anchors, then the **impact** items (the impact walk at its default bound, the impact answer's own listing) that are not tests, at most
  ``config.TEST_MAP_CODE_MAX`` (anchors first, then nearest and most certain first; the rest is counted in ``codeNotClassified``). ``coverageState`` of a function is ``static``, ``runtime``, ``both`` or
  ``neither`` (``staticStatus`` ``possible`` when only possible hops reach it). Where its repository has a merged run, a function reached statically and never executed is a ``static-only``
  disagreement, one executed and never reached a ``runtime-only`` one. An untested function carries the stated additive score: reach (distinct **entry points**, here the symbols that provide a
  contract point and whose reverse reach contains the function, over confirmed hops and a confirmed ``PROVIDES``; the function itself counts when it provides one; ``ccg.answer.reach_points``
  holds the bands; plus one when an entry point is in another repository), security (stated zero: P5 owns it), recent change (``changeCount``: 0, 1, 2 at none, one, two or more in-window commits) and
  complexity (0, 1, 2 at under 5, 5-14, 15 or more; unknown is 0). An untested function reached by entry points only through possible hops is in the ``reachability-uncertain`` tier, after every
  scored one. CLI mains are not entry points (no pack lifts them); possible-only reach is shown, never scored.
* **Order** is ``ccg.answer.canonicalize``'s: untested by tier, total, entry-point reach, symbol id; then the tested by repository, path, line, id. The same snapshot gives the same bytes.
* Anchors are symbols: a contract or config anchor is :class:`ValueError` here (the client says ``not-built``). Every row read is checked against the shape its query promises and refused otherwise
  (the store is untrusted input): a malformed fact is :class:`GraphDataError`, never repaired.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ccg import answer
from ccg.engine import answer_build as AB
from ccg.engine import anchors as A
from ccg.engine import bfs, config
from ccg.engine import staleness as ST
from ccg.engine.reader import GraphDataError, Reader

QUESTIONS = answer.TEST_USE_CASES
TEST_KINDS = ("unit", "integration", "e2e")
ALGORITHM = {"id": answer.TEST_ALGORITHM, "version": "1.0"}
_HEX32 = re.compile(r"[0-9a-f]{32}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_REPO = re.compile(r"[a-z0-9._-]+")


def _bad(query: str, what: str) -> GraphDataError:
    return GraphDataError(f"query {query!r} returned {what}")


# ---------------------------------------------------------------------------------------------
# The reads, checked.
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    """What the store says of one symbol: where it is, whether it is a test (and of what kind), and the two score inputs the symbol carries."""
    symbol_id: str
    repo_id: str
    unit_id: str
    qname: str
    path: str
    line_start: int
    test_kind: str | None
    change_count: int | None
    complexity: int | None


def _int(v: Any) -> bool:
    return type(v) is int


def read_facts(reader: Reader, symbol_ids: Iterable[str]) -> dict[str, Fact]:
    """The facts of ``symbol_ids`` (one ``symbol_facts`` read). A symbol the store does not hold is absent; a malformed row is :class:`GraphDataError`."""
    need = sorted(set(symbol_ids))
    out: dict[str, Fact] = {}
    if not need:
        return out
    for row in reader.read("symbol_facts", {"ids": need}):
        if len(row) != 9:
            raise _bad("symbol_facts", "a malformed row")
        sid, repo, unit, qname, path, line, kind, changes, cx = row
        if not (isinstance(sid, str) and sid in need and sid not in out and isinstance(repo, str) and _REPO.fullmatch(repo) and isinstance(unit, str) and _HEX32.fullmatch(unit)
                and isinstance(qname, str) and isinstance(path, str) and _int(line) and line >= 1 and (kind is None or kind in TEST_KINDS)
                and (changes is None or (_int(changes) and changes >= 0)) and (cx is None or (_int(cx) and cx >= 0))):
            raise _bad("symbol_facts", "a malformed row")
        out[sid] = Fact(sid, repo, unit, qname, path, line, kind, changes, cx)
    return out


def read_runtime_tests(reader: Reader, symbol_ids: Iterable[str]) -> dict[str, set[str]]:
    """``{symbol id: ids of the tests with a RAN edge to it}`` (merged runs only)."""
    need = sorted(set(symbol_ids))
    out: dict[str, set[str]] = {}
    if not need:
        return out
    for row in reader.read("ran_in", {"ids": need}):
        if len(row) != 2 or not (isinstance(row[0], str) and row[0] in need and isinstance(row[1], str) and _HEX32.fullmatch(row[1])):
            raise _bad("ran_in", "a malformed row")
        out.setdefault(row[0], set()).add(row[1])
    return out


#: the optional ``CoverageRunEntry`` counts, in the order of the ``coverage_runs`` columns after ``measuredRoots``
_RUN_COUNTS = ("processTests", "unmeasuredProcessTests", "unattributedFixtureTests", "stateCoupledTests")


def read_runs(reader: Reader) -> list[dict[str, Any]]:
    """Every ``CoverageRun`` of the snapshot as the answer's ``runs`` entries (unsorted: ``canonicalize`` orders them)."""
    out = []
    for row in reader.read("coverage_runs"):
        if len(row) != 12:
            raise _bad("coverage_runs", "a malformed row")
        rid, repo, commit, at, tool, status, built, roots, *counts = row
        ok = (isinstance(rid, str) and _HEX32.fullmatch(rid) and isinstance(repo, str) and _REPO.fullmatch(repo) and isinstance(commit, str) and _COMMIT.fullmatch(commit)
              and isinstance(at, str) and _TIME.fullmatch(at) and isinstance(tool, str) and status in ("merged", "stale") and (built is None or (isinstance(built, str) and _COMMIT.fullmatch(built)))
              and (roots is None or (isinstance(roots, (list, tuple)) and all(isinstance(r, str) for r in roots)))
              and all(c is None or (_int(c) and c >= 0) for c in counts))
        if not ok:
            raise _bad("coverage_runs", "a malformed row")
        try:
            datetime.strptime(at, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            raise _bad("coverage_runs", "a malformed time") from None
        out.append({"runId": rid, "repoId": repo, "commit": commit, "collectedAt": at, "tool": tool, "status": status, **({"builtCommit": built} if built else {}),
                    **({"measuredRoots": sorted(roots)} if roots else {}),
                    **{name: c for name, c in zip(_RUN_COUNTS, counts) if c is not None}})       # null = a graph built before the counts: the entry omits it
    return out


def read_entry_points(reader: Reader, symbol_ids: Iterable[str]) -> dict[str, bool]:
    """``{symbol id: confirmed}`` for each symbol that provides a contract point (an entry point); ``confirmed`` is true when some ``PROVIDES`` edge of it is ``confirmed``."""
    need = sorted(set(symbol_ids))
    out: dict[str, bool] = {}
    if not need:
        return out
    for row in reader.read("provides_out", {"ids": need}):
        if len(row) != 6 or not (isinstance(row[0], str) and row[0] in need and row[4] in ("confirmed", "possible")):
            raise _bad("provides_out", "a malformed row")
        out[row[0]] = out.get(row[0], False) or row[4] == "confirmed"
    return out


# ---------------------------------------------------------------------------------------------
# The reach.
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Hit:
    """A symbol the reverse call reach found: the smallest distance over confirmed paths when ``confirmed``, else over all paths."""
    distance: int
    confirmed: bool

    @property
    def status(self) -> str:
        return "confirmed" if self.confirmed else "possible"


class Callers:
    """The callers of symbols, read once per symbol: ``of(ids)`` is ``{id: {caller id: confirmed}}``. A caller is the owner of a call site that calls the symbol (``calls_in``, or ``name_in``:
    possible), or that reaches it through a link (``to_in`` then ``via_in``: confirmed only when both edges are). A mention edge is no call and is skipped. One ``Callers`` serves any number of
    reaches of one snapshot, so a walk of the impact's code reads each symbol's callers once."""

    def __init__(self, reader: Reader):
        self._reader = reader
        self._memo: dict[str, dict[str, bool]] = {}

    def _rows(self, name: str, ids: Sequence[str], width: int) -> list[tuple]:
        out = []
        for row in self._reader.read(name, {"ids": list(ids)}):
            if len(row) != width or not (isinstance(row[0], str) and isinstance(row[1], str) and row[1]):
                raise _bad(name, "a malformed row")
            out.append(row)
        return out

    @staticmethod
    def _sure(name: str, status: Any, reason: Any) -> bool | None:
        """``True`` confirmed, ``False`` possible, ``None`` a mention (no call)."""
        if status not in ("confirmed", "possible") or not (reason is None or isinstance(reason, str)):
            raise _bad(name, "a malformed row")
        if reason in config.MENTION_REASONS:
            return None
        return status == "confirmed"

    def _fetch(self, ids: Sequence[str]) -> None:
        sites: dict[str, list[tuple[str, bool]]] = {}                    # call site -> [(callee, confirmed)]

        def add(symbol: str, site: str, ok: bool) -> None:
            sites.setdefault(site, []).append((symbol, ok))

        for r in self._rows("calls_in", ids, 9):
            sure = self._sure("calls_in", r[7], r[8])
            if sure is not None:
                add(r[0], r[1], sure)
        for r in self._rows("name_in", ids, 8):
            add(r[0], r[1], False)                                      # a name match is never more than possible
        links: dict[str, list[tuple[str, bool]]] = {}                    # link -> [(symbol it reaches, confirmed)]
        for r in self._rows("to_in", ids, 6):
            sure = self._sure("to_in", r[3], r[4])
            if sure is not None:
                links.setdefault(r[1], []).append((r[0], sure))
        if links:
            for r in self._rows("via_in", sorted(links), 10):
                sure = self._sure("via_in", r[7], r[8])
                if sure is not None:
                    for symbol, ok in links[r[0]]:
                        add(symbol, r[1], ok and sure)
        found: dict[str, dict[str, bool]] = {i: {} for i in ids}
        if sites:
            for r in self._rows("owner_of:CallSite", sorted(sites), 9):
                for symbol, ok in sites.get(r[0], ()):
                    if r[1] != symbol:                                   # a function that calls itself is not its own caller
                        found[symbol][r[1]] = found[symbol].get(r[1], False) or ok
        self._memo.update(found)

    def of(self, ids: Iterable[str]) -> dict[str, dict[str, bool]]:
        ids = sorted(set(ids))
        missing = [i for i in ids if i not in self._memo]
        if missing:
            self._fetch(missing)
        return {i: self._memo[i] for i in ids}


def reverse_reach(callers: Callers, start: str, *, level_guard: int | None = None) -> dict[str, Hit]:
    """Every symbol that calls ``start``, directly or not, with its :class:`Hit`; ``start`` itself is never in it. Two level-synchronous searches share the callers read: one over every edge (the
    smallest distance of any path) and one over confirmed edges only (the smallest distance of a confirmed path). More than ``level_guard`` (``config.LEVEL_GUARD``) levels is
    :class:`ccg.engine.answer_build.BuildError`: the reach is never cut short silently."""
    guard = config.LEVEL_GUARD if level_guard is None else level_guard
    anyd: dict[str, int] = {start: 0}
    okd: dict[str, int] = {start: 0}
    all_front, ok_front = {start}, {start}
    level = 0
    while all_front or ok_front:
        level += 1
        if level > guard:
            raise AB.BuildError(f"the reach exceeded {guard} levels")
        table = callers.of(all_front | ok_front)
        nxt_all, nxt_ok = set(), set()
        for sid in sorted(all_front):
            for caller in table[sid]:
                if caller not in anyd:
                    anyd[caller] = level
                    nxt_all.add(caller)
        for sid in sorted(ok_front):
            for caller, sure in table[sid].items():
                if sure and caller not in okd:
                    okd[caller] = level
                    nxt_ok.add(caller)
        all_front, ok_front = nxt_all, nxt_ok
    return {sid: (Hit(okd[sid], True) if sid in okd else Hit(anyd[sid], False)) for sid in anyd if sid != start}


def band(value: int | None, edges: Sequence[int]) -> int:
    """The points of ``value`` against ascending ``edges``: one per edge it reaches (``None`` is 0)."""
    return 0 if value is None else sum(1 for e in edges if value >= e)


def _recent_change(change_count: int | None) -> int:
    return min(2, change_count or 0)


# ---------------------------------------------------------------------------------------------
# The builder.
# ---------------------------------------------------------------------------------------------

class _Facts:
    """The facts read so far, by symbol id: every id asked for is read once, in one batched query per call."""

    def __init__(self, reader: Reader):
        self._reader, self._known = reader, {}

    def need(self, ids: Iterable[str]) -> None:
        fresh = {i for i in ids if i not in self._known}
        if fresh:
            self._known.update(read_facts(self._reader, fresh))

    def __getitem__(self, sid: str) -> Fact:
        try:
            return self._known[sid]
        except KeyError:
            raise GraphDataError("a symbol the answer names has no Symbol row") from None


def _identity(f: Fact) -> dict[str, Any]:
    return {"symbolId": f.symbol_id, "repoId": f.repo_id, "unitId": f.unit_id, "qname": f.qname, "path": f.path, "lineStart": f.line_start}


def _tests_of(reach: Mapping[str, Hit], facts: _Facts) -> list[tuple[str, Hit]]:
    return [(sid, hit) for sid, hit in sorted(reach.items()) if facts[sid].test_kind is not None]


def _cap_possible(entries: list[dict[str, Any]], anchor_repos: set[str], window: Mapping[str, int] | None = None) -> tuple[list[dict[str, Any]], int, int | None]:
    """The ``possible`` tests of the page (the nearest ``TESTS_POSSIBLE_MAX`` without a ``window``; with one, ``ordered[offset : offset + limit]``) by ``(distance, in an anchor's repository first,
    repoId, path, symbolId)``, and every ``confirmed`` test on the first page (never capped); also how many ``possible`` ones lie after the page and the smallest distance among them (``None`` when none does)."""
    offset, limit = (0, answer.TESTS_POSSIBLE_MAX) if window is None else (window["offset"], window["limit"])
    possible = sorted((e for e in entries if e["status"] == "possible"), key=lambda e: (e["distance"], e["repoId"] not in anchor_repos, e["repoId"], e["path"], e["symbolId"]))
    kept, cut = possible[offset:offset + limit], possible[offset + limit:]
    return ([e for e in entries if e["status"] == "confirmed"] if offset == 0 else []) + kept, len(cut), cut[0]["distance"] if cut else None


def _test_entries(reaches: Mapping[str, Mapping[str, Hit]], runtime: Mapping[str, set[str]], facts: _Facts) -> list[dict[str, Any]]:
    """Per test: the evidence (static, runtime, both), the status, the smallest distance over the anchors that reach it statically, and the anchors it exercises."""
    found: dict[str, dict[str, list]] = {}
    for anchor_id, reach in reaches.items():
        for sid, hit in _tests_of(reach, facts):
            found.setdefault(sid, {"static": [], "runtime": []})["static"].append((anchor_id, hit))
    for anchor_id, tests in runtime.items():
        for sid in tests:
            if facts[sid].test_kind is not None:               # a RAN edge from a symbol that is no test is no test of anything
                found.setdefault(sid, {"static": [], "runtime": []})["runtime"].append(anchor_id)
    out = []
    for sid, e in found.items():
        static, rt = e["static"], e["runtime"]
        entry = {**_identity(facts[sid]), "testKind": facts[sid].test_kind, "evidence": "both" if static and rt else "static" if static else "runtime",
                 "anchors": sorted({a for a, _ in static} | set(rt))}
        if static:
            entry["distance"] = min(h.distance for _, h in static)
        entry["status"] = "confirmed" if rt or any(h.confirmed for _, h in static) else "possible"
        out.append(entry)
    return out


def _code_scope(items: Mapping[str, bfs.Item], symbol_anchors: Sequence[str], facts: _Facts) -> tuple[list[str], int]:
    """``(the symbols to classify, how many were cut)``: the symbol anchors, then the non-test symbols the impact walk listed, nearest and most certain first."""
    others = sorted((sid for sid in items if sid not in symbol_anchors and facts[sid].test_kind is None), key=lambda s: (items[s].status != "confirmed", items[s].distance, s))
    ordered = [*symbol_anchors, *others]
    cap = config.TEST_MAP_CODE_MAX
    return ordered[:cap], max(0, len(ordered) - cap)


def _score(f: Fact, confirmed: int, cross: bool) -> dict[str, int]:
    parts = {"reach": answer.reach_points(confirmed, cross), "security": 0, "recentChange": _recent_change(f.change_count), "complexity": band(f.complexity, (5, 15))}
    return {**parts, "total": sum(parts.values())}


def _code_entries(scope: Sequence[str], reaches: Mapping[str, Mapping[str, Hit]], runtime: Mapping[str, set[str]], facts: _Facts, runs: Sequence[Mapping[str, Any]],
                  anchor_ids: set[str], entries: Mapping[str, bool]) -> list[dict[str, Any]]:
    out = []
    for sid in scope:
        f, reach = facts[sid], reaches[sid]
        static = _tests_of(reach, facts)
        rt = [t for t in runtime.get(sid, ()) if facts[t].test_kind is not None]
        state = "both" if static and rt else "static" if static else "runtime" if rt else "neither"
        data = answer.runtime_data(runs, f.repo_id, f.path, bool(rt))
        e: dict[str, Any] = {**_identity(f), "role": "anchor" if sid in anchor_ids else "impacted", "coverageState": state, "runtimeData": data}
        if static:
            e["staticStatus"] = "confirmed" if any(h.confirmed for _, h in static) else "possible"
        if state == "static" and data:
            e["disagreement"] = "static-only"
        elif state == "runtime":
            e["disagreement"] = "runtime-only"
        if state == "neither":
            confirmed, possible = set(), set()
            for other in {sid, *reach}:
                if other not in entries or facts[other].test_kind is not None:
                    continue
                sure = entries[other] and (other == sid or reach[other].confirmed)
                (confirmed if sure else possible).add(other)
            cross = any(facts[o].repo_id != f.repo_id for o in confirmed)
            e.update(tier="reachability-uncertain" if not confirmed and possible else "scored", reachEntryPoints=len(confirmed), reachPossibleEntryPoints=len(possible),
                     crossComponent=cross, score=_score(f, len(confirmed), cross))
        out.append(e)
    return out


def _impact_items(reader: Reader, anchor: A.SymbolAnchor) -> tuple[dict[str, bfs.Item], int, frozenset[str]]:
    """The impact walk of one anchor at the default bound: ``(its symbol items by id, what it left unexplored, the languages whose flow it did not enumerate)``."""
    node = ("Symbol", anchor.symbol_id)
    w = bfs.walk(reader, node, None, column=bfs.IMPACT)
    facts = {k: dict(v) for k, v in w.facts.items()}
    facts[node] = {**facts.get(node, {}), "repo": anchor.repo_id, "unit": anchor.unit_id, "path": anchor.path, "line": anchor.line_start, "name": anchor.qname}
    return {it.id: it for it in w.items() if it.kind == "symbol"}, w.unexplored, w.flow_langs(reader, facts)


def build_test_answer(reader: Reader, anchors: Sequence[Any], *, question: str, window: Mapping[str, int] | None = None) -> dict[str, Any]:
    """The validated, canonical ``tests-for-change`` or ``test-map`` answer for ``anchors`` (resolved symbol anchors of one snapshot; a change gives its symbols). ``window`` (``{"offset", "limit"}``,
    validated by the client) pages the ``possible`` tests: the request echoes it and the answer carries ``possibleTestsTotal``; absent, the answer is the default one."""
    if question not in QUESTIONS:
        raise ValueError(f"unknown question {question!r}"[:64])
    anchors = list(anchors)
    if not anchors:
        raise ValueError("a test map needs at least one anchor")
    if not all(isinstance(a, A.SymbolAnchor) for a in anchors):
        raise ValueError("a test map is asked of symbols")
    entries_of_anchors = [AB._anchor_parts(a)[1] for a in anchors]
    for a in anchors:
        AB._verify_anchor(reader, a)
    stamp0 = ST.stamp(reader)
    symbol_anchors = [a.symbol_id for a in anchors]
    callers, facts = Callers(reader), _Facts(reader)
    deep = {a.symbol_id: reverse_reach(callers, a.symbol_id) for a in anchors}           # the tests column: no depth bound but the guard
    facts.need({s for r in deep.values() for s in r} | set(symbol_anchors))
    scope: list[str] = []
    cut, unexplored, bound, flow = 0, 0, config.LEVEL_GUARD, frozenset()
    scope_reach: dict[str, Mapping[str, Hit]] = {}
    if question == "test-map":
        impacted: dict[str, bfs.Item] = {}
        bound = config.DEFAULT_DEPTH_BOUND
        for a in anchors:
            items, left, langs = _impact_items(reader, a)
            unexplored, flow = unexplored + left, flow | langs
            for sid, it in items.items():
                if sid not in impacted or (it.status != "confirmed", it.distance) < (impacted[sid].status != "confirmed", impacted[sid].distance):
                    impacted[sid] = it
        facts.need(impacted)
        scope, cut = _code_scope(impacted, symbol_anchors, facts)
        facts.need(scope)
        for sid in scope:
            scope_reach[sid] = deep[sid] if sid in deep else reverse_reach(callers, sid)
        facts.need({s for r in scope_reach.values() for s in r})
    runtime = read_runtime_tests(reader, set(symbol_anchors) | set(scope))
    facts.need({t for ts in runtime.values() for t in ts})
    runs = read_runs(reader)
    entries = _test_entries(deep, {a: runtime.get(a, set()) for a in symbol_anchors}, facts)
    tests, not_listed, nearest_unlisted = _cap_possible(entries, {facts[a].repo_id for a in symbol_anchors}, window)
    code: list[dict[str, Any]] = []
    if question == "test-map":
        untested = [s for s in scope if not _tests_of(scope_reach[s], facts) and not [t for t in runtime.get(s, ()) if facts[t].test_kind is not None]]
        entry_points = read_entry_points(reader, {o for s in untested for o in {s, *scope_reach[s]}})
        code = _code_entries(scope, scope_reach, runtime, facts, runs, set(symbol_anchors), entry_points)
    test_map: dict[str, Any] = {"reachBound": config.LEVEL_GUARD, "tests": tests, "code": code, "runs": runs}
    test_map["possibleTestsCap"] = answer.TESTS_POSSIBLE_MAX if window is None else window["limit"]
    if window is not None:
        test_map["possibleTestsTotal"] = sum(1 for e in entries if e["status"] == "possible")
    if not_listed:
        test_map["possibleTestsNotListed"], test_map["nearestUnlistedDistance"] = not_listed, nearest_unlisted
    if cut:
        test_map["codeNotClassified"] = cut
    unmeasured = sorted(a for a in set(symbol_anchors)
                        if not answer.runtime_data(runs, facts[a].repo_id, facts[a].path, any(facts[t].test_kind is not None for t in runtime.get(a, ()))))
    if unmeasured:
        test_map["unmeasuredAnchors"] = unmeasured
    staleness = {"units": ST.unit_entries(reader, {e["unitId"] for e in tests + code})}
    stamp = ST.stamp(reader)
    if stamp != stamp0:
        raise AB.BuildError("the snapshot changed during the build")
    doc: dict[str, Any] = {
        "answerSchemaVersion": "1.3",
        "interpretation": {"status": "resolved", "request": {"useCase": question, "direction": "impact", "anchors": entries_of_anchors}},
        "recipe": {"algorithm": dict(ALGORITHM), "queries": reader.recipe_queries(), "guards": {"visitedSeedsAnchor": True, "levelGuard": config.LEVEL_GUARD}},
        "stamp": stamp,
        "staleness": staleness,
        "items": [],
        "groups": [],
        "depthBound": {"bound": bound, "unexplored": unexplored},
        "testMap": test_map,
    }
    if getattr(reader, "overlay", None) is not None:
        doc["recipe"]["overlay"] = reader.overlay
    if window is not None:
        doc["interpretation"]["request"]["possibleTestsWindow"] = {"offset": window["offset"], "limit": window["limit"]}
    notices = ([{"code": answer.FLOW_NOTICE, "langs": sorted(flow)}] if flow else []) + answer.unmeasured_tests_notices(runs)
    if notices:
        doc["notices"] = notices
    doc = AB.clean(doc)
    try:
        answer.validate(doc)
        return answer.canonicalize(doc)
    except answer.AnswerError as exc:
        raise AB.BuildError(f"the built answer does not validate ({str(exc)[:80]})") from None
