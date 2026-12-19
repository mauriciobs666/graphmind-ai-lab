"""T2 of ``docs/plans/connected-code-graph-p3-test-map-rework.md``: the planted AC-14 world (``tests/fixtures/ac14_planted/world.json``, expected sets in ``expected.json``, both written by T0
before any implementation and READ-ONLY here) loaded through the in-memory reader and checked case by case.

The loader follows the world's own ``doc`` key. The cap cases (HUB1, HUB2, CAP200, CAP201: T3) read the keys ``testsConfirmed``, ``testsPossibleInKeyOrder``, ``testsPossibleNotListed``, ``listedPossibleCount``, ``listedTotal`` and the three
cap fields; the fixtures are never edited
here: a value that looks wrong is a request to ``qa-engineer``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from engine_answer_helpers import hexify, hid
from engine_walk_helpers import G
from tests_map_helpers import RUN_AT, MapReader, ran, sym_anchor, tag

from ccg import answer
from ccg.engine import tests_map as TM
from ccg.render import render_markdown

FIX = Path(__file__).parent / "fixtures" / "ac14_planted"
WORLD = json.loads((FIX / "world.json").read_text())
EXPECTED = json.loads((FIX / "expected.json").read_text())
COMMITS = WORLD["commits"]


def _expand(entry: dict) -> list[str]:
    return [f"{entry['prefix']}{n:0{entry['pad']}d}" for n in range(entry["count"])]


def load_world():
    """The world as a hexified ``G``; returns ``(g, ids_by_name, name_by_id)``."""
    units = WORLD["units"]
    first = units[0]
    g = G(repo=first["repoId"], unit=first["unitId"], lang=first["language"])
    for u in units[1:]:
        g.unit_node(u["unitId"], u["repoId"], root=u["rootPath"], lang=u["language"])
    for r in WORLD["repos"]:
        g.node("Repo", repoId=r["repoId"], headCommit=COMMITS["C1"] if r["headCommit"] == COMMITS["C1"] else r["headCommit"])
    per_path: dict[str, int] = {}
    where: dict[str, dict] = {}

    def add(name, repo, unit, path, **extra):
        k = per_path.get(path, 0)
        per_path[path] = k + 1
        start = extra.pop("lines", None) or (10 * k + 3)
        g.sym(name, f"{path}::{name}", path=path, start=start, end=start + 6, unit=unit, repo=repo)
        props = {p: extra[p] for p in ("testKind", "complexity", "changeCount") if p in extra}
        if props:
            tag(g, name, **props)
        where[name] = {"repo": repo, "unit": unit, "path": path, "start": start}

    for s in WORLD["symbols"]:
        add(s["name"], s["repo"], s["unit"], s["path"], **{k: v for k, v in s.items() if k in ("testKind", "complexity", "changeCount")})
    for grp in WORLD["symbolGroups"]:
        for n in range(grp["count"]):
            add(f"{grp['prefix']}{n:0{grp['pad']}d}", grp["repo"], grp["unit"], grp["pathTemplate"].format(n=f"{n:0{grp['pad']}d}"), testKind=grp["testKind"])

    def site(frm, to, status):
        w = where[frm]
        cid = f"c_{frm}_{to}"
        g.site(cid, frm, line=w["start"] + 1, callee=to, path=w["path"], unit=w["unit"], repo=w["repo"])
        if status == "confirmed":
            g.calls(cid, to)
        else:
            g.calls_name(cid, to, name=to)

    for c in WORLD["calls"]:
        site(c["from"], c["to"], c["status"])
    for grp in WORLD["callGroups"]:
        for n in range(grp["count"]):
            site(f"{grp['fromPrefix']}{n:0{grp['pad']}d}", grp["to"], grp["status"])
    for cp in WORLD["contractPoints"]:
        g.cp(cp["id"], key=cp["key"], kind=cp["kind"])
    for p in WORLD["provides"]:
        g.provides(p["symbol"], p["cp"], status=p["status"])
    for lk in WORLD["links"]:
        g.link(lk["id"], provider=lk["provider"], cp=lk["cp"], to_unit=lk["toUnit"], status=lk["status"], kind=lk["kind"])
    for c in WORLD["consumes"]:
        w = where[c["owner"]]
        g.site(c["site"], c["owner"], line=w["start"] + 2, callee="consumed", path=w["path"], unit=w["unit"], repo=w["repo"])
        g.consumes(c["site"], c["cp"], status=c["status"])
        g.via(c["site"], c["link"], status=c["status"])
    for r in WORLD["runs"]:
        g.node("CoverageRun", runId=hid(r["run"]), repoId=r["repo"], commit=COMMITS[r["commit"]], collectedAt=RUN_AT, tool="coverage.py 7.6", status=r["status"],
               builtCommit=COMMITS[r["builtCommit"]], measuredRoots=r["measuredRoots"])
    for e in WORLD["ran"]:
        ran(g, e["test"], e["target"], e["run"])
    g, ids_ = hexify(g)
    return g, ids_, {v: k for k, v in ids_.items()}


@pytest.fixture(scope="module")
def planted():
    return load_world()


def _build(planted, use_case, names):
    g, ids_, _ = planted
    return TM.build_test_answer(MapReader(g), [sym_anchor(g, ids_, n) for n in names], question=use_case)


def _test_row(t, inv):
    return (inv[t["symbolId"]], t["testKind"], t["evidence"], t["status"], t.get("distance"), tuple(sorted(inv[a] for a in t["anchors"])))


def _expected_row(t):
    return (t["name"], t["testKind"], t["evidence"], t["status"], t.get("distance"), tuple(sorted(t["anchors"])))


def _expand_segments(segments) -> list[dict]:
    """``{prefix, pad, from, to, ...row fields}`` -> one expected test row per name (A13: prefix + zero-padded n, inclusive)."""
    return [{"name": f"{s['prefix']}{n:0{s['pad']}d}", **{k: v for k, v in s.items() if k not in ("prefix", "pad", "from", "to")}} for s in segments for n in range(s["from"], s["to"] + 1)]


def _check_cap(tm, req, inv, ids_):
    """The cap cases: the confirmed set is exact and uncapped, the listed possible set is exactly the kept prefix of the key (the answer's array is canonical order, so its order carries no key: A2
    is read as the selection), the not-listed ones are absent, and the three disclosure fields read as stated."""
    assert tm["possibleTestsCap"] == req["possibleTestsCap"] == answer.TESTS_POSSIBLE_MAX
    for key in ("possibleTestsNotListed", "nearestUnlistedDistance"):
        if req[key] == "absent":
            assert key not in tm
        else:
            assert tm[key] == req[key]
    got = [_test_row(t, inv) for t in tm["tests"]]
    confirmed = [r for r in got if r[3] == "confirmed"]
    possible = [r for r in got if r[3] == "possible"]
    assert sorted(confirmed) == sorted(_expected_row(t) for t in req["testsConfirmed"])
    assert sorted(possible) == sorted(_expected_row(t) for t in _expand_segments(req["testsPossibleInKeyOrder"]))
    assert len(possible) == req["listedPossibleCount"] and len(got) == req["listedTotal"]
    listed = {ids_[t["name"]] for t in _expand_segments(req["testsPossibleInKeyOrder"])}
    assert {t["symbolId"] for t in tm["tests"]} >= listed
    for t in _expand_segments(req["testsPossibleNotListed"]):
        assert ids_[t["name"]] not in {x["symbolId"] for x in tm["tests"]}


CASES = [(c["id"], i, r) for c in EXPECTED["cases"] for i, r in enumerate(c["requests"])]


@pytest.mark.parametrize("case,i,req", CASES, ids=[f"{c}-{i}" for c, i, _ in CASES])
def test_the_planted_case_matches_its_hand_derived_expected_set(planted, case, i, req):
    _, ids_, inv = planted
    doc = _build(planted, req["useCase"], req["anchors"])
    answer.validate(doc)
    tm = doc["testMap"]
    if "testsConfirmed" in req:
        _check_cap(tm, req, inv, ids_)
    if "tests" in req and req.get("testsExact"):
        assert sorted(_test_row(t, inv) for t in tm["tests"]) == sorted(_expected_row(t) for t in req["tests"])
    for name in req.get("mustNotList", ()):
        assert ids_[name] not in {t["symbolId"] for t in tm["tests"]}
    if "unmeasuredAnchors" in req:
        got = [inv[s] for s in tm.get("unmeasuredAnchors", [])]
        assert sorted(got) == sorted(req["unmeasuredAnchors"])
        assert ("unmeasuredAnchors" in tm) == bool(req["unmeasuredAnchors"])                      # omitted when empty
        assert tm.get("unmeasuredAnchors", []) == sorted(tm.get("unmeasuredAnchors", []))
    if "runsListed" in req:
        assert {r["runId"] for r in tm["runs"]} == {hid(r) for r in req["runsListed"]}
    if req["useCase"] == "test-map":
        code = {inv[e["symbolId"]]: e for e in tm["code"]}
        assert set(code) == {e["name"] for e in req["code"]}
        for e in req["code"]:
            got = code[e["name"]]
            for k, v in e.items():
                if k == "name":
                    continue
                assert got.get(k) == v, (e["name"], k)
            if "disagreement" not in e:
                assert "disagreement" not in got, e["name"]
        untested = [inv[e["symbolId"]] for e in tm["code"] if e["coverageState"] == "neither"]
        assert set(untested) == set(req["untestedSet"])
        if req.get("orderIsExact"):
            assert untested == req["untestedOrder"]
        if req.get("securityZeroOnEveryEntry"):
            assert all(e["score"]["security"] == 0 for e in tm["code"] if "score" in e)
        if req.get("testsEqualTestsForChangeOfSameAnchors"):
            other = _build(planted, "tests-for-change", req["anchors"])
            assert tm["tests"] == other["testMap"]["tests"]
    text = render_markdown(doc).lower()
    for needle in req.get("markdownContainsAll", ()):
        assert needle.lower() in text, needle
