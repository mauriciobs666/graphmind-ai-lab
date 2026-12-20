"""P3 C5b: the test-map operator (``ccg.engine.tests_map``): ``tests-for-change`` and ``test-map`` over the planted world of ``tests/tests_map_helpers.py``.

Contract: ``docs/plans/connected-code-graph-p3.md`` §3.3 (tests-for-a-change = reverse reach without the default depth bound, filtered to ``Test``, union the tests with a ``RAN`` edge;
``static``, ``runtime`` or ``both``; reach through possible hops only is ``possible``; a stale run is listed, never merged) and §5 (AC-14: untested code expected set exact; none missing);
``docs/plans/connected-code-graph-ml.md`` §8.4 (the stated additive score, ties by reach then stable id, possible-only reach in its own tier, statically reached and never executed flagged).
"""
from __future__ import annotations

import pytest
from engine_answer_helpers import hexify, hid
from engine_walk_helpers import G
from tests_map_helpers import C1, C2, MapReader, call, mk_test, ran, run_node, sym_anchor, tag, world, world_g

from ccg import answer
from ccg.engine import config
from ccg.engine import tests_map as TM
from ccg.engine.reader import GraphDataError


def build(question, *names, g_ids=None, reader=None):
    g, ids_ = g_ids or world()
    reader = reader or MapReader(g)
    return TM.build_test_answer(reader, [sym_anchor(g, ids_, n) for n in names], question=question), ids_, reader


def by_name(entries, ids_):
    inv = {v: k for k, v in ids_.items()}
    return {inv[e["symbolId"]]: e for e in entries}


# ------------------------------------------------------------------------------------------------------ tests-for-change

def test_every_test_that_reaches_the_anchor_is_listed_at_any_depth_with_its_evidence():
    doc, ids_, _ = build("tests-for-change", "A")
    answer.validate(doc)
    tests = by_name(doc["testMap"]["tests"], ids_)
    assert {n: (t["evidence"], t["status"], t.get("distance")) for n, t in tests.items()} == {
        "t_direct": ("static", "confirmed", 1),
        "t_deep": ("static", "confirmed", 4),                    # past the default bound of 2: no depth bound on the tests column
        "t_name": ("static", "possible", 2),                     # reached only through a name match
        "t_both": ("both", "confirmed", 1),
        "t_rt": ("runtime", "confirmed", None),
    }
    assert "t_other" not in tests
    assert tests["t_deep"]["testKind"] == "integration" and tests["t_rt"]["testKind"] == "e2e" and tests["t_direct"]["testKind"] == "unit"
    assert all(t["anchors"] == [ids_["A"]] for t in tests.values())


def test_the_answer_is_a_test_use_case_document_with_no_items_and_the_unbounded_reach_stated():
    doc, ids_, reader = build("tests-for-change", "A")
    assert doc["interpretation"]["request"]["useCase"] == "tests-for-change" and doc["interpretation"]["request"]["direction"] == "impact"
    assert doc["items"] == [] and doc["groups"] == [] and doc["testMap"]["code"] == []
    assert doc["testMap"]["reachBound"] == config.LEVEL_GUARD and doc["depthBound"]["bound"] == config.LEVEL_GUARD
    assert doc["recipe"]["queries"] == sorted(reader.recipe_queries(), key=lambda q: q["name"])
    names = {q["name"] for q in doc["recipe"]["queries"]}
    assert {"symbol_facts", "ran_in", "coverage_runs"} <= names
    assert {u["unitId"] for u in doc["staleness"]["units"]} == {t["unitId"] for t in doc["testMap"]["tests"]}


def test_a_stale_run_is_listed_and_never_merged_and_a_merged_one_says_where_runtime_data_exists():
    doc, ids_, _ = build("tests-for-change", "A")
    runs = {r["status"]: r for r in doc["testMap"]["runs"]}
    assert set(runs) == {"merged", "stale"}
    assert runs["stale"]["runId"] == hid("r_stale") and runs["stale"]["commit"] == C2 and runs["stale"]["builtCommit"] == C1
    assert runs["merged"]["runId"] == hid("r_merged") and runs["merged"]["commit"] == C1


def test_a_test_reached_through_a_possible_hop_only_is_possible_and_one_through_a_confirmed_hop_wins():
    g = world_g()
    call(g, "t_name", "A", path="tests/test_name.py", line=9)                  # a second, confirmed way
    doc, ids_, _ = build("tests-for-change", "A", g_ids=hexify(g))
    t = by_name(doc["testMap"]["tests"], ids_)["t_name"]
    assert (t["status"], t["distance"]) == ("confirmed", 1)


def test_two_anchors_list_a_test_once_with_both_anchors_and_the_smaller_distance():
    doc, ids_, _ = build("tests-for-change", "A", "D")
    t = by_name(doc["testMap"]["tests"], ids_)
    assert t["t_deep"]["anchors"] == sorted([ids_["A"], ids_["D"]]) and t["t_deep"]["distance"] == 1
    assert t["t_direct"]["anchors"] == [ids_["A"]]
    assert len(doc["testMap"]["tests"]) == len({e["symbolId"] for e in doc["testMap"]["tests"]})


def test_the_same_input_gives_the_same_bytes_whatever_order_the_store_answers_in():
    from engine_answer_helpers import Shuffled
    g, ids_ = world()
    base = answer.dumps(build("tests-for-change", "A", g_ids=(g, ids_))[0])
    for seed in range(4):
        reader = Shuffled(MapReader(g), seed, reverse=bool(seed % 2))
        doc = TM.build_test_answer(reader, [sym_anchor(g, ids_, "A")], question="tests-for-change")
        assert answer.dumps(doc) == base


def test_an_anchor_no_test_reaches_has_an_empty_list_not_an_error():
    doc, _, _ = build("tests-for-change", "R")
    assert doc["testMap"]["tests"] == [] and doc["items"] == []


def test_an_unknown_question_and_no_anchor_are_refused():
    g, ids_ = world()
    with pytest.raises(ValueError):
        TM.build_test_answer(MapReader(g), [sym_anchor(g, ids_, "A")], question="impact")
    with pytest.raises(ValueError):
        TM.build_test_answer(MapReader(g), [], question="test-map")


# ------------------------------------------------------------------------------------------------------ test-map

def code_of(doc, ids_):
    return by_name(doc["testMap"]["code"], ids_)


def test_every_function_the_anchor_impacts_is_classified_and_the_expected_untested_set_is_exact():
    doc, ids_, _ = build("test-map", "A")
    answer.validate(doc)
    code = code_of(doc, ids_)
    assert set(code) == {"A", "B", "E2", "F", "P"}                        # the anchor and the impact answer's listing; tests are tests, not code
    assert {n for n, e in code.items() if e["coverageState"] == "neither"} == {"E2", "F", "P"}
    assert {n: e["coverageState"] for n, e in code.items() if e["coverageState"] != "neither"} == {"A": "both", "B": "static"}
    assert code["A"]["role"] == "anchor" and all(e["role"] == "impacted" for n, e in code.items() if n != "A")
    assert doc["depthBound"]["bound"] == config.DEFAULT_DEPTH_BOUND and doc["testMap"]["reachBound"] == config.LEVEL_GUARD


def test_a_function_reached_by_a_test_beyond_the_default_bound_is_tested():
    doc, ids_, _ = build("test-map", "A")
    code = code_of(doc, ids_)
    assert code["B"]["coverageState"] == "static" and code["B"]["staticStatus"] == "confirmed"       # t_deep -> D -> C -> B: three hops, past the bound of two; t_name reaches it only by name


def test_static_only_where_runtime_data_exists_is_flagged_as_a_disagreement():
    doc, ids_, _ = build("test-map", "A")
    code = code_of(doc, ids_)
    assert code["B"]["runtimeData"] is True and code["B"]["disagreement"] == "static-only"
    assert code["A"]["coverageState"] == "both" and "disagreement" not in code["A"]


def test_runtime_only_reach_is_flagged_and_a_repository_without_a_merged_run_has_no_runtime_data():
    g = world_g()
    mk_test(g, "t_dyn", "tests/test_dyn.py")
    ran(g, "t_dyn", "F", "r_merged")                                          # F is reached by no test statically
    doc, ids_, _ = build("test-map", "A", g_ids=hexify(g))
    code = code_of(doc, ids_)
    assert (code["F"]["coverageState"], code["F"]["disagreement"]) == ("runtime", "runtime-only")
    assert code["E2"]["runtimeData"] is False and "disagreement" not in code["E2"]      # repo-b has no run at all


def test_the_untested_score_shows_each_factor_and_the_tiers_and_the_order_follow_the_stated_rule():
    doc, ids_, _ = build("test-map", "A")
    code = doc["testMap"]["code"]
    untested = [(n, e) for n, e in sorted(code_of(doc, ids_).items(), key=lambda kv: code.index(kv[1])) if e["coverageState"] == "neither"]
    names = [n for n, _ in untested]
    e2 = dict(untested)["E2"]
    assert (e2["tier"], e2["reachEntryPoints"], e2["crossComponent"], e2["score"]) == ("scored", 1, False, {"reach": 1, "security": 0, "recentChange": 2, "complexity": 1, "total": 4})
    f = dict(untested)["F"]
    assert (f["reachEntryPoints"], f["crossComponent"], f["score"]["reach"], f["score"]["total"]) == (1, True, 2, 2)   # G (repo-b) reaches F: one entry point, in another repository
    p = dict(untested)["P"]
    assert (p["tier"], p["reachEntryPoints"], p["reachPossibleEntryPoints"], p["score"]["total"]) == ("reachability-uncertain", 0, 1, 0)
    assert names == ["E2", "F", "P"]                                         # 4, 2, then the uncertain tier last
    assert all(e["score"]["security"] == 0 for _, e in untested)


def test_the_entry_point_reach_bands_are_the_plans_literal_zero_one_two_three():
    expect = {0: 0, 1: 1, 2: 1, 3: 2, 9: 2, 10: 3}
    for n, points in expect.items():
        g = G(unit="u1", repo="repo-a")
        g.sym("H", "m.py::H", path="m.py", start=3, end=9)
        for i in range(n):
            g.sym(f"e{i}", f"m.py::e{i}", path="m.py", start=20 + 10 * i, end=25 + 10 * i)
            call(g, f"e{i}", "H", path="m.py", line=21 + 10 * i)
            g.provides(f"e{i}", g.cp(f"cp{i}", key=f"GET /e{i}"))
        g, ids_ = hexify(g)
        doc, ids_, _ = build("test-map", "H", g_ids=(g, ids_))
        h = code_of(doc, ids_)["H"]
        assert (h["reachEntryPoints"], h["score"]["reach"]) == (n, points), n


def test_the_recent_change_and_complexity_bands():
    g = G(unit="u1", repo="repo-a")
    g.sym("H", "m.py::H", path="m.py", start=3, end=9)
    got = {}
    for cc, cx in ((None, None), (0, 4), (1, 5), (2, 14), (7, 15)):
        tag(g, "H", changeCount=cc, complexity=cx)
        g2, ids_ = hexify(g)
        doc, ids_, _ = build("test-map", "H", g_ids=(g2, ids_))
        s = code_of(doc, ids_)["H"]["score"]
        got[(cc, cx)] = (s["recentChange"], s["complexity"])
    assert got == {(None, None): (0, 0), (0, 4): (0, 0), (1, 5): (1, 1), (2, 14): (2, 1), (7, 15): (2, 2)}


def test_a_tested_function_carries_no_score_and_a_test_is_never_code():
    doc, ids_, _ = build("test-map", "A")
    code = code_of(doc, ids_)
    assert "score" not in code["B"] and "tier" not in code["B"]
    assert not any(n.startswith("t_") for n in code)


def test_the_tests_list_of_a_test_map_is_the_tests_of_its_anchors():
    doc, ids_, _ = build("test-map", "A")
    assert set(by_name(doc["testMap"]["tests"], ids_)) == {"t_direct", "t_deep", "t_name", "t_both", "t_rt"}


def test_the_code_scope_is_capped_with_the_anchors_first_and_the_cut_is_stated(monkeypatch):
    monkeypatch.setattr(config, "TEST_MAP_CODE_MAX", 3)
    doc, ids_, _ = build("test-map", "A")
    code = code_of(doc, ids_)
    assert len(code) == 3 and "A" in code and doc["testMap"]["codeNotClassified"] == 2      # five symbols in scope, three classified: two are not
    assert "P" not in code                                                                    # the possible item is the one cut: confirmed before possible


def test_the_same_input_gives_the_same_test_map_bytes_in_any_read_order():
    from engine_answer_helpers import Shuffled
    g, ids_ = world()
    base = answer.dumps(build("test-map", "A", g_ids=(g, ids_))[0])
    for seed in range(3):
        doc = TM.build_test_answer(Shuffled(MapReader(g), seed, reverse=bool(seed % 2)), [sym_anchor(g, ids_, "A")], question="test-map")
        assert answer.dumps(doc) == base


def test_a_malformed_fact_row_is_refused_not_repaired():
    g = world_g()
    tag(g, "B", testKind="smoke")
    with pytest.raises(GraphDataError):
        build("test-map", "A", g_ids=hexify(g))


@pytest.mark.parametrize("count", [0, 4])
def test_a_run_node_state_coupled_count_reaches_the_entry_and_validates(count):
    g = world_g()
    next(r for r in g.rows.nodes["CoverageRun"] if r["status"] == "merged")["stateCoupledTests"] = count
    doc, _, _ = build("tests-for-change", "A", g_ids=hexify(g))
    answer.validate(doc)
    runs = {r["status"]: r for r in doc["testMap"]["runs"]}
    assert runs["merged"]["stateCoupledTests"] == count and "stateCoupledTests" not in runs["stale"]


def test_a_run_node_without_the_state_coupled_count_has_an_entry_without_the_field():
    doc, _, _ = build("tests-for-change", "A")
    assert not any("stateCoupledTests" in r for r in doc["testMap"]["runs"])


def test_a_run_row_with_a_commit_that_is_not_a_commit_is_refused():
    g = world_g()
    run_node(g, "r_bad", "repo-a", "not-a-commit")
    with pytest.raises(GraphDataError):
        build("tests-for-change", "A", g_ids=hexify(g))


# ------------------------------------------------------------------------------------------------------ the reverse call reach

def reach_of(g, ids_, name, reader=None):
    reader = reader or MapReader(g)
    return {n: h for n, h in ((next(k for k, v in ids_.items() if v == sid), h) for sid, h in TM.reverse_reach(TM.Callers(reader), ids_[name]).items())}


def chain_world(n, *, confirmed=True):
    g = G(unit="u1", repo="repo-a")
    for i in range(n + 1):
        g.sym(f"f{i}", f"m.py::f{i}", path="m.py", start=1 + 10 * i, end=5 + 10 * i)
    for i in range(n):
        call(g, f"f{i + 1}", f"f{i}", path="m.py", line=2 + 10 * i, confirmed=confirmed)
    return hexify(g)


def test_a_caller_at_any_depth_is_reached_with_its_distance_and_the_start_is_not():
    g, ids_ = chain_world(5)
    got = reach_of(g, ids_, "f0")
    assert {n: (h.distance, h.confirmed) for n, h in got.items()} == {f"f{i}": (i, True) for i in range(1, 6)}


def test_a_path_through_a_name_match_is_possible_and_a_confirmed_path_of_any_length_beats_a_shorter_possible_one():
    g, ids_ = chain_world(3)
    call(g, "f3", "f0", path="m.py", line=40, confirmed=False)                # f3 reaches f0 directly, but only by name
    got = reach_of(g, ids_, "f0")
    assert (got["f3"].distance, got["f3"].confirmed) == (3, True)            # the confirmed chain f3 -> f2 -> f1 -> f0 wins over the possible direct call
    g2, ids2 = chain_world(3, confirmed=False)
    got2 = reach_of(g2, ids2, "f0")
    assert {n: (h.distance, h.confirmed) for n, h in got2.items()} == {"f1": (1, False), "f2": (2, False), "f3": (3, False)}


def test_a_possible_hop_anywhere_on_the_only_path_makes_every_caller_beyond_it_possible():
    g = G(unit="u1", repo="repo-a")
    for n in ("a", "b", "c"):
        g.sym(n, f"m.py::{n}", path="m.py", start=1 + 10 * "abc".index(n), end=5 + 10 * "abc".index(n))
    call(g, "b", "a", path="m.py", line=12, confirmed=False)
    call(g, "c", "b", path="m.py", line=22)
    g, ids_ = hexify(g)
    assert {n: h.confirmed for n, h in reach_of(g, ids_, "a").items()} == {"b": False, "c": False}


def test_a_cycle_terminates_and_a_self_call_is_no_caller():
    g = G(unit="u1", repo="repo-a")
    for n in ("a", "b"):
        g.sym(n, f"m.py::{n}", path="m.py", start=1 + 10 * "ab".index(n), end=5 + 10 * "ab".index(n))
    call(g, "b", "a", path="m.py", line=12)
    call(g, "a", "b", path="m.py", line=2)
    call(g, "a", "a", path="m.py", line=3)
    g, ids_ = hexify(g)
    assert {n: h.distance for n, h in reach_of(g, ids_, "a").items()} == {"b": 1}


def test_a_chain_longer_than_the_level_guard_is_an_error_never_a_silent_cut():
    from ccg.engine.answer_build import BuildError
    g, ids_ = chain_world(config.LEVEL_GUARD + 2)
    with pytest.raises(BuildError, match="levels"):
        reach_of(g, ids_, "f0")
    g, ids_ = chain_world(config.LEVEL_GUARD - 1)
    assert len(reach_of(g, ids_, "f0")) == config.LEVEL_GUARD - 1


def test_a_mention_edge_asserts_no_call_and_is_not_followed():
    g = G(unit="u1", repo="repo-a")
    for n in ("a", "b"):
        g.sym(n, f"m.py::{n}", path="m.py", start=1 + 10 * "ab".index(n), end=5 + 10 * "ab".index(n))
    g.site("cm", "b", line=12, callee="a", path="m.py")
    g.calls("cm", "a", status="possible", reason="prompt-mention")
    g, ids_ = hexify(g)
    assert reach_of(g, ids_, "a") == {}


def test_a_caller_through_a_link_is_a_caller_and_is_confirmed_only_when_both_edges_are():
    for link_status, via_status, want in (("confirmed", "confirmed", True), ("possible", "confirmed", False), ("confirmed", "possible", False)):
        g = G(unit="u1", repo="repo-a")
        g.sym("h", "m.py::h", path="m.py", start=1, end=9)
        g.sym("t", "t.py::t", path="t.py", start=1, end=9)
        g.site("cs", "t", line=4, callee="get", path="t.py")
        g.link("lk", provider="h", status=link_status)
        g.via("cs", "lk", status=via_status)
        g, ids_ = hexify(g)
        got = reach_of(g, ids_, "h")
        assert {n: (h.distance, h.confirmed) for n, h in got.items()} == {"t": (1, want)}, (link_status, via_status)


def test_each_symbols_callers_are_read_once_however_many_reaches_ask():
    g, ids_ = chain_world(4)
    reader = MapReader(g)
    callers = TM.Callers(reader)
    TM.reverse_reach(callers, ids_["f0"])
    n = len(reader.calls)
    TM.reverse_reach(callers, ids_["f0"])
    TM.reverse_reach(callers, ids_["f1"])
    assert len(reader.calls) == n


def test_the_reach_does_not_depend_on_the_order_the_store_answers_in():
    from engine_answer_helpers import Shuffled
    g, ids_ = world()
    base = {n: (h.distance, h.confirmed) for n, h in reach_of(g, ids_, "A").items()}
    for seed in range(4):
        got = {n: (h.distance, h.confirmed) for n, h in reach_of(g, ids_, "A", reader=Shuffled(MapReader(g), seed, reverse=bool(seed % 2))).items()}
        assert got == base


# ------------------------------------------------------------------------------------------------------ what only a stale run, a non-test RAN edge or a moving snapshot can show

def test_a_repository_whose_only_run_is_stale_has_no_runtime_data_and_no_disagreement():
    g = world_g()
    g.rows.nodes["CoverageRun"][:] = [r for r in g.rows.nodes["CoverageRun"] if r["status"] == "stale"]
    del g.rows.edges[("Symbol", "RAN", "Symbol")]                                 # a stale run writes no RAN edge (the importer), so none is left behind: the edge clause would make A's entry true
    doc, ids_, _ = build("test-map", "A", g_ids=hexify(g))
    assert [r["status"] for r in doc["testMap"]["runs"]] == ["stale"]
    assert {e["runtimeData"] for e in doc["testMap"]["code"]} == {False}
    assert not any("disagreement" in e for e in doc["testMap"]["code"])


def test_a_ran_edge_from_a_symbol_that_is_no_test_is_no_test_of_anything():
    g = world_g()
    ran(g, "F", "A", "r_merged")                                              # F is plain code
    ran(g, "B", "F", "r_merged")                                              # and so is B: F stays untested
    doc, ids_, _ = build("test-map", "A", g_ids=hexify(g))
    assert "F" not in by_name(doc["testMap"]["tests"], ids_)
    assert code_of(doc, ids_)["A"]["coverageState"] == "both" and code_of(doc, ids_)["F"]["coverageState"] == "neither"


def test_a_snapshot_that_moves_during_the_build_is_an_error_not_a_blended_answer(monkeypatch):
    from ccg.engine import staleness as ST
    from ccg.engine.answer_build import BuildError
    real, calls = ST.stamp, []

    def moving(reader):
        calls.append(1)
        s = dict(real(reader))
        if len(calls) > 1:
            s["snapshotId"] = "f" * 32
        return s
    monkeypatch.setattr(TM.ST, "stamp", moving)
    with pytest.raises(BuildError, match="snapshot changed"):
        build("tests-for-change", "A")


def test_a_possible_cross_repo_entry_point_adds_no_cross_component_point_and_no_reach():
    """F2: reach and the cross-repo point count confirmed entry points only; a possible one is shown, never scored."""
    g = world_g()
    g.sym("Y", "m.py::Y", path="m.py", start=80, end=86)
    g.sym("EP1", "m.py::EP1", path="m.py", start=90, end=96)                                          # repo-a, confirmed, an entry point
    g.sym("EP2", "svc/ep2.py::EP2", path="svc/ep2.py", start=3, end=9, unit="u2", repo="repo-b")       # repo-b, only a possible caller, an entry point
    call(g, "EP1", "Y", path="m.py", line=91)
    call(g, "EP2", "Y", path="svc/ep2.py", line=4, unit="u2", confirmed=False)
    for sid, key in (("EP1", "GET /ep1"), ("EP2", "GET /ep2")):
        g.provides(sid, g.cp(f"cp_{sid}", key=key))
    doc, ids_, _ = build("test-map", "Y", g_ids=hexify(g))
    e = code_of(doc, ids_)["Y"]
    assert (e["reachEntryPoints"], e["reachPossibleEntryPoints"], e["crossComponent"]) == (1, 1, False)
    assert e["score"]["reach"] == 1 and e["tier"] == "scored"
