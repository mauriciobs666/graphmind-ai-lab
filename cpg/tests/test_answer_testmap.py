"""P3 C5b: the ``testMap`` section of the answer document (``docs/plans/connected-code-graph-p3.md`` §3.3, §4.3 C5b; ``docs/plans/connected-code-graph-ml.md`` §8.4).

Two use cases, ``tests-for-change`` and ``test-map``, answer with an otherwise empty ``items``/``groups`` and one ``testMap`` object: the tests that exercise the anchors, the
code the anchors impact with its coverage state and, for untested code, the stated risk score, and every coverage run of the system (merged or stale). The validator holds
what JSON Schema cannot say; ``canonicalize`` fixes the order, so the same input gives the same bytes.

    cd cpg && .venv/bin/python -m pytest tests/test_answer_testmap.py
"""
from __future__ import annotations

import copy

import pytest
from test_answer import H, REPO, SA, STAMP, U1, U_STALE, anchor_of, c_entry, mk_doc, mk_sym, mk_unit, run_entry, simple_item, t_entry, tm_doc  # noqa: F401

from ccg import answer
from ccg.answer import AnswerError, canonicalize, dumps, facts_bytes, validate

def invalid(doc, pattern):
    with pytest.raises(AnswerError, match=pattern):
        validate(doc)


def rejects(base, mutate, pattern):
    validate(base)
    doc = copy.deepcopy(base)
    mutate(doc)
    with pytest.raises(AnswerError, match=pattern):
        validate(doc)


# ------------------------------------------------------------------------------------------------------ the document validates

@pytest.mark.parametrize("use_case", ["test-map", "tests-for-change"])
def test_a_test_map_document_of_each_use_case_validates_and_round_trips_canonically(use_case):
    doc = tm_doc(use_case)
    validate(doc)
    assert answer.loads(dumps(doc)) == canonicalize(doc)
    assert answer.is_canonical(dumps(doc))


def test_the_test_map_is_part_of_the_facts_bytes():
    a, b = tm_doc(), tm_doc()
    b["testMap"]["tests"][0]["status"] = "possible"
    assert facts_bytes(a) != facts_bytes(b)


def test_an_impact_document_carries_no_test_map_and_a_test_use_case_needs_one():
    plain = mk_doc([anchor_of(SA)], units=[])
    plain["answerSchemaVersion"] = "1.3"
    plain["depthBound"] = {"bound": 2, "unexplored": 0}
    validate(plain)
    rejects(plain, lambda d: d.update(testMap=tm_doc()["testMap"]), r"V21.*testMap")
    rejects(tm_doc(), lambda d: d.pop("testMap"), r"V21.*testMap")


def test_a_test_use_case_lists_no_items_and_tests_for_change_no_code():
    rejects(tm_doc(), lambda d: d["items"].append(simple_item("g9")), r"V21.*no items")
    rejects(tm_doc("tests-for-change"), lambda d: d["testMap"]["code"].append(c_entry("g1", state="static")), r"V21.*code")


def test_a_test_use_case_names_the_reverse_call_reach_algorithm_and_asks_about_symbols():
    rejects(tm_doc(), lambda d: d["recipe"]["algorithm"].update(id="bfs-v1"), r"V21.*algorithm")
    rejects(tm_doc(), lambda d: d["interpretation"]["request"]["anchors"].append({"type": "contract", "cpId": H("cp"), "kind": "http", "keyNorm": "GET /a"}), r"V21.*symbols")
    rejects(tm_doc(), lambda d: d["recipe"]["algorithm"].update(id="bfs-v2"), "id")


def test_the_use_case_enum_is_closed():
    rejects(tm_doc(), lambda d: d["interpretation"]["request"].update(useCase="test-everything"), "useCase")


# ------------------------------------------------------------------------------------------------------ tests

def test_a_runtime_test_has_no_distance_and_a_static_or_both_test_has_one():
    rejects(tm_doc(tests=[t_entry("test_a", evidence="runtime")]), lambda d: d["testMap"]["tests"][0].update(distance=1), "distance")
    rejects(tm_doc(), lambda d: d["testMap"]["tests"][0].pop("distance"), "distance")
    rejects(tm_doc(tests=[t_entry("test_a", evidence="both")]), lambda d: d["testMap"]["tests"][0].pop("distance"), "distance")


def test_a_runtime_test_is_confirmed():
    rejects(tm_doc(tests=[t_entry("test_a", evidence="runtime")]), lambda d: d["testMap"]["tests"][0].update(status="possible"), "status")


def test_a_test_kind_outside_the_three_is_rejected():
    rejects(tm_doc(), lambda d: d["testMap"]["tests"][0].update(testKind="smoke"), "testKind")


def test_a_test_symbol_id_must_recompute_from_its_repo_and_qname():
    rejects(tm_doc(), lambda d: d["testMap"]["tests"][0].update(symbolId=H("other")), r"V15.*symbolId")


def test_a_test_must_name_an_anchor_of_the_request():
    rejects(tm_doc(), lambda d: d["testMap"]["tests"][0].update(anchors=[H("not-an-anchor")]), r"V21.*anchors")


def test_a_test_is_listed_once():
    rejects(tm_doc(), lambda d: d["testMap"]["tests"].append(copy.deepcopy(d["testMap"]["tests"][0])), r"V21.*twice")


# ------------------------------------------------------------------------------------------------------ code and score

def test_an_untested_entry_states_every_factor_and_its_total_is_their_sum():
    base = tm_doc(code=[c_entry("g1", reach=3, recent=2, cx=1)])
    validate(base)
    assert base["testMap"]["code"][0]["score"] == {"reach": 2, "security": 0, "recentChange": 2, "complexity": 1, "total": 5}
    rejects(base, lambda d: d["testMap"]["code"][0]["score"].update(total=9), r"V21.*total")
    rejects(base, lambda d: d["testMap"]["code"][0]["score"].pop("complexity"), "complexity")


def test_the_security_factor_is_stated_zero():
    base = tm_doc(code=[c_entry("g1", reach=1)])

    def lift(d):
        d["testMap"]["code"][0]["score"].update(security=3, total=4)
    rejects(base, lift, "security")


def test_a_tested_entry_carries_no_score_and_an_untested_one_needs_it():
    rejects(tm_doc(code=[c_entry("g1", state="static")]), lambda d: d["testMap"]["code"][0].update(score={"reach": 0, "security": 0, "recentChange": 0, "complexity": 0, "total": 0}), "score")
    rejects(tm_doc(code=[c_entry("g1")]), lambda d: d["testMap"]["code"][0].pop("score"), "score")
    rejects(tm_doc(code=[c_entry("g1")]), lambda d: d["testMap"]["code"][0].update(staticStatus="confirmed"), "staticStatus")
    rejects(tm_doc(code=[c_entry("g1", state="static")]), lambda d: d["testMap"]["code"][0].pop("staticStatus"), "staticStatus")


def test_the_uncertain_tier_is_exactly_no_confirmed_entry_point_with_a_possible_one():
    rejects(tm_doc(code=[c_entry("g1", reach=0, possible_reach=2)]), lambda d: d["testMap"]["code"][0].update(tier="scored"), r"V21.*tier")
    rejects(tm_doc(code=[c_entry("g1", reach=1, possible_reach=2)]), lambda d: d["testMap"]["code"][0].update(tier="reachability-uncertain"), r"V21.*tier")


def test_the_reach_points_follow_the_stated_bands_and_the_cross_component_bonus():
    for reach, points in ((0, 0), (1, 1), (2, 1), (3, 2), (9, 2), (10, 3)):
        e = c_entry("g1", reach=reach)
        assert e["score"]["reach"] == points
        validate(tm_doc(code=[e]))
    base = tm_doc(code=[c_entry("g1", reach=3, cross=True)])
    assert base["testMap"]["code"][0]["score"]["reach"] == 3
    rejects(base, lambda d: d["testMap"]["code"][0]["score"].update(reach=2, total=2), r"V21.*reach")
    rejects(tm_doc(code=[c_entry("g1", reach=3)]), lambda d: d["testMap"]["code"][0]["score"].update(reach=3, total=3), r"V21.*reach")


def test_a_disagreement_is_only_where_runtime_data_exists_and_the_two_differ():
    ok = tm_doc(code=[c_entry("g1", state="static", runtime_data=True, disagreement="static-only"), c_entry("g2", state="runtime", runtime_data=True, disagreement="runtime-only")],
                runs=[run_entry("r1", roots=["svc"])])
    validate(ok)
    rejects(tm_doc(code=[c_entry("g1", state="static", runtime_data=False)]), lambda d: d["testMap"]["code"][0].update(disagreement="static-only"), r"V21.*disagreement")
    invalid(tm_doc(code=[c_entry("g1", state="static", runtime_data=True)], runs=[run_entry("r1", roots=["svc"])]), r"V21.*disagreement")
    rejects(ok, lambda d: d["testMap"]["code"][0].update(coverageState="both"), r"V21.*disagreement")
    invalid(tm_doc(code=[c_entry("g1", state="runtime", runtime_data=False)]), r"V21.*runtime")


def test_an_entry_in_the_request_anchors_has_the_anchor_role():
    invalid(tm_doc(code=[c_entry("fa", "svc/a.py", 10, role="impacted", state="static")]), r"V21.*role")
    invalid(tm_doc(code=[c_entry("g1", role="anchor", state="static")]), r"V21.*role")


# ------------------------------------------------------------------------------------------------------ runs and units

def test_a_stale_run_is_listed_with_the_commit_it_was_taken_at():
    doc = tm_doc(runs=[run_entry("r1", status="stale", commit="b" * 40)])
    validate(doc)
    rejects(doc, lambda d: d["testMap"]["runs"][0].update(commit="not-a-commit"), "commit")
    rejects(doc, lambda d: d["testMap"]["runs"].append(copy.deepcopy(d["testMap"]["runs"][0])), r"V21.*twice")


def test_a_merged_run_is_at_the_built_commit_and_a_stale_one_is_not():
    invalid(tm_doc(runs=[run_entry("r1", status="merged", commit="b" * 40)]), r"V21.*merged")
    invalid(tm_doc(runs=[run_entry("r1", status="stale", commit="a" * 40)]), r"V21.*stale")


def test_the_units_of_the_entries_are_the_staleness_units_and_no_others():
    doc = tm_doc(tests=[t_entry("test_a", unit=U_STALE)], units=[U1, U_STALE], code=[c_entry("fa", "svc/a.py", 10, role="anchor", state="static")])
    validate(doc)
    rejects(doc, lambda d: d["staleness"]["units"].pop(), r"V9.*missing")
    rejects(doc, lambda d: d["staleness"]["units"].append(mk_unit("u3", "svc3")), r"V9.*extra")


# ------------------------------------------------------------------------------------------------------ order

def test_the_code_array_is_ranked_whatever_the_input_order():
    code = [c_entry("fa", "svc/a.py", 10, role="anchor", state="static"), c_entry("g1", "svc/g1.py", 3, reach=3, recent=2), c_entry("g2", "svc/g2.py", 3, reach=1, cx=2),
            c_entry("g3", "svc/g3.py", 3, reach=0, possible_reach=2), c_entry("g4", "svc/g4.py", 3, reach=3, recent=2), c_entry("g5", "svc/g5.py", 3, reach=1, cx=2)]
    doc = tm_doc(code=code)
    got = [(e["qname"], e["coverageState"], e.get("tier"), e.get("score", {}).get("total")) for e in canonicalize(doc)["testMap"]["code"]]
    untested = [g for g in got if g[1] == "neither"]
    assert [g[3] for g in untested[:-1]] == sorted((g[3] for g in untested[:-1]), reverse=True) and untested[-1][2] == "reachability-uncertain"
    tie = [e["symbolId"] for e in canonicalize(doc)["testMap"]["code"] if e["qname"].endswith(("::g1", "::g4"))]     # equal total and reach: by symbol id
    assert tie == sorted(tie) and len(tie) == 2
    assert got[-1][1] == "static"                                          # the tested entries after every untested one
    rev = copy.deepcopy(doc)
    rev["testMap"]["code"].reverse()
    assert dumps(rev) == dumps(doc)


def test_an_equal_total_is_broken_by_entry_point_reach_then_by_symbol_id():
    a = c_entry("ga", "svc/ga.py", 3, reach=3, recent=0)                  # 2 points, 3 entry points
    b = c_entry("gb", "svc/gb.py", 3, reach=9, recent=0)                  # 2 points, 9 entry points
    c = c_entry("gc", "svc/gc.py", 3, reach=1, recent=1)                  # 2 points, 1 entry point
    doc = tm_doc(code=[a, b, c])
    assert [e["qname"].rsplit("::", 1)[1] for e in canonicalize(doc)["testMap"]["code"]] == ["gb", "ga", "gc"]


def test_tests_are_ordered_by_repository_path_line_and_id():
    doc = tm_doc(tests=[t_entry("t3", "tests/z.py", 1), t_entry("t1", "tests/a.py", 9), t_entry("t2", "tests/a.py", 2)])
    assert [t["qname"].rsplit("::", 1)[1] for t in canonicalize(doc)["testMap"]["tests"]] == ["t2", "t1", "t3"]


def test_a_test_answer_is_never_merged_from_several_walks():
    with pytest.raises(AnswerError, match="never merged"):
        answer.merge_answers([tm_doc(), tm_doc()])


def test_a_reachability_uncertain_function_sorts_after_every_scored_one_whatever_its_total():
    scored = c_entry("g1", "svc/g1.py", 3, reach=3, recent=0)                                 # total 2
    uncertain = c_entry("g2", "svc/g2.py", 3, reach=0, possible_reach=2, recent=2, cx=2)      # total 4, more than the scored one
    doc = tm_doc(code=[uncertain, scored, c_entry("fa", "svc/a.py", 10, role="anchor", state="static")])
    got = [e["qname"] for e in canonicalize(doc)["testMap"]["code"] if e["coverageState"] == "neither"]
    assert got == [scored["qname"], uncertain["qname"]]
