"""B1: ``ccg.answer.merge_answers`` (``docs/plans/connected-code-graph-p3.md`` §3.2): the answers of several changed symbols, one per walk, as one valid answer
of the same snapshot. Offline over the engine's in-memory worlds."""
from __future__ import annotations

import copy

import pytest
from engine_answer_helpers import AnswerReader, hexify
from engine_walk_helpers import G

from ccg import answer
from ccg.engine import anchors, answer_build as AB


def world():
    """A1 and A2 are both called by C1 (a shared subject); A2 is also called by C2 in another unit."""
    g = G(unit="u1", flow=False)
    g.unit_node("u2", flow=False, root="svc")
    g.sym("A1", "m.py::A1", path="m.py", start=3, end=9)
    g.sym("A2", "m.py::A2", path="m.py", start=12, end=19)
    g.sym("C1", "m.py::C1", path="m.py", start=30, end=40)
    g.sym("C2", "svc/c.py::C2", path="svc/c.py", start=10, end=30, unit="u2")
    g.site("s1a", "C1", line=31, callee="A1", path="m.py")
    g.site("s1b", "C1", line=33, callee="A2", path="m.py")
    g.site("s2", "C2", line=12, callee="A2", path="svc/c.py", unit="u2")
    g.calls("s1a", "A1")
    g.calls("s1b", "A2")
    g.calls("s2", "A2")
    return hexify(g)


def build(g, ids_, name, reader=None):
    n = next(s for s in g.rows.nodes["Symbol"] if s["symbolId"] == ids_[name])
    a = anchors.SymbolAnchor(n["symbolId"], n["qname"], n["repoId"], n["path"], n["unitId"], n["lineStart"], n["lineEnd"])
    return AB.build_answer(reader or AnswerReader(g), a)


def subjects(doc):
    return sorted(i["subject"]["qname"] for i in doc["items"])


def test_the_merge_of_two_walks_lists_every_subject_once_and_validates():
    g, ids_ = world()
    d1, d2 = build(g, ids_, "A1"), build(g, ids_, "A2")
    assert "m.py::A2" in subjects(d1) and "m.py::A1" in subjects(d2)         # a walk reaches the other changed symbol: asked about, so never an item of the merge
    merged = answer.merge_answers([d1, d2])
    answer.validate(merged)
    assert subjects(merged) == ["m.py::C1", "svc/c.py::C2"]
    assert sorted(a["qname"] for a in merged["interpretation"]["request"]["anchors"]) == ["m.py::A1", "m.py::A2"]
    assert merged["stamp"] == d1["stamp"]


def test_a_shared_subject_keeps_one_item_and_every_staleness_unit_of_the_kept_items():
    g, ids_ = world()
    merged = answer.merge_answers([build(g, ids_, "A1"), build(g, ids_, "A2")])
    assert {u["rootPath"] for u in merged["staleness"]["units"]} == {"", "svc"}


def test_the_merge_does_not_depend_on_the_order_of_the_walks():
    g, ids_ = world()
    d1, d2 = build(g, ids_, "A1"), build(g, ids_, "A2")
    assert answer.dumps(answer.merge_answers([d1, d2])) == answer.dumps(answer.merge_answers([d2, d1]))


def test_one_answer_merges_to_itself():
    g, ids_ = world()
    d1 = build(g, ids_, "A1")
    assert answer.dumps(answer.merge_answers([d1])) == answer.dumps(d1)


def test_the_recipe_lists_the_queries_of_every_walk_once():
    g, ids_ = world()
    d1, d2 = build(g, ids_, "A1"), build(g, ids_, "A2")
    d1["recipe"]["queries"].append({"name": "extra_q", "cypher": "MATCH (n) RETURN n"})
    names = [q["name"] for q in answer.merge_answers([d1, d2])["recipe"]["queries"]]
    assert names == sorted(set(names)) and "extra_q" in names


def test_answers_of_different_snapshots_do_not_merge():
    g, ids_ = world()
    d1, d2 = build(g, ids_, "A1"), build(g, ids_, "A2")
    d2["stamp"] = {**d2["stamp"], "snapshotId": "f" * 32}
    with pytest.raises(answer.AnswerError):
        answer.merge_answers([d1, d2])


def test_answers_of_different_directions_do_not_merge():
    g, ids_ = world()
    d1, d2 = build(g, ids_, "A1"), copy.deepcopy(build(g, ids_, "A2"))
    d2["interpretation"]["request"]["direction"] = "depends-on"
    with pytest.raises(answer.AnswerError):
        answer.merge_answers([d1, d2])


def test_nothing_to_merge_is_an_error():
    with pytest.raises(answer.AnswerError):
        answer.merge_answers([])


def test_a_notice_without_languages_merges_and_a_flow_notice_unions_its_languages(monkeypatch):
    g, ids_ = world()
    d1, d2 = build(g, ids_, "A1"), build(g, ids_, "A2")
    d1["notices"] = [{"code": "two-unreadable-queries-not-followed"}, {"code": "flow-not-enumerated", "langs": ["python"]}]
    d2["notices"] = [{"code": "two-unreadable-queries-not-followed"}, {"code": "flow-not-enumerated", "langs": ["go"]}]
    monkeypatch.setattr(answer, "validate", lambda doc: None)                  # these two answers carry no unresolved group: V20 (d) is not what is under test
    merged = answer.merge_answers([d1, d2])
    assert merged["notices"] == [{"code": "flow-not-enumerated", "langs": ["go", "python"]}, {"code": "two-unreadable-queries-not-followed"}]


# ------------------------------------------------------------------------------------------------------------------ B6 M-6: status beats the id tiebreak

def _status_world(confirmed_site, possible_site):
    """C reaches A1 by a resolved call (``confirmed``) and A2 through a name only (``possible``), both at distance 1; the two call-site ids are the tiebreak under test."""
    g = G(unit="u1", flow=False)
    g.sym("A1", "m.py::A1", path="m.py", start=3, end=9)
    g.sym("A2", "m.py::A2", path="m.py", start=12, end=19)
    g.sym("C", "m.py::C", path="m.py", start=30, end=40)
    g.site(confirmed_site, "C", line=31, callee="A1", path="m.py")
    g.calls(confirmed_site, "A1")
    g.site(possible_site, "C", line=33, callee="A2", path="m.py")
    g.calls_name(possible_site, "A2", name="a2")
    return hexify(g)


@pytest.mark.parametrize("confirmed_is_lower", [True, False])
def test_a_subject_reached_confirmed_by_one_walk_and_possible_by_another_stays_confirmed_whatever_the_ids(confirmed_is_lower):
    from engine_answer_helpers import hid
    lo, hi = sorted(("site-x", "site-y"), key=hid)
    g, ids_ = _status_world(*((lo, hi) if confirmed_is_lower else (hi, lo)))
    d1, d2 = build(g, ids_, "A1"), build(g, ids_, "A2")
    inputs = {name: [i["status"] for i in d["items"] if i["subject"]["qname"] == "m.py::C"] for name, d in (("A1", d1), ("A2", d2))}
    assert inputs["A1"] == ["confirmed"] and inputs["A2"] == ["possible"]      # the world does what the test says
    expected = "confirmed" if any("confirmed" in s for s in inputs.values()) else "possible"
    for docs in ([d1, d2], [d2, d1]):
        merged = answer.merge_answers(docs)
        assert [i["status"] for i in merged["items"] if i["subject"]["qname"] == "m.py::C"] == [expected]


# ------------------------------------------------------------------------------------------------------------------ B6 B-1: one answer from a preview's two graphs

SNAP_BASE = "fedcba9876543210fedcba9876543210"


def _side_worlds():
    """Head graph: ``H`` (changed) is called by ``CH``. Base graph: ``D`` (deleted since) is called by ``CD``; the base is another snapshot."""
    head = G(unit="u1", flow=False)
    head.sym("H", "m.py::H", path="m.py", start=3, end=9)
    head.sym("CH", "m.py::CH", path="m.py", start=30, end=40)
    head.site("sh", "CH", line=31, callee="H", path="m.py")
    head.calls("sh", "H")
    base = G(unit="u1", flow=False)
    base.sym("D", "m.py::D", path="m.py", start=3, end=9)
    base.sym("CD", "m.py::CD", path="m.py", start=30, end=40)
    base.site("sd", "CD", line=31, callee="D", path="m.py")
    base.calls("sd", "D")
    (hg, hids), (bg, bids) = hexify(head), hexify(base)
    base_reader = AnswerReader(bg, [(SNAP_BASE, 0, answer.EMPTY_VERDICT_LOG_HASH, "1.1", "1.0")])
    return build(hg, hids, "H"), build(bg, bids, "D", base_reader)


def test_the_answers_of_the_head_and_the_base_graph_merge_when_the_caller_says_they_are_two_sides_and_keep_the_first_stamp():
    d_head, d_base = _side_worlds()
    assert d_head["stamp"] != d_base["stamp"]
    with pytest.raises(answer.AnswerError):
        answer.merge_answers([d_head, d_base])                                  # two snapshots are never merged by accident
    merged = answer.merge_answers([d_head, d_base], sides=True)
    answer.validate(merged)
    assert subjects(merged) == ["m.py::CD", "m.py::CH"] and merged["stamp"] == d_head["stamp"]
    assert sorted(a["qname"] for a in merged["interpretation"]["request"]["anchors"]) == ["m.py::D", "m.py::H"]


def test_two_sides_still_must_agree_on_the_question():
    d_head, d_base = _side_worlds()
    d_base["interpretation"]["request"]["direction"] = "depends-on"
    with pytest.raises(answer.AnswerError):
        answer.merge_answers([d_head, d_base], sides=True)
