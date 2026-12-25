"""C-1001 P3 step A5, the answer half: data answers through ``ccg.engine.answer_build`` and the answer schema 1.3 (``docs/plans/connected-code-graph-p3.md`` §3.1, §3.5).

Worlds are in readable invented names rewritten to 32-hex ids (``tests/engine_answer_helpers.py``). The walk itself is pinned in ``tests/test_engine_data_walk.py``."""
from __future__ import annotations

import copy

import pytest
from engine_answer_helpers import AnswerReader, hexify
from engine_walk_helpers import G

from ccg import answer
from ccg.engine import answer_build as AB
from ccg.engine import anchors

DATA, ENV = "data_entity", "env_var"
POSSIBLE = ("possible", "runtime-built")
NOTICE = "two-unreadable-queries-not-followed"


def world(*, unresolved=True):
    g = G(unit="u1")
    for cp, key, kind in (("cpA", "label:A", DATA), ("cpB", "label:B", DATA), ("cpC", "label:C", DATA), ("cpU", "data:unresolved", DATA),
                          ("envX", "env:X", ENV), ("envU", "env:unresolved", ENV)):
        g.cp(cp, key, kind=kind)
    n = [0]

    def fn(name, *accesses):
        g.sym(name, f"svc/{name}.py::{name}", path=f"svc/{name}.py", start=1, end=30)
        for verb, cp, *rest in accesses:
            n[0] += 1
            site = f"cs{n[0]}"
            g.site(site, name, line=3 + n[0], callee=f"q{n[0]}", path=f"svc/{name}.py")
            (g.reads if verb == "reads" else g.writes)(site, cp, *(POSSIBLE if rest else ("confirmed", "key-match")))
        return name

    fn("WA", ("writes", "cpA"))
    fn("RA", ("reads", "cpA"))
    fn("RC", ("reads", "cpC"))
    fn("RB", ("reads", "cpB"))
    if unresolved:
        g.sym("U", "svc/U.py::U", path="svc/U.py", start=1, end=30)
        g.site("csU", "U", line=4, callee="run", path="svc/U.py")
        g.reads("csU", "cpU", *POSSIBLE)
        g.writes("csU", "cpU", *POSSIBLE)
        g.writes("csU", "cpC")
        fn("RU", ("reads", "envU", "u"))
    g.entry("e_x", key_path="environment.X", path="compose.yaml")
    g.writes("e_x", "envX", label="ConfigEntry")
    fn("RX", ("reads", "envX"))
    return hexify(g)


def cp_anchor(g, ids_, name):
    n = next(c for c in g.rows.nodes["ContractPoint"] if c["cpId"] == ids_[name])
    return anchors.ContractAnchor(n["cpId"], n["kind"], n["keyNorm"])


def sym_anchor(g, ids_, name):
    n = next(s for s in g.rows.nodes["Symbol"] if s["symbolId"] == ids_[name])
    return anchors.SymbolAnchor(n["symbolId"], n["qname"], n["repoId"], n["path"], n["unitId"], n["lineStart"], n["lineEnd"])


def cfg_anchor(g, ids_, name):
    n = next(c for c in g.rows.nodes["ConfigEntry"] if c["entryId"] == ids_[name])
    return anchors.ConfigAnchor(n["entryId"], n["repoId"], n["path"], n["keyPath"], n["unitId"], n["line"])


def build(make, name, *, question="impact", **kw):
    g, ids_ = world(**kw)
    doc = AB.build_answer(AnswerReader(g), make(g, ids_, name), question=question)
    return doc, ids_


def sid(it):
    return it["subject"].get("symbolId") or it["subject"].get("entryId")


def listed(doc, ids_):
    back = {v: k for k, v in ids_.items()}
    return ({back[sid(i)] for i in doc["items"]}, {g["kind"]: {back[sid(m)] for m in g["members"]} for g in doc["groups"]})


# ---------------------------------------------------------------------------------------------
# the document
# ---------------------------------------------------------------------------------------------

def test_a_label_answer_lists_its_readers_and_writers_and_the_unreadable_sites_in_one_group_with_the_notice():
    doc, ids_ = build(cp_anchor, "cpA")
    answer.validate(doc)
    assert doc["answerSchemaVersion"] == "1.3" and doc["recipe"]["algorithm"] == {"id": "bfs-v1", "version": "1.5"}
    assert listed(doc, ids_) == ({"WA", "RA"}, {"runtime-built-access": {"U", "RC"}})
    (group,) = doc["groups"]
    assert (group["reason"], group["key"], group["count"]) == ("runtime-built", ids_["cpA"], 2)
    assert all(m["status"] == "possible" and m["reason"] == "runtime-built" for m in group["members"])
    assert doc["notices"] == [{"code": NOTICE}]


def test_a_group_member_is_chained_from_the_unresolved_point_by_real_edges():
    doc, ids_ = build(cp_anchor, "cpA")
    (group,) = doc["groups"]
    member = next(m for m in group["members"] if sid(m) == ids_["U"])
    first = member["chain"][0]
    assert (first["kind"], first["id"], first["contractKind"], first["keyNorm"]) == ("ContractPoint", ids_["cpU"], DATA, "data:unresolved")
    assert [(h.get("edgeType"), h.get("dir")) for h in member["chain"]] == [(None, None), ("READS", "<-"), ("HAS_CALL", "<-")] \
        or [(h.get("edgeType"), h.get("dir")) for h in member["chain"]] == [(None, None), ("WRITES", "<-"), ("HAS_CALL", "<-")]
    far = next(m for m in group["members"] if sid(m) == ids_["RC"])
    assert [h["kind"] for h in far["chain"]] == ["ContractPoint", "CallSite", "ContractPoint", "CallSite", "Symbol"] and far["distance"] == 2


def test_a_writer_function_answer_lists_the_same_group_and_not_the_unrelated_reader():
    doc, ids_ = build(sym_anchor, "WA")
    answer.validate(doc)
    items, groups = listed(doc, ids_)
    assert items == {"RA"} and groups == {"runtime-built-access": {"U", "RC"}}
    assert "RB" not in items and doc["notices"] == [{"code": NOTICE}]


def test_depends_on_lists_the_literal_writer_possible_from_an_unreadable_reader_with_a_point_for_hop_zero():
    doc, ids_ = build(sym_anchor, "RU", question="depends-on")
    answer.validate(doc)
    items, groups = listed(doc, ids_)
    assert items == set() and groups == {"runtime-built-access": {"e_x"}}
    (m,) = doc["groups"][0]["members"]
    assert m["chain"][0]["keyNorm"] == "env:X" and m["status"] == "possible"


def test_an_answer_with_no_unresolved_site_has_no_group_and_no_notice():
    doc, ids_ = build(cp_anchor, "cpA", unresolved=False)
    answer.validate(doc)
    assert listed(doc, ids_) == ({"WA", "RA"}, {}) and doc["groups"] == [] and "notices" not in doc


def test_an_env_answer_lists_the_unresolved_reader_in_the_group_and_the_entry_as_an_item():
    doc, ids_ = build(cp_anchor, "envX")
    answer.validate(doc)
    assert listed(doc, ids_) == ({"RX", "e_x"}, {"runtime-built-access": {"RU"}}) and doc["notices"] == [{"code": NOTICE}]
    entry = next(i for i in doc["items"] if i["subject"]["type"] == "config")
    assert [(h.get("edgeType"), h.get("dir")) for h in entry["chain"]] == [(None, None), ("WRITES", "<-")]


def test_a_changed_entry_lists_its_reader_and_the_group():
    doc, ids_ = build(cfg_anchor, "e_x")
    answer.validate(doc)
    assert listed(doc, ids_) == ({"RX"}, {"runtime-built-access": {"RU"}})


def test_the_document_is_canonical_and_the_hop_state_never_shows_the_mark():
    doc, _ = build(cp_anchor, "cpA")
    assert doc == answer.canonicalize(doc)
    assert all("\x00" not in h["state"] and h["state"] in ("value", "contract", "end") for g in doc["groups"] for m in g["members"] for h in m["chain"])


# ---------------------------------------------------------------------------------------------
# the validator: schema 1.3
# ---------------------------------------------------------------------------------------------

def valid():
    return build(cp_anchor, "cpA")[0]


def test_the_labels_are_1_0_to_1_4():
    assert answer.ANSWER_SCHEMA_VERSIONS == ("1.0", "1.1", "1.2", "1.3", "1.4", "1.5")


def test_a_group_member_may_start_at_a_data_point_only():
    doc = valid()
    doc["groups"][0]["members"][0]["chain"][0].update(contractKind="http", keyNorm="GET /x")
    with pytest.raises(answer.AnswerError, match="V4"):
        answer.validate(doc)


def test_a_plain_item_must_still_start_at_an_anchor():
    doc = valid()
    member = doc["groups"][0]["members"][0]
    doc["groups"] = []
    doc["items"].append(copy.deepcopy(member))
    doc.pop("notices")
    with pytest.raises(answer.AnswerError, match="V4"):
        answer.validate(doc)


def test_the_notice_is_not_a_construct_of_1_2():
    plain, _ = build(cp_anchor, "cpA", unresolved=False)
    plain["answerSchemaVersion"] = "1.2"
    plain["notices"] = [{"code": NOTICE}]
    with pytest.raises(answer.AnswerError, match="V17.*notice"):
        answer.validate(plain)


def test_the_notice_rides_exactly_the_answers_that_list_an_unreadable_site():
    doc = valid()
    doc.pop("notices")
    with pytest.raises(answer.AnswerError, match="V20"):
        answer.validate(doc)
    plain, _ = build(cp_anchor, "cpA", unresolved=False)
    plain["notices"] = [{"code": NOTICE}]
    with pytest.raises(answer.AnswerError, match="V20"):
        answer.validate(plain)


def test_the_notice_carries_no_language_and_the_flow_notice_still_needs_one():
    doc = valid()
    doc["notices"] = [{"code": NOTICE, "langs": ["python"]}]
    with pytest.raises(answer.AnswerError):
        answer.validate(doc)
    doc["notices"] = [{"code": "flow-not-enumerated"}]
    with pytest.raises(answer.AnswerError):
        answer.validate(doc)


def test_defined_by_is_released_from_1_3_on_and_stays_prohibited_before():
    assert "DEFINED_BY" not in answer.prohibited_edge_types("1.3") and "DEFINED_BY" in answer.prohibited_edge_types("1.2")
    assert {"LAUNCHES", "DEPENDS_ON", "FROM_DEP"} <= answer.prohibited_edge_types("1.3")


# ---------------------------------------------------------------------------------------------
# the renderers
# ---------------------------------------------------------------------------------------------

def test_the_text_and_markdown_forms_say_the_group_and_the_two_query_notice():
    from ccg.render import common as c
    from ccg.render.markdown import render_markdown
    from ccg.render.text import render_text
    doc, _ = build(cp_anchor, "cpA")
    for text in (render_text(doc), render_markdown(doc)):
        assert c.UNREADABLE_NOTICE_TEXT in text and "Runtime-built accesses" in text
    assert not c.FLOW_NOTICE_BANNED.search(c.UNREADABLE_NOTICE_TEXT) and not any(ch.isdigit() for ch in c.UNREADABLE_NOTICE_TEXT)


def test_the_summary_line_of_the_notice_names_no_language():
    from ccg.render import summary_input
    doc, _ = build(cp_anchor, "cpA")
    assert f"notice {NOTICE}" in summary_input(doc)
