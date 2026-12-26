"""P3 D2a: schema ``"1.4"`` and V22, the ``review`` use case's answer contract (``docs/plans/connected-code-graph-p3.md`` §3.4, §3.5, §4.4 D2).

1.4 adds exactly the ``review`` use case, its top-level ``review`` section and the request field ``showExisting``. An impact or test answer stays ``"1.3"``, byte for byte.
The validator holds what JSON Schema cannot say: the recipe's read names, the broken-contract and wiring rules, and ``existing`` only with ``showExisting``.

    cd cpg && .venv/bin/python -m pytest tests/test_answer_review.py
"""
from __future__ import annotations

import copy
import hashlib

import pytest
from test_answer import (H, REPO, SA, U1, anchor_of, b_testmap_rich, c_entry, golden, mk_doc, mk_unit, simple_item,
                         tm_doc)

from ccg import answer
from ccg.answer import AnswerError, canonicalize, dumps, facts_bytes, validate

OV, BASE_OV = "ov-1", "ov-1-base"
TEST_READS = ("symbol_facts", "ran_in", "coverage_runs")
WIRING_BASE_READS = ("base_review_wiring_bound", "base_review_wiring_writes")
STAMP = ("snapshot", "units")
REACH_ALWAYS = ("calls_in", "name_in", "to_in")


def rejects(base, mutate, pattern):
    validate(base)
    doc = copy.deepcopy(base)
    mutate(doc)
    with pytest.raises(AnswerError, match=pattern):
        validate(doc)


def refused(doc, pattern):
    with pytest.raises(AnswerError, match=pattern):
        validate(doc)


def accepts(base, mutate):
    validate(base)
    doc = copy.deepcopy(base)
    mutate(doc)
    validate(doc)


# ------------------------------------------------------------------------------------------------------ builders

def consumer(tag="s1", *, access="CONSUMES", status="confirmed", reason="key-match", unresolved=False, line=7):
    c = {"callSiteId": H(tag), "repoId": REPO, "path": "svc/c.py", "line": line, "calleeName": "get", "access": access, "status": status}
    if reason:
        c["reason"] = reason
    if unresolved:
        c["unresolved"] = True
    return c


def dynamic_consumer(tag="d1"):
    return consumer(tag, access="READS", status="possible", reason="runtime-built", unresolved=True)


def broken(kind="http", key="GET /a", *, dynamic=False, consumers=None):
    if consumers is None:
        consumers = [dynamic_consumer()] if dynamic else [consumer(access="READS" if kind in ("data_entity", "env_var") else "CONSUMES")]
    return {"kind": kind, "key": key, "dynamicOnly": dynamic, "consumers": consumers}


def entry(tag="e1", path="compose.yaml", line=3, key_path="services.a.environment.X"):
    return {"entryId": H(tag), "repoId": REPO, "path": path, "line": line, "keyPath": key_path}


def wiring(kind="env_var", key="env:X", *, via="bound", still=True, dynamic=False, status="confirmed", reason="binding-confirmed", tag="e1"):
    return {"kind": kind, "key": key, "entry": entry(tag), "via": via, "stillWired": still, "dynamicOnly": dynamic, "status": status, "reason": reason}


def review_queries(overlay_reads=()):
    """The recipe's reads of a review: the walk's reads, the test map's three and the three reach reads read for any anchor, each with its ``base_`` twin (the text of its head read), the delta read and the wiring reads."""
    twinned = (*TEST_READS, *REACH_ALWAYS, *STAMP)
    names = ["to_in", "calls_in", "name_in", *TEST_READS, *STAMP, *(f"base_{n}" for n in twinned), "review_delta", "review_wiring_head", *WIRING_BASE_READS, *overlay_reads]
    return [{"name": n, "cypher": f"MATCH (n) RETURN '{n.removeprefix('base_')}'" if n.startswith("base_") and n.removeprefix("base_") in twinned else f"MATCH (n) RETURN '{n}'"}
            for n in names]


def review_doc(*, brokens=(), wirings=(), existing=None, show_existing=False, items=None, tm=None):
    doc = mk_doc([anchor_of(SA)], items=items if items is not None else [simple_item("g1")], units=[U1])
    doc["answerSchemaVersion"] = "1.4"
    req = doc["interpretation"]["request"]
    req["useCase"] = "review"
    if show_existing:
        req["showExisting"] = True
    doc["depthBound"] = {"bound": 2, "unexplored": 0}
    doc["recipe"]["queries"] = review_queries()
    doc["recipe"].update(overlay=OV, baseOverlay=BASE_OV)
    doc["review"] = {"brokenContracts": list(brokens), "testImpact": tm if tm is not None else tm_doc("test-map")["testMap"],
                     "configWiring": list(wirings), "securityNotAnalysed": True, "existingCount": len(existing or ())}
    if existing is not None:
        doc["review"]["existing"] = {"code": existing}
    return doc


def a_review(**kw):
    return review_doc(brokens=[broken("http", "GET /a"), broken("env_var", "env:X"), broken("data_entity", "label:Gone", dynamic=True)],
                      wirings=[wiring()], **kw)


# ------------------------------------------------------------------------------------------------------ the label and the schema

def test_the_version_set_gains_exactly_1_4():
    assert answer.ANSWER_SCHEMA_VERSIONS == ("1.0", "1.1", "1.2", "1.3", "1.4", "1.5")
    assert answer.is_1_1_or_later({"answerSchemaVersion": "1.4"})


@pytest.mark.parametrize("kind,key", [("http", "GET /a"), ("mcp_tool", "tool:x"), ("data_entity", "label:A"), ("env_var", "env:X")])
def test_a_planted_removal_of_each_kind_validates_as_1_4_and_round_trips(kind, key):
    doc = review_doc(brokens=[broken(kind, key)])
    validate(doc)
    assert answer.loads(dumps(doc)) == canonicalize(doc)
    assert answer.is_canonical(dumps(doc))


def test_a_full_review_validates_and_the_review_section_is_part_of_the_facts_bytes():
    a, b = a_review(), a_review()
    validate(a)
    b["review"]["configWiring"][0]["stillWired"] = False
    assert facts_bytes(a) != facts_bytes(b)


def test_the_use_case_enum_gains_review_and_the_request_gains_show_existing_only():
    schema = answer.load_schema()["$defs"]["Request"]
    assert schema["properties"]["useCase"]["enum"] == ["impact", "tests-for-change", "test-map", "review"]
    assert schema["properties"]["showExisting"] == {"type": "boolean"}
    rejects(a_review(), lambda d: d["interpretation"]["request"].update(showExisting="yes"), "showExisting")


def test_a_1_3_document_carrying_review_is_refused_and_so_is_a_review_labelled_1_3():
    rejects(a_review(), lambda d: d.update(answerSchemaVersion="1.3"), r"V22.*1\.4")
    plain = mk_doc([anchor_of(SA)], items=[simple_item("g1")], units=[U1])
    plain.update(answerSchemaVersion="1.3", depthBound={"bound": 2, "unexplored": 0})
    rejects(plain, lambda d: d.update(review=a_review()["review"]), r"V22.*review")


def test_only_a_review_carries_the_label_1_4_and_a_review_always_carries_its_section():
    plain = mk_doc([anchor_of(SA)], items=[simple_item("g1")], units=[U1])
    plain.update(answerSchemaVersion="1.3", depthBound={"bound": 2, "unexplored": 0})
    rejects(plain, lambda d: d.update(answerSchemaVersion="1.4"), r"V22.*1\.4")
    rejects(tm_doc(), lambda d: d.update(answerSchemaVersion="1.4"), r"V21")
    rejects(a_review(), lambda d: d.pop("review"), r"V22.*review")


def test_a_review_asks_the_impact_direction_about_symbols_with_the_walk_algorithm():
    rejects(a_review(), lambda d: d["interpretation"]["request"].update(direction="depends-on"), r"V22.*direction")
    rejects(a_review(), lambda d: d["interpretation"]["request"]["anchors"].append({"type": "contract", "cpId": H("cp"), "kind": "http", "keyNorm": "GET /a"}), r"V22.*symbols")
    rejects(a_review(), lambda d: d["recipe"]["algorithm"].update(id="tests-reach-v1"), r"V22.*algorithm")
    rejects(a_review(), lambda d: d.update(testMap=tm_doc()["testMap"]), r"V21.*testMap")


def test_the_security_section_is_stated_not_analysed_and_nothing_else():
    rejects(a_review(), lambda d: d["review"].pop("securityNotAnalysed"), "securityNotAnalysed")
    rejects(a_review(), lambda d: d["review"].update(securityNotAnalysed=False), "securityNotAnalysed")


def test_the_review_object_is_closed_and_its_sections_are_required():
    rejects(a_review(), lambda d: d["review"].update(changed=[]), "changed")
    for section in ("brokenContracts", "testImpact", "configWiring"):
        rejects(a_review(), lambda d, s=section: d["review"].pop(s), section)


# ------------------------------------------------------------------------------------------------------ the five 1.3 checks, extended to 1.4

def test_the_unreadable_notice_rides_exactly_the_answers_with_an_unresolved_group_in_1_4():
    base = a_review()
    notice = {"code": "two-unreadable-queries-not-followed"}
    rejects(base, lambda d: d.update(notices=[notice]), r"V20.*two-unreadable")
    with_group = with_unresolved_group(base)
    validate(with_group)
    rejects(with_group, lambda d: d.pop("notices"), r"V20.*two-unreadable")


def with_unresolved_group(doc):
    """``doc`` plus the ``runtime-built-access`` group and the unreadable notice of a data answer (a member starting at a data point)."""
    import test_engine_data_answer as T
    built, _ = T.build(T.cp_anchor, "cpU")
    group = next(g for g in built["groups"] if g["kind"] == "runtime-built-access")
    out = copy.deepcopy(doc)
    out["groups"].append(group)
    out["notices"] = [{"code": "two-unreadable-queries-not-followed"}]
    out["staleness"]["units"] += [u for u in built["staleness"]["units"] if u["unitId"] not in {x["unitId"] for x in out["staleness"]["units"]}]
    return out


def test_a_runtime_built_access_member_may_start_at_a_data_point_in_1_4_and_not_before():
    doc = with_unresolved_group(a_review())
    validate(doc)
    rejects(doc, lambda d: d["groups"][0]["members"][0]["chain"][0].update(contractKind="http", keyNorm="GET /a"), r"V4")
    older = copy.deepcopy(doc)
    older["answerSchemaVersion"] = "1.2"
    older.pop("review")
    older["interpretation"]["request"]["useCase"] = "impact"
    older.pop("notices")
    with pytest.raises(AnswerError, match="V4"):
        validate(older)


def test_a_1_4_document_may_not_carry_a_defined_by_hop_prohibited_before_1_3():
    assert answer.prohibited_edge_types("1.4") == answer.prohibited_edge_types("1.3")
    assert "DEFINED_BY" not in answer.prohibited_edge_types("1.4") and "DEFINED_BY" in answer.prohibited_edge_types("1.2")


def test_the_unreadable_notice_is_a_1_3_or_later_field():
    older = with_unresolved_group(a_review())
    older["groups"] = []
    older["staleness"]["units"] = [U1]
    older["answerSchemaVersion"] = "1.2"
    older.pop("review")
    older["interpretation"]["request"]["useCase"] = "impact"
    refused(older, "V17.*1.3 field")


# ------------------------------------------------------------------------------------------------------ V22: the recipe

@pytest.mark.parametrize("name", ["review_delta", "review_wiring_head", *WIRING_BASE_READS, *(f"base_{n}" for n in TEST_READS), *TEST_READS])
def test_the_recipe_names_each_read_of_a_review(name):
    rejects(a_review(), lambda d: d["recipe"].update(queries=[q for q in d["recipe"]["queries"] if q["name"] != name]), rf"V22.*{name}")


@pytest.mark.parametrize("field", ["baseOverlay", "overlay"])
def test_the_recipe_names_both_graphs(field):
    rejects(a_review(), lambda d: d["recipe"].pop(field), rf"V22.*{field}")


def test_a_base_twin_runs_the_text_of_its_head_read():
    rejects(a_review(), lambda d: next(q for q in d["recipe"]["queries"] if q["name"] == "base_ran_in").update(cypher="MATCH (x) RETURN x"), r"V22.*base_ran_in")


def test_the_replay_runs_base_reads_on_the_base_overlay_and_the_rest_on_the_overlay():
    recipe = a_review()["recipe"]
    assert {q["name"]: answer.recipe_graph(recipe, q["name"]) for q in recipe["queries"]} == {
        **{n: OV for n in ("to_in", "calls_in", "name_in", *TEST_READS, *STAMP, "review_delta", "review_wiring_head")}, **{f"base_{n}": BASE_OV for n in (*TEST_READS, *REACH_ALWAYS, *STAMP)},
        **{n: BASE_OV for n in WIRING_BASE_READS}}
    with pytest.raises(AnswerError):
        answer.recipe_graph({"queries": []}, "review_delta")


@pytest.mark.parametrize("name", [f"base_{n}" for n in (*REACH_ALWAYS, *STAMP)])
def test_a_base_side_reverse_reach_read_is_named_with_its_base_prefix_or_the_union_by_name_collapses_it_into_the_head_s(name):
    """F1 of ``docs/reviews/connected-code-graph-p3-d2a.md``: ``calls_in``, ``name_in`` and ``to_in`` of the base side share their names with the walk's reads."""
    rejects(a_review(), lambda d: d["recipe"].update(queries=[q for q in d["recipe"]["queries"] if q["name"] != name]), rf"V22.*{name}")
    rejects(a_review(), lambda d: next(q for q in d["recipe"]["queries"] if q["name"] == name).update(cypher="MATCH (x) RETURN x"), rf"V22.*{name}")


@pytest.mark.parametrize("name", ["via_in", "owner_of:CallSite", "provides_out"])
def test_the_reach_reads_made_only_when_needed_have_a_twin_of_the_text_of_their_head_read_when_the_twin_is_named(name):
    base = a_review()
    base["recipe"]["queries"] += [{"name": name, "cypher": f"MATCH (n) RETURN '{name}'"}, {"name": f"base_{name}", "cypher": f"MATCH (n) RETURN '{name}'"}]
    validate(base)
    rejects(base, lambda d: next(q for q in d["recipe"]["queries"] if q["name"] == f"base_{name}").update(cypher="MATCH (x) RETURN x"), rf"V22.*base_{name}")


@pytest.mark.parametrize("name,feeds", [("base_review_wiring_bound", "brokenContracts"), ("base_review_wiring_writes", "brokenContracts"), ("review_wiring_head", "configWiring")])
def test_a_wiring_read_is_named_exactly_when_the_section_it_feeds_is_not_empty(name, feeds):
    """A read with nothing to ask is not run (the reader sends no empty chunk), so an empty section names none of them; ``review_delta`` takes no parameter and is always named."""
    no_wiring = review_doc()
    no_wiring["recipe"]["queries"] = [q for q in no_wiring["recipe"]["queries"] if not q["name"].startswith(("review_wiring", "base_review_wiring"))]
    validate(no_wiring)
    rejects(a_review(), lambda d: d["recipe"].update(queries=[q for q in d["recipe"]["queries"] if q["name"] != name]), rf"V22.*{name}")
    rejects(review_doc(), lambda d: d["recipe"].update(queries=[q for q in d["recipe"]["queries"] if q["name"] != "review_delta"]), r"V22.*review_delta")


# ------------------------------------------------------------------------------------------------------ V22: brokenContracts

def test_a_dynamic_only_point_has_only_possible_unresolved_consumers_and_a_direct_one_has_a_direct_consumer():
    ok = review_doc(brokens=[broken("data_entity", "label:A"), broken("data_entity", "label:Gone", dynamic=True)])
    validate(ok)
    rejects(ok, lambda d: d["review"]["brokenContracts"][1]["consumers"][0].update(status="confirmed", reason="key-match"), r"V22.*dynamicOnly")
    rejects(ok, lambda d: d["review"]["brokenContracts"][1]["consumers"][0].pop("unresolved"), r"V22.*dynamicOnly")
    rejects(ok, lambda d: d["review"]["brokenContracts"][0].update(consumers=[dynamic_consumer()]), r"V22.*dynamicOnly")
    rejects(ok, lambda d: d["review"]["brokenContracts"][0].update(dynamicOnly=True, consumers=[consumer("s9", access="READS")]), r"V22.*dynamicOnly")


def test_only_a_data_or_environment_point_is_dynamic_only_and_every_point_has_a_consumer():
    rejects(review_doc(brokens=[broken("http", "GET /a")]), lambda d: d["review"]["brokenContracts"][0].update(dynamicOnly=True, consumers=[dynamic_consumer()]), r"V22.*dynamicOnly")
    rejects(review_doc(brokens=[broken("http", "GET /a")]), lambda d: d["review"]["brokenContracts"][0].update(consumers=[]), "consumers")


def test_a_consumer_reads_a_data_point_and_consumes_an_endpoint_or_tool():
    rejects(review_doc(brokens=[broken("http", "GET /a")]), lambda d: d["review"]["brokenContracts"][0]["consumers"][0].update(access="READS"), r"V22.*access")
    rejects(review_doc(brokens=[broken("env_var", "env:X")]), lambda d: d["review"]["brokenContracts"][0]["consumers"][0].update(access="CONSUMES"), r"V22.*access")
    rejects(review_doc(brokens=[broken("http", "GET /a")]), lambda d: d["review"]["brokenContracts"][0]["consumers"][0].update(access="WRITES"), "access")


def test_a_consumer_status_and_reason_follow_the_registry():
    base = review_doc(brokens=[broken("http", "GET /a")])
    rejects(base, lambda d: d["review"]["brokenContracts"][0]["consumers"][0].update(reason="name-match"), r"V22.*reason")
    rejects(base, lambda d: d["review"]["brokenContracts"][0]["consumers"][0].update(reason="invented-code"), r"V22.*reason")
    rejects(base, lambda d: d["review"]["brokenContracts"][0]["consumers"][0].update(status="possible") or d["review"]["brokenContracts"][0]["consumers"][0].pop("reason"), r"V22.*reason")
    accepts(base, lambda d: d["review"]["brokenContracts"][0]["consumers"][0].pop("reason"))


def test_an_unresolved_reader_is_possible_and_runtime_built_even_beside_a_direct_consumer():
    both = review_doc(brokens=[broken("data_entity", "label:A", consumers=[consumer("s1", access="READS"), dynamic_consumer()])])
    validate(both)
    rejects(both, lambda d: d["review"]["brokenContracts"][0]["consumers"][1].update(reason="name-match"), r"V22.*runtime-built")
    rejects(both, lambda d: d["review"]["brokenContracts"][0]["consumers"][1].update(status="confirmed", reason="key-match"), r"V22.*runtime-built")


def test_a_point_is_listed_once_and_a_consumer_once_per_site_and_access():
    base = review_doc(brokens=[broken("http", "GET /a")])
    rejects(base, lambda d: d["review"]["brokenContracts"].append(copy.deepcopy(d["review"]["brokenContracts"][0])), r"V22.*twice")
    rejects(base, lambda d: d["review"]["brokenContracts"][0]["consumers"].append(copy.deepcopy(d["review"]["brokenContracts"][0]["consumers"][0])), r"V22.*twice")
    accepts(base, lambda d: d["review"]["brokenContracts"][0]["consumers"].append(consumer("s2")))


def test_a_padded_broken_contract_key_is_refused_as_identity_data():
    base = review_doc(brokens=[broken("env_var", "env:X")])
    rejects(base, lambda d: d["review"]["brokenContracts"][0].update(key="env:X "), r"V1.*stripped")


def test_a_broken_contract_key_is_held_to_the_token_screen():
    base = review_doc(brokens=[broken("env_var", "env:X")])
    rejects(base, lambda d: d["review"]["brokenContracts"][0].update(key="env:" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0"), r"V12")


def test_the_broken_contracts_are_ordered_direct_first_then_dynamic_only_each_by_kind_and_key():
    ordered = review_doc(brokens=[broken("http", "GET /b"), broken("mcp_tool", "tool:a"), broken("data_entity", "label:G", dynamic=True)])
    shuffled = copy.deepcopy(ordered)
    shuffled["review"]["brokenContracts"].reverse()
    assert dumps(shuffled) == dumps(ordered)
    keys = [(b["dynamicOnly"], b["kind"], b["key"]) for b in answer.loads(dumps(ordered))["review"]["brokenContracts"]]
    assert keys == [(False, "http", "GET /b"), (False, "mcp_tool", "tool:a"), (True, "data_entity", "label:G")]


# ------------------------------------------------------------------------------------------------------ V22: configWiring

def test_a_wiring_row_takes_the_base_links_registry_reason_and_mints_none():
    base = review_doc(brokens=[broken("env_var", "env:X")], wirings=[wiring()])
    validate(base)
    accepts(base, lambda d: d["review"]["configWiring"][0].update(reason="key-match"))
    rejects(base, lambda d: d["review"]["configWiring"][0].update(reason="wired-to-removed"), r"V22.*reason")
    rejects(base, lambda d: d["review"]["configWiring"][0].update(reason="resolved-call"), r"V22.*Link")           # a registry code, but not one of a Link
    rejects(base, lambda d: d["review"]["configWiring"][0].update(reason="name-match"), r"V22.*reason")             # possible code on a confirmed row
    rejects(base, lambda d: d["review"]["configWiring"][0].update(status="possible"), r"V22.*reason")               # a confirmed code on a possible row that is not dynamicOnly
    rejects(base, lambda d: d["review"]["configWiring"][0].pop("reason"), "reason")


def test_a_writes_row_is_confirmed_by_key_match_and_a_dynamic_only_row_is_possible():
    base = review_doc(brokens=[broken("env_var", "env:X")], wirings=[wiring(via="writes", reason="key-match")])
    validate(base)
    rejects(base, lambda d: d["review"]["configWiring"][0].update(reason="verdict-confirmed"), r"V22.*key-match")
    dyn = review_doc(brokens=[broken("data_entity", "label:G", dynamic=True)], wirings=[wiring("data_entity", "label:G", dynamic=True, status="possible", reason="runtime-built")])
    validate(dyn)
    rejects(dyn, lambda d: d["review"]["configWiring"][0].update(reason="key-match"), r"V22.*reason")                 # possible row, confirmed code
    rejects(dyn, lambda d: d["review"]["configWiring"][0].update(reason="shell-dynamic"), r"V22.*runtime-built")      # possible, a registry code, but not the one a dynamic reader carries
    rejects(dyn, lambda d: d["review"]["configWiring"][0].update(status="confirmed", reason="binding-confirmed"), r"V22.*dynamicOnly")
    rejects(dyn, lambda d: d["review"]["configWiring"][0].update(dynamicOnly=False, status="confirmed", reason="binding-confirmed"), r"V22.*dynamicOnly")


def test_a_wiring_row_is_of_a_broken_contract_listed_once_per_entry_and_via():
    base = review_doc(brokens=[broken("env_var", "env:X")], wirings=[wiring()])
    rejects(base, lambda d: d["review"]["configWiring"][0].update(key="env:Y"), r"V22.*brokenContracts")
    rejects(base, lambda d: d["review"]["configWiring"].append(copy.deepcopy(d["review"]["configWiring"][0])), r"V22.*twice")
    accepts(base, lambda d: d["review"]["configWiring"].append(wiring(via="writes", reason="key-match")))
    accepts(base, lambda d: d["review"]["configWiring"].append(wiring(tag="e2")))
    rejects(base, lambda d: d["review"]["configWiring"][0].update(via="head"), "via")


def test_a_wiring_row_has_no_existing_group_and_still_wired_is_a_boolean():
    base = review_doc(brokens=[broken("env_var", "env:X")], wirings=[wiring(still=False)])
    validate(base)
    rejects(base, lambda d: d["review"]["configWiring"][0].update(stillWired="yes"), "stillWired")
    rejects(base, lambda d: d["review"]["configWiring"][0].update(existing=True), "existing")


def test_a_wiring_entry_is_held_to_the_token_screen():
    base = review_doc(brokens=[broken("env_var", "env:X")], wirings=[wiring()])
    rejects(base, lambda d: d["review"]["configWiring"][0]["entry"].update(keyPath="services.a.environment.A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0"), r"V12")


# ------------------------------------------------------------------------------------------------------ test impact and existing

def test_the_test_impact_is_checked_as_a_test_map_section():
    rejects(a_review(), lambda d: d["review"]["testImpact"]["tests"][0].update(anchors=[H("x")]), r"V21.*anchors")
    rejects(a_review(), lambda d: d["review"]["testImpact"].update(possibleTestsCap=5), r"V21.*possibleTestsCap")
    rejects(a_review(), lambda d: d["review"]["testImpact"]["tests"].append(copy.deepcopy(d["review"]["testImpact"]["tests"][0])), r"V21.*twice")
    rejects(a_review(), lambda d: d["review"]["testImpact"]["runs"].append({"runId": H("r"), "repoId": REPO, "commit": "a" * 40, "builtCommit": "b" * 40,
                                                                           "collectedAt": "2026-11-01T10:00:00Z", "tool": "coverage.py 7.6", "status": "merged"}), r"V21.*merged")


def test_the_test_impact_units_are_staleness_units_and_its_symbols_recompute():
    other = mk_unit("u9", "other")
    tm = tm_doc("test-map", code=[c_entry("fa", "svc/a.py", 10, role="anchor", state="static"), c_entry("g7", "svc/g7.py", 3, unit=other)])["testMap"]
    doc = review_doc(tm=tm)
    refused(doc, r"V9.*missing")
    doc["staleness"]["units"].append(other)
    validate(doc)
    rejects(doc, lambda d: d["review"]["testImpact"]["code"][1].update(symbolId=H("other")), r"V15")


def test_existing_rides_only_with_show_existing_and_holds_untested_impacted_code_only():
    held = [c_entry("g9", "svc/g9.py", 4)]
    base = review_doc(existing=held, show_existing=True)
    validate(base)
    refused(review_doc(show_existing=True), r"V22.*existing")                                                       # the flag asks for the group
    refused(review_doc(existing=held), r"V22.*existing")                                                            # the group without the flag
    rejects(base, lambda d: d["interpretation"]["request"].pop("showExisting"), r"V22.*existing")
    rejects(base, lambda d: d["interpretation"]["request"].update(showExisting=False), r"V22.*existing")
    validate(review_doc(existing=[], show_existing=True))
    rejects(base, lambda d: d["review"]["existing"].update(testImpact=[]), "testImpact")
    rejects(base, lambda d: d["review"]["existing"].update(brokenContracts=[]), "brokenContracts")


def test_an_existing_entry_is_untested_impacted_code_not_in_the_test_impact():
    held = [c_entry("g9", "svc/g9.py", 4)]
    base = review_doc(existing=held, show_existing=True)
    tested = review_doc(existing=[c_entry("g9", "svc/g9.py", 4, state="static")], show_existing=True)
    refused(tested, r"V22.*untested")
    # an anchor untested in both graphs is new, never existing: the V22 role rule fires (the V21 role rule would pass, an anchor role for an anchor)
    anchor_existing = review_doc(existing=[c_entry("fa", "svc/a.py", 10, role="anchor")], show_existing=True, tm=tm_doc("test-map", code=[])["testMap"])
    refused(anchor_existing, r"V22.*impacted")
    rejects(base, lambda d: d["review"]["existing"]["code"].append(copy.deepcopy(d["review"]["existing"]["code"][0])), r"V22.*twice")
    same = review_doc(existing=held, show_existing=True, tm=tm_doc("test-map", code=[c_entry("fa", "svc/a.py", 10, role="anchor", state="static"), c_entry("g9", "svc/g9.py", 4)])["testMap"])
    refused(same, r"V22.*existing")                                                                                 # an entry is new or existing, never both
    rejects(base, lambda d: d["review"]["existing"]["code"][0].update(score={"reach": 0, "security": 0, "recentChange": 0, "complexity": 0, "total": 9}), r"V21.*total")


def test_an_ambiguity_option_is_never_a_review_request():
    from test_answer import b_amb
    base = b_amb()
    validate(base)
    rejects(base, lambda d: d["interpretation"]["options"][0].update(useCase="review"), r"V22.*options\[0\]")
    rejects(base, lambda d: d["interpretation"]["options"][1].update(showExisting=True), r"V22.*options\[1\]")


def test_existing_count_is_always_stated_and_equals_the_listed_existing_entries():
    held = [c_entry("g9", "svc/g9.py", 4), c_entry("g8", "svc/g8.py", 4)]
    shown = review_doc(existing=held, show_existing=True)
    assert shown["review"]["existingCount"] == 2
    validate(shown)
    rejects(shown, lambda d: d["review"].update(existingCount=1), r"V22.*existingCount")
    rejects(shown, lambda d: d["review"].pop("existingCount"), "existingCount")
    rejects(shown, lambda d: d["review"].update(existingCount=-1), "existingCount")
    hidden = review_doc()                                                   # without the flag the count still says how many were hidden
    hidden["review"]["existingCount"] = 3
    validate(hidden)
    rejects(review_doc(), lambda d: d["review"].pop("existingCount"), "existingCount")
    rejects(review_doc(), lambda d: d["review"].update(existingCount=-1), "existingCount")


def test_show_existing_belongs_to_a_review_request_only():
    plain = mk_doc([anchor_of(SA)], items=[simple_item("g1")], units=[U1])
    plain.update(answerSchemaVersion="1.3", depthBound={"bound": 2, "unexplored": 0})
    rejects(plain, lambda d: d["interpretation"]["request"].update(showExisting=True), r"V22.*showExisting")
    rejects(tm_doc(), lambda d: d["interpretation"]["request"].update(showExisting=True), r"V22.*showExisting")


# ------------------------------------------------------------------------------------------------------ order

def test_the_arrays_of_the_review_section_are_ordered_whatever_the_input_order():
    doc = review_doc(brokens=[broken("env_var", "env:X"), broken("env_var", "env:Y")], wirings=[wiring(tag="e1"), wiring(tag="e2")], existing=[c_entry("g8", "svc/g8.py", 4), c_entry("g9", "svc/g9.py", 4)],
                     show_existing=True)
    doc["review"]["brokenContracts"][0]["consumers"].append(consumer("s2", access="READS", line=9))
    doc["review"]["brokenContracts"][1]["consumers"].append(consumer("s3", access="READS", line=9))
    for getter in (lambda d: d["review"]["brokenContracts"], lambda d: d["review"]["brokenContracts"][0]["consumers"], lambda d: d["review"]["configWiring"], lambda d: d["review"]["existing"]["code"]):
        shuffled = copy.deepcopy(doc)
        getter(shuffled).reverse()
        assert getter(shuffled) != getter(doc)
        assert dumps(shuffled) == dumps(doc)


def test_the_test_impact_arrays_are_ordered_as_a_test_answers():
    doc = review_doc(tm=b_testmap_rich()["testMap"])
    doc["interpretation"]["request"]["anchors"] = b_testmap_rich()["interpretation"]["request"]["anchors"]
    doc["staleness"] = b_testmap_rich()["staleness"]
    flipped = copy.deepcopy(doc)
    flipped["review"]["testImpact"]["tests"].reverse()
    flipped["review"]["testImpact"]["code"].reverse()
    flipped["review"]["testImpact"]["runs"].reverse()
    assert dumps(flipped) == dumps(doc)


# ------------------------------------------------------------------------------------------------------ the 1.3 answers do not move

#: sha256 of ``dumps`` of fixtures that existed before 1.4 (taken on the unchanged validator); 1.4 changes none of them
GOLDEN_BYTES = {
    "golden": "6f672a733d9e130a2d4d9599b1ba28ca27d2d928a15efad6b69d2ac29a6a3a63",
    "test-map": "ed58ffd36b71d3087bf71394e35c2f67fe3b76266883dbf2949129883dab4201",
    "tests-for-change": "5f92079812754a6ecd50fb2bf77051df1cf8c90ddce1dd78324ed88b4d6226a1",
    "test-map-rich": "fccf01a5804037d3ccf023df5e0a0e0e4d771614e121865183be35dffe767046",
    "impact-1.3": "834a28b7f57506b4ce7c19a42f15bc8eecdb81a7f0752fee364344e5334aa787",
}


def _impact_13():
    d = mk_doc([anchor_of(SA)], items=[simple_item("g1"), simple_item("g2", status="possible")], units=[U1])
    d.update(answerSchemaVersion="1.3", depthBound={"bound": 2, "unexplored": 0})
    return d


def _fixtures():
    return {"golden": golden(), "test-map": tm_doc("test-map"), "tests-for-change": tm_doc("tests-for-change"), "test-map-rich": b_testmap_rich(), "impact-1.3": _impact_13()}


@pytest.mark.parametrize("name", sorted(GOLDEN_BYTES))
def test_an_impact_or_test_answer_has_the_same_bytes_as_before_1_4(name):
    assert hashlib.sha256(dumps(_fixtures()[name])).hexdigest() == GOLDEN_BYTES[name]


@pytest.mark.parametrize("name", ["test-map", "tests-for-change", "test-map-rich", "impact-1.3"])
def test_the_golden_control_fails_when_a_byte_moves(name):
    doc = _fixtures()[name]
    doc["depthBound"]["unexplored"] = 1
    assert hashlib.sha256(dumps(doc)).hexdigest() != GOLDEN_BYTES[name]


def test_a_test_answer_stays_1_3_and_an_impact_answer_may_not_be_relabelled_1_4():
    for use_case in ("test-map", "tests-for-change"):
        rejects(tm_doc(use_case), lambda d: d.update(answerSchemaVersion="1.4"), r"V21.*1\.3")


# ------------------------------------------------------------------------------------------------------ the request

def test_parse_request_accepts_show_existing_with_a_review_as_a_boolean_and_nothing_else_new():
    from clients import common
    from clients.common import BadRequest
    for use_case in ("impact", "depends-on", "tests-for-change", "test-map", "review"):         # refused before the use case is judged: bad request on every other use case, built or not
        if use_case != "review":
            with pytest.raises(BadRequest, match="review request"):
                common.parse_request({"useCase": use_case, "anchor": {"kind": "symbol"}, "showExisting": True})
    assert common.parse_request({"useCase": "review", "anchor": {"kind": "change"}, "showExisting": True})[0] == "review"
    with pytest.raises(BadRequest, match="boolean"):
        common.parse_request({"useCase": "review", "anchor": {"kind": "change"}, "showExisting": "yes"})
    with pytest.raises(BadRequest):
        common.parse_request({"useCase": "review", "anchor": {"kind": "change"}, "show": True})
