"""P3 D2b: the review operator (``ccg.engine.review``) over a preview's two graphs, offline (``docs/plans/connected-code-graph-p3.md`` §3.4, row D2 of §4.4).

The wiring of a removed endpoint is built through the real ``link()`` and ``build_rows`` (``tests/review_helpers.py``); the reader answers the review reads in memory with the semantics of
``QUERIES`` (``tests/test_review_live.py`` holds the Cypher to them on a real store). Expected values are written out here, never read from the code under test.
"""
from __future__ import annotations

import ast
import copy

import pytest
from pathlib import Path
from types import SimpleNamespace

from engine_answer_helpers import AnswerReader, hid
from review_helpers import (BASE_SNAP, HEAD_SNAP, BASE_OV, KEY, LAUNCH, OV, PLANTED_WIRING, SYSTEM, FakeClient, PlantedReview, ReviewReads, planted_removal, replay_review)

from ccg import answer
from ccg.engine import answer_build as AB
from ccg.engine import tests_map as TM
from ccg.engine import review
from ccg.engine.reader import QUERIES, CypherReader


class RowsReader(ReviewReads, AnswerReader):
    def __init__(self, rows):
        super().__init__(SimpleNamespace(rows=rows))
        self.g = self._g = SimpleNamespace(rows=rows)


# ------------------------------------------------------------------------------------------------------ (a) a planted endpoint removal through the real link() and build_rows

def wiring_of_planted(tmp_path):
    base, head = planted_removal(tmp_path)
    hr, br = RowsReader(head), RowsReader(base)
    brokens = review.broken_contracts(hr.read("review_delta"))
    return brokens, review.read_wiring(hr, br, brokens)


def test_a_compose_entry_that_stays_in_the_head_is_still_wired_and_one_deleted_with_the_provider_is_not(tmp_path):
    brokens, wiring = wiring_of_planted(tmp_path)
    assert [(b["kind"], b["key"], b["dynamicOnly"], len(b["consumers"])) for b in brokens] == [("http", KEY, False, 1)]
    assert [(r["entry"]["entryId"], r["entry"]["keyPath"], r["entry"]["line"], r["via"], r["stillWired"], r["status"], r["reason"]) for r in wiring] == PLANTED_WIRING
    assert LAUNCH not in {r["entry"]["entryId"] for r in wiring}                            # a launch fact of the chain is no entry of a wiring row
    assert all(r["dynamicOnly"] is False and (r["kind"], r["key"]) == ("http", KEY) for r in wiring)


# ------------------------------------------------------------------------------------------------------ the whole review, over the planted two-graph world

def planted_review(show_existing=False, **kw):
    w = PlantedReview()
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"), show_existing=show_existing, **kw)
    return doc, w


def names(entries, w):
    inv = {v: k for k, v in w.ids.items()}
    return sorted(inv[e["symbolId"]] for e in entries)


def test_the_review_is_a_valid_1_4_document_with_its_section_and_the_two_overlays():
    doc, w = planted_review()
    answer.validate(doc)
    assert doc["answerSchemaVersion"] == "1.4" and doc["interpretation"]["request"]["useCase"] == "review"
    assert doc["recipe"]["overlay"] == OV and doc["recipe"]["baseOverlay"] == BASE_OV
    assert doc["review"]["securityNotAnalysed"] is True and "showExisting" not in doc["interpretation"]["request"]
    assert answer.is_canonical(answer.dumps(doc))


def test_the_broken_contracts_are_the_removed_points_with_their_old_consumers_and_a_dynamic_only_point_apart():
    doc, w = planted_review()
    got = [(b["kind"], b["key"], b["dynamicOnly"], [(c["callSiteId"], c["access"], c["status"], c.get("reason"), c.get("unresolved"), c["calleeName"], c["line"]) for c in b["consumers"]])
           for b in doc["review"]["brokenContracts"]]
    assert got == [
        ("env_var", "env:OLD", False, [(w.ids["ce"], "READS", "confirmed", "key-match", None, "getenv", 11)]),
        ("http", "GET /gone", False, [(w.ids["cs_con"], "CONSUMES", "confirmed", "key-match", None, "get", 10)]),
        ("data_entity", "label:Old", True, [(w.ids["cd"], "READS", "possible", "runtime-built", True, "exec", 13)])]


def test_a_direct_consumer_edge_with_no_status_is_confirmed():
    w = PlantedReview()
    for e in w.head_g.rows.edges[("RemovedPoint", "WAS_CONSUMED_BY", "CallSite")]:
        if e["p"]["access"] == "CONSUMES":
            del e["p"]["status"], e["p"]["reason"]                      # ccg.delta copies status and reason only when the consumer edge has them
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A"), w.gone_anchors("H"))
    http = next(b for b in doc["review"]["brokenContracts"] if b["kind"] == "http")
    assert [(c["status"], "reason" in c) for c in http["consumers"]] == [("confirmed", False)]


def test_the_config_wiring_reads_the_base_for_every_removed_point_and_the_head_for_what_is_still_there():
    doc, w = planted_review()
    got = sorted((r["kind"], r["key"], r["entry"]["path"], r["entry"]["keyPath"], r["via"], r["stillWired"], r["dynamicOnly"], r["status"], r["reason"]) for r in doc["review"]["configWiring"])
    assert got == [
        ("data_entity", "label:Old", "old.yaml", "services.old.environment.LABEL", "writes", False, True, "possible", "runtime-built"),   # a dynamicOnly point's wiring is (possible, runtime-built); the entry went
        ("env_var", "env:OLD", "compose.yaml", "services.api.environment.OLD", "writes", True, False, "confirmed", "key-match"),            # the entry stays and no longer writes the key
        ("http", "GET /gone", "compose.yaml", "services.api.environment.X", "bound", True, False, "confirmed", "binding-confirmed"),
        ("http", "GET /gone", "example.yaml", "services.example.ports[0]", "bound", False, False, "possible", "port-shared"),                  # a weaker base link: its status and reason are the row's
        # two entries with one masked keyPath (X): the head holds one of them, and a row is of the entry, not of its keyPath; the launch fact of the chain is no row
        ("http", "GET /gone", "old.yaml", "services.api.environment.X", "bound", False, False, "confirmed", "binding-confirmed")]


def test_untested_impacted_code_that_no_base_test_reached_either_is_existing_and_a_newly_untested_or_new_one_is_not():
    doc, w = planted_review()
    review_section = doc["review"]
    assert review_section["existingCount"] == 1 and "existing" not in review_section and "showExisting" not in doc["interpretation"]["request"]
    assert names(review_section["testImpact"]["code"], w) == ["A", "N", "V", "W"]          # U (untested in both) is hidden; V was tested in the base, N is new, A and N are anchors
    shown, _ = planted_review(show_existing=True)
    assert shown["interpretation"]["request"]["showExisting"] is True and shown["review"]["existingCount"] == 1
    assert names(shown["review"]["existing"]["code"], w) == ["U"] and names(shown["review"]["testImpact"]["code"], w) == ["A", "N", "V", "W"]
    answer.validate(shown)


def test_the_head_tests_of_the_change_are_the_test_impact_and_the_deleted_tests_of_the_base_are_not_in_it():
    doc, w = planted_review()
    assert names(doc["review"]["testImpact"]["tests"], w) == ["t_a", "t_w"]


# ------------------------------------------------------------------------------------------------------ the recipe

def recipe_of(doc):
    return {q["name"]: q["cypher"] for q in doc["recipe"]["queries"]}


def test_every_read_of_the_base_side_is_recorded_under_a_base_name_and_every_other_read_under_its_own():
    doc, w = planted_review()
    texts = recipe_of(doc)
    base_ran = {n for ov, n in w.log if ov == BASE_OV}
    head_ran = {n for ov, n in w.log if ov == OV}
    assert {f"base_{n}" for n in base_ran} <= set(texts)                                    # the base twins of the reverse reach, whatever the walk's names
    assert {"base_calls_in", "base_name_in", "base_to_in", "base_symbol_facts", "base_ran_in", "base_coverage_runs", "base_review_wiring_bound", "base_review_wiring_writes"} <= set(texts)
    assert {"calls_in", "symbol_facts", "review_delta", "review_wiring_head"} <= set(texts) and "base_review_delta" not in texts and "review_wiring_bound" not in texts
    assert all(n.startswith("base_") or n in head_ran | {q["name"] for q in doc["recipe"]["queries"]} for n in texts)
    for name, text in texts.items():
        assert text == QUERIES[name.removeprefix("base_")]


def test_the_head_reads_never_touch_the_base_overlay_and_the_wiring_reads_run_on_the_base_only_except_the_head_ids():
    _, w = planted_review()
    assert ("overlay", "x") not in w.log
    base_names = {n for ov, n in w.log if ov == BASE_OV}
    head_names = {n for ov, n in w.log if ov == OV}
    assert {"review_wiring_bound", "review_wiring_writes"} <= base_names and not {"review_wiring_bound", "review_wiring_writes"} & head_names
    assert "review_delta" in head_names and "review_delta" not in base_names and "review_wiring_head" in head_names and "review_wiring_head" not in base_names


def test_the_recipe_replays_through_cypher_reader_by_name_chained_in_order_and_gives_the_sections_back():
    doc, w = planted_review(show_existing=True)
    client = FakeClient({OV: w.reader(OV), BASE_OV: w.reader(BASE_OV)})
    brokens, wiring, count, existing, kept = replay_review(doc, lambda ov: CypherReader(client, SYSTEM, overlay=ov), w.head_anchors("A", "N"), w.gone_anchors("H"))
    assert brokens == doc["review"]["brokenContracts"] and wiring == doc["review"]["configWiring"]
    assert count == doc["review"]["existingCount"] == 1 and existing == doc["review"]["existing"]["code"] and kept == doc["review"]["testImpact"]["code"]


def test_the_replay_of_a_review_that_hides_existing_recomputes_the_same_count():
    doc, w = planted_review()
    client = FakeClient({OV: w.reader(OV), BASE_OV: w.reader(BASE_OV)})
    *_, count, existing, kept = replay_review(doc, lambda ov: CypherReader(client, SYSTEM, overlay=ov), w.head_anchors("A", "N"), w.gone_anchors("H"))
    assert count == doc["review"]["existingCount"] == 1 and [e["qname"] for e in existing] == ["m.py::U"]


# ------------------------------------------------------------------------------------------------------ the shapes of change

def test_a_change_that_only_deleted_symbols_is_a_review_with_the_empty_head_test_map_and_the_same_recipe_rule():
    w = PlantedReview()
    doc = review.build_review_answer(w.head_reader, w.base_reader, [], w.gone_anchors("H"))
    answer.validate(doc)
    assert doc["review"]["testImpact"]["tests"] == [] and doc["review"]["testImpact"]["code"] == [] and doc["review"]["existingCount"] == 0
    assert doc["review"]["testImpact"]["unmeasuredAnchors"] == [w.base_ids["H"]]                  # the symbol the head lost is an anchor the request asked about
    assert doc["stamp"]["snapshotId"] == HEAD_SNAP != BASE_SNAP                                    # the head's stamp, not the base walk's
    names_ = {q["name"] for q in doc["recipe"]["queries"]}
    assert {"symbol_facts", "base_symbol_facts", "base_calls_in", "calls_in", "review_delta"} <= names_
    assert [b["key"] for b in doc["review"]["brokenContracts"]] == ["env:OLD", "GET /gone", "label:Old"]


def test_a_change_of_new_symbols_only_has_nothing_to_compare_with_and_the_base_reads_are_still_recorded():
    w = PlantedReview()
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("N"), [], show_existing=True)
    answer.validate(doc)
    assert doc["review"]["existingCount"] == 0 and doc["review"]["existing"] == {"code": []}
    assert {"base_symbol_facts", "base_ran_in", "base_coverage_runs", "base_calls_in", "base_name_in", "base_to_in", "base_snapshot", "base_units"} <= {q["name"] for q in doc["recipe"]["queries"]}


def _head_only_unit(w, name="N"):
    """Move the head symbol ``name`` into a unit the head holds and the base does not (a per-file unit of a file added by the change); returns the new unit id."""
    rows = w.head_g.rows.nodes
    uid = hid("u_head_only")
    rows["Unit"].append({**next(u for u in rows["Unit"] if u["unitId"] == hid("u2")), "unitId": uid, "rootPath": "new.sh", "language": "shell"})
    next(s for s in rows["Symbol"] if s["symbolId"] == w.ids[name])["unitId"] = uid
    return uid


def test_a_change_that_adds_code_in_a_unit_the_base_does_not_hold_is_a_review_not_a_store_error():
    w = PlantedReview()
    uid = _head_only_unit(w)
    assert uid not in {u["unitId"] for u in w.base_g.rows.nodes["Unit"]}
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("N"), [])
    answer.validate(doc)
    assert ("ov1-base", "units") in w.log                                                         # the base's units read is still made and recorded
    assert "base_units" in {q["name"] for q in doc["recipe"]["queries"]}
    assert uid in {u["unitId"] for u in doc["staleness"]["units"]}                               # the head's own unit is the one the answer reports


def test_the_base_units_read_still_refuses_a_malformed_row_when_a_head_only_unit_is_tolerated():
    w = PlantedReview()
    _head_only_unit(w)
    br = w.base_reader()
    br.read = lambda name, params=None: [("x",)] if name == "units" else w.reader(BASE_OV).read(name, params)
    with pytest.raises(Exception, match="malformed"):
        review.build_review_answer(w.head_reader, lambda: br, w.head_anchors("N"), [])


def test_a_gone_symbol_whose_unit_the_base_lacks_is_still_refused_as_a_graph_defect():
    w = PlantedReview()
    gone = w.gone_anchors("H")
    w.base_g.rows.nodes["Unit"][:] = [u for u in w.base_g.rows.nodes["Unit"] if u["unitId"] != gone[0].unit_id]
    with pytest.raises(Exception, match="no Unit row"):
        review.build_review_answer(w.head_reader, w.base_reader, [], gone)


def test_a_review_with_no_removed_point_names_no_wiring_read_and_still_the_delta_read():
    w = PlantedReview()
    for key in ("RemovedPoint",):
        w.head_g.rows.nodes.pop(key)
    w.head_g.rows.edges.pop(("RemovedPoint", "WAS_CONSUMED_BY", "CallSite"))
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A"), [])
    answer.validate(doc)
    names_ = {q["name"] for q in doc["recipe"]["queries"]}
    assert "review_delta" in names_ and not {n for n in names_ if "review_wiring" in n}
    assert doc["review"]["brokenContracts"] == [] and doc["review"]["configWiring"] == []


def test_nothing_to_review_and_a_review_without_two_overlays_are_refused():
    w = PlantedReview()
    with pytest.raises(ValueError):
        review.build_review_answer(w.head_reader, w.base_reader, [], [])
    live = lambda: SimpleNamespace(overlay=None)                                                  # noqa: E731
    with pytest.raises(ValueError, match="head and base graphs"):
        review.build_review_answer(w.head_reader, live, w.head_anchors("A"), [])


# ------------------------------------------------------------------------------------------------------ a review leaks nothing into impact and test answers

def test_the_walks_a_review_merges_stay_1_3_and_untouched_and_only_the_review_relabels():
    w = PlantedReview()
    seen = []

    def spy(reader, anchor, *, question):
        doc = AB.build_answer(reader, anchor, question=question)
        seen.append((doc, copy.deepcopy(doc)))
        return doc
    review_doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A"), w.gone_anchors("H"), builder=spy)
    assert review_doc["answerSchemaVersion"] == "1.4" and seen
    for doc, before in seen:
        assert doc == before and doc["answerSchemaVersion"] == "1.3" and doc["interpretation"]["request"]["useCase"] == "impact" and "review" not in doc
    merged = answer.merge_answers([d for d, _ in seen], sides=True)
    assert merged["answerSchemaVersion"] == "1.3" and merged["interpretation"]["request"]["useCase"] == "impact" and "review" not in merged


def test_an_impact_and_a_test_answer_stay_1_3_with_no_review_field_when_asked_after_a_review():
    w = PlantedReview()
    review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A"), w.gone_anchors("H"))
    impact = AB.build_answer(w.head_reader(), w.head_anchors("A")[0], question="impact")
    tests = TM.build_test_answer(w.head_reader(), w.head_anchors("A"), question="test-map")
    for doc in (impact, tests):
        assert doc["answerSchemaVersion"] == "1.3" and "review" not in doc and doc["interpretation"]["request"]["useCase"] != "review"
    assert "baseOverlay" not in impact["recipe"] and "baseOverlay" not in tests["recipe"]


# ------------------------------------------------------------------------------------------------------ the pinned lists

def test_the_names_the_review_twins_are_exactly_the_reads_tests_map_makes():
    """F1: the reads of ``tests_map.py`` that a review records under ``base_<name>`` are a finite list, so a new hop (a new read) in the test map cannot be missed."""
    tree = ast.parse((Path(review.__file__).parent / "tests_map.py").read_text())
    read = {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("read", "_rows") and n.args
            and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)}
    assert read == {*answer.TEST_MAP_READS, *answer.TEST_MAP_REACH_READS} and read <= set(QUERIES)
    assert set(answer.REACH_READS_ALWAYS) <= set(answer.TEST_MAP_REACH_READS)


def test_the_dynamic_pair_of_the_wiring_rows_is_the_deltas_and_the_registrys():
    from ccg import delta
    assert (answer.DYNAMIC_STATUS, answer.DYNAMIC_REASON) == (delta.UNRESOLVED_STATUS, delta.UNRESOLVED_REASON) == ("possible", "runtime-built")
    assert answer.registry_status("runtime-built") == "possible"


def test_the_review_is_not_assembly_code_so_the_snapshot_id_does_not_move():
    from ccg.assemble import snapshot
    files = snapshot.assembly_code_files()
    assert "ccg/engine/review.py" not in files and not any(f.startswith("ccg/engine/") for f in files) and "ccg/answer.py" not in files


def test_existing_matches_the_same_symbol_by_repository_path_and_qname_so_a_moved_one_is_new():
    moved = PlantedReview()
    for n in moved.head_g.rows.nodes["Symbol"]:
        if n["qname"] == "m.py::U":
            n["path"] = "pkg/moved.py"                                             # the same repository and qname at another path is not the same key
    doc = review.build_review_answer(moved.head_reader, moved.base_reader, moved.head_anchors("A", "N"), moved.gone_anchors("H"))
    assert doc["review"]["existingCount"] == 0 and "U" in names(doc["review"]["testImpact"]["code"], moved)


# ------------------------------------------------------------------------------------------------------ not measured is not a regression

def test_code_only_a_run_covered_in_the_base_is_existing_when_the_heads_run_is_stale_as_on_a_patch_preview():
    w = PlantedReview(base_ran=True, head_run="stale")
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"), show_existing=True)
    answer.validate(doc)                                                                           # V22 takes the entry: state neither in the head
    assert names(doc["review"]["existing"]["code"], w) == ["U"] and doc["review"]["existingCount"] == 1
    assert [e["runtimeData"] for e in doc["review"]["existing"]["code"]] == [False] and "U" not in names(doc["review"]["testImpact"]["code"], w)


def test_the_same_input_with_a_merged_head_run_is_new_because_the_head_was_measured():
    w = PlantedReview(base_ran=True, head_run="merged")
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"))
    answer.validate(doc)
    assert doc["review"]["existingCount"] == 0 and "U" in names(doc["review"]["testImpact"]["code"], w)
    u = next(e for e in doc["review"]["testImpact"]["code"] if e["qname"] == "m.py::U")
    assert (u["coverageState"], u["runtimeData"]) == ("neither", True)
