"""C-1001 P3 A3: `reads`, `writes` and `embedded` in the pack runtime, and their `READS`/`WRITES` rows (synthetic records).

The end-to-end planted sites, over real extractor output, are `test_query_sites.py`."""
from __future__ import annotations

import copy

import pytest

import test_assemble_rows as AR
from ccg import ids
from ccg.packrt import PackFacts, run_packs
from ccg.rulepack import load_pack, pack_errors
from packrt_helpers import CPG, call, constant, data, file_, param, sym, vs

PACK = load_pack(CPG / "packs" / "graph-clients" / "pack.yaml")
UNKNOWN_EL = {"unknown": "point-derived"}


def rule_pack(edge="reads", key="table:{name}", expr=None):
    return {"packFormat": 1, "id": "t", "version": "0.1.0", "kind": "data-store", "vocabVersion": "1.0",
            "rules": [{"id": "r", "match": {"callsite": {"callee": "load"}}, "extract": {"name": expr or {"arg": "a0"}},
                       "emit": [{edge: {"kind": "data_entity", "key": key}}]}]}


def records(*more, path="svc/a.py"):
    return [file_("f1", path), sym("s", "owner", fid="f1", path=path), *more]


def got(facts):
    return [(f["edge"], f["key"], f["status"], f["reason"], f["siteId"]) for f in facts.accesses]


def run(recs, pack=PACK):
    return run_packs([recs], [pack])


# -- plain `reads` / `writes` emissions -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("word, edge", [("reads", "READS"), ("writes", "WRITES")])
def test_a_reads_or_writes_emission_yields_its_fact(word, edge):
    f = run(records(call("c1", "s", "load"), vs("c1", "a0", "orders")), rule_pack(word))
    assert got(f) == [(edge, "table:orders", "confirmed", "key-match", "c1")]
    assert f.providers == f.consumers == []


@pytest.mark.parametrize("word", ["reads", "writes"])
@pytest.mark.parametrize("args", [[], [vs("c1", "a0", UNKNOWN_EL)]], ids=["no-value-set", "unknown-value"])
def test_an_unreadable_argument_of_reads_or_writes_is_a_keyless_fact_never_dropped(word, args):
    f = run(records(call("c1", "s", "load"), *args), rule_pack(word))
    assert got(f) == [(word.upper(), None, "possible", "runtime-built", "c1")]
    assert f.diagnostics == []


def test_a_pack_cannot_ask_to_drop_an_unreadable_data_argument():
    assert any("drop" in e for e in pack_errors(rule_pack("writes", expr={"arg": "a0", "onUnknown": "drop"}), dirname="t"))


# -- `embedded` -------------------------------------------------------------------------------------------------------------------

def q(text, callee="query", arg="a0"):
    return records(call("c1", "s", callee), vs("c1", arg, text))


def test_an_embedded_query_text_gives_its_reads_and_writes():
    f = run(q("MATCH (a:Anvil) CREATE (a)-[:FITS]->(:Crank)"))
    assert {(e, k, s) for e, k, s, _, _ in got(f)} == {
        ("READS", "label:Anvil", "confirmed"), ("WRITES", "label:Crank", "confirmed"), ("WRITES", "rel:FITS", "confirmed")}


@pytest.mark.parametrize("callee, edges", [("query", ["READS", "WRITES"]), ("ro_query", ["READS"])])
@pytest.mark.parametrize("text", [None, UNKNOWN_EL, {"template": [{"unknown": "runtime-built"}, {"const": " RETURN 1"}]}],
                         ids=["no-value-set", "unknown-value", "unreadable-shape"])
def test_an_unreadable_query_is_on_the_unresolved_point_by_the_verbs_known(callee, edges, text):
    recs = records(call("c1", "s", callee), *([vs("c1", "a0", text)] if text else []))
    assert [(e, k, s) for e, k, s, _, _ in got(run(recs))] == [(e, None, "possible") for e in edges]


@pytest.mark.parametrize("callee, edges", [("query", ["READS", "WRITES"]), ("ro_query", ["READS"])])
def test_an_unparsed_text_is_on_the_unresolved_point(callee, edges):
    from ccg.embedded import UNPARSED, parse
    from ccg.packrt.httpkey import UNKNOWN_VALUE
    assert parse(UNKNOWN_VALUE + " LIMIT 1", "cypher") is UNPARSED
    text = {"template": [{"unknown": "runtime-built"}, {"const": " LIMIT 1"}]}
    assert [(e, k) for e, k, *_ in got(run(q(text, callee)))] == [(e, None) for e in edges]


def test_a_readable_text_that_is_no_query_gives_nothing():
    assert got(run(q("div.panel"))) == []


def test_a_hole_the_parser_reads_as_a_value_names_nothing():
    """`"RETURN " + x`: a query clause with no entity, the hole in a value position (`ccg.embedded.parse` answers `()`)."""
    assert got(run(q({"concat": [{"const": "RETURN "}, {"unknown": "point-derived"}]}))) == []


@pytest.mark.parametrize("path", ["svc/a.ts", "scripts/a.sh"])
def test_the_pack_reads_python_files_only(path):
    assert got(run(records(call("c1", "s", "query"), vs("c1", "a0", "MATCH (a:Anvil) RETURN a"), path=path))) == []


def test_an_embedded_declaration_keeps_its_scope():
    pack = copy.deepcopy(PACK)
    for d in pack["embedded"]:
        d["scope"] = {"path": {"glob": "other/**"}}
    assert got(run(q("MATCH (a:Anvil) RETURN a"), pack)) == []


# -- role lifting of the query argument -------------------------------------------------------------------------------------------

def helper(*caller_values, inner=UNKNOWN_EL, weak=False, extra=()):
    """`run(text)` calls `.query(text)`; `top` calls `run(..)` with each of `caller_values` (one call each)."""
    recs = records(sym("run", "run", fid="f1", path="svc/a.py"), sym("top", "top", fid="f1", path="svc/a.py"),
                   param("p0", "run", 0, "text"), call("c1", "run", "query"), vs("c1", "a0", inner),
                   data("c1", "p0", "a0", "p0", status="possible" if weak else "confirmed",
                        reason="field-truncated" if weak else "intra-flow"), *extra)
    for i, v in enumerate(caller_values):
        cid = f"t{i}"
        recs.append(call(cid, "top", "run", resolution="resolved", targets=["run"]))
        if v is not None:
            recs.append(vs(cid, "a0", v))
    return recs


def test_a_pass_through_helper_lists_its_caller_confirmed_and_not_itself():
    recs = helper({"ref": "svc/a.py::LIST"}, extra=[constant("svc/a.py::LIST", "MATCH (w:Widget) RETURN w")])
    (f,) = run(recs).accesses
    assert (f["edge"], f["key"], f["status"], f["reason"], f["siteId"], f["qname"]) == (
        "READS", "label:Widget", "confirmed", "lifted-role", "t0", "svc/a.py::top")


def test_a_caller_with_an_unreadable_query_is_listed_instead_of_the_helper():
    assert {(k, s) for _, k, _, _, s in got(run(helper(UNKNOWN_EL)))} == {(None, "t0")}


def test_a_weak_flow_makes_the_lifted_fact_possible():
    assert got(run(helper("MATCH (w:Widget) RETURN w", weak=True))) == [("READS", "label:Widget", "possible", "runtime-built", "t0")]


def test_a_caller_that_passes_no_query_leaves_the_helper_unresolved():
    """The helper builds its text from the parameter, so the parameter is no query: the site must not disappear."""
    assert {(k, s) for _, k, _, _, s in got(run(helper("Dowel")))} == {(None, "c1")}


def test_a_helper_with_its_own_query_text_is_the_site_whatever_flows_into_it():
    text = {"concat": [{"const": "MATCH (a:Anvil) "}, {"unknown": "point-derived"}]}
    found = got(run(helper("MATCH (w:Widget) RETURN w", inner=text)))
    assert ("READS", "label:Anvil", "confirmed", "key-match", "c1") in found
    assert {s for *_, s in found} == {"c1"}


def test_a_branch_of_the_chain_that_nobody_calls_keeps_the_site_beside_the_caller_that_passes_a_query():
    recs = helper("MATCH (w:Widget) RETURN w")
    recs += [sym("mid", "mid", fid="f1", path="svc/a.py"), param("m0", "mid", 0, "t"),
             call("m1", "mid", "run", resolution="resolved", targets=["run"]), vs("m1", "a0", UNKNOWN_EL), data("m1", "m0", "a0", "p0")]
    assert {(k, s) for _, k, _, _, s in got(run(recs))} == {("label:Widget", "t0"), (None, "c1")}


def test_a_value_that_may_also_come_from_a_call_keeps_the_site_beside_the_callers():
    """`query(text or build())`: the callers' queries are credited, and what `build` returns is not accounted for."""
    recs = helper("MATCH (w:Widget) RETURN w", extra=[call("k1", "run", "build"), data("c1", "k1", "a0", "r")])
    assert {(k, s) for _, k, _, _, s in got(run(recs))} == {("label:Widget", "t0"), (None, "c1")}


# -- rows -------------------------------------------------------------------------------------------------------------------------

def access(edge, key, site=AR.SITE_A, status="confirmed", reason="key-match", kind="data_entity"):
    return {"packId": "graph-clients", "ruleId": "embedded", "anchorId": AR.CALLER, "qname": "a.py::f", "path": "a.py",
            "siteId": site, "line": 1, "edge": edge, "kind": kind, "key": key, "status": status, "reason": reason}


def build(tmp_path, *accesses):
    return AR.build(tmp_path, facts=PackFacts([], [], [], [], [], [], [], list(accesses)))


def data_point(rows, key):
    cid = ids.contract_point_id("data_entity", key)
    (node,) = [n for n in rows.nodes["ContractPoint"] if n["cpId"] == cid]
    assert (node["kind"], node["keyNorm"]) == ("data_entity", key)
    return cid


@pytest.mark.parametrize("edge", ["READS", "WRITES"])
def test_an_access_is_an_edge_from_its_call_site_to_the_data_point(tmp_path, edge):
    rows = build(tmp_path, access(edge, "label:Widget"))
    assert AR.edges(rows, "CallSite", edge, "ContractPoint") == [
        {"s": AR.SITE_A, "t": data_point(rows, "label:Widget"), "p": {"status": "confirmed", "reason": "key-match"}}]


def test_a_keyless_data_access_is_on_data_unresolved(tmp_path):
    rows = build(tmp_path, access("READS", None, status="possible", reason="runtime-built"))
    (edge,) = AR.edges(rows, "CallSite", "READS", "ContractPoint")
    assert edge["t"] == data_point(rows, "data:unresolved") and edge["p"] == {"status": "possible", "reason": "runtime-built"}


def test_an_environment_read_with_no_name_is_on_env_unresolved(tmp_path):
    rows = build(tmp_path, access("READS", None, status="possible", reason="runtime-built", kind="env_var"))
    (edge,) = AR.edges(rows, "CallSite", "READS", "ContractPoint")
    (node,) = [n for n in rows.nodes["ContractPoint"] if n["cpId"] == edge["t"]]
    assert (node["kind"], node["keyNorm"]) == ("env_var", "env:unresolved")


def test_a_definition_in_a_query_is_a_schema_entry_of_its_file_never_an_edge_from_the_site(tmp_path):
    weak = access("DEFINES", "table:orders", status="possible", reason="runtime-built")
    rows = build(tmp_path, weak, access("DEFINES", "table:orders"), access("DEFINES", "table:orders", site=AR.SITE_B))
    (edge,) = AR.edges(rows, "ContractPoint", "DEFINED_BY", "SchemaEntry")
    (entry,) = rows.nodes["SchemaEntry"]
    assert edge == {"s": data_point(rows, "table:orders"), "t": entry["entryId"],
                    "p": {"ord": 0, "status": "confirmed", "reason": "key-match"}}
    assert entry["entryId"] == ids.schema_entry_id(entry["repoId"], entry["path"], "table:orders")
    assert not AR.edges(rows, "CallSite", "READS", "ContractPoint") and not AR.edges(rows, "CallSite", "WRITES", "ContractPoint")


@pytest.mark.parametrize("order", [1, -1], ids=["weak-first", "weak-last"])
def test_two_accesses_of_one_name_at_one_site_keep_the_stronger(tmp_path, order):
    pair = [access("READS", "label:Widget", status="possible", reason="runtime-built"), access("READS", "label:Widget")]
    rows = build(tmp_path, *pair[::order])
    assert [r["p"]["status"] for r in AR.edges(rows, "CallSite", "READS", "ContractPoint")] == ["confirmed"]


def test_what_cannot_be_loaded_is_counted(tmp_path):
    rows = build(tmp_path, access("READS", "label:Widget", site="f" * 32), access("READS", None, kind="config_key"))
    assert {k: rows.dropped.get(k) for k in ("access-site-missing", "access-key-none")} == {
        "access-site-missing": 1, "access-key-none": 1}
    assert not AR.edges(rows, "CallSite", "READS", "ContractPoint")
