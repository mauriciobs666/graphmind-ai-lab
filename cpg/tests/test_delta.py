"""D1: ``ccg.delta`` is a pure function of a preview's two sides' rows. A contract point that has a provider, writer or definer in ``base`` and none in
``head`` while consumers or readers are left in ``head`` becomes a ``RemovedPoint`` with one ``WAS_CONSUMED_BY`` edge per old consumer.
``docs/plans/connected-code-graph-p3.md`` §3.4 and row D1 of §4.4. Rows are written by hand here; the expected values are not read from ``ccg.delta``."""
from __future__ import annotations

import pytest

from ccg import delta, ids
from ccg.assemble.rows import GraphRows

KINDS = {"http": "POST /orders", "mcp_tool": "lookup", "data_entity": "label:Order", "env_var": "env:DB_URL"}
#: how the point is provided in base: the edge a provider, writer or definer holds
PROVIDER = {"http": ("Symbol", "PROVIDES"), "mcp_tool": ("Symbol", "PROVIDES"), "data_entity": ("CallSite", "WRITES"), "env_var": ("ConfigEntry", "WRITES")}
GROUP = ("RemovedPoint", "WAS_CONSUMED_BY", "CallSite")


def cp(kind, key):
    return ids.contract_point_id(kind, key)


def rows_with(points=(), providers=(), consumers=(), callsites=("site-a",)):
    """``points``: (kind, key); ``providers``: (kind, key, src label, src id, edge); ``consumers``: (kind, key, site id, edge, status, reason)."""
    r = GraphRows()
    r.nodes["ContractPoint"] = [{"cpId": cp(k, key), "kind": k, "key": key, "keyNorm": key} for k, key in points]
    r.nodes["CallSite"] = [{"callSiteId": s} for s in callsites]
    for kind, key, label, src, edge in providers:
        r.edges.setdefault((label, edge, "ContractPoint"), []).append({"s": src, "t": cp(kind, key), "p": {"status": "confirmed", "reason": "key-match"}})
    for kind, key, site, edge, status, reason in consumers:
        r.edges.setdefault(("CallSite", edge, "ContractPoint"), []).append({"s": site, "t": cp(kind, key), "p": {"status": status, "reason": reason}})
    return r


def consumed(kind, key, site="site-a", status="confirmed", reason="key-match"):
    return (kind, key, site, "CONSUMES" if kind in ("http", "mcp_tool") else "READS", status, reason)


def provided(kind, key):
    label, edge = PROVIDER[kind]
    return (kind, key, label, f"{label}-{kind}", edge)


def planted(kind, *, head_providers=False):
    key = KINDS[kind]
    base = rows_with([(kind, key)], [provided(kind, key)], [consumed(kind, key)])
    head = rows_with([(kind, key)], [provided(kind, key)] if head_providers else [], [consumed(kind, key)])
    return base, head


def removed_ids(d):
    return {n["removedId"] for n in d.nodes}


# --------------------------------------------------------------------------------------------- one removed point of each kind

@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_removed_point_of_each_kind_lists_its_old_consumer(kind):
    base, head = planted(kind)
    d = delta.compute(base, head)
    rid = ids.tuple_id(["removed", kind, KINDS[kind]])
    assert d.nodes == [{"removedId": rid, "kind": kind, "key": KINDS[kind], "dynamicOnly": False}]
    assert d.edges == [{"s": rid, "t": "site-a", "p": {"access": consumed(kind, KINDS[kind])[3], "status": "confirmed", "reason": "key-match"}}]


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_point_that_keeps_a_provider_is_not_removed(kind):
    base, head = planted(kind, head_providers=True)
    d = delta.compute(base, head)
    assert d.nodes == [] and d.edges == []


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_consumer_of_a_key_dangling_in_base_is_not_a_removed_point(kind):
    key = KINDS[kind]
    base = rows_with([(kind, key)], [], [consumed(kind, key)])                  # the pre-existing issue: no provider in base either
    head = rows_with([(kind, key)], [], [consumed(kind, key)])
    assert delta.compute(base, head).nodes == []


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_removed_point_with_no_consumer_left_in_head_is_not_listed(kind):
    key = KINDS[kind]
    base = rows_with([(kind, key)], [provided(kind, key)], [consumed(kind, key)])
    head = rows_with()
    assert delta.compute(base, head).nodes == []


def test_a_kind_outside_the_four_is_not_a_delta_kind():
    base = rows_with([("topic", "orders")], [("topic", "orders", "Symbol", "s", "PROVIDES")], [("topic", "orders", "site-a", "CONSUMES", "confirmed", "key-match")])
    head = rows_with([("topic", "orders")], [], [("topic", "orders", "site-a", "CONSUMES", "confirmed", "key-match")])
    assert delta.compute(base, head).nodes == []


# --------------------------------------------------------------------------------------------- provider shapes of a data point

def test_a_definer_alone_makes_a_label_provided_in_base():
    key = "table:orders"
    base = rows_with([("data_entity", key)], [], [consumed("data_entity", key)])
    base.edges[("ContractPoint", "DEFINED_BY", "SchemaEntry")] = [{"s": cp("data_entity", key), "t": "schema-1", "p": {"ord": 0}}]
    head = rows_with([("data_entity", key)], [], [consumed("data_entity", key)])
    assert removed_ids(delta.compute(base, head)) == {ids.tuple_id(["removed", "data_entity", key])}


def test_a_definer_that_stays_in_head_keeps_the_point():
    key = "table:orders"
    base = rows_with([("data_entity", key)], [provided("data_entity", key)], [consumed("data_entity", key)])
    head = rows_with([("data_entity", key)], [], [consumed("data_entity", key)])
    head.edges[("ContractPoint", "DEFINED_BY", "SchemaEntry")] = [{"s": cp("data_entity", key), "t": "schema-1"}]
    assert delta.compute(base, head).nodes == []


def test_a_table_whose_only_definer_is_removed_while_a_writer_and_a_reader_remain_is_not_removed():
    """O-1 (decided, not a gap): the point is provided by its writers as well as its definers (plan 3.4), so losing the ``CREATE TABLE`` alone is no removed point. A definer
    removal reports as a broken contract only with the writers gone too: a table is also created by a migration or an ORM that no pack reads, so "no definer in head" is the common state
    of a healthy table and would be a false break on every schema edit."""
    key = "table:orders"
    writer = ("data_entity", key, "CallSite", "w1", "WRITES")
    base = rows_with([("data_entity", key)], [writer], [consumed("data_entity", key)], callsites=("site-a", "w1"))
    base.edges[("ContractPoint", "DEFINED_BY", "SchemaEntry")] = [{"s": cp("data_entity", key), "t": "schema-1", "p": {"ord": 0}}]
    head = rows_with([("data_entity", key)], [writer], [consumed("data_entity", key)], callsites=("site-a", "w1"))          # the definer is gone, the writer and the reader stay
    assert delta.compute(base, head).nodes == []
    gone_too = rows_with([("data_entity", key)], [], [consumed("data_entity", key)], callsites=("site-a", "w1"))               # control: the writer goes as well
    assert removed_ids(delta.compute(base, gone_too)) == {ids.tuple_id(["removed", "data_entity", key])}


def test_a_writing_call_site_is_a_provider_not_a_consumer():
    key = "label:Order"
    base = rows_with([("data_entity", key)], [provided("data_entity", key)], [])
    head = rows_with([("data_entity", key)], [], [], callsites=("site-a", "writer"))
    head.edges[("CallSite", "WRITES", "ContractPoint")] = [{"s": "writer", "t": cp("data_entity", key)}]
    assert delta.compute(base, head).nodes == []          # still written in head, and nothing reads it


# --------------------------------------------------------------------------------------------- the dynamic reader

@pytest.mark.parametrize(("kind", "unresolved"), [("data_entity", "data:unresolved"), ("env_var", "env:unresolved")])
def test_a_dynamic_reader_of_a_removed_point_is_among_its_consumers_as_possible(kind, unresolved):
    key = KINDS[kind]
    base = rows_with([(kind, key)], [provided(kind, key)], [consumed(kind, key, "site-a")], callsites=("site-a", "dyn"))
    head = rows_with([(kind, key), (kind, unresolved)], [], [consumed(kind, key, "site-a"), (kind, unresolved, "dyn", "READS", "possible", "runtime-built")],
                     callsites=("site-a", "dyn"))
    d = delta.compute(base, head)
    got = {e["t"]: e["p"] for e in d.edges}
    assert got["site-a"] == {"access": "READS", "status": "confirmed", "reason": "key-match"}
    assert got["dyn"] == {"access": "READS", "status": "possible", "reason": "runtime-built", "unresolved": True}
    assert len(d.edges) == 2


def test_a_dynamic_reader_of_the_unresolved_point_is_listed_possible_whatever_its_stored_status():
    key = KINDS["data_entity"]
    base = rows_with([("data_entity", key)], [provided("data_entity", key)], [], callsites=("dyn",))
    head = rows_with([("data_entity", "data:unresolved")], [], [("data_entity", "data:unresolved", "dyn", "READS", "confirmed", "other")], callsites=("dyn",))
    (edge,) = delta.compute(base, head).edges
    assert edge["p"]["status"] == "possible" and edge["p"]["unresolved"] is True


def test_the_unresolved_points_are_never_removed_points():
    base = rows_with([("data_entity", "data:unresolved")], [("data_entity", "data:unresolved", "CallSite", "site-a", "WRITES")],
                     [("data_entity", "data:unresolved", "dyn", "READS", "possible", "runtime-built")], callsites=("site-a", "dyn"))
    head = rows_with([("data_entity", "data:unresolved")], [], [("data_entity", "data:unresolved", "dyn", "READS", "possible", "runtime-built")], callsites=("dyn",))
    assert delta.compute(base, head).nodes == []


def test_an_http_point_takes_no_dynamic_reader():
    base, head = planted("http")
    head.nodes["ContractPoint"].append({"cpId": cp("data_entity", "data:unresolved"), "kind": "data_entity", "key": "data:unresolved", "keyNorm": "data:unresolved"})
    head.edges[("CallSite", "READS", "ContractPoint")] = [{"s": "site-a", "t": cp("data_entity", "data:unresolved"), "p": {"status": "possible", "reason": "runtime-built"}}]
    d = delta.compute(base, head)
    assert [e["p"]["access"] for e in d.edges] == ["CONSUMES"]


# --------------------------------------------------------------------------------------------- shape of the output

def test_the_output_is_sorted_and_independent_of_row_order():
    base = rows_with([(k, v) for k, v in KINDS.items()], [provided(k, v) for k, v in KINDS.items()], [consumed(k, v) for k, v in KINDS.items()])
    head = rows_with([(k, v) for k, v in KINDS.items()], [], [consumed(k, v) for k, v in KINDS.items()])
    d = delta.compute(base, head)
    assert [n["removedId"] for n in d.nodes] == sorted(n["removedId"] for n in d.nodes) and len(d.nodes) == 4
    for g in head.edges.values():
        g.reverse()
    assert delta.compute(base, head) == d


def test_a_site_that_reads_and_consumes_in_one_row_set_gets_one_edge_per_access():
    key = "label:Order"
    base = rows_with([("data_entity", key)], [provided("data_entity", key)], [])
    head = rows_with([("data_entity", key)], [], [consumed("data_entity", key)])
    head.edges[("CallSite", "CONSUMES", "ContractPoint")] = [{"s": "site-a", "t": cp("data_entity", key)}]     # a row without props
    d = delta.compute(base, head)
    assert sorted(e["p"]["access"] for e in d.edges) == ["CONSUMES", "READS"]


# --------------------------------------------------------------------------------------------- attach

def test_attach_writes_the_nodes_and_the_edge_group_into_the_head_rows_only():
    base, head = planted("env_var")
    before = (dict(base.nodes), dict(base.edges))
    delta.attach(head, base)
    assert len(head.nodes["RemovedPoint"]) == 1 and len(head.edges[GROUP]) == 1
    assert "RemovedPoint" not in base.nodes and GROUP not in base.edges and (dict(base.nodes), dict(base.edges)) == before


def test_attach_of_a_change_that_removes_nothing_adds_no_label_and_no_group():
    base, head = planted("http", head_providers=True)
    delta.attach(head, base)
    assert "RemovedPoint" not in head.nodes and GROUP not in head.edges


def test_attach_twice_does_not_double_the_rows_and_ignores_the_delta_it_wrote():
    base, head = planted("mcp_tool")
    delta.attach(head, base)
    delta.attach(head, base)
    assert len(head.nodes["RemovedPoint"]) == 1 and len(head.edges[GROUP]) == 1


def test_a_removed_point_that_ceases_to_be_removed_leaves_no_stale_rows_on_reattach():
    base, head = planted("mcp_tool")
    delta.attach(head, base)
    head.edges[("Symbol", "PROVIDES", "ContractPoint")] = [{"s": "s", "t": cp("mcp_tool", KINDS["mcp_tool"])}]
    delta.attach(head, base)
    assert "RemovedPoint" not in head.nodes and GROUP not in head.edges


@pytest.mark.parametrize("kind", ["http", "mcp_tool"])
def test_a_provider_that_moves_to_another_symbol_keeps_the_point(kind):
    """The contract point is keyed by (kind, key) only: a handler renamed or moved is the same point, not a removal and not a ``changed`` kind."""
    key = KINDS[kind]
    base = rows_with([(kind, key)], [(kind, key, "Symbol", "old-handler", "PROVIDES")], [consumed(kind, key)])
    head = rows_with([(kind, key)], [(kind, key, "Symbol", "new-handler", "PROVIDES")], [consumed(kind, key)])
    assert delta.compute(base, head).nodes == []


# --------------------------------------------------------------------------------------------- dynamicOnly, one edge per site, the groups read

def _with_dynamic(kind, direct_sites):
    """base provides ``kind``'s point; head reads it directly from ``direct_sites`` and through the unresolved point from ``dyn``."""
    key, unresolved = KINDS[kind], {"data_entity": "data:unresolved", "env_var": "env:unresolved"}[kind]
    base = rows_with([(kind, key)], [provided(kind, key)], [], callsites=("dyn", "site-a"))
    head = rows_with([(kind, key), (kind, unresolved)], [], [consumed(kind, key, s) for s in direct_sites]
                     + [(kind, unresolved, "dyn", "READS", "possible", "runtime-built")], callsites=("dyn", "site-a"))
    return base, head


@pytest.mark.parametrize("kind", ["data_entity", "env_var"])
def test_a_removed_point_with_only_dynamic_readers_is_flagged_dynamic_only(kind):
    (node,) = delta.compute(*_with_dynamic(kind, ())).nodes
    assert node["dynamicOnly"] is True


@pytest.mark.parametrize("kind", ["data_entity", "env_var"])
def test_a_removed_point_with_a_direct_consumer_is_not_dynamic_only_even_with_dynamic_readers(kind):
    (node,) = delta.compute(*_with_dynamic(kind, ("site-a",))).nodes
    assert node["dynamicOnly"] is False


@pytest.mark.parametrize("kind", ["http", "mcp_tool"])
def test_a_point_that_takes_no_dynamic_reader_is_never_dynamic_only(kind):
    (node,) = delta.compute(*planted(kind)).nodes
    assert node["dynamicOnly"] is False


@pytest.mark.parametrize(("kind", "unresolved"), [("data_entity", "data:unresolved"), ("env_var", "env:unresolved")])
def test_a_site_that_reads_the_key_and_the_unresolved_point_gets_one_edge_the_direct_one(kind, unresolved):
    key = KINDS[kind]
    base = rows_with([(kind, key)], [provided(kind, key)], [], callsites=("both", "dyn"))
    head = rows_with([(kind, key), (kind, unresolved)], [], [consumed(kind, key, "both"), (kind, unresolved, "both", "READS", "possible", "runtime-built"),
                                                           (kind, unresolved, "dyn", "READS", "possible", "runtime-built")], callsites=("both", "dyn"))
    d = delta.compute(base, head)
    got = {(e["t"], e["p"]["access"]): e["p"] for e in d.edges}
    assert len(d.edges) == 2
    assert got[("both", "READS")] == {"access": "READS", "status": "confirmed", "reason": "key-match"}        # direct: stored status, no unresolved flag
    assert got[("dyn", "READS")]["unresolved"] is True


def test_the_edge_groups_delta_reads_are_assembler_groups_with_the_endpoints_it_expects():
    """A rename or a re-sided edge in ``rows.py`` must fail here, not pass silently over hand-built rows."""
    from ccg.assemble.rows import EDGE_GROUPS
    assert set(delta._PROVIDER_GROUPS) >= {("Symbol", "PROVIDES", "ContractPoint", "t"), ("CallSite", "WRITES", "ContractPoint", "t"),
                                           ("ConfigEntry", "WRITES", "ContractPoint", "t"), ("ContractPoint", "DEFINED_BY", "SchemaEntry", "s")}
    assert set(delta._CONSUMER_GROUPS) == {("CallSite", "CONSUMES", "ContractPoint"), ("CallSite", "READS", "ContractPoint")}
    for src, etype, dst, end in delta._PROVIDER_GROUPS:
        assert (src, etype, dst) in EDGE_GROUPS and (src if end == "s" else dst) in ("ContractPoint", "Symbol", "CallSite", "ConfigEntry")
        assert (src if end == "s" else dst) == "ContractPoint"                       # the point is the end the group names
    for group in delta._CONSUMER_GROUPS:
        assert group in EDGE_GROUPS


def test_the_collapse_is_per_access_a_direct_reads_and_a_dynamic_consumes_of_one_site_both_stay():
    kind, key, unresolved = "data_entity", KINDS["data_entity"], "data:unresolved"
    base = rows_with([(kind, key)], [provided(kind, key)], [], callsites=("both",))
    head = rows_with([(kind, key), (kind, unresolved)], [], [consumed(kind, key, "both"),
                                                           (kind, unresolved, "both", "CONSUMES", "possible", "runtime-built")], callsites=("both",))
    d = delta.compute(base, head)
    assert sorted((e["t"], e["p"]["access"], e["p"].get("unresolved")) for e in d.edges) == [("both", "CONSUMES", True), ("both", "READS", None)]
