"""The removed contract points of a change (C-1001 P3 D1): a pure function of a preview's two sides' rows.

``docs/plans/connected-code-graph-p3.md`` §3.4. A contract point is **removed** when ``base`` has a provider, writer or definer of it, ``head`` has none, and
``head`` still has a consumer or reader of it. A repointed endpoint is its old key removed (there is no ``changed`` kind). The kinds are the four P3 reviews:
``http`` (an endpoint), ``mcp_tool``, ``data_entity`` (a label, relationship or table) and ``env_var`` (an environment key).

The result is two row sets for the head overlay graph only (``ccg.assemble.rows.DELTA_LABELS``, ``DELTA_EDGE_GROUPS``): a ``RemovedPoint {removedId, kind, key,
dynamicOnly}`` node per removed point and one ``(RemovedPoint)-[:WAS_CONSUMED_BY {access, status, reason, unresolved?}]->(CallSite)`` edge per (point, site,
access). ``dynamicOnly`` is true when every consumer left in ``head`` is a dynamic reader, so a review can show such a removal apart from a confirmed break.
The edge is named for the old consumers but lists **every** consumer in ``head``, including one first added in ``head``. A site that reads the removed key
directly and also the unresolved point gets the one direct edge (its stored status, no ``unresolved`` flag). For a data point
(label, table or environment key) the readers of its kind's unresolved point (``data:unresolved``, ``env:unresolved``) are among the consumers, ``possible``
and ``unresolved`` (a query or a variable name that could not be read may name the removed key). Fan-out: the dynamic readers are copied onto **every** removed point of
their kind, so N removed data or env points with R dynamic readers write up to N x R edges. A point that had no provider in ``base`` is a pre-existing
dangling consumer, not a removal, and is not listed.

``ccg.assemble.*`` never imports this module: a live load has no delta rows, and :func:`ccg.store.loader.load` refuses them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ccg import ids
from ccg.assemble.rows import DELTA_EDGE_GROUPS, DELTA_LABELS, GraphRows

LABEL = "RemovedPoint"
GROUP = DELTA_EDGE_GROUPS[0]
#: The contract kinds a review reports (P3 narrows AC-13's five to these four).
DELTA_KINDS = ("http", "mcp_tool", "data_entity", "env_var")
#: kind -> its one unresolved point (the same table as ``ccg.engine.bfs.UNRESOLVED``; ``ccg.assemble.rows._UNRESOLVED_POINT``).
UNRESOLVED_KEY = {"data_entity": "data:unresolved", "env_var": "env:unresolved"}
UNRESOLVED_STATUS, UNRESOLVED_REASON = "possible", "runtime-built"

#: The edge groups a provider, writer or definer holds on a point, by the end that is the point.
_PROVIDER_GROUPS = (("Symbol", "PROVIDES", "ContractPoint", "t"), ("CallSite", "WRITES", "ContractPoint", "t"), ("ConfigEntry", "WRITES", "ContractPoint", "t"),
                    ("ContractPoint", "DEFINED_BY", "SchemaEntry", "s"))
#: The edge groups a consumer or reader holds: ``CONSUMES`` (endpoint, tool) and ``READS`` (data, environment).
_CONSUMER_GROUPS = (("CallSite", "CONSUMES", "ContractPoint"), ("CallSite", "READS", "ContractPoint"))


@dataclass
class Delta:
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)


def _provided(rows: GraphRows) -> set[str]:
    out: set[str] = set()
    for src, etype, dst, end in _PROVIDER_GROUPS:
        out.update(r[end] for r in rows.edges.get((src, etype, dst), ()))
    return out


def _consumers(rows: GraphRows) -> dict[str, list[tuple[str, str, dict]]]:
    """cpId -> ``(site id, access, props)`` of every consumer or reader edge, sorted."""
    out: dict[str, list[tuple[str, str, dict]]] = {}
    for src, etype, dst in _CONSUMER_GROUPS:
        for r in rows.edges.get((src, etype, dst), ()):
            out.setdefault(r["t"], []).append((r["s"], etype, r.get("p") or {}))
    for hits in out.values():
        hits.sort(key=lambda h: (h[0], h[1]))
    return out


def removed_id(kind: str, key: str) -> str:
    return ids.tuple_id(["removed", kind, key])


def compute(base: GraphRows, head: GraphRows) -> Delta:
    """The removed points of ``base`` -> ``head`` with their old consumers; sorted by id, so the result does not depend on row order."""
    points = {n["cpId"]: n for n in base.nodes.get("ContractPoint", ())}
    gone = _provided(base) - _provided(head)
    consumers = _consumers(head)
    unresolved_cp = {n["kind"]: n["cpId"] for n in head.nodes.get("ContractPoint", ()) if n.get("key") == UNRESOLVED_KEY.get(n.get("kind"))}
    out = Delta()
    for cp_id in sorted(gone):
        point = points.get(cp_id)
        if point is None or point["kind"] not in DELTA_KINDS or point["key"] == UNRESOLVED_KEY.get(point["kind"]):
            continue
        kind, key = point["kind"], point["key"]
        direct = consumers.get(cp_id, [])
        dynamic = consumers.get(unresolved_cp.get(kind, ""), []) if kind in UNRESOLVED_KEY else []
        if not direct and not dynamic:
            continue
        rid = removed_id(kind, key)
        out.nodes.append({"removedId": rid, "kind": kind, "key": key, "dynamicOnly": not direct})
        for site, access, props in direct:
            out.edges.append({"s": rid, "t": site, "p": {"access": access, **{k: props[k] for k in ("status", "reason") if k in props}}})
        direct_pairs = {(site, access) for site, access, _ in direct}
        for site, access, _ in dynamic:
            if (site, access) in direct_pairs:                       # one edge per (point, site, access): the direct one stands
                continue
            out.edges.append({"s": rid, "t": site, "p": {"access": access, "status": UNRESOLVED_STATUS, "reason": UNRESOLVED_REASON, "unresolved": True}})
    out.nodes.sort(key=lambda n: n["removedId"])
    out.edges.sort(key=lambda e: (e["s"], e["t"], e["p"]["access"]))
    return out


def attach(head: GraphRows, base: GraphRows) -> Delta:
    """Write the delta of ``base`` -> ``head`` into ``head``'s rows, replacing any delta rows already there; a change that removes nothing leaves no
    delta label and no delta group. ``base`` is not touched."""
    for label in DELTA_LABELS:
        head.nodes.pop(label, None)
    for group in DELTA_EDGE_GROUPS:
        head.edges.pop(group, None)
    d = compute(base, head)
    if d.nodes:
        head.nodes[LABEL] = d.nodes
        head.edges[GROUP] = d.edges
    return d


__all__ = ["DELTA_KINDS", "Delta", "attach", "compute", "removed_id"]
