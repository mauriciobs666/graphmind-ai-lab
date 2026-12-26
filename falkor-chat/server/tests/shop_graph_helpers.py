"""Fixtures and a staged connection for the storefront's cart, catalogue and order tests
(cyber-storefront U3, `docs/plans/cyber-storefront.md` §5.2 AC-4).

`StagedConnection` runs a step *exactly* before or after a chosen database call of the code
under test. That is how these tests put a concurrent writer between two calls, or lose an
answer after the write was saved: calling two methods one after the other proves neither.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from falkorchat import db
from falkorchat.config import CallContext
from falkorchat.repository import Repository
from falkorchat.services import Services

WS = "test"
AGENT = "assistant"

#: `(productId, name, category, price, badge, featuredRank, relatedIds)`. Own data, never the
#: seed scripts': the prices are chosen for the amounts the tests write out.
PRODUCTS = [
    ("pebble-mouse", "Pebble Mouse", "Peripherals", 19.99, "bestseller", 2,
     ["slate-keyboard", "dome-camera", "coil-cable"]),
    ("slate-keyboard", "Slate Keyboard", "Peripherals", 69.33, None, None,
     ["pebble-mouse", "coil-cable", "dome-camera"]),
    ("dome-camera", "Dome Camera", "Cameras", 63.19, "new", 1,
     ["pebble-mouse", "slate-keyboard", "coil-cable"]),
    ("coil-cable", "Coil Cable", "Cables", 4.35, "new", None,
     ["pebble-mouse", "slate-keyboard", "dome-camera"]),
]

LOCALES = ("en", "pt-BR", "es")


def seed_products(conn, *, texts: bool = True) -> None:
    """The four products above in the throwaway reference graph, each with one text per
    locale. Every text field names its product and locale, so a row that mixes either shows.
    """
    rows = [
        {
            "productId": pid, "name": name, "nameNormalized": name.lower(),
            "category": category, "categoryNormalized": category.lower(), "price": price,
            "badge": badge, "featuredRank": rank, "relatedIds": related,
            "texts": [
                {
                    "productTextId": f"{pid}:{locale}", "locale": locale,
                    "categoryLabel": f"label {pid} {locale}",
                    "tagline": f"tagline {pid} {locale}",
                    "description": f"description {pid} {locale}",
                    "specs": f'[{{"label": "spec {locale}", "value": "{pid}"}}]',
                    "imageAlt": f"alt {pid} {locale}",
                }
                for locale in LOCALES
            ] if texts else [],
        }
        for pid, name, category, price, badge, rank, related in PRODUCTS
    ]
    graph = db.reference_graph(conn)
    graph.query(
        "UNWIND $rows AS row "
        "CREATE (p:Product {productId: row.productId, name: row.name, "
        "  nameNormalized: row.nameNormalized, category: row.category, "
        "  categoryNormalized: row.categoryNormalized, price: row.price}) "
        "SET p.badge = row.badge, p.featuredRank = row.featuredRank, "
        "    p.relatedIds = row.relatedIds "
        "WITH p, row UNWIND row.texts AS tx "
        "CREATE (p)-[:HAS_TEXT]->(:ProductText {productTextId: tx.productTextId, "
        "  productId: row.productId, locale: tx.locale, categoryLabel: tx.categoryLabel, "
        "  tagline: tx.tagline, description: tx.description, specs: tx.specs, "
        "  imageAlt: tx.imageAlt})",
        {"rows": rows},
    )


def set_price(conn, product_id: str, price: float) -> None:
    db.reference_graph(conn).query(
        "MATCH (p:Product {productId: $pid}) SET p.price = $price",
        {"pid": product_id, "price": price},
    )


def join_visitor(repo: Repository, visitor: str, *, thread: str | None = None) -> CallContext:
    """A shop visitor with a conversation (`<visitor>-t1` unless named), as a join makes one."""
    repo.ensure_agent(WS, agent_id=AGENT, name="Demo agent", created_at=90)
    repo.ensure_participant(
        WS, participant_id=visitor, display_name=visitor.title(), token_hash=f"hash-{visitor}",
        language="en", channel_id=f"{visitor}-ch", thread_id=thread or f"{visitor}-t1",
        thread_title="Shop", agent_id=AGENT, now=100,
    )
    return CallContext(ws=WS, actor=visitor)


def raw(conn, cypher: str, params: dict | None = None) -> list[list[Any]]:
    """Fixture construction and inspection in `ws:test`, never app Cypher."""
    return db.workspace_graph(conn, WS).query(cypher, params or {}).result_set


def graph_image(conn) -> tuple:
    """Everything in `ws:test`, comparable: "wrote nothing" means this is unchanged."""
    nodes = raw(conn, "MATCH (n) RETURN labels(n), properties(n)")
    edges = raw(
        conn, "MATCH (a)-[r]->(b) RETURN type(r), properties(a), properties(b), properties(r)"
    )
    return sorted(map(repr, nodes)), sorted(map(repr, edges))


def cart_lines(conn, visitor: str) -> dict[str, int]:
    rows = raw(
        conn, "MATCH (:Cart {customerId: $v})-[:HAS_ITEM]->(i:CartItem) "
              "RETURN i.productId, i.quantity", {"v": visitor},
    )
    assert len({pid for pid, _ in rows}) == len(rows), rows  # one line per product
    return dict(rows)


def cart_leftovers(conn) -> int:
    """How many customer, cart and cart-line nodes exist at all."""
    return raw(conn, "MATCH (n) WHERE n:Customer OR n:Cart OR n:CartItem RETURN count(n)")[0][0]


class StagedConnection:
    """A connection that records every call and runs a step around a chosen one.

    A call is named by its kind and its number, from 1, among calls of that kind:
    `"read"` and `"write"` in the workspace graph, `"catalog"` in the reference graph.
    A step that raises stands for the failure at that point: `after("write", 1, …)` is a
    write that was saved and whose answer was lost.
    """

    def __init__(self, conn) -> None:
        self._conn = conn
        self._steps: dict[tuple[str, str, int], Callable[[], Any]] = {}
        self._seen: dict[str, int] = {}
        self.ran: list[tuple[str, str, int]] = []
        #: `(graph name, kind, cypher, params)`, exactly as sent.
        self.sent: list[tuple[str, str, str, dict]] = []

    def before(self, kind: str, number: int, step: Callable[[], Any]) -> StagedConnection:
        self._steps[("before", kind, number)] = step
        return self

    def after(self, kind: str, number: int, step: Callable[[], Any]) -> StagedConnection:
        self._steps[("after", kind, number)] = step
        return self

    def assert_all_steps_ran(self) -> None:
        assert sorted(self.ran) == sorted(self._steps), (
            f"staged {sorted(self._steps)}, ran {self.ran}"
        )

    def writes(self) -> list[str]:
        return [cypher for _graph, kind, cypher, _params in self.sent if kind == "write"]

    def select_graph(self, name: str) -> _StagedGraph:
        return _StagedGraph(self, self._conn.select_graph(name), name)

    def _call(self, name: str, method, is_write: bool, cypher: str, params, kwargs):
        if name == f"ws:{WS}":
            kind = "write" if is_write else "read"
        else:
            assert not is_write, "the shop never writes the reference graph"
            kind = "catalog"
        number = self._seen[kind] = self._seen.get(kind, 0) + 1
        self._run(("before", kind, number))
        self.sent.append((name, kind, cypher, params))
        result = method(cypher, params, **kwargs)
        self._run(("after", kind, number))
        return result

    def _run(self, point: tuple[str, str, int]) -> None:
        if point in self._steps:
            self.ran.append(point)
            self._steps[point]()


class _StagedGraph:
    def __init__(self, staged: StagedConnection, graph, name: str) -> None:
        self._staged, self._graph, self.name = staged, graph, name

    def query(self, cypher, params=None, **kwargs):
        return self._staged._call(
            self.name, self._graph.query, True, cypher, params, kwargs)

    def ro_query(self, cypher, params=None, **kwargs):
        return self._staged._call(
            self.name, self._graph.ro_query, False, cypher, params, kwargs)


def services_on(conn, *, now: int = 1000) -> Services:
    return Services(Repository(conn), clock=lambda: now)


def click(svc, ctx, op_id, op="add", quantity=1, *, product_id="pebble-mouse",
          thread_id="ada-t1"):
    return svc.click_cart(ctx, op_id=op_id, thread_id=thread_id, product_id=product_id,
                          op=op, quantity=quantity)


def raises(error: type[Exception]) -> Callable[[], None]:
    """A step for `StagedConnection`: the call fails here."""
    def step():
        raise error("staged")
    return step


def plan_of(conn, staged: StagedConnection, kind: str, number: int = 1) -> list[str]:
    """The engine's plan for the `number`-th call of `kind`, on the text the code sent."""
    name, _kind, cypher, params = [c for c in staged.sent if c[1] == kind][number - 1]
    return conn.select_graph(name).explain(cypher, params).plan


def assert_index_scans(plan, *anchors):
    for anchor in anchors:
        assert any(f"Node By Index Scan | {anchor}" in line for line in plan), (anchor, plan)
    assert not any("Label Scan" in line or "All Node Scan" in line for line in plan), plan
