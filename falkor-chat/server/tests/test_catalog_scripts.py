"""`seed_catalog.sh`, `verify_catalog.sh` and the `ProductText` part of `bootstrap_schema.sh`,
run for real against a reference graph of their own (never `reference` or `reference-test`).

The scripts run from a temporary copy of `scripts/`, so a test can edit `catalog.json`
without touching the real file.

A padded, empty or oversized id on a unique property can crash the whole database server
(`claude/graph-dba/falkordb-quirks.md`), so a test about such an id uses `seed_offline`,
which has no database to reach, and never `seed`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from falkorchat import db

GRAPH = "reference-catalog-scripts-test"

_REPO_ROOT = Path(__file__).resolve().parents[2]  # .../falkor-chat
_SCRIPTS = _REPO_ROOT / "scripts"
_ENV = {**os.environ, "FALKORCHAT_REFERENCE_GRAPH": GRAPH}

MOUSE = "wireless-mouse-pro"
HEADPHONES = "noise-cancelling-headphones-x3"
HUB = "smart-home-hub"

# Loaded by the seed's Python before the seed itself (as `sitecustomize`). The constraints
# are built too fast to catch one unfinished, so this reports them so for the first
# `polls` reads, and refuses a write during that time. Waiting takes no real time.
_PENDING_CONSTRAINTS = """
import time
import types
import falkordb

polls = {polls}
skipped = 0.0
monotonic, ro_query, query = time.monotonic, falkordb.Graph.ro_query, falkordb.Graph.query

def sleep(seconds):
    global skipped
    skipped += seconds

def pending_ro_query(self, q, *args, **kwargs):
    global polls
    result = ro_query(self, q, *args, **kwargs)
    if "db.constraints" in q and polls > 0:
        polls -= 1
        rows = [[label, "UNDER CONSTRUCTION"] for label, _ in result.result_set]
        return types.SimpleNamespace(result_set=rows)
    return result

def guarded_query(self, *args, **kwargs):
    assert polls <= 0, "write before the constraints were ready"
    return query(self, *args, **kwargs)

time.sleep = sleep
time.monotonic = lambda: monotonic() + skipped
falkordb.Graph.ro_query = pending_ro_query
falkordb.Graph.query = guarded_query
"""

_NO_WAITING = """
import time

def sleep(seconds):
    raise AssertionError("the seed waited")

time.sleep = sleep
"""


def _run(script: Path, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(script)], env={**_ENV, **env}, capture_output=True, text=True, timeout=120
    )


def _delete_graph(conn) -> None:
    if GRAPH in conn.list_graphs():
        conn.select_graph(GRAPH).delete()


@pytest.fixture(scope="module")
def conn():
    connection = db.connect()
    try:
        connection.list_graphs()
    except Exception:
        pytest.skip("FalkorDB not reachable — start it with ./scripts/start_falkordb.sh")
    _delete_graph(connection)
    yield connection
    _delete_graph(connection)


@pytest.fixture()
def graph(conn):
    """The bootstrapped graph without data."""
    out = _run(_SCRIPTS / "bootstrap_schema.sh")
    assert out.returncode == 0, out.stderr
    handle = conn.select_graph(GRAPH)
    handle.query("MATCH (n) DETACH DELETE n")
    return handle


@pytest.fixture()
def no_graph(conn):
    """No graph at the start, and none left with a failed constraint for the next test."""
    _delete_graph(conn)
    yield
    _delete_graph(conn)


class _Shop:
    """A copy of the scripts with a catalog file that may be edited."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._scripts = root / "scripts"
        self._file = self._scripts / "data" / "catalog.json"
        self._file.parent.mkdir(parents=True)
        for name in ("seed_catalog.sh", "verify_catalog.sh", "data/catalog.json"):
            shutil.copy2(_SCRIPTS / name, self._scripts / name)
        (root / "server").symlink_to(_REPO_ROOT / "server")

    def edit(self, change) -> None:
        self.edit_file(lambda catalog: change({p["productId"]: p for p in catalog["products"]}))

    def edit_file(self, change) -> None:
        catalog = json.loads(self._file.read_text(encoding="utf-8"))
        change(catalog)
        self._file.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")

    def seed(self, preload: str = "") -> subprocess.CompletedProcess:
        """`preload` is Python that runs in the seed's process before the seed."""
        modules = self._root / "preload"
        modules.mkdir(exist_ok=True)
        (modules / "sitecustomize.py").write_text(preload, encoding="utf-8")
        return _run(self._scripts / "seed_catalog.sh", PYTHONPATH=str(modules))

    def seed_offline(self) -> subprocess.CompletedProcess:
        """The seed with a `redis-cli` that answers its ping and a port nothing listens on:
        it runs up to its first database call, which fails."""
        tools = self._root / "bin"
        tools.mkdir()
        (tools / "redis-cli").write_text("#!/bin/sh\necho PONG\n", encoding="utf-8")
        (tools / "redis-cli").chmod(0o755)
        return _run(
            self._scripts / "seed_catalog.sh",
            PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
            FALKORDB_HOST="127.0.0.1",
            FALKORDB_PORT="1",
        )

    def verify(self) -> subprocess.CompletedProcess:
        return _run(self._scripts / "verify_catalog.sh")

    def seed_ok(self) -> None:
        out = self.seed()
        assert out.returncode == 0, out.stdout + out.stderr


@pytest.fixture()
def shop(tmp_path) -> _Shop:
    return _Shop(tmp_path)


def _dump(graph) -> tuple[list, list]:
    """Every node and edge, with their internal ids, so a node that is deleted and
    created again counts as a change."""
    nodes = graph.ro_query("MATCH (n) RETURN id(n), labels(n), properties(n) ORDER BY id(n)")
    edges = graph.ro_query(
        "MATCH (a)-[r]->(b) RETURN id(a), type(r), id(b), properties(r) ORDER BY id(a), id(b)"
    )
    return nodes.result_set, edges.result_set


def _counts(graph) -> tuple[int, int, int]:
    nodes, edges = _dump(graph)
    labels = [row[1] for row in nodes]
    return labels.count(["Product"]), labels.count(["ProductText"]), len(edges)


def _text(graph, text_id: str) -> dict:
    result = graph.ro_query(
        "MATCH (:Product)-[:HAS_TEXT]->(t:ProductText {productTextId: $id}) RETURN properties(t)",
        {"id": text_id},
    )
    [[properties]] = result.result_set
    return properties


def _product(graph, product_id: str) -> dict:
    [[properties]] = graph.ro_query(
        "MATCH (p:Product {productId: $id}) RETURN properties(p)", {"id": product_id}
    ).result_set
    return properties


def _bootstrap_until(graph, label: str, expected: str) -> None:
    """Bootstrap, then wait until the unique constraint on `label` has the expected status."""
    out = _run(_SCRIPTS / "bootstrap_schema.sh")
    assert out.returncode == 0, out.stderr
    deadline = time.monotonic() + 10
    while True:
        rows = graph.ro_query("CALL db.constraints() YIELD label, status RETURN label, status")
        status = dict(rows.result_set).get(label)
        if status == expected:
            return
        assert time.monotonic() < deadline, f"{label} is {status}, expected {expected}"
        time.sleep(0.05)


def test_seeding_twice_gives_the_same_graph(graph, shop):
    shop.seed_ok()
    first = _dump(graph)
    assert _counts(graph) == (15, 45, 45)
    shop.seed_ok()
    assert _dump(graph) == first
    assert shop.verify().returncode == 0


def test_products_without_content_are_upgraded_in_place(graph, shop):
    """A graph seeded before the texts existed: `Product` nodes with six properties."""
    shop.seed_ok()
    graph.query("MATCH (t:ProductText) DETACH DELETE t")
    graph.query("MATCH (p:Product) SET p.badge = null, p.featuredRank = null, p.relatedIds = null")
    before = {row[0]: row[2]["productId"] for row in _dump(graph)[0]}
    assert set(_product(graph, HEADPHONES)) == {
        "productId",
        "name",
        "nameNormalized",
        "category",
        "categoryNormalized",
        "price",
    }
    assert shop.verify().returncode == 1

    shop.seed_ok()

    after = {row[0]: row[2]["productId"] for row in _dump(graph)[0] if row[1] == ["Product"]}
    assert after == before
    assert _counts(graph) == (15, 45, 45)
    assert shop.verify().returncode == 0


def test_text_edit_and_removed_badge_reach_a_seeded_graph(graph, shop):
    shop.seed_ok()
    tagline = "It's \"quiet\" \\ silêncio, ¿sí? $rows 'ñ'"
    spec = {"label": 'Tamaño "real"', "value": "27\" — d'água"}

    def change(products):
        products[MOUSE]["text"]["pt-BR"]["tagline"] = tagline
        products[MOUSE]["text"]["pt-BR"]["specs"][0] = spec
        del products[HEADPHONES]["badge"]

    shop.edit(change)
    assert shop.verify().returncode == 1
    shop.seed_ok()

    text = _text(graph, f"{MOUSE}:pt-BR")
    assert text["tagline"] == tagline
    assert json.loads(text["specs"])[0] == spec
    assert "badge" not in _product(graph, HEADPHONES)
    assert _counts(graph) == (15, 45, 45)
    assert shop.verify().returncode == 0


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (
            f"MATCH (t:ProductText {{productTextId: '{MOUSE}:es'}}) DETACH DELETE t",
            f"ProductText {MOUSE}:es: missing from the graph",
        ),
        (
            f"MATCH (t:ProductText {{productTextId: '{MOUSE}:es'}}) SET t.tagline = 'Otra'",
            f"ProductText {MOUSE}:es: tagline is 'Otra', expected 'Clics",
        ),
        (
            f"MATCH (p:Product {{productId: '{MOUSE}'}}) SET p.price = 28.99",
            f"Product {MOUSE}: price is 28.99, expected 29.99",
        ),
        (
            "CREATE (:Product {productId: 'halo-x1', name: 'Halo X1', price: 249.0})",
            "Product halo-x1: in the graph but not in the catalog file",
        ),
        (
            f"MATCH (:Product {{productId: '{MOUSE}'}})-[r:HAS_TEXT]->({{locale: 'es'}}) DELETE r",
            f"ProductText {MOUSE}:es: HAS_TEXT comes from [], expected ['{MOUSE}']",
        ),
        (
            f"MATCH (p:Product {{productId: '{MOUSE}'}}) SET p.badge = 'new'",
            f"Product {MOUSE}: badge is 'new', expected None",
        ),
    ],
    ids=["missing text", "changed text", "price", "extra product", "no edge", "extra badge"],
)
def test_verify_names_the_difference(graph, shop, damage, message):
    shop.seed_ok()
    graph.query(damage)
    before = _dump(graph)
    out = shop.verify()
    assert out.returncode == 1
    assert message in out.stdout
    assert _dump(graph) == before


def test_verify_says_what_to_do_when_a_reseed_does_not_help(graph, shop):
    """The seed adds the right edge and leaves the wrong one and the unknown property."""
    shop.seed_ok()
    graph.query(
        f"MATCH (h:Product {{productId: '{HUB}'}}), "
        f"(t:ProductText {{productTextId: '{MOUSE}:es'}}) "
        "CREATE (h)-[:HAS_TEXT]->(t) SET h.colour = 'red'"
    )
    shop.seed_ok()
    out = shop.verify()
    assert out.returncode == 1
    assert "2 difference(s)" in out.stdout
    assert "If a difference remains after that, remove\nit by hand" in out.stdout


def test_seed_refuses_a_price_that_differs_from_the_scripts_own_list(graph, shop):
    shop.edit(lambda products: products[MOUSE].update(price=19.99))
    out = shop.seed()
    assert out.returncode != 0
    assert "('Wireless Mouse Pro', 'Peripherals', 19.99)" in out.stderr
    assert _counts(graph) == (0, 0, 0)


def test_seed_refuses_a_product_without_one_language(graph, shop):
    shop.edit(lambda products: products[MOUSE]["text"].pop("es"))
    out = shop.seed()
    assert out.returncode != 0
    assert f"{MOUSE} has texts in ['en', 'pt-BR']" in out.stderr
    assert _counts(graph) == (0, 0, 0)


# The longest text id is the product id and ":pt-BR", 6 bytes more.
@pytest.mark.parametrize(
    "product_id",
    ["", " ", f"{MOUSE} ", f"\t{MOUSE}", "x" * 4097, "é" * 2049, "x" * 4091],
    ids=["empty", "blank", "space after", "tab before", "too long", "too many bytes", "text id"],
)
def test_seed_refuses_an_id_that_could_crash_the_server(shop, product_id):
    shop.edit(lambda products: products[MOUSE].update(productId=product_id))
    out = shop.seed_offline()
    assert out.returncode != 0
    assert "unusable id" in out.stderr
    assert "Nothing was written" in out.stderr


def test_seed_accepts_the_longest_safe_id(shop):
    """Also shows that `seed_offline` stops at the database, not before the id check."""
    shop.edit(lambda products: products[MOUSE].update(productId="x" * 4090))
    out = shop.seed_offline()
    assert out.returncode != 0
    assert "unusable id" not in out.stderr
    assert "FalkorDB unreachable at 127.0.0.1:1 " in out.stderr


def test_seed_refuses_a_repeated_product_id_before_the_write(graph, shop):
    shop.seed_ok()
    before = _dump(graph)
    shop.edit(lambda products: products[HUB].update(productId=MOUSE))
    out = shop.seed()
    assert out.returncode != 0
    assert f"more than one product with the id {MOUSE}" in out.stderr
    assert _dump(graph) == before


def test_seed_reports_products_written_without_texts(graph, shop):
    def change(catalog):
        catalog["locales"] = []
        for product in catalog["products"]:
            product["text"] = {}

    shop.edit_file(change)
    out = shop.seed()
    assert out.returncode != 0
    assert "expected 15 products and 0 texts" in out.stderr


def test_seed_waits_for_a_constraint_that_is_being_built(graph, shop):
    out = shop.seed(_PENDING_CONSTRAINTS.format(polls=3))
    assert out.returncode == 0, out.stdout + out.stderr
    assert _counts(graph) == (15, 45, 45)


def test_seed_stops_waiting_for_a_constraint_that_stays_unfinished(graph, shop):
    out = shop.seed(_PENDING_CONSTRAINTS.format(polls=1000))
    assert out.returncode != 0
    assert "ProductText: UNDER CONSTRUCTION" in out.stderr
    assert "run bootstrap_schema.sh first" in out.stderr
    assert _counts(graph) == (0, 0, 0)


@pytest.mark.parametrize(
    ("label", "key"), [("Product", "productId"), ("ProductText", "productTextId")]
)
def test_seed_explains_a_failed_constraint_at_once(no_graph, conn, shop, label, key):
    graph = conn.select_graph(GRAPH)
    graph.query(f"CREATE (:{label} {{{key}: 'same', n: 1}}), (:{label} {{{key}: 'same', n: 2}})")
    _bootstrap_until(graph, label, "FAILED")
    before = _dump(graph)

    out = shop.seed(_NO_WAITING)

    assert out.returncode != 0
    assert f"two {label} nodes share an id" in out.stderr
    assert "remove one of them, then run bootstrap_schema.sh again" in out.stderr
    assert _dump(graph) == before

    # What the message says to do works.
    graph.query(f"MATCH (n:{label} {{n: 2}}) DELETE n")
    _bootstrap_until(graph, label, "OPERATIONAL")
    shop.seed_ok()


def test_seed_stops_without_the_unique_constraint_and_creates_no_graph(no_graph, conn, shop):
    out = shop.seed()
    assert out.returncode != 0
    assert "ProductText: missing" in out.stderr
    assert "run bootstrap_schema.sh first" in out.stderr
    assert GRAPH not in conn.list_graphs()


def test_bootstrap_on_a_seeded_graph_changes_no_data(graph, shop):
    shop.seed_ok()
    before = _dump(graph)
    out = _run(_SCRIPTS / "bootstrap_schema.sh")
    assert out.returncode == 0, out.stderr
    assert _dump(graph) == before
    status = graph.ro_query("CALL db.constraints() YIELD label, status RETURN label, status")
    assert ["ProductText", "OPERATIONAL"] in status.result_set
