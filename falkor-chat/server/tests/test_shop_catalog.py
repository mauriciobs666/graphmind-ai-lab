"""The storefront's catalogue reads, live (cyber-storefront U3, graph note G1):
`Services.catalog`, `product_details` and the badge filter, on this file's own products.
"""

from __future__ import annotations

import pytest
from shop_graph_helpers import (
    LOCALES,
    PRODUCTS,
    WS,
    StagedConnection,
    plan_of,
    seed_products,
    services_on,
)

from falkorchat import db
from falkorchat.config import CallContext

CTX = CallContext(ws=WS, actor="shop")

BY_PRICE = ["coil-cable", "pebble-mouse", "dome-camera", "slate-keyboard"]


@pytest.fixture()
def shop(conn, wf_repo):
    """Services over a seeded catalogue (`wf_repo` wipes the throwaway reference graph)."""
    seed_products(conn)
    return services_on(conn)


# ── catalog ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("language", LOCALES)
def test_catalog_gives_every_product_in_the_language_asked_for(shop, language):
    rows = shop.catalog(CTX, language=language)

    assert [row["productId"] for row in rows] == BY_PRICE  # by price, then id
    for row in rows:
        pid = row["productId"]
        assert {k: row[k] for k in ("categoryLabel", "tagline", "description", "specs",
                                    "imageAlt")} == {
            "categoryLabel": f"label {pid} {language}", "tagline": f"tagline {pid} {language}",
            "description": f"description {pid} {language}", "imageAlt": f"alt {pid} {language}",
            "specs": [{"label": f"spec {language}", "value": pid}],
        }


def test_catalog_rows_carry_the_contract_fields_and_no_others(shop):
    rows = {row["productId"]: row for row in shop.catalog(CTX, language="es")}

    assert rows["dome-camera"] == {
        "productId": "dome-camera", "name": "Dome Camera", "category": "Cameras",
        "price": 63.19, "badge": "new", "featuredRank": 1,
        "relatedIds": ["pebble-mouse", "slate-keyboard", "coil-cable"],
        "categoryLabel": "label dome-camera es", "tagline": "tagline dome-camera es",
        "description": "description dome-camera es",
        "specs": [{"label": "spec es", "value": "dome-camera"}],
        "imageAlt": "alt dome-camera es",
    }
    assert rows["slate-keyboard"]["badge"] is None
    assert rows["slate-keyboard"]["featuredRank"] is None


def test_catalog_works_before_the_texts_are_seeded(conn, wf_repo):
    """A graph from today's seed has products and no texts: a catalogue, not an error."""
    seed_products(conn, texts=False)
    db.reference_graph(conn).query("MATCH (p:Product) SET p.relatedIds = null")

    rows = services_on(conn).catalog(CTX, language="en")

    assert [row["productId"] for row in rows] == BY_PRICE
    assert all(row["specs"] == [] and row["relatedIds"] == [] for row in rows)
    assert all(row["tagline"] is None and row["imageAlt"] is None for row in rows)


def test_catalog_lists_more_products_than_the_agents_list_limit(conn, wf_repo):
    """The page shows the whole catalogue; the agent's list stops at 20."""
    db.reference_graph(conn).query(
        "UNWIND range(1, 25) AS n "
        "CREATE (:Product {productId: 'p' + toString(n), name: 'P', price: 1.0 * n})")

    assert len(services_on(conn).catalog(CTX, language="en")) == 25


def test_equal_prices_are_ordered_by_id(conn, wf_repo):
    db.reference_graph(conn).query(
        "UNWIND ['c', 'a', 'b'] AS id CREATE (:Product {productId: id, name: id, price: 5.0})")

    rows = services_on(conn).catalog(CTX, language="en")

    assert [row["productId"] for row in rows] == ["a", "b", "c"]


# ── product_details ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("language", LOCALES)
@pytest.mark.parametrize("name", ["Dome Camera", "  dome   CAMERA "])
def test_product_details_finds_the_product_by_name_in_the_language(shop, name, language):
    assert shop.product_details(CTX, name=name, language=language) == {
        "productId": "dome-camera", "name": "Dome Camera", "category": "Cameras",
        "price": 63.19, "badge": "new",
        "categoryLabel": f"label dome-camera {language}",
        "tagline": f"tagline dome-camera {language}",
        "description": f"description dome-camera {language}",
        "specs": [{"label": f"spec {language}", "value": "dome-camera"}],
    }


@pytest.mark.parametrize("name", ["Dome", "Dome Camera 2", ""])
def test_product_details_is_none_for_a_name_the_catalogue_does_not_have(shop, name):
    assert shop.product_details(CTX, name=name, language="en") is None


def test_product_details_without_texts_still_gives_the_facts(conn, wf_repo):
    seed_products(conn, texts=False)

    row = services_on(conn).product_details(CTX, name="Coil Cable", language="en")

    assert (row["price"], row["specs"], row["description"]) == (4.35, [], None)


# ── filter_products with a badge ──────────────────────────────────────────────


def _filter(shop, **given):
    kwargs = {"category": None, "min_price": None, "max_price": None, **given}
    return [row["productId"] for row in shop.filter_products(CTX, **kwargs)]


def test_a_badge_narrows_the_list(shop):
    assert _filter(shop, badge="new") == ["coil-cable", "dome-camera"]
    assert _filter(shop, badge="bestseller") == ["pebble-mouse"]
    assert _filter(shop, badge="new", category="cameras") == ["dome-camera"]
    assert _filter(shop, badge="new", max_price=10.0) == ["coil-cable"]
    assert _filter(shop, badge="sale") == []


@pytest.mark.parametrize("badge", ["New", " NEW ", "nEw\n"])
def test_a_badge_matches_in_any_case_and_spacing(shop, badge):
    assert _filter(shop, badge=badge) == ["coil-cable", "dome-camera"]


@pytest.mark.parametrize("badge", [None, "", "   ", "\t\n"])
def test_no_badge_means_no_filter_products_without_one_included(shop, badge):
    """A blank badge must not mean "products without a badge", which is what the query
    makes of `""`, nor drop those products, which `null = null` would."""
    assert _filter(shop, badge=badge) == BY_PRICE


def test_todays_callers_need_no_badge(shop):
    assert _filter(shop) == BY_PRICE
    assert _filter(shop, category="Peripherals") == ["pebble-mouse", "slate-keyboard"]


# ── plans, on the text the methods send ───────────────────────────────────────


@pytest.mark.parametrize("read", [
    lambda svc: svc.catalog(CTX, language="en"),
    lambda svc: svc.product_details(CTX, name="Dome Camera", language="en"),
    lambda svc: svc.filter_products(CTX, category=None, min_price=None, max_price=None),
    lambda svc: svc.filter_products(
        CTX, category=None, min_price=None, max_price=None, badge="new"),
], ids=["catalog", "details", "filter", "filter-badge"])
def test_catalogue_reads_start_from_an_index(conn, shop, read):
    staged = StagedConnection(conn)
    read(services_on(staged))

    plan = plan_of(conn, staged, "catalog")

    assert any("Node By Index Scan | (p:Product)" in line for line in plan), plan


def test_the_fixture_has_the_cases_the_tests_rely_on():
    badges = [badge for _id, _name, _category, _price, badge, *_ in PRODUCTS]
    assert None in badges and "new" in badges and "bestseller" in badges
