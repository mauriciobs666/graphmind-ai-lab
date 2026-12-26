"""What the shop's tools tell the agent (`tools.py`; `docs/plans/cyber-storefront.md` §3.6),
on the real catalogue file."""

from __future__ import annotations

import json

import pytest
import test_shop_turn as shop_turn_tests
from test_shop_turn import MOUSE, NAMES

from falkorchat import extraction
from falkorchat.config import CallContext
from falkorchat.repository import Repository
from falkorchat.services import Services
from falkorchat.tools import FilterProductsTool, LookupProductFactTool, PlaceOrderTool

catalogue = shop_turn_tests.catalogue
CTX = CallContext(ws="test", actor="ada")
EVERYTHING = "This is everything the shop knows about this product."


@pytest.fixture()
def services(catalogue):
    return Services(Repository(catalogue))


def _run(tool, arguments, language=None, **run):
    ctx = {"threadId": "t1"} if language is None else {"threadId": "t1", "language": language}
    return json.loads(tool.run(arguments, ctx=CTX, run={"ctx": json.dumps(ctx), **run}))


@pytest.mark.parametrize(("language", "label"), [
    ("en", "Peripherals"), ("pt-BR", "Periféricos"), ("es", "Periféricos"), (None, "Peripherals")])
def test_a_lookup_returns_the_whole_product_page_in_the_visitors_language(
        services, language, label):
    out = _run(LookupProductFactTool(services), {"name": NAMES[MOUSE]}, language)
    page = services.product_details(CTX, name=NAMES[MOUSE], language=language or "en")
    assert page["categoryLabel"] == label and len(page["specs"]) == 5 and page["description"]
    assert out == {"found": True, **{k: v for k, v in page.items() if v is not None},
                   "note": EVERYTHING}
    assert out["productId"] == MOUSE and out["price"] == 29.99


def test_a_badge_is_told_and_a_missing_one_is_left_out(services):
    tool = LookupProductFactTool(services)
    assert _run(tool, {"name": "Smartwatch Series 5"})["badge"] == "bestseller"
    assert "badge" not in _run(tool, {"name": NAMES[MOUSE]})


def test_a_miss_stays_short(services):
    out = _run(LookupProductFactTool(services), {"name": "Mouse sem fio Pro"}, "pt-BR")
    assert set(out) == {"found", "hint", "catalog"}


@pytest.mark.parametrize(("badge", "names"), [
    ("bestseller", ["Noise Cancelling Headphones X3", "Smartwatch Series 5"]),
    ("new", ["Mechanical Keyboard K200", "Action Camera 4K"])])
def test_products_can_be_filtered_by_badge(services, badge, names):
    out = _run(FilterProductsTool(services), {"badge": badge})
    assert [row["name"] for row in out["items"]] == names


def test_a_badge_works_together_with_the_other_filters(services):
    out = _run(FilterProductsTool(services), {"badge": "new", "maxPrice": 100})
    assert [row["name"] for row in out["items"]] == ["Mechanical Keyboard K200"]
    assert _run(FilterProductsTool(services), {"badge": "new", "maxPrice": 10}) == {
        "items": [], "finding": "no matching products found"}


def test_the_badges_are_offered_to_the_model(services):
    parameters = FilterProductsTool(services).schema["function"]["parameters"]
    assert parameters["properties"]["badge"]["enum"] == ["bestseller", "new"]
    assert parameters["required"] == []


@pytest.mark.parametrize("ids", [["b", "a", "c"], ["c", "b", "a"], ["a", "c", "b"]])
def test_equal_prices_are_listed_in_one_order(conn, wf_repo, ids):
    """Without a second sort key the order is the engine's, and "the second one" means
    something else from one call to the next."""
    from falkorchat import db
    for product_id in ids:
        db.reference_graph(conn).query(
            "CREATE (:Product {productId: $id, name: $id, nameNormalized: $id, category: 'X', "
            "categoryNormalized: 'x', price: 5.0})",
            {"id": extraction.normalize_name(product_id)})
    rows = Repository(conn).filter_products(category="x", min_price=None, max_price=None)
    assert [row["productId"] for row in rows] == ["a", "b", "c"]


def test_only_the_server_says_which_summary_is_ordered():
    """What the model writes into the call is never taken for the visitor's agreement."""
    asked = []

    class Orders:
        def place_order(self, _ctx, **arguments):
            asked.append(arguments)
            return {"outcome": "empty"}

    tool = PlaceOrderTool(Orders())
    tool.run({"shown": {"total": 1}, "x": 1}, ctx=CTX, run={"ctx": "{}"})
    tool.run({"shown": {"total": 1}}, ctx=CTX,
             run={"ctx": "{}", "serverArguments": {"shown": {"total": 2}}})
    assert asked == [{}, {"shown": {"total": 2}}]
