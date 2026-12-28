"""What the shop's tools tell the agent (`tools.py`; `docs/plans/cyber-storefront.md` §3.6),
on the real catalogue file."""

from __future__ import annotations

import json

import pytest
import test_shop_turn as shop_turn_tests
from test_shop_turn import CATALOG, LANGUAGES, MOUSE, NAMES

from falkorchat import db, extraction
from falkorchat.config import CallContext
from falkorchat.repository import Repository
from falkorchat.services import Services
from falkorchat.tools import (
    FILTER_CATEGORY_MISS_HINT,
    FilterProductsTool,
    LookupProductFactTool,
    PlaceOrderTool,
)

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


# ── a category by the name the shop's pages show ─────────────────────────────

#: English category -> its label per language, as the pages show them.
LABELS = {
    "Accessories": ("Accessories", "Acessórios", "Accesorios"),
    "Audio": ("Audio", "Áudio", "Audio"),
    "Cameras": ("Cameras", "Câmeras", "Cámaras"),
    "Displays": ("Displays", "Monitores", "Monitores"),
    "Peripherals": ("Peripherals", "Periféricos", "Periféricos"),
    "Smart Home": ("Smart Home", "Casa inteligente", "Hogar inteligente"),
    "Storage": ("Storage", "Armazenamento", "Almacenamiento"),
    "Wearables": ("Wearables", "Relógios e pulseiras", "Relojes y pulseras"),
}
ALL_LABELS = [(category, label) for category, labels in LABELS.items() for label in labels]


def _filter(services, language="pt-BR", **arguments):
    return _run(FilterProductsTool(services), arguments, language)


def test_the_labels_written_here_are_those_of_the_catalogue_file():
    products = json.loads(CATALOG.read_text("utf-8"))["products"]
    assert {(p["category"], tuple(p["text"][lg]["categoryLabel"] for lg in LANGUAGES))
            for p in products} == set(LABELS.items())


@pytest.mark.parametrize("spelled", [
    str, str.upper, str.lower, lambda label: f"  {label.replace(' ', '  ')} ",
    lambda label: label.translate(str.maketrans("áéíóúâêÁ", "aeiouaeA"))],
    ids=["as shown", "upper", "lower", "blanks", "no accents"])
@pytest.mark.parametrize(("category", "label"), ALL_LABELS)
def test_every_label_of_the_pages_finds_its_category(services, category, label, spelled):
    """In a chat of any language: a Portuguese label is found in an English chat too."""
    expected = services.filter_products(CTX, category=category, min_price=None, max_price=None)
    assert expected and {row["category"] for row in expected} == {category}
    for language in LANGUAGES:
        assert _filter(services, language, category=spelled(label)) == {"items": expected}


def test_a_label_in_decomposed_letters_is_found(services):
    assert _filter(services, category="Ca\u0302meras")["items"][0]["category"] == "Cameras"


def test_a_label_works_together_with_the_other_filters(services):
    def names(**more):
        return [row["name"] for row in _filter(services, category="Câmeras", **more)["items"]]
    assert names(badge="new") == ["Action Camera 4K"]
    everything = services.filter_products(
        CTX, category="Peripherals", min_price=None, max_price=None)
    prices = [row["price"] for row in everything]
    found = _filter(services, category="Periféricos", minPrice=prices[1], maxPrice=prices[-2])
    assert found["items"] == everything[1:-1] != []


@pytest.mark.parametrize("arguments", [{"maxPrice": 1}, {"minPrice": 100000}, {"badge": "x"}])
def test_a_label_emptied_by_another_filter_is_no_unknown_category(services, arguments):
    assert _filter(services, category="Câmeras", **arguments) == {
        "items": [], "finding": "no matching products found"}


@pytest.mark.parametrize("word", ["Relógios", "Camera", "monitors", "Mouse sem fio Pro"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_a_word_that_is_no_category_name_gets_the_categories_and_the_products(
        services, language, word):
    assert _filter(services, language, category=word, maxPrice=100) == {
        "items": [],
        "finding": "the search word is not written like any category name, so nothing was "
                   "searched; this does not mean that the shop lacks it",
        "hint": "these are all the shop's categories, with the names the customer sees; if one "
                "of them fits what the customer means, call filter_products again with it, "
                "and with the same price limits and badge as before, before you answer; if the "
                "customer named a product, pick it from the catalog list and use its productId; "
                "if neither list has what the customer means, the shop does not sell it; to get a "
                "product's price or category, call "
                "lookup_product_fact with its exact name from the catalog list",
        "categories": [{"category": category, "label": labels[LANGUAGES.index(language)]}
                       for category, labels in LABELS.items()],
        "catalog": services.catalog_index(CTX),
    }


def test_the_answer_to_an_unknown_category_holds_no_price_and_readable_labels(services):
    text = FilterProductsTool(services).run(
        {"category": "Relógios"}, ctx=CTX,
        run={"ctx": json.dumps({"threadId": "t1", "language": "pt-BR"})})
    out = json.loads(text)
    assert "Relógios e pulseiras" in text       # not as \\u escapes
    assert {key for row in out["catalog"] for key in row} == {"productId", "name"}
    assert MOUSE in {row["productId"] for row in out["catalog"]}
    assert "price" not in json.dumps(out["categories"]) and "$" not in text


def test_a_run_outside_the_shop_keeps_the_answer_it_had(services):
    """Older workflow versions and other channels start without a language."""
    for word in ("Relógios", "Câmeras"):
        assert _filter(services, None, category=word) == {
            "items": [], "finding": "no catalog category has that name",
            "hint": FILTER_CATEGORY_MISS_HINT, "catalog": services.catalog_index(CTX)}


def test_a_catalogue_seeded_without_labels_names_its_categories_in_english(catalogue, services):
    db.reference_graph(catalogue).query("MATCH (t:ProductText) DETACH DELETE t")
    out = _filter(services, category="Câmeras")
    assert out["categories"] == [{"category": category} for category in LABELS]
    assert len(out["catalog"]) == len(NAMES)
    assert _filter(services, category="cameras")["items"][0]["category"] == "Cameras"


def test_the_labels_are_read_where_the_pages_read_them(catalogue, services):
    db.reference_graph(catalogue).query(
        "MATCH (t:ProductText {locale: 'es'}) WHERE t.categoryLabel = 'Cámaras' "
        "SET t.categoryLabel = 'Fotografía'")
    assert _filter(services, "es", category="fotografia")["items"][0]["category"] == "Cameras"
    assert "categories" in _filter(services, "es", category="Cámaras")


def test_an_ordinary_hit_reads_no_labels(services, monkeypatch):
    monkeypatch.setattr(services, "category_labels", None)
    assert _filter(services, category="Cameras")["items"]
    assert _filter(services, category="Cameras", maxPrice=1)["items"] == []
    assert _filter(services, category=" ", maxPrice=1)["items"] == []
    assert _filter(services, maxPrice=1)["items"] == []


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
