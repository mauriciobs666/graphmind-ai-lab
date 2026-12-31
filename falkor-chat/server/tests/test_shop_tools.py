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
    LOOKUP_MISS_HINT,
    QUERY_CATALOG_MISS_FINDING,
    QUERY_CATALOG_MISS_HINT,
    FilterProductsTool,
    AddToCartTool,
    ClearCartTool,
    LookupProductFactTool,
    PlaceOrderTool,
    QueryGraphDataTool,
    RemoveFromCartTool,
    SaveProfileTool,
    ViewCartTool,
    ViewOrderTool,
)

catalogue = shop_turn_tests.catalogue
CTX = CallContext(ws="test", actor="ada")
EVERYTHING = "This is everything the shop knows about this product."
AS_WRITTEN = ("Give a rating or a figure as it is written there, without saying what it means or "
              "allows, unless the page itself says so.")
SHOWN = ("The shop shows this to the customer. End your turn unless they asked for another "
         "change.")
SAVED = ("The shop shows this to the customer. If they want to order, or gave the address because "
         "the shop asked for it to place an order, call `place_order` now. Otherwise end your "
         "turn unless they asked for another change.")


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
    told = {k: v for k, v in page.items() if v is not None}
    if language is not None:        # in the shop the category has one name, the page's
        told["category"] = told.pop("categoryLabel")
    assert out == {"found": True, **told,
                   "note": EVERYTHING if language is None else f"{EVERYTHING} {AS_WRITTEN}"}
    assert out["productId"] == MOUSE and out["price"] == 29.99 and out["category"] == label


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("product_id", NAMES)
def test_every_product_page_comes_with_the_note_on_ratings(services, product_id, language):
    out = _run(LookupProductFactTool(services), {"name": NAMES[product_id]}, language)
    assert out["productId"] == product_id and AS_WRITTEN in out["note"]


def test_a_badge_is_told_and_a_missing_one_is_left_out(services):
    tool = LookupProductFactTool(services)
    assert _run(tool, {"name": "Smartwatch Series 5"})["badge"] == "bestseller"
    assert "badge" not in _run(tool, {"name": NAMES[MOUSE]})


def test_a_miss_stays_short(services):
    out = _run(LookupProductFactTool(services), {"name": "Mouse sem fio Pro"})
    assert out == {"found": False, "hint": LOOKUP_MISS_HINT,
                   "catalog": services.catalog_index(CTX)}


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
#: What the agent is told, in the order of the visitor's alphabet.
PAGE_NAMES = {
    "en": ["Accessories", "Audio", "Cameras", "Displays", "Peripherals", "Smart Home", "Storage",
           "Wearables"],
    "pt-BR": ["Acessórios", "Armazenamento", "Áudio", "Câmeras", "Casa inteligente", "Monitores",
              "Periféricos", "Relógios e pulseiras"],
    "es": ["Accesorios", "Almacenamiento", "Audio", "Cámaras", "Hogar inteligente", "Monitores",
           "Periféricos", "Relojes y pulseras"],
}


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
    for number, language in enumerate(LANGUAGES):
        shown = [{**row, "category": LABELS[category][number]} for row in expected]
        assert _filter(services, language, category=spelled(label)) == {"items": shown}


def test_a_label_in_decomposed_letters_is_found(services):
    assert _filter(services, category="Ca\u0302meras")["items"][0]["category"] == "Câmeras"


def test_a_label_works_together_with_the_other_filters(services):
    def names(**more):
        return [row["name"] for row in _filter(services, category="Câmeras", **more)["items"]]
    assert names(badge="new") == ["Action Camera 4K"]
    everything = services.filter_products(
        CTX, category="Peripherals", min_price=None, max_price=None)
    prices = [row["price"] for row in everything]
    found = _filter(services, category="Periféricos", minPrice=prices[1], maxPrice=prices[-2])
    assert [row["name"] for row in found["items"]] == [
        row["name"] for row in everything[1:-1]] != []


#: Beside the section's name: "nothing found" alone reads like "the shop has no such section".
NOTHING_FITS = ("the shop has this category, but nothing in it fits the price limits, badge or "
                "other conditions of this search")


@pytest.mark.parametrize("arguments", [{"maxPrice": 1}, {"minPrice": 100000}, {"badge": "x"}])
@pytest.mark.parametrize(("language", "word", "name"), [
    ("en", "cameras", "Cameras"), ("en", "Câmeras", "Cameras"), ("pt-BR", "Cameras", "Câmeras"),
    ("pt-BR", "CÂMERAS", "Câmeras"), ("es", "Câmeras", "Cámaras")])
def test_a_category_that_another_filter_emptied_is_still_there(
        services, language, word, name, arguments):
    assert _filter(services, language, category=word, **arguments) == {
        "items": [], "category": name, "finding": NOTHING_FITS}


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
        "categories": PAGE_NAMES[language],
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
    out = _filter(services, category="Relógios")
    assert out["categories"] == list(LABELS)
    assert len(out["catalog"]) == len(NAMES)
    assert _filter(services, category="cameras")["items"][0]["category"] == "Cameras"


def test_the_labels_are_read_where_the_pages_read_them(catalogue, services):
    db.reference_graph(catalogue).query(
        "MATCH (t:ProductText {locale: 'es'}) WHERE t.categoryLabel = 'Cámaras' "
        "SET t.categoryLabel = 'Fotografía'")
    assert _filter(services, "es", category="fotografia")["items"][0]["category"] == (
        "Fotografía")
    assert "categories" in _filter(services, "es", category="Cámaras")


def test_a_run_outside_the_shop_reads_no_labels(services, monkeypatch):
    monkeypatch.setattr(services, "category_labels", None)
    assert _filter(services, None, category="Cameras")["items"][0]["category"] == "Cameras"
    assert _filter(services, None, category="Câmeras")["items"] == []
    assert _run(LookupProductFactTool(services), {"name": "x"})["found"] is False


@pytest.mark.parametrize("arguments", [{"category": " "}, {}])
def test_no_category_finds_nothing_without_a_word_about_categories(services, arguments):
    assert _filter(services, maxPrice=1, **arguments) == {
        "items": [], "finding": "no matching products found"}


# ── the agent hears the names that the pages show, whatever it asks ──────────

MISS_HINT = (
    "these are all the shop's categories, with the names the customer sees; if one of them fits "
    "what the customer means, call filter_products with it, and with the price limits and badge "
    "the customer asked for, before you answer; to find one product, call lookup_product_fact "
    "with its exact name from the catalog list; if neither list has what the customer means, the "
    "shop does not sell it")
#: The products of the catalogue, by name only.
CATALOG_NAMES = sorted(NAMES.values())
NOT_WRITTEN_LIKE = (
    "a name in the search is not written like any category or product of the catalog, so it found "
    "nothing; this does not mean that the shop lacks it")
NOT_SEARCHED = ("the question could not be made into a search, so nothing was searched; this does "
                "not mean that the shop lacks it")
NOT_THERE = ("the search found nothing in this dataset; this does not mean that the shop lacks it")


class _Inner:
    """The gateway of `query_graph_data`: the inner model answers with `reply`."""

    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def llm(self, *_a, **_k):
        return self

    def complete(self, messages):
        self.asked.append(messages)
        return self.reply


def _match(returns, *filters, label="Product", **more):
    return json.dumps({"matches": [{"var": "p", "label": label, "filters": [
        {"property": p, "op": op, "value": v} for p, op, v in filters]}],
        "returns": returns, **more})


def _query(services, language, reply, dataset="catalog"):
    inner = _Inner(reply)
    out = _run(QueryGraphDataTool(services, models=inner),
               {"question": "q", "dataset": dataset}, language)
    return out, inner


def _english_left(out, language):
    """The English names that are not also the page's, as values anywhere in `out`."""
    foreign = set(LABELS) - set(PAGE_NAMES[language])
    found = []

    def walk(value):
        if isinstance(value, dict):
            for part in value.values():
                walk(part)
        elif isinstance(value, list):
            for part in value:
                walk(part)
        elif value in foreign:
            found.append(value)
    walk(out)
    return found


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_row_of_a_search_has_the_name_of_the_page(services, language):
    rows = _filter(services, language)["items"]
    stored = services.filter_products(CTX, category=None, min_price=None, max_price=None)
    assert len(rows) == len(NAMES)
    assert rows == [{**row, "category": LABELS[row["category"]][LANGUAGES.index(language)]}
                    for row in stored]


def test_the_names_of_the_page_arrive_as_letters(services):
    run = {"ctx": json.dumps({"language": "pt-BR"})}
    assert "Câmeras" in FilterProductsTool(services).run({}, ctx=CTX, run=run)
    assert "Câmeras" in LookupProductFactTool(services).run({"name": "x"}, ctx=CTX, run=run)
    assert "Câmeras" in FilterProductsTool(services).run(
        {"category": "Cameras", "maxPrice": 1}, ctx=CTX, run=run)
    for reply in (_match(["p.category"]), "no json", _match(["p.name"], *CHEAP_CAMERAS)):
        assert "Câmeras" in QueryGraphDataTool(services, models=_Inner(reply)).run(
            {"question": "q", "dataset": "catalog"}, ctx=CTX, run=run)


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize(("returns", "more"), [
    (["p.category"], {}), (["p.name", "p.category"], {}), (["p.category", "p.price"], {}),
    (["p.category", "count(p)"], {}), (["count(p)", "p.category", "avg(p.price)"], {}),
    (["p.category"], {"order_by": "p.price"}), (["p.category", "p.name"], {"order_by": "p.price"})],
    ids=lambda value: "+".join(value) or "-")
def test_a_query_gives_the_names_of_the_page_whatever_it_returns(
        services, language, returns, more):
    out, _ = _query(services, language, _match(returns, limit=50, **more))
    english, _ = _query(services, None, _match(returns, limit=50, **more))
    assert {row["p.category"] for row in out["items"]} == set(PAGE_NAMES[language])
    assert {row["p.category"] for row in english["items"]} == set(LABELS)
    assert _english_left(out, language) == []
    name = dict(zip(LABELS, (labels[LANGUAGES.index(language)] for labels in LABELS.values()),
                    strict=True))
    key = json.dumps
    assert sorted(out["items"], key=key) == sorted(     # nothing else is touched
        ({**row, "p.category": name[row["p.category"]]} for row in english["items"]), key=key)


@pytest.mark.parametrize(("language", "first", "last"), [
    ("en", "Accessories", "Wearables"), ("pt-BR", "Acessórios", "Relógios e pulseiras"),
    ("es", "Accesorios", "Relojes y pulseras")])
def test_a_category_inside_a_figure_has_the_name_of_the_page(services, language, first, last):
    out, _ = _query(services, language, _match(["min(p.category)", "max(p.category)"]))
    assert out == {"items": [{"min(p.category)": first, "max(p.category)": last}]}


def test_a_product_that_is_called_like_a_category_keeps_its_name(catalogue, services):
    db.reference_graph(catalogue).query(
        "MATCH (p:Product {productId: $id}) SET p.name = 'Cameras'", {"id": MOUSE})
    out, _ = _query(services, "pt-BR", _match(["p.name", "p.category"], ("price", "=", 29.99)))
    assert out == {"items": [{"p.name": "Cameras", "p.category": "Periféricos"}]}


def test_a_product_is_searched_by_its_own_name_also_if_a_page_calls_a_category_so(
        catalogue, services):
    db.reference_graph(catalogue).query(
        "MATCH (p:Product {productId: $id}) SET p.name = 'Câmeras', "
        "p.nameNormalized = 'câmeras'", {"id": MOUSE})
    out, _ = _query(services, "pt-BR", _match(["p.price"], ("name", "=", "Câmeras")))
    assert out == {"items": [{"p.price": 29.99}]}


def test_an_unknown_category_that_is_left_out_leaves_everything_in(services):
    out, _ = _query(services, "pt-BR", _match(["count(p)"], ("category", "<>", "pulseiras")))
    assert out == {"items": [{"count(p)": len(NAMES)}]}


def test_an_empty_catalogue_is_not_given_as_the_list_of_all_categories(conn, wf_repo):
    services = Services(Repository(conn))
    out, inner = _query(services, "pt-BR", _match(["p.name"], ("category", "=", "Câmeras")))
    assert out == {"items": [], "finding": "no matching data found"}
    assert "Product.category is exactly" not in inner.asked[0][0]["content"]
    assert "categories" not in _filter(services, category="Câmeras")


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_inner_model_is_offered_the_names_of_the_page(services, language):
    _, inner = _query(services, language, "no json")
    [[system, _user]] = inner.asked
    assert (f"Product.category is exactly one of: {', '.join(PAGE_NAMES[language])}. "
            in system["content"])


@pytest.mark.parametrize("spelled", [str, str.upper, lambda label: f" {label}  "],
                         ids=["as shown", "upper", "blanks"])
@pytest.mark.parametrize(("category", "label"), ALL_LABELS)
def test_the_inner_model_can_filter_by_every_name_of_the_pages(
        services, category, label, spelled):
    expected = {row["name"] for row in services.filter_products(
        CTX, category=category, min_price=None, max_price=None)}
    for number, language in enumerate(LANGUAGES):
        out, _ = _query(services, language, _match(
            ["p.name", "p.category"], ("category", "=", spelled(label))))
        assert {row["p.name"] for row in out["items"]} == expected
        assert {row["p.category"] for row in out["items"]} == {LABELS[category][number]}


@pytest.mark.parametrize(("language", "label"), [
    ("en", "Cameras"), ("pt-BR", "Câmeras"), ("es", "Cámaras")])
def test_a_category_can_be_left_out_and_counted_by_the_name_of_the_page(
        services, language, label):
    others, _ = _query(services, language, _match(["p.category"], ("category", "<>", label)))
    assert {row["p.category"] for row in others["items"]} == set(PAGE_NAMES[language]) - {label}
    count, _ = _query(services, language, _match(["count(p)"], ("category", "=", label)))
    assert count["items"][0]["count(p)"] == len(services.filter_products(
        CTX, category="Cameras", min_price=None, max_price=None)) > 0


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("reply", [
    _match(["p.name"], ("category", "=", "pulseiras")),
    _match(["p.name"], ("name", "=", "pulseiras")),
    _match(["p.name"], ("nameNormalized", "=", "pulseiras"), ("price", "<=", 100)),
    # A count is a row, and "0" reads like "the shop has none".
    _match(["count(p)"], ("category", "=", "pulseiras")),
    _match(["avg(p.price)"], ("name", "=", "pulseiras")),
    _match(["p.name"], ("category", "=", 7))],
    ids=["category", "name", "normalized name", "count", "average", "number"])
def test_a_word_of_a_query_that_did_not_match_denies_nothing(services, language, reply):
    out, _ = _query(services, language, reply)
    assert out == {"items": [], "finding": NOT_WRITTEN_LIKE, "hint": MISS_HINT,
                   "categories": PAGE_NAMES[language], "catalog": CATALOG_NAMES}


@pytest.mark.parametrize("reply", ["no json", _match(["p.colour"]), _match([])],
                         ids=["no json", "unknown property", "no returns"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_a_question_that_became_no_search_denies_nothing(services, language, reply):
    out, _ = _query(services, language, reply)
    assert out == {"items": [], "finding": NOT_SEARCHED, "hint": MISS_HINT,
                   "categories": PAGE_NAMES[language], "catalog": CATALOG_NAMES}


def test_an_empty_result_of_another_dataset_denies_nothing(services):
    out, _ = _query(services, "pt-BR", _match(
        ["p.name"], ("name", "=", "pulseiras"), label="Entity"), dataset="knowledge_base")
    assert out == {"items": [], "finding": NOT_THERE, "hint": MISS_HINT,
                   "categories": PAGE_NAMES["pt-BR"], "catalog": CATALOG_NAMES}
    assert _query(services, "pt-BR", "", dataset="shop")[0] == {
        "items": [], "finding": NOT_SEARCHED, "hint": MISS_HINT,
        "categories": PAGE_NAMES["pt-BR"], "catalog": CATALOG_NAMES}


@pytest.mark.parametrize("filters", [
    [("price", "<", 1)], [("category", "<>", "Câmeras"), ("price", "<", 1)],
    [("name", "=", "Wireless Mouse Pro"), ("price", "<", 1)]])
def test_a_query_emptied_by_its_price_says_so(services, filters):
    out, _ = _query(services, "pt-BR", _match(["p.name"], *filters))
    assert out == {"items": [], "finding": "no matching data found"}


CHEAP_CAMERAS = [("category", "=", "Cámaras"), ("price", "<", 1)]


@pytest.mark.parametrize(("returns", "items"), [
    (["p.name"], []), (["p.category", "count(p)"], []), (["count(p)"], [{"count(p)": 0}]),
    (["min(p.price)"], [{"min(p.price)": None}])])
@pytest.mark.parametrize(("language", "name"), [
    ("en", "Cameras"), ("pt-BR", "Câmeras"), ("es", "Cámaras")])
def test_a_category_that_a_price_emptied_in_a_query_is_still_there(
        services, language, name, returns, items):
    for filters in (CHEAP_CAMERAS, CHEAP_CAMERAS[::-1]):
        out, _ = _query(services, language, _match(returns, *filters))
        assert out == {"items": items, "category": name, "finding": NOTHING_FITS}


def test_a_count_of_nothing_without_a_category_stays_a_count(services):
    out, _ = _query(services, "pt-BR", _match(["count(p)"], ("price", "<", 1)))
    assert out == {"items": [{"count(p)": 0}]}


@pytest.mark.parametrize("returns", [["p.name"], ["count(p)"]])
@pytest.mark.parametrize("language", LANGUAGES)
def test_two_categories_in_one_query_deny_nothing(services, language, returns):
    """No product is in both, so the inner model asked for something that cannot be."""
    out, _ = _query(services, language, _match(
        returns, ("category", "=", "Câmeras"), ("category", "=", "Storage")))
    assert out == {"items": [], "finding": NOT_SEARCHED, "hint": MISS_HINT,
                   "categories": PAGE_NAMES[language], "catalog": CATALOG_NAMES}


def test_one_category_by_two_of_its_names_is_one(services):
    out, _ = _query(services, "pt-BR", _match(
        ["p.category"], ("category", "=", "Câmeras"), ("category", "=", "Cameras")))
    assert out == {"items": [{"p.category": "Câmeras"}]}


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_product_that_is_not_found_brings_the_names_of_the_page(services, language):
    out = _run(LookupProductFactTool(services), {"name": "pulseiras"}, language)
    assert out == {
        "found": False,
        "hint": "no product is written exactly like that; this does not mean that the shop lacks "
                "it; if the customer means a product of the catalog list, use its productId, or "
                "call lookup_product_fact again with its exact name to get its price and "
                "details; if the customer means a kind of product, call filter_products with the "
                "name in the categories list that fits, and with the price limits and badge the "
                "customer asked for; if neither list has what the customer means, the shop does "
                "not sell it",
        "categories": PAGE_NAMES[language], "catalog": services.catalog_index(CTX)}


def test_queries_outside_the_shop_keep_the_answers_they_had(services):
    miss = {"items": [], "finding": QUERY_CATALOG_MISS_FINDING, "hint": QUERY_CATALOG_MISS_HINT,
            "categories": list(LABELS)}
    for word in ("pulseiras", "Câmeras", "cameras"):
        assert _query(services, None, _match(["p.name"], ("category", "=", word)))[0] == miss
    assert _query(services, None, _match(["count(p)"], ("category", "=", "Câmeras")))[0] == {
        "items": [{"count(p)": 0}]}
    nothing = {"items": [], "finding": "no matching data found"}
    cheap = [("category", "=", "Cameras"), ("price", "<", 1)]
    two = [("category", "=", "Cameras"), ("category", "=", "Storage")]
    for filters in (cheap, two):
        assert _query(services, None, _match(["p.name"], *filters))[0] == nothing
        assert _query(services, None, _match(["count(p)"], *filters))[0] == {
            "items": [{"count(p)": 0}]}
    assert _filter(services, None, category="Cameras", maxPrice=1) == {
        "items": [], "finding": "no matching products found"}
    assert _query(services, None, "no json")[0] == nothing
    assert _query(services, None, _match(["p.colour"]))[0] == nothing
    assert _query(services, None, _match(["p.name"], ("name", "=", "x"), label="Entity"),
                  dataset="knowledge_base")[0] == nothing
    assert _query(services, None, "", dataset="shop")[0] == {
        "items": [], "finding": "unknown dataset"}


def test_a_catalogue_without_labels_keeps_its_own_names_in_a_query(catalogue, services):
    db.reference_graph(catalogue).query("MATCH (t:ProductText) DETACH DELETE t")
    out, inner = _query(services, "pt-BR", _match(["p.category"], ("category", "=", "CAMERAS")))
    assert out == {"items": [{"p.category": "Cameras"}]}
    assert ", ".join(LABELS) in inner.asked[0][0]["content"]
    page = _run(LookupProductFactTool(services), {"name": NAMES[MOUSE]}, "pt-BR")
    assert page["category"] == "Peripherals" and "categoryLabel" not in page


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


# ── who tells the customer what a tool did ───────────────────────────────────

ORDER = {"orderId": "o1", "status": "placed", "lines": [{"productId": MOUSE}], "total": 5.0}
CART = {"items": [], "subtotal": 0.0, "shipping": 0.0, "total": 0.0}


class Outcomes:
    """Services that answer every call of the tools below, without a graph."""

    def __init__(self, order=ORDER, placed="placed"):
        self._order, self._placed = order, placed

    def get_cart(self, _ctx):
        return CART

    def add_cart_item(self, _ctx, *, product_id, quantity):
        return {"productId": product_id, "quantity": quantity} if product_id == MOUSE else None

    remove_cart_item = add_cart_item

    def clear_cart(self, _ctx):
        return None

    def place_order(self, _ctx):
        return {"outcome": self._placed, "order": self._order}

    def get_current_order(self, _ctx):
        return self._order

    def save_profile(self, _ctx, *, name, delivery_address):
        return {"name": name, "deliveryAddress": delivery_address}


def _raw(tool, arguments, language):
    return tool.run(arguments, ctx=CTX, run={"ctx": json.dumps({"language": language})})


SHOWN_CALLS = [
    (ViewCartTool, {}), (AddToCartTool, {"productId": MOUSE}),
    (RemoveFromCartTool, {"productId": MOUSE}), (ClearCartTool, {}), (PlaceOrderTool, {}),
    (ViewOrderTool, {}),
]


@pytest.mark.parametrize(("tool", "arguments"), SHOWN_CALLS, ids=lambda v: getattr(v, "name", ""))
def test_the_agent_of_the_shop_is_told_that_the_shop_shows_the_result(tool, arguments):
    in_shop = json.loads(_raw(tool(Outcomes()), arguments, "es"))
    elsewhere = json.loads(_raw(tool(Outcomes()), arguments, None))
    assert list(in_shop.items())[-1] == ("note", SHOWN)
    assert in_shop == {**elsewhere, "note": SHOWN} and "note" not in elsewhere


def test_after_an_address_the_next_step_can_be_the_order():
    """The shop asks for the address to place the order, so the agent must not stop there."""
    arguments, tool = {"deliveryAddress": "Elm 1"}, SaveProfileTool(Outcomes())
    in_shop, elsewhere = (json.loads(_raw(tool, arguments, language)) for language in ("en", None))
    assert in_shop == {**elsewhere, "note": SAVED} and "note" not in elsewhere


@pytest.mark.parametrize("outcome", ["empty", "cart_changed"])
def test_an_order_that_was_not_placed_ends_with_the_same_words(outcome):
    tool = PlaceOrderTool(Outcomes(placed=outcome))
    assert _raw(tool, {}, "en") == f"{_raw(tool, {}, None)} {SHOWN}"


@pytest.mark.parametrize(("tool", "arguments"), [
    (AddToCartTool, {"productId": "x"}), (RemoveFromCartTool, {"productId": "x"}),
    (SaveProfileTool, {"name": "Ada"}), (SaveProfileTool, {"deliveryAddress": "  "})])
def test_what_the_shop_does_not_show_has_no_such_note(tool, arguments):
    assert "note" not in json.loads(_raw(tool(Outcomes()), arguments, "en"))


def test_the_latest_order_can_be_read():
    out = json.loads(_raw(ViewOrderTool(Outcomes()), {}, None))
    assert out == {"found": True, **ORDER}
    out = json.loads(_raw(ViewOrderTool(Outcomes(order=None)), {}, "en"))
    assert out == {"found": False, "reason": "the customer has no order yet", "note": SHOWN}
    assert ViewOrderTool(None).schema["function"]["parameters"]["properties"] == {}


def test_view_order_says_that_returns_and_the_warranty_are_not_its_matter():
    description = ViewOrderTool(None).schema["function"]["description"]
    assert "latest order" in description and "cancels nothing" in description
    assert "Not for returns or the warranty" in description
