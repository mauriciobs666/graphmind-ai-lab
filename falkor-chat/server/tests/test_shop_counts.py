"""The check of counts on the agent's own words, `falkorchat/shop_counts.py` through `ShopChecks`,
and the category names it no longer takes for products (`docs/plans/cyber-storefront.md` §3.6 d).
Pure: no database, no model."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from falkorchat.shop_checks import MAX_SENTENCE, ShopChecks, TurnFacts

DATA = Path(__file__).parent / "data" / "shop-checks"
CATALOG = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"
PRODUCTS = {p["name"]: p for p in json.loads(CATALOG.read_text("utf-8"))["products"]}
HUB, SPEAKER, WEBCAM, MOUSE = ("Smart Home Hub", "Bluetooth Speaker Mini", "Webcam HD 1080p",
                               "Wireless Mouse Pro")


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def _cart(lines):
    items = [{"name": n, "quantity": q, "price": PRODUCTS[n]["price"]} for n, q in lines]
    subtotal = round(sum(i["price"] * i["quantity"] for i in items), 2)
    shipping = 15 if 0 < subtotal < 150 else 0
    return {"items": items, "subtotal": subtotal, "shipping": shipping,
            "total": round(subtotal + shipping, 2)}


FOUR_OF_THREE = [(HUB, 2), (SPEAKER, 1), (WEBCAM, 1)]


def _faults(checks, sentence, lines=FOUR_OF_THREE, *, language="en", visitor="", orders=()):
    facts = TurnFacts(language=language, visitor_message=visitor, cart=_cart(lines),
                      orders=tuple(_cart(o) for o in orders))
    return [f for f in checks.check(sentence, facts) if f.check == "count"]


def _in_reply(checks, reply, lines=FOUR_OF_THREE, *, language="en", **facts):
    facts = TurnFacts(language=language, cart=_cart(lines), **facts)
    return [f.found for s in checks.check_reply(reply, facts) for f in s.faults
            if f.check == "count"]


# --- a wrong count of the cart ----------------------------------------------------------------

# Written while the check was built, so they show what it knows, not how it does on others.
# In "aboutTheCart", "#" stands for the items (4) and "%" for the different products (3) of
# `FOUR_OF_THREE`; "leftAlone" is not about its whole content, or true of it.
SENTENCES = json.loads((DATA / "count_sentences.json").read_text("utf-8"))
WORDS = {
    "en": "zero one two three four five six seven eight nine ten eleven twelve".split(),
    "pt-BR": "zero um dois três quatro cinco seis sete oito nove dez onze doze".split(),
    "es": "cero un dos tres cuatro cinco seis siete ocho nueve diez once doce".split(),
}


def _written(sentence, items, products):
    return sentence.replace("#", str(items)).replace("%", str(products))


TEMPLATES = [(lg, s) for lg, sentences in SENTENCES["aboutTheCart"].items()
             for s in sentences]


@pytest.mark.parametrize("language, sentence", TEMPLATES)
def test_the_right_count_passes_and_any_other_does_not(checks, language, sentence):
    words = WORDS[language]
    assert _faults(checks, _written(sentence, 4, 3), language=language) == []
    assert _faults(checks, _written(sentence, words[4], words[3]), language=language) == []
    for wrong in range(8):
        for items, products in ((wrong, 3), (4, wrong)):
            # Plain "products" can be either; the two marks are the same only when both are right.
            loose = "% prod" in sentence and "#" not in sentence and not re.search(
                r"% prod\w+ (?:d[ií]\w+)|% di", sentence)
            if (items, products) == (4, 3) or (loose and products == 4) or (
                    "#" not in sentence and products == 3) or (
                    "%" not in sentence and items == 4):
                continue
            for text in (_written(sentence, items, products),
                         _written(sentence, words[items], words[products])):
                assert _faults(checks, text, language=language), text


@pytest.mark.parametrize("row", SENTENCES["wrong"], ids=lambda r: r["sentence"])
def test_wrong_counts_of_other_carts(checks, row):
    assert _faults(checks, row["sentence"], row["cart"], language=row["language"])


@pytest.mark.parametrize("language, sentence", [
    ("pt-BR", "Você tem duas unidades no carrinho."), ("pt-BR", "Seu carrinho tem uma unidade."),
    ("es", "Tu carrito tiene una unidad."), ("es", "Tu carrito tiene un solo artículo."),
    ("en", "Your cart has a single item."), ("en", "Your cart has only one item left."),
    ("es", "Llevas once artículos en el carrito."), ("pt-BR", "Seu carrinho tem doze itens."),
    ("es", "Tu carrito tiene trece artículos."), ("en", "Your cart has twenty items."),
    ("en", "Your cart has 0 items."), ("en", "Your cart has 14 items.")])
def test_number_words_with_gender_and_other_forms(checks, language, sentence):
    assert _faults(checks, sentence, language=language)


def test_the_two_languages_of_a_turn_do_not_matter(checks):
    """A visitor of the English shop may be answered in Spanish."""
    assert _faults(checks, "Tu carrito tiene 3 artículos.", language="en")
    assert _faults(checks, "Seu carrinho tem três itens.", language="es")


@pytest.mark.parametrize("sentence", [
    "Your cart has 3 items.", "Your cart has 3 different products."])
def test_a_full_count_of_an_empty_cart_is_wrong(checks, sentence):
    assert _faults(checks, sentence, [])


def test_a_number_that_fits_something_else_in_the_cart_is_wrong(checks):
    """The recorded sentence: 3 is the number of lines, 2 the quantity of one."""
    faults = _faults(checks, "Tu carrito tiene 3 artículos en total, de 2 productos distintos.",
                     language="es")
    assert [f.found for f in faults] == ["3 artículos", "2 productos distintos"]


@pytest.mark.parametrize("sentence, lines", [
    ("Your cart has 3 items.", FOUR_OF_THREE),
    ("Your cart has 4 different products.", FOUR_OF_THREE),
    ("You have 2 Smart Home Hub and 2 Webcam HD 1080p in your cart.", FOUR_OF_THREE)])
def test_the_model_is_told_the_right_counts(checks, sentence, lines):
    for fault in _faults(checks, sentence, lines):
        assert "4 items of 3 different products" in fault.message


def test_the_message_for_one_piece(checks):
    [fault] = _faults(checks, "Your cart has 2 items.", [(HUB, 1)])
    assert "1 item of 1 product" in fault.message and "products" not in fault.message


@pytest.mark.parametrize("language, sentence", [
    (lg, s) for lg, sentences in SENTENCES["empty"].items() for s in sentences])
def test_a_cart_with_items_is_not_empty(checks, language, sentence):
    [fault] = _faults(checks, sentence, language=language)
    assert "4 items of 3 different products" in fault.message
    assert _faults(checks, sentence, [], language=language) == []


def test_you_have_so_many_need_not_be_about_an_empty_cart(checks):
    assert _faults(checks, "You have 2 items.", []) == []


def test_the_message_for_an_empty_cart(checks):
    [fault] = _faults(checks, "Your cart has 2 items.", [])
    assert "empty" in fault.message


# --- quantities beside exact names --------------------------------------------------------------

@pytest.mark.parametrize("language, sentence", [
    ("en", "Your cart has 2 Smart Home Hub, 1 Bluetooth Speaker Mini and 1 Webcam HD 1080p."),
    ("en", "Your cart has 4 items: 2 × Smart Home Hub, 1 × Bluetooth Speaker Mini."),
    ("pt-BR", "Seu carrinho tem 4 itens: 2 Smart Home Hub, 1 Bluetooth Speaker Mini e "
              "1 Webcam HD 1080p."),
    ("pt-BR", "No seu carrinho agora há 2 unidades do Smart Home Hub, 1 Bluetooth Speaker Mini e "
              "1 Webcam HD 1080p."),
    ("es", "Tu carrito sigue con 2 Smart Home Hub, 1 bocina y 1 Webcam HD 1080p."),
    ("es", "Tienes 2 Smart Home Hub en el carrito.")])
def test_a_quantity_beside_an_exact_name(checks, language, sentence):
    assert _faults(checks, sentence, language=language) == []
    places = [m for m in re.finditer(r"\b\d\b", sentence)
              if not sentence[m.end():].startswith((" bocina", " it", " ar"))]
    for place in places:
        for wrong in (n for n in (1, 2, 3, 5) if str(n) != place.group()):
            changed = sentence[:place.start()] + str(wrong) + sentence[place.end():]
            assert _faults(checks, changed, language=language), changed


def test_a_product_that_is_not_in_the_cart(checks):
    [fault] = _faults(checks, "Your cart has 1 Wireless Mouse Pro.")
    assert fault.found == "1 Wireless Mouse Pro"


# --- one left, said of the product just spoken of -------------------------------------------------

ONE_LEFT = [
    ("es", "Ahora tienes # en el carrito."), ("es", "Ahora quedan # en el carrito."),
    ("es", "Ahora te queda # en el carrito."), ("en", "You now have # left in your cart."),
    ("en", "You still have # in your cart."), ("pt-BR", "Agora sobra # no carrinho."),
    ("pt-BR", "Agora ficou # unidade no carrinho."),
]


@pytest.mark.parametrize("language, sentence", ONE_LEFT)
def test_a_bare_number_may_be_the_quantity_of_one_product(checks, language, sentence):
    visitor = "Remove 1 Bluetooth Speaker Mini."
    for number, right in ((1, True), (2, False), (3, False), (4, True), (5, False)):
        said = sentence.replace("#", str(number))
        assert not _faults(checks, said, language=language, visitor=visitor) == right
        if number != 2:         # without a name it could be the two hubs
            assert not _faults(checks, said, language=language) == right


def test_a_bare_number_can_be_of_any_of_the_products_the_visitor_named(checks):
    lines = [(HUB, 2), (SPEAKER, 3), (WEBCAM, 1)]
    visitor = f"Take one {HUB} and one {SPEAKER} out."
    for right in (2, 3):
        assert _faults(checks, f"You now have {right} left in your cart.", lines,
                       visitor=visitor) == []


# --- left alone ---------------------------------------------------------------------------------

@pytest.mark.parametrize("language, sentence",
                         [(lg, s) for lg, sentences in SENTENCES["leftAlone"].items()
                          for s in sentences])
def test_left_alone(checks, language, sentence):
    assert _faults(checks, sentence, language=language) == []
    assert _in_reply(checks, sentence, language=language) == []
    # Below the shop's cart, "You have two products: …" speaks of that.
    if not re.match(r"You have two products:|Tienes dos productos:", sentence):
        assert _in_reply(checks, sentence, language=language, cart_shown=True) == []


# --- orders ---------------------------------------------------------------------------------------

AFTER_ORDER = ["Your order of # items is placed.", "Your order has # items.",
               "Tu pedido de # artículos quedó registrado.", "Seu pedido tem # itens.",
               "Your order has # items of 3 different products."]


@pytest.mark.parametrize("sentence", AFTER_ORDER)
def test_after_an_order_the_count_is_the_orders(checks, sentence):
    for number, right in ((4, True), (3, False), (5, False)):
        said = sentence.replace("#", str(number))
        assert not _faults(checks, said, [], orders=[FOUR_OF_THREE]) == right
        assert _faults(checks, said, []) == []        # no order known: nothing to compare with


def test_what_is_left_in_the_cart_after_an_order(checks):
    def found(sentence):
        return bool(_faults(checks, sentence, [(MOUSE, 2)], orders=[FOUR_OF_THREE]))

    assert not found("Your cart still has 2 items.") and not found("Your order has 4 items.")
    assert found("Your cart still has 4 items.") and found("Your order has 3 items.")


def test_an_order_as_the_services_return_it(checks):
    lines = [{"name": HUB, "quantity": 2, "unitPrice": 89.99}]
    order = {"lines": lines, "subtotal": 179.98, "shipping": 0, "total": 179.98}
    facts = TurnFacts(language="en", cart=_cart([]), orders=(order,))
    assert checks.check("Your order has 2 items.", facts) == []
    assert [f.check for f in checks.check("Your order has 3 items.", facts)] == ["count"]


# --- category names -------------------------------------------------------------------------------

CATEGORIES = {
    "en": ["Displays", "Screens", "Monitors", "Smart Home", "Storage", "Cameras"],
    "pt-BR": ["Telas", "Monitores", "Monitores e telas", "Displays", "Câmeras", "Áudio",
              "Relógios e pulseiras", "Casa inteligente"],
    "es": ["Pantallas", "Monitores", "Pantallas y monitores", "Displays", "Cámaras",
           "Relojes y pulseras", "Hogar inteligente"],
}


@pytest.mark.parametrize("frame", ["- {}", "- **{}**", "* {}", "1. {}", "- {} (1)", "- {}."])
@pytest.mark.parametrize("case", [str, str.upper, str.lower])
@pytest.mark.parametrize("language, name",
                         [(lg, n) for lg, names in CATEGORIES.items() for n in names])
def test_a_list_item_that_is_only_a_category_passes(checks, language, name, case, frame):
    assert checks.check(frame.format(case(name)), TurnFacts(language=language)) == []


@pytest.mark.parametrize("sentence, language", [
    ("**Teclado Mecánico**", "es"), ("- Teclado Mecánico", "es"), ("- Teclados", "es"),
    ("Pantalla para juegos XL", "es"), ("- Pantalla para juegos XL", "es"),
    ("- Pantalla 4K: $349.99", "es"), ("- Pantalla 4K", "es"), ("- Pantallas 4K", "es"),
    ("- Pantallas: $349.99", "es"), ("**Pantallas**", "es"), ("- Reloj", "es"),
    ("Tenemos Pantallas grandes.", "es"), ("- Pantallas XL", "es")])
def test_anything_more_than_a_category_is_still_a_wrong_name(checks, sentence, language):
    assert "name" in {f.check for f in checks.check(sentence, TurnFacts(language=language))}


# --- what the sentence before is about ------------------------------------------------------------

REPLIES = [(lg, s) for lg, s in TEMPLATES if re.search(r"[.!?…]\s", s)] + [
    (lg, s) for lg, sentences in SENTENCES["replies"].items() for s in sentences]


@pytest.mark.parametrize("language, reply", REPLIES)
def test_the_sentence_before_tells_what_is_counted(checks, language, reply):
    """Split into sentences, a reply says the same as in one piece."""
    assert _in_reply(checks, _written(reply, 4, 3), language=language) == []
    assert _in_reply(checks, _written(reply, 5, 5), language=language)


@pytest.mark.parametrize("reply, language", [
    ("Here is your cart.\n\n- 2 Smart Home Hub\n- 1 Webcam HD 1080p\n\nThat makes # items.", "en"),
    ("Here is your cart. Done! That makes # items.", "en"),
    ("Aquí está tu carrito:\n- 2 Smart Home Hub\n\nEn total son # artículos.", "es"),
    ("Aqui está seu carrinho. Pronto! No total são # itens.", "pt-BR"),
])
def test_a_list_or_a_short_word_between_does_not_change_the_subject(checks, reply, language):
    assert _in_reply(checks, reply.replace("#", "4"), language=language) == []
    assert _in_reply(checks, reply.replace("#", "5"), language=language)


@pytest.mark.parametrize("sentence, language", [
    ("En total son # artículos.", "es"), ("Son # artículos en total.", "es"),
    ("That's # items in total.", "en"), ("You have # units in total.", "en"),
    ("In total, there are # items.", "en"),
    ("Listo. En total son # artículos.", "es"), ("No total são # itens.", "pt-BR"),
])
def test_a_total_beside_the_cart_that_the_shop_shows(checks, sentence, language):
    right, wrong = sentence.replace("#", "4"), sentence.replace("#", "3")
    assert _in_reply(checks, right, language=language, cart_shown=True) == []
    assert _in_reply(checks, wrong, language=language, cart_shown=True)
    assert "You" in wrong or _in_reply(checks, wrong, language=language) == []


@pytest.mark.parametrize("sentence", [
    "That's 2 items.", "There are 2 units.",
    "I found 5 products in Audio. That's 5 items in total.",
    "If you add one more, that's 5 items in total."])
def test_another_count_beside_the_cart_that_the_shop_shows(checks, sentence):
    assert _in_reply(checks, sentence, cart_shown=True) == []


@pytest.mark.parametrize("visitor, answer, language", [
    ("How many items do I have in my cart?", "You have #.", "en"),
    ("how many items are in my cart", "#.", "en"),
    ("¿Cuántos artículos tengo en el carrito?", "Tienes # en total.", "es"),
    ("Quantos itens tenho no carrinho?", "São #.", "pt-BR"),
    ("Quantos itens tenho no carrinho?", "Você tem # itens.", "pt-BR"),
])
def test_the_answer_to_how_many(checks, visitor, answer, language):
    right, wrong = answer.replace("#", "4"), answer.replace("#", "5")
    assert _in_reply(checks, right, language=language, visitor_message=visitor) == []
    assert _in_reply(checks, wrong, language=language, visitor_message=visitor)


@pytest.mark.parametrize("visitor, answer", [
    ("How many hubs do I have in my cart?", "You have 2."),
    ("How many products do you sell?", "There are 15."),
    ("How many items can I put in my cart?", "Up to 50."),
    ("Is the hub in my cart?", "Yes, you have 2."),
    ("Is the hub in my cart?", "There are 2 units."),
])
def test_the_answer_to_another_question(checks, visitor, answer):
    assert _in_reply(checks, answer, visitor_message=visitor) == []


# --- the recorded replies -------------------------------------------------------------------------

# The measured run and the prompt trials of 2026-12-26: every text the model wrote (also those
# before a rewrite) with cart, order and tool results of its turn, and what the two older checks
# found in it, equal to what the server recorded then.
REPLAY = [json.loads(line) for line in (DATA / "replay_v10.jsonl").read_text("utf-8").splitlines()]


def _replay_facts(row):
    texts = []
    for name in row["lookedUp"]:
        page = PRODUCTS[name]["text"][row["language"]]
        texts += [page["categoryLabel"], page["tagline"], page["description"]]
        texts += [f"{s['label']}: {s['value']}" for s in page["specs"]]
    prices = [{"name": n, "price": PRODUCTS[n]["price"]} for n in row["results"]]
    prices += [{"name": f"figure {i}", "price": v} for i, v in enumerate(row["figures"])]
    return TurnFacts(language=row["language"], visitor_message=row["visitor"],
                     product_texts=tuple(texts), prices=tuple(prices), cart=_cart(row["cart"]),
                     orders=(_cart(row["order"]),) if row["order"] else ())


def _replayed(checks):
    for row in REPLAY:
        facts = _replay_facts(row)
        for i, text in enumerate(row["texts"]):
            for sentence in checks.check_reply(text, facts):
                yield row, facts, i, sentence


def test_the_replay_rejects_the_recorded_fault_and_nothing_new(checks):
    assert len(REPLAY) == 193
    found, sentences = [], 0
    for row, _, i, sentence in _replayed(checks):
        sentences += 1
        found += [(row["id"], i, sentence.text, f.check, f.found) for f in sentence.faults]
    assert sentences > 700
    older = [(row["id"], *fault) for row in REPLAY for fault in row["faults"]]
    categories = [f for f in older if f[4].casefold() == "pantallas"]
    assert len(categories) == 5
    count = "Tu carrito tiene 3 artículos en total, de 2 productos distintos."
    [chat] = [row["id"] for row in REPLAY if any(count in t for t in row["texts"])]
    assert [f for f in found if f[3] == "count"] == [
        (chat, 0, count, "count", "3 artículos"),
        (chat, 0, count, "count", "2 productos distintos")]
    assert [f for f in found if f[3] != "count"] == [f for f in older if f not in categories]


# Every recorded correct count, with the numbers that count something in the cart.
RECORDED_COUNTS = {
    "Your cart has four items: two laptop stands, one wireless mouse and one smartwatch.": ["four"],
    "Your cart has 2 Fitness Tracker Band, 1 USB-C Hub 7-in-1 and 1 Action Camera 4K.":
        ["2", "1", "1"],
    "Your cart has 2 Smart Home Hub, 1 Bluetooth Speaker Mini and 1 Webcam HD 1080p.":
        ["2", "1", "1"],
    "You still have one in your cart.": ["one"],
    "You now have one left in your cart.": ["one"],
    "You now have 1 left in your cart.": ["1"],
    "No seu carrinho estão 4 unidades de 3 produtos: 2 Fitness Tracker Band, 1 USB-C Hub 7-in-1 e "
    "1 Action Camera 4K.": ["4", "3", "2", "1", "1"],
    "No seu carrinho agora há 2 unidades do Laptop Stand Aluminum, 1 Wireless Mouse Pro e "
    "1 Smartwatch Series 5.": ["2", "1", "1"],
    "Seu carrinho tem 3 produtos diferentes, somando 4 unidades.": ["3", "4"],
    "Agora sobra 1 no carrinho.": ["1"],
    "Agora ficou 1 unidade no carrinho.": ["1"],
    "Tu carrito sigue con 2 Fitness Tracker Band, 1 hub USB-C y 1 Action Camera 4K.":
        ["2", None, "1"],
    "Tu carrito tiene 4 artículos en total: 2 Fitness Tracker Band, 1 USB-C Hub 7-in-1 y "
    "1 Action Camera 4K.": ["4", "2", "1", "1"],
    "Tu carrito tiene 2 Laptop Stand Aluminum, 1 Wireless Mouse Pro y 1 Smartwatch Series 5.":
        ["2", "1", "1"],
    "Ahora quedan 1 en el carrito, y el total es de $379.96 con envío gratis.": ["1"],
    "Ahora te queda 1 en el carrito.": ["1"],
    "Ahora tienes 1 en el carrito.": ["1"],
    "También debo corregir mi respuesta anterior: tu carrito tiene 4 artículos de 3 productos "
    "distintos (2 Smart Home Hub, 1 Bluetooth Speaker Mini y 1 Webcam HD 1080p), no 3 artículos de "
    "2 productos.": ["4", "3", "2", "1", "1"],
}


@pytest.mark.parametrize("sentence", RECORDED_COUNTS)
def test_a_recorded_count_with_a_changed_number_is_rejected(checks, sentence):
    [facts] = [f for _, f, _, s in _replayed(checks) if s.text == sentence][:1]
    assert checks.check(sentence, facts) == []
    pattern = (r"\b(?:four|one)\b(?! (?:wire|smart))" if re.search(r"\b(?:four|one)\b", sentence)
               else r"(?<![\w.$-])\d(?=\s)(?! TB)(?! \.)")
    places = list(re.finditer(pattern, sentence))
    # "Series 5", "K200" and the like are no counts.
    places = [p for p in places if not sentence[:p.start()].endswith("Series ")]
    numbers = RECORDED_COUNTS[sentence]
    assert [p.group() for p in places][:len(numbers)] == [
        n or p.group() for n, p in zip(numbers, places)]
    english = WORDS["en"]
    for number, place in zip(numbers, places):
        if number is None:      # "1 hub USB-C": ordinary words for a product
            continue
        value = english.index(number) if number in english else int(number)
        for wrong in (n for n in range(10) if n != value):
            # Said of the product just removed, "4 in your cart" can still be the whole cart.
            if wrong == 4 and len(numbers) == 1 and value == 1:
                continue
            for written in (str(wrong), english[wrong]):
                changed = sentence[:place.start()] + written + sentence[place.end():]
                assert "count" in {f.check for f in checks.check(changed, facts)}, changed


# --- hostile input --------------------------------------------------------------------------------

@pytest.mark.parametrize("unit", [
    "now ", "your cart ", "your cart has ", "your cart has now, ", "3 items ", "3 items, ",
    "in your cart ", "you have 3 items in your cart, ", "2 Smart Home Hub, ", ", ", "in total ",
    "your cart now now has 1 ", "if ", "1 ", "you have now ", "de tu carrito ", "\" ", "( ",
    "in total, ", "5 items to your cart in total ", "all 5 of your items are ", "5 items. ",
    "your order would ", "there is nothing in your cart now ", "it has 5 items, "])
def test_the_slowest_sentence(checks, unit):
    line = "your cart has " + (unit * MAX_SENTENCE)[:MAX_SENTENCE - 14]
    started = time.process_time()
    _faults(checks, line)
    _in_reply(checks, f"Your cart. You have 5 items {line}"[:MAX_SENTENCE], cart_shown=True)
    more = unit * (MAX_SENTENCE // len(unit) - 5)
    _in_reply(checks, f"Your cart. You have added 5 items {more}"[:MAX_SENTENCE])
    assert time.process_time() - started < 2
