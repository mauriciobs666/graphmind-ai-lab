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


def _after_removal(text):
    """A cart of as many items, without the speaker if the text says that it was taken out."""
    gone = re.search(r"(?:removed|Tirei|Retirei|Removi|Quité) \w+ (?:speaker|caixa|parlante)", text)
    return [(HUB, 2), (MOUSE, 1), (WEBCAM, 1)] if gone else FOUR_OF_THREE


def _written(sentence, items, products):
    return sentence.replace("#", str(items)).replace("%", str(products))


TEMPLATES = [(lg, s) for lg, sentences in SENTENCES["aboutTheCart"].items()
             for s in sentences]


@pytest.mark.parametrize("language, sentence", TEMPLATES)
def test_the_right_count_passes_and_any_other_does_not(checks, language, sentence):
    words, lines = WORDS[language], _after_removal(sentence)
    assert _faults(checks, _written(sentence, 4, 3), lines, language=language) == []
    assert _faults(checks, _written(sentence, words[4], words[3]), lines, language=language) == []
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
                assert _faults(checks, text, lines, language=language), text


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
    faults = _faults(checks, sentence, language=language)
    assert faults and all("4 items of 3 different products" in f.message for f in faults)
    assert _faults(checks, sentence, [], language=language) == []


def test_you_have_so_many_need_not_be_about_an_empty_cart(checks):
    assert _faults(checks, "You have 2 items.", []) == []


def test_the_message_for_an_empty_cart(checks):
    [fault] = _faults(checks, "Your cart has 2 items.", [])
    assert "empty" in fault.message


# --- quantities beside exact names --------------------------------------------------------------

@pytest.mark.parametrize("language, sentence", [
    ("en", "Your cart has 2 Smart Home Hub, 1 Bluetooth Speaker Mini and 1 Webcam HD 1080p."),
    ("en", "Your cart has 4 items: 2 × Smart Home Hub, 1 × Bluetooth Speaker Mini, "
           "1 × Webcam HD 1080p."),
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


@pytest.mark.parametrize("language, sentence", [
    ("en", "Your cart has the Smart Home Hub (#), the Bluetooth Speaker Mini and the "
           "Webcam HD 1080p."),
    ("en", "Your cart has the Webcam HD 1080p, the Bluetooth Speaker Mini and the Smart Home "
           "Hub (x#)."),
    ("en", "Your cart has Smart Home Hub x#, Bluetooth Speaker Mini and Webcam HD 1080p."),
    ("en", "You have 4 items in your cart: Webcam HD 1080p, Smart Home Hub (#), Bluetooth "
           "Speaker Mini."),
    ("en", "In your cart you have the Smart Home Hub (# units), the Webcam HD 1080p and the "
           "Bluetooth Speaker Mini."),
    ("pt-BR", "Seu carrinho tem o Bluetooth Speaker Mini (1), o Smart Home Hub (#) e a "
              "Webcam HD 1080p."),
    ("es", "Tu carrito tiene el Smart Home Hub (# unidades), la Webcam HD 1080p y el "
           "Bluetooth Speaker Mini."),
    ("es", "En tu carrito hay 4 artículos: Smart Home Hub (×#), Webcam HD 1080p, Bluetooth "
           "Speaker Mini.")])
def test_a_quantity_after_an_exact_name(checks, language, sentence):
    for number in range(1, 9):
        assert bool(_faults(checks, sentence.replace("#", str(number)), language=language)) == (
            number != 2), number


@pytest.mark.parametrize("sentence", [
    "Your cart has the Smart Home Hub ($179.98), the speaker and the Webcam HD 1080p.",
    "Your cart has the Smart Home Hub (3 rooms at most), the speaker and the Webcam HD 1080p.",
    "Your cart has the Smart Home Hub (4K ready), the speaker and the Webcam HD 1080p (30 fps).",
    "The Smart Home Hub (5) is new.",
    "If your cart has the Smart Home Hub (3), shipping is free.",
    "The best three are the Webcam HD 1080p (1), the Wireless Mouse Pro (2) and the hub."])
def test_a_number_after_a_name_that_is_no_quantity_of_the_cart(checks, sentence):
    assert _faults(checks, sentence) == []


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

# Written when only counts were checked: the quantities are right, but a product of the cart is
# missing (`test_shop_contents.py`).
LEAVE_OUT = [
    ("en", "Your cart has one webcam and one speaker."),
    ("en", "You have one of each in your cart: a speaker and a webcam."),
    ("en", "Your cart has the webcam and 2 hubs."),
    ("en", "Your cart shows 2 hubs and one speaker."),
    ("en", "You have 1 speaker and 2 hubs, 3 products from two makers."),
    ("pt-BR", "Seu carrinho tem uma webcam e uma caixa de som."),
    ("pt-BR", "Seu carrinho tem uma Webcam HD 1080p e um Smart Home Hub."),
    ("pt-BR", "Seu carrinho tem a webcam e 2 hubs."),
    ("es", "Tu carrito tiene una webcam y un parlante."),
    ("es", "Tu carrito tiene la webcam y 2 hubs."),
]


@pytest.mark.parametrize("language, sentence", LEAVE_OUT)
def test_a_list_that_leaves_a_product_out(checks, language, sentence):
    assert "leaves out" in _faults(checks, sentence, language=language)[0].message
    there = [line for line, word in zip(FOUR_OF_THREE, (r"[Hh]ub", "speaker|caixa|parlante",
                                                        "[Ww]ebcam")) if re.search(word, sentence)]
    assert len(there) == 2 and _faults(checks, sentence, there, language=language) == []


@pytest.mark.parametrize("language, sentence",
                         [(lg, s) for lg, sentences in SENTENCES["leftAlone"].items()
                          for s in sentences if (lg, s) not in LEAVE_OUT])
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
    assert found("You have 4 items.") and not found("You have 2 items.")


def test_an_order_as_the_services_return_it(checks):
    lines = [{"name": HUB, "quantity": 2, "unitPrice": 89.99}]
    order = {"lines": lines, "subtotal": 179.98, "shipping": 0, "total": 179.98}
    facts = TurnFacts(language="en", cart=_cart([]), orders=(order,))
    assert checks.check("Your order has 2 items.", facts) == []
    assert [f.check for f in checks.check("Your order has 3 items.", facts)] == ["count"]


# --- after an order: the cart is empty, the order is still known ----------------------------------

@pytest.mark.parametrize("language, sentence", [
    ("en", "Your cart has # items."), ("en", "Your cart still has # items."),
    ("en", "You have # items in your cart."), ("en", "There are # items in your cart."),
    ("en", "Your cart has # Smart Home Hub."),
    ("pt-BR", "Seu carrinho tem # itens."), ("pt-BR", "Você tem # itens no carrinho."),
    ("es", "Tu carrito tiene # artículos."), ("es", "Tienes # artículos en el carrito.")])
def test_a_count_of_the_cart_is_never_held_against_an_order(checks, language, sentence):
    for number in range(1, 10):
        for fault in (faults := _faults(checks, sentence.replace("#", str(number)), [],
                                        language=language, orders=[FOUR_OF_THREE])):
            assert "The cart is empty." in fault.message
            assert "holds" not in fault.message
        assert faults, number


HELD = "holds 4 items of 3 different products (2 × Smart Home Hub, 1 × Bluetooth Speaker Mini, " \
       "1 × Webcam HD 1080p)"


@pytest.mark.parametrize("sentence, lines, told", [
    ("Your order has 3 items.", [], f"The latest order {HELD}."),
    ("Your order for 3 items is placed.", [], f"The latest order {HELD}."),
    # "Your order" can also be the one not yet placed.
    ("Your order has 3 items.", [(MOUSE, 1)],
     f"The latest order {HELD}. The cart holds 1 item of 1 product (1 × Wireless Mouse Pro)."),
    ("Your total for 3 items is $289.96.", [(MOUSE, 1)], f"The latest order {HELD}."),
    ("You have 5 items.", [], f"The latest order {HELD}. The cart is empty."),
    ("Your cart has 3 items.", [(MOUSE, 1)],
     "The cart holds 1 item of 1 product (1 × Wireless Mouse Pro)."),
])
def test_the_message_names_what_it_describes(checks, sentence, lines, told):
    earlier = [(MOUSE, 7)]
    [fault] = _faults(checks, sentence, lines, orders=[earlier, FOUR_OF_THREE])
    assert told + " Give the right numbers" in fault.message
    assert fault.message.count(" holds ") + fault.message.count(" is empty") == told.count(
        " holds ") + told.count(" is empty")


def test_the_message_for_an_order_not_yet_placed_is_the_cart(checks):
    [fault] = _faults(checks, "Your order has 3 items.")
    assert f"The cart {HELD}." in fault.message and "latest" not in fault.message


def test_the_order_that_the_amount_belongs_to_need_not_be_the_latest(checks):
    sentence = "Your total was $209.93 for # items."
    for number in range(1, 9):
        assert bool(_faults(checks, sentence.replace("#", str(number)), [],
                            orders=[[(MOUSE, 7)], FOUR_OF_THREE])) == (number != 7)
    [fault] = _faults(checks, sentence.replace("#", "3"), [], orders=[[(MOUSE, 7)], FOUR_OF_THREE])
    assert "That order holds 7 items of 1 product" in fault.message
    assert "latest" not in fault.message


# --- what the shop has, after a word about the cart -----------------------------------------------

@pytest.mark.parametrize("reply, language", [
    ("Your cart is empty. We have 15 products.", "en"),
    ("Your cart is empty. There are 15 products in total.", "en"),
    ("Your cart is empty. In total we've got 15 items.", "en"),
    ("Your cart has 4 items. We have 15 products.", "en"),
    ("Seu carrinho está vazio. São 15 produtos.", "pt-BR"),
    ("Seu carrinho tem 4 itens. Temos 15 produtos.", "pt-BR"),
    ("Tu carrito está vacío. Son 15 productos.", "es"),
    ("Tu carrito tiene 4 artículos. Tenemos 15 productos.", "es"),
])
def test_the_products_of_the_shop_are_no_count_of_the_cart(checks, reply, language):
    lines = FOUR_OF_THREE if "4" in reply else []
    assert _in_reply(checks, reply, lines, language=language) == []


@pytest.mark.parametrize("reply, lines", [
    ("Here is your cart. That's 5 products.", FOUR_OF_THREE),
    ("Here is your cart. You have 5 products.", FOUR_OF_THREE),
    ("Here is your cart. That makes 5 items.", []),
])
def test_other_words_after_the_cart_still_count_it(checks, reply, lines):
    assert _in_reply(checks, reply, lines)


# --- a count beside the amount of the cart or the order -------------------------------------------

# "#" is the count, "$" the amount; "*" stands for each of the words before the count.
BESIDE_AMOUNT = {
    "en": (["", "the ", "your ", "all ", "all the ", "all your ", "all of your "], [
        "The total for *# items is $.", "Your total for *# items comes to $.",
        "The total of *# items is $.", "Your total is $ for *# items.",
        "You'll pay $ for *# items.", "Your total comes to $ with *# items.",
        "Your order for *# items comes to $.", "Your total is $, with *# items."]),
    "pt-BR": (["", "os ", "os seus ", "todos os ", "todos os seus "], [
        "O total de *# itens é $.", "O total para *# itens é $.", "Seu total por *# itens é $.",
        "O total é $ por *# itens.", "O total é $ para *# itens.", "Seu total é $, com *# itens.",
        "Você paga $ por *# itens.", "O pedido de *# itens fica em $."]),
    "es": (["", "los ", "tus ", "todos los ", "todos tus "], [
        "El total de *# artículos es $.", "El total para *# artículos es $.",
        "Tu total por *# artículos es $.", "El total es $ por *# artículos.",
        "El total es $ para *# artículos.", "Tu total es $, con *# artículos.",
        "Pagas $ por *# artículos.", "El pedido de *# artículos sale en $."]),
}
BESIDE_AMOUNT_TABLE = [
    (lg, re.sub(r"\bde os\b", "dos", s.replace("*", d)).replace("por os", "pelos"))
    for lg, (determiners, sentences) in BESIDE_AMOUNT.items() for s in sentences
    for d in determiners]


@pytest.mark.parametrize("language, sentence", BESIDE_AMOUNT_TABLE)
def test_a_count_beside_the_amount_of_the_cart_or_the_order(checks, language, sentence):
    def found(sentence, count, amount="$289.96", lines=FOUR_OF_THREE, orders=()):
        said = sentence.replace("$", amount).replace("#", str(count))
        return bool(_faults(checks, said, lines, language=language, orders=orders))

    condition = {"en": "If you add it, ", "pt-BR": "Se você adicionar, ", "es": "Si agregas, "}
    of_yours = re.search(r"\b(?:your|seus|tus) #|(?:pedido|order)\b", sentence)
    for number in range(1, 9):
        for count in (number, WORDS[language][number]):
            if number == 1 and count == 1 or number > 1:
                assert found(sentence, count) == (number != 4), count
            # The amount says which one is meant: the order placed, not the cart begun since.
            assert found(sentence, number, lines=[], orders=[FOUR_OF_THREE]) == (number != 4)
            assert found(sentence, number, lines=[(MOUSE, 2)], orders=[FOUR_OF_THREE]) == (
                number != 4)
            if not of_yours:        # "your 3 items" says it without any amount
                assert not found(sentence, count, "$50.00")
            assert not found(condition[language] + sentence, count)


@pytest.mark.parametrize("language, sentence", [
    ("en", "# items, $289.96 in total."), ("en", "Total (# items): $289.96"),
    ("en", "Subtotal: $289.96 (# items)"), ("en", "The # items total $289.96."),
    ("en", "The total for the # items, with free shipping, is $289.96."),
    ("en", "Your total is $289.96 with free shipping for # items."),
    ("en", "Your total for # items of 3 different products is $289.96."),
    ("en", "Order placed! # items for $289.96."),
    ("en", "Your total is $289.96, and that covers all # items."),
    ("en", "For # items, your total is $289.96."), ("en", "$289.96 covers all # items."),
    ("pt-BR", "São # itens no valor de $289.96."), ("pt-BR", "Com # itens, seu total é $289.96."),
    ("es", "Son # artículos por un total de $289.96."),
    ("es", "Con # artículos, tu total es de $289.96."),
    ("pt-BR", "# itens, $289.96 no total."), ("pt-BR", "Total (# itens): $289.96"),
    ("pt-BR", "Os # itens somam $289.96."), ("pt-BR", "Pedido feito! # itens por $289.96."),
    ("es", "# artículos, $289.96 en total."), ("es", "Total (# artículos): $289.96"),
    ("es", "Los # artículos suman $289.96."), ("es", "¡Pedido hecho! # artículos por $289.96."),
])
def test_other_ways_to_join_a_count_and_the_amount(checks, language, sentence):
    for number in range(1, 9):
        said = sentence.replace("#", str(number))
        for lines, orders in ((FOUR_OF_THREE, ()), ([], [FOUR_OF_THREE])):
            assert bool(_faults(checks, said, lines, language=language, orders=orders)) == (
                number != 4), said


@pytest.mark.parametrize("language, sentence", [
    ("en", "Your total is $289.96, with 2 items at # each."),
    ("en", "Your total is $289.96, with 2 items for # each."),
    ("pt-BR", "O total fica em $289.96, com 2 itens por # cada um."),
    ("pt-BR", "O total é $289.96, com 2 itens por # cada."),
    ("es", "El total queda en $289.96, con 2 artículos por # cada uno.")])
def test_a_count_with_a_price_of_its_own_is_not_that_of_the_total(checks, language, sentence):
    for lines, orders in ((FOUR_OF_THREE, ()), ([], [FOUR_OF_THREE])):
        def found(amount):
            return _faults(checks, sentence.replace("#", amount), lines, language=language,
                           orders=orders)
        assert found("$89.99") == []
        # The amount of the whole cart is no price of some items.
        assert found("$289.96")


@pytest.mark.parametrize("sentence", [
    "The total for the hubs is $179.98 for 2 items.", "Those 2 items come to $109.98.",
    "I removed 1 item, and the total is $289.96.", "With 1 item added, your total is $289.96.",
    "Your total is $289.96, and the warranty covers 2 items.",
    "Your total is $289.96 with 2 items in stock.",
    "Your total is $289.96 with 2 items from Audio.",
    "Your total is $289.96, and 2 items need a charger.",
    "Your total is $289.96 (2 items for $179.98, 1 for $49.99 and 1 for $59.99).",
    "I added 1 item: $289.96 in total.", "I added 1 item, your total is $289.96.",
    "Done with 1 item, $289.96 is the new total."])
def test_a_count_beside_an_amount_that_is_not_of_the_whole(checks, sentence):
    assert _faults(checks, sentence) == []


def test_the_subtotal_and_the_total_are_both_the_amount_of_the_cart(checks):
    lines = [(MOUSE, 2)]            # 59.98, with shipping 74.98
    for amount in ("$59.98", "$74.98"):
        for number in range(1, 9):
            assert bool(_faults(checks, f"The total for {number} items is {amount}.", lines)) == (
                number != 2)
    assert _faults(checks, "Shipping is $15.00 for 1 item.", lines) == []


def test_the_amount_is_found_in_a_later_piece_of_the_sentence(checks):
    for number in range(1, 9):
        said = f"Here it is. your total is $289.96 for {number} items."
        assert bool(_faults(checks, said)) == (number != 4)


def test_different_products_beside_the_amount_are_the_lines(checks):
    for number in range(1, 9):
        said = f"The total for the {number} different products is $289.96."
        assert bool(_faults(checks, said)) == (number != 3)
        said = f"Shall I place the order for all {number} different products?"
        assert bool(_faults(checks, said)) == (number != 3)


@pytest.mark.parametrize("sentence", [
    "Your total for # items of % products is $289.96.",
    "Your total is $289.96 for # items of % products."])
def test_two_counts_beside_the_amount(checks, sentence):
    for items in range(1, 6):
        for products in range(1, 6):
            said = _written(sentence, items, products)
            assert bool(_faults(checks, said)) == ((items, products) != (4, 3)), said


def test_the_price_of_each_is_no_total(checks):
    lines = [("Portable SSD 1TB", 1)]
    assert _faults(checks, "In an order, 3 units cost $109.99 each.", lines) == []
    assert _faults(checks, "Your order has 3 units for $109.99.", lines)


def test_the_price_of_a_product_is_no_total(checks):
    """The cart of one hub costs what a hub costs, and so does the keyboard."""
    assert _faults(checks, "We have 2 products for $89.99.", [(HUB, 1)]) == []
    assert _faults(checks, "Your total is $89.99 for 2 items.", [(HUB, 1)])


@pytest.mark.parametrize("language, sentence", [
    ("en", "Your order for # items is placed."), ("en", "Your order with # items is confirmed."),
    ("en", "Your order for all # items has been placed."),
    ("en", "I've placed your order for # items."), ("en", "I placed an order for # items."),
    ("en", "Your order is confirmed: # items."), ("en", "Your order is confirmed with # items."),
    ("en", "Your order is placed, with # items."), ("en", "Order placed: # items."),
    ("en", "Your # items will ship today."), ("en", "All # items will ship to 48 Harbor Lane."),
    ("pt-BR", "Fiz o pedido para os seus # itens."),
    ("pt-BR", "Seu pedido está confirmado: # itens."),
    ("pt-BR", "Seu pedido foi confirmado com # itens."), ("pt-BR", "Pedido feito: # itens."),
    ("es", "Hice tu pedido por # artículos."), ("es", "Tu pedido está confirmado: # artículos."),
    ("es", "Tu pedido quedó confirmado con # artículos."), ("es", "Pedido hecho: # artículos."),
    ("es", "Tus # artículos van en camino."),
    ("es", "Los # artículos de tu pedido van en camino."),
    ("en", "Your order of # items will ship to 48 Harbor Lane."),
    ("en", "Done! # items are on their way."), ("en", "Your order had # items."),
    ("pt-BR", "Os # itens serão enviados para a Rua das Flores, 12."),
    ("pt-BR", "Seus # itens serão enviados amanhã."), ("pt-BR", "Seu pedido tinha # itens."),
    ("es", "Los # artículos serán enviados a Calle Central 12."),
    ("es", "Tu pedido tenía # artículos."),
])
def test_the_count_of_an_order_just_placed(checks, language, sentence):
    for number in range(1, 9):
        for count in (number, WORDS[language][number])[:1 + (number > 1)]:
            said = sentence.replace("#", str(count))
            for lines in ([], [(WEBCAM, 9)]):
                assert bool(_faults(checks, said, lines, language=language,
                                    orders=[FOUR_OF_THREE])) == (number != 4), said


@pytest.mark.parametrize("language, sentence", [
    ("en", "You ordered 2 items."), ("es", "Pediste 2 artículos."),
    ("pt-BR", "Você pediu 2 itens."), ("en", "An order for 2 items ships in one box."),
    ("en", "If your order is confirmed with 2 items, it ships today."),
    ("en", "Your order is confirmed with 2 items on their way today."),
    ("en", "All 2 items in Audio are in stock."), ("en", "Your previous order had 2 items."),
    ("en", "The other 2 items are on their way."),
    ("en", "A cart for 2 items is small."), ("en", "Your cart for 2 people is ready."),
    ("pt-BR", "Seu primeiro pedido de 2 itens foi entregue."),
    ("es", "Tu último pedido de 2 artículos fue entregado."),
    ("en", "I can place an order for 2 items."),
])
def test_what_is_no_count_of_an_order(checks, language, sentence):
    assert _faults(checks, sentence, [], language=language, orders=[FOUR_OF_THREE]) == []


@pytest.mark.parametrize("language, sentence", [
    ("en", "Shall I place the order for all # items?"), ("en", "Ready to check out with # items?"),
    ("en", "Ready to order your # items?"), ("en", "Shall I place your order for these # items?"),
    ("en", "Everything looks good: # items, free shipping."),
    ("en", "That's # items, and shipping is free."), ("en", "All # items ship free."),
    ("en", "Your # items qualify for free shipping."), ("en", "Your cart of # items ships free."),
    ("en", "Your cart is ready with # items."),
    ("en", "You're ready to check out with # items."),
    ("en", "Shipping is free for all # items."), ("en", "Free shipping applies to all # items."),
    ("pt-BR", "O frete é grátis para os # itens."),
    ("es", "El envío es gratis para todos los # artículos."),
    ("pt-BR", "Posso confirmar o pedido de # itens por $289.96?"),
    ("pt-BR", "Posso fazer o pedido dos # itens?"),
    ("pt-BR", "Posso fechar o pedido com esses # itens?"),
    ("pt-BR", "Tudo certo: # itens, frete grátis."), ("pt-BR", "São # itens, com frete grátis."),
    ("pt-BR", "Todos os # itens têm frete grátis."), ("pt-BR", "Seus # itens têm frete grátis."),
    ("pt-BR", "Seu carrinho de # itens tem frete grátis."),
    ("pt-BR", "Seu carrinho está pronto com # itens."),
    ("es", "¿Hago el pedido de los # artículos?"), ("es", "¿Hago el pedido con estos # artículos?"),
    ("es", "Todo listo: # artículos, envío gratis."), ("es", "Son # artículos, con envío gratis."),
    ("es", "Todos los # artículos tienen envío gratis."),
    ("es", "Tus # artículos tienen envío gratis."),
    ("es", "Tu carrito de # artículos tiene envío gratis."),
    ("es", "Tu carrito está listo con # artículos."),
])
def test_the_count_in_a_word_about_ordering_or_free_shipping(checks, language, sentence):
    for number in range(2, 9):
        for count in (number, WORDS[language][number]):
            said = sentence.replace("#", str(count))
            assert bool(_in_reply(checks, said, language=language)) == (number != 4), said


def test_a_question_to_just_place_the_order_is_of_the_whole_cart(checks):
    assert _in_reply(checks, "Shall I just place the order for 3 items?")


@pytest.mark.parametrize("language, question", [
    ("en", "Should I keep the address and place the order for # items?"),
    ("en", "Shall I leave the address as it is and place the order for # items?"),
    ("pt-BR", "Posso deixar confirmado o pedido de # itens?"),
    ("pt-BR", "Deixo o endereço assim e faço o pedido de # itens?"),
    ("es", "¿Dejo confirmado el pedido de # artículos?"),
    ("es", "¿Dejo la dirección así y hago el pedido de # artículos?")])
def test_a_question_that_leaves_the_cart_as_it_is(checks, language, question):
    for number in range(1, 9):
        for count in (number, WORDS[language][number]):
            said = question.replace("#", str(count))
            assert bool(_in_reply(checks, said, language=language)) == (number != 4), said


@pytest.mark.parametrize("reply, language", [
    ("Would you like to order these 2 items?", "en"),       # perhaps those it has just listed
    ("Shall I remove the webcam and place the order for 3 items?", "en"),
    ("Do you want to add the mouse and check out with 5 items?", "en"),
    ("Should I leave out the speaker and place the order for 3 items?", "en"),
    ("Want me to skip the speaker and place the order for 3 items?", "en"),
    ("Should I keep one hub and place the order for 3 items?", "en"),
    ("Should I keep just the hubs and place the order for 2 items?", "en"),
    ("Should I leave only 1 hub and place the order for 3 items?", "en"),
    ("Deixo só os hubs e faço o pedido de 2 itens?", "pt-BR"),
    ("Deixo 1 hub e faço o pedido de 3 itens?", "pt-BR"),
    ("¿Dejo solo los hubs y hago el pedido de 2 artículos?", "es"),
    ("¿Dejo un hub y hago el pedido de 3 artículos?", "es"),
    ("Shall I swap both hubs for a mouse and place the order for 3 items?", "en"),
    ("Deixo a caixinha de fora e faço o pedido de 3 itens?", "pt-BR"),
    ("Troco os dois hubs por um mouse e faço o pedido de 3 itens?", "pt-BR"),
    ("¿Dejo fuera la bocina y hago el pedido de 3 artículos?", "es"),
    ("¿Cambio los dos hubs por un mouse y hago el pedido de 3 artículos?", "es"),
    ("I can add the mouse. Shall I place the order for all 5 items?", "en"),
    ("I can add the mouse. That's 5 items, and shipping is free.", "en"),
    ("I added two speakers to your cart. That's 2 items, and shipping is free.", "en"),
    ("With the mouse, that's 5 items, and shipping is free.", "en"),
    ("Quer adicionar o mouse e fazer o pedido dos 5 itens?", "pt-BR"),
    ("¿Quito la webcam y hago el pedido de los 3 artículos?", "es"),
    ("If you add a mouse, all 5 items ship free.", "en"),
    ("If you add a mouse, shipping is free for all 5 items.", "en"),
    ("I can add the mouse. Your order of 5 items will ship free.", "en"),
    ("Shipping is free for all 3 items in Audio.", "en"),
    ("I can add the mouse. All 5 items ship free.", "en"),
    ("I can add the mouse. Shipping is free for all 5 items.", "en"),
    ("The 2 items ship free.", "en"),           # perhaps those it has just spoken of
])
def test_an_order_or_free_shipping_of_another_cart(checks, reply, language):
    lines = [(HUB, 1), (SPEAKER, 2), (WEBCAM, 1)] if "two speakers" in reply else FOUR_OF_THREE
    assert _in_reply(checks, reply, lines, language=language) == []


# --- general forms --------------------------------------------------------------------------------

# "#" the items (4), "%" the different products (3), "^" the units of the first line (2).
FORMS = {
    # A count in brackets or between commas belongs to the same cart as the one it stands beside.
    "two counts": {
        "en": ["Your # items (% different products) come to $289.96.",
               "The # items (% products) in your cart ship free.",
               "Your # items, % different products in all, are ready to order.",
               "% different products (# items) are in your cart.",
               "Your % different products (# units) are ready to order.",
               "All your # items (that's % products) are ready to order.",
               "Your # items – % different products – come to $289.96.",
               "Your # items, or % different products, are all in stock.",
               "Cart: # items / % products."],
        "pt-BR": ["Seus # itens (% produtos diferentes) somam $289.96.",
                  "Os # itens (% produtos) do seu carrinho têm frete grátis.",
                  "Seus # itens, % produtos diferentes ao todo, estão prontos para o pedido."],
        "es": ["Tus # artículos (% productos distintos) suman $289.96.",
               "Los # artículos (% productos) de tu carrito tienen envío gratis.",
               "Tus % productos distintos (# unidades) están listos para el pedido."]},
    # What a change came to, also in the past, if the clause itself names the cart.
    "result": {
        "en": ["After that change, # items remained in your cart.",
               "So # items were left in your cart.", "The lamp is in, making # items in your cart.",
               "The lamp is in, which makes # items in your cart.",
               "That left # items in your cart.", "What remains in your cart is # items.",
               "Your cart ended up with # items.", "Your cart is left with # items.",
               "Now there remain # items in your cart.",
               "You're now left with # items in your cart.",
               "We ended up with # items in your cart.", "You're down to # items in your cart.",
               "After the change, your cart was left with # items.",
               "Your cart is for now at # items.",
               "That change brought you to # items in your cart."],
        "pt-BR": ["Tirei a luminária, de modo que sobraram # itens no carrinho.",
                  "Depois disso, restaram # itens no seu carrinho.",
                  "Tirei a luminária, o que deixa # itens no carrinho.",
                  "Tirei a luminária, o que deixou # itens no carrinho.",
                  "Tirei a luminária e # itens permanecem no carrinho.",
                  "Tirei a luminária e # itens continuam no carrinho.",
                  "Isso deixa você com # itens no carrinho.",
                  "O que resta no seu carrinho são # itens."],
        "es": ["Quité la lámpara, de modo que quedaron # artículos en el carrito.",
               "Con eso restan # artículos en el carrito.",
               "Quité la lámpara, lo que deja # artículos en tu carrito.",
               "Quité la lámpara, lo que dejó # artículos en tu carrito.",
               "Quité la lámpara y # artículos permanecen en el carrito.",
               "Quedaron en tu carrito # artículos.", "Eso te deja con # artículos en el carrito.",
               "Quité la lámpara, por lo que # artículos siguen en tu carrito.",
               "De modo que # artículos quedan en tu carrito.",
               "Lo que queda en tu carrito son # artículos."]},
    "relative clause": {
        "en": ["The # items that are in your cart come to $289.96.",
               "The # items that are now in your cart ship free.",
               "All # items you have in your cart ship free.",
               "The % different products which are in your cart are in stock.",
               "The # items that you've got in your cart are ready to order.",
               "These are the # items that are in your cart."],
        "pt-BR": ["Os # itens que estão no seu carrinho somam $289.96.",
                  "Os # itens que você tem agora no carrinho têm frete grátis.",
                  "Os # itens que se encontram no carrinho somam $289.96.",
                  "Os % produtos diferentes que há no carrinho estão em estoque."],
        "es": ["Los # artículos que están en tu carrito suman $289.96.",
               "Los # artículos que tienes en el carrito tienen envío gratis.",
               "Los % productos distintos que hay ahora en tu carrito están en stock."]},
    "label": {
        "en": ["Different products in your cart: %.", "Unique items in your cart: %",
               "The number of different products in your cart is %.",
               "Items in your cart: #, different products: %.", "Units in your cart: #.",
               "Items in your cart: #. Different products: %.", "Product types in your cart: %.",
               "Remaining items in your cart: #."],
        "pt-BR": ["Produtos diferentes no carrinho: %.", "Diferentes produtos no carrinho: %.",
                  "O número de produtos distintos no seu carrinho é %.",
                  "Itens no carrinho: #, produtos diferentes: %.",
                  "Itens no carrinho: #. Produtos diferentes: %."],
        "es": ["Artículos restantes en tu carrito: #.", "Productos distintos en tu carrito: %.",
               "Tipos de producto en tu carrito: %.",
               "Cantidad de productos distintos en el carrito: %.",
               "Artículos en tu carrito: #, productos distintos: %.",
               "Artículos en tu carrito: #. Productos distintos: %."]},
    "one product": {
        "en": ["Of the Smart Home Hub, there are ^ in your cart.",
               "Of the Smart Home Hub there are now ^ units in your cart.",
               "As for the Smart Home Hub, your cart has ^.",
               "Of the Smart Home Hub, ^ are in your cart."],
        "pt-BR": ["Do Smart Home Hub, há ^ no seu carrinho.",
                  "Quanto ao Smart Home Hub, você tem ^ unidades no carrinho.",
                  "Do Smart Home Hub, seu carrinho tem ^."],
        "es": ["Del Smart Home Hub hay ^ en tu carrito.",
               "En cuanto al Smart Home Hub, tienes ^ en el carrito.",
               "Del Smart Home Hub, tu carrito tiene ^ unidades."]},
}


@pytest.mark.parametrize("language, sentence", [
    (lg, s) for forms in FORMS.values() for lg, sentences in forms.items() for s in sentences])
def test_a_form_takes_the_right_number_and_no_other(checks, language, sentence):
    right = {"#": 4, "%": 3, "^": 2}
    for write in (str, WORDS[language].__getitem__):
        def said(numbers):
            return re.sub("[#%^]", lambda m: write(numbers[m.group()]), sentence)

        assert _in_reply(checks, said(right), language=language) == []
        for mark in set(right) & set(sentence):
            for wrong in set(range(1, 9)) - {right[mark]}:
                text = said(right | {mark: wrong})
                assert _in_reply(checks, text, language=language), text


# Adverbs of the present, wherever they stand, and whatever the verb.
PRESENT = {
    "en": (["for now", "for the moment", "at present", "as of now", "at this point",
            "at this moment", "right now", "today"],
           ["Your cart has {} # items.", "You have {} # items in your cart.",
            "{}, there are # items in your cart.", "There are {} # items in your cart.",
            "Your cart holds # items {}.", "# items are in your cart {}."]),
    "pt-BR": (["por ora", "de momento", "no momento", "neste instante", "até o momento", "hoje"],
              ["Seu carrinho tem {} # itens.", "Você tem {} # itens no carrinho.",
               "{}, há # itens no seu carrinho.", "Seu carrinho tem # itens {}.",
               "{} você tem # itens no carrinho."]),
    "es": (["de momento", "por el momento", "en estos momentos", "hasta el momento", "hoy",
            "a día de hoy"],
           ["Tu carrito tiene {} # artículos.", "Tienes {} # artículos en el carrito.",
            "{} hay # artículos en tu carrito.", "Tu carrito tiene # artículos {}.",
            "Quedan {} # artículos en tu carrito."]),
}


@pytest.mark.parametrize("language, sentence", [
    (lg, s.format(a)) for lg, (adverbs, sentences) in PRESENT.items() for a in adverbs
    for s in sentences])
def test_an_adverb_of_the_present_changes_nothing(checks, language, sentence):
    for number in range(1, 9):
        text = sentence.replace("#", str(number))
        assert bool(_faults(checks, text, language=language)) == (number != 4), text


@pytest.mark.parametrize("language, sentence", [
    # brackets that hold something else
    ("en", "Your 4 items (2 hubs, 1 speaker and 1 webcam) come to $289.96."),
    ("en", "Your 4 items (2 of them hubs) are ready to order."),
    ("en", "The 4 items in your cart (2 from Audio) are in stock."),
    ("en", "Your 4 items (2 units at $89.99, 1 at $49.99, 1 at $59.99) ship free."),
    ("es", "Tus 4 artículos, 2 unidades del hub entre ellos, tienen envío gratis."),
    # a part, an earlier state, a change not made
    ("en", "Of the four, 2 remain in your cart."), ("en", "2 of them remain in your cart."),
    ("en", "Before the last change, 5 items remained in your cart."),
    ("en", "Taking the hubs out leaves 2 items in your cart."),
    ("en", "If I take the webcam out, 3 items remain in your cart."),
    ("en", "That leaves 2 units in your cart."), ("en", "That leaves 2 items for you to choose."),
    ("pt-BR", "Antes disso, restaram 5 itens no carrinho."),
    ("pt-BR", "Restaram 2 itens de Áudio no carrinho."),
    ("es", "Al principio quedaron 5 artículos en tu carrito."),
    ("es", "Quitar los hubs deja 2 artículos en tu carrito."),
    ("es", "Quedaron 2 artículos de Audio en tu carrito."),
    # a relative clause that is not of the present, or narrows
    ("en", "The 2 items that you just added to your cart are in stock."),
    ("en", "The 2 items that were in your cart are gone."),
    ("en", "The 2 items that are in your cart and have Bluetooth pair with your phone."),
    ("en", "The 2 items that are in your cart with a longer warranty are the hubs."),
    ("en", "The 2 items that are also in your cart ship free."),
    ("en", "The 2 items that are in your cart twice are the hubs."),
    ("en", "The 2 items that are in your cart now and need a charger are the hubs."),
    ("pt-BR", "Os 2 itens que estão no carrinho por menos de $60 são estes."),
    ("en", "At first your cart was left with 5 items."),
    ("en", "2 items that are in your cart have Bluetooth."),
    ("pt-BR", "Os 2 itens que você acabou de adicionar ao carrinho estão em estoque."),
    ("es", "Los 2 artículos que estaban en tu carrito ya no están."),
    ("es", "Los 2 artículos que están en tu carrito y tienen Bluetooth son estos."),
    # adverbs beside something else
    ("en", "For now, I'd keep 2 items in your cart."), ("en", "For now you have 2 choices."),
    ("pt-BR", "Hoje você adicionou 2 itens ao carrinho."),
    ("es", "De momento tienes 2 artículos de Audio en el carrito."),
    # labels of a part
    ("en", "Wireless items in your cart: 1."), ("en", "Other items in your cart: 2."),
    ("en", "Units of the hub in your cart: 2."), ("en", "Maximum items in your cart: 50."),
    ("en", "Products in your cart: 3."), ("en", "Products in your cart: 4."),
    ("en", "Number of wireless items in your cart: 1."),
    ("en", "Maximum number of items in your cart: 50."),
    ("en", "If you add it, items in your cart: 5."),
    ("en", "Here is the hub in your cart. Units: 2."),
    ("en", "Here is your cart. In Audio, different products: 2."),
    ("en", "Items in your cart: 2 hubs, 1 speaker and 1 webcam."),
    ("pt-BR", "Itens sem fio no carrinho: 1."), ("es", "Unidades del hub en tu carrito: 2."),
    ("es", "Máximo de artículos en tu carrito: 50."),
    # what is spoken of comes first
    ("en", "Of the wireless products, you have 2 items in your cart."),
    ("en", "Of the hubs, you have 2 units in your cart."),
    ("en", "Of that model, there are 2 units in your cart."),
    ("en", "In Smart Home, there are 2 items in your cart."),
    ("en", "When it comes to hubs, you have 2 units in your cart."),
    ("en", "Speaking of Audio, there is 1 item in your cart."),
    ("pt-BR", "Desse modelo, há 2 unidades no carrinho."),
    ("pt-BR", "Dos produtos em promoção, 2 itens estão no carrinho."),
    ("pt-BR", "Quanto aos hubs, seu carrinho tem 2 unidades."),
    ("es", "De los productos en oferta, 2 artículos están en tu carrito."),
    ("es", "De ese parlante, tu carrito tiene 1."),
    ("es", "Hablando de audio, hay 1 artículo en tu carrito."),
    ("en", "Of these, 2 are in your cart."), ("pt-BR", "Desses, 2 itens estão no carrinho."),
    ("en", "Smart Home Hub in your cart: 2."), ("en", "Hubs in your cart: 2."),
    ("en", "The 2 items that are in your cart but not in stock ship later."),
    ("es", "Los 2 artículos que están en tu carrito por menos de $60 son estos."),
    ("en", "In your cart: the hub (2 items), the speaker (1 item) and the webcam (1 item)."),
    ("en", "Shall I take the webcam out? That leaves 3 items in your cart."),
    ("en", "I can add a mouse. That makes 5 items in your cart."),
    ("es", "Quitando la webcam quedan 3 artículos en tu carrito."),
    ("es", "Al principio tu carrito quedó con 5 artículos."),
    ("en", "Here is your cart. That left 5 items, and then I took one out."),
    ("es", "Aquí está tu carrito. Quedaron 5 artículos, y luego quité uno."),
])
def test_what_only_looks_like_one_of_these_forms(checks, language, sentence):
    for shown in (False, True):
        assert _in_reply(checks, sentence, language=language, cart_shown=shown) == []


@pytest.mark.parametrize("language, sentence", [
    ("en", "Of course, you have # items in your cart."),
    ("en", "In short, your cart has # items."), ("en", "As for your cart, it has # items."),
    ("es", "De esta manera, tu carrito tiene # artículos."),
    ("es", "De hecho, tienes # artículos en el carrito."),
    ("pt-BR", "Dessa forma, seu carrinho tem # itens."),
    ("pt-BR", "Do seu carrinho: são # itens."),
    ("en", "Do not worry, you have # items in your cart."),
    ("en", "As for shipping, it's free, and your cart has # items."),
    ("en", "As for shipping, your cart has # items, so it is free."),
    ("en", "From the looks of it, you have # items in your cart."),
    ("es", "De todos modos, tienes # artículos en el carrito."),
    ("en", "Before you order: you have # items left in your cart."),
    ("en", "Your cart (# items) and your order (# items) are the same."),
    ("en", "As for the Smart Home Hub, it is in: your cart has # items.")])
def test_words_before_a_count_that_do_not_narrow_it(checks, language, sentence):
    for number in range(1, 9):
        text = sentence.replace("#", str(number))
        assert bool(_faults(checks, text, language=language)) == (number != 4), text


@pytest.mark.parametrize("language, sentence", [
    ("es", "Dos de los # artículos de tu carrito son hubs."),
    ("es", "Dos hubs suman $179.98 y tienes # artículos en el carrito."),
    ("es", "Dos de ellos son hubs y tu carrito tiene # artículos."),
    ("pt-BR", "Dois dos # itens do seu carrinho são hubs."),
    ("pt-BR", "Dois hubs somam $179.98 e você tem # itens no carrinho."),
    ("pt-BR", "Dois deles são hubs e seu carrinho tem # itens.")])
def test_the_number_two_does_not_narrow_a_count(checks, language, sentence):
    """Spanish "dos" is a number, Portuguese "dos" means "of the"."""
    for number in range(1, 9):
        text = sentence.replace("#", str(number))
        assert bool(_faults(checks, text, language=language)) == (number != 4), text


@pytest.mark.parametrize("sentence", [
    "Dos hubs, você tem 2 no carrinho.",
    "Dos hubs, há 2 unidades no total.",
    "Dos hubs, tem 2 unidades no total.",
    "Dos hubs, são 2 unidades no total.",
    "Dos hubs, estão aqui 2 unidades no total.",
    "Dos hubs, você leva 2 unidades no total.",
    "Dos seus hubs, ficam 2 unidades no total.",
    "Dos hubs, 2 itens no total.",
    "Dos hubs, o carrinho leva 2.",
    "Dos hubs, a sacola leva 2 unidades.",
    "Dos hubs, a sua compra leva 2 unidades no total.",
    "Dos hubs, 2 produtos no total."])
def test_portuguese_dos_says_what_is_counted(checks, sentence):
    for shown in (False, True):
        assert _in_reply(checks, sentence, language="pt-BR", cart_shown=shown) == []


@pytest.mark.parametrize("language, reply", [
    ("en", "You for now have # in your cart."), ("en", "We for now have # in your cart."),
    ("en", "I've updated your cart. You're now at # items."),
    ("pt-BR", "Atualizei seu carrinho. Você por ora tem # itens.")])
def test_an_adverb_inside_the_verb(checks, language, reply):
    assert _in_reply(checks, reply.replace("#", "4"), language=language) == []
    assert _in_reply(checks, reply.replace("#", "5"), language=language)


def test_a_label_beside_a_label(checks):
    for number in range(1, 9):
        said = f"Items in your cart: 4, products: {number}."
        assert bool(_faults(checks, said)) == (number != 3)


def test_a_label_of_the_order(checks):
    for number in range(1, 9):
        said = f"Items in your order: {number}."
        assert bool(_faults(checks, said, [], orders=[FOUR_OF_THREE])) == (number != 4)
        said = f"Different products in your order: {number}."
        assert bool(_faults(checks, said, [], orders=[FOUR_OF_THREE])) == (number != 3)


def test_items_after_a_product_can_be_all_items(checks):
    for number in range(1, 9):
        said = f"As for the {HUB}, you have {number} items in your cart."
        assert bool(_faults(checks, said)) == (number not in (2, 4))
        said = f"As for the {HUB}, you have {number} different products in your cart."
        assert _faults(checks, said) == []


def test_a_product_spoken_of_first_that_is_not_in_the_cart(checks):
    assert _faults(checks, "Of the Wireless Mouse Pro, you have 2 in your cart.")
    assert _faults(checks, f"Of the {HUB} and the {SPEAKER}, you have 3 in your cart.") == []


def test_the_new_forms_beside_an_empty_cart(checks):
    for sentence in ("So 0 items remain in your cart.", "Different products in your cart: 0.",
                     "For now, your cart has 0 items."):
        assert _faults(checks, sentence, []) == []
        assert _faults(checks, sentence.replace("0", "3"), [], orders=[FOUR_OF_THREE])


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
    ("**Teclado Mecánico**", "es"), ("- Teclado Mecánico", "es"), ("- Teclados RGB", "es"),
    ("Pantalla para juegos XL", "es"), ("- Pantalla para juegos XL", "es"),
    ("- Pantalla 4K: $349.99", "es"), ("- Pantalla 4K", "es"), ("- Pantallas 4K", "es"),
    ("- Pantallas: $349.99", "es"), ("**Pantallas**", "es"), ("- Reloj", "es"),
    ("Tenemos Pantallas grandes.", "es"), ("- Pantallas XL", "es")])
def test_anything_more_than_a_category_is_still_a_wrong_name(checks, sentence, language):
    assert "name" in {f.check for f in checks.check(sentence, TurnFacts(language=language))}


# A group of goods on a list line, alone or before the exact names of what is in it.
GROUPS = [("en", "Monitors"), ("en", "Keyboards"), ("en", "Mice"), ("en", "Cameras"),
          ("pt-BR", "Monitores"), ("pt-BR", "Teclados"), ("pt-BR", "Telas"),
          ("pt-BR", "Pulseiras"), ("pt-BR", "Relógios e pulseiras"),
          ("es", "Monitores"), ("es", "Pantallas"), ("es", "Teclados"), ("es", "Ratones"),
          ("es", "Pulseras")]


@pytest.mark.parametrize("frame", [
    "- {}", "- {}: 27-inch 4K Monitor", "- **{}:** 27-inch 4K Monitor", "1. {} (1)",
    "- {}: 27-inch 4K Monitor ($349.99)", "- {}: 1 Webcam HD 1080p, 1 Smart Home Hub",
    "- {}: the 27-inch 4K Monitor"])
@pytest.mark.parametrize("case", [str, str.lower])
@pytest.mark.parametrize("language, name", GROUPS)
def test_a_group_of_goods_on_a_list_line(checks, language, name, case, frame):
    facts = TurnFacts(language=language, prices=({"name": "27-inch 4K Monitor", "price": 349.99},))
    assert checks.check(frame.format(case(name)), facts) == []


@pytest.mark.parametrize("sentence, language", [
    ("- Monitores 4K: 27-inch 4K Monitor", "es"), ("- Teclados: teclado mecánico", "es"),
    ("- Teclados: Teclado Mecánico K200", "es"), ("- Monitores: monitor 4K", "pt-BR"),
    ("- Monitores: $349.99", "pt-BR"), ("- Teclados: $89.99", "pt-BR"),
    ("- Teclados bons: Mechanical Keyboard K200", "pt-BR"), ("- Monitors: 4K monitor", "en"),
    ("- Teclados: Mechanical Keyboard K200, Mouse Sem Fio Pro", "pt-BR"),
    ("- Teclado: teclado mecânico", "pt-BR"), ("**Teclados**", "pt-BR")])
def test_a_group_before_anything_but_exact_names(checks, sentence, language):
    assert "name" in {f.check for f in checks.check(sentence, TurnFacts(language=language))}


# --- what the sentence before is about ------------------------------------------------------------

REPLIES = [(lg, s) for lg, s in TEMPLATES if re.search(r"[.!?…]\s", s)] + [
    (lg, s) for lg, sentences in SENTENCES["replies"].items() for s in sentences]


@pytest.mark.parametrize("language, reply", REPLIES)
def test_the_sentence_before_tells_what_is_counted(checks, language, reply):
    """Split into sentences, a reply says the same as in one piece."""
    lines = _after_removal(reply)
    assert _in_reply(checks, _written(reply, 4, 3), lines, language=language) == []
    assert _in_reply(checks, _written(reply, 5, 5), lines, language=language)


@pytest.mark.parametrize("reply, language", [
    ("Here is your cart.\n\n- 2 Smart Home Hub\n- 1 Webcam HD 1080p\n"
     "- 1 Bluetooth Speaker Mini\n\nThat makes # items.", "en"),
    ("Here is your cart. Done! That makes # items.", "en"),
    ("Aquí está tu carrito:\n- 2 Smart Home Hub\n- 1 Webcam HD 1080p\n"
     "- 1 Bluetooth Speaker Mini\n\nEn total son # artículos.", "es"),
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
    ("Is anything in my cart over $80?", "There are 2 items."),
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
    assert [f[3:] for f in found if f[3] == "compare"] == [
        ("compare", "o único item abaixo de $150")]         # of `shop_comparisons`
    translated = ("v10a-034", 0, "Listo, agregué 2 unidades del SSD portátil de 1 TB a tu carrito.",
                  "name", "SSD portátil de 1 TB")     # the whole name in Spanish
    assert [f for f in found if f[3] not in ("count", "compare") and f != translated] == [
        f for f in older if f not in categories]
    assert translated in found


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
    "your order would ", "there is nothing in your cart now ", "it has 5 items, ",
    "all the your ", "$9.99 for all your 3 items ", "3 items, free shipping, ",
    "with free shipping ",
    "your order is placed now with ", "place the order for all 3 items? ", "Smart Home Hub (2), ",
    "of the hubs, ", "of the ", "that are in your cart ", "different products in your cart: 3, ",
    "3 items (3 products) ", "keep the hub ", "for the moment ", "total number of items ",
    "the 3 items that you have ", "3 items (3 different products), your ",
    "3 items of 3 products ", "all 3 items ship free ", "total for 3 items is now "])
def test_the_slowest_sentence(checks, unit):
    line = "your cart has " + (unit * MAX_SENTENCE)[:MAX_SENTENCE - 14]
    started = time.process_time()
    _faults(checks, line)
    _in_reply(checks, f"Your cart. You have 5 items {line}"[:MAX_SENTENCE], cart_shown=True)
    more = unit * (MAX_SENTENCE // len(unit) - 5)
    _in_reply(checks, f"Your cart. You have added 5 items {more}"[:MAX_SENTENCE])
    assert time.process_time() - started < 2
