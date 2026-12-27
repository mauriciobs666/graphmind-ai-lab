"""Untrue price comparisons about the visitor's cart, `falkorchat/shop_comparisons.py`
(`docs/plans/cyber-storefront.md` §3.6 d). Pure: no database, no model."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from falkorchat.shop_checks import (
    MAX_SENTENCE,
    ShopChecks,
    TurnFacts,
    split_sentences,
)
from falkorchat.shop_comparisons import Read, wrong_comparison

CATALOG = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"
REPLAY = Path(__file__).parent / "data" / "shop-checks" / "replay_v10.jsonl"
PRICE = {p["name"]: p["price"] for p in json.loads(CATALOG.read_text("utf-8"))["products"]}
BAND, HUB, CAMERA = "Fitness Tracker Band", "USB-C Hub 7-in-1", "Action Camera 4K"
MOUSE, KEYBOARD, HOME, PAD = ("Wireless Mouse Pro", "Mechanical Keyboard K200", "Smart Home Hub",
                              "Gaming Mouse Pad XL")
SPEAKER = "Bluetooth Speaker Mini"
# The recorded cart: $79.99 (two of them, $159.98), $39.99 and $179.99.
CART = ((BAND, 2), (HUB, 1), (CAMERA, 1))


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def _wrong(checks, sentence, *, before="", cart=CART, visitor="", returned=(), language="en",
           prices=PRICE):
    """What the check of a whole reply says of `sentence`, after `before`; or None."""
    items = [{"name": n, "quantity": q, "price": prices[n]} for n, q in cart]
    subtotal = round(sum(i["price"] * i["quantity"] for i in items), 2)
    shipping = 15 if 0 < subtotal < 150 else 0
    facts = TurnFacts(language=language, visitor_message=visitor,
                      cart={"items": items, "subtotal": subtotal, "shipping": shipping,
                            "total": round(subtotal + shipping, 2)},
                      prices=tuple({"name": n, "price": PRICE[n]} for n in returned))
    found = [f for s in checks.check_reply(f"{before}\n{sentence}", facts)
             if s.start >= len(before) for f in s.faults if f.check == "compare"]
    assert all(f.found and f.found in sentence and f.of_cart for f in found)
    return found[0].message if found else None


# --- the only one under or over an amount ---------------------------------------------------------

RECORDED = ("Ele é o único item abaixo de $150, então o frete continua grátis porque o total já "
            "passa desse valor.")
RECORDED_BEFORE = "O mais barato é o hub, que está com 1 unidade no seu carrinho."
RECORDED_VISITOR = "Qual produto do meu carrinho é o mais barato?"


def test_the_recorded_sentence(checks):
    assert _wrong(checks, RECORDED, before=RECORDED_BEFORE, visitor=RECORDED_VISITOR,
                  language="pt-BR") == (
        f"Not true of the cart. Under $150 for one piece are: {HUB}, {BAND}. "
        "Leave this comparison out.")


# {} is the limit. "hub" is the only one under $79.99, the camera the only one over it.
ONLY_UNDER = [
    ("en", "The hub is the only item in your cart under {}."),
    ("en", "The USB-C hub is the only product under {} in your cart."),
    ("en", f"The {HUB} is the only one in your cart that costs less than {{}}."),
    ("en", "In your cart, the hub is still the only thing priced below {}, so keep it."),
    ("en", "The only item under {} in your cart is the hub."),
    ("pt-BR", "O hub é o único item do seu carrinho abaixo de {}."),
    ("pt-BR", "O hub é o único produto no seu carrinho que custa menos de {}."),
    ("pt-BR", "No seu carrinho, o hub é o único por menos de {}."),
    ("pt-BR", "O único item abaixo de {} no seu carrinho é o hub."),
    ("es", "El hub es el único artículo de tu carrito por debajo de {}."),
    ("es", "El hub es el único producto de tu carrito que cuesta menos de {}."),
    ("es", "En tu carrito, el hub es el único de menos de {}."),
    ("es", "El único producto de menos de {} en tu carrito es el hub."),
]
ONLY_OVER = [
    ("en", "The camera is the only item in your cart over {}."),
    ("en", "The camera is the only product in your cart that costs more than {}."),
    ("en", "The only one above {} in your cart is the camera."),
    ("pt-BR", "A câmera é o único item do seu carrinho acima de {}."),
    ("pt-BR", "A câmera é o único produto do seu carrinho que custa mais de {}."),
    ("es", "La cámara es el único artículo de tu carrito por encima de {}."),
    ("es", "La cámara es el único producto de tu carrito que cuesta más de {}."),
]


@pytest.mark.parametrize("language, sentence", ONLY_UNDER)
def test_the_only_one_under_an_amount(checks, language, sentence):
    said = {limit: _wrong(checks, sentence.format(limit), language=language)
            for limit in ("$30", "$39.99", "$40", "$79.99", "$80", "$150", "$200")}
    # An amount "under" which a product is excludes that amount.
    assert [limit for limit, wrong in said.items() if not wrong] == ["$40", "$79.99"]
    assert said["$80"] == (f"Not true of the cart. Under $80 for one piece are: {HUB}, {BAND}. "
                           "Leave this comparison out.")
    assert said["$39.99"] == ("Not true of the cart. Nothing in it is under $39.99 for one piece. "
                              "Leave this comparison out.")


@pytest.mark.parametrize("language, sentence", ONLY_OVER)
def test_the_only_one_over_an_amount(checks, language, sentence):
    said = {limit: _wrong(checks, sentence.format(limit), language=language)
            for limit in ("$30", "$79", "$79.99", "$150", "$179.99", "$200")}
    assert [limit for limit, wrong in said.items() if not wrong] == ["$79.99", "$150"]
    assert said["$79"] == (f"Not true of the cart. Over $79 for one piece are: {BAND}, {CAMERA}. "
                           "Leave this comparison out.")


def test_the_only_one_is_another_product(checks):
    assert _wrong(checks, "The band is the only item in your cart under $50.") == (
        f"Not true of the cart. Under $50 for one piece is: {HUB}. Leave this comparison out.")


# --- the cheapest and the most expensive ----------------------------------------------------------

CHEAPEST = [
    ("en", "The cheapest item in your cart is the {hub}."),
    ("en", "The least expensive product in your cart is the {hub}, at a good price."),
    ("en", "The {hub} is the cheapest in your cart."),
    ("en", "Your cart is above, and the {hub} is still the cheapest one in your cart."),
    ("pt-BR", "O item mais barato do seu carrinho é o {hub}."),
    ("pt-BR", "O mais barato do seu carrinho continua sendo o {hub}."),
    ("pt-BR", "O {hub} é o produto mais barato do seu carrinho."),
    ("es", "El producto más barato de tu carrito es el {hub}."),
    ("es", "El más económico de tu carrito sigue siendo el {hub}."),
    ("es", "El {hub} es el artículo más barato de tu carrito."),
]
DEAREST = [
    ("en", "The most expensive item in your cart is the {hub}."),
    ("en", "The {hub} is the most expensive one in your cart."),
    ("pt-BR", "O item mais caro do seu carrinho é o {hub}."),
    ("pt-BR", "O {hub} é o mais caro do seu carrinho."),
    ("es", "El producto más caro de tu carrito es el {hub}."),
    ("es", "El {hub} es el más caro de tu carrito."),
]
CALLED = {"en": ("hub", "band", "camera"), "pt-BR": ("hub", "pulseira", "câmera"),
          "es": ("hub", "pulsera", "cámara")}


@pytest.mark.parametrize("sentences, right, message", [
    (CHEAPEST, HUB, f"The cheapest is {HUB}"),
    (DEAREST, CAMERA, f"The most expensive is {CAMERA}")])
def test_the_cheapest_and_the_most_expensive(checks, sentences, right, message):
    for language, sentence in sentences:
        for name, word in zip((HUB, BAND, CAMERA), CALLED[language]):
            for called in (word, name):
                text = sentence.format(hub=called)
                assert _wrong(checks, text, language=language) == (
                    None if name == right else
                    f"Not true of the cart. {message}. Say that instead, or leave it out."), text


@pytest.mark.parametrize("sentence", [
    "The band is the cheapest item in your cart at $79.99.",
    "Of everything in your cart, the band is the cheapest.",
    "Of all the items in your cart, the band is the cheapest.",
    "Dos itens do seu carrinho, o mais barato é a band.",
    "De los productos de tu carrito, el más barato es la band.",
    "The cheapest item in your cart is the band, not the camera.",
    "In your cart the band is the cheapest.",
    "In your cart right now, the band is the cheapest.",
    "The band is now the only item in your cart under $159.98."])      # also what two cost
def test_other_untrue_ones(checks, sentence):
    assert _wrong(checks, sentence)


# Each word of the patterns once, in a sentence that is untrue of the camera.
SAYINGS = {
    "en": ["The camera is {} the cheapest item in your cart.".format(word)
           for word in ("still", "also", "now", "currently", "actually", "by far")] + [
        "The least expensive item in your cart is the camera.",
        "The camera’s the cheapest item in your cart.",
        "The camera is the cheapest item in your cart",
        "The cheapest thing in the shopping cart is the camera.",
        "The cheapest one you have in your cart is the camera.",
        "The camera is the cheapest item in your basket.",
        "The camera is the only item in your cart that is below $50.",
        "The camera is the only item in your cart which costs less than $50.",
        "The camera is the only item in your cart priced at under $50.",
        "The camera is the only item in your cart for under $50.",
        "The camera is the only item in your cart that's under $50.",
        "The camera is the cheapest item in your cart now.",
        "The camera is the cheapest item in your cart for $179.99."] + [
        f"The camera is the cheapest item in your cart {word} it is small."
        for word in ("and", "so", "because", "but", "-", "–", ";")],
    "pt-BR": ["O item mais barato do seu carrinho {} a câmera.".format(word)
              for word in ("ainda é", "é também", "agora é", "continua sendo", "segue sendo")] + [
        "A câmera é também o mais barato do seu carrinho.",
        "O artigo mais barato em seu carrinho é a câmera.",
        "Seu item mais barato no carrinho é a câmera.",
        "Sua única coisa no carrinho por menos de $50 é a câmera.",
        "O mais econômico do seu carrinho é a câmera.",
        "O mais barato que você tem no carrinho de compras é a câmera.",
        "A câmera é o único item do carrinho que é menos de $50.",
        "A câmera é o único item do carrinho com preço abaixo de $50.",
        "A câmera é o único item do carrinho que está abaixo de $50.",
        "A câmera é o único item do carrinho que fica abaixo de $50.",
        "A câmera é a única coisa no seu carrinho por menos de $50.",
        "A câmera é o mais barato do seu carrinho agora.",
        "A câmera é o mais barato do seu carrinho por $179.99."] + [
        f"A câmera é o mais barato do seu carrinho {word} é pequena."
        for word in ("e", "mas", "porque", "então")],
    "es": ["El ítem más barato de tu carrito {} la cámara.".format(word)
           for word in ("todavía es", "aún es", "es también", "es ahora", "sigue siendo",
                        "continúa siendo")] + [
        "La cámara es también el más barato del carrito.",
        "La cámara es el más barato del carrito a $179.99.",
        "La cámara es ahora el más barato del carrito.",
        "Lo más barato en su carrito es la cámara.", "La cámara es la más barata del carrito.",
        "El más barato que tienes en el carrito de compras es la cámara.",
        "El más barato que hay en el carrito es la cámara.",
        "La cámara es el único producto del carrito que es de menos de $50.",
        "La cámara es el único producto del carrito con un precio por debajo de $50.",
        "La cámara es el único producto del carrito que está por debajo de $50.",
        "La cámara es el único producto del carrito que vale menos de $50.",
        "La cámara es la única cosa en tu carrito por menos de $50.",
        "La cámara es el más barato del carrito ahora."] + [
        f"La cámara es el más barato del carrito {word} es pequeña."
        for word in ("y", "pero", "porque")],
}


@pytest.mark.parametrize("language", SAYINGS)
def test_other_words_for_the_same(checks, language):
    missed = [s for s in SAYINGS[language] if not _wrong(checks, s, language=language)]
    assert missed == []
    assert _wrong(checks, "El hub es el más costoso de tu carrito.", language="es")


@pytest.mark.parametrize("language, only, words", [
    ("en", "The hub is the only {} under $150.",
     ("one of your items", "one of the products", "one of the two", "one of the three",
      "one of the four")),
    ("pt-BR", "O hub é o único {} abaixo de $150.",
     ("dos seus itens", "dos produtos", "dos dois", "dos três", "dos quatro", "das duas")),
    ("es", "El hub es el único {} por debajo de $150.",
     ("de tus productos", "de los artículos", "de los tres", "de las cuatro"))])
def test_the_only_one_of_all_the_items(checks, language, only, words):
    ask = PLAIN[language][0]
    assert [w for w in words if not _wrong(checks, only.format(w), visitor=ask,
                                           language=language)] == []
    # Of some of them, or without a word about the cart, it is left alone.
    some = {"en": "one of the wearables", "pt-BR": "dos acessórios", "es": "de los accesorios"}
    assert not _wrong(checks, only.format(some[language]), visitor=ask, language=language)
    assert not _wrong(checks, only.format(words[0]), language=language)


def test_a_tie_is_true(checks):
    cart = ((KEYBOARD, 1), (HOME, 2), (CAMERA, 1))      # both $89.99
    for name in (KEYBOARD, HOME):
        assert _wrong(checks, f"The cheapest item in your cart is the {name}.", cart=cart) is None
    assert _wrong(checks, f"The cheapest item in your cart is the {CAMERA}.", cart=cart) == (
        f"Not true of the cart. The cheapest are {KEYBOARD}, {HOME}. "
        "Say that instead, or leave it out.")
    cart = ((KEYBOARD, 1), (HOME, 2), (MOUSE, 1))
    for name in (KEYBOARD, HOME):
        assert _wrong(checks, f"The {name} is the most expensive in your cart.", cart=cart) is None


def test_the_price_of_one_piece_counts(checks):
    """Nine mice cost more than the camera, and more than $150."""
    cart = ((MOUSE, 9), (CAMERA, 1))
    assert _wrong(checks, "The mouse is the most expensive item in your cart.", cart=cart)
    assert _wrong(checks, "The mouse is the cheapest item in your cart.", cart=cart) is None
    assert _wrong(checks, "The camera is the only item in your cart over $150.", cart=cart) is None


def test_the_price_is_the_one_in_the_cart(checks):
    now = {**PRICE, HUB: 300}
    assert _wrong(checks, "The hub is the cheapest in your cart.", prices=now) == (
        f"Not true of the cart. The cheapest is {BAND}. Say that instead, or leave it out.")


# --- which product --------------------------------------------------------------------------------

@pytest.mark.parametrize("language, before, sentence, right", [
    ("en", "I'd keep the {}.", "It is the cheapest item in your cart.", HUB),
    ("en", "I'd keep the {}.", "This one's the only item in your cart under $50.", HUB),
    ("en", "I'd keep the {}.", "The cheapest item in your cart is this one.", HUB),
    ("pt-BR", "Eu ficaria com {}.", "Ele também é o mais barato do seu carrinho.", HUB),
    ("pt-BR", "Eu ficaria com {}.", "É o mais caro do seu carrinho.", CAMERA),
    ("es", "Yo me quedaría con {}.", "Es el más barato de tu carrito.", HUB),
    ("es", "Yo me quedaría con {}.", "Este es el más caro de tu carrito.", CAMERA),
])
def test_it_is_the_one_product_of_the_sentence_before(checks, language, before, sentence, right):
    for name in (HUB, BAND, CAMERA):
        wrong = _wrong(checks, sentence, before=before.format(name), language=language)
        assert bool(wrong) == (name != right), name


@pytest.mark.parametrize("language, camera, hub, it", [
    ("en", "I like the camera.", "I like the hub.", "It is the cheapest item in your cart."),
    ("pt-BR", "A câmera é ótima.", "O hub é pequeno.", "Ele é o mais barato do seu carrinho."),
    ("es", "La cámara es genial.", "El hub es pequeño.", "Es el más barato de tu carrito.")])
def test_it_is_of_the_last_sentence_before_and_of_no_earlier_one(checks, language, camera, hub, it):
    assert _wrong(checks, it, before=f"{camera} {hub}", language=language) is None
    assert _wrong(checks, it, before=f"{hub} {camera}", language=language)


@pytest.mark.parametrize("before", [
    "", "I took a look.", f"You have the {BAND} and the {CAMERA}.", f"I like the {PAD}.",
    f"I like the {BAND} and the {PAD}.", "You have the band and the gadget dock."])
def test_it_is_left_alone_if_not_one_product_of_the_cart(checks, before):
    assert _wrong(checks, "It is the cheapest item in your cart.", before=before) is None


def test_other_words_are_not_it(checks):
    for sentence in ("Your choice is the cheapest item in your cart.",
                     "The cheapest item in your cart is my favourite."):
        assert _wrong(checks, sentence, before=f"I like the {CAMERA}.") is None


def test_two_products_as_the_answer_are_left_alone(checks):
    for language, sentence in (
            ("en", "The cheapest in your cart is the camera and the band."),
            ("pt-BR", "O mais barato do seu carrinho é a câmera e a pulseira."),
            ("es", "El más barato de tu carrito es la cámara y la pulsera.")):
        assert _wrong(checks, sentence, language=language) is None, sentence


@pytest.mark.parametrize("language, sentence", [
    ("en", "The cheapest item in your cart is cheaper than the camera."),
    ("en", "The cheapest item in your cart is compatible with the camera."),
    ("en", "The cheapest item in your cart is about half the price of the camera."),
    ("en", "The cheapest item in your cart is under the camera."),
    ("en", "The cheapest item in your cart is the same as the camera."),
    ("pt-BR", "O item mais barato do seu carrinho é compatível com a câmera."),
    ("pt-BR", "O item mais barato do seu carrinho é $140 mais barato que a câmera."),
    ("es", "El más barato de tu carrito es compatible con la cámara."),
    ("es", "El más barato de tu carrito es más pequeño que la cámara.")])
def test_a_product_that_is_only_mentioned_is_not_the_one_compared(checks, language, sentence):
    assert _wrong(checks, sentence, language=language) is None


@pytest.mark.parametrize("language, sentence", [
    ("en", "The cheapest item in your cart is your 4K camera."),
    ("en", "The cheapest item in your cart is the little camera."),
    ("pt-BR", "O mais barato do seu carrinho é a sua câmera."),
    ("pt-BR", "O mais barato do seu carrinho é a pequena câmera."),
    ("es", "El más barato de tu carrito es tu cámara."),
    ("es", "El más barato de tu carrito es la pequeña cámara."),
    *(("en", f"The cheapest item in your cart is {word} camera.") for word in ("this", "that")),
    *(("pt-BR", f"O mais barato do seu carrinho é {word} câmera.")
      for word in ("sua", "uma", "essa", "esta")),
    *(("es", f"El más barato de tu carrito es {word} cámara.") for word in ("una", "esa", "esta")),
    ("en", f"The cheapest item in your cart is {CAMERA}.")])
def test_one_word_may_stand_before_the_product(checks, language, sentence):
    assert _wrong(checks, sentence, language=language)


@pytest.mark.parametrize("name, words", [
    ("27-inch 4K Monitor", ("big monitor", "27-inch 4K monitor", "sharp 27-inch 4K monitor")),
    ("Noise Cancelling Headphones X3", ("noise cancelling headphones",
                                        "great noise cancelling headphones")),
    (CAMERA, ("4K action camera", "small 4K action camera")),
    (HOME, ("smart home hub", "new smart home hub")),
    (HUB, ("7-in-1 USB-C hub", "compact 7-in-1 USB-C hub"))])
def test_up_to_three_words_may_stand_before_the_product(checks, name, words):
    for word in words:
        for other in (PAD, "Smartwatch Series 5", "27-inch 4K Monitor"):
            if other != name:
                wrong = _wrong(checks, f"The cheapest item in your cart is the {word}.",
                               cart=((name, 1), (other, 1)))
                assert bool(wrong) == (PRICE[other] < PRICE[name]), (word, other)


@pytest.mark.parametrize("language, sentence", [
    ("pt-BR", "O mais barato do seu carrinho é o seu novo teclado."),
    ("pt-BR", "O mais barato do seu carrinho é o meu velho teclado."),
    ("es", "El más barato de tu carrito es tu nueva pequeña cámara.")])
def test_two_words_before_the_product_in_the_other_languages(checks, language, sentence):
    cart = ((KEYBOARD, 1), (CAMERA, 1), (PAD, 1))
    assert _wrong(checks, sentence, cart=cart, language=language)


# What stands between the article and a product that is only mentioned; true of the hub.
MENTIONED = {
    "en": ("The cheapest item in your cart is {} camera.",
           ("a little cheaper than", "a bit of", "a companion to", "a thing with", "a match for",
            "the best value in", "the one charging", "the thing that charges",
            "the thing which charges", "the thing beside the", "the thing beside your",
            "the thing beside a", "the same size as")),
    "pt-BR": ("O mais barato do seu carrinho é {} câmera.",
              ("o que carrega", "um par com", "um bom par para", "um acessório de",
               "o melhor em", "o item ligado à", "o item ligado a", "o item perto da",
               "o item posto na", "o item trocado pela", "o item carregando sua")),
    "es": ("El más barato de tu carrito es {} cámara.",
           ("el que carga", "un accesorio con", "un accesorio para", "el accesorio de",
            "lo mejor en", "el artículo junto a la", "el artículo sobre tu",
            "el artículo frente a", "el accesorio cargando la", "el accesorio cargando su")),
}


@pytest.mark.parametrize("language", MENTIONED)
def test_what_starts_another_thing_is_not_a_word_of_the_product(checks, language):
    sentence, words = MENTIONED[language]
    assert _wrong(checks, sentence.format({"en": "the small new", "pt-BR": "a pequena nova",
                                           "es": "la pequeña nueva"}[language]), language=language)
    assert [w for w in words if _wrong(checks, sentence.format(w), language=language)] == []


def test_a_thing_connected_to_a_product_is_not_the_product(checks):
    for language, sentence in (
            ("pt-BR", "O mais barato do seu carrinho é o item ligado ao teclado."),
            ("pt-BR", "O mais barato do seu carrinho é o item perto do teclado."),
            ("pt-BR", "O mais barato do seu carrinho é o item junto dos fones."),
            ("pt-BR", "O mais barato do seu carrinho é o item carregando seu teclado."),
            ("es", "El más barato de tu carrito es el artículo conectado al teclado."),
            ("es", "El más barato de tu carrito es el artículo cerca del teclado."),
            ("es", "El más barato de tu carrito es el artículo bajo el teclado.")):
        assert _wrong(checks, sentence, language=language, cart=(
            (KEYBOARD, 1), (HUB, 1), ("Noise Cancelling Headphones X3", 1))) is None, sentence


@pytest.mark.parametrize("sentence", [
    "The cheapest item in your cart is this one: the hub.",
    "The cheapest item in your cart is still, by a wide margin, the hub.",
    "The cheapest item in your cart is – the hub."])
def test_the_product_may_come_after_a_stop(checks, sentence):
    before = "The camera costs the most."
    assert _wrong(checks, sentence, before=before) is None
    assert _wrong(checks, "The cheapest item in your cart is this one.", before=before)


def test_it_can_be_named_in_the_same_sentence(checks):
    before = f"I like the {HUB}."
    for sentence in ("The camera costs $179.99 and it is the cheapest item in your cart.",
                     "I'd keep the camera, which is the cheapest item in your cart.",
                     "The camera, at $179.99, is the cheapest item in your cart."):
        assert _wrong(checks, sentence, before=before), sentence


def test_only_the_product_that_is_compared_counts(checks):
    assert _wrong(checks, "The camera is great and the hub is the cheapest in your cart.") is None
    assert _wrong(checks, "The hub is great and the camera is the cheapest in your cart.")
    both = "The cheapest item in your cart is the {}, and the most expensive is the {}."
    assert _wrong(checks, both.format("hub", "camera")) is None
    assert _wrong(checks, both.format("hub", "band")).startswith(
        "Not true of the cart. The most expensive is")


@pytest.mark.parametrize("language, sentence", [
    ("en", "The headphones are the cheapest item in your cart."),
    ("en", "The headphones are the only item in your cart under $300."),
    ("pt-BR", "Os fones são o item mais barato do seu carrinho."),
    ("es", "El más barato de tu carrito son los auriculares.")])
def test_one_product_with_a_plural_name(checks, language, sentence):
    phones = "Noise Cancelling Headphones X3"
    assert _wrong(checks, sentence, cart=((phones, 1), (HUB, 1)), language=language)
    if language == "pt-BR":
        assert _wrong(checks, "O item mais barato do seu carrinho são seus fones.",
                      cart=((phones, 1), (HUB, 1)), language=language)
    # With two of them, "are" can mean the price of both.
    assert _wrong(checks, sentence, cart=((phones, 2), (HUB, 1)), language=language) is None


@pytest.mark.parametrize("sentence", [
    "The hub is the most expensive in your cart.",                   # two hubs in the cart
    "The most expensive item in your cart is the keyboard.",         # not in the cart
    "The most expensive item in your cart is my favourite.",
    "The most expensive item in your cart is the mouse or the hub.",
    f"The most expensive items in your cart are the {MOUSE} and the {HUB}.",
    f"The most expensive in your cart is the {MOUSE} and the {HUB}.",
    f"Either the {MOUSE} or the {HUB} is the most expensive in your cart."])
def test_a_product_that_is_not_clear_is_left_alone(checks, sentence):
    assert _wrong(checks, sentence, cart=((HUB, 1), (HOME, 1), (MOUSE, 1), (CAMERA, 1))) is None


@pytest.mark.parametrize("language, word, name", [
    ("en", "the watch", "Smartwatch Series 5"), ("en", "the charger", "Wireless Charging Pad"),
    ("pt-BR", "o relógio", "Smartwatch Series 5"), ("pt-BR", "a caixinha", SPEAKER),
    ("pt-BR", "o alto-falante", SPEAKER), ("pt-BR", "o fone", "Noise Cancelling Headphones X3"),
    ("pt-BR", "o carregador", "Wireless Charging Pad"),
    ("es", "el reloj", "Smartwatch Series 5"), ("es", "la bocina", SPEAKER),
    ("es", "el parlante", SPEAKER), ("es", "los audífonos", "Noise Cancelling Headphones X3"),
    ("es", "el ratón", MOUSE), ("es", "el cargador", "Wireless Charging Pad")])
def test_words_the_pages_do_not_use(checks, language, word, name):
    for other in (PAD, "27-inch 4K Monitor"):       # the cheapest and the dearest of the shop
        wrong = _wrong(checks, {"en": f"The cheapest item in your cart is {word}.",
                                "pt-BR": f"O item mais barato do seu carrinho é {word}.",
                                "es": f"El más barato de tu carrito es {word}."}[language],
                       cart=((name, 1), (other, 1)), language=language)
        assert bool(wrong) == (other == PAD)
    # The same word without its product in the cart.
    assert _wrong(checks, f"The most expensive item in your cart is {word}.",
                  language=language) is None


# --- about the cart -------------------------------------------------------------------------------

# Questions about the whole cart. Each word of the closed list stands in one of them.
PLAIN = {
    "en": ["Which product in my cart is the cheapest?", "what is in my basket now",
           "What do I have in the cart now, and what is the total?",
           "Hi, please tell me which items in my cart are the most expensive",
           "Which one costs the most in my cart?", "What costs the least in my cart?",
           "What's the least expensive thing in my shopping cart right now? Thanks!",
           "Hello! Are there any products in the cart?",
           "Hey, is there something in my cart?",
           "Which of the things that I have in my cart is the cheapest?"],
    "pt-BR": ["Qual produto do meu carrinho é o mais barato?", "O que eu tenho no carrinho agora?",
              "O que tem no meu carrinho agora, e qual é o total?",
              "Oi, quais são os itens mais caros do meu carrinho, por favor?",
              "Olá! Qual o item mais econômico que está no carrinho? Obrigada",
              "O que custa mais no meu carrinho?", "Tem alguma coisa no meu carrinho? Obrigado",
              "Qual a coisa mais cara do meu carrinho?", "Tem algum artigo no meu carrinho?",
              "O que custa menos no meu carrinho?",
              "Quais são as coisas mais caras do meu carrinho?"],
    "es": ["¿Qué producto de mi carrito es el más barato?", "¿Qué hay en mi carrito?",
           "¿Qué tengo ahora en el carrito y cuál es el total?",
           "Hola, ¿cuáles son los artículos más caros de mi carrito, por favor?",
           "¿Qué es lo más económico que está en mi carrito? Gracias",
           "¿Qué cuesta más en mi carrito?", "¿Hay algo en mi carrito?",
           "¿Cuál es la cosa más cara de mi carrito?", "¿Hay alguna cosa en mi carrito?",
           "¿Hay algún producto en mi carrito?", "¿Qué cuesta menos en mi carrito?",
           "¿Cuáles son las cosas más caras del carrito?", "¿Qué productos están en mi carrito?"],
}
UNTRUE = {"en": "The cheapest is the camera.", "pt-BR": "O mais barato é a câmera.",
          "es": "El más barato es la cámara."}


@pytest.mark.parametrize("language", PLAIN)
def test_a_plain_question_about_the_cart(checks, language):
    assert [q for q in PLAIN[language]
            if not _wrong(checks, UNTRUE[language], visitor=q, language=language)] == []


@pytest.mark.parametrize("visitor", [
    "", "Which camera do you like?", "I like my cart", "And in my cart?", "¿Y en mi carrito?",
    "E no carrinho?", "Add the cheapest camera to my cart", "Agrega la más barata a mi carrito",
    "Coloque a mais barata no meu carrinho", "I want the cheapest in my cart",
    "I added the hub. Which one in my cart is the cheapest?", "Which one is the cheapest?"])
def test_another_message_does_not_say_that_the_cart_is_meant(checks, visitor):
    assert _wrong(checks, UNTRUE["en"], visitor=visitor) is None


# Questions about a part of the cart that is without the pad.
NARROW = {
    "en": ["What's the cheapest peripheral in my cart?", "Which is cheaper in my cart, the mouse "
           "or the keyboard?", "What's the cheapest in my cart besides the pad?",
           "Which is the second cheapest in my cart?", "Which one in my cart is cheapest for work?",
           "What else is in my cart?", "Any peripherals under $50 in my cart?",
           "Which of the 2 cheapest in my cart?"],
    "pt-BR": ["Qual o periférico mais barato do meu carrinho?", "Qual é mais barato no meu "
              "carrinho, o mouse ou o teclado?", "Qual o mais barato do meu carrinho além do "
              "mouse pad?", "Qual o segundo mais barato do meu carrinho?",
              "Qual o mais barato do meu carrinho para trabalhar?", "O que mais tem no meu "
              "carrinho?", "Tem mais algo no meu carrinho?", "Tem periférico abaixo de $50 no meu "
              "carrinho?", "Qual o 2º mais barato do meu carrinho?"],
    "es": ["¿Cuál es el periférico más barato de mi carrito?", "¿Cuál es más barato en mi carrito, "
           "el mouse o el teclado?", "¿Cuál es el más barato de mi carrito aparte de la "
           "alfombrilla?", "¿Cuál es el segundo más barato de mi carrito?",
           "¿Cuál es el más barato de mi carrito para trabajar?", "¿Qué más hay en mi carrito?",
           "¿Hay algo más en mi carrito?", "¿Qué más de mi carrito es barato?",
           "¿Hay algún periférico de menos de $50 en mi carrito?"],
}
# True of the mouse and the keyboard, $29.99 and $89.99, and untrue beside the pad, $19.99.
OF_A_PART = {
    "en": ("The cheapest is the mouse.", "The mouse is the cheapest, and one is in your cart.",
           "The mouse is the only one under $50."),
    "pt-BR": ("O mais barato é o mouse.",
              "O mais barato é o mouse, que está com 1 unidade no seu carrinho.",
              "O mouse é o único abaixo de $50."),
    "es": ("El más barato es el mouse.", "El más barato es el mouse, y hay uno en tu carrito.",
           "El mouse es el único por debajo de $50."),
}


@pytest.mark.parametrize("form", range(3))
@pytest.mark.parametrize("language", NARROW)
def test_an_answer_about_a_part_of_the_cart_is_left_alone(checks, language, form):
    def judged(question):
        return _wrong(checks, OF_A_PART[language][form], visitor=question, language=language,
                      cart=((MOUSE, 1), (PAD, 1), (KEYBOARD, 1)))
    assert judged(PLAIN[language][0])
    assert [q for q in NARROW[language] if judged(q)] == []


@pytest.mark.parametrize("language, ask, only, dearest", [
    ("en", "What is {} in my cart?", "The hub is the only one under $100.",
     "The most expensive is the band."),
    ("pt-BR", "O que tem {} no meu carrinho?", "O hub é o único abaixo de $100.",
     "O mais caro é a pulseira."),
    ("es", "¿Qué hay {} en mi carrito?", "El hub es el único de menos de $100.",
     "El más caro es la pulsera.")])
def test_a_question_with_an_amount(checks, language, ask, only, dearest):
    """It is about the items on one side of the amount: "the only one" there is said of the cart
    if the amount is the same, and "the most expensive" is not."""
    under, over = {"en": ("under", "over"), "pt-BR": ("abaixo de", "acima de"),
                   "es": ("por debajo de", "por encima de")}[language]
    for amount in ("$100", "100", "$100.00", "100 dollars", "100 dólares"):
        question = ask.format(f"{under} {amount}")
        assert _wrong(checks, only, visitor=question, language=language), question
        assert not _wrong(checks, dearest, visitor=question, language=language), question
    for amount in ("$50", "$10", "$99.99", "$1,000"):
        question = ask.format(f"{over} {amount}")
        assert not _wrong(checks, only, visitor=question, language=language), question


@pytest.mark.parametrize("language, words", [
    ("en", ("under", "below", "less than", "over", "above", "more than")),
    ("pt-BR", ("abaixo de", "por menos de", "acima de", "por mais de")),
    ("es", ("por debajo de", "de menos de", "por encima de", "de más de"))])
def test_the_words_of_a_question_with_an_amount(checks, language, words):
    ask, only = {"en": ("Is anything {} $100 in my cart?", "The hub is the only one under $100."),
                 "pt-BR": ("Tem algo {} $100 no meu carrinho?", "O hub é o único abaixo de $100."),
                 "es": ("¿Hay algo {} $100 en mi carrito?",
                        "El hub es el único de menos de $100.")}[language]
    assert [w for w in words
            if not _wrong(checks, only, visitor=ask.format(w), language=language)] == []


def test_another_product_in_a_tool_result(checks):
    ask = "Which product in my cart is the cheapest?"
    assert _wrong(checks, UNTRUE["en"], visitor=ask, returned=(CAMERA, HUB))
    assert _wrong(checks, UNTRUE["en"], visitor=ask, returned=(CAMERA, PAD)) is None
    # The sentence itself says that it means the cart.
    assert _wrong(checks, "The cheapest item in your cart is the camera.", returned=(PAD,))
    assert _wrong(checks, "In your cart, the camera is the cheapest.", returned=(PAD,))
    # Here the cart is only where the camera is: it is the question that counts.
    assert _wrong(checks, "The camera, already in your cart, is the cheapest.") is None
    assert _wrong(checks, "The camera, already in your cart, is the cheapest.", visitor=ask)


@pytest.mark.parametrize("language, sentence", [
    ("en", "The camera is the cheapest item in our shop."),
    ("en", "The cheapest camera in the catalog is the camera."),
    ("en", "The camera is the cheapest one we sell."),
    ("en", "The camera is the cheapest on the list."),
    ("en", "The camera is the cheapest of the search results."),
    ("en", "The camera is the cheapest item in its category."),
    ("en", "The camera is the cheapest item in Cameras."),
    ("en", "Among accessories, the camera is the cheapest."),
    ("en", "Among accessories, as I said, the camera is the cheapest."),
    ("en", "I looked, and among accessories the camera is the cheapest."),
    ("en", "Of the devices in your cart, the camera is the cheapest."),
    ("pt-BR", "Dos periféricos do seu carrinho, o mais barato é a câmera."),
    ("es", "De los periféricos de tu carrito, el más barato es la cámara."),
    ("en", "Of everything in your cart over $50, the camera is the cheapest."),
    ("en", "Of the items in your cart that you can wear, the camera is the cheapest."),
    ("en", "In your cart for travel, the camera is the cheapest."),
    ("pt-BR", "Dos itens do seu carrinho acima de $50, o mais barato é a câmera."),
    ("es", "De los productos de tu carrito con pantalla, el más barato es la cámara."),
    ("en", "The camera is the cheapest item in your order."),
    ("en", "The cheapest camera is the camera."),
    ("en", "The camera is the only camera under $30."),
    ("en", "The camera is the only item under $30 with a screen."),
    ("en", "The camera is the only item with GPS."),
    ("pt-BR", "A câmera é o item mais barato da loja."),
    ("pt-BR", "A câmera é o produto de vídeo mais barato."),
    ("pt-BR", "O mais barato do pedido é a câmera."),
    ("es", "La cámara es el producto más barato del catálogo."),
    ("es", "La cámara es el producto de video más barato."),
    ("es", "La cámara es la más barata que tenemos en la tienda."),
    ("es", "El más barato de tu pedido es la cámara."),
])
def test_other_things_than_the_cart_are_left_alone(checks, language, sentence):
    assert _wrong(checks, sentence, language=language, visitor="What is in my cart?") is None


def test_the_shop_beside_the_cart_is_left_alone(checks):
    assert _wrong(checks, "The camera in your cart is the cheapest in the shop.") is None
    assert _wrong(checks, "In our shop, the camera in your cart is the cheapest.") is None


def test_every_word_for_what_is_not_the_cart(checks):
    """After a question about the cart, "the cheapest is …" is judged, and with these words not."""
    ask = "What is in my cart?"
    said = {
        "en": ("The cheapest is the camera, says the {}.",
               "shop store catalog catalogue list search result results category order orders"),
        "pt-BR": ("O mais barato é a câmera, segundo a {}.",
                  "loja catálogo lista busca resultado resultados categoria pedido pedidos"),
        "es": ("El más barato es la cámara, según la {}.",
               "tienda catálogo lista búsqueda resultado resultados categoría pedido orden")}
    for language, (sentence, words) in said.items():
        assert _wrong(checks, sentence.format("lupa"), visitor=ask, language=language)
        judged = [w for w in words.split()
                  if _wrong(checks, sentence.format(w), visitor=ask, language=language)]
        assert judged == []
    for language, sentence in (
            ("en", "We have two, and the cheapest is the camera."),
            ("en", "We sell two, and the cheapest is the camera."),
            ("pt-BR", "Temos dois, e o mais barato é a câmera."),
            ("pt-BR", "Vendemos dois, e o mais barato é a câmera."),
            ("es", "Tenemos dos, y el más barato es la cámara."),
            ("en", "Between them, the cheapest is the camera."),
            ("en", "Of the small ones, the cheapest is the camera."),
            ("en", "For travel, the cheapest is the camera."),
            ("pt-BR", "Dos pequenos, o mais barato é a câmera."),
            ("pt-BR", "Das pequenas, a mais barata é a câmera."),
            ("es", "Entre los pequeños, el más barato es la cámara."),
            ("es", "De los pequeños, el más barato es la cámara."),
            ("es", "Del grupo pequeño, el más barato es la cámara."),
            ("es", "Para viajar, el más barato es la cámara."),
            ("en", "In Audio, the cheapest is the camera."),
            ("en", "Next to the band, the cheapest is the camera."),
            ("pt-BR", "Em Áudio, o mais barato é a câmera."),
            ("pt-BR", "Na linha portátil, o mais barato é a câmera."),
            ("pt-BR", "Fora o hub, o mais barato é a câmera."),
            ("pt-BR", "Dentre as portáteis, o mais barato é a câmera."),
            ("pt-BR", "Tirando o hub, o mais barato é a câmera."),
            ("pt-BR", "Excluindo o hub, o mais barato é a câmera."),
            ("es", "En Audio, el más barato es la cámara."),
            ("es", "Salvo el hub, el más barato es la cámara."),
            ("es", "Quitando el hub, el más barato es la cámara.")):
        assert _wrong(checks, sentence, visitor=ask, language=language) is None, sentence
    for language, sentence in (
            ("en", "In fact, the cheapest is the camera."),
            ("pt-BR", "Na verdade, o mais barato é a câmera."),
            ("es", "De hecho, el más barato es la cámara."),
            ("es", "En realidad, el más barato es la cámara.")):
        assert _wrong(checks, sentence, visitor=ask, language=language), sentence


@pytest.mark.parametrize("language, whole, links, parts, answers", [
    ("en", "The cheapest item in your cart is the hub", (", and", ";", " and", ", but"),
     ("of the wearables", "for tracking workouts"),
     ("the cheapest is the band.", "the band is the cheapest.")),
    ("pt-BR", "O mais barato do seu carrinho é o hub", (" e,", ", e", ";", " e"),
     ("entre os outros dois", "para treinar"),
     ("a mais barata é a pulseira.", "a pulseira é a mais barata.")),
    ("es", "El más barato de tu carrito es el hub", (" y,", ", y", ";", " y"),
     ("entre los otros dos", "para entrenar"),
     ("la más barata es la pulsera.", "la pulsera es la más barata."))])
def test_a_second_comparison_of_a_part_is_left_alone(checks, language, whole, links, parts,
                                                     answers):
    said = [f"{whole}{link} {part}{comma} {answer}"
            for link in links for part in parts for comma in (",", "") for answer in answers]
    if language == "en":
        said.append(f"{whole}, and between the band and the camera, the band is the cheapest.")
    assert [s for s in said if _wrong(checks, s, visitor=PLAIN[language][0],
                                      language=language)] == []


@pytest.mark.parametrize("language, sentence", [
    ("en", "The cheapest item in your cart is the hub, and in your cart, the band is the "
     "cheapest."),
    ("en", "I looked, for you, and yes, the cheapest item in your cart is the band."),
    ("en", "The hub is small, with 7 ports and the band is the cheapest item in your cart."),
    # What stands between commas can also belong to the product, and then narrows nothing.
    ("en", "The band, with 2 units in your cart, is the only item in your cart under $150."),
    ("en", "The band, for running, is still the cheapest item in your cart."),
    ("pt-BR", "A pulseira, com 2 unidades no carrinho, é o item mais barato do seu carrinho."),
    ("es", "La pulsera, con 2 unidades en el carrito, también es el más barato de tu carrito.")])
def test_a_clause_that_names_no_part_does_not_hide_a_comparison(checks, language, sentence):
    assert _wrong(checks, sentence, language=language)


@pytest.mark.parametrize("language, part, wholes", [
    ("en", "the cheapest is the mouse",
     ("the only item in your cart under $25 is the pad",
      "the cheapest item in your cart is the pad")),
    ("pt-BR", "o mais barato é o mouse",
     ("o único item do seu carrinho abaixo de $25 é o mouse pad",
      "o mais barato do seu carrinho é o mouse pad")),
    ("es", "el más barato es el mouse",
     ("el único producto de tu carrito por debajo de $25 es la alfombrilla",
      "el más barato de tu carrito es la alfombrilla"))])
def test_the_cart_is_said_of_what_follows_only(checks, language, part, wholes):
    """After "What's the cheapest peripheral in my cart?", and in both forms."""
    def judged(sentence):
        return _wrong(checks, sentence, visitor=NARROW[language][0], language=language,
                      cart=((MOUSE, 1), (PAD, 1), (KEYBOARD, 1)))
    for whole in wholes:
        assert judged(f"{part}; {whole}.") is None
        assert judged(f"{whole}; {part}.")


def test_the_recorded_choice_from_a_category_is_left_alone(checks):
    assert _wrong(checks, "Agregué el más económico de los productos de audio a tu carrito.",
                  language="es") is None
    for language, sentence in (
            ("en", "I put the camera in your cart, and it is the cheapest."),
            ("en", "I added it: the camera in your cart is the cheapest."),
            ("pt-BR", "Pus no seu carrinho a câmera, e é a mais barata."),
            ("pt-BR", "Coloquei no seu carrinho a câmera, e é a mais barata.")):
        assert _wrong(checks, sentence, language=language) is None, sentence


@pytest.mark.parametrize("cart", [(), ((CAMERA, 1),), ((CAMERA, 3),)])
def test_a_cart_without_two_products_is_left_alone(checks, cart):
    assert _wrong(checks, "The camera is the only item in your cart under $30.", cart=cart) is None


# --- unsure ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("language, sentence", [
    ("en", "The hub is not the only item in your cart under $150."),
    ("en", "The hub isn't the only item in your cart under $150."),
    ("en", "The hub isn’t the only item in your cart under $150."),
    ("en", "Apart from the hub and the band, the camera is the cheapest item in your cart."),
    ("es", "Aparte de la pulsera y el hub, la cámara es el más barato de tu carrito."),
    ("en", "The camera is not the cheapest item in your cart."),
    ("en", "I don't think the camera is the cheapest item in your cart."),
    ("en", "The cheapest item in your cart is not the camera."),
    ("en", "Is the camera the cheapest item in your cart?"),
    ("en", "Did you know the camera is the cheapest item in your cart?"),
    ("en", "If you take out the hub, the camera is the cheapest item in your cart."),
    ("en", "Besides the hub and the band, the camera is the cheapest item in your cart."),
    ("en", "With the hub and the band gone, the camera is the cheapest item in your cart."),
    ("pt-BR", "Com o hub e a pulseira fora, a câmera é o item mais barato do seu carrinho."),
    ("es", "Con el hub y la pulsera fuera, la cámara es el más barato de tu carrito."),
    ("en", "The camera is the cheapest item in your cart if you leave out the rest."),
    ("en", "The camera would be the cheapest item in your cart."),
    ("en", "The camera was the cheapest item in your cart."),
    ("en", "The camera will be the only item in your cart under $30."),
    ("en", "The camera is one of the cheapest items in your cart."),
    ("en", "The camera is one of the cheapest in your cart."),
    ("en", "The camera is the second cheapest item in your cart."),
    ("en", "Earlier I said the camera is the cheapest item in your cart."),
    ("pt-BR", "O hub não é o único item do seu carrinho abaixo de $150."),
    ("pt-BR", "O item mais barato do seu carrinho não é a câmera."),
    ("pt-BR", "Se você tirar o hub, a câmera é o item mais barato do seu carrinho."),
    ("pt-BR", "Sem contar o hub, a câmera é o item mais barato do seu carrinho."),
    ("pt-BR", "A câmera seria o item mais barato do seu carrinho."),
    ("pt-BR", "A câmera era o item mais barato do seu carrinho."),
    ("pt-BR", "A câmera é um dos mais baratos do seu carrinho."),
    ("pt-BR", "A câmera é o segundo item mais barato do seu carrinho."),
    ("es", "El hub no es el único artículo de tu carrito por debajo de $150."),
    ("es", "El más barato de tu carrito no es la cámara."),
    ("es", "¿La cámara es el más barato de tu carrito?"),
    ("es", "Si quitas el hub, la cámara es el más barato de tu carrito."),
    ("es", "Sin el hub y la pulsera, la cámara es el más barato de tu carrito."),
    ("es", "La cámara sería el más barato de tu carrito."),
    ("es", "La cámara es uno de los más baratos de tu carrito."),
])
def test_what_does_not_say_it_of_the_present_cart_is_left_alone(checks, language, sentence):
    assert _wrong(checks, sentence, language=language) is None


@pytest.mark.parametrize("language, sentence, words", [
    ("en", "The camera is the cheapest item in your cart, {} that.",
     ("if", "when", "removing", "without", "besides", "apart from", "except", "after", "aside",
      "other than", "not counting", "excluding", "ignoring", "leaving out")),
    ("pt-BR", "A câmera é o item mais barato do seu carrinho, {} isso.",
     ("se", "quando", "sem", "exceto", *(f"{word} {of}" for word in ("além", "depois")
                                        for of in ("de", "do", "da", "dos", "das")))),
    ("es", "La cámara es el artículo más barato de tu carrito, {} eso.",
     ("si", "cuando", "sin", "excepto", *(f"{word} {of}" for word in (
         "aparte", "además", "después") for of in ("de", "del")))),
    ("en", "I {} the camera is the cheapest item in your cart.", ("said", "never found")),
    ("pt-BR", "Eu {} que a câmera é o item mais barato do seu carrinho.",
     ("disse", "nunca vi", "nem sei", "não acho")),
    ("es", "Yo {} que la cámara es el artículo más barato de tu carrito.", ("dije", "no creo")),
    ("en", "The camera is the cheapest item in your cart, {}.", ("both", "together")),
    ("pt-BR", "A câmera é o item mais barato do seu carrinho, {}.",
     ("juntos", "juntas", "ambos", "ambas", "as duas", "os dois")),
    ("es", "La cámara es el artículo más barato de tu carrito, {}.", ("las dos", "los dos"))])
def test_every_word_that_leaves_a_sentence_alone(checks, language, sentence, words):
    plain = sentence.format("think")        # says nothing
    assert _wrong(checks, plain, language=language)
    assert [w for w in words if _wrong(checks, sentence.format(w), language=language)] == []


def test_wireless_is_no_without(checks):
    cart = ((KEYBOARD, 1), (PAD, 1))
    for language, sentence in (
            ("pt-BR", "O mais barato do seu carrinho é o teclado sem fio."),
            ("es", "El más barato de tu carrito es el teclado sin cable."),
            ("es", "El más barato de tu carrito es el teclado sin hilos.")):
        assert _wrong(checks, sentence, cart=cart, language=language), sentence


def test_no_cart_in_portuguese_is_no_denial(checks):
    for place in ("No seu carrinho,", "No seu carrinho", "No carrinho"):
        assert _wrong(checks, f"{place} a câmera é o item mais barato.", language="pt-BR"), place
    assert _wrong(checks, "No momento a câmera é o item mais barato do seu carrinho.",
                  language="pt-BR")
    assert _wrong(checks, "No seu carrinho, o mais barato é o teclado sem fio.",
                  cart=((KEYBOARD, 1), (HUB, 1)), language="pt-BR")


@pytest.mark.parametrize("language, sentence", [
    ("en", "For both, the band is the most expensive in your cart."),
    ("en", "Together, your two units make it so the band is the most expensive in your cart."),
    ("en", "The band is the most expensive in your cart at $159.98."),
    ("pt-BR", "Somando as duas juntas, a pulseira é o item mais caro do seu carrinho."),
    ("es", "Por las dos juntas, la pulsera es el artículo más caro de tu carrito."),
])
def test_the_price_of_the_line_is_left_alone(checks, language, sentence):
    assert _wrong(checks, sentence, cart=((BAND, 2), (KEYBOARD, 1)), language=language) is None


def test_an_amount_in_another_currency_is_left_alone(checks):
    assert _wrong(checks, "The camera is the only item in your cart under €30.") is None


# --- the recorded replies -------------------------------------------------------------------------

def _recorded(checks):
    """Every sentence of the recorded texts, with what `_wrong` takes for it."""
    for line in REPLAY.read_text("utf-8").splitlines():
        row = json.loads(line)
        for text in row["texts"]:
            before = ""
            for sentence in split_sentences(text):
                yield sentence.text, {
                    "before": before, "cart": row["cart"], "visitor": row["visitor"],
                    "language": row["language"],
                    # A figure of a query is no product of the cart.
                    "returned": row["results"]}
                before = sentence.text


def test_the_replay_rejects_only_the_recorded_sentence(checks):
    said = list(_recorded(checks))
    assert len(said) > 700
    assert [s for s, turn in said if _wrong(checks, s, **turn)] == [RECORDED]


# Every recorded "cheapest" of the cart, with the words for its product.
RECORDED_CHEAPEST = {
    "The cheapest item in your cart is the USB-C hub, and you have one of it.": "the USB-C hub",
    "O mais barato é o hub, que está com 1 unidade no seu carrinho.": "o hub",
    "Ele continua sendo o mais barato do carrinho.": "Ele",
    "O hub continua sendo o mais barato.": "O hub",
    "El más barato de tu carrito es el hub USB-C, y es el único que cuesta menos que los demás "
    "productos.": "el hub USB-C",
    "The cheapest item in your cart is the mouse, and one is left in your cart.": "the mouse",
    "O item mais barato do seu carrinho é o mouse sem fio.": "o mouse sem fio",
    "El producto más barato de tu carrito es el Wireless Mouse Pro.": "el Wireless Mouse Pro",
    "The cheapest item in your cart is the Bluetooth Speaker Mini.": "the Bluetooth Speaker Mini",
    "O mais barato do seu carrinho é o alto-falante bluetooth, que está com 1 unidade.":
        "o alto-falante bluetooth",
    "El más barato de tu carrito es la bocina Bluetooth.": "la bocina Bluetooth",
}
DEARER = {"cheapest": "most expensive", "barato": "caro"}


@pytest.mark.parametrize("sentence", RECORDED_CHEAPEST)
def test_a_recorded_cheapest_that_is_changed_is_rejected(checks, sentence):
    turn = next(t for s, t in _recorded(checks) if s == sentence)
    names = sorted((name for name, _ in turn["cart"]), key=PRICE.get)
    assert len(names) == 3
    word = next(w for w in DEARER if w in sentence)
    for name in names:
        said = sentence.replace(RECORDED_CHEAPEST[sentence], name, 1)
        assert bool(_wrong(checks, said, **turn)) == (name != names[0]), said
        said = said.replace(word, DEARER[word], 1)
        assert bool(_wrong(checks, said, **turn)) == (name != names[-1]), said
    # Before "Ele" stands a sentence with two products.
    assert bool(_wrong(checks, sentence.replace(word, DEARER[word], 1), **turn)) == (
        not sentence.startswith("Ele"))


@pytest.mark.parametrize("limit, over, wrong", [
    ("$30", False, True), ("$50", False, False), ("$100", False, True), ("$200", False, True),
    ("$30", True, True), ("$50", True, True), ("$100", True, True), ("$200", True, True)])
def test_the_recorded_only_with_other_limits(checks, limit, over, wrong):
    """Said of the hub, $39.99, beside $79.99 and $179.99."""
    turn = next(t for s, t in _recorded(checks) if s == RECORDED)
    said = RECORDED.replace("$150", limit)
    if over:
        said = said.replace("abaixo", "acima")
    assert bool(_wrong(checks, said, **turn)) == wrong


# --- hostile input --------------------------------------------------------------------------------

@pytest.mark.parametrize("unit", [
    "the cheapest ", "the cheapest item in your cart ", "and of ", "and of all, the cheapest ",
    "is the cheapest is ", "the only item ",
    "the only item in your cart under $5 ", "it is still now ", "in your cart ", "still ", ", ",
    "and ", "the ", "the cheapest is the the the ", "in the cart, of all ", "more than ",
    "o item mais barato do seu carrinho é ", "que ", " "])
def test_the_time_grows_with_the_length_only(unit):
    def spent(length):
        text = ((unit * length)[:length - 1] + "x").replace("$5", "\ue001" * 2)
        read = Read(text, (), {i: 500 for i in range(len(text)) if text[i:i + 2] == "\ue001" * 2})
        started = time.process_time()
        for _ in range(5):
            wrong_comparison(read, read, [(HUB, 1, 1), (BAND, 1, 2)], text, ())
        return (time.process_time() - started) / 5

    assert spent(MAX_SENTENCE) < 0.03
    assert spent(MAX_SENTENCE) < 3 * spent(MAX_SENTENCE // 2) + 0.002
