"""Products of the shop named in everyday words, `falkorchat/shop_selections.py`
(`docs/plans/cyber-storefront.md` §3.6 d). Pure: no database, no model."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from falkorchat.shop_checks import MAX_SENTENCE, ShopChecks, TurnFacts

CATALOG = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"
DATA = Path(__file__).parent / "data" / "shop-checks"
PRICES = tuple({"name": p["name"], "price": p["price"]}
               for p in json.loads(CATALOG.read_text("utf-8"))["products"])
# Written before the check, and a second part after it; "gap" is a fault it does not find.
SENTENCES = json.loads((DATA / "selection_sentences.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def _found(checks, reply, language="en", visitor="what do you have?", selection=True):
    facts = TurnFacts(language, visitor, prices=PRICES, selection=selection)
    return [(f.check, f.found) for s in checks.check_reply(reply, facts) for f in s.faults]


def _named(checks, reply, language="en", visitor="what do you have?"):
    return [found for check, found in _found(checks, reply, language, visitor) if check == "name"]


def test_there_are_enough_sentences():
    for language in ("en", "pt-BR", "es"):
        kinds = [r["kind"] for r in SENTENCES if r["language"] == language]
        assert kinds.count("wrong") >= 20 and kinds.count("right") >= 40


@pytest.mark.parametrize("row", SENTENCES, ids=lambda r: r["reply"][:50])
def test_my_sentences(checks, row):
    """A right one gets the same verdict as in a turn without a selection: the older checks have
    their own view of two of them, and the cart of these turns is empty."""
    told = [row["reply"], row["language"], row["visitor"]]
    without = _found(checks, *told, selection=False)
    if row["kind"] == "wrong":
        if "\n- " not in row["reply"]:         # lists in lines: `test_shop_lists.py`
            assert without == []        # nothing is rejected in any other turn
        assert _named(checks, *told)
    elif row["kind"] == "right":
        assert _found(checks, *told) == without


# --- the recorded sentences -----------------------------------------------------------------------

@pytest.mark.parametrize("language, visitor, reply, found", [
    ("es", "qué hay entre 76 y 85 dólares?",
     "Entre $76 y $85 solo encontré un producto: la pulsera de actividad. Es de la categoría "
     "Wearables. ¿Quieres que te dé más detalles sobre ella?", ["la pulsera"]),
    ("pt-BR", "o que vcs vendem entre 170 e 260 dólares?",
     "Nessa faixa de preço temos três opções: uma câmera de ação, um fone e um smartwatch. Quer "
     "que eu traga mais detalhes sobre algum deles?",
     ["uma câmera de ação, um fone e um smartwatch"]),
    ("en", "anything for music under 210 dollars?",
     "We don't have a music category, but two audio products are under $210. The first is a "
     "palm-sized Bluetooth speaker with 10 W of sound. The second is an over-ear pair of "
     "noise-cancelling headphones with up to 35 hours of battery. Which sounds more like what "
     "you need?",
     ["a palm-sized Bluetooth speaker", "an over-ear pair of noise-cancelling headphones"]),
])
def test_the_recorded_faults(checks, language, visitor, reply, found):
    assert _named(checks, reply, language, visitor) == found


@pytest.mark.parametrize("language, visitor, reply", [
    ("en", "Hi! What do you sell?",
     "We sell electronics and accessories across several categories: Peripherals (mouse pads, "
     "mice, keyboards, webcams), Accessories (charging pads, laptop stands, USB-C hubs), Audio "
     "(speakers and noise-cancelling headphones), Wearables (fitness trackers and smartwatches), "
     "Smart Home, Storage (portable SSD), Cameras (action camera) and Displays (4K monitor)."),
    ("en", "do you sell any screens?", "Yes, we carry one screen: the 27-inch 4K Monitor."),
    ("en", "ok. I need something for video calls, max 80 bucks",
     "For video calls, a webcam is the best fit. Webcam HD 1080p is under $80. Do you want the "
     "full details on the webcam, or should I add one to your cart?"),
    ("es", "hola, qué productos nuevos tienen?",
     "¡Hola! Actualmente tenemos dos productos nuevos: el teclado mecánico Mechanical Keyboard "
     "K200 (categoría Periféricos) y la cámara de acción Action Camera 4K (categoría Cámaras)."),
    ("es", "ponme 4 monitores y 1 mouse inalámbrico",
     "Es el único monitor que tenemos en el catálogo, así que todas las unidades son de ese "
     "modelo."),
    ("es", "el teclado viene sin bloque numérico?",
     "Ya agregué 2 teclados y 3 soportes para laptop a tu carrito."),
    ("pt-BR", "o que tem na faixa de 45 a 55 dólares?",
     "Na faixa de $45 a $55 encontrei um produto: a Bluetooth Speaker Mini, da categoria Áudio."),
])
def test_recorded_right_replies(checks, language, visitor, reply):
    assert _found(checks, reply, language, visitor) == []


# --- each rule by itself --------------------------------------------------------------------------

def test_the_model_is_told_exactly_this(checks):
    facts = TurnFacts("en", "anything?", prices=PRICES, selection=True)
    [fault] = checks.check("We have two options: a mouse and a hub.", facts)
    assert (fault.check, fault.found, fault.of_cart) == ("name", "a mouse and a hub", False)
    assert fault.message == (
        '"a mouse and a hub": when you say which products there are or were found, use their '
        'exact names from the tool results. Otherwise speak of "these" and do not say what they '
        'are.')


def test_no_ordinary_words_are_offered_for_a_selection(checks):
    def told(selection):
        [fault] = checks.check("- Teclado Mecánico", TurnFacts(
            "es", prices=PRICES, selection=selection))
        return fault.message
    start = ('"Teclado Mecánico" is written like a product name but is not one of this shop. Use '
             'the exact name from the cart or from a tool result, or ')
    assert told(True) == start + "leave it out."
    assert told(False) == start + "an ordinary word in lower case."


@pytest.mark.parametrize("reply, visitor, found", [
    # One product is the answer only to an open question.
    ("We have a webcam.", "what do you have for calls?", ["a webcam"]),
    ("We have a webcam.", "do you have a webcam?", []),
    ("We have a webcam.", "thanks", []),
    ("We have a webcam and headphones.", "thanks", ["a webcam and headphones"]),
    ("We have a webcam and keyboards.", "thanks", []),
    # "There is" may tell the parts of the product that the visitor asked about.
    ("There is a stand and a screen.", "what do you have?", ["a stand and a screen"]),
    ("There is a stand and a screen.", "what does the monitor have?", []),
    ("There is a stand.", "what do you have?", []),
    # Kinds of goods, with an exact number or without.
    ("We have two options: keyboards and mice.", "what?", []),
    ("We have two options: headphones and speakers.", "what?", []),
    ("We have three products: mouse, keyboard and webcam.", "what?",
     ["mouse, keyboard and webcam"]),
    ("We have many products: mouse, keyboard and webcam.", "what?", []),
    ("We have 15 products: mouse, keyboard and webcam.", "what?", []),
    ("We have two options: headphones and a speaker.", "what?", ["headphones and a speaker"]),
    ("We have several options, headphones and a speaker.", "what?",
     ["headphones and a speaker"]),
    # Words between the article and the product that make it something else.
    ("We have a cable for the webcam and a box for the keyboard.", "what?", []),
    ("We have two options: the speaker is lighter, the webcam is cheaper.", "what?", []),
    ("We have two ideas: a cheaper keyboard and the rest later.", "what?", []),
    # Denied, or not said by the shop.
    ("If we have a mouse and a webcam in stock, I can tell you.", "what?", []),
    ("I found that we have a mouse and a webcam.", "what?", []),
    # The cart, by its words or by what was said before.
    ("You have two products: a mouse and a webcam.", "what?", []),
    ("You have two options: a mouse and a webcam.", "what?", ["a mouse and a webcam"]),
    ("There are two items: a mouse and a webcam.", "what?", ["a mouse and a webcam"]),
    ("Two items: a mouse and a webcam.", "what?", []),
    ("There are two products: a mouse and a webcam in your order.", "what?", []),
    # A comparison, and what is no comparison.
    ("The only product under $20 is the mouse pad.", "what?", ["the mouse pad"]),
    ("The only product with a cover is the webcam.", "what?", []),
    ("The only product under $90 with a cover is the webcam.", "what?", []),
    ("The products with a battery are the speaker and the watch.", "what?", []),
    ("The products under $60 are a speaker and a webcam.", "what?", ["a speaker and a webcam"]),
    ("The products under $60 are the speaker.", "what?", []),
    ("Our bestsellers are mice, a speaker and a webcam.", "what?", []),
    # A question.
    ("We have a mouse and a webcam, which one do you like?", "what?", []),
    ("We have a mouse-pad and a webcam-stand.", "what?", ["a mouse-pad and a webcam-stand"]),
    # Where the products begin.
    ("We have in that price range a mouse and a webcam.", "what?", ["a mouse and a webcam"]),
    ("Two products are under $60, a speaker and a webcam.", "what?", ["a speaker and a webcam"]),
    ("Two products, a mouse and a keyboard, work without a hub.", "what?", []),
    ("We have two options: you try it first, or a webcam replaces it.", "what?", []),
    ("We have a cable, mouse included, and a webcam.", "what?", []),
    ("We have a choice of mice and a webcam.", "what?", []),
    # Without articles there must be as many words as products.
    ("We have two products, mouse and webcam.", "what?", ["mouse and webcam"]),
    ("We have one product: headphones.", "what?", ["headphones"]),
    ("We have two products: mice and a webcam.", "what?", []),
    ("We have two options: mouse and nothing else.", "what?", []),
])
def test_what_makes_it_an_announcement(checks, reply, visitor, found):
    assert _named(checks, reply, "en", visitor) == found


@pytest.mark.parametrize("reply, found", [
    # The two sentences belong together only without an exact name.
    ("Two products fit. The first is a speaker.", ["a speaker"]),
    ("There are two in that range. One is a speaker, the other is a webcam.", ["a speaker"]),
    ("Two products fit, among them the Webcam HD 1080p. The other is a speaker.", []),
    ("The Webcam HD 1080p is one. Two products fit. The other is a speaker.", []),
    ("Two products are under $210. I can put one in your cart. The first is a speaker.",
     ["a speaker"]),
    ("Both are good. The first is a speaker.", []),
    ("Two products fit. The first is the lighter speaker.", []),
    ("Two products fit. The first is a good match for the webcam.", []),
    # A list in lines.
    ("These are your options:\n- a mouse\n- a webcam\n- keyboards",
     ["a mouse", "a webcam", "keyboards"]),
    ("These are your options:\n- a mouse\n\nThe webcam is new:\n- a webcam", ["a mouse"]),
    ("Your cart now has these products:\n- a mouse", []),
    ("We have two options.\n- a mouse\n- a webcam", ["a mouse", "a webcam"]),
    ("What you can do with it:\n- a mouse", []),
])
def test_what_the_sentences_before_say(checks, reply, found):
    assert _named(checks, reply) == found


@pytest.mark.parametrize("language, reply, found", [
    ("en", "Your cart has 2 items now. There are two products: a mouse and a webcam.", []),
    ("en", "Your cart has 0 items. There is a mouse and a webcam.", []),
    ("en", "Your cart is empty. Two products fit. The first is a speaker.", []),
    ("en", "Your cart is empty. We have two products, a mouse and a webcam.",
     ["a mouse and a webcam"]),
    ("en", "Your cart is empty. We have two products: a mouse and a webcam.",
     ["a mouse and a webcam"]),
    ("en", "Your cart is empty. We have a mouse and a webcam.", ["a mouse and a webcam"]),
    ("en", "Your cart is empty. The products under $60 are a mouse and a webcam.", []),
])
def test_after_words_about_the_cart(checks, language, reply, found):
    assert _named(checks, reply, language) == found


def test_an_unknown_article_before_a_pair(checks):
    assert _named(checks, "Tenemos unos auriculares y un altavoz.", "es") == [
        "unos auriculares y un altavoz"]
    assert _named(checks, "Tenemos unos teclados y unos altavoces.", "es") == []


@pytest.mark.parametrize("language, reply, found", [
    ("pt-BR", "Você tem dois produtos: um mouse e uma webcam.", []),
    ("es", "Tienes dos productos: un mouse y una webcam.", []),
    ("pt-BR", "Dois produtos custam menos de $60, um mouse e uma webcam.",
     ["um mouse e uma webcam"]),
    ("es", "Dos productos cuestan menos de $60, un mouse y una webcam.",
     ["un mouse y una webcam"]),
    ("pt-BR", "Os produtos com bateria são o mouse e o relógio.", []),
    ("es", "Los productos con batería son el mouse y el reloj.", []),
    ("pt-BR", "Temos um cabo para a webcam e uma caixa para o teclado.", []),
    ("es", "Tenemos un cable para la webcam y una caja para el teclado.", []),
    ("pt-BR", "Temos duas opções: o fone dura mais, a webcam custa menos.", []),
    ("es", "Tenemos dos opciones: el altavoz dura más, la webcam cuesta menos.", []),
    ("pt-BR", "Temos também um mouse e uma webcam.", ["um mouse e uma webcam"]),
    ("es", "Tenemos también un mouse y una webcam.", ["un mouse y una webcam"]),
    ("pt-BR", "Temos uns fones e uma webcam.", ["uns fones e uma webcam"]),
])
def test_the_same_in_the_other_languages(checks, language, reply, found):
    assert _named(checks, reply, language) == found


# The plainest answers to "Do you have any peripherals?" and "What do you have for under $50?".
_GRID = {
    "en": ("a mouse pad, a mouse and a webcam", ["We have", "I found", "There are"],
           ["3", "three"],
           ["", " peripherals", " accessories", " wearables", " in that category",
            " in Peripherals", " under $50"],
           ["These are a mouse and a webcam.",
            "These are our peripherals: a mouse and a webcam."]),
    "pt-BR": ("um mousepad, um mouse e uma webcam", ["Temos", "Encontrei", "Há", "São"],
              ["3", "três"],
              ["", " periféricos", " acessórios", " vestíveis", " nessa categoria",
               " em Periféricos", " por menos de $50"],
              ["São um mouse e uma webcam.",
               "Esses são os nossos periféricos: um mouse e uma webcam."]),
    "es": ("una alfombrilla, un mouse y una cámara web", ["Tenemos", "Encontré", "Hay", "Son"],
           ["3", "tres"],
           ["", " periféricos", " accesorios", " wearables", " en esa categoría",
            " en Periféricos", " por menos de $50"],
           ["Son un mouse y una cámara web.",
            "Estos son nuestros periféricos: un mouse y una cámara web."]),
}
_PLAIN = [(language, reply) for language, (products, says, numbers, of, more) in _GRID.items()
          for reply in [f"{s} {n}{o}: {products}." for s in says for n in numbers for o in of]
          + more]


@pytest.mark.parametrize("language, reply", _PLAIN)
def test_the_plainest_answers(checks, language, reply):
    visitor = {"en": "what do you have under 50 dollars?",
               "pt-BR": "o que vocês têm até 50 dólares?",
               "es": "¿qué tienen por menos de 50 dólares?"}[language]
    assert _named(checks, reply, language, visitor)
    assert not [f for f in _found(checks, reply, language, visitor, selection=False)
                if f[0] == "name"]


def test_there_are_160_of_them():
    assert len(_PLAIN) == 160


@pytest.mark.parametrize("language, reply, found", [
    # Any announcement by the shop with a colon, but two products or more.
    ("en", "Yes, we have what you need: a mouse and a webcam.", ["a mouse and a webcam"]),
    ("en", "We have good news: a mouse is enough.", []),
    ("en", "We have it all: mice, keyboards and webcams.", []),
    ("en", "We have it all: mice, a keyboard and a webcam.", []),
    ("en", "We have one for you: headphones and a stand.", ["headphones and a stand"]),
    ("en", "We have some: headphones and earbuds.", []),
    ("en", "We have four: a mouse, webcam and keyboard.", ["a mouse, webcam and keyboard"]),
    # "There are" says nothing about the shop, unless a number, a category or a place follows.
    ("en", "There are two good ways to go: a stand if he works at a desk, or a speaker if he "
           "likes music.", []),
    ("pt-BR", "Há dois bons caminhos: um suporte, se ele trabalha na mesa, ou uma caixa de som, "
              "se ele gosta de música.", []),
    ("es", "Hay dos buenos caminos: un soporte, si trabaja en un escritorio, o un parlante, si "
           "le gusta la música.", []),
    ("en", "There are two peripherals in that price range: a mouse and a webcam.",
     ["a mouse and a webcam"]),
    ("en", "There are other ways: a stand or a speaker.", []),
    # "These are": as the subject, at the start or after a comma.
    ("en", "Yes, these are a speaker and a pair of headphones.",
     ["a speaker and a pair of headphones"]),
    ("en", "They are a speaker and headphones.", ["a speaker and headphones"]),
    ("pt-BR", "Esses são uma caixa de som e um fone.", ["uma caixa de som e um fone"]),
    ("es", "Sí, estos son un parlante y unos auriculares.", ["un parlante y unos auriculares"]),
    ("en", "These are headphones and a stand.", ["headphones and a stand"]),
    ("en", "If we have both: a mouse and a webcam work on one hub.", []),
    ("en", "These are a good match for a webcam.", []),
    ("en", "These are a speaker for travel.", []),
    ("en", "These are a mouse for work and keyboards.", []),
    ("en", "These are for typing and a webcam.", []),
    # Said of two products, or of anything but the shop's goods.
    ("en", "They are quite different: the speaker fills a room, the headphones block noise.", []),
    ("pt-BR", "São diferentes: a caixa de som tem 10 W, o fone cancela o ruído.", []),
    ("es", "Las dos son buenas: la cámara web para llamadas, la cámara de acción para viajes.",
     []),
    ("en", "These are for different uses: the speaker plays for everyone, the headphones only "
           "for you.", []),
    ("en", "These are the main points:\n- the speaker for a room\n- the headphones for travel",
     []),
    ("en", "These are the accessories under $50: a mouse and a webcam.",
     ["a mouse and a webcam"]),
    ("pt-BR", "Estas são as nossas câmeras: uma webcam e uma câmera de ação.",
     ["uma webcam e uma câmera"]),
    ("pt-BR", "São os acessórios: um mouse e uma webcam.", ["um mouse e uma webcam"]),
    ("es", "Son los accesorios: un mouse y una webcam.", ["un mouse y una webcam"]),
    ("en", "These are light: a mouse weighs little and a webcam even less.", []),
    ("pt-BR", "Os produtos com bateria são o mouse e o relógio.", []),
    ("pt-BR", "Os que são um mouse e uma webcam ficam na mesa.", []),
    ("pt-BR", "Esses que são os menores: um mouse e uma webcam.", []),
    ("es", "Los que son más chicos: un mouse y una cámara web.", []),
    # A number of items can be the cart's.
    ("pt-BR", "Pronto, são só dois itens: um mouse e uma webcam.", []),
    ("es", "Listo, son 2 artículos: un mouse y una cámara web.", []),
    ("en", "Your cart is empty. There are two: a mouse and a webcam.", []),
    ("en", "Your cart is empty. These are a mouse and a webcam.", []),
    ("en", "Your cart is empty. We have two: a mouse and a webcam.", ["a mouse and a webcam"]),
    # The list, or "the first", in the sentences after.
    ("en", "We have two peripherals:\n- a mouse\n- a webcam", ["a mouse", "a webcam"]),
    ("en", "There are two peripherals:\n- a mouse\n- a webcam", ["a mouse", "a webcam"]),
    ("en", "Your cart is empty. There are two:\n- a mouse\n- a webcam", []),
])
def test_an_announcement_without_the_word_product(checks, language, reply, found):
    assert _named(checks, reply, language) == found


def test_a_long_sentence_is_read_quickly(checks):
    for unit in ("we have a ", "two products are the ", "a mouse, ", "we have two options in "):
        text = (unit * MAX_SENTENCE)[:MAX_SENTENCE - 1]
        started = time.perf_counter()
        _found(checks, text)
        assert time.perf_counter() - started < 2
