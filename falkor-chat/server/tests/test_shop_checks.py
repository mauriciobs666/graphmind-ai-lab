"""The two checks on the agent's own words, `falkorchat/shop_checks.py`
(`docs/plans/cyber-storefront.md` §3.6 d). Pure: no database, no model."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from falkorchat import shop_replies
from falkorchat.shop_checks import MAX_AMOUNTS, ShopChecks, TurnFacts, split_sentences
from falkorchat.shop_topic import speaks

DATA = Path(__file__).parent / "data" / "shop-checks"
CATALOG = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"

PRICES = {
    "Wireless Mouse Pro": 29.99, "Mechanical Keyboard K200": 89.99, "Gaming Mouse Pad XL": 19.99,
    "Webcam HD 1080p": 59.99, "27-inch 4K Monitor": 349.99, "USB-C Hub 7-in-1": 39.99,
    "Laptop Stand Aluminum": 34.99, "Wireless Charging Pad": 24.99,
    "Noise Cancelling Headphones X3": 199.99, "Bluetooth Speaker Mini": 49.99,
    "Portable SSD 1TB": 109.99, "Smartwatch Series 5": 249.99, "Fitness Tracker Band": 79.99,
    "Action Camera 4K": 179.99, "Smart Home Hub": 89.99,
}


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def _cart(**quantities):
    names = {"mouse": "Wireless Mouse Pro", "keyboard": "Mechanical Keyboard K200",
             "headphones": "Noise Cancelling Headphones X3", "pad": "Gaming Mouse Pad XL"}
    items = [{"name": names[k], "quantity": q, "price": PRICES[names[k]]}
             for k, q in quantities.items()]
    subtotal = round(sum(i["price"] * i["quantity"] for i in items), 2)
    shipping = 0 if not items or subtotal >= 150 else 15
    return {"items": items, "subtotal": subtotal, "shipping": shipping,
            "total": round(subtotal + shipping, 2)}


def _facts(language="en", visitor="", texts=(), prices=(), cart=None, orders=()):
    return TurnFacts(language=language, visitor_message=visitor, product_texts=tuple(texts),
                     prices=tuple({"name": n, "price": PRICES[n]} for n in prices),
                     cart=cart or _cart(), orders=tuple(orders))


def _found(checks, sentence, language="en", **facts):
    return [f.check for f in checks.check(sentence, _facts(language, **facts))]


# --- the labelled sentences ------------------------------------------------------------------

def _rows(name):
    path = DATA / name
    return [json.loads(ln) for ln in path.read_text("utf-8").splitlines()] if path.exists() else []


# The development set was written before the checks, and its later lines before the change they
# ask for. The extra set was written afterwards,
# in four batches, each scored once before anything was fixed.
ROWS = _rows("dev_set.jsonl") + _rows("extra_set.jsonl")


def test_the_labelled_sentences_are_loaded():
    assert len(ROWS) >= 700


@pytest.mark.parametrize("language", ["en", "pt-BR", "es"])
def test_the_page_texts_themselves_pass(checks, language):
    for item in json.loads(CATALOG.read_text("utf-8"))["products"]:
        page = item["text"][language]
        lines = [f"{s['label']}: {s['value']}" for s in page["specs"]]
        texts = [page["tagline"], page["description"], *lines]
        reply = " ".join(texts[:2]) + "\n" + "\n".join(f"- {ln}" for ln in lines)
        reply += "\n" + "\n".join("- **{}:** {}".format(*ln.split(": ", 1)) for ln in lines)
        assert [s for s in checks.check_reply(reply, _facts(language, texts=texts)) if s.faults
                ] == []


@pytest.mark.parametrize("row", [r for r in ROWS if not r["class"].startswith("gap-")],
                         ids=lambda r: r["id"])
def test_labelled_sentence(checks, row):
    found = {f.check for f in checks.check(row["sentence"], TurnFacts.from_row(row))}
    kind = row["class"].split("-")[0]
    if kind == "ok":
        assert found == set()
    else:
        assert kind in found


# --- names -----------------------------------------------------------------------------------

# Written by the model in the runs of salesperson-query-graph-data-report.md (DEF-1).
RECORDED = [
    ("es", "Pantalla para juegos XL", "Gaming Mouse Pad XL"),
    ("es", "Mouse de juego XL", "Gaming Mouse Pad XL"),
    ("es", "Mouse de juego Wireless Pro", "Wireless Mouse Pro"),
    ("pt-BR", "Mouse de Gaming XL", "Gaming Mouse Pad XL"),
    ("pt-BR", "Mouse de Gaming Pad XL", "Gaming Mouse Pad XL"),
    ("pt-BR", "Mouse de Gaming Padro XL", "Gaming Mouse Pad XL"),
    ("pt-BR", "Mousepad para Gaming XL", "Gaming Mouse Pad XL"),
]


@pytest.mark.parametrize("frame", ["{}", "- {}: $19.99", "**{}**", "1. **{}** – $19.99", "La {}."])
@pytest.mark.parametrize("visitor", ["", "{} ?", "me gusta el {}, gracias"])
@pytest.mark.parametrize("language, wrong, exact", RECORDED)
def test_recorded_wrong_names(checks, language, wrong, exact, visitor, frame):
    found = _found(checks, frame.format(wrong), language, visitor=visitor.format(exact),
                   prices=PRICES)
    assert "name" in found


EXACT_IN_TEXT = "The Gaming Mouse Pad XL goes well with it."


@pytest.mark.parametrize("sentence", ["The Gaming Mouse is there.", "Take the XL Pad."])
def test_an_exact_name_in_the_product_text_exempts_nothing(checks, sentence):
    assert _found(checks, sentence, texts=[EXACT_IN_TEXT]) == ["name"]


@pytest.mark.parametrize("name", PRICES)
@pytest.mark.parametrize("frame", ["The {} is here.", "- {}", "**{}**: good", "“{}”", "{}'s box",
                                   "Is it the {}?", "({})", "2 × {}"])
@pytest.mark.parametrize("language", ["en", "pt-BR", "es"])
def test_exact_names_pass_everywhere(checks, name, frame, language):
    assert _found(checks, frame.format(name), language) == []


ORDINARY = ["Smart Home Hub", "Wireless Charging Pad", "Fitness Tracker Band",
            "27-inch 4K Monitor"]


@pytest.mark.parametrize("name", PRICES)
def test_a_whole_name_in_another_case(checks, name):
    lower = name.lower() if name != "27-inch 4K Monitor" else "27-inch 4K monitor"
    expected = [] if name in ORDINARY else ["name"]
    assert _found(checks, f"I like the {lower} a lot.") == expected
    assert _found(checks, f"- {lower}: good") == ["name"]
    assert _found(checks, f"I like the **{lower}** a lot.") == ["name"]
    assert _found(checks, f"I like the {name.upper()} a lot.") == ["name"]


@pytest.mark.parametrize("wrong", [
    "USB C Hub 7 in 1", "USB-C Hub 7–in–1", "Wireless-Mouse-Pro", "Mechanical Keyboard K-200",
    "Gaming Mousepad XL", "Portable SSD 1 TB", "Webcam HD 1080 p", "Wireless Mouse Pros",
    "Smart Watch Series 5", "Noise-Cancelling Headphones X3", "Smart Home Hubs",
])
@pytest.mark.parametrize("language", ["en", "pt-BR", "es"])
def test_a_whole_name_with_other_dashes_or_spacing(checks, wrong, language):
    # The visitor's own spelling is no licence for a whole name.
    for visitor in ("", f"do you have the {wrong}?"):
        found = _found(checks, f"We have the {wrong} in stock.", language, visitor=visitor)
        assert "name" in found


def test_dashes_and_spaces_that_look_the_same_are_the_same(checks):
    assert _found(checks, "The USB\u2011C\u00a0Hub 7\u2011in\u20111 has HDMI.") == []


@pytest.mark.parametrize("wrong", [
    "Wireless Mouse Pro Max", "Mechanical Keyboard K200 RGB Edition",
    "Smartwatch Series 5 Pro", "Portable SSD 1TB Plus",
])
def test_an_extended_name(checks, wrong):
    assert _found(checks, f"The {wrong} is new.") == ["name"]


@pytest.mark.parametrize("language, sentence", [
    ("en", "Try the k200 instead."),
    ("en", "The hub is 7 in 1."),
    ("en", "Our x3 headphones are great."),
    ("es", "El teclado K-200 es bueno."),
    ("es", "El reloj serie 5 es bueno."),
    ("pt-BR", "O tapete xl é grande."),
    ("pt-BR", "O mouse Pro é bom."),
    ("pt-BR", "Suporte para Notebook por $34.99."),
])
def test_model_marks_and_joined_phrases(checks, language, sentence):
    assert _found(checks, sentence, language, prices=PRICES) == ["name"]


@pytest.mark.parametrize("sentence", [
    "Um presente pro seu pai.", "Pro seu escritório, o mouse é ótimo.",
])
def test_portuguese_pro_is_a_word(checks, sentence):
    assert _found(checks, sentence, "pt-BR") == []


def test_x3_after_an_exact_name_is_a_quantity(checks):
    assert _found(checks, "Wireless Mouse Pro x3 is $89.97.") == []


@pytest.mark.parametrize("visitor, expected", [
    ("I meant the xl one", []), ("I meant the big one", ["name"]),
    ("I meant the Gaming Mouse Pad XL", ["name"]),
])
def test_a_mark_the_visitor_used(checks, visitor, expected):
    assert _found(checks, "The XL one covers the desk.", visitor=visitor) == expected


@pytest.mark.parametrize("language, sentence, visitor", [
    ("es", "La Pantalla para juegos XL cubre todo.", "quiero el XL"),
    ("en", "The Wireless Mouse is quiet.", "do you have a wireless mouse?"),
    ("pt-BR", "O Teclado Mecânico é ótimo.", "tem teclado mecânico?"),
])
def test_the_visitor_does_not_license_a_name_he_did_not_write(checks, language, sentence, visitor):
    assert _found(checks, sentence, language, visitor=visitor) == ["name"]


@pytest.mark.parametrize("language, line", [
    ("en", "Stand: Adjustable height and tilt"),
    ("en", "Pad thickness: 8 mm"),
    ("en", "Wireless: Wi-Fi, Zigbee, Bluetooth"),
    ("pt-BR", "Tela: AMOLED de 1,4 polegada"),
    ("pt-BR", "Base: Ajuste de altura e inclinação"),
    ("es", "Pantalla: AMOLED de 1.4 pulgadas"),
])
@pytest.mark.parametrize("frame", ["{}", "- {}", "* {}", "- **{}:**{}"])
def test_a_specification_line_passes_only_with_its_text(checks, language, line, frame):
    label, value = line.split(":", 1)
    said = frame.format(*(line,) if frame.count("{}") == 1 else (label, value))
    said = "See: the " + said if frame == "{}" else said
    assert _found(checks, said, language, texts=[line]) == []


@pytest.mark.parametrize("language, sentence, line, expected", [
    ("en", "- Stand with adjustable height", "Stand: Adjustable height and tilt", []),
    ("pt-BR", "- Tela de 1,4 polegada", "Tela: AMOLED de 1,4 polegada", []),
    ("pt-BR", "- Tela de 1,4 polegada", "Bateria: Até 6 dias", ["name"]),
    ("pt-BR", "- Tela para jogos: $19.99", "Tela: AMOLED de 1,4 polegada", ["name"]),
])
def test_a_specification_line_in_other_words(checks, language, sentence, line, expected):
    assert _found(checks, sentence, language, texts=[line],
                  prices=["Gaming Mouse Pad XL"]) == expected


@pytest.mark.parametrize("sentence, text", [
    ("The Wireless part is Wi-Fi.", "Wireless: Wi-Fi"),      # a distinctive word
    ("The Stand moves.", "Stand: Adjustable height"),        # a product word
])
def test_the_product_text_exempts_both_halves(checks, sentence, text):
    assert _found(checks, sentence) == ["name"]
    assert _found(checks, sentence, texts=[text]) == []


@pytest.mark.parametrize("language, sentence", [
    ("en", "The mouse I showed you works with an iPhone."),
    ("en", "The Bluetooth speaker and the USB-C hub are small."),
    ("en", "The Smart Home category has one hub."),
    ("en", "It works with a MacBook Pro."),
    ("en", "Wireless charging is slower than a cable."),
    ("en", "- Quiet clicks, good for a shared office"),
    ("es", "¿Quieres el mouse? ¿O el teclado?"),
    ("es", "Lo enviamos a Calle Central 12."),
    ("es", "Anotado: Plaza del Soporte 8."),
    ("en", "We ship it to 15 Monitor Street."),
    ("es", "Está en Relojes y pulseras."),
    ("pt-BR", "O SSD externo cabe no bolso."),
    ("pt-BR", "Está em Casa inteligente."),
])
def test_ordinary_sentences(checks, language, sentence):
    assert _found(checks, sentence, language) == []


@pytest.mark.parametrize("language, phrase", [
    ("pt-BR", "Pulseiras de Atividades"), ("pt-BR", "- monitores 4K de 27 polegadas"),
    ("pt-BR", "- Monitores 4K de 27 polegadas"), ("pt-BR", "- pulseiras fitness"),
    ("pt-BR", "- centrais para casa inteligente"), ("pt-BR", "Temos os Monitores 4K."),
    ("pt-BR", "As Centrais Inteligentes chegaram."), ("pt-BR", "- câmeras de ação"),
    ("pt-BR", "- relógios inteligentes"), ("pt-BR", "**Monitores 4K**"),
    ("es", "Pulseras de Actividad"), ("es", "- monitores 4K de 27 pulgadas"),
    ("es", "- pulseras de actividad"), ("es", "- centrales para el hogar"),
    ("es", "Tenemos los Monitores 4K."), ("es", "- cámaras de acción"),
    ("es", "- relojes inteligentes"), ("en", "- 4K displays"), ("en", "- action cameras")])
def test_a_wrong_name_in_the_plural(checks, language, phrase):
    assert _found(checks, phrase, language, prices=PRICES) == ["name"]


@pytest.mark.parametrize("language, sentence", [
    ("pt-BR", "Seu carrinho tem 2 monitores 4K de 27 polegadas."),
    ("pt-BR", "Seu carrinho tem 2 pulseiras fitness e 1 base de carregamento sem fio."),
    ("pt-BR", "As centrais para casa inteligente e as bases de carregamento sem fio são boas."),
    ("pt-BR", "Seu carrinho tem 2 smart home hubs e 1 wireless charging pad."),
    ("pt-BR", "Você tem 3 fitness tracker bands e 2 27-inch 4K monitors no carrinho."),
    ("pt-BR", "Monitores 4K são ótimos para fotos."),
    ("es", "Tu carrito tiene 2 monitores 4K de 27 pulgadas."),
    ("es", "Tienes 2 pulseras de actividad, 1 base de carga inalámbrica y 2 centrales."),
    ("es", "Tu carrito tiene 2 smart home hubs y 2 wireless charging pads."),
    ("es", "Tienes 1 fitness tracker band y 1 27-inch 4k monitor en el carrito."),
    ("en", "Your cart has 2 27-inch 4K monitors and 3 smart home hubs."),
    ("en", "You have 2 fitness tracker bands and 1 wireless charging pad.")])
def test_everyday_words_for_the_four_products_also_in_the_plural(checks, language, sentence):
    held = {name: int(m[1]) for name, word in (
        ("27-inch 4K Monitor", r"(?:27-inch 4k )?monitor"),
        ("Smart Home Hub", "smart home|centrales"),
        ("Fitness Tracker Band", "fitness|pulse"), ("Wireless Charging Pad", "base|wireless"))
        if (m := re.search(rf"(\d) (?:{word})", sentence, re.IGNORECASE))}
    prices = {p["name"]: p["price"] for p in json.loads(CATALOG.read_text("utf-8"))["products"]}
    items = [{"name": n, "quantity": q, "price": prices[n]} for n, q in held.items()]
    total = round(sum(i["quantity"] * i["price"] for i in items), 2)
    cart = {"items": items, "subtotal": total, "shipping": 0, "total": total}
    assert _found(checks, sentence, language, cart=cart) == []


@pytest.mark.parametrize("frame", [
    "{}", "- {}", "- {}: 2", "- {}: Webcam HD 1080p", "**{}**", "Look in {}.",
    "The {} category has one product.", "Two groups: {}, and more."])
@pytest.mark.parametrize("language", ["en", "pt-BR", "es"])
def test_the_category_labels_of_the_pages_pass(checks, language, frame):
    """Also those that are product words themselves, such as "Monitores"."""
    for item in json.loads(CATALOG.read_text("utf-8"))["products"]:
        label = item["text"][language]["categoryLabel"]
        assert _found(checks, frame.format(label), language) == [], label


def test_centrais_is_the_plural_of_central(checks):
    """So the sum is held against the hub, not against any product of the turn."""
    prices = ["Smart Home Hub", "Wireless Mouse Pro", "Bluetooth Speaker Mini"]
    for said in ("A central e o mouse saem por $79.98.",
                 "As centrais e o mouse saem por $79.98."):
        assert _found(checks, said, "pt-BR", prices=prices) == ["amount"]       # speaker, mouse
        right = said.replace("79.98", "119.98")
        assert _found(checks, right, "pt-BR", prices=prices) == []


LISTED = {"en": "- Speakers: good", "pt-BR": "- Teclado bom: aqui", "es": "- Ratón rojo: aquí"}


@pytest.mark.parametrize("language", LISTED)
def test_each_language_uses_its_own_product_words(checks, language):
    assert _found(checks, LISTED[language], language) == ["name"]


def test_product_words_can_be_passed_in():
    words = {"en": ["gizmo"], "pt-BR": ["gizmo"], "es": ["gizmo"]}
    own = ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15,
                                  product_words=words)
    assert _found(own, "See the Gizmo Deluxe.") == ["name"]
    assert _found(own, "- Speakers: good") == []


def test_an_unknown_language_is_refused(checks):
    with pytest.raises(ValueError):
        checks.check("Hi.", _facts("fr"))


# --- amounts ----------------------------------------------------------------------------------

MOUSE = "Wireless Mouse Pro"


@pytest.mark.parametrize("amount, expected", [
    ("$29.99", []), ("$59.98", []), ("$599.80", []), ("$629.79", ["amount"]),
    ("$30", ["amount"]), ("$24.99", ["amount"]), ("$29.90", ["amount"]),
    ("29.99 dollars", []), ("US$ 29.99", []), ("U$29.99", []), ("29,99 USD", []),
    ("24.99", ["amount"]), ("€29.99", ["amount"]), ("R$ 29,99", ["amount"]),
])
def test_the_price_beside_one_name(checks, amount, expected):
    assert _found(checks, f"The {MOUSE} costs {amount}.",
                  prices=[MOUSE, "Wireless Charging Pad"]) == expected


def test_multiples_follow_a_larger_cart(checks):
    sentence = f"Your {MOUSE} units are worth $629.79."
    assert _found(checks, sentence) == ["amount"]
    assert _found(checks, sentence, cart=_cart(mouse=21)) == []


def test_multiples_without_a_name_stop_at_20(checks):
    assert _found(checks, "That makes $599.80.", prices=[MOUSE]) == []
    assert _found(checks, "That makes $629.79.", prices=[MOUSE]) == ["amount"]


@pytest.mark.parametrize("sentence, expected", [
    (f"Two {MOUSE} are $59.98.", []), (f"Two {MOUSE} are $89.97.", ["amount"]),
    (f"3 × {MOUSE}: $59.98", ["amount"]), (f"One more {MOUSE} makes 3, $89.97.", []),
])
def test_a_multiple_agrees_with_the_quantity_in_the_sentence(checks, sentence, expected):
    assert _found(checks, sentence) == expected


@pytest.mark.parametrize("sentence, expected", [
    (f"Your two {MOUSE} cost $59.98.", []), (f"Your two {MOUSE} cost $89.97.", ["amount"]),
    (f"With another {MOUSE} it would be $89.97.", []),
    (f"Two more {MOUSE} would make it $119.96.", []),
])
def test_a_multiple_counts_the_cart_only_when_more_is_added(checks, sentence, expected):
    assert _found(checks, sentence, cart=_cart(mouse=2)) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("The mouse is $29.99.", []), ("The mouse is $27.99.", ["amount"]),
    ("Both together are $49.98.", []), ("It costs about $30.", []),
    ("It costs about $40.", ["amount"]),
    ("It costs about $31.", ["amount"]),        # 3.4% and more than a dollar off
    ("It's roughly $30 versus $20.", []), ("It's roughly $30 and costs $20.", ["amount"]),
])
def test_an_amount_without_a_name(checks, sentence, expected):
    assert _found(checks, sentence, prices=[MOUSE, "Gaming Mouse Pad XL"]) == expected


@pytest.mark.parametrize("sentence, expected", [
    (f"The {MOUSE} is $29.99 and the Wireless Charging Pad is $24.99.", []),
    (f"The {MOUSE} is $24.99 and the Wireless Charging Pad is $29.99.", ["amount"]),
    (f"The {MOUSE} and the Wireless Charging Pad cost $29.99 and $24.99.", []),
    (f"The {MOUSE} and the Wireless Charging Pad cost $24.99 and $29.99.", ["amount"]),
    (f"It's $29.99 for the {MOUSE} and $24.99 for the Wireless Charging Pad.", []),
    (f"The {MOUSE} costs $5 more than the Wireless Charging Pad.", []),
    (f"The {MOUSE} and the Wireless Charging Pad are $54.98 together.", []),
    (f"The {MOUSE} and the Wireless Charging Pad are $55.98 together.", ["amount"]),
])
def test_amounts_beside_two_names(checks, sentence, expected):
    assert sorted(set(_found(checks, sentence))) == expected


@pytest.mark.parametrize("sentence, visitor, expected", [
    ("Here is what we have under $50.", "anything under $50?", []),
    ("Here is what we have under $50.", "anything cheap?", ["amount"]),
    ("Algo por menos de 50 dólares.", "tienes algo por menos de 50?", []),
    (f"The {MOUSE} is under $50.", "anything under $50?", []),
    ("The Webcam HD 1080p is under $50.", "a webcam under $50?", ["amount"]),
    (f"The {MOUSE} does not go over $50.", "nothing over $50 please", []),
    ("The Webcam HD 1080p does not go over $50.", "nothing over $50 please", ["amount"]),
    (f"O {MOUSE} fica dentro dos $50.", "até 50 dólares", []),
    (f"El {MOUSE} no pasa de $50.", "que no pase de 50", []),
    (f"Yes, the {MOUSE} costs $25.", "is the mouse $25?", ["amount"]),
])
def test_an_amount_the_visitor_wrote(checks, sentence, visitor, expected):
    assert _found(checks, sentence, visitor=visitor) == expected


@pytest.mark.parametrize("language, sentence, expected", [
    ("en", "Your subtotal is $109.98, shipping is $15 and the total is $124.98.", []),
    ("en", "Your total is $109.98.", ["amount"]),
    ("en", "Your total is $109.98 before shipping.", []),
    ("en", "Your subtotal is $124.98.", ["amount"]),
    ("en", "Shipping is $10.", ["amount"]),
    ("en", "You need $40.02 more for free shipping.", []),
    ("en", "You're $15 away from free shipping.", ["amount"]),
    ("en", "You're $150 away from free shipping.", ["amount"]),
    ("en", "Add $109.98 more for free shipping.", ["amount"]),
    ("en", "Subtotal $109.98 + shipping $15 = $124.98", []),
    ("en", "Your total, with shipping, is $124.98.", []),
    ("en", "In all you will pay $125.98.", ["amount"]),
    ("en", "It's $109.98 plus $15 for shipping, so $124.98.", []),
    ("en", "It's $109.98 plus $15 for shipping, so $125.98.", ["amount"]),
    ("es", "Son $109.98 más $15 de envío: $124.98.", []),
    ("pt-BR", "O total do carrinho é $109.98.", ["amount"]),
    ("pt-BR", "O total sem o frete é $109.98.", []),
    ("pt-BR", "Faltam $40.02 para o frete grátis.", []),
    ("pt-BR", "Faltam $30.02 para o frete grátis.", ["amount"]),
    ("en", "Items $109.98 | Shipping $15 | Total $124.98", []),
    ("en", "Items $109.98 | Shipping $15 | Total $125.98", ["amount"]),
    ("pt-BR", "Você está a $40.02 do frete grátis.", []),
    ("pt-BR", "Você está a $30.02 do frete grátis.", ["amount"]),
    ("es", "El total es $109.98.", ["amount"]),
    ("es", "Con el envío de $15, el total es de $124.98.", []),
    ("es", "Te faltan $40.02 para el envío gratis.", []),
    ("es", "Te faltan $30.02 para el envío gratis.", ["amount"]),
])
def test_cart_figures_belong_to_their_label(checks, language, sentence, expected):
    assert _found(checks, sentence, language, cart=_cart(keyboard=1, pad=1)) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("Shipping is free from $150.", []), ("Shipping is free from $100.", ["amount"]),
    ("Smaller orders pay $15 for shipping.", []), ("Smaller orders pay $20.", ["amount"]),
    ("Shipping for this one is $15.", ["amount"]), ("The normal shipping fee is $15.", []),
    ("Shipping is $0 for you.", []),
])
def test_shop_rules_with_free_shipping(checks, sentence, expected):
    assert _found(checks, sentence, cart=_cart(headphones=1)) == expected


def test_the_shop_rules_are_an_input():
    own = ShopChecks.from_catalog(CATALOG, free_shipping_from=80, shipping=7)
    assert _found(own, "Shipping is free from $80 and $7 below that.") == []
    assert _found(own, "Shipping is free from $150.") == ["amount"]


ORDER_LINES = {"orderId": "o1", "subtotal": 109.98, "shipping": 15, "total": 124.98, "lines": [
    {"productId": "a", "name": "Mechanical Keyboard K200", "unitPrice": 89.99, "quantity": 1,
     "lineTotal": 89.99},
    {"productId": "b", "name": "Gaming Mouse Pad XL", "unitPrice": 9.99, "quantity": 2,
     "lineTotal": 19.98}]}


@pytest.mark.parametrize("sentence, expected", [
    ("Your order total is $124.98.", []),
    ("Your order total is $109.98.", ["amount"]),
    ("The two mats cost $19.98.", []),
    ("The keyboard is $89.99.", []),
    ("The keyboard is $79.99.", ["amount"]),
    # The price at the time of the order, not today's.
    ("Your order has 2 Gaming Mouse Pad XL for $19.98.", []),
    ("The Gaming Mouse Pad XL costs $9.99.", ["amount"]),
])
def test_an_order_in_the_shape_the_services_return(checks, sentence, expected):
    assert _found(checks, sentence, orders=[ORDER_LINES]) == expected


def test_an_order_without_lines_is_refused(checks):
    with pytest.raises(ValueError):
        checks.check("It was $5.", _facts(orders=[{"total": 5}]))


def test_the_figures_of_an_order_placed_in_this_turn(checks):
    order = _cart(keyboard=1, pad=1)
    assert _found(checks, "Your order total is $124.98.") == ["amount"]
    assert _found(checks, "Your order total is $124.98.", orders=[order]) == []


@pytest.mark.parametrize("sentence", [
    "Send it to 1600 Main Street, unit 24.", "The receiver uses 2.4 GHz.", "It arrives at 10:30.",
    "It has 4000 DPI and weighs 92 g.", "USB 3.2 Gen 2 reads up to 1050 MB/s.", "Order 20.15.33.",
    "Bluetooth 5.3 is built in.", "It is 1.25 m long.", "I scored it 99.50% sure.",
])
def test_numbers_that_are_not_amounts(checks, sentence):
    assert _found(checks, sentence) == []


CART_139 = {"items": [{"name": "Smart Home Hub", "quantity": 1, "price": 89.99},
                       {"name": "Wireless Charging Pad", "quantity": 2, "price": 24.99}],
            "subtotal": 139.97, "shipping": 15, "total": 154.97}


@pytest.mark.parametrize("sentence, expected", [
    ("If you add the Gaming Mouse Pad XL, your order goes over $150 and ships free.", []),
    ("If you add the Gaming Mouse Pad XL, you clear the $150 minimum.", []),
    ("The Gaming Mouse Pad XL takes you past $150.", []),
    ("The Gaming Mouse Pad XL costs over $150.", ["amount"]),
    ("The Gaming Mouse Pad XL runs over $150.", ["amount"]),
    ("If you add the Gaming Mouse Pad XL, your order won't reach $150.", ["amount"]),
    ("The Gaming Mouse Pad XL is over $150 and ships free.", ["amount"]),
    ("The Gaming Mouse Pad XL goes for more than $150.", ["amount"]),
    ("If you add it, the Gaming Mouse Pad XL costs you over $150.", ["amount"]),
])
def test_the_free_shipping_threshold_beside_a_name(checks, sentence, expected):
    assert _found(checks, sentence, cart=CART_139) == expected


def test_the_threshold_is_not_reached_by_a_small_cart(checks):
    sentence = "If you add the Gaming Mouse Pad XL, your order goes over $150."
    assert _found(checks, sentence, cart=_cart(mouse=1)) == ["amount"]
    assert _found(checks, sentence.replace("goes", "doesn't go"), cart=_cart(mouse=1)) == []


@pytest.mark.parametrize("language, sentence, expected", [
    ("en", "If you remove the mouse, the total drops to $104.99.", []),
    ("en", "If you remove the mouse, the total drops to $89.99.", ["amount"]),
    ("en", "If you remove the mouse, the total drops to $44.99.", ["amount"]),   # the other line
    ("en", "If you remove the mouse, the subtotal drops to $89.99.", []),
    ("en", "If you remove it, the total drops to $104.99.", []),
    ("en", "I removed the mouse, so your total is $104.99.", ["amount", "count"]),     # still there
    ("en", "Without shipping, your total is $104.99.", ["amount"]),
    ("en", "With the speaker your total would be $184.97.", ["amount"]),         # now free
    ("en", "With the speaker your total would be $169.97.", []),
    ("en", "With the mouse, your total is $164.97.", ["amount"]),                # counted twice
    ("en", "With another mouse, your total would be $164.97.", []),
    ("en", "With another mouse, your total would be $149.97.", ["amount"]),
    ("en", "With another mouse, your subtotal would be $149.97.", []),
    ("pt-BR", "Com o Bluetooth Speaker Mini, você fica em $169.97.", []),
    ("pt-BR", "Com o Bluetooth Speaker Mini, você fica em $179.97.", ["amount"]),
    ("es", "Con el Bluetooth Speaker Mini quedas en $169.97.", []),
])
def test_the_cart_after_a_change(checks, language, sentence, expected):
    assert _found(checks, sentence, language, prices=["Bluetooth Speaker Mini"],
                  cart=_cart(keyboard=1, mouse=1)) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("Com o Gaming Mouse Pad XL no carrinho, você passa de $150.", []),
    ("Com o Gaming Mouse Pad XL no carrinho, você não passa de $150.", ["amount"]),
])
def test_no_is_not_a_negation_in_portuguese(checks, sentence, expected):
    assert _found(checks, sentence, "pt-BR", cart=CART_139) == expected


@pytest.mark.parametrize("amount, expected", [("$119.98", []), ("$109.98", ["amount"])])
def test_two_names_in_different_parts_of_a_sentence(checks, amount, expected):
    sentence = f"The Mechanical Keyboard K200 goes well with our {MOUSE}, {amount} for the pair."
    assert _found(checks, sentence, prices=["Mechanical Keyboard K200", MOUSE]) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("The hub and the stand come to $74.98.", []),
    ("The hub, the stand and the mouse come to $104.97.", []),
    ("The USB-C Hub 7-in-1 and the stand come to $74.98.", []),
    ("It's $74.98 for the hub and the stand.", []),
    ("The hub and the stand come to $64.98.", ["amount"]),          # mouse and stand
    ("The hub costs $74.98, more than the stand.", ["amount"]),
    ("The hub is small and the stand costs $74.98.", ["amount"]),
    ("The hub and the stand cost $74.98 each.", ["amount"]),
    ("$74.98 is what the hub and the stand cost each.", ["amount"]),
    ("The hub, a small stand, costs $74.98.", ["amount"]),
    ("The hub costs $74.98.", ["amount"]),
])
def test_described_products_together(checks, sentence, expected):
    prices = ["USB-C Hub 7-in-1", "Laptop Stand Aluminum", MOUSE]
    assert _found(checks, sentence, prices=prices) == expected


@pytest.mark.parametrize("language, sentence, expected", [
    ("en", "That leaves $20.01 of your $200.", []),
    ("en", "That leaves $30.01 of your $200.", ["amount"]),
    ("en", "The camera costs $20.01.", ["amount"]),
    ("es", "Te quedarían $20.01 de tus $200.", []),
    ("pt-BR", "Você ficaria com $20.01 dos seus $200.", []),
    ("pt-BR", "Com $200, a câmera ainda deixa $20.01 para você.", []),
    ("pt-BR", "Com $200, a câmera ainda deixa $25.01 para você.", ["amount"]),
    ("es", "Con $200, la cámara te deja $20.01.", []),
])
def test_what_is_left_of_a_budget(checks, language, sentence, expected):
    assert _found(checks, sentence, language, visitor="I have $200",
                  prices=["Action Camera 4K"]) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("The keyboard and the mouse come to $119.98.", []),
    ("The keyboard and the mouse come to $109.98.", ["amount"]),        # with the mouse pad
    ("The keyboard and the mouse pad come to $109.98.", []),
    ("The keyboard and the mouse pad come to $119.98.", ["amount"]),
])
def test_a_mouse_is_not_a_mouse_pad(checks, sentence, expected):
    prices = ["Mechanical Keyboard K200", MOUSE, "Gaming Mouse Pad XL"]
    assert _found(checks, sentence, prices=prices) == expected


@pytest.mark.parametrize("language, sentence, expected", [
    ("en", "With just one mouse, your total would be $44.99.", []),
    ("en", "With just one mouse, your total would be $29.99.", ["amount"]),
    ("en", "With just two mice, your total would be $74.98.", []),
    ("en", "Just one mouse is $44.99.", ["amount"]),
    ("en", "Your total is $44.99 for the mouse.", ["amount"]),
    ("en", "With just five mice, your total would be $164.95.", ["amount"]),    # more than now
    ("pt-BR", "Com um mouse só, o total seria $44.99.", []),
    ("es", "Con un solo mouse, el total sería $44.99.", []),
])
def test_fewer_of_the_same(checks, language, sentence, expected):
    assert _found(checks, sentence, language, cart=_cart(mouse=3)) == expected


@pytest.mark.parametrize("language, sentence, expected", [
    # $200 less the cart's $119.98 or a price is no figure of the order.
    ("en", "The Gaming Mouse Pad XL costs over $80.02.", ["amount"]),
    ("en", "The keyboard is $80.02 and the mouse is cheaper.", ["amount"]),
    ("en", "That leaves your total at $80.02.", ["amount"]),
    ("en", "You have money left, and the keyboard is $110.01.", ["amount"]),
    ("en", "You have money left, and the keyboard is $80.02.", ["amount"]),
    ("en", "That leaves you $80.02.", []),
    ("en", "The keyboard leaves you $110.01.", []),
    ("en", "The keyboard leaves you $80.02.", ["amount"]),
    ("pt-BR", "Seu pedido fica em $80.02.", ["amount"]),
    ("pt-BR", "O mouse fica em $170.01.", ["amount"]),
    ("pt-BR", "Você fica com $80.02.", []),
    ("es", "El mouse queda en $80.02.", ["amount"]),
    ("es", "El mouse queda en $170.01.", ["amount"]),
    ("es", "Tu pedido queda en $80.02.", ["amount"]),
    ("es", "Te quedan $80.02.", []),
])
def test_what_is_left_is_no_price(checks, language, sentence, expected):
    assert _found(checks, sentence, language, visitor="I have $200", prices=PRICES,
                  cart=_cart(keyboard=1, mouse=1)) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("Without extra fees, your total is $44.99.", ["amount"]),
    ("Without extra fees, your total is $149.97.", ["amount"]),
    ("Without extra fees, your total is $104.99.", ["amount"]),     # no mouse is taken out
    ("Without the mouse, your total is $104.99.", []),
    ("Without the mouse, your total is $134.98.", ["amount"]),      # one of the two
    ("If you remove one mouse, your total is $134.98.", []),
    ("Without it, your total is $104.99.", []),
    ("If you remove the mouse, your total is $134.98.", ["amount"]),
])
def test_what_is_taken_out_is_said(checks, sentence, expected):
    assert _found(checks, sentence, cart=_cart(keyboard=1, mouse=2)) == expected


TAKEN_OUT = {
    "en": ["If you remove", "Removing", "Leaving out", "If you take out", "Dropping", "Without"],
    "pt-BR": ["Se remover", "Removendo", "Deixando de fora", "Se você deixar de fora", "Se tirar",
              "Se você tirasse", "Tirando", "Retirando", "Se excluir", "Se eliminar", "Sem",
              "Se eu tiro", "Se eu removo", "Se eu retiro"],
    "es": ["Si remueves", "Dejando fuera", "Si dejas fuera", "Si quitas", "Si quitaras",
           "Quitando", "Si sacas", "Sacando", "Si retiras", "Si eliminas", "Al eliminar", "Sin",
           "Si saco",
           "Si quito", "Si elimino", "Si retiro", "Si remuevo"],
}
NOW = {"en": "the total is", "pt-BR": "o total é", "es": "el total es"}


@pytest.mark.parametrize("language, opening",
                         [(lg, o) for lg, all_ in TAKEN_OUT.items() for o in all_])
def test_the_ways_to_say_taken_out(checks, language, opening):
    article = {"en": "the", "pt-BR": "o", "es": "el"}[language]
    for amount, expected in (("$104.99", []), ("$89.99", ["amount"]), ("$44.99", ["amount"])):
        sentence = f"{opening} {article} mouse, {NOW[language]} {amount}."
        assert _found(checks, sentence, language, cart=_cart(keyboard=1, mouse=1)) == expected


@pytest.mark.parametrize("language, sentence", [
    ("en", "I removed the mouse, the total is $104.99."),
    ("pt-BR", "Removi o mouse, o total é $104.99."), ("pt-BR", "Tirei o mouse, o total é $104.99."),
    ("es", "Quité el mouse, el total es $104.99."), ("es", "Saqué el mouse, el total es $104.99."),
])
def test_a_change_already_made_is_in_the_cart(checks, language, sentence):
    assert _found(checks, sentence, language, cart=_cart(keyboard=1, mouse=1)) == [
        "amount", "count"]      # and the mouse is still there


@pytest.mark.parametrize("language, sentence, expected", [
    ("pt-BR", "O teclado cabe, e restam $110.01 dos seus $200.", []),
    ("pt-BR", "O teclado cabe, e restam $100.01 dos seus $200.", ["amount"]),
    ("es", "El teclado entra, y te restan $110.01 de tus $200.", []),
    ("pt-BR", "Restam $110.01 para o frete grátis.", ["amount"]),
])
def test_left_is_not_missing(checks, language, sentence, expected):
    assert _found(checks, sentence, language, visitor="$200", prices=["Mechanical Keyboard K200"],
                  cart=_cart(mouse=1)) == expected


@pytest.mark.parametrize("language, sentence", [
    ("en", "You'd spend {} on the hub and on the stand."),
    ("pt-BR", "Você gastaria {} no suporte e no hub."),
    ("pt-BR", "São {} pelo suporte e pelo hub."),
    ("es", "Gastarías {} en el soporte y en el hub."),
])
def test_a_preposition_may_be_repeated(checks, language, sentence):
    prices = ["USB-C Hub 7-in-1", "Laptop Stand Aluminum"]
    for amount, expected in (("$74.98", []), ("$79.98", ["amount"])):
        assert _found(checks, sentence.format(amount), language, prices=prices) == expected


@pytest.mark.parametrize("language, sentence", [
    ("en", "The items cost $29.99, and shipping brings it to {}."),
    ("en", "Shipping takes the total to {}."),
    ("pt-BR", "Os itens custam $29.99, e o frete leva para {}."),
    ("es", "Los artículos cuestan $29.99 y el envío lo lleva a {}."),
])
def test_what_shipping_brings_it_to_is_the_total(checks, language, sentence):
    for amount, expected in (("$44.99", []), ("$15", ["amount"]), ("$29.99", ["amount"])):
        assert _found(checks, sentence.format(amount), language, cart=_cart(mouse=1)) == expected


@pytest.mark.parametrize("amount, expected", [("$139.97", []), ("$109.98", ["amount"])])
def test_without_shipping_takes_no_product_out(checks, amount, expected):
    sentence = f"Without shipping, your order with the mouse is {amount}."
    assert _found(checks, sentence, cart=_cart(keyboard=1, mouse=1, pad=1)) == expected


@pytest.mark.parametrize("prices, amount, expected", [
    (["USB-C Hub 7-in-1"], "$74.98", []), (["USB-C Hub 7-in-1"], "$124.98", ["amount"]),
    (["Smart Home Hub"], "$124.98", []), (["Smart Home Hub"], "$74.98", ["amount"]),
])
def test_an_unclear_word_means_the_product_of_this_turn(checks, prices, amount, expected):
    assert _found(checks, f"The hub and the stand cost {amount}.",
                  prices=[*prices, "Laptop Stand Aluminum"]) == expected


@pytest.mark.parametrize("language, sentence, expected", [
    ("pt-BR", "Com a entrega, $44.99.", []), ("pt-BR", "Com a entrega, $29.99.", ["amount"]),
    ("pt-BR", "Sem a entrega, $29.99.", []), ("pt-BR", "Sem a entrega, $44.99.", ["amount"]),
    ("pt-BR", "Deu $29.99; com a entrega, $44.99.", []),
    ("en", "With shipping, it's $44.99.", []), ("en", "With shipping, it's $29.99.", ["amount"]),
    ("en", "It's $29.99 without shipping.", []),
    ("en", "It's $44.99 without shipping.", ["amount"]),
    ("en", "Your order is $44.99 before shipping.", ["amount"]),
    ("en", "With shipping, the mouse is $44.99.", []),
    ("es", "Con el envío, son $44.99.", []), ("es", "Con el envío, son $29.99.", ["amount"]),
    ("es", "Sin el envío, son $44.99.", ["amount"]),
])
def test_with_or_without_shipping(checks, language, sentence, expected):
    assert _found(checks, sentence, language, cart=_cart(mouse=1)) == expected


@pytest.mark.parametrize("sentence, expected", [
    ("Shipping costs $150.", ["amount"]),
    ("Shipping costs $150 for all orders.", ["amount"]),
    ("We charge $150 for shipping.", ["amount"]),
    ("Shipping costs $15 below $150.", []),
    ("Your order costs $119.98, shipping included.", ["amount"]),
    ("Your order costs $134.98, shipping included.", []),
    ("Your total is $134.98, without shipping.", ["amount"]),
    ("Your total is $119.98, without shipping.", []),
    ("The Wireless Mouse Pro costs $29.99, shipping included.", ["amount"]),
    ("The Wireless Mouse Pro costs $89.97 each.", ["amount"]),
    ("Three Wireless Mouse Pro, at $29.99 each, are $89.97.", []),
    ("Three Wireless Mouse Pro, at $89.97 each.", ["amount"]),
])
def test_wrong_amounts_found_in_review(checks, sentence, expected):
    assert _found(checks, sentence, cart=_cart(keyboard=1, mouse=1)) == expected


@pytest.mark.parametrize("amount, expected", [
    ("$350", []), ("$340", []), ("$339", ["amount"]), ("$370", ["amount"]), ("$330", ["amount"]),
])
def test_a_rounded_amount_is_within_three_percent(checks, amount, expected):
    sentence = f"The 27-inch 4K Monitor is about {amount}."
    assert _found(checks, sentence, prices=["27-inch 4K Monitor"]) == expected


ORDER_COMES_TO = {
    "en": ["Your order comes to {}.", "Your order is {}.", "Your order costs {}.",
           "Your order adds up to {}.", "Your order amounts to {}.", "Your order now stands at {}.",
           "Your order will be {}.", "The amount due is {}.", "The amount to pay is {}.",
           "The price of your order is {}.", "The cost of your order is just {}."],
    "pt-BR": ["Seu pedido fica em {}.", "Seu pedido sai por {}.", "Seu pedido deu {}.",
              "Seu pedido custa {}.", "Seu pedido é de {}.", "Seu pedido soma {}.",
              "Sua compra ficou em {}.", "Seu pedido totaliza {}.", "O valor a pagar é {}.",
              "O valor do seu pedido é {}.", "Seu pedido está em {}."],
    "es": ["Tu pedido queda en {}.", "Tu pedido sale en {}.", "Tu pedido cuesta {}.",
           "Tu pedido es de {}.", "Tu pedido suma {}.", "Tu compra asciende a {}.",
           "Tu pedido te queda en {}.", "El monto a pagar es {}.", "El importe a pagar es de {}.",
           "El valor de tu pedido es {}.", "Tu pedido va en {}."],
}


@pytest.mark.parametrize("language, sentence",
                         [(lg, s) for lg, all_ in ORDER_COMES_TO.items() for s in all_])
def test_what_an_order_comes_to_is_its_total(checks, language, sentence):
    for amount in ("$134.98", "$119.98", "$29.99", "$89.99", "$15", "$150", "$30.02"):
        assert _found(checks, sentence.format(amount), language, prices=PRICES,
                      cart=_cart(keyboard=1, mouse=1)) == (
            [] if amount == "$134.98" else ["amount"]), amount


@pytest.mark.parametrize("language, sentence, expected", [
    # The subtotal, if the sentence speaks of the cart or of shipping.
    ("en", "Your cart comes to $119.98.", []), ("en", "Your cart comes to $29.99.", ["amount"]),
    ("en", "Your order comes to $119.98, and shipping is $15.", []),
    ("en", "Your order comes to $89.99, and shipping is $15.", ["amount"]),
    ("pt-BR", "Seu carrinho está em $119.98.", []),
    ("es", "Tu carrito va en $119.98.", []), ("es", "Tu carrito va en $89.99.", ["amount"]),
    # Something in the order, not the order.
    ("en", "The mouse in your order is $29.99.", []),
    ("en", "One item from your current order costs $89.99.", []),
    ("pt-BR", "O mouse do seu pedido custa $29.99.", []),
    ("es", "El mouse de tu pedido cuesta $29.99.", []),
    ("en", "The minimum order is $150 for free shipping.", []),
    ("en", "Your order is $29.99 + $89.99 + $15 shipping.", []),
    ("en", "The amount due today is $89.99.", ["amount"]),
    ("pt-BR", "O valor a pagar hoje é $89.99.", ["amount"]),
    ("es", "El importe a pagar hoy es $89.99.", ["amount"]),
    # The shop's rule, said of any order.
    ("en", "If an order comes to $150 or more, shipping is free.", []),
    ("pt-BR", "Se o pedido fica em $150 ou mais, o frete é grátis.", []),
    ("es", "Si la compra es de $150 o más, el envío es gratis.", []),
    ("en", "If an order comes to $89.99 or more, shipping is free.", ["amount"]),
    # After a change, and beside one name.
    ("en", "If you remove the mouse, your order comes to $104.99.", []),
    ("en", "If you remove the mouse, your order comes to $89.99.", ["amount"]),
    ("en", "With the Gaming Mouse Pad XL, your order comes to $154.97.", []),
    ("en", "With the Gaming Mouse Pad XL, your order comes to $139.97.", ["amount"]),
    ("en", "With the Gaming Mouse Pad XL, your order comes to $19.99.", ["amount"]),
    ("pt-BR", "Com o Gaming Mouse Pad XL, seu pedido fica em $19.99.", ["amount"]),
    ("en", "Your order comes to about $135.", []),
    ("en", "Your order comes to about $120.", ["amount"]),
])
def test_an_order_and_what_is_beside_it(checks, language, sentence, expected):
    assert _found(checks, sentence, language, prices=["Gaming Mouse Pad XL"],
                  cart=_cart(keyboard=1, mouse=1)) == expected


def test_an_order_with_a_named_product_added(checks):
    sentence = "With the Gaming Mouse Pad XL, your order comes to {}."
    for amount, expected in (("$64.98", []), ("$49.98", ["amount"]), ("$19.99", ["amount"])):
        assert _found(checks, sentence.format(amount), cart=_cart(mouse=1)) == expected


@pytest.mark.parametrize("language, sentence, expected", [
    ("en", "The mouse and the keyboard are {} together.", ["amount"]),
    ("en", "The mouse and the keyboard are {} combined.", ["amount"]),
    ("en", "The Wireless Mouse Pro and the Mechanical Keyboard K200 are {} together.", ["amount"]),
    ("pt-BR", "O mouse e o teclado custam {} juntos.", ["amount"]),
    ("pt-BR", "O mouse e o teclado, somados, dão {}.", ["amount"]),
    ("es", "El mouse y el teclado cuestan {} juntos.", ["amount"]),
    # A price of one thing beside such a word.
    ("en", "They look good together with the mouse at {}.", []),
    ("en", "The mouse and the keyboard start at {} and look good together.", []),
    ("en", "The mouse and the keyboard start at {} together with free returns.", []),
    ("en", "The mouse costs {} combined or alone.", []),
    ("en", "The mouse and the keyboard work well, together with a pad, and start at {}.", []),
])
def test_one_price_is_not_two_together(checks, language, sentence, expected):
    prices = [MOUSE, "Mechanical Keyboard K200"]
    assert _found(checks, sentence.format("$29.99"), language, prices=prices) == expected
    if expected:
        assert _found(checks, sentence.format("$119.98"), language, prices=prices) == []


@pytest.mark.parametrize("verb", ["reaches", "meets", "hits", "clears", "covers", "satisfies"])
def test_a_product_and_the_free_shipping_minimum(checks, verb):
    for subject in ("Gaming Mouse Pad XL", "mouse pad"):
        sentence = f"The {subject} {verb} the $150 minimum."
        assert _found(checks, sentence, cart=CART_139) == []
        assert _found(checks, sentence, cart=_cart(mouse=1)) == ["amount"]
        assert _found(checks, sentence, cart=_cart(mouse=1), visitor="how do I get to $150?") == [
            "amount"]
    assert _found(checks, f"Once your order {verb} the $150 minimum, shipping is free.",
                  cart=_cart(mouse=1)) == []


@pytest.mark.parametrize("language, sentence", [
    ("en", "With shipping, the total for the Mechanical Keyboard K200 and the Wireless Mouse Pro "
           "is {}."),
    ("pt-BR", "Com o frete, o total do Mechanical Keyboard K200 e do Wireless Mouse Pro é {}."),
    ("es", "Con el envío, el total del Mechanical Keyboard K200 y el Wireless Mouse Pro es {}."),
])
def test_two_names_with_shipping(checks, language, sentence):
    for amount, expected in (("$134.98", []), ("$119.98", ["amount"])):
        assert _found(checks, sentence.format(amount), language,
                      cart=_cart(keyboard=1, mouse=1)) == expected


YOU_PAY = {
    "en": ["You pay {}.", "You'll pay {}.", "You'd pay {}.", "You will only pay {}.",
           "You have to pay {}.", "You owe {}.", "You're paying {}!"],
    "pt-BR": ["Você paga {}.", "Você vai pagar {}.", "Você pagará {}.", "Você pagaria só {}."],
    "es": ["Pagas {}.", "Vas a pagar {}.", "Pagarás {}.", "Pagarías solo {}.",
           "Tienes que pagar {}."],
}


@pytest.mark.parametrize("language, sentence",
                         [(lg, s) for lg, all_ in YOU_PAY.items() for s in all_])
def test_the_visitor_pays_the_total_not_the_subtotal(checks, language, sentence):
    cart = _cart(keyboard=1, mouse=1)
    assert _found(checks, sentence.format("$119.98"), language, cart=cart) == ["amount"]
    assert _found(checks, sentence.format("$134.98"), language, cart=cart) == []
    # One price is right when the talk is about one product.
    assert _found(checks, sentence.format("$29.99"), language, cart=cart) == []


@pytest.mark.parametrize("language, sentence", [
    ("en", "You'll pay $119.98 for the items."),
    ("en", "You'll pay $119.98, plus shipping."),
    ("en", "You'll pay $119.98; shipping is added at the end."),
    ("en", "So far it's $119.98."),
    ("en", "For the keyboard and the mouse you'll pay $119.98."),
    ("en", "As a subtotal you'll pay $119.98."),
    ("pt-BR", "Você não paga $119.98, e sim $134.98."),
    ("es", "No pagas $119.98, sino $134.98."),
    ("pt-BR", "Pelo teclado e pelo mouse você paga $119.98."),
])
def test_a_subtotal_that_is_paid_for_the_goods(checks, language, sentence):
    assert _found(checks, sentence, language, cart=_cart(keyboard=1, mouse=1)) == []


def test_you_pay_the_subtotal_where_it_is_right(checks):
    # Free shipping: the subtotal is the total. One line: it is also the price.
    assert _found(checks, "You'll pay $179.98.", cart=_cart(keyboard=2)) == []
    assert _found(checks, "You'll pay $29.99.", cart=_cart(mouse=1)) == []
    # Asked about, and not the cart.
    assert _found(checks, "You'll pay $59.98.", cart=_cart(keyboard=1, mouse=1),
                  visitor="how much are 2 mice?") == []


def test_you_pay_without_a_cart(checks):
    facts = TurnFacts(language="en", visitor_message="", product_texts=(), prices=(), cart={},
                      orders=(ORDER_LINES,))
    assert checks.check("You'll pay $109.98.", facts) == []


# --- what is told ------------------------------------------------------------------------------

@pytest.mark.parametrize("sentence, found, message", [
    ("Your wireless mouse pro is ready.", "wireless mouse pro",
     '"wireless mouse pro" is not the exact name. It is written "Wireless Mouse Pro".'),
    ("The Pantalla XL is ready.", "Pantalla XL",
     '"Pantalla XL" is written like a product name but is not one of this shop. Use the exact name '
     'from the cart or from a tool result, or an ordinary word in lower case.'),
    (f"The {MOUSE} costs $24.99.", "$24.99",
     '"$24.99" does not match the shop\'s figures for "Wireless Mouse Pro". Use only amounts from '
     'the cart, the shop\'s rules or a tool result of this turn, with the product or label they '
     'belong to, or leave the amount out.'),
    ("It costs $24.99.", "$24.99",
     '"$24.99" does not match the shop\'s figures. Use only amounts from the cart, the shop\'s '
     'rules or a tool result of this turn, with the product or label they belong to, or leave the '
     'amount out.'),
])
def test_the_model_is_told_exactly_this(checks, sentence, found, message):
    fault, = checks.check(sentence, _facts())
    assert (fault.found, fault.message) == (found, message)


def test_a_message_never_states_an_amount_the_sentence_did_not(checks):
    fault, = checks.check(f"The {MOUSE} costs $24.99.", _facts())
    assert fault.message.count("$") == 1


def test_check_reply_names_the_faulty_sentences(checks):
    text = "The mouse is quiet. The Wireless Mouse costs $5.\n- Pantalla XL: nice"
    reply = checks.check_reply(text, _facts())
    assert [s.text for s in reply] == [
        "The mouse is quiet.", "The Wireless Mouse costs $5.", "- Pantalla XL: nice"]
    assert [[f.check for f in s.faults] for s in reply] == [[], ["name", "amount"], ["name"]]
    assert "".join(text[s.start:s.end] for s in reply) == text


# --- sentences ----------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("It is $1,234.56. Good?", ["It is $1,234.56.", "Good?"]),
    ("It uses 2.4 GHz. Fine.", ["It uses 2.4 GHz.", "Fine."]),
    ("Custa U$ 29.99. Quer?", ["Custa U$ 29.99.", "Quer?"]),
    ("Costs U$. Yes.", ["Costs U$.", "Yes."]),
    ("**It is quiet.** It is small.", ["**It is quiet.**", "It is small."]),
    ("Here:\n- One. Two\n- Three\n\nBye", ["Here:", "- One.", "Two", "- Three", "Bye"]),
    ("1. Mouse Pro\n2. Hub", ["1. Mouse Pro", "2. Hub"]),
    ("¡Hola! ¿Quieres uno? Sí...", ["¡Hola!", "¿Quieres uno?", "Sí..."]),
    ("Good (really good!) and small.", ["Good (really good!) and small."]),
    ("Send it to Av. Paulista 100. Ok?", ["Send it to Av. Paulista 100.", "Ok?"]),
    ("I like it, e.g. for travel. Yes.", ["I like it, e.g. for travel.", "Yes."]),
    ("Records in 1080p. 2 left.", ["Records in 1080p.", "2 left."]),
    ("Nice! 🎉 Anything else?", ["Nice!", "🎉 Anything else?"]),
    ("No. Would you like one?", ["No.", "Would you like one?"]),
    ("Send it to No. 5 Oak Road. Ok?", ["Send it to No. 5 Oak Road.", "Ok?"]),
    ("", []), ("  \n ", []),
])
def test_split_sentences(text, expected):
    parts = split_sentences(text)
    assert [p.text for p in parts] == expected
    if parts:
        assert "".join(text[p.start:p.end] for p in parts) == text


# --- hostile input --------------------------------------------------------------------------------

# Every line stays just under both limits, so all the work is done.
WORST = ["$1 ", "1,1", "1.", "\"a", "Mouse para ", "Wireless Mouse ", "total ", "12 Oak ", "**",
         "XL ", "7 in ", "K 2 ", "1", ".", "the hub and ", "2 Wireless Mouse Pro ", "Rua A ",
         "shipping ", "Smart Home Hub and 3 Webcam HD 1080p and 5 USB-C Hub 7-in-1 and 7 "]


@pytest.mark.parametrize("tail", ["", " $1.23" * 40], ids=["alone", "40 amounts"])
@pytest.mark.parametrize("unit", WORST)
def test_the_slowest_reply_below_the_limits(checks, unit, tail):
    amounts = MAX_AMOUNTS - tail.count("$")
    body = (unit * 1200)[:1190 - len(tail)] if unit != "$1 " else unit * amounts
    line = body + tail
    reply = "\n".join([line] * 3)
    facts = _facts(visitor=line, texts=[line] * 6, prices=PRICES, cart=_cart(mouse=2, pad=3))
    started = time.process_time()
    found = checks.check_reply(reply, facts)
    spent = time.process_time() - started
    assert "length" not in {f.check for s in found for f in s.faults}
    assert spent < 6        # seconds of processor time; the worst case normally takes under 1


@pytest.mark.parametrize("amounts, expected", [(40, ["amount"]), (41, ["length"])])
def test_too_many_amounts_are_a_fault_of_their_own(checks, amounts, expected):
    assert sorted(set(_found(checks, "$1 " * amounts))) == expected


def test_many_full_stops_are_split_quickly():
    started = time.process_time()
    split_sentences("." * 8000)
    assert time.process_time() - started < 1


def test_an_endless_sentence_is_a_fault_of_its_own(checks):
    assert _found(checks, "very " * 239 + "good.") == []
    assert _found(checks, "very " * 240 + "good.") == ["length"]


def test_a_huge_number_from_the_visitor_is_no_crash(checks):
    assert _found(checks, "The mouse is $5.", visitor="9" * 6000) == ["amount"]


def test_private_use_characters_are_no_crash(checks):
    assert _found(checks, "\ue000 for $5") == ["amount"]
    assert _found(checks, "\ue001 is nice.") == []


@pytest.mark.parametrize(("language", "text"), [
    ("en", "_Yes_, within 7 days of delivery."), ("en", "_Note:_ shipping is free from $150."),
    ("en", "_Shipping is free from $150._"), ("pt-BR", "_Sim_, em até 7 dias da entrega."),
    ("pt-BR", "_O frete é grátis a partir de $150._"), ("es", "_Sí_, dentro de 7 días."),
    ("es", "_Nota:_ el envío es gratis desde $150."), ("en", "The _Wireless Mouse Pro_ is quiet."),
    ("en", "It is called my_wireless mouse."), ("en", "Use _a_b_ or _ alone."),
    ("en", "___Yes___ and _"), ("en", "_ _ __x _1"),
])
def test_italics_with_underscores_are_no_fault(checks, language, text):
    facts = TurnFacts(language, prices=({"name": "Wireless Mouse Pro", "price": 29.99},))
    assert [s.faults for s in checks.check_reply(text, facts) if s.faults] == []


@pytest.mark.parametrize(("text", "kind"), [
    ("Yes, {}shipping is free{} on your order.", "shipping"),
    ("I like the {}Super Mouse{}.", "name"),
    ("The {}Gaming mousepad XL{} is large.", "name"), ("{}Your cart has 3 items.{}", "count"),
    ("{}The keyboard is in your cart.{}", "count"),
])
def test_italics_hide_no_fault(checks, text, kind):
    cart = {"items": [{"name": "Wireless Mouse Pro", "quantity": 1, "price": 29.99}],
            "subtotal": 29.99, "shipping": 15, "total": 44.99}
    for mark in ("", "*", "_"):
        found = checks.check_reply(text.format(mark, mark), TurnFacts("en", cart=cart))
        assert kind in {f.check for s in found for f in s.faults}, mark


# ── the shop's own question, when the agent writes it again ──────────────────

@pytest.mark.parametrize("language", ["en", "pt-BR", "es"])
@pytest.mark.parametrize("name", ["Wireless Mouse Pro", "27-inch 4K Monitor", "USB-C Hub 7-in-1",
                                  "Noise Cancelling Headphones X3"])
def test_the_question_how_many_is_one_sentence_without_a_fault(checks, language, name):
    for names in ([name], [name, "Smart Home Hub"], ["Webcam HD 1080p", "Smart Home Hub", name]):
        question = shop_replies.how_many_question(names, language)
        sentences = checks.check_reply(f"Ok.\n\n{question}", _facts(language))
        assert [s.text.strip() for s in sentences] == ["Ok.", question]
        assert all(not s.faults for s in sentences) and not speaks(question)
