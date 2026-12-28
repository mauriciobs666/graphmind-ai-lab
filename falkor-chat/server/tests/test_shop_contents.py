"""The check of what the cart is said to hold, `falkorchat/shop_counts.py` through `ShopChecks`
(`docs/plans/cyber-storefront.md` §3.6 d). Pure: no database, no model."""

from __future__ import annotations

import time

import pytest
from test_shop_shipping import CATALOG, MOUSE, SSD, cart_of

from falkorchat.shop_checks import ShopChecks, TurnFacts

KEYBOARD = ("Mechanical Keyboard K200", 1, 89.99)
THREE = cart_of(MOUSE, KEYBOARD, SSD)                              # one of each
TWO = cart_of(KEYBOARD, SSD)
MICE = cart_of(("Wireless Mouse Pro", 2, 29.99), SSD)


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def faults(checks, text, cart, language="en", **facts):
    return [f for s in checks.check_reply(text, TurnFacts(language, cart=cart, **facts))
            for f in s.faults]


# Right for the keyboard and the SSD alone, wrong with a mouse beside them, wrong with 2 mice
# instead of the keyboard, wrong when the cart is empty.
EXACTLY_TWO = [
    ("es", "Ahora tienes 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB."),      # recorded
    ("es", "Tienes 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB."),
    ("es", "Tu carrito tiene 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB."),
    ("es", "Tu carrito tiene el Mechanical Keyboard K200 y el Portable SSD 1TB."),
    ("es", "Ahora hay 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB en tu carrito."),
    ("es", "En tu carrito tienes lo siguiente: 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB."),
    ("es", "Tienes 1 de cada uno: 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB."),
    ("es", "Ahora tienes 1 unidad de Mechanical Keyboard K200 y 1 de Portable SSD 1TB."),
    ("es", "Tu carrito tiene un teclado y un SSD."),
    ("en", "You now have 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."),
    ("en", "Your cart has a Mechanical Keyboard K200 and a Portable SSD 1TB."),
    ("en", "Your cart now holds 1 keyboard and the Portable SSD 1TB, for a subtotal of $199.98."),
    ("en", "Your cart contains the following: Mechanical Keyboard K200 (1), Portable SSD 1TB (1)."),
    ("en", "You now have 1 Portable SSD 1TB in your cart, plus your Mechanical Keyboard K200."),
    ("pt-BR", "Agora você tem 1 Mechanical Keyboard K200 e 1 Portable SSD 1TB."),
    ("pt-BR", "Seu carrinho tem 1 Mechanical Keyboard K200 e 1 Portable SSD 1TB."),
    ("pt-BR", "Seu carrinho tem o Mechanical Keyboard K200 e o Portable SSD 1TB."),
    ("pt-BR", "No seu carrinho estão 1 Mechanical Keyboard K200 e 1 Portable SSD 1TB."),
    ("pt-BR", "Agora há 1 Portable SSD 1TB no seu carrinho, junto com o Mechanical Keyboard K200."),
    # in lines
    ("en", "Your cart now has:\n- 1 × Mechanical Keyboard K200\n- 1 × Portable SSD 1TB"),
    ("en", "Here's what's in your cart:\n\n1. Mechanical Keyboard K200 (1)\n2. Portable SSD "
           "1TB (1)"),
    ("pt-BR", "No seu carrinho estão:\n\n- 1 × Mechanical Keyboard K200\n- 1 × Portable SSD 1TB\n\n"
              "Posso ajudar com mais alguma coisa?"),
    ("es", "Tu carrito contiene:\n- Mechanical Keyboard K200: 1 unidad ($89.99)\n"
           "- Portable SSD 1TB: 1 unidad ($109.99)\n\n¿Deseas hacer algún cambio?"),
    ("es", "Ahora tienes:\n- Mechanical Keyboard K200\n- Portable SSD 1TB"),
    ("es", "Tu carrito:\n- **1** Mechanical Keyboard K200: $89.99\n- **1** Portable SSD 1TB: "
           "$109.99\n"
           "- Subtotal: $199.98"),
]


@pytest.mark.parametrize("language, text", EXACTLY_TWO)
def test_what_the_cart_holds_is_held_against_it(checks, language, text):
    assert faults(checks, text, TWO, language) == []
    for cart in (THREE, MICE, cart_of()):
        if "$199.98" in text and cart is not THREE:
            continue
        assert "count" in {f.check for f in faults(checks, text, cart, language)}, cart


@pytest.mark.parametrize("language, text", [
    ("en", "You now have 1 Wireless Mouse Pro and 1 Portable SSD 1TB."),
    ("en", "Your cart has 1 Wireless Mouse Pro."),
    ("en", "Your cart now holds 3 mice and the Portable SSD 1TB."),
    ("en", "Your cart has:\n- Wireless Mouse Pro: 1 unit\n- Portable SSD 1TB: 1 unit"),
    ("en", "Your cart has:\n- Wireless Mouse Pro x3\n- Portable SSD 1TB"),
    ("pt-BR", "Agora você tem 3 Wireless Mouse Pro e 1 Portable SSD 1TB."),
    ("pt-BR", "Seu carrinho tem:\n- 2 mouses\n- 2 Portable SSD 1TB"),
    ("es", "Ahora tienes 1 Wireless Mouse Pro y 1 Portable SSD 1TB."),
    ("es", "Te quedan 3 Wireless Mouse Pro y 1 Portable SSD 1TB en el carrito."),
])
def test_a_wrong_quantity(checks, language, text):
    assert "count" in {f.check for f in faults(checks, text, MICE, language)}


# The cart holds a mouse, a keyboard and an SSD.
@pytest.mark.parametrize("language, text", [
    # a part, marked as one
    ("en", "Your cart also has 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."),
    ("en", "Your cart has the Mechanical Keyboard K200 and the Portable SSD 1TB, among other "
           "things."),
    ("en", "Your cart has 3 items, including the Mechanical Keyboard K200 and the Portable SSD "
           "1TB."),
    ("en", "Besides the mouse, you have 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."),
    ("en", "Your cart has the Mechanical Keyboard K200, the Portable SSD 1TB and one more item."),
    ("pt-BR", "Seu carrinho tem, entre outros, o Mechanical Keyboard K200 e o Portable SSD 1TB."),
    ("pt-BR", "Você também tem 1 Mechanical Keyboard K200 e 1 Portable SSD 1TB no carrinho."),
    ("es", "Tu carrito tiene, entre otras cosas, el Mechanical Keyboard K200 y el Portable SSD "
           "1TB."),
    ("es", "Además tienes 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB en el carrito."),
    ("es", "Tu carrito incluye 3 artículos, entre ellos el Mechanical Keyboard K200 y el Portable "
           "SSD 1TB."),
    # the rest follows
    ("en", "You now have 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB. The Wireless Mouse Pro "
           "is still there too."),
    # one product says nothing about the others
    ("en", "You now have 1 Portable SSD 1TB in your cart."),
    ("es", "Ahora tienes 1 Portable SSD 1TB en tu carrito."),
    ("pt-BR", "Agora você tem 1 Portable SSD 1TB no carrinho."),
    # what was just added or removed
    ("en", "I added 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB to your cart."),
    ("en", "Added to your cart: 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."),
    ("en", "Both items are now in your cart: one Mechanical Keyboard K200 and one Portable SSD "
           "1TB."),
    ("en", "I added these to your cart:\n- 1 Mechanical Keyboard K200\n- 1 Portable SSD 1TB"),
    ("pt-BR", "Adicionei 1 Mechanical Keyboard K200 e 1 Portable SSD 1TB ao seu carrinho."),
    ("es", "Listo, agregué 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB a tu carrito."),
    ("es", "Quité 2 Wireless Mouse Pro de tu carrito."),
    # an earlier or a supposed cart
    ("en", "Before that, your cart had 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."),
    ("en", "Earlier you had 2 Wireless Mouse Pro and 1 Portable SSD 1TB."),
    ("en", "If you remove the mouse, you have 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."),
    ("en", "I said that your cart has 2 Wireless Mouse Pro and 1 Portable SSD 1TB."),
    ("pt-BR", "Antes você tinha 2 Wireless Mouse Pro e 1 Portable SSD 1TB."),
    ("es", "Antes tenías 2 Wireless Mouse Pro y 1 Portable SSD 1TB."),
    ("es", "Si quitas el mouse, tienes 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB."),
    # the shop, not the cart
    ("en", "Your cart holds everything you need: Smart Home Hub, Webcam HD 1080p and more."),
    ("en", "The Smart Home Hub is not in your cart."),
    ("en", "Is the Smart Home Hub in your cart?"),
    ("en", "Your Portable SSD 1TB and your Wireless Mouse Pro are in your cart."),
    ("pt-BR", "O Portable SSD 1TB já está no seu carrinho."),
    ("en", "If the Smart Home Hub is in your cart, you can order it."),
    ("en", "You have two options: the Fitness Tracker Band and the Smartwatch Series 5."),
    ("en", "We have the Fitness Tracker Band and the Smartwatch Series 5."),
    ("es", "Tienes dos opciones: la Fitness Tracker Band y el Smartwatch Series 5."),
    ("en", "In Audio we have:\n- Bluetooth Speaker Mini\n- Noise Cancelling Headphones X3"),
    # all of it, also in everyday words
    ("en", "Your cart has 1 mouse, 1 keyboard and 1 Portable SSD 1TB."),
    ("es", "Tu carrito tiene 3 productos, 1 unidad de cada uno: Wireless Mouse Pro, Portable "
           "SSD 1TB "
           "y Mechanical Keyboard K200."),
    ("pt-BR", "Seu carrinho tem: Mechanical Keyboard K200 (1 unidade), Wireless Mouse Pro (1 "
              "unidade) e Portable SSD 1TB (1 unidade)."),
    ("pt-BR", "Seu carrinho tem três itens: o mouse, o teclado e o SSD."),
    ("en", "Your cart has 1 Wireless Mouse Pro ($29.99), 1 Mechanical Keyboard K200 ($89.99) and 1 "
           "Portable SSD 1TB ($109.99)."),
])
def test_right_words_about_a_cart_of_three(checks, language, text):
    assert faults(checks, text, THREE, language) == []


@pytest.mark.parametrize("language, text", [
    ("en", "Your cart only has the Wireless Mouse Pro."),
    ("pt-BR", "Seu carrinho tem apenas 1 Wireless Mouse Pro."),
    ("es", "Ahora tu carrito solo tiene 1 Wireless Mouse Pro."),
])
def test_only_one_product_is_said_to_be_there(checks, language, text):
    assert faults(checks, text, cart_of(MOUSE), language) == []
    assert faults(checks, text, THREE, language)


@pytest.mark.parametrize("language, visitor, text", [
    ("en", "What's in my cart?", "Your cart has 1 Wireless Mouse Pro."),
    ("pt-BR", "O que tem no meu carrinho?", "Seu carrinho tem 1 Wireless Mouse Pro."),
    ("es", "¿Qué hay en mi carrito?", "Tu carrito tiene 1 Wireless Mouse Pro."),
])
def test_one_product_as_the_answer_to_what_is_in_the_cart(checks, language, visitor, text):
    assert faults(checks, text, cart_of(MOUSE), language, visitor_message=visitor) == []
    assert faults(checks, text, THREE, language, visitor_message=visitor)


@pytest.mark.parametrize("language, text", [
    ("en", "The Smart Home Hub is in your cart."),
    ("en", "The Portable SSD 1TB and the Smart Home Hub are now in your cart."),
    ("pt-BR", "O Smart Home Hub está no seu carrinho."),
    ("pt-BR", "O Portable SSD 1TB e o Smart Home Hub já estão no carrinho."),
    ("es", "El Smart Home Hub ya está en tu carrito."),
    ("es", "Quité el mouse. Te quedan el Mechanical Keyboard K200 y el Portable SSD 1TB."),
])
def test_products_that_are_said_to_be_there(checks, language, text):
    assert {f.check for f in faults(checks, text, THREE, language)} == {"count"}


def test_the_answer_to_how_many_of_two_products(checks):
    text = "You have 1 Mechanical Keyboard K200 and 1 Portable SSD 1TB."
    asked = "How many keyboards and SSDs do I have?"
    assert faults(checks, text, THREE, visitor_message=asked) == []


def test_an_order_is_held_against_the_orders(checks):
    text = "Your order has 1 Wireless Mouse Pro and 1 Portable SSD 1TB."
    order = cart_of(MOUSE, SSD)
    assert faults(checks, text, cart_of(), orders=[order]) == []
    assert faults(checks, text, cart_of(KEYBOARD), orders=[order]) == []
    assert faults(checks, text, cart_of(), orders=[THREE])
    lines = "Your order:\n- 1 Wireless Mouse Pro\n- 1 Portable SSD 1TB"
    assert faults(checks, lines, cart_of(), orders=[order]) == []
    assert faults(checks, lines, cart_of(), orders=[THREE])


def test_every_line_of_a_wrong_list_goes_with_its_heading(checks):
    text = ("Done!\nYour cart has:\n- 1 Mechanical Keyboard K200\n- 1 Portable SSD 1TB\n"
            "Anything else?")
    found = checks.check_reply(text, TurnFacts("en", cart=THREE))
    assert [bool(s.faults) for s in found] == [False, True, True, True, False]


@pytest.mark.parametrize("language, text", [
    ("en", "Your cart has:\n{}\nSubtotal: $169.97\nShipping: free\nTotal: $169.97"),
    ("pt-BR", "Seu carrinho tem:\n{}\nSubtotal: $169.97\nFrete: grátis\nTotal: $169.97"),
    ("es", "Tu carrito tiene:\n{}\nSubtotal: $169.97\nEnvío: gratis\nTotal: $169.97"),
])
def test_a_list_with_copies_of_the_shops_own_lines(checks, language, text):
    """The words are checked before the shop takes out lines that repeat its own."""
    cart = cart_of(("Wireless Mouse Pro", 2, 29.99), SSD)
    mouse, ssd = "- 2 × Wireless Mouse Pro: $59.98", "- Portable SSD 1TB"
    assert faults(checks, text.format(f"{mouse}\n{ssd}"), cart, language) == []
    assert faults(checks, text.format(mouse), cart, language)
    assert faults(checks, text.format(ssd), cart, language)


def test_the_message_tells_what_the_cart_holds_and_what_to_do(checks):
    (fault,) = faults(checks, "Ahora tienes 1 Mechanical Keyboard K200 y 1 Portable SSD 1TB.",
                      THREE, "es")
    assert fault.of_cart
    assert "leaves out" in fault.message
    assert "1 × Wireless Mouse Pro" in fault.message


@pytest.mark.parametrize("text", ["You can return the 2 items within 7 days.",
                                  "Return the 2 items within 7 days of delivery."])
def test_days_are_no_count(checks, text):
    assert faults(checks, text, THREE) == []


@pytest.mark.parametrize("language, text", [
    ("pt-BR", "Você pode devolver os 2 itens em até 7 dias."),
    ("es", "Puedes devolver los 2 artículos dentro de los 7 días posteriores a la entrega."),
    ("es", "Tienes 7 días desde la entrega para devolverlo."),
    ("en", "You have 7 days from delivery to return it."),
    ("pt-BR", "Você tem 7 dias a partir da entrega para devolver."),
])
def test_days_to_return_are_no_count_in_any_language(checks, language, text):
    assert faults(checks, text, THREE, language) == []


@pytest.mark.parametrize("text", [
    "Your cart has " + "1 Portable SSD 1TB, " * 58, "you now have " * 90,
    "Your cart: " + "1 mouse and " * 90, "Tu carrito tiene " + "un teclado y " * 85,
    "\n".join(["Your cart has:"] + ["- 1 Portable SSD 1TB"] * 200),
], ids=lambda t: t[:12])
def test_no_reply_takes_long(checks, text):
    begin = time.process_time()
    checks.check_reply(text, TurnFacts("en", cart=THREE))
    assert time.process_time() - begin < 1.5
