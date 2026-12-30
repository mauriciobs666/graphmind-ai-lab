"""Which sentences of the agent speak of the visitor's cart, order or address, and what is left
of its words before the first one (`docs/plans/cyber-storefront.md` §3.6 d2)."""

from __future__ import annotations

import pytest

from falkorchat.shop_topic import before_the_cart, speaks

RETURNS = {
    "en": ["You can return your order within 7 days of delivery.",
           "Yes, you can return your order.", "Your order comes with a 2-year warranty.",
           "Every item in your order has a two-year warranty.",
           "Your order can be returned within seven days of delivery.",
           "Yes, your purchase can be sent back within 7 days."],
    "pt-BR": ["Você pode devolver seu pedido em até 7 dias após a entrega.",
              "Sim, você pode devolver o pedido.", "Seu pedido tem garantia de 2 anos.",
              "Todos os itens do seu pedido têm dois anos de garantia.",
              "O pedido pode ser devolvido em até sete dias após a entrega.",
              "Sua compra pode ser devolvida em 7 dias."],
    "es": ["Puedes devolver tu pedido dentro de los 7 días posteriores a la entrega.",
           "Sí, puedes devolver el pedido.", "Tu pedido tiene 2 años de garantía.",
           "Todos los artículos de tu pedido tienen dos años de garantía.",
           "El pedido se puede devolver en un plazo de siete días.",
           "Tu compra tiene garantía de dos años."],
}
#: The same words, said of what the visitor has or of what happened.
NOT_RETURNS = {
    "en": ["Your order was returned.", "I've returned your order.",
           "Your cart has 2 items with a 2-year warranty.",
           "Your order of 3 mice can be returned within 7 days.",
           "You can return your order; its total was $64.99.",
           "Your order was placed and can be returned.",
           "I can return your order for you to the cart."],
    "pt-BR": ["Seu pedido foi devolvido.", "Seu carrinho tem 2 itens com garantia de 2 anos.",
              "Seu pedido de 3 mouses pode ser devolvido em 7 dias.",
              "Você pode devolver o pedido, que ficou em $64.99.",
              "Seu pedido já foi feito e pode ser devolvido."],
    "es": ["Tu pedido fue devuelto.", "Tu carrito tiene 2 artículos con 2 años de garantía.",
           "Tu pedido de 3 ratones se puede devolver en 7 días.",
           "Puedes devolver el pedido, que quedó en $64.99.",
           "Tu pedido ya fue realizado y se puede devolver."],
}


def _each(table):
    return [(sentence) for sentences in table.values() for sentence in sentences]


@pytest.mark.parametrize("sentence", _each(RETURNS))
def test_the_rule_on_returns_and_warranty_is_not_about_the_order(sentence):
    assert speaks(sentence) == frozenset()


@pytest.mark.parametrize("sentence", _each(NOT_RETURNS))
def test_the_same_words_about_the_cart_or_what_happened_are(sentence):
    assert speaks(sentence)


@pytest.mark.parametrize("sentence", [
    "It is quite light.", "Quite a few.", "The mouse is not quite silent."])
def test_the_english_quite_is_no_spanish_removal(sentence):
    assert speaks(sentence) == frozenset()


@pytest.mark.parametrize("sentence", [
    "Quité el mouse.", "Ya lo quité.", "Quité 2 × Wireless Mouse Pro.", "Los quité."])
def test_the_spanish_one_is(sentence):
    assert speaks(sentence) == {"change"}


@pytest.mark.parametrize(("sentence", "reasons"), [
    ("Orders of $150 or more ship free.", set()),
    ("Shipping costs $15 on orders under $150.", set()),
    ("Compras a partir de $150 têm frete grátis.", set()),
    ("El envío es gratis desde $150.", set()),
    ("Your **shipping** is free now.", {"ship"}),
    ("Orders over $150 ship free, so your shipping is free.", {"ship"}),
    ("The keyboard in your cart has no number pad.", {"thing"}),
    ("Your cart has 3 items and the total is $64.99.", {"thing", "total"}),
    ("I've added it.", {"change"}), ("Adicionei o mouse.", {"change"}),
    ("Agregué el mouse.", {"change"}),
    ("You have 2 mice.", {"has"}), ("Você tem 2 mouses.", {"has"}), ("Tienes 2 mouses.", {"has"}),
    ("You have 7 days to send it back.", set()),
    ("It has 30 hours of battery life.", set()),
    ("Entrega no seu endereço.", {"thing"}),
    ("I\u2019ve added it.", {"change"}),
])
def test_the_reasons(sentence, reasons):
    assert speaks(sentence) == reasons


OFFER = "Would you like me to add it to your cart?"


@pytest.mark.parametrize(("sentences", "product", "declared", "kept", "why"), [
    # nothing about the cart
    (["It is wireless.", "It has a dongle."], False, False, 2, None),
    (["Sure!"], False, False, 1, None),
    # the end goes from the first such sentence on
    (["It is wireless.", OFFER, "It has a dongle."], True, True, 1, None),
    # short answers before a question stay, before a statement only with a product result
    (["Yes, it does!", OFFER], True, True, 1, None),
    (["No.", OFFER], False, False, 1, None),
    (["Yes, it is!", "Your order has shipped."], False, False, 0, "statement"),
    (["Yes! It is!", "Your order has shipped."], False, True, 0, "statement"),
    (["Yes, it is!", "Your order has shipped."], True, True, 1, None),
    (["It is wireless.", "Yes.", "Your order has shipped."], False, False, 1, None),
    # courtesy is never left alone
    (["Sure!", OFFER], False, False, 0, "question"),
    (["Sure!", OFFER], True, True, 0, "question"),
    (["Claro!", "Pronto!", "Quer que eu adicione ao carrinho?"], False, False, 0, "question"),
    (["Done.", "Your cart has 2 mice."], True, True, 0, "statement"),
    ([OFFER], True, True, 0, "question"),
    (["Yes!", "You can return your order within 7 days of delivery."], False, False, 2, None),
    # the exception: the first sentence, a product result, `product`, and only the naming
    (["The keyboard in your cart has no number pad."], True, True, 1, None),
    (["The keyboard in your cart has no number pad.", "Your cart has it."], True, True, 1, None),
    (["The keyboard in your cart has no number pad."], False, True, 0, "statement"),
    (["The keyboard in your cart has no number pad."], True, False, 0, "statement"),
    (["It is quiet.", "The keyboard in your cart has no number pad."], True, True, 1, None),
    (["Your cart has 3 items and the total is $64.99."], True, True, 0, "statement"),
])
def test_what_is_left_of_the_words(sentences, product, declared, kept, why):
    assert before_the_cart(sentences, product_result=product, declared_product=declared) == (
        kept, why)
