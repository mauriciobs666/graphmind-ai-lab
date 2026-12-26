"""The shop's own messages: money, the cart block and the checkout message, in three
languages (`docs/plans/cyber-storefront.md` §3.2, §3.5, §3.6 e; method note §7.2)."""

from __future__ import annotations

import re

import pytest

from falkorchat import shop_replies

CART = {
    "items": [
        {"productId": "pebble-mouse", "name": "Pebble Mouse", "price": 19.99,
         "quantity": 2, "lineTotal": 39.98},
        {"productId": "coil-cable", "name": "Coil Cable", "price": 4.35,
         "quantity": 1, "lineTotal": 4.35},
    ],
    "subtotal": 44.33, "shipping": 15.0, "total": 59.33,
}
EMPTY = {"items": [], "subtotal": 0.0, "shipping": 0.0, "total": 0.0}

CART_BLOCK = {
    "en": "Your cart:\n- 2 × Pebble Mouse: $39.98\n- 1 × Coil Cable: $4.35\n"
          "Subtotal: $44.33\nShipping: $15.00\nTotal: $59.33",
    "pt-BR": "Seu carrinho:\n- 2 × Pebble Mouse: $39.98\n- 1 × Coil Cable: $4.35\n"
             "Subtotal: $44.33\nFrete: $15.00\nTotal: $59.33",
    "es": "Tu carrito:\n- 2 × Pebble Mouse: $39.98\n- 1 × Coil Cable: $4.35\n"
          "Subtotal: $44.33\nEnvío: $15.00\nTotal: $59.33",
}
ASK_ORDER = {
    "en": "Delivery address: 12 Rua das Flores\nShall I place this order?",
    "pt-BR": "Endereço de entrega: 12 Rua das Flores\nPosso finalizar este pedido?",
    "es": "Dirección de entrega: 12 Rua das Flores\n¿Confirmo este pedido?",
}
ASK_ADDRESS = {
    "en": "What is your delivery address? I will place the order once I have it.",
    "pt-BR": "Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.",
    "es": "¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga.",
}
EMPTY_TEXT = {
    "en": "Your cart is empty.", "pt-BR": "Seu carrinho está vazio.",
    "es": "Tu carrito está vacío.",
}
SHOWN = {"en": "cart shown", "pt-BR": "carrinho mostrado", "es": "carrito mostrado"}
SHOWN_EMPTY = {"en": "cart is empty", "pt-BR": "carrinho vazio", "es": "carrito vacío"}
LANGUAGES = ("en", "pt-BR", "es")


@pytest.mark.parametrize(("amount", "text"), [
    (0, "$0.00"), (4.35, "$4.35"), (15, "$15.00"), (1234.5, "$1,234.50"),
    (1234567.89, "$1,234,567.89"),
])
def test_money_has_one_form(amount, text):
    assert shop_replies.money(amount) == text


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_cart_block_lists_the_lines_and_the_three_amounts(language):
    assert shop_replies.cart_block(CART, language) == CART_BLOCK[language]


@pytest.mark.parametrize(("language", "line"), [
    ("en", "Shipping: free"), ("pt-BR", "Frete: grátis"), ("es", "Envío: gratis"),
])
def test_free_shipping_is_said_in_words(language, line):
    cart = {**CART, "shipping": 0.0}
    assert line in shop_replies.cart_block(cart, language).splitlines()


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_amounts_are_printed_as_given_and_never_computed_again(language):
    cart = {**CART, "subtotal": 1.01, "shipping": 2.02, "total": 9.09}
    block = shop_replies.cart_block(cart, language)
    assert [line.rsplit(" ", 1)[1] for line in block.splitlines()[-3:]] == [
        "$1.01", "$2.02", "$9.09",
    ]


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_checkout_with_an_address_shows_it_and_asks_to_place_the_order(language):
    reply = shop_replies.checkout_reply(CART, "12 Rua das Flores", language)
    assert reply.text == f"{CART_BLOCK[language]}\n\n{ASK_ORDER[language]}"
    assert reply.shop_facts == SHOWN[language]
    assert reply.agent_text == ASK_ORDER[language]


@pytest.mark.parametrize("address", [None, "", "  "])
@pytest.mark.parametrize("language", LANGUAGES)
def test_a_checkout_without_an_address_asks_for_it(language, address):
    reply = shop_replies.checkout_reply(CART, address, language)
    assert reply.text == f"{CART_BLOCK[language]}\n\n{ASK_ADDRESS[language]}"
    assert reply.shop_facts == SHOWN[language]
    assert reply.agent_text == ASK_ADDRESS[language]


@pytest.mark.parametrize("language", LANGUAGES)
def test_an_empty_cart_is_said_without_a_question(language):
    reply = shop_replies.checkout_reply(EMPTY, "12 Rua das Flores", language)
    assert (reply.text, reply.shop_facts, reply.agent_text) == (
        EMPTY_TEXT[language], SHOWN_EMPTY[language], "",
    )


def test_an_address_of_several_lines_is_shown_on_one():
    reply = shop_replies.checkout_reply(CART, " 12 Rua\n das  Flores ", "en")
    assert reply.agent_text == ASK_ORDER["en"]


def test_every_language_has_the_same_texts_with_the_same_places():
    def shape(texts):
        return {key: sorted(re.findall(r"{\w+}", text)) for key, text in texts.items()}
    english, *others = [shape(shop_replies.TEXTS[language]) for language in LANGUAGES]
    assert others == [english, english] and set(shop_replies.TEXTS) == set(LANGUAGES)


def test_a_language_without_texts_falls_back_to_english():
    """`FALKORCHAT_STOREFRONT_LOCALES` is free configuration."""
    assert shop_replies.checkout_reply(CART, None, "fr") == (
        shop_replies.checkout_reply(CART, None, "en")
    )


def test_the_summary_holds_what_was_shown():
    assert shop_replies.shown_summary(CART, "12 Rua\ndas Flores", "m-1") == {
        "messageId": "m-1",
        "lines": [
            {"productId": "pebble-mouse", "name": "Pebble Mouse", "quantity": 2,
             "unitPrice": 19.99, "lineTotal": 39.98},
            {"productId": "coil-cable", "name": "Coil Cable", "quantity": 1,
             "unitPrice": 4.35, "lineTotal": 4.35},
        ],
        "subtotal": 44.33, "shipping": 15.0, "total": 59.33,
        "address": "12 Rua\ndas Flores",  # as stored, so that it compares equal later
    }


@pytest.mark.parametrize("address", [None, "", "  "])
def test_the_summary_of_a_cart_without_an_address_says_so(address):
    assert shop_replies.shown_summary(CART, address, "m-1")["address"] is None


def test_an_empty_cart_has_no_summary():
    assert shop_replies.shown_summary(EMPTY, "12 Rua das Flores", "m-1") is None
