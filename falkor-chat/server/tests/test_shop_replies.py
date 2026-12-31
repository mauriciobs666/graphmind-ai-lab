"""The shop's own messages: money, the cart block and the checkout message, in three
languages (`docs/plans/cyber-storefront.md` §3.2, §3.5, §3.6 e; method note §7.2)."""

from __future__ import annotations

import importlib.util
import re
import sys

import pytest

from falkorchat import shop_replies
from falkorchat.pricing import cart_totals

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
    "en": "Your cart:\n- 2 × Pebble Mouse: $39.98 ($19.99 each)\n- 1 × Coil Cable: $4.35\n"
          "Subtotal: $44.33\nShipping: $15.00\nTotal: $59.33\n"
          "Missing for free shipping: $105.67",
    "pt-BR": "Seu carrinho:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada)\n"
             "- 1 × Coil Cable: $4.35\n"
             "Subtotal: $44.33\nFrete: $15.00\nTotal: $59.33\n"
             "Falta para o frete grátis: $105.67",
    "es": "Tu carrito:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada uno)\n"
          "- 1 × Coil Cable: $4.35\n"
          "Subtotal: $44.33\nEnvío: $15.00\nTotal: $59.33\n"
          "Falta para el envío gratis: $105.67",
}
CHECKOUT = {"en": "Let's complete your order.", "pt-BR": "Vamos concluir o seu pedido.",
            "es": "Vamos a completar tu pedido."}
#: The order's lines have `unitPrice` where a cart's have `price`.
ORDER = {
    "orderId": "o-1", "status": "placed",
    "lines": [
        {"productId": "pebble-mouse", "name": "Pebble Mouse", "unitPrice": 19.99,
         "quantity": 2, "lineTotal": 39.98},
        {"productId": "coil-cable", "name": "Coil Cable", "unitPrice": 4.35,
         "quantity": 1, "lineTotal": 4.35},
    ],
    "subtotal": 44.33, "shipping": 15.0, "total": 59.33,
}
RECEIPT = {
    "en": "Order placed:\n- 2 × Pebble Mouse: $39.98 ($19.99 each)\n- 1 × Coil Cable: $4.35\n"
          "Subtotal: $44.33\nShipping: $15.00\nTotal: $59.33\n"
          "Delivery address: 12 Rua das Flores\n"
          "Thank you for your order! If you need anything else, just write.",
    "pt-BR": "Pedido feito:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada)\n"
             "- 1 × Coil Cable: $4.35\n"
             "Subtotal: $44.33\nFrete: $15.00\nTotal: $59.33\n"
             "Endereço de entrega: 12 Rua das Flores\n"
             "Agradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.",
    "es": "Pedido realizado:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada uno)\n"
          "- 1 × Coil Cable: $4.35\n"
          "Subtotal: $44.33\nEnvío: $15.00\nTotal: $59.33\n"
          "Dirección de entrega: 12 Rua das Flores\n"
          "¡Gracias por tu pedido! Si necesitas algo más, solo escribe.",
}
#: Without the lines on the status.
LAST_ORDER = {
    "en": "Your last order:\n- 2 × Pebble Mouse: $39.98 ($19.99 each)\n"
          "- 1 × Coil Cable: $4.35\nSubtotal: $44.33\nShipping: $15.00\nTotal: $59.33\n",
    "pt-BR": "Seu último pedido:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada)\n"
             "- 1 × Coil Cable: $4.35\nSubtotal: $44.33\nFrete: $15.00\nTotal: $59.33\n",
    "es": "Tu último pedido:\n- 2 × Pebble Mouse: $39.98 ($19.99 cada uno)\n"
          "- 1 × Coil Cable: $4.35\nSubtotal: $44.33\nEnvío: $15.00\nTotal: $59.33\n",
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
def test_free_shipping_is_said_in_words_and_nothing_is_missing_for_it(language, line):
    cart = {**CART, "shipping": 0.0}
    assert shop_replies.cart_block(cart, language).splitlines()[-2:] == [line, "Total: $59.33"]


@pytest.mark.parametrize(("subtotal", "last"), [
    (149.99, "Missing for free shipping: $0.01"), (150.00, "Total: $150.00"),
])
def test_what_is_missing_for_free_shipping_ends_at_the_limit(subtotal, last):
    lines = [{"productId": "x", "name": "X", "price": subtotal, "quantity": 1,
              "lineTotal": subtotal}]
    cart = {"items": lines, **cart_totals(lines)}
    assert shop_replies.cart_block(cart, "en").splitlines()[-1] == last


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_amounts_are_printed_as_given_and_never_computed_again(language):
    cart = {**CART, "subtotal": 1.01, "shipping": 2.02, "total": 9.09}
    block = shop_replies.cart_block(cart, language)
    assert [line.rsplit(" ", 1)[1] for line in block.splitlines()[3:6]] == [
        "$1.01", "$2.02", "$9.09",
    ]


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_checkout_with_an_address_shows_it_and_asks_to_place_the_order(language):
    reply = shop_replies.checkout_reply(CART, "12 Rua das Flores", language)
    assert reply.text == f"{CHECKOUT[language]}\n\n{CART_BLOCK[language]}\n\n{ASK_ORDER[language]}"
    assert reply.shop_facts == SHOWN[language]
    assert reply.agent_text == ASK_ORDER[language]


@pytest.mark.parametrize("address", [None, "", "  "])
@pytest.mark.parametrize("language", LANGUAGES)
def test_a_checkout_without_an_address_asks_for_it(language, address):
    reply = shop_replies.checkout_reply(CART, address, language)
    assert reply.text == "\n\n".join(
        [CHECKOUT[language], CART_BLOCK[language], ASK_ADDRESS[language]])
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


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_receipt_has_the_address_and_the_thanks(language):
    receipt = shop_replies.receipt_block(ORDER, " 12 Rua\ndas Flores", language)
    assert receipt == RECEIPT[language]


@pytest.mark.parametrize(("language", "status", "lines"), [
    ("en", "placed", "Status: Placed\nYou can cancel it on the order page."),
    ("en", "fulfilled", "Status: Shipped"), ("en", "delivered", "Status: Delivered"),
    ("en", "cancelled", "Status: Cancelled"),
    ("pt-BR", "placed", "Situação: Registrado\nVocê pode cancelá-lo na página do pedido."),
    ("pt-BR", "fulfilled", "Situação: Enviado"), ("pt-BR", "delivered", "Situação: Entregue"),
    ("pt-BR", "cancelled", "Situação: Cancelado"),
    ("es", "placed", "Estado: Registrado\nPuedes cancelarlo en la página del pedido."),
    ("es", "fulfilled", "Estado: Enviado"), ("es", "delivered", "Estado: Entregado"),
    ("es", "cancelled", "Estado: Cancelado"),
])
def test_the_last_order_says_its_status_and_where_it_can_be_cancelled(language, status, lines):
    block = shop_replies.last_order_block({**ORDER, "status": status}, language)
    assert block == LAST_ORDER[language] + lines


@pytest.mark.parametrize(("language", "sentence"), [
    ("en", "You have no order yet."), ("pt-BR", "Você ainda não tem nenhum pedido."),
    ("es", "Todavía no tienes ningún pedido."),
])
def test_no_order_is_said(language, sentence):
    assert shop_replies.last_order_block(None, language) == sentence


@pytest.mark.parametrize(("language", "address", "sentence"), [
    ("en", " 12 Rua\ndas Flores", "Delivery address for your next order: 12 Rua das Flores"),
    ("pt-BR", " 12 Rua\ndas Flores",
     "Endereço de entrega do seu próximo pedido: 12 Rua das Flores"),
    ("es", " 12 Rua\ndas Flores", "Dirección de entrega de tu próximo pedido: 12 Rua das Flores"),
    *((language, address, sentence) for address in (None, "  ") for language, sentence in (
        ("en", "No delivery address is saved."),
        ("pt-BR", "Nenhum endereço de entrega está salvo."),
        ("es", "No hay ninguna dirección de entrega guardada."))),
])
def test_the_address_of_the_next_order(language, address, sentence):
    assert shop_replies.address_block(address, language) == sentence


@pytest.mark.parametrize(("key", "sentences"), [
    ("ask_add", ("Shall I add {quantity} × {name} to your cart?",
                 "Adiciono {quantity} × {name} ao seu carrinho?",
                 "¿Agrego {quantity} × {name} a tu carrito?")),
    ("ask_how_many", ("{name}: how many would you like?", "{name}: quantas unidades você quer?",
                      "{name}: ¿cuántas unidades quieres?")),
    ("ask_add_more", ("You already have {have}. Shall I add {products} to your cart?",
                      "Você já tem {have}. Adiciono {products} ao seu carrinho?",
                      "Ya tienes {have}. ¿Agrego {products} a tu carrito?")),
    ("ask_how_many_each", ("{names}: how many of each would you like?",
                           "{names}: quantas unidades de cada produto você quer?",
                           "{names}: ¿cuántas unidades quieres de cada producto?")),
    ("ask_new_address", ("Which delivery address should I save?",
                         "Qual endereço de entrega devo salvar?",
                         "¿Qué dirección de entrega guardo?")),
    ("facts_receipt", ("order placed, receipt shown", "pedido feito, recibo mostrado",
                       "pedido realizado, recibo mostrado")),
    ("facts_last_order", ("last order shown", "último pedido mostrado",
                          "último pedido mostrado")),
    ("facts_no_order", ("no order yet", "ainda sem pedido", "aún sin pedido")),
    ("facts_address_saved", ("address saved", "endereço salvo", "dirección guardada")),
    ("facts_address", ("address shown", "endereço mostrado", "dirección mostrada")),
    ("facts_no_address", ("no address saved", "nenhum endereço salvo",
                          "ninguna dirección guardada")),
])
def test_the_questions_and_short_forms(key, sentences):
    assert tuple(shop_replies.TEXTS[language][key] for language in LANGUAGES) == sentences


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


def test_the_texts_load_without_the_package():
    """`salesperson/scripts/facts_blocks.py` loads this file by its path, for the texts."""
    spec = importlib.util.spec_from_file_location("texts_by_path", shop_replies.__file__)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module      # dataclasses look their module up here
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    assert module.TEXTS == shop_replies.TEXTS
