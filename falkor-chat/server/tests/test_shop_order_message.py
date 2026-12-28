"""Whether a visitor's message asks for the order and for nothing else (`shop_order_message.py`;
`docs/plans/cyber-storefront.md` §3.6 c). A message that is missed keeps the agent's words, which
is harmless; one taken for a plain order by mistake loses the answer to a question."""

from __future__ import annotations

import time

import pytest

from falkorchat.shop_order_message import asks_only_about_the_order, asks_only_for_the_order

ELM, FLORES, JUAREZ = ("12 Elm Street, Springfield, IL 62704",
                       "Rua das Flores, 120, Curitiba, PR, 80010-000",
                       "Av. Juárez 150, Ciudad de México, 06050")


def plain(message, address=None, *, asked=None):
    return asks_only_for_the_order(message, address, asked=asked)


@pytest.mark.parametrize(("message", "address"), [
    # recorded or scripted
    ("I want to order. Deliver it to 12 Elm Street, Springfield, IL 62704.", ELM),
    ("I want to order. My address is 12 Elm Street, Springfield, IL 62704.", ELM),
    ("Quero fazer o pedido. Entregue neste endereço: "
     "Rua das Flores, 120, Curitiba, PR, 80010-000.", FLORES),
    ("Quero fazer o pedido. Meu endereço é Rua das Flores, 120, Curitiba, PR, 80010-000.",
     FLORES),
    ("Quiero hacer el pedido. Entrégalo en Av. Juárez 150, Ciudad de México, 06050.", JUAREZ),
    ("Quiero hacer el pedido. Mi dirección es Av. Juárez 150, Ciudad de México, 06050.", JUAREZ),
    ("quero fechar a compra", None),
    # others
    ("I'd like to place my order.", None), ("I’d like to place my order", None),
    ("Place the order, please!", None), ("please order now", None), ("Checkout", None),
    ("Can you place the order?", None), ("Let's check out", None),
    ("I'm ready to order. Thanks!", None), ("Hi, I want to buy everything in my cart", None),
    ("I want to order and ship it to 12 elm street springfield IL 62704", ELM),
    ("Faça o pedido, por favor.", None), ("Pode finalizar a compra?", None),
    ("oi, quero finalizar meu pedido", None), ("Vamos fechar o pedido. Obrigado!", None),
    ("Haz el pedido, por favor.", None), ("¿Puedes confirmar mi pedido?", None),
    ("Hola, quiero finalizar la compra. ¡Gracias!", None),
    ("Quiero hacer el pedido y envíalo a Av. Juárez 150, Ciudad de México, 06050", JUAREZ),
])
def test_a_message_that_asks_for_the_order_alone(message, address):
    assert plain(message, address)


@pytest.mark.parametrize("message", [
    # a question beside it
    "What is the total with shipping? I'd like to place my order.",
    "Qual é o total com o frete? Quero fazer o pedido.",
    "¿Cuál es el total con el envío? Quiero hacer el pedido.",
    "Can I return it? Then order it.", "order. can I pay by card?",
    "I want to order. When does it arrive?", "Posso devolver? Quero fazer o pedido.",
    "Quiero hacer el pedido. ¿Tiene garantía?", "Place the order and tell me the total",
    "I want to order, how long does it take", "What did I order?", "Where is my order?",
    "O que eu pedi?", "¿Dónde está mi pedido?",
    # a change
    "I want to order a mouse", "Add a mouse and place the order", "Order two of them",
    "Remove the speaker, then place the order", "Quero pedir um mouse",
    "Quiero pedir 2 ratones", "Quero fazer o pedido com mais um mouse",
    "I want to order the Wireless Mouse Pro", "I want to order it",
    # not now, or something else with the order
    "Don't place the order", "I don't want to order", "Cancel my order", "Change my order",
    "I want to change the address of my order", "Não quero fazer o pedido",
    "No quiero hacer el pedido", "Cancele o pedido", "I want to order later",
    "I want to order if it is waterproof", "Quiero hacer el pedido mañana",
    # an address that is not the saved one, or none at all
    "I want to order. My address is 9 Oak Street.", "Order. My address is", "",
    "12 Elm Street", "hello", "thanks", "please", "ok", "yes", "sim", "sí, hazlo", "👍",
])
def test_any_other_message_is_no_plain_order(message):
    assert not plain(message, ELM)


def test_the_saved_address_alone_answers_nothing_but_the_question_for_it():
    for message in (ELM, f"Deliver it to {ELM}.", f"My address is {ELM}"):
        assert not plain(message, ELM)
        assert plain(message, ELM, asked="Shall I place this order?")
        assert not plain(message, ELM, asked="Do you like the color?")
    assert not plain("Deliver it to 9 Oak Street", ELM, asked="Shall I place this order?")


@pytest.mark.parametrize("message", ["thanks", "please", "hello", "obrigado", "gracias"])
def test_a_polite_word_is_no_yes_to_the_order(message):
    assert not plain(message, asked="Shall I place this order?")


YES = [("yes", "Shall I place this order?"), ("Yes, place it.", "Shall I place the order now?"),
       ("good. then yes", "Your order is waiting. Shall I place it?"),
       ("OK, do it", "Would you like me to place the order?"),
       ("Sim, pode mandar fazer", "Quer que eu finalize o pedido agora?"),
       ("perfeito", "Posso finalizar este pedido?"),
       ("sí, dale", "¿Confirmas que quieres hacer este pedido?"),
       ("todo bien, hazlo", "¿Desea que confirme el pedido?")]


@pytest.mark.parametrize(("message", "asked"), YES)
def test_a_yes_is_a_plain_order_only_after_the_question_for_it(message, asked):
    assert plain(message, asked=asked)
    assert not plain(message, asked="Hello!")
    assert not plain(message, asked=None)
    assert not plain(message, asked=f"Do you want one more? {asked}")


@pytest.mark.parametrize(("message", "asked"), [
    ("OK, place the order.", "Every product has a 2-year warranty."),
    ("Yes, place the order.", "Would you like me to place it now?"),
    ("Bien, haz el pedido.", "¿Quieres que confirme el pedido?"),
    ("Certo, faça o pedido.", "Você pode devolver em 7 dias."),
])
def test_a_yes_beside_the_order_may_not_answer_another_question(message, asked):
    assert plain(message, asked=asked)
    for other in ("Shall I add a mouse pad too?", "Quer mais alguma coisa?",
                  "¿Agrego uno más?", "I can add one more if you like.",
                  "Shall I add the pad and place the order?"):
        assert not plain(message, asked=other)


@pytest.mark.parametrize(("asked", "about"), [
    ("Shall I place this order?", True), ("Posso finalizar este pedido?", True),
    ("¿Confirmo este pedido?", True), ("What is your delivery address?", True),
    ("Qual é o seu endereço de entrega?", True), ("¿Cuál es tu dirección de entrega?", True),
    ("Every product has a warranty.", None), ("", None),
    ("Do you like it?", False), ("Anything else, or shall I place the order?", False),
    ("Mais alguma coisa?", False), ("¿Algo más?", False),
])
def test_what_the_agent_asked_last(asked, about):
    assert asks_only_about_the_order(asked) is about


@pytest.mark.parametrize("asked", [
    # the order is only the place for a change, or the subject of another question
    "Would you like two of them in your order?", "Would you like the charger in your order?",
    "Should I put it in the order?", "Do you want both in this order?",
    "Do you want free shipping on this order?", "Should the order have two of them?",
    "Do you want to double the order?", "Is this order a gift?",
    "Do you want to know what is in your order?", "Do you want to see your last order?",
    "Would you like to know how the order works?", "Have you received your order?",
    "Did you place the order?", "Shall I cancel the order?",
    "Shall I complete your order with a pad?",
    "Quer dois no pedido?", "Quer o mouse neste pedido?", "Coloco no pedido?",
    "Quer ver o seu pedido?", "Você já fez o pedido?", "Quer frete grátis no pedido?",
    "¿Quieres dos en el pedido?", "¿Lo pongo en el pedido?", "¿Quieres ver tu pedido?",
    "¿Ya hiciste el pedido?", "¿Completo el pedido con un cargador?",
    # placing it, under a condition or as one of two things
    "Shall I place the order without the speaker?", "Shall I place the order for only the mouse?",
    "Shall I place the order with two of them?", "Shall I place the order, or keep looking?",
    "Shall I place a new order?", "Shall I place the order after you see the pads?",
    "Posso finalizar o pedido sem a caixa?", "Posso fazer o pedido só do mouse?",
    "Finalizo o pedido ou quer ver outros?", "Posso fazer um novo pedido?",
    "¿Confirmo el pedido sin el parlante?", "¿Hago el pedido solo con el mouse?",
    "¿Confirmo el pedido o quieres ver más?", "¿Hago un nuevo pedido?",
    # about the address, but no question for it
    "Is this the right address, or do you have a new one?", "Shall I change your address?",
    "Quer mudar o endereço?", "¿Cambio la dirección?",
    # one of two questions or offers is about something else
    "Would you like a pad? Shall I place the order?", "How about a pad? Shall I place the order?",
    "I'd suggest a pad. Shall I place the order?", "Que tal um mousepad? Posso fazer o pedido?",
    "Puedo mostrarte otro. ¿Hago el pedido?", "Shall I place the order? Or a pad first.",
])
def test_a_yes_to_something_about_the_order_is_no_plain_order(asked):
    for yes in ("Yes", "ok, go ahead", "Sim", "sí, dale", "Yes, place the order."):
        assert not plain(yes, asked=asked)


@pytest.mark.parametrize("asked", [
    "Shall I place this order?", "Shall I place it?", "Great, shall I place the order now?",
    "Would you like me to go ahead and place your order?", "Do you want to place the order?",
    "May I confirm your order?", "Are you ready to check out?", "Ready to place your order?",
    "Would you like to complete your purchase now?", "Shall we finalize the order for you?",
    f"Delivery address: {ELM}\nShall I place this order?", f"Shall I place the order to {ELM}?",
    "It is quiet and ships free. Shall I place the order?", "**Shall I place the order?**",
    "Posso finalizar este pedido?", "Quer que eu finalize o pedido agora?", "Confirma o pedido?",
    "Perfeito, posso fazer o pedido?", "Você quer fechar a compra?", "Finalizo o seu pedido?",
    "Deseja concluir o pedido para este endereço?",
    "¿Confirmo este pedido?", "¿Desea que confirme el pedido?", "Listo, ¿hago el pedido?",
    "¿Confirmas que quieres hacer este pedido?", "¿Quieres finalizar tu compra?",
    "¿Confirmas el pedido?",
])
def test_a_yes_to_a_question_for_the_order_still_counts(asked):
    for yes in ("Yes", "ok, go ahead", "Sim", "sí, dale", "Yes, place the order."):
        assert plain(yes, ELM, asked=asked)


@pytest.mark.parametrize("asked", [
    "What is your delivery address? I will place the order once I have it.",
    "Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.",
    "¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga.",
    "Where should I send it?", "Could you tell me your address?",
    "Para onde envio o pedido?", "Pode me informar o seu endereço?",
    "¿A dónde lo envío?", "¿Me das tu dirección?",
])
def test_the_address_answers_a_question_for_it(asked):
    assert plain(ELM, ELM, asked=asked)
    assert not plain(ELM, ELM, asked=f"Do you like it? {asked}")


def test_a_long_message_is_answered_at_once():
    started = time.perf_counter()
    assert not plain("please place the order now " * 400 + "x", ELM)
    assert not plain("place the order please now ok then " * 5 + "x", asked="Hello")
    for words in ("confirmado ", "great ", "confirmado ok muito obrigado "):
        assert not plain("yes", asked=words * 22 + "x?")
        assert not plain("yes", asked=words * 2000 + "x?")
    assert time.perf_counter() - started < 0.2
