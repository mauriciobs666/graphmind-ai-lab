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


#: Rules on shipping, for every visitor.
SHIPPING = {
    "en": ["Shipping is free on orders of $150 or more, and it's $15 below that.",
           "Orders of $150 or more ship free; below that, it's $15.",
           "Orders of $150 or more ship free. Otherwise it's $15.",
           "Shipping costs $15 per order, and it's free for orders of $150 or more.",
           "Shipping is free for orders of $150 or more; below that it costs $15.",
           "Shipping is free from $150; otherwise it is $15.",
           "Shipping costs $15, and it is free from $150.",
           # mine
           "Shipping is $15, but it\u2019s free once an order reaches $150.",
           "We charge a flat $15 for shipping.",
           "Shipping is $15 per order, or free if your order is $150 or more.",
           "If your order is $150 or more, shipping is free.",
           "It ships free on orders of $150 or more.",
           "Shipping is $15 per order, and its price never depends on the product.",
           "Shipping is free over $150; for orders under that it's always $15.",
           "It still costs $15 to ship on orders below $150.",
           "I don't know whether the shop ships it to Canada.",
           "I don't have information about shipping times or destinations.",
           "I don't know who pays for return shipping."],
    "pt-BR": ["O frete é grátis para pedidos a partir de $150; abaixo disso, ele custa $15.",
              # mine
              "O frete é $15 por pedido, e ele é grátis a partir de $150.",
              "O frete é grátis acima de $150 e custa $15 abaixo desse valor.",
              "Em pedidos de $150 ou mais o frete é grátis; nos outros ele fica $15.",
              "Se o seu pedido for de $150 ou mais, o frete é grátis.",
              "Se o pedido chegar a $150, o frete é grátis; senão, ele custa $15.",
              "Cobramos uma taxa fixa de $15 pelo frete.",
              "Todo frete custa $15 por pedido, e ele é sempre o mesmo.",
              "Pedidos abaixo de $150 pagam frete: ele sai por $15.",
              "Não tenho informações sobre prazos ou destinos de envio.",
              "Não sei quem paga o frete da devolução."],
    "es": ["El envío es gratis en pedidos de $150 o más; si no, cuesta $15.",
           "El envío cuesta $15 por pedido y es gratis desde $150.",
           "Si tu pedido es de $150 o más, el envío es gratis.",
           "Si el pedido llega a $150, el envío es gratis.",
           "Si agrega productos por $150 o más, el envío es gratis.",
           "Por encima de $150 el envío es gratis; por debajo cuesta $15.",
           "Cobramos una tarifa fija de $15 por el envío.",
           "El envío cuesta siempre $15 por pedido, y es gratis si llegas a pedidos de $150.",
           "Los pedidos de $150 o más tienen envío gratis; el resto paga $15.",
           "No tengo información sobre plazos ni destinos de envío.",
           "No sé quién paga el envío de la devolución."],
}
#: The same words, said of the visitor's cart, or with no rule in them.
NOT_SHIPPING = {
    "en": ["It is over $150, so shipping is free.",
           "It's $150 or more, so it ships free.",
           "Orders over $150 ship free, so it ships free.",
           "Orders of $150 or more ship free, so it's free.",
           "Orders of $150 or more ship free, and it is $64.99.",
           "It qualifies for free shipping, like all orders over $150.",
           "It gets free shipping, because it is over $150.",
           "Its total is above $150, so shipping is free.",
           "Orders of $150 or more ship free, and it has reached that.",
           "Orders of $150 or more ship free, and its shipping costs nothing.",
           "Already over $150, so shipping is free.",
           "Your order is $150 or more, so shipping is free.",
           "If your order is $150 or more, shipping is free, and yours is.",
           "That's over $150, so shipping is free.",
           "Shipping is $15.", "It ships free.", "Your shipping is a flat $15.",
           "I don't know what your shipping costs.",
           "I don't have to charge shipping: it is free.",
           "I don't know the exact weight, but shipping is free.",
           "I don't know the exact weight, but shipping costs $15."],
    "pt-BR": ["Ele já passa de $150, então o frete é grátis.",
              "Ela ficou acima de $150, com frete grátis.",
              "Pedidos a partir de $150 têm frete grátis, e ele tem direito.",
              "Pedidos a partir de $150 têm frete grátis, então ele é grátis.",
              "O frete é grátis a partir de $150, e ele está em $64.99.",
              "Seu pedido é de $150 ou mais, e o frete é grátis.",
              "Já passou de $150, então o frete é grátis.",
              "O frete custa $15.", "Não há frete.", "Não sei quanto custa o seu frete."],
    "es": ["Ya está por encima de $150, así que el envío es gratis.",
           "Tu pedido es de $150 o más, y el envío es gratis.",
           "Ahora el envío es gratis, porque pasa de $150.",
           "Esta compra llega a $150, con envío gratis.",
           "Los pedidos desde $150 tienen envío gratis, y su envío también.",
           "El envío cuesta $15.", "No se cobra envío.", "No sé cuánto cuesta tu envío."],
}


#: A rule beside what holds for these goods only. In doubt it goes: a rule that is not shown
#: costs one answer, a false word on the visitor's shipping is a fault.
SHIPPING_OF_THESE = {
    "en": ["With both items you are above $150, so shipping is free.",
           "Shipping is free because the two items come to over $150.",
           "Orders under $150 pay shipping, and it's $15 here.",
           "Shipping is free, since everything together is above $150.",
           "Once your order reached $150, shipping became free.",
           "There is a flat $15 for shipping on top of the $49.98.",
           "Shipping adds a flat $15, for $1,500.00.", "Shipping was a flat $15.",
           "The mouse is above $150: free shipping.",
           "With these over $150, shipping is free.",
           "All in all over $150, so shipping is free.",
           "I don't know when the package ships.",
           "I don't have a tracking number for the shipping."],
    "pt-BR": ["Com os dois itens você fica acima de $150, então o frete é grátis.",
              "O frete é grátis porque os dois itens passam de $150, acima de $150.",
              "Pedidos abaixo de $150 pagam frete, e aqui ele custa $15.",
              "O mouse está acima de $150: frete grátis.",
              "O frete é uma taxa fixa de $15 sobre os $49.98.",
              "O frete foi uma taxa fixa de $15.",
              "Não tenho o código de rastreio do envio.",
              "Não sei quando o pacote sai para envio."],
    "es": ["Con los dos artículos estás por encima de $150, así que el envío es gratis.",
           "El envío es gratis porque los dos artículos suman por encima de $150.",
           "Los pedidos por debajo de $150 pagan envío, y aquí cuesta $15.",
           "El mouse está por encima de $150: envío gratis.",
           "El envío es una tarifa fija de $15 sobre los $49.98.",
           "El envío fue una tarifa fija de $15.",
           "No tengo el número de seguimiento del envío.",
           "No sé cuándo sale el envío del paquete."],
}


@pytest.mark.parametrize("sentence", _each(SHIPPING_OF_THESE))
def test_a_rule_beside_words_on_these_goods_is_about_the_cart(sentence):
    assert speaks(sentence)


@pytest.mark.parametrize("sentence", _each(SHIPPING))
def test_the_rule_on_shipping_is_not_about_the_order(sentence):
    assert speaks(sentence) == frozenset()


@pytest.mark.parametrize("sentence", _each(NOT_SHIPPING))
def test_the_same_words_about_the_visitors_cart_are(sentence):
    assert speaks(sentence)


@pytest.mark.parametrize("sentence", [
    "The total weight is 250 grams.", "O peso total é de 250 gramas.",
    "El peso total es de 250 gramos.", "In order to connect it, turn on Bluetooth.",
    "There is no minimum order.", "Não há valor mínimo de pedido.", "No hay un pedido mínimo."])
def test_what_only_has_a_word_of_the_cart_is_not_about_it(sentence):
    assert speaks(sentence) == frozenset()


@pytest.mark.parametrize("sentence", [
    "It will be sent to 12 Elm Street.", "It'll be delivered to 12 Elm Street.",
    "Vai ser entregue na Rua das Flores, 120.", "Se entregará en Calle Mayor 12.",
    "¿Te lo agrego?", "The total is $24.99.", "O total é $24.99."])
def test_what_is_sent_or_offered_without_naming_the_cart_is(sentence):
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
    (["El teclado de tu carrito no tiene teclado numérico."], True, True, 1, None),
    (["O teclado que está no seu carrinho não tem teclado numérico."], True, True, 1, None),
    (["It fits the laptop in your cart."], True, True, 1, None),
    (["It works with the mouse that is in your cart."], True, True, 1, None),
    # … which says where the product is, and nothing of the cart or of an order
    *((([sentence], True, True, 0, "statement")) for sentence in (
        "Your order has shipped.", "Your order was delivered yesterday.",
        "Your order is on its way.", "You ordered a mouse and a pad.",
        "Your cart has two items.", "The keyboard in your cart is part of your order.",
        "Your delivery address is 12 Elm Street.", "The subtotal is $49.99.",
        "The mouse is now in your cart.", "It's already in your cart.",
        "There are no keyboards in your cart.", "Seu pedido foi enviado.",
        "Seu carrinho tem dois itens.", "O mouse já está no seu carrinho.",
        "Pediste un ratón y una alfombrilla.", "Tu carrito tiene dos artículos.",
        "El ratón ya está en tu carrito.", "Tu pedido va en camino.")),
])
def test_what_is_left_of_the_words(sentences, product, declared, kept, why):
    assert before_the_cart(sentences, product_result=product, declared_product=declared) == (
        kept, why)
