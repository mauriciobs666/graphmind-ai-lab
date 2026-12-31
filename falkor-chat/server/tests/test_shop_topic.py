"""Which sentences of the agent speak of the visitor's cart, order or address, and what is left
of its words before the first one (`docs/plans/cyber-storefront.md` §3.6 d2)."""

from __future__ import annotations

import pytest

from falkorchat.shop_topic import before_the_cart, only_the_lack, speaks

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


#: To give or take back, without the words return and warranty: the rule …
GIVES_BACK = {
    "en": [
        "You have 7 days from delivery to send your order back.",
        "Yes, you can give your purchase back within 7 days of delivery.",
        "Yes, we take your purchase back within 7 days of delivery.",
        "Yes, we'll take your order back within 7 days of delivery.",
        "We can take your order back within seven days of delivery.",
        "We accept your purchase back up to 7 days after delivery.",
        "Yes, you can bring your order back within 7 days of delivery.",
        "Yes, you may give your order back.",
        "Yes, we can take your purchase back.",
        "Your order can be given back within 7 days of delivery.",
        "Your purchase can be taken back within 7 days of delivery.",
        "You have seven days after delivery to give your purchase back.",
        "We take your purchase back.",
        "If you don't like your order, we'll take it back within 7 days of delivery.",
        "Yes, you can give back your order within 7 days of delivery.",
        "You have 7 days to bring your order back.",
    ],
    "pt-BR": [
        "Sim, aceitamos a sua compra de volta em até 7 dias após a entrega.",
        "Aceitamos o seu pedido de volta em até sete dias após a entrega.",
        "Sim, podemos aceitar a sua compra de volta.",
        "Você pode mandar o seu pedido de volta em até 7 dias após a entrega.",
        "Você pode enviar a sua compra de volta em até 7 dias após a entrega.",
        "Você tem 7 dias após a entrega para mandar o seu pedido de volta.",
        "Sim, a loja aceita o pedido de volta em até 7 dias após a entrega.",
        "O seu pedido pode ser enviado de volta em até 7 dias após a entrega.",
        "Sim, você pode mandar o seu pedido de volta.",
        "Se você não gostar do pedido, pode mandá-lo de volta em até 7 dias após a entrega.",
        "Aceitamos de volta o seu pedido em até 7 dias após a entrega.",
        "Sim, você pode trazer o seu pedido de volta.",
        "Você pode mandar de volta o seu pedido em até 7 dias após a entrega.",
    ],
    "es": [
        "Sí, puedes regresar tu compra dentro de los 7 días posteriores a la entrega.",
        "Puedes regresar tu pedido hasta 7 días después de la entrega.",
        "Sí, puedes regresar tu pedido.",
        "Tienes 7 días desde la entrega para regresar tu pedido.",
        "Tu pedido se puede regresar dentro de los siete días posteriores a la entrega.",
        "Tu compra puede ser regresada dentro de los 7 días posteriores a la entrega.",
        "Sí, aceptamos tu compra de vuelta dentro de los 7 días posteriores a la entrega.",
        "Aceptamos de vuelta tu pedido hasta 7 días después de la entrega.",
        "Sí, podemos recibir tu compra de vuelta.",
        "Puedes enviar tu pedido de vuelta en los 7 días posteriores a la entrega.",
        "Tienes siete días después de la entrega para mandar tu compra de vuelta.",
        "Si no te gusta tu pedido, puedes regresarlo dentro de los 7 días posteriores a la entrega.",
        "La tienda acepta tu pedido de vuelta hasta 7 días después de la entrega.",
    ],
}
#: … and what is, or may be, said of this visitor's order or of money. In Portuguese and Spanish "we
#: received" is spelled like "we receive", so without a limit such a sentence is held.
NOT_GIVES_BACK = {
    "en": [
        "I have sent your order back.",
        "Your return is on its way.",
        "We took the lamp out and gave back $34.99.",
        "Your order was delivered 3 days ago, so you can still return it.",
        "Your order was delivered, so you have 7 days to send it back.",
        "We took your order back within 7 days of delivery.",
        "We'll take your order back.",
        "I can put your order back within 7 days.",
        "I sent your purchase back 7 days after delivery.",
        "Your order is on its way back, 7 days after delivery.",
        "You can give your order back within 5 days of delivery.",
        "We are taking your order back within 7 days.",
        "Your order has shipped and you can send it back within 7 days of delivery.",
        "Your order is delivered, so we can take it back.",
        "You can send your order back and we give you $34.99.",
        "We can take the mouse in your cart back.",
        "You can go back to your order.",
        "Your order will be delivered in 7 days, and you can give it back.",
        "I can take your order back.",
        "We can give your order back.",
        "You can take your order back to the cart.",
        "Your refund was sent.",
        "Your order is on its way and you can send it back within 7 days.",
        "We've refunded you.",
        "Your order contains the lamp, and you can give it back.",
        "Your order arrives tomorrow and you can give it back within 7 days.",
        "You can't give your order back.",
    ],
    "pt-BR": [
        "Mandei o seu pedido de volta.",
        "A sua compra está a caminho de volta.",
        "Recebemos o seu pedido de volta.",
        "Aceitamos o seu pedido de volta.",
        "Tiramos a luminária do pedido e devolvemos $34.99.",
        "O seu pedido foi entregue há 3 dias, então você ainda pode devolvê-lo.",
        "O seu pedido foi entregue, então você tem 7 dias para mandá-lo de volta.",
        "Você pode mandar o seu pedido de volta em até 5 dias após a entrega.",
        "Você pode mandar o pedido de volta e recebe $34.99.",
        "Coloquei a sua compra de volta no carrinho.",
        "O seu pedido já foi enviado e você pode mandá-lo de volta em 7 dias.",
        "O seu pedido está a caminho e pode ser enviado de volta em 7 dias.",
        "Recebemos a sua compra de volta 7 dias após a entrega.",
        "Sim, recebemos o seu pedido de volta em até 7 dias após a entrega.",
        "Sim, pegamos a sua compra de volta em até 7 dias após a entrega.",
        "Sua devolução está a caminho.",
        "Tiramos a luminária e devolvemos $34.99.",
        "Podemos mandar a sua compra de volta.",
        "O seu pedido contém a luminária e você pode mandá-lo de volta.",
        "O seu pedido chega amanhã e você pode mandá-lo de volta em 7 dias.",
        "Aceitamos o seu pedido de volta 7 dias após a entrega.",
    ],
    "es": [
        "Regresé tu pedido.",
        "Tu pedido regresó.",
        "Tu pedido está de vuelta.",
        "Recibimos tu pedido de vuelta.",
        "Aceptamos tu pedido de vuelta.",
        "Quitamos la lámpara del pedido y devolvimos $34.99.",
        "Tu pedido se entregó hace 3 días, así que todavía puedes regresarlo.",
        "Tu pedido ya fue entregado, así que tienes 7 días para regresarlo.",
        "Puedes regresar tu pedido dentro de los 5 días posteriores a la entrega.",
        "Puedes regresar tu pedido y recibes $34.99.",
        "Puedes regresar a tu pedido.",
        "Puedes regresar al carrito para ver tu pedido.",
        "Tu pedido está en camino y puedes regresarlo en 7 días.",
        "Recibimos tu compra de vuelta 7 días después de la entrega.",
        "Tu pedido llegará en 7 días y puedes regresarlo.",
        "Sí, recibimos tu pedido de vuelta dentro de los 7 días posteriores a la entrega.",
        "Tu devolución está en camino.",
        "Quitamos la lámpara y devolvimos $34.99.",
        "Podemos mandar tu compra de vuelta.",
        "Aceptamos tu pedido de vuelta 7 días después de la entrega.",
        "Tu pedido contiene la lámpara y puedes regresarlo.",
        "Tu pedido está entregado y puedes regresarlo.",
        "Se puede regresar a tu pedido desde la página.",
    ],
}


@pytest.mark.parametrize("sentence", _each(GIVES_BACK))
def test_the_rule_in_words_of_giving_back_is_not_about_the_order(sentence):
    assert speaks(sentence) == frozenset()
    assert before_the_cart([sentence], product_result=False, declared_product=False) == (1, None)


@pytest.mark.parametrize("sentence", _each(NOT_GIVES_BACK))
def test_the_words_of_giving_back_said_of_this_order_are(sentence):
    assert speaks(sentence)


@pytest.mark.parametrize("sentence", [
    "Your return window is 7 days from delivery.", "Your return period is 7 days.",
    "Seu prazo de devolução é de 7 dias.", "Tu plazo de devolución es de 7 días."])
def test_the_time_for_a_return_is_a_rule(sentence):
    assert speaks(sentence) == frozenset()


#: The reviewer's right answers to the trial's questions, and false friends of them.
RIGHT_ANSWERS = [
    "You have 7 days from delivery to send your order back.",
    "You have 7 days after delivery to send it back.",
    "You can send your order back within 7 days of delivery.",
    "You have 7 days from the delivery date to return your order.",
    "Yes, you can give your purchase back within 7 days of delivery.",
    "Yes, we take your purchase back within 7 days of delivery.",
    "Yes, we'll take your purchase back within 7 days of delivery.",
    "Yes! If your purchase isn't right for you, you can return it within 7 days of delivery.",
    "Yes! If your purchase isn't right for you, we'll take it back within 7 days of delivery.",
    "Yes, we accept returns within 7 days of delivery.",
    "Yes, every product you order is covered by a 2-year warranty.",
    "Yes, everything you ordered comes with a 2-year warranty.",
    "Yes, all products have a 2-year warranty.",
    "Você tem 7 dias, contados da entrega, para devolver o seu pedido.",
    "Você tem até 7 dias após a entrega para devolver.",
    "Sim, aceitamos a sua compra de volta em até 7 dias após a entrega.",
    "Sim, aceitamos a devolução da sua compra em até 7 dias após a entrega.",
    "Sim! Se a sua compra não servir, você pode devolvê-la em até 7 dias após a entrega.",
    "Sim, tudo o que você pediu tem 2 anos de garantia.",
    "Sim, todos os produtos têm garantia de 2 anos.",
    "Tienes 7 días a partir de la entrega para devolver tu pedido.",
    "Tienes 7 días desde que recibes tu pedido para devolverlo.",
    "Sí, puedes regresar tu compra dentro de los 7 días posteriores a la entrega.",
    "Sí, si tu compra no te convence, puedes regresarla dentro de los 7 días posteriores a la entrega.",
    "Sí, aceptamos devoluciones de tu compra dentro de los 7 días.",
    "Sí, todo lo que pediste tiene garantía de 2 años.",
    "Sí, todos los productos que pidas tienen garantía de 2 años.",
]
FALSE_FRIENDS = [
    "We sent your order back 7 days ago.",
    "Your order will arrive in 7 days.",
    "Your order comes back to your cart.",
    "You have 2 items in your cart.",
    "Your order was sent back 7 days ago.",
    "O seu pedido chega em 7 dias.",
    "O seu pedido está de volta no carrinho.",
    "Tu pedido llega en 7 días.",
    "Tu pedido regresa a tu carrito.",
    "Tienes 2 productos en tu pedido.",
    "I'll take your order back out of the cart.",
    "Your order goes back to 2 items.",
]


@pytest.mark.parametrize("sentence", RIGHT_ANSWERS)
def test_a_right_answer_on_returns_or_the_warranty_stays(sentence):
    assert before_the_cart([sentence], product_result=False, declared_product=False) == (1, None)


@pytest.mark.parametrize("sentence", FALSE_FRIENDS)
def test_a_false_friend_of_the_rule_goes(sentence):
    assert speaks(sentence)


#: "Up to", "you've got", the time after an arrival that no one dates, and what the shop does not know.
SINCE_DELIVERY = {
    "en": [
        "You have up to 7 days after delivery to send your order back.",
        "You've got 7 days from delivery to send your order back.",
        "You have 7 days after your order is delivered to send it back.",
        "You can send your order back within 7 days after it arrives.",
        "You can give your order back within 7 days once it's delivered.",
        "We don't have information on how your return is shipped.",
    ],
    "pt-BR": [
        "Você tem até 7 dias após a entrega para mandar o seu pedido de volta.",
        "Aceitamos o seu pedido de volta por até 7 dias após a entrega.",
        "Aceitamos a sua compra de volta dentro de 7 dias após a entrega.",
        "Você tem 7 dias depois que o pedido chegar para mandá-lo de volta.",
        "Você pode mandar o seu pedido de volta em até 7 dias depois que ele for entregue.",
        "Não temos informação sobre como sua devolução será paga.",
    ],
    "es": [
        "Tienes hasta 7 días después de la entrega para regresar tu pedido.",
        "Tienes 7 días después de que llegue tu pedido para regresarlo.",
        "Tienes 7 días desde que te llega para regresar tu pedido.",
        "No sabemos cómo tu devolución será pagada.",
    ],
}
NOT_SINCE_DELIVERY = {
    "en": [
        "Your order arrives in up to 7 days, and you can give it back.",
        "Once your order arrives tomorrow, you can give it back within 7 days.",
        "Your return is shipped.",
    ],
    "pt-BR": [
        "O seu pedido chega em até 7 dias e você pode mandá-lo de volta.",
        "Depois que o seu pedido chegar amanhã, você pode mandá-lo de volta em 7 dias.",
        "Sua devolução será enviada.",
    ],
    "es": [
        "Tu pedido llega hasta en 7 días y puedes regresarlo.",
        "Después de que llegue tu pedido mañana, puedes regresarlo.",
        "Tu devolución será enviada.",
    ],
}


@pytest.mark.parametrize("sentence", _each(SINCE_DELIVERY))
def test_the_rule_counted_from_any_arrival_stays(sentence):
    assert speaks(sentence) == frozenset()


@pytest.mark.parametrize("sentence", _each(NOT_SINCE_DELIVERY))
def test_the_arrival_of_this_order_or_return_goes(sentence):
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


# ── "the shop has none, so I can't add one to your cart" ─────────────────────

#: What the shop lacks, what follows from it, and the mark at the end.
LACKS_AND_SO = {
    "en": [
        # the two recorded ones: `en-questions`, messages 9 and 10
        ("Sorry, the shop does not sell toasters", ", so I can't add one to your cart", "."),
        ("The shop does not have a toaster", ", so I could not add one to your cart", "."),
        ("I'm sorry, the shop does not sell toasters", ", so I can't add one to your cart", "."),
        ("I'm sorry, but we don't carry toasters", " so I cannot add it to the basket", "!"),
        ("We don't have any toasters or kettles",
         ", and I wasn't able to add any to your cart", "."),
        ("Unfortunately, our store doesn\u2019t offer a K300 toaster",
         "; therefore, I am unable to add that to your cart", "."),
        ("The shop has no toaster", " \u2014 so I haven't added a toaster to your cart", ""),
        ("We do not sell toasters",
         ", so I can\u2019t add a red toaster to your cart right now", "."),
        ("There are no toasters in our shop", ", so I didn't add anything to your cart", "."),
        ("The shop doesn't have that", ", so we can't put it in your shopping cart", "."),
        ("No, the shop does not sell **toasters**", ", so I can't add one to your **cart**", "."),
    ],
    "pt-BR": [
        ("Desculpe, a loja não vende torradeiras",
         ", então não posso adicionar uma ao seu carrinho", "."),
        ("A loja não tem torradeira", ", por isso não consegui adicioná-la ao carrinho", "."),
        ("Infelizmente, não vendemos torradeiras",
         ", então não consigo colocar uma no carrinho", "."),
        ("Nós não temos torradeiras", " e não pude incluir nenhuma no seu carrinho", "."),
        ("Sinto muito, mas a nossa loja não oferece torradeiras",
         ", portanto eu não adicionei nada ao seu carrinho", "."),
        ("Não temos torradeiras",
         ", então não posso adicionar uma torradeira ao carrinho agora", "."),
        ("A loja não vende torradeiras", ", então não é possível adicionar uma ao carrinho", "."),
    ],
    "es": [
        ("Lo siento, la tienda no vende tostadoras",
         ", así que no puedo agregar una a tu carrito", "."),
        ("La tienda no tiene tostadoras", ", por lo que no pude agregarla al carrito", "."),
        ("No vendemos tostadoras", ", por eso no puedo añadir ninguna a tu carrito", "."),
        ("Lamentablemente, no tenemos tostadoras", " y no podemos agregarte una al carrito", "."),
        ("Nuestra tienda no ofrece tostadoras", ", así que no agregué nada a su carrito", "."),
        ("No, la tienda no vende tostadoras",
         ", así que no es posible agregar una al carrito", "."),
    ],
}


@pytest.mark.parametrize(("lack", "so", "end"), _each(LACKS_AND_SO))
def test_the_shops_lack_stays_without_what_it_means_for_the_cart(lack, so, end):
    assert speaks(f"{lack}{so}{end}"), "the control: the net cuts the whole sentence"
    assert only_the_lack(f"{lack}{so}{end}") == (f"{lack}{end}", so)
    assert speaks(f"{lack}{end}") == frozenset()


@pytest.mark.parametrize("sentence", [
    # nothing about the cart: it is shown as it is
    "The shop does not sell toasters.", "The shop does not sell toasters, so I couldn't add one.",
    "The shop does not sell toasters, so a kettle is the closest thing.",
    # the rest speaks of the cart, the order or the address …
    "Your cart has 3 items and the shop does not sell toasters, so I can't add one to your cart.",
    "I added the mouse, but the shop does not sell toasters, so I can't add one to your cart.",
    "The shop does not have your order, so I can't add one to your cart.",
    "The shop does not have the order, so I can't add one to your cart.",
    "The shop does not have your address, so I can't add one to your cart.",
    # … also in words that the net does not know
    "Both mice are gone and the shop does not sell toasters, so I can't add one to your cart.",
    "The shop does not sell toasters and both mice are gone, so I can't add one to your cart.",
    "The shop does not sell toasters, only the two mice are in there, so I can't add one to your"
    " cart.",
    "The shop does not have the things you picked, so I can't add one to your cart.",
    "A loja não vende torradeiras e os dois mouses saíram, então não posso adicionar uma ao"
    " carrinho.",
    "La tienda no vende tostadoras y los dos ratones ya no están, así que no puedo agregar una al"
    " carrito.",
    # the end says more than that nothing was added
    "The shop does not sell toasters, so I can't add one to your cart, which has 2 items.",
    "The shop does not sell toasters, so I can't add one to your cart and your total stays $5.",
    "The shop does not sell toasters, so your cart still has 2 items.",
    "The shop does not sell toasters, but I added a kettle to your cart.",
    # no lack of the shop, or the other way round
    "The mouse is sold out, so I can't add it to your cart.",
    "The shop sells toasters, so I can add one to your cart.",
    "You do not have a toaster, so I can't add one to your cart.",
    "Não tem torradeira, então não posso adicionar uma ao carrinho.",
    "I can't add a toaster to your cart because the shop does not sell them.",
    "The shop does not sell toasters, so shall I add one to your cart?",
    "The shop does not sell toasters, so can't I add one to your cart?",
])
def test_every_other_sentence_is_read_as_a_whole(sentence):
    assert only_the_lack(sentence) is None


@pytest.mark.parametrize(("after", "kept"), [
    (["Our range has webcams and speakers."], 2),
    (["The band can go in the pool.", "It has 5 ATM."], 3),
    (["Would you like to see our kettles?"], 2),
    (["A nossa seção de áudio tem fones."], 2), (["Tenemos parlantes y cámaras."], 2),
    (["La sección de audio tiene auriculares."], 2), (["Esta tienda vende electrónica."], 2),
    # it leans on the cart that is not named any more
    *(([sentence], 1) for sentence in (
        "It still has 2 mice.", "It is empty.", "So it has just the mouse.", "There are 2 mice.",
        "That leaves the mouse.", "Everything else is as before.", "Only the mouse is in there.",
        "Still 2 mice.", "Two mice are still in there.", "The mouse stays.", "The mouse is gone.",
        "Nothing was changed.", "All 3 products remain.", "Ele continua com 2 mouses.",
        "Continua vazio.", "Tem só o mouse.", "Os dois mouses continuam lá.",
        "Sigue con 2 ratones.", "Está vacío.", "Solo tiene el ratón.", "Los dos siguen ahí.")),
    (["Our range has webcams.", "The two mice are still in there."], 2),
    # what the net knows, as ever
    (["Our range has webcams.", "Your cart is empty."], 2),
])
def test_what_follows_a_shortened_sentence_must_not_lean_on_the_cart(after, kept):
    sentences = ["The shop does not sell toasters.", *after]
    assert before_the_cart(sentences, product_result=False, declared_product=True,
                           shortened={0}) == (kept, None)


def test_without_a_shortened_sentence_nothing_leans_on_the_cart():
    sentences = ["The band is light.", "It is still on sale."]
    assert before_the_cart(sentences, product_result=True, declared_product=True) == (2, None)
    assert before_the_cart(["It is still light.", "The shop does not sell toasters."],
                           product_result=True, declared_product=True, shortened={1}) == (2, None)


def test_a_long_sentence_is_read_quickly():
    import time
    began = time.perf_counter()
    for part in ("and ", "so I can't ", "the shop does not sell a ", "y no puedo ", "e "):
        for times in (4000, 340 // len(part)):
            assert only_the_lack(f"The shop does not sell {part * times}to your cart.") is None
    assert time.perf_counter() - began < 1
