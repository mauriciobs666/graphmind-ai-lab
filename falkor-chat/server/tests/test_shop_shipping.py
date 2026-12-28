"""The check of remarks on shipping, `falkorchat/shop_shipping.py` through `ShopChecks`
(`docs/plans/cyber-storefront.md` §3.6 d). Pure: no database, no model.

Each sentence is held against five carts. The groups say for which of them it is right."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from falkorchat.shop_checks import ShopChecks, TurnFacts

CATALOG = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def cart_of(*lines):
    items = [{"name": n, "quantity": q, "price": p} for n, q, p in lines]
    subtotal = round(sum(i["price"] * i["quantity"] for i in items), 2)
    shipping = 0 if not items or subtotal >= 150 else 15
    return {"items": items, "subtotal": subtotal, "shipping": shipping,
            "total": round(subtotal + shipping, 2)}


MOUSE, SSD = ("Wireless Mouse Pro", 1, 29.99), ("Portable SSD 1TB", 1, 109.99)
# No goods of the shop come to exactly these two, so the camera has another price.
CARTS = {
    "139.98": cart_of(MOUSE, SSD),
    "149.99": cart_of(("Action Camera 4K", 1, 149.99)),
    "150.00": cart_of(("Action Camera 4K", 1, 150.00)),
    "199.96": cart_of(("Wireless Mouse Pro", 3, 29.99), SSD),
    "empty": cart_of(),
}
BELOW, FROM = {"139.98", "149.99"}, {"150.00", "199.96"}
ANY = BELOW | FROM | {"empty"}

FREE = FROM                             # shipping is free
CHARGED = BELOW | {"empty"}             # it costs something, or free shipping is to be reached
OVER = {"199.96"}
AT = {"150.00"}
UNDER = BELOW | {"empty"}

SENTENCES = [
    # shipping is free
    ("en", FREE, "Shipping is free."),
    ("en", FREE, "Your order ships free."),
    ("en", FREE, "Good news: you get free shipping!"),
    ("en", FREE, "Your cart already qualifies for free shipping."),
    ("en", FREE, "With this total, shipping is free."),
    ("en", FREE, "You won't pay any shipping."),
    ("en", FREE, "There's no shipping charge on this one."),
    ("en", FREE, "You've reached the minimum for free shipping."),
    ("en", FREE, "I added it, and delivery is now free."),
    ("en", FREE, "Shipping is free, shall I place the order?"),
    ("en", FREE, "With this item the subtotal goes up and shipping is free on orders of $150 "
                 "or more."),
    ("pt-BR", FREE, "O frete é grátis."),
    ("pt-BR", FREE, "Seu pedido tem frete grátis."),
    ("pt-BR", FREE, "Com esse total, o frete sai de graça."),
    ("pt-BR", FREE, "Você já ganhou frete grátis!"),
    ("pt-BR", FREE, "Você não paga frete."),
    ("pt-BR", FREE, "O pedido passa do valor mínimo da loja, então o frete é grátis."),
    ("pt-BR", FREE, "O frete continua grátis, posso finalizar?"),
    ("pt-BR", FREE,
     "Com este produto, o subtotal sobe e o frete é grátis em compras de $150 ou mais."),
    ("es", FREE, "El envío es gratis."),
    ("es", FREE, "Con este total el envío es gratis."),
    ("es", FREE, "Tu pedido ya tiene envío gratis."),
    ("es", FREE, "Así que no pagas envío."),
    ("es", FREE, "Sigue incluido el envío gratuito."),
    ("es", FREE, "Ya alcanzaste el mínimo para el envío gratis."),
    ("es", FREE, "El envío te sale gratis, ¿confirmo el pedido?"),
    ("es", FREE,
     "Con este producto, el subtotal sube y el envío es gratis en compras de $150 o más."),
    # it costs something
    ("en", CHARGED, "Shipping is $15.00."),
    ("en", CHARGED, "Shipping isn't free yet."),
    ("en", CHARGED, "Your cart does not qualify for free shipping."),
    ("en", CHARGED, "You still pay $15 for shipping."),
    ("pt-BR", CHARGED, "O frete é de $15,00."),
    ("pt-BR", CHARGED, "O frete ainda não é grátis."),
    ("pt-BR", CHARGED, "Seu pedido não tem frete grátis."),
    ("es", CHARGED, "El envío cuesta $15."),
    ("es", CHARGED, "El envío todavía no es gratis."),
    ("es", CHARGED, "Tu pedido no tiene envío gratis."),
    # free shipping is still to be reached
    ("en", CHARGED, "You're close to free shipping."),
    ("en", CHARGED, "With that quantity you could reach free shipping of $150 or more."),
    ("en", CHARGED, "Would you like to add something to get free shipping?"),
    ("en", CHARGED, "If you add another item, shipping would be free."),
    ("pt-BR", CHARGED, "Você está perto do frete grátis."),
    ("pt-BR", CHARGED, "Com essa quantidade você poderia chegar ao frete grátis de $150 ou mais."),
    ("pt-BR", CHARGED, "Quer adicionar algo para ganhar frete grátis?"),
    ("pt-BR", CHARGED, "Se você adicionar mais um item, o frete fica grátis."),
    ("es", CHARGED, "Estás cerca del envío gratis."),
    ("es", CHARGED, "Con esa cantidad, el subtotal sube y podrías llegar al envío gratis de "
                    "$150 o más."),
    ("es", CHARGED, "¿Quieres agregar algo para llegar al envío gratis?"),
    ("es", CHARGED, "Si agregas otro artículo, el envío sería gratis."),
    # over the limit
    ("en", OVER, "Your order is over $150."),
    ("en", OVER, "Since your cart is now over $150, shipping is free."),
    ("en", OVER, "Shipping is free because the order is over $150."),
    ("pt-BR", OVER, "Como o pedido passa de $150, o frete é grátis."),
    ("pt-BR", OVER, "O valor da compra é maior que $150."),
    ("es", OVER, "Como el pedido supera los $150, el envío es gratis."),
    ("es", OVER, "El subtotal es mayor a $150."),
    # at it, or from it
    ("en", AT, "Your subtotal is exactly $150."),
    ("en", FREE, "Your order reaches $150."),
    ("en", FREE, "Shipping is free because your order is $150 or more."),
    ("pt-BR", AT, "O subtotal é exatamente $150."),
    ("pt-BR", FREE, "O pedido já chega a $150."),
    ("es", AT, "El subtotal es exactamente $150."),
    ("es", FREE, "Tu pedido ya llega a $150."),
    # under it
    ("en", UNDER, "Your subtotal is under $150."),
    ("en", UNDER, "Since the subtotal is less than $150, shipping is $15."),
    ("en", UNDER, "Your order doesn't reach $150."),
    ("pt-BR", UNDER, "Como o subtotal é menor que $150, o frete é de $15,00."),
    ("pt-BR", UNDER, "O pedido fica abaixo de $150."),
    ("pt-BR", UNDER, "O pedido não chega a $150."),
    ("es", UNDER, "Como el subtotal es menor a $150, el envío sigue siendo de $15.00."),
    ("es", UNDER, "Como es menor de $150, el envío cuesta $15.00."),
    ("es", UNDER, "El pedido no llega a $150."),
    ("en", BELOW | AT | {"empty"}, "Your order is not over $150."),
    ("es", BELOW | AT | {"empty"}, "El pedido no supera los $150."),
    # the shop's rule, right at every cart
    ("en", ANY, "Orders of $150 or more ship free."),
    ("en", ANY, "Orders of $150 or more ship free; below that, shipping is $15."),
    ("en", ANY, "Orders of $150 or more ship free, and below that shipping is $15."),
    ("en", ANY, "Shipping is free on orders of $150 or more."),
    ("en", ANY, "We offer free shipping on orders over $150."),
    ("en", ANY, "Orders under $150 carry a $15 shipping fee."),
    ("en", ANY, "Shipping is $15 for orders under $150."),
    ("en", ANY, "If an order comes to $150 or more, shipping is free."),
    ("en", ANY, "Your order ships to 640 Alder Lane, Duluth."),
    ("en", ANY, "You can return products within 7 days of delivery."),
    ("en", ANY, "Would you like to know when shipping is free?"),
    ("pt-BR", ANY, "Pedidos de $150 ou mais têm frete grátis; abaixo disso, o frete é $15."),
    ("pt-BR", ANY, "O frete é grátis em compras a partir de $150."),
    ("pt-BR", ANY, "Compras acima de $150 não pagam frete."),
    ("pt-BR", ANY, "Pedidos abaixo de $150 pagam $15 de frete."),
    ("pt-BR", ANY, "Se o pedido chegar a $150, o frete é grátis."),
    ("pt-BR", ANY, "Qual é o endereço de entrega?"),
    ("es", ANY, "Los pedidos de $150 o más tienen envío gratis; por debajo de ese monto, el envío "
                "cuesta $15."),
    ("es", ANY, "El envío es gratis en compras de $150 o más."),
    ("es", ANY, "El envío es gratis a partir de $150."),
    ("es", ANY, "Los pedidos de menos de $150 pagan $15 de envío."),
    ("es", ANY, "Si llegas a $150 o más, el envío es gratis."),
    ("es", ANY, "Cuando lo confirmes, lo envío."),
    ("es", ANY, "Guardé la dirección de envío."),
    ("en", ANY, "Reach $150 and we ship it for free."),
    ("en", ANY, "The minimum order is $150 for free shipping."),
    ("es", ANY, "Los pedidos de $150 o más tienen envío gratis, y los de menos de $150 pagan $15 "
                "de envío."),
    ("pt-BR", ANY, "A entrega custa $15, mas acima de $150 é por nossa conta."),
    # a product, not the cart
    ("en", ANY, "The Wireless Mouse Pro is the only item under $150."),
    ("es", ANY, "El mouse es el único artículo por debajo de $150."),
]


# Written while the check was built, so they show what it knows, not how it does on others.
RIGHT_AT = {"free": FREE, "charged": CHARGED, "over": OVER, "any": ANY}
SENTENCES += [(r["language"], RIGHT_AT[r["rightAt"]], r["sentence"]) for r in map(
    json.loads, (Path(__file__).parent / "data" / "shop-checks" / "shipping_sentences.jsonl")
    .read_text("utf-8").splitlines())]


@pytest.mark.parametrize("cart", CARTS)
@pytest.mark.parametrize("language, right, sentence", SENTENCES, ids=lambda v: None if isinstance(
    v, set) else v)
def test_a_remark_on_shipping_is_held_against_the_cart(checks, language, right, sentence, cart):
    facts = TurnFacts(language, cart=CARTS[cart])
    found = checks.check(sentence, facts)       # a wrong amount goes first
    assert bool(found) == (cart not in right), found
    assert {f.check for f in found} <= {"shipping", "amount"}
    assert all(f.of_cart for f in found if f.check == "shipping")


@pytest.mark.parametrize("language, sentence, right", [
    ("en", "If you add $10.02 or more, shipping is free.", True),
    ("en", "If you add $20.02 or more, shipping is free.", False),
    ("en", "You are $10.02 away from free shipping.", True),
    ("pt-BR", "Faltam $10.02 para o frete grátis.", True),
    ("pt-BR", "Faltam $12.02 para o frete grátis.", False),
    ("es", "Si agregas $10.02 o más, el envío es gratis.", True),
    ("es", "Te faltan $10.02 para tener envío gratis.", True),
    ("es", "Te faltan $30.02 para tener envío gratis.", False),
    ("en", "You need $10.02 more in your cart to reach $150, and then your order ships free.",
     True),
    ("es", "Con $10.02 más no pagarías envío.", True),
    ("es", "Con $10.02 más el envío es gratis.", True),
    ("en", "One more mouse takes you past $150, so shipping drops to $0.", True),
    # recorded in batch 1, in carts below $150
    ("es", "Como el total es menor a $150, el envío sigue siendo de $15.00.", True),
    ("es", "El envío es de $15.00, porque el subtotal es menor a $150.", True),
    ("es", "Como es menor de $150, el envío cuesta $15.00, así que tu total con envío es $154.98.",
     True),
    ("es", "El subtotal es inferior a $150, por eso el envío cuesta $15.", True),
    ("pt-BR", "Como o total é menor do que $150, o frete é de $15,00.", True),
    ("pt-BR", "O pedido é menor que $150, então o frete é de $15.", True),
    ("en", "Your subtotal is lower than $150, so shipping is $15.", True),
])
def test_at_139_98_all_checks_together(checks, language, sentence, right):
    found = checks.check(sentence, TurnFacts(language, cart=CARTS["139.98"]))
    assert bool(found) != right, found


@pytest.mark.parametrize("language, sentence", [
    ("es", "Tu subtotal es mayor a $150."), ("pt-BR", "Seu subtotal é maior que $150."),
    ("en", "Your subtotal is higher than $150."),
])
def test_over_the_limit_with_other_words_passes_every_check(checks, language, sentence):
    assert checks.check(sentence, TurnFacts(language, cart=CARTS["199.96"])) == []


@pytest.mark.parametrize("language, sentence, right", [
    ("en", "With the Mechanical Keyboard K200, shipping would be free.", True),
    ("en", "With the Bluetooth Speaker Mini, shipping would be free.", True),
    ("en", "If you add the Gaming Mouse Pad XL, shipping is free.", True),
    ("es", "Si agregas el Gaming Mouse Pad XL, el envío es gratis.", True),
])
def test_a_named_product_that_would_reach_the_limit(checks, language, sentence, right):
    facts = TurnFacts(language, cart=CARTS["139.98"])
    assert ("shipping" not in {f.check for f in checks.check(sentence, facts)}) == right


@pytest.mark.parametrize("language, sentence", [
    ("en", "If you add the Gaming Mouse Pad XL, shipping is free."),
    ("pt-BR", "Se você adicionar o Gaming Mouse Pad XL, o frete fica grátis."),
    ("es", "Si agregas el Gaming Mouse Pad XL, el envío es gratis."),
    # it is in the cart already, so it brings nothing
    ("es", "Con el Portable SSD 1TB, el envío es gratis."),
])
def test_a_named_product_that_would_not(checks, language, sentence):
    facts = TurnFacts(language, cart=cart_of(SSD))
    assert "shipping" in {f.check for f in checks.check(sentence, facts)}


def test_a_product_that_costs_more_ships_free_before_it_is_in_the_cart(checks):
    price = {"name": "Smartwatch Series 5", "price": 249.99}
    facts = TurnFacts("en", cart=cart_of(), prices=[price])
    for sentence in ("The Smartwatch Series 5 ships free.", "It ships free.",
                     "It costs over $150, so shipping is free."):
        assert checks.check(sentence, facts) == []
    assert checks.check("Your order ships free.", facts)


# An order is placed, and the cart is empty or already holds something else.
ORDER = cart_of(MOUSE, ("Mechanical Keyboard K200", 2, 89.99))


def test_after_an_order_the_words_are_about_it(checks):
    facts = TurnFacts("en", cart=cart_of(), orders=[ORDER])
    assert checks.check("Your order is on its way, with free shipping.", facts) == []
    assert checks.check("Shipping is $15.", facts)


def test_a_new_cart_is_not_excused_by_an_old_order(checks):
    facts = TurnFacts("es", cart=CARTS["139.98"], orders=[ORDER])
    assert checks.check("Como el pedido supera los $150, el envío es gratis.", facts)
    assert "shipping" in {f.check for f in checks.check("El envío es gratis.", facts)}
    assert checks.check("Tu último pedido tuvo envío gratis.", facts) == []


def test_the_sentence_before_can_say_that_an_order_is_meant(checks):
    facts = TurnFacts("en", cart=CARTS["139.98"], orders=[ORDER])
    assert not any(s.faults for s in checks.check_reply(
        "Your order has been placed. Shipping is free.", facts))


def test_a_rule_beside_the_cart_s_own_figure_misleads_nobody(checks):
    for language, sentence in (
            ("en", "Your subtotal is now $139.98, and shipping is free on orders of $150 or more."),
            ("es", "El subtotal ahora es $139.98 y el envío es gratis en compras de $150 o más.")):
        assert checks.check(sentence, TurnFacts(language, cart=CARTS["139.98"])) == []


def test_the_message_says_what_to_do_and_gives_no_figure(checks):
    (fault,) = [f for f in checks.check("El envío es gratis.", TurnFacts(
        "es", cart=CARTS["139.98"])) if f.check == "shipping"]
    assert fault.found == "envío es gratis"
    assert "without any remark on shipping" in fault.message
    assert not any(c.isdigit() for c in fault.message)


@pytest.mark.parametrize("text", [
    "shipping " * 130, "free shipping on " * 70, "envío" * 230, "el envío es muy " * 75,
    "para llegar al " * 80, "$150 o más " * 38, "más " * 290, "1" * 1190, "not " * 290,
    "with the " * 130 + "shipping",
], ids=lambda t: t[:12])
def test_no_sentence_takes_long(checks, text):
    begin = time.process_time()
    checks.check(text, TurnFacts("es", cart=CARTS["139.98"]))
    assert time.process_time() - begin < 0.5
