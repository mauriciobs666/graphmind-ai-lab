"""The messages the shop writes itself, in the visitor's language
(`docs/plans/cyber-storefront.md` §3.5, §3.6; method note §7.2).

Pure functions. They print amounts and never compute one: every total comes from `pricing`, by
way of `services.get_cart` and `services.get_current_order`. Product names stay as the catalogue
has them, in every language.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Every fixed sentence, per language. All three have the same keys.
TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "cart": "Your cart:", "subtotal": "Subtotal", "shipping": "Shipping",
        "free": "free", "total": "Total",
        "empty": "Your cart is empty.",
        "address": "Delivery address: {address}",
        "ask_order": "Shall I place this order?",
        "ask_address": "What is your delivery address? "
                       "I will place the order once I have it.",
        "facts_cart": "cart shown", "facts_empty": "cart is empty",
        "added": "Added {quantity} × {name}",
        "removed": "Removed {quantity} × {name}",
        "removed_line": "Removed {name}",
        "cleared": "Removed all products",
        "receipt": "Order placed:",
        "each": "({price} each)",
        "to_free": "Missing for free shipping: {amount}",
        "address_next": "Delivery address for your next order: {address}",
        "no_address": "No delivery address is saved.",
        "last_order": "Your last order:",
        "status": "Status: {status}",
        "placed": "Placed", "fulfilled": "Shipped", "delivered": "Delivered",
        "cancelled": "Cancelled",
        "can_cancel": "You can cancel it on the order page.",
        "no_order": "You have no order yet.",
        "thanks": "Thank you for your order! If you need anything else, just write.",
        "checkout": "Let's complete your order.",
        "ask_add": "Shall I add {quantity} × {name} to your cart?",
        "ask_add_more": "You already have {have}. Shall I add {products} to your cart?",
        "more": "{quantity} more × {name}",
        "ask_how_many": "{name}: how many would you like?",
        "ask_how_many_each": "{names}: how many of each would you like?",
        "ask_new_address": "Which delivery address should I save?",
        "facts_receipt": "order placed, receipt shown",
        "facts_last_order": "last order shown", "facts_no_order": "no order yet",
        "facts_address_saved": "address saved", "facts_address": "address shown",
        "facts_no_address": "no address saved",
        "ask_again": "You already have {have} × {name}. Add {quantity} more?",
        "ask_which": "Do you mean {names}?",
        "ask_which_any": "Which product do you mean?",
        "or": " or ", "and": " and ",
        "fallback": "I could not answer that. Could you ask it another way?",
    },
    "pt-BR": {
        "cart": "Seu carrinho:", "subtotal": "Subtotal", "shipping": "Frete",
        "free": "grátis", "total": "Total",
        "empty": "Seu carrinho está vazio.",
        "address": "Endereço de entrega: {address}",
        "ask_order": "Posso finalizar este pedido?",
        "ask_address": "Qual é o seu endereço de entrega? "
                       "Faço o pedido assim que você me informar.",
        "facts_cart": "carrinho mostrado", "facts_empty": "carrinho vazio",
        "added": "Adicionado: {quantity} × {name}",
        "removed": "Removido: {quantity} × {name}",
        "removed_line": "Removido: {name}",
        "cleared": "Todos os produtos removidos",
        "receipt": "Pedido feito:",
        "each": "({price} cada)",
        "to_free": "Falta para o frete grátis: {amount}",
        "address_next": "Endereço de entrega do seu próximo pedido: {address}",
        "no_address": "Nenhum endereço de entrega está salvo.",
        "last_order": "Seu último pedido:",
        "status": "Situação: {status}",
        "placed": "Registrado", "fulfilled": "Enviado", "delivered": "Entregue",
        "cancelled": "Cancelado",
        "can_cancel": "Você pode cancelá-lo na página do pedido.",
        "no_order": "Você ainda não tem nenhum pedido.",
        "thanks": "Agradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.",
        "checkout": "Vamos concluir o seu pedido.",
        "ask_add": "Adiciono {quantity} × {name} ao seu carrinho?",
        "ask_add_more": "Você já tem {have}. Adiciono {products} ao seu carrinho?",
        "more": "mais {quantity} × {name}",
        "ask_how_many": "{name}: quantas unidades você quer?",
        "ask_how_many_each": "{names}: quantas unidades de cada produto você quer?",
        "ask_new_address": "Qual endereço de entrega devo salvar?",
        "facts_receipt": "pedido feito, recibo mostrado",
        "facts_last_order": "último pedido mostrado", "facts_no_order": "ainda sem pedido",
        "facts_address_saved": "endereço salvo", "facts_address": "endereço mostrado",
        "facts_no_address": "nenhum endereço salvo",
        "ask_again": "Você já tem {have} × {name}. Adiciono mais {quantity}?",
        "ask_which": "Você quer dizer {names}?",
        "ask_which_any": "De qual produto você está falando?",
        "or": " ou ", "and": " e ",
        "fallback": "Não consegui responder a isso. Pode perguntar de outro jeito?",
    },
    "es": {
        "cart": "Tu carrito:", "subtotal": "Subtotal", "shipping": "Envío",
        "free": "gratis", "total": "Total",
        "empty": "Tu carrito está vacío.",
        "address": "Dirección de entrega: {address}",
        "ask_order": "¿Confirmo este pedido?",
        "ask_address": "¿Cuál es tu dirección de entrega? "
                       "Haré el pedido en cuanto la tenga.",
        "facts_cart": "carrito mostrado", "facts_empty": "carrito vacío",
        "added": "Agregado: {quantity} × {name}",
        "removed": "Quitado: {quantity} × {name}",
        "removed_line": "Quitado: {name}",
        "cleared": "Todos los productos quitados",
        "receipt": "Pedido realizado:",
        "each": "({price} cada uno)",
        "to_free": "Falta para el envío gratis: {amount}",
        "address_next": "Dirección de entrega de tu próximo pedido: {address}",
        "no_address": "No hay ninguna dirección de entrega guardada.",
        "last_order": "Tu último pedido:",
        "status": "Estado: {status}",
        "placed": "Registrado", "fulfilled": "Enviado", "delivered": "Entregado",
        "cancelled": "Cancelado",
        "can_cancel": "Puedes cancelarlo en la página del pedido.",
        "no_order": "Todavía no tienes ningún pedido.",
        "thanks": "¡Gracias por tu pedido! Si necesitas algo más, solo escribe.",
        "checkout": "Vamos a completar tu pedido.",
        "ask_add": "¿Agrego {quantity} × {name} a tu carrito?",
        "ask_add_more": "Ya tienes {have}. ¿Agrego {products} a tu carrito?",
        "more": "{quantity} × {name} más",
        "ask_how_many": "{name}: ¿cuántas unidades quieres?",
        "ask_how_many_each": "{names}: ¿cuántas unidades quieres de cada producto?",
        "ask_new_address": "¿Qué dirección de entrega guardo?",
        "facts_receipt": "pedido realizado, recibo mostrado",
        "facts_last_order": "último pedido mostrado", "facts_no_order": "aún sin pedido",
        "facts_address_saved": "dirección guardada", "facts_address": "dirección mostrada",
        "facts_no_address": "ninguna dirección guardada",
        "ask_again": "Ya tienes {have} × {name}. ¿Agrego {quantity} más?",
        "ask_which": "¿Te refieres a {names}?",
        "ask_which_any": "¿A qué producto te refieres?",
        "or": " o ", "and": " y ",
        "fallback": "No pude responder a eso. ¿Podrías preguntarlo de otra forma?",
    },
}


def texts_of(language: str) -> dict[str, str]:
    """English for a configured locale this module has no texts for."""
    return TEXTS.get(language, TEXTS["en"])


@dataclass(frozen=True, slots=True)
class ShopReply:
    """A message of the shop: the whole visible `text`, and the two parts in which it goes
    back to the model later (`services.post_agent_answer`)."""

    text: str
    shop_facts: str
    agent_text: str


def one_line(text: str | None) -> str:
    """An address as it is printed."""
    return " ".join((text or "").split())


def money(amount: float) -> str:
    """`$1,234.56`, the one form in every language."""
    return f"${amount:,.2f}"


def cart_block(cart: dict[str, Any], language: str) -> str:
    """The cart of `services.get_cart`: one line per product, the three amounts, and what is
    missing for free shipping if the cart is charged for it."""
    from .pricing import missing_for_free_shipping  # here: this file is also loaded by path

    texts = texts_of(language)
    if not cart["items"]:
        return texts["empty"]
    missing = [texts["to_free"].format(amount=money(missing_for_free_shipping(cart["subtotal"])))
               ] if cart["shipping"] else []
    return "\n".join([texts["cart"], *_amounts(cart, cart["items"], "price", texts), *missing])


def receipt_block(order: dict[str, Any], address: str | None, language: str) -> str:
    """An order just placed, the address it goes to, and the shop's thanks."""
    texts = texts_of(language)
    return "\n".join([
        texts["receipt"], *_amounts(order, order["lines"], "unitPrice", texts),
        texts["address"].format(address=one_line(address)), texts["thanks"],
    ])


def last_order_block(order: dict[str, Any] | None, language: str) -> str:
    """The order of `services.get_current_order` with its status, or that there is none. The
    order page offers to cancel it as long as it is only placed, so the shop says so then."""
    texts = texts_of(language)
    if order is None:
        return texts["no_order"]
    status = order["status"]
    return "\n".join([
        texts["last_order"], *_amounts(order, order["lines"], "unitPrice", texts),
        texts["status"].format(status=texts[status]),
        *([texts["can_cancel"]] if status == "placed" else []),
    ])


def address_block(address: str | None, language: str) -> str:
    """The address on file, or that there is none. It speaks of the next order only: nobody
    knows from it where an order that exists goes."""
    texts, shown = texts_of(language), one_line(address)
    return texts["address_next"].format(address=shown) if shown else texts["no_address"]


def _amounts(sums: dict[str, Any], lines: list[dict[str, Any]], unit_price: str,
             texts: dict[str, str]) -> list[str]:
    """The lines of a cart or an order, then subtotal, shipping and total. `unit_price` is the
    key of a line's price for one piece, which is said for more than one."""
    return [
        *(f"- {line['quantity']} × {line['name']}: {money(line['lineTotal'])}"
          + (f" {texts['each'].format(price=money(line[unit_price]))}"
             if line["quantity"] > 1 else "")
          for line in lines),
        f"{texts['subtotal']}: {money(sums['subtotal'])}",
        f"{texts['shipping']}: {money(sums['shipping']) if sums['shipping'] else texts['free']}",
        f"{texts['total']}: {money(sums['total'])}",
    ]


def order_question(address: str | None, language: str) -> str:
    """The question that a yes orders on: whether to order, with the address. Without an
    address it asks for that, and the order follows once it is there."""
    texts, shown = texts_of(language), one_line(address)
    if not shown:
        return texts["ask_address"]
    return f"{texts['address'].format(address=shown)}\n{texts['ask_order']}"


def in_one_line(items: list[str], last: str) -> str:
    """`items` in one line, with `last` ("and", "or" of the texts) before the last one."""
    return last.join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


def add_question(products: list[dict[str, Any]], numbers: dict[str, int], cart: dict[str, Any],
                 language: str) -> str:
    """Whether to add `products`: all of them, however many, and of each as many as `numbers`
    says by its id, because a yes means what the question names. What the cart has of them
    already is said first."""
    texts = texts_of(language)
    held = {line["productId"]: line["quantity"] for line in cart["items"]}
    have = [(held[product["productId"]], product["name"]) for product in products
            if product["productId"] in held]
    if have and len(products) == 1:
        [(quantity, name)] = have
        return texts["ask_again"].format(
            have=quantity, name=name, quantity=numbers[products[0]["productId"]])
    if have:
        return texts["ask_add_more"].format(
            have=in_one_line([f"{quantity} × {name}" for quantity, name in have], texts["and"]),
            products=in_one_line([
                (texts["more"] if product["productId"] in held else "{quantity} × {name}").format(
                    quantity=numbers[product["productId"]], name=product["name"])
                for product in products], texts["and"]))
    # The sentence has the number of the first one itself.
    first, *rest = products
    return texts["ask_add"].format(
        quantity=numbers[first["productId"]],
        name=in_one_line([first["name"], *(
            f"{numbers[product['productId']]} × {product['name']}" for product in rest)],
            texts["and"]))


def how_many_question(names: list[str], language: str) -> str:
    """How many of the product, or of each of several."""
    texts = texts_of(language)
    if len(names) == 1:
        return texts["ask_how_many"].format(name=names[0])
    return texts["ask_how_many_each"].format(names=in_one_line(names, texts["and"]))


def checkout_reply(cart: dict[str, Any], address: str | None, language: str) -> ShopReply:
    """What the shop says at checkout: the cart, then its question. An empty cart is only
    said."""
    texts = texts_of(language)
    block = cart_block(cart, language)
    if not cart["items"]:
        return ShopReply(text=block, shop_facts=texts["facts_empty"], agent_text="")
    question = order_question(address, language)
    return ShopReply(
        text=f"{texts['checkout']}\n\n{block}\n\n{question}",
        shop_facts=texts["facts_cart"], agent_text=question,
    )


def shown_summary(
    cart: dict[str, Any], address: str | None, message_id: str,
) -> dict[str, Any] | None:
    """What the message `message_id` asks to confirm (`Cart.shownSummary`, plan §4), or
    `None` when the cart is empty. The address is kept as stored, not as printed."""
    if not cart["items"]:
        return None
    return {
        "messageId": message_id,
        "lines": [
            {
                "productId": line["productId"], "name": line["name"],
                "quantity": line["quantity"], "unitPrice": line["price"],
                "lineTotal": line["lineTotal"],
            }
            for line in cart["items"]
        ],
        "subtotal": cart["subtotal"], "shipping": cart["shipping"], "total": cart["total"],
        "address": address if address and address.strip() else None,
    }
