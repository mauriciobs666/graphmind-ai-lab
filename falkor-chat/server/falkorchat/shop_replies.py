"""The messages the shop writes itself, in the visitor's language
(`docs/plans/cyber-storefront.md` §3.5, §3.6; method note §7.2).

Pure functions. They print amounts and never compute one: every total comes from
`pricing.cart_totals`, by way of `services.get_cart`. Product names stay as the catalogue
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
        "facts_receipt": "Order placed: {lines}, total {total}",
        "ask_again": "You already have {have} × {name}. Add {quantity} more?",
        "ask_which": "Do you mean {names}?",
        "ask_which_any": "Which product do you mean?",
        "or": " or ",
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
        "facts_receipt": "Pedido feito: {lines}, total {total}",
        "ask_again": "Você já tem {have} × {name}. Adiciono mais {quantity}?",
        "ask_which": "Você quer dizer {names}?",
        "ask_which_any": "De qual produto você está falando?",
        "or": " ou ",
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
        "facts_receipt": "Pedido realizado: {lines}, total {total}",
        "ask_again": "Ya tienes {have} × {name}. ¿Agrego {quantity} más?",
        "ask_which": "¿Te refieres a {names}?",
        "ask_which_any": "¿A qué producto te refieres?",
        "or": " o ",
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


def money(amount: float) -> str:
    """`$1,234.56`, the one form in every language."""
    return f"${amount:,.2f}"


def cart_block(cart: dict[str, Any], language: str) -> str:
    """The cart of `services.get_cart`, one line per product, then the three amounts."""
    texts = texts_of(language)
    if not cart["items"]:
        return texts["empty"]
    shipping = money(cart["shipping"]) if cart["shipping"] else texts["free"]
    return "\n".join([
        texts["cart"],
        *(f"- {line['quantity']} × {line['name']}: {money(line['lineTotal'])}"
          for line in cart["items"]),
        f"{texts['subtotal']}: {money(cart['subtotal'])}",
        f"{texts['shipping']}: {shipping}",
        f"{texts['total']}: {money(cart['total'])}",
    ])


def checkout_reply(cart: dict[str, Any], address: str | None, language: str) -> ShopReply:
    """What the shop says at checkout: the cart, then its question. With an address it shows
    it and asks whether to order; without one it asks for it. An empty cart is only said."""
    texts = texts_of(language)
    block = cart_block(cart, language)
    if not cart["items"]:
        return ShopReply(text=block, shop_facts=texts["facts_empty"], agent_text="")
    shown = " ".join((address or "").split())
    question = (
        f"{texts['address'].format(address=shown)}\n{texts['ask_order']}"
        if shown else texts["ask_address"]
    )
    return ShopReply(
        text=f"{block}\n\n{question}", shop_facts=texts["facts_cart"], agent_text=question,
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
