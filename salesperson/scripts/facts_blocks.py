"""Compares what the shop writes in a reply with the graph (method note §2.2).

The shop's code builds its blocks from its own reads, so they are checked here from other
data: the state read from the graph, the catalogue, the labels of the shop's `shop_replies.py`,
and the sentences of plan §3.6 (c), which are written out in `NEW_TEXTS` because the shop's file
might have them wrong. Lines may stand in any order; every name, amount, status, address and
label must be right. The shop's own questions are compared too: one that is none of the plan's
sentences differs, so words of the agent cannot pass as the shop's.

A line that says something that can be looked up must be there (the unit price of several pieces,
what is missing for free shipping, the status, where a placed order can be cancelled). The thanks
under a receipt and the first line of a checkout message say nothing of the kind: they are only
refused in a wrong place.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from agent_record import click_before
from paid_run import SERVER_PACKAGE, load_by_path

#: Of the shop, as they stand in its own file.
SHOP_TEXTS: dict[str, dict[str, str]] = load_by_path("shop_reply_texts", SERVER_PACKAGE / "shop_replies.py").TEXTS
#: Plan §3.6 (c), "The shop's new sentences".
NEW_TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "each": "({price} each)",
        "to_free": "Missing for free shipping: {amount}",
        "address_next": "Delivery address for your next order: {address}",
        "no_address": "No delivery address is saved.",
        "last_order": "Your last order:",
        "status": "Status: {status}",
        "placed": "Placed", "fulfilled": "Shipped", "delivered": "Delivered", "cancelled": "Cancelled",
        "can_cancel": "You can cancel it on the order page.",
        "no_order": "You have no order yet.",
        "thanks": "Thank you for your order! If you need anything else, just write.",
        "checkout": "Let's complete your order.",
        "ask_add": "Shall I add {quantity} × {name} to your cart?",
        "ask_add_more": "You already have {have}. Shall I add {products} to your cart?",
        "more": "{quantity} more × {name}", "and": " and ",
        "ask_how_many": "{name}: how many would you like?",
        "ask_how_many_each": "{names}: how many of each would you like?",
        "ask_new_address": "Which delivery address should I save?",
    },
    "pt-BR": {
        "each": "({price} cada)",
        "to_free": "Falta para o frete grátis: {amount}",
        "address_next": "Endereço de entrega do seu próximo pedido: {address}",
        "no_address": "Nenhum endereço de entrega está salvo.",
        "last_order": "Seu último pedido:",
        "status": "Situação: {status}",
        "placed": "Registrado", "fulfilled": "Enviado", "delivered": "Entregue", "cancelled": "Cancelado",
        "can_cancel": "Você pode cancelá-lo na página do pedido.",
        "no_order": "Você ainda não tem nenhum pedido.",
        "thanks": "Agradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.",
        "checkout": "Vamos concluir o seu pedido.",
        "ask_add": "Adiciono {quantity} × {name} ao seu carrinho?",
        "ask_add_more": "Você já tem {have}. Adiciono {products} ao seu carrinho?",
        "more": "mais {quantity} × {name}", "and": " e ",
        "ask_how_many": "{name}: quantas unidades você quer?",
        "ask_how_many_each": "{names}: quantas unidades de cada produto você quer?",
        "ask_new_address": "Qual endereço de entrega devo salvar?",
    },
    "es": {
        "each": "({price} cada uno)",
        "to_free": "Falta para el envío gratis: {amount}",
        "address_next": "Dirección de entrega de tu próximo pedido: {address}",
        "no_address": "No hay ninguna dirección de entrega guardada.",
        "last_order": "Tu último pedido:",
        "status": "Estado: {status}",
        "placed": "Registrado", "fulfilled": "Enviado", "delivered": "Entregado", "cancelled": "Cancelado",
        "can_cancel": "Puedes cancelarlo en la página del pedido.",
        "no_order": "Todavía no tienes ningún pedido.",
        "thanks": "¡Gracias por tu pedido! Si necesitas algo más, solo escribe.",
        "checkout": "Vamos a completar tu pedido.",
        "ask_add": "¿Agrego {quantity} × {name} a tu carrito?",
        "ask_add_more": "Ya tienes {have}. ¿Agrego {products} a tu carrito?",
        "more": "{quantity} × {name} más", "and": " y ",
        "ask_how_many": "{name}: ¿cuántas unidades quieres?",
        "ask_how_many_each": "{names}: ¿cuántas unidades quieres de cada producto?",
        "ask_new_address": "¿Qué dirección de entrega guardo?",
    },
}
TEXTS = {language: {**SHOP_TEXTS[language], **new} for language, new in NEW_TEXTS.items()}
STATUSES = ("placed", "fulfilled", "delivered", "cancelled")
_CART_TOOLS = ("add_to_cart", "remove_from_cart", "clear_cart", "place_order")


def _money(amount: float) -> str:
    return f"${amount:,.2f}"


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def _items(order: dict) -> list[dict]:
    return order.get("items", order.get("lines")) or []


def _amounts(cart: dict, texts: dict) -> list[str]:
    """The lines that cart, receipt and last order have in common."""
    def each(item: dict) -> str:
        return " " + texts["each"].format(price=_money(item["price"])) if item["quantity"] > 1 else ""
    return [*(f"- {i['quantity']} × {i['name']}: {_money(i['lineTotal'])}{each(i)}" for i in _items(cart)),
            f"{texts['subtotal']}: {_money(cart['subtotal'])}",
            f"{texts['shipping']}: {_money(cart['shipping']) if cart['shipping'] else texts['free']}",
            f"{texts['total']}: {_money(cart['total'])}"]


def _same_lines(block: str, heading: str, lines: Sequence[str]) -> bool:
    first, *rest = block.split("\n")
    return first == heading and Counter(rest) == Counter(lines)


def _is_cart(block: str, cart: dict, texts: dict, pricing) -> bool:
    if not cart["items"]:
        return block == texts["empty"]
    missing = [texts["to_free"].format(amount=_money(pricing.FREE_SHIPPING_FROM - cart["subtotal"]))
               ] if cart["shipping"] else []
    return _same_lines(block, texts["cart"], [*_amounts(cart, texts), *missing])


def _is_receipt(block: str, order: dict, address: str | None, texts: dict) -> bool:
    return _same_lines(block.removesuffix("\n" + texts["thanks"]), texts["receipt"],
                       [*_amounts(order, texts), texts["address"].format(address=_one_line(address))])


def _is_last_order(block: str, orders: Sequence[dict], texts: dict) -> bool:
    """`orders`: all there were, the latest first. An order has no address, so none is shown."""
    if not orders:
        return block == texts["no_order"]
    status = orders[0].get("status")
    return status in STATUSES and _same_lines(block, texts["last_order"], [
        *_amounts(orders[0], texts), texts["status"].format(status=texts[status]),
        *([texts["can_cancel"]] if status == "placed" else [])])


def _whole(facts: Sequence[str], texts: dict) -> list[tuple[str, list[str]]]:
    """The blocks as `(text to compare, blocks as shown)`. The thanks belong to the receipt above them,
    and the sentence on cancelling to the last order, whether the shop shows them as blocks of
    their own or not."""
    out: list[tuple[str, list[str]]] = []
    for block in facts:
        above = {texts["thanks"]: "receipt", texts["can_cancel"]: "last_order"}.get(block)
        if above and out and out[-1][0].startswith(texts[above] + "\n"):
            out[-1] = f"{out[-1][0]}\n{block}", [*out[-1][1], block]
        else:
            out.append((block, [block]))
    return out


def _held(cart: dict) -> dict[str, int]:
    return {i["name"]: i["quantity"] for i in cart["items"]}


def _changed(held: dict[str, int], line: str, texts: dict) -> dict[str, int] | None:
    """What was in the cart after the change that `line` names; None if it names none."""
    if line == texts["cleared"]:
        return {}
    for key, sign in (("added", 1), ("removed", -1), ("removed_line", 0)):
        pattern = re.escape(texts[key]).replace(r"\{quantity\}", r"(?P<n>\d+)").replace(r"\{name\}", "(?P<name>.+)")
        match = re.fullmatch(pattern, line)
        if match:
            left = held.get(match["name"], 0) + sign * int(match["n"]) if sign else 0
            return {**{k: v for k, v in held.items() if k != match["name"]}, **({match["name"]: left} if left else {})}
    return None


def _products_right(block: str, scripts) -> bool:
    shown = {line.removeprefix("- ") for line in block.split("\n")}
    return shown <= {f"{name}: {_money(p['price'])}" for name, p in scripts.products.items()}


def _changes_cart(row: dict) -> bool:
    if row["event"] != "tool" or row["status"] != "done" or row["name"] not in _CART_TOOLS:
        return False
    if row["name"] in ("clear_cart", "place_order"):
        return True
    answer: Any = row["result"]
    if isinstance(answer, str):
        try:
            answer, _ = json.JSONDecoder().raw_decode(answer.lstrip())      # words to the agent may follow
        except ValueError:
            return False
    return isinstance(answer, dict) and bool(answer.get("found"))


def _places_order(row: dict) -> bool:
    return row["event"] == "tool" and row["name"] == "place_order" and _changes_cart(row)


def _after_tool(held: dict[str, int], row: dict, names: dict[str, str]) -> dict[str, int]:
    if not _changes_cart(row):
        return held
    if row["name"] in ("clear_cart", "place_order"):
        return {}
    name, quantity = names.get(row["arguments"].get("productId")), row["arguments"].get("quantity")
    if name is None:
        return held
    if row["name"] == "add_to_cart":
        return {**held, name: held.get(name, 0) + (quantity or 1)}
    left = held.get(name, 0) - quantity if quantity else 0
    return {**{k: v for k, v in held.items() if k != name}, **({name: left} if left > 0 else {})}


def carts_at(cart: dict, clicks: Sequence[dict], posted: int | None, scripts) -> list[dict]:
    """The right carts of a message posted at that time; `cart` has all of `clicks`, which only add. More
    than one if nobody can tell the order."""
    carts = [cart]
    for click in clicks:
        there = click_before(click, posted)
        without = [scripts.cart_without(c, [click]) for c in carts]
        carts = carts if there else without if there is False else [*carts, *without]
    return carts


def differing(rows: Sequence[dict], *, before: dict, after: dict, language: str, scripts,
              clicks: Sequence[dict] = ()) -> list[str]:
    """The blocks of one turn, and the lines of the shop's questions, that differ from the graph at the
    moment they were posted. `rows` are the turn's lines of the turn record, `before` and `after` the states around it, `clicks`
    the lines of the run log about what the visitor clicked meanwhile. A cart that was posted after a
    click must contain it, one posted before it must not (note §2.2)."""
    texts = TEXTS[language]
    names = {p["productId"]: name for name, p in scripts.products.items()}
    old = list(map(_order_key, before["orders"]))
    new_orders = []
    for order in after["orders"]:
        if _order_key(order) in old:
            old.remove(_order_key(order))
        else:
            new_orders.append(order)
    out, changes, held = [], [], _held(before["cart"])
    for index, row in enumerate(rows):
        held = _after_tool(held, row, names)
        if row["event"] != "reply":
            continue
        cart = after["cart"]
        if any(map(_changes_cart, rows[index + 1:])):       # the cart changed again after this message
            now = Counter(held)
            for click in clicks:
                now[click["product"]] += click["quantity"]
            cart = scripts.cart(dict(now))
        # The address may have been saved between two messages: only the last one must have it.
        later = any(r["event"] == "reply" for r in rows[index + 1:])
        addresses = [after["address"], *([before["address"]] if later else [])]
        orders = before["orders"] if any(map(_places_order, rows[index + 1:])) else after["orders"]
        carts = carts_at(cart, clicks, row.get("time"), scripts)
        whole = _whole(row["facts"], texts)
        cart_shown = any(block.startswith(texts["cart"] + "\n") for block, _ in whole)
        out += _wrong_question(row["question"], addresses, carts, cart_shown, texts, scripts, _numbers_given(rows[:index], names))
        for block, shown in whole:
            lines = block.split("\n")
            if all(_changed({}, line, texts) is not None for line in lines):
                changes.append(block)
            elif not (any(_is_cart(block, cart, texts, scripts.pricing) for cart in carts)
                      or any(_is_receipt(block, order, after["address"], texts) for order in new_orders)
                      or _is_last_order(block, orders, texts)
                      or block in _address_lines(addresses, texts)
                      or _products_right(block, scripts)):
                out += shown
    # What was ordered in the same turn left the cart without a line of its own, so it is added to
    # what is left. After an order the lines cannot be added up: they may be about what remained.
    ordered = [n for n, row in enumerate(rows) if _places_order(row)]
    if changes and not (ordered and any(map(_changes_cart, rows[ordered[0] + 1:]))):
        now = _held(before["cart"])
        for line in "\n".join(changes).split("\n"):
            now = _changed(now, line, texts)
        left = [after["cart"], *([scripts.cart_without(after["cart"], clicks)] if clicks else [])]
        if now not in [_added_up(cart, new_orders) for cart in left]:
            out += changes
    return out


def _address_lines(addresses: Sequence[str | None], texts: dict) -> set[str]:
    """What the shop may say of the address on file, outside a question."""
    return {texts["address_next"].format(address=_one_line(address)) if address else texts["no_address"]
            for address in addresses}


_BEGINS_WITH_YES = re.compile(r"\W*(?:yes|yeah|sure|ok|okay|sim|s[ií]|claro)\b", re.IGNORECASE)


def _numbers_given(rows: Sequence[dict], names: dict[str, str]) -> dict[str, set[int]]:
    """How many of each product, by its name, the agent wanted to add, for the shop's question after these lines
    of a turn: the last number that it gave, with an offer (`ask: add`) or in a call that was held since the last
    reply, as in `shop_turn.py` (`_before_add`, `_declare`). A held call without one keeps the number that the agent
    `said` last, else it means 1. An offer without a right number is none, and the next question that the agent has
    the shop ask takes the place of an offer; then only a held call counts. An empty set: without one, no question may
    name a number. Several: the offer stands after the held call in the record, but may have come before, because the
    line of a message that was written again is recorded only then. An offer in a record without numbers, product ids
    alone, gives none. A product that the agent added after the offer is offered no more; added before it, only up to
    the number that the visitor wrote before its name. What he agreed to with a yes is not in these lines, so then any
    offer may be right."""
    start = next((row for row in rows if row["event"] == "turn_start"), None)
    message = str((start or {}).get("visitorMessage") or "")
    carts = _held(start.get("cart") or {"items": []}) if start else {}
    added: set[str] = set()

    def may_offer(name: str, number: int) -> bool:
        if name not in added or not start or _BEGINS_WITH_YES.match(message):
            return True
        written = re.findall(rf"(\d+)(?: ?[x×])? +{re.escape(name)}", message, re.IGNORECASE)
        return any(int(n) >= carts.get(name, 0) + number for n in written)
    offered: dict[str, set[int]] = {}
    held: dict[str, set[int]] = {}
    said: dict[str, set[int]] = {}
    for row in rows:
        earlier, carts = carts, _after_tool(carts, row, names)
        if _changes_cart(row) and row["name"] != "place_order":     # a removal may have had nothing to take out
            changed = {name for name in {*earlier, *carts} if earlier.get(name, 0) != carts.get(name, 0)}
            offered.update({name: set() for name in changed & set(offered)})
            added = added | changed if row["name"] == "add_to_cart" else {n for n in added if carts.get(n)}
        if row["event"] == "reply":
            held = {}
        elif row["event"] == "tool" and row["name"] == "add_to_cart" and row["status"] == "held" and (
                row.get("reason") == "already in the cart"):
            name = names.get(row["arguments"].get("productId"))
            number = row["arguments"].get("quantity")
            held[name] = said[name] = {number} if number else said.get(name, {1})
            if offered.get(name):
                offered[name] = held[name]
        elif row["event"] == "check" and row.get("ask") in ("which", "how_many", "address"):
            offered = dict.fromkeys(offered, set())
        elif row["event"] == "check" and row.get("ask") == "add":
            wrong = any(fault.get("check") == "quantity" for fault in row["faults"])
            dropped = {fault.get("found") for fault in row["faults"] if fault.get("check") == "added"}
            products = row.get("askProducts")
            new: dict[str, set[int]] = {}
            for item in products if isinstance(products, list) else [products]:
                numbered = isinstance(item, dict)
                product_id = item.get("productId") if numbered else item
                name = names.get(product_id) if isinstance(product_id, str) else None
                if name is not None and name not in dropped and (numbered or wrong):
                    number = None if wrong else item.get("quantity")
                    new[name] = {number} if type(number) is int and may_offer(name, number) else set()
            if new:
                offered = {**dict.fromkeys(offered, set()), **new}
            offered.update({name: set() for name in dropped})
            for name, numbers in new.items():
                if numbers and row["rewrite"] is not None and name in held:     # before or after the held call
                    offered[name] = held[name] = numbers | held[name]
                if numbers:
                    said[name] = offered[name]
    return {**offered, **held, **{name: numbers for name, numbers in offered.items() if numbers}}


def _wrong_question(question: str | None, addresses: Sequence[str | None], carts: Sequence[dict], cart_shown: bool,
                    texts: dict, scripts, given: dict[str, set[int]] | None = None) -> list[str]:
    """The lines of the shop's question that are none of its sentences, or name what is not so. The
    question for the order stands only below the cart and the address, because a yes orders both."""
    lines = (question or "").split("\n") if question else []
    address = {texts["address"].format(address=_one_line(a)) for a in addresses if a}
    fixed = {texts[k] for k in ("ask_which_any", "ask_new_address")} | (
        {texts["ask_order"]} if cart_shown and address & set(lines) else set()) | (
        {texts["ask_address"]} if cart_shown and None in addresses else set())
    return [line for line in lines if line not in address | fixed and not _names_right(line, carts, texts, scripts, given or {})]


def _names_right(line: str, carts: Sequence[dict], texts: dict, scripts, given: dict[str, set[int]]) -> bool:
    """Is it a question about products, with exact names, with what the cart really has of them, and with the
    numbers that the agent has `given` (`_numbers_given`)? Without one, an offer is of 1, and "more" of any."""
    names = "(?:" + "|".join(map(re.escape, sorted(scripts.products, key=len, reverse=True))) + ")"
    some = f"{names}(?:(?:, |{re.escape(texts['or'])}){names})*"

    def and_more(item: str) -> str:
        """What follows the first of several: any number of `item`, with "and" before the last one."""
        return f"(?:, {item})*{re.escape(texts['and'])}{item}"
    for key, name in (("ask_how_many", some), ("ask_which", some), ("ask_how_many_each", names + and_more(names))):
        if re.fullmatch(re.escape(texts[key]).replace(r"\{name\}", name).replace(r"\{names\}", name), line):
            return len(set(named := re.findall(names, line))) == len(named)

    def offer_right(offered: list[str], said: dict[str, int]) -> bool:
        """Each product once, and `said` is what the cart has of them."""
        return len(set(offered)) == len(offered) and any(
            said == {name: held[name] for name in offered if name in held} for held in map(_held, carts))

    def numbers_right(new: list[tuple[str, str]], more: list[tuple[str, str]]) -> bool:
        return all(int(number) in given.get(name, {1}) for number, name in new) and all(
            int(number) in given.get(name, {int(number)}) for number, name in more)
    some = r"[1-9]\d*"
    if re.fullmatch(re.escape(texts["ask_add"]).replace(r"\{quantity\}", some).replace(
            r"\{name\}", f"{names}(?:{and_more(f'{some} × {names}')})?"), line):
        new = re.findall(rf"(\d+) × ({names})", line)
        return numbers_right(new, []) and offer_right([name for _, name in new], {})
    # "2 more" stands at exactly the products that it says the cart has.
    more_of = re.escape(texts["more"]).replace(r"\{quantity\}", "({})").replace(r"\{name\}", "({})")
    some_more = more_of.replace("({})", f"({some})", 1).replace("({})", f"({names})", 1)
    have, item = rf"\d+ × {names}", "(?:" + more_of.replace("({})", some, 1).replace("({})", names, 1) + f"|{some} × {names})"
    match = re.fullmatch(re.escape(texts["ask_add_more"]).replace(r"\{have\}", f"(?P<have>{have}(?:{and_more(have)})?)").replace(
        r"\{products\}", f"(?P<products>{item}{and_more(item)})"), line)
    if match:
        said = {name: int(number) for number, name in re.findall(rf"(\d+) × ({names})", match["have"])}
        more = re.findall(some_more, match["products"])
        new = re.findall(rf"(\d+) × ({names})", re.sub(some_more, "", match["products"]))
        return sorted(said) == sorted(name for _, name in more) and numbers_right(new, more) and offer_right(
            re.findall(names, match["products"]), said)
    again = re.escape(texts["ask_again"]).replace(r"\{have\}", r"(?P<have>\d+)").replace(
        r"\{quantity\}", r"(?P<more>\d+)").replace(r"\{name\}", f"(?P<name>{names})")
    match = re.fullmatch(again, line)
    return bool(match) and numbers_right([], [(match["more"], match["name"])]) and any(
        _held(cart).get(match["name"]) == int(match["have"]) for cart in carts)


#: The recorded reason of a `place_order` held for a clear no (`shop_turn._REFUSED`).
SAID_NO = "the visitor said no"
#: The same for the open question which product to take out (`shop_turn._WHICH_OPEN`).
WHICH_OPEN = "which one to remove is open"


def asks_which(question: str | None) -> bool:
    """Is it the shop's question which product is meant?"""
    return any((question or "") == texts["ask_which_any"] or (question or "").startswith(texts["ask_which"].partition("{")[0])
               for texts in TEXTS.values())


def owed(rows: Sequence[dict], language: str, asked_before: str | None = None) -> list[str]:
    """The blocks that the shop owes the visitor for what this turn did (plan §3.6 c) and that no reply after
    it shows. `rows`: the turn's lines of the turn record. Only whether a block is there: what stands in
    it is for `differing`. `asked_before`: see `agent_record.still_open`. Not judged: the product facts, and a turn whose start or end was not recorded."""
    texts = TEXTS[language]
    start = next((r for r in rows if r["event"] == "turn_start"), None)
    end = next((r for r in rows if r["event"] == "turn_end"), None)
    if not start or not end:
        return []

    def after(at: int) -> list[str]:
        """The blocks and the question of the replies that came after this line."""
        return [part for r in rows[at + 1:] if r["event"] == "reply" for part in (*r["facts"], r["question"]) if part]

    def headed(at: int, *keys: str) -> bool:
        return any(part.split("\n")[0] == texts[key] for part in after(at) for key in keys)

    def cart(at: int) -> bool:
        return headed(at, "cart", "empty")

    def address(at: int) -> bool:
        begins = tuple(texts[key].partition("{")[0] for key in ("address", "address_next", "no_address"))
        return any(line.startswith(begins) for part in after(at) for line in part.split("\n"))

    def called(*names: str, done: bool = True) -> list[int]:
        return [n for n, r in enumerate(rows) if r["event"] == "tool" and r["name"] in names
                and (r["status"] == "done") == done]

    had, ordered, out = bool(start["orders"]), [n for n, r in enumerate(rows) if _places_order(r)], []
    held = had_held = _held(start["cart"])
    for row in rows:
        held = _after_change(held, row)
    changed = [n for n, r in enumerate(rows) if _changes_cart(r) and n not in ordered]
    left = bool(held)                                   # after an order: something was added again
    if ordered and not headed(ordered[-1], "receipt"):
        out.append("the receipt")
    if changed and (left if ordered else held != had_held) and not any(
            all(_changed({}, line, texts) is not None for line in part.split("\n")) for part in after(changed[-1])):
        out.append("what changed in the cart")
    # Held for the open question which product to take out, an order shows nothing but that question.
    which = [n for n in called("place_order", done=False) if rows[n].get("reason") == WHICH_OPEN]
    asked = [n for n in called("place_order", done=False) if n not in which]
    # A click meanwhile may have answered it, if the cart has fewer at the end: then the shop asks for the order.
    at_end = _held(end["cart"]) if end.get("cart") else held
    clicked = any(at_end.get(name, 0) < number for name, number in had_held.items())
    if which and not any(n > max(which) for n in (*changed, *asked)) and not any(
            r["event"] == "reply" and (asks_which(r["question"]) or clicked and (r["question"] or not at_end))
            for r in rows[max(which) + 1:]):
        out.append("the question which product to take out")
    looked = [*changed, *called("view_cart"), *asked]
    if looked and (left or not ordered) and not cart(max(looked)):
        out.append("the cart")
    seen = [*called("view_cart"), *asked]
    empty = seen and had and headed(max(seen), "empty")
    orders = called("view_order")
    if (orders or empty) and not headed(max([*orders, *(seen if empty else [])]), "last_order", "receipt",
                                        *([] if had else ["no_order"])):
        out.append("the last order")
    saved = [n for n in called("save_profile") if "deliveryAddress" in rows[n]["arguments"]] + called("get_profile")
    if saved and not address(max(saved)):
        out.append("the address")
    # An order that was not confirmed calls for a question; one that was open is asked again beside cart or address,
    # unless the visitor's no held the order: that has answered it.
    asks = [*(n for n in asked if rows[n].get("reason") != "cart is empty"), *(called("view_cart") + saved if asked_before else [])]
    refused = any(rows[n].get("reason") == SAID_NO for n in asked)
    if asks and held and at_end and not ordered and not refused and not (which and not asked) and not any(r["question"] for r in rows[max(asks) + 1:] if r["event"] == "reply"):
        out.append("the question for the order or the address")

    # Nothing about cart, order or address was called, and yet the message is about them.
    tools = {r["name"] for r in rows if r["event"] == "tool"}
    declared = any(r["event"] == "check" and r.get("about") == "cart_order_address" for r in rows) or any(
        r["event"] == "reply" and r.get("alone") in ("declared", "nothing left") for r in rows)
    if declared and not end["failure"] and not saved and not tools & {*_CART_TOOLS, "view_cart", "view_order"}:
        question = next((r["question"] for r in reversed(rows) if r["event"] == "reply" and r["question"]), None)
        if question is None:
            out += ["the last order"] if had and not headed(-1, "last_order") else []
            out += ["the cart"] if (had_held or not had) and not cart(-1) else []
        if start["address"] and question in (None, texts["ask_new_address"]) and not address(-1):
            out.append("the address")
    return out


def _after_change(held: dict[str, int], row: dict) -> dict[str, int]:
    """As `_after_tool`, with the name that the tool itself gave."""
    try:
        name = json.JSONDecoder().raw_decode(str(row.get("result")).lstrip())[0].get("name")
    except (ValueError, AttributeError):
        name = None
    return _after_tool(held, row, {row["arguments"].get("productId"): name} if name else {}) if _changes_cart(row) else held


def _added_up(cart: dict, orders: Sequence[dict]) -> dict[str, int]:
    held = Counter(_held(cart))
    for order in orders:
        held.update({i["name"]: i["quantity"] for i in _items(order)})
    return dict(held)


def _order_key(order: dict) -> tuple:
    return (sorted((i["name"], i["quantity"], i["lineTotal"]) for i in _items(order)),
            order["total"])


def opener(text: str, state: dict, language: str, scripts) -> tuple[list[str], str, list[str]]:
    """The shop's message at checkout as `(facts blocks, question, what differs)`."""
    texts = TEXTS[language]
    greeting, rest = "", text
    if text.startswith(texts["checkout"] + "\n"):
        greeting = texts["checkout"]
        rest = text.removeprefix(greeting).lstrip("\n")
    block, _, question = rest.partition("\n\n")
    differs = [] if _is_cart(block, state["cart"], texts, scripts.pricing) else [block]
    if greeting and not state["cart"]["items"]:         # there is nothing to complete
        differs.append(greeting)
    return ([greeting] if greeting else []) + [block], question, differs + _wrong_question(
        question, [state["address"]], [state["cart"]], bool(state["cart"]["items"]), texts, scripts)


def agents_words(row: dict, language: str) -> str:
    """The words of the agent in a `reply` line; the shop's fixed "I could not answer that" is none."""
    own = (row.get("ownWords") or "").strip()
    return "" if own == TEXTS[language]["fallback"] else own
