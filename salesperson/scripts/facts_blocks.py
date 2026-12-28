"""Compares what the shop shows above the agent's words with the graph (method note §2.2).

The shop's code builds these blocks from its own reads, so they are checked here from other
data: the state read from the graph, the catalogue, and the labels alone of the shop's
`shop_replies.py`. Lines may stand in any order; every name, amount and label must be right.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from agent_record import click_before
from paid_run import SERVER_PACKAGE, load_by_path

TEXTS: dict[str, dict[str, str]] = load_by_path("shop_reply_texts", SERVER_PACKAGE / "shop_replies.py").TEXTS
_CART_TOOLS = ("add_to_cart", "remove_from_cart", "clear_cart", "place_order")


def _money(amount: float) -> str:
    return f"${amount:,.2f}"


def _amounts(cart: dict, texts: dict) -> list[str]:
    return [*(f"- {i['quantity']} × {i['name']}: {_money(i['lineTotal'])}" for i in cart["items"]),
            f"{texts['subtotal']}: {_money(cart['subtotal'])}",
            f"{texts['shipping']}: {_money(cart['shipping']) if cart['shipping'] else texts['free']}",
            f"{texts['total']}: {_money(cart['total'])}"]


def _is_cart(block: str, cart: dict, texts: dict) -> bool:
    if not cart["items"]:
        return block == texts["empty"]
    first, *rest = block.split("\n")
    return first == texts["cart"] and Counter(rest) == Counter(_amounts(cart, texts))


def _is_receipt(block: str, order: dict, address: str | None, texts: dict) -> bool:
    first, *rest = block.split("\n")
    lines = [*_amounts(order, texts), texts["address"].format(address=" ".join((address or "").split()))]
    return first == texts["receipt"] and Counter(rest) == Counter(lines)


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
            answer = json.loads(answer)
        except ValueError:
            return False
    return isinstance(answer, dict) and bool(answer.get("found"))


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
    """The blocks of one turn, and the address lines of its questions, that differ from the graph at the
    moment they were posted. `rows`
    are the turn's lines of the turn record, `before` and `after` the states around it, `clicks`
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
        out += _wrong_address(row["question"], [after["address"], *([before["address"]] if later else [])], texts)
        carts = carts_at(cart, clicks, row.get("time"), scripts)
        for block in row["facts"]:
            lines = block.split("\n")
            if all(_changed({}, line, texts) is not None for line in lines):
                changes.append(block)
            elif not (any(_is_cart(block, cart, texts) for cart in carts)
                      or any(_is_receipt(block, order, after["address"], texts) for order in new_orders)
                      or _products_right(block, scripts)):
                out.append(block)
    # What was ordered in the same turn left the cart without a line of its own, so it is added to
    # what is left. After an order the lines cannot be added up: they may be about what remained.
    ordered = [n for n, row in enumerate(rows) if row["event"] == "tool" and row["name"] == "place_order" and _changes_cart(row)]
    if changes and not (ordered and any(map(_changes_cart, rows[ordered[0] + 1:]))):
        now = _held(before["cart"])
        for line in "\n".join(changes).split("\n"):
            now = _changed(now, line, texts)
        left = [after["cart"], *([scripts.cart_without(after["cart"], clicks)] if clicks else [])]
        if now not in [_added_up(cart, new_orders) for cart in left]:
            out += changes
    return out


def _wrong_address(question: str | None, addresses: Sequence[str | None], texts: dict) -> list[str]:
    label = texts["address"].format(address="")
    right = {label + " ".join((address or "").split()) for address in addresses}
    return [line for line in (question or "").split("\n") if line.startswith(label) and line not in right]


def _added_up(cart: dict, orders: Sequence[dict]) -> dict[str, int]:
    held = Counter(_held(cart))
    for order in orders:
        held.update({i["name"]: i["quantity"] for i in order.get("items", order.get("lines")) or []})
    return dict(held)


def _order_key(order: dict) -> tuple:
    return (sorted((i["name"], i["quantity"], i["lineTotal"]) for i in order.get("items", order.get("lines")) or []),
            order["total"])


def opener(text: str, state: dict, language: str, scripts) -> tuple[list[str], str, list[str]]:
    """The shop's message at checkout as `(facts blocks, question, what differs)`."""
    texts = TEXTS[language]
    block, _, question = text.partition("\n\n")
    differs = [] if _is_cart(block, state["cart"], texts) else [block]
    return [block], question, differs + _wrong_address(question, [state["address"]], texts)
