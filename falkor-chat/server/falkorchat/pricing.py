"""The shop's money: the rules, and the one place amounts are computed
(K-053 M6, `docs/plans/workflow-cart-and-totals.md` §3.1; `docs/plans/cyber-storefront.md` §3.2).

Pure functions, no I/O, and never reachable from an LLM client: a tool's `Tool.run()` body
calls these in plain Python (FR-8 of the first plan). Everything that shows a total uses them.

Amounts come in and go out as dollars, and are added up as whole **cents**: in floats,
69.33 + 63.19 + 17.48 is 149.99999999999997, one cent and one shipping charge off.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

#: Free shipping from this subtotal on, in dollars; below it, `SHIPPING_CHARGE`.
FREE_SHIPPING_FROM = 150
SHIPPING_CHARGE = 15
#: A product can be returned within this many days of its delivery.
RETURN_DAYS = 7
WARRANTY_YEARS = 2


def compute_line_total(items: list[dict[str, Any]]) -> float:
    """Sum ``price * quantity`` across `items`, each line rounded to a cent.

    Deterministic: identical inputs always produce an identical output (AC-4)
    — no randomness, no clock, no I/O. Each item is expected to carry
    ``"price"`` (a number) and ``"quantity"`` (a number); a malformed line —
    missing either key, or either value not numeric (``bool`` is rejected too,
    since a bool being an `int` subclass would otherwise silently pass) — is
    **skipped, never raised on**. This mirrors the guard family's totality/
    bias-to-decline discipline (`guards.py`'s `_order` wrapper: a comparison
    that cannot decide declines rather than crashing) applied to arithmetic:
    one bad row must never fail a whole cart/order total.
    """
    cents = 0
    for item in items:
        price = item.get("price")
        quantity = item.get("quantity")
        if not _is_number(price) or not _is_number(quantity):
            continue
        cents += _to_cents(Decimal(str(price)) * Decimal(str(quantity)))
    return cents / 100


def priced_line_total(price: Any, quantity: int) -> float:
    """`price` times `quantity`, rounded to a cent. Raises `ValueError` when the price is
    missing or is no number, where `compute_line_total` would give the product away.
    """
    if not _is_number(price):
        raise ValueError(f"the product has no usable price: {price!r}")
    return compute_line_total([{"price": price, "quantity": quantity}])


def cart_totals(lines: Iterable[dict[str, Any]]) -> dict[str, float]:
    """`{subtotal, shipping, total}` in dollars for priced lines, by today's shop rules.

    Sums ``lineTotal``, which cart, summary and order lines all have, and raises
    `ValueError` when one is missing or is no number. An empty cart ships nothing. For an
    order that exists use `order_totals`: its shipping is the one stored with it.
    """
    lines = list(lines)
    free = not lines or _subtotal_cents(lines) >= FREE_SHIPPING_FROM * 100
    return order_totals(lines, shipping=0 if free else SHIPPING_CHARGE)


def order_totals(lines: Iterable[dict[str, Any]], *, shipping: float) -> dict[str, float]:
    """`{subtotal, shipping, total}` for lines whose shipping is already known.

    An order keeps the shipping it was placed with, so a later change of the shop rules
    leaves its total as it was. Raises like `cart_totals`.
    """
    subtotal, charge = _subtotal_cents(lines), _to_cents(shipping)
    return {
        "subtotal": subtotal / 100, "shipping": charge / 100,
        "total": (subtotal + charge) / 100,
    }


def missing_for_free_shipping(subtotal: float) -> float:
    """What a cart with this subtotal still needs to ship free, in dollars; 0 if nothing."""
    return max(FREE_SHIPPING_FROM * 100 - _to_cents(subtotal), 0) / 100


def _subtotal_cents(lines: Iterable[dict[str, Any]]) -> int:
    cents = 0
    for line in lines:
        line_total = line.get("lineTotal")
        if not _is_number(line_total):
            raise ValueError(f"a line has no usable lineTotal: {line!r}")
        cents += _to_cents(line_total)
    return cents


def _to_cents(amount: float | Decimal) -> int:
    """Whole cents, halves up. Through `str`, so 4.35 is 4.35 and not the float below it."""
    return int((Decimal(str(amount)) * 100).to_integral_value(ROUND_HALF_UP))


def _is_number(value: Any) -> bool:
    """True for a finite `int`/`float`, excluding `bool` (an `int` subclass)."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )
