"""Unit tests for `pricing` — pure, no I/O, no fixtures needed.

Covers the plan §3.1/§5 (AC-1/AC-2/AC-4) coverage list: empty, one line, many
lines, a malformed line skipped not raised, identical-inputs-identical-output.
"""

from __future__ import annotations

import pytest

from falkorchat import pricing
from falkorchat.pricing import cart_totals, compute_line_total, order_totals


def test_empty_list_totals_zero():
    assert compute_line_total([]) == 0.0


def test_one_line():
    assert compute_line_total([{"price": 2.5, "quantity": 3}]) == 7.5


def test_many_lines_sum_across_items():
    items = [
        {"price": 10.0, "quantity": 2},
        {"price": 5.0, "quantity": 3},
        {"price": 1.5, "quantity": 4},
    ]
    # 20 + 15 + 6 = 41
    assert compute_line_total(items) == 41.0


def test_malformed_line_missing_price_is_skipped_not_raised():
    items = [{"quantity": 2}, {"price": 10.0, "quantity": 2}]
    assert compute_line_total(items) == 20.0


def test_malformed_line_missing_quantity_is_skipped_not_raised():
    items = [{"price": 10.0}, {"price": 10.0, "quantity": 2}]
    assert compute_line_total(items) == 20.0


def test_malformed_line_missing_both_keys_is_skipped_not_raised():
    items = [{}, {"price": 10.0, "quantity": 2}]
    assert compute_line_total(items) == 20.0


def test_malformed_line_non_numeric_price_is_skipped_not_raised():
    items = [
        {"price": "ten", "quantity": 2},
        {"price": 10.0, "quantity": 2},
    ]
    assert compute_line_total(items) == 20.0


def test_malformed_line_non_numeric_quantity_is_skipped_not_raised():
    items = [
        {"price": 10.0, "quantity": "two"},
        {"price": 10.0, "quantity": 2},
    ]
    assert compute_line_total(items) == 20.0


def test_malformed_line_none_values_are_skipped_not_raised():
    items = [
        {"price": None, "quantity": 2},
        {"price": 10.0, "quantity": None},
        {"price": 10.0, "quantity": 2},
    ]
    assert compute_line_total(items) == 20.0


def test_bool_values_are_not_treated_as_numeric():
    # bool is an int subclass in Python — must not silently pass as a price/qty.
    items = [
        {"price": True, "quantity": 2},
        {"price": 10.0, "quantity": False},
        {"price": 10.0, "quantity": 2},
    ]
    assert compute_line_total(items) == 20.0


def test_all_lines_malformed_totals_zero_never_raises():
    items = [{"price": "x", "quantity": 1}, {"price": 1, "quantity": "y"}, {}]
    assert compute_line_total(items) == 0.0


def test_identical_inputs_produce_identical_output_ac4():
    items = [
        {"price": 3.33, "quantity": 3},
        {"price": 1.11, "quantity": 7},
    ]
    first = compute_line_total(items)
    second = compute_line_total(items)
    assert first == second


def test_int_price_and_quantity_are_accepted():
    assert compute_line_total([{"price": 4, "quantity": 5}]) == 20.0


def test_does_not_mutate_input_list():
    items = [{"price": 1.0, "quantity": 1}]
    snapshot = list(items)
    compute_line_total(items)
    assert items == snapshot


# ── money in cents: `cart_totals`, `order_totals` (cyber-storefront §3.2) ─────


def test_line_total_is_exact_cents_where_the_float_product_is_not():
    # 4.35 * 3 is 13.049999999999999 and 1.1 * 3 is 3.3000000000000003 in floats.
    assert compute_line_total([{"price": 4.35, "quantity": 3}]) == 13.05
    assert compute_line_total([{"price": 1.1, "quantity": 3}]) == 3.3


def _lines(*totals):
    return [{"lineTotal": total} for total in totals]


@pytest.mark.parametrize(
    ("line_totals", "subtotal", "shipping", "total"),
    [
        ((149.99,), 149.99, 15.0, 164.99),
        ((150.00,), 150.0, 0.0, 150.0),
        ((150.01,), 150.01, 0.0, 150.01),
        ((0.01,), 0.01, 15.0, 15.01),
        ((150,), 150.0, 0.0, 150.0),  # a whole number is a number
        ((), 0.0, 0.0, 0.0),          # an empty cart ships nothing
    ],
)
def test_cart_totals_around_free_shipping(line_totals, subtotal, shipping, total):
    assert cart_totals(_lines(*line_totals)) == {
        "subtotal": subtotal, "shipping": shipping, "total": total,
    }


@pytest.mark.parametrize(
    ("line_totals", "expected"),
    [
        # in floats 149.99999999999997, which would charge shipping and lose a cent
        ((69.33, 63.19, 17.48), {"subtotal": 150.0, "shipping": 0.0, "total": 150.0}),
        # as unrounded cents 14999.999999999998, which would charge shipping too
        ((0.02, 149.98), {"subtotal": 150.0, "shipping": 0.0, "total": 150.0}),
        # in floats 0.30000000000000004
        ((0.1, 0.2), {"subtotal": 0.3, "shipping": 15.0, "total": 15.3}),
        # 19.99 * 100 is 1998.9999999999998: cutting instead of rounding loses a cent
        ((19.99,), {"subtotal": 19.99, "shipping": 15.0, "total": 34.99}),
        # a line stored by an older version, with the float error in it
        ((13.049999999999999,), {"subtotal": 13.05, "shipping": 15.0, "total": 28.05}),
    ],
)
def test_cart_totals_adds_cents_not_floats(line_totals, expected):
    assert cart_totals(_lines(*line_totals)) == expected


@pytest.mark.parametrize(
    "bad", [{}, {"lineTotal": None}, {"lineTotal": "5.00"}, {"lineTotal": True},
            {"lineTotal": float("nan")}, {"lineTotal": float("inf")}],
)
@pytest.mark.parametrize("totals", [
    cart_totals, lambda lines: order_totals(lines, shipping=15.0),
])
def test_a_line_without_a_usable_line_total_raises(totals, bad):
    """Never 0: a total that silently leaves a line out is a wrong price."""
    with pytest.raises(ValueError, match="lineTotal"):
        totals([{"lineTotal": 5.0}, bad])


@pytest.mark.parametrize(
    ("shipping", "total"), [(15.0, 39.98), (0, 24.98), (7.5, 32.48)])
def test_order_totals_adds_the_stored_shipping_not_todays_rule(shipping, total):
    totals = order_totals(_lines(19.98, 5.0), shipping=shipping)
    assert totals == {"subtotal": 24.98, "shipping": shipping, "total": total}


def test_order_totals_over_the_free_shipping_limit_keeps_a_stored_charge():
    assert order_totals(_lines(200.0), shipping=15.0)["total"] == 215.0


def test_the_shop_rules():
    assert pricing.FREE_SHIPPING_FROM == 150
    assert pricing.SHIPPING_CHARGE == 15
    assert pricing.RETURN_DAYS == 7
    assert pricing.WARRANTY_YEARS == 2


@pytest.mark.parametrize(("subtotal", "missing"), [
    (149.99, 0.01), (150.00, 0.0), (150.01, 0.0), (0.0, 150.0), (69.33, 80.67),
])
def test_what_is_missing_for_free_shipping(subtotal, missing):
    assert pricing.missing_for_free_shipping(subtotal) == missing
