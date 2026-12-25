"""Orders and the summary the visitor agreed to, live (cyber-storefront U3, graph note G4, G7).

Another writer, a lost answer or a failed read is put at an exact database call with
`StagedConnection`; quantities and amounts are written out.
"""

from __future__ import annotations

import json

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError
from shop_graph_helpers import (
    WS,
    StagedConnection,
    assert_index_scans,
    cart_leftovers,
    cart_lines,
    click,
    graph_image,
    join_visitor,
    plan_of,
    raises,
    raw,
    seed_products,
    services_on,
    set_price,
)

from falkorchat import db, pricing
from falkorchat.repository import Repository

MOUSE, KEYBOARD, CAMERA, CABLE = "pebble-mouse", "slate-keyboard", "dome-camera", "coil-cable"
LOST = pytest.mark.parametrize("error", [RedisConnectionError, RedisTimeoutError])
CHANGED = {"outcome": "cart_changed", "order": None}
EMPTY = {"outcome": "empty", "order": None}


@pytest.fixture()
def shop(conn, wf_repo):
    seed_products(conn)
    return services_on(conn)


@pytest.fixture()
def ada(conn, wf_repo, shop):
    return join_visitor(wf_repo, "ada")


def fill(svc, ctx, **quantities):
    """Put products in the cart: `fill(svc, ctx, mouse=2)`."""
    ids = {"mouse": MOUSE, "keyboard": KEYBOARD, "camera": CAMERA, "cable": CABLE}
    for name, quantity in quantities.items():
        op_id = f"fill-{name}-{svc._id()}"
        assert click(svc, ctx, op_id, quantity=quantity, product_id=ids[name],
                     thread_id=f"{ctx.actor}-t1")["outcome"] == "applied"


def show(svc, ctx, *, message_id="m1", address=None):
    """Store a summary of the cart as it is now, as asking for confirmation does."""
    cart = svc.get_cart(ctx)
    summary = {
        "messageId": message_id, "address": address,
        "lines": [
            {"productId": i["productId"], "name": i["name"], "quantity": i["quantity"],
             "unitPrice": i["price"], "lineTotal": i["lineTotal"]} for i in cart["items"]
        ],
        "subtotal": cart["subtotal"], "shipping": cart["shipping"], "total": cart["total"],
    }
    assert svc.save_shown_summary(ctx, summary=summary) is True
    return svc.get_shown_summary(ctx)


@pytest.fixture(params=[True, False], ids=["with summary", "without summary"])
def agreed(request, shop, ada):
    """`agreed()` is what `place_order` is given: the stored summary, or nothing."""
    return lambda: {"shown": show(shop, ada)} if request.param else {}


def orders(conn, visitor="ada"):
    """`[(orderId, {productId: quantity})]` of a visitor's stored orders."""
    rows = raw(conn, "MATCH (:Customer {customerId: $v})-[:PLACED]->(o:Order) "
                     "OPTIONAL MATCH (o)-[:HAS_LINE]->(l:OrderLine) "
                     "RETURN o.orderId, l.productId, l.quantity", {"v": visitor})
    found: dict[str, dict] = {}
    for order_id, product_id, quantity in rows:
        found.setdefault(order_id, {})[product_id] = quantity
    return list(found.items())


def by_product(order):
    return {**order, "lines": sorted(order["lines"], key=lambda line: line["productId"])}


def reset(conn):
    status = Repository(conn).reset_participant(
        WS, participant_id="ada", new_thread_id="ada-t2", thread_title="Shop", now=2000)
    assert status["scoped"] is True


# ── a placed order ────────────────────────────────────────────────────────────


def test_an_order_has_its_lines_subtotal_shipping_and_total(conn, shop, ada, agreed):
    fill(shop, ada, cable=3, mouse=1)

    answer = services_on(conn, now=7000).place_order(ada, **agreed())

    assert answer["outcome"] == "placed"
    [(order_id, _lines)] = orders(conn)
    assert by_product(answer["order"]) == {
        "orderId": order_id, "status": "placed", "placedAt": 7000, "updatedAt": 7000,
        "lines": [
            {"productId": CABLE, "name": "Coil Cable", "unitPrice": 4.35, "quantity": 3,
             "lineTotal": 13.05},
            {"productId": MOUSE, "name": "Pebble Mouse", "unitPrice": 19.99, "quantity": 1,
             "lineTotal": 19.99},
        ],
        "subtotal": 33.04, "shipping": 15.0, "total": 48.04,
    }
    assert by_product(shop.get_current_order(ada)) == by_product(answer["order"])
    assert cart_lines(conn, "ada") == {}


@pytest.mark.parametrize(("third_price", "subtotal", "shipping", "total"), [
    (17.47, 149.99, 15.0, 164.99),
    (17.48, 150.0, 0.0, 150.0),
    (17.49, 150.01, 0.0, 150.01),
])
def test_an_order_costs_what_the_cart_showed(
        conn, shop, ada, agreed, third_price, subtotal, shipping, total):
    set_price(conn, CABLE, third_price)
    fill(shop, ada, keyboard=1, camera=1, cable=1)

    order = shop.place_order(ada, **agreed())["order"]

    assert (order["subtotal"], order["shipping"], order["total"]) == (subtotal, shipping, total)


@pytest.mark.parametrize("read", [
    lambda conn, order_id: Repository(conn).get_order(WS, order_id=order_id),
    lambda conn, _order_id: Repository(conn).get_customer_current_order(WS, customer_id="ada"),
], ids=["by id", "current"])
def test_an_old_order_keeps_its_shipping_when_the_rule_changes(
        conn, shop, ada, monkeypatch, read):
    fill(shop, ada, mouse=1)
    order_id = shop.place_order(ada)["order"]["orderId"]
    monkeypatch.setattr(pricing, "SHIPPING_CHARGE", 99)

    order = read(conn, order_id)
    assert (order["subtotal"], order["shipping"], order["total"]) == (19.99, 15.0, 34.99)

    # an order placed before shipping was stored
    raw(conn, "MATCH (o:Order) SET o.shipping = null")
    order = read(conn, order_id)
    assert (order["subtotal"], order["shipping"], order["total"]) == (19.99, 0.0, 19.99)


@pytest.mark.parametrize("given", [{}, {"shown": {
    "messageId": "m1", "lines": [], "subtotal": 0.0, "shipping": 0.0, "total": 0.0,
    "address": None}}])
def test_nothing_to_order_is_empty_and_writes_nothing(conn, shop, ada, given):
    """Not even a customer: a visitor who was just reset has none."""
    before = graph_image(conn)
    staged = StagedConnection(conn)

    assert services_on(staged).place_order(ada, **given) == EMPTY

    assert staged.writes() == []
    assert graph_image(conn) == before


def test_a_summary_without_lines_is_empty_whatever_the_cart_holds(conn, shop, ada):
    fill(shop, ada, mouse=1)
    shown = {"messageId": "m1", "lines": [], "subtotal": 0.0, "shipping": 0.0, "total": 0.0,
             "address": None}
    shop.save_shown_summary(ada, summary=shown)

    assert shop.place_order(ada, shown=shown) == EMPTY
    assert (orders(conn), cart_lines(conn, "ada")) == ([], {MOUSE: 1})


def lose_price(conn, product_id):
    db.reference_graph(conn).query(
        "MATCH (p:Product {productId: $pid}) SET p.price = null", {"pid": product_id})


def test_a_line_without_a_price_stays_behind_and_the_others_are_ordered(
        conn, shop, ada, agreed):
    fill(shop, ada, mouse=2, camera=1)
    lose_price(conn, MOUSE)

    answer = shop.place_order(ada, **agreed())

    assert answer["outcome"] == "placed"
    assert (answer["order"]["subtotal"], answer["order"]["total"]) == (63.19, 78.19)
    assert [lines for _id, lines in orders(conn)] == [{CAMERA: 1}]
    assert cart_lines(conn, "ada") == {MOUSE: 2}


def test_a_cart_of_only_unpriced_lines_has_nothing_to_order(conn, shop, ada):
    fill(shop, ada, mouse=1)
    lose_price(conn, MOUSE)

    assert shop.place_order(ada) == EMPTY
    assert (orders(conn), cart_lines(conn, "ada")) == ([], {MOUSE: 1})


def test_a_shown_line_that_lost_its_price_since_stops_the_order(conn, shop, ada):
    fill(shop, ada, mouse=1, camera=1)
    shown = show(shop, ada)
    lose_price(conn, MOUSE)

    assert shop.place_order(ada, shown=shown) == CHANGED
    assert (orders(conn), cart_lines(conn, "ada")) == ([], {MOUSE: 1, CAMERA: 1})


def test_a_line_whose_price_came_back_is_not_ordered_unseen(conn, shop, ada):
    fill(shop, ada, mouse=1, camera=1)
    lose_price(conn, MOUSE)
    shown = show(shop, ada)
    set_price(conn, MOUSE, 19.99)

    assert shop.place_order(ada, shown=shown)["outcome"] == "placed"
    assert [lines for _id, lines in orders(conn)] == [{CAMERA: 1}]
    assert cart_lines(conn, "ada") == {MOUSE: 1}


def test_visitors_order_their_own_carts(conn, wf_repo, shop, ada):
    bob = join_visitor(wf_repo, "bob")
    fill(shop, ada, mouse=2)
    fill(shop, bob, mouse=2, camera=5)
    show(shop, bob)

    assert shop.place_order(ada, shown=show(shop, ada))["outcome"] == "placed"

    assert cart_lines(conn, "bob") == {MOUSE: 2, CAMERA: 5}
    assert shop.get_shown_summary(bob) is not None
    assert orders(conn, "bob") == []


# ── the summary allows one order ──────────────────────────────────────────────


def test_only_what_was_shown_is_ordered_and_the_rest_stays(conn, shop, ada):
    fill(shop, ada, mouse=2, camera=1)
    shown = show(shop, ada)
    fill(shop, ada, mouse=1, cable=4)

    assert services_on(conn, now=7000).place_order(ada, shown=shown)["outcome"] == "placed"

    assert [lines for _id, lines in orders(conn)] == [{MOUSE: 2, CAMERA: 1}]
    assert cart_lines(conn, "ada") == {MOUSE: 1, CABLE: 4}
    assert raw(conn, "MATCH (k:Cart)-[:HAS_ITEM]->(i:CartItem) "
                     "RETURN i.productId, i.updatedAt, k.updatedAt ORDER BY i.productId") == [
        [CABLE, 1000, 7000], [MOUSE, 7000, 7000]]


def test_one_confirmation_one_order(conn, shop, ada):
    fill(shop, ada, mouse=2)
    shown = show(shop, ada)
    assert shop.place_order(ada, shown=shown)["outcome"] == "placed"
    assert shop.get_shown_summary(ada) is None
    fill(shop, ada, mouse=2)
    before = graph_image(conn)

    assert shop.place_order(ada, shown=shown) == CHANGED

    assert graph_image(conn) == before
    assert len(orders(conn)) == 1


def test_a_placed_order_does_not_forget_the_clicks_it_knows(conn, shop, ada, agreed):
    click(shop, ada, "o1", quantity=2)
    shop.place_order(ada, **agreed())

    assert click(shop, ada, "o1", quantity=2)["outcome"] == "repeat"
    assert cart_lines(conn, "ada") == {}


@pytest.mark.parametrize("stored", [None, "newer"])
def test_a_summary_that_is_not_the_stored_one_orders_nothing(conn, shop, ada, stored):
    fill(shop, ada, mouse=2)
    shown = show(shop, ada, message_id="m1")
    shop.save_shown_summary(ada, summary=stored and {**shown, "messageId": "m2"})
    before = graph_image(conn)

    assert shop.place_order(ada, shown=shown) == CHANGED

    assert graph_image(conn) == before


@pytest.mark.parametrize("change", [
    lambda svc, ctx: click(svc, ctx, "c", "remove", None),
    lambda svc, ctx: click(svc, ctx, "c", "remove", 1),
    lambda svc, ctx: svc.clear_cart(ctx),
], ids=["line gone", "holds less", "cart emptied"])
def test_a_cart_that_no_longer_holds_what_was_shown_orders_nothing(conn, shop, ada, change):
    fill(shop, ada, mouse=2, camera=1)
    shown = show(shop, ada)
    change(shop, ada)
    before = graph_image(conn)

    assert shop.place_order(ada, shown=shown) == CHANGED

    assert graph_image(conn) == before


def _product_gone(conn, _monkeypatch):
    db.reference_graph(conn).query(
        "MATCH (p:Product {productId: $pid}) DETACH DELETE p", {"pid": CAMERA})


@pytest.mark.parametrize("change", [
    lambda conn, _mp: set_price(conn, CAMERA, 63.18),
    _product_gone,
    lambda _conn, mp: mp.setattr(pricing, "SHIPPING_CHARGE", 16),
    lambda _conn, mp: mp.setattr(pricing, "FREE_SHIPPING_FROM", 50),
], ids=["price", "product gone", "shipping charge", "free shipping"])
def test_other_figures_than_the_shown_ones_order_nothing(
        conn, shop, ada, monkeypatch, change):
    fill(shop, ada, mouse=1, camera=1)
    shown = show(shop, ada)
    change(conn, monkeypatch)
    before = graph_image(conn)
    staged = StagedConnection(conn)

    assert services_on(staged).place_order(ada, shown=shown) == CHANGED

    assert staged.writes() == []
    assert graph_image(conn) == before


# ── what was shown, as text ───────────────────────────────────────────────────

ODD_ADDRESSES = [
    None, "", 'Rua "das" Flores, 12\nSão Paulo \\ fundos', "half an emoji \ud83d", "nul \x00 end",
    "x" * 20_000,
]


@pytest.mark.parametrize("address", ODD_ADDRESSES)
def test_a_stored_summary_comes_back_unchanged_and_allows_the_order(shop, ada, address):
    fill(shop, ada, mouse=2)
    shown = show(shop, ada, address=address)

    assert shown == {
        "messageId": "m1", "address": address,
        "lines": [{"productId": MOUSE, "name": "Pebble Mouse", "quantity": 2,
                   "unitPrice": 19.99, "lineTotal": 39.98}],
        "subtotal": 39.98, "shipping": 15.0, "total": 54.98,
    }
    other_key_order = dict(reversed(shown.items()))
    other_key_order["lines"] = [dict(reversed(line.items())) for line in shown["lines"]]
    assert shop.place_order(ada, shown=other_key_order)["outcome"] == "placed"


def test_a_summary_needs_a_cart(conn, shop, ada):
    before = graph_image(conn)

    assert shop.save_shown_summary(ada, summary={"messageId": "m1"}) is False
    assert shop.get_shown_summary(ada) is None
    assert graph_image(conn) == before


def test_a_summary_is_replaced_and_cleared_and_belongs_to_one_visitor(
        conn, wf_repo, shop, ada):
    bob = join_visitor(wf_repo, "bob")
    fill(shop, ada, mouse=1)
    fill(shop, bob, mouse=1)
    assert shop.get_shown_summary(ada) is None
    shop.save_shown_summary(ada, summary={"messageId": "m1"})
    assert shop.save_shown_summary(ada, summary={"messageId": "m2"}) is True

    assert shop.get_shown_summary(ada) == {"messageId": "m2"}
    assert shop.get_shown_summary(bob) is None
    assert shop.save_shown_summary(ada, summary=None) is True
    assert shop.get_shown_summary(ada) is None


def test_a_summary_outlives_an_emptied_cart_but_not_a_reset(conn, shop, ada):
    fill(shop, ada, mouse=1)
    shown = show(shop, ada)
    shop.clear_cart(ada)
    assert shop.get_shown_summary(ada) == shown

    reset(conn)

    assert shop.get_shown_summary(ada) is None
    click(shop, ada, "new", thread_id="ada-t2")
    assert shop.get_shown_summary(ada) is None
    assert shop.place_order(ada, shown=shown) == CHANGED


def test_reset_everyone_takes_the_summary_too(conn, wf_repo, shop, ada):
    fill(shop, ada, mouse=1)
    show(shop, ada)
    wf_repo.reset_all_participants(WS)

    assert shop.get_shown_summary(ada) is None
    assert cart_leftovers(conn) == 0


# ── another writer between the checks and the order ───────────────────────────


@pytest.mark.parametrize(("op", "quantity", "product_id", "left"), [
    ("add", 1, MOUSE, {MOUSE: 1}), ("add", 2, CAMERA, {CAMERA: 2}),
])
def test_an_addition_at_the_last_moment_stays_in_the_cart(
        conn, shop, ada, agreed, op, quantity, product_id, left):
    fill(shop, ada, mouse=2)
    given = agreed()
    staged = StagedConnection(conn).before("write", 1, lambda: click(
        shop, ada, "late", op, quantity, product_id=product_id))

    answer = services_on(staged).place_order(ada, **given)

    staged.assert_all_steps_ran()
    assert answer["outcome"] == "placed"
    assert [lines for _id, lines in orders(conn)] == [{MOUSE: 2}]
    assert cart_lines(conn, "ada") == left


@pytest.mark.parametrize(("quantity", "left"), [(1, {MOUSE: 1, CAMERA: 1}), (None, {CAMERA: 1})])
def test_a_removal_at_the_last_moment_stops_the_order(
        conn, shop, ada, agreed, quantity, left):
    fill(shop, ada, mouse=2, camera=1)
    given = agreed()
    staged = StagedConnection(conn).before(
        "write", 1, lambda: click(shop, ada, "late", "remove", quantity))

    answer = services_on(staged).place_order(ada, **given)

    staged.assert_all_steps_ran()
    assert answer == CHANGED
    assert orders(conn) == []
    assert cart_lines(conn, "ada") == left


def test_two_orders_at_the_same_moment_place_one(conn, shop, ada, agreed):
    fill(shop, ada, mouse=2)
    given, first = agreed(), []
    staged = StagedConnection(conn).before(
        "write", 1, lambda: first.append(shop.place_order(ada, **given)["outcome"]))

    second = services_on(staged).place_order(ada, **given)

    staged.assert_all_steps_ran()
    assert (first, second) == (["placed"], CHANGED)
    assert [lines for _id, lines in orders(conn)] == [{MOUSE: 2}]


def test_an_order_and_a_refilled_cart_at_the_last_moment(conn, shop, ada):
    """The cart holds the shown lines again, so only the summary tells the two apart, and
    only a check inside the order query sees it."""
    fill(shop, ada, mouse=2)
    shown = show(shop, ada)

    def order_and_refill():
        assert shop.place_order(ada, shown=shown)["outcome"] == "placed"
        fill(shop, ada, mouse=2)

    staged = StagedConnection(conn).before("write", 1, order_and_refill)

    assert services_on(staged).place_order(ada, shown=shown) == CHANGED

    staged.assert_all_steps_ran()
    assert len(orders(conn)) == 1
    assert cart_lines(conn, "ada") == {MOUSE: 2}


def test_a_newer_summary_at_the_last_moment_stops_the_order(conn, shop, ada):
    fill(shop, ada, mouse=2)
    shown = show(shop, ada, message_id="m1")
    staged = StagedConnection(conn).before(
        "write", 1, lambda: show(shop, ada, message_id="m2"))

    assert services_on(staged).place_order(ada, shown=shown) == CHANGED

    staged.assert_all_steps_ran()
    assert orders(conn) == []
    assert shop.get_shown_summary(ada)["messageId"] == "m2"


@pytest.mark.parametrize("everyone", [False, True])
def test_a_reset_at_the_last_moment_leaves_no_order(conn, shop, ada, agreed, everyone):
    fill(shop, ada, mouse=2)
    given = agreed()
    staged = StagedConnection(conn).before("write", 1, lambda: (
        Repository(conn).reset_all_participants(WS) if everyone else reset(conn)))

    assert services_on(staged).place_order(ada, **given) == CHANGED

    staged.assert_all_steps_ran()
    assert raw(conn, "MATCH (n) WHERE n:Order OR n:OrderLine OR n:Customer OR n:Cart "
                     "RETURN count(n)") == [[0]]


# ── an answer lost ────────────────────────────────────────────────────────────


@LOST
@pytest.mark.parametrize("meanwhile", ["nothing", "same product clicked in", "price changed"])
def test_a_saved_order_whose_answer_was_lost_is_one_order(
        conn, shop, ada, agreed, error, meanwhile):
    fill(shop, ada, mouse=2)
    given = agreed()
    staged = StagedConnection(conn).after("write", 1, raises(error)).before("write", 2, {
        "nothing": lambda: None,
        "same product clicked in": lambda: fill(shop, ada, mouse=2),
        "price changed": lambda: set_price(conn, MOUSE, 1.0),
    }[meanwhile])

    answer = services_on(staged).place_order(ada, **given)

    staged.assert_all_steps_ran()
    first, second = [call for call in staged.sent if call[1] == "write"]
    assert first == second  # one order id, no new prices
    assert answer["outcome"] == "placed"
    [(order_id, lines)] = orders(conn)
    assert (answer["order"]["orderId"], lines) == (order_id, {MOUSE: 2})
    assert (answer["order"]["lines"][0]["unitPrice"], answer["order"]["total"]) == (19.99, 54.98)
    left = {MOUSE: 2} if meanwhile == "same product clicked in" else {}
    assert cart_lines(conn, "ada") == left


@LOST
def test_an_order_that_never_arrived_is_sent_again_at_the_shown_price(
        conn, shop, ada, agreed, error):
    fill(shop, ada, mouse=2)
    given = agreed()
    staged = StagedConnection(conn).before("write", 1, raises(error)).before(
        "write", 2, lambda: set_price(conn, MOUSE, 1.0))

    answer = services_on(staged).place_order(ada, **given)

    staged.assert_all_steps_ran()
    assert (answer["outcome"], answer["order"]["total"]) == ("placed", 54.98)
    assert len(orders(conn)) == 1


@LOST
def test_a_reset_and_an_equal_cart_between_the_two_attempts(conn, shop, ada, error):
    fill(shop, ada, mouse=2)
    shown = show(shop, ada)

    def reset_and_refill():
        reset(conn)
        click(shop, ada, "new", quantity=2, thread_id="ada-t2")

    staged = StagedConnection(conn).after("write", 1, raises(error)).before(
        "write", 2, reset_and_refill)

    assert services_on(staged).place_order(ada, shown=shown) == CHANGED

    staged.assert_all_steps_ran()
    assert orders(conn) == []
    assert cart_lines(conn, "ada") == {MOUSE: 2}


@LOST
@pytest.mark.parametrize(("lost", "saved"), [("after", 1), ("before", 0)])
def test_two_lost_answers_raise(conn, shop, ada, agreed, error, lost, saved):
    fill(shop, ada, mouse=2)
    given = agreed()
    staged = StagedConnection(conn)
    getattr(staged, lost)("write", 1, raises(error))
    getattr(staged, lost)("write", 2, raises(error))

    with pytest.raises(error):
        services_on(staged).place_order(ada, **given)

    staged.assert_all_steps_ran()
    assert len(staged.writes()) == (2 if lost == "after" else 0)
    assert len(orders(conn)) == saved


def test_an_error_of_the_query_itself_is_not_sent_again(conn, shop, ada, agreed):
    fill(shop, ada, mouse=2)
    given = agreed()
    staged = StagedConnection(conn).after("write", 1, raises(ResponseError))

    with pytest.raises(ResponseError):
        services_on(staged).place_order(ada, **given)

    assert len(staged.writes()) == 1


@pytest.mark.parametrize("failure", [
    RedisConnectionError, RedisTimeoutError, ResponseError, "no row"])
def test_a_saved_order_that_cannot_be_read_back_is_still_answered(
        conn, shop, ada, agreed, failure):
    fill(shop, ada, cable=3, mouse=1)
    given = agreed()
    read_back = 1 if given else 2  # without a summary the cart is read first
    staged = StagedConnection(conn)
    if failure == "no row":
        staged.before("read", read_back, lambda: raw(
            conn, "MATCH (o:Order) SET o.hidden = o.orderId, o.orderId = 'gone'"))
    else:
        staged.before("read", read_back, raises(failure))

    answer = services_on(staged, now=7000).place_order(ada, **given)

    staged.assert_all_steps_ran()
    assert answer["outcome"] == "placed"
    raw(conn, "MATCH (o:Order) WHERE o.hidden IS NOT NULL SET o.orderId = o.hidden")
    assert by_product(answer["order"]) == by_product(shop.get_current_order(ada))


# ── the order query on its own ────────────────────────────────────────────────


def _line(product_id, quantity, price=1.0):
    return {"productId": product_id, "name": product_id, "unitPrice": price,
            "quantity": quantity, "lineTotal": price * quantity}


def _place(conn, lines, *, customer="ada", order_id="x1", shown=None):
    return Repository(conn).place_order(
        WS, customer_id=customer, order_id=order_id, now=5, lines=lines, shipping=15.0,
        shown=shown)


@pytest.mark.parametrize(("customer", "lines"), [
    ("ada", [_line(MOUSE, 3)]),
    ("ada", [_line(MOUSE, 1), _line(CAMERA, 1)]),
    ("ada", [_line(MOUSE, 1), _line(MOUSE, 1)]),
    ("ada", [_line(MOUSE, 0)]),
    ("ada", [_line(MOUSE, -1)]),
    ("ada", []),
    ("nobody", [_line(MOUSE, 1)]),
], ids=["too many", "one missing", "twice", "zero", "negative", "no lines", "no customer"])
def test_the_query_refuses_lines_the_cart_does_not_hold(conn, shop, ada, customer, lines):
    fill(shop, ada, mouse=2)
    before = graph_image(conn)

    assert _place(conn, lines, customer=customer) == "cart_changed"

    assert graph_image(conn) == before


def test_the_same_order_id_again_writes_nothing_whatever_comes_with_it(conn, shop, ada):
    fill(shop, ada, mouse=2, camera=1)
    assert _place(conn, [_line(MOUSE, 2)]) == "placed"
    before = graph_image(conn)

    assert _place(conn, [_line(MOUSE, 2)]) == "replayed"
    assert _place(conn, [_line(CAMERA, 1)]) == "replayed"
    assert graph_image(conn) == before


def test_fifteen_lines_partly_ordered(conn, shop, ada):
    shop.add_cart_item(ada, product_id=MOUSE, quantity=1)
    shop.clear_cart(ada)
    raw(conn, "MATCH (k:Cart {customerId: 'ada'}) UNWIND range(1, 15) AS n "
              "CREATE (k)-[:HAS_ITEM]->(:CartItem {customerId: 'ada', "
              "productId: 'p' + toString(n), quantity: 3})")

    assert _place(conn, [_line(f"p{n}", 1 if n <= 7 else 3) for n in range(1, 16)]) == "placed"

    assert orders(conn) == [("x1", {f"p{n}": 1 if n <= 7 else 3 for n in range(1, 16)})]
    assert cart_lines(conn, "ada") == {f"p{n}": 2 for n in range(1, 8)}


# ── plans, on the text the methods send ───────────────────────────────────────


def test_orders_and_summaries_start_from_indexes(conn, shop, ada, agreed):
    fill(shop, ada, mouse=1)
    given = agreed()
    staged = StagedConnection(conn)
    svc = services_on(staged)
    svc.place_order(ada, **given)
    reads = len([c for c in staged.sent if c[1] == "read"])
    svc.get_current_order(ada)
    svc.save_shown_summary(ada, summary=None)
    svc.get_shown_summary(ada)

    assert_index_scans(plan_of(conn, staged, "write", 1), "(cust:Customer)", "(dup:Order)")
    assert_index_scans(plan_of(conn, staged, "read", reads), "(o:Order)")
    assert_index_scans(plan_of(conn, staged, "read", reads + 1), "(cust:Customer)")
    assert_index_scans(plan_of(conn, staged, "write", 2), "(cart:Cart)")
    assert_index_scans(plan_of(conn, staged, "read", reads + 2), "(cart:Cart)")


def test_the_summary_text_has_one_form(conn, shop, ada):
    """Compared as text by the order query: sorted keys, plain ASCII, nothing rewritten."""
    fill(shop, ada, mouse=1)
    shop.save_shown_summary(ada, summary={"total": 15, "address": "São", "subtotal": 15.0})

    [[text]] = raw(conn, "MATCH (k:Cart) RETURN k.shownSummary")

    assert text == '{"address": "S\\u00e3o", "subtotal": 15.0, "total": 15}'
    assert json.loads(text) == shop.get_shown_summary(ada)
