"""Clicks and the agent on one cart, live (cyber-storefront U3, graph note G2 and G3).

The interleaving tests put the other writer between two database calls of the code under
test with `StagedConnection`; expected quantities and amounts are written out.
"""

from __future__ import annotations

import json

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from shop_graph_helpers import (
    WS,
    StagedConnection,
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

from falkorchat import db
from falkorchat.repository import Repository
from falkorchat.tools import AddToCartTool, ClearCartTool, RemoveFromCartTool, ViewCartTool

MOUSE, KEYBOARD, CAMERA, CABLE = "pebble-mouse", "slate-keyboard", "dome-camera", "coil-cable"
NEW_THREAD = "ada-t2"


@pytest.fixture()
def shop(conn, wf_repo):
    seed_products(conn)
    return services_on(conn)


@pytest.fixture()
def ada(conn, wf_repo, shop):
    return join_visitor(wf_repo, "ada")


# ── get_cart ──────────────────────────────────────────────────────────────────


def test_get_cart_shows_lines_subtotal_shipping_and_total(conn, shop, ada):
    click(services_on(conn, now=1000), ada, "o1", quantity=3, product_id=CABLE)
    click(services_on(conn, now=1001), ada, "o2", product_id=MOUSE)  # listed second

    cart = shop.get_cart(ada)

    assert cart == {
        "items": [
            {"productId": CABLE, "name": "Coil Cable", "price": 4.35, "quantity": 3,
             "lineTotal": 13.05},  # 13.049999999999999 in floats
            {"productId": MOUSE, "name": "Pebble Mouse", "price": 19.99, "quantity": 1,
             "lineTotal": 19.99},
        ],
        "subtotal": 33.04, "shipping": 15.0, "total": 48.04,
    }


@pytest.mark.parametrize(("third_price", "subtotal", "shipping", "total"), [
    (17.47, 149.99, 15.0, 164.99),
    (17.48, 150.0, 0.0, 150.0),  # 149.99999999999997 in floats
    (17.49, 150.01, 0.0, 150.01),
])
def test_get_cart_around_free_shipping(conn, shop, ada, third_price, subtotal, shipping, total):
    set_price(conn, CABLE, third_price)
    # 69.33 + 63.19 + …, in this order: the float error depends on it, so each has its time
    for number, product_id in enumerate((KEYBOARD, CAMERA, CABLE)):
        click(services_on(conn, now=1000 + number), ada, f"o{number}", product_id=product_id)

    cart = shop.get_cart(ada)

    assert [i["productId"] for i in cart["items"]] == [KEYBOARD, CAMERA, CABLE]
    assert {k: cart[k] for k in ("subtotal", "shipping", "total")} == {
        "subtotal": subtotal, "shipping": shipping, "total": total,
    }


def test_an_empty_cart_costs_nothing(shop, ada):
    assert shop.get_cart(ada) == {"items": [], "subtotal": 0.0, "shipping": 0.0, "total": 0.0}


# ── one click ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("op", "quantity", "lines"), [
    ("add", 2, {MOUSE: 2}), ("remove", 1, {}), ("remove", None, {}),
])
def test_a_first_click_makes_one_customer_and_one_cart(conn, shop, ada, op, quantity, lines):
    answer = click(shop, ada, "o1", op, quantity)

    assert answer == {"outcome": "applied", "cart": shop.get_cart(ada)}
    assert cart_lines(conn, "ada") == lines
    assert raw(conn, "MATCH (c:Customer)-[:HAS_CART]->(k:Cart) "
                     "RETURN c.customerId, k.customerId, k.opIds") == [["ada", "ada", ["o1"]]]


@pytest.mark.parametrize(("op", "quantity", "left"), [
    ("add", 1, {MOUSE: 4, CAMERA: 1}),
    ("add", 20, {MOUSE: 23, CAMERA: 1}),
    ("remove", 1, {MOUSE: 2, CAMERA: 1}),
    ("remove", 3, {CAMERA: 1}),
    ("remove", 5, {CAMERA: 1}),
    ("remove", None, {CAMERA: 1}),
])
def test_a_click_changes_one_line_by_the_change_it_names(conn, shop, ada, op, quantity, left):
    click(shop, ada, "o1", quantity=3)
    click(shop, ada, "o2", product_id=CAMERA)

    answer = click(shop, ada, "o3", op, quantity)

    assert answer["outcome"] == "applied"
    assert cart_lines(conn, "ada") == left
    assert {i["productId"]: i["quantity"] for i in answer["cart"]["items"]} == left


def test_the_answer_carries_the_whole_cart_with_totals(shop, ada):
    assert click(shop, ada, "o1", quantity=2)["cart"] == {
        "items": [{"productId": MOUSE, "name": "Pebble Mouse", "price": 19.99, "quantity": 2,
                   "lineTotal": 39.98}],
        "subtotal": 39.98, "shipping": 15.0, "total": 54.98,
    }


def test_a_product_id_is_read_in_any_case_and_spacing(conn, shop, ada):
    click(shop, ada, "o1", product_id=" Pebble-Mouse ")

    assert cart_lines(conn, "ada") == {MOUSE: 1}


def test_visitors_do_not_touch_each_other(conn, wf_repo, shop, ada):
    bob = join_visitor(wf_repo, "bob")
    click(shop, ada, "same-id", quantity=2)
    click(shop, bob, "same-id", quantity=5, thread_id="bob-t1")

    assert (cart_lines(conn, "ada"), cart_lines(conn, "bob")) == ({MOUSE: 2}, {MOUSE: 5})


def test_the_repository_answers_what_a_line_holds_and_how_much_was_removed(wf_repo, ada):
    def send(op_id, op, quantity):
        return wf_repo.click_cart(
            WS, participant_id="ada", thread_id="ada-t1", op_id=op_id, product_id=MOUSE,
            op=op, quantity=quantity, now=1000,
        )

    assert send("o1", "add", 5) == {"outcome": "applied", "quantity": 5}
    assert send("o2", "remove", 2) == {"outcome": "applied", "quantity": 3}
    assert send("o2", "remove", 2) == {"outcome": "repeat", "quantity": 3}
    assert wf_repo.remove_cart_line(WS, customer_id="ada", product_id=MOUSE, now=1001) == 3


def test_a_click_records_when_the_customer_the_cart_and_the_line_changed(conn, ada):
    click(services_on(conn, now=1000), ada, "o1")
    click(services_on(conn, now=2000), ada, "o2")

    assert raw(conn, "MATCH (c:Customer)-[:HAS_CART]->(k:Cart)-[:HAS_ITEM]->(i:CartItem) "
                     "RETURN c.createdAt, k.createdAt, k.updatedAt, i.addedAt, i.updatedAt"
               ) == [[1000, 1000, 2000, 1000, 2000]]


# ── a product without a price ─────────────────────────────────────────────────


@pytest.fixture
def unpriced(conn):
    """A damaged catalogue: the mouse has lost its price."""
    def lose():
        db.reference_graph(conn).query(
            "MATCH (p:Product {productId: $pid}) SET p.price = null", {"pid": MOUSE})
    return lose


def test_a_product_without_a_price_cannot_be_put_in_the_cart(conn, shop, ada, unpriced):
    unpriced()
    before = graph_image(conn)

    with pytest.raises(ValueError, match="price"):
        click(shop, ada, "o1")
    with pytest.raises(ValueError, match="price"):
        shop.add_cart_item(ada, product_id=MOUSE, quantity=1)

    assert graph_image(conn) == before


def test_a_line_that_lost_its_price_is_left_out_of_the_cart(conn, shop, ada, unpriced, caplog):
    """Neither free nor an error: `/shop/api/state` reads the cart on every poll."""
    click(services_on(conn, now=1000), ada, "o1", quantity=2)  # the older line, read first
    click(services_on(conn, now=2000), ada, "o2", product_id=CAMERA)
    unpriced()
    before = graph_image(conn)

    assert shop.get_cart(ada) == {
        "items": [{"productId": CAMERA, "name": "Dome Camera", "price": 63.19, "quantity": 1,
                   "lineTotal": 63.19}],
        "subtotal": 63.19, "shipping": 15.0, "total": 78.19,
    }
    assert [(r.levelname, MOUSE in r.getMessage()) for r in caplog.records] == [("ERROR", True)]
    assert graph_image(conn) == before

    set_price(conn, MOUSE, 19.99)
    assert {i["productId"]: i["quantity"] for i in shop.get_cart(ada)["items"]} == {
        MOUSE: 2, CAMERA: 1}


def test_a_cart_of_only_unpriced_lines_costs_nothing(shop, ada, unpriced):
    click(shop, ada, "o1")
    unpriced()

    assert shop.get_cart(ada) == {"items": [], "subtotal": 0.0, "shipping": 0.0, "total": 0.0}


@pytest.mark.parametrize(("op", "quantity", "product_id", "left"), [
    ("add", 1, CAMERA, {MOUSE: 2, CAMERA: 2}),
    ("remove", None, CAMERA, {MOUSE: 2}),
    ("remove", 1, MOUSE, {MOUSE: 1, CAMERA: 1}),
    ("remove", None, MOUSE, {CAMERA: 1}),
])
def test_clicks_beside_a_line_without_a_price_are_answered(
        conn, shop, ada, unpriced, op, quantity, product_id, left):
    click(shop, ada, "o1", quantity=2)
    click(shop, ada, "o2", product_id=CAMERA)
    unpriced()

    answer = click(shop, ada, "o3", op, quantity, product_id=product_id)

    assert (answer["outcome"], answer["cart"]) == ("applied", shop.get_cart(ada))
    assert cart_lines(conn, "ada") == left


def test_a_price_lost_after_the_click_was_saved_does_not_raise(conn, shop, ada, unpriced):
    staged = StagedConnection(conn).after("write", 1, unpriced)

    answer = click(services_on(staged), ada, "o1")

    staged.assert_all_steps_ran()
    assert (answer["outcome"], answer["cart"]["items"]) == ("applied", [])
    assert cart_lines(conn, "ada") == {MOUSE: 1}


# ── a click that must change nothing ──────────────────────────────────────────


@pytest.mark.parametrize("op", ["add", "remove"])
def test_an_unknown_product_is_answered_before_the_click_is_sent(conn, shop, ada, op):
    before = graph_image(conn)
    staged = StagedConnection(conn)

    answer = click(services_on(staged), ada, "o1", op, product_id="no-such-product")

    assert answer == {"outcome": "unknown_product", "cart": None}
    assert staged.writes() == []
    assert graph_image(conn) == before


@pytest.mark.parametrize("thread_id", ["ada-t0", "bob-t1", "", None])
def test_a_click_from_another_conversation_changes_nothing(conn, wf_repo, shop, ada, thread_id):
    join_visitor(wf_repo, "bob")
    click(shop, ada, "o1")
    before = graph_image(conn)

    answer = click(shop, ada, "o2", thread_id=thread_id)

    assert answer == {"outcome": "visit_reset", "cart": None}
    assert graph_image(conn) == before


def test_a_click_of_nobody_changes_nothing(conn, wf_repo, shop, ada):
    """An id that never joined, and a user who is no visitor (no token), even one that
    names a thread."""
    wf_repo.ensure_user(WS, user_id="staff", display_name="Staff")
    raw(conn, "MATCH (u:User {userId: 'staff'}) SET u.threadId = 'staff-t1'")
    before = graph_image(conn)

    for actor, thread_id in (("ghost", "ghost-t1"), ("staff", "staff-t1")):
        ctx = type(ada)(ws=WS, actor=actor)
        assert click(shop, ctx, "o1", thread_id=thread_id) == {
            "outcome": "no_visitor", "cart": None,
        }
    assert graph_image(conn) == before


@pytest.mark.parametrize("bad", [
    {"op_id": ""}, {"op_id": None}, {"op_id": 7}, {"op_id": "x" * 65},
    {"op_id": "a\x00b"}, {"op_id": "a\nb"}, {"op_id": "a\x7f"},
    {"op": "set"}, {"op": "ADD"}, {"op": None},
    {"quantity": 0}, {"quantity": -1}, {"quantity": 21}, {"quantity": 1.5},
    {"quantity": "2"}, {"quantity": True}, {"quantity": None},  # None only with "remove"
    {"op": "remove", "quantity": 0}, {"op": "remove", "quantity": 21},
])
def test_a_malformed_click_raises_and_writes_nothing(conn, shop, ada, bad):
    before = graph_image(conn)
    good = {"op_id": "o1", "thread_id": "ada-t1", "product_id": MOUSE, "op": "add", "quantity": 1}

    with pytest.raises(ValueError, match=f"^{next(reversed(bad))}"):
        shop.click_cart(ada, **{**good, **bad})

    assert graph_image(conn) == before


def test_the_longest_op_id_and_the_largest_quantity_are_accepted(conn, shop, ada):
    assert click(shop, ada, "x" * 64, quantity=20)["outcome"] == "applied"
    assert cart_lines(conn, "ada") == {MOUSE: 20}


def test_an_answer_the_query_should_never_give_raises(ada):
    """`invalid` is a programming error, never an outcome for a page to interpret."""

    class Graph:
        def query(self, *_args, **_kwargs):
            return type("Result", (), {"result_set": [["invalid", 0]]})()

        def ro_query(self, *_args, **_kwargs):
            return type("Result", (), {"result_set": [[MOUSE, "Pebble Mouse", 19.99]]})()

    conn = type("Conn", (), {"select_graph": lambda self, name: Graph()})()
    with pytest.raises(RuntimeError, match="invalid"):
        click(services_on(conn), ada, "o1")


# ── the same click twice ──────────────────────────────────────────────────────


@pytest.mark.parametrize(("op", "quantity", "left"), [
    ("add", 1, 4), ("remove", 1, 2), ("remove", None, 0),
])
def test_the_same_op_id_twice_is_applied_once(conn, shop, ada, op, quantity, left):
    click(shop, ada, "o1", quantity=3)
    click(shop, ada, "o2", op, quantity)
    before = graph_image(conn)

    answer = click(shop, ada, "o2", op, quantity)

    assert answer == {"outcome": "repeat", "cart": shop.get_cart(ada)}
    assert cart_lines(conn, "ada").get(MOUSE, 0) == left
    assert graph_image(conn) == before


@pytest.mark.parametrize(("op", "quantity", "left"), [
    ("add", 1, 4), ("remove", 1, 2), ("remove", None, 0),
])
def test_the_same_op_id_arriving_while_the_first_is_on_its_way(
        conn, shop, ada, op, quantity, left):
    """The page retried and the first request was still under way: the retry gets in just
    before the first one's write. Reading the known ids and then writing would do both."""
    click(shop, ada, "o1", quantity=3)
    inner = []
    staged = StagedConnection(conn).before(
        "write", 1, lambda: inner.append(click(shop, ada, "o2", op, quantity)["outcome"]))

    outer = click(services_on(staged), ada, "o2", op, quantity)

    staged.assert_all_steps_ran()
    assert (inner, outer["outcome"]) == (["applied"], "repeat")
    assert cart_lines(conn, "ada").get(MOUSE, 0) == left


def test_the_first_two_clicks_of_a_visitor_at_the_same_moment(conn, shop, ada):
    """Neither finds a customer or a cart: still one of each, and both changes."""
    staged = StagedConnection(conn).before("write", 1, lambda: click(shop, ada, "o1"))

    click(services_on(staged), ada, "o2")

    staged.assert_all_steps_ran()
    assert cart_lines(conn, "ada") == {MOUSE: 2}
    assert raw(conn, "MATCH (n) WHERE n:Customer OR n:Cart RETURN count(n)") == [[2]]


def test_a_repeat_is_known_after_the_cart_was_emptied(conn, shop, ada):
    click(shop, ada, "o1", quantity=2)
    shop.clear_cart(ada)

    assert click(shop, ada, "o1", quantity=2)["outcome"] == "repeat"
    assert cart_lines(conn, "ada") == {}


def test_the_last_200_op_ids_are_known(conn, shop, ada):
    click(shop, ada, "first")
    raw(conn, "MATCH (k:Cart {customerId: 'ada'}) "
              "SET k.opIds = [n IN range(1, 200) | 'op-' + toString(n)]")

    assert click(shop, ada, "op-1")["outcome"] == "repeat"   # the oldest of 200
    assert click(shop, ada, "op-201")["outcome"] == "applied"

    stored = raw(conn, "MATCH (k:Cart {customerId: 'ada'}) RETURN k.opIds")[0][0]
    assert (len(stored), stored[0], stored[-1]) == (200, "op-2", "op-201")
    assert click(shop, ada, "op-2")["outcome"] == "repeat"
    assert click(shop, ada, "op-1")["outcome"] == "applied"  # forgotten: the documented limit
    assert cart_lines(conn, "ada") == {MOUSE: 3}


# ── an answer lost after the click was saved ──────────────────────────────────


@pytest.mark.parametrize("error", [RedisConnectionError, RedisTimeoutError])
@pytest.mark.parametrize("lost_at", [("write", 1), ("read", 1), ("catalog", 2)])
@pytest.mark.parametrize(("op", "quantity", "left"), [
    ("add", 1, 4), ("remove", 1, 2), ("remove", None, 0),
])
def test_a_click_saved_but_not_answered_is_not_done_again_by_its_retry(
        conn, shop, ada, op, quantity, left, lost_at, error):
    """Lost with the write's answer, or with either read of the cart that follows it."""
    click(shop, ada, "o1", quantity=3)
    click(shop, ada, "o2", product_id=CAMERA)
    staged = StagedConnection(conn).after(*lost_at, raises(error))
    with pytest.raises(error):
        click(services_on(staged), ada, "o3", op, quantity)
    staged.assert_all_steps_ran()

    retry = click(shop, ada, "o3", op, quantity)

    assert retry["outcome"] == "repeat"
    assert cart_lines(conn, "ada").get(MOUSE, 0) == left
    assert {i["productId"]: i["quantity"] for i in retry["cart"]["items"]}.get(MOUSE, 0) == left


def test_a_click_that_never_arrived_is_done_by_its_retry(conn, shop, ada):
    staged = StagedConnection(conn).before("write", 1, raises(RedisConnectionError))
    with pytest.raises(RedisConnectionError):
        click(services_on(staged), ada, "o1")

    assert click(shop, ada, "o1")["outcome"] == "applied"
    assert cart_lines(conn, "ada") == {MOUSE: 1}


def test_a_late_retry_of_a_removal_leaves_what_came_after_it(conn, shop, ada):
    """The removal found nothing to remove, and still counts as done."""
    staged = StagedConnection(conn).after("write", 1, raises(RedisTimeoutError))
    with pytest.raises(RedisTimeoutError):
        click(services_on(staged), ada, "o1", "remove", None)
    shop.add_cart_item(ada, product_id=MOUSE, quantity=2)

    assert click(shop, ada, "o1", "remove", None)["outcome"] == "repeat"
    assert cart_lines(conn, "ada") == {MOUSE: 2}


# ── removing a whole line by asking the agent ─────────────────────────────────


def test_a_whole_line_is_removed_in_one_write_and_no_cart_read(conn, shop, ada):
    click(shop, ada, "o1", quantity=3)
    click(shop, ada, "o2", product_id=CAMERA)
    staged = StagedConnection(conn)

    row = services_on(staged, now=5000).remove_cart_item(ada, product_id=MOUSE)

    assert row == {"removed": True, "productId": MOUSE, "name": "Pebble Mouse", "quantity": 0}
    assert cart_lines(conn, "ada") == {CAMERA: 1}
    assert [kind for _graph, kind, *_ in staged.sent] == ["catalog", "write"]
    assert raw(conn, "MATCH (k:Cart) RETURN k.updatedAt") == [[5000]]


def test_removing_a_line_that_is_not_there_changes_nothing(conn, shop, ada):
    before_any_cart = graph_image(conn)
    nothing = {"removed": False, "productId": CAMERA, "name": "Dome Camera"}
    assert shop.remove_cart_item(ada, product_id=CAMERA) == nothing
    assert graph_image(conn) == before_any_cart

    click(shop, ada, "o1")
    before = graph_image(conn)
    assert shop.remove_cart_item(ada, product_id=CAMERA) == nothing
    assert graph_image(conn) == before


# ── a click between the agent's cart read and its write ───────────────────────
#
# The agent looks at the cart (2 mice), then acts; the visitor clicks in between, at the last
# moment before one of the agent's writes. Both changes must count, the click first.

AGENT_ACTIONS = {
    "add 1": (AddToCartTool, {"productId": MOUSE, "quantity": 1}, 3),
    "remove 1": (RemoveFromCartTool, {"productId": MOUSE, "quantity": 1}, 1),
    "remove line": (RemoveFromCartTool, {"productId": MOUSE}, 1),
    "clear": (ClearCartTool, {}, 1),
}
CLICKS = {"+1": ("add", 1), "-1": ("remove", 1), "line": ("remove", None)}
LEFT = {
    ("add 1", "+1"): 4, ("add 1", "-1"): 2, ("add 1", "line"): 1,
    ("remove 1", "+1"): 2, ("remove 1", "-1"): 0, ("remove 1", "line"): 0,
    ("remove line", "+1"): 0, ("remove line", "-1"): 0, ("remove line", "line"): 0,
    ("clear", "+1"): 0, ("clear", "-1"): 0, ("clear", "line"): 0,
}


@pytest.mark.parametrize(
    ("action", "write"),
    [(name, n) for name, (_t, _a, writes) in AGENT_ACTIONS.items()
     for n in range(1, writes + 1)],
)
@pytest.mark.parametrize("clicked", CLICKS)
def test_a_click_between_the_agents_read_and_its_write_counts(
        conn, shop, ada, action, write, clicked):
    click(shop, ada, "o1", quantity=2)
    op, quantity = CLICKS[clicked]
    staged = StagedConnection(conn).before(
        "write", write, lambda: click(shop, ada, "o2", op, quantity))
    agent = services_on(staged)
    tool, arguments, writes = AGENT_ACTIONS[action]

    seen = json.loads(ViewCartTool(agent).run({}, ctx=ada, run={}))
    tool(agent).run(arguments, ctx=ada, run={})

    staged.assert_all_steps_ran()
    assert [i["quantity"] for i in seen["items"]] == [2]
    assert len(staged.writes()) == writes  # a write added later needs its own case here
    assert cart_lines(conn, "ada").get(MOUSE, 0) == LEFT[action, clicked]


def test_a_click_on_another_product_survives_the_agents_whole_line_removal(conn, shop, ada):
    click(shop, ada, "o1", quantity=2)
    staged = StagedConnection(conn).before(
        "write", 1, lambda: click(shop, ada, "o2", product_id=CAMERA))

    services_on(staged).remove_cart_item(ada, product_id=MOUSE)

    staged.assert_all_steps_ran()
    assert cart_lines(conn, "ada") == {CAMERA: 1}


@pytest.mark.parametrize(("clicked", "agent", "left"), [
    ("+1", lambda svc, ctx: svc.add_cart_item(ctx, product_id=MOUSE, quantity=1), 4),
    ("+1", lambda svc, ctx: svc.remove_cart_item(ctx, product_id=MOUSE), 1),
    ("-1", lambda svc, ctx: svc.add_cart_item(ctx, product_id=MOUSE, quantity=1), 2),
    ("line", lambda svc, ctx: svc.add_cart_item(ctx, product_id=MOUSE, quantity=1), 0),
])
def test_the_agent_acting_while_a_click_is_on_its_way_counts(
        conn, shop, ada, clicked, agent, left):
    """The other way round: the agent's change lands just before the click's write."""
    click(shop, ada, "o1", quantity=2)
    staged = StagedConnection(conn).before("write", 1, lambda: agent(shop, ada))

    click(services_on(staged), ada, "o2", *CLICKS[clicked])

    staged.assert_all_steps_ran()
    assert cart_lines(conn, "ada").get(MOUSE, 0) == left


def test_a_click_while_the_cart_is_being_read_leaves_a_consistent_answer(conn, shop, ada):
    """`get_cart` reads the lines, then the prices. A click in between is not in this
    answer, but its amounts belong to its lines."""
    click(shop, ada, "o1", quantity=2)
    staged = StagedConnection(conn).after("read", 1, lambda: click(shop, ada, "o2"))

    cart = services_on(staged).get_cart(ada)

    staged.assert_all_steps_ran()
    assert ([i["quantity"] for i in cart["items"]], cart["total"]) == ([2], 54.98)
    assert cart_lines(conn, "ada") == {MOUSE: 3}


# ── a click that meets a reset ────────────────────────────────────────────────


def _reset_mine(conn):
    status = Repository(conn).reset_participant(
        WS, participant_id="ada", new_thread_id=NEW_THREAD, thread_title="Shop", now=2000)
    assert status["scoped"] is True


def _reset_everyone(conn):
    assert Repository(conn).reset_all_participants(WS)["userCount"] == 1


RESETS = {"mine": (_reset_mine, "visit_reset"), "everyone": (_reset_everyone, "no_visitor")}


@pytest.fixture(params=RESETS)
def reset(request):
    return RESETS[request.param]


@pytest.mark.parametrize("op", ["add", "remove"])
@pytest.mark.parametrize("cart_before", [True, False])
def test_a_reset_just_before_the_clicks_write(conn, shop, ada, reset, op, cart_before):
    run_reset, refused = reset
    if cart_before:
        click(shop, ada, "o1", quantity=2)
    staged = StagedConnection(conn).before("write", 1, lambda: run_reset(conn))

    answer = click(services_on(staged), ada, "o2", op)

    staged.assert_all_steps_ran()
    assert answer == {"outcome": refused, "cart": None}
    assert cart_leftovers(conn) == 0
    # …and the page's retry of the same click, with the conversation it came from
    assert click(shop, ada, "o2", op) == {"outcome": refused, "cart": None}
    assert cart_leftovers(conn) == 0


@pytest.mark.parametrize("op", ["add", "remove"])
def test_a_reset_just_after_the_clicks_write(conn, shop, ada, reset, op):
    """The click got in first; the reset takes it away, and its retry changes nothing."""
    run_reset, refused = reset
    staged = StagedConnection(conn).after("write", 1, lambda: run_reset(conn))

    answer = click(services_on(staged), ada, "o1", op)

    staged.assert_all_steps_ran()
    assert answer["outcome"] == "applied"
    assert answer["cart"]["items"] == []  # read after the reset: the cart as it is now
    assert cart_leftovers(conn) == 0
    assert click(shop, ada, "o1", op) == {"outcome": refused, "cart": None}
    assert cart_leftovers(conn) == 0


def test_a_click_lost_before_a_reset_and_retried_after_it(conn, shop, ada, reset):
    run_reset, refused = reset
    staged = StagedConnection(conn).after("write", 1, raises(RedisTimeoutError))
    with pytest.raises(RedisTimeoutError):
        click(services_on(staged), ada, "o1")
    run_reset(conn)

    assert click(shop, ada, "o1") == {"outcome": refused, "cart": None}
    assert cart_leftovers(conn) == 0


def test_a_click_just_before_the_resets_write_goes_with_it(conn, shop, ada, reset):
    run_reset, _refused = reset
    staged = StagedConnection(conn).before("write", 1, lambda: click(shop, ada, "o1"))

    run_reset(staged)

    staged.assert_all_steps_ran()
    assert cart_leftovers(conn) == 0


def test_the_new_conversation_after_a_reset_works(conn, shop, ada):
    click(shop, ada, "o1", quantity=5)
    _reset_mine(conn)

    assert click(shop, ada, "o1", thread_id=NEW_THREAD)["outcome"] == "applied"
    assert cart_lines(conn, "ada") == {MOUSE: 1}


# ── plans, on the text the methods send ───────────────────────────────────────


@pytest.mark.parametrize("with_cart", [True, False])
@pytest.mark.parametrize("quantity", [1, None])
def test_a_click_starts_from_indexes(conn, shop, ada, with_cart, quantity):
    if with_cart:
        click(shop, ada, "o1")
    staged = StagedConnection(conn)
    click(services_on(staged), ada, "o2", "remove", quantity)

    plan = plan_of(conn, staged, "write")

    for anchor in ("(u:User)", "(k0:Cart)", "(c:Customer)"):
        assert any(f"Node By Index Scan | {anchor}" in line for line in plan), (anchor, plan)


def test_removing_a_whole_line_starts_from_an_index(conn, shop, ada):
    click(shop, ada, "o1")
    staged = StagedConnection(conn)
    services_on(staged).remove_cart_item(ada, product_id=MOUSE)

    plan = plan_of(conn, staged, "write")

    assert any("Node By Index Scan | (cart:Cart)" in line for line in plan), plan
