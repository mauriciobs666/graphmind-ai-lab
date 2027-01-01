"""Who writes the shop's reply (`docs/plans/cyber-storefront.md` §3.6 c, d1, d2; §3.10): what is
about the visitor's cart, order or address, the shop alone; else the agent, up to the first
sentence about them. The harness is that of `test_shop_turn`: real services, tools and graph, and
a scripted model."""

from __future__ import annotations

import json

import pytest
import shop_graph_helpers as graph
import test_shop_turn as shop_turn_tests
from test_shop_turn import (
    ADDRESS,
    ASK_ADDRESS,
    ASK_ORDER,
    CART_MOUSE,
    CLEAR,
    HUB,
    KEYBOARD,
    LANGUAGES,
    MOUSE,
    NAMES,
    ORDER,
    PAD,
    SSD,
    VIEW,
    Plain,
    Shop,
    add,
    lookup,
    remove,
    save,
)

from falkorchat import shop_replies, shop_turn
from falkorchat.proof_defs import SALESPERSON_DEF
from falkorchat.tools import build_builtin_registry

catalogue, checks, shop = (
    shop_turn_tests.catalogue, shop_turn_tests.checks, shop_turn_tests.shop)

VIEW_ORDER = [("view_order", {})]
PROFILE = [("get_profile", {})]
FALLBACK = "I could not answer that. Could you ask it another way?"
CART_EMPTY = "Your cart is empty."
ADDRESS_LINE = f"Delivery address for your next order: {ADDRESS}"
THANKS = "Thank you for your order! If you need anything else, just write."
LINES_MOUSE = ("- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nShipping: $15.00\n"
               "Total: $44.99")
LAST_MOUSE = (f"Your last order:\n{LINES_MOUSE}\nStatus: Placed\n"
              "You can cancel it on the order page.")
RECEIPT_MOUSE = f"Order placed:\n{LINES_MOUSE}\nDelivery address: {ADDRESS}\n{THANKS}"
PAGE_MOUSE = "Wireless Mouse Pro: $29.99"


def named(product_id, quantity=None):
    more = {} if quantity is None else {"quantity": quantity}
    return {"productId": product_id, **more}


def post(text="", about=None, ask=None, products=None):
    """`products`: ids, or `(id, quantity)`, or what else the agent may write. An id alone means
    1 with `add`, as an agent has to say it."""
    if isinstance(products, list):
        products = [named(*p) if isinstance(p, tuple) else
                    named(p, 1 if ask == "add" else None) if isinstance(p, str) else p
                    for p in products]
    declared = {"about": about, "ask": ask, "askProducts": products}
    return [("post_message", {"text": text, **{k: v for k, v in declared.items()
                                               if v is not None}})]


#: Every kind of own words: none, right, wrong, about the cart, a question for the order,
#: courtesy, plain text, declared as something else, or as what it is.
WORDS = {
    "silent": Plain(""), "right": "Zebra is a good choice.",
    "wrong name": "The Zebra Mouse XL costs $3.", "cart": "Zebra: your cart has 7 items.",
    "order": "Zebra. Shall I place this order?", "courtesy": "Sure!",
    "plain": Plain("Zebra it is."),
    "product": post("Zebra is wireless.", "product"), "shop": post("Zebra!", "shop"),
    "declared": post("Zebra: 7 items.", "cart_order_address"), "nonsense": post("Zebra.", "x"),
}


def _alone(shop):
    return shop.record.of("reply")[-1]["alone"]


def _checks(shop):
    return shop.record.of("check")


def _place(shop, *products):
    """An order that the visitor has already placed."""
    shop.save_address()
    for product_id in products or (MOUSE,):
        shop.click(product_id)
    shop.checkout()
    shop.say("yes", ORDER)
    assert shop.cart == {}


# ── rows 1 and 2: the shop alone, whatever the agent writes ──────────────────

ROWS = {
    # what is there before, the calls, the reply, why
    "add": ({}, [add(MOUSE)], f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}", "acted"),
    "remove": ({PAD: 1, MOUSE: 1}, [remove(PAD)],
               f"Removed Gaming Mouse Pad XL\n\n{CART_MOUSE}", "acted"),
    "remove nothing": ({MOUSE: 1}, [remove(PAD)],
                       f"{CART_MOUSE}\n\nGaming Mouse Pad XL: $19.99", "acted"),
    "clear": ({MOUSE: 1}, [CLEAR], f"Removed all products\n\n{CART_EMPTY}", "acted"),
    "address": ({}, [save(ADDRESS)], ADDRESS_LINE, "acted"),
    "order held": ({MOUSE: 1}, [ORDER], f"{CART_MOUSE}\n\n{ASK_ADDRESS}", "acted"),
    "order of nothing": ({}, [ORDER], CART_EMPTY, "acted"),
    "held addition": ({MOUSE: 1}, [add(MOUSE)],
                      f"{PAGE_MOUSE}\n\nYou already have 1 × Wireless Mouse Pro. Add 1 more?",
                      "acted"),
    "view": ({MOUSE: 1}, [VIEW], CART_MOUSE, "looked"),
    "view nothing": ({}, [VIEW], CART_EMPTY, "looked"),
    "view no order": ({MOUSE: 1}, [VIEW_ORDER], "You have no order yet.", "looked"),
    "no address": ({MOUSE: 1}, [PROFILE], "No delivery address is saved.", "looked"),
}


@pytest.mark.parametrize("words", WORDS)
@pytest.mark.parametrize("row", ROWS)
def test_the_shop_alone_writes_after_a_change_or_a_look(shop, row, words):
    cart, calls, reply, why = ROWS[row]
    for product_id, quantity in cart.items():
        shop.click(product_id, quantity)
    assert shop.say("ok then", *calls, WORDS[words]) == reply
    assert (_alone(shop), shop.record.of("reply")[-1]["ownWords"]) == (
        "declared" if why == "looked" and words == "declared" else why, "")
    assert "Zebra" not in (shop.rows[-1].get("agentText") or "")


@pytest.mark.parametrize("words", ["Your cart has 7 items.", "Zebra."])
def test_a_declared_message_is_the_shops_and_shows_all_there_is(shop, words):
    declared = post(words, "cart_order_address")
    assert shop.say("and now?", declared) == CART_EMPTY
    assert _alone(shop) == "declared"
    shop.click(MOUSE)
    assert shop.say("and now?", declared) == CART_MOUSE
    shop.save_address()
    assert shop.say("and now?", declared) == f"{CART_MOUSE}\n\n{ADDRESS_LINE}"
    shop.checkout()
    shop.say("yes", ORDER)
    assert shop.say("and now?", declared) == f"{LAST_MOUSE}\n\n{ADDRESS_LINE}"
    shop.click(MOUSE)
    assert shop.say("and now?", declared) == f"{LAST_MOUSE}\n\n{CART_MOUSE}\n\n{ADDRESS_LINE}"


@pytest.mark.parametrize("words", ["Your cart has 7 items.", "Sure! Your order is on its way."])
def test_words_of_which_nothing_is_left_are_the_shops_to_answer(shop, words):
    shop.click(MOUSE)
    assert shop.say("and now?", words) == CART_MOUSE
    assert _alone(shop) == "nothing left"
    [check] = _checks(shop)
    assert (check["leftOut"], check["cutEnd"], check["original"]) == (words, None, words)


def test_the_products_of_the_turn_stand_below_what_the_shop_answers(shop):
    shop.click(MOUSE)
    assert shop.say("and now?", lookup(PAD), "Your cart has 7 items.") == (
        f"{CART_MOUSE}\n\nGaming Mouse Pad XL: $19.99")


@pytest.mark.parametrize("about", ["product", "shop", "cart_order_address", "x", 7, None])
@pytest.mark.parametrize(("look", "reply"), [
    (VIEW, CART_MOUSE), (VIEW_ORDER, "You have no order yet."),
    (PROFILE, "No delivery address is saved.")])
def test_a_declaration_never_lets_words_through_after_a_look(shop, look, reply, about):
    """"That comes to $64.99 altogether" is known to no word table."""
    shop.click(MOUSE)
    assert shop.say("how much?", lookup(PAD), look,
                    post("That comes to $44.99 altogether.", about)) == (
        f"{reply}\n\nGaming Mouse Pad XL: $19.99")


@pytest.mark.parametrize("about", ["product", "shop", "x", None])
def test_a_second_message_cannot_take_a_declaration_back(shop, about):
    shop.click(MOUSE)
    assert shop.say("how much?", post("$44.99.", "cart_order_address"),
                    post("Zebra is wireless.", about)) == CART_MOUSE
    assert [check["leftOut"] for check in _checks(shop)] == ["$44.99.", "Zebra is wireless."]


def test_a_second_message_after_one_without_words_left_is_the_shops_too(shop):
    shop.click(MOUSE)
    assert shop.say("how much?", "Your cart has 7 items.", "Done.") == CART_MOUSE


def test_plain_text_after_a_message_kept_back_is_no_answer(shop):
    shop.click(MOUSE)
    assert shop.say("how much?", "Your cart has 7 items.", Plain("Answered.")) == CART_MOUSE
    assert "the shop answers the customer itself" in shop.told()
    assert [(check["original"], check["leftOut"]) for check in _checks(shop)] == [
        ("Your cart has 7 items.",) * 2, ("Answered.",) * 2]


def test_plain_text_after_an_answer_and_a_message_kept_back_is_in_the_record(shop):
    shop.turn("is it wireless? then add it", lookup(MOUSE), "Yes, it is.",
              [("add_to_cart", {"productId": MOUSE})], "Added!", Plain("It is $44.99 in all."))
    assert len(shop.posted) == 2
    assert [check["leftOut"] for check in _checks(shop)] == [
        None, "Added!", "It is $44.99 in all."]


# ── one message, at the end ──────────────────────────────────────────────────

def test_two_changes_with_a_message_between_them_are_told_once(shop):
    assert shop.say("a mouse and a pad", add(MOUSE), "Added the mouse!", add(PAD), "And the pad!"
                    ) == ("Added 1 × Wireless Mouse Pro\nAdded 1 × Gaming Mouse Pad XL\n\n"
                          "Your cart:\n- 1 × Wireless Mouse Pro: $29.99\n"
                          "- 1 × Gaming Mouse Pad XL: $19.99\nSubtotal: $49.98\n"
                          "Shipping: $15.00\nTotal: $64.98\nMissing for free shipping: $100.02")


def test_an_answer_posted_before_a_change_stays_and_the_change_is_told_once(shop):
    assert shop.turn("is it wireless? then add it", lookup(MOUSE), "Yes, it is.",
                     [("add_to_cart", {"productId": MOUSE})], "Added!") == [
        f"{PAGE_MOUSE}\n\nYes, it is.", f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"]
    assert [r["alone"] for r in shop.record.of("reply")] == [None, "acted"]


@pytest.mark.parametrize("words", [None, "Added!", post("Added!", "cart_order_address")])
def test_a_model_that_fails_after_a_change_costs_the_visitor_nothing(shop, words):
    steps = [add(MOUSE), *([words] if words else []), RuntimeError("model down")]
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("add a mouse", *steps)
    assert shop.posted == [f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"]
    assert _alone(shop) == "acted"


@pytest.mark.parametrize(("steps", "posted"), [
    ([VIEW], [CART_MOUSE]), (["Your cart has 7 items."], [CART_MOUSE]),
    ([post("", "cart_order_address")], [CART_MOUSE]), ([], []),
    ([lookup(PAD)], ["Gaming Mouse Pad XL: $19.99"])])
def test_a_model_that_fails_after_the_reply_became_the_shops(shop, steps, posted):
    shop.click(MOUSE)
    with pytest.raises(RuntimeError, match="model down"):
        shop.turn("and now?", *steps, RuntimeError("model down"))
    assert shop.posted == posted


class Outage:
    """The calls of the services that fail once the end of the turn begins, by their number."""

    WRITES = ("post_agent_answer", "save_shown_summary")
    CALLS = ("get_cart", "get_profile", "get_current_order", "read_thread", *WRITES)

    def __init__(self, shop, monkeypatch, failing, *, saved):
        self.count, self._on = 0, False
        for name in self.CALLS:
            real = getattr(shop.services, name)

            def call(*args, _real=real, _name=name, **kwargs):
                if not self._on:
                    return _real(*args, **kwargs)
                self.count += 1
                if self.count in failing:
                    if saved and _name in self.WRITES:      # done, and only the answer is lost
                        _real(*args, **kwargs)
                    raise ConnectionError(f"call {self.count}: {_name}")
                return _real(*args, **kwargs)
            monkeypatch.setattr(shop.services, name, call)
        finish = shop.policy.finish

        def begun(*args, **kwargs):
            self._on = True
            return finish(*args, **kwargs)
        monkeypatch.setattr(shop.policy, "finish", begun)

    def over(self):
        self._on = False


@pytest.mark.parametrize("saved", [False, True], ids=["not done", "done, answer lost"])
@pytest.mark.parametrize("in_a_row", [1, 2])
@pytest.mark.parametrize("end", [[], ["Done!"], [RuntimeError("model down")]],
                         ids=["silent", "words", "model fails"])
@pytest.mark.parametrize("what", ["addition", "order"])
def test_the_facts_are_told_once_whichever_call_at_the_end_fails(
        catalogue, checks, what, end, in_a_row, saved):
    """The visitor's product is in the cart, or the order is placed: `finish` alone tells him."""
    first, reached = 1, True
    while reached:
        shop = Shop(catalogue, checks, visitor=f"v{first}")
        if what == "order":
            shop.save_address()
            shop.click(MOUSE)
            shop.checkout()
        with pytest.MonkeyPatch.context() as patch:
            outage = Outage(shop, patch, range(first, first + in_a_row), saved=saved)
            steps = ORDER if what == "order" else add(MOUSE)
            seen = len(shop.rows)
            try:
                shop.turn("yes" if what == "order" else "add a mouse", steps, *end)
            except (ConnectionError, RuntimeError):
                pass
            outage.over()
            posted = [row["text"] for row in shop.rows[seen + 1:]]
        assert posted == [RECEIPT_MOUSE if what == "order"
                          else f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}"], first
        reached, first = outage.count >= first, first + 1
    assert first > 4, "the control: several calls were made, and each failed once"


@pytest.mark.parametrize("saved", [False, True], ids=["not done", "done, answer lost"])
@pytest.mark.parametrize(("open_question", "steps"), [
    (True, [VIEW]), (True, [PROFILE]), (False, [VIEW]), (False, [VIEW_ORDER]),
    (False, [post("x", "cart_order_address")]), (False, ["Your cart has 7 items."]),
    (False, [post("x", "cart_order_address", "which", [MOUSE, PAD])]),
    (True, [post("x", "cart_order_address", "address")]), (True, [save("5 Oak Road")]),
    (False, [ORDER]), (False, [add(MOUSE)]), (False, [CLEAR, VIEW]),
    (False, [lookup(PAD), post("It is wide.", "product", "add", [PAD])]),
    (False, [lookup(PAD), "It is wide.", [("add_to_cart", {"productId": PAD})]])],
    ids=["view, open", "profile, open", "view", "view order", "declared", "nothing left",
         "declared, which", "declared, address", "address, open", "order held", "addition held",
         "cleared", "the agent's words", "words, then an addition"])
def test_every_reply_comes_once_whichever_call_at_the_end_fails(
        catalogue, checks, open_question, steps, saved):
    def visitor(name):
        shop = Shop(catalogue, checks, visitor=name)
        shop.save_address()
        shop.click(MOUSE)
        if open_question:
            shop.checkout()
        return shop
    wanted = visitor("control").turn("x", *steps)
    first, reached = 1, True
    while reached:
        shop = visitor(f"v{first}")
        with pytest.MonkeyPatch.context() as patch:
            outage, seen = Outage(shop, patch, [first], saved=saved), len(shop.rows)
            try:
                shop.turn("x", *steps)
            except ConnectionError:
                pass
            outage.over()
            assert [row["text"] for row in shop.rows[seen + 1:]] == wanted, first
        reached, first = outage.count >= first, first + 1
    assert first > 3


# ── the blocks ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("status", ["placed", "fulfilled", "delivered", "cancelled"])
def test_cancelling_shows_the_order_with_its_status(shop, status):
    _place(shop)
    order_id = shop.services.get_current_order(shop.ctx)["orderId"]
    for transition in {"placed": [], "fulfilled": ["fulfill"], "cancelled": ["cancel"],
                       "delivered": ["fulfill", "deliver"]}[status]:
        shop.services.advance_order(shop.ctx, order_id=order_id, transition=transition)
    text = shop.say("cancel my order", VIEW_ORDER, "I've cancelled it.")
    assert text == shop_replies.last_order_block(
        shop.services.get_current_order(shop.ctx), "en")
    assert ("You can cancel it on the order page." in text) is (status == "placed")
    assert shop.rows[-1]["shopFacts"] == "last order shown" and shop.rows[-1]["agentText"] == ""


@pytest.mark.parametrize("call", [VIEW, ORDER], ids=["view", "order"])
def test_an_empty_cart_comes_with_the_last_order(shop, call):
    _place(shop)
    assert shop.say("my order?", call) == f"{LAST_MOUSE}\n\n{CART_EMPTY}"
    assert shop.rows[-1]["shopFacts"] == "last order shown | cart is empty"


@pytest.mark.parametrize("calls", [
    [CLEAR, VIEW], [VIEW, CLEAR], [remove(MOUSE), VIEW], [remove(MOUSE), ORDER]],
    ids=["clear, view", "view, clear", "remove, view", "remove, order"])
def test_a_cart_emptied_in_this_turn_comes_without_the_last_order(shop, calls):
    _place(shop)
    shop.click(MOUSE)
    text = shop.say("empty my cart", *calls)
    assert text.endswith(f"\n\n{CART_EMPTY}") and "last order" not in text


def test_emptying_an_empty_cart_does_not_bring_up_the_last_order_either(shop):
    _place(shop)
    assert shop.say("empty my cart", CLEAR, VIEW) == CART_EMPTY


def test_the_last_order_is_shown_when_it_is_asked_for_beside_a_change(shop):
    _place(shop)
    shop.click(MOUSE)
    assert "Your last order:" in shop.say("empty it, and my order?", CLEAR, VIEW_ORDER)


def test_a_receipt_stands_without_the_last_order(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    assert shop.say("yes", ORDER, VIEW_ORDER, VIEW, PROFILE, "Thanks!") == RECEIPT_MOUSE
    assert shop.rows[-1]["shopFacts"] == "order placed, receipt shown"


def test_a_last_order_can_be_ordered_again_with_what_the_tool_returns(shop):
    _place(shop, MOUSE, PAD)
    shop.say("the same again", VIEW_ORDER)
    lines = json.loads(shop.told())["lines"]
    assert {(line["productId"], line["quantity"]) for line in lines} == {(MOUSE, 1), (PAD, 1)}


def test_another_address_after_the_order_is_for_the_next_one(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    assert shop.say("yes, and send the next one to 5 Oak Road", ORDER, save("5 Oak Road")) == (
        f"{RECEIPT_MOUSE}\n\nDelivery address for your next order: 5 Oak Road")
    assert shop.rows[-1]["shopFacts"] == "order placed, receipt shown | address saved"


def test_a_saved_address_is_not_told_beside_the_question_that_shows_it(shop):
    shop.click(MOUSE)
    assert shop.say("order it to my place", save(ADDRESS), ORDER) == (
        f"{CART_MOUSE}\n\n{ASK_ORDER}")


def test_a_name_that_is_saved_changes_nothing_the_shop_shows(shop):
    assert shop.say("I'm Ada", [("save_profile", {"name": "Ada"})], "Nice to meet you!") == (
        "Nice to meet you!")


def test_all_blocks_in_their_order(shop):
    _place(shop)
    shop.click(MOUSE)
    text = shop.say("everything", lookup(PAD),
                    [("filter_products", {"category": "Audio"})], PROFILE, VIEW, VIEW_ORDER)
    heads = [block.splitlines()[0] for block in text.split("\n\n")]
    assert heads == ["Your last order:", "Your cart:", ADDRESS_LINE,
                     "- Bluetooth Speaker Mini: $49.99", "Gaming Mouse Pad XL: $19.99"]
    assert shop.rows[-1]["shopFacts"].startswith("last order shown | cart shown | address shown | ")


@pytest.mark.parametrize(("steps", "short"), [
    ([save(ADDRESS)], "address saved"), ([PROFILE], "no address saved"),
    ([VIEW_ORDER], "no order yet"), ([VIEW], "cart is empty")])
def test_the_short_forms(shop, steps, short):
    shop.say("x", *steps)
    assert (shop.rows[-1]["shopFacts"], shop.rows[-1]["agentText"]) == (short, "")


# ── while a question for the order is open ───────────────────────────────────

NAME = {key: NAMES[key] for key in (MOUSE, PAD, KEYBOARD)}
ASKS = [
    # ask, askProducts, the question
    ("which", [MOUSE, PAD], f"Do you mean {NAME[MOUSE]} or {NAME[PAD]}?"),
    ("which", [MOUSE], f"Do you mean {NAME[MOUSE]}?"),
    ("which", [MOUSE, "no-such"], f"Do you mean {NAME[MOUSE]}?"),
    ("which", [], "Which product do you mean?"), ("which", None, "Which product do you mean?"),
    ("which", ["no-such"], "Which product do you mean?"),
    ("how_many", [PAD], f"{NAME[PAD]}: how many would you like?"),
    ("how_many", MOUSE, f"{NAME[MOUSE]}: how many would you like?"),
    ("how_many", [], "Which product do you mean?"),
    ("how_many", ["no-such"], "Which product do you mean?"),
    ("add", [KEYBOARD], f"Shall I add 1 × {NAME[KEYBOARD]} to your cart?"),
    ("add", [MOUSE], f"You already have 1 × {NAME[MOUSE]}. Add 1 more?"),
    ("address", None, "Which delivery address should I save?"),
]


def _with_an_open_question(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.click(PAD)
    shop.checkout()


@pytest.mark.parametrize("about", ["cart_order_address", None])
@pytest.mark.parametrize(("ask", "products", "question"), ASKS)
def test_the_agents_question_goes_before_that_for_the_order(shop, about, ask, products, question):
    _with_an_open_question(shop)
    shown = f"{ADDRESS_LINE}\n\n{question}" if ask == "address" and about else question
    assert shop.say("remove the mouse", post("", about, ask, products)) == shown
    [reply] = shop.record.of("reply")[-1:]
    assert reply["question"] == question and reply["alone"] == (about and "declared")
    assert not reply["orderQuestionOpen"] and not reply["addressQuestionOpen"]
    assert _checks(shop)[-1]["ask"] == ask and _checks(shop)[-1]["about"] == about
    # a yes to it is no yes to the order; which product to remove is asked again first
    text = shop.say("yes", ORDER)
    which = question.startswith(("Do you mean", "Which product"))
    assert shop.orders == [] and text.endswith(question if which else ASK_ORDER)


@pytest.mark.parametrize("products", [[], None, ["no-such"], 7, [7]])
def test_an_offer_without_a_product_is_none(shop, products):
    _with_an_open_question(shop)
    assert shop.say("hm", post("", "cart_order_address", "add", products)).startswith("Your cart:")
    assert shop.record.of("reply")[-1]["question"] is None


@pytest.mark.parametrize("ask", ["order", "", 7, ["add"], None])
def test_an_unknown_question_counts_as_none(shop, ask):
    _with_an_open_question(shop)
    text = shop.say("hm", post("Two mice.", "cart_order_address", ask, [MOUSE]))
    assert text.startswith("Your cart:") and text.endswith(ADDRESS_LINE)


@pytest.mark.parametrize(("steps", "reply"), [
    ([], FALLBACK), ([post("All right, just tell me when.", "shop")],
                     "All right, just tell me when.")])
def test_a_no_is_not_asked_again(shop, steps, reply):
    _with_an_open_question(shop)
    assert shop.say("No, not yet", *steps) == reply
    assert shop.record.of("reply")[-1]["question"] is None


@pytest.mark.parametrize(("steps", "asked"), [
    ([VIEW], True), ([PROFILE], True), ([VIEW, PROFILE], True), ([VIEW_ORDER], False),
    ([VIEW, VIEW_ORDER], True), ([post("Zebra.", "cart_order_address")], False),
    (["Your cart has 7 items."], False), ([VIEW, post("", None, "how_many", [MOUSE])], False)])
def test_a_look_at_the_cart_repeats_the_question_for_the_order(shop, steps, asked):
    _with_an_open_question(shop)
    text = shop.say("what do I have?", *steps)
    assert (ASK_ORDER in text) is asked
    if asked:       # a yes orders what stands above it
        assert "Your cart:" in text and text.endswith(ASK_ORDER) and ADDRESS_LINE not in text
        shop.say("yes", ORDER)
    assert len(shop.orders) == asked


def test_the_question_for_the_address_is_repeated_too(shop):
    shop.click(MOUSE)
    shop.checkout()
    assert shop.say("what do I have?", VIEW) == f"{CART_MOUSE}\n\n{ASK_ADDRESS}"
    assert shop.record.of("reply")[-1]["addressQuestionOpen"]


def test_no_question_for_the_order_is_repeated_for_an_empty_cart(shop):
    _with_an_open_question(shop)
    shop.click(MOUSE, None, "remove")
    shop.click(PAD, None, "remove")
    assert shop.say("what do I have?", VIEW) == CART_EMPTY


def test_the_question_of_place_order_goes_before_the_agents(shop):
    shop.save_address()
    shop.click(MOUSE)
    assert shop.say("order", ORDER, post("", None, "which", [MOUSE, PAD])).endswith(ASK_ORDER)


def test_a_held_addition_is_asked_about_before_the_agents_question(shop):
    shop.click(MOUSE)
    assert shop.say("and another", add(MOUSE), post("", None, "add", [PAD])).endswith(
        f"You already have 1 × {NAME[MOUSE]}. Shall I add 1 more × {NAME[MOUSE]} and "
        f"1 × {NAME[PAD]} to your cart?")


# ── the agent's question, then the answer ────────────────────────────────────

@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize(("ask", "products", "answer", "added"), [
    ("how_many", [MOUSE], "2", 2), ("which", [MOUSE, PAD], "Pro", 1),
    ("which", [MOUSE], "x", 1)])
def test_the_answer_to_the_shops_question_is_not_held(
        catalogue, checks, language, ask, products, answer, added):
    shop = Shop(catalogue, checks, language)
    shop.click(MOUSE)
    shop.say("x", post("", "cart_order_address", ask, products))
    shop.say(answer, add(MOUSE, added))
    assert shop.cart == {MOUSE: 1 + added}


HOW_MANY = {"en": "{name}: how many would you like?",
            "pt-BR": "{name}: quantas unidades você quer?",
            "es": "{name}: ¿cuántas unidades quieres?"}


@pytest.mark.parametrize("name", [
    "Wireless Mouse Pro", "Cable: 2 m", 'The "Pro" Mouse', "Cable (2 m)?"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_the_question_how_many_is_known_by_the_whole_name(language, name):
    """Also if the name has a colon or quotes, below the agent's words, and only at the end."""
    cart = {"items": [{"productId": "it", "name": name}, {"productId": "part", "name": name[1:]},
                      {"productId": "end", "name": name.split(" ", 1)[1]}]}
    question = HOW_MANY[language].format(name=name)

    def asked_about(text):
        return shop_turn.ShopTurnPolicy._asked_about(cart, text, "2")
    assert asked_about(question) == asked_about(f"It is good.\n\n{question}") == {"it"}
    assert asked_about(f"{question}\n\nIt is good.") == set()


@pytest.mark.parametrize(("answer", "held"), [
    ("the first one", False), ("o primeiro", False), ("la primera", False), ("both", False),
    ("os dois", False), ("the second one", True), ("yes", True), ("ok", True), ("the last", True),
    ("2", True)])
def test_only_an_answer_that_picks_the_product_settles_which_one(shop, answer, held):
    shop.click(MOUSE)
    shop.say("one more of those", post("", "cart_order_address", "which", [MOUSE, HUB]))
    shop.say(answer, add(MOUSE))
    assert shop.cart == {MOUSE: 1 if held else 2}


# ── the agent's question about several products: one question for all of them ─

WEBCAM, WATCH = "webcam-hd-1080p", "smartwatch-series-5"
BOTH_ADDED = {
    "en": ("Add 1 Webcam HD 1080p and 1 Smartwatch Series 5.", "Yes, exactly that, please.",
           "Shall I add 1 × Webcam HD 1080p and 1 × Smartwatch Series 5 to your cart?"),
    "pt-BR": ("Adicione 1 Webcam HD 1080p e 1 Smartwatch Series 5.",
              "Sim, exatamente isso, por favor.",
              "Adiciono 1 × Webcam HD 1080p e 1 × Smartwatch Series 5 ao seu carrinho?"),
    "es": ("Agrega 1 Webcam HD 1080p y 1 Smartwatch Series 5.", "Sí, exactamente eso, por favor.",
           "¿Agrego 1 × Webcam HD 1080p y 1 × Smartwatch Series 5 a tu carrito?"),
}


@pytest.mark.parametrize("language", ["es", "en", "pt-BR"])
def test_a_yes_to_one_question_adds_both_products(catalogue, checks, language):
    """Batch 1 of the paid run, in Spanish: the shop asked about the webcam alone."""
    shop = Shop(catalogue, checks, language)
    wish, yes, question = BOTH_ADDED[language]
    text = shop.say(wish, [*lookup(WEBCAM), *lookup(WATCH)],
                    post("", "product", "add", [WEBCAM, WATCH]))
    assert text == ("Webcam HD 1080p: $59.99\nSmartwatch Series 5: $249.99\n\n" + question)
    reply = shop.say(yes, [*add(WEBCAM, 1), *add(WATCH, 1)])
    assert any(question in str(m["content"]) for m in shop.model.requests[0])
    assert shop.cart == {WEBCAM: 1, WATCH: 1}
    assert shop.record.of("reply")[-1]["question"] is None and "$309.98" in reply


def test_with_one_of_two_products_the_shop_asks_about_that_one_alone(shop):
    """The shop does not guess: a product looked up may be one the visitor only asked about."""
    text = shop.say(BOTH_ADDED["en"][0], [*lookup(WEBCAM), *lookup(WATCH)],
                    post("", "product", "add", [WEBCAM]))
    assert text == ("Webcam HD 1080p: $59.99\nSmartwatch Series 5: $249.99\n\n"
                    "Shall I add 1 × Webcam HD 1080p to your cart?")
    # after the yes the agent can still ask about the other
    assert shop.say("yes", add(WEBCAM), post("", None, "add", [WATCH])).endswith(
        "Shall I add 1 × Smartwatch Series 5 to your cart?")
    assert shop.cart == {WEBCAM: 1}


def test_the_model_is_told_to_name_every_product(shop):
    [message] = shop.policy.schemas(None, [
        build_builtin_registry(shop.services, agent_id=graph.AGENT).schema("post_message")])
    told = message["function"]["parameters"]["properties"]
    assert "every product" in told["askProducts"]["description"].casefold()
    assert "whether to add the products in" in told["ask"]["description"]
    assert "how many of each product in" in told["ask"]["description"]
    assert "offers to add one or more products" in (
        SALESPERSON_DEF["steps"][0]["config"]["systemPrompt"])


def test_the_model_is_told_to_say_how_many(shop):
    [message] = shop.policy.schemas(None, [
        build_builtin_registry(shop.services, agent_id=graph.AGENT).schema("post_message")])
    told = message["function"]["parameters"]["properties"]
    item = told["askProducts"]["items"]
    assert item["properties"]["quantity"] == {"type": "integer", "minimum": 1}
    assert item["required"] == ["productId"]
    prompt = SALESPERSON_DEF["steps"][0]["config"]["systemPrompt"]
    for words in (told["askProducts"]["description"], prompt):
        assert "quantity" in words and "1 if they named none" in words
    assert "one of each" not in json.dumps(told) + prompt
    # an offer without a number named is of 1; the older rule is for changes of the cart
    assert prompt.count("assume a quantity") == 1
    assert "Never assume a quantity when you add or remove an item." in prompt


@pytest.mark.parametrize("products", [
    [named(WEBCAM, 2), named(WATCH, 1)], [named(WEBCAM, 1), named("no-such", 3)],
    [named(WEBCAM)], [WEBCAM], [], None, "x"])
def test_the_record_keeps_the_products_that_the_agent_declared(shop, products):
    arguments = {"text": "Good.", "about": "product", "ask": "add", "askProducts": products}
    shop.say("x", [("post_message", arguments)])
    [check] = _checks(shop)
    assert (check["about"], check["ask"], check["askProducts"]) == ("product", "add", products)


SEVERAL = {
    # ask, products, and the question in each language; the cart has 2 × mouse and 3 × pad
    "three": ("add", [KEYBOARD, SSD, HUB], (
        "Shall I add 1 × {K}, 1 × {S} and 1 × {H} to your cart?",
        "Adiciono 1 × {K}, 1 × {S} e 1 × {H} ao seu carrinho?",
        "¿Agrego 1 × {K}, 1 × {S} y 1 × {H} a tu carrito?")),
    "the order given": ("add", [HUB, KEYBOARD], (
        "Shall I add 1 × {H} and 1 × {K} to your cart?",
        "Adiciono 1 × {H} e 1 × {K} ao seu carrinho?",
        "¿Agrego 1 × {H} y 1 × {K} a tu carrito?")),
    "one in the cart": ("add", [MOUSE, KEYBOARD], (
        "You already have 2 × {M}. Shall I add 1 more × {M} and 1 × {K} to your cart?",
        "Você já tem 2 × {M}. Adiciono mais 1 × {M} e 1 × {K} ao seu carrinho?",
        "Ya tienes 2 × {M}. ¿Agrego 1 × {M} más y 1 × {K} a tu carrito?")),
    "two in the cart": ("add", [PAD, KEYBOARD, MOUSE], (
        "You already have 3 × {P} and 2 × {M}. "
        "Shall I add 1 more × {P}, 1 × {K} and 1 more × {M} to your cart?",
        "Você já tem 3 × {P} e 2 × {M}. "
        "Adiciono mais 1 × {P}, 1 × {K} e mais 1 × {M} ao seu carrinho?",
        "Ya tienes 3 × {P} y 2 × {M}. "
        "¿Agrego 1 × {P} más, 1 × {K} y 1 × {M} más a tu carrito?")),
    "how many": ("how_many", [MOUSE, KEYBOARD], (
        "{M} and {K}: how many of each would you like?",
        "{M} e {K}: quantas unidades de cada produto você quer?",
        "{M} y {K}: ¿cuántas unidades quieres de cada producto?")),
    "how many of three": ("how_many", [KEYBOARD, MOUSE, PAD], (
        "{K}, {M} and {P}: how many of each would you like?",
        "{K}, {M} e {P}: quantas unidades de cada produto você quer?",
        "{K}, {M} y {P}: ¿cuántas unidades quieres de cada producto?")),
    "numbers": ("add", [(KEYBOARD, 2), (HUB, 1), (SSD, 12)], (
        "Shall I add 2 × {K}, 1 × {H} and 12 × {S} to your cart?",
        "Adiciono 2 × {K}, 1 × {H} e 12 × {S} ao seu carrinho?",
        "¿Agrego 2 × {K}, 1 × {H} y 12 × {S} a tu carrito?")),
    "a number for one": ("add", [(KEYBOARD, 2)], (
        "Shall I add 2 × {K} to your cart?", "Adiciono 2 × {K} ao seu carrinho?",
        "¿Agrego 2 × {K} a tu carrito?")),
    "numbers, some in the cart": ("add", [(PAD, 4), (KEYBOARD, 2), (MOUSE, 1)], (
        "You already have 3 × {P} and 2 × {M}. "
        "Shall I add 4 more × {P}, 2 × {K} and 1 more × {M} to your cart?",
        "Você já tem 3 × {P} e 2 × {M}. "
        "Adiciono mais 4 × {P}, 2 × {K} e mais 1 × {M} ao seu carrinho?",
        "Ya tienes 3 × {P} y 2 × {M}. "
        "¿Agrego 4 × {P} más, 2 × {K} y 1 × {M} más a tu carrito?")),
    "a number for one in the cart": ("add", [(MOUSE, 3)], (
        "You already have 2 × {M}. Add 3 more?", "Você já tem 2 × {M}. Adiciono mais 3?",
        "Ya tienes 2 × {M}. ¿Agrego 3 más?")),
    "the same twice": ("add", [HUB, HUB, "no-such"], (
        "Shall I add 1 × {H} to your cart?", "Adiciono 1 × {H} ao seu carrinho?",
        "¿Agrego 1 × {H} a tu carrito?")),
}
SHORT = {key: NAMES[product_id] for key, product_id in (
    ("M", MOUSE), ("P", PAD), ("K", KEYBOARD), ("S", SSD), ("H", HUB))}


@pytest.mark.parametrize("case", SEVERAL)
@pytest.mark.parametrize("language", LANGUAGES)
def test_the_shops_question_names_every_product(catalogue, checks, language, case):
    shop = Shop(catalogue, checks, language)
    shop.click(MOUSE, 2)
    shop.click(PAD, 3)
    ask, products, questions = SEVERAL[case]
    question = questions[LANGUAGES.index(language)].format(**SHORT)
    assert shop.say("x", post("", None, ask, products)) == question
    # what the answer may add although it was in the cart, and nothing else that is there
    agreed = {MOUSE: 2, PAD: 3}
    for product_id in (MOUSE, PAD):
        agreed[product_id] += product_id in [p[0] if isinstance(p, tuple) else p
                                             for p in products]
    shop.say("ok", [*add(MOUSE), *add(PAD)])
    assert shop.cart == agreed


HELD = {
    # the calls held, the agent's `ask: add`, the question; the cart has 2 × mouse and 3 × pad
    "one": ([(MOUSE, 2)], None, (
        "You already have 2 × {M}. Add 2 more?", "Você já tem 2 × {M}. Adiciono mais 2?",
        "Ya tienes 2 × {M}. ¿Agrego 2 más?")),
    "two": ([(MOUSE, 1), (PAD, 2)], None, (
        "You already have 2 × {M} and 3 × {P}. "
        "Shall I add 1 more × {M} and 2 more × {P} to your cart?",
        "Você já tem 2 × {M} e 3 × {P}. Adiciono mais 1 × {M} e mais 2 × {P} ao seu carrinho?",
        "Ya tienes 2 × {M} y 3 × {P}. ¿Agrego 1 × {M} más y 2 × {P} más a tu carrito?")),
    "one, and others offered": ([(PAD, 4)], [KEYBOARD, HUB], (
        "You already have 3 × {P}. "
        "Shall I add 4 more × {P}, 1 × {K} and 1 × {H} to your cart?",
        "Você já tem 3 × {P}. Adiciono mais 4 × {P}, 1 × {K} e 1 × {H} ao seu carrinho?",
        "Ya tienes 3 × {P}. ¿Agrego 4 × {P} más, 1 × {K} y 1 × {H} a tu carrito?")),
    "one, offered with others": ([(PAD, 1)], [KEYBOARD, (PAD, 4), MOUSE], (
        "You already have 3 × {P} and 2 × {M}. "
        "Shall I add 1 × {K}, 4 more × {P} and 1 more × {M} to your cart?",
        "Você já tem 3 × {P} e 2 × {M}. "
        "Adiciono 1 × {K}, mais 4 × {P} e mais 1 × {M} ao seu carrinho?",
        "Ya tienes 3 × {P} y 2 × {M}. "
        "¿Agrego 1 × {K}, 4 × {P} más y 1 × {M} más a tu carrito?")),
    "one, others offered in other numbers": ([(PAD, 4)], [(KEYBOARD, 2), (HUB, 3)], (
        "You already have 3 × {P}. "
        "Shall I add 4 more × {P}, 2 × {K} and 3 × {H} to your cart?",
        "Você já tem 3 × {P}. Adiciono mais 4 × {P}, 2 × {K} e 3 × {H} ao seu carrinho?",
        "Ya tienes 3 × {P}. ¿Agrego 4 × {P} más, 2 × {K} y 3 × {H} a tu carrito?")),
    "one, and it alone offered": ([(PAD, 2)], [(PAD, 4)], (
        "You already have 3 × {P}. Add 4 more?", "Você já tem 3 × {P}. Adiciono mais 4?",
        "Ya tienes 3 × {P}. ¿Agrego 4 más?")),
}


@pytest.mark.parametrize("case", HELD)
@pytest.mark.parametrize("language", LANGUAGES)
def test_one_question_covers_every_held_addition_and_offer_and_a_yes_adds_all(
        catalogue, checks, language, case):
    shop = Shop(catalogue, checks, language)
    shop.click(MOUSE, 2)
    shop.click(PAD, 3)
    held, offered, questions = HELD[case]
    question = questions[LANGUAGES.index(language)].format(**SHORT)
    text = shop.say("x", *[add(*call) for call in held],
                    *([post("", None, "add", offered)] if offered else []))
    assert text.split("\n\n")[-1] == question and shop.cart == {MOUSE: 2, PAD: 3}
    assert shop.record.of("reply")[-1]["question"] == question
    wanted = {**dict(held), **dict(p if isinstance(p, tuple) else (p, 1) for p in offered or [])}
    shop.say("ok", [call for item in wanted.items() for call in add(*item)])
    assert shop.cart == {product_id: {MOUSE: 2, PAD: 3}.get(product_id, 0)
                         + wanted.get(product_id, 0) for product_id in {MOUSE, PAD, *wanted}}


def test_an_offer_already_posted_is_asked_again_with_what_was_held_since(shop):
    """A yes counts for the latest message only, so that one has to name both."""
    shop.click(MOUSE, 2)
    first, second = shop.turn("x", post("Good.", None, "add", [HUB]), add(MOUSE, 3))
    assert first == f"Good.\n\nShall I add 1 × {NAMES[HUB]} to your cart?"
    assert second.endswith(f"You already have 2 × {NAMES[MOUSE]}. Shall I add 3 more × "
                           f"{NAMES[MOUSE]} and 1 × {NAMES[HUB]} to your cart?")


def test_a_held_product_that_was_clicked_away_is_not_asked_about(shop):
    shop.click(MOUSE)
    shop.click(PAD)

    def clicked():
        shop.click(MOUSE, None, "remove")
        return Plain("")
    assert shop.say("x", [*add(MOUSE), *add(PAD)], clicked).endswith(
        f"You already have 1 × {NAME[PAD]}. Add 1 more?")


def test_what_the_cart_has_is_read_when_the_question_is_posted(shop):
    shop.click(MOUSE)

    def clicked():
        shop.click(MOUSE, 4)
        shop.click(HUB)
        return post("", None, "add", [MOUSE, HUB])
    assert shop.say("x", clicked) == (
        f"You already have 5 × {NAMES[MOUSE]} and 1 × {NAMES[HUB]}. Shall I add 1 more × "
        f"{NAMES[MOUSE]} and 1 more × {NAMES[HUB]} to your cart?")


def test_how_many_of_others_is_no_offer_beside_a_held_addition(shop):
    shop.click(MOUSE)
    assert shop.say("another", add(MOUSE), post("", None, "how_many", [PAD, HUB])).endswith(
        f"\n\nYou already have 1 × {NAMES[MOUSE]}. Add 1 more?")


def test_the_last_of_two_held_calls_for_a_product_counts(shop):
    shop.click(MOUSE)
    assert shop.say("x", add(MOUSE, 2), add(MOUSE, 3)).endswith("Add 3 more?")


def test_an_addition_held_after_the_offer_brings_the_later_number(shop):
    """What the agent said last counts, whichever way it said it."""
    shop.click(MOUSE, 2)
    first, second = shop.turn("x", post("Good.", None, "add", [(MOUSE, 2), (HUB, 5)]),
                              add(MOUSE, 3))
    assert first.endswith(f"add 2 more × {NAMES[MOUSE]} and 5 × {NAMES[HUB]} to your cart?")
    assert second.endswith(f"add 3 more × {NAMES[MOUSE]} and 5 × {NAMES[HUB]} to your cart?")


def test_beside_another_change_only_what_the_agent_offers_is_asked(shop):
    """A held addition alone is not asked about then."""
    shop.click(MOUSE)
    shop.click(PAD)
    text = shop.say("x", [*add(MOUSE), *add(PAD), *add(HUB)],
                    post("", None, "add", [(MOUSE, 2)]))
    assert text.endswith(f"You already have 1 × {NAME[MOUSE]}. Add 2 more?")


def test_an_offer_of_very_many_products_names_them_all(shop):
    """A yes must be able to mean each of them, so no number is too many."""
    question = shop.say("x", post("", None, "add", list(NAMES)))
    assert [question.count(f"1 × {name}") for name in NAMES.values()] == [1] * len(NAMES)


def test_a_yes_to_an_offer_of_several_does_not_double_what_was_clicked_meanwhile(shop):
    shop.click(MOUSE)
    shop.say("x", post("", None, "add", [MOUSE, PAD]))
    shop.click(PAD)
    shop.say("yes", [*add(MOUSE), *add(PAD)])
    assert shop.cart == {MOUSE: 2, PAD: 1}


@pytest.mark.parametrize("name", ["Cable: 2 m, red", "Salt and Pepper", "Cable (2 m)?"])
@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("place", [0, 1, 2])
def test_a_product_among_several_is_known_by_its_whole_name(language, name, place):
    cart = {"items": [{"productId": "it", "name": name, "quantity": 1},
                      {"productId": "part", "name": name[1:], "quantity": 1},
                      {"productId": "end", "name": name.split(" ", 1)[1], "quantity": 1}]}
    products = [{"productId": "a", "name": "Wireless Mouse Pro"},
                {"productId": "b", "name": "Smart Home Hub"}]
    products.insert(place, {"productId": "it", "name": name})
    numbers = {"it": 2, "a": 3, "b": 1}
    for question in (shop_replies.add_question(products, numbers, cart, language),
                     shop_replies.how_many_question([p["name"] for p in products], language)):
        def asked_about(text):
            return shop_turn.ShopTurnPolicy._asked_about(cart, text, "yes")
        assert asked_about(question) == asked_about(f"It is good.\n\n{question}") == {"it"}
        assert asked_about(f"{question}\n\nIt is good.") == set()


# ── how many: the agent says it with every offer ─────────────────────────────

HEADPHONES = "noise-cancelling-headphones-x3"
PAID = {    # two chats of the paid run: the shop offered 1
    "en": (HEADPHONES, "Add 2 Noise Cancelling Headphones X3.", "Yes, exactly that, please.",
           "Shall I add 2 × Noise Cancelling Headphones X3 to your cart?"),
    "pt-BR": (WEBCAM, "Adicione 2 Webcam HD 1080p ao meu carrinho.",
              "Sim, exatamente isso, por favor.",
              "Adiciono 2 × Webcam HD 1080p ao seu carrinho?"),
    "es": (PAD, "Agrega 2 Gaming Mouse Pad XL a mi carrito.", "Sí, exactamente eso, por favor.",
           "¿Agrego 2 × Gaming Mouse Pad XL a tu carrito?"),
}


@pytest.mark.parametrize("language", PAID)
def test_the_shop_offers_as_many_as_the_customer_asked_for(catalogue, checks, language):
    shop = Shop(catalogue, checks, language)
    product, wish, yes, question = PAID[language]
    text = shop.say(wish, lookup(product), post("", "product", "add", [(product, 2)]))
    assert text.endswith(f"\n\n{question}") and shop.rows[-1]["agentText"] == question
    assert _checks(shop)[-1]["askProducts"] == [named(product, 2)]
    shop.say(yes, add(product, 2))
    assert any(question in str(m["content"]) for m in shop.model.requests[0])
    assert shop.cart == {product: 2}


NO_NUMBERS = [None, 0, -1, 1.5, 2.0, "2", True, [2]]
ROWS_OF_AN_OFFER = {"the agent's": (None, []), "declared": ("cart_order_address", []),
                    "looked": (None, [VIEW])}


@pytest.mark.parametrize("row", ROWS_OF_AN_OFFER)
@pytest.mark.parametrize("number", NO_NUMBERS)
def test_an_offer_without_a_right_number_goes_back_to_the_agent(shop, number, row):
    about, calls = ROWS_OF_AN_OFFER[row]
    wrong = post("Good.", about, "add", [(HUB, 3), named(KEYBOARD, number)])
    text = shop.say("x", *calls, wrong, post("Good.", about, "add", [(HUB, 3), (KEYBOARD, 2)]))
    assert text.endswith(f"Shall I add 3 × {NAMES[HUB]} and 2 × {NAMES[KEYBOARD]} to your cart?")
    told = shop.told(len(calls) + 1)
    assert told.startswith("Not sent.") and NAMES[KEYBOARD] in told and "`quantity`" in told
    assert NAMES[HUB] not in told
    first, second = _checks(shop)
    assert [(f["check"], f["found"]) for f in first["faults"]] == [("quantity", NAMES[KEYBOARD])]
    assert first["rewrite"] == "Good." and second["rewrite"] is None and second["faults"] == []
    assert first["leftOut"] is first["cutEnd"] is None


@pytest.mark.parametrize("number", NO_NUMBERS[1:])
def test_an_offer_takes_the_numbers_that_an_addition_takes(shop, number):
    arguments = {"productId": HUB, "quantity": number}
    shop.say("x", [*lookup(HUB), ("add_to_cart", arguments)])
    assert shop.cart == {}


@pytest.mark.parametrize("number", [1, 20, 21, 1000])
def test_an_addition_has_no_highest_number_and_so_has_an_offer(shop, number):
    assert shop.say("x", post("", None, "add", [(HUB, number)])
                    ) == f"Shall I add {number} × {NAMES[HUB]} to your cart?"
    shop.say("yes", add(HUB, number))
    assert shop.cart == {HUB: number}


def test_an_id_alone_has_no_number(shop):
    """The form of `askProducts` before it had numbers."""
    old = [("post_message", {"text": "", "ask": "add", "askProducts": [HUB]})]
    assert shop.say("x", old, post("", None, "add", [HUB])).startswith("Shall I add 1 ×")
    assert _checks(shop)[0]["faults"]


HOW_MANY_BOTH = f"{NAMES[HUB]} and {NAMES[KEYBOARD]}: how many of each would you like?"


@pytest.mark.parametrize("about", ["cart_order_address", None])
@pytest.mark.parametrize("then", ["wrong again", "silent", "words alone", "no call left"])
def test_without_a_number_in_the_end_the_shop_asks_how_many(shop, about, then):
    wrong = post("Good.", about, "add", [(HUB, 3), (KEYBOARD, 0)])
    steps, options = {
        "wrong again": ([wrong, wrong], {}), "silent": ([wrong, Plain("")], {}),
        "words alone": ([wrong, post("Good.", about)], {}),
        "no call left": ([wrong], {"max_iterations": 1})}[then]
    text = shop.say("x", *steps, **options)
    assert text == (HOW_MANY_BOTH if about else f"Good.\n\n{HOW_MANY_BOTH}")
    told = [m for m in shop.model.requests[-1] if str(m["content"]).startswith("Not sent.")]
    assert len(told) == (then != "no call left")        # one rewrite in a turn
    shop.say("3 and 2", [*add(HUB, 3), *add(KEYBOARD, 2)])
    assert shop.cart == {HUB: 3, KEYBOARD: 2}


def test_an_addition_instead_of_the_number_settles_the_offer(shop):
    text = shop.say("a hub", post("Good.", None, "add", [named(HUB)]), add(HUB))
    assert text.startswith(f"Added 1 × {NAMES[HUB]}") and "how many" not in text


def test_a_wrong_number_and_a_wrong_name_are_told_at_once(shop):
    wrong = post("The Zebra Mouse XL is good.", "product", "add", [named(HUB)])
    text = shop.say("x", wrong, post("It is good.", "product", "add", [(HUB, 2)]))
    assert text == f"It is good.\n\nShall I add 2 × {NAMES[HUB]} to your cart?"
    told = shop.told(1)
    assert "Zebra" in told and "`quantity`" in told and "Copy product names exactly" in told
    assert [f["check"] for f in _checks(shop)[0]["faults"]] == ["quantity", "name"]


def test_a_wrong_number_alone_is_told_without_the_rules_for_names(shop):
    shop.say("x", post("", None, "add", [named(HUB)]), post("", None, "add", [HUB]))
    assert "Copy product names exactly" not in shop.told(1)


def test_words_that_the_shop_would_answer_do_not_silence_the_message_written_again(shop):
    wrong = post("I have added it to your cart.", "product", "add", [named(HUB)])
    assert shop.say("x", wrong, post("It is good.", "product", "add", [HUB])) == (
        f"It is good.\n\nShall I add 1 × {NAMES[HUB]} to your cart?")


@pytest.mark.parametrize("products", [[(HUB, 0), (KEYBOARD, "x")], [HUB, (KEYBOARD, 7)]])
@pytest.mark.parametrize(("ask", "question"), [
    ("how_many", HOW_MANY_BOTH), ("which", f"Do you mean {NAMES[HUB]} or {NAMES[KEYBOARD]}?")])
def test_a_number_does_not_matter_where_the_question_says_none(shop, ask, question, products):
    assert shop.say("x", post("", None, ask, products)) == question
    assert _checks(shop)[0]["faults"] == []


def test_words_left_out_are_recorded_for_a_message_only_if_none_was_written_after_it(shop):
    wrong = post(OFFER, "product", "add", [named(HUB)])
    shop.say("x", wrong, post("It is good.", "product", "add", [HUB]))
    assert [(c["leftOut"], c["cutEnd"]) for c in _checks(shop)] == [(None, None)] * 2
    shop.say("x", wrong, Plain(""))
    assert (_checks(shop)[-1]["leftOut"], _checks(shop)[-1]["rewrite"]) == (OFFER, "")


def test_two_numbers_for_one_product_are_wrong(shop):
    text = shop.say("x", post("", None, "add", [(HUB, 1), (HUB, 2)]), post("", None, "add", [
        (HUB, 2), (HUB, 2)]))
    assert text == f"Shall I add 2 × {NAMES[HUB]} to your cart?" and _checks(shop)[0]["faults"]


def test_a_product_that_the_shop_does_not_have_needs_no_number(shop):
    assert shop.say("x", post("", None, "add", [named("no-such"), HUB])
                    ) == f"Shall I add 1 × {NAMES[HUB]} to your cart?"


def test_a_held_addition_is_asked_about_when_the_offer_never_got_a_number(shop):
    shop.click(MOUSE)
    wrong = post("", None, "add", [named(MOUSE), named(HUB)])
    assert shop.say("x", add(MOUSE, 2), wrong, wrong).endswith(
        f"You already have 1 × {NAMES[MOUSE]}. Add 2 more?")


def _offer(*products):
    return post("", None, "add", list(products))


@pytest.mark.parametrize(("steps", "more"), [
    ([add(MOUSE)], 1),
    ([_offer((MOUSE, 2)), add(MOUSE)], 2),
    ([_offer((MOUSE, 2)), add(MOUSE), _offer(HUB)], 2),
    ([_offer((MOUSE, 2)), _offer(HUB), add(MOUSE)], 2),
    ([_offer((MOUSE, 2)), _offer(named(MOUSE)), add(MOUSE)], 2),
    ([add(MOUSE, 3), add(MOUSE)], 3),
    ([add(MOUSE, 3), _offer((MOUSE, 2)), add(MOUSE)], 2),
    ([_offer((MOUSE, 2)), add(MOUSE, 3), add(MOUSE)], 3),
    ([add(MOUSE), _offer((MOUSE, 2))], 2),
    # each number replaces the one before, and an offer goes when the next one comes
    ([_offer((MOUSE, 2)), add(MOUSE, 3)], 3), ([add(MOUSE, 3), add(MOUSE, 4)], 4),
    ([add(MOUSE, 3), _offer((MOUSE, 2)), _offer(HUB)], 3),
    ([add(MOUSE, 3), _offer((MOUSE, 2)), post("", None, "how_many", [HUB])], 3)])
def test_a_held_call_without_a_number_keeps_the_one_that_was_said(shop, steps, more):
    shop.click(MOUSE)
    *_, text = shop.turn("x", *steps)
    assert (f"Add {more} more?" in text
            or f"Shall I add {more} more × {NAMES[MOUSE]} and 1 × {NAMES[HUB]} to" in text), text


# ── the number stands in the visitor's message ───────────────────────────────

MONITOR = "27-inch-4k-monitor"


@pytest.mark.parametrize(("message", "product", "says"), [
    ("Add 2 Noise Cancelling Headphones X3.", HEADPHONES, 2),
    ("Agrega 2 Gaming Mouse Pad XL a mi carrito.", PAD, 2),
    ("adicione 3x webcam hd 1080P", WEBCAM, 3), ("2 × Webcam HD 1080p", WEBCAM, 2),
    ("Add 2 27-inch 4K Monitors", MONITOR, 2),
    ("1 Smartwatch Series 5 and 12 Webcam HD 1080p", WEBCAM, 12)])
def test_another_number_than_the_visitors_is_asked_for_again_once(shop, message, product, says):
    offer, better = (post("", None, "add", [(product, n)]) for n in (1, says))
    question = "Shall I add {} × " + NAMES[product] + " to your cart?"
    assert shop.say(message, offer, better) == question.format(says)
    told = shop.told(1)
    assert told.startswith("Not sent.") and f"{says} × {NAMES[product]}" in told
    # the agent may know better: the same number again is its answer
    assert shop.say(message, offer, offer) == question.format(1)
    # and without that answer nobody knows
    how_many = f"{NAMES[product]}: how many would you like?"
    assert shop.say(message, offer) == how_many
    assert shop.say(message, offer, max_iterations=1) == how_many
    assert shop.say(message, offer, post("", None, "add", [(product, says + 5)])) == how_many


@pytest.mark.parametrize(("message", "product"), [
    ("Add 1 27-inch 4K Monitor", MONITOR), ("Add the 27-inch 4K Monitor", MONITOR),
    ("Add a Mechanical Keyboard K200", KEYBOARD), ("a K200", KEYBOARD),
    ("Add a Portable SSD 1TB", SSD), ("for under $50 Webcam HD 1080p", WEBCAM),
    ("for under $ 50 Webcam HD 1080p", WEBCAM), ("under 49.90 Webcam HD 1080p", WEBCAM),
    ("a webcam for under $50", WEBCAM), ("one more Webcam HD 1080p", WEBCAM),
    ("Smartwatch Series 5 Webcam HD 1080p", WEBCAM), ("Portable SSD 1TB Webcam HD 1080p", WEBCAM),
    ("I have 2 dogs. Add a Webcam HD 1080p", WEBCAM), ("number 2, Webcam HD 1080p", WEBCAM),
    ("2 Smart Home Hub and a Webcam HD 1080p", WEBCAM), ("the PS5 Webcam HD 1080p", WEBCAM),
    ("2 Webcam HD 1080p, no, 1 Webcam HD 1080p", WEBCAM), ("USB-C Hub 7-in-1", "usb-c-hub-7-in-1"),
    ("-2 Webcam HD 1080p", WEBCAM)])
def test_other_numbers_in_the_message_are_no_quantity(shop, message, product):
    assert shop.say(message, post("", None, "add", [product])).endswith(
        f"Shall I add 1 × {NAMES[product]} to your cart?")
    assert len(_checks(shop)) == 1


def test_a_number_for_what_is_in_the_cart_may_be_the_total(shop):
    shop.click(MOUSE)
    assert shop.say("I want 3 Wireless Mouse Pro in total.", post("", None, "add", [(MOUSE, 2)])
                    ).endswith("Add 2 more?")
    assert len(_checks(shop)) == 1


def test_a_missing_number_that_the_message_has_is_named(shop):
    shop.say("Add 2 Webcam HD 1080p", post("", None, "add", [named(WEBCAM)]),
             post("", None, "add", [(WEBCAM, 2)]))
    assert f"2 × {NAMES[WEBCAM]}" in shop.told(1)


@pytest.mark.parametrize(("message", "written"), [
    ("Add 2 Webcam HD 1080p. Sorry, make it 3.", f"2 × {NAMES[WEBCAM]}"),
    ("4 Webcam HD 1080p? No, 2 Webcam HD 1080p. Sorry, make it 3.",
     f"2 × {NAMES[WEBCAM]} and 4 × {NAMES[WEBCAM]}")])
def test_the_agent_is_told_every_number_and_that_a_later_word_may_correct_it(
        shop, message, written):
    right = _offer((WEBCAM, 3))
    assert shop.say(message, right, right) == f"Shall I add 3 × {NAMES[WEBCAM]} to your cart?"
    assert (f"- `askProducts` offers 3 × {NAMES[WEBCAM]}, but the customer's message says "
            f"{written}. Read all of it: they may have corrected themselves. Give the `quantity` "
            "that they want in the end, also if it is 3.\n") in shop.told(1)
    shop.say(message, _offer(named(WEBCAM)), right)
    assert (f"1 if they named none. The customer's message says {written}. Read all of it: they "
            "may have corrected themselves.\n") in shop.told(1)


def test_a_yes_to_an_offer_adds_the_product(shop):
    assert shop.say("is it good?", lookup(MOUSE), post("Yes, very.", "product", "add", [MOUSE])
                    ) == (f"{PAGE_MOUSE}\n\nYes, very.\n\n"
                          f"Shall I add 1 × {NAME[MOUSE]} to your cart?")
    assert shop.rows[-1]["agentText"] == (
        f"Yes, very.\n\nShall I add 1 × {NAME[MOUSE]} to your cart?")
    shop.say("yes", add(MOUSE))
    assert shop.cart == {MOUSE: 1}


def test_a_yes_to_an_offer_does_not_double_what_was_clicked_meanwhile(shop):
    shop.say("is it good?", post("Yes, very.", "product", "add", [MOUSE]))
    shop.click(MOUSE)
    assert shop.say("yes", add(MOUSE)).endswith("Add 1 more?")
    assert shop.cart == {MOUSE: 1}


def test_another_address_and_then_the_address(shop):
    _with_an_open_question(shop)
    shop.say("another address", post("", "cart_order_address", "address"))
    assert shop.say("5 Oak Road", save("5 Oak Road")) == (
        "Delivery address for your next order: 5 Oak Road")
    assert shop.address == "5 Oak Road" and shop.orders == []


@pytest.mark.parametrize("words", [None, "Saved!", post("Saved!", "cart_order_address")])
def test_the_address_the_shop_asked_for_is_followed_by_the_question_for_the_order(shop, words):
    shop.click(MOUSE)
    shop.checkout()
    assert shop.summary["address"] is None
    assert shop.say(ADDRESS, save(ADDRESS), *([words] if words else [])) == (
        f"{CART_MOUSE}\n\n{ASK_ORDER}")
    assert shop.orders == [] and shop.record.of("reply")[-1]["orderQuestionOpen"]
    assert shop.say("yes", ORDER) == RECEIPT_MOUSE
    assert shop.orders == [{MOUSE: 1}]


def test_the_address_the_shop_asked_for_can_place_the_order_at_once(shop):
    """When the agent does what the result of `save_profile` says."""
    shop.click(MOUSE)
    shop.checkout()
    assert shop.say(ADDRESS, save(ADDRESS), ORDER) == RECEIPT_MOUSE


def test_another_address_while_the_order_waits_is_asked_about_and_not_ordered(shop):
    shop.save_address()
    shop.click(MOUSE)
    shop.checkout()
    question = ASK_ORDER.replace(ADDRESS, "5 Oak Road")
    assert shop.say("send it to 5 Oak Road instead", save("5 Oak Road")) == (
        f"{CART_MOUSE}\n\n{question}")
    assert shop.orders == []
    assert shop.say("yes", ORDER) == RECEIPT_MOUSE.replace(ADDRESS, "5 Oak Road")


def test_an_address_given_with_no_order_waiting_brings_no_question(shop):
    shop.click(MOUSE)
    assert shop.say(f"I live at {ADDRESS}", save(ADDRESS)) == ADDRESS_LINE
    assert shop.record.of("reply")[-1]["question"] is None and shop.summary is None


def test_a_name_given_while_the_order_waits_brings_no_question(shop):
    _with_an_open_question(shop)
    assert shop.say("I'm Ada", [("save_profile", {"name": "Ada"})], "Nice to meet you!") == (
        "Nice to meet you!")


def test_an_address_saved_for_an_emptied_cart_brings_no_question(shop):
    shop.click(MOUSE)
    shop.checkout()
    shop.click(MOUSE, None, "remove")
    assert shop.say(ADDRESS, save(ADDRESS)) == ADDRESS_LINE


def test_what_the_agent_did_after_its_question_settles_it(shop):
    posted = shop.turn("a mouse", post("", None, "how_many", [MOUSE]), add(MOUSE))
    assert posted[0] == f"{NAME[MOUSE]}: how many would you like?"
    assert posted[1].startswith("Added 1 × Wireless Mouse Pro") and "how many" not in posted[1]


def test_an_open_question_is_repeated_below_new_facts(shop):
    posted = shop.turn("a pad, and is the mouse good?",
                       post("Very.", None, "add", [MOUSE]), add(PAD))
    offer = f"Shall I add 1 × {NAME[MOUSE]} to your cart?"
    assert posted[0] == f"Very.\n\n{offer}"
    assert posted[1].startswith("Added 1 × Gaming Mouse Pad XL") and posted[1].endswith(offer)


def test_the_cart_is_answered_also_after_a_question_was_posted(shop):
    shop.click(PAD)
    posted = shop.turn("is the mouse good? and my cart?", post("Very.", None, "add", [MOUSE]),
                       post("You have a pad.", "cart_order_address"))
    assert posted[1].startswith("Your cart:\n- 1 × Gaming Mouse Pad XL")


def test_a_question_that_was_posted_is_not_posted_again_alone(shop):
    assert len(shop.turn("is it good?", post("Very.", None, "add", [MOUSE]), Plain(""))) == 1


# ── (d2) the end of the agent's words ────────────────────────────────────────

OFFER = "Would you like me to add it to your cart?"


@pytest.mark.parametrize(("steps", "words", "reply"), [
    ([lookup(MOUSE)], f"Yes, it does! {OFFER}", f"{PAGE_MOUSE}\n\nYes, it does!"),
    ([], f"Yes, it does! {OFFER}", "Yes, it does!"),
    ([lookup(MOUSE)], f"No. {OFFER}", f"{PAGE_MOUSE}\n\nNo."),
    ([], f"No. {OFFER}", "No."),
    # courtesy is not left alone: the product, else the shop's answer
    ([lookup(MOUSE)], f"Sure! {OFFER}", PAGE_MOUSE),
    ([], f"Sure! {OFFER}", CART_EMPTY),
    # before a statement about the cart a short answer goes with it, unless it is on a product
    ([], "Yes, it does! Your order has shipped.", CART_EMPTY),
    ([lookup(MOUSE)], "Yes, it does! Your order has shipped.", f"{PAGE_MOUSE}\n\nYes, it does!"),
    ([], "It is wireless. Your cart is empty. It is quiet.", "It is wireless."),
    ([], "You can return your order within 7 days of delivery.",
     "You can return your order within 7 days of delivery."),
])
def test_what_is_left_before_the_first_sentence_about_the_cart(shop, steps, words, reply):
    assert shop.say("does it?", *steps, words) == reply


@pytest.mark.parametrize(("words", "shown"), [
    (f"Yes, it does! {OFFER}", "Yes, it does!\n\n"), (f"Sure! {OFFER}", "")])
def test_an_offer_in_the_agents_words_gives_way_to_the_shops(shop, words, shown):
    question = f"Shall I add 1 × {NAME[MOUSE]} to your cart?"
    assert shop.say("does it?", post(words, None, "add", [MOUSE])) == f"{shown}{question}"
    assert _alone(shop) is None


def test_the_record_keeps_the_end_that_was_cut(shop):
    shop.say("does it?", lookup(MOUSE), f"It is wireless.\n{OFFER} It is quiet.")
    [check] = _checks(shop)
    assert (check["cutEnd"], check["leftOut"]) == (f"{OFFER} It is quiet.", None)
    shop.say("does it?", lookup(MOUSE), f"Sure! {OFFER}")
    assert (_checks(shop)[-1]["cutEnd"], _checks(shop)[-1]["leftOut"]) == (
        None, f"Sure! {OFFER}")


#: `c4-trial`, conversation `en-questions`, messages 9 and 10, as the agent wrote them.
TOASTER = ("Sorry, the shop does not sell toasters, so I can't add one to your cart. Our "
           "electronics range includes items like the Webcam HD 1080p, Bluetooth Speaker Mini and "
           "Smart Home Hub, if you'd like to see more.")
SWIMMING = ("The shop does not have a toaster, so I could not add one to your cart. The Fitness "
            "Tracker Band's details say it can go in the pool and has a water resistance of "
            "5 ATM.")


def test_a_product_the_shop_lacks_is_answered_without_the_words_on_the_cart(shop):
    nothing = [("lookup_product_fact", {"name": "Toaster"})]
    assert shop.say("Add a toaster.", nothing, post(TOASTER, "product")) == (
        "Sorry, the shop does not sell toasters. Our electronics range includes items like the "
        "Webcam HD 1080p, Bluetooth Speaker Mini and Smart Home Hub, if you'd like to see more.")
    [check] = _checks(shop)
    assert (check["original"], check["cutEnd"], check["leftOut"]) == (
        TOASTER, ", so I can't add one to your cart", None)
    assert _alone(shop) is None and shop.cart == {}


def test_the_answer_beside_a_product_the_shop_lacks_is_shown(shop):
    nothing = [("lookup_product_fact", {"name": "Toaster"})]
    band = "fitness-tracker-band"
    assert shop.say("Can I swim with the Fitness Tracker Band?", nothing, lookup(band),
                    post(SWIMMING, "product")) == (
        "Fitness Tracker Band: $79.99\n\nThe shop does not have a toaster. The Fitness Tracker "
        "Band's details say it can go in the pool and has a water resistance of 5 ATM.")


@pytest.mark.parametrize(("words", "reply", "cut", "left"), [
    # the end that speaks of the cart goes too, and both are in the record
    ("The shop does not sell toasters, so I can't add one to your cart. We have hubs. "
     "Your cart has 1 item.", "The shop does not sell toasters. We have hubs.",
     ", so I can't add one to your cart\nYour cart has 1 item.", None),
    ("The shop does not sell toasters, so I can't add one to your cart. It still has the mouse.",
     "The shop does not sell toasters.",
     ", so I can't add one to your cart\nIt still has the mouse.", None),
    ("We have hubs.\n\nWe don't sell toasters, so I can't add one to your cart.",
     "We have hubs.\n\nWe don't sell toasters.", ", so I can't add one to your cart", None),
    # nothing is shortened behind a sentence on the cart, or beside the visitor's own things
    ("Your cart has 1 item. We don't sell toasters, so I can't add one to your cart.",
     CART_MOUSE, None, "Your cart has 1 item. We don't sell toasters, so I can't add one to your "
     "cart."),
    ("Both mice are gone and we don't sell toasters, so I can't add one to your cart.",
     CART_MOUSE, None, "Both mice are gone and we don't sell toasters, so I can't add one to "
     "your cart.")])
def test_what_is_shown_beside_a_product_the_shop_lacks(shop, words, reply, cut, left):
    shop.click(MOUSE)
    assert shop.say("add a toaster", post(words, "product")) == reply
    [check] = _checks(shop)
    assert (check["cutEnd"], check["leftOut"]) == (cut, left)


def test_a_product_the_shop_lacks_behind_the_cut_is_recorded_as_it_was_written(shop):
    behind = f"{OFFER} We don't sell toasters, so I can't add one to your cart."
    assert shop.say("add a toaster", lookup(MOUSE), f"It is wireless. {behind}") == (
        f"{PAGE_MOUSE}\n\nIt is wireless.")
    assert shop.say("add a toaster", lookup(MOUSE), behind) == PAGE_MOUSE
    assert [(check["cutEnd"], check["leftOut"]) for check in _checks(shop)] == [
        (behind, None), (None, behind)]


@pytest.mark.parametrize("steps", [[VIEW, post(TOASTER, "product")],
                                   [post(TOASTER, "cart_order_address")]])
def test_a_product_the_shop_lacks_beside_a_look_stays_the_shops_to_answer(shop, steps):
    shop.click(MOUSE)
    assert shop.say("add a toaster", *steps) == CART_MOUSE


def test_a_heading_goes_with_what_was_cut_below_it(shop):
    assert shop.say("does it?", "It is wireless.\n\nOne more thing:\n- Your cart is empty.") == (
        "It is wireless.")


@pytest.mark.parametrize(("steps", "about", "words", "stays"), [
    ([lookup(KEYBOARD)], "product", "The keyboard in your cart has no number pad.", True),
    ([lookup(KEYBOARD)], "shop", "The keyboard in your cart has no number pad.", False),
    ([lookup(KEYBOARD)], None, "The keyboard in your cart has no number pad.", False),
    ([], "product", "The keyboard in your cart has no number pad.", False),
    ([lookup(KEYBOARD)], "product", "Your cart has 1 item and the total is $104.99.", False),
    ([lookup(KEYBOARD)], "product", "You have 1 item in your cart.", False),
    ([lookup(KEYBOARD)], "product", "Your order has shipped.", False),
    ([lookup(KEYBOARD)], "product", "It is now in your cart.", False),
])
def test_a_first_sentence_on_a_product_in_the_cart_can_stay(shop, steps, about, words, stays):
    shop.click(KEYBOARD)
    text = shop.say("does it have a number pad?", *steps, post(words, about))
    assert (words in text) is stays and ("Your cart:" in text) is not stays


@pytest.mark.parametrize("words", [
    "With both items you are above $150, so shipping is free.",
    "Shipping is free because the two items come to over $150.",
    "Orders under $150 pay shipping, and it's $15 here."])
def test_a_rule_on_shipping_that_speaks_of_these_goods_is_not_shown(shop, words):
    shop.click(MOUSE)
    assert shop.say("do I pay shipping?", post(words, "shop")) == CART_MOUSE
    assert _alone(shop) == "nothing left"


@pytest.mark.parametrize("about", ["shop", None])
def test_the_rule_on_shipping_is_an_answer(shop, about):
    rule = "Orders of $150 or more ship free; below that, it's $15."
    assert shop.say("How much is shipping?", post(rule, about)) == rule


@pytest.fixture()
def no_topic(monkeypatch):
    def broken(*_args, **_kwargs):
        raise ValueError("no topic")
    monkeypatch.setattr(shop_turn, "before_the_cart", broken)


def test_words_whose_topic_is_unknown_are_not_shown(shop, no_topic):
    question = f"{NAME[MOUSE]}: how many would you like?"
    assert shop.say("does it?", lookup(MOUSE), post("It is wireless.", None, "how_many", [MOUSE])
                    ) == f"{PAGE_MOUSE}\n\n{FALLBACK}\n\n{question}"
    [check] = _checks(shop)
    assert check["error"] == "ValueError: no topic" and check["rewrite"] is None
    assert check["removedSentences"] == ["It is wireless."]


# ── (d3) no rewrite of what is not shown ─────────────────────────────────────

BAD_NAME = "The Wireless mouse pro is fine."


@pytest.mark.parametrize("steps", [
    [add(MOUSE), BAD_NAME], [VIEW, BAD_NAME], [post(BAD_NAME, "cart_order_address")],
    [f"It is quiet. Your cart is empty. {BAD_NAME}"]],
    ids=["acted", "looked", "declared", "cut end"])
def test_no_rewrite_is_asked_for_words_that_are_not_shown(shop, steps):
    shop.say("x", *steps)
    assert all("Not sent" not in request[-1]["content"] for request in shop.model.requests)
    assert all(check["faults"] == [] for check in _checks(shop))


def test_the_same_fault_in_words_that_are_shown_is_written_again(shop):
    """The passing control."""
    shop.say("x", BAD_NAME, "It is fine.")
    assert "Not sent" in shop.model.requests[1][-1]["content"]


@pytest.mark.parametrize("wrong", [
    "Shipping is free for you.",], ids=["shipping"])
def test_words_beside_the_cart_checks_are_cut_and_not_written_again(shop, wrong):
    assert shop.say("x", f"It is quiet. {wrong}") == "It is quiet."
    assert len(shop.model.requests) == 2


def test_a_rewrite_followed_by_a_change_leaves_the_reply_to_the_shop(shop):
    assert shop.say("add a mouse", lookup(MOUSE), BAD_NAME,
                    [("add_to_cart", {"productId": MOUSE})]) == (
        f"Added 1 × Wireless Mouse Pro\n\n{CART_MOUSE}")
    [check] = _checks(shop)
    assert (check["rewrite"], check["leftOut"]) == ("", BAD_NAME)
    assert shop.rows[-1]["agentText"] == ""


@pytest.mark.parametrize("step", ["add", "none"])
def test_a_message_waiting_for_its_rewrite_is_recorded_once_whichever_call_fails(
        catalogue, checks, step):
    """Also when the end of the turn has to start over."""
    first, reached = 1, True
    while reached:
        shop = Shop(catalogue, checks, visitor=f"v{first}")
        with pytest.MonkeyPatch.context() as patch:
            outage = Outage(shop, patch, [first], saved=False)
            steps = [[("add_to_cart", {"productId": MOUSE})]] if step == "add" else []
            try:
                shop.turn("add a mouse", lookup(MOUSE), BAD_NAME, *steps, Plain(""))
            except ConnectionError:
                pass
            outage.over()
        [check] = _checks(shop)
        assert (check["original"], check["rewrite"]) == (BAD_NAME, ""), first
        reached, first = outage.count >= first, first + 1
    assert first > 4


# ── the schemas ──────────────────────────────────────────────────────────────

def test_the_agent_can_declare_and_ask_and_other_tools_stay_as_they_are(shop):
    registry = build_builtin_registry(shop.services, agent_id=graph.AGENT)
    offered = [registry.schema(name) for name in ("post_message", "view_cart")]
    before = json.dumps(offered)
    [message, view] = shop.policy.schemas(None, offered)
    assert view == offered[1] and json.dumps(offered) == before
    parameters = message["function"]["parameters"]
    assert set(parameters["properties"]) == {"text", "mentions", "about", "ask", "askProducts"}
    assert parameters["properties"]["about"]["enum"] == ["product", "shop", "cart_order_address"]
    assert parameters["properties"]["ask"]["enum"] == ["add", "which", "how_many", "address"]
    assert parameters["required"] == ["text"]


def test_a_question_alone_goes_with_an_empty_text(shop):
    """The executor refuses a call without `text`, so the agent has to know."""
    [message] = shop.policy.schemas(None, [
        build_builtin_registry(shop.services, agent_id=graph.AGENT).schema("post_message")])
    assert '`text` is `""`' in message["function"]["parameters"]["properties"]["ask"]["description"]
    assert shop.say("hm", post("", None, "which", [MOUSE, PAD])).startswith("Do you mean")


# ── a clear yes is not answered with the same offer (§3.6 d1) ────────────────

YES = {"en": "Yes, exactly that, please.", "pt-BR": "Sim, exatamente isso, por favor.",
       "es": "Sí, exactamente eso, por favor."}


def _again(products):
    return ("Not sent. This is the shop's automatic check, not the customer. The customer has not "
            "seen your message. They have just said yes when the shop asked whether to add "
            f"{products} to the cart. Add exactly that now with `add_to_cart`, do not ask again, "
            "and end your turn.")


def _faults(shop):
    return [(f["check"], f["found"]) for check in _checks(shop) for f in check["faults"]]


@pytest.mark.parametrize("language", LANGUAGES)
def test_an_offer_that_was_just_agreed_to_goes_back_to_the_agent_once(catalogue, checks, language):
    shop = Shop(catalogue, checks, language)
    offer = post("It is good.", "product", "add", [(HUB, 2)])
    question = shop.say("a hub?", offer).split("\n\n")[-1]
    text = shop.say(YES[language], lookup(HUB), offer, add(HUB, 2))
    assert shop.told(2) == _again(f"2 × {NAMES[HUB]}")
    assert shop.cart == {HUB: 2} and question not in text and "It is good." not in text
    assert _faults(shop) == [("agreed", NAMES[HUB])]
    assert _checks(shop)[1]["rewrite"] == ""
    # the next yes is about nothing, so nothing is added or sent back
    shop.say(YES[language], post("It is good.", "product"))
    assert shop.cart == {HUB: 2} and len(_faults(shop)) == 1


@pytest.mark.parametrize("then", [None, "again", "words", "no call left"])
def test_an_agent_that_insists_has_the_shop_ask_again_and_nothing_is_added(shop, then):
    offer = _offer((HUB, 2))
    question = shop.say("a hub?", offer)
    steps = {None: [], "again": [offer], "words": [post("Good.")], "no call left": []}[then]
    text = shop.say("yes", offer, *steps, max_iterations=1 if then == "no call left" else 8)
    assert text == (f"Good.\n\n{question}" if then == "words" else question) and shop.cart == {}
    told = [m for m in shop.model.requests[-1] if str(m["content"]).startswith("Not sent.")]
    assert len(told) == (then != "no call left")
    assert _faults(shop) == [("agreed", NAMES[HUB])] * (2 if then == "again" else 1)
    # said twice in a row, a yes still adds once
    shop.say("yes", offer, add(HUB, 2))
    assert shop.cart == {HUB: 2}


def test_an_addition_beside_the_offer_or_twice_after_it_is_made_once(shop):
    offer = _offer((HUB, 1))
    shop.say("a hub?", offer)
    shop.say("yes", [*lookup(HUB), *offer, *add(HUB)], add(HUB, 1), add(HUB))
    assert shop.cart == {HUB: 1}


@pytest.mark.parametrize(("steps", "told", "cart"), [
    # of two, it offers one again, or the other after one was added: all that is left of the yes
    ([_offer(HUB), [*add(HUB), *add(KEYBOARD, 2)]], (HUB, KEYBOARD), {HUB: 1, KEYBOARD: 2}),
    ([add(HUB), _offer((KEYBOARD, 2)), add(KEYBOARD, 2)], (KEYBOARD,), {HUB: 1, KEYBOARD: 2}),
    ([add(HUB), _offer(HUB, (KEYBOARD, 2)), add(KEYBOARD, 2)], (KEYBOARD,), {HUB: 1, KEYBOARD: 2}),
    ([_offer((KEYBOARD, 2), PAD), [*add(HUB), *add(KEYBOARD, 2)]], (HUB, KEYBOARD),
     {HUB: 1, KEYBOARD: 2}),
    ([_offer(named(HUB)), [*add(HUB), *add(KEYBOARD, 2)]], (HUB, KEYBOARD), {HUB: 1, KEYBOARD: 2}),
])
def test_what_is_left_of_a_yes_to_several_is_told(shop, steps, told, cart):
    shop.say("both?", _offer(HUB, (KEYBOARD, 2)))
    shop.say("yes", *steps)
    named_so = {HUB: f"1 × {NAMES[HUB]}", KEYBOARD: f"2 × {NAMES[KEYBOARD]}"}
    [sent] = [m["content"] for m in shop.model.requests[-1]
              if str(m["content"]).startswith("Not sent.")]
    assert sent == _again(" and ".join(named_so[key] for key in told)) and shop.cart == cart


def test_the_rest_of_an_offer_is_asked_about_when_only_a_part_was_added(shop):
    offer = _offer(HUB, (KEYBOARD, 2))
    shop.say("both?", offer)
    assert shop.say("yes", offer, add(HUB)).endswith(
        f"\n\nShall I add 2 × {NAMES[KEYBOARD]} to your cart?")


def test_a_yes_to_more_of_what_is_in_the_cart_is_heard_too(shop):
    shop.click(MOUSE)
    offer = _offer((MOUSE, 2))
    assert shop.say("another?", offer).endswith("Add 2 more?")
    shop.say("yes", offer, add(MOUSE, 2))
    assert shop.told(1) == _again(f"2 more × {NAMES[MOUSE]}") and shop.cart == {MOUSE: 3}
    offer = _offer(MOUSE, HUB)
    shop.say("and a hub?", offer)
    shop.say("yes", offer, [*add(MOUSE), *add(HUB)])
    assert shop.told(1) == _again(f"1 more × {NAMES[MOUSE]} and 1 × {NAMES[HUB]}")
    assert shop.cart == {MOUSE: 4, HUB: 1}


@pytest.mark.parametrize("step", [
    _offer((HUB, 2)), _offer(PAD), post("", None, "how_many", [HUB]),
    post("", None, "which", [HUB, PAD]),
    post("Good.")])
def test_any_other_answer_to_a_yes_is_posted(shop, step):
    """It may correct the number, as after "Add 2": the shop asked about 1."""
    shop.say("a hub?", _offer(HUB))
    shop.say("yes", step)
    assert len(shop.model.requests) == 2 and _faults(shop) == []


def test_after_how_many_the_same_offer_is_no_deaf_answer(shop):
    shop.say("a hub?", _offer(HUB))
    shop.turn("yes", post("", None, "how_many", [HUB]), _offer(HUB))
    assert _faults(shop) == []


@pytest.mark.parametrize("message", ["yes, but in black", "2", "is it good?", "yes?"])
def test_an_answer_that_is_no_clear_yes_may_bring_the_same_offer(shop, message):
    question = shop.say("a hub?", _offer(HUB))
    assert shop.say(message, _offer(HUB)) == question and _faults(shop) == []


def test_a_yes_that_may_be_about_the_agents_own_question_is_none_to_the_offer(shop):
    text = shop.say("a hub?", post("Is it for a laptop?", "product", "add", [HUB]))
    assert text.startswith("Is it for a laptop?")
    shop.say("yes", _offer(HUB))
    assert _faults(shop) == []


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("clicked", [HUB, PAD])
def test_a_click_after_the_question_leaves_the_offer_as_it_is(shop, when, clicked):
    """Only a click on the product itself matters while the agent answers."""
    offer = _offer(HUB)
    shop.say("a hub?", offer)

    def click():
        shop.click(clicked)
        return offer
    if when == "before":
        shop.click(clicked)
    shop.say("yes", click if when == "during" else offer)
    assert _faults(shop) == ([("agreed", NAMES[HUB])] if (when, clicked) == ("during", PAD) else [])


def test_a_yes_after_a_message_without_an_answer_is_not_compared(shop):
    shop.say("a hub?", _offer(HUB))
    shop.services.post_message(shop.ctx, thread_id=shop.thread, text="yes")     # its turn failed
    shop.say("yes", _offer(HUB))
    assert _faults(shop) == []


@pytest.mark.parametrize("first", ["price", "yes"])
def test_a_yes_and_a_wrong_price_each_have_their_own_second_chance(shop, first):
    shop.say("a hub?", _offer(HUB))
    price = post("It costs $7.77.", "product")
    offer = post("It costs $7.77.", "product", "add", [HUB])
    if first == "price":
        shop.say("yes", price, offer, add(HUB))
        assert "$7.77" in shop.told(1) and shop.told(2) == _again(f"1 × {NAMES[HUB]}")
        assert shop.cart == {HUB: 1}
    else:
        text = shop.say("yes", offer, offer, post("It is good.", "product", "add", [HUB]))
        assert shop.told(1) == _again(f"1 × {NAMES[HUB]}") and "$7.77" in shop.told(2)
        assert text.startswith("It is good.") and shop.cart == {}


# ── what was just added is not offered (§3.6 d1) ─────────────────────────────

@pytest.mark.parametrize("message", ["Add 2 USB-C Hub 7-in-1.", "two hubs", "x"])
@pytest.mark.parametrize("number", [1, 2])
def test_what_was_added_in_this_turn_is_not_offered(shop, message, number):
    text = shop.say(message, add(HUB, 2), _offer((HUB, number)))
    assert text.startswith(f"Added 2 × {NAMES[HUB]}")
    assert "more?" not in text and "Shall" not in text
    assert shop.record.of("reply")[-1]["question"] is None
    assert _faults(shop) == [("added", NAMES[HUB])] and len(shop.model.requests) == 3


def test_the_other_products_of_the_offer_stay(shop):
    text = shop.say("two hubs", add(HUB, 2), _offer((HUB, 2), (PAD, 3)))
    assert text.endswith(f"\n\nShall I add 3 × {NAMES[PAD]} to your cart?")
    # it needs no number, and an offer without another product is none
    text = shop.say("a keyboard", add(KEYBOARD), _offer((PAD, 3)), _offer(named(KEYBOARD)))
    assert text.endswith(f"\n\nShall I add 3 × {NAMES[PAD]} to your cart?")
    assert _faults(shop)[-1] == ("added", NAMES[KEYBOARD])


@pytest.mark.parametrize(("before", "message", "offered", "asked"), [
    (0, "Add 3 USB-C Hub 7-in-1.", 2, True), (0, "Add 3 USB-C Hub 7-in-1.", 3, False),
    (0, "Add 2 USB-C Hub 7-in-1. No, 3 USB-C Hub 7-in-1.", 2, False),
    # with some in the cart before, the number may be the total: then only up to that
    (1, "Add 3 USB-C Hub 7-in-1.", 1, True), (1, "Add 3 USB-C Hub 7-in-1.", 2, False)])
def test_an_offer_of_what_is_missing_stays(shop, before, message, offered, asked):
    if before:
        shop.click(HUB, before)
    text = shop.say(message, add(HUB, 1), _offer((HUB, offered)))
    assert text.endswith(f"Add {offered} more?") == asked


@pytest.mark.parametrize("before", [0, 1])
def test_what_is_missing_after_a_yes_may_be_offered(shop, before):
    if before:
        shop.click(HUB)
    shop.say("hubs?", _offer((HUB, 3)))
    assert shop.say("yes", add(HUB, 1), _offer((HUB, 2))).endswith("Add 2 more?")
    shop.say("no")
    shop.say("hubs?", _offer((HUB, 3)))
    assert "more?" not in shop.say("yes", add(HUB, 1), _offer((HUB, 3)))


def test_what_was_taken_out_again_or_added_before_may_be_offered(shop):
    assert shop.say("x", add(HUB), remove(HUB), _offer(HUB)).endswith(
        f"Shall I add 1 × {NAMES[HUB]} to your cart?")
    shop.say("a hub", add(HUB))
    assert shop.say("x", _offer(HUB)).endswith("Add 1 more?")


def test_an_addition_held_after_one_that_was_made_brings_no_question(shop):
    shop.click(HUB)
    shop.say("more?", _offer(HUB))
    text = shop.say("yes", add(HUB), add(HUB, 2))
    assert text.startswith("Added 1 ×") and "more?" not in text and shop.cart == {HUB: 2}


def test_an_offer_keeps_its_other_products_when_one_is_added_after_it(shop):
    *_, text = shop.turn("x", _offer(HUB, (PAD, 2)), add(HUB))
    assert text.endswith(f"\n\nShall I add 2 × {NAMES[PAD]} to your cart?")


# ── no order while "which one should I remove?" is open (§3.2) ───────────────

WISHES = {"en": ("Take one of them out.", "Yes, please do."),
          "pt-BR": ("Tire um deles.", "Sim, pode finalizar."),
          "es": ("Quita uno de ellos.", "Sí, adelante.")}
WHICH = f"Do you mean {NAMES[MOUSE]} or {NAMES[PAD]}?"


def _asked_which(shop, wish="Take one of them out.", products=(MOUSE, PAD)):
    """The shop has asked which product, and then the visitor pressed checkout."""
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    question = shop.say(wish, VIEW, post("", "cart_order_address", "which", list(products)))
    shop.checkout()
    return question.split("\n\n")[-1]


@pytest.mark.parametrize("ends", ["silent", "with words", "asks itself"])
@pytest.mark.parametrize("language", WISHES)
def test_a_yes_to_the_order_first_brings_the_open_question_which_one(
        catalogue, checks, language, ends):
    shop, (wish, yes) = Shop(catalogue, checks, language), WISHES[language]
    which = _asked_which(shop, wish)
    end = {"silent": [], "with words": ["All right."], "asks itself": [
        post("", "cart_order_address", "which", [MOUSE, PAD])]}[ends]
    assert shop.say(yes, ORDER, *end) == which
    assert shop.orders == [] and shop.cart == {MOUSE: 1, PAD: 1}
    held = json.loads(shop.told(1))
    assert held["held"] and "which product they mean" in held["reason"]


def test_the_open_question_without_names_holds_the_order_too(shop):
    which = _asked_which(shop, products=())
    assert which == "Which product do you mean?" and shop.say("yes", ORDER) == which
    assert shop.orders == []


def _order_after_all(shop):
    """He says it once more, and agrees to what is shown then."""
    assert shop.say("just order it", ORDER).endswith(ASK_ORDER)
    shop.say("yes", ORDER)
    return shop.orders


def test_the_answer_to_the_question_and_then_the_order(shop):
    _asked_which(shop)
    shop.say("yes", ORDER)
    assert "Removed 1 × Gaming Mouse Pad XL" in shop.say("the pad", remove(PAD, 1))
    assert _order_after_all(shop) == [{MOUSE: 1}]


def test_who_leaves_all_as_it_is_after_the_question_orders_all(shop):
    _asked_which(shop)
    shop.say("yes", ORDER)
    assert _order_after_all(shop) == [{MOUSE: 1, PAD: 1}]


def test_the_same_question_holds_only_one_order(shop):
    """He presses checkout again and says yes again: he has seen the question twice."""
    _asked_which(shop)
    shop.say("yes", ORDER)
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")
    assert shop.orders == [{MOUSE: 1, PAD: 1}]


@pytest.mark.parametrize("message", [
    "Leave it, just order.", "Yes, keep everything.", "Never mind, place the order",
    "Yes, order all of them",
    "Yes, order it as it is", "Yes, don't remove anything", "Deixa assim, pode finalizar",
    "Sim, pode manter tudo",
    "Não precisa tirar nada, finalize", "Esquece isso e finaliza", "Déjalo así y haz el pedido",
    "Olvídalo, confirma el pedido", "Sí, no quites nada", "Solo haz el pedido"])
def test_who_leaves_all_as_it_is_at_once_orders(shop, message):
    _asked_which(shop)
    assert shop.say(message, ORDER).startswith("Order placed")


@pytest.mark.parametrize("between", [
    "another message", "a no", "removed by a click", "one less by a click"])
def test_an_answered_or_dropped_question_holds_no_order(shop, between):
    if between == "one less by a click":
        shop.click(PAD)
    _asked_which(shop)
    if between == "another message":
        shop.say("How long is the warranty?", post("The warranty is 2 years.", "shop"))
    elif between == "a no":
        shop.say("no", post("All right.", "shop"))
    else:
        shop.click(PAD, 1, "remove")
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


def test_a_click_that_adds_answers_nothing(shop):
    which = _asked_which(shop)
    shop.click(HUB)
    assert shop.say("yes", ORDER) == which
    # after the next checkout the same question holds no second one
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


def test_an_answer_with_the_yes_is_carried_out_and_the_order_asked_for_again(shop):
    _asked_which(shop)
    text = shop.say("yes, but without the pad", ORDER, remove(PAD), ORDER)
    assert text.startswith("Removed Gaming Mouse Pad XL") and text.endswith(ASK_ORDER)
    assert shop.orders == []
    assert shop.say("yes", ORDER).startswith("Order placed") and shop.orders == [{MOUSE: 1}]


def test_an_address_beside_the_open_question_is_saved_and_nothing_ordered(shop):
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.say("Take one of them out.", VIEW, post("", None, "which", [MOUSE, PAD]))
    shop.checkout()
    assert shop.say(ADDRESS, save(ADDRESS), ORDER).endswith(WHICH)
    assert shop.address == ADDRESS and shop.orders == []


@pytest.mark.parametrize(("wish", "products"), [
    ("I want a mouse, is there one for games?", [MOUSE, PAD]),      # about one that is in the cart
    ("Add a keyboard.", [KEYBOARD, HUB]), ("I like that one", []),
    ("Is it wireless?", [])])
def test_a_question_which_one_that_changes_nothing_in_the_cart_holds_no_order(shop, wish, products):
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    assert shop.say(wish, post("", "product", "which", products)).startswith(("Do you", "Which"))
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


def test_a_clear_no_still_holds_the_order_without_the_question(shop):
    _asked_which(shop)
    assert "Do you mean" not in shop.say("no, not yet", ORDER) and shop.orders == []


def test_an_emptied_cart_has_nothing_to_order_and_no_question(shop):
    _asked_which(shop)
    for product in (MOUSE, PAD):
        shop.click(product, None, "remove")
    assert shop.say("yes", ORDER) == CART_EMPTY


def test_a_question_whose_cart_is_not_stored_holds_nothing(shop):
    _asked_which(shop)
    graph.raw(shop.conn, "MATCH (m:Message) SET m.agentCart = NULL")
    assert shop.say("yes", ORDER).startswith("Order placed")


def _open(shop):
    return shop.record.of("reply")[-1]["removalQuestionOpen"]


def test_the_reason_of_the_hold_is_the_one_the_readers_know():
    assert shop_turn._WHICH_OPEN == "which one to remove is open"


def test_the_record_says_whether_the_question_which_to_remove_is_open(shop):
    """Open: the next order waits for it. Asked again in place of an order, it holds no second."""
    _asked_which(shop)
    assert _open(shop)
    shop.say("yes", ORDER)
    assert not _open(shop)
    shop.say("the pad", remove(PAD))
    assert not _open(shop)


@pytest.mark.parametrize(("wish", "calls"), [
    ("Take one of them out.", [post("", None, "which", [KEYBOARD, HUB])]),      # none in the cart
    ("Which mouse is better?", [post("", "product", "which", [MOUSE, PAD])]),
    ("Remove the pad.", [post("", None, "which", [MOUSE, PAD]), remove(PAD)]),
    ("Remove one.", [post("", None, "how_many", [MOUSE])])])
def test_another_question_leaves_none_open(shop, wish, calls):
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.turn(wish, *calls)
    assert not _open(shop)


def test_a_yes_right_after_the_question_asks_it_again_too(shop):
    """No checkout between: the question for the order would skip it."""
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    assert shop.say("Take one of them out.", post("", None, "which", [MOUSE, PAD])) == WHICH
    assert shop.say("yes", ORDER) == WHICH
    assert shop.say("yes", ORDER).endswith(ASK_ORDER)
    assert shop.say("yes", ORDER).startswith("Order placed")


def test_the_question_stays_open_when_the_agent_asks_it_again(shop):
    _asked_which(shop)
    assert shop.say("the cheap one", post("", None, "which", [MOUSE, PAD])) == WHICH
    assert _open(shop)
    shop.checkout()
    assert shop.say("yes", ORDER) == WHICH and shop.orders == []


def test_a_look_at_the_cart_brings_the_open_question_before_the_order(shop):
    _asked_which(shop)
    text = shop.say("What is in it now?", VIEW)
    assert text.startswith("Your cart:") and text.endswith(WHICH) and _open(shop)


# ── … whatever comes between the question and the order ─────────────────────


def _asks_which(shop, wish="Take one of them out.", about="cart_order_address",
                products=(MOUSE, PAD)):
    """The same without the checkout button."""
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    return shop.say(wish, post("", about, "which", list(products)))


def _holds(shop, yes="yes"):
    """After the checkout button a yes orders nothing and brings a question which product."""
    shop.checkout()
    text = shop.say(yes, ORDER)
    return shop.orders == [] and text.endswith("?") and "Order placed" not in text


@pytest.mark.parametrize(("message", "steps"), [
    ("What is in my cart?", [VIEW]), ("Where does it go?", [PROFILE]),
    ("What is in my cart?", [post("It has 2 items.", "cart_order_address")]),
    (ADDRESS, [save(ADDRESS)])])
def test_a_look_before_he_chooses_asks_it_again(shop, message, steps):
    """No question for the order was open then."""
    _asks_which(shop)
    assert shop.say(message, *steps).endswith(f"\n\n{WHICH}")
    assert _open(shop) and _holds(shop)


def test_an_order_placed_before_and_a_look_bring_no_question(shop):
    _asked_which(shop)
    assert "Do you mean" not in shop.say("Leave it, just order.", ORDER, VIEW)


def test_a_no_is_no_look_that_brings_it_back(shop):
    _asked_which(shop)
    assert "Do you mean" not in shop.say("no, not yet", VIEW)


def _unanswered(shop, text):
    """A message whose turn failed."""
    shop.services.post_message(shop.ctx, thread_id=shop.thread, text=text)


def test_a_turn_without_an_answer_leaves_the_question_open(shop):
    _asks_which(shop)
    _unanswered(shop, "What is in my cart?")
    assert _holds(shop)


def test_what_he_wrote_in_such_a_turn_still_counts(shop):
    _asks_which(shop)
    _unanswered(shop, "Leave it, just order.")
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


@pytest.mark.parametrize(("language", "wish", "yes"), [
    ("es", "Ya me sobra uno", "Sí"), ("es", "Quítame uno.", "Sí"),
    ("pt-BR", "Um deles sobrou", "Sim"), ("en", "I only need one of these", "yes")])
def test_the_agent_says_what_the_question_is_about(catalogue, checks, language, wish, yes):
    """No list of words has all of these. The declaration is the agent's own (§3.6 d1)."""
    shop = Shop(catalogue, checks, language)
    _asks_which(shop, wish)
    assert _open(shop) and _holds(shop, yes)


@pytest.mark.parametrize(("wish", "about", "products"), [
    ("Is one of them wireless?", "product", [MOUSE, PAD]),
    ("Is one of them wireless?", None, [MOUSE, PAD]),
    ("Add one more of them.", "cart_order_address", [MOUSE, PAD]),
    ("Quiero uno más", "cart_order_address", [MOUSE, PAD]),
    ("the other one", "cart_order_address", [MOUSE, HUB])])         # one is not in the cart
def test_a_question_about_something_else_holds_no_order(shop, wish, about, products):
    _asks_which(shop, wish, about, products)
    assert not _open(shop)
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


@pytest.mark.parametrize("message", [
    "Keep the mouse", "Forget the pad", "never mind that, take the pad", "All of them",
    "Keep the gaming one and the mouse, order", "Deja el pad", "Yes, all"])
def test_who_keeps_one_or_says_all_has_not_left_all_in(shop, message):
    _asked_which(shop)
    assert shop.say(message, ORDER) == WHICH and shop.orders == []


@pytest.mark.parametrize("products", [[(HUB, 1), (HUB, 2), (PAD, 1)], [(HUB, 1), (HUB, 2)]])
def test_a_product_named_twice_that_was_just_added_breaks_nothing(shop, products):
    text = shop.say("two hubs", add(HUB, 2), _offer(*products))
    assert text.startswith("Added 2 × USB-C Hub 7-in-1") and shop.cart == {HUB: 2}
    assert text.endswith(f"Shall I add 1 × {NAMES[PAD]} to your cart?") == (len(products) == 3)


@pytest.mark.parametrize("address", [True, False])
def test_a_click_that_answers_while_the_order_is_held_shows_the_cart(shop, address):
    for product in (MOUSE, PAD):
        shop.click(product)
    if address:
        shop.save_address()
    shop.say("Take one of them out.", post("", None, "which", [MOUSE, PAD]))
    shop.checkout()

    def click():
        shop.click(PAD, 1, "remove")
        return []
    text = shop.say("yes", ORDER, click)
    assert text.startswith(CART_MOUSE)
    assert text.endswith(ASK_ORDER if address else ASK_ADDRESS) and shop.orders == []


def test_a_click_that_empties_the_cart_meanwhile_leaves_nothing_to_ask(shop):
    _asked_which(shop)

    def click():
        for product in (MOUSE, PAD):
            shop.click(product, None, "remove")
        return []
    assert shop.say("yes", ORDER, click) == CART_EMPTY


def test_the_shops_question_in_place_of_a_faulty_one_counts_too(shop):
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    wrong = "Do you mean the Zebra Mouse XL or the pad?"
    text = shop.say("Take one of them out.", [*lookup(MOUSE), *lookup(PAD)], wrong, wrong)
    assert text.endswith(WHICH) and _open(shop) and _holds(shop)


# ── what the review found no test for ────────────────────────────────────────


@pytest.mark.parametrize(("language", "yes", "wish"), [
    ("en", "yes", "a keyboard"), ("pt-BR", "sim", "um teclado"), ("es", "sí", "un teclado")])
@pytest.mark.parametrize("beside", [[], [(PAD, 2)]])
def test_more_of_the_same_is_understood_in_each_language(
        catalogue, checks, language, yes, wish, beside):
    shop = Shop(catalogue, checks, language)
    shop.click(KEYBOARD)
    offer = _offer((KEYBOARD, 1), *beside)
    shop.say(wish, offer)
    shop.turn(yes, offer, add(KEYBOARD, 1))
    told = shop.told(1)
    assert "just said yes" in told and f"1 more × {NAMES[KEYBOARD]}" in told
    assert (f"2 × {NAMES[PAD]}" in told) == bool(beside)


def test_what_a_clear_took_out_again_may_be_offered(shop):
    assert shop.say("a hub", add(HUB), CLEAR, _offer(HUB)).endswith(
        f"Shall I add 1 × {NAMES[HUB]} to your cart?")


@pytest.mark.parametrize(("offered", "yes", "pushed"), [
    ([HUB, PAD], "Yes, both.", True), ([HUB, PAD], "Sim, os dois", True),
    ([HUB, PAD], "Sí, las dos, por favor", True), ([HUB, PAD], "both", True),
    ([HUB], "Yes, both.", False), ([HUB, PAD, KEYBOARD], "Yes, both.", False)])
def test_both_is_a_yes_to_an_offer_of_two(shop, offered, yes, pushed):
    shop.say("these", _offer(*offered))
    shop.turn(yes, _offer(*offered), *(add(product) for product in offered))
    assert bool([fault for fault in _faults(shop) if fault[0] == "agreed"]) == pushed


@pytest.mark.parametrize("more", ["the pad", "Make it three", "Add the pad"])
def test_an_addition_answers_a_question_that_was_not_about_taking_out(shop, more):
    """He wanted more, which the shop did not understand: nothing is asked again."""
    _asks_which(shop, "I want three of that one")
    assert "Do you mean" not in shop.say(more, add(PAD, 2)) and not _open(shop)
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


@pytest.mark.parametrize("end", ["silent", "asks itself"])
@pytest.mark.parametrize(("wish", "more"), [
    ("Take one of them out.", "Add another pad"), ("Tire um deles.", "Mais um mouse pad"),
    ("Quita uno de ellos.", "Agrega otro pad")])
def test_an_addition_is_no_answer_to_which_one_to_take_out(
        shop, wish, more, end):
    """His wish is not dropped: it is asked again, once holds the order, and one out closes it."""
    _asks_which(shop, wish)
    again = [post("", "cart_order_address", "which", [MOUSE, PAD])] if end == "asks itself" else []
    text = shop.say(more, add(PAD), *again)
    assert text.startswith("Added 1 × ") and text.endswith(f"\n\n{WHICH}")
    assert _open(shop) and _holds(shop)


@pytest.mark.parametrize(("wish", "stays"), [("Take one of them out.", True),
                                             ("I want three of that one", False)])
def test_an_addition_after_the_question_in_the_same_turn(shop, wish, stays):
    _asks_which(shop, wish)
    first, _last = shop.turn("Add another pad", post(
        "The pad is large.", "product", "which", [MOUSE, PAD]), add(PAD), "Done.")
    assert first.endswith(WHICH) and shop.cart[PAD] == 2 and _open(shop) is stays
    if stays:
        assert _holds(shop)
        shop.say("the pad", remove(PAD, 1))
        assert not _open(shop)


def test_a_wish_and_an_addition_in_one_message(shop):
    """First asked in this turn, and then something was added."""
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    first, _last = shop.turn("Take one of them out. Add another pad.", post(
        "The pad is large.", "product", "which", [MOUSE, PAD]), add(PAD), "Done.")
    assert first.endswith(WHICH) and shop.cart[PAD] == 2 and _open(shop) and _holds(shop)


def test_the_agents_question_after_it_took_one_out_holds_nothing(shop):
    shop.click(MOUSE)
    shop.click(PAD, 2)
    shop.turn("Take a pad out.", remove(PAD, 1),
              post("", "cart_order_address", "which", [MOUSE, PAD]))
    assert not _open(shop)


def test_it_stays_open_over_two_additions_until_one_is_taken_out(shop):
    _asks_which(shop)
    for _ in range(2):
        assert shop.say("Add another pad", add(PAD)).endswith(f"\n\n{WHICH}") and _open(shop)
    assert "Do you mean" not in shop.say("one pad less", remove(PAD, 1)) and not _open(shop)
    shop.checkout()
    assert shop.say("yes", ORDER).startswith("Order placed")


@pytest.mark.parametrize("steps", [
    [*remove(PAD), *add(PAD)], [("clear_cart", {}), *add(MOUSE), *add(PAD)]])
def test_what_was_taken_out_and_put_back_in_one_turn_has_answered_it(shop, steps):
    _asks_which(shop)
    assert "Do you mean" not in shop.say("the pad. No, leave that", steps)
    assert not _open(shop) and shop.cart == {MOUSE: 1, PAD: 1}


def test_what_the_agent_asks_after_an_addition_holds_the_order(shop):
    """Also without a wish in words: who is asked is waited for."""
    _asks_which(shop, "I want three of that one")
    text = shop.say("the pad", add(PAD, 2), post("", "cart_order_address", "which", [MOUSE, PAD]))
    assert text.endswith(WHICH) and _open(shop) and _holds(shop)


@pytest.mark.parametrize(("wish", "asked"), [("I want three of that one", False),
                                             ("Take one of them out.", True)])
def test_an_order_beside_the_addition_waits_only_for_something_to_take_out(shop, wish, asked):
    _asks_which(shop, wish)
    text = shop.say("one more pad and order it", add(PAD), ORDER)
    assert shop.orders == [] and text.endswith(WHICH if asked else ASK_ORDER)


def test_an_answered_question_asked_about_something_else_is_open_no_more(shop):
    """He took one out himself, and then wants more."""
    shop.click(PAD)
    _asks_which(shop)
    shop.click(PAD, None, "remove")
    shop.say("One more", post("", "product", "which", [MOUSE, PAD]))
    assert not _open(shop)


def test_a_question_about_other_products_does_not_keep_it_open(shop):
    shop.click(HUB)
    _asks_which(shop)
    shop.say("which is better?", post("", "product", "which", [MOUSE, HUB]))
    assert not _open(shop)


def test_another_question_after_it_in_one_turn_leave_it_open(shop):
    for product in (MOUSE, PAD):
        shop.click(product)
    shop.save_address()
    first, second = shop.turn("Take one of them out.", post("", None, "which", [MOUSE, PAD]),
                              post("", None, "how_many", [HUB]))
    assert first == WHICH and second.startswith(NAMES[HUB]) and _open(shop) and _holds(shop)


def test_a_question_that_names_one_outside_the_cart_holds_the_order(shop):
    shop.click(MOUSE)
    shop.save_address()
    shop.say("Take that out.", post("", None, "which", [MOUSE, HUB]))
    assert _open(shop) and _holds(shop)
