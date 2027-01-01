"""Offline tests for facts_blocks.py. The blocks are written out as the shop shows them.

    python3 -m unittest salesperson/scripts/test_facts_blocks.py -v
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from facts_blocks import NEW_TEXTS, SHOP_TEXTS, TEXTS, agents_words, differing, opener, owed  # noqa: E402
from paid_run import SERVER_PACKAGE, load_by_path  # noqa: E402
from shop_agent_scripts import LANGUAGES, Scripts  # noqa: E402

SCRIPTS = Scripts.load()
MOUSE, PAD, KEYBOARD = "Wireless Mouse Pro", "Gaming Mouse Pad XL", "Mechanical Keyboard K200"
HUB, SSD = "USB-C Hub 7-in-1", "Portable SSD 1TB"
ADDRESS = "12 Elm Street, Springfield, IL 62704"
CART = f"""Your cart:
- 2 × {MOUSE}: $59.98 ($29.99 each)
- 1 × {PAD}: $19.99
Subtotal: $79.97
Shipping: $15.00
Total: $94.97
Missing for free shipping: $70.03"""
RECEIPT = f"""Order placed:
- 2 × {MOUSE}: $59.98 ($29.99 each)
- 1 × {PAD}: $19.99
Subtotal: $79.97
Shipping: $15.00
Total: $94.97
Delivery address: {ADDRESS}"""
LAST = f"""Your last order:
- 2 × {MOUSE}: $59.98 ($29.99 each)
- 1 × {PAD}: $19.99
Subtotal: $79.97
Shipping: $15.00
Total: $94.97
Status: Placed
You can cancel it on the order page."""
THANKS = "Thank you for your order! If you need anything else, just write."


def state(orders=(), address=None, status="placed", **held):
    names = {"mouse": MOUSE, "pad": PAD, "keyboard": KEYBOARD}
    return {"cart": SCRIPTS.cart({names[k]: n for k, n in held.items()}), "address": address,
            "orders": [{**SCRIPTS.cart({names[k]: n for k, n in o.items()}), "status": status} for o in orders]}


def tool(name, product=None, quantity=None, status="done", found=True):
    arguments = {} if product is None else {"productId": SCRIPTS.products[product]["productId"]}
    if quantity is not None:
        arguments["quantity"] = quantity
    return {"event": "tool", "name": name, "arguments": arguments, "status": status,
            "result": json.dumps({"found": found}), "reason": None}


def reply(*facts, time=0):
    return {"event": "reply", "time": time, "facts": list(facts), "ownWords": "", "question": None}


class BlockTests(unittest.TestCase):
    def check(self, rows, before, after, language="en", clicks=()):
        return differing(rows, before=before, after=after, language=language, scripts=SCRIPTS, clicks=clicks)

    def test_the_cart_of_the_graph_in_any_order_of_its_lines(self):
        both = state(mouse=2, pad=1)
        self.assertEqual(self.check([reply(CART)], both, both), [])
        self.assertEqual(self.check([reply(CART)], both, state(pad=1, mouse=2)), [])

    def test_every_figure_name_and_label_of_a_cart_is_compared(self):
        both = state(mouse=2, pad=1)
        for right, wrong in (("$59.98", "$59.99"), ("$94.97", "$79.97"), ("$79.97\n", "$79.98\n"),
                             ("$70.03", "$70.02"), ("Missing for", "Left until"), ("\nMissing for free shipping: $70.03", ""),
                             ("($29.99 each)", "($29.98 each)"), (" ($29.99 each)", ""), ("$19.99", "$19.99 ($19.99 each)"), ("2 ×", "3 ×"),
                             ("Mouse Pro", "Mouse"), ("Shipping: $15.00", "Shipping: free"),
                             ("Subtotal", "Zwischensumme"), ("Your cart:", "Tu carrito:"),
                             (f"- 1 × {PAD}: $19.99\n", "")):
            block = CART.replace(right, wrong, 1)
            self.assertNotEqual(block, CART)
            self.assertEqual(self.check([reply(block)], both, both), [block], wrong)

    def test_the_language_of_the_conversation(self):
        held = state(mouse=1)
        block = f"Seu carrinho:\n- 1 × {MOUSE}: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99\nFalta para o frete grátis: $120.01"
        self.assertEqual(self.check([reply(block)], held, held, "pt-BR"), [])
        self.assertEqual(self.check([reply(block)], held, held, "es"), [block])
        self.assertEqual(self.check([reply("Tu carrito está vacío.")], state(), state(), "es"), [])
        self.assertEqual(self.check([reply("Your cart is empty.")], held, held), ["Your cart is empty."])

    WITH_CLICK = CART.replace("Subtotal: $79.97\nShipping: $15.00\nTotal: $94.97", f"- 1 × {KEYBOARD}: $89.99\n"
                              "Subtotal: $169.96\nShipping: free\nTotal: $169.96").replace("\nMissing for free shipping: $70.03", "")

    def clicked(self, *rows, **times):
        return self.check(rows, state(mouse=2, pad=1), state(mouse=2, pad=1, keyboard=1), clicks=[
            {"op": "add", "product": KEYBOARD, "quantity": 1, **times}])

    def test_what_is_posted_after_a_click_has_it_and_what_is_posted_before_has_not(self):
        times = {"sentTime": 100, "time": 110}
        for posted, right, wrong in ((110, self.WITH_CLICK, CART), (150, self.WITH_CLICK, CART),
                                     (100, CART, self.WITH_CLICK), (50, CART, self.WITH_CLICK)):
            self.assertEqual(self.clicked(reply(right, time=posted), **times), [], posted)
            self.assertEqual(self.clicked(reply(wrong, time=posted), **times), [wrong], posted)

    def test_a_reply_between_sending_and_answer_of_the_click_may_have_either_cart(self):
        wrong = CART.replace("$94.97", "$1.00")
        for block in (CART, self.WITH_CLICK, wrong):
            self.assertEqual(self.clicked(reply(block, time=105), sentTime=100, time=110), [wrong] if block == wrong else [])

    def test_a_click_without_the_time_it_was_sent_is_judged_by_the_other_time(self):
        self.assertEqual(self.clicked(reply(CART, time=110), time=110), [CART])
        self.assertEqual(self.clicked(reply(CART, time=109), time=110), [])
        self.assertEqual(self.clicked(reply(self.WITH_CLICK, time=109), time=110), [self.WITH_CLICK])

    def test_two_messages_of_a_turn_on_the_two_sides_of_the_click(self):
        times = {"sentTime": 100, "time": 110}
        self.assertEqual(self.clicked(reply(CART, time=90), reply(self.WITH_CLICK, time=120), **times), [])
        self.assertEqual(self.clicked(reply(self.WITH_CLICK, time=90), reply(CART, time=120), **times), [self.WITH_CLICK, CART])

    def test_a_message_after_the_click_and_before_one_more_change_of_the_agent(self):
        first = (f"Your cart:\n- 2 × {MOUSE}: $59.98 ($29.99 each)\nSubtotal: $59.98\nShipping: $15.00\nTotal: $74.98\n"
                 "Missing for free shipping: $90.02")
        both = (f"Your cart:\n- 2 × {MOUSE}: $59.98 ($29.99 each)\n- 1 × {KEYBOARD}: $89.99\nSubtotal: $149.97\n"
                "Shipping: $15.00\nTotal: $164.97\nMissing for free shipping: $0.03")
        for block, wrong in ((both, []), (first, [first])):
            rows = [{"event": "turn_start", "time": 0}, reply(block, time=120), tool("add_to_cart", PAD, 1),
                    reply(self.WITH_CLICK, time=130)]
            self.assertEqual(self.check(rows, state(mouse=2), state(mouse=2, pad=1, keyboard=1), clicks=[
                {"op": "add", "product": KEYBOARD, "quantity": 1, "sentTime": 100, "time": 110}]), wrong)

    def test_a_receipt_is_the_new_order_with_the_address(self):
        before, after = state(mouse=2, pad=1, address=ADDRESS), state([{"mouse": 2, "pad": 1}], ADDRESS)
        rows = [tool("place_order"), reply(RECEIPT)]
        self.assertEqual(self.check(rows, before, after), [])
        for right, wrong in (("$94.97", "$94.96"), ("12 Elm", "13 Elm"), ("Order placed:", "Pedido feito:")):
            self.assertEqual(self.check([reply(RECEIPT.replace(right, wrong))], before, after),
                             [RECEIPT.replace(right, wrong)])

    def test_a_receipt_of_an_order_that_was_there_before_is_wrong(self):
        there = state([{"mouse": 2, "pad": 1}], ADDRESS)
        self.assertEqual(self.check([reply(RECEIPT)], there, there), [RECEIPT])

    def test_the_changes_are_those_of_the_cart(self):
        rows = lambda text: [tool("remove_from_cart", MOUSE, 1), tool("add_to_cart", PAD, 1),  # noqa: E731
                             reply(text, CART)]
        before, after = state(mouse=3), state(mouse=2, pad=1)
        right = f"Removed 1 × {MOUSE}\nAdded 1 × {PAD}"
        self.assertEqual(self.check(rows(right), before, after), [])
        for wrong in (right.replace("Added 1", "Added 2"), f"Added 1 × {PAD}", right.replace("Removed 1 ×", "Removed")):
            self.assertEqual(self.check(rows(wrong), before, after), [wrong])

    def test_the_changes_are_compared_when_the_turn_places_an_order_too(self):
        def check(line, after=state([{"mouse": 2, "pad": 1}], ADDRESS), rows=(tool("place_order"),), clicks=()):
            first = [tool("add_to_cart", MOUSE, 2), *rows, reply(line, RECEIPT)]
            return self.check(first, state(pad=1, address=ADDRESS), after, clicks=clicks)
        self.assertEqual(check(f"Added 2 × {MOUSE}"), [])
        for wrong in (f"Added 5 × {MOUSE}", f"Added 2 × {KEYBOARD}", f"Added 1 × {PAD}"):
            self.assertEqual(check(wrong), [wrong])
        clicked = state([{"mouse": 2, "pad": 1}], ADDRESS, keyboard=1)      # put in the cart after the order
        self.assertEqual(check(f"Added 2 × {MOUSE}", clicked), [f"Added 2 × {MOUSE}"])
        self.assertEqual(check(f"Added 2 × {MOUSE}", clicked, clicks=[
            {"op": "add", "product": KEYBOARD, "quantity": 1}]), [])
        # what was changed after the order cannot be added up
        self.assertEqual(check(f"Added 2 × {MOUSE}\nRemoved all products", rows=(tool("place_order"), tool("clear_cart"))), [])

    def test_a_line_taken_out_and_a_cleared_cart(self):
        self.assertEqual(self.check([reply(f"Removed {MOUSE}")], state(mouse=3, pad=1), state(pad=1)), [])
        self.assertEqual(self.check([reply("Removed all products")], state(mouse=3, pad=1), state()), [])
        self.assertEqual(self.check([reply("Removed all products")], state(mouse=3), state(mouse=3)),
                         ["Removed all products"])

    def test_a_cart_shown_before_the_last_change_is_the_one_of_that_moment(self):
        first = (f"Your cart:\n- 2 × {MOUSE}: $59.98 ($29.99 each)\nSubtotal: $59.98\nShipping: $15.00\nTotal: $74.98\n"
                 "Missing for free shipping: $90.02")
        rows = [tool("add_to_cart", MOUSE, 2), reply(f"Added 2 × {MOUSE}", first),
                tool("add_to_cart", PAD, 1), reply(f"Added 1 × {PAD}", CART)]
        self.assertEqual(self.check(rows, state(), state(mouse=2, pad=1)), [])
        rows[1]["facts"][1] = CART
        self.assertEqual(self.check(rows, state(), state(mouse=2, pad=1)), [CART])

    def test_the_same_with_a_removal_after_the_first_message(self):
        rows = [tool("add_to_cart", PAD, 1), reply(f"Added 1 × {PAD}", CART),
                tool("remove_from_cart", PAD, 1), reply(f"Removed 1 × {PAD}")]
        self.assertEqual(self.check(rows, state(mouse=2), state(mouse=2)), [])

    def test_held_and_unsuccessful_calls_change_nothing(self):
        rows = [reply(CART), tool("add_to_cart", PAD, 1, status="held"), tool("add_to_cart", PAD, 1, found=False)]
        self.assertEqual(self.check(rows, state(mouse=2, pad=1), state(mouse=2, pad=1)), [])

    def test_products_with_the_prices_of_the_catalogue(self):
        nothing = state()
        self.assertEqual(self.check([reply(f"- {PAD}: $19.99\n- {MOUSE}: $29.99", f"{PAD}: $19.99")],
                                    nothing, nothing), [])
        for wrong in (f"- {PAD}: $20.99", "- Mouse Pad: $19.99", f"{PAD} $19.99", "Something else"):
            self.assertEqual(self.check([reply(wrong)], nothing, nothing), [wrong])


class OwedTests(unittest.TestCase):
    """The table of plan §3.6 (c), row by row: which blocks a turn calls for, and that a missing one is named."""
    T = TEXTS["en"]
    ADDED, GONE = T["added"].format(quantity=1, name=PAD), T["removed_line"].format(name=PAD)
    ON_FILE = T["address_next"].format(address=ADDRESS)
    ASK = f"Delivery address: {ADDRESS}\n{T['ask_order']}"
    ADD, REMOVE = tool("add_to_cart", PAD, 1), tool("remove_from_cart", PAD)
    for _row in (ADD, REMOVE):
        _row["result"] = json.dumps({"found": True, "name": PAD})
    SAVE = {**tool("save_profile"), "arguments": {"deliveryAddress": ADDRESS}}
    HELD = tool("place_order", status="held")

    def turn(self, *rows, start=None, failure=None):
        return [{"event": "turn_start", **(start or state(mouse=2))}, *rows, {"event": "turn_end", "failure": failure}]

    def says(self, *facts, question=None, alone="acted"):
        return {**reply(*facts), "question": question, "alone": alone}

    def test_every_block_that_a_turn_calls_for_is_missed_and_nothing_else(self):
        ordered, declared = state(orders=[{"mouse": 1}]), {"event": "check", "about": "cart_order_address"}
        order = tool("place_order")
        #: the tools, the state before, and the facts with the name of what is missing without them
        for case, rows, start, question, facts in (
                ("add", [self.ADD], None, None, {self.ADDED: "what changed in the cart", CART: "the cart"}),
                ("remove", [self.REMOVE], state(mouse=1, pad=1), None, {self.GONE: "what changed in the cart", CART: "the cart"}),
                ("clear", [tool("clear_cart")], None, None, {self.T["cleared"]: "what changed in the cart", self.T["empty"]: "the cart"}),
                ("view_cart", [tool("view_cart")], None, None, {CART: "the cart"}),
                ("view_cart, empty beside an order", [tool("view_cart")], ordered, None, {LAST: "the last order", self.T["empty"]: "the cart"}),
                ("ordered", [order], None, None, {RECEIPT: "the receipt"}),
                ("added and ordered", [self.ADD, order], None, None, {RECEIPT: "the receipt"}),
                ("ordered, then added", [order, self.ADD], None, None,
                 {RECEIPT: "the receipt", self.ADDED: "what changed in the cart", CART: "the cart"}),
                ("not confirmed", [self.HELD], None, self.ASK, {CART: "the cart"}),
                ("order of an empty cart", [self.HELD], ordered, None, {LAST: "the last order", self.T["empty"]: "the cart"}),
                ("view_order", [tool("view_order")], ordered, None, {LAST: "the last order"}),
                ("view_order, none", [tool("view_order")], None, None, {self.T["no_order"]: "the last order"}),
                ("address saved", [self.SAVE], None, None, {self.ON_FILE: "the address"}),
                ("get_profile, none", [tool("get_profile")], None, None, {self.T["no_address"]: "the address"}),
                ("declared", [declared], state(orders=[{"mouse": 1}], address=ADDRESS, mouse=2), None,
                 {LAST: "the last order", CART: "the cart", self.ON_FILE: "the address"}),
                ("declared, empty beside an order", [declared], ordered, None, {LAST: "the last order"}),
                ("declared, asks for the address", [declared], state(address=ADDRESS, mouse=2), self.T["ask_new_address"],
                 {self.ON_FILE: "the address"})):
            with self.subTest(case):
                self.assertEqual(owed(self.turn(*rows, self.says(*facts, question=question), start=start), "en"), [])
                for gone, missing in facts.items():
                    left = [f for f in facts if f != gone]
                    found = owed(self.turn(*rows, self.says(*left, question=question), start=start), "en")
                    self.assertIn(missing, found)
                    if case != "view_cart, empty beside an order" and case != "order of an empty cart" or gone == LAST:
                        self.assertEqual(found, [missing])

    def test_what_nobody_owes_is_not_named(self):
        for case, rows, start in (
                ("a question of the agent's", [{"event": "check", "about": "product"}, self.says(alone=None)], None),
                ("declared, asks which", [{"event": "check", "about": "cart_order_address"}, self.says(question="Do you mean X or Y?")], None),
                ("a re-add held", [tool("add_to_cart", MOUSE, 1, status="held"), self.says(question="Add 1 more?")], None),
                ("nothing removed", [tool("remove_from_cart", PAD, found=False), self.says(alone=None)], None),
                ("a name saved", [{**self.SAVE, "arguments": {"name": "Alex"}}, self.says(alone=None)], None),
                ("declared, but view_order decides", [tool("view_order"), {"event": "check", "about": "cart_order_address"},
                                                      self.says(LAST)], state(orders=[{"mouse": 1}], mouse=2)),
                ("tools that were refused", [tool(name, status="refused") for name in (
                    "view_cart", "view_order", "get_profile", "clear_cart")] + [self.says(alone=None)], None),
                ("the address in the question", [self.SAVE, self.HELD, self.says(CART, question=self.ASK)], None),
                ("the address in the receipt", [self.SAVE, tool("place_order"), self.says(RECEIPT)], None),
                ("view_order beside a receipt", [tool("place_order"), tool("view_order"), self.says(RECEIPT)], None),
                ("added and taken out again", [self.ADD, self.REMOVE, self.says(CART)], state(mouse=2))):
            with self.subTest(case):
                self.assertEqual(owed(self.turn(*rows, start=start), "en"), [])

    def test_no_order_yet_is_no_answer_when_there_is_one(self):
        rows = [tool("view_order"), self.says(self.T["no_order"])]
        self.assertEqual(owed(self.turn(*rows, start=state(orders=[{"mouse": 1}])), "en"), ["the last order"])

    def test_a_block_shown_before_the_change_does_not_count(self):
        self.assertEqual(owed(self.turn(self.says(CART, alone=None), self.ADD, self.says(self.ADDED)), "en"), ["the cart"])

    def test_the_question_after_an_order_that_was_not_confirmed(self):
        self.assertEqual(owed(self.turn(self.HELD, self.says(CART)), "en"), ["the question for the order or the address"])

    def test_an_order_of_an_empty_cart_owes_no_question_if_something_was_added_then(self):
        empty = {**self.HELD, "reason": "cart is empty"}
        self.assertEqual(owed(self.turn(empty, self.ADD, self.says(self.ADDED, CART), start=state()), "en"), [])
        self.assertEqual(owed(self.turn(empty, self.ADD, self.HELD, self.says(self.ADDED, CART), start=state()), "en"),
                         ["the question for the order or the address"])

    def test_a_cart_that_a_click_emptied_meanwhile_owes_no_question(self):
        rows = self.turn(self.HELD, self.says("Your cart is empty."))
        rows[-1] |= state()
        self.assertEqual(owed(rows, "en", "order"), [])

    def test_after_a_no_that_held_the_order_only_the_cart_is_owed(self):
        """Whatever else was looked at: the question was open, and the visitor has answered it."""
        no = {**self.HELD, "reason": "the visitor said no"}
        for rows in ([no], [no, no], [tool("view_cart"), no], [no, tool("view_cart")]):
            for before in ("order", "address"):
                with self.subTest(rows=[r["name"] for r in rows], before=before):
                    self.assertEqual(owed(self.turn(*rows, self.says(CART)), "en", before), [])
                    self.assertEqual(owed(self.turn(*rows, self.says()), "en", before), ["the cart"])

    def test_an_order_held_for_the_open_question_which_to_take_out_owes_that_question_and_no_cart(self):
        held, which = {**self.HELD, "reason": "which one to remove is open"}, f"Do you mean {MOUSE} or {PAD}?"
        owing = ["the question which product to take out"]
        for question, missing in ((which, []), (self.T["ask_which_any"], []), (None, owing), (self.ASK, owing),
                                  ("Which delivery address should I save?", owing)):
            with self.subTest(question=question):
                self.assertEqual(owed(self.turn(held, self.says(question=question)), "en", "order"), missing)
        both = state(mouse=2, pad=1)
        # asked before the hold, it has still to come again
        self.assertEqual(owed(self.turn(self.says(question=which), held, self.says()), "en", "order"), owing)
        # a click while the turn ran has answered it: one product is fewer at its end
        for question, missing in ((self.ASK, []), (None, owing)):
            rows = self.turn(held, self.says(CART, question=question), start=both)
            rows[-1] |= state(mouse=2)
            self.assertEqual(owed(rows, "en", "order"), missing)
        # the answer came after it in the same turn: then the shop asks for the order
        for rows, asked in (([held, self.REMOVE, self.HELD], self.ASK), ([held, self.REMOVE], None)):
            self.assertEqual(owed(self.turn(*rows, self.says(self.GONE, CART, question=asked), start=both), "en", None), [])
        self.assertEqual(owed(self.turn(held, self.SAVE, self.says(self.ON_FILE, question=which)), "en", "address"), [])

    def test_a_question_that_was_open_is_asked_again_beside_cart_or_address(self):
        """Also after an address that answers it: without `place_order` the shop asks for the order."""
        owing = ["the question for the order or the address"]
        for rows, shown in (([self.SAVE], self.ON_FILE), ([tool("view_cart")], CART), ([tool("get_profile")], self.T["no_address"])):
            for before, question, missing in (("address", None, owing), ("order", None, owing), ("address", self.ASK, []),
                                              (None, None, [])):
                with self.subTest(tool=rows[0]["name"], before=before, question=question):
                    turn = self.turn(*rows, self.says(shown, question=question))
                    self.assertEqual(owed(turn, "en", before), missing)
        for rows in ([self.SAVE, tool("place_order"), self.says(RECEIPT)], [tool("view_order"), self.says(self.T["no_order"])]):
            self.assertEqual(owed(self.turn(*rows), "en", "address"), [])
        self.assertEqual(owed(self.turn(self.SAVE, self.says(self.ON_FILE), start=state()), "en", "address"), [])      # empty cart

    def test_a_failed_model_call_after_a_change_owes_the_blocks_and_one_with_nothing_done_none(self):
        self.assertEqual(owed(self.turn(self.ADD, failure="http 400"), "en"), ["what changed in the cart", "the cart"])
        self.assertEqual(owed(self.turn({"event": "check", "about": "cart_order_address"}, failure="http 400"), "en"), [])

    def test_a_turn_without_its_start_or_end_is_not_judged(self):
        rows = self.turn(self.ADD)
        self.assertEqual((owed(rows[1:], "en"), owed(rows[:-1], "en")), ([], []))


class SentenceTests(unittest.TestCase):
    """The sentences of plan §3.6 (c): each right, and wrong in one thing."""

    def check(self, *facts, before=None, after, rows=(), language="en"):
        return differing([*rows, reply(*facts)], before=before or after, after=after, language=language, scripts=SCRIPTS)

    def test_the_shop_has_the_sentences_of_the_plan(self):
        new = [(lang, k) for lang in LANGUAGES for k in NEW_TEXTS[lang] if k in SHOP_TEXTS[lang]]
        if not new:
            self.skipTest("the server does not have the new sentences yet")
        self.assertEqual(len(new), 3 * len(NEW_TEXTS["en"]))
        for lang, key in new:
            self.assertEqual(SHOP_TEXTS[lang][key], NEW_TEXTS[lang][key], (lang, key))

    def test_every_language_has_every_sentence_with_the_same_places(self):
        for lang in LANGUAGES:
            self.assertEqual(set(NEW_TEXTS[lang]), set(NEW_TEXTS["en"]))
            for key, text in NEW_TEXTS[lang].items():
                self.assertEqual(text.count("{"), NEW_TEXTS["en"][key].count("{"), (lang, key))

    def test_the_last_order_with_its_status(self):
        for status, word in (("placed", "Placed"), ("fulfilled", "Shipped"), ("delivered", "Delivered"),
                             ("cancelled", "Cancelled")):
            there = state([{"mouse": 2, "pad": 1}], status=status)
            block = LAST.replace("Status: Placed", f"Status: {word}")
            if status != "placed":
                self.assertEqual(self.check(block, after=there), [block])           # only a placed one can be cancelled
                block = block.replace("\nYou can cancel it on the order page.", "")
            self.assertEqual(self.check(block, after=there), [], status)
            for other in {"Placed", "Shipped", "Delivered", "Cancelled", "fulfilled"} - {word}:
                wrong = block.replace(f"Status: {word}", f"Status: {other}")
                self.assertEqual(self.check(wrong, after=there), [wrong], (status, other))

    def test_the_last_order_is_wrong_in_one_thing(self):
        there = state([{"mouse": 2, "pad": 1}, {"keyboard": 1}])
        for right, wrong in (("$94.97", "$94.96"), ("Mouse Pro", "Mouse"), ("2 ×", "1 ×"), ("$29.99 each", "$30.00 each"),
                             ("\nStatus: Placed", ""), ("\nYou can cancel it on the order page.", ""),
                             ("Your last order:", "Your cart:"), ("Shipping: $15.00", "Shipping: free"),
                             ("Total: $94.97", "Total: $94.97\nMissing for free shipping: $70.03")):
            block = LAST.replace(right, wrong, 1)
            self.assertNotEqual(block, LAST)
            self.assertEqual(self.check(block, after=there), [block], wrong)
        older = state([{"keyboard": 1}, {"mouse": 2, "pad": 1}])
        self.assertEqual(self.check(LAST, after=older), [LAST])
        self.assertEqual(self.check(LAST, after=state()), [LAST])

    def test_an_order_of_which_the_status_is_not_known_is_not_right(self):
        there = state([{"mouse": 2, "pad": 1}])
        del there["orders"][0]["status"]
        self.assertEqual(self.check(LAST, after=there), [LAST])

    def test_where_to_cancel_may_be_a_block_of_its_own_below_the_order_only(self):
        there = state([{"mouse": 2, "pad": 1}])
        order, cancel = LAST.rsplit("\n", 1)
        self.assertEqual(self.check(order, cancel, after=there), [])
        self.assertEqual(self.check(cancel, after=there), [cancel])
        shipped = state([{"mouse": 2, "pad": 1}], status="fulfilled")
        self.assertEqual(self.check(order, cancel, after=shipped), [order, cancel])

    def test_no_order_is_said_only_without_one(self):
        self.assertEqual(self.check("You have no order yet.", after=state()), [])
        self.assertEqual(self.check("You have no order yet.", after=state([{"mouse": 1}])), ["You have no order yet."])
        self.assertEqual(self.check("Todavía no tienes ningún pedido.", after=state(), language="es"), [])

    def test_the_last_order_before_the_order_of_the_same_turn(self):
        before, after = state([{"mouse": 2, "pad": 1}], mouse=1, address=ADDRESS), \
            state([{"mouse": 1}, {"mouse": 2, "pad": 1}], address=ADDRESS)
        rows = [reply(LAST), tool("place_order"), reply()]
        self.assertEqual(differing(rows, before=before, after=after, language="en", scripts=SCRIPTS), [])
        self.assertEqual(differing(rows[1:2] + rows[:1], before=before, after=after, language="en", scripts=SCRIPTS), [LAST])

    def test_the_thanks_stand_under_a_receipt_and_nowhere_else(self):
        before, after = state(mouse=2, pad=1, address=ADDRESS), state([{"mouse": 2, "pad": 1}], ADDRESS)
        for facts in ([RECEIPT, THANKS], [f"{RECEIPT}\n{THANKS}"], [RECEIPT]):
            self.assertEqual(self.check(*facts, before=before, after=after), [])
        for facts in ([THANKS], [LAST, THANKS], [THANKS, RECEIPT]):
            self.assertEqual(self.check(*facts, before=before, after=after), [THANKS])
        cancel = f"{RECEIPT}\nYou can cancel it on the order page."
        self.assertEqual(self.check(cancel, before=before, after=after), [cancel])
        missing = f"{RECEIPT}\nMissing for free shipping: $70.03"
        self.assertEqual(self.check(missing, before=before, after=after), [missing])

    def test_the_address_for_the_next_order(self):
        line = f"Delivery address for your next order: {ADDRESS}"
        self.assertEqual(self.check(line, after=state(address=ADDRESS)), [])
        self.assertEqual(self.check(line, after=state(address="12  Elm Street,\nSpringfield, IL 62704")), [])
        for wrong, there in ((line.replace("12 Elm", "13 Elm"), ADDRESS), (line, "elsewhere"), (line, None),
                             (line.replace("for your next order", ""), ADDRESS),
                             (line.replace("Delivery address for your next order", "Endereço de entrega do seu próximo pedido"),
                              ADDRESS)):
            self.assertEqual(self.check(wrong, after=state(address=there)), [wrong])
        self.assertEqual(self.check("No delivery address is saved.", after=state()), [])
        self.assertEqual(self.check("No delivery address is saved.", after=state(address=ADDRESS)),
                         ["No delivery address is saved."])

    def test_the_line_on_free_shipping_at_the_limit(self):
        scripts = Scripts.load()
        for price, line in ((149.99, "Shipping: $15.00\nTotal: $164.99\nMissing for free shipping: $0.01"),
                            (150.0, "Shipping: free\nTotal: $150.00")):
            scripts.products = {**scripts.products, MOUSE: {**scripts.products[MOUSE], "price": price}}
            there = {"cart": scripts.cart({MOUSE: 1}), "orders": [], "address": None}
            block = f"Your cart:\n- 1 × {MOUSE}: ${price:.2f}\nSubtotal: ${price:.2f}\n{line}"
            self.assertEqual(differing([reply(block)], before=there, after=there, language="en", scripts=scripts), [])
        wrong = block + "\nMissing for free shipping: $0.00"
        self.assertEqual(differing([reply(wrong)], before=there, after=there, language="en", scripts=scripts), [wrong])

    def test_a_tool_result_with_words_to_the_agent_after_it(self):
        row = {**tool("add_to_cart", PAD, 1), "result": '{"found": true}\nThe shop shows this to the customer.'}
        first = f"Your cart:\n- 2 × {MOUSE}: $59.98 ($29.99 each)\nSubtotal: $59.98\nShipping: $15.00\nTotal: $74.98\n" \
                "Missing for free shipping: $90.02"
        rows = [reply(first), row, reply(f"Added 1 × {PAD}", CART)]
        self.assertEqual(differing(rows, before=state(mouse=2), after=state(mouse=2, pad=1), language="en", scripts=SCRIPTS), [])

    def test_the_words_of_the_agent_are_told_from_the_fixed_answer(self):
        for lang in LANGUAGES:
            self.assertEqual(agents_words({"ownWords": TEXTS[lang]["fallback"]}, lang), "")
        self.assertEqual(agents_words({"ownWords": None}, "en"), "")
        self.assertEqual(agents_words({"ownWords": " Done. "}, "en"), "Done.")


class QuestionTests(unittest.TestCase):
    def check(self, before, after, *questions, facts=None):
        cart = next((line for line in facts or ()), None)
        rows = [{**reply(*([cart] if cart else [])), "question": q} for q in questions]
        return differing(rows, before=before, after=after, language="en", scripts=SCRIPTS)

    ONE = (f"Your cart:\n- 1 × {MOUSE}: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99\n"
           "Missing for free shipping: $120.01")

    def test_the_address_in_the_shops_question(self):
        there, none = state(mouse=1, address=ADDRESS), state(mouse=1)
        right, wrong = (f"Delivery address: {a}\nShall I place this order?" for a in (ADDRESS, "elsewhere"))
        self.assertEqual(self.check(there, there, right, None, facts=[self.ONE]), [])
        self.assertEqual(self.check(none, there, right, facts=[self.ONE]), [])                 # given in this message
        self.assertIn("Delivery address: elsewhere", self.check(there, there, wrong, facts=[self.ONE]))
        self.assertIn(f"Delivery address: {ADDRESS}", self.check(there, none, right, facts=[self.ONE]))

    def test_the_question_for_the_order_stands_below_cart_and_address(self):
        there = state(mouse=1, address=ADDRESS)
        ask = "Shall I place this order?"
        self.assertEqual(self.check(there, there, ask, facts=[self.ONE]), [ask])
        self.assertEqual(self.check(there, there, f"Delivery address: {ADDRESS}\n{ask}"), [ask])

    def test_the_question_for_the_address_stands_below_the_cart_and_without_an_address(self):
        ask = "What is your delivery address? I will place the order once I have it."
        there, none = state(mouse=1, address=ADDRESS), state(mouse=1)
        self.assertEqual(self.check(none, none, ask, facts=[self.ONE]), [])
        self.assertEqual(self.check(none, none, ask), [ask])
        self.assertEqual(self.check(there, there, ask, facts=[self.ONE]), [ask])

    def test_an_address_that_changed_between_two_messages_of_a_turn(self):
        old, new = state(mouse=1, address=ADDRESS), state(mouse=1, address="elsewhere")
        first, last = (f"Delivery address: {a}" for a in (ADDRESS, "elsewhere"))
        self.assertEqual(self.check(old, new, first, last), [])
        self.assertEqual(self.check(old, new, first, first), [first])           # the last one has the new one

    def test_the_questions_about_products_have_exact_names(self):
        there = state(mouse=2, pad=1)
        for right in (f"Shall I add 1 × {KEYBOARD} to your cart?", f"{PAD}: how many would you like?", f"Do you mean {MOUSE} or {PAD}?",
                      f"Do you mean {MOUSE}, {KEYBOARD} or {PAD}?", "Which product do you mean?",
                      "Which delivery address should I save?", f"You already have 2 × {MOUSE}. Add 1 more?",
                      f"Shall I add 1 × {KEYBOARD} and 1 × {HUB} to your cart?",
                      f"Shall I add 1 × {KEYBOARD}, 1 × {HUB} and 1 × {SSD} to your cart?",
                      f"{PAD} and {MOUSE}: how many of each would you like?",
                      f"{PAD}, {KEYBOARD} and {MOUSE}: how many of each would you like?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 more × {MOUSE} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE} and 1 × {PAD}. "
                      f"Shall I add 3 more × {MOUSE} and 12 more × {PAD} to your cart?",
                      f"You already have 1 × {PAD} and 2 × {MOUSE}. "
                      f"Shall I add 1 more × {PAD}, 1 × {KEYBOARD} and 1 more × {MOUSE} to your cart?"):
            self.assertEqual(self.check(there, there, right), [], right)
        for wrong in ("Shall I add 1 × Mechanical Keyboard to your cart?", f"Shall I add 2 × {KEYBOARD} to your cart?",
                      "mouse pads: how many would you like?", f"Do you mean {MOUSE} or the pad?", "Do you want anything else?",
                      f"You already have 3 × {MOUSE}. Add 1 more?", f"You already have 1 × {KEYBOARD}. Add 1 more?",
                      f"{PAD}: ¿cuántas unidades quieres?",
                      f"Shall I add 1 × {KEYBOARD} and 1 × the mouse to your cart?",
                      f"{PAD} and {PAD}: how many of each would you like?", f"Do you mean {MOUSE} or {MOUSE}?",
                      # it hides what the cart has, or names a product twice
                      f"Shall I add 1 × {MOUSE} to your cart?", f"Shall I add 1 × {MOUSE} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 more × {MOUSE} and 1 × {PAD} to your cart?",
                      f"Shall I add 1 × {KEYBOARD} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 more × {MOUSE}, 1 × {KEYBOARD} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 more × {MOUSE} and 1 more × {MOUSE} to your cart?",
                      f"Shall I add 1 × {KEYBOARD} and 2 × {MOUSE} to your cart?",
                      f"Shall I add 1 × {KEYBOARD} or 1 × {MOUSE} to your cart?",
                      f"Shall I add 1 × {KEYBOARD} and {MOUSE} to your cart?",
                      f"{PAD}: how many of each would you like?", f"{PAD} and mice: how many of each would you like?",
                      f"You already have 1 × {MOUSE}. Shall I add 1 more × {MOUSE} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {PAD} and 1 × {MOUSE}. Shall I add 1 more × {PAD} and 1 more × {MOUSE} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 0 more × {MOUSE} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 2 more × {MOUSE} and 2 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 × {MOUSE} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 more × {PAD} and 1 × {KEYBOARD} to your cart?",
                      f"You already have 2 × {MOUSE}. Shall I add 1 more × {MOUSE} and 1 more × {PAD} to your cart?"):
            self.assertEqual(self.check(there, there, wrong), [wrong], wrong)

    # .. the numbers of an offer: those that the agent gave ..

    IDS = {name: SCRIPTS.products[name]["productId"] for name in (MOUSE, KEYBOARD, PAD)}

    def offer(self, *products, ask="add", rewrite=None, faults=()):
        """A `check` line; `products`: `(name, number)`, or a name alone as in records without numbers."""
        return {"event": "check", "ask": ask, "rewrite": rewrite, "faults": [{"check": f} for f in faults], "askProducts": [
            self.IDS[p] if isinstance(p, str) else {"productId": self.IDS[p[0]], **({"quantity": p[1]} if p[1] else {})}
            for p in products]}

    def held(self, name, quantity=None):
        return {**tool("add_to_cart", name, quantity, status="held"), "reason": "already in the cart"}

    def numbers(self, rows, question, **held):
        there = state(**held)
        return differing([*rows, {**reply(), "question": question}], before=there, after=there, language="en", scripts=SCRIPTS)

    def right_only(self, rows, right):
        """Of the questions for 1 to 6 more mice, only the one for `right` is the shop's."""
        for number in range(1, 7):
            question = f"You already have 1 × {MOUSE}. Add {number} more?"
            self.assertEqual(self.numbers(rows, question, mouse=1), [] if number == right else [question], (rows, number))

    def test_the_question_has_the_numbers_that_the_agent_gave(self):
        two = "Shall I add {} × " + KEYBOARD + " and {} × " + PAD + " to your cart?"
        row = self.offer((KEYBOARD, 2), (PAD, 1))
        for numbers, right in (((2, 1), True), ((1, 2), False), ((1, 1), False), ((2, 2), False), ((3, 1), False)):
            question = two.format(*numbers)
            self.assertEqual(self.numbers([row], question), [] if right else [question])
        for more, right in ((2, True), (1, False)):
            for question in (f"You already have 1 × {MOUSE}. Add {more} more?",
                             f"You already have 1 × {MOUSE}. Shall I add {more} more × {MOUSE} and 3 × {KEYBOARD} to your cart?"):
                self.assertEqual(self.numbers([self.offer((MOUSE, 2), (KEYBOARD, 3))], question, mouse=1),
                                 [] if right else [question])

    def test_the_question_has_the_number_that_the_agent_gave_last(self):
        again = f"You already have 1 × {MOUSE}. Add {{}} more?"
        for rows, right in (([self.held(MOUSE, 3)], 3), ([self.held(MOUSE)], 1), ([self.held(MOUSE, 3), self.held(MOUSE, 4)], 4),
                            ([self.held(MOUSE, 3), self.offer((MOUSE, 2))], 2), ([self.offer((MOUSE, 2)), self.held(MOUSE, 3)], 3),
                            ([self.offer((MOUSE, 2)), self.offer((MOUSE, 5))], 5),
                            ([self.held(MOUSE, 3), self.offer((MOUSE, 5)), {**reply(), "question": again.format(5)}], 5),
                            ([self.offer((MOUSE, 5)), self.held(MOUSE, 3), {**reply(), "question": again.format(3)}], 3),
                            # a record without numbers
                            ([self.held(MOUSE, 3), self.offer(MOUSE)], 3)):
            for number in range(1, 7):
                question = again.format(number)
                self.assertEqual(self.numbers(rows, question, mouse=1), [] if number == right else [question], (rows, number))

    def test_a_message_written_again_is_recorded_after_what_was_held_meanwhile(self):
        """So nobody can tell from the record which of the two came last."""
        rows = [self.held(MOUSE, 3), self.offer((MOUSE, 2), rewrite="It is good.")]
        for number, right in ((3, True), (2, True), (1, False)):
            question = f"You already have 1 × {MOUSE}. Add {number} more?"
            self.assertEqual(self.numbers(rows, question, mouse=1), [] if right else [question])

    def test_a_held_number_counts_when_the_offer_never_got_its_own(self):
        wrong = (self.offer((MOUSE, None)), self.offer((MOUSE, 2), (KEYBOARD, None), faults=["quantity"]))
        for first in ([], [{**wrong[1], "rewrite": "Good."}]):
            for rows in ([self.held(MOUSE, 3), *first, wrong[1]], [*first, self.held(MOUSE, 3), wrong[1]]):
                self.right_only(rows, 3)
        self.right_only([self.held(MOUSE), wrong[1]], 1)
        self.right_only([self.held(MOUSE, 3), {**wrong[0], "faults": [{"check": "quantity"}]}], 3)

    def test_an_offer_takes_the_place_of_the_one_before(self):
        others = (self.offer((KEYBOARD, 1)), self.offer((KEYBOARD, 1), faults=["quantity"]),
                  self.offer((KEYBOARD, None), ask="how_many"), self.offer((KEYBOARD, None), ask="which"),
                  self.offer(ask="address"))
        for other in others:
            self.right_only([self.held(MOUSE, 3), self.offer((MOUSE, 2)), other], 3)
            # held by nobody, the older offer is no longer asked about, with any number
            self.right_only([self.offer((MOUSE, 2)), other], None)
            question = f"Shall I add 1 × {PAD} to your cart?"
            self.assertEqual(self.numbers([self.offer((PAD, 1)), other], question), [question])
        for other in (self.offer((KEYBOARD, 1), ask=None), {**self.offer(), "askProducts": [{"productId": "no-such"}]}):
            self.right_only([self.held(MOUSE, 3), self.offer((MOUSE, 2)), other], 2)

    def test_a_held_call_without_a_number_keeps_the_one_that_was_said(self):
        two, hub = self.offer((MOUSE, 2)), self.offer((KEYBOARD, 1))
        wrong = self.offer((MOUSE, None), faults=["quantity"])
        for rows, right in (([two, self.held(MOUSE)], 2), ([two, self.held(MOUSE), hub], 2), ([two, hub, self.held(MOUSE)], 2),
                            ([two, wrong, self.held(MOUSE)], 2), ([two, self.held(MOUSE), {**wrong, "rewrite": ""}], 2),
                            ([self.held(MOUSE, 3), self.held(MOUSE)], 3), ([self.held(MOUSE, 3), two, self.held(MOUSE)], 2),
                            ([two, self.held(MOUSE, 3), self.held(MOUSE)], 3), ([self.held(MOUSE), two], 2),
                            ([two, {**reply(), "question": f"You already have 1 × {MOUSE}. Add 2 more?"}, self.held(MOUSE)], 2)):
            self.right_only(rows, right)

    def test_the_number_of_a_message_written_again_may_be_that_of_a_held_call_before_or_after_it(self):
        """The shop has 2 for the held call if the offer came first, else 1; then another offer came."""
        rows = [self.held(MOUSE), self.offer((MOUSE, 2), rewrite="It is good."), self.offer((KEYBOARD, 1))]
        for number, right in ((1, True), (2, True), (3, False)):
            question = f"You already have 1 × {MOUSE}. Add {number} more?"
            self.assertEqual(self.numbers(rows, question, mouse=1), [] if right else [question])

    def test_an_offer_without_a_right_number_makes_no_question(self):
        question = f"Shall I add 1 × {KEYBOARD} to your cart?"
        for row in (self.offer((KEYBOARD, None)), self.offer((KEYBOARD, 1), faults=["quantity"]),
                    self.offer(KEYBOARD, faults=["quantity"])):
            self.assertEqual(self.numbers([row], question), [question])
            self.assertEqual(self.numbers([row, self.offer((KEYBOARD, 1))], question), [])
        self.assertEqual(self.numbers([self.offer((KEYBOARD, 1), faults=["name"])], question), [])

    def test_in_a_record_without_numbers_an_offer_is_one_of_each(self):
        for rows in ([], [self.offer(KEYBOARD)], [{"event": "check", "ask": "add", "rewrite": None, "faults": []}]):
            for number in (1, 2):
                question = f"Shall I add {number} × {KEYBOARD} to your cart?"
                self.assertEqual(self.numbers(rows, question), [] if number == 1 else [question])

    def after(self, message, *rows, **held):
        return [{"event": "turn_start", "visitorMessage": message, **state(**held)}, *rows]

    def test_what_the_agent_added_in_the_turn_is_not_offered_again(self):
        done = {**tool("add_to_cart", KEYBOARD, 1), "result": json.dumps({"found": True})}
        one = f"You already have 1 × {KEYBOARD}. Add 1 more?"
        def found(message, *rows):
            rows = self.after(message, *rows)
            return differing([*rows, {**reply(), "question": one}], before=state(), after=state(keyboard=1), language="en",
                             scripts=SCRIPTS)
        offer = self.offer((KEYBOARD, 1))
        for message, right in (("a keyboard", False), (f"Add 1 {KEYBOARD}.", False), (f"Add 2 {KEYBOARD}s.", True),
                               (f"add 2x {KEYBOARD.lower()}", True), (f"2 {PAD}", False),
                               ("Yes, please", True), ("Sim, isso", True), ("S\u00ed.", True)):      # what he agreed to is not known
            for rows in ([done, offer], [offer, done, offer]):
                with self.subTest(message=message, rows=len(rows)):
                    self.assertEqual(found(message, *rows), [] if right else [one])
        # less than what is missing is no second addition
        self.assertEqual(found(f"Add 3 {KEYBOARD}.", done, offer), [])
        # an offer made before the addition is answered by it
        self.assertEqual(found(f"Add 2 {KEYBOARD}.", offer, done), [one])
        # and one that the shop dropped is none
        self.assertEqual(found(f"Add 2 {KEYBOARD}.", done, self.offer((KEYBOARD, 1), faults=["added"])), [])
        rows = [done, offer, {**reply(), "question": one}]
        self.assertEqual(differing(rows, before=state(), after=state(keyboard=1), language="en", scripts=SCRIPTS), [])

    def test_the_other_products_of_such_an_offer_stay(self):
        done = {**tool("add_to_cart", KEYBOARD, 1), "result": json.dumps({"found": True})}
        row = self.offer((KEYBOARD, 1), (PAD, 2))
        row["faults"] = [{"check": "added", "found": KEYBOARD, "sentence": ""}]
        def found(question, *rows):
            return differing([*self.after("both", *rows), {**reply(), "question": question}], before=state(),
                             after=state(keyboard=1), language="en", scripts=SCRIPTS)
        for question, right in ((f"Shall I add 2 × {PAD} to your cart?", True), (f"Shall I add 1 × {PAD} to your cart?", False),
                                (f"You already have 1 × {KEYBOARD}. Shall I add 1 more × {KEYBOARD} and 2 × {PAD} to your cart?", False)):
            for rows in ([done, row], [self.offer((KEYBOARD, 1), (PAD, 2)), done]):
                self.assertEqual(found(question, *rows), [] if right else [question], (question, rows))
        # an offer of which nothing is left takes the place of none
        only = {**self.offer((KEYBOARD, 1)), "faults": row["faults"]}
        self.assertEqual(found(f"Shall I add 2 × {PAD} to your cart?", self.offer((PAD, 2)), done, only), [])

    def test_a_call_that_took_nothing_out_leaves_the_offer(self):
        """The shop answers with `found`, although the product was not in the cart."""
        question = f"Shall I add 1 × {KEYBOARD} to your cart?"
        for call in (tool("remove_from_cart", KEYBOARD, 1), tool("remove_from_cart", KEYBOARD), tool("clear_cart")):
            rows = self.after("s\u00ed", self.offer((KEYBOARD, 1)), call)
            self.assertEqual(differing([*rows, {**reply(), "question": question}], before=state(), after=state(),
                                       language="en", scripts=SCRIPTS), [], call)
        again = f"You already have 1 × {KEYBOARD}. Add 1 more?"
        rows = self.after("s\u00ed", self.offer((KEYBOARD, 1)), tool("remove_from_cart", KEYBOARD, 1), keyboard=2)
        self.assertEqual(differing([*rows, {**reply(), "question": again}], before=state(keyboard=2), after=state(keyboard=1),
                                   language="en", scripts=SCRIPTS), [again])

    def test_a_held_call_counts_up_to_the_next_reply_only(self):
        again = f"You already have 1 × {MOUSE}. Add {{}} more?"
        rows = [self.held(MOUSE, 3), {**reply(), "question": again.format(3)}, self.offer(MOUSE)]       # without numbers
        self.assertEqual(self.numbers(rows, again.format(1), mouse=1), [])

    def test_what_the_agent_declared_may_be_anything(self):
        question = f"Shall I add 1 × {KEYBOARD} to your cart?"
        for products in (None, 7, "x", {}, [7], [None], [{}], [{"productId": ["x"], "quantity": 2}], [{"productId": "no-such"}]):
            row = {**self.offer(), "askProducts": products}
            self.assertEqual(self.numbers([row], question), [], products)

    def test_an_offer_is_right_if_the_product_may_have_come_by_a_click_after_it(self):
        empty, there = state(), state(mouse=1)
        offer = f"Shall I add 1 × {MOUSE} and 1 × {KEYBOARD} to your cart?"
        for time, right in ((1_000, True), (90_000, False)):            # the click was at 50,000
            click = {"event": "action", "op": "click", "product": MOUSE, "quantity": 1, "time": 50_000}
            row = {**reply(), "question": offer, "time": time}
            self.assertEqual(differing([row], before=empty, after=there, language="en", scripts=SCRIPTS, clicks=[click]),
                             [] if right else [offer])

    def test_the_question_how_many_in_each_language_and_with_marks_in_the_name(self):
        there = state(mouse=2)
        odd = 'Cable (2 m), the "Pro" one'
        with mock.patch.dict(SCRIPTS.products, {odd: {"productId": "odd", "price": 1}}):
            offer = f"You already have 2 × {MOUSE}. Shall I add 1 more × {MOUSE} and 3 × {odd} to your cart?"
            for number, right in ((3, True), (1, False)):
                row = {**self.offer((MOUSE, 1)), "askProducts": [
                    {"productId": self.IDS[MOUSE], "quantity": 1}, {"productId": "odd", "quantity": number}]}
                self.assertEqual(self.numbers([row], offer, mouse=2), [] if right else [offer])
            self.assertEqual(self.numbers([], f"You already have 2 × {MOUSE} and 1 × {odd}. Shall I add 1 more × {MOUSE} and "
                                              f"3 more × {odd} to your cart?", mouse=2) != [], True)
            for language, words in (("en", "how many would you like?"), ("pt-BR", "quantas unidades você quer?"),
                                    ("es", "¿cuántas unidades quieres?")):
                def check(question, language=language):
                    return differing([{**reply(), "question": question}], before=there, after=there, language=language, scripts=SCRIPTS)
                for name in (PAD, odd):
                    self.assertEqual(check(f"{name}: {words}"), [])
                for wrong in (f"Cable: {words}", f"{PAD}: 2 m: {words}", f"Good. {PAD}: {words}"):
                    self.assertEqual(check(wrong), [wrong])


    def test_the_questions_about_several_products_are_those_of_the_shop_in_each_language(self):
        products = [{"productId": name, "name": name} for name in (MOUSE, KEYBOARD, PAD)]
        shop = load_by_path("shop_reply_texts_again", SERVER_PACKAGE / "shop_replies.py")
        for language in LANGUAGES:
            for held in ({}, {MOUSE: 2}, {MOUSE: 2, PAD: 1}):
                cart = {"items": [{"productId": name, "quantity": n} for name, n in held.items()]}
                there = {"cart": SCRIPTS.cart(held), "address": None, "orders": []}
                for size in (2, 3):
                    for numbers in ({MOUSE: 1, KEYBOARD: 1, PAD: 1}, {MOUSE: 3, KEYBOARD: 2, PAD: 12}, None):
                        names = [p["name"] for p in products[:size]]
                        question = (shop.add_question(products[:size], numbers, cart, language) if numbers
                                    else shop.how_many_question(names, language))
                        rows = [self.offer(*((name, numbers[name]) for name in names))] if numbers else []
                        self.assertEqual(differing([*rows, {**reply(), "question": question}], before=there, after=there,
                                                   language=language, scripts=SCRIPTS), [], question)


class OpenerTests(unittest.TestCase):
    QUESTION = f"Delivery address: {ADDRESS}\nShall I place this order?"

    def test_the_opener_is_cart_and_question(self):
        there = state(mouse=2, pad=1, address=ADDRESS)
        self.assertEqual(opener(f"{CART}\n\n{self.QUESTION}", there, "en", SCRIPTS), ([CART], self.QUESTION, []))

    def test_its_first_line_stands_above_a_filled_cart_only(self):
        there, first = state(mouse=2, pad=1, address=ADDRESS), "Let's complete your order."
        for gap in ("\n", "\n\n"):
            self.assertEqual(opener(f"{first}{gap}{CART}\n\n{self.QUESTION}", there, "en", SCRIPTS),
                             ([first, CART], self.QUESTION, []))
        self.assertEqual(opener(f"{first}\n\nYour cart is empty.", state(), "en", SCRIPTS)[2], [first])
        self.assertEqual(opener("Your cart is empty.", state(), "en", SCRIPTS), (["Your cart is empty."], "", []))
        wrong = opener(f"Vamos concluir o seu pedido.\n\n{CART}\n\n{self.QUESTION}", there, "en", SCRIPTS)[2]
        self.assertIn("Vamos concluir o seu pedido.", wrong)

    def test_a_wrong_total_and_another_address_are_named(self):
        there = state(mouse=2, pad=1, address=ADDRESS)
        wrong = CART.replace("$94.97", "$95.97")
        self.assertEqual(opener(f"{wrong}\n\n{self.QUESTION}", there, "en", SCRIPTS)[2], [wrong])
        line = "Delivery address: elsewhere"
        self.assertIn(line, opener(f"{CART}\n\n{line}\nShall I place this order?", there, "en", SCRIPTS)[2])


if __name__ == "__main__":
    unittest.main()
