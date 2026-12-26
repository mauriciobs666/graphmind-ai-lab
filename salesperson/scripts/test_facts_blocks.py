"""Offline tests for facts_blocks.py. The blocks are written out as the shop shows them.

    python3 -m unittest salesperson/scripts/test_facts_blocks.py -v
"""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from facts_blocks import differing, opener  # noqa: E402
from shop_agent_scripts import Scripts  # noqa: E402

SCRIPTS = Scripts.load()
MOUSE, PAD, KEYBOARD = "Wireless Mouse Pro", "Gaming Mouse Pad XL", "Mechanical Keyboard K200"
ADDRESS = "12 Elm Street, Springfield, IL 62704"
CART = f"""Your cart:
- 2 × {MOUSE}: $59.98
- 1 × {PAD}: $19.99
Subtotal: $79.97
Shipping: $15.00
Total: $94.97"""
RECEIPT = f"""Order placed:
- 2 × {MOUSE}: $59.98
- 1 × {PAD}: $19.99
Subtotal: $79.97
Shipping: $15.00
Total: $94.97
Delivery address: {ADDRESS}"""


def state(orders=(), address=None, **held):
    names = {"mouse": MOUSE, "pad": PAD, "keyboard": KEYBOARD}
    return {"cart": SCRIPTS.cart({names[k]: n for k, n in held.items()}), "address": address,
            "orders": [SCRIPTS.cart({names[k]: n for k, n in o.items()}) for o in orders]}


def tool(name, product=None, quantity=None, status="done", found=True):
    arguments = {} if product is None else {"productId": SCRIPTS.products[product]["productId"]}
    if quantity is not None:
        arguments["quantity"] = quantity
    return {"event": "tool", "name": name, "arguments": arguments, "status": status,
            "result": json.dumps({"found": found}), "reason": None}


def reply(*facts):
    return {"event": "reply", "facts": list(facts), "ownWords": "", "question": None}


class BlockTests(unittest.TestCase):
    def check(self, rows, before, after, language="en", clicks=()):
        return differing(rows, before=before, after=after, language=language, scripts=SCRIPTS, clicks=clicks)

    def test_the_cart_of_the_graph_in_any_order_of_its_lines(self):
        both = state(mouse=2, pad=1)
        self.assertEqual(self.check([reply(CART)], both, both), [])
        self.assertEqual(self.check([reply(CART)], both, state(pad=1, mouse=2)), [])

    def test_every_figure_name_and_label_of_a_cart_is_compared(self):
        both = state(mouse=2, pad=1)
        for right, wrong in (("$59.98", "$59.99"), ("$94.97", "$79.97"), ("$79.97\n", "$79.98\n"), ("2 ×", "3 ×"),
                             ("Mouse Pro", "Mouse"), ("Shipping: $15.00", "Shipping: free"),
                             ("Subtotal", "Zwischensumme"), ("Your cart:", "Tu carrito:"),
                             (f"- 1 × {PAD}: $19.99\n", "")):
            block = CART.replace(right, wrong, 1)
            self.assertNotEqual(block, CART)
            self.assertEqual(self.check([reply(block)], both, both), [block], wrong)

    def test_the_language_of_the_conversation(self):
        held = state(mouse=1)
        block = f"Seu carrinho:\n- 1 × {MOUSE}: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99"
        self.assertEqual(self.check([reply(block)], held, held, "pt-BR"), [])
        self.assertEqual(self.check([reply(block)], held, held, "es"), [block])
        self.assertEqual(self.check([reply("Tu carrito está vacío.")], state(), state(), "es"), [])
        self.assertEqual(self.check([reply("Your cart is empty.")], held, held), ["Your cart is empty."])

    def test_with_a_click_during_the_turn_both_carts_are_right(self):
        click = [{"op": "add", "product": KEYBOARD, "quantity": 1}]
        after = state(mouse=2, pad=1, keyboard=1)
        self.assertEqual(self.check([reply(CART)], state(mouse=2, pad=1), after, clicks=click), [])
        self.assertEqual(self.check([reply(CART)], state(mouse=2, pad=1), after), [CART])
        wrong = CART.replace("$94.97", "$1.00")
        self.assertEqual(self.check([reply(wrong)], state(mouse=2, pad=1), after, clicks=click), [wrong])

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
        first = f"Your cart:\n- 2 × {MOUSE}: $59.98\nSubtotal: $59.98\nShipping: $15.00\nTotal: $74.98"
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


class OpenerTests(unittest.TestCase):
    def test_the_opener_is_cart_and_question(self):
        there = state(mouse=2, pad=1, address=ADDRESS)
        question = f"Delivery address: {ADDRESS}\nShall I place this order?"
        self.assertEqual(opener(f"{CART}\n\n{question}", there, "en", SCRIPTS), ([CART], question, []))

    def test_a_wrong_total_and_another_address_are_named(self):
        there = state(mouse=2, pad=1, address=ADDRESS)
        wrong = CART.replace("$94.97", "$95.97")
        self.assertEqual(opener(f"{wrong}\n\nShall I place this order?", there, "en", SCRIPTS)[2], [wrong])
        line = "Delivery address: elsewhere"
        self.assertEqual(opener(f"{CART}\n\n{line}\nShall I place this order?", there, "en", SCRIPTS)[2], [line])


if __name__ == "__main__":
    unittest.main()
