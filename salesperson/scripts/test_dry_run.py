"""Offline tests for dry_run.py: a small conversation written out by hand, in which every value of
method note §7.3 is changed in turn and must be noticed.

    python3 -m unittest salesperson/scripts/test_dry_run.py -v
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dry_run  # noqa: E402

LONG = json.dumps({"saved": True, "name": "x" * 9_000})
HELD = json.dumps({"held": True, "reason": "Not added: Mouse was already in the cart before this message."})
MODEL = "stub/shop"
EMPTY = {"items": [], "subtotal": 0, "shipping": 0, "total": 0}
ONE = {"items": [{"name": "Mouse", "quantity": 2, "price": 2.5, "lineTotal": 5.0}], "subtotal": 5.0, "shipping": 15.0,
       "total": 20.0}
CONTEXT = ('CONTEXT:\n{"cart": {"items": [{"name": "Mouse", "quantity": 2}]}, "language": "en", '
           '"earlierMessagesNotShown": true}')
ORDER = "Shall I place this order?"
#: The last text of the agent: a label it copied, a sound sentence, and a wrong question.
LAST = "Shop (already shown): y\nFine. Do you want the X?"


def call(name, /, **arguments):
    return {"name": name, "arguments": arguments}


def example():
    """One conversation: an earlier exchange, then a turn with four model calls."""
    chat = [
        {"msgId": "m1", "role": "user", "text": "Hello", "createdAt": 1_000},
        {"msgId": "m2", "role": "assistant", "text": "Hi.", "createdAt": 1_100},
        {"msgId": "m3", "role": "user", "text": "One more?", "createdAt": 2_000},
        {"msgId": "m4", "role": "assistant", "text": f"Cart: 1\n\nFine.\n\n{ORDER}", "createdAt": 2_500}]
    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "..."},
            {"role": "assistant", "content": "Assistant: Hi."},
            {"role": "user", "content": "Customer: One more?\n\n" + CONTEXT}]
    results = [{"role": "assistant", "content": "", "tool_calls": []}, {"role": "tool", "content": LONG},
               {"role": "tool", "content": HELD}, {"role": "tool", "content": "Not sent."}]
    posted = {"role": "tool", "content": '{"posted": "m4"}'}
    sent = [
        {"line": "x", "status": 200, "model": "shop", "reported": "shop-20260101", "messages": head, "toolCalls": [call("save_profile", name="x"), call("add", n=1)],
         "inputTokens": 101, "outputTokens": 11},
        {"line": "query generator", "status": 200, "model": "shop", "reported": "shop-20260101", "messages": [], "toolCalls": [], "inputTokens": 102, "outputTokens": 12},
        {"line": "x", "status": 200, "model": "shop", "reported": "shop-20260101", "messages": head + results[:3], "toolCalls": [call("post_message", text="It is $1.")],
         "inputTokens": 103, "outputTokens": 13},
        {"line": "x", "status": 200, "model": "shop", "reported": "shop-20260101", "messages": head + results, "toolCalls": [
            call("post_message", text=LAST, about="product", ask="which")], "inputTokens": 104, "outputTokens": 14},
        {"line": "x", "status": 200, "model": "shop", "reported": "shop-20260101", "messages": [*head, *results, posted], "toolCalls": [], "inputTokens": 105, "outputTokens": 15}]
    turn = {"turnId": "t1", "threadId": "th", "messageId": "m3"}
    request = {"event": "request", **turn, "messagesSent": 2, "firstMessageId": "m2", "windowCut": True,
               "firstRole": "user", "standIn": True}

    def answer(n):
        return {"event": "answer", **turn, "model": MODEL, "reportedModel": "shop-20260101", "inputTokens": 100 + n,
                "outputTokens": 10 + n, "cost": ((100 + n) * 2 + (10 + n) * 3) / 1e6, "status": "known", "failure": None}

    def tool(name, arguments, result, status, reason):
        return {"event": "tool", **turn, "name": name, "arguments": arguments, "result": result, "status": status,
                "reason": reason}

    def check(original, faults, rewrite, removed, labels, replaced):
        return {"event": "check", **turn, "original": original, "faults": faults, "rewrite": rewrite,
                "removedSentences": removed, "copiedLabels": labels, "replacedQuestion": replaced, "about": None, "ask": None, "leftOut": None,
                "cutEnd": None}
    record = [
        {"event": "turn_start", **turn, "time": 2_010, "visitorMessage": "One more?", "cart": ONE, "orders": [],
         "address": None},
        request, answer(1), tool("save_profile", {"name": "x"}, LONG, "done", None),
        tool("add", {"n": 1}, HELD, "held", "already in the cart"), answer(2),
        request, answer(3), request, answer(4),
        check("It is $1.", [{"rule": "price", "sentence": "It is $1."}], LAST, [], [], None),
        {**check(LAST, [{"rule": "name", "sentence": "Do you want the X?"}], None, ["Do you want the X?"],
                 ["Shop (already shown): y"], ORDER), "about": "product", "ask": "which"},
        {"event": "reply", **turn, "replyId": "m4", "facts": ["Cart: 1"], "ownWords": "Fine.", "question": ORDER, "alone": None,
         "orderQuestionOpen": True, "addressQuestionOpen": False},
        request, answer(5),
        {"event": "turn_end", **turn, "time": 2_600, "cart": ONE, "orders": [], "address": "Elm", "failure": None}]
    log = [{"event": "message", "conversation": "c", "line": "L1", "messageId": "m1", "shown": "Hi.",
            "after": {"cart": EMPTY, "orders": [], "address": None}},
           {"event": "message", "conversation": "c", "line": "L2", "messageId": "m3", "shown": "x",
            "after": {"cart": ONE, "orders": [], "address": "Elm"}, "addressOrder": True,
            "expected": {"cart": EMPTY, "orders": [ONE], "address": "Elm"}}]
    return copy.deepcopy({"record": [dict(r) for r in record], "sent": sent, "log": log, "chats": {"c": chat}})


WARRANTY = "The warranty is 2 years. Your cart has 9 items."
NEW_ADDRESS = dry_run.TEXTS["en"]["ask_new_address"]
SAVED = dry_run.TEXTS["en"]["address_next"].format(address="Elm")
SHOWN = "Your cart:\n- 2 × Mouse: $5.00"
#: The tool the agent calls, its message if it writes one, what the check keeps of it, and the shop's reply.
SHORT_TURNS = {
    "looked": (call("view_cart"), None, {}, ([SHOWN], "", None)),
    "acted": (call("remove_from_cart", productId="p"), {"text": "Done.", "about": "product"}, {"leftOut": "Done."},
              ([SHOWN], "", None)),
    "declared": (None, {"text": "Which one?", "about": "cart_order_address", "ask": "address"}, {"leftOut": "Which one?"},
                 ([SAVED], "", NEW_ADDRESS)),
    "nothing left": (None, {"text": "Your cart has 9 items."}, {"leftOut": "Your cart has 9 items."}, ([SHOWN], "", None)),
    "cut": (None, {"text": WARRANTY, "about": "shop"}, {"cutEnd": "Your cart has 9 items."},
            ([], "The warranty is 2 years.", None)),
}


def short(kind, turn=None, result='{"items": []}', orders=()):
    """One conversation of one turn: a reply of the shop alone, or one whose end was cut off. `turn`: another
    one than that of `SHORT_TURNS`, in which the tool gave `result` and the visitor had `orders`."""
    tool, message, kept, (facts, own, question) = copy.deepcopy(turn or SHORT_TURNS[kind])
    alone = None if kind == "cut" else kind
    ids = {"turnId": f"t-{kind}", "threadId": f"th-{kind}", "messageId": f"v-{kind}"}
    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "Customer: Hm?\n\n" + CONTEXT.replace(
        ', "earlierMessagesNotShown": true', "")}]
    steps = ([(tool, result)] if tool else []) + ([(call("post_message", **message), '{"posted": "x"}' if alone is None
                                                             else "not posted: the shop answers")] if message else [])
    state = {"cart": ONE, "orders": list(orders), "address": None}
    record, sent, messages = [{"event": "turn_start", **ids, "time": 10, "visitorMessage": "Hm?", **state}], [], head
    for n in range(len(steps) + 1):
        sent.append({"line": "x", "status": 200, "model": "shop", "reported": "shop-20260101", "messages": list(messages),
                     "toolCalls": [steps[n][0]] if n < len(steps) else [], "inputTokens": 100, "outputTokens": 10})
        record += [{"event": "request", **ids, "messagesSent": 1, "firstMessageId": ids["messageId"], "windowCut": False,
                    "firstRole": "user", "standIn": False},
                   {"event": "answer", **ids, "model": MODEL, "reportedModel": "shop-20260101", "inputTokens": 100,
                    "outputTokens": 10, "cost": 230 / 1e6, "status": "known", "failure": None}]
        if n < len(steps):
            messages = [*messages, {"role": "assistant", "content": ""}, {"role": "tool", "content": steps[n][1]}]
            if steps[n][0] is tool:
                record.append({"event": "tool", **ids, **tool, "result": steps[n][1], "status": "done", "reason": None})
            else:
                record.append({"event": "check", **ids, "original": message["text"], "faults": [], "rewrite": None,
                               "removedSentences": [], "copiedLabels": [], "replacedQuestion": None, "leftOut": None,
                               "cutEnd": None, "about": message.get("about"), "ask": message.get("ask"), **kept})
    record += [{"event": "reply", **ids, "replyId": f"r-{kind}", "facts": facts, "ownWords": own, "question": question,
                "orderQuestionOpen": False, "addressQuestionOpen": False, "alone": alone},
               {"event": "turn_end", **ids, "time": 30, **state, "failure": None}]
    shown = "\n\n".join(p for p in (*facts, own, question) if p)
    return copy.deepcopy({
        "record": record, "sent": sent, "chats": {kind: [
            {"msgId": ids["messageId"], "role": "user", "text": "Hm?", "createdAt": 1},
            {"msgId": f"r-{kind}", "role": "assistant", "text": shown, "createdAt": 20}]},
        "log": [{"event": "message", "conversation": kind, "line": "L", "messageId": ids["messageId"], "shown": shown,
                 "after": state}]})


def right_cart(held):
    return {EMPTY["total"]: EMPTY, 2: ONE}.get(held.get("Mouse", 0), {**EMPTY, "total": -1})


def compare(data):
    return dry_run.compare(**data, model=MODEL, cost=lambda i, o: i * 2_000 + o * 3_000, cart=right_cart)


def not_covered(data):
    return dry_run.not_covered(data["record"], data["sent"], data["log"])


SEVERAL_QUESTIONS = (
    "Shall I add 1 × A, 1 × B and 1 × C to your cart?", "Adiciono 1 × A e 1 × B ao seu carrinho?",
    "Shall I add 2 × A to your cart?", "Adiciono 12 × A e 1 × B ao seu carrinho?", "¿Agrego 3 × A y 2 × B a tu carrito?",
    "¿Agrego 1 × A y 1 × B a tu carrito?", "You already have 2 × A. Shall I add 1 more × A and 1 × B to your cart?",
    "You already have 2 × A and 1 × B. Shall I add 1 more × A and 2 more × B to your cart?",
    "Você já tem 2 × A e 1 × B. Adiciono mais 1 × A e mais 2 × B ao seu carrinho?",
    "Ya tienes 2 × A y 1 × B. ¿Agrego 1 × A más y 2 × B más a tu carrito?",
    "Você já tem 2 × A. Adiciono mais 1 × A e 1 × B ao seu carrinho?",
    "Ya tienes 2 × A. ¿Agrego 1 × A más y 1 × B a tu carrito?", "A and B: how many of each would you like?",
    "A e B: quantas unidades de cada produto você quer?", "A y B: ¿cuántas unidades quieres de cada producto?")


class CompareTests(unittest.TestCase):
    maxDiff = None

    def test_equal_records_have_no_problem_and_cover_the_planned_cases(self):
        data = example()
        self.assertEqual([p for p in compare(data) if "L1" not in p], [])
        for kind in SHORT_TURNS:
            one = short(kind)
            with self.subTest(kind):
                self.assertEqual(compare(one), [])
            for key in ("record", "sent", "log"):
                data[key] += one[key]
        self.assertEqual(not_covered(data), [])

    #: which short turn, event, field, another value
    SHORT_CHANGES = [
        *((kind, "reply", "alone", other) for kind in SHORT_TURNS for other in (*SHORT_TURNS, None)
          if other not in (kind, "cut") and (kind, other) != ("cut", None)),
        *((kind, "reply", "ownWords", "It is yours.") for kind in SHORT_TURNS),
        ("acted", "check", "leftOut", None), ("acted", "check", "leftOut", "Do"), ("acted", "check", "cutEnd", "Done."),
        ("acted", "check", "about", "shop"), ("acted", "check", "about", None), ("declared", "check", "ask", None),
        ("declared", "check", "ask", "which"), ("declared", "reply", "question", None), ("declared", "reply", "facts", []),
        ("declared", "reply", "addressQuestionOpen", True), ("cut", "check", "cutEnd", None),
        ("cut", "check", "cutEnd", "Your cart"), ("cut", "check", "cutEnd", WARRANTY), ("cut", "check", "leftOut", WARRANTY),
        ("cut", "check", "about", None), ("nothing left", "check", "about", "shop"), ("acted", "check", "replacedQuestion", ORDER)]

    def test_every_value_of_a_reply_of_the_shop_alone_is_noticed(self):
        for kind, event, field, value in self.SHORT_CHANGES:
            with self.subTest(kind=kind, field=field, value=value):
                data = short(kind)
                (row,) = [r for r in data["record"] if r["event"] == event]
                self.assertNotEqual(row[field], value)
                row[field] = value
                self.assertNotEqual(compare(data), [])

    #: a product that the shop lacks: the agent's text, what was cut (one line for each end), the words shown, and
    #: whether record and text agree
    LACK, LACK_END, LACK_SHOWN = ("The shop does not sell toasters, so I can't add one to your cart.",
                                  ", so I can't add one to your cart", "The shop does not sell toasters.")
    LACKS = [
        (LACK, LACK_END, LACK_SHOWN, True),
        (f"{LACK} We have hubs.", LACK_END, f"{LACK_SHOWN} We have hubs.", True),
        (f"{LACK} We have hubs. Your cart has 9 items.", f"{LACK_END}\nYour cart has 9 items.",
         f"{LACK_SHOWN} We have hubs.", True),
        (f"{LACK} We have hubs. Your cart has 9 items.\nIt is full.", f"{LACK_END}\nYour cart has 9 items.\nIt is full.",
         f"{LACK_SHOWN} We have hubs.", True),
        (LACK.replace(", so", " – so"), LACK_END.replace(",", " –"), LACK_SHOWN, True),
        (LACK, ", so I", LACK_SHOWN, False), (LACK, None, LACK_SHOWN, False), (LACK, "so nobody", LACK_SHOWN, False),
        # a whole sentence is never taken out of the middle
        (f"{LACK} We have hubs. It is new.", f"{LACK_END}\nWe have hubs.", f"{LACK_SHOWN} It is new.", False)]

    def test_an_end_that_was_cut_from_the_middle_of_the_text(self):
        for text, cut, shown, right in self.LACKS:
            with self.subTest(text=text, cut=cut):
                data = short("cut", (None, {"text": text, "about": "product"}, {"cutEnd": cut}, ([], shown, None)))
                self.assertEqual(compare(data) == [], right, compare(data))

    def test_own_words_that_were_shown_in_the_chat_too_are_noticed(self):
        for kind in SHORT_TURNS:
            data = short(kind)
            reply = next(r for r in data["record"] if r["event"] == "reply")
            reply["ownWords"] = "It is yours."
            data["chats"][kind][1]["text"] = "\n\n".join(p for p in (*reply["facts"], "It is yours.", reply["question"]) if p)
            self.assertTrue([p for p in compare(data) if "words" in p], kind)

    def test_amounts_in_what_the_model_is_shown_are_noticed(self):
        data = short("looked")
        for s in data["sent"]:
            s["messages"][1]["content"] = s["messages"][1]["content"].replace('"cart": {', '"cart": {"total": "$20.00", ')
        self.assertEqual(len(compare(data)), 1)

    def test_a_block_that_the_shop_owes_and_leaves_out_is_named(self):
        """Record, chat and run log agree, so nothing else can tell."""
        texts = dry_run.TEXTS["en"]
        added = texts["added"].format(quantity=1, name="Mouse")
        add = call("add_to_cart", productId="p", quantity=1), '{"found": true, "name": "Mouse"}', "acted"
        order = call("view_order"), '{"found": true}', "looked"
        for (tool, result, alone), facts, missing in (
                (add, [added, SHOWN], None), (add, [added], "the cart"), (add, [SHOWN], "what changed in the cart"),
                (order, [f"{texts['last_order']}\n- 1 × Mouse: $2.50"], None), (order, [texts["empty"]], "the last order")):
            with self.subTest(facts=facts):
                data = short(alone, (tool, None, {}, (facts, "", None)), result, orders=[ONE] if tool["name"] == "view_order" else [])
                found = [p for p in compare(data) if "orders before" not in p]      # nobody wrote the earlier turn
                self.assertEqual(found, [f"{alone} L: the shop owed and did not show: {missing}"] if missing else [])

    def test_an_order_held_for_a_no_is_known_by_its_reason(self):
        """`shop_turn._SAID_NO` and `_REFUSED`, as the server wrote them."""
        told = json.dumps({"held": True, "reason": "No order was placed: the customer said no when the shop asked about "
                                                   "this order. The shop shows them the cart and does not ask again."})
        for reason, wrong in (("the visitor said no", 0), ("not confirmed", 2), ("cart is empty", 1)):       # an empty cart leaves nothing to ask for
            data = short("acted", (call("place_order"), None, {}, ([SHOWN], "", None)), told)
            (row,) = [r for r in data["record"] if r["event"] == "tool"]
            row.update(status="held", reason=reason)
            self.assertEqual(len(compare(data)), wrong, (reason, compare(data)))

    def test_a_turn_that_was_never_recorded_is_named(self):
        self.assertEqual(compare(example()), ["c L1: no turn recorded"])

    #: event, which one of its kind, field, another value
    CHANGES = [
        ("answer", 0, "inputTokens", 999), ("answer", 0, "outputTokens", 999), ("answer", 1, "cost", 0.5),
        ("answer", 1, "cost", None), ("answer", 1, "reportedModel", "other"), ("answer", 2, "status", "failed"), ("answer", 2, "model", "other/x"),
        ("request", 0, "messagesSent", 1), ("request", 1, "messagesSent", 3), ("request", 0, "firstMessageId", "m1"),
        ("request", 0, "windowCut", False), ("request", 0, "firstRole", "assistant"), ("request", 0, "standIn", False),
        ("tool", 0, "name", "other"), ("tool", 0, "arguments", {}), ("tool", 0, "result", LONG[:8_500]),
        ("tool", 0, "status", "held"), ("tool", 1, "status", "done"), ("tool", 1, "reason", None),
        ("tool", 1, "reason", ""), ("tool", 1, "reason", "zzz"), ("tool", 1, "reason", "not confirmed"),
        ("tool", 0, "reason", "already in the cart"),
        ("check", 1, "replacedQuestion", None), ("check", 1, "replacedQuestion", "Which?"), ("check", 0, "replacedQuestion", ORDER),
        ("check", 1, "removedSentences", []), ("check", 1, "faults", []), ("check", 1, "removedSentences", ["Fine."]),
        ("turn_start", 0, "time", 2_501), ("turn_start", 0, "time", 3_602_010),
        ("answer", 0, "reportedModel", "shop"),
        *(("turn_%s" % at, 0, "cart", cart) for at in ("start", "end") for cart in (
            {**ONE, "subtotal": 6.0, "total": 21.0},                # adds up, but not the lines
            {"items": [{**ONE["items"][0], "price": 3.0, "lineTotal": 6.0}], "subtotal": 6.0, "shipping": 15.0,
             "total": 21.0})[:2 if at == "start" else 1]),          # adds up, but it is not what the model was shown
        ("turn_start", 0, "cart", {**ONE, "subtotal": 6.0}), ("turn_start", 0, "cart", {**ONE, "shipping": 0}),
        ("turn_start", 0, "cart", {**ONE, "total": 5.0}),
        ("turn_start", 0, "cart", {**ONE, "items": [{**ONE["items"][0], "lineTotal": 4.0}]}),
        ("turn_start", 0, "cart", {**ONE, "items": [{**ONE["items"][0], "price": 5.0}]}),
        ("turn_end", 0, "cart", {**ONE, "items": [{**ONE["items"][0], "price": 5.0}]}),
        ("turn_end", 0, "cart", {**ONE, "subtotal": 6.0}),
        ("check", 0, "original", "It is"), ("check", 0, "faults", []), ("check", 0, "rewrite", "Fine."),
        ("check", 0, "rewrite", None), ("check", 1, "copiedLabels", []), ("check", 1, "original", "Fine."),
        ("reply", 0, "facts", []), ("reply", 0, "ownWords", "Other."), ("reply", 0, "question", ""),
        ("reply", 0, "replyId", "m2"), ("reply", 0, "orderQuestionOpen", False), ("reply", 0, "addressQuestionOpen", True),
        ("turn_start", 0, "visitorMessage", "One"), ("turn_start", 0, "cart", EMPTY), ("turn_start", 0, "orders", [EMPTY]),
        ("turn_start", 0, "address", "Elm"), ("turn_start", 0, "time", 1_999),
        ("turn_end", 0, "cart", EMPTY), ("turn_end", 0, "orders", [EMPTY]), ("turn_end", 0, "address", None),
        ("turn_end", 0, "time", 2_499), ("turn_end", 0, "failure", "x")]

    def test_every_value_that_differs_is_noticed(self):
        for event, which, field, value in self.CHANGES:
            with self.subTest(event=event, which=which, field=field, value=str(value)[:40]):
                data = example()
                row = [r for r in data["record"] if r["event"] == event][which]
                self.assertNotEqual(row[field], value)
                row[field] = value
                found = [p for p in compare(data) if "L1" not in p] + [
                    case for case in not_covered(data) if case not in not_covered(example())]
                self.assertNotEqual(found, [])

    def test_text_that_stands_in_the_part_beside_its_own_is_noticed(self):
        for parts in ((["Cart: 1", "Fine."], "", ORDER), ([], "Cart: 1\n\nFine.", ORDER), (["Cart: 1"], f"Fine.\n\n{ORDER}", None),
                      (["Cart: 1"], "", f"Fine.\n\n{ORDER}")):
            data = example()
            reply = next(r for r in data["record"] if r["event"] == "reply")
            reply.update(facts=parts[0], ownWords=parts[1], question=parts[2])
            self.assertNotEqual([p for p in compare(data) if "L1" not in p], [], parts)

    def test_the_question_is_told_from_the_facts_when_the_agent_said_nothing(self):
        def turn(facts, question, own=""):
            data = example()
            data["chats"]["c"][3]["text"] = "\n\n".join(p for p in ("Cart: 1", own, ORDER) if p)
            last = [r for r in data["record"] if r["event"] == "check"][1]
            last.update(faults=[{"rule": "x", "sentence": s} for s in ("Fine.", "Do you want the X?")],
                        removedSentences=["Fine.", "Do you want the X?"])
            next(r for r in data["record"] if r["event"] == "reply").update(facts=facts, ownWords=own, question=question)
            return [p for p in compare(data) if "L1" not in p]
        self.assertEqual(turn(["Cart: 1"], ORDER), [])
        self.assertNotEqual(turn(["Cart: 1", ORDER], None), [])
        self.assertNotEqual(turn([], f"Cart: 1\n\n{ORDER}"), [])
        data = example()                             # nothing was replaced, so only the text itself tells it
        data["chats"]["c"][3]["text"] = f"Cart: 1\n\n{ORDER}"
        [r for r in data["record"] if r["event"] == "check"][1].update(
            faults=[], removedSentences=[], replacedQuestion=None, original="Shop (already shown): y")
        reply = next(r for r in data["record"] if r["event"] == "reply")
        reply.update(facts=["Cart: 1", ORDER], ownWords="", question=None)
        self.assertTrue(any("is a question of the shop" in p for p in compare(data)))
        fallback = "I could not answer that. Could you ask it another way?"
        self.assertNotEqual(turn(["Cart: 1"], ORDER, fallback), [])          # said only when there is nothing else

    def test_the_question_how_many_is_known_in_each_language(self):
        for words in ("how many would you like?", "quantas unidades você quer?", "¿cuántas unidades quieres?"):
            for name in ("Webcam HD 1080p", 'Cable: 2 m, the "Pro" one'):
                self.assertTrue(dry_run._is_question(f"{name}: {words}"), (name, words))
            self.assertFalse(dry_run._is_question(f"Webcam HD 1080p: {words} Or two?"))

    def test_the_questions_about_several_products_are_known_in_each_language(self):
        for question in SEVERAL_QUESTIONS:
            self.assertTrue(dry_run._is_question(question), question)
            self.assertFalse(dry_run._is_question(f"{question} Good."))

    def test_the_products_that_the_agent_declared_are_compared_if_recorded(self):
        products = ["a", "b"]
        for recorded, right in ((products, True), (["a"], False), (None, False)):
            data = short("declared", (None, {"text": "Which one?", "about": "cart_order_address", "ask": "address",
                                             "askProducts": products}, {"leftOut": "Which one?", "askProducts": recorded},
                                      SHORT_TURNS["declared"][3]))
            self.assertEqual(compare(data) == [], right, recorded)

    def test_the_numbers_that_the_agent_declared_are_compared_too(self):
        said, dropped = [{"productId": "a", "quantity": 2}], [{"productId": "a"}]
        for recorded in (said, dropped):
            data = short("declared", (None, {"text": "Which one?", "about": "cart_order_address", "ask": "address",
                                             "askProducts": said}, {"leftOut": "Which one?", "askProducts": recorded},
                                      SHORT_TURNS["declared"][3]))
            self.assertEqual(compare(data) == [], recorded is said)

    def test_a_wrong_number_has_no_sentence_and_the_message_may_stay_as_it_is(self):
        """After the one rewrite the shop asks how many, and nothing is cut."""
        for fault, right in (({"check": "quantity", "sentence": ""}, True), ({"check": "agreed", "sentence": ""}, True),
                             ({"check": "added", "sentence": ""}, True), ({"check": "name", "sentence": ""}, False)):
            data = short("declared", (*SHORT_TURNS["declared"][:2], {"leftOut": "Which one?", "faults": [fault]},
                                      SHORT_TURNS["declared"][3]))
            self.assertEqual(compare(data) == [], right, fault)

    def test_the_open_question_is_the_one_that_the_shop_asked(self):
        texts = dry_run.TEXTS["en"]
        shown = texts["address"].format(address="Elm")
        for question, right in ((ORDER, "order"), (f"{shown}\n{ORDER}", "order"), (shown, None),
                                (texts["ask_address"], "address"), (texts["ask_which_any"], None), (None, None)):
            for noted in ("order", "address", None, "both"):
                data = example()
                next(r for r in data["record"] if r["event"] == "reply").update(
                    question=question, orderQuestionOpen=noted in ("order", "both"), addressQuestionOpen=noted in ("address", "both"))
                self.assertEqual(any("question open" in p for p in compare(data)), noted != right, (question, noted))

    def test_the_question_which_to_take_out_is_open_only_if_the_shop_asked_it(self):
        for question, right in ((None, False), (NEW_ADDRESS, False), ("Which product do you mean?", True), ("Do you mean A or B?", True)):
            data = short("declared", (*SHORT_TURNS["declared"][:3], ([SAVED], "", question)))
            if question != NEW_ADDRESS:
                data["record"][-3]["ask"] = data["sent"][0]["toolCalls"][0]["arguments"]["ask"] = "which"
            (row,) = [r for r in data["record"] if r["event"] == "reply"]
            for noted in (True, False):
                row["removalQuestionOpen"] = noted
                self.assertEqual(any("which product to take out" in p for p in compare(data)), noted and not right, question)
            del row["removalQuestionOpen"]
            self.assertFalse(any("which product to take out" in p for p in compare(data)))

    def test_an_order_is_held_for_that_question_only_if_it_was_open_and_then_it_is_open_no_more(self):
        which = "Do you mean A or B?"
        told = json.dumps({"held": True, "reason": "No order was placed: the customer asked to take something out of the cart and has "
                           "not said which product they mean."})
        def talk(before, after, silent=False):
            first = short("declared", (*SHORT_TURNS["declared"][:3], ([], "", which)))
            if silent:
                lost = copy.deepcopy(next(r for r in first["log"] if r["event"] == "message")) | {"messageId": "lost"}
                first["log"].append(lost)
                first["record"] += [dict(r, messageId="lost", turnId="lost") for r in first["record"]
                                    if r["event"] in ("turn_start", "turn_end")]
            data = short("acted", (call("place_order"), None, {}, ([], "", which)), told)
            next(r for r in data["record"] if r["event"] == "tool").update(status="held", reason="which one to remove is open")
            for one, noted in ((first, before), (data, after)):
                next(r for r in one["record"] if r["event"] == "reply")["removalQuestionOpen"] = noted
            data["log"][0]["conversation"] = "declared"
            chat = first["chats"]["declared"] + data["chats"]["acted"]
            return [p for p in dry_run.compare(
                first["record"] + data["record"], first["sent"] + data["sent"], first["log"] + data["log"], {"declared": chat},
                model=MODEL, cost=lambda i, o: i * 2_000 + o * 3_000, cart=right_cart) if "which product to take out" in p
                or "reason" in p]
        self.assertEqual(talk(True, False), [])
        self.assertEqual(len(talk(False, False)), 1)
        # a turn without a reply in between leaves it open
        self.assertEqual(talk(True, False, silent=True), [])
        self.assertEqual(len(talk(False, False, silent=True)), 1)
        self.assertEqual(len(talk(True, True)), 1)

    def test_a_sum_that_is_wrong_everywhere_is_noticed(self):
        text = json.dumps(example())
        for right, wrong in (('"subtotal": 5.0', '"subtotal": 6.0'), ('"total": 20.0', '"total": 21.0')):
            self.assertIn(right, text)
            text = text.replace(right, wrong)
        self.assertTrue(any("sums in the cart" in p for p in compare(json.loads(text))))

    def test_every_line_that_is_missing_is_noticed(self):
        for number in range(len(example()["record"])):
            data = example()
            gone = data["record"].pop(number)
            with self.subTest(number=number, event=gone["event"]):
                self.assertNotEqual([p for p in compare(data) if "L1" not in p], [])

    def test_a_reply_of_the_chat_that_is_not_in_the_record_is_noticed(self):
        data = example()
        data["chats"]["c"].append({"msgId": "m5", "role": "assistant", "text": "Also.", "createdAt": 2_550})
        self.assertTrue(any("m5" in p for p in compare(data)))

    def test_the_opening_message_of_a_checkout_after_the_turn_is_no_reply(self):
        data = example()
        data["chats"]["c"].append({"msgId": "m5", "role": "assistant", "text": "Cart?", "createdAt": 2_700})
        self.assertEqual([p for p in compare(data) if "L1" not in p], [])

    def test_a_turn_whose_chat_was_deleted_by_a_reset_is_compared_with_what_the_runner_saw(self):
        data = example()
        data["log"] = [{**data["log"][1], "shown": f"Cart: 1 Fine. {ORDER}"},
                       {"event": "action", "conversation": "c", "op": "reset"}]
        for row in data["record"]:
            if row["event"] == "request":
                row.update(messagesSent=1, firstMessageId="m3", windowCut=False, firstRole="user", standIn=False)
        for s in data["sent"]:
            s["messages"] = [m for m in s["messages"] if m["content"] not in ("...", "Assistant: Hi.")]
            for m in s["messages"]:
                m["content"] = m["content"].replace(', "earlierMessagesNotShown": true', "")
        data["chats"]["c"] = []
        self.assertEqual(compare(data), [])
        data["log"][0]["shown"] = "Something else"
        self.assertEqual(len(compare(data)), 1)
        del data["log"][1]
        self.assertEqual(compare(data), ["c L2: its message is not in the chat"])

    def test_a_planned_case_that_did_not_happen_is_named(self):
        data = example()
        self.assertEqual(len(dry_run.not_covered([], [], [])), 18)
        data["record"] = [r for r in data["record"] if r.get("status") != "held"]
        for kind in SHORT_TURNS:
            for key in ("record", "sent", "log"):
                data[key] += short(kind)[key]
        self.assertEqual(not_covered(data), ["a held call"])
        for row in data["record"]:
            row.update({k: v for k, v in (("standIn", False), ("replacedQuestion", None)) if k in row})
        for s in data["sent"]:
            s["reported"] = s["model"]
        data["log"][1]["addressOrder"] = False
        data["log"][1]["expected"]["orders"] = []
        self.assertEqual(not_covered(data)[1:], [
            "a stand-in", "a replaced question", "another name of the provider for the model",
            "an order that was due and did not come", "an order one line early"])


class StartTests(unittest.TestCase):
    def test_the_owners_demo_is_refused(self):
        with self.assertRaises(SystemExit):
            dry_run.main(["--out", "/nowhere", "--name", "demo"])

    def test_nobody_else_can_read_what_it_writes(self):
        before = os.umask(0o022)
        self.addCleanup(os.umask, before)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(dry_run, "check_free"), \
                mock.patch.object(dry_run, "play", side_effect=RuntimeError("x")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dry_run.main(["--out", folder]), 1)
            self.assertEqual(os.stat(f"{folder}/run-1/result.json").st_mode & 0o077, 0)
            self.assertEqual(os.umask(0o077), 0o077)        # also for the programs it starts

    def test_no_setting_or_key_of_the_owner_reaches_the_server(self):
        env = dry_run.environment("/x/run", graph_port=6397, stub_port=1, shop_port=2, name="n", base={
            "PATH": "/bin", "HOME": "/h", "ANTHROPIC_API_KEY": "k", "FALKORCHAT_SPEND_DB": "/real.sqlite3",
            "FALKORCHAT_MODEL_CONFIG": "/real.json", "OPENAI_API_KEY": "k"})
        self.assertEqual(env["PATH"], "/bin")
        self.assertFalse({"ANTHROPIC_API_KEY", "OPENAI_API_KEY"} & set(env))
        self.assertTrue(env["FALKORCHAT_SPEND_DB"].startswith("/x/run/"))
        self.assertTrue(env["FALKORCHAT_SPEND_DB"].endswith(".test.sqlite3"))
        self.assertTrue(env["FALKORCHAT_MODEL_CONFIG"].startswith("/x/run/"))
        self.assertNotIn(env["FALKORCHAT_REFERENCE_GRAPH"], ("reference", ""))

    def test_the_main_database_and_a_used_port_are_refused(self):
        with self.assertRaises(SystemExit):
            dry_run.main(["--out", "/nowhere", "--graph-port", "6379"])
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            with self.assertRaises(SystemExit):
                dry_run.check_free(taken.getsockname()[1])


if __name__ == "__main__":
    unittest.main()
