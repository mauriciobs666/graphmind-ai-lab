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
CONTEXT = ('CONTEXT:\n{"cart": {"items": [{"name": "Mouse", "quantity": 2}], "subtotal": "$5.00", "shipping": "$15.00", '
           '"total": "$20.00"}, "language": "en", "earlierMessagesNotShown": true}')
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
            call("post_message", text=LAST)], "inputTokens": 104, "outputTokens": 14},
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
                "removedSentences": removed, "copiedLabels": labels, "replacedQuestion": replaced}
    record = [
        {"event": "turn_start", **turn, "time": 2_010, "visitorMessage": "One more?", "cart": ONE, "orders": [],
         "address": None},
        request, answer(1), tool("save_profile", {"name": "x"}, LONG, "done", None),
        tool("add", {"n": 1}, HELD, "held", "already in the cart"), answer(2),
        request, answer(3), request, answer(4),
        check("It is $1.", [{"rule": "price", "sentence": "It is $1."}], LAST, [], [], None),
        check(LAST, [{"rule": "name", "sentence": "Do you want the X?"}], None, ["Do you want the X?"],
              ["Shop (already shown): y"], ORDER),
        {"event": "reply", **turn, "replyId": "m4", "facts": ["Cart: 1"], "ownWords": "Fine.", "question": ORDER,
         "orderQuestionOpen": True, "addressQuestionOpen": False},
        request, answer(5),
        {"event": "turn_end", **turn, "time": 2_600, "cart": ONE, "orders": [], "address": "Elm", "failure": None}]
    log = [{"event": "message", "conversation": "c", "line": "L1", "messageId": "m1", "shown": "Hi.",
            "after": {"cart": EMPTY, "orders": [], "address": None}},
           {"event": "message", "conversation": "c", "line": "L2", "messageId": "m3", "shown": "x",
            "after": {"cart": ONE, "orders": [], "address": "Elm"}, "addressOrder": True}]
    return copy.deepcopy({"record": [dict(r) for r in record], "sent": sent, "log": log, "chats": {"c": chat}})


def compare(data):
    return dry_run.compare(**data, model=MODEL, cost=lambda i, o: i * 2_000 + o * 3_000)


def not_covered(data):
    return dry_run.not_covered(data["record"], data["sent"], data["log"])


class CompareTests(unittest.TestCase):
    maxDiff = None

    def test_equal_records_have_no_problem_and_cover_the_planned_cases(self):
        data = example()
        self.assertEqual([p for p in compare(data) if "L1" not in p], [])
        self.assertEqual(not_covered(data), [])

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
                found = [p for p in compare(data) if "L1" not in p] + not_covered(data)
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

    def test_words_that_the_shop_left_out_are_no_part_of_the_reply(self):
        """A plain order is held: the shop's cart and question are the whole answer."""
        def turn(own="", left="Fine. Do you want the X?", **check):
            data = example()
            data["chats"]["c"][3]["text"] = "\n\n".join(p for p in ("Cart: 1", own, ORDER) if p)
            last = [r for r in data["record"] if r["event"] == "check"][1]
            last.update({"faults": [], "removedSentences": [], "replacedQuestion": None, "leftOut": left} | check)
            next(r for r in data["record"] if r["event"] == "reply").update(ownWords=own)
            return [p for p in compare(data) if "L1" not in p]
        self.assertEqual(turn(), [])
        self.assertEqual(turn(left=""), [])                                     # it had only copied lines
        self.assertTrue(any("own words" in p for p in turn(own="Fine.")))       # shown all the same
        self.assertTrue(any("own words" in p for p in turn(left=None)))         # gone without a word in the record
        self.assertTrue(any("words left out" in p for p in turn(left="Your cart is wrong.")))
        self.assertTrue(any("words left out" in p for p in turn(replacedQuestion=ORDER)))
        self.assertTrue(any("words left out" in p for p in turn(faults=[{"rule": "x", "sentence": "Fine."}])))

    def test_the_open_question_is_the_one_that_the_shop_asked(self):
        texts = dry_run.TEXTS["en"]
        shown = texts["address"].format(address="Elm")
        for question, right in ((ORDER, "order"), (f"{shown}\n{ORDER}", "order"), (shown, "order"),
                                (texts["ask_address"], "address"), (texts["ask_which_any"], None), (None, None)):
            for noted in ("order", "address", None, "both"):
                data = example()
                next(r for r in data["record"] if r["event"] == "reply").update(
                    question=question, orderQuestionOpen=noted in ("order", "both"), addressQuestionOpen=noted in ("address", "both"))
                self.assertEqual(any("question open" in p for p in compare(data)), noted != right, (question, noted))

    def test_a_sum_that_is_wrong_everywhere_is_noticed(self):
        text = json.dumps(example())
        for right, wrong in (('"subtotal": 5.0', '"subtotal": 6.0'), ('"total": 20.0', '"total": 21.0'), ("$5.00", "$6.00"),
                             ("$20.00", "$21.00")):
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
        self.assertEqual(len(dry_run.not_covered([], [], [])), 10)
        data["record"] = [r for r in data["record"] if r.get("status") != "held"]
        self.assertEqual(not_covered(data), ["a held call"])
        for row in data["record"]:
            row.update({k: v for k, v in (("standIn", False), ("replacedQuestion", None)) if k in row})
        for s in data["sent"]:
            s["reported"] = s["model"]
        data["log"][1]["addressOrder"] = False
        self.assertEqual(not_covered(data)[1:], [
            "a stand-in", "a replaced question", "another name of the provider for the model", "an order one line early"])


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
