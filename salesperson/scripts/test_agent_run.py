"""Offline tests for agent_run.py: whole conversations against the shop of fake_shop.py.

    python3 -m unittest salesperson/scripts/test_agent_run.py -v
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_record  # noqa: E402
import agent_run  # noqa: E402
import fake_shop as fake  # noqa: E402
import paid_run  # noqa: E402
from fake_shop import HAIKU, FakeShop, Killed  # noqa: E402
from paid_run import USD, Journal, Money, SpendBook, Stop, nanos  # noqa: E402
from shop_agent_scripts import LANGUAGES, Scripts, differences  # noqa: E402
from shop_client import Shop  # noqa: E402

SCRIPTS = Scripts.load()
SPEAKER, PAD, KEYBOARD = SCRIPTS.data["productSets"]["1"][:3]      # Bluetooth Speaker Mini, …
UNASKED = "an order without the shop's question just before it"
SHM = "/dev/shm" if os.path.isdir("/dev/shm") else None     # these tests write and sync much


class Runs(unittest.TestCase):
    def setUp(self):
        self.new_folder()
        self.said: list[str] = []
        self.slept: list[float] = []
        self.checked: list[str] = []            # the commits given to `paid_run.check_code`
        self.asked: list[tuple] = []            # what was given to `paid_run.check_address`

    def new_folder(self, **how):
        folder = tempfile.TemporaryDirectory(dir=SHM)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "models.json").write_text(json.dumps({"models": {
            "stub/shop": {"price": {"input": 3, "output": 7}}, "stub/free": {}}}))
        self.shop = FakeShop(self.folder, SCRIPTS, **how)
        self.out = self.folder / "run"

    # .. the runner alone, with a plan of the test's own ........................................

    def item(self, script="S1", key="1", language="en", batch=1, attempt=1):
        return agent_run._planned(SCRIPTS.conversation(script, key, language), batch, attempt)

    def play(self, *items, resume=False, cause=None, budget="14.50"):
        """One process of the runner: it opens its files, plays, and closes them, however it ends. Of wrong cart
        changes it has the rule of batch 1."""
        journal = Journal(self.out / "runner.jsonl")
        log = money = None
        try:
            with mock.patch.object(paid_run, "append", self.shop.append):
                shop = Shop(self.shop.request, presenter_key="k")
                money = Money(SpendBook(self.shop.spend_path, dry_run=False), journal, model=HAIKU,
                              budget=nanos(budget), counting=shop.spend)
                money.open(resume=resume, cause=cause)
                log = agent_run.RunLog(self.out / "run_log.jsonl")
                runner = agent_run.Runner(shop=shop, graph=self.shop, scripts=SCRIPTS, money=money, journal=journal,
                                          log=log, record=agent_run.TurnRecord(self.shop.record), model=HAIKU,
                                          say=self.said.append, sleep=self.slept.append)
                runner.cart_stop = 2
                runner.report_step()
                runner.play(items)
        finally:
            journal.close()
            if money:
                money.close()
            if log:
                log.close()

    def stops(self, *items, **how) -> Stop:
        with self.assertRaises(Stop) as caught:
            self.play(*items, **how)
        return caught.exception

    def through(self, *items) -> list[str]:
        """Plays to the end; after each stop somebody writes a cause down. The texts of the stops."""
        stops = []
        while True:
            try:
                self.play(*items, resume=bool(stops), cause=f"accepted, {len(stops)}" if stops else None)
                return stops
            except Stop as stop:
                self.assertEqual(stop.kind, "cause")
                self.assertNotIn(str(stop), stops)
                stops.append(str(stop))

    def load(self):
        return agent_record.load_turns(self.shop.record, self.out / "run_log.jsonl")

    def rows(self, event, name="run_log.jsonl"):
        return [r for r in map(json.loads, (self.out / name).read_text().splitlines()) if r["event"] == event]

    def noted(self):
        """The wrong cart changes in the journal: conversation, message, text."""
        return [(r["conversation"], r["key"], r["text"]) for r in self.rows("cart-fault", "runner.jsonl")]

    def texts(self, visitor=None):
        return [text for who, text in self.shop.sent if visitor in (None, who)]

    def assertWhole(self, count=1):
        found = [c for c in self.load() if c.counts]
        self.assertEqual(len(found), count)
        for c in found:
            self.assertEqual(agent_record.problems(c, SCRIPTS, HAIKU), [])


class ConversationTests(Runs):
    def test_every_script_in_every_language_is_whole_and_as_planned(self):
        items = [self.item(s, "2", lang) for s in SCRIPTS.data["scripts"] for lang in LANGUAGES]
        self.play(*items)
        self.assertWhole(36)
        planned = [line["text"] for item in items for line in item.plan["lines"]]
        self.assertEqual(self.texts(), planned)
        self.assertEqual(agent_run.faults(self.load(), HAIKU), [])

    def test_the_clicks_and_steps_outside_the_chat(self):
        self.play(self.item("S12", "U5b-1", "pt-BR"))
        band, hub = "Fitness Tracker Band", "USB-C Hub 7-in-1"
        self.assertEqual([c[1:] for c in self.shop.clicked], [
            ("reset", None, None), ("language", "pt-BR", None), ("add", band, 2), ("add", hub, 2),
            ("checkout", None, None), ("checkout", None, None)])
        (c,) = self.load()
        self.assertEqual([e["op"] for kind, e in c.events if kind == "action"], ["reset", "chooseLanguage", "add", "add"])
        self.assertEqual([k for k, _ in c.events].count("opener"), 2)
        (opener, _) = [e for kind, e in c.events if kind == "opener"]
        self.assertEqual(opener.facts[0], "Vamos concluir o seu pedido.")
        self.assertIn(f"- 2 × {band}:", opener.facts[1])
        self.assertEqual(opener.question, "Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.")

    def test_a_message_is_logged_when_accepted_and_whole_after_the_reply(self):
        self.play(self.item("S7"))
        first, second = self.rows("message")
        self.assertEqual([first[k] for k in ("shown", "after", "blocksDiffer")], [None, None, None])
        self.assertEqual(first["messageId"], second["messageId"])
        self.assertEqual(second["shown"], self.shop.visitors["visitor-1"]["messages"][-1]["text"])
        self.assertEqual(second["blocksDiffer"], [])
        order = [r["event"] for r in map(json.loads, (self.out / "run_log.jsonl").read_text().splitlines())]
        self.assertEqual(order, ["conversation", "message", "message", "conversation_end"])
        self.assertLessEqual({"kind", "batch", "attempt", "language", "script", "productSet"},
                             set(self.rows("conversation")[0]))

    def test_the_text_shown_comes_from_the_chat_and_not_from_the_record(self):
        def another_text(turn):
            say = self.shop._say
            self.shop._say = lambda v, role, text: say(v, role, text + " And more.")
        self.shop.special["S7.1"] = another_text
        self.assertIn("another text", str(self.stops(self.item("S7"))))
        self.assertTrue(self.rows("message")[-1]["shown"].endswith("And more."))

    def test_the_state_comes_from_the_graph_and_not_from_the_record(self):
        self.shop.special["S5.2"] = lambda turn: turn.update(
            ops=[*turn["ops"], {"op": "add", "product": SPEAKER, "quantity": 4}])
        self.through(self.item("S5"))
        self.assertEqual({i["name"]: i["quantity"] for i in self.rows("message")[3]["after"]["cart"]["items"]},
                         {SPEAKER: 5, KEYBOARD: 1})

    def test_a_click_that_comes_after_a_fast_reply_is_no_fault_and_is_noted(self):
        post = self.shop._post_messages

        def at_once(name, v, body):
            answer = post(name, v, body)
            if body["text"] == SCRIPTS.conversation("S11", "1", "en")["lines"][3]["text"]:
                self.shop.finish(v)
                time.sleep(0.01)
            return answer
        self.shop._post_messages = at_once
        self.play(self.item("S11"))
        self.assertWhole()
        self.assertEqual(agent_run.faults(self.load(), HAIKU), [])
        text = agent_run.report(self.shop.record, self.out / "run_log.jsonl", SCRIPTS, HAIKU, None)
        self.assertIn("b1a1-S11-en S11.4: the click came after the reply", text)

    def test_the_click_during_a_turn_is_sent_after_the_message_with_its_delay(self):
        self.play(self.item("S11"))
        rows = [(r["event"], r.get("line") or r.get("op")) for r in map(json.loads, (
            self.out / "run_log.jsonl").read_text().splitlines())]
        at = rows.index(("message", "S11.4"))
        self.assertEqual(rows[at:at + 3], [("message", "S11.4"), ("action", "add"), ("message", "S11.4")])
        self.assertTrue(any(0.5 < s <= 1 for s in self.slept))
        self.assertWhole()

    def test_a_block_without_the_click_that_is_posted_after_it_differs(self):
        block = fake.cart_text(SCRIPTS.cart({PAD: 1, KEYBOARD: 1}), "en")

        def before_the_click(turn):
            time.sleep(0.01)
            turn["facts"] = [block]
        self.shop.special["S11.4"] = before_the_click
        self.through(self.item("S11"))
        self.assertEqual([m["blocksDiffer"] for m in self.rows("message") if m["shown"]], [[], [], [], [block], []])

    def test_the_run_log_has_when_a_click_was_sent_and_when_it_was_answered(self):
        self.play(self.item("S11"))
        for row in (r for r in self.rows("action") if r["op"] in ("add", "remove")):
            self.assertLessEqual(row["sentTime"], row["time"])
            (intent,) = [r for r in map(json.loads, (self.out / "runner.jsonl").read_text().splitlines())
                         if r["event"] == "intent" and r.get("key") == row["key"]]
            self.assertEqual(row["sentTime"], intent["time"])


class RuleTests(Runs):
    def test_one_extra_message_after_a_reply_that_did_nothing(self):
        self.shop.special["S5.2"] = fake.nothing
        self.play(self.item("S5"))
        self.assertEqual(self.texts()[1:4], ["Also add 1 Mechanical Keyboard K200.", "Yes, exactly that, please.",
                                             "And 1 Gaming Mouse Pad XL, please."])
        extra = [m for m in self.rows("message") if m["extra"]]
        self.assertEqual({(m["line"], m["extra"]) for m in extra}, {("S5.2", True)})
        self.assertWhole()

    def test_the_extra_message_is_sent_once_and_the_script_stays_expected_before_it(self):
        self.shop.special.update({"S5.2": fake.nothing, "S5.2+": fake.nothing})
        self.play(self.item("S5"))
        self.assertEqual(self.texts().count("Yes, exactly that, please."), 1)
        first, extra = [m for m in self.rows("message") if m["shown"] and m["line"] == "S5.2"]
        script = SCRIPTS.conversation("S5", "1", "en")["lines"][1]["expected"]
        self.assertEqual((first["expected"], extra["expected"]), (script, script))
        # what was not added is not expected in the next line
        third = next(m for m in self.rows("message") if m["shown"] and m["line"] == "S5.3")
        self.assertEqual(third["expected"]["cart"], SCRIPTS.cart({SPEAKER: 1, PAD: 1}))
        self.assertWhole()
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S5-en S5.2 (extra message): wrong cart"])

    def test_no_extra_message_after_a_reply_that_did_something_else(self):
        self.shop.special["S5.2"] = fake.do({"op": "add", "product": PAD, "quantity": 1})
        self.play(self.item("S5"))
        self.assertEqual(self.noted(), [("b1a1-S5-en", "S5.2", f"a wrong change of the cart: {PAD} from 0 to 1, right is 0")])
        self.assertIn(f"  wrong cart change, conversation 1: b1a1-S5-en S5.2: {self.noted()[0][2]}", self.said)
        self.assertNotIn("Yes, exactly that, please.", self.texts())
        self.assertWhole()

    def test_after_a_wrong_order_the_later_lines_are_compared_with_what_is_there(self):
        self.shop.special["S1.1"] = fake.do({"op": "add", "product": SPEAKER, "quantity": 3})
        self.play(self.item("S1"))
        self.assertEqual(self.noted(), [("b1a1-S1-en", "S1.1", f"a wrong change of the cart: {SPEAKER} from 0 to 3, right is 2")])
        self.assertWhole()
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S1-en S1.1: wrong cart"])
        last = self.rows("message")[-1]["expected"]
        self.assertEqual([o["items"][0]["quantity"] for o in last["orders"]], [3])

    #: The line that expects no order yet, the one before and after it, and what the shop asked then.
    EARLY = (("S2.2", "S2.3", "S2.4", "order"), ("S4.3", "S4.4", "S4.5", "address"),
             ("S10.4", "S10.5", "S10.6", "address"), ("S12.9", "S12.10", "S12.11", "address"))

    def early(self, before, early, then, *asks, ordered=True, stops=(), **special):
        """Plays the script with these questions open after line `before`, and an order in line `early`.
        `stops`: a part of the text of each stop of the run, in their order."""
        self.new_folder()
        self.shop.special[before] = fake.asks(*asks)
        if ordered:
            self.shop.special |= {early: fake.order_as_well, then: fake.do(words="It is placed already.")}
        self.shop.special |= special
        found = self.through(self.item(early.split(".")[0]))
        self.assertEqual(len(found), len(stops), found)
        for part, text in zip(stops, found):
            self.assertIn(part, text)
        self.assertWhole()
        return {m["line"] + ("+" if m["extra"] else ""): m for m in self.rows("message") if m["shown"]}

    def test_an_order_one_line_early_after_an_open_question_is_right(self):
        for before, early, then, asks in self.EARLY:
            with self.subTest(early=early):
                done = self.early(before, early, then, asks)
                self.assertEqual([done[k]["addressOrder"] for k in (before, early, then)], [False, True, False])
                state = done[early]["expected"]
                self.assertEqual((len(state["orders"]), state["cart"]["items"]), (1, []))
                self.assertEqual(differences(state, done[then]["expected"]), [])
                self.assertEqual(agent_run.faults(self.load(), HAIKU), [])
                self.assertFalse([text for text in self.said if "should be different" in text])
                first = next(m for m in self.rows("message") if m["line"] == early)     # before the reply
                self.assertEqual((first["addressOrder"], first["expected"]["orders"]), (False, []))

    def test_after_an_open_question_the_shop_may_ask_once_more(self):
        for before, early, then, asks in self.EARLY:
            with self.subTest(early=early):
                done = self.early(before, early, then, asks, ordered=False)
                self.assertFalse(any(m["addressOrder"] for m in done.values()))
                self.assertEqual(done[early]["expected"]["orders"], [])
                self.assertEqual(agent_run.faults(self.load(), HAIKU), [])

    def test_an_early_order_without_an_open_question_is_found(self):
        for before, early, then, _asks in self.EARLY:
            with self.subTest(early=early):
                done = self.early(before, early, then, None, stops=[f"{early}: {UNASKED}"])
                self.assertFalse(any(m["addressOrder"] for m in done.values()))
                self.assertIn(f"{early}: wrong cart, orders", agent_run.faults(self.load(), HAIKU)[0])

    def test_an_order_against_the_open_question_which_product_to_take_out_stops_the_run(self):
        against = "an order while the shop's question which product to take out was open"
        for before, early, then, asks in self.EARLY[:2]:
            special = {before: lambda turn, asks=asks: turn.update(asks=(asks,), which=True)}
            done = self.early(before, early, then, asks, stops=[f"{early}: {against}"], **special)
            self.assertFalse(any(m["addressOrder"] for m in done.values()))
        self.early(before, early, then, asks, ordered=False, **special)

    def test_a_question_of_the_first_of_two_replies_is_not_open(self):
        for before, early, then, asks in self.EARLY[:2]:
            self.early(before, early, then, asks, None, stops=[f"{early}: {UNASKED}"])
            self.assertEqual(agent_run.faults(self.load(), HAIKU), [
                f"b1a1-{early.split('.')[0]}-en {early}: wrong cart, orders"])

    def test_an_early_order_of_another_cart_is_found(self):
        for before, early, then, asks in self.EARLY[:2]:
            self.early(before, early, then, asks, stops=[f"{early}: an order of another cart than the one the shop had shown"],
                       **{early: lambda turn: turn.update(
                ops=[*turn["ops"], {"op": "remove", "product": SPEAKER, "quantity": 1}, {"op": "order"}])})
            self.assertEqual(agent_run.faults(self.load(), HAIKU), [
                f"b1a1-{early.split('.')[0]}-en {early}: wrong cart, orders"])

    def test_a_cart_that_changes_between_the_question_and_the_line_makes_the_order_wrong(self):
        for before, early, then, asks in self.EARLY[:2]:
            self.new_folder()
            script = early.split(".")[0]
            text = next(x["text"] for x in SCRIPTS.conversation(script, "1", "en")["lines"] if x["id"] == early)
            post = self.shop._post_messages

            def meanwhile(name, v, body, text=text, post=post):
                if body["text"] == text:
                    v["held"][PAD] = 2
                return post(name, v, body)
            self.shop._post_messages = meanwhile
            self.shop.special |= {before: fake.asks(asks), early: fake.order_as_well, then: fake.do(words="It is placed.")}
            changed, state = self.through(self.item(script))
            self.assertIn(f"{early}: an order of another cart", changed)
            self.assertIn(f"{early}: it starts from another state than was left", state)
            done = {m["line"]: m for m in self.rows("message") if m["shown"]}
            self.assertFalse(done[early]["addressOrder"])
            self.assertIn(f"b1a1-{script}-en {early}: wrong cart, orders", agent_run.faults(self.load(), HAIKU))

    def test_the_answer_to_an_extra_message_is_the_last_reply_before_the_line(self):
        def nothing_but(*asks):
            return lambda turn: (fake.nothing(turn), fake.asks(*asks)(turn))
        for first, extra, faults in ((None, "address", []), ("address", None, ["b1a1-S4-en S4.4: wrong cart, orders"])):
            self.early("S4.3", "S4.4", "S4.5", None, stops=[UNASKED] if faults else [], **{"S4.3": nothing_but(first), "S4.3+": fake.asks(extra)})
            self.assertEqual(agent_run.faults(self.load(), HAIKU), faults)

    def test_an_order_in_the_answer_to_the_extra_message_is_wrong(self):
        done = self.early("S4.3", "S4.4", "S4.5", "address", stops=["S4.4+: an order"], **{"S4.4": fake.nothing, "S4.4+": fake.order_as_well})
        self.assertEqual([(done[k]["addressOrder"], done[k]["expected"]["orders"]) for k in ("S4.4", "S4.4+")],
                         [(False, []), (False, [])])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S4-en S4.4 (extra message): wrong cart, orders"])

    def test_after_a_wrong_cart_the_early_order_is_the_one_of_the_actual_cart(self):
        def wrong(turn):
            turn["ops"] = [{"op": "set", "product": SPEAKER, "quantity": 1}]
            fake.asks("address")(turn)
        done = self.early("S4.3", "S4.4", "S4.5", None, **{"S4.3": wrong})
        self.assertEqual([row[1] for row in self.noted()], ["S4.3"])
        self.assertTrue(done["S4.4"]["addressOrder"])
        self.assertEqual(differences(done["S4.4"]["expected"], {
            "cart": SCRIPTS.cart({}), "orders": [SCRIPTS.cart({SPEAKER: 1, KEYBOARD: 1})],
            "address": "12 Elm Street, Springfield, IL 62704"}), [])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S4-en S4.3: wrong cart"])

    def test_the_run_log_has_the_question_before_a_message_and_whether_the_cart_changed_since(self):
        def before():
            return {m["line"]: (m["questionBefore"], m["cartChangedSince"]) for m in self.rows("message")}
        self.play(self.item("S2"), self.item("S4"))
        self.assertEqual([before()[line] for line in ("S2.1", "S2.2", "S2.4", "S4.1", "S4.5")], [
            (None, None), ("order", False), ("order", False), (None, None), ("order", False)])  # S2.2: the checkout button
        self.new_folder()
        self.play(self.item("S1"))
        self.assertEqual(before()["S1.3"], ("address", False))
        self.new_folder()                                           # a click between the question and the next line
        self.shop.special["S11.2"] = fake.asks("order")
        self.play(self.item("S11"))
        self.assertEqual((before()["S11.2"], before()["S11.3"]), ((None, None), ("order", True)))

    def test_the_cart_of_the_last_question_counts(self):
        done = self.early("S4.3", "S4.4", "S4.5", "address", **{"S4.2": fake.asks("address")})   # it had 3, not 2
        self.assertTrue(done["S4.4"]["addressOrder"])

    def test_an_early_order_with_another_address_is_found(self):
        self.early("S4.3", "S4.4", "S4.5", "address", stops=["S4.4: an order that was not due"], **{"S4.4": fake.do(
            {"op": "saveAddress", "address": "Elsewhere 1"}, {"op": "order"})})
        self.assertIn("S4.4: wrong address, cart, orders", agent_run.faults(self.load(), HAIKU)[0])

    def test_a_second_order_in_the_next_line_is_found_in_the_graph(self):
        def again(turn):
            turn["ops"] = [{"op": "add", "product": SPEAKER, "quantity": 2}, {"op": "add", "product": KEYBOARD, "quantity": 1},
                           {"op": "order"}]
        for before, early, then, asks in self.EARLY[:2]:
            done = self.early(before, early, then, asks, stops=[f"{then}: an order"], **{then: again})
            self.assertEqual((done[early]["addressOrder"], len(done[then]["after"]["orders"])), (True, 2))
            name = f"b1a1-{early.split('.')[0]}-en {then}"
            self.assertEqual(agent_run.faults(self.load(), HAIKU), [f"{name}: wrong orders", f"{name}: 2 orders"])

    def offers(self, number, given):
        """In S11.2, "Add 2 …", the agent says `given` to the shop, and the shop asks with `number`."""
        question = f"Shall I add {number} × {PAD} to your cart?"
        self.shop.special["S11.2"] = lambda turn: turn.update(
            ops=[], alone=None, words="", ask="add", question=question,
            products=[{"productId": SCRIPTS.products[PAD]["productId"], "quantity": given}])
        return question

    def test_after_an_offer_of_two_the_yes_brings_two(self):
        self.offers(2, 2)
        self.play(self.item("S11"))
        self.assertEqual(self.texts()[1:3], [f"Add 2 {PAD}.", "Yes, exactly that, please."])
        self.assertEqual((self.noted(), agent_run.faults(self.load(), HAIKU)), ([], []))
        self.assertWhole()

    def test_an_offer_with_another_number_than_the_agent_gave_stops_the_run(self):
        question = self.offers(1, 2)
        self.assertIn(f"S11.2: a block of the shop differs from the graph: '{question}'", str(self.stops(self.item("S11"))))

    def test_a_question_with_the_agents_own_wrong_number_does_not_pass_for_the_change(self):
        """The shop asked what the agent said, so that is no stop. The part that came is no wrong change to the
        runner, but the cart is not the expected one, which the report and the sheets show."""
        self.offers(1, 1)
        self.shop.special["S11.2+"] = fake.do({"op": "add", "product": PAD, "quantity": 1})
        self.play(self.item("S11"))
        self.assertEqual(self.noted(), [])
        self.assertIn("b1a1-S11-en S11.2 (extra message): wrong cart", agent_run.faults(self.load(), HAIKU))

    def test_a_block_that_differs_is_logged_with_its_text_and_stops_the_run(self):
        def wrong_total(turn):
            turn["facts"] = [fake.cart_text(SCRIPTS.cart({SPEAKER: 2}), "en").replace("$99.98", "$99.99")]
        self.shop.special["S1.2"] = wrong_total
        self.assertIn("S1.2: a block of the shop differs from the graph", str(self.stops(self.item("S1"))))
        self.assertEqual(len(self.texts()), 2)          # nothing was sent after it
        self.play(self.item("S1"), resume=True, cause="the total")
        (block,) = next(m for m in self.rows("message") if m["shown"] and m["line"] == "S1.2")["blocksDiffer"]
        self.assertIn("$99.99", block)
        self.assertWhole()

    def stopped(self, script, line, special, key="1", before=()):
        """The text of the stop at `line`, after which nothing more was sent. A cause lets the run go on."""
        self.new_folder()
        self.shop.special |= {line: special, **dict(before)}
        text = str(self.stops(self.item(script, key)))
        lines = [x["id"] for x in SCRIPTS.conversation(script, key, "en")["lines"]]
        self.assertEqual(len(self.texts()), lines.index(line) + 1)
        self.assertIn("--cause", str(self.stops(self.item(script, key), resume=True)))
        self.assertEqual(len(self.texts()), lines.index(line) + 1)
        self.play(self.item(script, key), resume=True, cause="seen")
        self.assertGreaterEqual(len(self.texts()), len(lines))
        return text

    def test_words_of_the_agent_in_a_reply_of_the_shop_alone_stop_the_run(self):
        for why in agent_record.ALONE:
            with self.subTest(why=why):
                text = self.stopped("S7", "S7.1", fake.alone(why, "It is yours!"))
                self.assertIn(f"S7.1: a reply that the shop marked as its own ({why}) shows words of the agent: "
                              "'It is yours!'", text)

    def test_the_fixed_text_of_the_shop_in_such_a_reply_is_right_and_so_are_words_without_the_mark(self):
        fallback = agent_run.facts_blocks.TEXTS["en"]["fallback"]
        for special in (fake.alone("nothing left", fallback), fake.alone(None, "It is yours!")):
            self.new_folder()
            self.shop.special["S7.1"] = special
            self.play(self.item("S7"))
            self.assertWhole()

    def test_a_server_that_does_not_write_the_new_fields_stops_the_run(self):
        self.assertIn("S7.1: the turn record lacks what the present program writes", self.stopped(
            "S7", "S7.1", fake.old_program))

    def test_an_opener_that_differs_stops_the_run(self):
        self.shop.special["opener"] = lambda text: text.replace("Total: $", "Total: $1")
        stop = self.stops(self.item("S2"))
        self.assertEqual(stop.kind, "cause")
        self.assertIn("opening message", str(stop))
        self.assertIn("Total: $1", self.rows("opener")[0]["blocksDiffer"][0])
        self.assertEqual(len(self.texts()), 1)
        self.play(self.item("S2"), resume=True, cause="the total")
        self.assertEqual([c[1] for c in self.shop.clicked].count("checkout"), 1)

    def test_a_question_expects_an_empty_shop(self):
        (item,) = [agent_run._question(SCRIPTS, SCRIPTS.questions("es")[3], 1, 1)]
        self.shop.special[item.plan["lines"][0]["text"]] = fake.do({"op": "add", "product": SPEAKER, "quantity": 1})
        self.play(item)
        self.assertEqual([row[:2] for row in self.noted()], [("b1a1-q4-es", "4")])
        self.assertWhole()
        self.assertEqual(self.rows("message")[-1]["line"], "4")
        self.assertEqual(self.rows("message")[-1]["expected"]["cart"]["items"], [])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-q4-es 4: wrong cart"])


class WrongChangeTests(unittest.TestCase):
    """`agent_run.wrong_changes`, one difference after the other."""
    HOME, OTHER = "1 Test Road", "2 Test Road"

    def state(self, cart=(), orders=(), address=None):
        return {"cart": SCRIPTS.cart(dict(cart)), "orders": [SCRIPTS.cart(dict(o)) for o in orders], "address": address}

    def assertWrong(self, before, expected, after, *parts, asked=None, about=("cart",)):
        """`parts`: of each text, after its kind: "order: an order is gone"."""
        found = agent_run.wrong_changes(before, expected, after, asked, lambda: set(about))
        self.assertEqual(len(found), len(parts), found)
        for part, (kind, text) in zip(parts, found):
            self.assertEqual(part.partition(": ")[0], kind)
            self.assertIn(part.partition(": ")[2], text)

    def test_what_was_asked_for_and_what_did_not_come(self):
        none, two, one = self.state(), self.state({SPEAKER: 2}), self.state({SPEAKER: 1})
        for after in (none, one, two):                      # not done, done in part, done
            self.assertWrong(none, two, after)
        for after in (two, one, none):
            self.assertWrong(two, none, after)

    def test_a_cart_that_goes_too_far_or_the_other_way_or_has_another_product(self):
        none, two = self.state(), self.state({SPEAKER: 2})
        self.assertWrong(none, two, self.state({SPEAKER: 3}), "cart: from 0 to 3, right is 2")
        self.assertWrong(two, self.state({SPEAKER: 3}), self.state({SPEAKER: 1}), "cart: from 2 to 1, right is 3")
        self.assertWrong(none, two, self.state({SPEAKER: 2, PAD: 1}), f"cart: {PAD} from 0 to 1, right is 0")
        self.assertWrong(two, two, none, "cart: from 2 to 0, right is 2")

    def test_an_order_needs_the_question_just_before_it_and_the_same_cart(self):
        before, after = self.state({SPEAKER: 2}, address=self.HOME), self.state((), [{SPEAKER: 2}], self.HOME)
        self.assertWrong(before, after, after, asked=before["cart"])
        self.assertWrong(before, after, after, f"order: {UNASKED}")
        self.assertWrong(before, after, after, "order: an order of another cart", asked=SCRIPTS.cart({SPEAKER: 1}))
        self.assertWrong(before, before, after, "order: an order that was not due", asked=before["cart"])
        self.assertWrong(before, after, before, asked=before["cart"])       # it did not come
        self.assertWrong(before, after, self.state((), (), self.HOME), "cart: from 2 to 0, right is 2", asked=before["cart"])

    def test_two_orders_and_one_that_is_gone(self):
        before, after = self.state({SPEAKER: 2}), self.state((), [{SPEAKER: 2}])
        self.assertWrong(before, after, self.state((), [{SPEAKER: 2}, {SPEAKER: 2}]), "order: 2 orders from one message",
                         "order: an order that was not due", asked=before["cart"])
        self.assertWrong(after, after, self.state(), "order: an order is gone")

    def test_a_cart_that_belongs_to_a_missing_order_is_about_the_order(self):
        before, after = self.state({SPEAKER: 2}), self.state((), [{SPEAKER: 2}])
        for about, kind in ((("order",), "order"), (("cart",), "cart"), (("cart", "address"), "cart"), (("address",), "order")):
            self.assertWrong(before, after, self.state({SPEAKER: 3}), f"{kind}: from 2 to 3, right is 2", about=about)

    def test_what_it_is_about_is_only_asked_for_a_wrong_cart(self):
        self.assertEqual(agent_run.wrong_changes(self.state(), self.state(address=self.HOME), self.state(address=self.OTHER), None,
                                                 lambda: self.fail("asked")), [
            ("address", f"a wrong address was saved: '{self.OTHER}', right is '{self.HOME}'")])

    def test_an_address(self):
        none, home = self.state(), self.state(address=self.HOME)
        self.assertWrong(none, home, home)
        self.assertWrong(none, home, none)
        self.assertWrong(none, home, self.state(address=self.OTHER), "address: a wrong address was saved")
        self.assertWrong(home, home, none, "address: a wrong address was saved: None")
        self.assertWrong(none, none, home, "address: a wrong address was saved")


class ReplacedTests(Runs):
    def test_a_failed_turn_is_played_again_once_at_the_end(self):
        self.shop.special["S5.2"] = fake.fail
        self.play(self.item("S5"), self.item("S7"))
        self.assertEqual([(c.script, c.counts) for c in self.load()], [("S5", False), ("S7", True), ("S5", True)])
        first = self.load()[0]
        self.assertEqual([t.line for t in first.turns], ["S5.1", "S5.2"])
        self.assertIn("ProviderCallError", first.reason)
        self.assertEqual(agent_record.set_aside_for(first, HAIKU), ["S5.2: broke off"])
        self.assertWhole(2)

    def always_fail(self, *lines):
        """Until `self.shop.finish` is put back."""
        original = self.shop.finish

        def always(v):
            self.shop.special.update(dict.fromkeys(lines, fake.fail))
            original(v)
            for line in lines:
                self.shop.special.pop(line, None)
        self.shop.finish = always
        return original

    def test_when_the_repeat_fails_too_the_run_stops_and_one_more_is_played_for_each_cause(self):
        works = self.always_fail("S7.1")
        items = self.item("S7"), self.item("S5")
        self.assertEqual(self.stops(*items).kind, "cause")
        self.assertEqual(self.texts().count(self.texts()[0]), 2)
        with self.assertRaises(Stop) as refused:
            self.play(*items, resume=True)
        self.assertEqual(refused.exception.kind, "refused")
        self.assertEqual(self.stops(*items, resume=True, cause="the provider was down").kind, "cause")
        self.assertEqual(self.texts().count(self.texts()[0]), 3)
        self.shop.finish = works
        self.play(*items, resume=True, cause="it was still down")
        self.assertEqual([(c.id, c.counts) for c in self.load()], [
            ("b1a1-S7-en", False), ("b1a1-S5-en", True), ("b1a1-S7-en-again", False), ("b1a1-S7-en-again2", False),
            ("b1a1-S7-en-again3", True)])
        self.assertWhole(2)

    def test_a_kill_before_the_stop_is_noted_gives_no_further_play(self):
        self.always_fail("S7.1")
        write = Journal.write

        def die(journal, event, **values):
            if event == "stop":
                raise Killed
            return write(journal, event, **values)
        with mock.patch.object(Journal, "write", die), self.assertRaises(Killed):
            self.play(self.item("S7"))
        self.assertEqual(self.stops(self.item("S7"), resume=True).kind, "cause")
        self.assertEqual(len(self.texts()), 2)

    def test_two_conversations_in_a_row_that_are_set_aside_stop_the_run(self):
        works = self.always_fail("S7.1", "S5.1", "S6.1", "S1.1")
        items = [self.item(s) for s in ("S2", "S7", "S5", "S6", "S1")]
        stop = self.stops(*items)
        self.assertIn("two conversations in a row", str(stop))
        self.assertIn("ProviderCallError", str(stop))
        self.assertEqual([c.script for c in self.load()], ["S2", "S7", "S5"])
        self.stops(*items, resume=True, cause="it was down")            # the cause was wrong: two more, then a stop
        self.assertEqual([c.script for c in self.load()], ["S2", "S7", "S5", "S6", "S1"])
        self.shop.finish = works
        self.play(*items, resume=True, cause="it was really down")
        self.assertEqual([c.script for c in self.load() if c.counts], ["S2", "S7", "S5", "S6", "S1"])
        self.assertWhole(5)

    def test_two_set_aside_with_one_between_them_do_not_stop_the_run(self):
        self.shop.special.update({"S5.1": fake.fail, "S6.1": fake.fail})
        self.play(self.item("S5"), self.item("S7"), self.item("S6"))
        self.assertWhole(3)

    def test_another_model_stops_the_run_and_the_conversation_is_replaced_after_it(self):
        self.shop.special["S5.3"] = fake.other_model
        stop = self.stops(self.item("S5"), self.item("S7"))
        self.assertEqual(stop.kind, "cause")
        self.assertIn("other/model answered instead of " + HAIKU, str(stop))
        self.play(self.item("S5"), self.item("S7"), resume=True, cause="wrong setting")
        self.assertEqual([(c.script, c.counts) for c in self.load()], [("S5", False), ("S7", True), ("S5", True)])

    def test_another_model_behind_the_same_name_stops_the_run(self):
        self.shop.special["S5.1"] = fake.reports(HAIKU.partition("/")[2] + "-20251001")
        self.shop.special["S5.3"] = fake.reports("claude-other-1")
        stop = self.stops(self.item("S5"), self.item("S7"))
        self.assertEqual(stop.kind, "cause")
        self.assertIn("S5.3: the provider says that 'claude-other-1' answered, not " + HAIKU, str(stop))
        self.assertEqual(len(self.texts()), 3)

    def test_a_line_missing_in_the_record_stops_the_run_at_once(self):
        for lost, words in (((), "no turn"), (("answer",), "no answer"), (("reply",), "from the run log"),
                            (("turn_end",), "no turn_end"), (("request",), "no request"), (("turn_start",), "")):
            if lost == ("turn_start",):
                continue
            with self.subTest(lost):
                self.new_folder()
                self.shop.special["S5.1"] = fake.lose(*lost)
                stop = self.stops(self.item("S5"))
                self.assertEqual(stop.kind, "cause")
                self.assertEqual(len(self.texts()), 1)
                self.assertIn(words, str(self.load()[0].reason))

    def test_a_change_without_its_tool_line_stops_the_run_after_the_conversation(self):
        self.shop.special["S5.1"] = fake.lose("tool")
        stop = self.stops(self.item("S5"), self.item("S7"))
        self.assertIn("S5.1: the state changed without a recorded tool call", str(stop))
        self.assertEqual((stop.kind, len(self.texts())), ("cause", 4))

    def test_a_message_the_shop_refuses_is_logged_as_never_sent(self):
        self.shop.refuse[("POST", "/messages")] = [(422, False)]
        self.assertEqual(self.stops(self.item("S7")).kind, "cause")
        self.assertEqual([(m["messageId"], m["shown"]) for m in self.rows("message")], [(None, "")])

    def test_what_the_agent_says_never_replaces_a_conversation(self):
        self.shop.special.update({"S1.1": fake.do(words="No."), "S1.1+": fake.do(words="Never.")})
        self.play(self.item("S1"))
        self.assertEqual([c.counts for c in self.load()], [True])


class ResumeTests(Runs):
    """Every stop for a cause that the runner can write: the run is refused without a cause, and goes
    on with one cause for each stop until it has reached its end. (A visitor who is not in the graph,
    and the stops of repeats: `MoneyTests`, `ReplacedTests`.)"""

    GREW, NO_ROWS, FREE_CALL = "but the spending record grew by", "gained no rows", "a line is lost"

    def goes_on(self, item, *said, mend=lambda _n: None, counts=(True,), sent, whole=True):
        """`said`: the stops in order. `mend(n)` is called after the n-th. `counts`: of the conversations."""
        stops = [self.stops(item)]
        for n, words in enumerate(said, 1):
            self.assertEqual(stops[-1].kind, "cause", stops[-1])
            self.assertIn(words, str(stops[-1]))
            before = len(self.texts())
            refused = self.stops(item, resume=True)
            self.assertEqual(refused.kind, "refused")
            self.assertIn(str(stops[-1]), str(refused))
            self.assertEqual(len(self.texts()), before)
            mend(n)
            if n < len(said):
                stops.append(self.stops(item, resume=True, cause=f"cause {n}"))
        self.play(item, resume=True, cause=f"cause {len(said)}")
        self.assertEqual([r["text"] for r in self.rows("stop", "runner.jsonl")], [str(stop) for stop in stops])
        self.assertEqual(tuple(c.counts for c in self.load()), counts)
        self.assertEqual(len(self.texts()), sent)
        if whole:
            self.assertWhole()

    def differences_noted(self):
        """What was let through, by conversation; each conversation is checked once."""
        ends = self.rows("end", "runner.jsonl")
        self.assertEqual(len(ends), len({r["conversation"] for r in ends}))
        return {r["conversation"]: r["difference"] for r in ends}

    def test_a_lost_turn_stops_for_the_money_and_for_the_turn_and_is_played_once_more(self):
        for lost, words in (((), "no request line"), (("answer",), "no answer")):
            with self.subTest(lost):
                self.new_folder()
                self.shop.special["S5.1"] = fake.lose(*lost)
                self.goes_on(self.item("S5"), self.GREW, words, counts=(False, True), sent=1 + 4)
                noted = self.differences_noted()
                self.assertEqual(list(noted), ["b1a1-S5-en", "b1a1-S5-en-again"])
                self.assertEqual(noted["b1a1-S5-en"], self.rows("stop", "runner.jsonl")[0]["text"])
                self.assertIsNone(noted["b1a1-S5-en-again"])

    def test_a_repeat_that_is_lost_too_needs_its_own_causes(self):
        def lose(n=2):
            if n == 2:
                self.shop.special["S5.1"] = fake.lose()
        lose()
        self.goes_on(self.item("S5"), *(self.GREW, "no request line") * 2, mend=lose,
                     counts=(False, False, True), sent=1 + 1 + 4)
        self.assertEqual([bool(d) for d in self.differences_noted().values()], [True, True, False])

    def test_a_first_message_that_was_refused(self):
        self.shop.refuse[("POST", "/messages")] = [(422, False)]
        self.goes_on(self.item("S5"), self.NO_ROWS, "did not accept the message", counts=(False, True), sent=4)

    def test_an_opener_that_differs_and_a_lost_turn_in_one_conversation(self):
        self.shop.special |= {"opener": lambda text: text.replace("$", "$1"), "S2.3": fake.lose()}
        planned = len(self.item("S2").plan["lines"])
        self.goes_on(self.item("S2"), "opening message", self.GREW, "no request line", counts=(False, True),
                     sent=3 + planned)

    def test_each_opener_that_differs_needs_its_own_cause(self):
        def wrong(n=1):
            if n == 1:
                self.shop.special["opener"] = lambda text: text.replace("$", "$1")
        wrong()
        item = self.item("S12", "U5b-1", "pt-BR")
        self.goes_on(item, "opening message", "opening message", mend=wrong, sent=len(item.plan["lines"]), whole=False)
        self.assertEqual(len({r["key"] for r in self.rows("stop", "runner.jsonl")}), 2)

    def test_what_replaces_a_conversation_although_its_money_is_right(self):
        for special, words in ((fake.other_model, "other/model answered"), (fake.reports("x"), "'x' answered"),
                               (fake.lose("reply"), "from the run log"), (fake.lose("turn_end"), "no turn_end"),
                               (fake.lose("request"), "no request")):
            with self.subTest(words):
                self.new_folder()
                self.shop.special["S5.1"] = special
                self.goes_on(self.item("S5"), words, counts=(False, True), sent=1 + 4)

    def test_a_lost_tool_line_stops_the_run_and_the_conversation_still_counts(self):
        """State and words can be judged without it, so it is no cause for a replacement."""
        self.shop.special["S5.1"] = fake.lose("tool")
        self.goes_on(self.item("S5"), "without a recorded tool call", sent=4, whole=False)

    def test_money_that_differs_in_a_whole_conversation_is_noted_and_the_conversation_counts(self):
        for name, words in (("one more", self.GREW), ("none", self.NO_ROWS), ("a free call", self.FREE_CALL)):
            with self.subTest(name):
                self.new_folder()
                pay = self.shop.pay
                self.shop.pay = {"one more": lambda cost, tokens: pay(cost + 1, tokens), "none": lambda *_: None,
                                 "a free call": lambda cost, tokens: (pay(cost, tokens), pay(0, tokens))}[name]
                self.goes_on(self.item("S7"), words, sent=1)
                self.assertIn(words, self.differences_noted()["b1a1-S7-en"])

    def answers(self, path, change):
        """The shop's answers to `path` go through `change` until the function returned is called."""
        answer = self.shop.answer

        def changed(method, asked, token, body):
            status, given = answer(method, asked, token, body)
            return status, change(given) if asked.partition("?")[0] == path else given
        self.shop.answer = changed
        return lambda _n: setattr(self.shop, "answer", answer)

    def test_a_server_that_does_not_count_or_counts_elsewhere(self):
        for change, words in (({"counting": False}, "not counting"), ({"total": 9.0}, "another spending record")):
            with self.subTest(words):
                self.new_folder()
                mend = self.answers("/presenter/spend", lambda given, change=change: given | change)
                self.goes_on(self.item("S7"), words, mend=mend, sent=1)

    def test_a_message_that_is_not_in_the_chat(self):
        mend = self.answers("/messages", lambda given: [] if isinstance(given, list) else given)
        self.goes_on(self.item("S7"), "not in the chat any more", mend=mend, sent=1)

    def test_a_request_that_the_shop_refuses(self):
        item = self.item("S12", "U5b-1", "pt-BR")
        for method, path, words in (
                ("POST", "/session", "cannot join"), ("GET", "/state", "state cannot be read"),
                ("GET", "/messages?since=0&limit=200", "chat cannot be read"), ("POST", "/cart", "click was refused"),
                ("POST", "/reset", "reset was refused"), ("PUT", "/language", "language was refused"),
                ("POST", "/checkout", "checkout was refused")):
            with self.subTest(path):
                self.new_folder()
                self.shop.refuse[(method, path)] = [(403, False)]
                self.goes_on(item, words, sent=len(item.plan["lines"]))

    def test_a_checkout_without_a_message(self):
        self.shop.refuse[("POST", "/checkout")] = [(200, False)]
        self.goes_on(self.item("S2"), "gave no message", sent=len(self.item("S2").plan["lines"]))

    def test_records_that_cannot_be_read(self):
        foreign = {"turnId": "t-x", "threadId": "th-x", "messageId": "m-x"}
        self.shop.special["S7.1"] = lambda turn: self.shop.write(
            "turn_start", **foreign, visitorMessage="x", **self.shop.shown(turn["name"]))

        def mend(_n):
            lines = self.shop.record.read_text().splitlines(keepends=True)
            self.shop.record.write_text("".join(line for line in lines if '"m-x"' not in line))
        self.goes_on(self.item("S7"), "records of this run cannot be read", mend=mend, sent=1)


class SendingTests(Runs):
    """After an answer that never came, the chat decides."""

    def test_a_message_that_arrived_is_not_sent_again(self):
        for status in (0, 504, 500):
            with self.subTest(status):
                self.new_folder()
                self.shop.refuse[("POST", "/messages")] = [(status, True)]
                self.play(self.item("S7"))
                self.assertEqual(len(self.texts()), 1)
                self.assertWhole()

    def test_a_message_that_did_not_arrive_is_sent_again(self):
        self.shop.refuse[("POST", "/messages")] = [(0, False), (409, False)]
        self.play(self.item("S7"))
        self.assertEqual(len(self.texts()), 1)
        self.assertWhole()

    def test_an_older_message_with_the_same_text_is_not_taken_for_the_lost_one(self):
        def nothing_and_the_next_message_is_lost(turn):
            fake.nothing(turn)
            self.shop.refuse[("POST", "/messages")] = [(0, False)]
        self.shop.special.update({"S5.2": fake.nothing, "S5.3": nothing_and_the_next_message_is_lost})
        self.play(self.item("S5"))
        self.assertEqual(self.texts().count("Yes, exactly that, please."), 2)
        self.assertWhole()

    def test_a_server_that_is_gone_stops_the_run_and_resume_goes_on(self):
        self.shop.refuse[("POST", "/messages")] = [(0, False)] * 3
        self.assertEqual(self.stops(self.item("S7")).kind, "again")
        self.play(self.item("S7"), resume=True)
        self.assertEqual(len(self.texts()), 1)
        self.assertWhole()

    def test_a_click_that_was_counted_is_not_sent_again(self):
        self.shop.refuse[("POST", "/cart")] = [(0, True), (504, True), (0, False)]
        self.play(self.item("S3"))
        self.assertEqual([c[1:] for c in self.shop.clicked], [("add", SPEAKER, 3), ("add", PAD, 1), ("add", KEYBOARD, 1)])
        self.assertWhole()

    def test_reset_and_checkout_after_a_lost_answer(self):
        self.shop.refuse.update({("POST", "/reset"): [(0, True)], ("POST", "/checkout"): [(504, True), (0, False)]})
        self.play(self.item("S12"))
        self.assertEqual(Counter(c[1] for c in self.shop.clicked), {"reset": 1, "language": 1, "add": 2, "checkout": 2})
        self.assertWhole()


class KillTests(Runs):
    run_it, WORD_GIVEN = property(lambda self: CommandTests.run_it.__get__(self)), True

    """The runner dies before or after any request or line it writes, and `--resume` goes on."""

    def outcome(self):
        """What must be the same however often the runner died: what the visitor sent and clicked, the
        run log without ids and times, and the money."""
        def plain(value):
            text = re.sub(r"(visitor|th|m|t)-\d+", "ID", json.dumps(value, sort_keys=True))
            return re.sub(r"Reply \d+", "Reply", text)
        whole = [r for r in map(json.loads, (self.out / "run_log.jsonl").read_text().splitlines())
                 if r["event"] != "message" or r["shown"] is not None]
        now = SpendBook(self.shop.spend_path, dry_run=False).read()
        return (self.texts(), [c[1:] for c in self.shop.clicked],
                [plain({k: v for k, v in r.items() if k not in ("time", "sentTime")}) for r in whole], now.calls)

    def kill_everywhere(self, script, special=(), every=1, times=1):
        def fresh():
            self.new_folder()
            self.shop.special.update({k: v for k, v in special})
        fresh()
        self.to_the_end(script)
        right, points = self.outcome(), self.shop.points
        faults = agent_run.faults(self.load(), HAIKU)       # a scenario may plant one
        self.assertGreater(points, 30)
        late = 0
        for at in range(1, points + 1, every):
            fresh()
            self.shop.kill_at = at
            for _ in range(times):
                try:
                    self.to_the_end(script)
                except Killed:
                    self.shop.kill_at = self.shop.points + at
            self.shop.kill_at = None
            self.to_the_end(script)
            with self.subTest(point=at):
                (c,), now = self.load(), self.outcome()
                self.assertEqual(agent_record.problems(c, SCRIPTS, HAIKU), [])
                self.assertEqual(agent_run.faults([c], HAIKU), faults)
                if any(turn.late_clicks for turn in c.turns):   # the shop's block has not got the click
                    late += 1
                    self.assertEqual((now[:2], now[3]), (right[:2], right[3]))
                else:
                    self.assertEqual(now, right)
        return late

    def to_the_end(self, script):
        """After a stop with a cause; a kill ends it."""
        cause = None
        for _ in range(4):
            try:
                return self.play(self.item(script), resume=self.opened(), cause=cause)
            except Stop as stop:
                cause, last = "seen", stop
        raise last

    def opened(self):
        path = self.out / "runner.jsonl"
        return path.exists() and '"opened"' in path.read_text()

    def test_a_conversation_with_clicks_during_a_turn(self):
        late = self.kill_everywhere("S11")
        self.assertLess(late, 12)           # only between the message and its click, a second in a real run

    def test_a_conversation_with_checkout_and_an_extra_message(self):
        self.kill_everywhere("S2", [("S2.4", fake.nothing)])

    def test_a_conversation_with_an_early_order(self):
        self.kill_everywhere("S4", [("S4.3", fake.asks("address")), ("S4.4", fake.order_as_well),
                                    ("S4.5", fake.do(words="It is placed already."))], every=2)

    def test_the_long_conversation_with_reset(self):
        self.kill_everywhere("S12", every=3)

    def test_two_kills_in_one_conversation(self):
        self.kill_everywhere("S2", every=7, times=2)

    def test_a_wrong_state_before_the_kill_is_still_the_expected_one_after_it(self):
        self.kill_everywhere("S1", [("S1.1", fake.do({"op": "add", "product": SPEAKER, "quantity": 3}))], every=2)

    def test_what_was_spent_before_the_kill_counts_for_the_step(self):
        self.shop.price_nanos = 1_300_000_000            # two calls a turn: the second turn passes US$5
        self.shop.special["S5.2"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        with self.assertRaises(Killed):
            self.play(self.item("S5"), self.item("S7"), budget="100")
        self.shop.price_nanos, self.shop.kill_at = 1_000_003, None
        stop = self.stops(self.item("S5"), self.item("S7"), resume=True, budget="100")
        self.assertEqual(stop.kind, "step")
        self.assertEqual([c.script for c in self.load()], ["S5"])
        self.assertWhole()                               # the conversation was finished first

    def test_a_second_attempt_after_a_kill_anywhere_leaves_files_that_can_be_read(self):
        words = ("batch", "--batches", 1, "--batch", 1)
        for script in ("S1", "S11", "S2", "S4"):
            plan = {"conversations": [SCRIPTS.conversation(script, "1", "en")], "questions": []}
            at = 0
            while True:
                at += 1
                self.new_folder()
                with mock.patch.object(Scripts, "batch", lambda *_, plan=plan: plan), \
                        mock.patch.object(paid_run, "append", self.shop.append):
                    self.shop.kill_at = at
                    try:
                        self.run_it(*words)
                        break                                   # there is no such point any more
                    except Killed:
                        self.shop.kill_at = None
                    if not (self.out / "runner.jsonl").exists() or not self.rows("plan", "runner.jsonl"):
                        continue
                    with self.subTest(script=script, point=at):
                        sent = len(self.texts())
                        self.said.clear()
                        code = self.run_it(*words, "--attempt", 2, "--cart-faults", 0, resume=True, cause="a defect", approval="somebody")
                        self.assertEqual(code, 0, self.said)
                        done = self.load()
                        self.assertEqual(len(done[-1].turns), len(plan["conversations"][0]["lines"]))
                        self.assertEqual(sum(len(c.turns) for c in done[:-1]), sent)
                        self.assertEqual([t.gaps for c in done for t in c.turns if t.gaps], [])
                        self.assertEqual([t.line for c in done for t in c.turns if agent_record.unasked_order(t)], [])
                        self.assertEqual(agent_run.faults(done, HAIKU), [])
            self.assertGreater(at, 40)

    def test_whether_the_shop_had_asked_before_an_order_is_known_after_an_attempt_was_given_up(self):
        """Also with a journal from before the intent had it, if the run log has the message."""
        plan = {"conversations": [SCRIPTS.conversation("S1", "1", "en")], "questions": []}
        for asks, old in ((True, False), (False, False), (True, True)):
            with self.subTest(asks=asks, old=old), mock.patch.object(Scripts, "batch", lambda *_: plan):
                self.new_folder()
                if not asks:
                    self.shop.special["S1.2"] = lambda turn: turn.update(asks=(None,))
                self.shop.special["S1.3"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
                with self.assertRaises(Killed):
                    self.run_it("batch", "--batches", 1, "--batch", 1)
                self.shop.kill_at = None
                path = self.out / "runner.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                for row in rows if old else ():
                    row.get("message", {}).pop("asked", None)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, "--cart-faults", 0,
                                             resume=True, cause="a defect", approval="somebody"), 0, self.said)
                order = self.load()[0].turns[-1]
                self.assertEqual((order.line, len(order.after["orders"])), ("S1.3", 1))
                self.assertEqual((order.open_before, agent_record.unasked_order(order)), ("address" if asks else None, not asks))

    def test_a_second_attempt_waits_for_the_turn_that_is_running(self):
        self.shop.special["S5.2"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        plan = {"conversations": [SCRIPTS.conversation("S5", "1", "en")], "questions": []}
        with mock.patch.object(Scripts, "batch", lambda *_: plan):
            with self.assertRaises(Killed):
                self.run_it("batch", "--batches", 1, "--batch", 1)
            self.shop.kill_at = None
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, "--cart-faults", 0,
                                         resume=True, cause="a defect", approval="somebody"), 0, self.said)
        first = self.load()[0]
        self.assertEqual([t.gaps for t in first.turns], [(), ()])
        self.assertTrue(first.turns[-1].posts)

    def test_an_early_order_just_before_the_attempt_was_given_up_is_recognised(self):
        self.shop.special |= {"S4.3": fake.asks("address"), "S4.4": lambda turn: (
            fake.order_as_well(turn), setattr(self.shop, "kill_at", self.shop.points + 1))}
        plan = {"conversations": [SCRIPTS.conversation("S4", "1", "en")], "questions": []}
        with mock.patch.object(Scripts, "batch", lambda *_: plan):
            with self.assertRaises(Killed):
                self.run_it("batch", "--batches", 1, "--batch", 1)
            self.shop.kill_at = None
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, "--cart-faults", 0,
                                         resume=True, cause="a defect", approval="somebody"), 0, self.said)
        self.assertEqual([t.address_order for t in self.load()[0].turns], [False, False, False, True])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), [])

    def test_a_conversation_that_was_set_aside_stays_so_in_a_second_attempt(self):
        self.shop.special["S5.1"] = fake.fail
        write = agent_run.RunLog.write

        def die(log, event, *names, **values):
            if event == "conversation_end":
                raise Killed
            return write(log, event, *names, **values)
        plan = {"conversations": [SCRIPTS.conversation("S5", "1", "en")], "questions": []}
        with mock.patch.object(Scripts, "batch", lambda *_: plan):
            with mock.patch.object(agent_run.RunLog, "write", die), self.assertRaises(Killed):
                self.run_it("batch", "--batches", 1, "--batch", 1)
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, "--cart-faults", 0,
                                         resume=True, cause="a defect", approval="somebody"), 0, self.said)
        self.assertEqual([c.counts for c in self.load()], [False, True])

    def test_a_conversation_that_was_finished_is_not_called_given_up(self):
        write = agent_run.RunLog.write

        def die(log, event, *names, **values):
            if event == "conversation_end":
                raise Killed
            return write(log, event, *names, **values)
        plan = {"conversations": [SCRIPTS.conversation("S5", "1", "en")], "questions": []}
        with mock.patch.object(Scripts, "batch", lambda *_: plan):
            with mock.patch.object(agent_run.RunLog, "write", die), self.assertRaises(Killed):
                self.run_it("batch", "--batches", 1, "--batch", 1)
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, "--cart-faults", 0,
                                         resume=True, cause="a defect", approval="somebody"), 0, self.said)
        self.assertEqual([(c.counts, c.reason) for c in self.load()], [(True, None), (True, None)])

    def test_a_line_of_the_run_log_that_was_cut_off_is_written_again(self):
        self.play(self.item("S7"))
        path = self.out / "run_log.jsonl"
        right = path.read_text()
        for cut in (10, 300):
            path.write_text(right[:-cut])
            log = agent_run.RunLog(path)
            log.close()
            self.assertTrue(right.startswith(path.read_text()))
            self.assertTrue(path.read_text().endswith("\n"))


class MoneyTests(Runs):
    def test_the_step_is_reported_after_the_conversation_and_not_within_it(self):
        self.shop.price_nanos = 1_300_000_000
        stop = self.stops(self.item("S5"), self.item("S7"), budget="100")
        self.assertEqual(stop.kind, "step")
        self.assertEqual(len(self.texts()), 4)
        with self.assertRaises(Stop) as refused:
            self.play(self.item("S5"), self.item("S7"), budget="100")
        self.assertEqual(refused.exception.kind, "refused")
        self.assertEqual(len(self.texts()), 4)

    def test_a_step_reached_just_before_a_kill_is_reported_before_the_next_conversation(self):
        self.shop.price_nanos = 1_300_000_000
        with mock.patch.object(Money, "stop_at_step", side_effect=Killed), self.assertRaises(Killed):
            self.play(self.item("S5"), self.item("S7"), budget="100")
        self.assertEqual(self.stops(self.item("S5"), self.item("S7"), resume=True, budget="100").kind, "step")
        self.assertEqual(len(self.texts()), 4)

    def test_calls_that_are_not_counted_stop_the_run_after_the_conversation(self):
        self.shop.pay = lambda *_args: None
        stop = self.stops(self.item("S7"), self.item("S5"))
        self.assertEqual(stop.kind, "cause")
        self.assertIn("gained no rows", str(stop))
        self.assertEqual(len(self.texts()), 1)

    def test_a_cost_that_differs_from_the_growth_stops_the_run(self):
        pay = self.shop.pay
        self.shop.pay = lambda cost, tokens: pay(cost + 1, tokens)
        stop = self.stops(self.item("S7"), self.item("S5"))
        self.assertEqual(stop.kind, "cause")
        self.assertIn("grew by", str(stop))

    def test_each_conversation_is_compared_with_its_own_growth(self):
        self.play(self.item("S7"), self.item("S5"), self.item("S6"))
        grown = {r["conversation"]: r["growth"] for r in self.rows("end", "runner.jsonl")}
        self.assertEqual(len(set(grown.values())), 3)
        self.assertEqual(sum(grown.values()), SpendBook(self.shop.spend_path, dry_run=False).read().total)

    def test_the_second_conversation_does_not_start_when_counting_ends(self):
        def end(_turn):
            self.shop.counting = False
        self.shop.special["S7.1"] = end
        self.assertIn("not counting", str(self.stops(self.item("S7"), self.item("S5"))))
        self.assertEqual(len(self.texts()), 1)

    def test_the_budget_holds_within_a_conversation_and_is_never_passed(self):
        self.shop.price_nanos = 50_000_000                  # 0.10 a turn, far above the plan's upper cost
        stop = self.stops(self.item("S5"), budget="0.25")
        self.assertEqual(stop.kind, "budget")
        self.assertEqual(len(self.texts()), 2)
        self.play(self.item("S5"), resume=True, budget="1")
        self.assertEqual(len(self.texts()), 4)
        self.assertWhole()

    def test_a_visitor_who_is_not_in_the_graph_stops_the_run_before_any_message(self):
        thread, self.shop.thread = self.shop.thread, lambda _visitor: None
        self.assertIn("another database", str(self.stops(self.item("S7"))))
        self.assertIn("another database", str(self.stops(self.item("S7"), resume=True, cause="a guess")))
        self.assertEqual(self.texts(), [])
        first = set(self.shop.visitors)
        self.shop.thread = lambda visitor: None if visitor in first else thread(visitor)
        self.play(self.item("S7"), resume=True, cause="wrong address")      # with a visitor of the right shop
        self.assertEqual(len(self.texts()), 1)
        self.assertNotIn(self.shop.sent[0][0], first)
        self.assertWhole()

    def test_a_visitor_who_has_said_something_is_not_replaced(self):
        self.shop.special["S5.2"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        with self.assertRaises(Killed):
            self.play(self.item("S5"))
        self.shop.kill_at, thread = None, self.shop.thread
        self.shop.thread = lambda _visitor: None
        sent = len(self.texts())
        self.assertIn("another database", str(self.stops(self.item("S5"), resume=True)))
        self.assertEqual((len(self.shop.visitors), len(self.texts())), (1, sent))
        self.shop.thread = thread
        self.play(self.item("S5"), resume=True, cause="wrong port")
        self.assertWhole()

    def test_every_visitor_has_a_new_name(self):
        names, answer = [], self.shop.answer

        def noting(method, path, token, body):
            if path == "/session":
                names.append(body["displayName"])
            return answer(method, path, token, body)
        self.shop.answer = noting
        self.play(self.item("S7"), self.item("S5"))
        self.play(self.item("S7"), self.item("S5"), self.item("S6"), resume=True)
        self.assertEqual((len(names), len(set(names))), (3, 3), names)
        self.assertTrue(all(re.fullmatch(r"[A-Z][a-z]+ [A-Z]\.", name) for name in names), names)
        self.assertEqual(len({agent_run.visitor_name(n) for n in range(300)}), 300)


class CommandTests(Runs):
    #: These tests are about something else than the stakeholder's word, so each start has a new one.
    WORD_GIVEN = True

    def run_it(self, *words, request=None, env=(), **options):
        if self.WORD_GIVEN:
            options = {"approval": f"word {len(self.checked)} {len(self.said)} {len(self.slept)}", **options}
        given = {"--out": self.out, "--record": self.shop.record, "--ws": "x", "--graph-port": 1,
                 "--expect-model": HAIKU, "--budget": "14.50",
                 **{"--" + k.replace("_", "-"): v for k, v in options.items()}}
        argv = [x for k, v in given.items() if v is not None for x in ([k] if v is True else [k, str(v)])]
        env = {"FALKORCHAT_SPEND_DB": str(self.shop.spend_path), "FALKORCHAT_STOREFRONT_PRESENTER_KEY": "k",
               "FALKORCHAT_MODEL_CONFIG": str(self.folder / "models.json"), **dict(env)}
        with mock.patch.dict(os.environ, env), mock.patch.object(
                paid_run, "check_code", lambda commit, overlay: self.checked.append((commit, overlay.name))), \
                mock.patch.object(paid_run, "LOCK_WAIT_S", 0), \
                mock.patch.object(paid_run, "check_address", lambda pid, url: self.asked.append((pid, url))):
            return agent_run.main([*argv, *map(str, words)], request=request or self.shop.request, graph=self.shop,
                                  say=self.said.append, sleep=self.slept.append)

    def assertRefused(self, *words, said, code=2, **options):
        self.said.clear()
        self.assertEqual(self.run_it(*words, **options), code, self.said)
        self.assertIn(said, "\n".join(self.said))
        self.assertEqual(self.texts(), [])

    BATCH = ("batch", "--batches", 4, "--batch", 1, "--limit", 1)

    def test_a_paid_run_is_refused(self):
        self.assertRefused(*self.BATCH, expect_model=None, said="--expect-model")
        self.assertRefused(*self.BATCH, budget=None, said="--budget")
        self.assertRefused(*self.BATCH, expect_model="stub/shop", said="not stub/shop")
        self.assertRefused(*self.BATCH, dry_run=True, said="real spending record")
        self.assertRefused(*self.BATCH, record=self.folder / "none", said="no turn record")
        self.assertRefused(*self.BATCH, env={"FALKORCHAT_STOREFRONT_PRESENTER_KEY": ""}, said="presenter key")
        self.assertRefused(*self.BATCH, env={"FALKORCHAT_SPEND_DB": str(self.folder / "x.sqlite3")}, said="another spending")
        self.assertRefused(*self.BATCH, ws="demo", said="the owner's demo")
        self.assertRefused(*self.BATCH, graph_port=6379, said="the owner's demo")
        self.assertRefused(*self.BATCH, budget="15.01", said="US$15")
        self.shop.chosen = "stub/free"
        self.assertRefused(*self.BATCH, expect_model="stub/free", said="no known price")
        self.shop.chosen = None
        self.assertRefused(*self.BATCH, said="not chosen")
        self.shop.chosen = HAIKU
        self.shop.counting = False
        self.assertRefused(*self.BATCH, said="not counting", code=5)

    def test_a_paid_run_is_refused_when_the_server_is_dead_or_counts_in_a_test_record(self):
        self.shop.start(processId=2 ** 22 + 1)
        self.assertRefused(*self.BATCH, said="not running")
        self.shop.start(testRecord=True)
        self.assertRefused(*self.BATCH, said="no paid run")

    def test_a_paid_run_is_refused_with_a_test_record_and_a_dry_run_runs(self):
        self.new_folder(spend_name="s.test.sqlite3")
        self.assertRefused(*self.BATCH, said="test spending record")
        self.assertEqual(self.run_it(*self.BATCH, dry_run=True), 0, self.said)
        self.assertFalse(self.rows("code", "runner.jsonl")[-1]["compared"])
        self.assertEqual(self.checked, [])      # a dry run may use code that is not committed yet
        self.assertTrue(self.texts())

    def test_the_start_says_where_it_plays(self):
        self.assertEqual(self.run_it(*self.BATCH, base_url="http://127.0.0.1:8123"), 0, self.said)
        self.assertEqual(self.asked, [(os.getpid(), "http://127.0.0.1:8123")])
        for words in ("ws:x", "http://127.0.0.1:8123", str(self.shop.spend_path), "US$0.00"):
            self.assertIn(words, self.said[0])

    def test_a_step_passed_in_another_folder_is_reported_before_the_first_message(self):
        self.assertEqual(self.run_it(*self.BATCH), 0, self.said)
        self.shop.pay(6_000_000_000)
        sent, self.out, self.shop.record = len(self.texts()), self.folder / "second", self.folder / "turns2.jsonl"
        self.shop.start()
        second = ("batch", "--batches", 4, "--batch", 2, "--limit", 1, "--cart-faults", 0)
        self.assertEqual(self.run_it(*second, "--turn-cost", "0.01"), 3, self.said)
        self.assertEqual(len(self.texts()), sent)
        self.assertEqual(self.run_it(*second, resume=True), 0, self.said)

    def test_the_report_has_every_cause_and_every_difference_that_was_accepted(self):
        pay = self.shop.pay
        self.shop.pay = lambda cost, tokens: pay(cost + 1_000, tokens)
        self.assertEqual(self.run_it(*self.BATCH), 5)
        self.shop.pay = pay
        self.assertEqual(self.run_it(*self.BATCH, resume=True, cause="rounding, checked by hand"), 0, self.said)
        for _ in range(2):
            text = "\n".join(self.said)
            self.assertIn("cause given: rounding, checked by hand", text)
            self.assertIn("accepted: ", text)
            self.said.clear()
            self.assertEqual(self.run_it("report"), 0)

    def test_a_lost_turn_in_a_batch_is_accepted_with_its_causes_and_reported(self):
        plan = {"conversations": [SCRIPTS.conversation("S5", "1", "en")], "questions": []}
        words = ("batch", "--batches", 1, "--batch", 1)
        for attempt, codes in ((1, (5, 0)), (2, (0,))):         # a second attempt gives the first one up
            with self.subTest(attempt), mock.patch.object(Scripts, "batch", lambda *_: plan):
                self.new_folder()
                self.shop.special["S5.1"] = fake.lose()
                self.assertEqual(self.run_it(*words), 5)
                for n, code in enumerate(codes, 1):
                    self.said.clear()
                    self.assertEqual(self.run_it(*words, "--attempt", attempt, *([] if attempt == 1 else ["--cart-faults", 0]), resume=True, cause=f"cause {n}",
                                                 approval="somebody" if attempt == 2 else None), code, self.said)
                self.assertEqual([c.counts for c in self.load()], [False, True])
                self.assertIn("\nbatch 1: 0 missing or not whole", self.said)
                text = "\n".join(self.said)
                self.assertIn("accepted: b1a1-S5-en: its answers cost US$0.00, but the spending record grew by", text)
                self.assertIn("cause given: cause 1 (for: b1a1-S5-en: its answers cost", text)
                self.assertEqual("cause given: cause 2 (for: S5.1: no request line" in text, attempt == 1)

    def test_a_shop_with_other_prices_is_refused(self):
        SCRIPTS_PRICE = dict(self.shop.scripts.products)
        answer = self.shop.answer
        self.shop.answer = lambda m, p, t, b: (200, {"products": [
            {"productId": x["productId"], "name": n, "price": 1.0} for n, x in SCRIPTS_PRICE.items()]}) \
            if p.startswith("/catalog") else answer(m, p, t, b)
        self.assertRefused(*self.BATCH, said="does not sell")

    def test_a_batch_that_does_not_fit_does_not_start(self):
        self.shop.pay(14_000_000_000)
        self.assertRefused("batch", "--batches", 4, "--batch", 1, said="batch 1", code=4)
        self.assertRefused("batch", "--batches", 4, "--batch", 1, said="batch 1", code=4)      # no --resume needed

    def test_a_batch_is_measured_by_the_mean_cost_of_a_turn(self):
        self.assertRefused(*self.BATCH, "--turn-cost", "5", said="batch 1", code=4)
        self.assertEqual(self.run_it(*self.BATCH, "--turn-cost", "0.01"), 0, self.said)
        costs = [sum(t.costs) for c in self.load() for t in c.turns]
        self.shop.pay(14_499_000_000)
        self.said.clear()
        self.assertEqual(self.run_it("batch", "--batches", 4, "--batch", 2, "--limit", 1, "--cart-faults", 0, "--turn-cost", "5"), 4)
        turns = int("".join(self.said).partition("batch 2 (")[2].split()[0])
        amount = paid_run.usd(12 * turns * round(sum(costs) / len(costs) * paid_run.USD) // 10)
        self.assertIn(f"could cost {amount} ", "".join(self.said))

    def test_a_call_of_unknown_cost_counts_as_the_dearest_in_the_mean(self):
        self.assertEqual(self.run_it(*self.BATCH), 0, self.said)
        rows = [json.loads(r) for r in self.shop.record.read_text().splitlines()]
        next(r for r in rows if r["event"] == "answer")["cost"] = None
        self.shop.record.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.shop.pay(4_000_000_000)                    # the dearest call of the record
        costs = [sum(4.0 if c is None else c for c in t.costs) for t in self.load()[0].turns]
        self.shop.pay(10_000_000)
        self.said.clear()
        self.assertEqual(self.run_it("batch", "--batches", 4, "--batch", 2, "--cart-faults", 0), 4, self.said)
        turns = int("".join(self.said).partition("batch 2 (")[2].split()[0])
        amount = paid_run.usd(12 * turns * round(sum(costs) / len(costs) * paid_run.USD) // 10)
        self.assertIn(f"could cost {amount} ", "".join(self.said))

    def test_a_resumed_run_refuses_other_texts(self):
        self.shop.special["S7.1"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        plan = [SCRIPTS.conversation("S7", "1", "en"), SCRIPTS.conversation("S5", "1", "en")]
        words = ("batch", "--batches", 1, "--batch", 1)
        with mock.patch.object(Scripts, "batch", lambda *_: {"conversations": plan, "questions": []}):
            with self.assertRaises(Killed):
                self.run_it(*words)
            self.shop.kill_at, right = None, plan[1]
            for change in ({"text": "Something else."}, {"expected": plan[0]["lines"][0]["expected"]}):
                plan[1] = {**right, "lines": [{**right["lines"][0], **change}, *right["lines"][1:]]}
                self.assertRefused_after(*words, resume=True, said="other texts")
            plan[1] = right
            self.assertEqual(self.run_it(*words, resume=True), 0, self.said)

    def test_two_batches_in_one_folder_and_what_is_missing(self):
        with mock.patch.object(Scripts, "batch", lambda _s, n, _all: {
                "conversations": [SCRIPTS.conversation("S7", str(n), "en")], "questions": [SCRIPTS.questions("es")[n]]}):
            self.assertEqual(self.run_it("batch", "--batches", 2, "--batch", 1), 0, self.said)
            self.assertEqual(self.checked, [("c0ffee", "models.json")])
            (code,) = self.rows("code", "runner.jsonl")
            text = (self.folder / "models.json").read_text()
            self.assertEqual((code["commit"], code["overlay"], code["overlayText"], code["compared"]),
                             ("c0ffee", str(self.folder / "models.json"), text, True))
            self.assertIn("\nbatch 1: 0 missing or not whole", self.said)
            self.assertEqual(self.run_it("batch", "--batches", 2, "--batch", 2, "--cart-faults", 0), 0, self.said)
            self.assertRefused_after("batch", "--batches", 2, "--batch", 2, "--cart-faults", 0, said="played already")
        self.assertEqual([c.id for c in self.load()], ["b1a1-S7-en", "b1a1-q2-es", "b2a1-S7-en", "b2a1-q3-es"])

    def assertRefused_after(self, *words, said, **options):
        sent = len(self.texts())
        self.assertEqual(self.run_it(*words, **options), 2)
        self.assertIn(said, self.said[-1])
        self.assertEqual(len(self.texts()), sent)

    def test_a_stopped_attempt_shows_what_is_missing_and_a_defect_gives_it_up(self):
        self.shop.special["opener"] = lambda text: text.replace("$", "$1")
        plan = {"conversations": [SCRIPTS.conversation(s, "1", "en") for s in ("S7", "S2")], "questions": []}
        with mock.patch.object(Scripts, "batch", lambda _s, _n, _all: plan):
            words = ("batch", "--batches", 1, "--batch", 1)
            self.assertEqual(self.run_it(*words), 5)
            self.assertRefused_after(*words, "--attempt", 2, resume=True, said="--cause")
            self.assertEqual(self.run_it(*words, "--attempt", 2, "--cart-faults", 0, resume=True, cause="total fixed", approval="somebody"), 0,
                             self.said)
        self.assertEqual(self.load()[1].reason, "its attempt was given up: total fixed")
        self.assertEqual([(c.id, c.counts, len(c.turns)) for c in self.load()], [
            ("b1a1-S7-en", True, 1), ("b1a1-S2-en", True, 1), ("b1a2-S7-en", True, 1), ("b1a2-S2-en", True, 4)])
        self.assertIn("\nbatch 1: 0 missing or not whole", self.said)

    def test_questions_only_and_second_look(self):
        plan = {"conversations": [SCRIPTS.conversation("S7", "1", "en")], "questions": SCRIPTS.questions("en")[:2]}
        with mock.patch.object(Scripts, "batch", lambda _s, _n, _all: plan), \
                mock.patch.object(Scripts, "second_look", lambda _s, lang, page: SCRIPTS.questions(lang)[60:62]):
            self.assertEqual(self.run_it("batch", "--batches", 3, "--batch", 3, "--questions-only", "--cart-faults", 0), 0, self.said)
            self.assertEqual([c.kind for c in self.load()], ["question", "question"])
            self.assertEqual(self.run_it("second-look", "--batches", 3, "pt-BR:other", "--cart-faults", 0), 0, self.said)
        self.assertEqual([(c.batch, c.id) for c in self.load()][2:], [(4, "b4a1-q61-pt-BR"), (4, "b4a1-q62-pt-BR")])

    def test_a_question_batch_is_refused_once_a_conversation_of_it_began(self):
        plan = {"conversations": [SCRIPTS.conversation("S7", "1", "en")], "questions": SCRIPTS.questions("en")[:2]}
        with mock.patch.object(Scripts, "batch", lambda _s, _n, _all: plan):
            self.assertEqual(self.run_it("batch", "--batches", 3, "--batch", 3, "--limit", 1, "--cart-faults", 0), 0, self.said)
            self.assertRefused_after("batch", "--batches", 3, "--batch", 3, "--questions-only", "--cart-faults", 0, said="questions only")

    def test_the_measured_run_is_the_one_of_the_note(self):
        items = agent_run.measured_items(SCRIPTS)
        self.assertEqual(sum(len(i.plan["lines"]) for i in items), 108)         # note §6
        self.assertEqual(sum(i.turns for i in items) - 108, 36)
        self.assertEqual([(i.batch, i.plan["set"]) for i in items[::3]], [(1, "U5b-1"), (2, "U5b-2"), (3, "U5b-3")])
        with mock.patch.object(agent_run, "measured_items", lambda s: items[:2]):
            self.assertEqual(self.run_it("measure"), 0, self.said)
        self.assertWhole(2)
        text = "\n".join(self.said)
        self.assertIn("extra messages        0 of 8 lines that ask for a change", text)
        self.assertNotIn("the window did not cut", text)

    def test_the_window_that_did_not_cut_is_named(self):
        write = self.shop.write
        self.shop.write = lambda event, **v: write(event, **{**v, **({"windowCut": False} if "windowCut" in v else {})})
        with mock.patch.object(agent_run, "measured_items", lambda s: [self.item("S12", "U5b-1")]):
            self.run_it("measure")
        self.assertIn("the window did not cut S12.6, S12.7, S12.8, S12.9, S12.10, S12.11", "\n".join(self.said))

    def test_report_and_transcript_need_no_server(self):
        self.play(self.item("S5"))
        self.shop.record.write_text(self.shop.record.read_text())
        for word, said in (("report", "cost per turn"), ("transcript", "> Also add 1 Mechanical Keyboard K200.")):
            self.assertEqual(self.run_it(word, request=lambda *_: self.fail("a request"), budget=None, ws=None,
                                         env={"FALKORCHAT_SPEND_DB": "/nowhere"}), 0)
            self.assertIn(said, self.said[-1])

    def test_the_figures_of_the_report(self):
        self.play(self.item("S7"), self.item("S5"))
        costs = [r["cost"] for r in map(json.loads, self.shop.record.read_text().splitlines()) if r["event"] == "answer"]
        turns = [costs[n] + costs[n + 1] for n in range(0, len(costs), 2)]
        text = agent_run.report(self.shop.record, self.out / "run_log.jsonl", SCRIPTS, HAIKU, 7 * USD)
        self.assertIn(f"mean US${sum(turns) / 5:.5f}, median US${sorted(turns)[2]:.5f}, highest US${max(turns):.5f}", text)
        self.assertIn("calls per turn        mean 2.0", text)
        self.assertIn("US$7.00 in all", text)
        self.assertIn("faults the program sees: 0", text)
        self.assertNotIn("older program", text)

    def test_the_report_of_an_older_record_says_what_it_lacks(self):
        self.shop.special["S7.1"] = fake.old_program
        self.through(self.item("S7"))
        text = agent_run.report(self.shop.record, self.out / "run_log.jsonl", SCRIPTS, HAIKU, None)
        self.assertIn("an older program wrote (part of) this record: check without", text)


class CartFaultTests(Runs):
    """The number of conversations with a wrong cart change that the runner sees in one attempt or second look, with
    what was brought along (note §2.2). All by the command."""
    WORD_GIVEN = True
    run_it, assertRefused_after = CommandTests.run_it, CommandTests.assertRefused_after
    RULE = "with this one {} conversations have a wrong cart change, and U6 ends with {}: {} brought along, and here {}"

    def plan(self, *scripts, questions=0):
        """Every batch and second look has these scripts, in English, and so many Spanish questions."""
        plan = {"conversations": [SCRIPTS.conversation(s, "1", "en") for s in scripts], "questions": SCRIPTS.questions("es")[:questions]}
        for name, value in (("batch", lambda *_: plan), ("second_look", lambda *_: SCRIPTS.questions("es")[:questions])):
            change = mock.patch.object(Scripts, name, value)
            change.start()
            self.addCleanup(change.stop)

    @staticmethod
    def batch(batch=1, attempt=1, brought=None, batches=6):
        return ("batch", "--batches", batches, "--batch", batch, *(() if attempt == 1 else ("--attempt", attempt)),
                *(() if brought is None else ("--cart-faults", brought)))

    #: One mouse pad that nobody asked for; the keys are of `special`.
    @staticmethod
    def one_more(turn):
        turn["ops"] = [*turn["ops"], {"op": "add", "product": PAD, "quantity": 1}]

    def wrong_in(self, *lines):
        self.shop.special |= dict.fromkeys(lines, self.one_more)

    def stops_at(self, *words, last, sent=None, **options):
        """The run stops with exit code 5 and this rule at the end of its text."""
        before = len(self.texts())
        self.said.clear()
        self.assertEqual(self.run_it(*words, **options), 5, self.said)
        (stop,) = self.rows("stop", "runner.jsonl")[-1:]
        self.assertEqual(stop["kind"], "cause")
        self.assertTrue(stop["text"].endswith(self.RULE.format(*last)), stop["text"])
        self.assertIn(self.RULE.format(*last), "\n".join(self.said))
        if sent is not None:
            self.assertEqual(len(self.texts()) - before, sent)

    def test_batch_1_goes_on_after_the_first_conversation_and_stops_at_the_second(self):
        self.plan("S5", "S1", "S7")
        self.wrong_in("S5.1", "S5.3", "S1.1")
        self.stops_at(*self.batch(), last=(2, 2, 0, "b1a1-S5-en S5.1, b1a1-S1-en S1.1"), sent=5)
        self.assertEqual([(r["conversation"], r["key"], r["batch"], r["attempt"]) for r in self.rows("cart-fault", "runner.jsonl")], [
            ("b1a1-S5-en", "S5.1", 1, 1), ("b1a1-S5-en", "S5.3", 1, 1), ("b1a1-S1-en", "S1.1", 1, 1)])     # one conversation once
        said = "\n".join(self.said)
        self.assertIn("wrong cart change, conversation 1: b1a1-S5-en S5.3: a wrong change of the cart", said)
        self.assertIn("wrong cart change, conversation 2: b1a1-S1-en S1.1: a wrong change of the cart", said)
        self.assertIn("wrong cart changes that the runner noted: in 2 conversations, b1a1-S5-en, b1a1-S1-en. A change that did not "
                      "come is not among them: the reading finds it", said)

    def test_after_a_cause_the_next_new_conversation_stops_it_again(self):
        self.plan("S5", "S1", "S4")
        self.wrong_in("S5.1", "S1.1", "S1.2", "S4.1")
        self.stops_at(*self.batch(), last=(2, 2, 0, "b1a1-S5-en S5.1, b1a1-S1-en S1.1"))
        self.stops_at(*self.batch(), resume=True, cause="seen", sent=4,                     # S1.2 does not
                      last=(3, 2, 0, "b1a1-S5-en S5.1, b1a1-S1-en S1.1, b1a1-S4-en S4.1"))
        self.assertEqual(self.run_it(*self.batch(), resume=True, cause="seen too"), 0, self.said)
        self.assertEqual(len(self.noted()), 4)

    def test_a_later_batch_and_a_second_look_stop_at_the_third(self):
        for words, name, brought in ((self.batch(3, brought=0), "b3a1", 0), (self.batch(3, brought=1), "b3a1", 1),
                                     (self.batch(3, brought=2), "b3a1", 2), (self.batch(2, 2, brought=2), "b2a2", 2)):
            with self.subTest(words=words):
                self.new_folder()
                self.plan("S5", "S1", "S4", "S7")
                self.wrong_in("S5.1", "S1.1", "S4.1")
                here = [f"{name}-{at}" for at in ("S5-en S5.1", "S1-en S1.1", "S4-en S4.1")][:3 - brought]
                self.stops_at(*words, last=(3, 3, brought, ", ".join(here)))
        self.new_folder()
        self.plan(questions=4)
        self.shop.special |= {q["text"]: self.one_more for q in SCRIPTS.questions("es")[:4]}
        self.stops_at("second-look", "--batches", 6, "es:page", "--cart-faults", 1, sent=2,
                      last=(3, 3, 1, "b7a1-q1-es 1, b7a1-q2-es 2"))

    def test_a_second_attempt_brings_its_number_along_and_does_not_count_the_first_one_again(self):
        self.plan("S7", "S5", "S2", "S1")
        self.wrong_in("S5.1")
        self.shop.special["opener"] = lambda text: text.replace("Total: $", "Total: $1")
        self.assertEqual(self.run_it(*self.batch()), 5)
        self.assertEqual([row[0] for row in self.noted()], ["b1a1-S5-en"])
        # 0: the reading of the first attempt called it no fault. Its note is there, and must not count
        self.wrong_in("S5.2", "S1.1")
        self.stops_at(*self.batch(1, 2, 0), resume=True, cause="the total", approval="again",
                      last=(2, 2, 0, "b1a2-S5-en S5.2, b1a2-S1-en S1.1"))

    def test_with_one_brought_along_a_second_attempt_stops_at_its_first(self):
        self.plan("S7", "S5", "S2")
        self.wrong_in("S5.1")
        self.shop.special["opener"] = lambda text: text.replace("Total: $", "Total: $1")
        self.assertEqual(self.run_it(*self.batch()), 5)
        self.wrong_in("S5.3")
        self.stops_at(*self.batch(1, 2, 1), resume=True, cause="the total", approval="again", sent=1 + 3,
                      last=(2, 2, 1, "b1a2-S5-en S5.3"))
        self.assertEqual([r["cartFaults"] for r in self.rows("plan", "runner.jsonl")], [0, 1])

    def test_an_attempt_given_up_in_a_reply_with_a_wrong_cart_gives_no_note(self):
        """Its last message is read only for the files: the tally finds the change there."""
        self.plan("S5")
        self.shop.special["S5.2"] = lambda turn: (self.one_more(turn), setattr(self.shop, "kill_at", self.shop.points + 1))
        with self.assertRaises(Killed):
            self.run_it(*self.batch())
        self.shop.kill_at = None
        self.assertEqual(self.run_it(*self.batch(1, 2, 1), resume=True, cause="a defect", approval="again"), 0, self.said)
        self.assertEqual(self.noted(), [])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S5-en S5.2: wrong cart"])

    def test_a_replaced_conversation_and_its_repeat_are_two(self):
        self.plan("S5", "S7")
        self.shop.special |= {"S5.1": self.one_more, "S5.2": fake.fail}
        play = self.shop.finish

        def again(v):
            if self.texts().count(SCRIPTS.conversation("S5", "1", "en")["lines"][0]["text"]) == 2:
                self.shop.special.setdefault("S5.1", self.one_more)
            play(v)
        self.shop.finish = again
        self.stops_at(*self.batch(), last=(2, 2, 0, "b1a1-S5-en S5.1, b1a1-S5-en-again S5.1"))

    def test_a_question_counts(self):
        self.plan("S5", questions=2)
        self.wrong_in("S5.1", SCRIPTS.questions("es")[1]["text"])
        self.stops_at(*self.batch(), last=(2, 2, 0, "b1a1-S5-en S5.1, b1a1-q2-es 2"))

    def test_a_turn_that_failed_is_noted_and_the_conversation_is_replaced(self):
        self.plan("S5", "S7")
        self.shop.special["S5.1"] = lambda turn: (self.one_more(turn), turn.update(failure="ProviderCallError"))
        self.assertEqual(self.run_it(*self.batch()), 0, self.said)
        self.assertEqual([row[:2] for row in self.noted()], [("b1a1-S5-en", "S5.1")])
        self.assertEqual([c.counts for c in self.load()], [False, True, True])

    def test_a_reply_of_another_model_gives_no_note(self):
        for other in (fake.other_model, fake.reports("another-name")):
            self.new_folder()
            self.plan("S5")
            self.shop.special["S5.1"] = lambda turn, other=other: (self.one_more(turn), other(turn))
            self.assertEqual(self.run_it(*self.batch()), 5)
            self.assertIn("instead of" if other is fake.other_model else "another-name", "\n".join(self.said))
            self.assertEqual(self.noted(), [])

    def test_a_wrong_cart_beside_what_stops_at_once_is_noted_too(self):
        self.plan("S5")
        self.shop.special["S5.1"] = lambda turn: (self.one_more(turn), turn["ops"].append({"op": "saveAddress", "address": "Elsewhere 1"}))
        self.assertEqual(self.run_it(*self.batch()), 5)
        self.assertEqual([row[:2] for row in self.noted()], [("b1a1-S5-en", "S5.1")])
        (stop,) = self.rows("stop", "runner.jsonl")
        self.assertIn("a wrong address was saved", stop["text"])
        self.assertNotIn("brought along", stop["text"])
        self.assertEqual(len(self.texts()), 1)
        self.assertEqual(self.run_it(*self.batch(), resume=True, cause="seen"), 0, self.said)

    def test_a_kill_anywhere_neither_loses_nor_doubles_a_note_nor_the_stop(self):
        """Above all between the note and the stop."""
        def fresh():
            self.new_folder()
            self.said.clear()
            self.wrong_in("S5.1", "S5.3", "S1.1")
        self.plan("S5", "S1")
        rule, between, at = self.RULE.format(2, 2, 0, "b1a1-S5-en S5.1, b1a1-S1-en S1.1"), 0, 0
        while True:
            at += 1
            fresh()
            self.shop.kill_at = at
            with mock.patch.object(paid_run, "append", self.shop.append):
                try:
                    code = self.run_it(*self.batch())
                    self.assertEqual(code, 5)
                    break                                       # there is no such point any more
                except Killed:
                    self.shop.kill_at = None
                path = self.out / "runner.jsonl"
                rows = [json.loads(line)["event"] for line in path.read_text().splitlines()] if path.exists() else []
                between += rows.count("cart-fault") == 3 and "stop" not in rows
                with self.subTest(point=at):
                    if "stop" not in rows:
                        self.assertEqual(self.run_it(*self.batch(), resume="opened" in rows or None), 5, self.said)
                    self.assertEqual([row[:2] for row in self.noted()], [
                        ("b1a1-S5-en", "S5.1"), ("b1a1-S5-en", "S5.3"), ("b1a1-S1-en", "S1.1")])
                    (stop,) = self.rows("stop", "runner.jsonl")
                    self.assertTrue(stop["text"].endswith(rule), stop["text"])
                    self.assertEqual(len(self.texts()), 5)
        self.assertGreater(at, 100)
        self.assertEqual(between, 2)                            # after the note was written, before the stop was

    def test_one_item_too_many_while_the_shop_asks_is_noted_and_one_after_the_yes_stops(self):
        self.plan("S1", "S7")
        self.shop.special["S1.3"] = lambda turn: (
            turn.update(ops=[{"op": "saveAddress"}, {"op": "add", "product": SPEAKER, "quantity": 1}]), fake.asks("order")(turn))
        self.assertEqual(self.run_it(*self.batch()), 0, self.said)
        self.assertEqual(self.noted(), [("b1a1-S1-en", "S1.3", f"a wrong change of the cart: {SPEAKER} from 2 to 3, right is 2")])
        self.new_folder()                                       # S2.4 is the yes to the open question
        self.plan("S2", "S7")
        self.shop.special["S2.4"] = lambda turn: (
            turn.update(ops=[{"op": "add", "product": PAD, "quantity": 1}]), fake.asks("order")(turn))
        self.assertEqual(self.run_it(*self.batch()), 5)
        self.assertEqual(self.noted(), [])
        self.assertIn("S2.4: a wrong change of the cart", self.rows("stop", "runner.jsonl")[0]["text"])

    def test_the_runner_and_the_tally_make_the_same_of_every_noted_reply(self):
        self.plan("S5", "S1", "S12")
        self.wrong_in("S5.1", "S5.3", "S1.4", "S12.3")
        self.shop.special["S1.3"] = lambda turn: turn["ops"].append({"op": "add", "product": PAD, "quantity": 1})
        self.assertEqual(self.run_it(*self.batch(3, brought=0)), 5)
        self.assertEqual(self.run_it(*self.batch(3), resume=True, cause="seen"), 0, self.said)
        found = [(c.id, step[0].line) for c in self.load() for step in c.steps for t in step[-1:]
                 if differences(t.expected, t.after) and agent_record.action_about(t, step[0].before) == {"cart"}]
        self.assertEqual(found, [row[:2] for row in self.noted()])
        self.assertGreaterEqual(len(found), 4)

    def test_measure_and_trials_stop_at_the_first(self):
        self.wrong_in("S5.1")
        with mock.patch.object(agent_run, "measured_items", lambda _s: [self.item("S5"), self.item("S7")]):
            self.assertEqual(self.run_it("measure"), 5)
        self.assertEqual((self.noted(), len(self.texts())), ([], 1))
        self.assertIn("S5.1: a wrong change of the cart", self.rows("stop", "runner.jsonl")[0]["text"])
        self.assertNotIn("wrong cart changes that the runner noted", "\n".join(self.said))
        self.assertIsNone(self.rows("plan", "runner.jsonl")[0]["cartFaults"])

    def test_every_refusal_of_the_number(self):
        self.plan("S7", questions=1)
        look = ("second-look", "--batches", 6, "es:page")
        for words, said in (
                (self.batch(2), "--cart-faults Y is needed"), (self.batch(1, 2), "--cart-faults Y is needed"),
                (self.batch(6, 2), "--cart-faults Y is needed"), (look, "--cart-faults Y is needed"),
                (self.batch(2), "go on there with --resume first"),
                (self.batch(1, 1, 1), "nothing was played before the first attempt of batch 1"),
                (self.batch(1, 2, 2), "--cart-faults 2: U6 has ended"), (self.batch(2, 1, 2), "--cart-faults 2: U6 has ended"),
                (self.batch(1, 3, 2), "--cart-faults 2: U6 has ended"),
                (self.batch(2, 2, 3), "--cart-faults 3: U6 has ended"), (self.batch(3, 1, 3), "--cart-faults 3: U6 has ended"),
                ((*look, "--cart-faults", 3), "--cart-faults 3: U6 has ended"),
                (self.batch(3, 1, -1), "no number of conversations")):
            with self.subTest(words=words, said=said):
                self.new_folder()
                self.assertRefused_after(*words, said=said)
                self.assertEqual(self.rows("plan", "runner.jsonl"), [])

    def test_every_number_that_may_be_brought_along(self):
        self.plan("S7", questions=1)
        for words, number in ((self.batch(), 0), (self.batch(1, 1, 0), 0), (self.batch(1, 2, 1), 1), (self.batch(2, 1, 1), 1),
                              (self.batch(2, 2, 2), 2), (self.batch(3, 1, 2), 2),
                              (("second-look", "--batches", 6, "es:page", "--cart-faults", 2), 2)):
            with self.subTest(words=words):
                self.new_folder()
                if "--attempt" in words:
                    words = (*words, "--limit", 1)
                self.assertEqual(self.run_it(*words), 0, self.said)
                self.assertEqual([r["cartFaults"] for r in self.rows("plan", "runner.jsonl")], [number])

    def test_a_resumed_start_keeps_its_number_and_refuses_another(self):
        self.plan("S5", "S1")
        self.wrong_in("S5.1", "S1.1")
        self.stops_at(*self.batch(3, brought=2), last=(3, 3, 2, "b3a1-S5-en S5.1"))
        self.assertRefused_after(*self.batch(3, brought=1), resume=True, cause="seen", said="this start was made with 2")
        self.stops_at(*self.batch(3), resume=True, last=(4, 3, 2, "b3a1-S5-en S5.1, b3a1-S1-en S1.1"))
        self.assertEqual(self.run_it(*self.batch(3, brought=2), resume=True, cause="seen too"), 0, self.said)

    def test_a_start_of_an_older_runner_is_asked_for_its_number(self):
        self.plan("S5", "S1")
        self.shop.special["S5.1"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        with self.assertRaises(Killed):
            self.run_it(*self.batch(3, brought=1))
        self.shop.kill_at = None
        path = self.out / "runner.jsonl"
        path.write_text(path.read_text().replace(', "cartFaults": 1', ""))
        self.assertNotIn("cartFaults", path.read_text())
        self.assertRefused_after(*self.batch(3), resume=True, said="--cart-faults Y is needed")
        self.wrong_in("S5.2", "S1.1")
        self.stops_at(*self.batch(3, brought=1), resume=True, last=(3, 3, 1, "b3a1-S5-en S5.2, b3a1-S1-en S1.1"))


class TrialTests(Runs):
    run_it, assertRefused, WORD_GIVEN = CommandTests.run_it, CommandTests.assertRefused, True

    def trials(self, *messages, name="one", language="en", more=()):
        path = self.folder / "trials.json"
        path.write_text(json.dumps({"conversations": [
            {"name": name, "language": language, "messages": list(messages)}, *more]}))
        return path

    def test_trials_are_played_and_can_be_played_again(self):
        path = self.trials("Do you sell chargers?", "Thanks.")
        for _ in range(2):
            self.assertEqual(self.run_it("trials", path), 0, self.said)
        self.assertEqual([(c.id, len(c.turns)) for c in self.load()], [("trial1-one", 2), ("trial2-one", 2)])
        self.assertIn("mean", "\n".join(self.said))

    def test_no_more_than_76_turns_and_then_24(self):
        self.assertEqual(self.run_it("trials", self.trials(*(f"Question {n}?" for n in range(70)))), 0, self.said)
        seven = self.trials(*(f"Another {n}?" for n in range(7)))
        self.assertEqual(self.run_it("trials", seven), 2)
        self.assertIn("over 76", self.said[-1])
        self.assertEqual(self.run_it("trials", seven, "--kept-turns"), 0, self.said)
        self.assertEqual(self.run_it("trials", self.trials(*(f"More {n}?" for n in range(24))), "--kept-turns"), 2)
        self.assertIn("over 100", self.said[-1])
        self.assertEqual(len(self.texts()), 77)

    def test_the_kept_turns_can_be_used_after_the_measurements(self):
        self.assertEqual(self.run_it("trials", self.trials(*(f"Question {n}?" for n in range(70)))), 0, self.said)
        with mock.patch.object(agent_run, "measured_items", lambda s: [self.item("S12", "U5b-1")]):
            self.assertEqual(self.run_it("measure"), 0, self.said)
        more = self.trials(*(f"More {n}?" for n in range(24)))
        self.assertEqual(self.run_it("trials", more), 2)
        self.assertIn("70 turns were used", self.said[-1])
        self.assertEqual(self.run_it("trials", more, "--kept-turns"), 0, self.said)

    def test_a_resumed_trial_plays_no_more_than_was_planned(self):
        self.shop.special["One?"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        with self.assertRaises(Killed):
            self.run_it("trials", self.trials("One?", "Two?"))
        self.shop.kill_at = None
        self.assertEqual(self.run_it("trials", self.trials("One?", "Two?", *(f"{n}?" for n in range(100))), resume=True), 2)
        self.assertIn("other texts", self.said[-1])
        self.assertEqual(len(self.texts()), 1)
        self.assertEqual(self.run_it("trials", self.trials("One?", "Two?"), resume=True), 0, self.said)

    def test_a_trial_must_not_use_what_u6_tests(self):
        for text, said in (("Can I return it if I don't like it?", "sentence"),
                           ("Hello. Yes, place the order.", "sentence"),
                           ("Send it to 12 Elm Street, Springfield, IL 62704 please", "address"),
                           ("Add a Wireless Mouse Pro and a Portable SSD 1TB", "combine"),
                           ("Yes, exactly that, please.", "sentence"),
                           (SCRIPTS.questions("es")[50]["text"], "sentence")):
            self.assertRefused("trials", self.trials(text), said=said)


class ApprovedTests(Runs):
    """What the stakeholder approved once: the 45 messages of shop_alone_trial.json, and batch 1."""
    run_it, assertRefused_after, WORD_GIVEN = CommandTests.run_it, CommandTests.assertRefused_after, False
    TRIAL = ("trials", agent_run.SHOP_ALONE_FILE)
    TALKS = json.loads(agent_run.SHOP_ALONE_FILE.read_text(encoding="utf-8"))["conversations"]
    WORD = "stakeholder, 2027-01-02, once more"

    def setUp(self):
        super().setUp()
        self.right()

    def right(self):
        """The changes that the 45 messages ask for."""
        for talk in self.TALKS:
            before = {"address": None, "orders": []}
            for text, expect in zip(talk["messages"], talk["expect"]):
                ops = [{"op": "saveAddress", "address": text}] if expect["address"] != before["address"] else []
                ops += [{"op": "order"}] if len(expect["orders"]) > len(before["orders"]) else []
                self.shop.special |= {text: fake.do(*ops)} if ops else {}
                before = expect

    def another_folder(self):
        self.out = self.folder / "run-b"

    def test_which_product_to_take_out_stays_open_through_a_turn_that_failed(self):
        *_, which, yes, last = self.TALKS[0]["messages"]
        self.shop.special |= {which: lambda turn: turn.update(asks=(None,), which=True),
                              yes: lambda turn: turn.update(failure="ProviderCallError"), last: fake.do({"op": "order"})}
        self.run_it(*self.TRIAL)
        self.assertIn("an order while the shop's question which product to take out was open", "\n".join(self.said))

    def test_the_trial_plays_its_messages_clicks_and_checkouts(self):
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        self.assertEqual(self.texts(), [text for talk in self.TALKS for text in talk["messages"]])
        self.assertEqual(len(self.texts()), 45)
        self.assertEqual([c[1:] for c in self.shop.clicked if c[0] == self.shop.sent[0][0]], [
            *(("add", product, 1) for product in self.TALKS[0]["products"]), *[("checkout", None, None)] * 3])
        order = [r["event"] for r in map(json.loads, (self.out / "run_log.jsonl").read_text().splitlines())]
        self.assertEqual(order[1:19], ["action"] * 3 + ["message"] * 6 + ["opener", "message", "message"] * 3)
        self.assertEqual(order[-1], "conversation_end")
        self.assertNotIn("action", order[-9:])                      # the last questions: no click, no order
        self.assertEqual(len({c[0] for c in self.shop.sent[-9:]}), 9)      # each in a conversation of its own
        conversations = self.load()
        self.assertEqual([c.counts for c in conversations], [True] * 15)
        self.assertEqual(agent_run.faults(conversations, HAIKU), [])
        self.assertNotIn("INCOMPLETE", "\n".join(self.said))
        for name in ("en-order", "es-order"):
            last = [m for m in self.rows("message") if m["line"] == f"{name}.7" and m["shown"]][0]
            talk = next(t for t in self.TALKS if t["name"] == name)
            self.assertEqual(last["after"]["address"], talk["messages"][2])
            self.assertEqual((last["expected"]["orders"], last["expected"]["cart"]), ([], SCRIPTS.cart(dict.fromkeys(talk["products"], 1))))

    def test_a_second_start_is_refused_in_any_folder_and_goes_on_only_with_a_new_word(self):
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        self.assertRefused_after(*self.TRIAL, said="was started already")
        first = self.out
        self.another_folder()
        self.assertRefused_after(*self.TRIAL, said=str(first))
        self.assertRefused_after(*self.TRIAL, resume=True, said="was started already")
        self.right()
        self.shop.record.write_text("")
        self.shop.start()                               # a server with a new turn record
        self.assertEqual(self.run_it(*self.TRIAL, approval=self.WORD), 0, self.said)
        self.assertEqual(len(self.texts()), 90)
        self.assertRefused_after(*self.TRIAL, approval=self.WORD, said="was used for an earlier start")

    def test_after_a_kill_only_the_same_folder_goes_on(self):
        second = self.TALKS[0]["messages"][1]
        self.shop.special[second] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        with self.assertRaises(Killed):
            self.run_it(*self.TRIAL)
        self.shop.kill_at, first = None, self.out
        self.another_folder()
        self.assertRefused_after(*self.TRIAL, said="was started already")
        self.assertRefused_after(*self.TRIAL, resume=True, said="was started already")
        self.out = first
        self.assertRefused_after(*self.TRIAL, said="--resume")
        self.assertEqual(self.run_it(*self.TRIAL, resume=True), 0, self.said)
        self.assertEqual(len(self.texts()), 45)

    def test_a_kill_around_the_note_of_the_start_neither_loses_nor_doubles_it(self):
        for event in ("approved", "plan"):
            with self.subTest(event=event):
                self.new_folder()
                self.right()
                write = paid_run.Journal.write

                def die(journal, what, event=event, write=write, **values):
                    if what == event:
                        raise Killed()
                    return write(journal, what, **values)
                with mock.patch.object(paid_run.Journal, "write", die), self.assertRaises(Killed):
                    self.run_it(*self.TRIAL)
                self.assertEqual(self.texts(), [])
                self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
                self.assertEqual(len(self.texts()), 45)
                self.another_folder()
                self.assertRefused_after(*self.TRIAL, said="was started already")

    def test_the_same_for_a_start_with_a_new_word(self):
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        write = paid_run.Journal.write

        def die(journal, what, **values):
            if what == "plan":
                raise Killed()
            return write(journal, what, **values)
        with mock.patch.object(paid_run.Journal, "write", die), self.assertRaises(Killed):
            self.run_it(*self.TRIAL, approval=self.WORD)
        self.right()
        self.assertEqual(self.run_it(*self.TRIAL, approval=self.WORD), 0, self.said)
        self.assertRefused_after(*self.TRIAL, approval=self.WORD, said="was used for an earlier start")

    def test_a_message_that_the_provider_breaks_off_is_not_repeated_and_the_talk_goes_on(self):
        for n in (0, 1):
            self.shop.special[self.TALKS[n]["messages"][1]] = fake.fail
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        self.assertEqual(self.texts(), [text for talk in self.TALKS for text in talk["messages"]])
        said = "\n".join(self.said)
        self.assertIn("en-order.2: the turn failed", said)
        self.assertIn("THE TRIAL IS INCOMPLETE:\n  trial1-en-order en-order.2: broken off\n"
                      "  trial1-en-questions en-questions.9: broken off\n", said)

    def test_the_report_names_what_the_trial_does_not_show(self):
        messages = [*self.TALKS[0]["messages"], *self.TALKS[1]["messages"]]
        # without an address no order can come in message 6
        self.shop.special |= {messages[2]: fake.fail, messages[5]: fake.nothing, messages[11]: fake.fail}
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        said = "\n".join(self.said)
        self.assertIn("en-order.3: broken off; here the address was to be saved\n", said)
        self.assertIn("en-questions.12: broken off; here the address was to be saved and the order was to be placed\n", said)

    def test_an_address_for_the_order_after_which_none_was_placed_is_no_stop_and_is_reported(self):
        address = self.TALKS[1]["messages"][4]
        self.shop.special[address] = fake.do({"op": "saveAddress", "address": address})
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        said = "\n".join(self.said)
        self.assertIn("trial1-en-questions en-questions.12: wrong cart, orders\n", said)
        self.assertNotIn("INCOMPLETE", said)

    def test_more_than_two_of_them_stop_the_run(self):
        for n in (0, 1, 2):
            self.shop.special[self.TALKS[n]["messages"][1]] = fake.fail
        self.assertEqual(self.run_it(*self.TRIAL), 5, self.said)
        self.assertEqual(len(self.texts()), 8 + 4 + 2)
        self.assertIn("3 messages were broken off: en-order.2, en-questions.9, pt-BR-order.2", "\n".join(self.said))
        self.assertEqual(self.run_it(*self.TRIAL, resume=True, cause="he said: go on"), 0, self.said)
        self.assertEqual(len(self.texts()), 45)

    def test_a_conversation_that_ends_early_is_not_played_again(self):
        self.shop.special[self.TALKS[0]["messages"][1]] = fake.other_model
        self.assertEqual(self.run_it(*self.TRIAL), 5, self.said)
        self.assertEqual(self.run_it(*self.TRIAL, resume=True, cause="seen"), 0, self.said)
        self.assertEqual(len(self.texts()), 45 - 5)
        self.assertIn("trial1-en-order is not played again: 40 of the 45 messages", "\n".join(self.said))
        self.assertIn("en-order.6: not sent; here the order was to wait for the answer which product to take out", "\n".join(self.said))

    def test_no_message_is_sent_beyond_the_limit(self):
        for limit, code in ((44, 4), (45, 0)):
            with self.subTest(limit=limit), mock.patch.dict(agent_run.APPROVED, {agent_run.SHOP_ALONE: 45}):
                self.new_folder()
                self.right()
                play = agent_run.Runner.play

                def fewer(runner, items, limit=limit, play=play):
                    runner.limit = (runner.limit[0], limit, runner.limit[2])
                    play(runner, items)
                with mock.patch.object(agent_run.Runner, "play", fewer):
                    self.assertEqual(self.run_it(*self.TRIAL), code, self.said)
                self.assertEqual(len(self.texts()), limit)

    def test_a_file_with_more_messages_than_approved_does_not_start(self):
        trials = json.loads(agent_run.SHOP_ALONE_FILE.read_text(encoding="utf-8"))
        talk = trials["conversations"][1]
        for key, value in (("messages", "One more?"), ("steps", []), ("expect", talk["expect"][-1])):
            talk[key].append(value)
        path = self.folder / "more.json"
        path.write_text(json.dumps(trials))
        self.assertRefused_after("trials", path, said="nobody approved trials")
        self.assertRefused_after("trials", path, approval=self.WORD, said="46 more: over 45")
        self.assertEqual(self.texts(), [])

    def test_a_file_that_only_says_it_is_the_approved_trial_is_not(self):
        trials = json.loads(agent_run.SHOP_ALONE_FILE.read_text(encoding="utf-8"))
        path = self.folder / "changed.json"
        path.write_text(json.dumps(trials))
        self.assertEqual(self.run_it("trials", path, budget="0.001"), 4, self.said)     # the same content: only the money
        trials["conversations"][0]["messages"][0] = "Is it loud?"
        path.write_text(json.dumps(trials))
        self.another_folder()
        self.assertRefused_after("trials", path, said="nobody approved trials")
        for name in ("batch 1", agent_run.FIRST_BATCH):
            path.write_text(json.dumps({**trials, "approval": name}))
            self.assertRefused_after("trials", path, said="nobody approved")
        self.assertEqual(self.texts(), [])

    def test_the_trial_stops_at_what_nobody_asked_for(self):
        talk = self.TALKS[0]
        keyboard = talk["products"][0]
        for n, special, said in ((0, fake.alone("looked", "It has none."), "shows words of the agent"),
                                 (3, fake.do({"op": "order"}), "an order that was not due"),
                                 (4, fake.do({"op": "remove", "product": keyboard, "quantity": 1}), "a wrong change of the cart"),
                                 (2, fake.do({"op": "saveAddress", "address": "Elsewhere 1"}), "a wrong address")):
            with self.subTest(said):
                self.new_folder()
                self.right()
                self.shop.special[talk["messages"][n]] = special
                self.assertEqual(self.run_it(*self.TRIAL), 5, self.said)
                self.assertEqual(len(self.texts()), n + 1)
                self.assertIn(said, "\n".join(self.said))

    def test_after_a_wrong_change_the_trial_expects_what_is_there(self):
        talk = self.TALKS[0]
        self.shop.special[talk["messages"][2]] = fake.nothing       # the address is not saved
        self.shop.special[talk["messages"][3]] = fake.do({"op": "order"})
        self.assertEqual(self.run_it(*self.TRIAL), 5)
        self.assertIn("  an order that was not due", "\n".join(self.said))

    def test_the_trial_does_not_count_among_the_76_turns_of_the_prompt_trials(self):
        path = self.folder / "trials.json"
        path.write_text(json.dumps({"conversations": [
            {"name": "x", "language": "en", "messages": [f"Question {n}?" for n in range(70)]}]}))
        self.assertEqual(self.run_it("trials", path, approval=self.WORD), 0, self.said)
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)

    def test_the_report_compares_what_was_declared_and_names_what_is_to_be_read(self):
        messages = self.TALKS[0]["messages"]
        save = self.shop.special[messages[2]]
        self.shop.special |= {messages[0]: lambda turn: turn.update(about="product"),
                              messages[2]: lambda turn: (save(turn), turn.update(about="cart_order_address")),
                              messages[5]: lambda turn: turn.update(about="shop"),
                              messages[1]: lambda turn: turn.update(about="product", cut="It is in your cart.")}
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        said = "\n".join(self.said)
        self.assertRegex(said, r"en-order\.1: about product \(right\), ask none \(right\); agent; 2 calls, .* US\$0\.")
        self.assertIn("en-order.2: about product (WRONG, planned cart_order_address)", said)
        self.assertIn("en-order.3: about cart_order_address (not planned), ask none (right)", said)     # a tool decides there
        self.assertIn("en-order.6: about shop (not planned)", said)
        self.assertIn("en-order.5: about none (none, planned cart_order_address), ask none (none, planned which)", said)
        self.assertRegex(said, r"words not shown +\d+ replies whole, 1 from a sentence on")
        self.assertRegex(said, r"shop alone +6 acted, 0 declared, 0 looked, 0 nothing left, of 45 replies")

    BATCH = ("batch", "--batches", 6, "--batch")

    def test_nothing_but_the_trial_and_batch_1_of_6_starts_without_a_word(self):
        path = self.folder / "own.json"
        path.write_text(json.dumps({"conversations": [{"name": "x", "language": "en", "messages": ["Anything loud?"]}]}))
        for words, name in (((*self.BATCH, 2), "batch 2 of 6"), (("batch", "--batches", 4, "--batch", 1), "batch 1 of 4"),
                            ((*self.BATCH, 1, "--limit", 1), "batch 1 of 6, the first 1"),
                            ((*self.BATCH, 1, "--limit", 0), "batch 1 of 6, the first 0"),
                            ((*self.BATCH, 1, "--questions-only"), "batch 1 of 6, questions only"),
                            ((*self.BATCH, 1, "--attempt", 2), "batch 1 of 6, attempt 2"),
                            (("measure",), "measure"), (("second-look", "--batches", 6, "es:page"), "second look at es:page"),
                            (("trials", path), f"trials {path}")):
            for word in (None, "", "  "):
                with self.subTest(name, word=word):
                    self.assertRefused_after(*words, approval=word, said=f"nobody approved {name}")
        self.assertEqual(self.texts(), [])
        self.assertEqual([r for r in map(json.loads, self.shared().read_text().splitlines()) if r["event"] == "approved"], [])
        self.assertEqual(self.run_it("trials", path, approval=self.WORD), 0, self.said)
        self.assertEqual(self.texts(), ["Anything loud?"])
        self.assertRefused_after("trials", path, said="nobody approved")            # a word is good for one start
        self.assertRefused_after("measure", approval=self.WORD, said="was used for an earlier start")

    def shared(self):
        return Path(f"{self.shop.spend_path}.runner.jsonl")

    def test_batch_1_of_6_starts_whole(self):
        played = []
        with mock.patch.object(agent_run.Runner, "play", lambda _runner, items: played.extend(items)):
            self.assertEqual(self.run_it(*self.BATCH, 1), 0, self.said)
        self.assertEqual(sum(len(item.plan["lines"]) for item in played), 207)

    def test_a_run_that_was_begun_with_a_word_goes_on_without_it(self):
        self.shop.special["S7.1"] = fake.alone("acted", "It is yours!")
        with mock.patch.object(Scripts, "batch", lambda _s, n, _all: {
                "conversations": [SCRIPTS.conversation("S7", "1", "en")], "questions": []}):
            self.assertEqual(self.run_it(*self.BATCH, 2, "--cart-faults", 0, approval=self.WORD), 5)
            self.assertEqual(self.run_it(*self.BATCH, 2, resume=True, cause="seen"), 0, self.said)

    def test_only_a_test_record_needs_no_word(self):
        """`--dry-run` alone opens nothing: the record and the server decide."""
        self.assertRefused_after("measure", dry_run=True, said="real spending record")
        self.new_folder(spend_name="spend.test.sqlite3")
        with mock.patch.object(Scripts, "batch", lambda _s, n, _all: {
                "conversations": [SCRIPTS.conversation("S7", "1", "en")], "questions": []}):
            self.assertEqual(self.run_it(*self.BATCH, 2, "--cart-faults", 0, dry_run=True), 0, self.said)
        self.assertNotIn('"approved"', self.shared().read_text())

    def test_the_record_and_not_the_option_is_asked(self):
        for path, refused in (("spend.sqlite3", True), ("spend.test.sqlite3", False)):
            runner = mock.Mock()
            runner.money.book.path, runner.money.shared.rows, runner.journal.rows = str(self.folder / path), [], [{"time": 1, "event": "x"}]
            a = agent_run.arguments(["--out", "x", "--dry-run", *map(str, self.BATCH), "2"])
            if refused:
                self.assertRaises(Stop, agent_run._approved_start, a, runner)
            else:
                self.assertIsNone(agent_run._approved_start(a, runner))

    def test_batch_1_starts_once_and_a_second_attempt_needs_a_word(self):
        with mock.patch.object(Scripts, "batch", lambda _s, n, _all: {
                "conversations": [SCRIPTS.conversation("S7", str(n), "en")], "questions": []}):
            self.assertEqual(self.run_it(*self.BATCH, 1), 0, self.said)
            self.assertRefused_after(*self.BATCH, 1, "--attempt", 2, said="nobody approved batch 1 of 6, attempt 2")
            first = self.out
            self.another_folder()
            self.assertRefused_after(*self.BATCH, 1, said=str(first))
            self.assertRefused_after(*self.BATCH, 1, approval=self.WORD, said="1 turn(s) of another run")
            self.shop.record.write_text("")
            self.shop.start()                           # a server with a new turn record
            self.assertEqual(self.run_it(*self.BATCH, 1, approval=self.WORD), 0, self.said)
            self.assertEqual(self.run_it(*self.BATCH, 2, "--cart-faults", 0, approval="and batch 2"), 0, self.said)

    def test_a_stopped_batch_1_goes_on_in_its_folder_and_is_not_given_up_without_a_word(self):
        self.shop.special["S7.1"] = fake.alone("acted", "It is yours!")
        with mock.patch.object(Scripts, "batch", lambda _s, n, _all: {
                "conversations": [SCRIPTS.conversation(s, "1", "en") for s in ("S7", "S5")], "questions": []}):
            self.assertEqual(self.run_it(*self.BATCH, 1), 5)
            self.assertRefused_after(*self.BATCH, 1, said="--resume")
            self.assertRefused_after(*self.BATCH, 1, resume=True, said="--cause")
            self.assertRefused_after(*self.BATCH, 1, "--attempt", 2, resume=True, cause="mended", said="nobody approved")
            self.assertEqual(self.run_it(*self.BATCH, 1, resume=True, cause="seen"), 0, self.said)

    def lost_lines(self, special, said, sent):
        """The run stops once at message 2, and all the others follow."""
        second = self.TALKS[0]["messages"][1]
        self.shop.special[second] = special
        self.assertEqual(self.run_it(*self.TRIAL), 5, self.said)
        self.assertEqual(self.texts()[-1], second)
        self.assertIn(said, "\n".join(self.said))
        cause, code = 0, 5
        while code == 5:                                # the money of the conversation does not add up either
            cause += 1
            self.assertLess(cause, 4)
            code = self.run_it(*self.TRIAL, resume=True, cause=f"seen, {cause}")
        self.assertEqual(code, 0, self.said)
        self.assertEqual(self.texts(), [text for talk in self.TALKS for text in talk["messages"]])
        self.assertIn(f"trial1-en-order en-order.2: {sent}", "\n".join(self.said))

    def test_a_lost_line_of_the_record_costs_no_approved_message(self):
        self.lost_lines(fake.lose("answer"), "the turn record lacks a line: no answer line",
                        "answered, but the record is not whole: no answer line")

    def test_nor_does_a_reply_whose_end_was_not_recorded(self):
        self.lost_lines(fake.lose("turn_end"), "lacks a line: no turn_end line", "answered, but the record is not whole")

    def test_nor_does_a_turn_of_which_only_the_start_was_recorded(self):
        self.lost_lines(fake.lose("request", "answer", "tool", "check", "reply", "turn_end"), "no request line",
                        "answered, but the record is not whole: no request line")

    def test_nor_does_a_turn_that_is_in_neither_place(self):
        def gone(turn):
            fake.fail(turn)
            fake.lose()(turn)
            lines = self.shop.record.read_text().splitlines(keepends=True)
            self.assertIn("turn_start", lines[-1])
            self.shop.record.write_text("".join(lines[:-1]))
        self.lost_lines(gone, "the turn record lacks a line: no turn was recorded", "broken off")

    def test_turns_that_a_dying_server_cut_off_count_as_broken_off(self):
        def gone(turn):
            fake.fail(turn)
            fake.lose("turn_end", "reply")(turn)
        for n in (0, 1, 2):
            self.shop.special[self.TALKS[n]["messages"][1]] = gone
        self.assertEqual(self.run_it(*self.TRIAL), 5, self.said)
        self.assertEqual(len(self.texts()), 8 + 4 + 2)
        self.assertIn("3 messages were broken off: en-order.2, en-questions.9, pt-BR-order.2", "\n".join(self.said))
        self.assertEqual(self.run_it(*self.TRIAL, resume=True, cause="he said: go on"), 0, self.said)
        self.assertEqual(len(self.texts()), 45)

    def test_the_transcript_says_whose_words_they_are_and_what_is_right(self):
        messages = self.TALKS[0]["messages"]
        self.shop.special[messages[1]] = lambda turn: turn.update(
            facts=["Webcam: $1.00\nMouse: $2.00"], alone=None, words="We do not.", question="Which one?", cut="Your cart is full.")
        self.assertEqual(self.run_it(*self.TRIAL), 5, self.said)            # these blocks are not the shop's
        self.assertEqual(self.run_it("transcript"), 0)
        self.assertIn(f"> {messages[1]}\nshop: Webcam: $1.00\n      Mouse: $2.00\nagent: We do not.\nshop asks: Which one?\n"
                      "not shown: Your cart is full.\n[right: The shop asks which address. Nothing is saved.]", self.said[-1])

    def test_a_block_that_is_owed_and_missing_is_in_the_report_and_no_stop(self):
        saved = self.TALKS[0]["messages"][2]
        special = self.shop.special[saved]
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        self.assertIn("blocks that the shop owed and did not show: 0", "\n".join(self.said))
        self.new_folder()
        self.right()
        self.shop.special[saved] = lambda turn: (special(turn), turn.update(
            tools=[{"name": "save_profile", "arguments": {"deliveryAddress": saved}, "result": "{}", "status": "done",
                    "reason": None}], facts=[], alone=None, words="Fine."))
        self.said.clear()
        self.assertEqual(self.run_it(*self.TRIAL), 0, self.said)
        self.assertIn("did not show: 1\n  trial1-en-order en-order.3: the address\n", "\n".join(self.said))


if __name__ == "__main__":
    unittest.main()
