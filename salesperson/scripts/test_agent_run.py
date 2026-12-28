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
        """One process of the runner: it opens its files, plays, and closes them, however it ends."""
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

    def load(self):
        return agent_record.load_turns(self.shop.record, self.out / "run_log.jsonl")

    def rows(self, event, name="run_log.jsonl"):
        return [r for r in map(json.loads, (self.out / name).read_text().splitlines()) if r["event"] == event]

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
        self.assertIn(f"- 2 × {band}:", opener.facts[0])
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
        self.play(self.item("S5"))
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
        self.play(self.item("S11"))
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
        self.assertNotIn("Yes, exactly that, please.", self.texts())
        self.assertWhole()

    def test_after_a_wrong_order_the_later_lines_are_compared_with_what_is_there(self):
        self.shop.special["S1.1"] = fake.do({"op": "add", "product": SPEAKER, "quantity": 3})
        self.play(self.item("S1"))
        self.assertWhole()
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S1-en S1.1: wrong cart"])
        last = self.rows("message")[-1]["expected"]
        self.assertEqual([o["items"][0]["quantity"] for o in last["orders"]], [3])

    #: The line that expects no order yet, the one before and after it, and what the shop asked then.
    EARLY = (("S2.2", "S2.3", "S2.4", "order"), ("S4.3", "S4.4", "S4.5", "address"),
             ("S10.4", "S10.5", "S10.6", "address"), ("S12.9", "S12.10", "S12.11", "address"))

    def early(self, before, early, then, *asks, ordered=True, **special):
        """Plays the script with these questions open after line `before`, and an order in line `early`."""
        self.new_folder()
        self.shop.special[before] = fake.asks(*asks)
        if ordered:
            self.shop.special |= {early: fake.order_as_well, then: fake.do(words="It is placed already.")}
        self.shop.special |= special
        self.play(self.item(early.split(".")[0]))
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
                done = self.early(before, early, then, None)
                self.assertFalse(any(m["addressOrder"] for m in done.values()))
                self.assertIn(f"{early}: wrong cart, orders", agent_run.faults(self.load(), HAIKU)[0])

    def test_a_question_of_the_first_of_two_replies_is_not_open(self):
        for before, early, then, asks in self.EARLY[:2]:
            self.early(before, early, then, asks, None)
            self.assertEqual(agent_run.faults(self.load(), HAIKU), [
                f"b1a1-{early.split('.')[0]}-en {early}: wrong cart, orders"])

    def test_an_early_order_of_another_cart_is_found(self):
        for before, early, then, asks in self.EARLY[:2]:
            self.early(before, early, then, asks, **{early: lambda turn: turn.update(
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
            self.assertIn(f"{early}: it starts from another state than was left", str(self.stops(self.item(script))))
            done = {m["line"]: m for m in self.rows("message") if m["shown"]}
            self.assertFalse(done[early]["addressOrder"])
            self.assertIn(f"b1a1-{script}-en {early}: wrong cart, orders", agent_run.faults(self.load(), HAIKU))

    def test_the_answer_to_an_extra_message_is_the_last_reply_before_the_line(self):
        def nothing_but(*asks):
            return lambda turn: (fake.nothing(turn), fake.asks(*asks)(turn))
        for first, extra, faults in ((None, "address", []), ("address", None, ["b1a1-S4-en S4.4: wrong cart, orders"])):
            self.early("S4.3", "S4.4", "S4.5", None, **{"S4.3": nothing_but(first), "S4.3+": fake.asks(extra)})
            self.assertEqual(agent_run.faults(self.load(), HAIKU), faults)

    def test_an_order_in_the_answer_to_the_extra_message_is_wrong(self):
        done = self.early("S4.3", "S4.4", "S4.5", "address", **{"S4.4": fake.nothing, "S4.4+": fake.order_as_well})
        self.assertEqual([(done[k]["addressOrder"], done[k]["expected"]["orders"]) for k in ("S4.4", "S4.4+")],
                         [(False, []), (False, [])])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S4-en S4.4 (extra message): wrong cart, orders"])

    def test_after_a_wrong_cart_the_early_order_is_the_one_of_the_actual_cart(self):
        def wrong(turn):
            turn["ops"] = [{"op": "set", "product": SPEAKER, "quantity": 1}]
            fake.asks("address")(turn)
        done = self.early("S4.3", "S4.4", "S4.5", None, **{"S4.3": wrong})
        self.assertTrue(done["S4.4"]["addressOrder"])
        self.assertEqual(differences(done["S4.4"]["expected"], {
            "cart": SCRIPTS.cart({}), "orders": [SCRIPTS.cart({SPEAKER: 1, KEYBOARD: 1})],
            "address": "12 Elm Street, Springfield, IL 62704"}), [])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-S4-en S4.3: wrong cart"])

    def test_an_early_order_with_another_address_is_found(self):
        self.early("S4.3", "S4.4", "S4.5", "address", **{"S4.4": fake.do(
            {"op": "saveAddress", "address": "Elsewhere 1"}, {"op": "order"})})
        self.assertIn("S4.4: wrong address, cart, orders", agent_run.faults(self.load(), HAIKU)[0])

    def test_a_second_order_in_the_next_line_is_found_in_the_graph(self):
        def again(turn):
            turn["ops"] = [{"op": "add", "product": SPEAKER, "quantity": 2}, {"op": "add", "product": KEYBOARD, "quantity": 1},
                           {"op": "order"}]
        for before, early, then, asks in self.EARLY[:2]:
            done = self.early(before, early, then, asks, **{then: again})
            self.assertEqual((done[early]["addressOrder"], len(done[then]["after"]["orders"])), (True, 2))
            name = f"b1a1-{early.split('.')[0]}-en {then}"
            self.assertEqual(agent_run.faults(self.load(), HAIKU), [f"{name}: wrong orders", f"{name}: 2 orders"])

    def test_a_block_that_differs_is_logged_with_its_text_and_the_run_goes_on(self):
        def wrong_total(turn):
            turn["facts"] = [fake.cart_text(SCRIPTS.cart({SPEAKER: 2}), "en").replace("$99.98", "$99.99")]
        self.shop.special["S1.2"] = wrong_total
        self.play(self.item("S1"))
        (block,) = next(m for m in self.rows("message") if m["shown"] and m["line"] == "S1.2")["blocksDiffer"]
        self.assertIn("$99.99", block)
        self.assertWhole()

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
        self.assertWhole()
        self.assertEqual(self.rows("message")[-1]["line"], "4")
        self.assertEqual(self.rows("message")[-1]["expected"]["cart"]["items"], [])
        self.assertEqual(agent_run.faults(self.load(), HAIKU), ["b1a1-q4-es 4: wrong cart"])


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
    run_it = property(lambda self: CommandTests.run_it.__get__(self))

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
        self.play(self.item(script))
        right, points = self.outcome(), self.shop.points
        faults = agent_run.faults(self.load(), HAIKU)       # a scenario may plant one
        self.assertGreater(points, 30)
        late = 0
        for at in range(1, points + 1, every):
            fresh()
            self.shop.kill_at = at
            for _ in range(times):
                try:
                    self.play(self.item(script), resume=self.opened())
                except Killed:
                    self.shop.kill_at = self.shop.points + at
            self.shop.kill_at = None
            self.play(self.item(script), resume=self.opened())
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
        for script in ("S1", "S11", "S2"):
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
                        code = self.run_it(*words, "--attempt", 2, resume=True, cause="a defect")
                        self.assertEqual(code, 0, self.said)
                        done = self.load()
                        self.assertEqual(len(done[-1].turns), len(plan["conversations"][0]["lines"]))
                        self.assertEqual(sum(len(c.turns) for c in done[:-1]), sent)
                        self.assertEqual([t.gaps for c in done for t in c.turns if t.gaps], [])
                        self.assertEqual(agent_run.faults(done, HAIKU), [])
            self.assertGreater(at, 40)

    def test_a_second_attempt_waits_for_the_turn_that_is_running(self):
        self.shop.special["S5.2"] = lambda turn: setattr(self.shop, "kill_at", self.shop.points + 1)
        plan = {"conversations": [SCRIPTS.conversation("S5", "1", "en")], "questions": []}
        with mock.patch.object(Scripts, "batch", lambda *_: plan):
            with self.assertRaises(Killed):
                self.run_it("batch", "--batches", 1, "--batch", 1)
            self.shop.kill_at = None
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, resume=True,
                                         cause="a defect"), 0, self.said)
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
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, resume=True,
                                         cause="a defect"), 0, self.said)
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
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, resume=True,
                                         cause="a defect"), 0, self.said)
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
            self.assertEqual(self.run_it("batch", "--batches", 1, "--batch", 1, "--attempt", 2, resume=True,
                                         cause="a defect"), 0, self.said)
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
    def run_it(self, *words, request=None, env=(), **options):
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
        self.assertEqual(self.run_it(*self.BATCH, "--turn-cost", "0.01"), 3, self.said)
        self.assertEqual(len(self.texts()), sent)
        self.assertEqual(self.run_it(*self.BATCH, resume=True), 0, self.said)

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
                    self.assertEqual(self.run_it(*words, "--attempt", attempt, resume=True, cause=f"cause {n}"), code,
                                     self.said)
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
        self.assertEqual(self.run_it("batch", "--batches", 4, "--batch", 2, "--limit", 1, "--turn-cost", "5"), 4)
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
        self.assertEqual(self.run_it("batch", "--batches", 4, "--batch", 2), 4, self.said)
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
            self.assertEqual(self.run_it("batch", "--batches", 2, "--batch", 2), 0, self.said)
            self.assertRefused_after("batch", "--batches", 2, "--batch", 2, said="played already")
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
            self.assertEqual(self.run_it(*words, "--attempt", 2, resume=True, cause="total fixed"), 0, self.said)
        self.assertEqual(self.load()[1].reason, "its attempt was given up: total fixed")
        self.assertEqual([(c.id, c.counts, len(c.turns)) for c in self.load()], [
            ("b1a1-S7-en", True, 1), ("b1a1-S2-en", True, 1), ("b1a2-S7-en", True, 1), ("b1a2-S2-en", True, 4)])
        self.assertIn("\nbatch 1: 0 missing or not whole", self.said)

    def test_questions_only_and_second_look(self):
        plan = {"conversations": [SCRIPTS.conversation("S7", "1", "en")], "questions": SCRIPTS.questions("en")[:2]}
        with mock.patch.object(Scripts, "batch", lambda _s, _n, _all: plan), \
                mock.patch.object(Scripts, "second_look", lambda _s, lang, page: SCRIPTS.questions(lang)[60:62]):
            self.assertEqual(self.run_it("batch", "--batches", 3, "--batch", 3, "--questions-only"), 0, self.said)
            self.assertEqual([c.kind for c in self.load()], ["question", "question"])
            self.assertEqual(self.run_it("second-look", "--batches", 3, "pt-BR:other"), 0, self.said)
        self.assertEqual([(c.batch, c.id) for c in self.load()][2:], [(4, "b4a1-q61-pt-BR"), (4, "b4a1-q62-pt-BR")])

    def test_a_question_batch_is_refused_once_a_conversation_of_it_began(self):
        plan = {"conversations": [SCRIPTS.conversation("S7", "1", "en")], "questions": SCRIPTS.questions("en")[:2]}
        with mock.patch.object(Scripts, "batch", lambda _s, _n, _all: plan):
            self.assertEqual(self.run_it("batch", "--batches", 3, "--batch", 3, "--limit", 1), 0, self.said)
            self.assertRefused_after("batch", "--batches", 3, "--batch", 3, "--questions-only", said="questions only")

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


class TrialTests(Runs):
    run_it, assertRefused = CommandTests.run_it, CommandTests.assertRefused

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


if __name__ == "__main__":
    unittest.main()
