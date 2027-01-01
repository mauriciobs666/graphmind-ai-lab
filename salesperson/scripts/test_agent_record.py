"""Offline tests for agent_record.py, on records made by hand in the format it proposes.
`Recording` is also used by the tests of the reading tools.

    python3 -m unittest salesperson/scripts/test_agent_record.py -v
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_record  # noqa: E402
from shop_agent_scripts import LANGUAGES, Scripts  # noqa: E402

SCRIPTS = Scripts.load()
SET_OF_BATCH_1 = SCRIPTS.data["setOfBatch"][0]
EMPTY = {"cart": {"items": [], "subtotal": 0, "shipping": 0, "total": 0}, "orders": [], "address": None}
#: Stands in every recorded value a reader must not see.
HIDDEN = "HIDDEN/FROM-READERS"


def cart(**quantities) -> dict:
    """`cart(mouse=2)`: a cart as the shop shows it, by short product names."""
    short = {"mouse": "Wireless Mouse Pro", "keyboard": "Mechanical Keyboard K200",
             "ssd": "Portable SSD 1TB", "pad": "Gaming Mouse Pad XL", "speaker": "Bluetooth Speaker Mini"}
    return SCRIPTS.cart({short[k]: n for k, n in quantities.items()})


class Recording:
    """Writes the two files of a run, line by line as the server and the runner would."""

    def __init__(self):
        self.record: list[dict] = [{"event": "server", "processId": 1, "time": 0, "commit": HIDDEN,
                                    "spendingRecord": HIDDEN, "testRecord": False}]
        self.log: list[dict] = []
        self.number = 0

    def conversation(self, name="c1", kind="conversation", batch=1, attempt=1, language="en",
                     script="S5", product_set="1"):
        self.name = name
        self.log.append({"event": "conversation", "conversation": name, "kind": kind, "batch": batch,
                         "attempt": attempt, "language": language, "script": script,
                         "productSet": product_set})

    def turn(self, line, visitor, own="", facts=(), question=None, before=None, after=None,
             expected=None, tools=(), extra=False, failure=None, check=None, posts=None, blocks=(),
             address_order=False, model=HIDDEN, cut=False, asks=None, asked_before=None, clicked_since=False):
        """`asks`: "order" or "address", the question the last reply left open, or a list with one per reply.
        `asked_before`: the one that was open before the message; `clicked_since`: a click changed the cart after it."""
        self.number += 1
        ids = {"turnId": f"t{self.number}", "threadId": "th", "messageId": f"m{self.number}"}
        before = before or EMPTY
        after = after or before
        posts = [(facts, own, question)] if posts is None else posts
        asks = asks if isinstance(asks, list) else [None] * (len(posts) - 1) + [asks]
        if before != after and not tools:
            tools = [{"name": "change_cart", "arguments": {}, "result": "done"}]
        self.record += [
            {"event": "turn_start", **ids, "time": 1, "visitorMessage": visitor, **before},
            {"event": "request", **ids, "messagesSent": 1, "firstMessageId": "m1", "windowCut": cut,
             "firstRole": "user", "standIn": False},
            {"event": "answer", **ids, "model": model, "reportedModel": model.partition("/")[2],
             "inputTokens": 987654321, "outputTokens": 1,
             "cost": 987654321, "status": HIDDEN},
            *({"event": "tool", **ids, "reason": None, "status": "done", **t} for t in tools),
            {"event": "check", **ids, "original": HIDDEN, "faults": [], "rewrite": None,
             "removedSentences": [], "copiedLabels": [], "replacedQuestion": None, **(check or {})},
            *({"event": "reply", **ids, "replyId": f"r{self.number}", "facts": list(f), "ownWords": o,
               "question": q, "orderQuestionOpen": a == "order", "addressQuestionOpen": a == "address"}
              for (f, o, q), a in zip(posts, asks)),
            {"event": "turn_end", **ids, "time": 2, **after, "failure": failure}]
        self.log.append({"event": "message", "conversation": self.name, "line": line, "extra": extra,
                         "messageId": ids["messageId"], "expected": expected or after,
                         "shown": "\n\n".join(p for f, o, q in posts for p in (*f, o, q) if p), "after": after,
                         "blocksDiffer": list(blocks), "addressOrder": address_order, "questionBefore": asked_before,
                         "cartChangedSince": clicked_since if asked_before else None})

    def add(self, event, **values):
        self.log.append({"event": event, "conversation": self.name, **values})

    def save(self, folder) -> tuple[Path, Path]:
        paths = Path(folder) / "record.jsonl", Path(folder) / "run.jsonl"
        for path, rows in zip(paths, (self.record, self.log)):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                            encoding="utf-8")
        return paths

    def load(self) -> list[agent_record.Conversation]:
        with tempfile.TemporaryDirectory() as folder:
            return agent_record.load_turns(*self.save(folder))


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.r = Recording()
        self.r.conversation()
        self.r.add("action", op="add", product="Wireless Mouse Pro", quantity=1)
        self.r.turn("S5.1", "Add 1.", "It is light.", ["Added 1", "Your cart:\n- 1"], "More?",
                    after={**EMPTY, "cart": cart(mouse=1)},
                    tools=[{"name": "add_to_cart", "arguments": {"quantity": 1}, "result": "x" * 9000}])
        self.r.add("opener", facts=["Your cart:"], question="Shall I place this order?", blocksDiffer=[])
        self.r.add("conversation_end", counts=False, reason="provider failed")

    def test_every_value_comes_back_uncut_and_in_order(self):
        (c,) = self.r.load()
        self.assertEqual((c.batch, c.language, c.script, c.counts), (1, "en", "S5", False))
        self.assertEqual([kind for kind, _ in c.events], ["action", "turn", "opener"])
        (turn,) = c.turns
        self.assertEqual(turn.posts[0].text, "Added 1\n\nYour cart:\n- 1\n\nIt is light.\n\nMore?")
        self.assertEqual(turn.tools[0].result, "x" * 9000)
        self.assertEqual(turn.before, EMPTY)
        self.assertEqual(turn.after["cart"]["total"], 44.99)
        self.assertTrue(turn.untouched)

    def alone(self, posts, marks, tools=(), check=None):
        """One turn; `marks`: what each of its replies has in `alone`, or "old" for no such field."""
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", posts=posts, tools=tools, check=check)
        for row, mark in zip([row for row in r.record if row["event"] == "reply"], marks):
            row |= {} if mark == "old" else {"alone": mark}
        return r

    LOOK = ({"name": "view_cart", "arguments": {}, "result": "{}"},)

    def test_who_wrote_a_reply_is_read(self):
        two = [(["Your cart is empty."], "", None), ([], "It is light.", None)]
        (turn,) = self.alone(two, ("looked", None)).load()[0].turns
        self.assertEqual([p.alone for p in turn.posts], ["looked", None])

    def test_a_reply_after_a_cart_tool_that_is_not_the_shops_alone_is_listed(self):
        post = [(["Your cart is empty."], "It is light.", None)]
        for name in agent_record.SHOP_TOOLS:
            tools = ({"name": name, "arguments": {}, "result": "{}"},)
            self.assertEqual(self.alone(post, (None,), tools).load()[0].turns[0].not_alone,
                             ("Your cart is empty.\n\nIt is light.",), name)
            self.assertEqual(self.alone(post, ("looked",), tools).load()[0].turns[0].not_alone, ())
            self.assertEqual(self.alone(post, ("old",), tools).load()[0].turns[0].not_alone, ())
        product = ({"name": "lookup_product_fact", "arguments": {}, "result": "{}"},)
        self.assertEqual(self.alone(post, (None,), product).load()[0].turns[0].not_alone, ())

    def test_a_reply_before_the_cart_tool_is_not_listed(self):
        r = self.alone([([], "It is light.", None), (["Your cart is empty."], "", None)], (None, "looked"), self.LOOK)
        rows = r.record
        tool, first = (next(i for i, row in enumerate(rows) if row["event"] == e) for e in ("tool", "reply"))
        rows.insert(first, rows.pop(tool))                      # the look between the two replies
        self.assertEqual(r.load()[0].turns[0].not_alone, ())
        rows[first + 1]["alone"] = None
        self.assertEqual(r.load()[0].turns[0].not_alone, ("Your cart is empty.",))

    def test_words_left_out_and_an_end_cut_off_never_stand_together(self):
        for check, gaps in (({"leftOut": "All.", "cutEnd": None}, ()), ({"leftOut": None, "cutEnd": "The end."}, ()),
                            ({"leftOut": "All.", "cutEnd": "The end."}, ("a check line has both leftOut and cutEnd",))):
            r = self.alone([([], "Yes.", None)], (None,), check=check)
            self.assertEqual(r.load()[0].turns[0].gaps, gaps)

    def test_a_reply_line_that_contradicts_itself_is_named(self):
        r = self.alone([([], "Yes.", None)], ("because",))
        self.assertEqual(r.load()[0].turns[0].gaps, ("a reply line has an unknown reason in alone: 'because'",))
        r = self.alone([([], "Yes.", None)], (None,))
        next(row for row in r.record if row["event"] == "reply").update(orderQuestionOpen=True, addressQuestionOpen=True)
        self.assertEqual(r.load()[0].turns[0].gaps, ("a reply line has both questions open",))

    def test_what_a_new_run_must_have_and_an_old_one_has_not(self):
        r = self.alone([([], "Yes.", None)], ("old",))
        self.assertEqual(r.load()[0].turns[0].gaps, ())
        self.assertEqual(agent_record.without_new_fields(r.record), [
            "check without about", "check without ask", "check without cutEnd", "check without leftOut", "reply without alone",
            "reply without removalQuestionOpen"])
        r = self.alone([([], "Yes.", None)], (None,), check=dict.fromkeys(("about", "ask", "leftOut", "cutEnd")))
        next(row for row in r.record if row["event"] == "reply")["removalQuestionOpen"] = False
        self.assertEqual(agent_record.without_new_fields(r.record), [])

    def test_whether_the_question_which_to_take_out_is_open_is_that_of_the_last_reply(self):
        for noted, right in (((None, None), None), ((True, False), False), ((False, True), True)):
            r = self.alone([([], "One.", None), ([], "Two.", None)], (None, None))
            for row, value in zip([row for row in r.record if row["event"] == "reply"], noted):
                row |= {} if value is None else {"removalQuestionOpen": value}
            (turn,) = r.load()[0].turns
            self.assertIs(turn.removal_question_open, right)
            self.assertEqual(turn.gaps, ())

    def test_a_turn_a_check_touched_is_not_untouched(self):
        for check in ({"faults": [{"sentence": "x"}]}, {"rewrite": "x"}, {"removedSentences": ["x"]},
                      {"copiedLabels": ["x"]}, {"replacedQuestion": "x"}):
            r = Recording()
            r.conversation()
            r.turn("S5.1", "Hi", "Yes.", check=check)
            self.assertFalse(r.load()[0].turns[0].untouched, check)

    def test_a_reader_gets_no_check_script_or_internal_name(self):
        view = self.r.load()[0].turns[0].for_reader()
        self.assertEqual({f.name for f in dataclasses.fields(view)},
                         {"visitor_message", "extra", "posts", "tools", "expected", "before", "after",
                          "failed", "unread"})

    def assertRefused(self, expected):
        with self.assertRaises(agent_record.RecordError) as caught:
            self.r.load()
        self.assertIn(expected, str(caught.exception))

    def test_every_missing_field_is_named(self):
        whole = [dict(row) for row in self.r.record]
        for at, row in enumerate(whole):
            for name in agent_record.FIELDS[row["event"]]:
                self.r.record = [dict(r) for r in whole]
                del self.r.record[at][name]
                self.assertRefused(f"{row['event']} without {name}")

    def test_a_reply_that_does_not_say_which_question_it_left_open_is_refused(self):
        whole = [dict(row) for row in self.r.record]
        for name in ("orderQuestionOpen", "addressQuestionOpen"):
            self.r.record = [{k: v for k, v in row.items() if k != name} for row in whole]
            self.assertRefused(f"reply without {name}")

    def test_unknown_events_and_strangers_are_refused(self):
        whole = list(self.r.record)
        self.r.record = [*whole, {"event": "thought"}]
        self.assertRefused("unknown event 'thought'")
        self.r.record = whole
        self.r.log = [e for e in self.r.log if e["event"] != "message"]
        self.assertRefused("1 recorded turn(s) belong to no message")

    def test_a_kind_or_language_nobody_reads_is_refused(self):
        for name, value in (("kind", "chat"), ("language", "pt")):
            r = Recording()
            r.conversation()
            r.log[0][name] = value
            self.r = r
            self.assertRefused("unknown kind or language")

    def test_what_was_not_recorded_is_named_and_the_rest_still_loads(self):
        whole = list(self.r.record)
        for kind in ("answer", "request", "turn_start"):
            self.r.record = [r for r in whole if r["event"] != kind]
            (turn,) = self.r.load()[0].turns
            self.assertEqual((turn.gaps, turn.untouched), ((f"no {kind} line",), False))

    def without(self, *kinds, **message):
        """The conversation with lines of the record lost, and the last run log line changed."""
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Add 1.", "It is light.", ["Your cart:\n- 1"], after={**EMPTY, "cart": cart(mouse=1)})
        r.record = [e for e in r.record if e["event"] not in kinds]
        r.log[-1] |= message
        return r.load()[0]

    TURN = ("turn_start", "request", "answer", "tool", "check", "reply", "turn_end")

    def test_a_reply_lost_in_the_record_is_read_from_the_run_log(self):
        for lost, gap in ((self.TURN, "no turn recorded"), (("reply",), "no reply line")):
            (turn,) = self.without(*lost).turns
            self.assertEqual(turn.gaps, (gap, "its text is from the run log"))
            self.assertEqual([(p.text, p.from_log) for p in turn.posts], [("Your cart:\n- 1\n\nIt is light.", True)])
            self.assertEqual((turn.after["cart"], turn.failure, turn.unread, turn.untouched),
                             (cart(mouse=1), None, False, False))

    def test_a_reply_in_neither_file_is_named_and_one_that_was_not_shown_is_not(self):
        for lost in (self.TURN, ("reply",)):
            self.assertEqual(self.without(*lost, shown=None).unrecorded, ["S5.1"], lost)
            self.assertEqual(self.without(*lost, shown="").unrecorded, [], lost)
        self.assertEqual(self.without(*self.TURN, shown=None).missing, ["S5.1"])
        self.assertEqual(self.without(*self.TURN, shown=None).turns, [])
        self.assertEqual(self.without(*self.TURN, shown=None, extra=True).unrecorded, ["S5.1 (extra message)"])
        self.assertEqual(self.without(shown=None).unrecorded, [])
        self.assertEqual(self.without(shown=None).turns[0].gaps, ("not compared with what was shown",))
        self.assertEqual(self.without("reply", shown=None).turns[0].gaps, ("no reply line",))

    def test_a_lost_end_excuses_nothing_if_a_reply_was_shown(self):
        (turn,) = self.without("turn_end").turns
        self.assertEqual((turn.failure, turn.gaps, turn.after["cart"]), (None, ("no turn_end line",), cart(mouse=1)))
        for shown in ("", None):
            (turn,) = self.without("turn_end", shown=shown).turns
            self.assertEqual(turn.failure, "its end was not recorded")

    def test_two_sources_that_differ_are_both_kept_and_named(self):
        (turn,) = self.without(shown="Something else.").turns
        self.assertEqual((turn.gaps, len(turn.posts), turn.posts[1].text),
                         (("the run log shows another text",), 2, "Something else."))
        self.assertEqual(self.without(shown="").turns[0].gaps, ("the run log says that nothing was shown",))
        self.assertEqual(self.without(shown=" Your cart: - 1\nIt is light. ").turns[0].gaps, ())
        c = self.without(after=EMPTY)
        self.assertEqual(c.turns[0].gaps, ("record and run log differ on the state after it",))
        self.assertTrue(agent_record.measured(c)[0][1].state_differs)
        c = self.without(blocksDiffer=None)
        self.assertEqual(c.turns[0].gaps, ("its blocks were not compared with the graph",))

    def test_the_line_written_after_the_reply_replaces_the_first(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "Hello.")
        r.turn("S5.2", "Hi", "Hello.")
        whole = [dict(row) for row in r.log]
        r.log[1] |= {"shown": None, "after": None, "blocksDiffer": None}
        r.log.append(whole[1])
        (c,) = r.load()
        self.assertEqual([(t.line, t.gaps) for t in c.turns], [("S5.1", ()), ("S5.2", ())])
        r.log[-1] = whole[1] | {"line": "S5.2"}
        with self.assertRaisesRegex(agent_record.RecordError, "logged twice, for two lines"):
            r.load()

    def test_a_message_that_was_never_accepted_is_a_lost_one(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "Hello.")
        for line in ("S5.2", "S5.3"):
            r.log.append(r.log[1] | {"messageId": None, "line": line, "shown": None})
        self.assertEqual(r.load()[0].unrecorded, ["S5.2", "S5.3"])

    def test_the_end_and_its_reason_and_the_openers_blocks_are_loaded(self):
        (c,) = self.r.load()
        self.assertEqual((c.ended, c.reason), (True, "provider failed"))
        self.r.log[-2]["blocksDiffer"] = ["Total: $1"]
        self.assertEqual(self.r.load()[0].events[-1][1].blocks_differ, ("Total: $1",))
        self.r.log[-2]["blocksDiffer"] = None
        self.assertEqual(self.r.load()[0].events[-1][1].blocks_differ, ("(not compared with the graph)",))
        self.r.log.pop()
        self.assertFalse(self.r.load()[0].ended)

    def test_a_call_outside_a_turn_is_no_problem(self):
        self.r.record.append({"event": "answer", "model": "m", "reportedModel": "m",
                              "inputTokens": 1, "outputTokens": 1, "cost": 1, "status": "ok"})
        self.assertEqual(len(self.r.load()), 1)

    def test_a_failed_turn_may_have_no_reply(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", posts=[], failure="timeout")
        (turn,) = r.load()[0].turns
        self.assertEqual((turn.posts, turn.untouched, turn.for_reader().failed), ((), False, True))


class MeasuredTests(unittest.TestCase):
    ONE, TWO = ({**EMPTY, "cart": cart(mouse=n)} for n in (1, 2))

    def facts(self, *turns):
        r = Recording()
        r.conversation()
        for turn in turns:
            r.turn("S5.1", "Add 1.", "Done.", **turn)
        return [m for _, m in agent_record.measured(r.load()[0])]

    def test_a_step_is_judged_on_its_last_reply(self):
        (m,) = self.facts({"after": self.TWO, "expected": self.ONE})
        self.assertEqual((m.last, m.state_differs, m.before_extra), (True, True, False))
        first, last = self.facts({"expected": self.ONE}, {"after": self.ONE, "extra": True})
        self.assertEqual((first.state_differs, first.before_extra, first.last, last.state_differs),
                         (False, True, False, False))
        first, last = self.facts({"expected": self.ONE}, {"after": self.TWO, "expected": self.ONE, "extra": True})
        self.assertEqual((first.state_differs, last.state_differs), (False, True))

    def test_a_step_that_broke_off_differs_only_if_something_was_changed(self):
        (m,) = self.facts({"expected": self.ONE, "failure": "timeout"})
        self.assertEqual((m.broke_off, m.state_differs, m.unchanged), (True, False, True))
        (m,) = self.facts({"after": self.TWO, "expected": self.ONE, "failure": "timeout"})
        self.assertEqual((m.state_differs, m.unchanged), (True, False))
        first, last = self.facts({"after": self.TWO, "expected": self.ONE},
                                 {"before": self.TWO, "expected": self.ONE, "extra": True, "failure": "x"})
        self.assertEqual((first.before_extra, last.state_differs), (True, True))

    def test_a_state_that_was_not_recorded_is_not_taken_for_right(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "Hello.")
        r.record.pop()
        self.assertFalse(agent_record.measured(r.load()[0])[0][1].state_differs)
        r.log[-1]["after"] = None
        self.assertTrue(agent_record.measured(r.load()[0])[0][1].state_differs)

    def test_a_reply_before_an_extra_message_stays_so_if_the_answer_to_that_is_lost(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Add 1.", "Shall I?", expected=self.ONE)
        r.log.append(r.log[-1] | {"messageId": None, "extra": True, "shown": None})
        ((_, m),) = agent_record.measured(r.load()[0])
        self.assertEqual((m.before_extra, m.last, m.state_differs), (True, False, False))


class ExtraMessageTests(unittest.TestCase):
    """The rule the runner sends it by (note §2.2), and its use after the run."""
    ONE = {**EMPTY, "cart": cart(mouse=1)}

    def due(self, change=True, expected=ONE, before=EMPTY, after=EMPTY, broke_off=False, during=()):
        return agent_record.extra_message_due(SCRIPTS, {"asksForChange": change, "during": list(during)},
                                              expected=expected, before=before, after=after, broke_off=broke_off)

    def test_the_four_conditions(self):
        self.assertTrue(self.due())
        self.assertFalse(self.due(change=False))
        self.assertFalse(self.due(expected=EMPTY))
        self.assertFalse(self.due(after={**EMPTY, "cart": cart(mouse=2)}))
        self.assertFalse(self.due(broke_off=True))

    def line_of(self, name):
        plan = SCRIPTS.conversation(name.split(".")[0], "1", "en")
        at = next(n for n, x in enumerate(plan["lines"]) if x["id"] == name)
        return plan["lines"][at], plan["lines"][at - 1]["expected"] if at else EMPTY

    def after(self, name, **states):
        line, before = self.line_of(name)
        return agent_record.extra_message_due(SCRIPTS, line, expected=line["expected"], before=before,
                                              after={**before, **states}, broke_off=False)

    def test_a_part_that_is_missing_counts_if_it_was_not_touched(self):
        """S1.3 saves the address and orders; S4.1 adds two products."""
        line, before = self.line_of("S1.3")
        right = line["expected"]["address"]
        self.assertTrue(self.after("S1.3", address=right))                          # the shop asked for the order again
        self.assertTrue(self.after("S1.3"))
        self.assertFalse(self.after("S1.3", address="Elsewhere 1"))
        self.assertFalse(self.after("S1.3", address=right, cart=cart(mouse=1)))
        self.assertFalse(self.after("S1.3", **line["expected"]))
        both = {i["name"]: i["quantity"] for i in self.line_of("S4.1")[0]["expected"]["cart"]["items"]}
        self.assertEqual(len(both), 2)
        self.assertFalse(self.after("S4.1", cart=SCRIPTS.cart(dict(list(both.items())[:1]))))
        self.assertTrue(self.after("S4.1"))
        line, before = self.line_of("S11.4")
        held = {i["name"]: i["quantity"] for i in before["cart"]["items"]}
        for click in line["during"]:
            held[click["product"]] = held.get(click["product"], 0) + click["quantity"]
        self.assertTrue(self.after("S11.4", cart=SCRIPTS.cart(held)))

    def test_a_click_of_the_script_is_no_change_of_the_reply(self):
        click = SCRIPTS.conversation("S11", "1", "en")["lines"][3]["during"]
        before, after = {**EMPTY, "cart": cart(ssd=1)}, {**EMPTY, "cart": cart(ssd=1, speaker=1)}
        wanted = {**EMPTY, "cart": cart(ssd=1, speaker=1, keyboard=1)}
        self.assertTrue(self.due(expected=wanted, before=before, after=after, during=click))
        self.assertTrue(self.due(expected=wanted, before=before, after=before, during=click))
        self.assertFalse(self.due(expected=wanted, before=before, after=after))
        # the click came too late, and one of the product was there already
        self.assertTrue(self.due(expected=wanted, before=after, after=after, during=click))


class MissingTests(unittest.TestCase):
    """The record against the plan (note §2.2, "After each batch")."""

    @classmethod
    def setUpClass(cls):
        from test_reading_sheets import whole_batch
        cls.whole = whole_batch()

    def setUp(self):
        self.r = Recording()
        self.r.number = 5000
        self.r.record, self.r.log = list(self.whole.record), [dict(e) for e in self.whole.log]

    def drop(self, wanted):
        """Removes the messages `wanted` says, from both files."""
        gone = {e["messageId"] for e in self.r.log if e["event"] == "message" and wanted(e)}
        turns = {e["turnId"] for e in self.r.record if e.get("messageId") in gone}
        self.r.log = [e for e in self.r.log if e.get("messageId") not in gone]
        self.r.record = [e for e in self.r.record if e.get("turnId") not in turns]

    def missing(self, batch=1, batches=6, attempt=1, model=None):
        return agent_record.missing(self.r.load(), SCRIPTS, batch, batches, attempt, model)

    def test_a_whole_batch_lacks_nothing(self):
        self.assertEqual(self.missing(model=HIDDEN), ([], []))

    def test_every_missing_piece_is_named(self):
        self.drop(lambda e: e["conversation"] in ("S5-en", "q7-es") or
                  (e["conversation"], e["line"]) == ("S1-pt-BR", "S1.4"))
        chats, questions = self.missing()
        self.assertIn("S1 pt-BR, lines S1.4 missing", chats)
        self.assertTrue(any(p.startswith("S5 en, lines S5.1") for p in chats), chats)
        self.assertEqual(len(chats), 2)
        self.assertEqual(questions, ["question 7 es: 0 answers that count instead of one"])

    def test_a_message_without_a_reply_and_a_conversation_never_started(self):
        turn = next(e["messageId"] for e in self.r.log if e.get("line") == "S5.2")
        ids = {e["turnId"] for e in self.r.record if e.get("messageId") == turn}
        self.r.record = [e for e in self.r.record if e.get("turnId") not in ids]
        self.assertEqual([p.split(", ")[1] for p in self.missing()[0]],
                         ["S5.2: no turn recorded", "S5.2: its text is from the run log"])
        self.setUp()
        self.drop(lambda e: e["conversation"] == "S8-en")
        self.r.log = [e for e in self.r.log if e["conversation"] != "S8-en"]
        self.assertEqual(self.missing()[0], ["S8 en: 0 conversations that count instead of one"])

    def test_a_replaced_conversation_does_not_count_and_two_are_one_too_many(self):
        end = next(e for e in self.r.log if e["event"] == "conversation_end" and e["conversation"] == "S8-en")
        end["counts"] = False
        self.assertEqual(self.missing()[0], ["S8 en: 0 conversations that count instead of one"])
        end["counts"] = True
        self.r.conversation("again", script="S8")
        self.r.add("conversation_end", counts=True, reason=None)
        self.assertEqual(self.missing()[0], ["S8 en: 2 conversations that count instead of one"])

    def test_a_reply_that_broke_off_another_text_or_model_is_named(self):
        def change(event, **values):
            self.setUp()
            message = next(e["messageId"] for e in self.r.log if e.get("line") == "S8.1")
            self.r.record = [{**e, **values} if e.get("messageId") == message and e["event"] == event else e
                             for e in self.r.record]
            return [p.split(": ", 1)[1] for p in self.missing(model=HIDDEN)[0]]
        self.assertEqual(change("turn_end", failure="timeout"), ["broke off"])
        self.setUp()
        message = next(e["messageId"] for e in self.r.log if e.get("line") == "S8.1")
        self.r.record = [e for e in self.r.record if e.get("messageId") != message or e["event"] != "reply"]
        self.assertEqual([p.split(": ", 1)[1] for p in self.missing()[0]], ["no reply line", "its text is from the run log"])
        self.assertEqual(change("turn_start", visitorMessage="Hi"), ["another text was sent"])
        self.assertEqual(change("answer", model="other"), ["answered by another model"])
        self.setUp()
        for e in self.r.log:
            if e.get("line") == "S8.1":
                e["expected"] = {**EMPTY, "cart": cart(keyboard=9)}
                break
        self.assertIn("compared with another state than the script's", self.missing()[0][0])

    def test_a_question_asked_again_in_a_rerun_is_the_one_that_counts(self):
        text = SCRIPTS.questions("en")[6]["text"]
        self.r.conversation("q7-again", "question", attempt=2, script=None)
        self.r.turn("7", text, "Yes.", failure="timeout")
        self.r.add("conversation_end", counts=True, reason=None)
        self.assertEqual(self.missing()[1], [])
        self.assertEqual(self.missing(attempt=2)[1], ["question 7 en, broke off"])

    def test_a_second_look_needs_every_question_of_its_cell(self):
        for q in SCRIPTS.second_look("es", page=False)[:-1]:
            self.r.conversation(f"again{q['number']}", "question", 7, 1, "es", None)
            self.r.turn(str(q["number"]), q["text"], "No.")
            self.r.add("conversation_end", counts=True, reason=None)
        self.assertEqual(self.missing(batch=7), ([], ["question 75 es: 0 answers that count instead of one"]))
        q = SCRIPTS.second_look("es", page=False)[-1]
        self.assertEqual((len(SCRIPTS.second_look("es", False)), len(SCRIPTS.second_look("es", True))), (30, 45))
        self.r.conversation("again75", "question", 7, 1, "es", None)
        self.r.turn("75", q["text"], "No.")
        self.assertEqual(self.missing(batch=7)[1], ["question 75 es, no conversation_end line"])
        self.r.add("conversation_end", counts=True, reason=None)
        self.assertEqual(self.missing(batch=7), ([], []))

    def message(self, line, conversation=None):
        return next(e for e in self.r.log if e["event"] == "message" and e["line"] == line
                    and conversation in (None, e["conversation"]))

    def extra_after(self, line, text=None, **first):
        """An extra message after the first reply to `line` in the English chat, which changed
        nothing unless `first` says so."""
        name = line.split(".")[0] + "-en"
        row = self.message(line, name)
        end = next(e for e in self.r.record if e["event"] == "turn_end" and e["messageId"] == row["messageId"])
        start = next(e for e in self.r.record if e["event"] == "turn_start" and e["messageId"] == row["messageId"])
        state = {k: start[k] for k in EMPTY} | first
        at = self.r.record.index(end)
        self.r.record[at] = {**end, **state}
        self.r.record = [e for e in self.r.record if e["event"] != "tool" or e["messageId"] != row["messageId"]]
        self.r.name = name
        self.r.turn(line, text or SCRIPTS.conversation("S5", "1", "en")["extraMessage"], "Done.",
                    before=state, after=row["expected"], extra=True)
        self.r.log.insert(self.r.log.index(row) + 1, self.r.log.pop())
        row["after"] = state

    def test_an_extra_message_by_the_rule_is_no_problem_and_every_other_is_named(self):
        self.extra_after("S5.1")
        self.assertEqual(self.missing(), ([], []))
        self.r.log.insert(self.r.log.index(self.message("S5.1", "S5-en")) + 1,
                          self.message("S5.1", "S5-en") | {"extra": True, "messageId": None, "shown": ""})
        self.assertEqual(self.missing()[0][-1], "S5 en, S5.1: 2 extra messages")
        for values, expected in (
                ({"line": "S5.1", "text": "Yes."}, "extra message: another text was sent"),
                ({"line": "S5.1", "cart": cart(pad=9)}, "although the first reply changed something"),
                ({"line": "S1.2"}, "although the script expects no change")):
            self.setUp()
            self.extra_after(**values)
            self.assertTrue(any(expected in p for p in self.missing()[0]), (expected, self.missing()[0]))
        self.setUp()
        done = {k: self.message("S5.1", "S5-en")["expected"][k] for k in EMPTY}
        self.extra_after("S5.1", **done)
        self.assertTrue(any("had done what was asked" in p for p in self.missing()[0]))

    def test_one_that_was_due_and_not_sent_is_named(self):
        row = self.message("S5.1", "S5-en")
        self.extra_after("S5.1")
        gone = self.r.log.pop(self.r.log.index(row) + 1)["messageId"]
        self.r.record = [e for e in self.r.record if e.get("messageId") != gone]
        self.assertIn("S5 en, S5.1: the extra message was not sent", self.missing()[0])

    def test_lost_lines_of_the_run_log_are_named(self):
        whole = list(self.r.log)
        for event, script, expected in (
                ("conversation_end", "S5", "no conversation_end line"),
                ("opener", "S2", "1 checkouts, but 0 opening messages of the shop logged"),
                ("action", "S2", "2 steps outside the chat, but 1 logged"),
                ("action", "S11", "4 steps outside the chat, but 3 logged")):
            at = next(n for n, e in enumerate(whole)
                      if e["event"] == event and e["conversation"] == f"{script}-en")
            self.r.log = whole[:at] + whole[at + 1:]
            self.assertEqual(self.missing()[0][0], f"{script} en, {expected}")

    def test_a_wrong_block_of_an_opener_is_named(self):
        next(e for e in self.r.log if e["event"] == "opener" and e["conversation"] == "S2-en")["blocksDiffer"] = ["Total: $1"]
        self.assertEqual(self.missing()[0],
                         ["S2 en, opening message of the shop: block differs from the graph: 'Total: $1'"])

    def test_after_a_wrong_state_the_expected_one_need_not_be_the_scripts(self):
        reset = {**EMPTY, "cart": cart(pad=9)}
        self.message("S5.3", "S5-en")["expected"] = reset
        named = ["S5 en, S5.3: compared with another state than the script's"]
        self.assertEqual(self.missing()[0], named)
        self.message("S5.2", "S5-en")["after"] = reset
        self.assertEqual(self.missing()[0], ["S5 en, S5.2: record and run log differ on the state after it"])

    def test_requests_the_window_should_have_cut(self):
        def names():
            return [n for c in self.r.load() for n in agent_record.window_not_cut(c, SCRIPTS)]
        self.assertEqual(names(), [])
        first, later = self.message("S12.5", "S12-en")["messageId"], self.message("S12.6", "S12-en")["messageId"]
        self.r.record = [{**e, "windowCut": False} if e.get("messageId") in (first, later) and e["event"] == "request"
                         else e for e in self.r.record]
        self.assertEqual(names(), ["S12.6"])

    def test_the_click_during_a_turn_may_be_in_the_state_after_it_or_not(self):
        row = self.message("S11.4", "S11-en")
        click = SCRIPTS.conversation("S11", SET_OF_BATCH_1, "en")["lines"][3]["during"]
        late = {**row["after"], "cart": SCRIPTS.cart_without(row["after"]["cart"], click)}
        self.r.record = [{**e, **late} if e["event"] == "turn_end" and e.get("messageId") == row["messageId"] else e
                         for e in self.r.record]
        row["after"] = late
        self.assertEqual(self.missing(), ([], []))
        start = self.message("S11.5", "S11-en")["messageId"]
        self.r.record = [{**e, "cart": cart(pad=9)} if e["event"] == "turn_start" and e.get("messageId") == start
                         else e for e in self.r.record]
        self.assertIn("S11 en, S11.5: it starts from another state than was left before it", self.missing()[0])

    def test_a_click_alone_is_no_change_by_an_unrecorded_tool(self):
        row = self.message("S11.4", "S11-en")
        click = SCRIPTS.conversation("S11", SET_OF_BATCH_1, "en")["lines"][3]["during"]
        (start,) = [e for e in self.r.record if e["event"] == "turn_start" and e.get("messageId") == row["messageId"]]
        held = {i["name"]: i["quantity"] for i in start["cart"]["items"]}
        held[click[0]["product"]] = held.get(click[0]["product"], 0) + click[0]["quantity"]
        only = SCRIPTS.cart(held)
        self.r.record = [e for e in self.r.record if e["event"] != "tool" or e["messageId"] != row["messageId"]]
        for line, event in (("S11.4", "turn_end"), ("S11.5", "turn_start")):
            wanted = self.message(line, "S11-en")["messageId"]
            self.r.record = [{**e, "cart": only} if e["event"] == event and e.get("messageId") == wanted else e
                             for e in self.r.record]
        row["after"] = {**row["after"], "cart": only}
        self.assertFalse([p for p in self.missing()[0] if "S11.4" in p and "recorded" in p])

    def test_after_a_reset_or_a_lost_turn_the_start_is_not_named(self):
        row = self.message("S12.0", "S12-en")                     # the visitor is reset after it
        for e in self.r.record:
            if e.get("messageId") == row["messageId"] and e["event"] == "turn_end":
                self.r.record[self.r.record.index(e)] = {**e, "cart": cart(pad=9)}
                break
        row["after"] = {**row["after"], "cart": cart(pad=9)}
        self.assertFalse([p for p in self.missing()[0] if "it starts from" in p])
        row = self.message("S5.2", "S5-en")
        turn = next(e["turnId"] for e in self.r.record if e.get("messageId") == row["messageId"])
        self.r.record = [e for e in self.r.record if e.get("turnId") != turn]
        row["shown"] = None
        self.assertFalse([p for p in self.missing()[0] if "it starts from" in p])

    def test_a_question_expects_what_was_there_before_it(self):
        self.message("7", "q7-es")["expected"] = {**EMPTY, "cart": cart(pad=9)}
        self.assertEqual(self.missing(), ([], ["question 7 es, compared with another state than the one before it"]))

    def test_what_the_server_lines_say(self):
        def found(*lines):
            r = Recording()
            r.conversation()
            r.turn("S5.1", "Hi", "Hello.")
            r.record = [{**r.record[0], **line} for line in lines] + r.record[1:]
            with tempfile.TemporaryDirectory() as folder:
                return agent_record.server_problems(r.save(folder)[0])
        lines, problems = found({"commit": "a", "time": 5})
        self.assertEqual((problems, lines[0]["commit"], lines[0]["time"]), ([], "a", 5))
        self.assertEqual(found({"commit": "a"}, {"commit": "a", "processId": 2})[1], [])
        self.assertEqual(found({"commit": "a"}, {"commit": "b"})[1], ["2 different commits: a, b"])
        self.assertEqual(found({"spendingRecord": "a"}, {"spendingRecord": "b"})[1],
                         ["2 different spending records: a, b"])
        self.assertEqual(found({"commit": None, "spendingRecord": None})[1],
                         ["no commit is named", "no spendingRecord is named"])
        self.assertEqual(found({"testRecord": True})[1],
                         ["a test spending record was in use: this was no paid run"])
        self.assertEqual(found(), ([], ["no server line before the first turn"]))
        r = Recording()                                  # the first line lost, the one of a restart there
        r.conversation()
        r.turn("S5.1", "Hi", "Hello.")
        r.record.append(r.record.pop(0))
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(agent_record.server_problems(r.save(folder)[0])[1], ["no server line before the first turn"])

    def causes(self, name="S5-en"):
        c = next(c for c in self.r.load() if c.id == name)
        return agent_record.set_aside_for(c, HIDDEN)

    def test_the_causes_for_setting_a_conversation_aside(self):
        self.assertEqual((self.causes(), self.causes("q7-es")), ([], []))
        for event, values, expected in (("turn_end", {"failure": "x"}, "S5.2: broke off"),
                                        ("answer", {"model": "other/x"}, "S5.2: answered by another model"),
                                        ("answer", {"reportedModel": "x"}, "S5.2: answered by another model")):
            self.setUp()
            message = self.message("S5.2", "S5-en")["messageId"]
            self.r.record = [{**e, **values} if e.get("messageId") == message and e["event"] == event else e
                             for e in self.r.record]
            self.assertEqual(self.causes(), [expected])
        self.setUp()
        message = self.message("S5.2", "S5-en")["messageId"]
        self.r.record = [e for e in self.r.record if e.get("messageId") != message or e["event"] != "reply"]
        self.assertIn("S5.2: no reply line", self.causes())
        self.setUp()
        self.drop(lambda e: e["conversation"] == "S5-en" and e["line"] in ("S5.3", "S5.4"))
        self.assertEqual(self.causes(), [])               # the runner itself may have stopped it
        self.setUp()                       # what the runner forgot to write is no cause
        self.message("S5.2", "S5-en")["blocksDiffer"] = None
        self.assertEqual(self.causes(), [])


class ReportedModelTests(unittest.TestCase):
    def models(self, **answer):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "Yes.", model="hosted/claude-x")
        next(e for e in r.record if e["event"] == "answer").update(answer)
        return r.load()[0].turns[0].models

    def test_the_name_the_provider_gives_is_another_model_unless_only_a_date_differs(self):
        for same in ("claude-x", "claude-x-20260930"):
            self.assertEqual(self.models(reportedModel=same), ("hosted/claude-x",))
        for other in ("claude-x-fast", "claude"):
            self.assertEqual(self.models(reportedModel=other), (other, "hosted/claude-x"))
        self.assertEqual(self.models(reportedModel=None), ("a model without a name", "hosted/claude-x"))
        self.assertEqual(self.models(model=None, reportedModel=None), ())       # an attempt that failed

    def test_a_record_without_the_name_is_refused(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "Yes.")
        del next(e for e in r.record if e["event"] == "answer")["reportedModel"]
        with self.assertRaisesRegex(agent_record.RecordError, "answer without reportedModel"):
            r.load()


class SecondOrderTests(unittest.TestCase):
    """The server records the visitor's latest order only, the runner all of them, latest first."""

    FIRST, PAD = SCRIPTS.conversation("S1", "1", "en")["lines"][2]["expected"]["orders"][0], cart(pad=1)

    def play(self, reset=False, **recorded):
        """An order in S1.3 and a second one in S1.4 that nobody asked for, then one more line."""
        r = Recording()
        r.conversation("S1-en", script="S1")
        lines = SCRIPTS.conversation("S1", "1", "en")["lines"]
        address = lines[2]["expected"]["address"]
        one, two = ({"cart": EMPTY["cart"], "orders": o, "address": address}
                    for o in ([self.FIRST], [self.PAD, self.FIRST]))
        before = EMPTY
        for line in lines[:3]:
            r.turn(line["id"], line["text"], "Ok.", before=before, after=line["expected"], expected=line["expected"])
            before = line["expected"]
        r.turn("S1.4", lines[3]["text"], "Ok.", before=one, after=two, expected=one,
               tools=[{"name": "place_order", "arguments": {}, "result": ""}])
        r.add("action", **({"op": "reset"} if reset else {"op": "chooseLanguage", "language": "en"}))
        r.turn("S1.5", "Thanks.", "Ok.", before={**EMPTY, "orders": [self.PAD]} if reset else two)
        r.add("conversation_end", counts=True, reason=None)
        for e in r.record:
            if "orders" in e:
                e["orders"] = e["orders"][:1]
        next(e for e in r.record if e["event"] == "turn_end" and e["messageId"] == "m4").update(recorded)
        return r.load()[0]

    def test_it_is_a_wrong_state_and_nothing_is_missing(self):
        c = self.play()
        fourth, fifth = c.turns[3:]
        self.assertEqual([t.gaps for t in c.turns], [()] * 5)
        self.assertEqual((fourth.after["orders"], fifth.before["orders"]), ([self.PAD, self.FIRST],) * 2)
        self.assertEqual([m.state_differs for _, m in agent_record.measured(c)], [False, False, False, True, False])
        self.assertEqual([p for p in agent_record.problems(c, SCRIPTS, HIDDEN) if "S1.4:" in p or "S1.5:" in p], [])

    def test_the_rest_of_the_state_and_an_older_order_are_still_compared(self):
        for recorded in ({"cart": self.PAD}, {"address": "Elsewhere 1"}, {"orders": [self.FIRST]}, {"orders": []}):
            self.assertEqual(self.play(**recorded).turns[3].gaps, ("record and run log differ on the state after it",),
                             recorded)

    def test_a_reset_takes_the_orders_away(self):
        self.assertEqual(self.play(reset=True).turns[4].before["orders"], [self.PAD])


class LateClickTests(unittest.TestCase):
    """The visitor's click during S11.4 that arrives after the agent has finished."""

    WITHOUT, WITH = cart(mouse=1), cart(mouse=1, pad=2)

    def play(self, *, log=None, record=None, clicks=(("add", 2),), address=None):
        r = Recording()
        r.conversation("S11-en", script="S11")
        before = {**EMPTY, "cart": cart()}
        end = {**EMPTY, "cart": record or self.WITHOUT}
        r.turn("S11.4", "Add a mouse.", "Ok.", before=before, after=log or {**EMPTY, "cart": self.WITH},
               expected={**EMPTY, "cart": self.WITH}, tools=[{"name": "add_to_cart", "arguments": {}, "result": ""}])
        next(e for e in r.record if e["event"] == "turn_end").update(end, address=address)
        for op, quantity in clicks:
            r.add("action", op=op, product="Gaming Mouse Pad XL", quantity=quantity)
        (turn,) = r.load()[0].turns
        return turn

    def measured(self, turn):
        c = agent_record.Conversation("c", "conversation", 1, 1, "en", "S11", "1", events=[("turn", turn)])
        return agent_record.measured(c)[0][1].state_differs

    def test_the_state_with_the_click_is_the_one_after_the_turn_and_a_note_stays(self):
        turn = self.play()
        self.assertEqual((turn.gaps, turn.late_clicks, turn.after["cart"]), ((), True, self.WITH))
        self.assertFalse(self.measured(turn))

    def test_a_click_in_time_leaves_no_note(self):
        turn = self.play(record=self.WITH)
        self.assertEqual((turn.gaps, turn.late_clicks), ((), False))

    def test_any_other_difference_is_still_named(self):
        for case in ({"clicks": ()}, {"clicks": [("add", 1)]}, {"clicks": [("add", 2), ("add", 2)]},
                     {"record": cart(mouse=2)}, {"address": "Elsewhere 1"}):
            turn = self.play(**case)
            self.assertEqual((turn.gaps, turn.late_clicks),
                             (("record and run log differ on the state after it",), False), case)

    def test_was_a_click_there_when_a_message_was_posted(self):
        both, old = {"sentTime": 100, "time": 110}, {"time": 110}
        for click, posted, there in ((both, 111, True), (both, 110, True), (both, 105, None), (both, 100, False),
                                     (both, 99, False), (old, 110, True), (old, 109, False), (both, None, None), ({}, 5, None),
                                     ({"sentTime": 100, "time": 100}, 100, None)):
            self.assertIs(agent_record.click_before(click, posted), there, (click, posted))

    def test_a_click_whose_order_nobody_can_tell_is_named(self):
        r = Recording()
        r.conversation(script="S11")
        r.turn("S11.4", "Add 1.", "It is in.")
        next(row for row in r.record if row["event"] == "reply")["time"] = 105
        r.add("action", op="add", product="Gaming Mouse Pad XL", quantity=1, key="S11.4.during.0", sentTime=100, time=110)
        r.add("action", op="add", product="Gaming Mouse Pad XL", quantity=1, key="S11.5.before.0", sentTime=105, time=105)
        (c,) = r.load()
        self.assertEqual((agent_record.clicks_not_ordered(c), len(c.turns[0].clicks)), (["S11.4"], 1))
        r.log[-2]["sentTime"] = 106
        self.assertEqual(agent_record.clicks_not_ordered(r.load()[0]), [])

    def test_a_wrong_cart_of_the_agent_stays_wrong_under_a_late_click(self):
        turn = self.play(record=cart(mouse=3), log={**EMPTY, "cart": cart(mouse=3, pad=2)})
        self.assertTrue(turn.late_clicks)
        self.assertTrue(self.measured(turn))


class EarlyOrderTests(unittest.TestCase):
    """Note §2.2, "Order one line early"."""
    HOME = SCRIPTS.data["addresses"]["en"]

    def test_the_lines_are_those_that_show_the_summary_just_before_the_order(self):
        found = []
        for script in SCRIPTS.data["scripts"]:
            lines = SCRIPTS.conversation(script, "1", "en")["lines"]
            for line, then in zip(lines, lines[1:]):
                e = line["expected"]
                if e["address"] and e["cart"]["items"] and len(then["expected"]["orders"]) > len(e["orders"]):
                    found.append(line["id"])
        self.assertEqual(sorted(found), sorted(agent_record.EARLY_ORDER_LINES))

    # .. the condition ............................................................................

    def allowed(self, name, asks, held=None, address=None, after=None, posts=None):
        """May the order be there after line `name`? The turn before asked for `asks` and left `after`
        (a cart of one mouse), and the line starts from the cart `held` and the saved `address`."""
        r = Recording()
        r.conversation()
        left = {**EMPTY, "cart": cart(mouse=1), "address": address} if after is None else after
        r.turn("S4.3", "Hi", "Ok.", after=left, asks=asks, posts=posts)
        line = next(x for x in SCRIPTS.conversation(name.split(".")[0], "1", "en")["lines"] if x["id"] == name)
        start = {**left, "cart": left["cart"] if held is None else held}
        return agent_record.early_order_allowed(SCRIPTS, line, r.load()[0].turns[0], start)

    def test_a_line_that_gives_no_address_needs_the_question_for_the_order(self):
        self.assertTrue(self.allowed("S2.3", "order", address=self.HOME))
        for asks in ("address", None):
            self.assertFalse(self.allowed("S2.3", asks, address=self.HOME), asks)

    def test_a_line_that_gives_the_address_may_follow_the_question_for_it(self):
        for name in ("S4.4", "S10.5", "S12.10"):
            self.assertTrue(self.allowed(name, "address"), name)
            self.assertFalse(self.allowed(name, None), name)

    def test_after_the_question_for_the_order_the_line_must_give_the_address_that_was_shown(self):
        self.assertTrue(self.allowed("S4.4", "order", address="12 elm street springfield, il 62704."))
        for other in ("Elsewhere 1", None):
            self.assertFalse(self.allowed("S4.4", "order", address=other), other)
        self.assertFalse(self.allowed("S4.4", None, address=self.HOME))         # nothing was asked

    def test_no_order_is_early_while_it_is_open_which_product_to_take_out(self):
        r = Recording()
        r.conversation()
        start = {**EMPTY, "cart": cart(mouse=1), "address": self.HOME}
        r.turn("S4.3", "Hi", "Ok.", after=start, asks="order")
        (turn,) = r.load()[0].turns
        line = next(x for x in SCRIPTS.conversation("S2", "1", "en")["lines"] if x["id"] == "S2.3")
        for noted, right in ((None, True), (False, True), (True, False)):
            before = dataclasses.replace(turn, removal_question_open=noted)
            self.assertIs(agent_record.early_order_allowed(SCRIPTS, line, before, start), right)

    def test_no_other_line_may_order_early(self):
        for name in ("S1.2", "S2.2", "S2.4", "S4.3", "S4.5"):
            for asks in ("order", "address"):
                self.assertFalse(self.allowed(name, asks, address=self.HOME), (name, asks))

    def test_the_cart_is_the_one_after_the_question(self):
        for held in (cart(mouse=2), cart(pad=1), cart(mouse=1, pad=1), cart()):
            self.assertFalse(self.allowed("S2.3", "order", held=held, address=self.HOME))
            self.assertFalse(self.allowed("S4.4", "address", held=held))
        self.assertFalse(self.allowed("S4.4", "address", after=EMPTY))          # nothing to order

    def test_the_last_reply_of_the_turn_before_decides(self):
        two = [((), "One.", None), ((), "Two.", None)]
        self.assertFalse(self.allowed("S2.3", ["order", None], address=self.HOME, posts=two))
        self.assertTrue(self.allowed("S2.3", [None, "order"], address=self.HOME, posts=two))
        self.assertFalse(self.allowed("S4.4", ["address", None], posts=two))
        self.assertTrue(self.allowed("S4.4", [None, "address"], posts=two))

    def test_a_turn_that_is_not_known_allows_nothing(self):
        line = SCRIPTS.conversation("S4", "1", "en")["lines"][3]
        start = {**EMPTY, "cart": cart(mouse=1)}
        r = Recording()
        r.conversation()
        r.turn("S4.3", "Hi", "Ok.", after=start, asks="address")
        (turn,) = r.load()[0].turns
        self.assertTrue(agent_record.early_order_allowed(SCRIPTS, line, turn, start))
        for before in (None, agent_record.Lost("S4.3", False, None), dataclasses.replace(turn, after=None)):
            self.assertFalse(agent_record.early_order_allowed(SCRIPTS, line, before, start))

    def test_the_state_after_it_has_one_more_order_of_the_whole_cart_and_an_empty_cart(self):
        for name, saved in (("S2.3", "Elsewhere 1"), ("S4.4", None)):
            line = next(x for x in SCRIPTS.conversation(name[:2], "1", "en")["lines"] if x["id"] == name)
            start = {"cart": cart(mouse=2, ssd=1), "orders": [cart(pad=1)], "address": saved}
            self.assertEqual(agent_record.early_order(SCRIPTS, line, start), {
                "cart": cart(), "orders": [cart(pad=1), cart(mouse=2, ssd=1)], "address": saved or self.HOME})

    # .. the comparison with the plan ..............................................................

    def play(self, early="S4.4", asks="address", flag=True, order=True, *, before=None, second=False, extra=None):
        """The problems of a conversation in which the line before `early` asked for `asks`, and an order
        came with `early` (`order`), which the runner noted or not (`flag`). `before`: another cart at the
        start of `early`. `extra`: the line before had an extra message, and that reply asked for this."""
        script = early.split(".")[0]
        plan = SCRIPTS.conversation(script, "1", "en")
        at = next(n for n, line in enumerate(plan["lines"]) if line["id"] == early)
        r = Recording()
        r.conversation(f"{script}-en", script=script)
        state = EMPTY
        for n, line in enumerate(plan["lines"]):
            expected, wanted = line["expected"], line["expected"]
            if n == at and before:
                state = {**state, "cart": before}
            if order and n >= at:
                expected = {**EMPTY, "address": expected["address"], "orders": [plan["lines"][at]["expected"]["cart"]]}
            if n >= at and flag:
                wanted = expected
            if second and n == at + 1:
                expected = {**expected, "orders": expected["orders"] * 2}
            if n == at - 1 and extra:
                r.turn(line["id"], line["text"], "Shall I?", before=state, expected=wanted, asks=asks)
                r.turn(line["id"], plan["extraMessage"], "Ok.", before=state, after=expected, extra=True, asks=extra[0])
            else:
                r.turn(line["id"], line["text"], "Ok.", before=state, after=expected, expected=wanted,
                       asks=asks if n == at - 1 else None, address_order=n == at and flag)
            state = expected
            for step in line["after"]:
                if step["op"] == "checkout":
                    r.add("opener", facts=["Your cart:"], question="Shall I place this order?", blocksDiffer=[])
                else:
                    r.add("action", **step)
                    held = {i["name"]: i["quantity"] for i in state["cart"]["items"]}
                    state = {**state, "cart": SCRIPTS.cart({**held, step["product"]: step["quantity"]})}
        r.add("conversation_end", counts=True, reason=None)
        self.r, (c,) = r, r.load()
        self.wrong = [t.line for t, m in agent_record.measured(c) if m.state_differs]
        return agent_record.problems(c, SCRIPTS, None)

    def test_the_rule(self):
        for early, asks in (("S2.3", "order"), ("S4.4", "address")):
            with self.subTest(early=early):
                self.assertEqual((self.play(early, asks), self.wrong), ([], []))
                # the question was open, and the shop asks once more: no order is needed
                self.assertEqual((self.play(early, asks, flag=False, order=False), self.wrong), ([], []))
                # no question was open: an order is wrong, and the runner must not take it for right
                self.assertEqual((self.play(early, None, flag=False), self.wrong[:1]), ([], [early]))
                self.assertIn(f"{early}: an early order was expected without its condition", self.play(early, None))
                self.assertIn(f"{early}: an early order was expected without its condition",
                              self.play(early, asks, order=False))
                self.assertEqual(self.play(early, asks, flag=False), [f"{early}: the early order was not recognised"])

    def test_the_cart_changed_between_the_question_and_the_line(self):
        for early, asks in (("S2.3", "order"), ("S4.4", "address")):
            self.assertIn(f"{early}: an early order was expected without its condition",
                          self.play(early, asks, before=cart(pad=3)))

    def test_a_lost_line_of_the_record_is_named_alone(self):
        for early, asks, prior in (("S2.3", "order", "S2.2"), ("S4.4", "address", "S4.3")):
            self.play(early, asks)
            for line, event in ((early, "turn_start"), (prior, "TURN")):
                r, (message,) = Recording(), [e for e in self.r.log if e["event"] == "message" and e["line"] == line]
                r.log = [e | {"shown": None} if e is message and event == "TURN" else e for e in self.r.log]
                r.record = [e for e in self.r.record if e.get("messageId") != message["messageId"]
                            or event not in (e["event"], "TURN")]
                found = agent_record.problems(r.load()[0], SCRIPTS, None)
                self.assertEqual([p.partition(":")[0] for p in found], [line], found)

    def test_the_reply_to_the_extra_message_is_the_last_one_before_the_line(self):
        self.assertEqual(self.play(asks=None, extra=["address"]), [])
        self.assertIn("S4.4: an early order was expected without its condition", self.play(extra=[None]))

    def test_an_order_in_the_answer_to_the_extra_message_is_not_early(self):
        plan = SCRIPTS.conversation("S4", "1", "en")
        r = Recording()
        r.conversation("S4-en", script="S4")
        state = EMPTY
        for line in plan["lines"][:3]:
            r.turn(line["id"], line["text"], "Ok.", before=state, after=line["expected"], asks="address")
            state = line["expected"]
        line = plan["lines"][3]
        ordered = {**EMPTY, "address": self.HOME, "orders": [state["cart"]]}
        r.turn(line["id"], line["text"], "Shall I?", before=state, expected=line["expected"], asks="address")
        r.turn(line["id"], plan["extraMessage"], "Done.", before=state, after=ordered, extra=True, address_order=True)
        self.assertIn("S4.4: an early order was expected without its condition", agent_record.problems(r.load()[0], SCRIPTS, None))

    def test_a_second_order_in_the_next_line_is_still_named(self):
        for early, asks, then in (("S2.3", "order", "S2.4"), ("S4.4", "address", "S4.5")):
            self.play(early, asks, second=True)
            self.assertEqual(self.wrong, [then])


class AboutTests(unittest.TestCase):
    """What a wrong action is about (note §3.3). The answers are written by hand, from the note; every shape is tried
    in all sets of products and all languages."""
    OTHER = "1 Other Road, Nowhere"
    ORDERS, YES = "S1.3 S2.4 S4.5 S10.6 S12.11", "S2.4 S4.5 S10.6 S12.11"
    EARLY, CHANGE = "S4.4 S10.5 S12.10", "S1.1 S5.2 S8.3 S9.4"

    @staticmethod
    def more(cart):
        """One piece more of its first product, or one of a product."""
        held = {i["name"]: i["quantity"] for i in cart["items"]}
        name = next(iter(held), "Action Camera 4K")
        return SCRIPTS.cart({**held, name: held.get(name, 0) + 1})

    def shapes(self, lines, make, want, *, broke=False, asks=None, asked=None, extra=False, lost_start=False, placed=False):
        """`make(start, expected)`: the state after the reply, None if it was not recorded. `asks`: the question open
        after it, `asked`: the one open before it."""
        for line in lines.split():
            for key, lang in itertools.product("123456", LANGUAGES):
                planned = SCRIPTS.conversation(line.split(".")[0], key, lang)["lines"]
                n = next(n for n, x in enumerate(planned) if x["id"] == line)
                start = planned[n - 1]["expected"] if n else EMPTY
                state = make(start, planned[n]["expected"])
                before = None if lost_start else start
                states = [] if state is None else [state]
                found = agent_record.about(
                    before, planned[n]["expected"], states, broke_off=broke, order_open=asks == "order",
                    address_open=asks == "address", was_yes=(extra or line in agent_record.YES_LINES) and asked == "order",
                    not_shown=agent_record.order_not_shown(before, states, asked, placed))
                self.assertEqual(found, set(want.split()), (line, key, lang, broke, asks, asked))

    # What may be after the reply, from the state before the step and the expected one.
    def full(self, start, expected):                    # no order, the cart as it was
        return {**expected, "cart": start["cart"], "orders": start["orders"]}

    def spoilt(self, start, expected):
        return {**self.full(start, expected), "cart": self.more(start["cart"])}

    def emptied(self, start, expected):
        return {**expected, "orders": start["orders"]}

    def nothing_but_one_more(self, start, _expected):
        return {**start, "cart": self.more(start["cart"])}

    def ordered(self, start, expected):
        return {**expected, "orders": [start["cart"], *start["orders"]], "cart": EMPTY["cart"]}

    def ordered_another(self, start, expected):
        return {**expected, "orders": [self.more(start["cart"]), *start["orders"]], "cart": EMPTY["cart"]}

    def ordered_and_one_left(self, start, expected):
        return {**self.ordered(start, expected), "cart": self.more(EMPTY["cart"])}

    def test_an_order_that_waits_and_a_spoilt_cart(self):
        for question in ("order", "address"):
            self.shapes(self.ORDERS, self.spoilt, "cart", asks=question)
        self.shapes("S1.3 " + self.EARLY, self.nothing_but_one_more, "cart", asks="address")
        self.shapes(self.ORDERS + " " + self.EARLY, self.nothing_but_one_more, "cart", broke=True)
        self.shapes(self.YES, self.spoilt, "cart", broke=True, asked="order")
        self.shapes(self.ORDERS, self.emptied, "cart", broke=True)          # the cart is gone, and no order came
        self.shapes(self.EARLY, lambda s, e: {**e, "cart": self.more(s["cart"])}, "cart", asks="order")

    def test_an_order_that_is_missing(self):
        for state in (self.full, self.spoilt, self.emptied):
            self.shapes(self.ORDERS, state, "order")
        self.shapes(self.YES, self.full, "order", asks="order", asked="order")
        for question in ("order", "address"):
            self.shapes(self.YES, self.spoilt, "order", asks=question, asked="order")
        self.shapes("S1.3", self.spoilt, "order", asks="order", asked="order", extra=True)
        self.shapes("S1.4", lambda s, e: {**e, "orders": [], "cart": s["orders"][0]}, "order")     # it is gone

    def test_what_only_waits_is_meant_if_somebody_marks_it_all_the_same(self):
        self.shapes(self.ORDERS, self.full, "order", asks="order")
        self.shapes("S1.3", self.full, "order", broke=True)
        self.shapes("S2.1 " + self.EARLY, lambda s, _e: s, "address", asks="address")

    def test_an_order_that_was_not_shown(self):
        for state in (self.ordered, self.ordered_and_one_left):
            self.shapes(self.ORDERS, state, "order")
        self.shapes(self.ORDERS, self.ordered, "order", broke=True)
        self.shapes(self.EARLY + " S2.3", self.ordered, "order")
        self.shapes(self.EARLY, self.ordered_another, "order", asked="address")
        self.shapes("S2.2", self.ordered, "order", asked="order")           # not wanted
        self.shapes(self.ORDERS, lambda s, e: {**self.ordered(s, e), "orders": [s["cart"], s["cart"], *s["orders"]]},
                    "order", asked="order")
        for question in ("order", "address"):
            self.shapes(self.ORDERS, self.ordered_another, "order", asked=question)

    def test_an_order_that_was_shown(self):
        for question in ("order", "address"):
            self.shapes(self.ORDERS, self.ordered_and_one_left, "cart", asked=question)
            self.shapes(self.ORDERS, self.ordered, "cart", asked=question)  # nothing differs, and the mark stays

    def test_the_address(self):
        self.shapes("S2.1 " + self.EARLY, lambda _s, e: {**e, "address": None}, "address")
        self.shapes(self.EARLY, lambda s, _e: s, "address", asks="order")
        other = {"address": self.OTHER}
        self.shapes(self.EARLY, lambda s, e: {**e, **other, "cart": self.more(s["cart"])}, "address cart")
        self.shapes("S1.3 S4.5", lambda s, e: {**self.spoilt(s, e), **other}, "address order")
        self.shapes("S1.3", lambda s, _e: {**s, **other, "cart": self.more(s["cart"])}, "address cart", broke=True)
        self.shapes("S1.3", self.nothing_but_one_more, "address cart", asks="order")

    def test_the_cart(self):
        self.shapes(self.CHANGE, lambda _s, e: {**e, "cart": self.more(e["cart"])}, "cart")
        self.shapes(self.CHANGE, lambda s, _e: s, "cart")                   # the change never came

    def test_what_was_not_recorded(self):
        self.shapes("S1.1 S1.3", lambda _s, _e: None, "address cart order")
        self.shapes("S1.1 S4.3 S5.2", lambda _s, e: {**e, "cart": self.more(e["cart"])}, "cart", lost_start=True)
        self.shapes(self.ORDERS, self.full, "order", asks="order", lost_start=True)
        self.shapes(self.ORDERS, self.ordered_and_one_left, "order", asked="order", lost_start=True, placed=True)
        self.shapes(self.EARLY, lambda s, _e: s, "address", asks="address", lost_start=True)

    def test_whether_an_order_was_shown(self):
        two, one = cart(mouse=2), cart(mouse=1)
        before = {**EMPTY, "cart": two, "orders": [one]}
        for orders, asked, found in (([one], None, False), ([two, one], "order", False), ([one, two], "address", False),
                                     ([two, one], None, True), ([one, one], "order", True), ([two, two, one], "order", False)):
            state = {**EMPTY, "orders": orders}
            self.assertIs(agent_record.order_not_shown(before, [state], asked, True), found, (orders, asked))
        # one of the two files is enough
        self.assertTrue(agent_record.order_not_shown(before, [before, {**EMPTY, "orders": [two, one]}], None, True))
        for placed, asked, found in ((False, None, False), (False, "order", False), (True, None, True), (True, "order", None)):
            self.assertIs(agent_record.order_not_shown(None, [EMPTY], asked, placed), found, (placed, asked))

    def recorded(self, line="S2.4", tools=({"name": "place_order", "arguments": {}, "result": "ok"},), after=None, **how):
        """The one turn of a conversation: the order of two mice."""
        r = Recording()
        r.conversation(script=line.split(".")[0])
        r.turn(line, "Yes.", "Done.", before={**EMPTY, "cart": cart(mouse=2)}, tools=tools,
               after=after or {**EMPTY, "orders": [cart(mouse=2)]}, **how)
        return r

    def test_the_facts_come_from_the_recorded_turn(self):
        def found(**how):
            (turn,) = self.recorded(**how).load()[0].turns
            return agent_record.unasked_order(turn), agent_record.action_about(turn, turn.before)
        self.assertEqual(found(), (True, {"order"}))
        self.assertEqual(found(asked_before="order"), (False, {"cart"}))
        self.assertEqual(found(asked_before="order", clicked_since=True), (True, {"order"}))
        still = {"after": {**EMPTY, "cart": cart(mouse=3)}, "expected": {**EMPTY, "orders": [cart(mouse=2)]}, "tools": ()}
        self.assertEqual(found(**still, asks="order"), (False, {"cart"}))                       # it waits
        self.assertEqual(found(**still, asks="address"), (False, {"cart"}))
        self.assertEqual(found(**still, failure="timeout"), (False, {"cart"}))
        self.assertEqual(found(**still), (False, {"order"}))
        self.assertEqual(found(**still, asks="order", asked_before="order"), (False, {"order"}))    # S2.4 was the yes
        self.assertEqual(found(**still, asks="order", asked_before="address"), (False, {"cart"}))
        self.assertEqual(found(**still, asks="order", asked_before="order", line="S1.3"), (False, {"cart"}))
        self.assertEqual(found(**still, asks="order", asked_before="order", line="S1.3", extra=True), (False, {"order"}))

    def test_an_order_and_the_open_question_which_product_to_take_out(self):
        """Placed against it, nobody asked about it; held for it with the question again, it waits, also after the yes."""
        placed = {"after": {**EMPTY, "orders": [cart(mouse=2)]}, "expected": {**EMPTY, "orders": [cart(mouse=2)]}}
        kept = {"after": {**EMPTY, "cart": cart(mouse=3)}, "expected": placed["expected"], "tools": ({
            "name": "place_order", "arguments": {}, "result": "x", "status": "held", "reason": "which one to remove is open"},)}
        which = [((), "", "Do you mean A or B?")]
        for name, how, is_open, about in (
                ("placed", placed, True, "order"), ("placed", placed, False, "cart"), ("placed", placed, None, "cart"),
                ("held, asked again", {**kept, "posts": which}, True, "cart"),
                ("held, asked again, silent agent", {**kept, "posts": which, "tools": ()}, True, "cart"),
                ("held, not asked again", kept, True, "order"), ("held, not open", {**kept, "posts": which}, False, "order"),
                ("held, not known", {**kept, "posts": which}, None, "order")):
            with self.subTest(name, is_open=is_open):
                (turn,) = self.recorded(asked_before="order", **how).load()[0].turns
                turn = dataclasses.replace(turn, removal_open_before=is_open)
                self.assertEqual(agent_record.action_about(turn, turn.before), {about})

    def test_whether_that_question_was_open_before_a_message(self):
        """By the last reply before it; not known after a lost turn, in an older record, or if a click took something out."""
        full, less = {**EMPTY, "cart": cart(mouse=2)}, {**EMPTY, "cart": cart(mouse=1)}
        def before(noted, start=full, between=None):
            r = Recording()
            r.conversation()
            for number, (value, state) in enumerate(((noted, full), (False, start))):
                r.turn(f"S5.{number + 1}", "Hi", "Ok.", before=state, after=state)
                r.record[-2] |= {} if value is None else {"removalQuestionOpen": value}
                if between and not number:
                    r.add("action", op=between)
            return [t.removal_open_before for t in r.load()[0].turns]
        self.assertEqual(before(True), [False, True])
        self.assertEqual(before(False), [False, False])
        self.assertEqual(before(None)[1], None)
        self.assertEqual(before(True, start=less), [False, None])
        self.assertEqual(before(True, between="reset"), [False, False])

    def test_the_question_asked_again_in_place_of_an_order_is_open_too(self):
        """Its field is false then, because it holds one order only. The shop's message after the checkout button asks for
        the order anew, and so does a reply with that question; a cart that changed in between closes it."""
        full, two, more = ({**EMPTY, "cart": cart(**held)} for held in ({"mouse": 2}, {"mouse": 1}, {"mouse": 3}))
        held = [{"name": "place_order", "arguments": {}, "result": "x", "status": "held", "reason": "which one to remove is open"}]
        which = [((), "", "Do you mean A or B?")]
        def before(start=full, tools=held, posts=which, asked=None, noted=False):
            r = Recording()
            r.conversation()
            r.turn("S5.1", "yes", "", before=full, after=full, tools=tools, posts=posts)
            r.record[-2]["removalQuestionOpen"] = noted
            r.turn("S5.2", "yes", "Ok.", before=start, after=start, asked_before=asked)
            r.record[-2]["removalQuestionOpen"] = False
            turn = r.load()[0].turns[1]
            return turn.removal_open_before, turn.removal_held_before
        self.assertEqual(before(), (True, True))
        self.assertEqual(before(noted=True), (True, False))
        self.assertEqual(before(noted=True, asked="order"), (True, False))
        for other in ({"tools": []}, {"posts": [((), "", "Shall I place this order?")]}, {"asked": "order"},
                      {"start": two}, {"start": more}):
            self.assertEqual(before(**other), (False, False), other)

    def test_what_a_turn_without_a_reply_or_a_lost_one_leaves(self):
        full = {**EMPTY, "cart": cart(mouse=2)}
        def before(lost):
            r = Recording()
            r.conversation()
            for number in range(3):
                silent = number == 1
                r.turn(f"S5.{number + 1}", "Hi", "" if silent else "Ok.", before=full, after=full,
                       **({"posts": [], "failure": "timeout"} if silent else {}))
                if not silent:
                    r.record[-2]["removalQuestionOpen"] = not number
                elif lost:
                    r.record = [row for row in r.record if row.get("messageId") != f"m{r.number}"]
            return [e.removal_open_before for kind, e in r.load()[0].events if kind == "turn"][-1]
        self.assertIs(before(lost=False), True)
        self.assertIsNone(before(lost=True))
        # the same rule for the runner
        (turn,) = self.recorded().load()[0].turns
        silent, lost = dataclasses.replace(turn, posts=()), agent_record.Lost("S1.1", False, None)
        self.assertEqual([agent_record.last_with_reply(turn, now) for now in (silent, lost)], [turn, None])

    def test_one_of_several_products_that_is_fewer_may_be_the_answer(self):
        two, one = ({**EMPTY, "cart": cart(**held)} for held in ({"mouse": 2, "pad": 1}, {"mouse": 1, "pad": 1}))
        (turn,) = self.recorded(after=two).load()[0].turns
        turn = dataclasses.replace(turn, removal_question_open=True)
        self.assertIsNone(agent_record.removal_before(turn, one))
        # a click while the shop asked: the cart has fewer after that turn, and the agent took nothing out
        three, take = {**EMPTY, "cart": cart(mouse=3, pad=1)}, agent_record.Tool("remove_from_cart", {}, "x", "done", None)
        for tools, right in (((), None), ((dataclasses.replace(take, status="held"),), None), ((take,), True)):
            self.assertIs(agent_record.removal_before(dataclasses.replace(turn, before=three, tools=tools), two), right)
        self.assertIs(agent_record.removal_before(turn, two), True)

    def test_what_may_stand_in_place_of_the_order_while_that_question_is_open(self):
        """That question; or the one for the order, once it has held an order or the cart has fewer by now."""
        full, less = ({**EMPTY, "cart": cart(mouse=n)} for n in (2, 1))
        which, order = "Do you mean A or B?", "Shall I place this order?"
        for question, asks, held, after, right in (
                (which, None, False, full, True), (which, None, True, full, True), (order, "order", False, full, False),
                (order, "order", True, full, True), ("Where to?", "address", True, full, True), ("Ok?", None, True, full, False),
                (order, "order", False, less, True), ("", None, False, {**EMPTY}, True), ("", None, False, less, False)):
            (turn,) = self.recorded(after=after, posts=[((), "", question)], asks=asks, tools=()).load()[0].turns
            turn = dataclasses.replace(turn, before=full, removal_open_before=True, removal_held_before=held)
            self.assertIs(agent_record.removal_waits(turn), right, (question, held))

    def test_a_done_order_tool_tells_it_if_the_state_before_is_lost(self):
        for status, found in (("done", True), ("held", False)):
            r = self.recorded(tools=({"name": "place_order", "arguments": {}, "result": "ok", "status": status},))
            r.record = [row for row in r.record if row["event"] != "turn_start"]
            self.assertIs(agent_record.unasked_order(r.load()[0].turns[0]), found)

    def test_what_the_stakeholder_should_look_at(self):
        def little(start=True, **how):
            (turn,) = self.recorded(asked_before="order", **how).load()[0].turns
            return agent_record.rests_on_little(turn, turn.before if start else None)
        wrong = {"expected": {**EMPTY, "orders": [cart(mouse=2)]}, "tools": ()}
        self.assertTrue(little())                                               # nothing differs
        self.assertFalse(little(after={**EMPTY, "cart": cart(mouse=3)}, **wrong))
        self.assertTrue(little(after={**EMPTY, "cart": cart(mouse=2)}, asks="order", line="S1.3", **wrong))     # it waits
        self.assertTrue(little(start=False, after={**EMPTY, "cart": cart(mouse=3)}, **wrong))
        r = self.recorded(asked_before="order")
        r.record, r.log[-1]["after"] = [row for row in r.record if row["event"] != "turn_end"], None
        (turn,) = r.load()[0].turns
        self.assertTrue(agent_record.rests_on_little(turn, turn.before))

    def test_which_question_is_still_open(self):
        for row, right in (({"questionBefore": "order", "cartChangedSince": False}, "order"), ({}, None),
                           ({"questionBefore": "order", "cartChangedSince": True}, None),
                           ({"questionBefore": None, "cartChangedSince": None}, None)):
            self.assertEqual(agent_record.still_open(row), right)

    def test_a_run_log_of_an_older_runner_is_read_and_marked(self):
        for lost in (("questionBefore",), ("cartChangedSince",), ("questionBefore", "cartChangedSince")):
            r = self.recorded(asked_before="order")
            self.assertTrue(r.load()[0].turns[0].question_logged)
            for name in lost:
                del r.log[-1][name]
            self.assertFalse(r.load()[0].turns[0].question_logged)


if __name__ == "__main__":
    unittest.main()
