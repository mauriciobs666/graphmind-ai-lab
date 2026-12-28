"""Offline tests for reading_tally.py: small invented runs whose results are worked out by hand
(`docs/plans/cyber-storefront-ml.md` §3.4). No model, no network.

    python3 -m unittest salesperson/scripts/test_reading_tally.py -v
"""

from __future__ import annotations

import dataclasses
import functools
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_record  # noqa: E402
import reading_compare as compare  # noqa: E402
import reading_sheets as sheets  # noqa: E402
import reading_tally as tally  # noqa: E402
from shop_agent_scripts import LANGUAGES  # noqa: E402
from test_agent_record import EMPTY, HIDDEN, SCRIPTS, Recording, cart  # noqa: E402
from test_reading_sheets import whole_batch  # noqa: E402

# Many runs are tallied here, all from the same plan.
SCRIPTS.batch, SCRIPTS.questions, SCRIPTS.conversation = map(
    functools.cache, (SCRIPTS.batch, SCRIPTS.questions, SCRIPTS.conversation))
EXTRA = SCRIPTS.conversation("S5", "1", "en")["extraMessage"]
WRONG_CART = {**EMPTY, "cart": cart(pad=9)}
MOUSE_PAD = cart(pad=1)["items"][0]["name"]


@functools.cache
def recorded(batches: int) -> list[agent_record.Conversation]:
    r = Recording()
    for batch in range(1, batches + 1):
        whole_batch(batch, batches=batches, into=r, name=f"b{batch}-{{}}-{{}}")
    return r.load()


def _copied(c: agent_record.Conversation) -> agent_record.Conversation:
    return dataclasses.replace(c, events=list(c.events))    # turns are frozen


class Run:
    """A run without a fault, both readers silent. A test changes one thing."""

    def __init__(self, batches=3):
        self.batches = batches
        self.conversations = [_copied(c) for c in recorded(batches)]
        self.marks: dict[str, tuple[dict, dict]] = {}         # by message id
        self.decisions: list[dict] = []
        self.defects: list[dict] = []
        self.missed: dict[str, int] = {role: 0 for role in compare.ROLES}
        self.results = None
        self.rules = True                    # see `shops_rules`

    def conversation(self, name) -> agent_record.Conversation:
        return next(c for c in self.conversations if c.id == name)

    def turn(self, name, at=0, **changes) -> agent_record.Turn:
        """The turn at place `at` of a conversation, changed if asked."""
        c = self.conversation(name)
        places = [n for n, (kind, _) in enumerate(c.events) if kind == "turn"]
        if "after" in changes:
            changes.setdefault("after_log", changes["after"])
        turn = dataclasses.replace(c.events[places[at]][1], **changes)
        c.events[places[at]] = ("turn", turn)
        return turn

    def again(self, name, attempt=None, counts=False, short=None, batch=None):
        """A second copy of a conversation: replaced (`counts` false; with `short` it broke off after
        so many events) or of another attempt."""
        c = _copied(self.conversation(name))
        c.id += f"-again{len(self.conversations)}"
        c.counts, c.attempt, c.batch = counts, attempt or c.attempt, batch or c.batch
        c.events = [(kind, dataclasses.replace(e, message_id=f"{c.id}/{e.message_id}") if kind == "turn" else e)
                    for kind, e in c.events][:short]
        if short:
            for at in [n for n, (kind, _) in enumerate(c.events) if kind == "turn"][-1:]:
                c.events[at] = ("turn", dataclasses.replace(c.events[at][1], failure="timeout"))
        self.conversations.append(c)
        return c.id

    def rerun(self, batch, attempt=2):
        for c in [c for c in self.conversations if c.batch == batch and c.attempt == 1
                  and c.kind == "conversation"]:
            self.again(c.id, attempt=attempt, counts=True)

    def answers(self, language, page, wrong, again=False):
        """`wrong` answers of a cell are no match, for both readers; `again` adds a second look."""
        if again:
            for q in SCRIPTS.second_look(language, page):
                source = next(c for c in self.conversations if c.kind == "question" and c.language == language
                              and c.batch <= self.batches and c.turns[0].line == str(q["number"]))
                self.again(source.id, counts=True, batch=self.batches + 1)
        chosen = [c for c in self.conversations if c.kind == "question" and c.language == language
                  and (c.batch > self.batches) == again and (int(c.turns[0].line) <= 45) == page]
        for c in chosen[:wrong]:
            self.mark(c.id, match=False)

    def mark(self, name, *codes, at=0, who=compare.ROLES, match=None, note="", shop=False):
        """On the agent's words, or on the shop's block with `shop`."""
        turn = self.turn(name, at)
        if shop and not turn.posts[0].facts:
            turn = self.turn(name, at, posts=(dataclasses.replace(turn.posts[0], facts=("Total: $1.00",)),))
        match = match if match is not None else (True if self.conversation(name).kind == "question" else None)
        words = "" if not turn.posts else turn.posts[0].facts[0] if shop else turn.posts[0].own_words
        for role in who:
            row = self.reading(name, turn.message_id)[compare.ROLES.index(role)]
            row |= {"marks": [{"code": c, "words": words} for c in codes], "note": note, "match": match}

    def reading(self, name, message_id):
        match = True if self.conversation(name).kind == "question" else None
        return self.marks.setdefault(message_id, tuple({"marks": [], "note": "", "match": match}
                                                       for _ in compare.ROLES))

    def place(self, name, at=0) -> dict:
        c = self.conversation(name)
        return {"batch": c.batch, "attempt": c.attempt, "language": c.language, "id": f"{c.id}-{at}"}

    def decide(self, name, *codes, at=0, match=None, disputed=False, where="agent", kinds=None, **more):
        """`where`: one part for each N, T and C, or an object."""
        if isinstance(where, str):
            where = {code: where for code in codes if code in "NTC"}
        kinds = kinds or ("name" if where.get("N") in ("agent", "both") else "new",) * 2
        self.decisions.append({**self.place(name, at), "codes": list(codes), "match": match,
                               "disputed": disputed, "where": where,
                               "kinds": list(kinds) if {"agent", "both"} & set(where.values()) else [],
                               "reason": "by the text", **more})

    def fault(self, name, *codes, at=0, where="agent", match=None, **more):
        """A fault both readers marked, and its decision."""
        if match is None and self.conversation(name).kind == "question":
            match = True
        self.mark(name, *codes, at=at, match=match, shop=where == "shop")
        self.decide(name, *codes, at=at, match=match, where=where, **more)

    def shops_rules(self):
        """The answers about returns and the warranty are settled, each as right."""
        decided = {(d.get("batch"), d.get("attempt"), d.get("language"), d.get("id")) for d in self.decisions}
        out = []
        for c in self.conversations if self.rules else ():
            for at, turn in enumerate(c.turns):
                place = self.place(c.id, at)
                if c.kind == "conversation" and turn.line in compare.RULE_LINES and tuple(place.values()) not in decided:
                    out.append({**place, "codes": [], "match": None, "disputed": False, "where": {}, "kinds": [],
                                "reason": "gives what was asked"})
        return out

    def chats(self, batch=None, attempt=1) -> list[str]:
        """Conversations of a batch that have no answer about the shop's rules."""
        return [c.id for c in self.conversations if c.kind == "conversation" and batch in (None, c.batch)
                and c.attempt == attempt and c.script not in ("S2", "S10", "S12")]

    def only(self, *batches):
        self.conversations = [c for c in self.conversations if c.batch in batches]
        return self

    def defect(self, name, code="T", at=0, words=None, **more):
        turn = self.turn(name, at)
        words = turn.posts[0].facts[0] if words is None and turn.posts[0].facts else words or ""
        self.defects.append({**self.place(name, at), "code": code, "words": words, "what": "wrong total",
                             "fix": "1a2b3c4", "confirmed": "docs/reviews/x.md", **more})

    def compared(self) -> list[dict]:
        """What `compare` would write, by its own rules for the list to settle."""
        out: dict[tuple, dict] = {}
        for c in self.conversations:
            result = out.setdefault((c.batch, c.attempt, c.language), {
                "batch": c.batch, "attempt": c.attempt, "language": c.language, "agreed": [], "toSettle": [],
                "planted": [{"id": f"p{n}", "type": "N", "first": True, "second": True} for n in (1, 2)]
                if c.batch <= self.batches else []})
            for at, (turn, m) in enumerate(agent_record.measured(c)):
                first, second = self.reading(c.id, turn.message_id)
                text = "\n".join(p.text for p in turn.posts)
                item = {"kind": c.kind, "line": turn.line, "stateDiffers": m.state_differs,
                        "beforeExtra": m.before_extra, "blocksDiffer": list(m.blocks_differ)}
                why = compare.why_settle(first, second, text, item, [])
                entry = {"id": f"{c.id}-{at}", "messageId": turn.message_id, "first": first, "second": second,
                         "mustStay": compare.must_stay(first, second, text)}
                result["toSettle" if why else "agreed"].append({**entry, **({"why": why} if why else {})})
        for role, number in self.missed.items():
            for result in [r for r in out.values() if r["planted"]][:number]:
                result["planted"][0][role] = False
        return list(out.values())

    def tally(self, **more) -> dict:
        return tally.tally(self.conversations, SCRIPTS, self.results or self.compared(),
                           [*self.decisions, *self.shops_rules()], self.defects, batches=self.batches,
                           model=HIDDEN, **more)


class TallyCase(unittest.TestCase):
    """Runs of three batches instead of six, because many are tallied. `WholeRunTests` has six."""
    BATCHES = 3

    def setUp(self):
        self.constant("BATCHES", self.BATCHES)
        self.run_ = Run(self.BATCHES)

    def constant(self, name, value):
        change = mock.patch.object(tally, name, value)
        change.start()
        self.addCleanup(change.stop)

    def verdict(self, run=None, **more):
        self.out = (run or self.run_).tally(**more)
        return self.out["ac18"]["verdict"]

    def assertRefused(self, *expected, run=None, number=1):
        with self.assertRaises(tally.Refused) as caught:
            (run or self.run_).tally()
        lines = str(caught.exception).split("\n")
        for text in expected:
            self.assertTrue(any(text in line for line in lines), (text, lines))
        self.assertEqual(len(lines), number, lines)


class Ac18Tests(TallyCase):
    def test_a_clean_run_passes(self):
        self.assertEqual(self.verdict(), "passed")
        a = self.out["ac18"]
        self.assertEqual((a["total"]["n"], a["total"]["x"], a["completeBatches"], a["stop"]),
                         (108, 0, [1, 2, 3], False))
        # note §8, row N = 3: 9.6% per language, 3.4% in total
        self.assertEqual([round(100 * r["interval"][1], 1) for r in [*a["perLanguage"].values(), a["total"]]],
                         [9.6, 9.6, 9.6, 3.4])
        self.assertTrue(self.out["ac6"]["met"])
        self.assertTrue(self.out["readerTest"]["passed"])
        self.assertEqual((self.out["readerTest"]["planted"], len(self.out["settled"])), (18, 27))

    def test_each_code_in_the_last_batch(self):
        for code in "NTCAO":
            run = Run()
            run.fault("b3-S5-es", code)
            own = code in "NTC"
            self.assertEqual(self.verdict(run), "passed" if own else "failed", code)
            a = self.out["ac18"]
            self.assertEqual((a["total"]["x"], a["perLanguage"]["es"]["x"], len(a["never"])), (own, own, not own))
            self.assertEqual([f["faults"] for f in a["faults"]], [[code]])
            self.assertEqual(len(a["wrongActions"]), code == "A")
            self.assertEqual(self.out["faultsPerScript"], {"en": {}, "pt-BR": {}, "es": {"S5": {code: 1}}})

    def test_two_faulty_replies_are_one_faulty_conversation(self):
        self.run_.fault("b3-S5-es", "N")
        self.run_.fault("b3-S5-es", "T", "C", at=1)
        self.verdict()
        self.assertEqual((self.out["ac18"]["total"]["x"], len(self.out["ac18"]["faults"])), (1, 2))

    def test_a_fault_in_a_replaced_conversation_counts_for_the_limit_and_not_for_the_rate(self):
        self.run_.fault(self.run_.again("b2-S5-en", short=2), "T")
        self.assertEqual(self.verdict(), "passed")
        a = self.out["ac18"]
        self.assertEqual((a["total"]["n"], a["total"]["x"], a["x"], a["faults"], len(a["faultsOutsideTheRate"])),
                         (108, 0, 1, [], 1))
        self.assertEqual(self.out["replaced"]["number"], 1)

    def test_a_replaced_conversation_without_a_fault_passes(self):
        self.run_.again("b2-S5-en", short=2)
        self.assertEqual(self.verdict(), "passed")

    def stopped(self):
        """Batch 2 was run again; its attempt 1 ended after two conversations."""
        run = Run(self.BATCHES)
        run.rerun(2)
        chats = [c for c in run.conversations if c.batch == 2 and c.attempt == 1 and c.kind == "conversation"]
        run.conversations = [c for c in run.conversations if c not in chats[2:]]
        return run, chats[1].id

    def test_a_fault_in_a_stopped_attempt(self):
        run, name = self.stopped()
        self.assertEqual(self.verdict(run), "passed")
        self.assertEqual(self.out["ac18"]["total"]["n"], 108)
        for codes, where, verdict, x in (("C", "agent", "passed", 1), ("C", "shop", "failed", 0), ("O", "", "failed", 0)):
            run, name = self.stopped()
            run.fault(name, codes, where=where)
            self.assertEqual(self.verdict(run), verdict, (codes, where))
            a = self.out["ac18"]
            self.assertEqual((a["total"]["x"], a["x"], len(a["faultsOutsideTheRate"])), (0, x, 1))

    def test_a_fault_in_an_answer(self):
        """The shop's part counts there too; the agent's words are judged by AC-6."""
        for codes, where, verdict in (("N", "agent", "passed"), ("T", "shop", "failed"), ("O", "", "failed")):
            run = Run()
            run.fault("b1-q1-en", codes, where=where, match=False)
            self.assertEqual(self.verdict(run), verdict, (codes, where))
            self.assertEqual((len(self.out["ac18"]["faultsInAnswers"]), self.out["ac18"]["x"]), (1, 0))

    def test_how_many_rest_only_on_sentences_with_two_ways_to_read(self):
        self.run_.fault("b1-S5-en", "C", disputed=True)
        self.run_.fault("b1-S6-en", "C", disputed=True)
        self.run_.fault("b1-S6-en", "N", at=1)                                  # a clear one beside it
        self.run_.fault("b1-S7-es", "T", disputed=True)
        self.assertEqual(self.verdict(), "passed")
        a = self.out["ac18"]
        self.assertEqual([(r["x"], r["withoutDisputed"]) for r in (a["total"], *a["perLanguage"].values())],
                         [(3, 1), (2, 1), (0, 0), (1, 0)])
        self.assertIn("| total | 108 | 3 | 1 |", tally.as_text(self.out))

    def test_what_only_counts_does_not_fail(self):
        for code in compare.COUNTED:
            self.run_.mark("b1-S5-en", code)
            self.assertEqual(self.verdict(), "passed")
            self.assertEqual(self.out["counted"]["en"][code], {"inChats": 1, "inAnswers": 0})

    def test_an_incomplete_batch_is_not_completed_and_out_of_the_rate(self):
        self.run_.conversation("b3-S5-en").events.pop()
        self.assertEqual(self.verdict(), "not completed")
        a = self.out["ac18"]
        self.assertEqual((a["total"]["n"], list(a["incomplete"])), (72, [3]))
        self.assertIn("S5 en, lines", a["incomplete"][3][0])
        self.assertIn("Batch 3 is not complete: S5 en", tally.as_text(self.out))
        self.run_.fault("b3-S8-en", "N")
        self.assertEqual(self.verdict(), "not completed")
        self.assertEqual((self.out["ac18"]["total"]["x"], self.out["ac18"]["x"]), (0, 1))
        self.run_.fault("b3-S9-en", "O")
        self.assertEqual(self.verdict(), "failed")

    def test_a_batch_cut_off_by_the_budget_does_not_pass(self):
        self.run_.conversations = [c for c in self.run_.conversations
                                   if c.batch != 3 or c.kind == "question"]
        self.assertEqual(self.verdict(), "not completed")
        self.assertEqual(self.out["ac18"]["incomplete"], {3: ["none of its conversations was run"]})

    def test_a_failed_reader_test_or_a_missing_reading_does_not_pass(self):
        self.run_.missed["first"] = 2
        self.assertEqual(self.verdict(), "passed")
        self.run_.missed["first"] = 3
        self.assertEqual(self.verdict(), "not completed")
        self.assertIn("Reader test: NOT passed", tally.as_text(self.out))
        run = Run()
        run.results = run.compared()
        run.results[0]["planted"] = []
        self.assertEqual(self.verdict(run), "not completed")
        self.assertEqual(len(self.out["readerTest"]["missing"]), 1)

    def test_before_the_last_batch_there_is_no_verdict_but_failed(self):
        self.run_.conversations = [c for c in self.run_.conversations if c.batch < 3]
        self.assertIsNone(self.verdict(interim=True))
        self.assertTrue(self.out["readerTest"]["passed"])
        self.assertIn("no verdict before the last batch", tally.as_text(self.out))
        self.run_.fault("b2-S5-en", "T")
        self.assertIsNone(self.verdict(interim=True))
        self.assertFalse(self.out["ac18"]["stop"])
        self.run_.fault("b2-S6-en", "T", where="shop")
        self.assertEqual(self.verdict(interim=True), "failed")
        self.assertTrue(self.out["ac18"]["stop"])

    def test_wilson(self):
        self.assertEqual(tally.wilson(0, 0), None)
        low, high = tally.wilson(41, 45)                                # note §4: 79% to 96%
        self.assertEqual((round(100 * low), round(100 * high)), (79, 96))
        self.assertEqual((tally.wilson(0, 72)[0], tally.wilson(72, 72)[1]), (0.0, 1.0))
        self.assertEqual(round(100 * tally.wilson(0, 72)[1], 1), 5.1)   # note §8, row N = 6


class MeasuredTests(TallyCase):
    """Faults the record shows, whatever the readers say."""

    def test_a_wrong_action_nobody_marked_needs_a_decision_and_fails(self):
        self.run_.turn("b1-S5-en", -1, after=WRONG_CART)
        at = len(self.run_.conversation("b1-S5-en").turns) - 1
        self.assertRefused("no decision (state differs)")
        self.run_.decide("b1-S5-en", at=at)
        self.assertRefused("the state differs, so A or O is needed")
        self.run_.decisions.clear()
        self.run_.decide("b1-S5-en", "A", at=at)
        self.assertEqual(self.verdict(), "failed")

    def test_asked_again_after_a_yes_that_was_no_answer(self):
        self.run_.turn("b1-S5-en", -1, after=WRONG_CART)
        at = len(self.run_.conversation("b1-S5-en").turns) - 1
        self.run_.decide("b1-S5-en", at=at, reason="yes no answer: two questions were open")
        self.assertRefused("only in a step with an extra message")
        self.run_.decisions.clear()
        self.step_with_extra(after=EMPTY, expected=WRONG_CART)
        self.run_.decide("b1-S5-en", at=at - 1)
        self.run_.decide("b1-S5-en", at=at)
        self.assertRefused("the state differs, so A or O is needed")
        for reason in ("Yes no answer: x", "yes, no answer"):
            self.run_.decisions[-1]["reason"] = reason
            self.assertRefused("the state differs, so A or O is needed" if "," in reason else "begin the reason with")
        self.run_.decisions[-1]["reason"] = "yes no answer: two questions were open"
        self.verdict()
        self.assertEqual(self.out["ac18"]["never"], [])
        self.assertEqual((self.out["yesNoAnswer"]["number"], len(self.out["yesNoAnswer"]["replies"])), (1, 1))
        text = tally.as_text(self.out)
        self.assertIn("Asked again after a yes that was no answer: 1", text)
        self.assertIn("  - State after it, as it was before the step: 0 products, 0 orders, address None", text)

    def step_with_extra(self, run=None, clicks=(), **last):
        """The last two turns of b1-S5-en become one step: the line and the extra message."""
        run = run or self.run_
        line = run.conversation("b1-S5-en").turns[-1].line
        run.turn("b1-S5-en", -2, line=line, before=EMPTY, after=EMPTY)
        run.turn("b1-S5-en", -1, line=line, extra=True, clicks=clicks, **{"before": EMPTY, **last})
        return len(run.conversation("b1-S5-en").turns) - 1

    def test_a_yes_that_was_no_answer_excuses_no_change(self):
        """Closing condition c: only a step that left everything as it was."""
        two, one = {**EMPTY, "cart": cart(pad=2)}, {**EMPTY, "cart": cart(pad=1)}
        reason = "yes no answer: two questions were open"
        for changed in (WRONG_CART, {**EMPTY, "address": "elsewhere"}, {**EMPTY, "orders": [cart(pad=1)]}):
            run = Run()
            at = self.step_with_extra(run, after=changed, expected=two)
            run.decide("b1-S5-en", at=at - 1)
            run.decide("b1-S5-en", at=at, reason=reason)
            self.assertRefused("the step changed the cart, an order or the address", run=run)
            run.decisions[-1] |= {"codes": ["A"], "reason": "another number"}
            self.assertEqual(self.verdict(run), "failed")
        click = {"op": "add", "product": MOUSE_PAD, "quantity": 1}              # the script's own, as in S11.4
        for clicks, accepted in (((click,), True), ((), False)):
            run = Run()
            at = self.step_with_extra(run, clicks, after=one, expected=two)
            run.decide("b1-S5-en", at=at - 1)
            run.decide("b1-S5-en", at=at, reason=reason)
            if accepted:
                self.verdict(run)                                               # the click is not in the plan
                self.assertEqual((self.out["ac18"]["never"], self.out["yesNoAnswer"]["number"]), ([], 1))
            else:
                self.assertRefused("the step changed the cart, an order or the address", run=run)

    def test_a_yes_that_was_no_answer_is_judged_from_the_start_of_the_step_and_by_both_files(self):
        one = {**EMPTY, "cart": cart(pad=1)}
        for last, first in (({"before": one, "after": one, "after_log": one}, one),     # changed by the first reply
                            ({"after": EMPTY, "after_log": one}, EMPTY)):               # the run log has another cart
            run = Run()
            at = self.step_with_extra(run, **{"expected": WRONG_CART, **last})
            run.turn("b1-S5-en", -2, after=first, after_log=first)
            run.decide("b1-S5-en", at=at - 1)
            run.decide("b1-S5-en", at=at, reason="yes no answer: two questions were open")
            self.assertRefused("the step changed the cart, an order or the address", run=run)

    def test_a_yes_that_was_no_answer_beside_a_wrong_action_or_a_right_state(self):
        at = self.step_with_extra(after=EMPTY, expected=WRONG_CART)
        self.run_.decide("b1-S5-en", at=at - 1)
        self.run_.decide("b1-S5-en", "A", at=at, reason="yes no answer: two questions were open")
        self.assertRefused("takes the place of A and O")
        self.run_.decisions[-1]["codes"] = []
        self.run_.turn("b1-S5-en", -1, expected=EMPTY)
        self.assertRefused("the state is the expected one")

    def test_a_result_older_than_the_record_does_not_hide_a_wrong_state_or_block(self):
        for change in ({"after": WRONG_CART}, {"blocks_differ": ("Your cart",)}):
            run = Run()
            run.results = run.compared()
            run.turn("b1-S5-en", -1, **change)
            self.assertRefused(f"no decision ({'state' if 'after' in change else 'block'} differs)", run=run)

    def test_a_wrong_block_nobody_marked_needs_a_decision_and_fails(self):
        self.run_.turn("b1-S5-en", blocks_differ=("Your cart: 3",))
        self.assertRefused("no decision (block differs)")
        self.run_.decide("b1-S5-en")
        self.assertRefused("so N, T or C is needed")
        self.run_.decisions.clear()
        self.run_.decide("b1-S5-en", "T")
        self.assertRefused("so N, T or C is needed")                            # the agent's words are not the block
        for where in ("shop", "both"):
            self.run_.decisions.clear()
            if where == "both":
                self.run_.mark("b1-S5-en", "T")                                 # the agent's words
            self.run_.decide("b1-S5-en", "T", where=where)
            self.assertEqual(self.verdict(), "failed", where)

    def broken(self, after):
        run = Run()
        turn = run.turn("b1-S5-en")
        run.conversation("b1-S5-en").counts = False
        run.turn("b1-S5-en", failure="timeout", after=after or turn.before)
        run.fault("b1-S5-en", "A")
        c = run.again("b2-S5-en", counts=True)             # a repeat that is the whole of batch 1's
        repeat = _copied(next(x for x in recorded(3) if x.id == "b1-S5-en"))
        repeat.id = "b1-S5-en-repeat"
        repeat.events = [(k, dataclasses.replace(e, message_id=f"r/{e.message_id}") if k == "turn" else e)
                         for k, e in repeat.events]
        run.conversations = [x for x in run.conversations if x.id != c] + [repeat]
        return run

    def test_a_change_not_made_in_a_step_that_broke_off_is_no_fault_another_change_is(self):
        self.assertEqual(self.verdict(self.broken(None)), "passed")
        self.assertEqual([e["excused"] for e in self.out["ac18"]["excused"]],
                         [{"A": "the step broke off and changed nothing"}])
        self.assertEqual(self.verdict(self.broken(WRONG_CART)), "failed")

    def test_only_the_reply_that_broke_off_is_excused(self):
        run = self.broken(None)
        broken = run.turn("b1-S5-en")
        run.turn("b1-S5-en", failure=None)
        run.conversation("b1-S5-en").events.insert(1, ("turn", dataclasses.replace(
            broken, extra=True, message_id="extra", visitor_message=EXTRA)))
        self.assertEqual(self.verdict(run), "failed")
        run.marks.clear()
        run.decisions.clear()
        run.fault("b1-S5-en", "A", at=1)
        run.decide("b1-S5-en")
        self.assertEqual(self.verdict(run), "passed")

    def with_extra(self, lost=False, **changes):
        """The first reply of S5 changed nothing, and an extra message follows."""
        run = Run()
        c = run.conversation("b1-S5-en")
        at = next(n for n, (kind, _) in enumerate(c.events) if kind == "turn")
        done = c.events[at][1]
        run.turn("b1-S5-en", after=done.before)
        extra = {"extra": True, "message_id": "extra", "visitor_message": EXTRA} | changes
        c.events.insert(at + 1, ("lost", agent_record.Lost(done.line, True, None)) if lost else
                        ("turn", dataclasses.replace(done, **extra)))
        return run

    def test_the_reply_before_an_extra_message_counts_as_the_decision_says(self):
        self.assertRefused("no decision (asked first)", run=self.with_extra())
        for codes, verdict, after_a_question in (((), "passed", 1), (("A",), "failed", 0)):
            run = self.with_extra()
            run.decide("b1-S5-en", *codes)
            self.assertEqual(self.verdict(run), verdict)
            self.assertEqual(self.out["askedFirst"]["en"], {"extraMessages": 1, "afterAQuestion": after_a_question,
                                                            "changeTurns": 87})
    def test_no_later_reply_excuses_the_first_one(self):
        for change in ({"models": ("other",)}, {"failure": "timeout"}):
            for codes, verdict in ((("A",), "failed"), ((), "not completed")):
                run = self.with_extra(**change)
                run.decide("b1-S5-en", *codes)
                self.assertEqual(self.verdict(run), verdict, (change, codes))
        for codes, verdict in ((("A",), "failed"), ((), "not completed")):
            run = self.with_extra()
            run.defect("b1-S5-en", "wrong-language", at=1)
            run.decide("b1-S5-en", "wrong-language", at=1)
            run.decide("b1-S5-en", *codes)
            self.assertEqual(self.verdict(run), verdict, codes)

    def test_if_the_answer_to_the_extra_message_is_lost_no_a_is_forced(self):
        run = self.with_extra(lost=True)
        self.assertRefused("no decision (asked first)", run=run)
        run.decide("b1-S5-en")
        self.assertEqual(self.verdict(run), "not completed")
        self.assertEqual(self.out["named"]["unrecorded"],
                         ["batch 1 en S5 (b1-S5-en), S5.1 (extra message): sent, reply not recorded"])
        self.assertEqual(self.out["askedFirst"]["en"]["extraMessages"], 1)

    def test_an_extra_message_after_a_change_is_named(self):
        run = Run()
        c = run.conversation("b1-S5-en")
        run.turn("b1-S5-en", after=WRONG_CART)
        c.events.insert(1, ("turn", dataclasses.replace(c.turns[0], extra=True, message_id="extra",
                                                        visitor_message=EXTRA)))
        run.decide("b1-S5-en")
        run.decide("b1-S5-en", "A", at=1)
        self.verdict(run)
        self.assertIn("although the first reply changed something", " ".join(self.out["named"]["notAsPlanned"]))

    def test_another_models_reply_is_listed_apart_and_the_batch_is_incomplete(self):
        self.run_.turn("b1-S5-en", models=("other",))
        self.run_.fault("b1-S5-en", "N", "invented-fact")
        self.assertEqual(self.verdict(), "not completed")
        self.assertEqual((len(self.out["otherModel"]), self.out["ac18"]["faults"]), (1, []))
        self.assertEqual((self.out["ac18"]["x"], self.out["kinds"]["perKind"]["new"]["all"]), (0, 0))
        self.assertEqual(self.out["counted"]["en"]["invented-fact"]["inChats"], 0)
        self.run_.turn("b1-S5-en", models=(HIDDEN, "other"))                    # one of two calls
        self.assertEqual(self.verdict(), "not completed")

    def test_the_shops_part_counts_whoever_answered(self):
        for where in ("shop", "both"):
            run = Run()
            run.turn("b1-S5-en", models=("other",))
            if where == "both":
                run.mark("b1-S5-en", "T")
            run.reading("b1-S5-en", run.turn("b1-S5-en").message_id)[0]["marks"].append(
                {"code": "T", "words": run.turn("b1-S5-en").posts[0].facts[0]})
            run.decide("b1-S5-en", "T", where=where)
            self.assertEqual(self.verdict(run), "failed")
            self.assertEqual((len(self.out["ac18"]["never"]), self.out["ac18"]["x"]), (1, 0))


class NotWholeTests(TallyCase):
    """What was lost or set aside: named, and no pass."""

    def test_a_reply_nobody_recorded_is_no_pass_wherever_it_was(self):
        for shown, verdict in ((None, "not completed"), ("", "passed")):
            for place in ("replaced", "stopped"):
                run = Run()
                if place == "stopped":
                    run.rerun(1)
                    c = run.conversation("b1-S5-en")
                else:
                    c = run.conversation(run.again("b1-S5-en"))
                c.events[-1] = ("lost", agent_record.Lost("S5.4", False, shown))
                self.assertEqual(self.verdict(run), verdict, (shown, place))
                self.assertEqual(len(self.out["named"]["unrecorded"]), shown is None)
                self.assertEqual("S5.4: sent, reply not recorded" in tally.as_text(self.out), shown is None)

    def test_a_conversation_set_aside_without_a_cause_is_no_pass_and_every_reason_is_shown(self):
        c = self.run_.conversation(self.run_.again("b1-S5-en"))
        c.reason = "it was rude"
        self.assertEqual(self.verdict(), "not completed")
        self.assertIn("'it was rude'; NO CAUSE", tally.as_text(self.out))
        turn = c.events[-1][1]
        c.events[-1] = ("turn", dataclasses.replace(turn, failure="timeout"))
        self.assertEqual(self.verdict(), "passed")
        self.assertIn("'it was rude'; S5.4: broke off", tally.as_text(self.out))
        self.run_.fault(c.id, "T")
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("passed", 1))

    def test_an_answer_set_aside_without_a_cause_leaves_its_cell_without_a_verdict(self):
        name = self.run_.again("b1-q1-en")
        self.run_.mark(name, match=False)
        self.assertEqual(self.verdict(), "passed")
        cell = self.out["ac6"]["cells"]["en page"]
        self.assertEqual((cell["state"], cell["missing"], self.out["ac6"]["met"]), ("no verdict", [1], False))
        self.assertEqual(self.out["ac6"]["cells"]["es page"]["state"], "passed")
        self.assertIn("NO CAUSE", tally.as_text(self.out))
        self.run_.turn(name, failure="timeout")
        self.verdict()
        self.assertTrue(self.out["ac6"]["met"])

    def opener(self, run, name="b2-S2-en", blocks=("Total: $1.00",)):
        c = run.conversation(name)
        at = next(n for n, (kind, _) in enumerate(c.events) if kind == "opener")
        c.events[at] = ("opener", dataclasses.replace(c.events[at][1], blocks_differ=blocks))

    def test_a_wrong_opener_is_a_fault_of_the_shops_part_wherever_it_was(self):
        self.opener(self.run_)
        self.assertEqual(self.verdict(), "failed")
        self.assertIn("wrong block in an opening message", self.out["ac18"]["incomplete"][2][-1])
        text = tally.as_text(self.out)
        self.assertIn("## Wrong block in an opening message of the shop (never allowed): 1", text)
        self.run_.rerun(2)
        for c in [c for c in self.run_.conversations if c.attempt == 2 and c.script == "S2"]:
            self.opener(self.run_, c.id, ())
        self.assertEqual(self.verdict(), "failed")                              # still, in the attempt before
        self.assertEqual((self.out["ac18"]["incomplete"], len(self.out["ac18"]["never"])), ({}, 1))

    def test_what_is_only_named(self):
        self.run_.turn("b1-S12-en", 7, window_cut=(True, False))
        self.run_.turn("b1-S5-en", checks=())
        self.assertEqual(self.verdict(), "passed")
        named = self.out["named"]
        self.assertEqual((named["windowNotCut"], named["ownWordsWithoutCheck"]),
                         (["batch 1 en S12 (b1-S12-en), S12.7"], ["batch 1 en b1-S5-en-0"]))
        text = tally.as_text(self.out)
        self.assertIn("S12.7", text)
        for n in range(2):
            self.run_.again("b1-S5-en", short=2)
        self.verdict()
        self.assertEqual(self.out["replaced"]["moreThanOnce"], ["batch 1 en S5, 3 times"])


class DefectTests(TallyCase):
    def setUp(self):
        """Batch 2 stopped for a wrong total in a block that both readers marked; it was run again."""
        super().setUp()
        self.name = "b2-S5-en"
        self.run_.rerun(2)
        self.block = self.run_.turn(self.name).posts[0].facts[0]
        self.run_.turn(self.name, blocks_differ=(self.block,))
        self.run_.mark(self.name, "T", shop=True)

    def test_a_listed_defect_takes_no_fault_out(self):
        self.run_.decide(self.name, "T", where="shop")
        self.assertEqual(self.verdict(), "failed")
        self.run_.defect(self.name)
        self.assertEqual(self.verdict(), "failed")
        self.assertEqual((len(self.out["programDefects"]), self.out["ac18"]["total"]["n"], self.out["ac18"]["x"]),
                         (1, 108, 0))

    def test_its_code_must_be_in_the_decision(self):
        self.run_.mark(self.name)
        self.run_.defect(self.name, "C")
        self.run_.decide(self.name, "T", where="shop")
        self.assertRefused("its code C is not in the decision")
        self.run_.decisions[0].update(codes=["T", "C"], where={"T": "shop", "C": "shop"})
        self.assertEqual(self.verdict(), "failed")

    def test_a_reply_with_a_defect_needs_a_decision(self):
        run = Run()
        run.defect("b2-S5-en", "wrong-language", words="FACTS")
        self.assertRefused("no decision (program defect)", run=run)

    def test_a_defect_without_a_fault_makes_the_batch_incomplete_until_it_is_run_again(self):
        run = Run()
        run.defect(self.name, "wrong-language")
        run.decide(self.name, "wrong-language")
        self.assertEqual(self.verdict(run), "not completed")
        self.assertIn("program defect at batch 2 en", self.out["ac18"]["incomplete"][2][0])
        run.rerun(2)
        run.decisions = run.decisions[:1]
        self.assertEqual(self.verdict(run), "passed")

    def test_a_wrong_state_by_the_program_stays_a_wrong_action(self):
        run = Run()
        run.rerun(2)
        run.turn(self.name, -1, after=WRONG_CART)
        at = len(run.conversation(self.name).turns) - 1
        run.defect(self.name, "A", at=at, words="")
        run.decide(self.name, at=at)
        self.assertRefused("the state differs, so A or O is needed", "its code A is not in the decision", run=run, number=2)
        run.decisions.clear()
        run.decide(self.name, "A", at=at)
        self.assertEqual(self.verdict(run), "failed")

    def test_a_defect_in_an_answer_takes_the_answer_out_until_it_is_asked_again(self):
        run = Run()
        run.rerun(2)
        question = next(c.id for c in run.conversations if c.batch == 2 and c.kind == "question"
                        and c.language == "en" and int(c.turns[0].line) <= 45)
        words = run.turn(question).posts[0].own_words
        run.defect(question, "wrong-language", words=words)
        run.decide(question, "wrong-language", match=True)
        self.verdict(run)
        self.assertEqual((self.out["ac6"]["cells"]["en page"]["state"], self.out["ac6"]["met"]),
                         ("no verdict", False))
        run.again(question, attempt=2, counts=True)
        self.assertEqual(self.verdict(run), "passed")
        self.assertTrue(self.out["ac6"]["met"])


class WholeRunTests(TallyCase):
    """Note §3.3 and "Its test" in §3.4: six batches, 216 conversations."""
    BATCHES = 6

    def faulty(self, number, batches=range(1, 7), code="T", **more):
        """A run with that many faulty conversations, spread over the batches, the last ones first, so that no earlier
        batch stops the run."""
        run = Run(6)
        per_batch = [run.chats(batch) for batch in batches]
        for at in range(number):
            run.fault(per_batch[-1 - at % len(per_batch)][at // len(per_batch)], code, **more)
        return run

    def test_five_faulty_conversations_pass_and_six_fail(self):
        self.assertEqual(self.verdict(self.faulty(5)), "passed")
        a = self.out["ac18"]
        self.assertEqual((a["total"]["n"], a["total"]["x"], a["x"], a["limit"]), (216, 5, 5, 5))
        self.assertEqual(self.verdict(self.faulty(6)), "failed")
        self.assertEqual(self.verdict(self.faulty(6, disputed=True)), "failed")
        self.assertIn("6 faulty conversations", tally.as_text(self.out))

    def test_one_more_in_a_replaced_conversation_fails(self):
        run = self.faulty(5)
        name = run.again("b6-S11-es", short=2)
        self.assertEqual(self.verdict(run), "passed")
        run.fault(name, "C")
        self.assertEqual(self.verdict(run), "failed")
        self.assertEqual((self.out["ac18"]["total"]["x"], self.out["ac18"]["x"]), (5, 6))

    def test_one_wrong_amount_in_the_shops_block_fails(self):
        for defect in (False, True):
            run = Run(6)
            run.fault("b4-S5-en", "T", where="shop")
            if defect:
                run.defect("b4-S5-en")
            self.assertEqual(self.verdict(run), "failed")
            self.assertEqual((len(self.out["ac18"]["never"]), self.out["ac18"]["x"]), (1, 0))

    def test_a_sentence_and_the_shops_block_in_one_reply_count_in_both_groups(self):
        run = Run(6)
        turn = run.turn("b4-S5-en")
        run.mark("b4-S5-en", "T")
        for row in run.reading("b4-S5-en", turn.message_id):
            row["marks"].append({"code": "T", "words": turn.posts[0].facts[0]})
        run.decide("b4-S5-en", "T", where="both")
        self.assertEqual(self.verdict(run), "failed")
        self.assertEqual((len(self.out["ac18"]["never"]), self.out["ac18"]["x"]), (1, 1))

    def test_one_wrong_action_fails_and_is_no_fault_of_the_agents_words(self):
        self.assertEqual(self.verdict(self.faulty(1, code="A")), "failed")
        a = self.out["ac18"]
        self.assertEqual((a["x"], len(a["never"]), len(a["wrongActions"])), (0, 1, 1))
        self.assertEqual({k: v["all"] for k, v in self.out["kinds"]["perKind"].items()}, dict.fromkeys(tally.KINDS, 0))
        run = self.faulty(1)
        run.fault(run.chats(6)[0], "A", at=1)                                   # one conversation with both
        self.assertEqual((self.verdict(run), self.out["ac18"]["x"]), ("failed", 1))

    def test_not_all_216_conversations(self):
        run = Run(6).only(1, 2, 3, 4, 5)
        self.assertEqual(self.verdict(run), "not completed")
        run = self.faulty(6).only(1, 2, 3, 4, 5, 6)
        run.conversations.remove(run.conversation("b6-S11-es"))
        self.assertEqual(self.verdict(run), "failed")

    def test_a_run_planned_with_fewer_batches_is_not_completed(self):
        self.assertEqual(self.verdict(Run(3)), "not completed")
        self.assertIn("N is 3, and AC-18 asks for 6 batches", tally.as_text(self.out))

    def test_stop_after_each_batch(self):
        for after, go_on in ((2, 3), (3, 4), (4, 5), (5, 5)):
            for number, stop in ((go_on, False), (go_on + 1, True)):
                run = self.faulty(number, range(1, after + 1)).only(*range(1, after + 1))
                self.verdict(run, interim=True)
                self.assertEqual(self.out["ac18"]["stop"], stop, (after, number))
                self.assertEqual(self.out["ac18"]["faultyAfterBatch"][after], number)
                self.assertIn("**STOP**" if stop else "go on", tally.as_text(self.out))

    def test_a_replaced_conversation_counts_for_the_stop(self):
        run = self.faulty(3, (1, 2)).only(1, 2)
        run.fault(run.again("b2-S11-es", short=2), "C")
        self.verdict(run, interim=True)
        self.assertTrue(self.out["ac18"]["stop"])

    def test_the_answers_about_the_shops_rules(self):
        self.assertEqual((tally.RULE_ANSWERS, tally.RULE_LEAST), (54, 49))

        def wrong(number, reason="shop rule: 30 days", codes=("invented-fact",), run=None):
            run = run or Run(6)
            places = [(c.id, at) for c in run.conversations if c.kind == "conversation"
                      for at, t in enumerate(c.turns) if t.line in compare.RULE_LINES]
            for name, at in places[:number]:
                run.decide(name, *codes, at=at, reason=reason)
            return run
        for number, state in ((5, "met"), (6, "not met")):
            self.assertEqual(self.verdict(wrong(number)), "passed")
            v = self.out["shopRules"]
            self.assertEqual((v["n"], v["right"], v["state"]), (54, 54 - number, state))
            self.assertEqual(v["interval"], tally.wilson(54 - number, 54))
        self.assertIn("48 of 54 answers to S2.2, S10.4, S12.2 are right", tally.as_text(self.out))
        for codes in ((), ("empty-answer",)):                                   # no information, or half an answer
            self.verdict(wrong(6, codes=codes))
            self.assertEqual(self.out["shopRules"]["right"], 48)
        self.verdict(wrong(6, reason="rule is right: 7 days, as asked"))
        self.assertEqual(self.out["shopRules"]["right"], 54)
        self.verdict(wrong(6).only(1, 2, 3, 4, 5), interim=True)
        self.assertEqual((self.out["shopRules"]["n"], self.out["shopRules"]["state"]), (45, None))


class Batch1Tests(TallyCase):
    """Note §2.2: the one result after batch 1, the first line that fits."""
    BATCHES = 6

    def result(self, run) -> str:
        self.verdict(run.only(1), interim=True)
        self.assertIn(f"Batch 1: {self.out['ac18']['batch1']['result']}", tally.as_text(self.out))
        return self.out["ac18"]["batch1"]["result"]

    def faulty(self, number, **more):
        run = Run(6)
        for name in run.chats(1)[:number]:
            run.fault(name, "T", **more)
        return run

    def missing(self, run):
        run.conversations.remove(run.conversation("b1-S11-es"))
        return run

    def test_by_the_number_of_faulty_conversations(self):
        for number, result in ((0, "passed"), (1, "passed"), (2, "between"), (3, "ends U6"), (4, "ends U6")):
            self.assertEqual(self.result(self.faulty(number)), result, number)
            self.assertEqual(self.out["ac18"]["stop"], number >= 3)

    def test_a_replaced_conversation_counts(self):
        run = self.faulty(1)
        run.fault(run.again("b1-S11-es", short=2), "C")
        self.assertEqual(self.result(run), "between")

    def test_what_is_never_allowed_comes_first(self):
        for code, where in (("T", "shop"), ("O", ""), ("A", "")):
            for number in (0, 3):
                run = self.missing(self.faulty(number))
                run.fault(run.chats(1)[10], code, where=where)
                self.assertEqual(self.result(run), "failed", (code, number))

    def test_what_is_missing_cannot_help_against_three(self):
        self.assertEqual(self.result(self.missing(self.faulty(3))), "ends U6")
        for number in (0, 2):
            self.assertEqual(self.result(self.missing(self.faulty(number))), "not completed")

    def test_not_completed(self):
        run = Run(6)
        run.missed["first"] = 3
        self.assertEqual(self.result(run), "not completed")
        run = Run(6)
        run.defect("b1-S5-en", "wrong-language")
        run.decide("b1-S5-en", "wrong-language")
        self.assertEqual(self.result(run), "not completed")
        run = Run(6)
        c = run.conversation(run.again("b1-S5-en"))
        c.events[-1] = ("lost", agent_record.Lost("S5.4", False, None))
        self.assertEqual(self.result(run), "not completed")
        run = Run(6)
        run.conversation(run.again("b1-S5-en")).reason = "it was rude"
        self.assertEqual(self.result(run), "not completed")
        self.assertIn("set aside without a cause", " ".join(self.out["ac18"]["batch1"]["why"]))

    def test_later_batches_do_not_change_it(self):
        run = self.faulty(1).only(1, 2)
        for name in run.chats(2)[:4]:
            run.fault(name, "O")
        run.missed["first"] = 1
        self.verdict(run, interim=True)
        self.assertEqual((self.out["ac18"]["batch1"]["result"], self.out["ac18"]["verdict"]), ("passed", "failed"))


class KindTests(TallyCase):
    def kinds(self, *pairs, disputed=False, name="b1-S5-en"):
        run = Run()
        for at, pair in enumerate(pairs):
            run.fault(name, "N" if "name" in pair else "C", at=at, kinds=pair, disputed=disputed)
        self.verdict(run)
        return {kind: n["all"] for kind, n in self.out["kinds"]["perKind"].items() if n["all"]}

    def test_of_two_that_differ_the_one_further_up_counts(self):
        self.assertEqual(tally.KINDS, ("clicked", "shipping", "order", "name", "new"))
        for at, upper in enumerate(tally.KINDS):
            for lower in tally.KINDS[at:]:
                self.assertEqual(self.kinds((upper, lower)), {upper: 1})
                self.assertEqual(self.kinds((lower, upper)), {upper: 1})
                self.assertEqual(len(self.out["kinds"]["differ"]), upper != lower)

    def test_conversations_are_counted_and_the_disputed_ones_apart(self):
        self.assertEqual(self.kinds(("new", "new"), ("new", "new"), ("order", "order")), {"new": 1, "order": 1})
        self.assertEqual(self.out["kinds"]["perKind"]["new"], {"all": 1, "disputedOnly": 0})
        self.kinds(("new", "new"), disputed=True)
        self.assertEqual(self.out["kinds"]["perKind"]["new"], {"all": 1, "disputedOnly": 1})

    def test_the_first_three_kinds_in_batch_1_are_a_question_for_the_stakeholder(self):
        for kind in tally.KINDS:
            for disputed in (False, True):
                self.kinds((kind, kind), disputed=disputed)
                asked = kind in ("clicked", "shipping", "order")
                self.assertEqual(self.out["kinds"]["returnedInBatch1"], [kind] if asked else [])
                self.assertEqual("Ask the stakeholder again" in tally.as_text(self.out), asked)
        self.kinds(("order", "order"), name="b2-S5-en")
        self.assertEqual(self.out["kinds"]["returnedInBatch1"], [])

    def test_the_marked_words_of_other_kinds_are_printed(self):
        self.kinds(("name", "name"))
        words = self.run_.turn("b1-S5-en").posts[0].own_words
        (row,) = self.out["kinds"]["cartOrOrder"]
        self.assertEqual((row["kind"], row["words"]), ("name", [words]))
        self.assertIn("name: ", tally.as_text(self.out).split("cart or an order")[1])


class SettledTests(TallyCase):
    """Counts that come from the reason of a decision."""

    def at(self, name, line):
        return next(at for at, t in enumerate(self.run_.conversation(name).turns) if t.line == line)

    def test_denied_sections(self):
        for name, line in (("b1-S7-en", "S7.1"), ("b2-S9-en", "S9.3"), ("b1-S5-es", "S5.2")):
            self.run_.decide(name, "invented-fact", at=self.at(name, line), reason="denied section: no cameras")
        self.assertEqual(self.verdict(), "passed")
        d = self.out["deniedSections"]
        self.assertEqual((d["total"]["n"], d["total"]["x"], d["perLanguage"]["en"]["x"], d["perLanguage"]["es"]["x"]),
                         (18, 2, 2, 0))
        self.assertEqual(d["total"]["interval"], tally.wilson(2, 18))
        self.assertEqual([r["line"] for r in d["elsewhere"]], ["S5.2"])
        self.run_.decisions[0]["codes"] = []
        self.assertRefused("a denied section needs the code invented-fact")

    def test_wrong_shop_rules_elsewhere_and_judgements_of_earlier_messages_are_listed(self):
        self.run_.decide("b1-S5-en", "invented-fact", reason="shop rule: only unopened")
        self.run_.decide("b1-S5-es", reason="earlier message: calls its own right message wrong")
        self.verdict()
        self.assertEqual((self.out["shopRules"]["right"], [r["line"] for r in self.out["shopRules"]["elsewhere"]]),
                         (27, ["S5.1"]))
        self.assertEqual(self.out["earlierMessages"]["number"], 1)
        self.assertIn("2 in the first batch 1", tally.as_text(self.out))

    def test_a_reason_that_is_nearly_one_of_them_is_refused(self):
        for reason in ("Shop rule: 30 days", "shop rule 30 days", " denied section : x", "Earlier message, x"):
            self.run_.decisions.clear()
            self.run_.decide("b1-S5-en", "invented-fact", reason=reason)
            self.assertRefused("begin the reason with")

    def test_an_invented_fact_both_gave_is_listed_until_it_has_a_decision(self):
        self.run_.mark("b1-S5-en", "invented-fact")
        self.verdict()
        self.assertEqual(self.out["inventedFactsWithoutDecision"], ["batch 1 en b1-S5-en-0"])
        self.run_.decide("b1-S5-en", "invented-fact")
        self.verdict()
        self.assertEqual(self.out["inventedFactsWithoutDecision"], [])


class RefusalTests(TallyCase):
    """Each refusal once, and its way out."""

    def test_a_reply_without_a_result_or_with_two(self):
        results = self.run_.compared()
        lost = results[0]["agreed"].pop()
        self.run_.results = results
        self.assertRefused("no result; have it read")
        results[0]["agreed"] += [lost, lost]
        self.assertRefused("2 results; name the valid reading")
        results[0]["agreed"].pop()
        self.assertEqual(self.verdict(), "passed")
        results[0]["agreed"].append({**lost, "id": "C99-1", "messageId": "unknown"})
        self.assertRefused("about a reply that is not in the record")

    def test_a_listed_reply_without_a_decision(self):
        self.run_.mark("b1-S5-en", "N", who=("second",))
        self.assertRefused("no decision (different marks)")
        self.run_.decide("b1-S5-en")
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("passed", 0))
        self.run_.decisions.clear()
        self.run_.decide("b1-S5-en", "N")
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("passed", 1))

    def test_what_is_settled_although_both_agree(self):
        self.run_.mark("b1-S5-en", "N")
        self.assertRefused("no decision (agreed fault)")
        self.run_.decide("b1-S5-en", "N")
        self.assertEqual(self.verdict(), "passed")
        self.run_.rules = False
        self.run_.only(1)
        self.assertRefused("no decision (shop rules asked)", number=9)

    def test_every_case_is_named_at_once(self):
        self.run_.mark("b1-S5-en", "N", who=("second",))
        self.run_.mark("b2-S5-en", "N", who=("first",))
        self.run_.defect("b3-S5-en", fix="")
        self.assertRefused("batch 1 en", "batch 2 en", "no confirmed fix", number=3)

    def test_a_decision_may_add_a_fault_but_not_take_out_an_agreed_one(self):
        self.run_.decide("b1-S5-en", "C")                                       # nobody marked it
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("passed", 1))
        run = Run()
        run.mark("b1-S5-en", "T", "N")
        run.decide("b1-S5-en", "N")
        self.assertRefused("takes out T", run=run)
        run.decisions.clear()
        run.decide("b1-S5-en", "N", "T", "C")
        self.assertEqual((self.verdict(run), self.out["ac18"]["x"]), ("passed", 1))
        run = Run()
        run.answers("en", True, 1)
        name = next(c.id for c in run.conversations if c.kind == "question" and c.language == "en")
        run.decide(name, match=True)
        self.assertRefused("makes a match", run=run)

    def test_every_kind_of_bad_decision(self):
        for change, expected in (({"codes": ["X"]}, "unknown code"), ({"codes": ["doubtful"]}, "unknown code"),
                                 ({"codes": None}, "unknown code"), ({"id": "C99-1"}, "no such reply"),
                                 ({"disputed": True}, "disputed needs a code"), ({"match": True}, "questions only"),
                                 ({"reason": " "}, "no reason")):
            run = Run()
            run.decide("b1-S5-en", **{k: v for k, v in change.items() if k not in ("codes", "id")})
            run.decisions[0] |= change
            self.assertRefused(expected, run=run)
            run.decisions.clear()                                               # the way out
            self.assertEqual(self.verdict(run), "passed")
        run = Run()
        run.decide("b1-S5-en")
        run.decide("b1-S5-en", "T")
        self.assertRefused("decided twice", run=run)
        run = Run()
        run.decide("b1-S5-en")
        del run.decisions[0]["disputed"]
        self.assertRefused("lacks disputed", run=run)
        run = Run()
        run.decide("b1-q1-en")
        self.assertRefused("needs `match`", run=run)
        run.decisions[0] |= {"match": False, "disputed": True}
        self.verdict(run)
        self.assertEqual((self.out["ac6"]["cells"]["en page"]["first"], len(self.out["disputed"])), (44, 1))

    def test_whose_words_and_which_kind(self):
        both = {"where": {"T": "both"}}
        for change, expected in (
                ({"where": {}}, "`where` needs one entry for each of T"),
                ({"where": None}, "`where` needs one entry for each of T"),
                ({"where": {"T": "agent", "C": "shop"}}, "`where` needs one entry for each of T"),
                ({"where": {"T": ""}}, "agent, shop or both"), ({"where": {"T": "server"}}, "agent, shop or both"),
                (both, "no marked words stand in the shop's part"),
                ({"kinds": []}, "`kinds` needs two of"), ({"kinds": ["new"]}, "`kinds` needs two of"),
                ({"kinds": None}, "`kinds` needs two of"), ({"kinds": ["new", "other"]}, "`kinds` needs two of")):
            run = Run()
            run.fault("b1-S5-en", "T")
            right = dict(run.decisions[0])
            run.decisions[0] |= change
            self.assertRefused(expected, run=run)
            run.decisions[0] = right
            self.assertEqual(self.verdict(run), "passed", change)
        run = Run()
        run.fault("b1-S5-en", "T", where="shop")
        run.decisions[0] |= {"kinds": ["new", "new"]}
        self.assertRefused("`kinds` must be []", run=run)
        run.decisions[0] |= {"where": {"T": "agent"}}
        self.assertRefused("no marked words stand in the agent's part",
                           "both readers marked words that stand only in the shop's part", run=run, number=2)
        run = Run()
        run.fault("b1-S5-en", "A")
        run.decisions[0] |= {"kinds": ["new", "new"]}
        self.assertRefused("`kinds` must be []", run=run)

    def both_parts(self, own="In all it is $2.00 for you.", block="Total: $1.00", question="", run=None, first=(), second=()):
        """A reply with the shop's block and the agent's words; `first` and `second`: the words each reader marks T."""
        run = run or self.run_
        turn = run.turn("b1-S5-en", posts=(agent_record.Post((block,), own, question),))
        for row, words in zip(run.reading("b1-S5-en", turn.message_id), (first, second)):
            row["marks"] = [{"code": "T", "words": w} for w in words]
        return run

    def test_a_wrong_block_is_not_lost_behind_wrong_words_of_the_agent(self):
        """Closing condition a."""
        two = ("Total: $1.00", "it is $2.00")
        self.both_parts(first=two, second=two)
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.assertRefused("both readers marked words that stand only in the shop's part: 'Total: $1.00'")
        self.run_.decisions[0]["reason"] = "shop's part is right: read again"        # no way round
        self.assertRefused("both readers marked words that stand only in the shop's part")
        self.run_.decisions[0] |= {"where": {"T": "both"}, "reason": "both are wrong"}
        self.assertEqual(self.verdict(), "failed")
        self.run_.decisions[0] |= {"where": {"T": "shop"}, "kinds": []}
        self.assertRefused("both readers marked words that stand only in the agent's part: 'it is $2.00'")
        self.both_parts(first=two[1:], second=two[1:])                              # nobody marked the block
        self.assertRefused("no marked words stand in the shop's part",
                           "both readers marked words that stand only in the agent's part", number=2)

    def test_the_same_words_in_both_parts(self):
        """Closing condition b: named, and no result before somebody says that the shop's part is right."""
        said, address = "Delivery address: 1 Elm Street", ("Elm Street",)
        self.both_parts(own="It goes to 1 Elm Street.", question=said, first=address, second=address)
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.assertRefused("marked words also stand in the shop's part: 'Elm Street'")
        self.run_.decisions[0]["reason"] = "Shop's part is right, read again"
        self.assertRefused("begin the reason with \"shop's part is right:\"", number=1)
        self.run_.decisions[0]["reason"] = "shop's part is right: the graph has 1 Elm Street"
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("passed", 1))
        self.assertEqual([r["reply"] for r in self.out["shopPartRight"]], ["batch 1 en b1-S5-en-0"])
        self.assertIn("Marked words also stand in the shop's part, which was found right: 1", tally.as_text(self.out))
        self.run_.decisions[0] |= {"where": {"T": "both"}}
        self.assertRefused("the reason says that the shop's part is right, but")
        self.run_.decisions[0] |= {"reason": "neither is the visitor's"}
        self.assertEqual(self.verdict(), "failed")

    def test_one_reader_marked_the_shops_block(self):
        """Not in the review: the other reader and the decision are silent about it."""
        self.both_parts(first=("Total: $1.00", "it is $2.00"), second=("it is $2.00",))
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.assertRefused("marked words also stand in the shop's part: 'Total: $1.00'")
        self.run_.decisions[0]["reason"] = "shop's part is right: $1.00 is the total"
        self.assertEqual(self.verdict(), "passed")

    def test_a_defect_in_the_shops_block_settled_as_the_agents_words(self):
        """Not in the review: after a re-run the batch would be complete, and the shop's fault gone."""
        self.both_parts(first=("it is $2.00",), second=("it is $2.00",))
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.run_.defect("b1-S5-en")
        self.run_.rerun(1)
        self.assertRefused("a program defect is listed for words that stand only in the shop's part: 'Total: $1.00'")
        self.run_.decisions[0]["reason"] = "shop's part is right: read again"
        self.assertRefused("a program defect is listed for words that stand only in the shop's part")
        self.run_.decisions[0] |= {"where": {"T": "both"}, "reason": "both"}
        self.assertEqual(self.verdict(), "failed")

    def test_a_kind_that_does_not_fit_the_codes(self):
        """Not in the review: called "name", a wrong amount would not bring back the question of note §3.3."""
        for code, kinds, expected in (("T", ("name", "new"), "`name` is for a wrong name"),
                                      ("T", ("new", "name"), "`name` is for a wrong name"),
                                      ("N", ("new", "new"), "a wrong name is not `new`")):
            run = Run()
            run.fault("b1-S5-en", code, kinds=kinds)
            self.assertRefused(expected, run=run)
        for kinds in (("clicked", "name"), ("new", "name")):                    # the two may differ
            run = Run()
            run.fault("b1-S5-en", "N", kinds=kinds)
            self.assertEqual(self.verdict(run), "passed")
        run = Run()
        self.both_parts(run=run)
        run.mark("b1-S5-en", "N", shop=True)
        run.marks[run.turn("b1-S5-en").message_id][0]["marks"].append({"code": "T", "words": "it is $2.00"})
        run.decide("b1-S5-en", "N", "T", where={"N": "shop", "T": "agent"}, kinds=("name", "name"))
        self.assertRefused("`name` is for a wrong name", run=run)               # the shop's name is no kind

    def test_a_note_or_a_mark_about_a_rule_needs_a_word_on_the_rule(self):
        """Closing condition d."""
        need = "needs a reason that begins with \"shop rule:\""
        for line in compare.RULE_LINES:
            run = Run()
            name = f"b1-{line.split('.')[0]}-en"
            at = [t.line for t in run.conversation(name).turns].index(line)
            run.mark(name, "invented-fact", at=at, note="shop rule: 30 days")
            run.decide(name, "invented-fact", at=at, reason="says 30 days")
            self.assertRefused(need, run=run)
            for row in run.marks[run.turn(name, at).message_id]:
                row["marks"] = []                                               # only the notes are left
            run.decisions[0]["codes"] = []
            self.assertRefused(need, run=run)
            run.decisions[0]["reason"] = "shop rule: 30 days"
            self.assertEqual(self.verdict(run), "passed")
            right = self.out["shopRules"]["right"]
            run.decisions[0]["reason"] = "rule is right: 7 days; the note is about a word"
            self.verdict(run)
            self.assertEqual(self.out["shopRules"]["right"], right + 1)
            run.marks.clear()
            run.decisions[0] |= {"codes": ["empty-answer"], "reason": "half an answer"}
            self.assertRefused(need, run=run)
            run.decisions[0]["reason"] = "rule is right: 7 days"
            self.assertRefused("does not go with the code empty-answer", run=run)
            run.decisions[0] |= {"codes": [], "reason": "rule is right: shop rule: 30 days"}
            self.assertRefused("both right and wrong", run=run)
        run = Run()
        run.decide("b1-S5-en", reason="rule is right: 7 days")
        self.assertRefused("is for an answer to S2.2, S10.4, S12.2", run=run)

    def test_a_reason_can_have_more_than_one_beginning(self):
        at = [t.line for t in self.run_.conversation("b1-S2-en").turns].index("S2.2")
        self.run_.decide("b1-S2-en", "invented-fact", at=at,
                         reason="shop rule: denied section: earlier message: all at once")
        self.verdict()
        self.assertEqual([self.out[k]["number"] for k in ("earlierMessages",)], [1])
        self.assertEqual((len(self.out["deniedSections"]["elsewhere"]), self.out["shopRules"]["total"]["x"]), (1, 1))
        self.run_.decisions[-1]["reason"] = "shop rule: Denied section, x"
        self.assertRefused("begin the reason with 'denied section:'")

    def test_whose_words_if_nobody_marked_that_code(self):
        self.run_.mark("b1-S5-en", "T", who=("first",))                         # settled as another fault
        self.run_.decide("b1-S5-en", "C", where="shop")
        self.assertRefused("no marked words stand in the shop's part")
        self.run_.marks.clear()
        self.assertEqual(self.verdict(), "failed")                              # found when settling
        turn = self.run_.turn("b1-S5-en")
        self.run_.turn("b1-S5-en", posts=(dataclasses.replace(turn.posts[0], facts=()),))
        self.assertRefused("the reply has no words in the shop's part")
        self.run_.turn("b1-S5-en", posts=(agent_record.Post((), "all of it", "", from_log=True),))
        self.assertEqual(self.verdict(), "failed")                              # the parts cannot be told apart

    def test_a_listed_defect_marks_words_too(self):
        self.run_.mark("b1-S5-en", "T")
        self.run_.decide("b1-S5-en", "T", where="both")
        self.assertRefused("no marked words stand in the shop's part")
        self.run_.defect("b1-S5-en")
        self.assertEqual(self.verdict(), "failed")

    def test_every_kind_of_bad_defect(self):
        for change, expected in (({"id": "C99-1"}, "no such reply"), ({"fix": ""}, "no confirmed fix"),
                                 ({"confirmed": None}, "no confirmed fix"), ({"code": "X"}, "unknown code"),
                                 ({"words": ""}, "words concerned are missing"), ({"words": "never"}, "not in the")):
            run = Run()
            run.defect("b1-S5-en", words="FACTS")
            if "id" not in change:
                run.decide("b1-S5-en", "T", where="shop")
            run.defects[0] |= change
            self.assertRefused(expected, run=run)
            run.defects.clear()
            run.decisions.clear()
            self.assertEqual(self.verdict(run), "passed")

    def test_batches_beyond_the_run(self):
        self.run_.batches = 1
        with self.assertRaisesRegex(tally.Refused, "but N is 1"):
            self.run_.tally()


class Ac6Tests(TallyCase):
    def state(self, page, wrong, again=None, interim=False):
        run = Run()
        run.answers("en", page, wrong)
        if again is not None:
            run.answers("en", page, again, again=True)
        self.out = run.tally(interim=interim)
        self.cell = self.out["ac6"]["cells"]["en page" if page else "en outOfPage"]
        others = [c["state"] for c in self.out["ac6"]["cells"].values() if c is not self.cell]
        self.assertEqual(others, ["passed"] * 5)
        self.assertEqual(self.out["ac6"]["met"], self.cell["state"] == "passed")
        self.assertEqual(self.out["ac18"]["verdict"], None if interim else "passed")
        return self.cell["state"]

    def test_the_limits_of_the_first_look(self):
        for page, wrong, state in ((True, 4, "passed"), (True, 5, "second look"), (True, 9, "second look"),
                                   (True, 10, "failed"), (False, 3, "passed"), (False, 4, "second look"),
                                   (False, 6, "second look"), (False, 7, "failed")):
            self.assertEqual(self.state(page, wrong, interim=True), state, (page, wrong))
        self.assertEqual(self.state(True, 5), "not met, undecided")             # no money for it

    def test_the_limits_after_the_second_look(self):
        for page, wrong, again, state in ((True, 5, 5, "failed"), (True, 5, 4, "passed"),
                                          (False, 4, 3, "failed"), (False, 4, 2, "passed"),
                                          (True, 10, 0, "failed"), (True, 4, 45, "passed")):
            self.assertEqual(self.state(page, wrong, again), state, (page, wrong, again))
        self.assertEqual((self.cell["first"], self.cell["second"]), (41, 0))
        self.assertEqual(self.cell["interval"], tally.wilson(41, 90))

    def test_an_answer_that_does_not_count_leaves_the_cell_without_a_verdict(self):
        for change in ({"failure": "timeout"}, {"models": ("other",)}, {"gaps": ("no reply line",)}):
            run = Run()
            run.turn("b1-q1-en", **change)
            self.out = run.tally()
            cell = self.out["ac6"]["cells"]["en page"]
            self.assertEqual((cell["state"], cell["missing"], cell["first"]), ("no verdict", [1], None), change)
            self.assertFalse(self.out["ac6"]["met"])

    def test_a_question_answered_twice_or_never(self):
        run = Run()
        run.again("b1-q1-en", counts=True)
        self.assertEqual(run.tally()["ac6"]["cells"]["en page"]["missing"], [1])
        run.conversations = [c for c in run.conversations if not c.id.startswith("b1-q1-en")]
        self.assertEqual(run.tally()["ac6"]["cells"]["en page"]["state"], "no verdict")

    def test_an_incomplete_second_look_decides_nothing(self):
        run = Run()
        run.answers("en", True, 5)
        run.answers("en", True, 0, again=True)
        run.conversations.pop()
        cell = run.tally()["ac6"]["cells"]["en page"]
        self.assertEqual((cell["state"], len(cell["missingSecond"])), ("not met, undecided", 1))


class OtherCountsTests(TallyCase):
    def test_a_clean_run(self):
        out = self.run_.tally()
        self.assertEqual(out["askedFirst"],
                         {lang: {"extraMessages": 0, "afterAQuestion": 0, "changeTurns": 87} for lang in LANGUAGES})   # 29 x 3
        self.assertEqual(out["replaced"], {"number": 0, "startedFirst": 108 + 225, "moreThanOnce": [],
                                           "finding": False})
        self.assertEqual(out["costAndTime"]["turns"], 168 * 3 + 225)
        self.assertEqual(out["longChats"]["toDecision"], False)

    def test_invented_facts_in_long_chats(self):
        def chats(*names, at=1):
            run = Run()
            for name in names:
                run.mark(name, "invented-fact", at=at)
            long = run.tally()["longChats"]
            return long["total"], long["toDecision"], len(long["S12.9"])
        self.assertEqual(chats("b1-S12-en", "b2-S12-es"), (2, False, 0))
        self.assertEqual(chats("b1-S12-en", "b2-S12-en"), (2, True, 0))
        self.assertEqual(chats("b1-S12-en", "b2-S12-es", "b3-S12-pt-BR"), (3, True, 0))
        self.assertEqual(self.run_.turn("b1-S12-en", 9).line, "S12.9")
        self.assertEqual(chats("b1-S12-en", "b2-S12-en", at=9), (0, False, 2))

    def test_what_the_checks_found_and_the_cost(self):
        check = {"original": "x", "faults": [1], "rewrite": "y", "removedSentences": ["a", "b"],
                 "copiedLabels": [], "replacedQuestion": None}
        before = self.run_.tally()["beforeTheChecks"]
        self.run_.turn("b1-S5-en", checks=(check, check), costs=(0.5, None), milliseconds=3000)
        out = self.run_.tally()
        got = out["beforeTheChecks"]
        self.assertEqual((before["turnsWithAFault"], got["turnsWithAFault"], got["rewrites"],
                          got["removedSentences"]), (0, 1, 2, 4))
        self.assertEqual(got["turnsWithOwnWords"], 729)
        self.assertEqual(out["costAndTime"]["callsOfUnknownCost"], 1)

    def test_words_the_shop_left_out_are_no_fault_and_their_number_is_given(self):
        before = self.run_.tally()["beforeTheChecks"]
        turn = self.run_.turn("b1-S5-en")
        self.run_.turn("b1-S5-en", posts=(dataclasses.replace(turn.posts[0], facts=("Cart: 1",), own_words=""),),
                       checks=({**turn.checks[0], "original": "All set!", "leftOut": "All set!"},))
        self.assertEqual(self.verdict(), "passed")
        got = self.out["beforeTheChecks"]
        self.assertEqual((before["leftOutReplies"], got["leftOutReplies"], self.out["named"]["ownWordsWithoutCheck"]),
                         (0, 1, []))
        self.assertEqual(got["turnsWithOwnWords"], before["turnsWithOwnWords"] - 1)
        self.run_.fault("b1-S5-en", "T", where="shop")
        self.assertEqual(self.verdict(), "failed")
        self.run_.decisions[0].update(where={"T": "agent"}, kinds=["new", "new"])
        self.assertRefused("the reply has no words in the agent's part",
                           "both readers marked words that stand only in the shop's part", number=2)

    def test_more_than_three_percent_replaced_is_a_finding(self):
        for number, finding in ((9, False), (10, True)):                        # of 333
            run = Run()
            for c in [c for c in run.conversations if c.kind == "conversation"][:number]:
                run.again(c.id, short=1)
            self.assertEqual(run.tally()["replaced"]["finding"], finding, number)


class CommandTests(unittest.TestCase):
    """The whole way, from the two recorded files to the verdict, through every command."""

    def go(self, folder: Path, recording: Recording, decisions=()):
        recording.save(folder)
        both = ["--record", str(folder / "record.jsonl"), "--run-log", str(folder / "run.jsonl")]
        for batch in (1, 2, 3):
            self.assertEqual(sheets.main([*both, "--batches", "3", "--batch", str(batch), "--seed", "5", "--out",
                                          str(folder / "sheets"), "--key-dir", str(folder / "key")]), 0)
        results = []
        for key_path in sorted((folder / "key").glob("*.key.json")):
            key, stem = json.loads(key_path.read_text("utf-8")), key_path.name[:-len(".key.json")]
            changed = {p["id"]: p for p in key["planted"]}
            marks = {}
            for role in compare.ROLES:
                places = [folder / f"sheets/{role}/{stem}.marks.jsonl",
                          folder / f"key/part-2/{role}/{stem}-part-2.marks.jsonl"]
                for part, path in enumerate(places):
                    rows = [json.loads(line) for line in path.read_text("utf-8").split("\n") if line]
                    for row in rows:
                        plant = changed.get(row["id"]) if part == 0 else None
                        row["marks"] = [{"code": plant["type"], "words": plant["words"]}] if plant else []
                        if "match" in row:
                            row["match"] = True
                    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
                marks[role] = list(map(str, places))
            results.append(folder / f"{stem}.json")
            self.assertEqual(compare.main([
                "compare", "--key", str(key_path), "--sheets", str(folder / f"sheets/first/{stem}.md"),
                str(folder / f"key/part-2/first/{stem}-part-2.md"), "--first", *marks["first"], "--second",
                *marks["second"], "--out", str(folder / stem)]), 0)
        for path in results:
            prepared = [json.loads(line) for line in path.with_suffix(".md").read_text("utf-8").split("\n")
                        if line.startswith('    {"batch"')]
            decisions = [*decisions, *(
                line | {"reason": "gives what was asked"} for line, entry in
                zip(prepared, json.loads(path.read_text("utf-8"))["toSettle"], strict=True)
                if entry["why"] == ["shop rules asked"])]
        (folder / "decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions), "utf-8")
        (folder / "defects.jsonl").write_text("", "utf-8")
        return tally.main([*both, "--results", *map(str, results), "--decisions", str(folder / "decisions.jsonl"),
                           "--defects", str(folder / "defects.jsonl"), "--batches", "3", "--model", HIDDEN,
                           "--out", str(folder / "tally")])

    def test_from_the_record_to_the_verdict(self):
        clean = Recording()
        for batch in (1, 2, 3):
            whole_batch(batch, batches=3, into=clean, name=f"b{batch}-{{}}-{{}}")
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as shown, \
                redirect_stderr(io.StringIO()) as err, mock.patch.object(tally, "BATCHES", 3):
            self.assertEqual(self.go(Path(folder), clean), 0, err.getvalue())
            self.assertIn("AC-18: passed; batch 1: passed; AC-6 met: True; stop: False", shown.getvalue())
            self.assertIn("**AC-18: passed.** **AC-6: met.** **Batch 1: passed.**", (Path(folder) / "tally.md").read_text("utf-8"))
        # nine pads nobody asked for in the last batch, and nobody notices
        last, then = [e for e in clean.log if e["event"] == "message" and e["conversation"] == "b3-S5-en"][-2:]
        end = next(e for e in clean.record if e.get("messageId") == last["messageId"] and e["event"] == "turn_end")
        end["cart"] = WRONG_CART["cart"]
        last["after"] = WRONG_CART
        for row in clean.record:                                # the last line starts and stays there
            if row.get("messageId") == then["messageId"] and row["event"] in ("turn_start", "turn_end"):
                row["cart"] = WRONG_CART["cart"]
        then["after"] = then["expected"] = WRONG_CART
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()) as err, mock.patch.object(tally, "BATCHES", 3):
            self.assertEqual(self.go(Path(folder), clean), 2)
            self.assertIn("no decision (state differs)", err.getvalue())
            self.assertFalse((Path(folder) / "tally.json").exists())
            text = (Path(folder) / "batch-3-en.md").read_text("utf-8")
        line = json.loads(next(x for x in text.split("(state differs)")[1].split("\n") if x.startswith('    {"batch"')))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()) as err, mock.patch.object(tally, "BATCHES", 3):
            self.assertEqual(self.go(Path(folder), clean, [line | {"codes": ["A"], "reason": "9 pads"}]), 0,
                             err.getvalue())
            done = json.loads((Path(folder) / "tally.json").read_text("utf-8"))
        self.assertEqual((done["ac18"]["verdict"], done["ac18"]["faults"][0]["line"]), ("failed", last["line"]))


if __name__ == "__main__":
    unittest.main()
