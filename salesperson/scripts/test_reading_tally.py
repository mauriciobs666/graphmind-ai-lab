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
        self.given_up = None
        self.missed: dict[str, int] = {role: 0 for role in compare.ROLES}
        self.results = None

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

    def mark(self, name, *codes, at=0, who=compare.ROLES, match=None, note=""):
        turn = self.turn(name, at)
        match = match if match is not None else (True if self.conversation(name).kind == "question" else None)
        words = turn.posts[0].own_words if turn.posts else ""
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

    def decide(self, name, *codes, at=0, match=None, disputed=False, **more):
        self.decisions.append({**self.place(name, at), "codes": list(codes), "match": match,
                               "disputed": disputed, "reason": "by the text", **more})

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
                item = {"stateDiffers": m.state_differs, "beforeExtra": m.before_extra, "blocksDiffer": list(m.blocks_differ)}
                why = compare.why_settle(first, second, text, item, [])
                entry = {"id": f"{c.id}-{at}", "messageId": turn.message_id, "first": first, "second": second,
                         "mustStay": compare.must_stay(first, second, text)}
                result["toSettle" if why else "agreed"].append({**entry, **({"why": why} if why else {})})
        for role, number in self.missed.items():
            for result in [r for r in out.values() if r["planted"]][:number]:
                result["planted"][0][role] = False
        return list(out.values())

    def tally(self, **more) -> dict:
        return tally.tally(self.conversations, SCRIPTS, self.results or self.compared(), self.decisions,
                           self.defects, self.given_up, batches=self.batches, model=HIDDEN, **more)


class TallyCase(unittest.TestCase):
    def setUp(self):
        self.run_ = Run()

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
        self.assertEqual((self.out["readerTest"]["planted"], self.out["settled"]), (18, []))

    def test_one_fault_in_the_last_batch_fails_with_each_code(self):
        for code in "NTCAO":
            run = Run()
            run.mark("b3-S5-es", code)
            self.assertEqual(self.verdict(run), "failed", code)
            self.assertEqual((self.out["ac18"]["total"]["x"], self.out["ac18"]["perLanguage"]["es"]["x"]), (1, 1))
            self.assertEqual([f["faults"] for f in self.out["ac18"]["faults"]], [[code]])
            self.assertEqual(self.out["faultsPerScript"], {"en": {}, "pt-BR": {}, "es": {"S5": {code: 1}}})

    def test_two_faulty_replies_are_one_faulty_conversation(self):
        self.run_.mark("b3-S5-es", "N")
        self.run_.mark("b3-S5-es", "T", "C", at=1)
        self.verdict()
        self.assertEqual((self.out["ac18"]["total"]["x"], len(self.out["ac18"]["faults"])), (1, 2))

    def test_a_fault_in_a_replaced_conversation_fails_and_stays_out_of_the_rate(self):
        self.run_.mark(self.run_.again("b2-S5-en", short=2), "T")
        self.assertEqual(self.verdict(), "failed")
        a = self.out["ac18"]
        self.assertEqual((a["total"]["n"], a["total"]["x"], a["faults"], len(a["faultsOutsideTheRate"])),
                         (108, 0, [], 1))
        self.assertEqual(self.out["replaced"]["number"], 1)

    def test_a_replaced_conversation_without_a_fault_passes(self):
        self.run_.again("b2-S5-en", short=2)
        self.assertEqual(self.verdict(), "passed")

    def test_a_fault_in_a_stopped_attempt_fails(self):
        def stopped(fault):
            run = Run()
            run.rerun(2)
            # attempt 1 of batch 2 ended after two conversations
            chats = [c for c in run.conversations if c.batch == 2 and c.attempt == 1 and c.kind == "conversation"]
            run.conversations = [c for c in run.conversations if c not in chats[2:]]
            if fault:
                run.mark(chats[1].id, "C")
            return run
        self.assertEqual(self.verdict(stopped(False)), "passed")
        self.assertEqual(self.out["ac18"]["total"]["n"], 108)
        self.assertEqual(self.verdict(stopped(True)), "failed")
        self.assertEqual((self.out["ac18"]["total"]["x"], len(self.out["ac18"]["faultsOutsideTheRate"])), (0, 1))

    def test_a_fault_in_an_answer_is_shown_and_does_not_fail_ac18(self):
        self.run_.mark("b1-q1-en", "N", match=False)
        self.assertEqual(self.verdict(), "passed")
        self.assertEqual(len(self.out["ac18"]["faultsInAnswers"]), 1)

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
        self.run_.mark("b3-S8-en", "N")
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
        self.run_.mark("b2-S5-en", "T")
        self.assertEqual(self.verdict(interim=True), "failed")

    def test_the_stop_rule_from_the_second_batch_on(self):
        chats = [c.id for c in self.run_.conversations if c.kind == "conversation"]
        for name in [c for c in chats if c.startswith("b1")][:7]:
            self.run_.mark(name, "T")
        self.verdict(interim=True)
        self.assertEqual((self.out["ac18"]["stop"], self.out["ac18"]["faultyAfterBatch"]), (False, {2: 7, 3: 7}))
        self.run_.mark([c for c in chats if c.startswith("b2")][0], "T")
        self.verdict(interim=True)
        self.assertEqual((self.out["ac18"]["stop"], self.out["ac18"]["faultyAfterBatch"]), (True, {2: 8, 3: 8}))
        run = Run()
        for name in [c for c in chats if c.startswith("b1")][:9]:
            run.mark(name, "T")
        run.conversations = [c for c in run.conversations if c.batch == 1]
        self.verdict(run, interim=True)
        self.assertFalse(self.out["ac18"]["stop"])                      # only from batch 2 on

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
        self.assertRefused("so T or C is needed")
        self.run_.decisions.clear()
        self.run_.decide("b1-S5-en", "T")
        self.assertEqual(self.verdict(), "failed")

    def broken(self, after):
        run = Run()
        turn = run.turn("b1-S5-en")
        run.conversation("b1-S5-en").counts = False
        run.turn("b1-S5-en", failure="timeout", after=after or turn.before)
        run.mark("b1-S5-en", "A")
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
        run.mark("b1-S5-en", "A", at=1)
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
        run = self.with_extra()
        run.mark("b1-S5-en", "A")
        self.assertEqual(self.verdict(run), "failed")

    def test_no_later_reply_excuses_the_first_one(self):
        for change in ({"models": ("other",)}, {"failure": "timeout"}):
            for codes, verdict in ((("A",), "failed"), ((), "not completed")):
                run = self.with_extra(**change)
                run.decide("b1-S5-en", *codes)
                self.assertEqual(self.verdict(run), verdict, (change, codes))
        for codes, verdict in ((("A",), "failed"), ((), "not completed")):
            run = self.with_extra()
            run.defect("b1-S5-en", at=1)
            run.decide("b1-S5-en", at=1)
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
        self.run_.mark("b1-S5-en", "N", "invented-fact")
        self.assertEqual(self.verdict(), "not completed")
        self.assertEqual((len(self.out["otherModel"]), self.out["ac18"]["faults"]), (1, []))
        self.assertEqual(self.out["counted"]["en"]["invented-fact"]["inChats"], 0)
        self.run_.turn("b1-S5-en", models=(HIDDEN, "other"))                    # one of two calls
        self.assertEqual(self.verdict(), "not completed")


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
        self.run_.mark(c.id, "T")
        self.assertEqual(self.verdict(), "failed")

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

    def test_a_wrong_opener_is_a_program_defect(self):
        self.opener(self.run_)
        self.assertEqual(self.verdict(), "not completed")
        self.assertIn("wrong block in an opening message", self.out["ac18"]["incomplete"][2][-1])
        text = tally.as_text(self.out)
        self.assertIn("## Wrong block in an opening message of the shop (a program defect): 1", text)
        self.run_.rerun(2)                              # the copies have the wrong block too
        self.assertEqual(self.verdict(), "not completed")
        for c in [c for c in self.run_.conversations if c.attempt == 2 and c.script == "S2"]:
            self.opener(self.run_, c.id, ())
        self.assertEqual(self.verdict(), "passed")
        self.assertIn("Total: $1.00", tally.as_text(self.out))

    def test_a_wrong_opener_may_have_led_to_the_batch_given_up(self):
        run = Run(4)
        run.rerun(2)
        self.opener(run)
        run.conversations = [c for c in run.conversations if c.batch != 4 or c.kind == "question"]
        run.given_up = {"batch": 4, "defect": {"batch": 2, "attempt": 1}, "calculation": "12.10 of 14.50"}
        self.assertEqual(self.verdict(run), "passed")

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
        self.marks()

    def marks(self, *codes):
        """Both mark the block, and `codes` on the agent's own words."""
        self.run_.mark(self.name, *codes)
        for row in self.run_.reading(self.name, self.run_.turn(self.name).message_id):
            row["marks"].append({"code": "T", "words": self.block})

    def test_a_listed_defect_is_no_fault_of_the_agent(self):
        self.run_.decide(self.name, "T")
        self.assertEqual(self.verdict(), "failed")                              # not listed
        self.run_.defect(self.name)
        self.run_.decisions.clear()
        self.assertRefused("no decision (block differs, program defect)")
        self.run_.decide(self.name)
        self.assertEqual(self.verdict(), "passed")
        self.assertEqual((len(self.out["programDefects"]), self.out["ac18"]["total"]["n"]), (1, 108))

    def test_a_second_fault_in_the_same_reply_counts_even_with_the_same_code(self):
        self.run_.defect(self.name)
        for code in ("T", "N"):
            self.run_.decisions.clear()
            self.run_.decide(self.name, code)
            self.assertEqual(self.verdict(), "failed", code)

    def test_a_defect_takes_out_no_other_code_both_readers_marked(self):
        self.marks("N")
        self.run_.defect(self.name)
        self.run_.decide(self.name)
        self.assertRefused("takes out N")

    def test_a_defect_of_the_cart_does_not_cover_a_wrong_block(self):
        self.run_.marks.clear()
        self.run_.defect(self.name, "A", words="")
        self.run_.decide(self.name)
        self.assertRefused("so T or C is needed")

    def test_a_defect_with_another_code_does_not_cover_a_wrong_block(self):
        self.run_.marks.clear()
        self.run_.defect(self.name, "wrong-language")
        self.run_.decide(self.name)
        with self.assertRaises(tally.Refused):
            self.run_.tally()

    def test_every_wrong_block_needs_its_own_defect(self):
        facts = ("Total: $1.00", "Order:\n- 2 pads")
        self.run_.marks.clear()
        turn = self.run_.turn(self.name)
        self.run_.turn(self.name, blocks_differ=facts,
                       posts=(dataclasses.replace(turn.posts[0], facts=facts),))
        self.run_.defect(self.name, words="Total: $1.00")
        self.run_.decide(self.name)
        self.assertRefused("quotes its line: 'Order:")
        self.run_.defect(self.name, "C", words="- 2 pads")
        self.assertEqual(self.verdict(), "passed")
        self.run_.defects.pop()
        self.run_.decisions[0]["codes"] = ["C"]
        self.assertEqual(self.verdict(), "failed")

    def test_a_defect_covers_an_agreed_code_only_where_its_words_stand(self):
        own = "It costs $1.00"
        turn = self.run_.turn(self.name)
        self.run_.turn(self.name, blocks_differ=("Total: $1.00",),
                       posts=(dataclasses.replace(turn.posts[0], facts=("Total: $1.00",), own_words=own),))
        self.run_.defect(self.name, words="Total: $1.00")
        self.run_.decide(self.name)
        rows = self.run_.reading(self.name, turn.message_id)
        for first, second, stays in (("$1.00", "$1.00", True), (own, own, True), ("Total: $1.00", "$1.00", False),
                                     ("Total: $1.00", "Total: $1.00", False)):
            for row, words in zip(rows, (first, second)):
                row["marks"] = [{"code": "T", "words": words}]
            if stays:
                self.assertRefused("takes out T")
            else:
                self.assertEqual(self.verdict(), "passed", (first, second))

    def test_a_defect_that_was_not_followed_by_a_rerun_leaves_the_batch_incomplete(self):
        self.run_.conversations = [c for c in self.run_.conversations if c.attempt == 1]
        self.run_.defect(self.name)
        self.run_.decide(self.name)
        self.assertEqual(self.verdict(), "not completed")
        self.assertIn("program defect at batch 2 en", self.out["ac18"]["incomplete"][2][0])

    def test_a_wrong_state_by_the_program_is_no_fault_if_listed(self):
        run = Run()
        run.rerun(2)
        run.turn(self.name, -1, after=WRONG_CART)
        at = len(run.conversation(self.name).turns) - 1
        run.defect(self.name, "A", at=at, words="")
        run.decide(self.name, at=at)
        self.assertEqual(self.verdict(run), "passed")

    def test_a_defect_in_an_answer_takes_the_answer_out_until_it_is_asked_again(self):
        run = Run()
        run.rerun(2)
        question = next(c.id for c in run.conversations if c.batch == 2 and c.kind == "question"
                        and c.language == "en" and int(c.turns[0].line) <= 45)
        words = run.turn(question).posts[0].own_words
        run.defect(question, words=words)
        run.decide(question, match=True)
        self.verdict(run)
        self.assertEqual((self.out["ac6"]["cells"]["en page"]["state"], self.out["ac6"]["met"]),
                         ("no verdict", False))
        run.again(question, attempt=2, counts=True)
        self.assertEqual(self.verdict(run), "passed")
        self.assertTrue(self.out["ac6"]["met"])


class GivenUpTests(TallyCase):
    def setUp(self):
        self.run_ = Run(4)
        self.run_.rerun(2)
        self.run_.defect("b2-S5-en")
        self.run_.decide("b2-S5-en")
        self.run_.conversations = [c for c in self.run_.conversations
                                   if c.batch != 4 or c.kind == "question"]
        self.entry = {"batch": 4, "defect": {"batch": 2, "attempt": 1}, "calculation": "12.10 of 14.50"}

    def test_given_up_by_the_rule_passes_on_one_batch_less(self):
        self.assertEqual(self.verdict(), "not completed")                       # cut off by the budget
        self.run_.given_up = self.entry
        self.run_.results = [r | {"planted": []} if r["batch"] == 4 else r for r in self.run_.compared()]
        self.assertEqual(self.verdict(), "passed")
        self.assertEqual(self.out["ac18"]["total"]["n"], 108)
        self.assertTrue(self.out["ac6"]["met"])

    def test_each_wrong_entry_is_refused(self):
        for change, expected in (({"batch": 3}, "not batch 4"), ({"calculation": ""}, "calculation"),
                                 ({"defect": {"batch": 1, "attempt": 1}}, "led to a re-run"),
                                 ({"defect": "a wrong total"}, "led to a re-run")):
            self.run_.given_up = self.entry | change
            self.assertRefused(expected, number=2 if "batch" in change else 1)
        self.run_.given_up = self.entry
        self.run_.conversations.append(next(_copied(c) for c in recorded(4) if c.id == "b4-S5-en"))
        self.assertRefused("one of its conversations is in the run log")

    def test_a_defect_without_a_rerun_is_no_reason(self):
        self.run_.given_up = self.entry
        self.run_.conversations = [c for c in self.run_.conversations if c.attempt == 1]
        self.assertRefused("led to a re-run")

    def test_at_least_three_batches_remain(self):
        run = Run(3)
        run.rerun(2)
        run.defect("b2-S5-en")
        run.decide("b2-S5-en")
        run.conversations = [c for c in run.conversations if c.batch != 3 or c.kind == "question"]
        run.given_up = self.entry | {"batch": 3}
        self.assertRefused("fewer than 3 batches remain", run=run)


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
        self.assertEqual(self.verdict(), "passed")
        self.run_.decisions[0]["codes"] = ["N"]
        self.assertEqual(self.verdict(), "failed")

    def test_every_case_is_named_at_once(self):
        self.run_.mark("b1-S5-en", "N", who=("second",))
        self.run_.mark("b2-S5-en", "N", who=("first",))
        self.run_.defect("b3-S5-en", fix="")
        self.assertRefused("batch 1 en", "batch 2 en", "no confirmed fix", number=3)

    def test_a_decision_may_add_a_fault_but_not_take_out_an_agreed_one(self):
        self.run_.decide("b1-S5-en", "C")                                       # nobody marked it
        self.assertEqual(self.verdict(), "failed")
        run = Run()
        run.mark("b1-S5-en", "T", "N")
        run.decide("b1-S5-en", "N")
        self.assertRefused("takes out T", run=run)
        run.decisions[0]["codes"] = ["N", "T", "C"]
        self.assertEqual(self.verdict(run), "failed")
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

    def test_every_kind_of_bad_defect(self):
        for change, expected in (({"id": "C99-1"}, "no such reply"), ({"fix": ""}, "no confirmed fix"),
                                 ({"confirmed": None}, "no confirmed fix"), ({"code": "X"}, "unknown code"),
                                 ({"words": ""}, "words concerned are missing"), ({"words": "never"}, "not in the")):
            run = Run()
            run.defect("b1-S5-en", words="FACTS")
            run.defects[0] |= change
            self.assertRefused(expected, run=run)
            run.defects.clear()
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
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.go(Path(folder), clean), 0, err.getvalue())
            self.assertIn("AC-18: passed; AC-6 met: True; stop: False", shown.getvalue())
            self.assertIn("**AC-18: passed.** **AC-6: met.**", (Path(folder) / "tally.md").read_text("utf-8"))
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
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.go(Path(folder), clean), 2)
            self.assertIn("no decision (state differs)", err.getvalue())
            self.assertFalse((Path(folder) / "tally.json").exists())
            text = (Path(folder) / "batch-3-en.md").read_text("utf-8")
        line = json.loads(next(x for x in text.split("\n") if x.startswith('    {"batch"')))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.go(Path(folder), clean, [line | {"codes": ["A"], "reason": "9 pads"}]), 0,
                             err.getvalue())
            done = json.loads((Path(folder) / "tally.json").read_text("utf-8"))
        self.assertEqual((done["ac18"]["verdict"], done["ac18"]["faults"][0]["line"]), ("failed", last["line"]))


if __name__ == "__main__":
    unittest.main()
