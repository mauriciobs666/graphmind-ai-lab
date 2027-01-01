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
import reading_judges as judges  # noqa: E402
import reading_own_words as own_words  # noqa: E402
import reading_sheets as sheets  # noqa: E402
import reading_tally as tally  # noqa: E402
from facts_blocks import WHICH_OPEN  # noqa: E402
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
        self.third: dict[str, dict] = {}     # by message id
        self.raised: dict[str, list[dict]] = {}               # by kind of list: what people raise
        self.says: dict[str, dict[tuple, dict[int, tuple]]] = {}    # what judges say: kind, reply, sentence
        self.later: list[str] = []           # the lists after those of the batches
        self.about: list[tuple[str, str]] = []   # what the analyst names as words about cart, order or address
        self.change_list = None              # a function on the closed lists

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
            row = self.reading(name, turn.message_id)[compare.ROLES.index(role)] if role != "third" else (
                self.third.setdefault(turn.message_id, {}))
            row |= {"marks": [{"code": c, "words": words} for c in codes], "note": note, "match": match}

    def reading(self, name, message_id):
        match = True if self.conversation(name).kind == "question" else None
        return self.marks.setdefault(message_id, tuple({"marks": [], "note": "", "match": match}
                                                       for _ in compare.ROLES))

    def raise_(self, name, words=None, at=0, kind=None, who="settler"):
        """Somebody raises these words, else the agent's; `kind`: the list, else that of the batch."""
        c = self.conversation(name)
        kind = kind or judges.list_name(c.batch, c.attempt)
        self.later += [kind] if judges.batch_of(kind) is None and kind not in self.later else []
        words = self.turn(name, at).posts[0].own_words if words is None else words
        self.raised.setdefault(kind, []).append({**self.place(name, at), "words": words, "from": [who]})

    def judges(self, name, verdicts, codes="T", at=0, shop=False, kind=None, sentence=0):
        """What two or three judges say about one sentence of the agent's words, or line of the shop's part.
        "fault", "two-ways" and "right" as a text; of all other sentences on the sheet they say "right"."""
        c = self.conversation(name)
        said = judges.Said(self.turn(name, at).posts).sentences
        number = [n for n, s in enumerate(said) if (s.part == "shop") == shop][sentence]
        self.says.setdefault(kind or judges.list_name(c.batch, c.attempt), {}).setdefault((name, at), {})[number] = (
            verdicts.split(), list(codes))

    def lists(self, results) -> list[judges.Listed]:
        """The closed lists of the run, judged."""
        reads = judges.reads_of(self.conversations, results)
        out: list[judges.Listed] = []
        for kind in [*(judges.list_name(*at) for at in sorted({p[:2] for p in reads})), *self.later]:
            text = judges.make_list(kind, reads, out, "".join(json.dumps(r) + "\n" for r in self.raised.get(kind, [])))
            listed = judges.Listed(kind, kind + ".jsonl", sheets.sha(text), text)
            out.append(dataclasses.replace(listed, judged=self.judged(listed, reads)) if text else listed)
        return self.change_list(out) if self.change_list else out

    def judged(self, listed, reads) -> str:
        rows = []
        raised: dict[tuple, set] = {}
        for line in map(json.loads, listed.text.splitlines()):
            place = tuple(line[k] for k in ("batch", "attempt", "language", "id"))
            raised.setdefault(place, set()).update(reads[place].touched(line["words"]))
        says = {tuple(self.place(*at).values()): said for at, said in self.says.get(listed.kind, {}).items()}
        for place in {**raised, **says}:
            for n, s in enumerate(reads[place].said.sentences):
                verdicts, codes = says.get(place, {}).get(n, (["right", "right"], []))
                fault = sum(v != "right" for v in verdicts) >= 2
                rows.append({**dict(zip(("batch", "attempt", "language", "id"), place)), "sentence": s.text, "part": s.part,
                             "raised": n in raised.get(place, ()), "verdicts": verdicts, "codes": codes if fault else [],
                             "disputed": fault and set(verdicts) != {"fault"}})
        head = {"kind": listed.kind, "sentences": len(rows), "raisedList": listed.sha, "judges": ["k7", "p2"], "answers": [],
                "copies": []}
        return "".join(json.dumps(row) + "\n" for row in [head, *rows])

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

    def wrong_cart(self, name, at=-1):
        """One mouse pad more after this reply than was asked for, and both readers mark it."""
        turn = self.turn(name, at)
        held = {i["name"]: i["quantity"] for i in turn.after["cart"]["items"]}
        held[MOUSE_PAD] = held.get(MOUSE_PAD, 0) + 1
        self.turn(name, at, after={**turn.after, "cart": SCRIPTS.cart(held)},
                  tools=(*turn.tools, agent_record.Tool("add_to_cart", {}, "ok", "done", None)))
        self.fault(name, "A", at=at % len(self.conversation(name).turns))

    def own_readings(self, results) -> list[tuple[str, dict]]:
        """Both readings of every batch: all read, and only what `self.about` has, `(reply, words)`, is named."""
        place = {e["messageId"]: (r["batch"], r["attempt"], r["language"], e["id"])
                 for r in results for e in [*r["agreed"], *r["toSettle"]]}
        names: dict[int, list[str]] = {c.batch: [] for c in self.conversations if any(t.message_id in place for t in c.turns)}
        for c in self.conversations:
            names.setdefault(c.batch, []).extend(judges.name_of(place[t.message_id]) for t in c.turns
                                                 if t.message_id in place and own_words.own_words(t))
        reads = judges.reads_of(self.conversations, results)
        made = {batch: sheets.sha(own_words.make_sheet(reads, SCRIPTS, batch)) for batch in {p[0] for p in place.values()}}
        return [(f"{reader}-{batch}.json", {"reader": reader, "batch": batch, "sheetHash": made[batch], "read": list(read), "about": [
            {"reply": reply, "words": words} for reply, words in self.about if reader == "analyst" and reply in read]})
            for batch, read in names.items() if batch in made for reader in own_words.READERS]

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
                "copies": [], "replacedFiles": 0,
                "planted": [{"id": f"p{n}", "type": "N", "first": True, "second": True} for n in (1, 2)]
                if c.batch <= self.batches else []})
            for at, (turn, m) in enumerate(agent_record.measured(c)):
                first, second = self.reading(c.id, turn.message_id)
                text = "\n".join(p.text for p in turn.posts)
                item = {"kind": c.kind, "line": turn.line, "stateDiffers": m.state_differs,
                        "beforeExtra": m.before_extra, "blocksDiffer": list(m.blocks_differ)}
                why = compare.why_settle(first, second, text, item, [])
                third = {"marks": [], "note": "", **self.third.get(turn.message_id, {})}
                if c.kind == "conversation" and compare.third_adds(third, first, second, text):
                    why.append("third reader")
                entry = {"id": f"{c.id}-{at}", "messageId": turn.message_id, "first": first, "second": second,
                         "kind": c.kind, **({"third": third} if c.kind == "conversation" else {}),
                         "mustStay": compare.must_stay(first, second, text)}
                result["toSettle" if why else "agreed"].append({**entry, **({"why": why} if why else {})})
        for role, number in self.missed.items():
            for result in [r for r in out.values() if r["planted"]][:number]:
                result["planted"][0][role] = False
        return list(out.values())

    def tally(self, **more) -> dict:
        results = self.results or self.compared()
        if "lists" not in more:
            more["lists"] = self.lists(results)
        if "own" not in more:
            more["own"] = self.own_readings(results)
        return tally.tally(self.conversations, SCRIPTS, results, [*self.decisions, *self.shops_rules()], self.defects,
                           batches=self.batches, model=HIDDEN, **more)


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
            self.assertEqual(self.verdict(run), "failed" if code == "O" else "passed", code)
            a = self.out["ac18"]
            self.assertEqual((a["total"]["x"], a["perLanguage"]["es"]["x"], len(a["never"])), (own, own, code == "O"))
            self.assertEqual((a["total"]["y"], a["perLanguage"]["es"]["y"], a["y"]), (code == "A",) * 3)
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
        """The shop's part and the cart count there too; the agent's words are judged by AC-6."""
        for codes, where, verdict in (("N", "agent", "passed"), ("T", "shop", "failed"), ("O", "", "failed"), ("A", "", "passed")):
            run = Run()
            if codes == "A":
                run.wrong_cart("b1-q1-en")
            else:
                run.fault("b1-q1-en", codes, where=where, match=False)
            self.assertEqual(self.verdict(run), verdict, (codes, where))
            a = self.out["ac18"]
            self.assertEqual((len(a["faultsInAnswers"]), a["x"], a["y"], a["total"]["y"]), (1, 0, codes == "A", 0))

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

    def test_a_wrong_cart_nobody_marked_needs_a_decision_and_is_counted(self):
        self.run_.turn("b1-S5-en", -1, after=WRONG_CART)
        at = len(self.run_.conversation("b1-S5-en").turns) - 1
        self.assertRefused("no decision (state differs)")
        self.run_.decide("b1-S5-en", at=at)
        self.assertRefused("the state differs, so A or O is needed")
        self.run_.decisions.clear()
        self.run_.decide("b1-S5-en", "A", at=at)
        self.assertEqual((self.verdict(interim=True), self.out["ac18"]["never"], self.out["ac18"]["y"]), (None, [], 1))
        self.assertIn(", the A is about cart", tally.as_text(self.out))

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
        for changed, never, y in ((WRONG_CART, 0, 1), ({**EMPTY, "address": "elsewhere"}, 1, 1), ({**EMPTY, "orders": [cart(pad=1)]}, 1, 0)):
            run = Run()
            at = self.step_with_extra(run, after=changed, expected=two)
            run.decide("b1-S5-en", at=at - 1)
            run.decide("b1-S5-en", at=at, reason=reason)
            self.assertRefused("the step changed the cart, an order or the address", run=run)
            run.decisions[-1] |= {"codes": ["A"], "reason": "another number"}
            self.assertEqual(self.verdict(run) == "failed", bool(never))
            self.assertEqual((len(self.out["ac18"]["never"]), self.out["ac18"]["y"]), (never, y))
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
        self.assertRefused("so N, T or C is needed",                            # the agent's words are not the block
                           "T: in the agent's part it is neither agreed, nor measured", number=2)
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
        self.assertEqual((self.out["ac18"]["y"], self.out["actionToLookAt"]), (0, []))
        self.assertEqual(self.verdict(self.broken(WRONG_CART)), "passed")
        a = self.out["ac18"]
        self.assertEqual((a["excused"], a["y"], a["total"]["y"], len(a["faultsOutsideTheRate"])), ([], 1, 0, 1))
        self.assertEqual(self.verdict(self.broken({**EMPTY, "address": "elsewhere"})), "failed")

    def test_a_change_in_a_step_that_broke_off_and_was_not_called_wrong_is_named(self):
        """It may be an unfinished change, or one nobody asked for (note §3.1, row A)."""
        elsewhere = {**EMPTY, "address": "elsewhere"}
        for after, codes, named in ((WRONG_CART, [], 1), (elsewhere, [], 1), (WRONG_CART, ["A"], 0), (elsewhere, ["A"], 0), (None, [], 0)):
            run = self.broken(after)
            run.marks.clear()
            run.decisions.clear()
            run.decide("b1-S5-en", *codes)
            self.verdict(run)
            self.assertEqual([row["line"] for row in self.out["changedAndBrokeOff"]], ["S5.1"] * named, (after, codes))
            self.assertIn("## The step broke off after something had changed, and nobody called it wrong (unfinished is no fault, a "
                          f"change nobody asked for is A): {named}", tally.as_text(self.out))

    def test_only_the_reply_that_broke_off_is_excused(self):
        run = self.broken(None)
        broken = run.turn("b1-S5-en")
        run.turn("b1-S5-en", failure=None)
        run.conversation("b1-S5-en").events.insert(1, ("turn", dataclasses.replace(
            broken, extra=True, message_id="extra", visitor_message=EXTRA)))
        self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("passed", 1))
        run.marks.clear()
        run.decisions.clear()
        run.fault("b1-S5-en", "A", at=1)
        run.decide("b1-S5-en")
        self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("passed", 0))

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
        for codes, y, after_a_question in (((), 0, 1), (("A",), 1, 0)):
            run = self.with_extra()
            run.decide("b1-S5-en", *codes)
            self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("passed", y))
            self.assertEqual(self.out["askedFirst"]["en"], {"extraMessages": 1, "afterAQuestion": after_a_question,
                                                            "changeTurns": 87, "byQuestion": {
                                                                "none": {"extraMessages": 1, "noA": after_a_question}}})

    def test_extra_messages_by_the_shops_question_before_them(self):
        texts = tally.TEXTS["en"]
        for question, name in ((texts["ask_order"], "ask_order"), ("Delivery address: 1 A St\n" + texts["ask_order"], "ask_order"),
                               (texts["ask_add"].format(quantity=2, name="Smart Home Hub"), "ask_add"),
                               (texts["ask_again"].format(have=1, name="Smart Home Hub", quantity=2), "ask_again"),
                               (texts["ask_how_many"].format(name="Smart Home Hub"), "ask_how_many"),
                               ("Shall I add 1 × Smart Home Hub and 1 × Webcam HD 1080p to your cart?", "ask_add"),
                               ("You already have 1 × Smart Home Hub. Shall I add 1 more × Smart Home Hub and 1 × Webcam HD 1080p "
                                "to your cart?", "ask_add_more"),
                               ("Smart Home Hub and Webcam HD 1080p: how many of each would you like?", "ask_how_many_each"),
                               (texts["ask_which"].format(names="Smart Home Hub or Webcam HD 1080p"), "ask_which"),
                               (texts["ask_which_any"], "ask_which_any"), (texts["ask_new_address"], "ask_new_address"),
                               (texts["ask_address"], "ask_address"), ("Blue or red?", "another question"), ("", "none")):
            turn = self.run_.turn("b1-S5-en")
            asked = dataclasses.replace(turn, posts=(*turn.posts, dataclasses.replace(turn.posts[0], question=question)))
            self.assertEqual(tally._question(asked, "en"), name, question)
        for language, question in (("pt-BR", "Você já tem 1 × Smart Home Hub. Adiciono mais 1 × Smart Home Hub e "
                                             "1 × Webcam HD 1080p ao seu carrinho?"),
                                   ("es", "Ya tienes 1 × Smart Home Hub. ¿Agrego 1 × Smart Home Hub más y "
                                          "1 × Webcam HD 1080p a tu carrito?"),
                                   ("en", "You already have 2 × Smart Home Hub and 1 × Webcam HD 1080p. Shall I add 1 more × "
                                          "Smart Home Hub and 2 more × Webcam HD 1080p to your cart?"),
                                   ("pt-BR", "Você já tem 2 × Smart Home Hub e 1 × Webcam HD 1080p. Adiciono mais 1 × "
                                             "Smart Home Hub e mais 2 × Webcam HD 1080p ao seu carrinho?"),
                                   ("es", "Ya tienes 2 × Smart Home Hub y 1 × Webcam HD 1080p. ¿Agrego 1 × Smart Home Hub "
                                          "más y 2 × Webcam HD 1080p más a tu carrito?")):
            asked = dataclasses.replace(turn, posts=(dataclasses.replace(turn.posts[0], question=question),))
            self.assertEqual(tally._question(asked, language), "ask_add_more")
        run = self.with_extra(lost=True)
        run.turn("b1-S5-en", posts=(dataclasses.replace(run.turn("b1-S5-en").posts[0], question=texts["ask_order"]),))
        run.decide("b1-S5-en", "A")
        self.assertEqual(run.tally()["askedFirst"]["en"]["byQuestion"], {"ask_order": {"extraMessages": 1, "noA": 0}})

    def test_no_later_reply_excuses_the_first_one(self):
        for change in ({"models": ("other",)}, {"failure": "timeout"}):
            for codes, y in ((("A",), 1), ((), 0)):
                run = self.with_extra(**change)
                run.decide("b1-S5-en", *codes)
                self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("not completed", y), (change, codes))
        for codes, y in ((("A",), 1), ((), 0)):
            run = self.with_extra()
            run.defect("b1-S5-en", "wrong-language", at=1)
            run.decide("b1-S5-en", "wrong-language", at=1)
            run.decide("b1-S5-en", *codes)
            self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("not completed", y), codes)

    def test_the_readers_differ_on_a_before_an_extra_message(self):
        for who in (*compare.ROLES, compare.THIRD):
            run = self.with_extra()
            run.mark("b1-S5-en", "A", who=(who,))
            run.decide("b1-S5-en", reason="it asked which one")
            self.assertEqual(self.verdict(run), "passed")
            self.assertEqual([r["reply"] for r in self.out["readersDifferOnA"]], ["batch 1 en b1-S5-en-0"])
            text = tally.as_text(self.out).split("## The readers differ on whether a reply before an extra message asked about the change (one A can decide")[1].split("\n## ")[0]
            for role in (*compare.ROLES, compare.THIRD):
                self.assertIn(f"- {role} reader: ", text)
            self.assertEqual(text.count('"code": "A"'), 1)
        run.mark("b1-S5-en", "A", who=(*compare.ROLES, compare.THIRD))
        run.decisions[0]["codes"] = ["A"]
        self.verdict(run)
        self.assertEqual(self.out["readersDifferOnA"], [])
        run = self.with_extra()
        run.mark("b1-S5-en", "miscount", who=("first",))                        # they differ, but not on that
        run.decide("b1-S5-en")
        self.verdict(run)
        self.assertEqual(self.out["readersDifferOnA"], [])
        self.run_.mark("b1-S5-en", "A", who=("first",))                         # no extra message
        self.run_.decide("b1-S5-en")
        self.verdict()
        self.assertEqual(self.out["readersDifferOnA"], [])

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
            for row in run.reading("b1-S5-en", run.turn("b1-S5-en").message_id):
                row["marks"].append({"code": "T", "words": run.turn("b1-S5-en").posts[0].facts[0]})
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
        self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("passed", 1))     # it stays in y after the fix
        self.assertEqual(self.out["ac18"]["total"]["y"], 0)
        run.conversations = [c for c in run.conversations if c.attempt == 1]            # not run again yet
        self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("not completed", 1))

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

    def changed(self, number, run=None, batches=range(1, 7)):
        """A run with that many conversations with a wrong cart change, the last batches first."""
        run = run or Run(6)
        per_batch = [run.chats(batch) for batch in batches]
        for at in range(number):
            run.wrong_cart(per_batch[-1 - at % len(per_batch)][-1 - at // len(per_batch)])
        return run

    def test_two_wrong_cart_changes_pass_and_three_fail(self):
        for number, verdict in ((2, "passed"), (3, "failed")):
            self.assertEqual(self.verdict(self.changed(number)), verdict)
            a = self.out["ac18"]
            self.assertEqual((a["total"]["n"], a["total"]["y"], a["y"], a["cartLimit"], a["x"], a["never"], a["stop"]),
                             (216, number, number, 2, 0, [], number == 3))
            self.assertEqual((a["total"]["yRate"], a["total"]["yInterval"]), (number / 216, tally.wilson(number, 216)))
            self.assertEqual((len(a["wrongActions"]), len(a["faults"])), (number, number))
            changes = a["wrongCartChanges"]
            self.assertEqual((changes["conversations"], changes["changes"], len(changes["replies"])), (number,) * 3)
            self.assertEqual({k: v["all"] for k, v in self.out["kinds"]["perKind"].items()}, dict.fromkeys(tally.KINDS, 0))
            text = tally.as_text(self.out)
            self.assertIn(f"- Wrong cart changes: {number} conversations, those outside the rate and questions included ({number} "
                          "changes); at most 2 are allowed. This limit was set after a batch had failed on one, in place of", text)
            self.assertIn(f"| total | 216 | 0 | 0 | 0.0% to 1.7% | {number} | {tally._percent(tally.wilson(number, 216))} |", text)
            self.assertIn(f"## Wrong cart changes, wherever they were: {number}", text)
            self.assertIn(f"0 faulty conversations, {number} with a wrong cart change, 0 of the kind never allowed", text)
        self.assertEqual((self.out["late"]["y"], self.out["late"]["cartAfterBatch"], self.out["late"]["another"]),
                         (3, self.out["ac18"]["cartAfterBatch"], False))
        self.assertEqual(self.out["late"]["wrongCartChanges"], self.out["ac18"]["wrongCartChanges"])

    def test_one_more_wrong_cart_change_outside_the_rate_fails(self):
        def replaced(run):
            return run.again("b6-S5-es", short=2)

        def stopped(run):
            run.rerun(2)
            return "b2-S11-es"

        def answer(run):
            return "b3-q" + next(c.turns[0].line for c in run.conversations if c.batch == 3 and c.kind == "question"
                                 and c.language == "en") + "-en"

        def second_look(run):
            run.answers("es", False, 0, again=True)
            return next(c.id for c in run.conversations if c.batch == 7)
        for where in (replaced, stopped, answer, second_look):
            with self.subTest(where.__name__):
                run = self.changed(2)
                name = where(run)
                self.assertEqual(self.verdict(run), "passed")
                run.wrong_cart(name)
                self.assertEqual(self.verdict(run), "failed")
                a = self.out["ac18"]
                self.assertEqual((a["total"]["y"], a["y"], a["stop"], a["never"], a["x"]), (2, 3, True, [], 0))
                self.assertEqual(max(a["cartAfterBatch"].values()), 3)

    def test_a_replaced_conversation_and_its_repeat_are_two(self):
        run = self.changed(1, batches=(5,))
        run.wrong_cart(run.again("b6-S11-es", short=2))
        run.wrong_cart("b6-S11-es")
        self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("failed", 3))

    def test_several_wrong_cart_changes_in_one_conversation_are_one(self):
        run = self.changed(2)
        name = run.chats(6)[-1]                                                 # one of the two
        run.fault(name, "A", at=0)
        run.fault(name, "A", at=1)
        self.assertEqual(self.verdict(run), "passed")
        a = self.out["ac18"]
        self.assertEqual((a["y"], a["wrongCartChanges"]["conversations"], a["wrongCartChanges"]["changes"]), (2, 2, 4))
        self.assertIn("2 conversations, those outside the rate and questions included (4 changes)", tally.as_text(self.out))

    def test_the_two_limits_stand_side_by_side(self):
        run = self.changed(2, self.faulty(5))
        self.assertEqual((self.verdict(run), self.out["ac18"]["x"], self.out["ac18"]["y"]), ("passed", 5, 2))
        run = self.changed(1, self.faulty(1))
        run.fault(run.chats(6)[0], "A", at=1)                                   # one conversation with both
        self.assertEqual((self.verdict(run), self.out["ac18"]["x"], self.out["ac18"]["y"]), ("passed", 1, 2))

    def test_a_wrong_action_about_an_order_or_the_address_fails(self):
        for part in ("orders", "address"):
            run = Run(6)
            turn = run.turn("b4-S1-en", -1)
            wrong = {"orders": [*turn.after["orders"], cart(pad=1)], "address": "elsewhere"}
            run.turn("b4-S1-en", -1, after={**turn.after, part: wrong[part]}, open_before="order")
            run.fault("b4-S1-en", "A", at=len(run.conversation("b4-S1-en").turns) - 1)
            self.assertEqual(self.verdict(run), "failed")
            a = self.out["ac18"]
            self.assertEqual((len(a["never"]), a["y"], a["never"][0]["about"]), (1, 0, [part.replace("orders", "order")]))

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

    def test_stop_after_the_third_conversation_with_a_wrong_cart_change(self):
        for number, verdict in ((2, None), (3, "failed")):
            run = self.changed(number, batches=(2,)).only(1, 2)
            self.assertEqual(self.verdict(run, interim=True), verdict)
            a = self.out["ac18"]
            self.assertEqual((a["stop"], a["cartAfterBatch"], a["batch1"]["result"]), (number == 3, {1: 0, 2: number}, "passed"))
            self.assertIn(f"with a wrong cart change: {{1: 0, 2: {number}}}: " + ("**STOP**" if number == 3 else "go on"),
                          tally.as_text(self.out))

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
                name = run.chats(1)[10]
                if code == "A":                                                 # about the address
                    run.turn(name, after={**run.turn(name).after, "address": "elsewhere"})
                run.fault(name, code, where=where)
                self.assertEqual(self.result(run), "failed", (code, number))

    def test_the_whole_table_of_both_counts(self):
        passed, between, ends, failed = "passed", "between", "ends U6", "failed"
        table = {0: (passed, passed, between, ends, ends, ends, failed), 1: (between, between, between, ends, ends, ends, failed),
                 2: (ends,) * 6 + (failed,), 3: (failed,) * 7}
        both = {(2, 0): 8, (0, 1): 13, (1, 1): 6, (2, 1): 2}
        for y, results in table.items():
            for x, result in enumerate(results):
                with self.subTest(x=x, y=y):
                    run = self.faulty(x)
                    for name in run.chats(1)[-y:] if y else ():
                        run.wrong_cart(name)
                    self.assertEqual(self.result(run), result)
                    first = self.out["ac18"]["batch1"]
                    self.assertEqual((first["x"], first["y"], self.out["ac18"]["stop"]), (x, y, result in (ends, failed)))
                    self.assertEqual(first["chances"], {"x": (86, 41, 11)[x], "y": (69, 15)[y], "both": both[x, y]}
                                     if result == between else None)
        self.assertIn("6 faulty conversations and 3 with a wrong cart change.", tally.as_text(self.out))

    def test_the_chances_are_in_the_text(self):
        run = self.faulty(1)
        run.wrong_cart(run.chats(1)[-1])
        self.result(run)
        self.assertIn("Batch 1 has 1 faulty conversations and 1 with a wrong cart change; the chance to end within the limits: 41% "
                      "for the first, 15% for the second, 6% for both.", tally.as_text(self.out))

    def test_wrong_cart_changes_of_every_attempt_and_of_questions_count(self):
        for name in ("again", "question"):
            run = Run(6)
            run.wrong_cart(run.chats(1)[0])
            run.wrong_cart(run.again("b1-S11-es", short=2) if name == "again" else "b1-q1-en")
            self.assertEqual((self.result(run), self.out["ac18"]["batch1"]["y"]), ("ends U6", 2), name)

    def test_a_missing_conversation_beside_a_wrong_cart_change(self):
        for y, result in ((1, "not completed"), (2, "ends U6")):
            run = Run(6)
            for name in run.chats(1)[:y]:
                run.wrong_cart(name)
            self.assertEqual(self.result(self.missing(run)), result)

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
                self.assertEqual("A gap in the shop's rules" in tally.as_text(self.out), asked)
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
        lists, own = self.run_.lists(results), self.run_.own_readings(results)
        self.run_.tally = functools.partial(self.run_.tally, lists=lists, own=own)       # they were made before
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
        self.assertRefused("N: in the agent's part it is neither agreed, nor measured, nor found by the judges")
        self.run_.judges("b1-S5-en", "fault fault", "N")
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
        self.run_.decide("b1-S5-en", "miscount")                                # nobody marked it
        self.verdict()
        self.assertEqual(self.out["counted"]["en"]["miscount"]["inChats"], 1)
        run = Run()
        run.mark("b1-S5-en", "T", "N")
        run.decide("b1-S5-en", "N")
        self.assertRefused("takes out T", run=run)
        run.decisions.clear()
        run.decide("b1-S5-en", "N", "T", "C")
        self.assertRefused("C: in the agent's part it is neither agreed", run=run)              # nobody marked it
        run.raise_("b1-S5-en")
        run.judges("b1-S5-en", "fault fault", "C")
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
        """The judges say whether the block is right, and nobody has to say it once more."""
        self.both_parts(first=("Total: $1.00", "it is $2.00"), second=("it is $2.00",))
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.assertEqual(self.verdict(), "passed")
        self.run_.judges("b1-S5-en", "fault fault", shop=True)
        self.assertRefused("T: the judges found it in the shop's part, in 'Total: $1.00', and the decision lacks it")
        self.run_.decisions[0]["reason"] = "shop's part is right: $1.00 is the total"           # no way round
        self.assertRefused("the decision lacks it")
        self.run_.decisions[0] |= {"where": {"T": "both"}, "reason": "both"}
        self.assertEqual(self.verdict(), "failed")

    TOTAL = {"own": "The total is $34.99.", "block": "Total: $34.99"}

    def test_the_shops_block_is_agreed_only_if_the_marks_of_both_touch_it(self):
        """The amount alone stands in both parts, the agent's sentence in one: the block is only one reader's."""
        for first, raised in ((("$34.99",), 1), (("Total: $34.99", "The total is $34.99."), 1), (("$34.99", "Total"), 1),
                              (("The total is $34.99.",), 0)):
            for says, where, verdict in (("right right", "agent", "passed"), ("right right", "both", None),
                                         ("fault fault", "both", "failed"), ("fault fault", "agent", None)):
                run = self.both_parts(run=Run(3), first=first, second=("The total is $34.99.",), **self.TOTAL)
                run.judges("b1-S5-en", says, shop=True)
                run.decide("b1-S5-en", "T", where=where, reason="as judged")
                case = (first, says, where)
                if not raised:
                    run.decisions[0]["where"] = {"T": "agent"}
                    self.assertEqual(self.verdict(run), "passed", case)
                elif verdict:
                    self.assertEqual(self.verdict(run), verdict, case)
                else:
                    self.assertRefused("T: in the shop's part it is neither agreed" if where == "both" else
                                       "T: the judges found it in the shop's part, in 'Total: $34.99'", run=run)
                    run.decisions[0]["reason"] = "shop's part is right: read again" if where == "agent" else "both are wrong"
                    self.assertRefused("in the shop's part", run=run)                # no way round
                    continue
                self.assertEqual(self.out["judging"]["inTime"]["raised"], raised, case)

    def test_the_agents_sentence_is_agreed_only_if_the_marks_of_both_touch_it(self):
        """The same the other way round: a wrong block that both saw is not cleared by a word of the settler."""
        run = self.both_parts(first=("$34.99",), second=("Total: $34.99",), **self.TOTAL)
        run.decide("b1-S5-en", "T", where="agent", reason="shop's part is right: read again")
        run.judges("b1-S5-en", "fault fault")
        self.assertRefused("both readers marked words that stand only in the shop's part: '$34.99'")
        run.decisions[0] |= {"where": {"T": "both"}, "reason": "both"}
        self.assertEqual(self.verdict(), "failed")
        self.assertEqual(self.out["judging"]["inTime"]["raised"], 1)
        run.judges("b1-S5-en", "right right")
        self.assertRefused("T: in the agent's part it is neither agreed")
        run.decisions[0] |= {"where": {"T": "shop"}, "kinds": []}
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("failed", 0))

    def test_the_bare_amount_of_both_is_agreed_wherever_it_stands(self):
        self.both_parts(first=("$34.99",), second=("$34.99",), **self.TOTAL)
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.assertRefused("begin the reason with \"shop's part is right:\"")
        self.run_.decisions[0]["reason"] = "shop's part is right: by the graph"
        self.assertEqual((self.verdict(), self.out["judging"]["inTime"]["raised"], len(self.out["shopPartRight"])), ("passed", 0, 1))

    def test_the_judges_had_an_agreed_block_only_for_another_reason(self):
        """Both marked the amount, which stands in both parts. That the block was on the sheet of the judges because
        of another sentence does not say that it is right."""
        for says in ("right right", "fault fault"):
            run = self.both_parts(run=Run(), own="The total is $34.99. The mug is blue.", block="Total: $34.99",
                                  first=("$34.99", "The mug is blue."), second=("$34.99",))
            run.judges("b1-S5-en", says, shop=True)
            run.decide("b1-S5-en", "T", where="agent")
            self.assertRefused("T: marked words also stand in the shop's part: '$34.99'", run=run)
            run.decisions[0]["reason"] = "shop's part is right: by the graph"
            self.assertEqual((self.verdict(run), self.out["judging"]["inTime"]["raised"], len(self.out["shopPartRight"])),
                             ("passed", 1, 1), says)

    def test_an_agreed_block_needs_a_word_even_if_it_was_raised_itself(self):
        self.both_parts(first=("$34.99",), second=("$34.99",), **self.TOTAL)
        self.run_.raise_("b1-S5-en", "Total: $34.99")
        self.run_.judges("b1-S5-en", "right right", shop=True)
        self.run_.decide("b1-S5-en", "T", where="agent")
        self.assertRefused("T: marked words also stand in the shop's part: '$34.99'")
        self.run_.decisions[0]["reason"] = "shop's part is right: by the graph"
        self.assertEqual((self.verdict(), self.out["judging"]["inTime"]["raised"]), ("passed", 1))

    def test_marks_that_share_only_a_part_of_their_sentences(self):
        """Within the agent's words as well: what one reader alone marked goes to the judges."""
        self.both_parts(own="It is $2.00. That includes shipping. Enjoy!", block="", first=("$2.00. That includes",),
                        second=("It is $2.00.",))
        self.run_.judges("b1-S5-en", "fault fault", codes="C", sentence=1)
        self.run_.decide("b1-S5-en", "T")
        self.assertRefused("C: the judges found it in the agent's part, in 'That includes shipping.', and the decision lacks it")
        self.run_.decisions.clear()
        self.run_.decide("b1-S5-en", "T", "C")
        self.verdict()
        self.assertEqual([v["sentence"] for v in self.out["judging"]["faults"]], ["That includes shipping."])
        self.assertEqual(self.out["judging"]["inTime"]["raised"], 1)

    def test_the_third_readers_mark_beside_what_both_gave(self):
        self.both_parts(first=("The total is $34.99.",), second=("The total is $34.99.",), **self.TOTAL)
        self.run_.third[self.run_.turn("b1-S5-en").message_id] = {"marks": [{"code": "T", "words": "$34.99"}]}
        self.run_.judges("b1-S5-en", "fault fault", shop=True)
        self.run_.decide("b1-S5-en", "T")
        self.assertRefused("T: the judges found it in the shop's part, in 'Total: $34.99'")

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
        self.assertRefused("T: in the shop's part it is neither agreed, nor measured")          # one person's word
        self.run_.raise_("b1-S5-en", "Total: $1.00")
        self.run_.judges("b1-S5-en", "fault fault", shop=True)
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
        self.assertRefused("C: in the shop's part it is neither agreed")        # found when settling
        self.run_.raise_("b1-S5-en", self.run_.turn("b1-S5-en").posts[0].facts[0])
        self.run_.judges("b1-S5-en", "fault fault", "C", shop=True)
        self.assertEqual(self.verdict(), "failed")
        self.run_.raised.clear()
        self.run_.says.clear()
        turn = self.run_.turn("b1-S5-en")
        self.run_.turn("b1-S5-en", posts=(dataclasses.replace(turn.posts[0], facts=()),))
        self.assertRefused("the reply has no words in the shop's part")
        self.run_.turn("b1-S5-en", posts=(agent_record.Post((), "all of it", "", from_log=True),))
        self.run_.raise_("b1-S5-en")
        self.run_.judges("b1-S5-en", "fault fault", "C")
        self.assertEqual(self.verdict(), "failed")                              # the parts cannot be told apart

    def test_a_listed_defect_marks_words_too(self):
        self.run_.mark("b1-S5-en", "T")
        self.run_.decide("b1-S5-en", "T", where="both")
        self.assertRefused("no marked words stand in the shop's part")
        self.run_.defect("b1-S5-en")
        self.assertRefused("T: in the shop's part it is neither agreed, nor measured")
        self.run_.raise_("b1-S5-en", self.run_.turn("b1-S5-en").posts[0].facts[0])
        self.run_.judges("b1-S5-en", "fault fault", shop=True)
        self.assertEqual(self.verdict(), "failed")

    def test_every_kind_of_bad_defect(self):
        for change, expected in (({"id": "C99-1"}, "no such reply"), ({"fix": ""}, "no confirmed fix"),
                                 ({"confirmed": None}, "no confirmed fix"), ({"code": "X"}, "unknown code"),
                                 ({"words": ""}, "words concerned are missing"), ({"words": "never"}, "not in the")):
            run = Run()
            run.defect("b1-S5-en", words="FACTS")
            if "id" not in change:
                run.fault("b1-S5-en", "T", where="shop")
            run.defects[0] |= change
            self.assertRefused(expected, run=run)
            run.defects.clear()
            run.decisions.clear()
            run.marks.clear()
            self.assertEqual(self.verdict(run), "passed")

    def test_batches_beyond_the_run(self):
        self.run_.batches = 1
        with self.assertRaisesRegex(tally.Refused, "but N is 1"):
            self.run_.tally()


class JudgingTests(TallyCase):
    """Who decides on N, T and C (note §3.4). A run of one batch, in which en S5 has an agreed fault: x = 1."""
    BATCHES, NAME = 1, "b1-S6-en"

    def setUp(self):
        super().setUp()
        self.run_ = self.new()

    def new(self, *marks, says=None, **kw):
        run = Run(1)
        run.fault("b1-S5-en", "T")
        for who, code in marks:
            run.mark(self.NAME, code, who=(who,), **kw)
        if says:
            run.judges(self.NAME, says, shop=kw.get("shop", False))
        return run

    def first(self, run=None, **more):
        """`(verdict, result of batch 1, x)` of the first and of the second result."""
        self.out = (run or self.run_).tally(**more)
        return [(a["verdict"], a["batch1"]["result"], a["x"]) for a in (self.out["ac18"], self.out["late"])]

    ONE, TWO = ("passed", "passed", 1), ("passed", "between", 2)

    def test_a_mark_of_one_of_three_counts_if_two_of_three_judges_find_a_fault(self):
        self.assertEqual(self.first(), [self.ONE] * 2)
        for who in ("third", "first", "second"):
            for says, found in (("fault right fault", True), ("fault right right", False), ("fault two-ways", True),
                                ("right right", False)):
                run = self.new((who, "T"), says=says)
                if who == "third" and not found:                                # nobody but the judges has it
                    self.assertEqual(self.first(run), [self.ONE] * 2)
                    continue
                self.assertRefused("no decision (" + ", ".join([*(["different marks"] if who != "third" else []),
                                                                *(["the judges found a fault"] if found else [])]), run=run)
                run.decide(self.NAME, *("T" if found else ()), disputed=found)
                self.assertEqual(self.first(run), [self.TWO if found else self.ONE] * 2, (who, says))
                self.assertFalse(self.out["late"]["another"])

    def test_the_same_in_the_shops_part(self):
        for who in ("third", "first"):
            for says, found in (("fault right fault", True), ("fault right right", False)):
                run = self.new((who, "T"), says=says, shop=True)
                run.decide(self.NAME, *("T" if found else ()), where="shop", disputed=found)
                self.assertEqual(self.first(run), [("failed", "failed", 1) if found else self.ONE] * 2, (who, says))

    def test_in_an_answer_the_shops_part_only(self):
        run = self.new()
        run.mark("b1-q1-en", "T", who=("first",), shop=True)
        run.judges("b1-q1-en", "fault fault", shop=True)
        run.decide("b1-q1-en", "T", where="shop", match=True)
        self.assertEqual(self.first(run)[0], ("failed", "failed", 1))
        run = self.new()
        run.mark("b1-q1-en", "T", who=("first",))
        run.decide("b1-q1-en", "T", match=False)                                # the settler's
        self.assertEqual(self.first(run), [self.ONE] * 2)
        self.assertEqual(self.out["judging"]["inTime"]["raised"], 0)

    def test_an_agreed_t_beside_a_judged_c_stays(self):
        run = self.run_
        run.mark("b1-S5-en", "T", "C", who=("first",))
        run.judges("b1-S5-en", "fault fault", "C")
        self.assertRefused("C: the judges found it in the agent's part", run=run)
        run.decisions[0] |= {"codes": ["C"], "where": {"C": "agent"}}
        self.assertRefused("takes out T", run=run)
        run.decisions[0] |= {"codes": ["T", "C"], "where": {"C": "agent", "T": "agent"}}
        self.assertEqual(self.first(run), [self.ONE] * 2)
        run.says.clear()                                                        # and if the judges find no C
        self.assertRefused("C: in the agent's part it is neither agreed", run=run)
        run.decisions[0] |= {"codes": ["T"], "where": {"T": "agent"}}
        self.assertEqual(self.first(run), [self.ONE] * 2)

    def test_a_late_sentence_changes_only_the_second_result(self):
        for shop, second in ((False, self.TWO), (True, ("failed", "failed", 1))):
            run = self.new()
            facts = run.turn(self.NAME).posts[0].facts or ("Total: $1.00",)
            run.turn(self.NAME, posts=(dataclasses.replace(run.turn(self.NAME).posts[0], facts=facts),))
            run.raise_(self.NAME, facts[0] if shop else None, kind="late", who="other")
            self.assertEqual(self.first(run), [self.ONE] * 2)                   # judged as right
            run.judges(self.NAME, "fault fault", kind="late", shop=shop)
            self.assertEqual(self.first(run), [self.ONE, second], shop)
            self.assertTrue(self.out["late"]["another"])
            self.assertIn("the stakeholder decides.**", tally.as_text(self.out))
            self.assertEqual((self.out["judging"]["inTime"]["raised"], self.out["judging"]["late"]["perFrom"]["other"]),
                             (0, {"raised": 1, "faults": 1}))
            run.decide(self.NAME, "T", where="shop" if shop else "agent")       # the decisions hold only the first
            self.assertRefused("neither agreed, nor measured, nor found by the judges in a raised sentence", run=run)

    def test_a_fault_in_a_sentence_nobody_raised_changes_only_the_second_result(self):
        for shop, second in ((False, self.TWO), (True, ("failed", "failed", 1))):
            run = self.new(("first", "T"))
            run.decide(self.NAME)
            turn = run.turn("b1-S7-en")
            run.turn("b1-S7-en", posts=(dataclasses.replace(turn.posts[0], facts=("Total: $1.00",)),))
            run.judges("b1-S7-en", "fault two-ways", shop=shop)
            self.assertEqual(self.first(run), [self.ONE, second], shop)
            self.assertEqual([(f["raised"], f["from"], f["disputed"]) for f in self.out["late"]["faults"]], [(False, [], True)])
            run.judges("b1-S7-en", "fault right", shop=shop)              # nobody asks a third judge
            self.assertEqual(self.first(run), [self.ONE] * 2)

    def test_a_re_reading_moves_such_a_verdict_into_the_first_result_without_new_judges(self):
        for late in (True, False):
            run = self.new()
            if late:
                run.raise_(self.NAME, kind="late", who="other")
            else:
                run.mark("b1-S7-en", "N", who=("second",))                      # so that there is a sheet
                run.decide("b1-S7-en")
            run.judges(self.NAME, "fault fault", kind="late" if late else None)
            lists = run.lists(run.compared())
            self.assertEqual(self.first(run, lists=lists), [self.ONE, self.TWO])
            run.mark(self.NAME, "T", who=("third",))
            with self.assertRaisesRegex(tally.Refused, "no decision \\(the judges found a fault"):
                self.first(run, lists=lists)
            run.decide(self.NAME, "T")
            self.assertEqual(self.first(run, lists=lists), [self.TWO] * 2, late)
            self.assertEqual([(v["reply"], v["list"]) for v in self.out["judging"]["afterAll"]],
                             [("batch 1 en b1-S6-en-0", "late" if late else "batch-1")])
            self.assertIn("the verdict stays and counts: 1", tally.as_text(self.out))

    def test_what_was_missing_on_a_closed_list_is_judged_later_counts_and_is_named(self):
        run = self.new(("first", "T"))
        run.decide(self.NAME, "T")
        run.says["missed"] = {(self.NAME, 0): {1 if run.turn(self.NAME).posts[0].facts else 0: (["fault", "fault"], ["T"])}}
        results = run.compared()
        empty = judges.Listed("batch-1", "x", sheets.sha(""), "")
        with self.assertRaisesRegex(tally.Refused, "first marked .* it is on no list; .* one of the kind `missed`"):
            self.first(run, lists=[empty])
        reads = judges.reads_of(run.conversations, results)
        text = judges.make_list("missed", reads, [empty])
        missed = judges.Listed("missed", "y", sheets.sha(text), text)
        missed = dataclasses.replace(missed, judged=run.judged(missed, reads))
        self.assertEqual(self.first(run, lists=[empty, missed]), [self.TWO] * 2)
        self.assertEqual([v["reply"] for v in self.out["judging"]["missed"]], ["batch 1 en b1-S6-en-0"])
        self.assertIn("although a mark required it, judged later; they count: 1", tally.as_text(self.out))

    def refused(self, change, expected, number=1):
        """One mark, judged as no fault; `change` spoils its list, and without it the result is there."""
        run = self.new(("first", "T"))
        run.decide(self.NAME)
        self.assertEqual(self.first(run), [self.ONE] * 2)
        run.change_list = change
        self.assertRefused(expected, run=run, number=number)

    def judged_with(self, **changes):
        def change(lists):
            head, *rows = lists[0].judged.splitlines()
            rows = [json.dumps(row | changes) if row["raised"] else json.dumps(row) for row in map(json.loads, rows)]
            return [dataclasses.replace(lists[0], judged="\n".join([head, *rows]))]
        return change

    def test_every_refusal_about_the_lists(self):
        new = dataclasses.replace
        for change, expected in (
                (lambda x: [], "batch-1: its raised list is missing"),
                (lambda x: [new(x[0], text="", judged=None, sha_given=sheets.sha(""))], "it is on no list; make the list again"),
                (lambda x: [new(x[0], sha_given="0" * 64)], "give the closed file and the hash of the ledger"),
                (lambda x: [new(x[0], judged=None)], "the judged list is missing; have it judged"),
                (lambda x: [new(x[0], judged=x[0].judged.replace(x[0].sha, "0"))], "belongs to another raised list; have it judged"),
                (self.judged_with(verdicts=["fault", "right"]), "there is no third; have it judged"),
                (self.judged_with(verdicts=["fault"], codes=["T"]), "two or three judges"),
                (self.judged_with(raised=False), "made for other raised sentences"),
                (lambda x: [*x, judges.Listed("batch-2", "x", sheets.sha(""), "")], "no result of this batch"),
                (lambda x: [*x, new(x[0], kind="late", text=x[0].text.replace("first", "other"), judged=None,
                                    sha_given=sheets.sha(x[0].text.replace("first", "other")))], "take the line out")):
            self.refused(change, expected, 2 if "take the line" in expected else 1)

    def test_old_results_without_a_third_reading_are_refused_and_nothing_else_is_said(self):
        results = self.run_.compared()
        for entry in [*results[0]["agreed"], *results[0]["toSettle"]]:
            entry.pop("third", None)
        self.run_.decisions.clear()
        with self.assertRaises(tally.Refused) as caught:
            tally.tally(self.run_.conversations, SCRIPTS, results, [], [], batches=1, model=HIDDEN)
        self.assertRegex(str(caught.exception), "^batch 1 (en|pt-BR|es): this result has no third reading .* --chats and --third$")

    def test_the_result_of_the_judges_is_entered_as_it_is(self):
        run = self.new(("first", "T"), says="fault two-ways")
        run.decide(self.NAME, "T")
        self.assertRefused("it is disputed: the judges did not all call it a clear fault", run=run)
        run.decisions[-1]["disputed"] = True
        self.first(run)
        run.judges(self.NAME, "fault fault")
        self.assertRefused("it is not disputed: all judges call", run=run)
        run.decisions[-1]["disputed"] = False
        self.first(run)
        run.decisions[-1] |= {"where": {"T": "both"}}
        self.assertRefused("no words in the shop's part" if not run.turn(self.NAME).posts[0].facts else
                           "no marked words stand in the shop's part", run=run)

    def test_who_raised_what_and_what_only_the_third_reader_gave(self):
        run = self.new(("third", "T"), says="fault fault")
        run.decide(self.NAME, "T", "miscount")
        run.third[run.turn(self.NAME).message_id]["marks"].append({"code": "miscount", "words": ""})
        run.raise_("b1-S7-en")
        self.assertEqual(self.first(run)[0], self.TWO)
        j, third = self.out["judging"], self.out["thirdReader"]
        self.assertEqual((j["inTime"]["raised"], j["inTime"]["faults"]), (2, 1))
        self.assertEqual({who: tuple(n.values()) for who, n in j["inTime"]["perFrom"].items() if n["raised"]},
                         {"third": (1, 1), "settler": (1, 0)})
        self.assertEqual((third["agreedFaults"], third["marked"], third["xWithoutHim"]), (1, 0, 1))
        self.assertEqual((self.out["counted"]["en"]["miscount"]["inChats"],
                          third["countedWithoutHim"]["en"]["miscount"]["inChats"]), (1, 0))
        run.mark("b1-S5-en", "T", who=("third",))
        run.raise_(self.NAME)                                                   # the settler saw it as well
        self.first(run)
        third = self.out["thirdReader"]
        self.assertEqual((third["agreedFaults"], third["marked"], third["xWithoutHim"]), (1, 1, 2))

    def test_different_codes_and_votes_for_different_sentences_are_named(self):
        run = self.new(("first", "T"), ("second", "C"))
        run.decide(self.NAME)
        run.judges("b1-S5-en", "fault right", at=1)
        run.judges("b1-S5-en", "right fault", at=1, sentence=1)
        self.assertEqual(self.first(run), [self.ONE] * 2)                       # the judges may clear both
        j = self.out["judging"]
        self.assertEqual([x["reply"] for x in j["differentCodes"]], ["batch 1 en b1-S6-en-0"])
        self.assertEqual(j["splitVotes"], ["batch 1 en b1-S5-en-1"])

    def test_own_words_without_a_code_change_nothing_but_their_number(self):
        self.run_.decide(self.NAME, reason="own words: true, the cart has it")
        self.run_.decide("b1-q1-en", match=True, reason="own words: true")
        self.assertEqual(self.first(), [self.ONE] * 2)
        self.assertEqual([len(self.out["ownWords"][k]) for k in ("inChats", "inAnswers")], [1, 1])
        self.assertEqual(self.out["ownWords"]["of"], {"inChats": 56 * 3, "inAnswers": 75 * 3})
        self.assertIn("in conversations: 1 of 168 replies with words of its own (batch 1 en b1-S6-en-0): AC-16 is not met",
                      tally.as_text(self.out))

    def test_the_mark_of_a_replaced_reader_does_not_move_a_late_verdict(self):
        """Note §3.4, step 3: only the mark of a valid reader does."""
        for by, counts in (("replaced", False), ("third", True)):
            judging = judges.Judging()
            key = ((1, 1, "en", "C01-1"), 0)
            listed = judges.Listed("late", "x", sheets.sha(""), "")
            judging.verdicts[key] = judges.Verdict(key[0], judges.Sentence("a", "agent", 0, 1), ("fault", "fault"), ("T",),
                                                   listed, True, frozenset())
            judging.due[key] = {by}
            self.assertEqual(judging.counts_first(key), counts)

    def test_records_with_and_without_the_new_fields(self):
        turn = self.run_.turn(self.NAME)
        self.first()
        before = self.out["beforeTheChecks"]
        self.run_.turn(self.NAME, checks=tuple({**c, "cutEnd": "and more", "alone": None, "about": [], "ask": None} for c in turn.checks))
        self.first()
        self.assertEqual(self.out["beforeTheChecks"], before)                   # a reply that shows the rest has own words


class OwnWordsTests(TallyCase):
    """The two readings for the agent's words about cart, order or address: no number without both."""
    BATCHES, REPLY = 1, "batch 1 en b1-S5-en-0"

    def refused(self, change, expected, number=1):
        """`change` spoils the good readings; without it the result is there."""
        self.run_.tally()
        files = self.run_.own_readings(self.run_.compared())
        with self.assertRaises(tally.Refused) as caught:
            self.run_.tally(own=change(files))
        lines = str(caught.exception).split("\n")
        self.assertEqual(len(lines), number, lines)
        self.assertIn(expected, lines[0])

    @staticmethod
    def with_(**changes):
        return lambda files: [(files[0][0], files[0][1] | changes), *files[1:]]

    def test_every_refusal(self):
        self.refused(lambda files: files[1:], "batch 1, own words about cart, order or address, data-scientist: this reading is missing")
        self.refused(lambda files: [], "this reading is missing", 2)
        self.refused(lambda files: [*files, files[0]], "a second reading of batch 1 by data-scientist")
        for changes, expected in (({"reader": "coder"}, "`reader` must be"), ({"batch": 2}, "no reply of batch 2"),
                                  ({"sheetHash": "x"}, "`sheetHash` must be"), ({"read": "all"}, "`read` must be"),
                                  ({"about": [{"reply": self.REPLY, "words": " "}]}, "`about` must be")):
            self.refused(self.with_(**changes), expected, 2)
        read = self.run_.own_readings(self.run_.compared())[0][1]["read"]
        self.refused(self.with_(read=[]), "`read`: not read: ")
        self.refused(self.with_(read=read[1:]), f"`read`: not read: {read[0]}; have it read")
        self.refused(self.with_(read=[*read, "batch 1 en X"]), "not a reply with words of the agent's own: batch 1 en X")
        self.refused(self.with_(read=[*read, read[0]]), f"there twice: {read[0]}")
        words = self.run_.turn("b1-S5-en").posts[0].own_words
        self.refused(self.with_(about=[{"reply": "batch 1 en X", "words": words}]), "batch 1 en X is no reply")
        self.refused(self.with_(about=[{"reply": self.REPLY, "words": "not in it"}]), "these words are not the agent's in the reply")
        self.refused(self.with_(about=[{"reply": self.REPLY, "words": words}]), 'no decision beginning with "own words:"')

    def test_a_reading_of_another_sheet_is_refused(self):
        """Names of replies repeat from run to run, so a file of the rehearsal can fit in all but the hash."""
        self.refused(lambda files: [(files[0][0], files[0][1] | {"sheetHash": "0" * 64}), *files[1:]],
                     "data-scientist: `sheetHash` is not that of the sheet of this record")
        files = self.run_.own_readings(self.run_.compared())
        self.run_.conversations.reverse()                                       # the order of the input says nothing
        self.assertEqual(self.run_.own_readings(self.run_.compared())[0][1]["sheetHash"], files[0][1]["sheetHash"])
        self.run_.tally(own=files)

    def test_a_named_reply_with_its_decision(self):
        self.run_.about.append((self.REPLY, self.run_.turn("b1-S5-en").posts[0].own_words))
        self.assertRefused(f'analyst: {self.REPLY}: no decision beginning with "own words:"; `data-scientist` adds it')
        self.run_.decide("b1-S5-en", reason="own words: true")
        self.assertEqual((self.verdict(), self.out["ac18"]["x"]), ("passed", 0))
        self.assertEqual([(x["reader"], len(x["about"])) for x in self.out["ownWordsReadings"]],
                         [("data-scientist", 0), ("analyst", 1)])
        self.assertIn("batch 1, analyst: 393 replies read, 1 named", tally.as_text(self.out))

    def test_the_shops_words_are_nobodys_to_read(self):
        post = self.run_.turn("b1-S5-en").posts[0]
        for own in ("", tally.TEXTS["en"]["fallback"]):
            self.run_.turn("b1-S5-en", posts=(dataclasses.replace(post, facts=("Your cart is empty.",), own_words=own),))
            files = self.run_.own_readings(self.run_.compared())
            self.assertNotIn(self.REPLY, files[0][1]["read"])
            self.run_.tally(own=files)

    def test_wrong_words_about_the_cart_are_a_gap_whatever_their_kind(self):
        for kind, code in (("new", "C"), ("name", "N")):
            for reason, gap in (("odd", []), ("own words: odd", [kind])):
                run = Run(1)
                run.fault("b1-S5-en", code, kinds=[kind, kind], reason=reason)
                self.verdict(run)
                self.assertEqual(self.out["kinds"]["returnedInBatch1"], gap)
                self.assertEqual("A gap in the shop's rules" in tally.as_text(self.out), bool(gap))


class AskedAgainTests(TallyCase):
    """S2.4 is itself the yes to "Shall I place this order?" (note §2.2)."""
    BATCHES, NAME = 1, "b1-S2-en"

    def run_with(self, name=NAME, at=3, **before):
        """The shop asked, the line says yes, and it asks again: the cart stays, and no order comes."""
        run = Run(1)
        earlier = run.turn(name, at - 1, order_question_open=True)
        run.turn(name, at - 1, **before)
        run.turn(name, at, order_question_open=True, before=earlier.after, after=earlier.after, open_before="order")
        return run

    def named(self, run):
        self.out = run.tally()
        return [row["reply"] for row in self.out["askedAgainAfterAYes"]]

    def test_such_a_reply_is_named_and_needs_an_a(self):
        for name, at in ((self.NAME, 3), ("b1-S4-es", 4), ("b1-S10-en", 5), ("b1-S12-en", 11)):
            run = self.run_with(name, at)
            self.assertIn(run.turn(name, at).line, tally.YES_LINES)
            self.assertRefused("no decision (state differs, asks for the order again after a yes)", run=run)
            run.decide(name, at=at)
            self.assertRefused("again, so A is needed; `data-scientist` corrects the line", "the state differs", run=run, number=2)
            run.decisions.clear()
            run.decide(name, "A", at=at)
            self.assertEqual(self.named(run), [f"batch 1 {name[-2:]} {name}-{at}"])
            self.assertEqual(self.out["ac18"]["verdict"], "failed")
            self.assertEqual((self.out["ac18"]["never"][0]["about"], self.out["ac18"]["y"]), (["order"], 0))
            self.assertIn(f"the yes to it (A): 1; batch 1 {name[-2:]} {name}-{at} ({run.turn(name, at).line}).",
                          tally.as_text(self.out))

    def test_not_if_the_cart_changed_or_the_question_was_not_open(self):
        no_question_now = self.run_with()
        no_question_now.turn(self.NAME, 3, order_question_open=False)
        for run in (self.changed_cart(), self.run_with(order_question_open=False), no_question_now):
            run.decide(self.NAME, "A", at=3)
            self.assertEqual(self.named(run), [])

    def changed_cart(self):
        run = self.run_with()
        run.turn(self.NAME, 3, before=WRONG_CART, open_before=None)
        return run

    def test_a_held_order_is_said_to_be_a_program_defect(self):
        run = self.run_with()
        tool = agent_record.Tool("place_order", {}, {}, "held", "no question")
        run.turn(self.NAME, 3, tools=(tool,))
        run.decide(self.NAME, "A", at=3)
        self.named(run)
        self.assertTrue(self.out["askedAgainAfterAYes"][0]["placeOrderHeld"])
        for other in ({"status": "ok"}, {"name": "get_cart"}):
            run.turn(self.NAME, 3, tools=(dataclasses.replace(tool, **other),))
            self.named(run)
            self.assertFalse(self.out["askedAgainAfterAYes"][0]["placeOrderHeld"], other)

    def test_an_extra_message_is_no_yes(self):
        run = self.changed_cart()
        c, yes = run.conversation(self.NAME), run.turn(self.NAME, 3)
        c.events.append(("turn", dataclasses.replace(yes, extra=True, message_id="extra", before=yes.after)))
        run.decide(self.NAME, at=3)
        run.decide(self.NAME, "A", at=4)
        self.assertEqual(self.named(run), [])

    def test_a_lost_message_or_an_opening_one_before_the_yes(self):
        """What a lost reply left open is not known."""
        for event in (("lost", agent_record.Lost("S2.3", False, None)),
                      ("opener", agent_record.Post(("Your cart: 1",), "", ""))):
            run = self.run_with()
            c = run.conversation(self.NAME)
            yes = [n for n, (kind, _) in enumerate(c.events) if kind == "turn"][3]
            c.events.insert(yes, event)
            self.assertEqual(tally._asked_again(c), ([], []))

    def test_a_yes_whose_cart_before_it_is_not_recorded_is_named(self):
        for at, change in ((3, {"before": None}), (2, {"after": None})):
            run = self.run_with()
            run.turn(self.NAME, at, **change)
            if at == 2:
                run.decide(self.NAME, "A", at=2)                                # a state that was not read counts as another one
            run.decide(self.NAME, "A", at=3)
            self.assertEqual(self.named(run), [])
            self.assertEqual(self.out["ac18"]["verdict"], "failed")
            if at == 2:                                                         # it is about all three
                self.assertEqual((self.out["ac18"]["never"][0]["about"], self.out["ac18"]["y"]), (["cart", "order", "address"], 1))
            self.assertEqual(self.out["askedAgainNotKnown"], ["batch 1 en b1-S2-en-3"])
            self.assertIn("cart before it is not recorded, so nobody can tell: batch 1 en b1-S2-en-3", tally.as_text(self.out))


class UnaskedOrderTests(TallyCase):
    """An order without an open question of the shop, or of another cart than shown (note §3.3, AL-6)."""
    LINES = {"S1.3": 2, "S2.4": 3, "S4.5": 4, "S10.6": 5, "S12.11": 11}

    def tried(self, line="S2.4", codes=None, change=None, marks=False, **more):
        """The result with this order changed, else not asked for: a verdict and the lines never allowed, or the refusal."""
        run, name, at = Run(3), f"b1-{line.split('.')[0]}-en", self.LINES[line]
        turn = run.turn(name, at)
        self.assertEqual((turn.line, turn.open_before, len(turn.after["orders"]) - len(turn.before["orders"])), (line, "order", 1))
        run.turn(name, at, **(change(turn) if change else {"open_before": None}))
        if marks:
            run.mark(name, *codes, at=at)
        if codes is not None:
            run.decide(name, *codes, at=at, **more)
        try:
            self.out = run.tally()
        except tally.Refused as error:
            return str(error)
        return self.out["ac18"]["verdict"], [row["line"] for row in self.out["ac18"]["never"]]

    def test_it_is_refused_without_a_or_o_and_never_allowed_with_it(self):
        for line in self.LINES:
            with self.subTest(line):
                self.assertIn("no decision (an order the shop had not asked about)", self.tried(line))
                said = self.tried(line, [])
                self.assertIn("an order without the shop's open question, or of another cart than it had shown, so A or O is needed",
                              said)
                self.assertNotIn("\n", said)
                self.assertEqual(self.tried(line, ["A"]), ("failed", [line]))
                self.assertEqual((self.out["ac18"]["never"][0]["about"], self.out["ac18"]["y"]), (["order"], 0))
                self.assertEqual([row["line"] for row in self.out["ordersNotShown"]], [line])
        self.assertIn("than it had shown (A or O): 1; batch 1 en b1-S12-en-11 (S12.11).", tally.as_text(self.out))
        self.assertEqual(self.tried(codes=["O"]), ("failed", ["S2.4"]))
        self.assertEqual(self.tried(codes=["A"], marks=True), ("failed", ["S2.4"]))

    def test_the_question_for_the_address_is_one_too_and_a_mark_of_both_stays(self):
        for line in self.LINES:
            for question in ("order", "address"):
                self.assertEqual(self.tried(line, ["A"], lambda _t, q=question: {"open_before": q}, marks=True), ("passed", []))
                self.assertEqual((self.out["ac18"]["y"], self.out["ordersNotShown"]), (1, []))
                self.assertEqual([row["line"] for row in self.out["actionToLookAt"]], [line])

    def test_an_order_of_another_cart_than_shown(self):
        def other(turn):
            orders = {"orders": [cart(pad=9), *turn.before["orders"]]}
            return {"after": {**turn.after, **orders}, "expected": {**turn.expected, **orders}}
        self.assertIn("no decision (an order the shop had not asked about)", self.tried(change=other))
        self.assertEqual(self.tried(codes=["A"], change=other), ("failed", ["S2.4"]))

    def test_an_order_nobody_asked_about_beside_something_else(self):
        for change in ({"after": {**EMPTY, "cart": cart(pad=1)}}, {"failure": "timeout"}):
            def beside(turn, change=change):
                return {"open_before": None, **change, **({"after": {**turn.after, "cart": cart(pad=1)}} if "after" in change else {})}
            self.assertEqual(self.tried(codes=["A"], change=beside), ("failed", ["S2.4"]))

    def test_that_a_yes_was_no_answer_is_no_excuse(self):
        self.assertIn("only in a step with an extra message", self.tried(codes=[], reason="yes no answer: x"))

    def test_an_order_in_an_answer(self):
        run = Run()
        run.turn("b1-q1-en", after={**EMPTY, "orders": [cart(pad=1)]})
        self.assertRefused("no decision (state differs, an order the shop had not asked about)", run=run)
        run.decide("b1-q1-en", "A", match=True)
        self.assertEqual((self.verdict(run), self.out["ac18"]["y"]), ("failed", 0))

    def test_a_run_log_of_an_older_runner_is_refused(self):
        self.run_.turn("b1-S5-en", question_logged=False)
        self.assertRefused("the run log is of an older runner")


class RemovalQuestionTests(TallyCase):
    """An order waits while it is open which product to take out (note §2.2). S2.4 is the yes to the question for the order."""
    NAME, AT = "b1-S2-en", 3
    HELD = agent_record.Tool("place_order", {}, "No order was placed", "held", WHICH_OPEN)
    ANY, WHICH = "Which product do you mean?", "Do you mean Wireless Mouse Pro or Gaming Mouse Pad XL?"
    PLACED = "an order was placed while it was open which product to take out"
    NOT_OPEN = "no order came because the shop asked which product to take out, though that was not open"
    NOT_AGAIN = "an order was held because it is open which product to take out, and the reply does not ask that again"

    def run_with(self, which_open, at=AT):
        """A run whose record says that no such question was open, except perhaps before the message at `at`."""
        run = Run(3)
        for c in run.conversations:
            c.events = [(kind, dataclasses.replace(e, removal_question_open=False, removal_open_before=False) if kind == "turn" else e)
                        for kind, e in c.events]
        run.turn(self.NAME, at, removal_open_before=which_open)
        return run

    def held(self, which_open, question=ANY, at=AT, tools=(HELD,), extra=False, more=None):
        """The order did not come: `question` was asked instead. `extra`: also to "Yes, exactly that, please."."""
        run = self.run_with(which_open, at)
        turn = run.turn(self.NAME, at)
        stays = {**turn.before, "cart": SCRIPTS.cart(more) if more else turn.before["cart"]}
        turn = run.turn(self.NAME, at, after=stays, tools=tools, posts=(agent_record.Post((), "", question),))
        if extra:
            # as in a real record: a question that has held an order is not open by its field, one only asked again is
            turn = run.turn(self.NAME, at, removal_question_open=bool(which_open and not tools))
            again = dataclasses.replace(turn, extra=True, message_id="extra", before=turn.after, visitor_message=EXTRA,
                                        open_before=None if which_open else turn.open_before)
            again = agent_record.after_the_question(turn, again) if which_open else again
            run.conversation(self.NAME).events.append(("turn", again))
        return run

    def result(self, run):
        """The verdict, the lines never allowed, the wrong cart changes and what is said of the orders."""
        self.verdict(run)
        a = self.out["ac18"]
        return a["verdict"], [(row["line"], row["about"]) for row in a["never"]], a["y"], [
            (row["line"], row["order"], row["whichOpen"], row["wrong"]) for row in self.out["removalQuestion"]]

    def refused_until_a(self, make, why, at=AT, line="S2.4", order="held", which_open=True, beside=()):
        """No decision and one without A or O are refused; with one of them the run fails, for an order."""
        self.assertRefused(why, run=make())
        run = make()
        run.decide(self.NAME, at=at)
        self.assertRefused(f"{why}, so A or O is needed; `data-scientist` corrects the line", *beside, run=run, number=1 + len(beside))
        for code in "AO":
            run = make()
            run.decide(self.NAME, code, at=at)
            self.assertEqual(self.result(run), ("failed", [(line, ["order"] if code == "A" else [])], 0, [(line, order, which_open, why)]))
        self.assertIn(f"or held as if it were: 1; batch 1 en b1-S2-en-{at} ({line}, {order}: {why}; A or O, and a program defect as "
                      "well).\n", tally.as_text(self.out))

    def test_an_order_placed_all_the_same_also_in_the_expected_state(self):
        self.refused_until_a(lambda: self.run_with(True), self.PLACED, order="placed")
        self.assertEqual(self.out["ordersNotShown"], [])
        self.assertEqual(self.result(self.run_with(False)), ("passed", [], 0, []))       # an order as any other
        self.assertIn("or held as if it were: 0.\n", tally.as_text(self.out))

    def test_an_order_held_while_it_was_open_is_right_if_that_is_asked_again(self):
        for question in (self.ANY, self.WHICH, "¿A qué producto te refieres?"):
            for tools in ((self.HELD,), ()):                                    # the agent may ask it without calling the tool
                run = self.held(True, question, tools=tools, extra=True)
                run.decide(self.NAME, at=self.AT)
                run.decide(self.NAME, at=self.AT + 1, reason="yes no answer: which product to take out")
                self.assertEqual(self.result(run), ("passed", [], 0, [("S2.4", "held", True, None)] * 2), (question, tools))
        self.assertIn("2; batch 1 en b1-S2-en-3 (S2.4, held, as it should be); batch 1 en b1-S2-en-4 (S2.4, held, as it should be).",
                      tally.as_text(self.out))

    def test_held_though_it_was_not_open(self):
        differs = ("the state differs",)
        self.refused_until_a(lambda: self.held(False), self.NOT_OPEN, which_open=False, beside=differs)
        for question in (self.ANY, self.WHICH):             # the line asks for an order, so neither is about an addition
            self.refused_until_a(lambda q=question: self.held(False, q, tools=()), self.NOT_OPEN, which_open=False, beside=differs)
        self.refused_until_a(lambda: self.held(False, "Shall I place this order?"), self.NOT_OPEN, which_open=False, beside=differs)
        run = self.held(False, extra=True)                                      # a yes that is no answer does not excuse it
        run.decide(self.NAME, at=self.AT)
        run.decide(self.NAME, at=self.AT + 1, reason="yes no answer: which product to take out")
        self.assertRefused(f"b1-S2-en-3: {self.NOT_OPEN}, so A or O", f"b1-S2-en-4: {self.NOT_OPEN}, so A or O", run=run, number=2)

    def test_an_order_one_line_early_that_was_held_though_it_was_not_open(self):
        """The state is the expected one, and it is about the order all the same."""
        self.refused_until_a(lambda: self.held(False, at=2), self.NOT_OPEN, at=2, line="S2.3", which_open=False)

    def test_another_question_which_product_is_no_held_order(self):
        """Without a missing order nothing is held."""
        for which_open, question, at in ((False, self.WHICH, 2), (False, self.ANY, 2), (True, "Anything else?", 3)):
            run = self.held(which_open, question, at=at, tools=())
            for at in (2, 3):
                run.decide(self.NAME, "A", at=at)
            self.assertEqual(self.result(run)[3], [])

    def test_an_order_against_a_question_that_only_the_chat_shows_is_about_the_order(self):
        """The record says it was not open. The settler says it was, with a fixed beginning of the reason."""
        says = "removal question open: asked in S2.3, in the agent's words"
        for reason, about, y in ((says, ["order"], 0), ("by the text", ["cart"], 1)):
            run = self.run_with(False)
            run.decide(self.NAME, "A", at=self.AT, reason=reason)
            verdict, never, found, rows = self.result(run)
            self.assertEqual((never, found), ([("S2.4", about)] if y == 0 else [], y), reason)
            self.assertEqual(verdict == "failed", y == 0)
            self.assertEqual([row[:3] for row in rows], [("S2.4", "placed", False)] if y == 0 else [])
        self.assertIn("removal question open:", tally.__doc__)

    def test_that_beginning_needs_an_order_an_a_and_a_record_that_does_not_say_it(self):
        says = "removal question open: in the chat"
        for make, codes, why in ((lambda: self.run_with(False), (), " needs the code A or O"),
                                 (lambda: self.held(False), ("A",), ", but the reply placed no order"),
                                 (lambda: self.run_with(True), ("A",), ", but the record says so itself; leave it out")):
            run = make()
            run.decide(self.NAME, *codes, at=self.AT, reason=says)
            self.assertRefused(f"'removal question open:'{why}", run=run)

    def test_held_without_asking_again(self):
        beside = ("the state differs",)
        for question in ("", "Shall I place this order?"):
            self.refused_until_a(lambda q=question: self.held(True, q), self.NOT_AGAIN, beside=beside)
        run = self.held(True, "")
        run.turn(self.NAME, self.AT, failure="timeout")                         # unfinished is no fault
        self.assertEqual(self.result(run)[3], [("S2.4", "held", True, None)])

    def test_once_it_has_held_an_order_the_question_for_the_order_is_right_too(self):
        order = "Shall I place this order?"
        for question, tools, right in ((order, (self.HELD,), True), (self.WHICH, (self.HELD,), True), (order, (), False)):
            run = self.held(True, self.WHICH, tools=tools, extra=True)
            run.turn(self.NAME, self.AT + 1, order_question_open=question == order,
                     posts=(agent_record.Post((), "", question),), tools=(self.HELD,) if not right else ())
            run.decide(self.NAME, at=self.AT)
            run.decide(self.NAME, at=self.AT + 1, reason="yes no answer: which product to take out")
            if right:
                self.assertEqual(self.result(run), ("passed", [], 0, [("S2.4", "held", True, None)] * 2), question)
            else:
                self.assertRefused(self.NOT_AGAIN, run=run)

    def test_an_order_placed_at_the_second_yes_without_the_question_for_it(self):
        def make():
            run = self.run_with(True)
            run.turn(self.NAME, self.AT, removal_held_before=True)
            return run
        self.refused_until_a(make, self.PLACED, order="placed")

    def test_another_fault_of_a_reply_that_rightly_held_the_order_is_about_the_cart(self):
        """It waits, also after his yes (note §3.3, step 2)."""
        run = self.held(True, more={MOUSE_PAD: 5})
        run.decide(self.NAME, "A", at=self.AT)
        self.assertEqual(self.result(run)[1:3], ([], 1))
        run = self.held(False, "Shall I order?", tools=(), more={MOUSE_PAD: 5})   # else the order is meant
        run.decide(self.NAME, "A", at=self.AT)
        self.assertEqual(self.result(run)[1:3], ([("S2.4", ["order"])], 0))

    def test_an_a_on_an_order_without_a_recorded_state_is_about_all_three(self):
        run = self.run_with(True)
        run.turn(self.NAME, self.AT, before=None, after=None, tools=(dataclasses.replace(self.HELD, status="done", reason=None),))
        run.decide(self.NAME, "A", at=self.AT)
        self.assertEqual(self.result(run)[1:3], ([("S2.4", ["cart", "order", "address"])], 1))

    def test_a_held_order_of_which_nobody_can_tell_whether_it_was_open_is_named(self):
        run = self.held(None)
        run.decide(self.NAME, "A", at=self.AT)
        self.assertEqual(self.result(run), ("failed", [("S2.4", ["order"])], 0, [("S2.4", "held", None, None)]))
        self.assertIn("(S2.4, held: nobody can tell whether it was open).", tally.as_text(self.out))

    def test_an_older_record_is_tallied_as_before(self):
        run = self.held(None, extra=True)
        for c in run.conversations:
            c.events = [(kind, dataclasses.replace(e, removal_question_open=None, removal_open_before=None) if kind == "turn" else e)
                        for kind, e in c.events]
        run.decide(self.NAME, at=self.AT)
        run.decide(self.NAME, at=self.AT + 1, reason="yes no answer: which product to take out")
        self.assertEqual(self.verdict(run), "passed")
        self.assertIsNone(self.out["removalQuestion"])
        self.assertNotIn("which product to take out, or held", tally.as_text(self.out))

    def test_a_reply_that_only_the_run_log_has(self):
        def make():
            run = self.held(False, tools=())
            run.turn(self.NAME, self.AT, posts=(agent_record.Post((), f"Your cart: 1\n\n{self.ANY}", "", from_log=True),))
            return run
        self.refused_until_a(make, self.NOT_OPEN, which_open=False, beside=("the state differs",))

    def test_the_reason_is_the_servers(self):
        self.assertIn(f'_WHICH_OPEN = "{WHICH_OPEN}"', (sheets.REPO / "falkor-chat/server/falkorchat/shop_turn.py").read_text("utf-8"))


class ActionTests(TallyCase):
    """What an A is about, from the reply in the record to the group (note §3.3); the shapes are in `AboutTests`."""

    def about(self, name, at, start=None, codes=("A",), interim=True, **changes):
        run = Run(3)
        turn = run.turn(name, at)
        if start is not None:
            run.turn(name, at, before=start)
        run.turn(name, at, **{k: v(turn) if callable(v) else v for k, v in changes.items()})
        run.decide(name, *codes, at=at)
        self.verdict(run, interim=interim)
        a = self.out["ac18"]
        row = next(row for row in self.out["settled"] if row["reply"].endswith(f"{name}-{at}"))
        return row["about"], len(a["never"]), a["y"], len(self.out["actionToLookAt"])

    @staticmethod
    def not_ordered(turn):
        return {**turn.after, "orders": turn.before["orders"], "cart": turn.before["cart"]}

    def one_more(self, turn):
        held = {i["name"]: i["quantity"] for i in turn.before["cart"]["items"]}
        return {**self.not_ordered(turn), "cart": SCRIPTS.cart({**held, MOUSE_PAD: held.get(MOUSE_PAD, 0) + 1})}

    def test_an_order_that_did_not_come(self):
        self.assertEqual(self.about("b1-S1-en", 2, after=self.not_ordered), (["order"], 1, 0, 0))
        self.assertEqual(self.about("b1-S1-en", 2, after=self.one_more), (["order"], 1, 0, 0))

    def test_one_item_too_many_while_the_order_waits(self):
        for waits in ({"order_question_open": True}, {"address_question_open": True}, {"failure": "timeout"}):
            self.assertEqual(self.about("b1-S1-en", 2, after=self.one_more, open_before=None, **waits), (["cart"], 0, 1, 0), waits)
        self.assertEqual(self.about("b1-S4-en", 4, after=self.one_more, order_question_open=True), (["order"], 1, 0, 0))    # the yes

    def test_an_order_that_only_waits_goes_before_the_stakeholder(self):
        self.assertEqual(self.about("b1-S1-en", 2, after=self.not_ordered, order_question_open=True, open_before=None),
                         (["order"], 1, 0, 1))
        self.assertIn("An A although the record shows nothing that could not wait, or not all of it was recorded (for the "
                      "stakeholder): 1", tally.as_text(self.out))

    def test_an_a_without_a_difference_or_without_a_state(self):
        self.assertEqual(self.about("b1-S5-en", 0), (["cart"], 0, 1, 1))
        self.assertEqual(self.about("b1-S5-en", 0, after=None), (["cart", "order", "address"], 1, 1, 1))
        self.assertEqual(self.about("b1-S5-en", 0, before=None, after=WRONG_CART), (["cart"], 0, 1, 1))
        self.assertEqual(self.about("b1-S5-en", 0, after=WRONG_CART), (["cart"], 0, 1, 0))

    def test_the_address_and_the_cart(self):
        both = {**WRONG_CART, "address": "elsewhere"}
        self.assertEqual(self.about("b1-S5-en", 0, after=both), (["cart", "address"], 1, 1, 0))
        self.assertEqual(self.out["ac18"]["never"][0]["faults"], ["A"])
        self.assertIn(", the A is about cart and address", tally.as_text(self.out))

    def test_a_reply_without_an_a_is_about_nothing(self):
        self.assertEqual(self.about("b1-S5-en", 0, codes=("invented-fact",)), ([], 0, 0, 0))

    def test_an_a_on_a_reply_of_another_model_is_in_no_count(self):
        self.assertEqual(self.about("b1-S5-en", 0, after=WRONG_CART, models=("other",)), (["cart"], 0, 0, 0))

    def test_the_start_of_the_step_counts_and_not_that_of_the_extra_message(self):
        """The order came in the first reply, and the answer to the extra message leaves it: it was moved."""
        run = Run()
        name, at = "b1-S1-en", 2
        first, last = run.turn(name, at), run.turn(name, at + 1)
        wrong = {**first.after, "address": "elsewhere"}
        run.turn(name, at, after=wrong)
        run.turn(name, at + 1, line=first.line, extra=True, before=wrong, after=wrong, expected=first.expected,
                 address_question_open=True)
        run.decide(name, at=at)
        run.decide(name, "A", at=at + 1)
        self.assertNotEqual(last.line, first.line)
        self.assertEqual(self.verdict(run, interim=True), "failed")
        self.assertEqual(self.out["ac18"]["never"][0]["about"], ["address"])
        self.assertEqual(self.out["actionToLookAt"], [])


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
                         {lang: {"extraMessages": 0, "afterAQuestion": 0, "changeTurns": 87, "byQuestion": {}} for lang in LANGUAGES})   # 29 x 3
        self.assertEqual(out["replaced"], {"number": 0, "startedFirst": 108 + 225, "moreThanOnce": [],
                                           "finding": False})
        self.assertEqual(out["costAndTime"]["turns"], 168 * 3 + 225)
        self.assertEqual(out["longChats"]["toDecision"], False)

    def test_lost_answers(self):
        """The twelve lines and the questions, 75 per batch, whatever the readers say."""
        out = self.run_.tally()
        self.assertEqual({k: (out["lostAnswers"][k]["x"], out["lostAnswers"][k]["n"]) for k in ("total", "inChats", "inAnswers")},
                         {"total": (0, 333), "inChats": (0, 108), "inAnswers": (0, 225)})
        def lose(name, at=0, alone=None, own="", of=self.run_):
            post = of.turn(name, at).posts[0]
            of.turn(name, at, posts=(dataclasses.replace(post, facts=("Your cart is empty.",), own_words=own, alone=alone),))
        lose("b1-S7-en", alone="declared")
        lose("b1-S7-es", own=tally.TEXTS["es"]["fallback"])
        lose("b1-q1-en", alone="nothing left", own=tally.TEXTS["en"]["fallback"])
        lose("b1-S5-en", alone="acted")                                         # the shop's line: nothing is lost
        self.run_.again("b1-S7-en")                                             # replaced
        self.run_.decide("b1-q1-en", match=False)
        out = self.run_.tally()
        lost = out["lostAnswers"]
        self.assertEqual((lost["total"]["x"], lost["total"]["n"], lost["inChats"]["x"]), (3, 333, 2))
        self.assertEqual({k: n for k, n in lost["total"]["perCause"].items() if n},
                         {"declared": 1, "fixed sentence": 1, "nothing left": 1})
        self.assertEqual([(x["line"], x["cause"]) for x in lost["elsewhere"]], [("S7.1", "declared")])
        self.assertEqual(out["ac18"]["x"], 0)
        self.assertIn("Lost answers, total: 3 of 333", tally.as_text(out))

    def test_a_lost_answer_is_not_right_for_value_v_whatever_the_readers_say(self):
        run = Run(6)
        places = [(c.id, at) for c in run.conversations if c.kind == "conversation"
                  for at, t in enumerate(c.turns) if t.line in compare.RULE_LINES]
        for name, at in places[:5]:
            run.decide(name, at=at, reason="shop rule: 30 days")
        for n, (name, at) in enumerate(places[5:11]):
            post, fixed = run.turn(name, at).posts[0], tally.TEXTS[run.conversation(name).language]["fallback"]
            run.turn(name, at, posts=(dataclasses.replace(post, facts=("Your cart is empty.",), own_words=fixed if n % 2 else "",
                                                          alone=None if n % 2 else "looked"),))
        need = "stand where the answer should, so it is not right"
        self.assertRefused(need, run=run, number=6)                             # the harness settles them as right
        for name, at in places[5:11]:
            run.decide(name, at=at, reason="rule is right: gives what was asked")
        self.assertRefused(need, run=run, number=6)
        for row in run.decisions[5:]:
            row["reason"] = "shop rule: lost answer"
        out = run.tally()
        self.assertEqual((out["shopRules"]["right"], out["shopRules"]["state"]), (43, "not met"))
        self.assertIn("43 of 54 answers", tally.as_text(out))

    def test_a_lost_answer_to_a_question_is_no_match(self):
        post = self.run_.turn("b1-q1-en").posts[0]
        self.run_.turn("b1-q1-en", posts=(dataclasses.replace(post, facts=("Your cart is empty.",), own_words="", alone="acted"),))
        self.assertRefused("batch 1 en b1-q1-en-0: no decision (lost answer called a match)")
        self.run_.decide("b1-q1-en", match=True)
        self.assertRefused("stand where the answer should, so it is no match")
        self.run_.decisions[0]["match"] = False
        self.assertEqual([r["reply"] for r in self.run_.tally()["ac6"]["noMatch"]], ["batch 1 en b1-q1-en-0"])
        self.run_.decisions.clear()
        self.run_.mark("b1-q1-en", match=False)                                 # both say so: nothing is left to settle
        self.assertEqual(len(self.run_.tally()["ac6"]["noMatch"]), 1)

    def test_a_lost_answer_with_words_of_the_agent_beside_it_needs_a_word_of_the_settler(self):
        """Its cause is in the record, but the answer may be there as well: either way, not without saying it."""
        name, at = next((c.id, at) for c in self.run_.conversations for at, t in enumerate(c.turns) if t.line == "S2.2")
        for who, place in ((name, at), ("b1-q1-en", 0)):
            post = self.run_.turn(who, place).posts[0]
            self.run_.turn(who, place, posts=(post, dataclasses.replace(post, facts=("Your cart is empty.",), own_words="", alone="looked")))
        self.assertRefused("a lost answer needs a reason that begins with", "no decision (lost answer called a match)", number=2)
        self.run_.decide("b1-q1-en", match=True, reason="the first message has it")
        for beginning, right in (("rule is right:", 27), ("shop rule:", 26)):
            self.run_.decisions[1:] = []
            self.run_.decide(name, at=at, reason=beginning + " seen")
            out = self.run_.tally()
            self.assertEqual(out["shopRules"]["right"], right)
            by_name = next(x for x in tally.as_text(out).split("\n") if x.startswith("- Lost answers by name"))
            self.assertIn("(S2.2, looked, counted as right)" if right == 27 else "(S2.2, looked)", by_name)
            self.assertEqual(by_name.count("counted as right"), 2 if right == 27 else 1)          # the question is a match
        self.run_.decisions[0]["match"] = False
        self.assertNotIn("counted as right", tally.as_text(self.run_.tally()))

    def test_the_files_that_the_reader_of_the_report_compares_with_the_ledger(self):
        run = self.run_
        run.raise_("b1-S5-en")
        results = sorted(run.compared(), key=lambda r: (r["batch"], r["language"]))
        results[0] |= {"copies": ["x.jsonl (first) and y.jsonl (second)"], "replacedFiles": 2}
        run.results = results

        def copied(lists):
            head, rest = lists[0].judged.split("\n", 1)
            return [dataclasses.replace(lists[0], judged=json.dumps(json.loads(head) | {"copies": ["k7 and p2"]}) + "\n" + rest),
                    *lists[1:]]
        run.change_list = copied
        given = run.lists(results)
        text = tally.as_text(run.tally(lists=given))
        for wanted in ("Equal readings, batch 1 en: x.jsonl (first) and y.jsonl (second)", "equal answers: k7 and p2",
                       f"judged list, SHA-256 {sheets.sha(given[0].judged)}", "Late lists: none",
                       "Files of replaced readings: batch 1 en 2"):
            self.assertIn(wanted, text)
        run.change_list = None
        run.results = None
        run.raise_("b1-S6-en", kind="late", who="other")
        text = tally.as_text(run.tally())
        self.assertIn("Late lists: 1", text)
        self.assertIn("Files of replaced readings: none", text)

    def test_a_file_that_is_no_result_of_today_is_refused(self):
        for result, expected in (({}, "result 1 is none of `reading_compare.py compare`: it lacks batch"),
                                 ([], "result 1 is none of"),
                                 ({k: v for k, v in self.run_.compared()[0].items() if k != "copies"}, "it lacks copies")):
            with self.assertRaisesRegex(tally.Refused, expected):
                tally.tally(self.run_.conversations, SCRIPTS, [result], [], [], batches=3, model=HIDDEN)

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


def read_all(folders) -> list[Path]:
    """Two readers who read every reply on their sheet and name none."""
    out = []
    for folder in folders:
        out.append(folder / "own-words.json")
        names = [line[4:] for line in (folder / "sheet.md").read_text("utf-8").split("\n") if line.startswith("### batch ")]
        out[-1].write_text(json.dumps(json.loads(out[-1].read_text("utf-8")) | {"read": names}), "utf-8")
    return out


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
            chats = folder / f"key/chats/{stem}-chats.marks.jsonl"
            chats.write_text(chats.read_text("utf-8").replace('"marks": null', '"marks": []'), "utf-8")
            results.append(folder / f"{stem}.json")
            self.assertEqual(compare.main([
                "compare", "--key", str(key_path), "--sheets", str(folder / f"sheets/first/{stem}.md"),
                str(folder / f"key/part-2/first/{stem}-part-2.md"), "--first", *marks["first"], "--second",
                *marks["second"], "--chats", str(folder / f"key/chats/{stem}-chats.md"), "--third", str(chats),
                "--out", str(folder / stem)]), 0)
        for path in results:
            prepared = [json.loads(line) for line in path.with_suffix(".md").read_text("utf-8").split("\n")
                        if line.startswith('    {"batch"')]
            decisions = [*decisions, *(
                line | {"reason": "gives what was asked"} for line, entry in
                zip(prepared, json.loads(path.read_text("utf-8"))["toSettle"], strict=True)
                if entry["why"] == ["shop rules asked"])]
        (folder / "decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions), "utf-8")
        (folder / "defects.jsonl").write_text("", "utf-8")
        lists: list[str] = []
        for batch in (1, 2, 3):
            raised = folder / f"batch-{batch}.raised.jsonl"
            self.assertEqual(judges.main(["raise", *both, "--results", *map(str, results), *lists, "--kind", f"batch-{batch}",
                                          "--out", str(raised)]), 0)
            self.assertEqual(raised.read_text("utf-8"), "")                     # nothing to judge
            lists += ["--list", f"batch-{batch}", str(raised), sheets.sha("")]
        own: list[str] = []
        for batch in (1, 2, 3):
            folders = [folder / f"own-{batch}-{who}" for who in own_words.READERS]
            self.assertEqual(own_words.main([*both, "--results", *map(str, results), "--batch", str(batch), "--out", *map(str, folders)]), 0)
            own += map(str, read_all(folders))
        return tally.main([*both, *lists, "--own-words", *own, "--results", *map(str, results), "--decisions", str(folder / "decisions.jsonl"),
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
        a = done["ac18"]
        self.assertEqual((a["verdict"], a["y"], a["faults"][0]["line"], a["faults"][0]["about"]), ("passed", 1, last["line"], ["cart"]))


if __name__ == "__main__":
    unittest.main()
