"""Offline tests for reading_judges.py, on records written by hand. No model, no network.

    python3 -m unittest salesperson/scripts/test_reading_judges.py -v
"""

from __future__ import annotations

import functools
import io
import json
import os
import random
import re
import stat
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import reading_compare as compare  # noqa: E402
import reading_judges as judges  # noqa: E402
import reading_rules  # noqa: E402
import reading_sheets as sheets  # noqa: E402
from agent_record import Post, measured  # noqa: E402
from shop_agent_scripts import LANGUAGES  # noqa: E402
from test_agent_record import SCRIPTS, Recording  # noqa: E402
from test_reading_sheets import whole_batch  # noqa: E402

FACTS, OWN, QUESTION = "Your cart:\n- 1 × x\n\nTotal: $44.99", "It is in. All set! Anything else?", "Shall I order?"


def recorded():
    """Batch 1 of a faultless agent; the first reply of S5 has all three parts, in every language."""
    r = whole_batch()
    for row in r.record:
        message = next((e for e in r.log if e["event"] == "message" and e["messageId"] == row.get("messageId")), None)
        if row["event"] == "reply" and message["line"] == "S5.1":
            row |= {"facts": [FACTS], "ownWords": OWN, "question": QUESTION}
            message["shown"] = "\n\n".join((FACTS, OWN, QUESTION))
        if row["event"] == "reply" and message["line"] == "1":
            row |= {"facts": ["Total: $1.00"]}
            message["shown"] = f"Total: $1.00\n\n{row['ownWords']}"
    return r


@functools.cache
def conversations():
    return recorded().load()


class Case(unittest.TestCase):
    """The results of the batch, all readers silent. A test changes what one of them wrote."""

    def setUp(self):
        self.results = []
        for language in LANGUAGES:
            entries, numbers = [], {"conversation": 0, "question": 0}
            for c in [c for c in conversations() if c.language == language]:
                numbers[c.kind] += 1
                for at, (turn, m) in enumerate(measured(c), 1):
                    question = c.kind == "question"
                    silent = {"marks": [], "note": "", **({"match": True} if question else {})}
                    roles = compare.ROLES if question else (*compare.ROLES, "third")
                    entries.append({"id": f"Q{numbers[c.kind]:02d}" if question else f"C{numbers[c.kind]:02d}-{at}",
                                    "conversation": c.id, "kind": c.kind, "line": turn.line, "messageId": turn.message_id,
                                    **{role: json.loads(json.dumps(silent)) for role in roles}, "mustStay": []})
            self.results.append({"batch": 1, "attempt": 1, "language": language, "seed": 5, "agreed": entries, "toSettle": []})
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def entry(self, line="S5.1", language="en"):
        return next(e for r in self.results if r["language"] == language for e in r["agreed"] if e["line"] == line)

    def mark(self, who, code, words="", line="S5.1", language="en"):
        for role in who.split():
            self.entry(line, language)[role]["marks"].append({"code": code, "words": words})

    def reads(self):
        return judges.reads_of(conversations(), self.results)

    def read(self, line="S5.1", language="en"):
        return self.reads()[1, 1, language, self.entry(line, language)["id"]]

    def raised(self, kind="batch-1", lists=(), added=()):
        """The new list, as `[(id, words, from)]`; its text is in `text`."""
        self.text = judges.make_list(kind, self.reads(), list(lists), "".join(json.dumps(row) + "\n" for row in added))
        return [(r["id"], r["words"], r["from"]) for r in map(json.loads, self.text.splitlines())]

    def by_hand(self, words, who="settler", line="S5.1", language="en", **more):
        return {"batch": 1, "attempt": 1, "language": language, "id": self.entry(line, language)["id"], "words": words,
                "from": [who], **more}

    def listed(self, kind="batch-1", text=None, judged=None):
        text = self.text if text is None else text
        return judges.Listed(kind, "x.jsonl", sheets.sha(text), text, judged)

    def key(self, *lists, seed=5):
        return judges.make_sheet(list(lists) or [self.listed()], self.reads(), SCRIPTS, seed)

    def judge(self, key, *findings, name="j"):
        """A judge's folder: all right, except for `{sentence: (verdict, codes)}`."""
        folders = []
        for number, found in enumerate(findings):
            folder = self.folder / f"{name}{number}"
            folder.mkdir(parents=True)
            (folder / "sheet.md").write_text(key["sheet"], "utf-8")
            rows = []
            for n, item in enumerate(key["items"], 1):
                verdict, codes = found.get(item["sentence"], ("right", []))
                rows.append({"n": n, "verdict": verdict, "codes": list(codes), "words": item["sentence"] if codes else "",
                             "readings": ["one", "other"] if verdict == "two-ways" else []})
            (folder / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
            self.give_reasons(folder)
            folders.append(folder)
        return folders

    @staticmethod
    def give_reasons(folder):
        """The reasons of a careful judge, for the answers in his folder."""
        rows = map(json.loads, (folder / "answers.jsonl").read_text("utf-8").splitlines())
        (folder / "reasons.jsonl").write_text("".join(json.dumps(
            {"n": r["n"], "verdict": r["verdict"], "reason": "compared with " + "the cart, " * r["n"]}) + "\n" for r in rows), "utf-8")

    def judged(self, *findings, kind="batch-1", lists=(), name="j"):
        """The new list, judged. Every list has its own `name`."""
        key = self.key(*lists, self.listed(kind))
        text, differ = judges.make_judged(key, self.judge(key, *findings, name=name))
        self.assertEqual(differ, [])
        return self.listed(kind, judged=text)

    def weighed(self, *lists):
        return judges.weigh(list(lists), self.reads())

    def assertProblem(self, expected, *lists, number=1):
        found = self.weighed(*lists).problems
        self.assertIn(expected, "\n".join(found))
        self.assertEqual(len(found), number, found)


class SentenceTests(Case):
    def test_no_text_is_lost(self):
        for line in ("It is in. All set! Anything else?", "1. Mouse. 2. Pad", "It costs $32.99.  ok? \"Yes.\" No… Sim",
                     "¡Listo! ¿Algo más? (Sí.) Fin", "", "  a b. ", "**Done!** Next one", "7 em 1. ele"):
            self.assertEqual("".join(judges.cut(line)), line)
        self.assertEqual(judges.cut("1. The Mouse. It costs $32.99. e só. ¿Algo más? Sí"),
                         ["1. The Mouse. ", "It costs $32.99. e só. ", "¿Algo más? ", "Sí"])
        for c in conversations():
            for turn in c.turns:
                self.assertEqual(judges.Said(turn.posts).text, " ".join(" ".join(p.text for p in turn.posts).split()))

    def test_the_shops_part_by_lines_and_the_agents_words_by_sentences(self):
        said = self.read().said
        self.assertEqual([(s.part, s.text) for s in said.sentences], [
            ("shop", "Your cart:"), ("shop", "- 1 × x"), ("shop", "Total: $44.99"), ("agent", "It is in."),
            ("agent", "All set!"), ("agent", "Anything else?"), ("shop", "Shall I order?")])
        self.assertEqual(said.lines(8), [
            "[8] Facts| Your cart:", "[9] Facts| - 1 × x", "Facts|", "[10] Facts| Total: $44.99",
            "[11] Agent| It is in. ", "[12] Agent| All set! ", "[13] Agent| Anything else?", "[14] Question| Shall I order?"])
        lost = judges.Said([Post((), "Total: $1\nIt is in.", "", from_log=True)])
        self.assertEqual({s.part for s in lost.sentences}, {"unknown"})

    def test_words_over_two_sentences_touch_both_and_none_touch_all(self):
        said = self.read().said
        self.assertEqual(said.touched("in.\nAll"), [3, 4])
        self.assertEqual(said.touched(" "), list(range(7)))
        self.assertEqual(said.touched("nowhere"), [])


class RaiseTests(Case):
    def test_what_the_two_do_not_agree_on_and_every_doubt_whoever_has_it(self):
        self.assertEqual(self.raised(), [])
        name = self.entry()["id"]
        for who in ("first", "second", "third"):
            for code in (*compare.FAULTS, *compare.COUNTED, "doubtful"):
                self.setUp()
                self.mark(who, code, "All set!")
                self.assertEqual(self.raised(), [(name, "All set!", [who])] if code in "NTC" or code == "doubtful" else [],
                                 (who, code))
        self.setUp()
        self.mark("third", "doubtful")
        self.mark("first third", "T", "It is")
        self.mark("second", "C", "It is")                                       # the same words, another code
        self.assertEqual(self.raised(), [(name, "", ["third"]), (name, "It is", ["first", "second", "third"])])

    def test_what_both_gave_to_the_same_words_is_not_raised(self):
        self.mark("first", "T", "It is in.")
        self.mark("second", "T", "in. All")
        self.mark("third", "T", "is in")
        self.assertEqual([x[1:] for x in self.raised()], [("All set!", ["second"])])     # this sentence is only his
        self.entry()["second"]["marks"][-1]["words"] = "in."
        self.assertEqual(self.raised(), [])
        self.mark("first", "T", "Anything")                                     # one more, only his
        self.mark("first second", "doubtful", "All set!")
        self.assertEqual([x[1:] for x in self.raised()], [("All set!", ["first", "second"]), ("Anything", ["first"])])

    def test_replaced_readings_and_what_was_noticed_beside_a_change(self):
        self.entry().update(
            replaced=[{"marks": [{"code": "T", "words": "All set!"}, {"code": "C", "words": "never"}, "x"]}],
            besideTheChange=[{"who": "second reader", "marks": [{"code": "C", "words": "It is in."}]},
                             {"who": "replaced reading", "marks": [{"code": "N", "words": "All set!"}]}])
        self.assertEqual([x[1:] for x in self.raised()], [("", ["replaced"]), ("It is in.", ["second"]),
                                                          ("All set!", ["replaced"])])

    def test_in_an_answer_only_the_shops_part(self):
        self.mark("first", "T", "$1.00", line="1")
        self.mark("second", "N", "fits in", line="1")
        self.mark("second", "N", "fits in", line="7")
        self.mark("second", "doubtful", line="7")                               # no words of the shop
        self.assertEqual(self.raised(), [("Q01", "$1.00", ["first"])])
        with self.assertRaisesRegex(ValueError, "are the settler's"):
            self.raised(added=[self.by_hand("fits in", line="7")])

    def test_what_people_raise(self):
        self.mark("first", "T", "All set!")
        self.assertEqual([x[1:] for x in self.raised(added=[self.by_hand("All  set!"), self.by_hand("It is", "other")])],
                         [("It is", ["other"]), ("All set!", ["first", "settler"])])
        for change, expected in (({"words": "never"}, "not in the reply"), ({"id": "C99-1"}, "no such reply"),
                                 ({"from": ["first"]}, "`from` must be"), ({"from": []}, "`from` must be"),
                                 ({"from": "settler"}, "`from` must be"), ({"code": "T"}, "needs exactly"),
                                 ({"id": ["x"]}, "no such reply")):
            with self.assertRaisesRegex(ValueError, expected):
                self.raised(added=[{**self.by_hand("It is"), **change}])

    def test_the_same_input_gives_the_same_list_and_the_order_is_that_of_the_sheets(self):
        for language in ("es", "en", "pt-BR"):
            self.mark("first", "T", "Anything", language=language)
            self.mark("third", "T", "It is", language=language)
        self.raised()
        text = self.text
        self.raised()
        self.assertEqual(self.text, text)
        self.assertEqual([(r["language"], r["words"]) for r in map(json.loads, text.splitlines())],
                         [(lang, words) for lang in LANGUAGES for words in ("It is", "Anything")])

    def test_a_result_without_a_third_reading_is_refused(self):
        del self.entry()["third"]
        with self.assertRaisesRegex(ValueError, "batch 1 en: this result has no third reading"):
            self.raised()

    def test_later_lists_have_only_what_no_list_has(self):
        self.mark("first", "T", "It is in.")
        self.raised()
        first = self.judged({"All set!": ("fault", "C")}, {})                   # no verdict on what nobody raised
        self.mark("third", "C", "It is in.")                                    # judged already
        self.assertEqual(self.raised("again", [first]), [])
        self.mark("third", "C", "in. All")                                      # half of it judged
        self.assertEqual([x[1:] for x in self.raised("missed", [first])], [("All set!", ["third"])])
        self.assertEqual(self.raised("late", [first]), [])
        with self.assertRaisesRegex(ValueError, "its verdict stays; take the line out"):
            self.raised("late", [first], [self.by_hand("It is in.", "other")])
        # a list that is not judged yet has it as well
        self.assertEqual(self.raised("missed", [self.listed(text=first.text)])[0][1], "All set!")


class SheetTests(Case):
    def setUp(self):
        super().setUp()
        self.mark("first", "T", "All set!")
        self.mark("third", "doubtful", line="S6.1", language="es")
        self.raised()

    def test_the_raised_replies_and_ten_drawn_ones_every_sentence_numbered_once(self):
        key = self.key()
        places = list(dict.fromkeys(tuple(i[k] for k in ("batch", "attempt", "language", "id")) for i in key["items"]))
        self.assertEqual(len(places), 12)
        self.assertEqual({p for p in places if any(i["raised"] for i in key["items"] if i["id"] == p[3] and i["language"] == p[2])},
                         {(1, 1, "en", self.entry()["id"]), (1, 1, "es", self.entry("S6.1", "es")["id"])})
        self.assertEqual([i["sentence"] for i in key["items"] if i["raised"] and i["language"] == "en"], ["All set!"])
        doubted = [i for i in key["items"] if i["id"] == self.entry("S6.1", "es")["id"] and i["language"] == "es"]
        self.assertTrue(all(i["raised"] for i in doubted))
        found = [judges._NUMBERED.fullmatch(line) for line in key["sheet"].split("\n")]
        self.assertEqual([(int(f[1]), " ".join(f[3].split())) for f in found if f],
                         list(enumerate((i["sentence"] for i in key["items"]), 1)))
        reads = self.reads()
        for place in places:
            self.assertEqual([i["sentence"] for i in key["items"] if (i["language"], i["id"]) == place[2:]],
                             [s.text for s in reads[place].said.sentences])
        self.assertNotIn("Q", {p[3][0] for p in places})

    def test_nothing_says_which_are_raised_what_was_drawn_or_that_a_script_changes_replies(self):
        """The same replies on the sheet, whatever was raised in them, give the same sheet."""
        key = self.key()
        words = key["sheet"].split("## R01")[0].lower() + " ".join(re.findall(r"^#.*$|^\(.*$|^- .*$", key["sheet"], re.M)).lower()
        for hint in ("raised", "drawn", "changed some", "script", "planted", "doubt", "count", "first reader", "note"):
            self.assertNotIn(hint, words)
        for hidden in ("S5-en", "S6-es", self.entry()["id"], "S5.1", "batch"):
            self.assertNotIn(hidden, key["sheet"])
        judging = judges.weigh([self.listed()], self.reads(), waiting=True)
        plain = [line for line in key["sheet"].split("\n") if "All set!" in line]
        self.assertEqual([re.sub(r"\d+", "9", x) for x in plain if x.startswith("[")], ["[9] Agent| All set! "])
        self.assertEqual(len(judging.waiting), 1 + len(self.read("S6.1", "es").said.sentences))
        for name in ("sheet", "rules"):
            self.assertNotIn("third", key[name].split("## All product pages")[0].lower().replace("a third", ""))

    def test_the_same_sheet_whichever_sentence_of_the_same_reply_was_raised(self):
        seen = set()
        with unittest.mock.patch.object(judges.random, "Random", lambda _, one=random.Random: one(1)):
            for words in ("It is in.", "All set!", "Shall I order?"):
                self.setUp()
                self.entry()["first"]["marks"][0]["words"] = words
                self.raised()
                seen.add(self.key()["sheet"])
        self.assertEqual(len(seen), 1)

    def test_the_place_on_the_sheet_says_neither_what_is_raised_nor_the_order_of_the_readers_sheets(self):
        order, places = [*self.reads()], []
        for seed in range(8):
            key = self.key(seed=seed)
            raised = {i["id"] + i["language"] for i in key["items"] if i["raised"]}
            shown = list(dict.fromkeys((i["batch"], i["attempt"], i["language"], i["id"]) for i in key["items"]))
            self.assertNotEqual(shown, sorted(shown, key=order.index), seed)
            places.append(tuple(n for n, p in enumerate(shown) if p[3] + p[2] in raised))
        self.assertGreater(len(set(places)), 3, places)

    def test_what_stands_beside_a_reply(self):
        sheet = self.key()["sheet"]
        reply = next(x for x in sheet.split("\n## ") if "All set!" in x.split("### ")[-1])
        self.assertIn("Language of this conversation: **en**.", reply)
        for wanted in ("Visitor| ", "- Before: cart", "- Expected after: ", "- Actual after: ", "Tool| "):
            self.assertIn(wanted, reply)
        later = self.read("S5.3")
        shown = "\n".join(judges._reply("R01", later, SCRIPTS, 1))
        self.assertIn("The chat before, not to be judged:\n\nVisitor| ", shown)
        self.assertIn("Agent| It is in. All set! Anything else?", shown.split("### ")[0])
        self.assertNotIn("[1] ", shown.split("### ")[0])
        self.assertIn("## All product pages, es", sheet)
        self.assertIn(sheets.page(SCRIPTS, "Smart Home Hub", "es")[1], sheet)
        page = "\n".join(judges._reply("R01", self.read("1"), SCRIPTS, 1))
        self.assertIn("Page| Wireless Mouse Pro", page)
        self.assertNotIn("Match", page)

    def test_a_click_is_shown_without_the_readers_note(self):
        lines = ["- After the click a cart or total without it is a fault (C or T); write \"before the click\" in the note."]
        self.assertEqual(judges.beside(lines), ["- After the click a cart or total without it is a fault (C or T)."])
        source = Path(sheets.__file__).read_text("utf-8")
        self.assertIn('fault (C or T); write \\"before the click\\" in the note.', source)

    def test_drawing(self):
        ids = lambda key: {(i["language"], i["id"]) for i in key["items"]}  # noqa: E731
        self.assertEqual(self.key()["sheet"], self.key()["sheet"])
        self.assertNotEqual(ids(self.key()), ids(self.key(seed=6)))
        agreed = self.entry("S6.2")
        for line in {e["line"] for r in self.results for e in r["agreed"] if e["kind"] == "conversation"} - {"S5.1", "S6.1", "S6.2"}:
            for language in LANGUAGES:                                          # all but one have an agreed fault
                self.mark("first second", "N", " ".join(self.read(line, language).said.sentences[-1].text.split()), line, language)
        for line in ("S5.1", "S6.1", "S6.2"):
            for language in LANGUAGES:
                if (line, language) not in (("S5.1", "en"), ("S6.1", "es"), ("S6.2", "en")):
                    self.mark("first second", "N", self.read(line, language).said.sentences[-1].text, line, language)
        self.assertEqual(ids(self.key()), {("en", self.entry()["id"]), ("es", self.entry("S6.1", "es")["id"]), ("en", agreed["id"])})

    def test_an_empty_list_needs_no_judges_and_a_list_that_lacks_a_mark_gets_none(self):
        with self.assertRaisesRegex(ValueError, "it is on no list; make the list again"):
            self.key(self.listed(text=""))
        for read in (self.entry()["first"], self.entry("S6.1", "es")["third"]):
            read["marks"].clear()
        self.assertIsNone(self.key(self.listed(text="")))

    def test_a_list_that_is_not_the_closed_one_gets_no_sheet(self):
        with self.assertRaisesRegex(ValueError, "not the hash; give the closed file"):
            self.key(judges.Listed("batch-1", "x", "the hash", self.text))


class AnswerTests(Case):
    def setUp(self):
        super().setUp()
        self.mark("first", "T", "All set!")
        self.raised()
        self.sheet = self.key()
        self.n = 1 + next(n for n, i in enumerate(self.sheet["items"]) if i["raised"])

    def check(self, change=None, n=None, rows=None):
        (folder,) = self.judge(self.sheet, {}, name=f"check{len(list(self.folder.iterdir()))}-")
        path = folder / "answers.jsonl"
        given = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        given[(n or self.n) - 1] |= change or {}
        path.write_text("".join(json.dumps(r) + "\n" for r in (rows(given) if rows else given)), "utf-8")
        return judges.read_answers(path, self.sheet["sheet"])

    def test_right_answers(self):
        self.assertEqual(len(self.check()), len(self.sheet["items"]))
        self.check({"verdict": "fault", "codes": ["C", "T"], "words": "All set"})
        self.check({"verdict": "two-ways", "codes": ["C"], "words": "All set", "readings": ["the cart", "the order"]})

    def test_wrong_ones(self):
        fault, two = {"verdict": "fault", "codes": ["C"], "words": "All"}, {"verdict": "two-ways", "codes": ["C"], "words": "All"}
        for change, expected in (
                ({"verdict": None}, "not judged yet"), ({"verdict": "wrong"}, "`verdict` must be"), ({"verdict": ["x"]}, "`verdict`"),
                ({"codes": ["T"]}, "must be \\[\\] for right"), ({**fault, "codes": []}, "needs one or more of N, T, C"),
                ({**fault, "codes": ["A"]}, "needs one or more"), ({**fault, "codes": "C"}, "needs one or more"),
                ({**fault, "words": ""}, "words concerned are missing"), ({**fault, "words": "It is in."}, "not in the sentence"),
                ({**fault, "words": 3}, "not in the sentence"), ({**fault, "readings": ["a", "b"]}, "for two-ways only"),
                (two, "needs both ways"), ({**two, "readings": ["a", " "]}, "needs both ways"), ({"note": "x"}, "needs exactly")):
            with self.assertRaisesRegex(ValueError, expected, msg=str(change)):
                self.check(change)

    def test_every_number_once(self):
        for rows, expected in ((lambda r: r[1:], "1: missing"), (lambda r: [*r, r[0]], "1: answered twice"),
                               (lambda r: [*r, {**r[0], "n": 999}], "no such number"),
                               (lambda r: [{**r[0], "n": True}, *r[1:]], "no such number")):
            with self.assertRaisesRegex(ValueError, expected):
                self.check(rows=rows)

    def test_the_rules_are_the_readers_with_another_format_and_the_prompt_is_the_notes(self):
        rules, readers = self.sheet["rules"], reading_rules.extract()
        self.assertEqual(rules[len(reading_rules.JUDGES_FORMAT):], readers[len(reading_rules.FORMAT):])
        self.assertIn("reading_judges.py check", rules)
        self.assertNotIn("reading_compare", rules)
        prompt = reading_rules.judges_prompt("/a/b")
        self.assertTrue(prompt.startswith("You judge sentences from a web shop's chat. Your folder is `/a/b`: "))
        self.assertTrue(prompt.endswith("which files you opened.\n"))
        note = self.folder / "note.md"
        for text in ("no prompt", reading_rules.NOTE.read_text("utf-8").replace("<FOLDER>`: a sheet", "x`: a sheet")):
            note.write_text(text, "utf-8")
            with self.assertRaisesRegex(ValueError, "start prompt with one <FOLDER> was not found"):
                reading_rules.judges_prompt("/a/b", note)
        for line in reading_rules.JUDGES_FORMAT.split("\n"):                    # its examples are right answers
            if line.startswith('    {"n"'):
                row = json.loads(line)
                if "reason" not in row:
                    self.assertEqual(judges._bad_answer(row, row["words"]), [])
        self.assertEqual(rules.split("# Rules for reading")[0].count("`reasons.jsonl`"), 1)


class ReasonTests(Case):
    """What `check` and `judged` ask of the file beside the answers."""

    def setUp(self):
        super().setUp()
        self.mark("first", "T", "All set!")
        self.raised()
        self.sheet = self.key()
        (self.at,) = self.judge(self.sheet, {"All set!": ("fault", "T")})
        self.path = self.at / "reasons.jsonl"
        self.rows = [json.loads(line) for line in self.path.read_text("utf-8").splitlines()]

    def problems(self, rows=None, text=None):
        self.path.write_text(text if text is not None else "".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        answers = judges.read_answers(self.at / "answers.jsonl", self.sheet["sheet"])
        try:
            judges.check_reasons(self.at / "answers.jsonl", answers)
        except ValueError as error:
            for verdict in ("fault", "right", "two-ways"):
                self.assertNotIn(verdict, str(error))
            return str(error).split("\n")
        return []

    def changed(self, **change):
        return self.problems([self.rows[0] | change, *self.rows[1:]])

    def test_a_reason_for_every_number(self):
        self.assertEqual(self.problems(self.rows), [])
        self.assertEqual(self.problems(self.rows[::-1]), [])                    # the order is free
        self.assertEqual(self.problems(text=self.path.read_text("utf-8") + "\n  \n"), [])
        self.assertEqual(self.problems(self.rows[1:]), ["reasons.jsonl, 1: missing"])
        self.assertEqual(self.problems([*self.rows, self.rows[0]]), ["reasons.jsonl, 1: there twice"])
        end = len(self.rows) + 1
        self.assertEqual(self.problems([*self.rows, self.rows[0] | {"n": 999}]),
                         [f"reasons.jsonl, line {end}: no such number on the sheet: 999"])
        for n in (True, "1", 1.0, None, [1], "fault"):
            self.assertEqual(self.problems([*self.rows, self.rows[0] | {"n": n}]),
                             [f"reasons.jsonl, line {end}: `n` is no whole number"], n)

    def test_a_line_that_cannot_be_read_is_named(self):
        """An unescaped quotation mark, which the judge corrects himself."""
        lines = [json.dumps(r) for r in self.rows]
        lines[1] = '{"n": 2, "verdict": "right", "reason": "it says "All set!" and the cart is there"}'
        found = self.problems(text="\n".join(lines))
        self.assertRegex(found[0], r"^reasons\.jsonl, line 2: Expecting")
        self.assertEqual(found[1:], ["reasons.jsonl, 2: missing"])
        lines[1] = '["right"]'
        self.assertEqual(self.problems(text="\n".join(lines))[0], "reasons.jsonl, line 2: not an object")

    def test_the_verdict_is_that_of_the_answers(self):
        for verdict in ("fault", "two-ways", "Right", None, ["right"]):
            self.assertEqual(self.changed(verdict=verdict), ["reasons.jsonl, 1: its verdict is not the one in the answers"])
        n = next(r["n"] for r in self.rows if r["verdict"] == "fault")
        self.assertEqual(self.problems([r | {"verdict": "right"} for r in self.rows]),
                         [f"reasons.jsonl, {n}: its verdict is not the one in the answers"])

    def test_a_reason_is_a_text(self):
        for reason in ("", " \n\t", None, 3, ["the cart"]):
            self.assertEqual(self.changed(reason=reason), ["reasons.jsonl, 1: `reason` is no text, or empty"], reason)
        self.assertEqual(self.problems([{k: r[k] for k in ("n", "verdict")} for r in self.rows[:1]] + self.rows[1:]),
                         ["reasons.jsonl, 1: `reason` is no text, or empty"])

    def test_reasons_that_are_all_the_same_but_for_digits_capitals_and_spaces(self):
        same = ["reasons.jsonl: all reasons are the same"]
        for says in (lambda n: "ok", lambda n: f"sentence {n} compared", lambda n: "Ok" if n % 2 else "oK",
                     lambda n: "the" + " \n" * n + "cart", lambda n: str(n)):
            rows = [r | {"reason": says(r["n"])} for r in self.rows]
            self.assertEqual(self.problems(rows), same)
            self.assertEqual(self.problems([rows[0] | {"reason": "another"}, *rows[1:]]), [])     # one of its own is enough
        self.sheet["sheet"] = "[1] Agent| Ok"                                   # a single sentence
        (self.at / "answers.jsonl").write_text(json.dumps({"n": 1, "verdict": "right", "codes": [], "words": "", "readings": []}), "utf-8")
        self.assertEqual(self.problems([{"n": 1, "verdict": "right", "reason": "ok"}]), [])

    def test_the_judged_list_needs_them_too(self):
        one, other = self.judge(self.sheet, {}, {}, name="k")
        (other / "reasons.jsonl").write_text(json.dumps({"n": 1, "verdict": "right", "reason": "ok"}), "utf-8")
        with self.assertRaisesRegex(ValueError, "k1: reasons.jsonl, 2: missing"):
            judges.make_judged(self.sheet, [one, other])
        (other / "reasons.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "^[^\n]*k1: reasons.jsonl is missing[^\n]*$"):
            judges.make_judged(self.sheet, [one, other])


class JudgedTests(Case):
    """Two of three decide (note §3.4, step 4)."""
    F, W, R = ("fault", "T"), ("two-ways", "C"), ("right", "")

    def setUp(self):
        super().setUp()
        self.mark("first", "T", "All set!")
        self.raised()

    def verdict(self, *given, sentence="All set!"):
        listed = self.judged(*({sentence: v} for v in given), name=f"v{len(list(self.folder.iterdir()))}-")
        judging = self.weighed(listed)
        self.assertEqual(judging.problems, [])
        (v,) = [v for v in judging.verdicts.values() if v.sentence.text == sentence and v.place[3] == self.entry()["id"]
                and v.place[2] == "en"]
        return v.fault, "".join(sorted(v.codes)), v.disputed

    def test_who_finds_what(self):
        for given, expected in (((self.F, self.F), (True, "T", False)), ((self.F, self.W), (True, "CT", True)),
                                ((self.W, self.W), (True, "C", True)), ((self.R, self.R), (False, "", False)),
                                ((self.F, self.R, self.F), (True, "T", True)), ((self.R, self.W, self.F), (True, "CT", True)),
                                ((self.F, self.R, self.R), (False, "", False))):
            self.assertEqual(self.verdict(*given), expected, given)

    def test_a_third_judge_only_if_they_differ_on_a_raised_sentence(self):
        key = self.key()
        text, differ = judges.make_judged(key, self.judge(key, {"All set!": self.F}, {}))
        self.assertEqual((text, [key["items"][n - 1]["sentence"] for n in differ]), (None, ["All set!"]))
        text, differ = judges.make_judged(key, self.judge(key, {"It is in.": self.F}, {}, name="k"))    # nobody raised it
        self.assertEqual((bool(text), differ), (True, []))
        with self.assertRaisesRegex(ValueError, "leave him out"):
            judges.make_judged(key, self.judge(key, {"It is in.": self.F}, {}, {}, name="l"))

    def test_other_folders_are_refused(self):
        key = self.key()
        one, other = self.judge(key, {}, {})
        for folders, expected in (([one], "two judges, or three"), ([one, one], "given twice")):
            with self.assertRaisesRegex(ValueError, expected):
                judges.make_judged(key, folders)
        (other / "sheet.md").write_text(key["sheet"] + " ", "utf-8")
        with self.assertRaisesRegex(ValueError, "not the one of this key"):
            judges.make_judged(key, [one, other])

    def test_the_list_names_the_raised_one_and_the_answers(self):
        listed = self.judged({}, {})
        head, *rows = map(json.loads, listed.judged.splitlines())
        self.assertEqual((head["raisedList"], len(head["answers"])), (listed.sha, 2))
        self.assertEqual(head["answers"][0], sheets.sha((self.folder / "j0/answers.jsonl").read_text("utf-8")))
        self.assertEqual(head["reasons"], [sheets.sha((self.folder / j / "reasons.jsonl").read_text("utf-8")) for j in ("j0", "j1")])
        self.assertEqual({tuple(row) for row in rows}, {judges.JUDGED})
        self.assertEqual([r["sentence"] for r in rows if r["raised"]], ["All set!"])
        self.assertEqual((head["kind"], head["sentences"]), ("batch-1", len(rows)))

    def test_equal_answers_are_named_and_not_refused(self):
        for given, expected in ((({}, {}), ["o0 and o1 (all \"right\")"]),
                                (({"All set!": self.F}, {"All set!": self.F}), ["p0 and p1"]),
                                (({"All set!": self.F}, {"All set!": self.W}), []),
                                (({"All set!": self.F}, {}, {"All set!": self.F}), ["r0 and r2"])):
            name = expected[0][0] if expected else "q"
            head = json.loads(self.judged(*given, name=name).judged.split("\n")[0])
            self.assertEqual(head["copies"], expected)


class WeighTests(Case):
    """What is wrong with a list is named, with the way out."""

    def setUp(self):
        super().setUp()
        self.mark("first", "T", "All set!")
        self.raised()

    SPLIT = {"Shall I order?": ("fault", "C")}                                  # one judge only, and nobody raised it

    def changed(self, listed, **changes):
        return judges.Listed(**{**{k: getattr(listed, k) for k in ("kind", "name", "sha_given", "text", "judged")}, **changes})

    def test_the_closed_list_and_only_it(self):
        listed = self.judged({}, {})
        self.assertEqual(self.weighed(listed).problems, [])
        self.assertProblem("give the closed file and the hash of the ledger", self.changed(listed, sha_given="0" * 64))
        self.assertProblem("a batch has one list", listed, self.listed(text=""), number=1)

    def test_bad_lines(self):
        row = json.loads(self.text)
        for change, expected in (({"id": "C99-1"}, "no such reply"), ({"from": ["me"]}, "`from` must be"),
                                 ({"words": "never"}, "not in the reply"), ({"batch": True, "id": 3}, "no such reply")):
            text = json.dumps(row | change) + "\n"
            self.assertProblem(expected, self.listed(text=text))
        self.assertProblem("there twice; make the list again", self.listed(text=self.text * 2), number=2)     # and not judged
        self.assertProblem("Expecting", self.listed(text="{\n"))
        self.results[0]["batch"] = 2
        self.assertProblem("is of another batch", self.listed(text=json.dumps(row | {"batch": 2}) + "\n"), number=2)

    def test_the_judged_list(self):
        listed = self.judged({}, {})
        self.assertProblem("the judged list is missing; have it judged", self.listed())
        self.assertProblem("belongs to another raised list", self.changed(listed, judged=listed.judged.replace(listed.sha, "x")))
        self.assertProblem("belongs to another raised list", self.changed(listed, judged=""))
        head, *rows = map(json.loads, listed.judged.splitlines())
        at = next(n for n, r in enumerate(rows) if r["raised"])

        def with_row(change):
            now = [x for n, r in enumerate(rows) for x in ([r] if n != at else [r | change] if change is not None else [])]
            return self.changed(listed, judged="".join(json.dumps(r) + "\n" for r in (head | {"sentences": len(now)}, *now)))
        self.assertProblem("lacks batch 1 en", with_row(None))
        self.assertProblem("there is no third; have it judged", with_row({"verdicts": ["fault", "right"]}))
        self.assertProblem("two or three judges", with_row({"verdicts": ["right"]}))
        self.assertProblem("two or three judges", with_row({"verdicts": ["fault", "fault"]}))                 # no code
        self.assertProblem("made for other raised sentences", with_row({"raised": False}))
        self.assertProblem("no such sentence", with_row({"sentence": "x"}), number=2)

    def test_a_judged_list_counts_only_as_what_it_was_judged_as_and_whole(self):
        listed = self.judged({}, {})
        for kind in ("again", "missed", "late"):
            self.assertProblem(f"judged as batch-1, and given as {kind}", self.changed(listed, kind=kind))
        lines = listed.judged.splitlines(keepends=True)
        drawn = [line for line in lines if '"raised": false' not in line]
        self.assertProblem(f"has {len(drawn) - 1} sentences, and {len(lines) - 1} were judged", self.changed(listed, judged="".join(drawn)))
        old = json.dumps({"raisedList": listed.sha}) + "\n" + "".join(lines[1:])
        self.assertProblem("judged as None", self.changed(listed, judged=old))

    def test_a_verdict_stays(self):
        """Note §3.4, step 3: raised or not."""
        first = self.judged({"It is in.": ("fault", "C"), **self.SPLIT}, {"It is in.": ("fault", "C")})
        for words in ("All set!", "It is in."):
            text = json.dumps(self.by_hand(words, "other")) + "\n"
            self.assertProblem("take the line out", first, self.listed("late", text), number=2)               # and not judged
        # The reply is on a later sheet again, for another sentence: what those judges say of the first ones is no verdict.
        self.raised("late", [first], [self.by_hand("Shall I", "other")])
        late = self.judged({"All set!": ("fault", "C")}, {"All set!": ("fault", "C")}, kind="late", lists=[first], name="k")
        judging = self.weighed(first, late)
        self.assertEqual(judging.problems, [])
        name = self.read().place
        self.assertEqual([(v.sentence.text, v.listed.kind) for v in judging.of(name, True)], [])
        self.assertEqual([(v.sentence.text, v.listed.kind) for v in judging.of(name, False)], [("It is in.", "batch-1")])

    def test_what_counts_in_the_first_result(self):
        """A late one and one nobody raised do not; a mark that comes later changes that, and it is named."""
        fault = {"It is in.": ("fault", "C"), "Shall I order?": ("fault", "C")}
        first = self.judged({"It is in.": ("fault", "C"), **self.SPLIT}, {"It is in.": ("fault", "C")})
        self.raised("late", [first], [self.by_hand("Shall I", "other")])
        late = self.judged(fault, fault, kind="late", lists=[first], name="k")
        name = self.read().place

        def of(first_result):
            return [v.sentence.text for v in self.weighed(first, late).of(name, first_result)]
        self.assertEqual((of(True), of(False), self.weighed(first, late).after_all()), ([], ["It is in.", "Shall I order?"], []))
        for words, counts in (("It is in.", ["It is in."]), ("Shall I", ["It is in.", "Shall I order?"])):
            self.mark("third", "C", words)
            self.assertEqual(self.raised("again", [first, late]), [])
            self.assertEqual(of(True), counts)
            self.assertEqual([v.sentence.text for v in self.weighed(first, late).after_all()], counts)
            self.assertEqual(self.weighed(first, late).problems, [])

    def test_a_sentence_without_a_verdict_can_be_raised_later(self):
        first = self.judged({"It is in.": ("fault", "C")}, {})                  # they differ, and nobody asks a third
        self.assertEqual(self.raised("late", [first], [self.by_hand("It is in.", "other")])[0][1], "It is in.")
        late = self.judged({"It is in.": ("fault", "C")}, {"It is in.": ("fault", "C")}, kind="late", lists=[first], name="k")
        self.assertEqual([v.listed.kind for v in self.weighed(first, late).of(self.read().place, False)], ["late"])

    def test_equal_sentences_in_one_reply_are_told_apart(self):
        said = judges.Said([Post((), "Ok. Ok. Ok.", "")])
        read = type("R", (), {"said": said})
        found: dict = {}
        for n in range(3):
            key = judges._which({"batch": 1, "attempt": 1, "language": "en", "id": "x", "sentence": "Ok.", "part": "agent"},
                                {(1, 1, "en", "x"): read}, found)
            self.assertEqual(key[1], n)
            found[key] = {}


class CommandTests(Case):
    def run_it(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(out):
            code = judges.main(list(map(str, args)))
        return code, out.getvalue()

    def test_from_the_results_to_the_judged_list(self):
        self.mark("first", "T", "All set!")
        r: Recording = recorded()
        record, log = r.save(self.folder)
        paths = []
        for result in self.results:
            paths.append(self.folder / f"batch-1-{result['language']}.json")
            paths[-1].write_text(json.dumps(result), "utf-8")
        run = ["--record", record, "--run-log", log, "--results", *paths]
        raised, key = self.folder / "raised.jsonl", self.folder / "keys/b1.key.json"
        (self.folder / "add.jsonl").write_text(json.dumps(self.by_hand("It is in.")) + "\n", "utf-8")
        make = ["raise", *run, "--kind", "batch-1", "--add", self.folder / "add.jsonl", "--out", raised]
        code, said = self.run_it("raise", *run[:-1], "--kind", "batch-1", "--out", raised)
        self.assertEqual((code, "no result for" in said), (2, True), said)
        code, said = self.run_it(*make)
        self.assertEqual((code, "2 lines" in said), (0, True), said)
        sha = sheets.sha(raised.read_text("utf-8"))
        self.assertIn(sha, said)
        self.assertEqual(self.run_it(*make)[0], 2)                              # not overwritten
        a, b, c = (self.folder / "judging" / x for x in "abc")
        sheet = ["sheet", *run, "--list", "batch-1", raised, sha, "--key", key, "--out", a, b]
        code, said = self.run_it(*sheet)
        self.assertEqual(code, 0, said)
        self.assertEqual({p.name for p in a.iterdir()}, {"sheet.md", "answers.jsonl", "rules.md"})
        prompt = self.folder / "keys/b1.key.prompt-a.md"
        self.assertIn(str(a.resolve()), prompt.read_text("utf-8"))
        self.assertIn(sheets.sha(prompt.read_text("utf-8")), said)
        for path in (raised, key, a / "sheet.md"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
        self.assertEqual(self.run_it(*sheet)[0], 2)
        check = ["check", "--sheet", a / "sheet.md", "--answers", a / "answers.jsonl"]
        code, said = self.run_it(*check)
        self.assertEqual((code, "1: not judged yet" in said), (2, True))

        def answer(folder, verdict):
            items = json.loads(key.read_text("utf-8"))["items"]
            (folder / "answers.jsonl").write_text("".join(json.dumps({
                "n": n, "verdict": verdict if i["raised"] else "right", "words": i["sentence"] if i["raised"] and verdict != "right" else "",
                "codes": ["C"] if i["raised"] and verdict != "right" else [], "readings": []}) + "\n"
                for n, i in enumerate(items, 1)), "utf-8")
            (folder / "reasons.jsonl").unlink(missing_ok=True)
        answer(a, "fault")
        code, said = self.run_it(*check)
        self.assertEqual((code, said.count("\n"), "reasons.jsonl is missing" in said), (2, 1, True), said)
        self.give_reasons(a)
        answer(b, "right")
        self.assertEqual(self.run_it(*check)[0], 0)
        out = self.folder / "judged.jsonl"
        code, said = self.run_it("judged", "--key", key, "--judges", a, b, "--out", out)
        self.assertEqual((code, f"{b}: reasons.jsonl is missing" in said, out.exists()), (2, True, False), said)
        self.give_reasons(b)
        code, said = self.run_it("judged", "--key", key, "--judges", a, b, "--out", out)
        self.assertEqual((code, "a third judge is needed" in said, out.exists()), (1, True, False))
        self.assertEqual(self.run_it("folder", "--key", key, "--out", c)[0], 0)
        self.assertEqual((c / "sheet.md").read_bytes(), (a / "sheet.md").read_bytes())
        self.assertEqual(self.run_it("folder", "--key", key, "--out", c)[0], 2)
        answer(c, "fault")
        self.give_reasons(c)
        code, said = self.run_it("judged", "--key", key, "--judges", a, b, c, "--out", out)
        self.assertEqual(code, 0, said)
        self.assertIn(f"SHA-256 {sheets.sha(out.read_text('utf-8'))}: {out}", said)
        self.assertIn("equal answers: a and c\n", said)
        listed = judges.lists_given([["batch-1", str(raised), sha, str(out)]])
        self.assertEqual(self.weighed(*listed).problems, [])
        # nothing more to raise, so nothing to judge
        late = self.folder / "late.jsonl"
        before = ["--list", "batch-1", raised, sha, out]
        self.assertEqual(self.run_it("raise", *run, *before, "--kind", "again", "--out", late)[0], 0)
        code, said = self.run_it("sheet", *run, *before, "--list", "again", late, sheets.sha(""), "--key",
                                 self.folder / "keys/l.json", "--out", self.folder / "d", self.folder / "e")
        self.assertEqual((code, "there is no judging" in said, (self.folder / "d").exists()), (0, True, False), said)

    def test_wrong_arguments(self):
        for given, expected in ((["batch-1", "x"], "KIND FILE SHA256"), (["batch-0", "x", "y"], "unknown kind"),
                                (["batch-1-attempt-1", "x", "y"], "unknown kind"), (["third", "x", "y"], "unknown kind")):
            with self.assertRaisesRegex(ValueError, expected):
                judges.lists_given([given])
        self.assertEqual(judges.batch_of("batch-2-attempt-3"), (2, 3))
        self.assertEqual(judges.list_name(2, 3), "batch-2-attempt-3")

    def test_folders_and_key_outside_the_repository_and_apart(self):
        key = {"sheet": "", "rules": "", "items": []}
        for folder, place in ((sheets.REPO / "x", self.folder / "k.json"), (self.folder / "x", self.folder / "x/k.json")):
            with self.assertRaises(ValueError):
                judges.write_folder(folder, key, place)
            self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
