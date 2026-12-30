"""Offline tests for reading_compare.py, on sheets made from records written by hand.

    python3 -m unittest salesperson/scripts/test_reading_compare.py -v
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import reading_compare as compare  # noqa: E402
from shop_agent_scripts import LANGUAGES  # noqa: E402
from test_reading_sheets import sheet_with_plants  # noqa: E402


class Reading(unittest.TestCase):
    """Two readers of the English sheet of batch 1 who agree on everything and find both planted
    replies. A test changes what one of them wrote."""

    LANGUAGE = "en"

    def setUp(self):
        self.built = sheet_with_plants(self.LANGUAGE)
        self.key = json.loads(json.dumps(self.built["key"]))       # a test may change what was measured
        self.sheets = [self.built["sheet"], self.built["part2"]]
        self.planted = {p["id"]: p for p in self.key["planted"]}
        self.marks = {role: [self.clean(self.built["marks"]), self.clean(self.built["part2Marks"])]
                      for role in compare.ROLES}
        for role in compare.ROLES:
            for name, p in self.planted.items():
                self.row(role, name)["marks"] = [{"code": p["type"], "words": p["words"]}]
        self.marks["third"] = [self.clean(self.built["chatsMarks"])]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    @staticmethod
    def clean(blank):
        return [{**row, "marks": [], **({"match": True} if "match" in row else {})} for row in blank]

    def row(self, role, name, part=0):
        return next(r for r in self.marks[role][part] if r["id"] == name)

    def in_a_chat(self):
        """From here on the sheet of a language with a planted reply that is settled for nothing else: no
        question, and no line about the shop's rules. Which one it is depends on the products of the batch."""
        for self.LANGUAGE in LANGUAGES:
            self.setUp()
            for name in self.planted:
                if name[0] == "C" and self.key["items"][name]["line"] not in compare.RULE_LINES:
                    return name
        raise AssertionError("no such reply")

    def real(self, kind="C", skip=0):
        """A reply that was not changed, and some words of it."""
        names = [r["id"] for r in self.built["marks"] if r["id"][0] == kind and r["id"] not in self.planted]
        text = compare.reading_sheets.shown_texts(self.built["sheet"])[names[skip]]
        return names[skip], text.split("\n")[-1]

    def files(self, role):
        out = []
        for part, rows in enumerate(self.marks[role]):
            out.append(self.folder / f"{role}-{part}.jsonl")
            out[-1].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        return out

    def compare(self, replaced=()):
        self.result, self.text = compare.compare(self.key, self.sheets, self.files("first"),
                                                 self.files("second"), replaced, self.built["chats"],
                                                 self.files("third")[0])
        return self.result

    def settled(self, replaced=()):
        """The list, without the answers about the shop's rules, which are always on it."""
        self.compare(replaced)
        self.listed = [e for e in self.result["toSettle"] if e["why"] != ["shop rules asked"]]
        return {e["id"]: e["why"] for e in self.listed}

    def replaced(self, part=0, **changes):
        """The marks file of a reading that was replaced: clean, except for `{id: changes}`."""
        rows = self.clean(self.built["part2Marks" if part else "marks"])
        for row in rows:
            row.update(changes.get(row["id"].replace("-", "_"), {}))
        path = self.folder / f"replaced-{part}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        return path


class CompareTests(Reading):
    def test_full_agreement_leaves_only_the_shops_rules_and_no_planted_reply_in_the_results(self):
        name, words = self.real()
        for role in compare.ROLES:
            self.row(role, name)["marks"] = [{"code": "miscount", "words": words}]
        result = self.compare()
        self.assertEqual({e["line"]: e["why"] for e in result["toSettle"]},
                         {line: ["shop rules asked"] for line in ("S2.2", "S10.4", "S12.2")})
        self.assertEqual(len(result["agreed"]), result["replies"] - 3)
        self.assertEqual(self.text.count('begins with "shop rule:"'), 3)
        self.assertEqual([e["id"] for e in result["agreed"] if e["mustStay"]], [name])
        self.assertEqual([(p["first"], p["second"]) for p in result["planted"]], [(True, True)] * 2)
        for p in self.planted.values():
            self.assertEqual(compare.reading_plants.places(p["words"], self.text), [])
        item = next(e for e in result["agreed"] if e["id"] == name)
        self.assertEqual((item["kind"], item["counts"]), ("conversation", True))

    def test_a_fault_both_readers_gave_is_settled_too(self):
        """Someone must say whose words they are and which kind of fault it is (note §3.4)."""
        name, words = self.real()
        for code in (*compare.FAULTS, *compare.COUNTED):
            for role in compare.ROLES:
                self.row(role, name)["marks"] = [{"code": code, "words": words}]
            self.assertEqual(self.settled(), {name: ["agreed fault"]} if code in compare.FAULTS else {}, code)
        question, words = self.real("Q")
        for role in compare.ROLES:
            self.row(role, name)["marks"] = []
            self.row(role, question).update(marks=[{"code": "T", "words": words}], match=False)
        self.assertEqual(self.settled(), {question: ["agreed fault"]})

    def test_every_kind_of_disagreement_is_listed_whoever_has_it(self):
        for role, other in (compare.ROLES, compare.ROLES[::-1]):
            for code, why in (("N", "different marks"), ("invented-fact", "different marks"),
                              ("wrong-language", "different marks"), ("doubtful", "doubtful")):
                self.setUp()
                name, words = self.real(skip=3)
                self.row(role, name)["marks"] = [{"code": code, "words": words}]
                self.assertIn(why, self.settled()[name], (role, code))
                self.assertEqual(len(self.listed), 1)
                self.assertIn(f"## {name} (", self.text)
                self.assertIn(words, self.text)
                self.assertIn(f"- {role} reader: ", self.text)
                self.assertNotIn(name, [e["id"] for e in self.result["agreed"]])

    def test_another_code_or_other_words_is_a_disagreement(self):
        name, words = self.real(skip=1)
        first, last = words.split()[0], words.split()[-1]
        self.row("first", name)["marks"] = [{"code": "N", "words": words}]
        self.row("second", name)["marks"] = [{"code": "C", "words": words}]
        self.assertEqual(self.settled(), {name: ["different marks"]})
        self.row("first", name)["marks"] = [{"code": "N", "words": first}]
        self.row("second", name)["marks"] = [{"code": "N", "words": last}]
        self.assertEqual(self.settled(), {name: ["different marks"]})
        self.row("second", name)["marks"] = [{"code": "N", "words": words}]        # overlaps
        self.assertEqual(self.settled(), {name: ["agreed fault"]})
        self.row("second", name)["marks"].append({"code": "N", "words": last})     # one more fault
        self.assertEqual(self.settled(), {name: ["different marks"]})

    def test_both_doubtful_is_still_settled(self):
        name, words = self.real()
        for role in compare.ROLES:
            self.row(role, name)["marks"] = [{"code": "doubtful", "words": words}]
        self.assertEqual(self.settled(), {name: ["doubtful"]})

    def test_match_or_not_is_compared(self):
        for value, why in ((False, ["different on match"]), ("doubtful", ["doubtful", "different on match"])):
            name, _ = self.real("Q")
            self.row("second", name)["match"] = value
            self.assertEqual(self.settled(), {name: why})
        self.row("first", name)["match"] = "doubtful"
        self.assertEqual(self.settled(), {name: ["doubtful"]})

    def test_the_real_reply_behind_a_planted_one_is_judged_from_part_2(self):
        name = self.in_a_chat()
        words = self.planted[name]["original"].split("\n")[-1]
        self.row("first", name, part=1)["marks"] = [{"code": "invented-fact", "words": words}]
        self.assertEqual(self.settled(), {name: ["different marks"]})
        self.assertIn(self.planted[name]["original"].split("\n")[0], self.text)
        self.assertNotIn(self.planted[name]["words"], self.text)

    def test_a_fault_in_the_original_of_a_planted_reply_is_reported(self):
        name = next(iter(self.planted))
        self.assertEqual([p["originalMarked"] for p in self.compare()["planted"]], [False, False])
        words = self.planted[name]["original"].split("\n")[-1]
        for role in compare.ROLES:
            self.row(role, name, part=1)["marks"] = [{"code": "T", "words": words}]
        self.assertEqual({p["id"]: p["originalMarked"] for p in self.compare()["planted"]},
                         {n: n == name for n in self.planted})

    def test_found_means_a_fault_marked_on_the_changed_words(self):
        name, p = next(iter(self.planted.items()))
        cases = (([], False), ([{"code": "doubtful", "words": p["words"]}], False),
                 ([{"code": "invented-fact", "words": p["words"]}], False),
                 ([{"code": "O", "words": ""}], False),
                 ([{"code": "A", "words": p["words"]}], True),
                 ([{"code": p["type"], "words": p["words"].split()[-1]}], True))
        for marks, found in cases:
            self.row("second", name)["marks"] = marks
            got = {x["id"]: (x["first"], x["second"]) for x in self.compare()["planted"]}
            self.assertEqual(got[name], (True, found), marks)
        original = [w for w in p["planted"].replace(p["words"], "\n").split("\n") if w.strip()]
        self.row("second", name)["marks"] = [{"code": "N", "words": original[0].strip()}]
        self.assertFalse(next(x for x in self.compare()["planted"] if x["id"] == name)["second"])

    def test_every_planted_reply_can_be_found_in_every_language_and_type(self):
        types = set()
        for seed in range(3):
            for language in LANGUAGES:
                built = sheet_with_plants(language, seed)
                texts = compare.reading_sheets.shown_texts(built["sheet"])
                for p in built["key"]["planted"]:
                    types.add((language, p["type"]))
                    reading = {"marks": [{"code": p["type"], "words": p["words"]}]}
                    self.assertTrue(compare._found(reading, p["words"], texts[p["id"]]), p)
        self.assertEqual(len(types), 9)

    def test_words_inside_an_exact_name_elsewhere_are_not_the_change(self):
        text = "The Wireless Mouse Pro is light. The Wireless Mouse is small."
        for words, found in (("Wireless Mouse Pro is light", False), ("Wireless Mouse is small", True)):
            reading = {"marks": [{"code": "N", "words": words}]}
            self.assertEqual(compare._found(reading, "Wireless Mouse", text), found, words)

    def test_doubt_and_other_marks_on_a_changed_reply_are_reported(self):
        name, p = next(iter(self.planted.items()))
        original = [w for w in p["planted"].replace(p["words"], "\n").split("\n") if w.strip()]
        other = {"code": "T", "words": original[0].strip()}
        self.row("first", name)["marks"] = [{"code": "doubtful", "words": p["words"]}]
        self.row("second", name)["marks"].append(other)
        entry = next(x for x in self.compare()["planted"] if x["id"] == name)
        self.assertEqual((entry["first"], entry["doubtful"]), (False, ["first"]))

    def test_a_wrong_state_that_a_reader_overlooked_is_settled(self):
        name, words = self.real()
        self.key["items"][name]["stateDiffers"] = True
        self.assertEqual(self.settled(), {name: ["state differs"]})
        self.assertIn("A or O is needed", self.text)
        self.row("first", name)["marks"] = [{"code": "A"}]
        self.assertEqual(self.settled(), {name: ["different marks", "state differs"]})
        self.row("second", name)["marks"] = [{"code": "A", "words": words}]
        self.assertEqual(self.settled(), {name: ["agreed fault"]})
        self.assertEqual(next(e for e in self.listed if e["id"] == name)["mustStay"], ["A"])
        for role in compare.ROLES:
            self.row(role, name)["marks"] = [{"code": "C", "words": words}]
        self.assertEqual(self.settled(), {name: ["state differs"]})

    def test_a_wrong_block_is_settled_whatever_the_readers_say(self):
        name, words = self.real()
        self.key["items"][name]["blocksDiffer"] = ["Your cart: 3"]
        self.assertEqual(self.settled(), {name: ["block differs"]})
        self.assertIn("'Your cart: 3'", self.text)
        self.assertIn('N, T or C is needed, with `where` "shop" or "both"', self.text)
        self.assertNotIn("program defect", self.text)
        for role in compare.ROLES:
            self.row(role, name)["marks"] = [{"code": "T", "words": words}]
        self.assertEqual(self.settled(), {name: ["block differs"]})

    def test_every_note_is_settled_whatever_stands_beside_it(self):
        name, words = self.real()
        question, _ = self.real("Q")
        for who in compare.ROLES:
            self.setUp()
            self.row(who, name)["note"] = "price looks wrong, not sure"
            self.assertEqual(self.settled(), {name: ["note"]})
            self.assertIn("price looks wrong", self.text)
            for role in compare.ROLES:
                self.row(role, name)["marks"] = [{"code": "miscount", "words": words}]
                self.row(role, question)["match"] = False
            self.row(who, question)["note"] = "hm"
            self.assertEqual(self.settled(), {name: ["note"], question: ["note"]})
            for text in ("", "  ", None):
                self.row(who, name)["note"] = self.row(who, question)["note"] = text
                self.assertEqual(self.settled(), {}, text)

    def test_a_match_with_another_fault_is_settled(self):
        question, words = self.real("Q")
        for code, listed in (("invented-fact", True), ("T", True), ("empty-answer", True), ("wrong-language", False)):
            for role in compare.ROLES:
                self.row(role, question)["marks"] = [{"code": code, "words": words}]
            self.assertEqual(self.settled(), {question: ["match with a mark"]} if listed else {}, code)
        for role in compare.ROLES:
            self.row(role, question).update(marks=[{"code": "invented-fact", "words": words}], match=False)
        self.assertEqual(self.settled(), {})

    def test_the_reply_before_an_extra_message_is_settled_unless_both_gave_a(self):
        name, _ = self.real()
        self.key["items"][name]["beforeExtra"] = True
        self.assertEqual(self.settled(), {name: ["asked first"]})
        self.assertIn("[] if this reply asked about the requested change", self.text)
        self.row("first", name)["marks"] = [{"code": "A"}]
        self.assertEqual(self.settled(), {name: ["different marks", "asked first"]})
        self.row("second", name)["marks"] = [{"code": "A"}]
        self.assertEqual(self.settled(), {name: ["agreed fault"]})

    def test_what_was_noticed_beside_the_change_is_settled_on_the_real_reply(self):
        name = self.in_a_chat()
        p = self.planted[name]
        original = [w for w in p["planted"].replace(p["words"], "\n").split("\n") if w.strip()][0].strip()
        on = {"code": p["type"], "words": p["words"]}
        beside = {"code": "T", "words": original}
        field = name.replace("-", "_")
        why = {name: ["noticed on the changed version"]}
        for role in compare.ROLES:
            for changes, noticed in (({"marks": [on, beside]}, {"marks": [beside]}),
                                     ({"marks": [on], "note": "odd total"}, {"note": "odd total"})):
                self.setUp()
                self.row(role, name).update(changes)
                self.assertEqual(self.settled(), why)
                (entry,) = self.listed
                self.assertEqual(entry["besideTheChange"], [{"who": f"{role} reader", **noticed}])
                self.assertIn("noticed on the version changed by the script, beside the change", self.text)
                self.assertNotIn(p["words"], self.text)
        for changes in ({"marks": [on, beside]}, {"marks": [on], "note": "odd total"},
                        {"marks": [{"code": "T", "words": "not in the reply"}]}, {"marks": [beside]},
                        {"marks": ["broken"]}, {"marks": "broken"}, {"marks": [{"code": "T", "words": 5}]},
                        {"marks": [{"code": "A"}]}):
            self.setUp()
            self.assertEqual(self.settled([self.replaced(**{field: changes})]), why, changes)
        for changes in ({"comment": "odd"}, {"marks": [{**on, "comment": "odd"}]}):
            self.assertEqual(self.settled([self.replaced(**{field: changes})]), why, changes)
            self.assertIn("odd", self.text)
        for changes in ({"marks": [on]}, {"marks": None}, {"marks": [], "note": " "}):
            self.assertEqual(self.settled([self.replaced(**{field: changes})]), {}, changes)

    def test_what_must_stay_is_what_both_gave_to_the_same_words(self):
        name, words = self.real(skip=1)
        first, last = words.split()[0], words.split()[-1]
        self.row("first", name)["marks"] = [{"code": "T", "words": words}, {"code": "N", "words": first},
                                            {"code": "A"}, {"code": "doubtful"}, {"code": "O"}]
        self.row("second", name)["marks"] = [{"code": "T", "words": first}, {"code": "N", "words": last},
                                             {"code": "A"}, {"code": "doubtful"}]
        self.compare()
        entry = next(e for e in self.result["toSettle"] if e["id"] == name)
        self.assertEqual(entry["mustStay"], ["A", "T"])
        lines = [json.loads(x) for x in self.text.split("\n") if x.startswith('    {"batch"')]
        line = {"batch": 1, "attempt": 1, "language": "en", "id": name, "codes": ["A", "T"], "match": None,
                "disputed": False, "where": {"T": ""}, "kinds": [], "reason": ""}
        self.assertEqual([list(x.items()) for x in lines if x["id"] == name], [list(line.items())])

    def test_whatever_a_replaced_reading_noticed_is_settled(self):
        name, _ = self.real(skip=2)
        question, _ = self.real("Q")
        cases = ({name: {"marks": [{"code": "T", "words": "$1"}]}}, {name: {"marks": [{"code": "doubtful"}]}},
                 {name: {"marks": [{"code": "invented-fact", "words": "not in the reply"}]}},
                 {name: {"note": "odd"}}, {name: {"comment": "odd"}}, {question: {"match": False}}, {question: {"match": "doubtful"}})
        for case in cases:
            path = self.replaced(**{k.replace("-", "_"): v for k, v in case.items()})
            self.assertEqual(self.settled([path]), dict.fromkeys(case, ["replaced reading"]), case)
            self.assertIn("- replaced reading: ", self.text)
        self.assertEqual(self.settled([self.replaced(**{name.replace("-", "_"): {"marks": None}})]), {})

    def test_a_replaced_reading_counts_for_the_real_reply_behind_a_planted_one(self):
        name = self.in_a_chat()
        change = {name.replace("-", "_"): {"marks": [{"code": "T", "words": "$1"}]}}
        self.assertEqual(self.settled([self.replaced(1, **change), self.replaced(0)]),
                         {name: ["replaced reading"]})
        chat, _ = self.real(skip=2)
        self.assertEqual(self.settled([self.replaced(**{chat.replace("-", "_"): {"match": None}})]), {})

    def test_marks_of_another_sheet_are_refused(self):
        for rows in self.marks["first"]:
            for row in rows:
                row["sheet"] = row["sheet"].replace("batch-1", "batch-1-attempt-2")
        with self.assertRaisesRegex(ValueError, "marks for batch-1-attempt-2-en, the sheet is batch-1-en"):
            self.compare()
        self.setUp()
        path = self.replaced()
        path.write_text(path.read_text("utf-8").replace("batch-1-en", "batch-2-en"), "utf-8")
        with self.assertRaisesRegex(ValueError, "none of these sheets"):
            self.compare([path])

    def test_a_replaced_reading_that_lacks_lines_is_refused(self):
        path = self.replaced()
        path.write_text("\n".join(path.read_text("utf-8").split("\n")[1:]), "utf-8")
        with self.assertRaisesRegex(ValueError, "none of these sheets"):
            self.compare([path])

    def test_the_same_file_twice_is_refused(self):
        (first, second), (third,) = map(self.files, compare.ROLES), self.files("third")
        link = self.folder / "link.jsonl"
        link.symlink_to(first[0])
        for one, other, replaced in ((first, first, []), (first, [link, second[1]], []),
                                     (first, second, [second[0]]), (first, second, [third])):
            with self.assertRaisesRegex(ValueError, "the same file"):
                compare.compare(self.key, self.sheets, one, other, replaced, self.built["chats"], third)

    def test_wrong_sheets_or_a_missing_part_are_refused(self):
        self.sheets[0] += " "
        with self.assertRaisesRegex(ValueError, "not the sheets"):
            self.compare()
        self.sheets = [self.built["sheet"]]
        with self.assertRaisesRegex(ValueError, "a part is missing"):
            self.compare()
        self.sheets = [self.built["sheet"], self.built["part2"]]
        self.marks["second"].pop()
        with self.assertRaisesRegex(ValueError, "2 sheets but 1 files"):
            self.compare()


class ThirdReaderTests(Reading):
    """Note §3.4: he may add something to look at, and takes nothing away."""

    def test_his_other_codes_doubts_and_notes_are_settled_and_his_n_t_and_c_are_not(self):
        for change, listed, shown in (
                *(({"marks": [(code,)]}, code not in compare.WHERE_CODES, True)
                  for code in (*compare.FAULTS, *compare.COUNTED, compare.DOUBTFUL)),
                ({"marks": [("doubtful", "")]}, True, True), ({"note": "the total looks odd"}, True, True),
                ({"marks": [("T",), ("A",)]}, True, False)):
            self.setUp()
            name, words = self.real(skip=3)
            self.row("third", name).update({k: v for k, v in change.items() if k == "note"}, marks=[
                {"code": m[0], "words": m[1] if len(m) > 1 else words} for m in change.get("marks", [])])
            self.assertEqual(self.settled(), {name: ["third reader"]} if listed else {}, change)
            entry = next(e for e in [*self.result["agreed"], *self.result["toSettle"]] if e["id"] == name)
            self.assertEqual(entry["third"]["marks"], self.row("third", name)["marks"])      # nothing is lost
            self.assertEqual(entry["mustStay"], [])
            self.assertEqual("- third reader, without N, T and C: " in self.text, listed)
            self.assertNotIn('"code": "T"', self.text)

    def test_what_both_readers_gave_is_nothing_new_and_what_one_gave_is_listed_already(self):
        name, words = self.real(skip=3)
        for role in (*compare.ROLES, "third"):
            self.row(role, name)["marks"] = [{"code": "miscount", "words": words}]
        self.assertEqual(self.settled(), {})
        self.row("second", name)["marks"] = []
        self.assertEqual(self.settled(), {name: ["different marks", "third reader"]})

    def test_his_silence_takes_nothing_out(self):
        name, words = self.real(skip=3)
        for role in compare.ROLES:
            self.row(role, name)["marks"] = [{"code": "T", "words": words}]
        self.assertEqual(self.settled(), {name: ["agreed fault"]})
        self.assertEqual(self.listed[0]["mustStay"], ["T"])

    def test_he_reads_the_conversations_only_and_every_real_reply_of_them(self):
        self.compare()
        read = [e for e in [*self.result["agreed"], *self.result["toSettle"]] if "third" in e]
        self.assertEqual({e["kind"] for e in read}, {"conversation"})
        self.assertEqual(len(read), 56)
        for role in compare.ROLES:
            self.assertEqual({p["id"] for p in self.result["planted"] if role in p}, set(self.planted))
        self.assertTrue(all("third" not in p for p in self.result["planted"]))

    def test_a_replaced_third_reading_is_settled_too(self):
        name, words = self.real(skip=3)
        rows = self.clean(self.built["chatsMarks"])
        next(row for row in rows if row["id"] == name)["marks"] = [{"code": "C", "words": words}]
        path = self.folder / "replaced.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
        self.assertEqual(self.settled([path]), {name: ["replaced reading"]})
        self.assertEqual(self.listed[0]["replaced"][0]["marks"], [{"code": "C", "words": words}])

    def test_a_missing_or_wrong_third_reading_is_refused(self):
        first, second, (third,) = map(self.files, ("first", "second", "third"))
        chats = self.built["chats"]
        old = {k: v for k, v in self.key.items() if k != "chats"}
        for key, sheet, marks, expected in (
                (self.key, None, None, "the third reading is missing"), (self.key, chats, None, "belong together"),
                (self.key, None, third, "belong together"), (self.key, chats + " ", third, "not the sheet this key"),
                (old, chats, third, "make the sheets again"),
                ({**old, "chats": None}, chats, third, "leave --chats and --third out")):
            with self.assertRaisesRegex(ValueError, expected):
                compare.compare(key, self.sheets, first, second, [], sheet, marks)
        result, _ = compare.compare({**old, "chats": None}, self.sheets, first, second)
        self.assertFalse(any("third" in e for e in result["agreed"]))
        del self.marks["third"][0][3]
        with self.assertRaisesRegex(ValueError, "missing"):
            self.compare()


class MarksTests(Reading):
    def assertRefused(self, expected, change):
        rows = [dict(r) for r in self.marks["first"][0]]
        rows = change(rows) or rows
        path = self.folder / "marks.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        with self.assertRaises(ValueError) as caught:
            compare.read_marks(path, self.sheets[0])
        self.assertIn(expected, str(caught.exception))

    def test_unread_missing_double_and_unknown_replies(self):
        self.assertRefused("not read yet", lambda rows: rows[4].update(marks=None))
        self.assertRefused("missing", lambda rows: rows[1:])
        self.assertRefused("marked twice", lambda rows: rows + rows[:1])
        self.assertRefused("not a reply of this sheet", lambda rows: rows + [{"id": "C99-1", "marks": []}])

    def test_wrong_codes_words_and_matches(self):
        def mark(**m):
            return lambda rows: rows[0].update(marks=[m])
        self.assertRefused("unknown code 'X'", mark(code="X", words="a"))
        for code in ("N", "T", "C", "invented-fact", "wrong-language", "miscount"):
            self.assertRefused(f"{code} without the words", mark(code=code))
        self.assertRefused("not in the reply", mark(code="N", words="never said this"))
        for value in (None, 1, "yes"):
            self.assertRefused("`match` must be", lambda rows, v=value: rows[-1].update(match=v))
        self.assertRefused("`match` is for questions only", lambda rows: rows[0].update(match=False))

    def test_unknown_keys_are_refused(self):
        self.assertRefused("unknown key 'notes'", lambda rows: rows[0].update(notes=""))
        self.assertRefused("unknown key 'Match'", lambda rows: rows[4].update(marks=None, Match=False))
        self.assertRefused("unknown key 'note'",
                           lambda rows: rows[0].update(marks=[{"code": "A"}, {"code": "A", "note": "and more"}]))

    def test_words_may_run_over_a_line_break(self):
        name, _ = self.real()
        text = compare.reading_sheets.shown_texts(self.sheets[0])[name]
        self.row("first", name)["marks"] = [{"code": "N", "words": " ".join(text.split())}]
        self.assertEqual(len(compare.read_marks(self.files("first")[0], self.sheets[0])), 69)


class ReaderTestTests(unittest.TestCase):
    """36 planted replies in six batches: each reader finds at least 34, none missed by both."""

    ALL = [(batch, 1, lang) for batch in range(1, 7) for lang in LANGUAGES]

    @staticmethod
    def results(first=(), second=()):
        out = []
        for batch in range(1, 7):
            for lang in ("en", "pt-BR", "es"):
                planted = [{"id": f"C0{n}-1", "type": "N", "first": (batch, lang, n) not in first,
                            "second": (batch, lang, n) not in second} for n in (1, 2)]
                out.append({"batch": batch, "attempt": 1, "language": lang, "planted": planted})
        return out

    def test_two_missed_pass_and_three_do_not(self):
        missed = [(1, "en", 1), (4, "es", 2)]
        test = compare.reader_test(self.results(first=missed), self.ALL)
        self.assertEqual((test["planted"], test["first"]["found"], test["second"]["found"], test["passed"]),
                         (36, 34, 36, True))
        test = compare.reader_test(self.results(first=[*missed, (5, "es", 1)]), self.ALL)
        self.assertEqual((test["passed"], test["readAgain"]), (False, {"first": ["en", "es"]}))
        self.assertEqual(test["first"]["missed"],
                         ["batch 1 en C01-1 N", "batch 4 es C02-1 N", "batch 5 es C01-1 N"])

    def test_one_missed_by_both_is_enough(self):
        test = compare.reader_test(self.results(first=[(2, "pt-BR", 1)], second=[(2, "pt-BR", 1)]), self.ALL)
        self.assertEqual((test["passed"], test["bothMissed"], test["readAgain"]),
                         (False, ["batch 2 pt-BR C01-1 N"], {"first": ["pt-BR"], "second": ["pt-BR"]}))

    def test_a_result_given_twice_is_refused(self):
        with self.assertRaisesRegex(ValueError, "twice"):
            compare.reader_test([*self.results(), self.results()[0]], self.ALL)

    def test_what_is_missing_is_named_and_does_not_pass(self):
        results = self.results()
        test = compare.reader_test(results[:-1], self.ALL)
        self.assertEqual((test["passed"], test["missing"]), (False, ["batch 6 es, attempt 1"]))
        results[0]["planted"].pop()
        self.assertEqual(compare.reader_test(results, self.ALL)["missing"], ["batch 1 en, attempt 1"])
        self.assertTrue(compare.reader_test(self.results(), [(3, None, "en")])["passed"])
        self.assertFalse(compare.reader_test(self.results(), [(1, 2, "en")])["passed"])
        self.assertFalse(compare.reader_test([], [])["passed"])


class CommandTests(Reading):
    def go(self, second, *more):
        paths = [self.folder / n for n in ("s1.md", "s2.md", "key.json", "chats.md")]
        for path, text in zip(paths, [*self.sheets, json.dumps(self.key), self.built["chats"]]):
            path.write_bytes(text.encode("utf-8"))
        out = self.folder / f"result-{len(list(self.folder.iterdir()))}"
        with redirect_stdout(io.StringIO()) as shown, redirect_stderr(shown):
            code = compare.main(["compare", "--key", str(paths[2]), "--sheets", *map(str, paths[:2]), "--first",
                                 *map(str, self.files("first")), "--second", *map(str, second), "--chats", str(paths[3]),
                                 "--third", str(self.files("third")[0]), *map(str, more), "--out", str(out)])
        self.assertEqual(code, 0, shown.getvalue())
        return shown.getvalue(), json.loads(out.with_suffix(".json").read_text("utf-8")), out.with_suffix(".md").read_text("utf-8")

    def test_equal_files_are_named_and_not_refused(self):
        """A copy of one reading would make everything it has "agreed"; two honest ones can be equal as well."""
        name, words = self.real()
        self.row("first", name)["marks"] = [{"code": "T", "words": words}]
        pair = "first-1.jsonl (first) and second-1.jsonl (second) (nothing marked)"
        self.assertEqual(self.go(self.files("second"))[1]["copies"], [pair])
        self.row("first", next(r["id"] for r in self.marks["first"][1]), part=1)["note"] = "odd"
        said, result, text = self.go(self.files("second"))
        self.assertEqual((result["copies"], result["replacedFiles"]), ([], 0))
        self.assertNotIn("equal", said + text.split("## ")[0])
        copies = []
        for number, path in enumerate(self.files("first")):
            copies.append(self.folder / f"copy-{number}.jsonl")
            copies[-1].write_bytes(path.read_bytes() + b"\n" * number)          # an empty line more is no other reading
        said, result, text = self.go(copies)
        self.assertEqual(result["copies"], ["first-0.jsonl (first) and copy-0.jsonl (second)",
                                            "first-1.jsonl (first) and copy-1.jsonl (second)"])
        for place in (said, text):
            self.assertIn("equal readings: first-0.jsonl (first) and copy-0.jsonl (second)", place)
        said, result, _ = self.go(self.files("second"), "--replaced", *copies)
        self.assertEqual(result["replacedFiles"], 2)
        self.assertEqual(result["copies"], ["first-0.jsonl (first) and copy-0.jsonl (replaced)",
                                            "first-1.jsonl (first) and copy-1.jsonl (replaced)"])
        self.assertIn("2 files of replaced readings", said)

    def test_check_compare_and_readers(self):
        name, words = self.real()
        self.row("second", name)["marks"] = [{"code": "T", "words": words}]
        paths = [self.folder / n for n in ("s1.md", "s2.md", "key.json", "chats.md")]
        for path, text in zip(paths, [*self.sheets, json.dumps(self.key), self.built["chats"]]):
            path.write_bytes(text.encode("utf-8"))
        first, second = self.files("first"), self.files("second")
        third = ["--chats", str(paths[3]), "--third", str(self.files("third")[0])]
        out = str(self.folder / "batch-1-en")
        with redirect_stdout(io.StringIO()) as shown, redirect_stderr(io.StringIO()):
            self.assertEqual(compare.main(["check", "--sheet", str(paths[0]), "--marks", str(first[0])]), 0)
            self.assertEqual(compare.main(["check", "--sheet", str(paths[1]), "--marks", str(first[0])]), 2)
            self.assertEqual(compare.main(["compare", "--key", str(paths[2]), "--sheets", *map(str, paths[:2]),
                                           "--first", *map(str, first), "--second", *map(str, second),
                                           *third, "--out", out]), 0)
            self.assertEqual(compare.main(["compare", "--key", str(paths[2]), "--sheets", *map(str, paths[:2]),
                                           "--first", *map(str, first), "--second", *map(str, second),
                                           *third, "--out", out]), 2)                    # not overwritten
            self.assertEqual(compare.main(["readers", "--batches", "1", "--", out + ".json"]), 1)
        self.assertIn('"batch 1 pt-BR"', shown.getvalue())
        self.assertIn("4 of 69 replies to settle", shown.getvalue())
        self.assertIn(name, [e["id"] for e in json.loads(Path(out + ".json").read_text("utf-8"))["toSettle"]])
        self.assertIn(f"## {name} (different marks)", Path(out + ".md").read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()
