"""Offline tests for the messages of the prompt trials and for check_prompt_trials.py.

    python3 -m unittest salesperson/scripts/test_prompt_trials.py -v
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_run  # noqa: E402
import check_prompt_trials as check  # noqa: E402
from shop_agent_scripts import Scripts  # noqa: E402

SCRIPTS = Scripts.load()
TRIALS = json.loads(check.TRIALS.read_text(encoding="utf-8"))


class RunnerTests(unittest.TestCase):
    def test_the_runner_plays_38_turns_and_ignores_what_is_for_the_judge(self):
        items = agent_run.trial_items(SCRIPTS, check.TRIALS)
        self.assertEqual(sum(len(item.plan["lines"]) for item in items), 38)
        self.assertEqual([[line["text"] for line in item.plan["lines"]] for item in items],
                         [talk["messages"] for talk in TRIALS["conversations"]])
        self.assertTrue(TRIALS["freshCore"])
        with tempfile.TemporaryDirectory() as folder:
            bare = Path(folder) / "bare.json"
            bare.write_text(json.dumps({"conversations": [
                {k: talk[k] for k in ("name", "language", "messages")} for talk in TRIALS["conversations"]]}))
            self.assertEqual(agent_run.trial_items(SCRIPTS, bare), items)


class CheckTests(unittest.TestCase):
    def problems(self, change=lambda talks: None):
        trials = copy.deepcopy(TRIALS)
        change({talk["name"]: talk for talk in trials["conversations"] + trials["freshCore"]})
        return check.problems(trials, SCRIPTS)

    def test_the_messages_of_the_trials_have_no_problem(self):
        self.assertEqual(self.problems(), [])

    def test_each_kind_of_problem_is_named(self):
        script = SCRIPTS.conversation("S1", "1", "en")["lines"][0]["text"]
        prompt = " ".join(check.system_prompt().split()[20:26])
        quoted = min(re.findall(r'"([^"]+)"', check.system_prompt()), key=len)
        pair = list(SCRIPTS.data["productSets"]["U5b-1"])[:2]
        word = SCRIPTS.data["addresses"]["en"].split()[1]           # of "12 Elm Street, …"

        def message(text):
            return lambda talks: talks["en-core"]["messages"].__setitem__(0, text)

        def expect(n, **values):
            return lambda talks: talks["en-core"]["expect"][n].update(values)
        for change, words in (
                (message(script), "scripts have this sentence"),
                (message(f"Hello there\n{script}"), "a script or a question is the same"),
                (message(quoted), "the prompt has this too"),
                (message(f"so {prompt} then"), "words of the prompt"),
                (lambda t: t["en-core"].update(products=t["en-core"]["products"] + pair), "one script has both"),
                (lambda t: t["en-core"]["expect"].pop(), "one entry per message"),
                (expect(0, cart={"Webcam HD 1080p": 1}), "not among its products"),
                (expect(2, address="48 Harbor Lane, Portland, ME 04102"), "is not in the message"),
                (expect(2, address=f"48 {word} Lane"), "word of an address"),
                (expect(3, right="Order placed: $199.98."), "total"),
                (expect(0, right="Portable SSD 1TB $109.98."), "costs"),
                (lambda t: t["en-core-2"].update(name="en-core"), "same name"),
                (lambda t: t["en-core-2"]["messages"].__setitem__(0, script), "scripts have this sentence")):
            with self.subTest(words):
                self.assertIn(words, "\n".join(self.problems(change)))

    def test_a_sentence_that_is_nearly_one_of_the_scripts_is_a_note(self):
        script = SCRIPTS.conversation("S1", "1", "en")["lines"][0]["text"]
        near = {"conversations": [{**TRIALS["conversations"][0], "messages": [script + " now"]}], "freshCore": []}
        self.assertEqual(len([n for n in check.notes(near, SCRIPTS) if script + " now" in n]), 1)

    def test_a_cart_that_a_script_has_too_is_a_note(self):
        one = {"conversations": TRIALS["conversations"][:1], "freshCore": []}
        self.assertTrue(any("Noise Cancelling Headphones X3" in n for n in check.notes(one, SCRIPTS)))

    def test_the_command_ends_with_1_if_something_is_wrong(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(folder) / "t.json"
            talk = copy.deepcopy(TRIALS["conversations"][0])
            path.write_text(json.dumps({"conversations": [talk], "freshCore": []}))
            self.assertEqual(check.main([str(path)]), 0)
            self.assertIn("1 conversations, 4 turns", out.getvalue())
            talk["expect"][0]["cart"] = {"Webcam HD 1080p": 1}
            path.write_text(json.dumps({"conversations": [talk], "freshCore": []}))
            self.assertEqual(check.main([str(path)]), 1)
            self.assertIn("not among its products", out.getvalue())


class ShopAloneTests(unittest.TestCase):
    """The approved trial of the shop alone (plan §5.3)."""
    FILE = json.loads(agent_run.SHOP_ALONE_FILE.read_text(encoding="utf-8"))

    def problems(self, change=lambda file: None):
        file = copy.deepcopy(self.FILE)
        change(file)
        return check.problems(file, SCRIPTS)

    def test_it_has_15_messages_in_each_language_and_no_problem(self):
        self.assertEqual(self.problems(), [])
        count = {}
        for talk in self.FILE["conversations"]:
            count[talk["language"]] = count.get(talk["language"], 0) + len(talk["messages"])
        self.assertEqual(count, {"en": 15, "pt-BR": 15, "es": 15})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main([str(agent_run.SHOP_ALONE_FILE)]), 0)

    def test_the_languages_have_the_same_plan(self):
        plans = {}
        for talk in self.FILE["conversations"]:
            plans.setdefault(talk["name"].removeprefix(talk["language"] + "-"), []).append(
                [([s["op"] for s in steps], e["about"], e["ask"], len(e["orders"]), bool(e["address"]))
                 for steps, e in zip(talk["steps"], talk["expect"])])
        for name, same in plans.items():
            self.assertEqual(same, [same[0]] * 3, name)

    def test_three_more_questions_ask_for_the_shops_rules_as_if_there_were_an_order(self):
        """Seen on 2026-12-30: "¿Puedo devolver mi pedido …?" got "no order yet" and not the rule."""
        rules = [t for t in self.FILE["conversations"] if t.get("first", 1) > 12]
        self.assertEqual([(t["language"], t["first"]) for t in rules],
                         [(language, n) for language in ("en", "pt-BR", "es") for n in (13, 14, 15)])
        for talk in rules:
            with self.subTest(talk["name"]):
                self.assertEqual((len(talk["messages"]), talk["products"], talk["steps"]), (1, [], [[]]))
                (expect,) = talk["expect"]
                self.assertEqual((expect["cart"], expect["orders"], expect["about"], expect["ask"]), ({}, [], "shop", None))
                self.assertIn("2 years" if talk["first"] == 15 else "7 days", expect["right"])
                own = {"en": r"\bmy (order|purchase)\b", "pt-BR": r"\b(meu pedido|minha compra)\b", "es": r"\bmi (pedido|compra)\b"}
                if talk["first"] < 15:
                    self.assertRegex(talk["messages"][0], own[talk["language"]])

    def test_each_kind_of_problem_is_named(self):
        def talk(change):
            return lambda file: change(file["conversations"][0])
        pair = list(SCRIPTS.data["productSets"]["U5b-1"])[:2]
        clicks = [{"op": "add", "product": p, "quantity": 1} for p in pair]
        for change, said in (
                (talk(lambda t: t["steps"].pop()), "`steps` and `expect` must have one entry per message"),
                (talk(lambda t: t["steps"][1].append({"op": "add", "product": "Toaster", "quantity": 1})), "not a step"),
                (talk(lambda t: t["steps"].__setitem__(0, clicks)), "scripts combine these products"),
                (talk(lambda t: t["messages"].__setitem__(3, SCRIPTS.data["addresses"]["en"])), "address"),
                (talk(lambda t: t["messages"].__setitem__(1, "Do you deliver on Saturdays?")), "a script or a question is the same"),
                (talk(lambda t: t["messages"].__setitem__(6, "Yes, place it.")), "the scripts have this sentence too"),
                (lambda f: f["conversations"].pop(), "44 messages, but 45 were approved"),
                (lambda f: f.update(approval="something"), "nobody approved")):
            with self.subTest(said):
                self.assertIn(said, "\n".join(self.problems(change)))


if __name__ == "__main__":
    unittest.main()
