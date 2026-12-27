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


if __name__ == "__main__":
    unittest.main()
