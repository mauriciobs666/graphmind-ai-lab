"""Offline tests for reading_own_words.py: the sheet and the blank files. What the tally refuses is in
`test_reading_tally.py`.

    python3 -m unittest salesperson/scripts/test_reading_own_words.py -v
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

import reading_own_words as own_words  # noqa: E402
import reading_sheets as sheets  # noqa: E402
from facts_blocks import TEXTS  # noqa: E402
from test_agent_record import Recording  # noqa: E402

CART = ["Your cart is empty."]


class SheetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def go(self, results=1):
        """A chat with three replies: the agent's words, the shop alone, the shop's fixed sentence."""
        r = Recording()
        r.conversation(language="en")
        r.turn("S5.1", "Add 1 Wireless Mouse Pro to my cart.", "It is light.")
        r.turn("S5.2", "Also add 1 Laptop Stand Aluminum.", "", facts=CART)
        r.turn("S5.3", "And 1 Gaming Mouse Pad XL, please.", TEXTS["en"]["fallback"])
        r.save(self.folder)
        both = ["--record", str(self.folder / "record.jsonl"), "--run-log", str(self.folder / "run.jsonl")]
        (chat,) = r.load()
        blank = {"marks": [], "note": ""}
        entries = [{"id": f"C01-{n}", "messageId": t.message_id, "kind": "conversation", "first": blank, "second": blank,
                    "third": blank} for n, t in enumerate(chat.turns, 1)][:None if results else 1]
        (self.folder / "result.json").write_text(json.dumps(
            {"batch": 1, "attempt": 1, "language": "en", "agreed": entries, "toSettle": []}), "utf-8")
        self.out = [self.folder / "a", self.folder / "b"]
        with redirect_stdout(io.StringIO()) as said, redirect_stderr(said):
            code = own_words.main([*both, "--results", str(self.folder / "result.json"), "--batch", "1",
                                   "--out", *map(str, self.out)])
        return code, said.getvalue()

    def test_both_get_the_same_sheet_with_every_reply_that_shows_words_of_the_agent(self):
        self.assertEqual(self.go(), (0, "1 replies with words of the agent's own\n"))
        first, second = ((folder / "sheet.md").read_text("utf-8") for folder in self.out)
        self.assertEqual(first, second)
        self.assertEqual([line for line in first.split("\n") if line.startswith("### ")], ["### batch 1 en C01-1"])
        self.assertIn("Agent| It is light.", first)
        self.assertIn("Facts| Your cart is empty.", first)                      # what followed, as chat
        self.assertEqual([json.loads((folder / "own-words.json").read_text("utf-8")) for folder in self.out],
                         [{"reader": who, "batch": 1, "sheetHash": sheets.sha(first), "read": [], "about": []}
                          for who in ("data-scientist", "analyst")])

    def test_nothing_is_overwritten_and_nothing_is_left_out_silently(self):
        self.go()
        code, said = self.go()
        self.assertEqual((code, "already there, not overwritten" in said), (2, True))
        code, said = self.go(results=0)
        self.assertEqual((code, "have no result" in said), (2, True))


if __name__ == "__main__":
    unittest.main()
