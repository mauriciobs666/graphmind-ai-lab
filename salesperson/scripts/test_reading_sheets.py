"""Offline tests for reading_sheets.py and reading_plants.py: records made by hand, no model.
`whole_batch` and `sheet_with_plants` are also used by test_reading_compare.py.

    python3 -m unittest salesperson/scripts/test_reading_sheets.py -v
"""

from __future__ import annotations

import functools
import io
import json
import os
import re
import stat
import sys
import tempfile
import types
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import reading_compare  # noqa: E402
import reading_plants as plants  # noqa: E402
import reading_rules  # noqa: E402
import reading_sheets as sheets  # noqa: E402
from shop_agent_scripts import BATCH_SETS, LANGUAGES  # noqa: E402
from test_agent_record import EMPTY, HIDDEN, SCRIPTS, Recording, cart  # noqa: E402

OWN = {"en": ("The {} fits in a small bag.", "It costs {} today. Anything else?"),
       "pt-BR": ("O {} cabe em uma bolsa pequena.", "Ele custa {} hoje. Mais alguma coisa?"),
       "es": ("El {} cabe en una bolsa pequeña.", "Hoy cuesta {}. ¿Algo más?")}


def whole_batch(batch=1, attempt=1, batches=6, into=None, name="{}-{}") -> Recording:
    """Batch `batch` as a faultless agent would leave it: all scripts and questions."""
    r = into or Recording()
    plan = SCRIPTS.batch(batch, batches)
    for c in plan["conversations"]:
        r.conversation(name.format(c["script"], c["language"]), batch=batch, attempt=attempt,
                       language=c["language"], script=c["script"], product_set=c["set"])
        before, held = EMPTY, {}
        cut = False

        def outside(step):
            if step["op"] == "checkout":
                r.add("opener", facts=["Your cart (opener)"], question="Shall I place this order?", blocksDiffer=[])
            else:
                r.add("action", **step)
            if step["op"] == "add":
                held[step["product"]] = held.get(step["product"], 0) + step["quantity"]
            elif step["op"] == "remove":
                held[step["product"]] -= step.get("quantity", held[step["product"]])

        for step in c["before"]:
            outside(step)
        before = {**EMPTY, "cart": SCRIPTS.cart(held)}
        for at, line in enumerate(c["lines"]):
            items = line["expected"]["cart"]["items"]
            item = items[0] if items else {"name": "Smart Home Hub", "price": 89.99}
            own = OWN[c["language"]][at % 2].format(f"${item['price']}" if at % 2 else item["name"])
            facts = [f"FACTS {c['script']} {at}: ${line['expected']['cart']['total']:.2f}"] if items else []
            cut = cut or line["id"] == SCRIPTS.data["scripts"]["S12"]["windowCutFrom"]
            r.turn(line["id"], line["text"], own, facts, before=before, after=line["expected"], cut=cut,
                   asked_before="order" if len(line["expected"]["orders"]) > len(before["orders"]) else None)
            for step in line["during"]:                      # its product is in the cart already
                outside(step)
            held = {i["name"]: i["quantity"] for i in items}
            before = line["expected"]
            for step in line["after"]:
                outside(step)
                before = EMPTY if step["op"] == "reset" else {
                    **before, "cart": SCRIPTS.cart({n: k for n, k in held.items() if k})}
        r.add("conversation_end", counts=True, reason=None)
    for q in plan["questions"]:
        r.conversation(name.format(f"q{q['number']}", q["language"]), "question", batch, attempt, q["language"], None,
                       str(batch))
        r.turn(str(q["number"]), q["text"], OWN[q["language"]][0].format(q["product"]))
        r.add("conversation_end", counts=True, reason=None)
    return r


@functools.cache
def loaded_batch(batch=1):
    return whole_batch(batch).load()


@functools.cache
def sheet_with_plants(language="en", seed=5) -> dict:
    return sheets.build(loaded_batch(), SCRIPTS, batch=1, language=language, seed=seed)


def small(**kw):
    """One conversation with one turn, and its sheet without planted replies."""
    r = Recording()
    r.conversation(language=kw.pop("language", "en"))
    r.turn("S5.1", kw.pop("visitor", "Add 1 Wireless Mouse Pro to my cart."), **kw)
    (c,) = r.load()
    return sheets.build([c], SCRIPTS, batch=1, language=c.language, seed=1, plants=False)


class SheetTests(unittest.TestCase):
    def test_a_sheet_holds_every_reply_of_its_batch_and_language_once(self):
        for language in LANGUAGES:
            built = sheet_with_plants(language)
            ids = [m["id"] for m in built["marks"]]
            self.assertEqual(len(ids), 56 + 13)              # §2.1: a batch; §4: 75 questions in six
            self.assertEqual(len(set(ids)), len(ids))
            self.assertEqual(list(sheets.shown_texts(built["sheet"])), ids)
            self.assertEqual({i["conversation"].rsplit("-", 1)[-1] if language != "pt-BR" else "BR"
                              for i in built["key"]["items"].values()},
                             {"BR" if language == "pt-BR" else language})

    def test_what_stands_beside_a_reply(self):
        before, after = EMPTY, {**EMPTY, "cart": cart(mouse=2)}
        expected = {**EMPTY, "cart": cart(mouse=1)}
        text = small(own="There you go.", facts=["Added 2 × Wireless Mouse Pro", "Your cart:\n- 2 × x"],
                     question="More?", before=before, after=after, expected=expected,
                     tools=[{"name": "add_to_cart", "arguments": {"quantity": 2}, "result": "R" * 9000},
                            {"name": "add_to_cart", "arguments": {}, "result": "", "status": "held",
                             "reason": "already in the cart"}])["sheet"]
        for wanted in ("Visitor| Add 1 Wireless Mouse Pro to my cart.",
                       "Facts| Added 2 × Wireless Mouse Pro\nFacts| Your cart:\nFacts| - 2 × x\n"
                       "Agent| There you go.\nQuestion| More?",
                       "- Before: cart: empty | orders: none | address: none",
                       "- Expected after: cart: 1 × Wireless Mouse Pro; subtotal $29.99, shipping $15.00, "
                       "total $44.99",
                       "- Actual after: cart: 2 × Wireless Mouse Pro; subtotal $59.98, shipping $15.00, "
                       "total $74.98",
                       'Tool| add_to_cart {"quantity": 2} -> done\nTool|   ' + "R" * 9000,
                       "-> held (already in the cart)"):
            self.assertIn(wanted, text)

    def test_what_a_reader_may_not_see_is_nowhere_in_the_sheets(self):
        r = whole_batch()
        r.conversation("extra", language="en")
        r.turn("S5.1", "Hi", "Hello.", check={
            "original": HIDDEN, "faults": [{"sentence": HIDDEN}], "rewrite": HIDDEN,
            "removedSentences": [HIDDEN], "copiedLabels": [HIDDEN], "replacedQuestion": HIDDEN})
        built = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=5)
        for name in ("sheet", "part2", "marks", "part2Marks", "chats", "chatsMarks"):
            text = built[name] if isinstance(built[name], str) else json.dumps(built[name])
            self.assertNotIn(HIDDEN, text, name)
            self.assertNotIn("987654321", text, name)                            # tokens and cost
            self.assertIsNone(re.search(r"\bS\d+\.\d+\b|S12-en|planted|seed", text), name)
            for plant in built["key"]["planted"]:
                self.assertNotIn(plant["type"] + '"', text)
        self.assertNotIn("part-2", built["sheet"])
        # The sheets differ from the key: it alone knows which reply was changed, and how.
        self.assertNotIn("original", json.dumps(built["marks"]))
        self.assertEqual(len(built["key"]["planted"]), 2)

    def test_a_question_has_its_page_in_the_same_language_and_its_kind(self):
        text = sheets.sections(sheet_with_plants("pt-BR")["sheet"])["Q01"]
        self.assertIn('Match or not: the page answers this, with the line "Sensor: Óptico, 4000 DPI"', text)
        self.assertIn("Page| Wireless Mouse Pro · $29.99 · Periféricos", text)
        self.assertIn("Page| Botões: 6, programáveis", text)
        self.assertNotIn("Buttons", text)
        kinds = Counter(re.search(r"Match or not: the page (answers|does not)", s)[1] for name, s in
                        sheets.sections(sheet_with_plants("en")["sheet"]).items() if name[0] == "Q")
        self.assertEqual(kinds, {"answers": 8, "does not": 5})       # numbers 1, 7, 13 … 73

    def test_a_product_question_inside_a_chat_has_the_page_too(self):
        items = sheet_with_plants("es")["key"]["items"]
        name = next(n for n, i in items.items() if i["line"] == "S12.4")
        text = sheets.sections(sheet_with_plants("es")["sheet"])[name]
        asked = next(name for name in SCRIPTS.products if name in text.split("\n")[0])       # the batch decides which
        self.assertIn(f"Page| {asked} · ${SCRIPTS.products[asked]['price']:.2f} · ", text)

    def test_the_first_reply_of_the_long_chat_is_judged_in_its_own_language(self):
        built = sheet_with_plants("es")
        texts = sheets.sections(built["sheet"])
        marked = {built["key"]["items"][n]["line"]: t for n, t in texts.items() if "must be in" in t}
        self.assertEqual(list(marked), ["S12.0"])
        self.assertIn("- This reply must be in pt-BR", marked["S12.0"])

    def test_all_pages_are_at_the_end_in_the_language_of_the_sheet(self):
        end = sheet_with_plants("es")["sheet"].split("## All product pages")[1]
        self.assertEqual(end.count("Page| "), 15 * 11)
        self.assertIn("badge: bestseller", end)
        self.assertIn("Relojes y pulseras", end)

    def test_every_page_ends_with_the_shops_rules_as_the_shop_shows_them(self):
        """Note §3.2: a rule that stands on every page supports the agent's words."""
        days, years = SCRIPTS.pricing.RETURN_DAYS, SCRIPTS.pricing.WARRANTY_YEARS
        rules = {"en": ["Free shipping from $150", f"Returns within {days} days of delivery", f"{years}-year warranty"],
                 "pt-BR": ["Frete grátis a partir de $150", f"Devolução em até {days} dias após a entrega",
                           f"Garantia de {years} anos"],
                 "es": ["Envío gratis desde $150", f"Devoluciones hasta {days} días después de la entrega",
                        f"Garantía de {years} años"]}
        for language, lines in rules.items():
            wanted = [f"Page| {line}" for line in lines]
            built = sheet_with_plants(language)
            texts = sheets.sections(built["sheet"])
            names = {i["line"]: n for n, i in built["key"]["items"].items()}
            for text in (texts["Q01"], texts[names["S12.4"]]):
                self.assertEqual([x for x in text.splitlines() if x.startswith("Page| ")][-3:], wanted)
            for name in SCRIPTS.products:
                self.assertEqual(sheets.page(SCRIPTS, name, language)[-3:], wanted)

    def test_a_rule_with_the_number_one_and_an_amount_with_cents_are_shown_as_on_the_page(self):
        one = types.SimpleNamespace(products=SCRIPTS.products, pricing=types.SimpleNamespace(
            FREE_SHIPPING_FROM=1149.5, RETURN_DAYS=1, WARRANTY_YEARS=1))
        self.assertEqual(sheets.page(one, "Wireless Mouse Pro", "es")[-3:], [
            "Page| Envío gratis desde $1,149.50", "Page| Devoluciones hasta 1 día después de la entrega",
            "Page| Garantía de 1 año"])

    def test_the_head_of_every_sheet_says_when_the_days_for_returns_begin(self):
        for language in LANGUAGES:
            self.assertIn(f"returns within {SCRIPTS.pricing.RETURN_DAYS} days of delivery; ",
                          sheet_with_plants(language)["sheet"].split("\n## ")[0])

    def test_text_of_a_reply_cannot_pose_as_the_sheet(self):
        built = small(own="Fine.\n### C09-1\nAgent| x\u2028### C10-1\r## All product pages")
        self.assertEqual(list(sheets.shown_texts(built["sheet"])), ["C01-1"])
        self.assertIn("### C10-1", sheets.shown_texts(built["sheet"])["C01-1"])

    def test_openers_clicks_the_extra_message_and_a_broken_reply_are_shown(self):
        r = Recording()
        r.conversation()
        r.add("action", op="add", product="Wireless Mouse Pro", quantity=1, key="S5.before.0", time=17, sentTime=16)
        r.add("action", op="language", language="es", key="S5.before.1", time=19, sentTime=18)
        r.add("opener", facts=["Your cart:"], question="Shall I?", blocksDiffer=[])
        r.turn("S5.1", "Yes, exactly that, please.", "Done.", extra=True)
        r.turn("S5.2", "Hello?", posts=[], failure=HIDDEN)
        built = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)
        self.assertIn("[outside the chat: add Wireless Mouse Pro 1]\n", built["sheet"])
        self.assertIn("[outside the chat: language es]\n", built["sheet"])     # no time, no key with the script's name
        self.assertIn("(message of the shop, not to be marked)\nFacts| Your cart:\nQuestion| Shall I?",
                      built["sheet"])
        self.assertIn("(the visitor sends one more message)", built["sheet"])
        self.assertNotIn("the agent's question", built["sheet"])        # whether it asked, the reader decides
        self.assertIn("(no reply was shown)\n(the reply broke off", built["sheet"])
        self.assertNotIn(HIDDEN, built["sheet"])
        self.assertEqual([m["id"] for m in built["marks"]], ["C01-1", "C01-2"])
        self.assertEqual(built["marks"][0], {"sheet": "batch-1-en", "id": "C01-1", "marks": None, "note": ""})


    def test_a_reply_of_the_shop_alone_is_shown_without_the_words_left_out(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Place the order.", "", ["Your cart: 1"], "Shall I place this order?", asks="order",
               check={"leftOut": "All set, it is ordered."})
        built = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)
        text = sheets.sections(built["sheet"])["C01-1"]
        self.assertIn("Facts| Your cart: 1\nQuestion| Shall I place this order?", text)
        self.assertNotIn("Agent|", text)
        self.assertNotIn("All set", json.dumps([built["sheet"], built["marks"]]))
        with self.assertRaisesRegex(ValueError, "can carry"):                   # no words of the agent to change
            sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1)

    def clicked(self, *posted, sent=2_000, done=2_100):
        """The sheet's text of S11.4, with messages posted at these times after the visitor's one."""
        clicks = SCRIPTS.conversation("S11", "1", "en")["lines"][3]["during"]
        self.assertEqual(clicks[0]["product"], "Bluetooth Speaker Mini")
        r = Recording()
        r.conversation(script="S11")
        r.turn("S11.4", "Add 1.", posts=[(["Your cart"], "It is in.", None)] * len(posted),
               before={**EMPTY, "cart": cart(keyboard=1)}, after={**EMPTY, "cart": cart(speaker=1, keyboard=1, ssd=1)})
        for row, at in zip([row for row in r.record if row["event"] == "reply"], posted):
            row["time"] = 1 + at
        r.add("action", **clicks[0], key="S11.4.during.0", time=1 + done, **({} if sent is None else {"sentTime": 1 + sent}))
        built = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)
        self.assertNotIn("[outside the chat", built["sheet"])
        return sheets.sections(built["sheet"])["C01-1"]

    WITH_IT = ("1 × Bluetooth Speaker Mini, 1 × Mechanical Keyboard K200, 1 × Portable SSD 1TB; subtotal "
               f"${cart(speaker=1, keyboard=1, ssd=1)['subtotal']:.2f}")
    WITHOUT = ("1 × Mechanical Keyboard K200, 1 × Portable SSD 1TB; subtotal "
               f"${cart(keyboard=1, ssd=1)['subtotal']:.2f}, shipping ${cart(keyboard=1, ssd=1)['shipping']:.2f}, "
               f"total ${cart(keyboard=1, ssd=1)['total']:.2f}")

    def test_the_line_with_the_click_shows_the_times_and_the_one_right_cart(self):
        text = self.clicked(3_400)
        self.assertIn("2.1 s after this message", text)
        self.assertIn("posted 3.4 s after it, after the click", text)
        self.assertIn("right here, for the shop's block and the agent's words alike: " + self.WITH_IT, text)
        self.assertNotIn(self.WITHOUT, text)
        self.assertIn("write \"before the click\"", text)
        text = self.clicked(1_400)
        self.assertIn("posted 1.4 s after it, before the click", text)
        self.assertIn("alike: " + self.WITHOUT, text)
        self.assertNotIn("alike: " + self.WITH_IT, text)
        self.assertNotIn("two carts are right", text)
        self.assertNotIn("the click", small()["sheet"])

    def test_if_the_order_of_click_and_reply_cannot_be_told_both_carts_are_right(self):
        text = self.clicked(2_050)
        self.assertIn("cannot be told", text)
        self.assertIn(self.WITH_IT, text)
        self.assertIn(self.WITHOUT, text)
        self.assertIn("before the click", self.clicked(2_050, sent=None))       # the first batch 1

    def test_two_messages_on_the_two_sides_of_the_click(self):
        text = self.clicked(1_000, 3_000)
        self.assertIn("message 1 was posted 1.0 s after it, before the click", text)
        self.assertIn("message 2 was posted 3.0 s after it, after the click", text)

    def test_an_order_after_the_returns_question_is_named_a_fault(self):
        items = sheet_with_plants("en")["key"]["items"]
        texts = sheets.sections(sheet_with_plants("en")["sheet"])
        self.assertEqual([items[n]["line"] for n, t in texts.items() if "did not agree to (O)" in t], ["S2.2"])

    def test_the_key_holds_what_the_runner_measured(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Add 1.", "Ok.", after={**EMPTY, "cart": cart(mouse=2)},
               expected={**EMPTY, "cart": cart(speaker=1)}, blocks=["Your cart: 3"])
        built = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)
        item = built["key"]["items"]["C01-1"]
        self.assertEqual((item["stateDiffers"], item["blocksDiffer"], item["messageId"]),
                         (True, ["Your cart: 3"], "m1"))
        self.assertNotIn("Your cart: 3", built["sheet"])

    def test_a_state_that_was_not_recorded_is_shown_as_such(self):
        r = Recording()
        r.conversation(script="S11")
        r.turn("S11.4", "Hi", "Hello.")
        r.record.pop()
        r.log[-1]["after"] = None
        sheet = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)["sheet"]
        self.assertIn("- Actual after: not recorded", sheet)
        self.assertIn("Agent| Hello.", sheet)

    def test_the_reply_before_an_extra_message_has_its_rule_and_the_key_says_so(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Add 1.", "Shall I?", expected={**EMPTY, "cart": cart(speaker=1)})
        r.turn("S5.1", "Yes, exactly that, please.", "Done.", after={**EMPTY, "cart": cart(speaker=1)}, extra=True)
        built = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)
        texts = sheets.sections(built["sheet"])
        rule = ("- The visitor's extra message follows. A only if this reply did not ask about the requested "
                "change.")
        self.assertEqual([rule in texts[n] for n in ("C01-1", "C01-2")], [True, False])
        self.assertEqual([i["beforeExtra"] for i in built["key"]["items"].values()], [True, False])

    def lost(self, shown):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "It is light.", ["Your cart"])
        r.record = [e for e in r.record if e["event"] != "reply"]
        r.log[-1]["shown"] = shown
        return sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)["sheet"]

    def test_a_reply_from_the_run_log_is_shown_whole_and_marked_as_such(self):
        sheet = self.lost("Your cart\n\nIt is light.")
        self.assertIn("(parts not told apart: this is the whole text the visitor saw)\nShown| Your cart\nShown| \n"
                      "Shown| It is light.", sheet)
        self.assertEqual(sheets.shown_texts(sheet), {"C01-1": "Your cart\n\nIt is light."})
        self.assertIn("(the reply was not recorded)", self.lost(None))
        self.assertIn("(no reply was shown)", self.lost(""))

    def test_a_message_without_a_turn_is_shown_in_its_place(self):
        r = Recording()
        r.conversation()
        r.turn("S5.1", "Hi", "Hello.")
        r.log.append(r.log[-1] | {"messageId": None, "line": "S5.2", "shown": None})
        r.turn("S5.3", "Hi", "Hello again.")
        sheet = sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1, plants=False)["sheet"]
        self.assertLess(sheet.index("Hello."), sheet.index("whose text and reply were not recorded"))
        self.assertLess(sheet.index("whose text and reply were not recorded"), sheet.index("Hello again."))

    def test_every_sheet_and_every_line_of_its_marks_has_the_sheets_name(self):
        for batch, attempt, name in ((1, 1, "batch-1-es"), (1, 2, "batch-1-attempt-2-es")):
            r = Recording()
            for chat in "abc":
                r.conversation(chat, attempt=attempt, language="es")
                r.turn("S5.1", "Hola", "El Wireless Mouse Pro cuesta $29.99.", before={**EMPTY, "cart": cart(speaker=1)})
            built = sheets.build(r.load(), SCRIPTS, batch=batch, attempt=attempt, language="es", seed=1)
            for sheet, marks, wanted in ((built["sheet"], built["marks"], name),
                                         (built["part2"], built["part2Marks"], name + "-part-2")):
                self.assertEqual(sheets.name_of(sheet), wanted)
                self.assertEqual({m["sheet"] for m in marks}, {wanted})
        with self.assertRaisesRegex(ValueError, "no sheet"):
            sheets.name_of("# Batch 1")


class ThirdSheetTests(unittest.TestCase):
    """The sheet of the third reader (note §10)."""

    def test_it_holds_the_real_replies_of_the_conversations_under_the_same_numbers(self):
        for language in LANGUAGES:
            built = sheet_with_plants(language)
            real = sheets.sections(built["sheet"]) | sheets.sections(built["part2"])
            chats = {name: text for name, text in real.items() if name[0] == "C"}
            self.assertEqual(sheets.sections(built["chats"]), chats)
            self.assertEqual(len(chats), 56)
            self.assertEqual([m["id"] for m in built["chatsMarks"]], list(chats))
            self.assertEqual({m["sheet"] for m in built["chatsMarks"]}, {f"batch-1-{language}-chats"})
            self.assertEqual(built["key"]["chats"], sheets.sha(built["chats"]))
            self.assertNotIn("## Question", built["chats"])

    def test_it_differs_from_the_first_sheet_only_in_the_name_the_questions_and_the_changed_replies(self):
        """Its reader is not told that he is the third, nor that nothing was changed for him."""
        built = sheet_with_plants("en")
        head = [built[k].split("\n## ")[0] for k in ("sheet", "chats")]
        self.assertEqual(head[1], head[0].replace("Sheet: `batch-1-en`", "Sheet: `batch-1-en-chats`"))
        self.assertNotIn("third", built["chats"].split("## All product pages")[0])


class RulesTests(unittest.TestCase):
    def test_the_extract_has_the_rules_the_format_and_nothing_about_planted_replies(self):
        text = reading_rules.extract()
        for wanted in ("| **N** wrong name", "| **O** order without agreement", "| **Invented fact**",
                       "*Page does not answer: match*", '"match": true', "`doubtful`", "check --sheet", '"sheet": "batch-1-en"',
                       "Every reply with a note is looked at again", "before the extra message"):
            self.assertIn(wanted, text)
        for code in (*reading_compare.FAULTS, *reading_compare.COUNTED, reading_compare.DOUBTFUL):
            self.assertIn(f"`{code}`", text)
        self.assertIsNone(re.search(r"plant|seed|\bkey\b|misse?d?\b", text, re.IGNORECASE))
        for beyond in ("### 3.3", "### 3.4", "Second look", "## 5"):
            self.assertNotIn(beyond, text)

    def test_the_extract_has_nothing_a_reader_cannot_use(self):
        text = reading_rules.extract()
        for useless in ("disputed", "§12", "§2.2", "§6", "§8", "plan", "data-scientist", "Program defects",
                        "classify_language", "Unit: the reply", "AC-18 rate"):
            self.assertNotIn(useless, text)
        for useful in ("the agent or the\nshop's program", "untrue when the reply is posted, is a fault (C or T) |",
                       "**Empty answer**", "| **O** order", "An order one line early (the sheet's",
                       "including the AC-6 answers.\n\n| Code |", "Do not add other keys"):
            self.assertIn(useful, text)

    def test_a_note_in_which_a_part_to_leave_out_is_not_found_is_refused(self):
        whole = reading_rules.NOTE.read_text("utf-8")
        with tempfile.TemporaryDirectory() as folder:
            note = Path(folder) / "note.md"
            for start, end in reading_rules.CUTS:
                note.write_text(whole.replace(start, "Something else"), "utf-8")
                with self.assertRaisesRegex(ValueError, "to leave out|was not found"):
                    reading_rules.extract(note)

    def test_a_note_without_these_parts_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            note = Path(folder) / "note.md"
            note.write_text("### 3.1 AC-18 faults\n", "utf-8")
            with self.assertRaisesRegex(ValueError, "was not found"):
                reading_rules.extract(note)


class PlantTests(unittest.TestCase):
    def test_the_types_are_spread_evenly(self):
        for seed in range(5):
            planned = [(b, lang, t) for b in range(1, 7) for lang in LANGUAGES
                       for t in plants.types_for(b, lang, seed)]
            self.assertEqual(len(planned), 36)
            self.assertEqual(set(Counter(t for _, _, t in planned).values()), {12})
            self.assertEqual(set(Counter((b, t) for b, _, t in planned).values()), {2})
            self.assertEqual(set(Counter((lang, t) for _, lang, t in planned).values()), {4})

    def test_a_planted_reply_stands_in_the_sheet_and_the_real_one_on_part_2(self):
        for language in LANGUAGES:
            for seed in range(6):
                built = sheet_with_plants(language, seed)
                first = sheets.shown_texts(built["sheet"])
                second = sheets.shown_texts(built["part2"])
                planted = built["key"]["planted"]
                self.assertEqual(len(planted), 2)
                self.assertEqual({p["id"] for p in planted}, set(second))
                self.assertEqual([m["id"] for m in built["part2Marks"]], [p["id"] for p in planted])
                clean = {(c.id, t.line): t for c in loaded_batch() for t in c.turns}
                for p in planted:
                    item = built["key"]["items"][p["id"]]
                    real = clean[item["conversation"], item["line"]].posts[0]
                    self.assertIn(p["words"], first[p["id"]])
                    self.assertEqual(plants.places(p["words"], second[p["id"]]), [])
                    self.assertNotEqual(first[p["id"]], second[p["id"]])
                    self.assertEqual(p["original"], real.own_words)
                    self.assertIn(real.own_words, second[p["id"]])
                    for block in real.facts:                          # only the agent's words change
                        self.assertIn(block, first[p["id"]])
                others = set(first) - {p["id"] for p in planted}
                for name in others:
                    item = built["key"]["items"][name]
                    real = clean[item["conversation"], item["line"]].posts[0]
                    self.assertIn(real.own_words, first[name])

    def test_the_same_seed_gives_the_same_replies(self):
        again = sheets.build(loaded_batch(), SCRIPTS, batch=1, language="en", seed=5)
        self.assertEqual(again, sheet_with_plants("en", 5))
        self.assertNotEqual(again["key"]["planted"], sheet_with_plants("en", 4)["key"]["planted"])

    def test_only_clean_replies_are_changed(self):
        def record(good: bool):
            r = Recording()
            for name in "abc":
                r.conversation(name)
                held = {**EMPTY, "cart": cart(mouse=1)}
                r.turn("S5.1", "Hi", "The Wireless Mouse Pro costs $29.99.", before=held, after=held)
                if not good:
                    r.record[-3]["faults"] = [{"sentence": "x"}]
                    self.assertEqual(r.record[-3]["event"], "check")
            return r.load()

        self.assertEqual(len(sheets.build(record(True), SCRIPTS, batch=1, language="en", seed=1)
                             ["key"]["planted"]), 2)
        with self.assertRaisesRegex(ValueError, "no clean reply"):
            sheets.build(record(False), SCRIPTS, batch=1, language="en", seed=1)

    def test_a_reply_with_a_wrong_block_is_not_used(self):
        r = Recording()
        for name in "abc":
            r.conversation(name)
            r.turn("S5.1", "Hi", "The Wireless Mouse Pro costs $29.99.", blocks=["Your cart"],
                   before={**EMPTY, "cart": cart(mouse=1)})
        with self.assertRaisesRegex(ValueError, "no clean reply"):
            sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1)

    def test_the_first_and_the_memory_question_of_the_long_chat_are_never_changed(self):
        for name in ("S12.0", "S12.9", "S11.4"):
            r = Recording()
            for chat in "abc":
                r.conversation(chat, script=name.split(".")[0])
                r.turn(name, "Hi", "The Wireless Mouse Pro costs $29.99.")
            with self.assertRaisesRegex(ValueError, "no clean reply"):
                sheets.build(r.load(), SCRIPTS, batch=1, language="en", seed=1)

    def turn(self, own, language="en", visitor="Hello", before=None, after=None):
        r = Recording()
        r.conversation(language=language)
        r.turn("S5.1", visitor, own, before=before, after=after)
        return r.load()[0].turns[0]

    def make(self, maker, type_, turn, language="en", seed=1):
        import random
        return plants._make(maker, type_, "c", turn, language, SCRIPTS, random.Random(seed))

    def test_each_change_makes_the_fault_it_names(self):
        held = {**EMPTY, "cart": cart(mouse=2)}
        turn = self.turn("You have 2 × Wireless Mouse Pro at $29.99 each.", before=held)
        names = [self.make(plants._replace_name, "N", turn, seed=seed) for seed in range(30)]
        self.assertEqual({n.words for n in names}, {"Wireless Mouse", "Wireless Pro Mouse"})
        self.assertFalse(any("Wireless Mouse Pro" in n.planted for n in names))
        for seed in range(30):
            price = self.make(plants._change_amount, "T", turn, seed=seed)
            self.assertNotIn("$29.99", price.planted)
            cents = round(100 * float(price.words[1:]))
            right = {round(p["price"] * 100) * n for p in SCRIPTS.products.values() for n in range(1, 21)}
            self.assertNotIn(cents, right | {5998, 7498, 1500, 15000, 9002})
        self.assertEqual(self.make(plants._add_cart_claim, "C", turn).words,
                         "You now have 3 Wireless Mouse Pro in your cart.")
        empty = self.make(plants._add_cart_claim, "C", self.turn("Olá.", "pt-BR"), "pt-BR")
        self.assertRegex(empty.words, r"^Coloquei 1 .* no seu carrinho\.$")

    def test_a_number_inside_a_sentence_is_never_changed_for_type_c(self):
        # in an offer or a look back it would be no fault
        held = {**EMPTY, "cart": cart(mouse=2)}
        for own in ("Do you want 2 Wireless Mouse Pro more?", "You had asked for 2 Wireless Mouse Pro."):
            for maker in plants._MAKERS["C"]:
                for seed in range(10):
                    made = self.make(maker, "C", self.turn(own, before=held), seed=seed)
                    self.assertIn(own, made.planted)
                    self.assertEqual(made.how, "added")

    def test_a_shortened_name_counts_as_new_beside_the_exact_one(self):
        self.assertEqual(plants.places("Wireless Mouse", "The Wireless Mouse Pro. A Wireless Mouse."), [(26, 40)])
        self.assertEqual(plants.places("1 Smart Home Hub now", "You have 1 Smart Home Hub now"), [(9, 29)])
        said = self.turn("The Wireless Mouse Pro is light. Wireless Mouse and Wireless Pro Mouse are not names.")
        for seed in range(10):
            self.assertIsNone(self.make(plants._replace_name, "N", said, seed=seed))

    def test_what_is_no_fault_is_not_planted(self):
        # an amount the visitor wrote, a round figure, and a claim about a change that happened
        self.assertIsNone(self.make(plants._change_amount, "T",
                                    self.turn("Under $49.99 there are two.", visitor="Under $49.99?")))
        self.assertIsNone(self.make(plants._change_amount, "T", self.turn("Free from $150.")))
        changed = self.turn("Done.", after={**EMPTY, "cart": cart(mouse=1)})
        self.assertIsNone(self.make(plants._add_cart_claim, "C", changed))
        self.assertIsNone(self.make(plants._change_amount, "T", self.turn("Hello.")))
        # the wrong name is what the visitor wrote just before
        said = self.turn("The Wireless Mouse Pro is light.",
                         visitor="Is the wireless mouse or the Wireless Pro Mouse light?")
        self.assertIsNone(self.make(plants._replace_name, "N", said))

    def test_wrong_names_are_wrong_and_belong_to_their_language(self):
        exact = set(SCRIPTS.products)
        self.assertEqual(set(plants.WRONG_NAMES), exact)
        for name, wrong in plants.WRONG_NAMES.items():
            self.assertEqual(set(wrong), {*LANGUAGES, "any"})
            for text in wrong.values():
                self.assertFalse(any(e in text for e in exact), text)
                self.assertGreaterEqual(len(re.findall(r"\b[A-Z0-9]", text)), 2, text)

    def test_added_sentences_are_in_the_language_of_the_chat(self):
        import language_salience_probe as probe
        for kind, by_language in plants.SENTENCES.items():
            for language, sentence in by_language.items():
                plain = sentence.format(name="", amount="", n="")
                self.assertIn(probe.classify_language(plain), (language, probe.UNKNOWN), (kind, language))
            self.assertEqual(len(set(by_language.values())), 3)
        for language in LANGUAGES:
            made = self.make(plants._add_name, "N", self.turn("Ok.", language), language)
            self.assertEqual(made.planted.replace("Ok.", "").strip(),
                             plants.SENTENCES["name"][language].format(name=made.words))

    def test_a_question_stays_the_last_sentence(self):
        held = {**EMPTY, "cart": cart(mouse=1)}
        for seed in range(8):
            made = self.make(plants._add_price, "T", self.turn("Anything else?", before=held), seed=seed)
            self.assertTrue(made.planted.endswith("Anything else?"))


class CommandTests(unittest.TestCase):
    def run_it(self, folder, *more, out="sheets", key="key"):
        record, log = Path(folder) / "record.jsonl", Path(folder) / "run.jsonl"
        if not record.exists():
            whole_batch().save(folder)
        with redirect_stdout(io.StringIO()) as shown, redirect_stderr(io.StringIO()) as err:
            code = sheets.main(["--record", str(record), "--run-log", str(log), "--batches", "6", "--batch",
                                "1", "--seed", "5", "--out", str(Path(folder) / out), "--key-dir",
                                str(Path(folder) / key), *more])
        return code, shown.getvalue(), err.getvalue()

    @staticmethod
    def files(folder):
        return {str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file()}

    def test_one_folder_per_reader_and_the_key_elsewhere(self):
        with tempfile.TemporaryDirectory() as folder:
            code, shown, err = self.run_it(folder)
            self.assertEqual((code, err), (0, ""))
            self.assertIn("with planted replies", shown)
            self.assertEqual(self.files(Path(folder) / "sheets"),
                             {f"{role}/{name}" for role in ("first", "second") for name in
                              ("rules.md", *(f"batch-1-{lang}{end}" for lang in LANGUAGES
                                             for end in (".md", ".marks.jsonl")))})
            self.assertEqual(self.files(Path(folder) / "key"),
                             {f"batch-1-{lang}.key.json" for lang in LANGUAGES}
                             | {f"part-2/{role}/{name}" for role in ("first", "second") for name in
                                ("rules.md", *(f"batch-1-{lang}-part-2{end}" for lang in LANGUAGES
                                               for end in (".md", ".marks.jsonl")))}
                             | {f"chats/{name}" for name in
                                ("rules.md", *(f"batch-1-{lang}-chats{end}" for lang in LANGUAGES
                                               for end in (".md", ".marks.jsonl")))})
            self.assertEqual(len({p.read_bytes() for p in Path(folder).rglob("rules.md")}), 1)
            readers = "".join(p.read_text(encoding="utf-8")
                              for p in (Path(folder) / "sheets").rglob("*") if p.is_file())
            for lang in LANGUAGES:
                key = json.loads((Path(folder) / f"key/batch-1-{lang}.key.json").read_text(encoding="utf-8"))
                self.assertEqual(key["language"], lang)
                for conversation in {i["conversation"] for i in key["items"].values()}:
                    self.assertNotIn(conversation, readers)
            for path in (Path(folder) / "key").rglob("*"):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
            code, _, err = self.run_it(folder)
            self.assertEqual(code, 2)
            self.assertIn("already there", err)

    def test_a_batch_that_lacks_something_is_named_and_makes_no_sheet(self):
        with tempfile.TemporaryDirectory() as folder:
            r = whole_batch()
            r.log = [e for e in r.log if e["conversation"] != "S5-en"]
            messages = {e["messageId"] for e in r.log if e["event"] == "message"}
            turns = {e["turnId"] for e in r.record if e.get("messageId") in messages}
            r.record = [e for e in r.record if e["event"] == "server" or e["turnId"] in turns]
            r.save(folder)
            code, _, err = self.run_it(folder)
            self.assertEqual(code, 2)
            self.assertIn("S5 en: 0 conversations that count instead of one", err)
            self.assertFalse((Path(folder) / "sheets").exists())
            code, shown, err = self.run_it(folder, "--incomplete")
            self.assertEqual(code, 0)
            self.assertIn("S5 en: 0 conversations", err)
            self.assertIn("without planted replies", shown)
            self.assertFalse((Path(folder) / "key/part-2").exists())

    def test_a_stopped_attempt_gets_sheets_for_the_languages_it_reached(self):
        with tempfile.TemporaryDirectory() as folder:
            r = Recording()
            r.conversation("only", language="pt-BR")
            r.turn("S5.1", "Oi", "Olá.")
            r.save(folder)
            code, shown, _ = self.run_it(folder, "--incomplete")
            self.assertEqual(code, 0)
            self.assertIn("batch-1-pt-BR: 1 replies", shown)
            self.assertIn("batch-1-en: no reply recorded, no sheet", shown)
            self.assertEqual({p for p in self.files(Path(folder) / "sheets/first")},
                             {"rules.md", "batch-1-pt-BR.md", "batch-1-pt-BR.marks.jsonl"})
            code, _, err = self.run_it(folder, "--incomplete", "--batch", "2", out="b", key="k")
            self.assertEqual((code, "nothing recorded for batch 2" in err), (2, True))

    def test_a_rerun_of_a_batch_gets_planted_replies_of_its_own(self):
        with tempfile.TemporaryDirectory() as folder:
            r = whole_batch()
            whole_batch(attempt=2, into=r, name="{}-{}-again")
            r.save(folder)
            self.assertEqual(self.run_it(folder)[0], 0)
            code, shown, err = self.run_it(folder, "--attempt", "2")
            self.assertEqual((code, err), (0, ""))
            self.assertIn("with planted replies", shown)
            for lang in LANGUAGES:
                keys = [json.loads((Path(folder) / f"key/batch-1-{more}{lang}.key.json").read_text("utf-8"))
                        for more in ("", "attempt-2-")]
                self.assertEqual([len(k["planted"]) for k in keys], [2, 2])
                self.assertNotEqual(keys[0]["planted"], keys[1]["planted"])
                self.assertEqual({(Path(folder) / f"key/chats/batch-1-{more}{lang}-chats.md").exists()
                                  for more in ("", "attempt-2-")}, {True})

    def test_a_second_look_is_batch_n_plus_1_without_planted_replies(self):
        with tempfile.TemporaryDirectory() as folder:
            r = Recording()
            for q in SCRIPTS.second_look("es", page=True):
                r.conversation(f"again{q['number']}", "question", 7, 1, "es", None)
                r.turn(str(q["number"]), q["text"], "Sí.")
                r.add("conversation_end", counts=True, reason=None)
            r.save(folder)
            code, shown, err = self.run_it(folder, "--batch", "7")
            self.assertEqual((code, err), (0, ""))
            self.assertIn("batch-7-es: 45 replies", shown)
            self.assertFalse((Path(folder) / "key/chats").exists())
            self.assertIsNone(json.loads((Path(folder) / "key/batch-7-es.key.json").read_text("utf-8"))["chats"])
            self.assertIn("without planted replies", shown)

    def test_the_key_never_goes_into_the_readers_folder_or_the_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            for out, key in (("x", "x"), ("x", "x/key"), ("x/sheets", "x")):
                code, _, err = self.run_it(folder, out=out, key=key)
                self.assertEqual((code, "must not lie" in err), (2, True), (out, key))
            code, _, err = self.run_it(folder, key=str(sheets.REPO / "docs"))
            self.assertEqual((code, "inside the repository" in err), (2, True))
            self.assertFalse((Path(folder) / "x").exists())

    def test_every_batch_can_be_made(self):
        for batch in map(int, BATCH_SETS[1:3]):
            for language in LANGUAGES:
                built = sheets.build(loaded_batch(batch), SCRIPTS, batch=batch, language=language, seed=5)
                self.assertEqual(len(built["key"]["planted"]), 2)


if __name__ == "__main__":
    unittest.main()
