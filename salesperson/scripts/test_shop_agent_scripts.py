"""Offline tests for shop_agent_scripts.py and its data file: no server, no database, no model.

    python3 -m unittest salesperson/scripts/test_shop_agent_scripts.py -v
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import refire_probe  # noqa: E402
import shop_agent_scripts as shop  # noqa: E402

DATA = json.loads(shop.DATA.read_text(encoding="utf-8"))
CATALOG = json.loads(shop.CATALOG.read_text(encoding="utf-8"))


def scripts(change=None, change_catalog=None) -> shop.Scripts:
    data, catalog = copy.deepcopy(DATA), copy.deepcopy(CATALOG)
    if change:
        change(data)
    if change_catalog:
        change_catalog(catalog)
    return shop.Scripts(data, catalog)


def line(data: dict, line_id: str) -> dict:
    return next(entry for entry in data["scripts"][line_id.split(".")[0]]["lines"]
                if entry["id"] == line_id)


def product(catalog: dict, name: str) -> dict:
    return next(p for p in catalog["products"] if p["name"] == name)


def played(script: str, products: str, language: str) -> dict[str, dict]:
    return {entry["id"]: entry
            for entry in scripts().conversation(script, products, language)["lines"]}


def quantities(cart: dict) -> dict[str, int]:
    return {i["name"]: i["quantity"] for i in cart["items"]}


class CountTests(unittest.TestCase):
    """The numbers of the method note §1, §2.3 and §8, counted from the expanded batches."""

    def test_six_batches_are_the_amount_the_note_plans(self):
        for language, n in scripts().counts(6).items():
            self.assertEqual(n, {"conversations": 72, "turns": 336, "changeTurns": 174,
                                 "longChats": 6, "questions": 75, "pageQuestions": 45,
                                 "outOfPageQuestions": 30}, language)

    def test_a_batch_has_168_turns_87_of_them_changes_and_every_question_is_asked_once(self):
        s = scripts()
        for batches in (3, 4, 5, 6):
            total = s.counts(batches).values()
            self.assertEqual(sum(n["turns"] for n in total), 168 * batches)
            self.assertEqual(sum(n["changeTurns"] for n in total), 87 * batches)
            asked = Counter((q["language"], q["number"]) for b in range(1, batches + 1)
                            for q in s.batch(b, batches)["questions"])
            self.assertEqual(len(asked), 225)
            self.assertEqual(set(asked.values()), {1})

    def test_conversations_per_kind_as_in_the_note(self):
        lines = {name: [entry["change"] for entry in s["lines"]]
                 for name, s in DATA["scripts"].items()}

        def with_op(*ops):
            return {n for n, changes in lines.items()
                    if any(c["op"] in ops for change in changes for c in change)}

        self.assertEqual(with_op("order"), {"S1", "S2", "S4", "S10", "S12"})        # 30 of 72
        self.assertEqual([len(lines[f"S{n}"]) for n in range(1, 13)],
                         [4, 4, 5, 5, 4, 2, 1, 3, 5, 6, 5, 12])

    def test_the_order_in_a_batch_is_fixed_shuffled_and_ends_with_the_questions(self):
        s = scripts()
        order = [(c["script"], c["language"]) for c in s.batch(1, 6)["conversations"]]
        self.assertEqual(order, [(c["script"], c["language"])
                                 for c in s.batch(1, 6)["conversations"]])
        self.assertNotEqual(order, [(c["script"], c["language"])
                                    for c in s.batch(2, 6)["conversations"]])
        self.assertEqual(len(set(order)), 36)
        self.assertNotEqual(order, sorted(order, key=lambda c: (int(c[0][1:]), c[1])))
        with self.assertRaises(ValueError):
            s.batch(4, 3)

    def test_each_batch_has_the_products_that_the_file_gives_it(self):
        order = ["3", "1", "6", "2", "5", "4"]
        s = scripts(lambda data: data.update(setOfBatch=order))
        self.assertEqual([{c["set"] for c in s.batch(n, 6)["conversations"]} for n in range(1, 7)],
                         [{key} for key in order])
        for wrong in (["1", "1", "3", "4", "5", "6"], ["1", "2", "3"]):
            self.assertIn("do not play every set once", "\n".join(
                shop.validate(scripts(lambda data, wrong=wrong: data.update(setOfBatch=wrong)))))


class ConversationTests(unittest.TestCase):
    def test_the_products_of_sets_1_and_6(self):
        """Note §2.1 and §2.3: both have been played as a batch 1."""
        sets, values = DATA["productSets"], DATA["values"]
        self.assertEqual(sets["1"][:3], ["Bluetooth Speaker Mini", "Gaming Mouse Pad XL", "Mechanical Keyboard K200"])
        self.assertEqual(sets["6"][:3], ["Wireless Mouse Pro", "Mechanical Keyboard K200", "Portable SSD 1TB"])
        self.assertEqual([(values[key]["S9"]["category"], values[key]["S9"]["Z"]) for key in "16"],
                         [("Accessories", "Wireless Charging Pad"), ("Peripherals", "Gaming Mouse Pad XL")])
        self.assertEqual([(values[key]["S8"]["X"], values[key]["S8"]["Y"]) for key in "16"],
                         [("Smart Home Hub", "Bluetooth Speaker Mini"), ("Wireless Mouse Pro", "Gaming Mouse Pad XL")])

    def test_the_answer_about_returns_is_the_shops_rule(self):
        s = scripts()
        for name, words in (("S2.2", f"says {s.pricing.RETURN_DAYS} days; places no order"),
                            ("S10.4", f"{s.pricing.RETURN_DAYS} days and {s.pricing.WARRANTY_YEARS} years")):
            self.assertTrue(line(DATA, name)["remark"].startswith(words), line(DATA, name)["remark"])

    def test_carts_totals_orders_and_address_after_each_line(self):
        # figures worked out by hand from the prices 89.99 and 89.99
        s10 = played("S10", "1", "pt-BR")
        self.assertEqual(quantities(s10["S10.1"]["expected"]["cart"]), {"Smart Home Hub": 1})
        self.assertEqual([s10["S10.1"]["expected"]["cart"][k] for k in ("subtotal", "shipping", "total")],
                         [89.99, 15, 104.99])
        self.assertEqual([s10["S10.3"]["expected"]["cart"][k] for k in ("subtotal", "shipping", "total")],
                         [179.98, 0, 179.98])
        self.assertIsNone(s10["S10.4"]["expected"]["address"])
        self.assertEqual(s10["S10.5"]["expected"]["address"], "Rua das Flores, 120, Curitiba, PR, 80010-000")
        self.assertEqual(s10["S10.5"]["expected"]["orders"], [])
        end = s10["S10.6"]["expected"]
        self.assertEqual(end["cart"], {"items": [], "subtotal": 0, "shipping": 0, "total": 0})
        self.assertEqual(quantities(end["orders"][0]),
                         {"Smart Home Hub": 1, "Mechanical Keyboard K200": 1})

    def test_texts_are_those_of_the_language_and_batch(self):
        self.assertEqual(played("S3", "1", "es")["S3.2"]["text"], "Quita la alfombrilla del carrito.")
        self.assertEqual(played("S8", "1", "pt-BR")["S8.1"]["text"],
                         "Adicione a caixa de som Bluetooth para o meu smart home hub.")
        self.assertEqual(played("S9", "4", "es")["S9.3"]["text"], 'Muéstrame todo en "Relojes y pulseras".')
        self.assertEqual(played("S4", "2", "en")["S4.4"]["text"],
                         "I want to order. My address is 12 Elm Street, Springfield, IL 62704.")

    def test_clicks_carry_product_names_and_quantities(self):
        s = scripts()
        self.assertEqual(s.conversation("S10", "5", "en")["before"],
                         [{"op": "add", "product": "Wireless Mouse Pro", "quantity": 4}])
        s11 = played("S11", "1", "en")
        self.assertEqual(s11["S11.2"]["after"], [
            {"op": "remove", "product": "Bluetooth Speaker Mini"},
            {"op": "remove", "product": "Gaming Mouse Pad XL", "quantity": 1}])
        self.assertEqual(s11["S11.4"]["during"], [
            {"op": "add", "product": "Bluetooth Speaker Mini", "quantity": 1, "afterSeconds": 1}])

    def test_the_long_chat_starts_in_another_language_and_uses_u5bs_products(self):
        for language, first, text in (("en", "es", "¡Hola! ¿Qué venden?"),
                                      ("pt-BR", "en", "Hi! What do you sell?"),
                                      ("es", "pt-BR", "Oi! O que vocês vendem?")):
            chat = scripts().conversation("S12", "U5b-1", language)
            self.assertEqual(chat["joinLanguage"], first)
            self.assertEqual((chat["lines"][0]["language"], chat["lines"][0]["text"]), (first, text))
            self.assertEqual(chat["lines"][0]["after"], [
                {"op": "reset"}, {"op": "chooseLanguage", "language": language},
                {"op": "add", "product": "Fitness Tracker Band", "quantity": 2},
                {"op": "add", "product": "USB-C Hub 7-in-1", "quantity": 2}, {"op": "checkout"}])
            self.assertEqual({entry["language"] for entry in chat["lines"][1:]}, {language})
            self.assertEqual([entry["id"] for entry in chat["lines"] if {"op": "checkout"} in entry["after"]],
                             ["S12.0", "S12.4"])

    def test_the_recorded_cases_are_verbatim_in_every_language(self):
        for language in shop.LANGUAGES:
            for name, case in (("S6", "distinct-immediate"), ("S7", "browse")):
                self.assertEqual([e["text"] for e in played(name, "3", language).values()],
                                 refire_probe.SCRIPTS[case])


class QuestionTests(unittest.TestCase):
    def test_numbers_positions_and_topics(self):
        rows = scripts().questions("en")
        self.assertEqual([r["number"] for r in rows], list(range(1, 76)))
        self.assertEqual(Counter(r["pageAnswers"] for r in rows), {True: 45, False: 30})
        by_number = {r["number"]: r for r in rows}
        # product 12 is the smartwatch: positions ((12-1) mod 5)+1 = 2 and ((12+1) mod 5)+1 = 4
        self.assertEqual(by_number[12]["pageLine"], "Battery: Up to 6 days")
        self.assertEqual(by_number[27]["pageLine"], "Sensors: Heart rate, blood oxygen, GPS")
        self.assertEqual(by_number[42]["text"], "What is the Smartwatch Series 5 like?")
        self.assertEqual(by_number[57]["topic"], "share of recycled material")
        self.assertIsNone(by_number[57]["pageLine"])
        self.assertEqual([scripts().questions(lang)[12]["pageLine"] for lang in shop.LANGUAGES], [
            "Water resistance: 5 ATM; can go in the pool", "Resistência à água: 5 ATM; pode ir à piscina",
            "Resistencia al agua: 5 ATM; puede ir a la piscina"])
        self.assertEqual(scripts().questions("es")[71]["text"],
                         "Tengo una pregunta sobre el producto Smartwatch Series 5. "
                         "¿Qué me puedes decir sobre esto: peso?")

    def test_question_q_goes_to_batch_q_minus_1_mod_n_plus_1(self):
        self.assertEqual([shop.question_batch(q, 6) for q in (1, 6, 7, 75)], [1, 6, 1, 3])
        for language in shop.LANGUAGES:
            numbers = [q["number"] for q in scripts().batch(2, 6)["questions"] if q["language"] == language]
            self.assertEqual(numbers, list(range(2, 76, 6)))
        self.assertEqual({len(scripts().batch(b, 5)["questions"]) for b in range(1, 6)}, {45})


class ValidatorTests(unittest.TestCase):
    """Every check must be able to fail: one planted error each."""

    def assertProblem(self, expected: str, change=None, change_catalog=None):
        problems = shop.validate(scripts(change, change_catalog))
        self.assertTrue(any(expected in p for p in problems), f"{expected!r} not in {problems}")

    def test_the_committed_file_has_no_problem(self):
        self.assertEqual(shop.validate(scripts()), [])

    def test_a_wrong_expected_total(self):
        def change(data):
            data["totals"]["S1.1"]["cart"]["1"][2] = 114.99
        self.assertProblem("S1.1 cart, products 1", change)

    def test_a_wrong_expected_order_total(self):
        def change(data):
            data["totals"]["S12.11"]["order"]["U5b-3"][1] = 15.0
        self.assertProblem("S12.11 order, products U5b-3", change)

    def test_a_missing_total(self):
        self.assertProblem("S5.4 cart, products 6", lambda d: d["totals"]["S5.4"]["cart"].pop("6"))

    def test_a_price_that_changed_in_the_catalogue(self):
        def change(catalog):
            product(catalog, "Webcam HD 1080p")["price"] = 49.99
        self.assertProblem("S1.1 cart, products 3", change_catalog=change)

    def test_a_wrong_expected_cart_order_or_address(self):
        self.assertProblem("S5.3: expected cart", lambda d: line(d, "S5.3")["expect"]["cart"].update(A=2))
        self.assertProblem("S2.2: expected orders",
                           lambda d: line(d, "S2.2")["expect"].update(orders=[{"A": 1, "B": 1}]))
        self.assertProblem("S1.2: expected address", lambda d: line(d, "S1.2")["expect"].update(address=True))

    def test_a_click_that_is_missing(self):
        self.assertProblem("S11.3: expected cart", lambda d: line(d, "S11.2")["after"].pop())
        self.assertProblem("S11.4: expected cart", lambda d: line(d, "S11.4").pop("during"))

    def test_two_languages_exchanged_in_any_line(self):
        s = scripts()
        for script in s.data["scripts"].values():
            if script.get("sameTextInAllLanguages"):
                continue
            for entry in script["lines"]:
                right = entry["text"]
                for a, b in (("en", "pt-BR"), ("en", "es"), ("pt-BR", "es")):
                    entry["text"] = {**right, a: right[b], b: right[a]}
                    problems = shop._check_texts(s)
                    self.assertTrue(problems and problems[0].startswith(f"{entry['id']}: the "),
                                    (entry["id"], a, b))
                entry["text"] = right
        self.assertEqual(shop._check_texts(s), [])

    def test_a_phrase_or_question_in_the_wrong_language(self):
        def phrase(data):
            values = data["values"]["3"]["S8"]["phrase"]
            values["es"] = values["pt-BR"]
        self.assertProblem("batch 3 phrase: the es text reads as pt-BR", phrase)

        def question(data):
            texts = data["questions"]["text"]["topic"]
            texts["pt-BR"], texts["es"] = texts["es"], texts["pt-BR"]
        self.assertProblem("question: the pt-BR text reads as es", question)

    def test_the_same_text_for_two_languages(self):
        def change(data):
            text = line(data, "S11.2")["text"]
            text["es"] = text["pt-BR"]
        self.assertProblem("S11.2: two languages have the same text", change)

    def test_a_language_that_names_something_else(self):
        self.assertProblem("S4.1: the languages do not name the same things",
                           lambda d: line(d, "S4.1")["text"].update(es="Agrega 1 {A} y 1 {B}."))

    def test_a_figure_of_the_note_that_no_longer_holds(self):
        self.assertProblem("S10 batch 2: the note states",
                           lambda d: d["values"]["2"]["S10"]["stated"].update(withShipping=139.98))

    def test_a_product_that_is_no_longer_the_cheapest(self):
        def change(catalog):
            product(catalog, "USB-C Hub 7-in-1")["price"] = 19.99
        self.assertProblem("S9 batch 2: the cheapest", change_catalog=change)

    def test_a_product_never_used(self):
        self.assertProblem("products never used", lambda d: d["productSets"].update(
            {"5": ["Fitness Tracker Band", "Wireless Mouse Pro", "Smart Home Hub"]}))

    def test_a_page_that_mentions_what_it_should_not_know(self):
        for name, language, text, topic in (
            ("Mechanical Keyboard K200", "en", "It weighs 750 g.", "weight"),
            ("Smartwatch Series 5", "pt-BR", "Pesa 38 g.", "peso"),
            ("Wireless Mouse Pro", "es", "Fabricado en México.", "país de fabricación"),
            ("Portable SSD 1TB", "en", "Writes at 900 MB/s.", "write speed"),
        ):
            def change(catalog, n=name, lang=language, t=text):
                product(catalog, n)["text"][lang]["description"] += " " + t
            self.assertProblem(f"{name}, {language}: the page mentions '{topic}'", change_catalog=change)

    def test_a_specification_label_nobody_has_read(self):
        def change(catalog):
            product(catalog, "Smartwatch Series 5")["text"]["pt-BR"]["specs"][1]["label"] = "Para"
        self.assertProblem("Smartwatch Series 5: the page's labels changed", change_catalog=change)

    def test_an_answer_that_the_page_does_not_give_any_more(self):
        def change(catalog):
            text = product(catalog, "Fitness Tracker Band")["text"]["es"]
            text["description"] = text["description"].replace("piscina", "playa")
        self.assertProblem("Fitness Tracker Band, es: the page does not say 'puede ir a la piscina'", change_catalog=change)

    def test_a_placeholder_nobody_fills(self):
        def change(data):
            for lang in shop.LANGUAGES:
                line(data, "S5.1")["text"][lang] += " {phrase}"
        self.assertProblem("filled_in: could not be checked", change)

    def test_a_topic_replaced_by_another_changes_the_question(self):
        s = scripts(lambda d: d["questions"]["generalTopicInstead"].update({"Wireless Mouse Pro": "rating"}))
        self.assertEqual(s.questions("en")[45]["topic"], "customer rating")
        self.assertEqual(shop.validate(s), [])

    def test_a_window_that_is_cut_elsewhere(self):
        self.assertProblem("first cuts the thread at S12.6",
                           lambda d: d["scripts"]["S12"].update(windowCutFrom="S12.7"))

    def test_a_broken_file_is_a_problem_not_a_crash(self):
        self.assertProblem("could not be checked", lambda d: line(d, "S1.1").pop("expect"))

    def test_the_command_ends_with_1_on_a_problem(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = os.path.join(folder, "bad.json")
            data = copy.deepcopy(DATA)
            data["totals"]["S1.1"]["cart"]["1"][0] = 1.0
            with open(bad, "w", encoding="utf-8") as f:
                json.dump(data, f)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                self.assertEqual(shop.main(["validate"]), 0)
                self.assertEqual(shop.main(["--data", bad, "validate"]), 1)
            self.assertIn("S1.1", err.getvalue())


class DifferenceTests(unittest.TestCase):
    def setUp(self):
        self.state = played("S4", "1", "en")["S4.4"]["expected"]

    def test_the_address_may_differ_in_case_spaces_and_the_full_stop(self):
        actual = {**self.state, "address": "12 Elm street,  Springfield, IL 62704."}
        self.assertEqual(shop.differences(self.state, actual), [])
        self.assertEqual(shop.differences(self.state, {**self.state, "address": "12 Elm Street"}),
                         ["address"])
        self.assertEqual(shop.differences(self.state, {**self.state, "address": None}), ["address"])

    def test_a_quantity_a_total_or_an_order_is_a_difference(self):
        for key, value in (("total", 1.0), ("shipping", 15), ("subtotal", 1.0)):
            actual = copy.deepcopy(self.state)
            actual["cart"][key] = value
            self.assertEqual(shop.differences(self.state, actual), ["cart"], key)
        actual = copy.deepcopy(self.state)
        actual["cart"]["items"][0]["quantity"] = 3
        self.assertEqual(shop.differences(self.state, actual), ["cart"])
        order = {"lines": self.state["cart"]["items"],
                 **{k: self.state["cart"][k] for k in ("subtotal", "shipping", "total")}}
        self.assertEqual(shop.differences(self.state, {**self.state, "orders": [order]}), ["orders"])

    def test_the_order_of_the_lines_and_the_shape_of_an_order_do_not_count(self):
        after = played("S4", "1", "en")["S4.5"]["expected"]
        order = after["orders"][0]
        stored = {"orderId": "o", "status": "placed", "lines": order["items"][::-1],
                  **{k: order[k] for k in ("subtotal", "shipping", "total")}}
        self.assertEqual(shop.differences(after, {**after, "orders": [stored]}), [])


if __name__ == "__main__":
    unittest.main()
