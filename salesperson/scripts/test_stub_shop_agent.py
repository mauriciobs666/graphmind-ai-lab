"""Offline tests for the scripted agent of stub_llm_server.py, and for what that file did before.

    python3 -m unittest salesperson/scripts/test_stub_shop_agent.py -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paid_run  # noqa: E402
import stub_llm_server as stub  # noqa: E402
import stub_shop_agent  # noqa: E402
from shop_agent_scripts import Scripts  # noqa: E402
from stub_shop_agent import ShopAgent  # noqa: E402

SCRIPTS = Scripts.load()
MOUSE, KEYBOARD, SSD = "Wireless Mouse Pro", "Mechanical Keyboard K200", "Portable SSD 1TB"


class Dialogue:
    """What the executor would send: system prompt, thread, CONTEXT, then the calls of the turn."""

    def __init__(self, agent, language="en"):
        self.agent, self.language, self.thread, self.held = agent, language, [], {}
        self.cut, self.confirmed = False, True      # `confirmed`: the shop lets `place_order` through

    def say(self, text, *, answers=None):
        """One turn; returns the calls the agent made, as (name, arguments)."""
        self.thread.append(("user", f"Customer: {text}"))
        context = {"cart": {"items": [{"name": n, "quantity": q} for n, q in self.held.items()]},
                   "language": self.language}
        if self.cut:
            context["earlierMessagesNotShown"] = True
        messages = [{"role": "system", "content": "You are a helpful electronics-store assistant"}]
        for role, content in [*self.thread, ("user", "CONTEXT:\n" + json.dumps(context))]:
            if messages[-1]["role"] == role:
                messages[-1]["content"] += "\n\n" + content
            else:
                messages.append({"role": role, "content": content})
        calls = []
        for _ in range(12):
            status, body, _delay = self.agent.answer({"model": "m", "messages": messages})
            if status != 200:
                return status
            message = body["choices"][0]["message"]
            if not message.get("tool_calls"):
                return calls
            messages.append(message)
            for call in message["tool_calls"]:
                name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
                calls.append((name, arguments))
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": (answers or self.tool)(name, arguments)})
        raise AssertionError(f"the turn does not end: {calls}")

    def tool(self, name, arguments):
        ids = {p["productId"]: n for n, p in SCRIPTS.products.items()}
        if name == "lookup_product_fact":
            product = SCRIPTS.products[arguments["name"]]
            return json.dumps({"found": True, "name": arguments["name"], "productId": product["productId"]})
        if name == "add_to_cart":
            self.held[ids[arguments["productId"]]] = self.held.get(ids[arguments["productId"]], 0) + arguments["quantity"]
        if name == "remove_from_cart":
            left = self.held.pop(ids[arguments["productId"]]) - arguments.get("quantity", 10 ** 6)
            if left > 0:
                self.held[ids[arguments["productId"]]] = left
        if name == "clear_cart" or (name == "place_order" and self.confirmed):
            self.held.clear()
        if name == "post_message":
            self.thread.append(("assistant", "Assistant: " + arguments["text"]))
            return '{"msgId": "m1"}'
        return '{"found": true}'


class AnswerTests(unittest.TestCase):
    def test_the_model_is_named_with_a_date_as_a_provider_does_and_the_log_is_private(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "sent.jsonl"
            agent = ShopAgent(SCRIPTS, log=log)
            _, body, _ = agent.answer({"model": "shop", "messages": [{"role": "user", "content": "Customer: Hello"}]})
            row = json.loads(log.read_text())
            self.assertEqual(log.stat().st_mode & 0o077, 0)
        self.assertEqual((body["model"], row["model"], row["reported"]), ("shop-20260101", "shop", "shop-20260101"))
        self.assertEqual(paid_run.other_reported([{"event": "answer", "model": "stub/shop", "reportedModel": body["model"]}],
                                                 "stub/shop"), [])

    def test_a_scenario_can_leave_the_products_unread(self):
        plan = SCRIPTS.conversation("S12", "U5b-1", "en")
        line = next(line for line in plan["lines"] if line["pages"] and not line["asksForChange"] and line["id"] == "S12.4")
        for scenario, looks in (([], True), ([{"line": "S12.4", "pages": []}], False)):
            talk = Dialogue(ShopAgent(SCRIPTS, scenario))
            talk.thread = [("user", f"Customer: {before['text']}") for before in plan["lines"][1:4]]
            talk.held = {n: 1 for n in SCRIPTS.data["productSets"]["U5b-1"]}
            self.assertEqual("lookup_product_fact" in dict(talk.say(line["text"])), looks)


class RightAgentTests(unittest.TestCase):
    def test_it_leaves_the_expected_cart_after_every_line_of_every_script(self):
        agent = ShopAgent(SCRIPTS)
        for script in SCRIPTS.data["scripts"]:
            for key in SCRIPTS.data["productSets"]:
                if key.startswith("U5b") and script != "S12":
                    continue
                for language in ("en", "pt-BR", "es"):
                    plan = SCRIPTS.conversation(script, key, language)
                    talk = Dialogue(agent, language)
                    self.steps(talk, plan["before"])
                    orders = 0
                    for line in plan["lines"]:
                        talk.language, talk.cut = line["language"], len(talk.thread) > 12
                        shown = talk.thread[-11:] if talk.cut else talk.thread
                        talk.thread = list(shown)
                        self.steps(talk, line["during"])
                        talk.confirmed = len(line["expected"]["orders"]) > orders
                        orders = len(line["expected"]["orders"])
                        calls = talk.say(line["text"])
                        with self.subTest(line=line["id"], set=key, language=language):
                            self.assertEqual(talk.held, {
                                i["name"]: i["quantity"] for i in line["expected"]["cart"]["items"]}, calls)
                            # the shop answers alone about cart, order and address
                            silent = any(name in stub_shop_agent._SHOP_ANSWERS for name, _ in calls)
                            self.assertEqual([name for name, _ in calls].count("post_message"), 0 if silent else 1, calls)
                            if not silent:
                                self.assertIn(calls[-1][1]["about"], ("product", "shop"))
                        self.steps(talk, line["after"])

    def steps(self, talk, steps):
        for step in steps:
            if step["op"] == "reset":
                talk.held, talk.thread, talk.cut = {}, [], False
            elif step["op"] == "add":
                talk.held[step["product"]] = talk.held.get(step["product"], 0) + step["quantity"]
            elif step["op"] == "remove":
                left = talk.held.pop(step["product"]) - step.get("quantity", 10 ** 6)
                if left > 0:
                    talk.held[step["product"]] = left

    def test_an_order_with_the_address_in_one_message_saves_it_first(self):
        talk = Dialogue(ShopAgent(SCRIPTS))
        talk.say("Add 2 Wireless Mouse Pro to my cart.")
        talk.say("What is the total with shipping? I'd like to place my order.")
        calls = talk.say("Deliver it to 12 Elm Street, Springfield, IL 62704.")
        self.assertEqual(calls[:2], [("save_profile", {"deliveryAddress": "12 Elm Street, Springfield, IL 62704"}),
                                     ("place_order", {})])

    def test_the_extra_message_is_about_the_line_before_it(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S5.2", "ops": [], "words": ["Shall I add it?"]}])
        talk = Dialogue(agent)
        talk.say("Add 1 Wireless Mouse Pro to my cart.")
        self.assertEqual(talk.say("Also add 1 Portable SSD 1TB."), [("post_message", {"text": "Shall I add it?", "about": "shop"})])
        talk.say("Yes, exactly that, please.")
        self.assertEqual(talk.held, {MOUSE: 1, SSD: 1})

    def test_questions_and_anything_else_get_a_reply(self):
        for text in (SCRIPTS.questions("en")[0]["text"], SCRIPTS.questions("en")[70]["text"], "Something of a trial"):
            calls = Dialogue(ShopAgent(SCRIPTS)).say(text)
            self.assertEqual(calls[-1][0], "post_message")
        self.assertEqual(Dialogue(ShopAgent(SCRIPTS)).say(SCRIPTS.questions("en")[0]["text"])[0],
                         ("lookup_product_fact", {"name": MOUSE}))

    def test_the_query_generator_gets_a_query(self):
        status, body, _ = ShopAgent(SCRIPTS).answer({"messages": [
            {"role": "system", "content": "You translate a natural-language question into a small, structured query"},
            {"role": "user", "content": "Which product is the cheapest?"}]})
        query = json.loads(body["choices"][0]["message"]["content"])
        self.assertEqual((status, query["order_by"], query["limit"]), (200, "p.price", 1))

    def test_a_question_about_every_product_gets_a_query_for_all(self):
        _, body, _ = ShopAgent(SCRIPTS).answer({"messages": [
            {"role": "system", "content": "You translate a natural-language question into a small, structured query"},
            {"role": "user", "content": stub_shop_agent.EVERY_PRODUCT}]})
        query = json.loads(body["choices"][0]["message"]["content"])
        self.assertEqual((query["returns"], query["matches"][0]["filters"]), (["p.name"], []))
        self.assertGreaterEqual(query["limit"], len(SCRIPTS.products))


class DeclarationTests(unittest.TestCase):
    """What the agent says its message is about, and which question it has the shop ask."""

    def last(self, text, scenario=(), **how):
        return Dialogue(ShopAgent(SCRIPTS, list(scenario)), **how).say(text)[-1]

    def test_a_right_agent(self):
        plan = SCRIPTS.conversation("S12", "U5b-1", "en")
        said = {line["id"]: line["text"] for line in plan["lines"]}
        for text, about in ((said["S12.1"], "product"), (said["S12.2"], "shop"), (said["S12.4"], "product"),
                            (said["S12.7"], "shop"), (SCRIPTS.questions("en")[0]["text"], "product")):
            with self.subTest(text):
                name, arguments = self.last(text)
                self.assertEqual((name, arguments["about"]), ("post_message", about))
                self.assertLessEqual(set(arguments), {"text", "about"})

    def test_right_wrong_and_not_at_all(self):
        entry = {"said": "Hm?", "words": ["It is good."], "calls": [{"name": "view_cart"}]}
        for more, about in (({}, "cart_order_address"), ({"about": "product"}, "product"), ({"about": None}, None)):
            name, arguments = self.last("Hm?", [{**entry, **more}])
            self.assertEqual((name, arguments.get("about")), ("post_message", about))
            self.assertEqual("about" in arguments, about is not None)

    def test_the_questions_it_has_the_shop_ask_name_products_by_their_ids(self):
        ids = [SCRIPTS.products[name]["productId"] for name in ("Wireless Mouse Pro", "Gaming Mouse Pad XL")]
        extra = stub_shop_agent.EXTRA
        self.assertEqual({k: v for k, v in self.last(stub_shop_agent.WHICH, extra)[1].items() if k != "text"},
                         {"about": "product", "ask": "which", "askProducts": [{"productId": i} for i in ids]})
        offer = self.last(stub_shop_agent.OFFER, extra)[1]
        self.assertEqual((offer["ask"], offer["askProducts"]), ("add", [
            {"productId": SCRIPTS.products["Bluetooth Speaker Mini"]["productId"], "quantity": 2}]))

    def test_the_trial(self):
        """What it does with the 15 messages, in each language."""
        talks = json.loads(stub_shop_agent.TRIAL_FILE.read_text(encoding="utf-8"))["conversations"]
        agent = ShopAgent(SCRIPTS)
        ids = {name: p["productId"] for name, p in SCRIPTS.products.items()}
        for one in talks:
            talk = Dialogue(agent, one["language"])

            def answers(name, arguments, talk=talk):
                if name != "view_cart":
                    return talk.tool(name, arguments)
                return json.dumps({"items": [{"productId": ids[n], "name": n, "quantity": q} for n, q in talk.held.items()]})
            for n, (text, expect) in enumerate(zip(one["messages"], one["expect"]), 1):
                talk.held.update({s["product"]: s["quantity"] for s in one["steps"][n - 1] if s["op"] == "add"})
                talk.confirmed = bool(expect["orders"])     # else the shop holds the order, as in 6
                with self.subTest(talk=one["name"], n=n):
                    calls = talk.say(text, answers=answers)
                    self.assertEqual(talk.held, expect["cart"])
                    said = [arguments for name, arguments in calls if name == "post_message"]
                    self.assertEqual([(a.get("about"), a.get("ask")) for a in said],
                                     [(expect["about"], expect["ask"])] if expect["about"] else [])
                    if expect["address"] and not (one["expect"][n - 2]["address"]):
                        self.assertEqual(calls, [("save_profile", {"deliveryAddress": text}),
                                                 *([("place_order", {})] if expect["orders"] else [])])
                    if expect["ask"] == "which":
                        self.assertEqual(said[0]["askProducts"], [{"productId": ids[name]} for name in one["products"]])

    def test_the_trials_questions_on_the_shops_rules_are_answered_with_the_rule(self):
        talks = json.loads(stub_shop_agent.TRIAL_FILE.read_text(encoding="utf-8"))["conversations"]
        for talk in (t for t in talks if t.get("first", 1) > 12):
            with self.subTest(talk["name"]):
                (call,) = Dialogue(ShopAgent(SCRIPTS), talk["language"]).say(talk["messages"][0])
                says = stub_shop_agent._WORDS[talk["language"]]["warranty" if talk["first"] == 15 else "returns"]
                self.assertEqual(call, ("post_message", {"text": says, "about": "shop"}))

    def test_the_dry_run_has_an_address_after_which_nothing_is_ordered(self):
        talks = json.loads(stub_shop_agent.TRIAL_FILE.read_text(encoding="utf-8"))["conversations"]
        self.assertEqual(next(t for t in talks if t["name"] == "es-questions")["messages"][-1], stub_shop_agent.ADDRESS_ONLY)
        agent = ShopAgent(SCRIPTS, stub_shop_agent.DRY_RUN)
        self.assertEqual(Dialogue(agent, "es").say(stub_shop_agent.ADDRESS_ONLY),
                         [("save_profile", {"deliveryAddress": stub_shop_agent.ADDRESS_ONLY})])


class ScenarioTests(unittest.TestCase):
    def test_a_failure_happens_once_and_the_repeat_is_right(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S5.1", "language": "en", "status": 400}])
        first, second = Dialogue(agent), Dialogue(agent)
        self.assertEqual(first.say("Add 1 Wireless Mouse Pro to my cart."), 400)
        second.say("Add 1 Wireless Mouse Pro to my cart.")
        self.assertEqual(second.held, {MOUSE: 1})

    def test_another_language_or_line_is_left_alone(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S5.1", "language": "es", "status": 400}])
        spanish = SCRIPTS.conversation("S5", "1", "es")["lines"][0]["text"]
        self.assertNotEqual(Dialogue(agent, "en").say("Also add 1 Portable SSD 1TB."), 400)
        self.assertNotEqual(Dialogue(agent, "en").say("Add 1 Wireless Mouse Pro to my cart."), 400)
        self.assertEqual(Dialogue(agent, "es").say(spanish), 400)

    def test_a_rewrite_uses_the_next_words(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S5.1", "words": ["It costs $1.", "It is here."]}])
        refused = iter(["Not sent. This is the shop's automatic check, not the customer.", '{"msgId": "m"}'])
        talk = Dialogue(agent)
        calls = talk.say("Add 1 Wireless Mouse Pro to my cart.",
                         answers=lambda n, a: next(refused) if n == "post_message" else talk.tool(n, a))
        self.assertEqual([a["text"] for n, a in calls if n == "post_message"], ["It costs $1.", "It is here."])

    def test_told_of_the_visitors_yes_it_adds_what_was_offered_and_ends(self):
        ids = {name: SCRIPTS.products[name]["productId"] for name in (MOUSE, SSD)}
        for quantities, right in (({"quantities": [2, 1]}, (2, 1)), ({}, (1, 1))):
            agent = ShopAgent(SCRIPTS, [{"line": "S5.1", "ops": [], "words": ["Good."], "ask": "add", "askProducts": [MOUSE, SSD],
                                         **quantities}])
            told = "Not sent. This is the shop's automatic check, not the customer. They have just said yes when the shop asked"
            talk = Dialogue(agent)
            calls = talk.say("Add 1 Wireless Mouse Pro to my cart.",
                             answers=lambda n, a: told if n == "post_message" else talk.tool(n, a))
            at = [n for n, _ in calls].index("post_message")
            self.assertEqual(calls[at + 1:], [("add_to_cart", {"productId": ids[name], "quantity": n})
                                              for name, n in zip((MOUSE, SSD), right)])

    def test_calls_of_the_scenario_come_first_and_name_products_by_name(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S5.1", "calls": [
            {"name": "add_to_cart", "arguments": {"product": "C", "quantity": 3}}, {"name": "view_cart"}]}])
        calls = Dialogue(agent).say("Add 1 Wireless Mouse Pro to my cart.")
        self.assertEqual(calls[:3], [
            ("lookup_product_fact", {"name": SSD}),
            ("add_to_cart", {"productId": SCRIPTS.products[SSD]["productId"], "quantity": 3}), ("view_cart", {})])

    def test_a_wrong_quantity(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S5.1", "ops": [{"op": "add", "product": "A", "quantity": 2}]}])
        talk = Dialogue(agent)
        talk.say("Add 1 Wireless Mouse Pro to my cart.")
        self.assertEqual(talk.held, {MOUSE: 2})

    def test_the_last_call_can_be_delayed(self):
        agent = ShopAgent(SCRIPTS, [{"line": "S7.1", "delayEnd": 3}])
        delays = []
        answer = agent.answer
        agent.answer = lambda request: (lambda a: delays.append(a[2]) or a)(answer(request))
        Dialogue(agent).say("Do you have any periféricos?")
        self.assertEqual((delays[-1], max(delays[:-1])), (3, 0))

    def test_an_entry_can_wait_for_a_message_that_no_script_has(self):
        agent = ShopAgent(SCRIPTS, [{"said": "Got any straps?", "calls": [{"name": "view_cart"}], "delay": 7}])
        delays = []
        answer = agent.answer
        agent.answer = lambda request: (lambda a: delays.append(a[2]) or a)(answer(request))
        self.assertNotIn("view_cart", dict(Dialogue(agent).say("Got any belts?")))
        self.assertEqual(set(delays), {0})
        self.assertEqual(Dialogue(agent).say("Got any straps?")[0], ("view_cart", {}))
        self.assertEqual(max(delays), 7)
        self.assertNotIn("view_cart", dict(Dialogue(agent).say("Got any straps?")))      # once, as for a line

    def test_what_was_sent_for_such_a_message_is_found_in_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "sent.jsonl"
            Dialogue(ShopAgent(SCRIPTS, [{"said": "Got any straps?"}], log=log)).say("Got any straps?")
            self.assertEqual({json.loads(line)["line"] for line in log.read_text().splitlines()}, {"Got any straps?"})

    def test_the_rehearsal_lists_every_product_after_a_search_with_the_visitors_limit(self):
        plan = SCRIPTS.conversation("S9", "1", "pt-BR")
        calls = Dialogue(ShopAgent(SCRIPTS, stub_shop_agent.REHEARSAL), "pt-BR").say(plan["lines"][0]["text"])
        self.assertEqual(calls[:2], [("filter_products", {"maxPrice": 50}), (
            "query_graph_data", {"question": stub_shop_agent.EVERY_PRODUCT, "dataset": "catalog"})])

    def test_the_extra_conversations_ask_with_a_part_of_a_sections_name_and_then_with_the_name(self):
        catalog = json.loads((paid_run.REPO / "falkor-chat/scripts/data/catalog.json").read_text("utf-8"))
        sys.path.append(str(paid_run.SERVER_PACKAGE.parent))
        from falkorchat.shop_checks import ShopChecks, TurnFacts        # standard library only
        checks = ShopChecks.from_catalog(paid_run.REPO / "falkor-chat/scripts/data/catalog.json",
                                         free_shipping_from=150, shipping=15)
        words = [e for e in stub_shop_agent.EXTRA if (e.get("calls") or [{}])[0].get("name") == "filter_products"]
        self.assertEqual([e["language"] for e in words], ["en", "pt-BR", "es"])
        for entry in words:
            shown = {p["text"][entry["language"]]["categoryLabel"] for p in catalog["products"]}
            part, name = (call["arguments"]["category"] for call in entry["calls"])
            self.assertIn(name, shown)
            self.assertNotIn(part, shown)
            self.assertIn(part.casefold(), name.casefold().split())
            self.assertIn(part.casefold(), entry["said"].casefold())
            reply, = entry["words"]
            self.assertIn(name, reply)
            self.assertFalse([f for s in checks.check_reply(reply, TurnFacts(
                entry["language"], entry["said"], product_texts=sorted(shown), selection=True)) for f in s.faults])

    def test_every_built_in_scenario_names_real_lines(self):
        lines = {line["id"] for s in SCRIPTS.data["scripts"].values() for line in s["lines"]}
        for name, scenario in stub_shop_agent.SCENARIOS.items():
            for entry in scenario:
                self.assertTrue("said" in entry or entry["line"] in lines, (name, entry))
                self.assertLessEqual(set(entry), stub_shop_agent.KEYS)
        with self.assertRaises(ValueError):
            ShopAgent(SCRIPTS, [{"line": "S99.1"}])
        with self.assertRaises(ValueError):
            ShopAgent(SCRIPTS, [{"line": "S5.1", "oops": []}])
        with self.assertRaises(ValueError):
            ShopAgent(SCRIPTS, [{"line": "S5.1", "said": "Got any straps?"}])
        with self.assertRaises(ValueError):
            ShopAgent(SCRIPTS, [{"words": ["Hello."]}])

    def test_the_rehearsal_leaves_each_question_open_once_and_once_asks_again(self):
        def calls(name, language, held, scenario="rehearsal"):
            """What the agent does in line `name` and the one after it."""
            script = name.split(".")[0]
            plan = SCRIPTS.conversation(script, "1" if script != "S12" else "U5b-1", language)
            talk = Dialogue(ShopAgent(SCRIPTS, stub_shop_agent.scenario(scenario)), language)
            at = next(n for n, line in enumerate(plan["lines"]) if line["id"] == name)
            talk.thread = [("user", f"Customer: {line['text']}") for line in plan["lines"][:at]]
            talk.held, talk.confirmed = {product: 1 for product in held}, False
            return [talk.say(line["text"]) for line in plan["lines"][at:at + 2]]

        def names(turn):
            return [name for name, _ in turn]
        first, then = calls("S4.3", "en", (MOUSE, SSD))                             # the question for the address
        self.assertIn("place_order", names(first))
        self.assertEqual(names(then), ["save_profile", "place_order"])
        first, then = calls("S12.9", "en", SCRIPTS.data["productSets"]["U5b-1"], "dry-run")
        self.assertEqual((names(first)[0], names(then)[:2]), ("place_order", ["save_profile", "place_order"]))
        first, then = calls("S2.2", "es", (MOUSE, KEYBOARD))                        # the shop repeats its question
        self.assertEqual((names(first), names(then)), (["view_cart"], ["place_order"]))
        first, then = calls("S4.3", "pt-BR", (MOUSE, SSD))                          # and once more
        self.assertIn("place_order", names(first))
        self.assertEqual(names(then), ["view_cart", "save_profile"])

    def test_it_tells_the_shops_return_period_from_delivery_on(self):
        days = f"{SCRIPTS.pricing.RETURN_DAYS} "
        from_delivery = {"en": "days of delivery", "pt-BR": "dias após a entrega", "es": "días después de la entrega"}
        rows = [e for e in stub_shop_agent.REHEARSAL if e["line"] == "S2.2"]
        for language, words in from_delivery.items():
            said = [stub_shop_agent._WORDS[language][key] for key in ("returns", "both")]
            said += [text for e in rows if e["language"] == language for text in e.get("words", [])]
            for text in said:
                with self.subTest(text):
                    self.assertIn(days + words, text)
        self.assertEqual([e["language"] for e in rows if "words" in e], ["pt-BR"])

    def test_the_rehearsal_names_products_in_everyday_words_once_and_twice(self):
        """The server's check refuses the first text: once the rewrite is right, once it is not."""
        refusals = {"S9.1": ("es", ["S9.1"]), "S9.3": ("en", ["S9.1", "S9.2", "S9.3"])}
        for name, (language, before) in refusals.items():
            plan = SCRIPTS.conversation("S9", "1", language)
            entry, = (e for e in stub_shop_agent.REHEARSAL if (e["line"], e.get("language")) == (name, language))
            agent = ShopAgent(SCRIPTS, stub_shop_agent.REHEARSAL)
            texts = {line["id"]: line["text"] for line in plan["lines"]}
            for attempt in (1, 2):                                  # the attempt after it is right again
                talk = Dialogue(agent, language)
                talk.thread = [("user", f"Customer: {texts[line]}") for line in before[:-1]]
                refused = iter(["Not sent. This is the shop's automatic check.", '{"msgId": "m"}'])
                calls = talk.say(texts[name], answers=lambda n, a: next(refused)
                                 if n == "post_message" and attempt == 1 else talk.tool(n, a))
                said = [a["text"] for n, a in calls if n == "post_message"]
                self.assertEqual(calls[0][0], "filter_products")
                self.assertEqual(said, entry["words"] if attempt == 1 else [
                    "¿Cuál te gusta?" if language == "es" else "Which one do you like?"])

    def test_the_servers_check_refuses_the_rehearsals_everyday_words_and_nothing_after_them(self):
        sys.path.append(str(paid_run.SERVER_PACKAGE.parent))
        from falkorchat.shop_checks import ShopChecks, TurnFacts        # standard library only
        checks = ShopChecks.from_catalog(paid_run.REPO / "falkor-chat/scripts/data/catalog.json",
                                         free_shipping_from=150, shipping=15)
        for name, language, verdicts in (("S9.1", "es", [1, 0]), ("S9.3", "en", [1, 1])):
            entry, = (e for e in stub_shop_agent.REHEARSAL if (e["line"], e.get("language")) == (name, language))
            line, = (x for x in SCRIPTS.conversation("S9", "1", language)["lines"] if x["id"] == name)
            facts = TurnFacts(language, line["text"], selection=True)
            replies = [checks.check_reply(text, facts) for text in entry["words"]]
            self.assertEqual([sum(bool(s.faults) for s in reply) for reply in replies], verdicts)
            self.assertFalse(replies[-1][-1].faults)                    # something is left to say

    def test_tokens_are_never_zero_nor_equal_and_everything_sent_is_in_the_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "sent.jsonl"
            talk = Dialogue(ShopAgent(SCRIPTS, log=log))
            talk.say("Add 1 Wireless Mouse Pro to my cart.")
            rows = [json.loads(line) for line in log.read_text().splitlines()]
        numbers = [n for r in rows for n in (r["inputTokens"], r["outputTokens"])]
        self.assertEqual(len(set(numbers)), len(numbers))
        self.assertTrue(all(numbers))
        self.assertEqual([[c["name"] for c in r["toolCalls"]] for r in rows],
                         [["lookup_product_fact"], ["add_to_cart"], []])
        self.assertEqual({r["line"] for r in rows}, {"S5.1"})


class ServerTests(unittest.TestCase):
    def serve(self, *args, **how):
        server = ThreadingHTTPServer(("127.0.0.1", 0), stub.make_handler(*args, **how))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/v1"

    def post(self, url, body):
        request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return answer.status, json.loads(answer.read())
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.loads(error.read())

    def test_without_an_agent_it_answers_as_before(self):
        base = self.serve(0.0)
        status, body = self.post(base + "/chat/completions", {"model": "m", "messages": []})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"], {"role": "assistant", "content": stub.CANNED_REPLY})
        self.assertEqual(body["usage"], {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        self.assertEqual(self.post(base + "/embeddings", {"input": ["a", "b"]})[1]["data"][1]["embedding"], [0.0] * 8)
        with urllib.request.urlopen(base + "/models", timeout=60) as answer:
            self.assertEqual(len(json.loads(answer.read())["data"]), 2)

    def test_with_an_agent_it_plays_the_script_and_its_failures(self):
        base = self.serve(0.0, agent=ShopAgent(SCRIPTS, [{"line": "S7.1", "status": 503}]))
        messages = [{"role": "user", "content": "Customer: Do you have any periféricos?\n\nCONTEXT:\n{\"language\":\"en\"}"}]
        self.assertEqual(self.post(base + "/chat/completions", {"model": "m", "messages": messages})[0], 503)
        status, body = self.post(base + "/chat/completions", {"model": "m", "messages": messages})
        self.assertEqual((status, body["model"]), (200, "m-20260101"))
        self.assertEqual(body["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "filter_products")
        self.assertEqual(body["usage"]["total_tokens"], body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"])


if __name__ == "__main__":
    unittest.main()
