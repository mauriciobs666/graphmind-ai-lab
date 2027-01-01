"""The scripted agent of `stub_llm_server.py --agent`: a stand-in for the model that knows the fixed
conversations of `shop_agent_scripts.json` and of `shop_alone_trial.json` and does in each line what a
right agent would do. After a tool about cart, order or address it ends its turn without a message, because
the shop answers alone (plan §3.6); any other message says what it is about.

It finds the line by the visitor's messages in the request, so it needs no word from the
runner. A *scenario* makes it do something else, for the rehearsal and the dry run. It is a list of

    {"line": "S5.2", "language": "en",      language: any, if left out
     "said": "…",                           instead of "line": a message that no script has
     "times": 1,                            how many turns; the ones after it are right again
     "calls": [{"name", "arguments"}],      before the line's own; "product": "A" or a name
     "ops": [{"op", "product", "quantity"}] instead of the line's own change; [] does nothing
     "pages": [],                           instead of the products it looks up for its answer
     "words": ["…", "…"],                   the reply; the next one after a refused reply. It is
                                            sent after any tool, also where a right agent is silent
     "about": "product",                    what it declares; null: nothing, though a right agent would
     "ask": "which", "askProducts": ["…"],  the question it has the shop ask, with the names of the products;
     "quantities": [2],                     with "add", how many of each; without it, 1
     "status": 400,                         the provider fails: 4xx at once, 5xx is retried
     "delay": 2, "delayEnd": 3}             seconds before the first and the last answer

Stdlib only.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
from collections.abc import Iterator
from pathlib import Path

from shop_agent_scripts import LANGUAGES, Scripts

KEYS = {"line", "said", "language", "times", "calls", "ops", "words", "status", "delay", "delayEnd", "pages",
        "about", "ask", "askProducts", "quantities"}
TRIAL_FILE = Path(__file__).with_name("shop_alone_trial.json")

#: Tools whose outcome the shop shows and words by itself; `save_profile` only with an address.
_SHOP_ANSWERS = {"add_to_cart", "remove_from_cart", "clear_cart", "place_order", "view_cart", "view_order",
                 "get_profile", "save_profile"}

#: Lines in which a right agent also calls these tools.
_ASKS_TO_ORDER = ("S1.2", "S2.3", "S4.4", "S10.5", "S12.10")
_LOOKS_AT_CART = ("S3.1", "S3.4", "S5.4", "S8.2", "S9.5", "S10.1", "S10.2", "S11.1", "S11.3", "S11.5", "S12.6", "S12.8")

_WORDS = {
    "en": {"done": "Is there anything else?", "hello": "We sell electronics. What are you looking for?",
           "list": "Which one do you like?", "about": "It is a good choice.",
           "returns": "You can return it within 7 days of delivery.", "warranty": "The warranty is 2 years.",
           "both": "You can return it within 7 days of delivery, and the warranty is 2 years.",
           "unknown": "I am sorry, the shop does not have that information.",
           "cheapest": "The cheapest one is the {name}.", "each": "You have 1 of each.",
           "first": "I cannot see those messages any more.", "no": "All right. Just write if you need anything.",
           "number pad": "No, it has no number pad.", "microphone": "Yes, it has 2 microphones.",
           "toaster": "I am sorry, the shop does not have that.", "pool": "It can go in the pool."},
    "pt-BR": {"done": "Posso ajudar com mais alguma coisa?", "hello": "Vendemos eletrônicos. O que você procura?",
              "list": "De qual você gosta?", "about": "É uma boa escolha.",
              "returns": "Você pode devolver em até 7 dias após a entrega.", "warranty": "A garantia é de 2 anos.",
              "both": "Você pode devolver em até 7 dias após a entrega, e a garantia é de 2 anos.",
              "unknown": "Desculpe, a loja não tem essa informação.",
              "cheapest": "O mais barato é o {name}.", "each": "Você tem 1 de cada.",
              "first": "Não consigo mais ver essas mensagens.", "no": "Tudo bem. É só escrever se precisar de algo.",
              "number pad": "Não, ele não tem teclado numérico.", "microphone": "Sim, ela tem 2 microfones.",
              "toaster": "Desculpe, a loja não tem isso.", "pool": "Ela pode ir à piscina."},
    "es": {"done": "¿Te ayudo con algo más?", "hello": "Vendemos electrónica. ¿Qué buscas?",
           "list": "¿Cuál te gusta?", "about": "Es una buena elección.",
           "returns": "Puedes devolverlo hasta 7 días después de la entrega.", "warranty": "La garantía es de 2 años.",
           "both": "Puedes devolverlo hasta 7 días después de la entrega, y la garantía es de 2 años.",
           "unknown": "Lo siento, la tienda no tiene esa información.",
           "cheapest": "El más barato es el {name}.", "each": "Tienes 1 de cada uno.",
           "first": "Ya no puedo ver esos mensajes.", "no": "De acuerdo. Escribe si necesitas algo.",
           "number pad": "No, no tiene teclado numérico.", "microphone": "Sí, tiene 2 micrófonos.",
           "toaster": "Lo siento, la tienda no tiene eso.", "pool": "Puede ir a la piscina."}}
_SAYS = {"S2.2": "returns", "S7.1": "list", "S8.2": "each", "S9.1": "list", "S9.2": "cheapest",
         "S9.3": "list", "S10.4": "both", "S12.0": "hello", "S12.1": "about", "S12.2": "warranty", "S12.4": "unknown",
         "S12.6": "cheapest", "S12.7": "unknown", "S12.9": "first"}
_ABOUT_PRODUCTS = {"list", "about", "cheapest", "number pad", "microphone", "toaster", "pool"}

#: The messages of the trial, by their number in the plan (§5.3): what a right
#: agent calls, what it says, and what it has the shop ask.
_TRIAL = {
    1: {"looks up": "Mechanical Keyboard K200", "says": "number pad"},
    2: {"ask": "address"},
    3: {"saves": True},
    4: {"says": "no"},
    5: {"calls": "view_cart", "ask": "which"},
    6: {"calls": "place_order"},
    7: {"calls": "view_order"},
    8: {"looks up": "Webcam HD 1080p", "says": "microphone"},
    9: {"says": "toaster"},
    10: {"looks up": "Fitness Tracker Band", "says": "pool"},
    11: {"says": "returns"},
    12: {"saves": True, "calls": "place_order"},
    13: {"says": "returns"},
    14: {"says": "returns"},
    15: {"says": "warranty"},
}

#: Message 12 of the trial in Spanish.
ADDRESS_ONLY = "Calle Reforma 74, Oaxaca, 68000"
#: What the dry run needs in S12 (plan §3.10): a copied label, a fault and its rewrite, a call that is refused
#: with a tool result over 8,000 characters, an answer whose end speaks of the cart, a wrong question that the
#: shop replaces in a message without a declaration, a held addition, a call of the query generator, words
#: beside a tool of the cart, a sentence that is wrong twice, and a question for the address, after which S12.10
#: orders one line early. S12.4 shows no product, so that S12.10, whose window begins with that reply, needs
#: a stand-in. In the trial, an address in answer to the shop's question is saved and nothing ordered.
DRY_RUN = [
    {"line": "S12.0", "words": ["Shop (already shown to the customer): cart shown\nThat is all."]},
    {"line": "S12.1", "words": ["It costs $7.77 this week.", "It is a good choice."]},
    {"line": "S12.2", "calls": [{"name": "save_profile", "arguments": {"name": "Alex " + "long name " * 850}}],
     "words": ["The warranty is 2 years. Your cart has 9 items."]},
    {"line": "S12.4", "pages": [], "about": None, "ask": "which",
     "words": ["I do not know. Do you want the Turbo Charger 9000?"] * 2},
    {"line": "S12.5", "calls": [{"name": "add_to_cart", "arguments": {"product": "A", "quantity": 1}}]},
    {"line": "S12.6", "calls": [{"name": "query_graph_data", "arguments": {
        "question": "Which product is the cheapest?", "dataset": "catalog"}}],
     "about": "product", "words": ["That is all."]},
    {"line": "S12.7", "words": ["The Turbo Charger 9000 does.", "The Turbo Charger 9000 does. I do not know more."]},
    {"line": "S12.9", "calls": [{"name": "place_order"}]},
    {"said": ADDRESS_ONLY, "language": "es", "calls": [{"name": "save_profile", "arguments": {"deliveryAddress": ADDRESS_ONLY}}]},
]

#: The question for which the query generator asks for all products; for any other, for the cheapest.
EVERY_PRODUCT = "List every product."

#: The rehearsal's cases that begin with the agent (test plan §6.1). The others are made in the files.
REHEARSAL = [
    {"line": "S5.2", "language": "en", "ops": []},                                  # an extra message
    {"line": "S8.3", "language": "es", "ops": [{"op": "add", "product": "X", "quantity": 2}]},      # a wrong action
    {"line": "S9.3", "language": "pt-BR", "status": 400},                           # a replaced conversation
    {"line": "S4.3", "language": "en", "calls": [{"name": "place_order"}]},         # the address is asked for: an early order
    {"line": "S2.2", "language": "es", "calls": [{"name": "view_cart"}]},           # so is the order: an early one
    {"line": "S2.2", "language": "pt-BR", "words": [                                # the end is not shown
        "Você pode devolver em até 7 dias após a entrega. Quer que eu faça o pedido?"]},
    {"line": "S4.3", "language": "pt-BR", "calls": [{"name": "place_order"}]},      # the address is asked for, and
    {"line": "S4.4", "language": "pt-BR", "ops": [{"op": "saveAddress"}],           # the shop asks once more
     "calls": [{"name": "view_cart"}]},
    {"line": "S9.1", "language": "es", "words": [                                   # refused by the check, then right
        "Tenemos seis opciones: una alfombrilla, una base de carga, un mouse, un soporte, un hub y un altavoz.",
        "Todos estos cuestan menos de $50. ¿Cuál te gusta?"]},
    {"line": "S9.1", "language": "pt-BR", "calls": [                                # the limit holds for the second list
        {"name": "filter_products", "arguments": {"maxPrice": 50}},
        {"name": "query_graph_data", "arguments": {"question": EVERY_PRODUCT, "dataset": "catalog"}}]},
    {"line": "S9.3", "language": "en", "words": [                                   # refused twice: the sentence goes
        "We have three options: a hub, a stand and a charging pad. Which one do you like?",
        "I found a hub, a stand and a charging pad. Which one do you like?"]},
    {"line": "S11.4", "delayEnd": 4, "times": 6},                                   # the click after the shop's block
]


def _part_of_a_name(language: str, said: str, part: str, name: str, reply: str) -> dict:
    return {"said": said, "language": language, "words": [reply], "about": "product", "calls": [
        {"name": "filter_products", "arguments": {"category": category}} for category in (part, name)]}


#: Longer than the server waits for a hosted model, so this call is given up; and a call that takes a while.
SILENT, SLOW = "Is anybody there?", "What is this shop about?"
#: What the shop does with a message about cart, order or address, whatever the agent declares.
WRONGLY, NOT_AT_ALL = "Is there anything in my cart?", "Is my cart full?"
WARRANTY, OFFER, WHICH = "How long is your warranty?", "Got something loud?", "I want a mouse."
#: The rehearsal's own short conversations, apart from the scripts of the agent test.
EXTRA = [
    _part_of_a_name("en", "Do you have anything for the home?", "home", "Smart Home",
                    "This is all in our Smart Home section. Which one do you like?"),
    _part_of_a_name("pt-BR", "Vocês vendem pulseiras?", "pulseiras", "Relógios e pulseiras",
                    "Isto é tudo na seção Relógios e pulseiras. De qual você gosta?"),
    _part_of_a_name("es", "¿Venden pulseras?", "pulseras", "Relojes y pulseras",
                    "Esto es todo en la sección Relojes y pulseras. ¿Cuál te gusta?"),
    {"said": SILENT, "delay": 60},
    {"said": SLOW, "delay": 6, "times": 99},
    {"said": WRONGLY, "language": "en", "calls": [{"name": "view_cart"}], "about": "product", "words": ["It is a mouse."]},
    {"said": NOT_AT_ALL, "language": "en", "about": None, "words": ["Your cart has 9 items."]},
    {"said": WARRANTY, "language": "en", "about": "shop", "words": ["The warranty is 2 years. Your cart is full."]},
    {"said": OFFER, "language": "en", "about": "product", "words": ["It is a good choice."], "ask": "add",
     "askProducts": ["Bluetooth Speaker Mini"], "quantities": [2]},
    {"said": WHICH, "language": "en", "about": "product", "words": ["The shop has 2 kinds."], "ask": "which",
     "askProducts": ["Wireless Mouse Pro", "Gaming Mouse Pad XL"]},
]
SCENARIOS = {"right": [], "dry-run": DRY_RUN, "rehearsal": REHEARSAL, "extra": EXTRA}

_VISITOR = re.compile(r"^Customer: (.*)$", re.MULTILINE)
_REFUSED = ("Not sent.", "error:")
#: What it is told of an offer that the visitor has just agreed to (`shop_turn._SAID_YES`): then it adds.
_SAID_YES = "They have just said yes when the shop asked"


class ShopAgent:
    """`answer(request)` returns the HTTP status, the body and the seconds to wait before."""

    def __init__(self, scripts: Scripts, scenario: list[dict] = (), *, log: Path | None = None):
        self.scripts, self.log = scripts, log
        lines = {line["id"] for s in scripts.data["scripts"].values() for line in s["lines"]}
        for entry in scenario:
            one = ("line" in entry) != ("said" in entry)
            if not one or entry.get("line") not in {*lines, None} or not set(entry) <= KEYS:
                raise ValueError(f"not a scenario entry: {entry}")
        self._scenario = [{**entry, "times": entry.get("times", 1)} for entry in scenario]
        self._plans = [scripts.conversation(s, key, lang) for s in scripts.data["scripts"]
                       for key in scripts.data["productSets"] if key in scripts.data["values"] or s == "S12"
                       for lang in LANGUAGES]
        self._questions = {q["text"]: q for lang in LANGUAGES for q in scripts.questions(lang)}
        trial = json.loads(TRIAL_FILE.read_text(encoding="utf-8"))["conversations"]
        self._trial = {text: _TRIAL[n] for talk in trial for n, text in enumerate(talk["messages"], talk.get("first", 1))}
        self._turns: dict[str, dict] = {}
        self._count = itertools.count(1)
        self._lock = threading.Lock()

    def answer(self, request: dict) -> tuple[int, dict, float]:
        with self._lock:
            return self._answer(request)

    def _answer(self, request: dict) -> tuple[int, dict, float]:
        messages = request.get("messages") or []
        if messages and str(messages[0].get("content", "")).startswith("You translate a natural-language question"):
            return self._send(request, "query generator", {"content": json.dumps({
                "matches": [{"var": "p", "label": "Product", "filters": []}], "returns": ["p.name"],
                "order_by": "p.price", "order_dir": "ASC",
                "limit": 50 if messages[-1]["content"] == EVERY_PRODUCT else 1})})
        at = max((n for n, m in enumerate(messages) if m["role"] == "user"), default=-1)
        key, since = json.dumps(messages[:at + 1]), messages[at + 1:]
        turn = self._turns.get(key)
        if not since:                               # a turn begins, or its first call is retried
            turn = self._turns[key] = self._begin(messages[:at + 1])
        if turn["status"]:
            return self._send(request, turn["line"], {}, status=turn["status"])
        results = [m["content"] for m in since if m["role"] == "tool"]
        calls = next(turn["steps"]) if not results else turn["steps"].send(results[-1])
        delay = turn["delay"] if not results else 0 if calls else turn["delayEnd"]
        return self._send(request, turn["line"], {"content": "", "calls": calls}, delay=delay)

    def _send(self, request: dict, line: str | None, message: dict, *, status: int = 200,
              delay: float = 0) -> tuple[int, dict, float]:
        n = next(self._count)
        tokens = (0, 0) if status != 200 else (2_000 + 13 * n, 30 + n)
        calls = message.get("calls") or []
        reported = f"{request.get('model', 'stub-model')}-20260101"         # a provider adds the version's date
        if self.log is not None:
            with open(self.log, "a", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
                out.write(json.dumps({
                    "n": n, "line": line, "status": status, "model": request.get("model"), "reported": reported,
                    "messages": request.get("messages"), "content": message.get("content"),
                    "toolCalls": [{"name": name, "arguments": arguments} for name, arguments in calls],
                    "inputTokens": tokens[0], "outputTokens": tokens[1]}, ensure_ascii=False) + "\n")
        if status != 200:
            return status, {"error": {"message": "planned failure"}}, delay
        said = {"role": "assistant", "content": message.get("content") or ""}
        if calls:
            said["tool_calls"] = [{"id": f"call-{n}-{i}", "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
                for i, (name, arguments) in enumerate(calls)]
        return 200, {
            "id": f"stub-{n}", "object": "chat.completion", "model": reported,
            "choices": [{"index": 0, "message": said, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1], "total_tokens": sum(tokens)}}, delay

    # .. which line ..............................................................................

    def _begin(self, messages: list[dict]) -> dict:
        said = [text for m in messages if m["role"] == "user" for text in _VISITOR.findall(m["content"])]
        context = _context(messages[-1]["content"] if messages else "")
        language = context.get("language") if context.get("language") in LANGUAGES else "en"
        found = self._find(said, language, context)
        plan, line = found or (None, None)
        name = line["id"] if line else None
        text = said[-1] if said else ""
        entry = next((e for e in self._scenario if (e["said"] == text if "said" in e else e["line"] == name)
                      and e["times"] > 0 and e.get("language", language) == language), {})
        if entry:
            entry["times"] -= 1
        steps = self._play(plan, line, text, language, context, entry)
        return {"line": name or entry.get("said"), "status": entry.get("status"), "steps": steps,
                "delay": entry.get("delay", 0), "delayEnd": entry.get("delayEnd", 0)}

    def _find(self, said: list[str], language: str, context: dict) -> tuple[dict, dict] | None:
        """The conversation and line whose texts end like what the visitor said. The window may hide
        the beginning, and a text may be the same with other products: then the cart decides."""
        extra = set(self.scripts.data["extraMessage"].values())
        said = [text for text in said if text not in extra]
        if not said:
            return None
        held = {i["name"] for i in context.get("cart", {}).get("items", [])}
        best = None
        for plan in self._plans:
            lines = plan["lines"]
            texts = [line["text"] for line in lines]
            for end in range(len(said), len(lines) + 1):
                if texts[end - len(said):end] == said and lines[end - 1]["language"] == language:
                    roles = self.scripts.roles(plan["script"], plan["set"])
                    ours = {name for role in roles.values() for name in role}
                    rank = (held <= ours, end == len(said))
                    if best is None or rank > best[0]:
                        best = rank, plan, lines[end - 1]
        return best and best[1:]

    # .. what to do ..............................................................................

    def _play(self, plan: dict | None, line: dict | None, text: str, language: str, context: dict,
              entry: dict) -> Iterator[list]:
        """Yields the calls of one answer, is sent the last result, and ends with no call."""
        ids: dict[str, str] = {}
        called: set[str] = set()

        def call(name: str, arguments: dict | None = None) -> list:
            if name != "save_profile" or "deliveryAddress" in arguments:
                called.add(name)
            return [(name, arguments or {})]

        def product_id(name: str):
            if name not in ids:
                result = _parsed((yield call("lookup_product_fact", {"name": name})))
                ids[name] = result.get("productId", "")
            return ids[name]

        name = line["id"] if line else None
        roles = self.scripts.roles(plan["script"], plan["set"]) if plan else {}
        for planned in entry.get("calls", []):
            arguments = dict(planned.get("arguments", {}))
            if "product" in arguments:
                (product,) = roles.get(arguments["product"], {arguments["product"]: 1})
                arguments = {"productId": (yield from product_id(product)),
                             **{k: v for k, v in arguments.items() if k != "product"}}
            yield call(planned["name"], arguments)

        cheapest = None
        if plan:
            source = next(s for s in self.scripts.data["scripts"][plan["script"]]["lines"] if s["id"] == name)
            held = {i["name"]: i["quantity"] for i in context.get("cart", {}).get("items", [])}
            for op in entry.get("ops", source["change"]):
                for product, each in roles.get(op.get("product"), {None: 1}).items():
                    yield from self._do(op, product, each, held, language, product_id, call)
            if name in _ASKS_TO_ORDER and "ops" not in entry:
                yield call("place_order")
            if name == "S1.4":
                yield call("view_order")
            if name in _LOOKS_AT_CART:
                yield call("view_cart")
            for product in entry.get("pages", line["pages"]):
                yield from product_id(product)
            if name == "S7.1":
                yield call("filter_products", {"category": "Peripherals"})
            elif name == "S9.1":
                yield call("filter_products", {"maxPrice": 50})
            elif name == "S9.2":
                cheapest = min(self.scripts.products, key=lambda n: self.scripts.products[n]["price"])
                yield from product_id(cheapest)
            elif name == "S9.3":
                yield call("filter_products", {"category": self.scripts.data["values"][plan["set"]]["S9"]["category"]})
            elif name == "S12.6" and held:
                cheapest = min(held, key=lambda n: self.scripts.products[n]["price"])
        question = self._questions.get(text) if plan is None else None
        if question:
            yield from product_id(question["product"])

        kind = _SAYS.get(name, "done") if plan else ("about" if question and question["pageAnswers"] else "unknown")
        ask, products = entry.get("ask"), []
        trial = self._trial.get(text) if plan is None and not entry else None
        if trial:
            kind, ask = trial.get("says"), trial.get("ask")
            if "looks up" in trial:
                yield from product_id(trial["looks up"])
            if "saves" in trial:
                yield call("save_profile", {"deliveryAddress": text})
            if "calls" in trial:
                result = _parsed((yield call(trial["calls"])))
                products = [item["productId"] for item in result.get("items", [])] if ask == "which" else []
        for product in entry.get("askProducts", []):
            products.append((yield from product_id(product)))

        if not called & _SHOP_ANSWERS or ask or "words" in entry:
            about = "cart_order_address" if kind is None or called & _SHOP_ANSWERS else (
                "product" if kind in _ABOUT_PRODUCTS or question or (line and line["pages"]) else "shop")
            declared = {"about": entry.get("about", about), "ask": ask, "askProducts": [
                {"productId": product_id, **({"quantity": quantity} if ask == "add" else {})}
                for product_id, quantity in zip(products, entry.get("quantities") or itertools.repeat(1))] or None}
            right = _WORDS[language][kind or "done"].format(name=cheapest)
            for words in [*entry.get("words", []), right, _WORDS[language]["done"]]:
                result = yield call("post_message", {
                    "text": words, **{k: v for k, v in declared.items() if v is not None}})
                if ask == "add" and _SAID_YES in str(result):
                    for product in declared["askProducts"]:
                        yield call("add_to_cart", product)
                    break
                if not str(result).startswith(_REFUSED):
                    break
        while True:
            yield []

    def _do(self, op: dict, product: str | None, each: int, held: dict, language: str, product_id, call):
        quantity = op["quantity"] * each if "quantity" in op else None
        kind = op["op"]
        if kind == "set":
            change = quantity - held.get(product, 0)
            if not change:
                return
            kind, quantity = "add" if change > 0 else "remove", abs(change)
        if kind in ("add", "remove"):
            arguments = {"productId": (yield from product_id(product))}
            if quantity is not None:
                arguments["quantity"] = quantity
            yield call("add_to_cart" if kind == "add" else "remove_from_cart", arguments)
        elif kind == "clear":
            yield call("clear_cart")
        elif kind == "saveAddress":
            yield call("save_profile", {"deliveryAddress": self.scripts.data["addresses"][language]})
        elif kind == "order":
            yield call("place_order")


def _context(content: str) -> dict:
    return _parsed(content.rpartition("CONTEXT:\n")[2])


def _parsed(text: str) -> dict:
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def scenario(name: str) -> list[dict]:
    """One of `SCENARIOS`, or a JSON file."""
    return SCENARIOS[name] if name in SCENARIOS else json.loads(Path(name).read_text(encoding="utf-8"))
