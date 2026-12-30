#!/usr/bin/env python3
"""The fixed scripts and questions of the shop's paid agent runs: loader and validator.

The texts are in `shop_agent_scripts.json`, copied from the method note
`docs/plans/cyber-storefront-ml.md` (§2.1 to §2.4: the AC-18 conversations, S12 included; §4:
the AC-6 questions). This module fills in products, addresses and expected states, and splits
the work into batches, so that the runner and the reading tools use one source.

    python3 salesperson/scripts/shop_agent_scripts.py validate             # before every paid run
    python3 salesperson/scripts/shop_agent_scripts.py counts --batches 6
    python3 salesperson/scripts/shop_agent_scripts.py show --set 1 --language es [--script S8]
    python3 salesperson/scripts/shop_agent_scripts.py questions --language pt-BR

`validate` plays every line's change on a simulated cart and compares the result with the
expected state written in the file, recomputes every total with the shop's own rules
(`falkor-chat/server/falkorchat/pricing.py`) and prices, and checks the texts against the
catalogue. It exits with 1 and lists every problem.

A state is `{"cart": {"items": [{"name", "quantity", "price", "lineTotal"}], "subtotal",
"shipping", "total"}, "orders": [the same shape], "address": str | None}`.

Stdlib only, no network, no database.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import language_salience_probe as probe  # noqa: E402

REPO = HERE.parents[1]
DATA = HERE / "shop_agent_scripts.json"
CATALOG = REPO / "falkor-chat/scripts/data/catalog.json"
PRICING = REPO / "falkor-chat/server/falkorchat/pricing.py"

LANGUAGES = ("en", "pt-BR", "es")
BATCH_SETS = ("1", "2", "3", "4", "5", "6")
QUESTION_KINDS = ("spec-1", "spec-2", "description", "general-topic", "own-topic")
PAGE_QUESTIONS = range(1, 46)                # question numbers of these kinds; 46 to 75 the rest
PAGE_KINDS = QUESTION_KINDS[:3]              # the page answers these; not the other two
CART_OPS = ("add", "remove", "set", "clear")
WINDOW = 12                                  # messages, method note §7.1
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _pricing():
    spec = importlib.util.spec_from_file_location("shop_pricing", PRICING)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Scripts:
    """The data file together with the catalogue it is used with."""

    def __init__(self, data: dict, catalog: dict, pricing=None):
        self.data = data
        self.pricing = pricing or _pricing()
        self.products = {p["name"]: p for p in catalog["products"]}

    @classmethod
    def load(cls, data: Path | str = DATA, catalog: Path | str = CATALOG) -> Scripts:
        return cls(json.loads(Path(data).read_text(encoding="utf-8")),
                   json.loads(Path(catalog).read_text(encoding="utf-8")))

    # --- conversations ---------------------------------------------------------------------

    def roles(self, script: str, set_key: str) -> dict:
        """What A, B, C, X, Y, Z and FIRST stand for: `{role: {product name: quantity}}`."""
        values = self.data["values"].get(set_key, {}).get(script, {})
        roles = {r: {n: 1} for r, n in zip("ABC", self.data["productSets"][set_key])}
        roles |= {r: {n: 1} for r, n in self.data["scripts"][script].get("products", {}).items()}
        roles |= {r: {values[r]: 1} for r in "XYZ" if r in values}
        if "FIRST" in values:
            roles["FIRST"] = {i["product"]: i["quantity"] for i in values["FIRST"]}
        return roles

    def cart(self, quantities: dict[str, int]) -> dict:
        """The cart the shop shows for `{product name: quantity}`, by the shop's own rules."""
        items = [{"name": n, "quantity": q, "price": self.products[n]["price"],
                  "lineTotal": self.pricing.priced_line_total(self.products[n]["price"], q)}
                 for n, q in quantities.items()]
        return {"items": items, **self.pricing.cart_totals(items)}

    def conversation(self, script: str, set_key: str, language: str) -> dict:
        """One conversation ready to play. `before`, `during` and `after` are the visitor's
        clicks and other steps outside the chat, with product names instead of roles."""
        source = self.data["scripts"][script]
        roles = self.roles(script, set_key)
        address = self.data["addresses"][language]
        first = source.get("firstLanguage", {}).get(language)
        lines = []
        for line in source["lines"]:
            spoken = first if line.get("inFirstLanguage") else language
            expect = line["expect"]
            lines.append({
                "id": line["id"], "language": spoken,
                "text": self._fill(line["text"][spoken], script, set_key, spoken, roles),
                "asksForChange": bool(line["change"]),
                "during": self._steps(line.get("during", []), roles, language),
                "after": self._steps(line.get("after", []), roles, language),
                "expected": {
                    "cart": self.cart(self._expand(expect["cart"], roles)),
                    "orders": [self.cart(self._expand(o, roles)) for o in expect["orders"]],
                    "address": address if expect["address"] else None,
                },
                "remark": line["remark"],
                "pages": [n for role in line.get("page", []) for n in roles[role]],
            })
        return {"script": script, "set": set_key, "language": language,
                "joinLanguage": first or language, "extraMessage": self.data["extraMessage"][language],
                "before": self._steps(source["before"], roles, language), "lines": lines}

    @staticmethod
    def _expand(quantities: dict, roles: dict) -> dict[str, int]:
        out: dict[str, int] = {}
        for role, quantity in quantities.items():
            for name, each in roles[role].items():
                out[name] = out.get(name, 0) + quantity * each
        return out

    def _steps(self, steps: list[dict], roles: dict, language: str) -> list[dict]:
        out = []
        for step in steps:
            if step["op"] == "chooseLanguage":
                out.append({"op": "chooseLanguage", "language": language})
            elif "product" in step:
                for name, each in roles[step["product"]].items():
                    one = {**step, "product": name}
                    if "quantity" in step:
                        one["quantity"] = step["quantity"] * each
                    out.append(one)
            else:
                out.append(dict(step))
        return out

    def _fill(self, text: str, script: str, set_key: str, language: str, roles: dict) -> str:
        values = self.data["values"].get(set_key, {}).get(script, {})

        def value(match: re.Match) -> str:
            key = match[1]
            if key == "addr":
                return self.data["addresses"][language]
            if key in ("b", "phrase"):
                return values[key][language]
            if key == "category":
                return self.category_label(values["category"], language)
            (name,) = roles[key]
            return name

        return _PLACEHOLDER.sub(value, text)

    def category_label(self, category: str, language: str) -> str:
        labels = {p["text"][language]["categoryLabel"] for p in self.products.values()
                  if p["category"] == category}
        if len(labels) != 1:
            raise ValueError(f"category {category!r} has {len(labels)} labels in {language}")
        return labels.pop()

    # --- questions ---------------------------------------------------------------------------

    def questions(self, language: str) -> list[dict]:
        """The 75 questions of one language, numbered by kind, then product (note §4)."""
        q = self.data["questions"]
        topics = {t["key"]: t for t in q["generalTopics"]}
        keys = list(topics)
        own = {t["product"]: t for t in q["ownTopics"]}
        out = []
        for kind in QUESTION_KINDS:
            for i, (name, product) in enumerate(self.products.items(), 1):
                page_line = None
                if kind in ("spec-1", "spec-2"):
                    at = spec_position(i, kind)
                    spec = product["text"][language]["specs"][at - 1]
                    topic, page_line = spec["label"], f"{spec['label']}: {spec['value']}"
                    also = q["pageAlsoSays"].get(name, {}).get(kind)
                    page_line += f"; {also[language]}" if also else ""
                elif kind == "general-topic":
                    key = q["generalTopicInstead"].get(name) or keys[(i - 1) % len(keys)]
                    topic = topics[key]["text"][language]
                elif kind == "own-topic":
                    topic = own[name]["text"][language]
                else:
                    topic = None
                text = q["text"]["description" if topic is None else "topic"][language]
                out.append({"number": len(out) + 1, "language": language, "kind": kind,
                            "pageAnswers": kind in PAGE_KINDS, "product": name, "topic": topic,
                            "pageLine": page_line,
                            "text": text.replace("{name}", name).replace("{topic}", topic or "")})
        return out

    # --- batches -----------------------------------------------------------------------------

    def batch(self, number: int, batches: int) -> dict:
        """`{"conversations", "questions"}` of batch `number` of a run of `batches` (note §2.1:
        the order of scripts and languages is shuffled with the batch number; questions last)."""
        if not 1 <= number <= batches <= len(BATCH_SETS):
            raise ValueError(f"no batch {number} in a run of {batches}")
        order = [(s, lang) for s in self.data["scripts"] for lang in LANGUAGES]
        random.Random(number).shuffle(order)
        questions = {lang: self.questions(lang) for lang in LANGUAGES}
        return {
            "conversations": [self.conversation(s, self.data["setOfBatch"][number - 1], lang) for s, lang in order],
            "questions": [questions[lang][n] for n in range(len(questions["en"]))
                          if question_batch(n + 1, batches) == number for lang in LANGUAGES],
        }

    def second_look(self, language: str, page: bool) -> list[dict]:
        """The questions of one cell once more (note §4). They are logged as batch N + 1."""
        return [q for q in self.questions(language) if q["pageAnswers"] == page]

    def cart_without(self, cart: dict, clicks: list[dict]) -> dict:
        """`cart` as it would be without these clicks. Which cart is right for a message depends on
        the times (`agent_record.click_before`)."""
        held = {i["name"]: i["quantity"] for i in cart["items"]}
        for click in clicks:
            held[click["product"]] = held.get(click["product"], 0) - click["quantity"]
        return self.cart({name: n for name, n in held.items() if n > 0})

    def counts(self, batches: int) -> dict:
        """Counted from the expanded batches, per language."""
        out = {lang: dict.fromkeys(
            ("conversations", "turns", "changeTurns", "longChats", "questions", "pageQuestions",
             "outOfPageQuestions"), 0) for lang in LANGUAGES}
        for number in range(1, batches + 1):
            batch = self.batch(number, batches)
            for c in batch["conversations"]:
                n = out[c["language"]]
                n["conversations"] += 1
                n["turns"] += len(c["lines"])
                n["changeTurns"] += sum(line["asksForChange"] for line in c["lines"])
                n["longChats"] += c["script"] == "S12"
            for q in batch["questions"]:
                n = out[q["language"]]
                n["questions"] += 1
                n["pageQuestions" if q["pageAnswers"] else "outOfPageQuestions"] += 1
        return out


def spec_position(product_number: int, kind: str) -> int:
    """Which specification, 1 to 5, the question of `kind` asks for (note §4)."""
    return ((product_number + (-1 if kind == "spec-1" else 1)) % 5) + 1


def question_batch(number: int, batches: int) -> int:
    return (number - 1) % batches + 1


# --- comparing states ------------------------------------------------------------------------

def _plain(cart: dict | None) -> tuple:
    cart = cart or {}
    lines = cart.get("items", cart.get("lines")) or []
    amounts = tuple(round(100 * (cart.get(k) or 0)) for k in ("subtotal", "shipping", "total"))
    return sorted((line["name"], line["quantity"]) for line in lines), amounts


def _plain_address(address: str | None) -> str:
    return "".join(c for c in (address or "").casefold() if c.isalnum())


def differences(expected: dict, actual: dict) -> list[str]:
    """Which of `cart`, `orders`, `address` differ. Case, spaces and punctuation of the
    address do not count, nor the order of the lines (note §2.2, plan §3.2)."""
    if expected == actual:
        return []
    out = []
    if _plain(expected["cart"]) != _plain(actual["cart"]):
        out.append("cart")
    if sorted(map(_plain, expected["orders"])) != sorted(map(_plain, actual["orders"])):
        out.append("orders")
    if _plain_address(expected["address"]) != _plain_address(actual["address"]):
        out.append("address")
    return out


# --- validation ------------------------------------------------------------------------------

def _apply(state: dict, change: dict) -> None:
    cart, op, role = state["cart"], change["op"], change.get("product")
    if op == "add":
        cart[role] = cart.get(role, 0) + change["quantity"]
    elif op == "set":
        cart[role] = change["quantity"]
    elif op == "remove":
        left = cart[role] - change.get("quantity", cart[role])
        if left < 0:
            raise ValueError(f"removes more {role} than there are")
        cart[role] = left
        if not left:
            del cart[role]
    elif op == "clear":
        cart.clear()
    elif op == "order":
        if not cart or not state["address"]:
            raise ValueError("an order needs a cart and an address")
        state["orders"].append(dict(cart))
        cart.clear()
    elif op == "saveAddress":
        state["address"] = True
    elif op == "reset":
        state.update(cart={}, orders=[], address=False)
    elif op == "checkout":
        if not cart:
            raise ValueError("a checkout needs a cart")
    elif op != "chooseLanguage":
        raise ValueError(f"unknown step {op!r}")


def validate(scripts: Scripts) -> list[str]:
    """Every problem found, as text; empty when the file may be used."""
    problems: list[str] = []
    for check in (_check_texts, _check_filled_in, _check_states, _check_totals, _check_values,
                  _check_questions):
        try:
            problems += check(scripts)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            problems.append(f"{check.__name__[7:]}: could not be checked: {error!r}")
    return problems


#: Words of the shortest lines, on which the classifier has no opinion.
_OWN_WORDS = {"en": {"add", "remove", "want", "sorry"},
              "pt-BR": {"adicione", "tire", "quero", "desculpe"},
              "es": {"agrega", "quita", "quiero", "perdón"}}


def _language_problem(where: str, language: str, text: str, names: list[str]) -> list[str]:
    for name in names:                       # English in every language
        text = text.replace(name, "")
    words = set(re.findall(r"\w+", text.casefold()))
    seen = next((lang for lang, own in _OWN_WORDS.items() if lang != language and own & words),
                probe.classify_language(text))
    if seen in (language, probe.UNKNOWN):
        return []
    return [f"{where}: the {language} text reads as {seen}: {text!r}"]


def _check_texts(s: Scripts) -> list[str]:
    out: list[str] = []
    names = list(s.products)
    for script, source in s.data["scripts"].items():
        same = source.get("sameTextInAllLanguages", False)
        ids = [line["id"] for line in source["lines"]]
        start = 0 if script == "S12" else 1
        if ids != [f"{script}.{n}" for n in range(start, start + len(ids))]:
            out.append(f"{script}: line ids are not in order: {ids}")
        for line in source["lines"]:
            texts = line["text"]
            if set(texts) != set(LANGUAGES) or not all(t.strip() for t in texts.values()):
                out.append(f"{line['id']}: a language is missing")
                continue
            if len({frozenset(_PLACEHOLDER.findall(t)) for t in texts.values()}) != 1:
                out.append(f"{line['id']}: the languages do not name the same things")
            if same != (len(set(texts.values())) == 1) or (not same and len(set(texts.values())) < 3):
                out.append(f"{line['id']}: two languages have the same text, or S6/S7 differ")
            if not same:
                for lang, text in texts.items():
                    out += _language_problem(line["id"], lang, text, names)
    for lang, text in s.data["extraMessage"].items():
        out += _language_problem("extra message", lang, text, names)
    return out


def _check_filled_in(s: Scripts) -> list[str]:
    """Every text can be filled in for every batch and language, and nothing is left open."""
    out = []
    for script, source in s.data["scripts"].items():
        for key in _sets(s, script):
            roles = s.roles(script, key)
            for line in source["lines"]:
                for lang in LANGUAGES:
                    text = s._fill(line["text"][lang], script, key, lang, roles)
                    if "{" in text:
                        out.append(f"{line['id']} {key} {lang}: open placeholder: {text}")
    return out


def _sets(s: Scripts, script: str) -> list[str]:
    """U5b plays S12 only, with product sets of its own (note §2.1, §6)."""
    return [k for k in s.data["productSets"] if k in BATCH_SETS or script == "S12"]


def _check_states(s: Scripts) -> list[str]:
    out = []
    for source in s.data["scripts"].values():
        state = {"cart": {}, "orders": [], "address": False}
        for step in source["before"]:
            _apply(state, step)
        for line in source["lines"]:
            for step in line.get("during", []) + line["change"]:
                _apply(state, step)
            expect = line["expect"]
            for part in ("cart", "orders", "address"):
                if state[part] != expect[part]:
                    out.append(f"{line['id']}: expected {part} is {expect[part]}, "
                               f"but the steps lead to {state[part]}")
            for step in line.get("after", []):
                _apply(state, step)
    return out


def _check_totals(s: Scripts) -> list[str]:
    out = []
    seen = set()
    for script, source in s.data["scripts"].items():
        for key in _sets(s, script):
            for line in s.conversation(script, key, "en")["lines"]:
                expected = line["expected"]
                shown = {"cart": expected["cart"] if expected["cart"]["items"] else None,
                         "order": expected["orders"][0] if expected["orders"] else None}
                for part, computed in shown.items():
                    if computed is None:
                        continue
                    seen.add((line["id"], part, key))
                    written = s.data["totals"].get(line["id"], {}).get(part, {}).get(key)
                    now = [computed[k] for k in ("subtotal", "shipping", "total")]
                    if written != now:
                        out.append(f"{line['id']} {part}, products {key}: the file says {written}, "
                                   f"the shop computes {now}")
    for line_id, parts in s.data["totals"].items():
        for part, by_set in parts.items():
            out += [f"{line_id} {part}, products {key}: a total for a state that does not occur"
                    for key in by_set if (line_id, part, key) not in seen]
    return out


def _check_values(s: Scripts) -> list[str]:
    out = []
    sets = s.data["productSets"]
    if not set(BATCH_SETS) <= set(sets) or set(s.data["values"]) != set(BATCH_SETS):
        return ["products or values of a batch are missing"]
    if sorted(s.data["setOfBatch"]) != sorted(BATCH_SETS):
        out.append(f"the batches do not play every set once: {s.data['setOfBatch']}")
    for key, names in sets.items():
        if len(set(names)) != 3 or not set(names) <= set(s.products):
            out.append(f"products {key}: not three different products of the catalogue: {names}")
    unused = set(s.products) - {n for key in BATCH_SETS for n in sets[key]}
    if unused:
        out.append(f"products never used as A, B or C: {sorted(unused)}")
    free = s.pricing.FREE_SHIPPING_FROM
    under = [k for k in BATCH_SETS if 2 * s.products[sets[k][0]]["price"] < free]
    if under != s.data["productsUnderFreeShippingInS1"]:
        out.append(f"S1 is under free shipping in batches {under}, not as written")
    for key, values in s.data["values"].items():
        if values["S8"]["X"] == values["S8"]["Y"]:
            out.append(f"S8 batch {key}: X and Y are the same product")
        prices = {n: p["price"] for n, p in s.products.items()
                  if p["category"] == values["S9"]["category"]}
        lowest = [n for n, price in prices.items() if price == min(prices.values())]
        if lowest != [values["S9"]["Z"]]:
            out.append(f"S9 batch {key}: the cheapest of the category is {lowest}")
        first = {i["product"]: i["quantity"] for i in values["S10"]["FIRST"]}
        before, after = s.cart(first), s.cart({**first, values["S10"]["Y"]: 1})
        computed = {"products": before["subtotal"], "withShipping": before["total"],
                    "after": after["total"]}
        if computed != values["S10"]["stated"]:
            out.append(f"S10 batch {key}: the note states {values['S10']['stated']}, "
                       f"the shop computes {computed}")
        if not before["subtotal"] < free <= after["subtotal"]:
            out.append(f"S10 batch {key}: the cart does not pass from below to above free shipping")
        for lang in LANGUAGES:
            for phrase in (values["S3"]["b"], values["S8"]["phrase"]):
                out += _language_problem(f"batch {key} phrase", lang, phrase[lang], [])
    cut = _first_cut_line(s)
    if cut != s.data["scripts"]["S12"]["windowCutFrom"]:
        out.append(f"S12: a window of {WINDOW} messages first cuts the thread at {cut}")
    return out


def _first_cut_line(s: Scripts) -> str | None:
    """Counts the messages of the thread S12 leaves, one reply per message, openers included."""
    messages = 0
    for line in s.data["scripts"]["S12"]["lines"]:
        messages += 1
        if messages > WINDOW:
            return line["id"]
        messages += 1
        for step in line.get("after", []):
            messages = 0 if step["op"] == "reset" else messages + (step["op"] == "checkout")
    return None


def page_text(product: dict, language: str) -> str:
    """All a product's page says about it, one piece per line."""
    text = product["text"][language]
    return "\n".join([product["name"], text["categoryLabel"], text["tagline"], text["description"],
                      *(f"{spec['label']}: {spec['value']}" for spec in text["specs"])])


def _check_questions(s: Scripts) -> list[str]:
    out = []
    q = s.data["questions"]
    if [t["product"] for t in q["ownTopics"]] != list(s.products):
        out.append("own topics: not one per product in the order of the catalogue")
    if len(q["generalTopics"]) != 6:
        out.append("general topics: not six")
    # The labels were read by a person and judged to make sense alone; a new label was not.
    for i, (name, product) in enumerate(s.products.items(), 1):
        now = [{lang: product["text"][lang]["specs"][spec_position(i, kind) - 1]["label"]
                for lang in LANGUAGES} for kind in ("spec-1", "spec-2")]
        if now != q["specificationLabels"].get(name):
            out.append(f"{name}: the page's labels changed since they were read: {now}")
    for name, kinds in q["pageAlsoSays"].items():       # what else on the page answers a question
        out += [f"{name}, {lang}: the page does not say {text!r}" for texts in kinds.values()
                for lang, text in texts.items() if text not in s.products[name]["text"][lang]["description"]]
    # No page may mention what its "page does not answer" questions ask for.
    by_name = {t["product"]: t for t in q["ownTopics"]}
    topics = {t["key"]: t for t in q["generalTopics"]}
    keys = list(topics)
    for i, (name, product) in enumerate(s.products.items(), 1):
        general = topics[q["generalTopicInstead"].get(name) or keys[(i - 1) % len(keys)]]
        for topic in (general, by_name[name]):
            for lang in LANGUAGES:
                page = page_text(product, lang)
                patterns = topic["onPageIf"][lang]
                if not patterns:
                    out.append(f"{name}, {lang}: no words to look for {topic['text'][lang]!r}")
                for pattern in patterns:
                    hit = re.search(pattern, page, re.IGNORECASE)
                    if hit:
                        out.append(f"{name}, {lang}: the page mentions {topic['text'][lang]!r}: "
                                   f"{hit[0]!r}")
    texts = set()
    for lang in LANGUAGES:
        rows = s.questions(lang)
        texts |= {(lang, row["text"]) for row in rows}
        for row in rows:
            if "{" in row["text"]:
                out.append(f"question {row['number']} {lang}: open placeholder")
        for template in q["text"].values():
            out += _language_problem("question", lang, _PLACEHOLDER.sub("", template[lang]), [])
    if len(texts) != 75 * len(LANGUAGES):
        out.append(f"{len(texts)} different questions instead of {75 * len(LANGUAGES)}")
    return out


# --- command line ----------------------------------------------------------------------------

def _print_conversation(c: dict) -> None:
    print(f"\n{c['script']}  products {c['set']}  {c['language']}")
    if c["joinLanguage"] != c["language"]:
        print(f"  joins in {c['joinLanguage']}")
    for step in c["before"]:
        print(f"  [{_step_text(step)}]")
    for line in c["lines"]:
        print(f"  {line['id']}  {line['text']}")
        for step in line["during"]:
            print(f"        [{_step_text(step)}]")
        e = line["expected"]
        orders = "; ".join(_cart_text(o) for o in e["orders"]) or "none"
        print(f"        -> cart {_cart_text(e['cart'])}; orders {orders}; "
              f"address {'saved' if e['address'] else 'none'}"
              + (f"; {line['remark']}" if line["remark"] else ""))
        for step in line["after"]:
            print(f"  [{_step_text(step)}]")


def _step_text(step: dict) -> str:
    return " ".join(str(v) for v in step.values())


def _cart_text(cart: dict) -> str:
    if not cart["items"]:
        return "empty"
    lines = ", ".join(f"{i['quantity']} x {i['name']}" for i in cart["items"])
    return f"{lines} ({cart['subtotal']:.2f} + {cart['shipping']:.2f} = {cart['total']:.2f})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--catalog", default=CATALOG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    counts = sub.add_parser("counts")
    counts.add_argument("--batches", type=int, default=6)
    show = sub.add_parser("show")
    show.add_argument("--set", default="1")
    show.add_argument("--language", choices=LANGUAGES, default="en")
    show.add_argument("--script")
    questions = sub.add_parser("questions")
    questions.add_argument("--language", choices=LANGUAGES, default="en")
    a = ap.parse_args(argv)
    scripts = Scripts.load(a.data, a.catalog)
    if a.cmd == "validate":
        problems = validate(scripts)
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if a.cmd == "counts":
        for lang, row in scripts.counts(a.batches).items():
            print(lang, json.dumps(row))
    elif a.cmd == "show":
        for name in [a.script] if a.script else _shown(scripts, a.set):
            _print_conversation(scripts.conversation(name, a.set, a.language))
    else:
        for q in scripts.questions(a.language):
            print(f"{q['number']:2} {q['kind']:13} {q['text']}"
                  + (f"   <- {q['pageLine']}" if q["pageLine"] else ""))
    return 0


def _shown(s: Scripts, set_key: str) -> list[str]:
    return [name for name in s.data["scripts"] if set_key in _sets(s, name)]


if __name__ == "__main__":
    sys.exit(main())
