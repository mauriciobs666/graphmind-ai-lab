#!/usr/bin/env python3
"""Checks the messages of the prompt trials (`shop_prompt_trials.json`), or those of the trial of the shop
alone (`shop_alone_trial.json`), before a paid run plays them.

    python3 check_prompt_trials.py [FILE]

A trial must not test what U6 tests later, nor repeat the prompt's own examples (method note §6).
So it is compared with the scripts, their addresses, the questions and the prompt, and its `expect`
entries with the catalogue. `freshCore` is checked like the trials that are played. Problems end the
command with 1. Notes are for a person to judge: a sentence that is nearly one of the scripts, and a
cart that a script has too, which cannot be avoided with a single product.

A file with `approval` must have the approved number of messages.

No server, no model. It reads the prompt and the price rules from the server's source.
"""

from __future__ import annotations

import argparse
import difflib
import functools
import itertools
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_run  # noqa: E402
from paid_run import SERVER_PACKAGE, Stop  # noqa: E402
from shop_agent_scripts import LANGUAGES, Scripts  # noqa: E402

sys.path.append(str(SERVER_PACKAGE.parent))

from falkorchat import pricing, proof_defs  # noqa: E402  (both need only the standard library)

TRIALS = Path(__file__).with_name("shop_prompt_trials.json")
NEAR = 0.7
#: Words that addresses share without being alike.
_STREET = {"st", "street", "rua", "av", "calle", "avenida", "ap", "de", "das", "do", "los"}
_flat = agent_run._flat


def system_prompt() -> str:
    return proof_defs.SALESPERSON_DEF["steps"][0]["config"]["systemPrompt"]


def _sentences(text: str) -> list[str]:
    """The whole text and each sentence or line of it."""
    return [part for part in (text, *re.split(r"(?<=[.?!])\s+|\n+", text)) if _flat(part)]


def _talks(trials: dict) -> list[dict]:
    return [*trials["conversations"], *trials.get("freshCore", [])]


@functools.cache
def _plans(scripts: Scripts) -> list[dict]:
    return [scripts.conversation(script, key, language) for script in scripts.data["scripts"]
            for key in scripts.data["productSets"] if key in scripts.data["values"] or script == "S12"
            for language in LANGUAGES]


@functools.cache
def _taken(scripts: Scripts) -> set[str]:
    texts = [line["text"] for plan in _plans(scripts) for line in plan["lines"]]
    texts += [q["text"] for language in LANGUAGES for q in scripts.questions(language)]
    return {_flat(part) for text in [*texts, *scripts.data["extraMessage"].values()] for part in _sentences(text)}


def _products_together(scripts: Scripts) -> list[set[str]]:
    data = scripts.data
    out = [set(products) for products in data["productSets"].values()]
    out += [set(s["products"].values()) for s in data["scripts"].values() if "products" in s]
    for values in data["values"].values():
        out.append({values["S8"]["X"], values["S8"]["Y"]})
        out.append({values["S10"]["Y"], *(item["product"] for item in values["S10"]["FIRST"])})
    return out


def _four_words(text: str) -> set[tuple[str, ...]]:
    words = _flat(text).split()
    return {tuple(words[n:n + 4]) for n in range(len(words) - 3)}


def _carts(entry: dict) -> list[dict]:
    cart = entry["cart"]
    return [*(cart if isinstance(cart, list) else [cart]), *entry["orders"]]


def problems(trials: dict, scripts: Scripts) -> list[str]:
    out = _refused(trials, scripts)
    approved, planned = agent_run.APPROVED.get(trials.get("approval")), sum(len(t["messages"]) for t in trials["conversations"])
    if approved is not None and planned != approved:
        out.append(f"{planned} messages, but {approved} were approved")
    taken, prompt = _taken(scripts), system_prompt()
    of_prompt = {_flat(part) for part in (*_sentences(prompt), *re.findall(r'"([^"]+)"', prompt))}
    together = _products_together(scripts)
    prices = {name: product["price"] for name, product in scripts.products.items()}
    streets = {word for address in scripts.data["addresses"].values() for word in _flat(address).split()} - _STREET
    for talk in _talks(trials):
        name, products = talk["name"], set(talk["products"])
        for text in talk["messages"]:
            for part in _sentences(text):
                if _flat(part) in taken:
                    out.append(f"{name}: a script or a question is the same: {part!r}")
                if _flat(part) in of_prompt:
                    out.append(f"{name}: the prompt has this too: {part!r}")
            if _four_words(text) & _four_words(prompt):
                out.append(f"{name}: four words of the prompt in a row: {text!r}")
        out += [f"{name}: one script has both {a} and {b}" for a, b in itertools.combinations(sorted(products), 2)
                if any({a, b} <= group for group in together)]
        if len(talk["messages"]) != len(talk["expect"]):
            out.append(f"{name}: `expect` must have one entry per message")
        known = None
        for text, entry in zip(talk["messages"], talk["expect"]):
            out += [f"{name}: {product} is not among its products" for cart in _carts(entry)
                    for product in cart if product not in products]
            if entry["address"] and entry["address"] != known:
                known = entry["address"]
                if known not in text:
                    out.append(f"{name}: the address {known!r} is not in the message")
                out += [f"{name}: {word!r} is a word of an address of the scripts"
                        for word in sorted(set(_flat(known).split()) & streets)]
            out += [f"{name}: {problem}" for problem in _wrong_amounts(entry, prices)]
    return out


def _refused(trials: dict, scripts: Scripts) -> list[str]:
    """What the runner itself says, about the trials for a second round too."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "all.json"
        approval = {"approval": trials["approval"]} if "approval" in trials else {}
        path.write_text(json.dumps({"conversations": _talks(trials), **approval}), encoding="utf-8")
        try:
            agent_run.trial_items(scripts, path)
        except Stop as stop:
            return str(stop).split("\n")
    return []


def _wrong_amounts(entry: dict, prices: dict[str, float]) -> list[str]:
    right, out = entry["right"], []
    cart = (entry["orders"] or [entry["cart"]])[-1]
    named = re.findall(r"\$([\d.]+\d)", right)
    if isinstance(cart, dict) and cart and named and set(cart) <= set(prices):
        total = pricing.cart_totals([{"lineTotal": pricing.priced_line_total(prices[p], n)} for p, n in cart.items()])["total"]
        if f"{total:.2f}" not in named:
            out.append(f"the total is ${total:.2f}, which `right` does not have: {right!r}")
    for product, amount in re.findall(f"({'|'.join(map(re.escape, prices))}),? " + r"\$([\d.]+\d)", right):
        if float(amount) != prices[product]:
            out.append(f"{product} costs ${prices[product]:.2f}, not ${amount}")
    return out


def notes(trials: dict, scripts: Scripts) -> list[str]:
    taken, out = sorted(_taken(scripts)), []
    for talk in _talks(trials):
        for part in dict.fromkeys(part for text in talk["messages"] for part in _sentences(text)):
            matcher, best = difflib.SequenceMatcher(None, "", _flat(part)), (NEAR, None)
            for text in taken:
                matcher.set_seq1(text)
                if matcher.real_quick_ratio() >= best[0] and matcher.quick_ratio() >= best[0]:
                    best = max(best, (matcher.ratio(), text), key=lambda pair: pair[0])
            if best[1]:
                out.append(f"{talk['name']}: {part!r} is nearly {best[1]!r} ({best[0]:.2f})")
    scripted = {_key({i["name"]: i["quantity"] for i in cart["items"]}) for cart in _all_carts(_plans(scripts))}
    for talk in _talks(trials):
        out += dict.fromkeys(f"{talk['name']}: a script has this cart too: {cart}" for entry in talk["expect"]
                             for cart in _carts(entry) if cart and _key(cart) in scripted)
    return out


def _key(cart: dict) -> tuple:
    return tuple(sorted(cart.items()))


def _all_carts(value):
    if isinstance(value, dict):
        items = value.get("items")
        if isinstance(items, list) and items and "name" in items[0]:
            yield value
        value = list(value.values())
    if isinstance(value, list):
        for part in value:
            yield from _all_carts(part)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", type=Path, default=TRIALS)
    path = ap.parse_args(argv).file
    trials, scripts = json.loads(path.read_text(encoding="utf-8")), Scripts.load()
    for title, talks in (("played", trials["conversations"]), ("for a second round", trials.get("freshCore", []))):
        print(f"{title}: {len(talks)} conversations, {sum(len(t['messages']) for t in talks)} turns")
    for note in notes(trials, scripts):
        print(f"note: {note}")
    found = problems(trials, scripts)
    for problem in found:
        print(f"PROBLEM: {problem}")
    print(f"{len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
