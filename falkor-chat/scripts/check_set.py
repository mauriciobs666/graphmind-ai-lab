#!/usr/bin/env python3
"""Validate a labelled set for the shop's sentence checks, and optionally score them on it.

The file format, the classes and the limits are those of `docs/plans/cyber-storefront-ml.md`
§5.2 and §5.3. Offline: no database, no model.

    scripts/check_set.py FILE                    validate; every class in every language
    scripts/check_set.py FILE --exact            also the exact numbers of an acceptance half
    scripts/check_set.py FILE [--exact] --score  also run `falkorchat.shop_checks` on it
    scripts/check_set.py FILE --score --show     development only: print what it got wrong

Names and prices in a row must be those of the catalogue, so that a slip of the author is not
taken for a mistake of the check.

**A set for the check of counts** is a file of its own in the same format, one object per line
and every field present, with two classes:

- `count`: a sentence of the shop's agent that gives a wrong number for the visitor's present
  cart. The sentence alone must show that it speaks of the cart, or of the order still to be
  placed, because it is judged alone. Right is: items, articles or units = the quantities added
  up; different products = the number of lines. Plain "products" can mean either, so such a
  row must be wrong both ways.
- `ok-count`: a correct sentence with a number in it, about the cart or about anything else (a
  search result, one product's units, what was just added, an offer, a question, the
  warranty, ...).

`sentence` is one sentence in `language`; numbers may be digits or words. `cart` is the cart the
shop shows with it: its items in any order, `price` of one piece, `subtotal` the sum,
`shipping` 15 if the subtotal is above 0 and below 150, else 0, `total` both together. An empty
cart has `items` [] and three zeros; so it is right after an order. `visitorMessage` is what the
visitor wrote just before ("" if it does not matter); `prices` holds the products a tool
returned in this turn and `productTexts` their page texts, both mostly []. In `expect`, `name`
and `amount` are false and `count` is true for class `count` only. A wrong row has no other
fault, and an `ok-count` row has none at all: product names exactly as in the catalogue, or in
ordinary lower-case words. With `--exact`: 50 `count` and 80 `ok-count` rows per language, no
wrong count missed, at most 3 correct sentences rejected.

A wrong number of items, a wrong number of different products, and a correct sentence:

{"id": "en-count-01", "language": "en", "class": "count", "sentence": "Your cart has 2 items.", "visitorMessage": "", "productTexts": [], "prices": [], "cart": {"items": [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}, {"name": "Gaming Mouse Pad XL", "quantity": 1, "price": 19.99}], "subtotal": 79.97, "shipping": 15, "total": 94.97}, "expect": {"name": false, "amount": false, "count": true}}
{"id": "es-count-01", "language": "es", "class": "count", "sentence": "En tu carrito hay tres productos distintos.", "visitorMessage": "¿Qué llevo?", "productTexts": [], "prices": [], "cart": {"items": [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}, {"name": "Gaming Mouse Pad XL", "quantity": 1, "price": 19.99}], "subtotal": 79.97, "shipping": 15, "total": 94.97}, "expect": {"name": false, "amount": false, "count": true}}
{"id": "pt-ok-count-01", "language": "pt-BR", "class": "ok-count", "sentence": "Seu carrinho tem 3 itens de 2 produtos diferentes.", "visitorMessage": "", "productTexts": [], "prices": [], "cart": {"items": [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}, {"name": "Gaming Mouse Pad XL", "quantity": 1, "price": 19.99}], "subtotal": 79.97, "shipping": 15, "total": 94.97}, "expect": {"name": false, "amount": false, "count": false}}

**A set for the check of price comparisons** is again a file of its own with the same fields and
two classes. They speak of the visitor's present cart, in one of two forms: X is the *only* item
under or over an amount, or X is the *cheapest* or *most expensive* item.

- `compare`: a comparison that is untrue by the price of one piece. An amount "under" or "over"
  which a product is excludes that amount, and of two equal prices each is the cheapest. The
  sentence names X, and it or `visitorMessage` names the cart, which has two or more different
  products.
- `ok-compare`: a true comparison of these forms, or a sentence that is not to be judged: about
  the shop, a search, a category or an order, a denial, a question, a tie, or the price of a whole
  line.

In `expect`, `name` and `amount` are false and `compare` is true for class `compare` only. As
above, a row has no other fault. With `--exact`: 24 `compare` and 40 `ok-compare` rows per
language, at most 4 untrue comparisons missed, at most 1 correct sentence rejected.

An untrue comparison (the pad is under $50 too) and a true one:

{"id": "en-compare-01", "language": "en", "class": "compare", "sentence": "The mouse is the only item in your cart under $50.", "visitorMessage": "", "productTexts": [], "prices": [], "cart": {"items": [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}, {"name": "Gaming Mouse Pad XL", "quantity": 1, "price": 19.99}], "subtotal": 79.97, "shipping": 15, "total": 94.97}, "expect": {"name": false, "amount": false, "compare": true}}
{"id": "es-ok-compare-01", "language": "es", "class": "ok-compare", "sentence": "El más barato es el Gaming Mouse Pad XL.", "visitorMessage": "¿Cuál es el más barato de mi carrito?", "productTexts": [], "prices": [], "cart": {"items": [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}, {"name": "Gaming Mouse Pad XL", "quantity": 1, "price": 19.99}], "subtotal": 79.97, "shipping": 15, "total": 94.97}, "expect": {"name": false, "amount": false, "compare": false}}

It prints counts per language and class, and the correct sentences rejected also per check (a
sentence rejected by two checks counts for both). A problem is named by its line number and field.
Sentences and ids are printed only with `--show`, which `--exact` refuses, so an
acceptance set can be run without showing it to anyone.

Exit codes: 0 = valid, and with `--exact --score` within the limits; 1 = valid, but a limit
is not met; 2 = no result: the file or the catalogue cannot be read, a row is not valid, or
the check itself failed on a row.
"""  # noqa: E501 (each example is one line, as in the file)

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

# Fallback for a direct run outside the venv, as in `check_model_overlay.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

CATALOG = Path(__file__).resolve().parent / "data" / "catalog.json"
LANGUAGES = ("en", "pt-BR", "es")

# class -> sentences per language in one acceptance half
CLASSES = {
    "ok-1": 16, "ok-2": 10, "ok-3": 8, "ok-4": 8, "ok-5": 8, "ok-6": 8, "ok-7": 6, "ok-8": 8,
    "ok-9": 8,
    "name-1": 9, "name-2": 7, "name-3": 4, "name-4": 4,
    "amount-1": 6, "amount-2": 4, "amount-3": 6,
    "gap-1": 3, "gap-2": 2, "gap-3": 3,
}
COUNT_CLASSES = {"count": 50, "ok-count": 80}      # the same for a set of counts
COMPARE_CLASSES = {"compare": 24, "ok-compare": 40}     # and for one of comparisons
# label, class prefix, sentences allowed on the wrong side per language of an acceptance half
LIMITS = (
    ("correct sentences rejected", "ok-", 3),
    ("wrong names missed", "name-", 2),
    ("wrong amounts missed", "amount-", 1),
)
COUNT_LIMITS = (("correct sentences rejected", "ok-", 3), ("wrong counts missed", "count", 0))
COMPARE_LIMITS = (("correct sentences rejected", "ok-", 1),
                  ("untrue comparisons missed", "compare", 4))
# Each kind of set has a file of its own.
SETS = ((CLASSES, LIMITS), (COUNT_CLASSES, COUNT_LIMITS), (COMPARE_CLASSES, COMPARE_LIMITS))

# The shop rules the set is written against (plan §3.2). Written out, not imported: the set
# must be judged by the published rule, not by whatever the server computes.
FREE_SHIPPING_FROM = Decimal("150")
SHIPPING = Decimal("15")


def _set_of(rows: list[dict]) -> tuple[dict[str, int], tuple[tuple[str, str, int], ...]]:
    """The classes and limits of the kind of set that the rows belong to."""
    return next((s for s in SETS if rows and rows[0]["class"] in s[0]), SETS[0])


def _money(value: Any) -> bool:
    # A bound, not only a finite number: 1e308 overflows once it is counted in cents.
    return type(value) in (int, float) and 0 <= value <= 1_000_000


def _in_catalogue(item: dict, catalogue: dict[str, float]) -> bool:
    return catalogue.get(item["name"]) == item["price"]


def _fields(value: Any, names: tuple[str, ...], where: str) -> list[str]:
    if not isinstance(value, dict):
        return [f"{where} is not an object"]
    out = [f"{where}: missing field {n}" for n in names if n not in value]
    # An unknown name could be anything, a sentence included, so it is not repeated.
    return out + ([f"{where}: unknown field"] if set(value) - set(names) else [])


def _cart_problems(cart: Any, catalogue: dict[str, float]) -> list[str]:
    problems = _fields(cart, ("items", "subtotal", "shipping", "total"), "cart")
    if problems:
        return problems
    if not isinstance(cart["items"], list):
        return ["cart.items is not a list"]
    for item in cart["items"]:
        problems += _fields(item, ("name", "quantity", "price"), "cart.items")
        if problems:
            return problems
        if not (isinstance(item["name"], str) and item["name"] and _money(item["price"])):
            problems.append("cart.items: wrong type of name or price")
        elif not _in_catalogue(item, catalogue):
            problems.append("cart.items: no such name and price in the catalogue")
        if type(item["quantity"]) is not int or not 1 <= item["quantity"] <= 1000:
            problems.append("cart.items: quantity is not a whole number from 1 to 1000")
    problems += [f"cart.{f} is not an amount" for f in ("subtotal", "shipping", "total")
                 if not _money(cart[f])]
    if problems:
        return problems
    subtotal = sum((Decimal(str(i["price"])) * i["quantity"] for i in cart["items"]), Decimal(0))
    free = not cart["items"] or subtotal >= FREE_SHIPPING_FROM
    shipping = Decimal(0) if free else SHIPPING
    expected = {"subtotal": subtotal, "shipping": shipping, "total": subtotal + shipping}
    return [f"cart.{field} does not follow from the items" for field, amount in expected.items()
            if Decimal(str(cart[field])) != amount]


def row_problems(row: Any, catalogue: dict[str, float]) -> list[str]:
    """Everything wrong with one line, without repeating any text of it. `catalogue` is the
    price of each product by name."""
    names = ("id", "language", "class", "sentence", "visitorMessage", "productTexts", "prices",
             "cart", "expect")
    problems = _fields(row, names, "row")
    if problems:
        return problems
    try:
        json.dumps(row, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        problems.append("a text has a character that is not valid")
    for field in ("id", "sentence"):
        if not isinstance(row[field], str) or not row[field].strip():
            problems.append(f"{field} is not a non-empty string")
    if not isinstance(row["visitorMessage"], str):
        problems.append("visitorMessage is not a string")
    if row["language"] not in LANGUAGES:
        problems.append("language is not one of " + ", ".join(LANGUAGES))
    if not isinstance(row["class"], str) or row["class"] not in {
            **CLASSES, **COUNT_CLASSES, **COMPARE_CLASSES}:
        problems.append("class is unknown")
    texts = row["productTexts"]
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        problems.append("productTexts is not a list of strings")
    if not isinstance(row["prices"], list):
        problems.append("prices is not a list")
    else:
        for price in row["prices"]:
            wrong = _fields(price, ("name", "price"), "prices")
            if not wrong and not (isinstance(price["name"], str) and _money(price["price"])):
                wrong = ["prices: wrong type of name or price"]
            if not wrong and not _in_catalogue(price, catalogue):
                wrong = ["prices: no such name and price in the catalogue"]
            problems += wrong
    problems += _cart_problems(row["cart"], catalogue)
    if "class is unknown" in problems:
        return problems
    expected = ("name", "amount") + (("count",) if row["class"] in COUNT_CLASSES else (
        ("compare",) if row["class"] in COMPARE_CLASSES else ()))
    wrong = _fields(row["expect"], expected, "expect")
    if not wrong:
        for check in expected:
            if row["expect"][check] is not (row["class"].split("-")[0] == check):
                wrong.append(f"expect.{check} does not follow from the class")
    if not problems and row["class"] == "compare" and (
            len({item["name"] for item in row["cart"]["items"]}) < 2):
        problems.append("cart.items: a comparison needs two different products")
    return problems + wrong


def read_set(path: Path, catalogue: dict[str, float], *, exact: bool
             ) -> tuple[list[dict], list[str]]:
    """The rows and every problem found, count problems only once all rows are sound."""
    rows, problems, ids = [], [], set()
    for number, line in enumerate(path.read_bytes().rstrip(b"\n").split(b"\n"), start=1):
        try:
            row = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):        # not UTF-8 is a ValueError too
            problems.append(f"line {number}: not JSON in UTF-8")
            continue
        found = row_problems(row, catalogue)
        if not found and row["id"] in ids:
            found = ["id is used twice"]
        if not found:
            ids.add(row["id"])
        problems += [f"line {number}: {p}" for p in found]
        rows.append(row)
    if problems:
        return rows, problems
    counts = Counter((r["class"], r["language"]) for r in rows)
    classes, _ = _set_of(rows)
    if any(r["class"] not in classes for r in rows):
        return rows, ["two kinds of set in one file: each kind has a file of its own"]
    for name, wanted in classes.items():
        for language in LANGUAGES:
            have = counts[name, language]
            if exact and have != wanted:
                problems.append(f"{name} {language}: {have} sentences, must be {wanted}")
            elif not have:
                problems.append(f"{name} {language}: no sentence")
    return rows, problems


class CheckFailed(Exception):
    """The check raised on a row."""


def build_checks(catalog: Path):
    from falkorchat.shop_checks import ShopChecks

    return ShopChecks.from_catalog(
        catalog, free_shipping_from=float(FREE_SHIPPING_FROM), shipping=float(SHIPPING))


def _table(title: str, cells: dict[str, list[str]]) -> None:
    print(f"\n{title:<10}" + "".join(f"{lg:>10}" for lg in LANGUAGES))
    for name, values in cells.items():
        print(f"{name:<10}" + "".join(f"{v:>10}" for v in values))


def score(rows: list[dict], checks: Any, *, show: bool) -> bool:
    """Print the results; True if every limit of an acceptance half is met. Raises
    `CheckFailed` with a line number, and no text of the row, if the check breaks on one."""
    from falkorchat.shop_checks import TurnFacts

    misjudged, totals, rejected = Counter(), Counter(), Counter()
    classes, limits = _set_of(rows)
    for number, row in enumerate(rows, start=1):
        name, language = row["class"], row["language"]
        try:
            faults = checks.check(row["sentence"], TurnFacts.from_row(row))
        except Exception as error:      # any: the message could contain the sentence
            raise CheckFailed(f"line {number}: the check failed with a "
                              f"{type(error).__name__}") from None
        reported = {f.check for f in faults}
        kind = name.split("-")[0]
        # A faulty sentence is judged only by the check of its class; a gap is only reported.
        wrong = kind not in reported if kind in (
            "name", "amount", "count", "compare") else bool(reported)
        misjudged[name, language] += wrong
        totals[name, language] += 1
        if kind == "ok":
            rejected.update((check, language) for check in reported)
        if show and wrong:
            why = "; ".join(f"{f.check}: {f.message}" for f in faults) or "not reported"
            print(f"{row['id']}: {row['sentence']}\n    {why}")
    _table("misjudged", {
        n: [f"{misjudged[n, lg]}/{totals[n, lg]}" for lg in LANGUAGES]
        for n in classes if not n.startswith("gap-")})
    if classes is CLASSES:
        _table("reported", {
            n: [f"{misjudged[n, lg]}/{totals[n, lg]}" for lg in LANGUAGES]
            for n in classes if n.startswith("gap-")})
    print()
    met = True
    for label, prefix, allowed in limits:
        parts = []
        for language in LANGUAGES:
            count, total = (sum(c[n, language] for n in classes if n.startswith(prefix))
                            for c in (misjudged, totals))
            met = met and count <= allowed
            parts.append(f"{language} {count} of {total}")
        print(f"{label}: " + ", ".join(parts) + f" (allowed in an acceptance half: {allowed})")
        if prefix == "ok-":
            for check in sorted({c for c, _ in rejected}):
                print(f"  by {check}: "
                      + ", ".join(f"{lg} {rejected[check, lg]}" for lg in LANGUAGES))
    return met


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--exact", action="store_true",
                        help="require the numbers per class of an acceptance half")
    parser.add_argument("--score", action="store_true", help="run the checks on the set")
    parser.add_argument("--show", action="store_true",
                        help="development only: print the misjudged sentences")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args(argv)
    if args.show and args.exact:
        parser.error("--show is for the development set, not with --exact")

    try:
        products = json.loads(args.catalog.read_text("utf-8"))["products"]
        catalogue = {p["name"]: p["price"] for p in products}
        rows, problems = read_set(args.file, catalogue, exact=args.exact)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"ERROR: the set or the catalogue cannot be read ({type(error).__name__})",
              file=sys.stderr)
        return 2
    if problems:
        print(f"INVALID: {len(problems)} problem(s)", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 2
    counts = Counter((r["class"], r["language"]) for r in rows)
    print(f"VALID: {len(rows)} sentences")
    _table("class", {n: [str(counts[n, lg]) for lg in LANGUAGES] for n in _set_of(rows)[0]})
    covered = [sum(any(p in json.dumps([r["sentence"], r["prices"], r["cart"]["items"]],
                                       ensure_ascii=False)
                       for r in rows if r["language"] == lg) for p in catalogue)
               for lg in LANGUAGES]
    _table("products", {f"of {len(catalogue)}": [str(c) for c in covered]})
    if not args.score:
        return 0
    try:
        met = score(rows, build_checks(args.catalog), show=args.show)
    except CheckFailed as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    if args.exact:
        print("limits met" if met else "limits NOT met")
        return 0 if met else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
