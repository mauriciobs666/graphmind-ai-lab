"""`scripts/check_set.py`: refuses a broken labelled set and never shows a sentence
(`docs/plans/cyber-storefront-ml.md` §5.2)."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_set.py"
DEV_SET = Path(__file__).parent / "data" / "shop-checks" / "dev_set.jsonl"
LANGUAGES = ("en", "pt-BR", "es")
# Method note §5.2, written out: reading them from the script would let a wrong table pass.
ACCEPTANCE = {
    "ok-1": 16, "ok-2": 10, "ok-3": 8, "ok-4": 8, "ok-5": 8, "ok-6": 8, "ok-7": 6, "ok-8": 8,
    "ok-9": 8, "name-1": 9, "name-2": 7, "name-3": 4, "name-4": 4, "amount-1": 6, "amount-2": 4,
    "amount-3": 6, "gap-1": 3, "gap-2": 2, "gap-3": 3,
}


def _load():
    spec = importlib.util.spec_from_file_location("check_set", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_set = _load()


@pytest.fixture
def rows():
    return [json.loads(line) for line in DEV_SET.read_text("utf-8").splitlines()]


@pytest.fixture
def run(tmp_path, capsys):
    def _run(rows, *options):
        path = tmp_path / "set.jsonl"
        text = "".join(json.dumps(r) + "\n" for r in rows)
        path.write_text(text, "utf-8")
        code = check_set.main([str(path), *options])
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return _run


def _acceptance_sized(rows):
    """The development set repeated or cut to the numbers of an acceptance half."""
    out = []
    for language in LANGUAGES:
        for name, wanted in ACCEPTANCE.items():
            pool = [r for r in rows if r["language"] == language and r["class"] == name]
            for i in range(wanted):
                row = copy.deepcopy(pool[i % len(pool)])
                row["id"] = f"{language}-{name}-{i}"
                out.append(row)
    return out


def test_accepts_the_development_set_and_prints_its_counts(run, rows):
    code, text = run(rows)
    assert code == 0
    counts = Counter((r["class"], r["language"]) for r in rows)
    for name in ACCEPTANCE:
        line = next(ln for ln in text.splitlines() if ln.split()[:1] == [name])
        assert [int(n) for n in line.split()[1:4]] == [counts[name, lg] for lg in LANGUAGES]


@pytest.mark.parametrize("options", [(), ("--exact",), ("--score",)])
def test_never_prints_a_sentence(run, rows, options):
    _, text = run(rows, *options)
    assert not [r["id"] for r in rows if r["sentence"] in text or r["id"] in text]


FIELDS = ("id", "language", "class", "sentence", "visitorMessage", "productTexts", "prices",
          "cart", "expect")


@pytest.mark.parametrize("field", FIELDS)
def test_refuses_a_missing_field(run, rows, field):
    del rows[4][field]
    code, text = run(rows)
    assert code == 2
    assert "line 5" in text and field in text


@pytest.mark.parametrize("path", [
    ("cart", "items"), ("cart", "subtotal"), ("cart", "shipping"), ("cart", "total"),
    ("expect", "name"), ("expect", "amount"),
])
def test_refuses_a_missing_nested_field(run, rows, path):
    del rows[4][path[0]][path[1]]
    code, text = run(rows)
    assert code == 2 and "line 5" in text


@pytest.mark.parametrize("change", [
    lambda r: r.update(sentence="  "),
    lambda r: r.update(sentence=3),
    lambda r: r.update(language="pt"),
    lambda r: r.update(productTexts="text"),
    lambda r: r.update(productTexts=[1]),
    lambda r: r.update(prices=[{"name": "Wireless Mouse Pro"}]),
    lambda r: r.update(prices=[{"name": "Wireless Mouse Pro", "price": "29.99"}]),
    lambda r: r.update(prices=[{"name": "Wireless Mouse Pro", "price": True}]),
    lambda r: r.update(note="extra"),
    lambda r: r.update({"class": "ok-10"}),
    lambda r: r.update(expect={"name": True, "amount": False}),
    lambda r: r.update(expect={"name": 0, "amount": False}),
    lambda r: r.update(visitorMessage=None),
])
def test_refuses_a_malformed_row(run, rows, change):
    assert rows[4]["class"] == "ok-1"
    change(rows[4])
    code, text = run(rows)
    assert code == 2 and "line 5" in text


def test_refuses_a_repeated_id(run, rows):
    rows[4]["id"] = rows[3]["id"]
    code, text = run(rows)
    assert code == 2 and "line 5" in text


def test_refuses_a_line_that_is_not_json(tmp_path, capsys):
    path = tmp_path / "set.jsonl"
    path.write_text('{"id": "secret sentence"\n', "utf-8")
    assert check_set.main([str(path)]) == 2
    captured = capsys.readouterr()
    assert "line 1" in captured.err and "secret" not in captured.err


@pytest.mark.parametrize("field, cart", [
    ("total", {"subtotal": 59.98, "shipping": 15, "total": 74.99}),
    ("subtotal", {"subtotal": 59.97, "shipping": 15, "total": 74.97}),
    ("shipping", {"subtotal": 59.98, "shipping": 0, "total": 59.98}),
])
def test_refuses_wrong_cart_arithmetic(run, rows, field, cart):
    items = [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}]
    rows[4]["cart"] = {"items": items, "subtotal": 59.98, "shipping": 15, "total": 74.98}
    assert run(rows)[0] == 0
    rows[4]["cart"] = {"items": items, **cart}
    code, text = run(rows)
    assert code == 2 and "line 5" in text and field in text


@pytest.mark.parametrize("price, shipping, total", [(149.99, 15, 164.99), (150.0, 0, 150.0)])
def test_free_shipping_starts_at_150(rows, price, shipping, total):
    items = [{"name": "X", "quantity": 1, "price": price}]
    rows[4]["cart"] = {"items": items, "subtotal": price, "shipping": shipping, "total": total}
    known = {p["name"]: p["price"] for p in rows[4]["prices"]}
    assert check_set.row_problems(rows[4], {**known, "X": price}) == []


@pytest.mark.parametrize("change", [
    lambda r: r.update(prices=[{"name": "Wireless Mouse Pro", "price": 31}]),
    lambda r: r.update(prices=[{"name": "Nope", "price": 29.99}]),
    lambda r: r["cart"].update(items=[{"name": "Wireless Mouse Pro", "quantity": 2, "price": 31}],
                               subtotal=62, shipping=15, total=77),
    lambda r: r["cart"].update(items=[{"name": "Nope", "quantity": 1, "price": 29.99}],
                               subtotal=29.99, shipping=15, total=44.99),
    lambda r: r.update(prices=[{"name": "Wireless Mouse Pro", "price": 1e308}]),
    lambda r: r.update(prices=[{"name": "Wireless Mouse Pro", "price": 10**400}]),
    lambda r: r.update(sentence="broken \ud800 text"),
])
@pytest.mark.parametrize("options", [(), ("--exact", "--score")])
def test_refuses_what_is_not_in_the_catalogue_or_breaks_the_check(run, rows, change, options):
    change(rows[4])
    code, text = run(rows, *options)
    assert code == 2 and "line 5:" in text
    assert "Nope" not in text and "broken" not in text


@pytest.mark.parametrize("raw", [
    b'{"id": "secret \xff\xfe"}', b"[" * 200_000, b'"secret"', b"[1]", b"null", b"9" * 5000,
], ids=["not utf-8", "nested", "string", "list", "null", "digits"])
def test_refuses_a_line_no_reader_can_take(tmp_path, capsys, raw):
    path = tmp_path / "set.jsonl"
    path.write_bytes(DEV_SET.read_bytes().split(b"\n")[0] + b"\n" + raw + b"\n")
    assert check_set.main([str(path), "--exact", "--score"]) == 2
    captured = capsys.readouterr()
    assert "line 2:" in captured.err and "secret" not in captured.err + captured.out


@pytest.mark.parametrize("option", ["FILE", "--catalog"])
def test_a_file_that_cannot_be_read_is_not_a_missed_limit(tmp_path, capsys, option):
    gone = str(tmp_path / "gone")
    assert check_set.main([gone] if option == "FILE" else [str(DEV_SET), option, gone]) == 2
    assert capsys.readouterr().err


def test_a_price_has_a_bound_whatever_the_catalogue_says(rows):
    rows[4]["prices"] = [{"name": "X", "price": 1e308}]
    assert check_set.row_problems(rows[4], {"X": 1e308})


def test_refuses_a_good_row_with_bytes_that_are_not_utf_8(tmp_path, capsys):
    path = tmp_path / "set.jsonl"
    first, rest = DEV_SET.read_bytes().split(b"\n", 1)
    path.write_bytes(first.replace(b'"sentence": "', b'"sentence": "\xff', 1) + b"\n" + rest)
    assert check_set.main([str(path)]) == 2
    assert "line 1:" in capsys.readouterr().err


def test_a_misjudged_sentence_is_printed_only_on_request(run, rows, monkeypatch):
    class Blind:
        def check(self, sentence, facts):
            return []

    monkeypatch.setattr(check_set, "build_checks", lambda catalog: Blind())
    missed = next(r["sentence"] for r in rows if r["class"] == "name-1")
    assert missed not in run(rows, "--score")[1]
    assert missed in run(rows, "--score", "--show")[1]


def test_a_crash_of_the_check_names_the_line_only(run, rows, monkeypatch):
    full = _acceptance_sized(rows)

    class Broken:
        def check(self, sentence, facts):
            if sentence == full[2]["sentence"]:
                raise RuntimeError(sentence)
            return []

    monkeypatch.setattr(check_set, "build_checks", lambda catalog: Broken())
    code, text = run(full, "--exact", "--score")
    assert code == 2 and "line 3:" in text and "RuntimeError" in text
    assert full[2]["sentence"] not in text


def test_an_empty_cart_is_three_zeros(run, rows):
    rows[4]["cart"] = {"items": [], "subtotal": 0, "shipping": 15, "total": 15}
    assert run(rows)[0] == 2


def test_the_development_set_needs_every_class_in_every_language(run, rows):
    kept = [r for r in rows if (r["language"], r["class"]) != ("es", "gap-2")]
    code, text = run(kept)
    assert code == 2 and "gap-2" in text and "es" in text


def test_exact_numbers_are_asked_only_of_an_acceptance_set(run, rows):
    assert run(rows)[0] == 0
    assert run(rows, "--exact")[0] == 2
    full = _acceptance_sized(rows)
    assert len(full) == 384
    assert run(full, "--exact")[0] == 0


@pytest.mark.parametrize("change", ["one less", "one more", "moved"])
def test_exact_refuses_a_wrong_class_count(run, rows, change):
    full = _acceptance_sized(rows)
    assert full[0]["class"] == "ok-1"
    if change == "one less":
        del full[0]
    elif change == "one more":
        full.append({**full[0], "id": "extra"})
    else:
        full[0]["class"] = "ok-2"
    code, text = run(full, "--exact")
    assert code == 2 and "ok-1" in text and "en" in text


class _Checks:
    """Reports what the test plants, by sentence."""

    def __init__(self, reports):
        self.reports = reports

    def check(self, sentence, facts):
        found = self.reports.get(sentence, ())
        return [type("Fault", (), {"check": c, "message": "why"})() for c in found]


def _spanish_count(text, label):
    line = next(ln for ln in text.splitlines() if ln.startswith(label))
    return int(re.search(r", es (\d+) of \d+", line)[1])


@pytest.fixture
def planted(run, rows, monkeypatch):
    def _planted(change):
        full = _acceptance_sized(rows)
        for i, row in enumerate(full):
            row["sentence"] = f"sentence {i}"
        reports = {r["sentence"]: [c for c in ("name", "amount") if r["expect"][c]] for r in full}
        change([r for r in full if r["language"] == "es"], reports)
        monkeypatch.setattr(check_set, "build_checks", lambda catalog: _Checks(reports))
        return run(full, "--exact", "--score")

    return _planted


@pytest.mark.parametrize("prefix, allowed, label", [
    ("ok-", 3, "correct sentences rejected"),
    ("name-", 2, "wrong names missed"),
    ("amount-", 1, "wrong amounts missed"),
])
def test_the_verdict_changes_just_past_each_limit(planted, prefix, allowed, label):
    def wrong(count):
        def change(rows, reports):
            for row in [r for r in rows if r["class"].startswith(prefix)][:count]:
                # The other check's report must not count for a faulty sentence.
                reports[row["sentence"]] = {"ok-": ["amount"], "name-": ["amount"],
                                            "amount-": ["name"]}[prefix]
        return change

    code, text = planted(wrong(allowed))
    assert code == 0
    assert _spanish_count(text, label) == allowed
    code, text = planted(wrong(allowed + 1))
    assert code == 1
    assert _spanish_count(text, label) == allowed + 1


def test_show_prints_the_misjudged_sentences_for_development(run, rows, monkeypatch):
    monkeypatch.setattr(check_set, "build_checks", lambda catalog: _Checks({}))
    missed = next(r for r in rows if r["class"] == "name-1")
    assert missed["sentence"] in run(rows, "--score", "--show")[1]


def test_show_is_refused_for_an_acceptance_set(run, rows):
    with pytest.raises(SystemExit):
        run(rows, "--exact", "--score", "--show")


# --- a set for the check of counts ----------------------------------------------------------------

COUNT_SET = {"count": 50, "ok-count": 80}


def _count_rows():
    items = [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99}]
    cart = {"items": items, "subtotal": 59.98, "shipping": 15, "total": 74.98}
    say = {"count": "Your cart has 3 items.", "ok-count": "Your cart has 2 items."}
    return [{"id": f"{language}-{name}-{i}", "language": language, "class": name,
             "sentence": say[name], "visitorMessage": "", "productTexts": [], "prices": [],
             "cart": cart, "expect": {"name": False, "amount": False, "count": name == "count"}}
            for language in LANGUAGES for name, wanted in COUNT_SET.items()
            for i in range(wanted)]


def test_a_count_set_is_valid_and_scored_with_one_command(run):
    rows = _count_rows()
    code, text = run(rows, "--exact", "--score")
    assert code == 0 and "limits met" in text
    assert "wrong counts missed: en 0 of 50, pt-BR 0 of 50, es 0 of 50" in text
    assert "correct sentences rejected: en 0 of 80, pt-BR 0 of 80, es 0 of 80" in text
    assert "Your cart" not in text and "wrong names" not in text


def test_a_small_count_set_is_enough_without_exact(run):
    rows = [r for r in _count_rows() if r["id"].endswith("-0")]
    assert run(rows, "--score")[0] == 0
    code, text = run(rows, "--exact")
    assert code == 2 and "count en: 1 sentences, must be 50" in text


@pytest.mark.parametrize("change", [
    lambda r: r["expect"].pop("count"),
    lambda r: r["expect"].update(count=False),
    lambda r: r["expect"].update(name=True),
    lambda r: r.pop("cart"),
])
def test_refuses_a_malformed_count_row(run, change):
    rows = _count_rows()
    change(rows[4])
    code, text = run(rows)
    assert code == 2 and "line 5" in text


def test_the_expected_count_is_no_field_of_the_other_classes(run, rows):
    rows[4]["expect"]["count"] = False
    code, text = run(rows)
    assert code == 2 and "line 5" in text


def test_count_rows_are_not_mixed_with_others(run, rows):
    code, text = run(rows + _count_rows())
    assert code == 2 and "two kinds of set" in text


@pytest.mark.parametrize("name, reports, allowed, label", [
    ("count", ["name"], 0, "wrong counts missed"),      # another check's report is no catch
    ("ok-count", ["count"], 3, "correct sentences rejected"),
    ("ok-count", ["name"], 3, "correct sentences rejected"),
])
def test_the_verdict_on_counts_changes_just_past_each_limit(
        run, monkeypatch, name, reports, allowed, label):
    rows = _count_rows()
    for i, row in enumerate(rows):
        row["sentence"] = f"sentence {i}"
    for wrong, expected in ((allowed, 0), (allowed + 1, 1)):
        found = {r["sentence"]: ["count"] for r in rows if r["class"] == "count"}
        for row in [r for r in rows if (r["language"], r["class"]) == ("es", name)][:wrong]:
            found[row["sentence"]] = reports
        monkeypatch.setattr(check_set, "build_checks", lambda catalog, f=found: _Checks(f))
        code, text = run(rows, "--exact", "--score")
        assert code == expected
        assert _spanish_count(text, label) == wrong


# --- a set for the check of comparisons ----------------------------------------------------------

COMPARE_SET = {"compare": 24, "ok-compare": 40}


def _compare_rows():
    items = [{"name": "Wireless Mouse Pro", "quantity": 2, "price": 29.99},
             {"name": "Gaming Mouse Pad XL", "quantity": 1, "price": 19.99}]
    cart = {"items": items, "subtotal": 79.97, "shipping": 15, "total": 94.97}
    return [{"id": f"{language}-{name}-{i}", "language": language, "class": name,
             "sentence": f"sentence {language} {name} {i}", "visitorMessage": "",
             "productTexts": [], "prices": [], "cart": copy.deepcopy(cart),
             "expect": {"name": False, "amount": False, "compare": name == "compare"}}
            for language in LANGUAGES for name, wanted in COMPARE_SET.items()
            for i in range(wanted)]


def test_a_set_of_comparisons_is_valid_and_scored_with_one_command(run, monkeypatch):
    rows = _compare_rows()
    found = {r["sentence"]: ["compare"] for r in rows if r["class"] == "compare"}
    monkeypatch.setattr(check_set, "build_checks", lambda catalog: _Checks(found))
    code, text = run(rows, "--exact", "--score")
    assert code == 0 and "limits met" in text
    assert "untrue comparisons missed: en 0 of 24, pt-BR 0 of 24, es 0 of 24" in text
    assert "correct sentences rejected: en 0 of 40, pt-BR 0 of 40, es 0 of 40" in text
    assert "sentence en" not in text and "wrong names" not in text and "counts" not in text


@pytest.mark.parametrize("name, wanted", COMPARE_SET.items())
def test_exact_numbers_of_a_set_of_comparisons(run, name, wanted):
    rows = _compare_rows()
    rows.remove(next(r for r in rows if (r["language"], r["class"]) == ("es", name)))
    assert run(rows)[0] == 0
    code, text = run(rows, "--exact")
    assert code == 2 and f"{name} es: {wanted - 1} sentences, must be {wanted}" in text


@pytest.mark.parametrize("change", [
    lambda r: r["expect"].pop("compare"),
    lambda r: r["expect"].update(compare=False),
    lambda r: r["expect"].update(name=True),
    lambda r: r["expect"].update(count=False),
    lambda r: r["cart"].update(items=r["cart"]["items"][:1], subtotal=59.98, total=74.98),
])
def test_refuses_a_malformed_row_of_comparisons(run, change):
    rows = _compare_rows()
    change(rows[4])
    code, text = run(rows)
    assert code == 2 and "line 5" in text


def test_a_correct_comparison_may_have_any_cart(run):
    rows = _compare_rows()
    assert rows[24]["class"] == "ok-compare"
    rows[24]["cart"] = {"items": [], "subtotal": 0, "shipping": 0, "total": 0}
    assert run(rows)[0] == 0


@pytest.mark.parametrize("others", ["names", "counts"])
def test_rows_of_comparisons_are_not_mixed_with_others(run, rows, others):
    code, text = run(_compare_rows() + (rows if others == "names" else _count_rows()))
    assert code == 2 and "two kinds of set" in text


@pytest.mark.parametrize("name, reports, allowed, label", [
    ("compare", ["name", "count"], 4, "untrue comparisons missed"),
    ("ok-compare", ["compare"], 1, "correct sentences rejected"),
    ("ok-compare", ["amount"], 1, "correct sentences rejected"),
])
def test_the_verdict_on_comparisons_changes_just_past_each_limit(
        run, monkeypatch, name, reports, allowed, label):
    rows = _compare_rows()
    for wrong, expected in ((allowed, 0), (allowed + 1, 1)):
        found = {r["sentence"]: ["compare"] for r in rows if r["class"] == "compare"}
        for row in [r for r in rows if (r["language"], r["class"]) == ("es", name)][:wrong]:
            found[row["sentence"]] = reports
        monkeypatch.setattr(check_set, "build_checks", lambda catalog, f=found: _Checks(f))
        code, text = run(rows, "--exact", "--score")
        assert code == expected
        assert _spanish_count(text, label) == wrong


def test_the_rejections_are_printed_per_check(run, monkeypatch):
    """So that those of an older check are not taken for the new one's."""
    rows = _compare_rows()
    found = {"sentence en ok-compare 0": ["amount"], "sentence en ok-compare 1": ["amount"],
             "sentence en ok-compare 2": ["compare", "amount"],
             "sentence es ok-compare 0": ["compare"],
             "sentence en compare 0": ["compare", "count"]}     # not a correct sentence
    monkeypatch.setattr(check_set, "build_checks", lambda catalog: _Checks(found))
    code, text = run(rows, "--exact", "--score")
    assert code == 1
    assert [ln.strip() for ln in text.splitlines() if ln.startswith("  ")] == [
        "by amount: en 3, pt-BR 0, es 0", "by compare: en 1, pt-BR 0, es 1"]
    assert "correct sentences rejected: en 3 of 40, pt-BR 0 of 40, es 1 of 40" in text


def test_the_examples_in_the_header_are_valid():
    products = json.loads(check_set.CATALOG.read_text("utf-8"))["products"]
    catalogue = {p["name"]: p["price"] for p in products}
    lines = [ln.strip() for ln in check_set.__doc__.splitlines() if ln.strip().startswith("{")]
    found = [json.loads(ln) for ln in lines]
    assert {r["class"] for r in found} == {*COUNT_SET, *COMPARE_SET}
    assert [check_set.row_problems(r, catalogue) for r in found] == [[] for _ in found]
