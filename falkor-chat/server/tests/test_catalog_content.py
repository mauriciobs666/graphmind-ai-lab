"""Checks on the product content file, `scripts/data/catalog.json` (pure, no database).

The file is the one source of what a product page shows and what the agent knows
(`docs/plans/cyber-storefront.md` §3.1). Names, categories and prices are written out
here on purpose: reading them from the file or the seed would let a wrong edit pass.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pytest

CATALOG_PATH = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"

LOCALES = ("en", "pt-BR", "es")

# (productId, name, category, price), in catalogue order.
EXPECTED = [
    ("wireless-mouse-pro", "Wireless Mouse Pro", "Peripherals", 29.99),
    ("mechanical-keyboard-k200", "Mechanical Keyboard K200", "Peripherals", 89.99),
    ("gaming-mouse-pad-xl", "Gaming Mouse Pad XL", "Peripherals", 19.99),
    ("webcam-hd-1080p", "Webcam HD 1080p", "Peripherals", 59.99),
    ("27-inch-4k-monitor", "27-inch 4K Monitor", "Displays", 349.99),
    ("usb-c-hub-7-in-1", "USB-C Hub 7-in-1", "Accessories", 39.99),
    ("laptop-stand-aluminum", "Laptop Stand Aluminum", "Accessories", 34.99),
    ("wireless-charging-pad", "Wireless Charging Pad", "Accessories", 24.99),
    (
        "noise-cancelling-headphones-x3",
        "Noise Cancelling Headphones X3",
        "Audio",
        199.99,
    ),
    ("bluetooth-speaker-mini", "Bluetooth Speaker Mini", "Audio", 49.99),
    ("portable-ssd-1tb", "Portable SSD 1TB", "Storage", 109.99),
    ("smartwatch-series-5", "Smartwatch Series 5", "Wearables", 249.99),
    ("fitness-tracker-band", "Fitness Tracker Band", "Wearables", 79.99),
    ("action-camera-4k", "Action Camera 4K", "Cameras", 179.99),
    ("smart-home-hub", "Smart Home Hub", "Smart Home", 89.99),
]
PRODUCT_IDS = [row[0] for row in EXPECTED]

EXPECTED_BADGES = {
    "noise-cancelling-headphones-x3": "bestseller",
    "smartwatch-series-5": "bestseller",
    "mechanical-keyboard-k200": "new",
    "action-camera-4k": "new",
}
EXPECTED_FEATURED = [
    "noise-cancelling-headphones-x3",
    "mechanical-keyboard-k200",
    "smartwatch-series-5",
    "action-camera-4k",
]

TEXT_FIELDS = {"categoryLabel", "tagline", "description", "specs", "imageAlt"}
PRODUCT_FIELDS = {"productId", "name", "category", "price", "relatedIds", "text"}
OPTIONAL_PRODUCT_FIELDS = {"badge", "featuredRank"}

TAGLINE_MAX = 60
DESCRIPTION_MAX = 280
SPEC_COUNT = 5
SPEC_MAX = 45

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
# Version numbers keep their point in every language.
_VERSION_RE = re.compile(r"(?:Bluetooth|USB) \d\.\d")
# The sign that must not stand between two digits: pt-BR writes a decimal comma, the
# shop's (Latin American) Spanish and English a point.
_WRONG_DECIMAL_RE = {
    "en": re.compile(r"\d,\d"),
    "pt-BR": re.compile(r"\d\.\d"),
    "es": re.compile(r"\d,\d"),
}


def _load() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def _product(product_id: str) -> dict:
    return next(p for p in _load()["products"] if p["productId"] == product_id)


def _length(text: str) -> int:
    """Characters as a reader sees them: an accented letter counts once."""
    return len(unicodedata.normalize("NFC", text))


def _spec_length(spec: dict) -> int:
    """A specification is counted as one line, `label: value`, so the colon and the
    space count too."""
    return _length(f"{spec['label']}: {spec['value']}")


def _numbers(text: str) -> list[str]:
    """Every number in the text, sorted (word order differs between languages), with
    the decimal comma of pt-BR read as a point."""
    return sorted(n.replace(",", ".") for n in _NUMBER_RE.findall(text))


each_product = pytest.mark.parametrize("product_id", PRODUCT_IDS)
each_locale = pytest.mark.parametrize("locale", LOCALES)


def test_products_names_categories_and_prices_are_todays():
    actual = [(p["productId"], p["name"], p["category"], p["price"]) for p in _load()["products"]]
    assert actual == EXPECTED


def test_locales_are_the_three_shop_languages():
    assert _load()["locales"] == list(LOCALES)


@each_product
def test_product_has_the_known_fields_and_the_three_languages(product_id):
    product = _product(product_id)
    assert set(product) - OPTIONAL_PRODUCT_FIELDS == PRODUCT_FIELDS
    assert set(product["text"]) == set(LOCALES)


@each_locale
@each_product
def test_text_is_complete_and_has_no_empty_field(product_id, locale):
    text = _product(product_id)["text"][locale]
    assert set(text) == TEXT_FIELDS
    values = [text[field] for field in TEXT_FIELDS - {"specs"}]
    for spec in text["specs"]:
        assert set(spec) == {"label", "value"}
        values += spec.values()
    for value in values:
        assert isinstance(value, str)
        assert value and value == value.strip()


@each_locale
@each_product
def test_text_is_within_the_limits(product_id, locale):
    text = _product(product_id)["text"][locale]
    assert _length(text["tagline"]) <= TAGLINE_MAX
    assert _length(text["description"]) <= DESCRIPTION_MAX
    assert len(text["specs"]) == SPEC_COUNT
    too_long = [s for s in text["specs"] if _spec_length(s) > SPEC_MAX]
    assert too_long == []


@pytest.mark.parametrize("locale", ["pt-BR", "es"])
@each_product
def test_numbers_agree_with_the_english_text(product_id, locale):
    """Specs are compared position by position, so a changed order fails as well
    wherever the specs carry numbers."""
    texts = _product(product_id)["text"]
    english, other = texts["en"], texts[locale]
    assert [_numbers(s["value"]) for s in other["specs"]] == [
        _numbers(s["value"]) for s in english["specs"]
    ]
    for field in ("tagline", "description"):
        assert _numbers(other[field]) == _numbers(english[field]), field


@each_locale
@each_product
def test_decimals_use_the_sign_of_the_language(product_id, locale):
    text = _product(product_id)["text"][locale]
    values = [text["tagline"], text["description"], *(s["value"] for s in text["specs"])]
    for value in values:
        assert not _WRONG_DECIMAL_RE[locale].search(_VERSION_RE.sub("", value)), value


@each_product
def test_related_products_are_three_other_known_products(product_id):
    related = _product(product_id)["relatedIds"]
    assert len(related) == 3
    assert len(set(related)) == 3
    assert product_id not in related
    assert set(related) <= set(PRODUCT_IDS)


def test_badges_are_on_the_planned_products_only():
    badges = {p["productId"]: p["badge"] for p in _load()["products"] if "badge" in p}
    assert badges == EXPECTED_BADGES


def test_featured_ranks_give_the_four_front_page_products_in_order():
    ranked = sorted(
        (p["featuredRank"], p["productId"]) for p in _load()["products"] if "featuredRank" in p
    )
    assert ranked == list(enumerate(EXPECTED_FEATURED, start=1))


@each_locale
def test_each_category_has_one_label_per_language(locale):
    pairs = {(p["category"], p["text"][locale]["categoryLabel"]) for p in _load()["products"]}
    categories = {category for category, _ in pairs}
    labels = {label for _, label in pairs}
    assert len(categories) == len(labels) == len(pairs) == 8


def test_english_category_labels_are_the_category_names():
    for product in _load()["products"]:
        assert product["text"]["en"]["categoryLabel"] == product["category"]


def test_product_words_cover_the_three_languages():
    assert set(_load()["productWords"]) == set(LOCALES)


@each_locale
def test_product_words_are_single_lowercase_words(locale):
    """A hyphenated word ("alto-falante") counts as one. A word can also be a category label
    ("Monitores"): `test_shop_checks` shows that the label still passes."""
    words = _load()["productWords"][locale]
    assert words
    assert len(words) == len(set(words))
    for word in words:
        assert word == word.lower() and all(part.isalpha() for part in word.split("-"))


@pytest.mark.parametrize(
    ("locale", "words"),
    [("en", "can go in the pool"), ("pt-BR", "pode ir à piscina"), ("es", "puede ir a la piscina")],
)
def test_products_with_the_same_water_rating_say_the_same_about_the_pool(locale, words):
    """FR-5, decision of 2026-12-28: the band's page may not be silent on what the watch's says."""
    texts = {p["productId"]: p["text"][locale] for p in _load()["products"]}
    rated = {i for i, text in texts.items() if any(s["value"] == "5 ATM" for s in text["specs"])}
    assert rated == {"smartwatch-series-5", "fitness-tracker-band"}
    assert {i for i, text in texts.items() if words in text["description"]} == rated
