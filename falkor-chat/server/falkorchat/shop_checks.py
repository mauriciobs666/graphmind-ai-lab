"""Four checks on the sentences the shop's agent writes itself (pure, no I/O after loading).

The server writes the facts of a reply (names, prices, cart). What the agent adds in its own
words is tested here, one sentence at a time, before it is posted:

- **name**: something is presented as a product name, or built on a model mark such as "XL",
  that is not a name of the catalogue spelled exactly; or the words say in everyday words which
  products the shop has or was found to have (`shop_selections`);
- **amount**: an amount of money is not a figure of the shop at that moment, or stands beside
  the wrong product or label;
- **count**: a number of items or products said of the visitor's cart or order is not the right
  one, or a quantity beside an exact name is not that of its line (`shop_counts`);
- **compare**: a product is said to be the cheapest, the most expensive or the only one under or
  over an amount in the visitor's cart, and is not (`shop_comparisons`).

Design: `docs/plans/cyber-storefront.md` §3.6 (d); what counts as a fault:
`docs/plans/cyber-storefront-ml.md` §3.1. The rules look only at spelling, position and
numbers. Claimed actions and wrong descriptions in ordinary lower-case words are not checked,
because correct sentences look the same.

Use: build one `ShopChecks` at start-up, then call `check_reply(text, facts)` per reply or
`check(sentence, facts)` per sentence, with the `TurnFacts` of the turn.
"""

from __future__ import annotations

import json
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from pathlib import Path
from typing import Any

from .shop_comparisons import Read, wrong_comparison
from .shop_counts import (
    Held,
    ListLine,
    Seen,
    Talk,
    WrongCount,
    is_cart_heading,
    talk_after,
    talk_of_visitor,
    wrong_counts,
    wrong_list,
)
from .shop_kinds import kinds_in, with_kinds
from .shop_selections import Announced, announced_after, everyday_products, listed_product
from .shop_shipping import (
    FEE,
    LIMIT,
    ZERO,
    is_placed,
    names_cart,
    settled_limits,
    speaks_of_shipping,
    wrong_shipping,
)

LANGUAGES = ("en", "pt-BR", "es")

# Also the ordinary words for the thing, so allowed in lower case in running text (note §3.1).
ORDINARY_NAMES = ("Smart Home Hub", "Wireless Charging Pad", "Fitness Tracker Band",
                  "27-inch 4K Monitor")

# Other words for a category of the shop, beside the labels its pages show.
OTHER_CATEGORY_NAMES = {
    "en": ("Displays", "Screens", "Monitors", "Screens and monitors", "Monitors and screens"),
    "pt-BR": ("Telas", "Displays", "Telas e monitores", "Monitores e telas",
              "Vestíveis"),
    "es": ("Pantallas", "Displays", "Pantallas y monitores", "Monitores y pantallas"),
}

# Groups of goods that may head a list line or stand alone on it: "- Teclados: Mechanical
# Keyboard K200". One plural word each; "Teclado mecánico" is no group.
GROUP_NAMES = {
    "en": ("Keyboards", "Mice", "Mousepads", "Webcams", "Hubs", "Speakers", "Headphones",
           "Chargers", "Stands", "Smartwatches", "Watches", "Trackers", "Bands", "SSDs",
           "Drives", "Adapters"),
    "pt-BR": ("Teclados", "Mouses", "Mousepads", "Webcams", "Hubs", "Alto-falantes", "Fones",
              "Headphones", "Carregadores", "Suportes", "Relógios", "Smartwatches", "Pulseiras",
              "SSDs", "Adaptadores"),
    "es": ("Teclados", "Ratones", "Mouses", "Mousepads", "Alfombrillas", "Webcams", "Hubs",
           "Altavoces", "Parlantes", "Bocinas", "Auriculares", "Audífonos", "Cargadores",
           "Soportes", "Relojes", "Smartwatches", "Pulseras", "SSDs", "Discos", "Adaptadores"),
}

MAX_MULTIPLE = 20
MAX_SENTENCE = 1200      # characters; the work grows with the square of the length
MAX_AMOUNTS = 40         # in one sentence
NEARBY = 100             # characters before an amount that can say what it is


# --- public types ------------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnFacts:
    """What the shop knows in this turn. `cart` and each of `orders` have the shape of
    `services.get_cart`: `{items: [{name, quantity, price}], subtotal, shipping, total}`; an
    order may also have the shape the services return it in, `lines` with `unitPrice`."""

    language: str
    visitor_message: str = ""
    product_texts: Sequence[str] = ()              # page texts returned by this turn's tools
    prices: Sequence[Mapping[str, Any]] = ()       # {name, price} in this turn's results
    cart: Mapping[str, Any] = field(default_factory=dict)
    orders: Sequence[Mapping[str, Any]] = ()       # orders placed or read in this turn
    cart_shown: bool = False    # the shop's own cart stands above the words, without other products
    selection: bool = False     # this turn's tools returned products to choose from

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> TurnFacts:
        """From one line of a labelled set (method note §5.2)."""
        return cls(language=row["language"], visitor_message=row["visitorMessage"],
                   product_texts=tuple(row["productTexts"]), prices=tuple(row["prices"]),
                   cart=row["cart"])


@dataclass(frozen=True)
class Fault:
    check: str      # "name" | "amount" | "count" | "compare" | "shipping"
    #                 | "length" (too long or too many amounts)
    found: str      # the words at fault, as written
    message: str    # why, in words the model can be told
    of_cart: bool = False       # a wrong count or comparison of the cart, not of an order


@dataclass(frozen=True)
class Sentence:
    """One sentence of a reply. `reply[start:end]` is the sentence with the white space
    round it, so the spans of a reply join up to the whole reply."""

    text: str
    start: int
    end: int
    faults: tuple[Fault, ...] = ()


# --- sentences ---------------------------------------------------------------------------------

_LIST_MARKER = r"[ \t]*(?:[-*•‣–—+][ \t]+|\d{1,2}[.)][ \t]+|#{1,6}[ \t]+|>[ \t]*)"
_SENTENCE_END = re.compile(r"(?<![.!?…])[.!?…]++[\"'”’»)\]*_`]*+(?=\s)")
_ABBREVIATION = re.compile(
    r"(?:^|[\s(])(?:av|avda|ave|st|rd|dr|dra|sr|sra|mr|mrs|ms|nº|n|apt|apto|dpto|vs|approx|aprox"
    r"|e\.g|i\.e|p\.ej|p\.\s?ex|ej|ex|tel|cra|col|r)\.$", re.IGNORECASE)
_BEFORE_A_NUMBER = re.compile(r"(?:^|[\s(])no\.$", re.IGNORECASE)     # else it is the answer "No."


def split_sentences(text: str) -> list[Sentence]:
    """Split a reply into sentences and list items.

    A line break always ends one. A full stop does only before white space, so "$1,234.56"
    and "2.4 GHz" stay whole, and not after a list number, an abbreviation, or before a
    lower-case letter."""
    spans: list[tuple[int, int]] = []
    position = 0
    for line in text.splitlines(keepends=True):
        marker = re.match(_LIST_MARKER, line)
        start, search = 0, marker.end() if marker else 0
        for end in _SENTENCE_END.finditer(line, search):
            rest = line[end.end():].lstrip()
            word = line[max(start, end.start() - 12):end.start() + 1]
            if (not rest or rest[0].islower() or _ABBREVIATION.search(word)
                    or rest[0].isdigit() and _BEFORE_A_NUMBER.search(word)):
                continue
            stop = end.end() + len(line[end.end():]) - len(rest)
            spans.append((position + start, position + stop))
            start = stop
        spans.append((position + start, position + len(line)))
        position += len(line)
    out: list[Sentence] = []
    lead = 0
    for start, end in spans:
        if not text[start:end].strip():
            # Blank text belongs to the sentence before it, or to the first one.
            if out:
                out[-1] = Sentence(out[-1].text, out[-1].start, end)
            continue
        out.append(Sentence(text[start:end].strip(), start if out else lead, end))
    return out


# --- shared text handling ----------------------------------------------------------------------

_SAME_LOOK = {0x2010: "-", 0x2011: "-", 0x00A0: " ", 0x202F: " ", 0x2009: " ", 0x2007: " ",
              0xE000: " ", 0xE001: " "}      # the last two are _NAME and _SETTLED below
_DASH = "‒–—−\\-"      # inside a character class
_SEPARATOR = rf"[\s{_DASH}]*"
# Private-use characters stand in for text that is settled, so positions stay the same.
_NAME, _SETTLED = "\ue000", "\ue001"
_TOKEN = re.compile(rf"{_NAME}+|{_SETTLED}+|\w+(?:[-'’]\w+)*|[^\w\s]")

# Words that end a name-like phrase. Function words and the commonest verbs, all languages.
_STOP = frozenset("""
a an the this that these those my your our his her its their it he she we you they i and or but
so if when while is are was be has have had do does can will would on in at from to by as than
into over under about more less not no yes here there also just only both each one ones who
which what cost costs comes come goes works look looks try see take get add buy want need like
love recommend suggest i'd i'll i'm it's that's
o os um uma uns umas este esta esse essa isso isto aquele aquela meu minha seu sua seus suas
nosso nossa ele ela eles elas você vocês eu e ou mas que se é são foi ser está estão tem têm
temos no na nos nas ao à pelo pela em até como mais menos não sim já também só custa custam sai
saem fica ficam vale quer recomendo sugiro veja adicionei coloquei combina funciona
el la los las un una unos unas esta estos estas ese esa eso aquel mi tu tus su sus nuestro
nuestra él ella ellos ellas usted ustedes tú yo y u pero si es son fue ser está están tiene
tienen tenemos en al hasta más menos ya también solo sólo cuesta cuestan queda quedan quieres
recomiendo sugiero mira lleva llévate prueba agrego agregué puse combina funciona te lo le
""".split())
_CONNECTORS = frozenset("de del da do das dos para com con sin sem for with of la el".split())
_DETERMINERS = frozenset("a an the um uma o os as un una el la los las".split())
# Written with a capital wherever they stand, so the capital says nothing.
_TECH = frozenset("""
bluetooth qi wi-fi wifi android iphone ipad ios macos mac macbook windows linux zigbee matter
displayport type-c usb-c usb-a microsd apple samsung google amazon alexa sony logitech dell
lenovo xiaomi motorola galaxy playstation xbox nintendo switch chromebook zoom teams netflix
spotify instagram youtube whatsapp ethernet thunderbolt amoled
monday tuesday wednesday thursday friday saturday sunday january february march april may june
july august september october november december christmas natal navidad
""".split())
_BRANDED = re.compile(
    r"\b(?:MacBook|iPad|iPhone|AirPods|Surface|Galaxy|Pixel|PlayStation|Xbox|GoPro|Echo)"
    r"(?:[ -](?:\d{1,2}\w?|[A-Z]\d{1,2}|Pro|Max|Mini|Air|Ultra|Plus|Series|SE|Buds|Watch|Tab))+\b")
_CAPS = r"[A-ZÀ-Þ][\w'’]*\.?"
_ADDRESS = re.compile(
    rf"\b(?:Rua|R\.|Avenida|Av\.?|Avda\.?|Alameda|Travessa|Praça|Rodovia|Estrada|Bairro|Calle|C/|"
    rf"Carrera|Cra\.?|Paseo|Plaza|Camino|Jirón|Bulevar|Boulevard|Colonia|Barrio)"
    rf"(?:\s+(?:{_CAPS}|\d+|(?:del?|d[ao]s?|l[ao]s?|el|e|y)\b))+"
    rf"|\b\d+\s+(?:{_CAPS}\s+)+(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|"
    rf"Court|Ct|Square|Sq|Way|Place|Pl)\b\.?")

# Model marks of the catalogue's names, as a visitor or a model may write them.
_MARKS = [re.compile(p) for p in (
    r"(?i:\bx{1,3}l\b)",
    rf"(?i:\bk{_SEPARATOR}200\b)",
    rf"\bX{_SEPARATOR}3\b|\bx3\b",
    rf"(?i:\bs[eé]ries?{_SEPARATOR}(?:5|five|cinco)\b)",
    rf"(?i:\b(?:7|seven|sete|siete){_SEPARATOR}(?:in|em|en){_SEPARATOR}(?:1|one|um|uno)\b)",
    r"\bP(?:ro|RO)s?\b",
)]
_PRO = _MARKS[-1]

_OPENING = set(":\"“«‘(¿¡[—–•|/>")


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int
    first: bool      # a capital here says nothing: start of the sentence, or after ":" etc.

    @property
    def fold(self) -> str:
        return self.text.casefold()


class _Text:
    """One sentence as the visitor sees it: bold marks and list marker taken out and
    remembered."""

    def __init__(self, sentence: str):
        text = unicodedata.normalize("NFC", sentence).translate(_SAME_LOOK).strip()
        marker = re.match(_LIST_MARKER, text)
        self.is_item = bool(marker)
        text = text[marker.end():] if marker else text
        plain, spans, opened = "", [], None
        position = 0
        # A single "_" is a mark only at the edge of a word, not in "snake_case".
        for mark in re.finditer(r"\*{1,3}|__|`|(?<!\w)_(?=\w)|(?<=\w)_(?!\w)", text):
            plain += text[position:mark.start()]
            position = mark.end()
            around = text[mark.start() - 1:mark.start()] + text[mark.end():mark.end() + 1]
            if around.isspace() and len(around) == 2:     # "2 * 3"
                plain += mark.group()
            elif opened is None:
                opened = len(plain)
            else:
                spans.append((opened, len(plain)))
                opened = None
        self.plain = plain + text[position:]
        if opened is not None:
            spans.append((opened, len(self.plain)))
        spans += [(m.start(1), m.end(1))
                  for m in re.finditer(r"[\"“”«]([^\"“”»]+)[\"“”»]", self.plain)]
        self.marked = spans          # bold, italic or in quotation marks

    def lead(self) -> tuple[int, int] | None:
        """The part of a list item that names what it is about."""
        if not self.is_item:
            return None
        end = re.search(rf"[:(,=|$]|\s[{_DASH}]+\s", self.plain)
        if end:
            return 0, end.start()
        whole = self.plain.rstrip()
        if whole[-1:] in tuple(".!?…") and len(whole.split()) > 4:
            return None
        return 0, len(whole)


def _tokens(text: str) -> list[_Token]:
    out, first = [], True
    for m in _TOKEN.finditer(text):
        word = m.group()
        letter = word[0].isalnum() or word[0] in (_NAME, _SETTLED)
        out.append(_Token(word, m.start(), m.end(), first))
        if letter:
            first = False
        elif word in _OPENING or word in ".!?…" or unicodedata.category(word[0])[0] == "S":
            first = True
    return out


def _mask(text: str, spans: Iterable[tuple[int, int]], char: str) -> str:
    for start, end in spans:
        text = text[:start] + char * (end - start) + text[end:]
    return text


def _words(text: str) -> str:
    """Words and numbers only, one space between, for "does this text contain that phrase"."""
    return " " + re.sub(rf"[\W_{_NAME}{_SETTLED}]+", " ", text).strip() + " "


def _loose(text: str) -> str:
    """`_words` without case, and "K-200" as "k200"."""
    return re.sub(r"\b([a-z]) (\d)", r"\1\2", _words(text).casefold())


# --- money -------------------------------------------------------------------------------------

_UNIT = (
    r"%|°|[\"”]\s*(?:monitor|screen)|[x×]\s*\d|(?:[kmg]?hz|k?w|v|a|mah|[mck]?m|k?g|lb|oz|[gmtk]b|"
    r"h|hs|min|mins|s|ms|in|inch(?:es)?|pulgadas?|polegadas?|atm|fps|dpi|am|pm|metros?|met(?:er"
    r"|re)s?|"
    r"stars?|estrel(?:as?|las?))\b")
_NUMBER = r"\d++(?:[.,]\d++)*+"
_AMOUNT = re.compile(
    rf"(?P<before>US\$|U\$S?|R\$|\$|€|£|\bUSD)\s*(?P<n1>{_NUMBER})"
    rf"|(?<!\d)(?<!\d[.,])(?P<n2>{_NUMBER})\s*(?P<after>US\$|USD\b|\$(?!\s*\d)|€|£|(?i:dollars?"
    rf"|bucks|d[óo]lar(?:es)?"
    rf"|reais|euros?|pesos)\b)"
    rf"|(?<![\w.,:/$-])(?P<n3>\d+[.,]\d\d)(?![\d\w]|[.,:/-]\d|\s*(?i:{_UNIT}))")
_VERSION = re.compile(
    r"(?i:\b(?:usb|bluetooth|versi[oó]n|vers[aã]o|v|gen|às|a las|order|"
    r"pedido)\s*)$")
_OTHER_CURRENCY = {"r$", "€", "£", "reais", "euro", "euros", "peso", "pesos"}


@dataclass(frozen=True)
class _Amount:
    text: str
    cents: int
    start: int
    end: int
    foreign: bool


def _cents(value: Any) -> int:
    return round(float(value) * 100)


def _read_number(text: str) -> int:
    """Cents of "1,234.56", "1.234,56", "29,99" or "30"; -1 for a number that is no price."""
    if len(text) > 15:
        return -1
    parts = re.split(r"[.,]", text)
    if len(parts) > 1 and len(parts[-1]) <= 2:
        return int("".join(parts[:-1])) * 100 + int(parts[-1].ljust(2, "0"))
    return int("".join(parts)) * 100


def _amounts(text: str) -> list[_Amount]:
    out = []
    for m in _AMOUNT.finditer(text):
        if m["n3"] and _VERSION.search(text[:m.start()]):
            continue
        sign = (m["before"] or m["after"] or "").casefold()
        out.append(_Amount(m.group(), _read_number(m["n1"] or m["n2"] or m["n3"]),
                           m.start(), m.end(), sign in _OTHER_CURRENCY))
    return out


_NUMBER_WORDS = {
    "en": dict(zip("two three four five six seven eight nine ten both pair couple".split(),
                   [*range(2, 11), 2, 2, 2])),
    "pt-BR": dict(zip("dois duas três quatro cinco seis sete oito nove dez ambos ambas par".split(),
                      [2, *range(2, 11), 2, 2, 2])),
    "es": dict(zip("dos tres cuatro cinco seis siete ocho nueve diez ambos ambas par".split(),
                   [*range(2, 11), 2, 2, 2])),
}
_NOT_A_QUANTITY = re.compile(
    rf"[-\s]*(?i:{_UNIT}|years?|a[ñn]os?|anos?|days?|d[ií]as?|hours?|horas?|minut\w*|weeks?|"
    rf"semanas?|months?|mes\w*|m[eê]s\w*|ports?|puertos?|portas?|times?|veces|vezes)")


def _quantities(text: str, language: str) -> set[int]:
    """Numbers of things: "2 ×", "three", but not amounts, "2 years" or "35 h"."""
    text = _mask(text, [(a.start, a.end) for a in _amounts(text)], _SETTLED)
    found = {int(m.group()) for m in re.finditer(r"(?<![\w.,:/-])\d{1,2}(?![\d.,:/]\d|\d)", text)
             if not _NOT_A_QUANTITY.match(text, m.end())}
    words = _NUMBER_WORDS[language]
    for m in re.finditer(r"\w+", text.casefold()):
        if m.group() in words and not _NOT_A_QUANTITY.match(text, m.end()):
            found.add(words[m.group()])
    return {n for n in found if n > 1}


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(re.sub(r"\s*\n\s*", "", pattern), re.IGNORECASE)


# Labels of an amount. Three languages in one pattern: no word means another label in
# another of the three. The order matters: what an earlier one takes, a later one does not see.
_SHIPPING_WORD = r"(?:shipping|delivery|postage|frete|envio|env[íi]o|entrega)"
_LABELS = (
    ("free", _rx(rf"""\bfree (?:\w+ )?{_SHIPPING_WORD}\b
        |\b{_SHIPPING_WORD}(?: \w+){{0,3}}? (?:free|gr[áa]tis|de graça|gratuit[oa])\b
        |\bships? (?:\w+ )?(?:for )?free\b|\bgr[áa]tis (?:el |o )?{_SHIPPING_WORD}|\b(?:no|n[ãa]o
        |sem|without|sin) (?:pag\w+|paying|cobr\w+)(?: \w+)? {_SHIPPING_WORD}""")),
    ("before", _rx(rf"""\b(?:before|without|excluding|not (?:including|counting)|plus|sem
        |antes d[oe]|fora|mais|sin|antes del?|m[áa]s|aparte d?el?|excluindo
        |n[ãa]o inclui)(?: (?:contar|incluir|considerar|somar|sumar|adding))?(?: (?:the|o|a
        |el|la|any))? {_SHIPPING_WORD}\b""")),
    ("total", _rx(rf"""\b(?:with|including|incl\.?|j[áa] com|com|con|incluindo|incluyendo
        |ya con)(?: (?:the|o|a|el|la|your|tu|seu|sua))? {_SHIPPING_WORD}\b(?: (?:included
        |inclu[íi]d[oa]))?(?!\s*(?:\(|de|of|a|for|por|at|:)?\s*(?:US|U)?\$)
        |\b{_SHIPPING_WORD} (?:included|inclu[íi]d[oa])\b""")),
    ("shipping", _rx(rf"\b{_SHIPPING_WORD}\b")),
    ("subtotal", _rx(r"\bsub-?\s?tota(?:l|is|les)\b")),
    ("total", _rx(r"\btotal(?:s|es|iza|izan|izam|ing|ling)?\b|\btotais\b")),
    ("cart", _rx(r"\b(?:cart|basket|order|carrinho|sacola|pedido|carrito|compra)\b")),
)
_GOODS_TOTAL = _rx(r"""total (?:of|for|dos|das|de) (?:the |los |las )?(?:products|items|goods
    |produtos|itens|productos|art[íi]culos)""")
_SEGMENT = re.compile(r",(?!\d)|[;()=+|/•·]|[.!?](?=\s)|\s(?:and|e|y|plus|so|então|but|mas|pero"
                      r"|while|enquanto|mientras)\s", re.IGNORECASE)
_ABOUT = _rx(r"""(?:\b(?:about|around|roughly|approximately|approx\.?|almost|nearly|close to
    |cerca de|por volta de|uns|umas|quase|aproximadamente|mais ou menos|casi|unos|unas
    |alrededor de|m[áa]s o menos|perto de|cerca)|~|≈)\s*$""")
_MISSING_BEFORE = _rx(r"""\b(?:another|missing|short|faltam?|faltan|restam?|falta(?:ndo)?
    |faltar[íi]an?|faltariam)(?: (?:just|only|s[óo]|apenas|solo|somente|you|te|unos|uns|about
    |ainda|todav[íi]a))*\s*$""")
_MORE_BEFORE = _rx(r"""\b(?:mais|m[áa]s|otros|outros|extra)\s*$""")
_MISSING_AFTER = _rx(r"""\s*(?:more|away|short|missing|left|to go|remaining|(?:a )?mais
    |(?:de )?m[áa]s|extra)\b""")
# How far the cart is from free shipping, whatever the order of the words.
_FREE_OR_LIMIT = _rx(rf"""\b(?:free[ -](?:\w+ )?{_SHIPPING_WORD}
    |{_SHIPPING_WORD} (?:\w+ ){{0,3}}?(?:free
    |gr[áa]tis|gratuit[oa])|gr[áa]tis|minimum|threshold|limit|m[íi]nimo|limite|l[íi]mite|umbral
    |ship(?:s|ped)? (?:\w+ )?free)\b""")
_IS_ABOVE = _rx(r"""\b(?:spare|above|over|past|beyond|beat|exceed\w*|surpass\w*|clear(?:s|ed)
    |more than
    |margin|extra|folga|acima|al[ée]m|pass(?:ou|a|aram)|superad[oa]|super(?:a|ou|aste|[óo])
    |ultrapass\w+
    |a mais|margen|por encima|pas(?:a|as|aste|[óo])|sobrepas\w+|exced\w+|m[áa]s de|sobr(?:a|am|an)
    |de sobra)\b""")
_IS_SHORT = _rx(r"""\b(?:est[áa]s? (?:s[óo] |solo |apenas )?a|differ\w+|diferen\w+
    |gap|away|off|short|shy|below|under|needs?|needed|more|missing|left|to go
    |lack\w*|distance|dist[âa]ncia|distancia|falt\w+|abaixo|(?:por )?debajo|mais|m[áa]s|precis\w+
    |necesit\w+|resta\w*|separa[mn]?|menos)\b""")
_AWAY_AFTER = _rx(r"""\s*(?:away|short|missing|to go)\b""")
_UPPER = _rx(r"""\b(?:(?:not?|n[ãa]o|doesn't|don't|won't) (?:go over|exceed|top
    |pas[ae]n?(?: d[eo]s?)?|passam?(?: d[eo]s?)?|super[ae]n?(?: los)?|excede)|under|below
    |less than|within|up to|at most|cheaper than|menos de|menos que|menor(?:es)? (?:do que|que
    |d[eo]s?|a)|(?:lower|smaller) than|abaixo d[eo]s?|at[ée]|hasta
    |(?:por )?debajo de(?: los)?|inferior a|in|dentro d[eo]s?(?: los)?|max(?:imum)?)(?: (?:your
    |the|os|seus|tus|los|uns))?\s*$""")
_LOWER = _rx(r"""\b(?:over|above|more than|from|at least|acima d[eo]s?|mais de|m[áa]s de
    |(?:higher|greater) than|ma[iy]or(?:es)? (?:do que|que|d[eo]s?|a)
    |(?:por )?encima de(?: los)?|desde|a partir d[eo]s?|passa(?: d[eo]s?)?|supera(?: los)?
    |superior a|reach(?:es)?|hit|llega(?:r|s)? a|cheg\w+ a)(?: (?:your|the|os|seus|tus|los
    |uns))?\s*$""")
_YOURS_BEFORE = _rx(r"""\b(?:your|the|those|seus|os|tus|los|esos|esses|with|com|con)\s*$""")
_ADDED = _rx(r"""\b(?:more|another|extra|add\w*|makes|mais|outr[oa]s?|adicion\w+|m[áa]s
    |otr[oa]s?|agreg\w+|a[ñn]ad\w+)\b""")
_OF = _rx(r"""\s*(?:(?:de|do|da|del|for|of|in|em|en|por|as|the|el|la|o)\s+){0,2}""")
_BUDGET = _rx(r"""\b(?:budget|limit|range|spend|or[çc]amento|limite|faixa|gastar|presupuesto
    |l[íi]mite|rango)\b""")
_TOGETHER = _rx(r"""\b(?:together|both|combined|altogether|in all|juntos|juntas|os dois|as duas
    |ambos|ambas|los dos|las dos|sum(?:a|an|am)?|soma|somam|todo|tudo|everything|set|kit)\b""")
_DIFFERENCE = _rx(r"""\b(?:more|less|cheaper|difference|extra|left|over|under|below|above|change
    |save|mais|menos|barat\w+|diferen\w+|sobra[mn]?|acima|abaixo|troco|m[áa]s|qued[ae]n?|vuelto
    |cambio|ahorr\w+|econom\w+|car[oa]s?)\b""")
_IN_GENERAL = _rx(r"""\b(?:orders|pedidos|compras|purchases|otherwise|normally|usually|below
    |under|less|unless|abaixo|menos|menor\w*|otros|dem[aá]is|rest[eo]?|standard|flat|instead
    |sav\w+|econom\w+|ahorr\w+|would|always|normal|regular|usual|sempre|siempre|\w*mente
    |padr[ãa]o|est[áa]ndar|if|si|se (?:o|a|seu|voc[êe])|(?:em|en) vez|fix[ao]|fij[ao])\b""")
_WHAT_IF = _rx(r"""\b(?:would|if|adding|add|si|se|ficaria|ficar[áa]|iria|seria|ser[íi]a
    |quedar[íi]a|quedar[áa]|agreg\w+|adicion\w+|suma\w*|a[ñn]ad\w+|with|com|con|then|becomes?
    |rises?|goes (?:up )?to|takes?|brings?|makes?|a[íi]|ent[ãa]o|entonces|coloque|leva(?:ria)?|vira
    |sobe|lleva(?:r[íi]a)?|sube|pasa(?:r[íi]a)? a|passa(?:ria)? a)\b""")
_ANY_SHIPPING = _rx(_SHIPPING_WORD)
_YOUR_TOTAL = _rx(r"\b(?:your|seu|tu)\s+(?:sub-?)?total")
# The cart after a change that is being talked about; not one already made ("I removed it").
_REMOVE = _rx(r"""\b(?:remov(?:e[rs]?|ing|er\w+|endo|a[ms]?|emos|o)|remuev\w+|without
    |tak(?:e|es|ing)(?: [\w\ue000]+){0,4} (?:out|off|away)|drop|drops|dropping
    |leav(?:e|ing) out|leav(?:e|ing)(?: [\w\ue000]+){1,4} out|skip(?:ping)?
    |deix(?!ei|ou)\w+ (?:de )?fora|dej(?!é|ó)\w+ (?:de )?fuera
    |(?:re)?tir(?:ar\w*|ando|a[ms]?|e[ms]?|ass\w+|o)|quit(?:ar\w*|o|a[ns]?|amos|e[ns]?|emos)
    |quit[áa]ndo\w*|sac(?:ar\w*|o|a[ns]?|amos)|sac[áa]ndo\w*|saques?|exclu(?:ir\w*|indo|i|a)
    |excluy\w+|elimin(?:ar\w*|o|a[mns]?|e[mns]?)|elimin[áa]ndo\w*
    |sem(?! fio)|sin(?! cable| hilos))\b""")
_JUST = _rx(r"\b(?:just|only|single|s[óo]|apenas|somente|solo|sola|solamente|[úu]nic[oa])\b")
_ONE = _rx(r"\b(?:one|1|uma?|un[oa]?)\b")
_PLURALS = {"mice": "mouse", "centrais": "central"}
_IF = _rx(r"""\b(?:if|would|you'd|it'd|se|si|\w+r[ií]a[ns]?|\w+r[ií]amos)\b""")
# "you're at $119.98", "ficas em", "quedas en": the cart, though no word says so.
_YOU_STAND_AT = _rx(r"""\b(?:you(?:'re|'d be|'ll be| are| would be| will be)|(?:brings?|takes?
    |gets?|puts?)(?: \w+)?|voc[êe] (?:fica|vai|chega|chegaria|iria|est[áa]|ficaria)|fica\w*
    |qued[ae]\w*
    |quedar[íi]\w*|llegas|llegar[íi]as|ir[íi]as|est[áa]s|vas) (?:at|to|a|em|en|para|por)\s*$
    |\b(?:goods|products|produtos|itens|productos|art[íi]culos) (?:(?:would|will) )?(?:come to
    |add up to
    |total|somam|somariam|suman|sumar[íi]an|quedan en|ficam em)\s*$""")
# Free shipping from $150: "goes over", "reach", "the $150 minimum".
_REACH = _rx(r"""\b(?:over|above|past|beyond|pass(?:es|ing)?|reach(?:es|ing)?|hits?|cross(?:es
    |ing)?|clears?|top|tops|meets?|satisf(?:y|ies)|covers?|exceeds?
    |more than|at least|to|pas[ae][sn]?(?: d[eo]s?| los)?
    |passa\w*(?: d[eo]s?)?|super\w+(?: os| los)?|ultrapass\w+(?: os)?|cheg\w+ (?:a|aos)
    |lleg\w+ a(?: los)?|alcan[çcz]\w+(?: os| los)?|ating\w+(?: os)?|bat\w+(?: os)?
    |(?:por )?encima de(?: los)?|acima d[eo]s?|m[áa]s de|mais d[eo]s?|complet\w+(?: os| los)?
    |(?:higher|greater) than|ma[iy]or(?:es)? (?:do que|que|d[eo]s?|a)(?: los)?|superior a
    |menor(?:es)? (?:do que|que|d[eo]s?|a)(?: los)?|inferior a|(?:lower|smaller) than
    |under|below|less than|short of|abaixo d[eo]s?|(?:por )?debajo de(?: los)?
    |menos d[eo]s?)(?: (?:the|os|los))?\s*$""")
_SHORT_OF = _rx(r"\b(?:under|below|less|short|lower|smaller|menor(?:es)?|inferior|abaixo|debajo"
                r"|menos)\b[^$]*$")
_THE_MARK = _rx(r"""\s*(?:minimum|threshold|mark|limit|line|cut-?off|m[íi]nimo|marca|limite
    |l[íi]mite|barreira|barrera)\b""")
_PRICED = _rx(r"""\b(?:cost\w*|pric\w+|goes for|sells for|cust\w+|cuest\w+|costar\w*|val[eg]\w*
    |vend\w+|pre[çc]o|precio|it's|it is|is|are|é|es|est[áa])(?: (?:\w+ )?(?:you|te|me|lhe|le|well
    |just|only))?\s*$""")
_COMPANY = _rx(r"""\b(?:you|your|you're|you'd|order|cart|basket|total|subtotal|voc[êe]|te|tu|seu
    |sua|pedido|carrinho|sacola|compra|carrito|llegas|pasas|superas|alcanzas|chegas|passas)\b""")
_COMPANY_IS = _rx(r"""\b(?:you|order|cart|basket|total|subtotal|voc[êe]|pedido|carrinho|sacola
    |compra|carrito) (?:is|are|é|es|est[áa])(?: \w+)?\s*$""")
_BRINGING = _rx(r"""\b(?:add\w*|with|putting|includ\w+|throw\w*|tak\w+|com|con|coloc\w+
    |adicion\w+|sum\w+|som\w+|lev\w+|llev\w+|agreg\w+|a[ñn]ad\w+|junt\w+|inclu\w+|mais|m[áa]s
    |plus)\b""")
# "Fica em", "queda en" and "leaves it at" say a price, not what is left.
_LEFTOVER = _rx(r"""\b(?:(?:leav(?:e|es|ing)|left|spare|remain\w*|keep
    |rest(?:a[mn]?|ar\w+|ando|en|e)|sobr\w+
    |deix\w+|dej\w+|qued(?:a|an|ar\w+|as))(?! (?:\w+ )*(?:at|em|en|to)\b)
    |fic(?:a|am|ar\w+) com|change|troco|vuelto|cambio)\b""")
_TAKE_IT = _rx(r"""\b(?:it|that|this|them|one|el[ea]s?|iss?o|ess[ea]|[ée]l|ella|eso|ese|esa
    |\w+(?:-l[oa]s?|[áa]ndol[oa]s?|arl[oa]s?|[aá]l[oa]s?))\b""")
_OUT_OF = _rx(r"\b(?:of|from|de|dos|das|del)(?: (?:your|the|os|seus|los|tus))?\s*$")
_EACH_AFTER = _rx(r"""\s*(?:each|apiece|per (?:unit|piece|item)|cada(?: (?:uno|una|um|uma))?|c/u
    |por unida(?:de|d)|a unidade|la unidad)\b""")
_EACH_BEFORE = _rx(r"""\b(?:each|cada)(?: \w+){0,2} (?:is|costs?|custa|cuesta|sale|sai|vale|por
    |at|a)\s*$""")
# "Your order comes to", "o valor a pagar é", "tu carrito va en": what the visitor pays.
_ORDER_IS = _rx(r"""\b(?:(?P<cart>cart|basket|carrinho|sacola|carrito)|(?:(?:cost|price|value
    |amount|valor|pre[çc]o|custo|precio|costo|monto|importe) (?:of|for|d[aeo]|del|de la)
    (?: ?(?:the|your|this|seu|sua|tu|su|este|esta))? )?(?:order|pedido|compra)
    |(?:amount|balance) due|amount (?:to pay|you owe|you pay)
    |(?:valor|monto|importe) (?:total )?a pagar)
    (?: (?:now|today|then|just|only|currently|agora|hoje|ahora|hoy|s[óo]|solo|j[áa]|ya|te
    |lhe|all))*
    (?:'s| (?:(?:comes?|came|adds? up|works? out|amounts?|runs?|stands?)(?: out)?(?: to| at)?
    |costs?|is|will be|would be|will cost|would cost|totals?
    |fic\w+(?: em| por)|sai\w*(?: por| a| em)|d[áa]|deu|cust\w+|est[áa](?: em| en)|[ée]|ser[áa]
    |ser[íi]a|som[ao]u?|totaliz\w+|es|qued\w+(?: en| a)|sal\w+(?: en| a| por)|cuesta|costar\w+
    |va(?: en| por)|sum[aó]|asciende a))
    (?: (?:at|de|now|just|only|exactly|agora|ahora|s[óo]|solo
    |apenas|exatamente|exactamente|about|around|roughly|cerca de|uns|unos|aproximadamente))*\s*$""")
# "The mouse in your order is …", "the minimum order is …": not the order itself.
_INSIDE = _rx(r"""\b(?:(?:in|on|of|for|from|with|within|no|na|do|da|ao|em|en|del?|al|com|con|para)
    (?: \w+){0,2}|minimum)\s*$""")
_OR_MORE = _rx(r"\s*(?:or (?:more|over|above)|and (?:up|over)|ou mais|o m[áa]s|\+)")
_ADDITION = re.compile(r"\+\s*(?:US|U)?\$")      # "$29.99 + $89.99"
_TOGETHER_WORD = (r"(?:(?:together|juntos|juntas)(?! with\b| com\b| con\b)|combined|altogether"
                  r"|ao todo|somad[oa]s|sumad[oa]s)")
_AS_ONE = _rx(rf"\b{_TOGETHER_WORD}\b")
_AS_ONE_ASIDE = _rx(rf",\s*{_TOGETHER_WORD}\s*,")       # "o mouse e o teclado, somados, dão"
# "You'll pay", "você paga", "vas a pagar": what the visitor pays is the total.
_YOU_PAY = _rx(r"""\b(?:you(?:'ll|'d|'re)?(?: (?:will|would|only|just|have to|need to))*
    (?: pay(?:ing)?| owe)|pag(?:as?|ar|ar[áa]s?|ar[íi]as?))
    (?: (?:just|only|now|s[óo]|apenas|solo|agora|ahora))*\s*$""")
_OF_A_SUM = _rx(r"\b(?:(?:sub)?total\w*|cart|order|pay|carrinho|carrito|pedido|pag\w+)\b")
_EACH = _rx(r"\b(?:each|apiece|cada)\b")
_PREPOSITIONS = frozenset("on for in of em no na nos nas de do da dos das por pelo pela pelos "
                          "pelas para en del".split())
_JOIN = frozenset("and e y plus with com con mais más & +".split())
_VERSUS = _rx(r"\s*(?:versus|vs\.?|or|and|to|ou|o|e|y|contra|a|–|-)\s*(?:(?:about|uns|unos)\s*)?")
_BRINGS_TO = _rx(rf"""\b{_SHIPPING_WORD}(?: (?:it|that|this|the|you|your|o|a|el|lo|la|te|tu|seu))*
    (?: will| would|'ll)? (?:bring|take|push|rais|lev|llev|eleva|sub)\w*(?: (?:it|that|this|the|you
    |your|everything|o|a|el|tudo|todo|tu|seu|order|total|pedido))* (?:to|up to|para|a|at[ée]|hasta)
    \s*$""")
_FOR = _rx(r"\s*(?:(?:de|of|for|in|em|en|as)\s+(?:the\s+)?)?")
_IS_SHIPPING_PRICE = _rx(rf"""\b{_SHIPPING_WORD}(?: \w+){{0,2}}? ?(?::|costs?|is|are|fees?|[ée]
    |es|son|s[ãa]o|custa|cuesta|sale|sai|fica|queda|vale)(?: \w+)?\s*$""")
_NOT = _rx(r"""\b(?:not|no|n[ãa]o|nem|ni)\b|n't\b""")
# Another one of what is in the cart, not one just added.
_ONE_MORE = _rx(r"""^(?!.*\b(?:added|agregu[ée]|a[ñn]ad[íi]|adicionei|coloquei|puse)\b).*
    \b(?:another|one more|un[oa]? m[áa]s|otr[oa]|mais uma?|outr[oa])\b""")
_IS_IN = _rx(r"""(?!\W*(?:com|con|with|colo(?:ca|que)|pon|agrega|a[ñn]ade|adiciona|put|add)\b
    (?!.*\b(?:now|agora|ahora|ya|j[áa]|passou|pas[óo]|pasa a|passa a)\b))^.*
    \b(?:added|agregu[ée]|agregad[oa]|a[ñn]ad[íi]|adicionei|adicionad[oa]|coloquei|puse
    |(?:since|as|because) you(?:'re| are)(?: already)? (?:taking|buying|getting|ordering)
    |(?:como|j[áa] que|porque|pois) voc[êe] (?:(?:j[áa] )?est[áa] )?(?:levando|leva|comprando)
    |(?:como|ya que|porque|pues) (?:ya )?(?:est[áa]s )?(?:llevas|llevando|compras|comprando)
    |thanks to|gracias al?|gra[çc]as ao?|in (?:your|the) cart|en (?:tu|el) carrito
    |n[oa] (?:seu )?(?:carrinho|sacola))\b""")
# "It ships free", "como cuesta más de $150": a product, though no word names it.
_OF_IT = _rx(r"\b(?:it|this one|that one|cost\w*|ele|ela|cust\w+|[ée]ste?|[ée]se|cuest\w+)\b")


def _is_line_of_list(text: str) -> bool:
    """A line with a list marker, or one that begins with a quantity: "1 × Portable SSD 1TB"."""
    return _Text(text[:MAX_SENTENCE]).is_item or bool(re.match(r"\s*\**\d{1,3}\s*[×x]\s", text))


def _too_long(sentence: str) -> Fault:
    return Fault("length", sentence[:40] + "…",
                 "This sentence is far too long. Write short sentences.")


# The parts of a product name in English, Portuguese and Spanish. All of them next to each other are
# the name, in any order and case; without one of them ("ratón inalámbrico") the words are ordinary.
# The four of `ORDINARY_NAMES` are missing: any wording of theirs is.
_NAME_PARTS = {
    "Wireless Mouse Pro": (r"wireless|inal[áa]mbric[oa]|sem fio", r"mouse|rat[óo]n", r"pro"),
    "Mechanical Keyboard K200": (r"mechanical|mec[áâa]nic[oa]", r"keyboard|teclado",
                                 r"k[\s-]?200"),
    "Gaming Mouse Pad XL": (r"gaming|gamer|(?:para|de) (?:juegos|jogos)",
                            r"mouse\s?pad|(?:alfombrilla|tapete)(?: (?:de|para) (?:mouse"
                            r"|rat[óo]n))?",
                            r"xl"),
    "Webcam HD 1080p": (r"web\s?cam|c[áâa]m[ae]ra web", r"(?:full )?hd", r"1080p"),
    "USB-C Hub 7-in-1": (r"usb[\s-]?c", r"hub|concentrador|adaptador|adapter",
                         r"7[\s-]?(?:in|en|em)[\s-]?1"),
    "Laptop Stand Aluminum": (r"stand|soporte|suporte|atril", r"alumini?um|alum[íi]nio",
                              r"laptop|notebook|port[áa]til"),
    "Noise Cancelling Headphones X3": (
        r"noise[\s-]cancell?ing|cancelaci[óo]n de ruido|cancelamento de ru[íi]do",
        r"headphones|auriculares|aud[íi]fonos|fones(?: de ouvido)?", r"x3"),
    "Bluetooth Speaker Mini": (
        r"speaker|altavoz|parlante|bocina|caix(?:a|inha)(?: de som)?|alto-falante", r"bluetooth",
        r"mini"),
    "Portable SSD 1TB": (r"ssd", r"port[áa]til|portable", r"1\s?tb|1 terabyte"),
    "Smartwatch Series 5": (r"(?:smart\s?)?watch|rel(?:oj|[óo]gio)(?: inteligente)?",
                            r"(?:series?|s[ée]rie) 5"),
    "Action Camera 4K": (r"c[áâa]m[ae]ra", r"action|acci[óo]n|a[çc][ãa]o", r"4k"),
}
_TRANSLATED = {
    name: ([_rx(rf"(?<!\w)(?:{part})(?!\w)") for part in parts],
           _rx(rf"(?<!\w)(?:{'|'.join(parts)})(?!\w)(?:(?:\s+(?:de|com|con|para|for|with)\s+"
               rf"|\s+|-)(?:{'|'.join(parts)})(?!\w)){{1,8}}"))
    for name, parts in _NAME_PARTS.items()}


# --- the checks ----------------------------------------------------------------------------------

class ShopChecks:
    """The checks over one catalogue. Immutable and safe to share between turns."""

    def __init__(self, products: Sequence[Mapping[str, Any]],
                 product_words: Mapping[str, Iterable[str]], *,
                 free_shipping_from: float, shipping: float):
        self._names = sorted((p["name"] for p in products), key=len, reverse=True)
        self._price = {p["name"]: _cents(p["price"]) for p in products}
        self._words = {lg: frozenset(w.casefold() for w in product_words[lg]) for lg in LANGUAGES}
        self._free_from, self._shipping = _cents(free_shipping_from), _cents(shipping)
        names = "|".join(re.escape(n) for n in self._names)
        self._exact = re.compile(rf"(?<!\w)(?:{names})(?!\w)")
        self._variants = [(n, self._any_spelling(n)) for n in self._names]
        # Category names of two words or more, such as "Smart Home".
        labels = {t.get("categoryLabel", "") for p in products
                  for t in p.get("text", {}).values()} | {p.get("category", "") for p in products}
        multi = sorted(lb for lb in labels if " " in lb)
        self._labels = re.compile("|".join(rf"\b{re.escape(lb)}\b" for lb in multi) or r"(?!)")

        # The others that are product words too, such as "Monitores".
        every_word = frozenset().union(*self._words.values())
        self._word_labels = re.compile(
            rf"\b(?:{'|'.join(sorted(lb for lb in labels if lb.casefold() in every_word))})\b"
            if every_word & {lb.casefold() for lb in labels} else r"(?!)")

        # A list item that is only a category, perhaps with the number of its products, or that
        # begins with one and a colon.
        self._category_items, self._category_heads = {}, {}
        for lg in LANGUAGES:
            own = {lb for lb in labels if lb}
            names_of = "|".join(map(re.escape, sorted(
                own | {*OTHER_CATEGORY_NAMES[lg], *GROUP_NAMES[lg]}, key=len, reverse=True)))
            count = r"(?:\s*\(\d+(?:\s+\w+)?\))?"
            self._category_items[lg] = re.compile(rf"(?:{names_of}){count}[.;,]?", re.IGNORECASE)
            self._category_heads[lg] = re.compile(rf"({names_of}){count}\s*:\s*", re.IGNORECASE)
        self._page_labels = frozenset(lb.casefold() for lb in labels if lb)
        every = {w for words in OTHER_CATEGORY_NAMES.values() for w in words} | labels - {""}
        self._any_category = re.compile(
            rf"\b(?:{'|'.join(map(re.escape, sorted(every, key=len, reverse=True)))})\b",
            re.IGNORECASE)

        # Also a part of a label: "Relojes" of "Relojes y pulseras".
        pieces = every | {w for lb in every for w in re.split(r" (?:and|y|e) ", lb)}
        self._is_section = re.compile("|".join(map(re.escape, sorted(pieces, key=len,
                                                                     reverse=True))), re.I)

        parts = [w for n in self._names for w in re.findall(r"[A-Za-z][\w-]*", n)]
        self._upper = frozenset(w.casefold() for w in parts if w.isupper())
        known = self._words["en"] | _TECH | self._upper | {"home", "k200", "pro", "inch"}
        self._distinctive = frozenset(w.casefold() for w in parts) - known
        # English words no Portuguese or Spanish sentence starts with by itself.
        loans = {"wireless", "gaming", "laptop", "mini", "smart", "fitness", "smartwatch",
                 "series", "bluetooth"}
        name_words = {w.casefold() for w in parts if w.casefold() not in self._upper}
        self._foreign = {lg: frozenset() if lg == "en" else
                         name_words - loans - self._words[lg] - _TECH - {"home", "pro"}
                         for lg in LANGUAGES}
        self._described = {lg: self._word_index(products, lg) for lg in LANGUAGES}
        # "Webcam HD", "Portable SSD": a shortened name whose only sign is its first capital.
        self._short = tuple(
            " ".join(pair) for n in self._names for pair in zip(n.split(), n.split()[1:])
            if pair[0].istitle() and pair[1].isupper() and not re.search(r"\d", pair[1])
            and pair[1] != "XL")

    def _word_index(self, products: Sequence[Mapping[str, Any]], language: str
                    ) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
        """Product word -> the products it can mean, from the name and from what the page calls
        the product: "stand" -> Laptop Stand Aluminum. A word that is not here can mean any.
        Second, the same for the words that name the thing itself."""
        out: dict[str, set[str]] = {}
        heads: dict[str, set[str]] = {}
        for item in products:
            page = item.get("text", {}).get(language, {})
            called = re.split(r"\b(?:for|on|that|with|para|sobre|que|com|con)\b|,",
                              page.get("imageAlt", ""))[0]
            opening = " ".join(page.get("description", "").split()[:4])
            for word in re.findall(r"\w+", f"{item['name']} {called} {opening}".casefold()):
                if word in self._words[language] | self._words["en"]:
                    out.setdefault(word, set()).add(item["name"])
            # In "Gaming Mouse Pad" the pad is the thing, so "mouse" alone is not that product.
            for text, last in ((item["name"], True), (called, language == "en")):
                run = self._first_product_words(text, language)
                if run:
                    heads.setdefault(run[-1 if last else 0], set()).add(item["name"])
        return ({word: frozenset(names) for word, names in out.items()},
                {word: frozenset(names) for word, names in heads.items()})

    def _first_product_words(self, text: str, language: str) -> list[str]:
        """The first product words of a text that stand next to each other."""
        run: list[str] = []
        for word in re.findall(r"\w+", text.casefold()):
            if word in self._words[language] | self._words["en"]:
                run.append(word)
            elif run:
                break
        return run

    @classmethod
    def from_catalog(cls, path: str | Path, *, free_shipping_from: float, shipping: float,
                     product_words: Mapping[str, Iterable[str]] | None = None) -> ShopChecks:
        """From `scripts/data/catalog.json`, read once; `product_words` replaces its lists."""
        data = json.loads(Path(path).read_text("utf-8"))
        return cls(data["products"], product_words or data["productWords"],
                   free_shipping_from=free_shipping_from, shipping=shipping)

    def check_reply(self, text: str, facts: TurnFacts) -> list[Sentence]:
        """Every sentence of a reply, in order, with its faults."""
        out, talk, before, announced = [], None, "", Announced()
        sentences, talks = split_sentences(text), []
        for s in sentences:
            talks.append(talk or self._talk_before(facts))
            later = text[s.end:]
            faults = self.check(s.text, facts, talk, before, announced, later)
            out.append(Sentence(s.text, s.start, s.end, tuple(faults)))
            shown = _Text(s.text[:MAX_SENTENCE])
            settled, talk = self._settled(shown), talk or self._talk_before(facts)
            announced = announced_after(settled, facts.language, announced,
                                        self._any_category.fullmatch, is_item=shown.is_item,
                                        of_cart=talk.of_cart)
            talk = talk_after(settled, talk, is_item=shown.is_item)
            before = s.text[:MAX_SENTENCE]
        return self._with_lists(out, talks, facts, text)

    def _with_lists(self, sentences: list[Sentence], talks: list[Talk], facts: TurnFacts,
                    reply: str) -> list[Sentence]:
        """The same with the lists in lines that say what the cart holds. A wrong one goes with
        all its lines and its heading, because the lines left would be wrong again."""
        out, at = list(sentences), 0
        cart, orders = self._held(facts)
        while at < len(out):
            head, first = out[at], at + 1
            if _is_line_of_list(head.text):
                head, first = Sentence("", head.start, head.start), at      # nothing announces it
            at = first
            if head.text and not (head.text.rstrip("*_ ").endswith(":")
                                  or is_cart_heading(head.text)) or (
                    len(head.text) > MAX_SENTENCE):
                continue
            while at < len(out) and _is_line_of_list(out[at].text):
                at += 1
            if at == first:
                continue
            lines = [_Text(s.text[:MAX_SENTENCE]) for s in out[first:at]]
            found = wrong_list(
                self._settled(_Text(head.text)),
                [ListLine(self._settled(t), self._names_in(t), self._mentions(t, facts))
                 for t in lines[:MAX_AMOUNTS]],
                self._any_category, cart, orders, talks[max(first - 1, 0)],
                frozenset(self._exact.findall(reply[out[at - 1].end:])), facts.visitor_message)
            if found:
                why = self._count_fault((head.text or out[first].text).strip(), found)
                begin = first - bool(head.text)
                out[begin:at] = [Sentence(s.text, s.start, s.end, (*s.faults, why))
                                 for s in out[begin:at]]
        return out

    @staticmethod
    def _talk_before(facts: TurnFacts) -> Talk:
        """What the first words of a reply can be about."""
        asked = talk_of_visitor(facts.visitor_message)
        return asked if asked.of_cart else Talk(facts.cart_shown, True)

    def check(self, sentence: str, facts: TurnFacts, talk: Talk | None = None,
              before: str = "", announced: Announced = Announced(), later: str = ""
              ) -> list[Fault]:
        """The faults of one sentence, names first; empty if there are none. `talk` is what the
        sentences before it are about, `before` the last of them, `announced` what they say
        about the shop's products, `later` the text after it."""
        if facts.language not in LANGUAGES:
            raise ValueError(f"no product words for language {facts.language!r}")
        if len(sentence) > MAX_SENTENCE:
            return [_too_long(sentence)]
        text = _Text(sentence)
        # The work also grows with the square of the number of amounts.
        if len(_amounts(text.plain)) > MAX_AMOUNTS:
            return [_too_long(sentence)]
        talk = talk or self._talk_before(facts)
        amounts = self._check_amounts(text, facts, before)
        names, listed = self._check_names(text, facts), (
            self._check_selection(text, facts, talk, announced))
        if listed and text.is_item and announced.goods:
            # One reason is enough, and in such a list no ordinary word is right.
            names = []
        return (names + listed
                # A wrong amount says enough about a sentence on shipping.
                + (amounts or self._check_shipping(text, facts, before))
                + self._check_counts(text, facts, talk, later)
                + self._check_comparison(text, facts, before))

    # --- names ---------------------------------------------------------------------------------

    @staticmethod
    def _any_spelling(name: str) -> re.Pattern[str]:
        parts = re.findall(r"\d+|[^\W\d]+", name)
        compounds = {"Smartwatch": rf"Smart{_SEPARATOR}watch(?:es)?",
                     "Webcam": rf"Web{_SEPARATOR}cams?"}
        body = _SEPARATOR.join(p if p.isdigit() else compounds.get(p, f"{re.escape(p)}s?")
                               for p in parts)
        return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)

    def _without_names(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text).translate(_SAME_LOOK)
        return self._exact.sub(lambda m: _NAME * len(m.group()), text)

    def _check_names(self, text: _Text, facts: TurnFacts) -> list[Fault]:
        if text.is_item and self._category_items[facts.language].fullmatch(text.plain.strip()):
            return []
        # Ordinary words are wrong for the products of a selection.
        instead = "leave it out" if facts.selection else "an ordinary word in lower case"
        faults: dict[tuple[int, int], str] = {}
        rest = self._without_names(text.plain)
        lead = text.lead()
        shown = text.marked + ([lead] if lead else [])

        # A whole name in another spelling: nobody's wording excuses it.
        for name, variant in self._variants:
            for m in variant.finditer(rest):
                if not self._is_ordinary(name, m, shown):
                    faults[m.span()] = (f'"{m.group()}" is not the exact name. It is written '
                                        f'"{name}".')
                rest = _mask(rest, [m.span()], _SETTLED)

        # The same translated, even if the visitor said it first; not in the words of a page.
        sources = [self._without_names(t) for t in facts.product_texts]
        for name, (parts, run) in _TRANSLATED.items():
            for m in run.finditer(rest):
                if all(p.search(m.group()) for p in parts) and not any(
                        _loose(m.group()) in _loose(t) for t in sources):
                    faults[m.span()] = (f'"{m.group()}" is not the exact name. It is written '
                                        f'"{name}".')
            rest = _mask(rest, faults, _SETTLED)

        if text.is_item and (head := self._category_head(rest, facts.language)):
            rest = _mask(rest, [head], _SETTLED)
            shown = [span for span in shown if span[1] > head[1] + 1]
        rest = _mask(rest, [m.span() for m in _ADDRESS.finditer(rest)], _SETTLED)
        rest = _mask(rest, [m.span() for m in _BRANDED.finditer(rest)], _SETTLED)
        words = self._words[facts.language]
        # "In Monitores", not "Monitores 4K", "Monitores de 27 pulgadas" or "- Monitores: …".
        labels = [*self._labels.finditer(rest)] + [
            m for m in self._word_labels.finditer(rest)
            if not re.match(r"\s+(?:\w*\d|(?:de|para|for|con|com|with)\b)", rest[m.end():])
            and not (text.is_item and m.start() == 0)]
        for m in labels:
            near = _tokens(rest[:m.start()])[-1:] + _tokens(rest[m.end():])[:1]
            if not any(t.fold in words or (self._is_capital(t) and not t.first) for t in near):
                rest = _mask(rest, [m.span()], _SETTLED)

        visitor = self._without_names(facts.visitor_message)
        said = {form: [form(t) for t in (visitor, *sources)] for form in (_words, _loose)}
        phrases = [(s, e, mark, self._is_excused(rest[s:e], mark, said))
                   for s, e, mark in self._phrases(rest, facts.language, shown)]
        excused = [(s, e) for s, e, mark, is_excused in phrases if mark and is_excused]
        for start, end, _, is_excused in phrases:
            if is_excused or any(s <= start and end <= e for s, e in excused):
                continue
            if (start, end) in shown and self._is_spec_label(rest, start, end, words, sources):
                continue
            if any(start < e and s < end for s, e in faults):
                continue
            faults[start, end] = (
                f'"{text.plain[start:end].replace(_NAME, "")}" is written like a product name but '
                f'is not one of this shop. Use the exact name from the cart or from a tool '
                f'result, or {instead}.')
        return [Fault("name", text.plain[s:e], why) for (s, e), why in sorted(faults.items())]

    def _check_selection(self, text: _Text, facts: TurnFacts, talk: Talk, announced: Announced
                         ) -> list[Fault]:
        words, span = self._words[facts.language], None

        def is_product(word: str) -> bool:
            return word in words or any(p in words for p in re.split(r"[-'’]", word))

        if text.is_item and announced.goods:
            span = self._listed(text, facts, announced.goods, is_product)
        if span is None and facts.selection:
            span = everyday_products(
                self._settled(text), facts.language, is_product,
                self._any_category.fullmatch, visitor=facts.visitor_message,
                is_item=text.is_item, of_cart=talk.of_cart, before=announced)
        if span is None:
            return []
        found = text.plain[slice(*span)]
        if text.is_item and announced.goods:
            return [Fault("name", found,
                          f'"{found}" is not an exact name. In a list of the shop\'s products '
                          f'write their exact names from the tool results, or only the names of '
                          f'the sections.')]
        return [Fault("name", found,
                      f'"{found}": when you say which products there are or were found, use their '
                      f'exact names from the tool results. Otherwise speak of "these" and do not '
                      f'say what they are.')]

    def _listed(self, text: _Text, facts: TurnFacts, goods: str,
                is_product: Callable[[str], bool]) -> tuple[int, int] | None:
        """The product in other words in a line of a list of the shop's products."""
        named = set(self._exact.findall(text.plain))

        def is_of_named(start: int, end: int) -> bool:
            return any(m is None or m & named for s, e, m in self._mentions(text, facts)
                       if s < end and start < e)

        return listed_product(self._settled(text), facts.language, is_product,
                              self._is_section.fullmatch, is_of_named, goods)

    def _category_head(self, rest: str, language: str) -> tuple[int, int] | None:
        """The category that begins a list line, "Teclados: Mechanical Keyboard K200", if an exact
        name follows. After a label of the pages it can be anything but a price or a product."""
        head = self._category_heads[language].match(rest)
        if not head:
            return None
        after = rest[head.end():]
        if re.match(rf"(?:\d+\s*(?:[×x]\s*)?)?(?:(?:{'|'.join(_DETERMINERS)})\s+)?{_NAME}", after,
                    re.IGNORECASE):
            return head.span(1)
        if head[1].casefold() in self._page_labels and not _amounts(after) and not any(
                self._is_product(t, language) for t in _tokens(after)):
            return head.span(1)
        return None

    @staticmethod
    def _is_ordinary(name: str, match: re.Match[str], shown: list[tuple[int, int]]) -> bool:
        """One of the four names that are also the words for the thing, used as such."""
        if name not in ORDINARY_NAMES or any(s < match.end() and match.start() < e
                                             for s, e in shown):
            return False
        words = re.sub(r"\b4K\b", "4k", match.group())
        starts = not re.search(r"\w", match.string[:match.start()])
        return words.islower() or (starts and words[1:].islower())

    def _is_capital(self, token: _Token) -> bool:
        word, fold = token.text, token.fold
        if not word[0].isupper() or fold in _STOP or fold in _TECH or fold in self._upper:
            return False
        if re.fullmatch(r"I['’]\w+", word):
            return False
        short = word.isupper() and len(word) <= 5
        return not (short or any(c.isdigit() for c in word))

    def _is_neutral(self, token: _Token) -> bool:
        """A technical word whose capitals or digits say nothing: "Bluetooth", "RGB", "4K"."""
        word = token.text
        return word[0].isalnum() and token.fold not in _STOP and not self._is_capital(token) and (
            token.fold in _TECH or token.fold in self._upper or word.isupper())

    def _is_product(self, token: _Token, language: str) -> bool:
        words = self._words[language]
        return token.fold in words or any(p in words for p in re.split(r"[-'’]", token.fold))

    def _phrases(self, rest: str, language: str, shown: list[tuple[int, int]]
                 ) -> list[tuple[int, int, bool]]:
        """Spans presented as a name or built on a model mark, the widest first."""
        tokens = _tokens(rest)
        starts = [t.start for t in tokens]
        product_word = [self._is_product(t, language) for t in tokens]
        # A product word all in capitals ("MOUSE") is presented as a name; "SSD" is not.
        capital = [self._is_capital(t) or (p and t.text[0].isupper() and t.fold not in self._upper)
                   for t, p in zip(tokens, product_word)]
        loud = [c and not t.first for c, t in zip(capital, tokens)]
        spans: list[tuple[int, int, bool]] = []

        def add(first: int, last: int, is_mark: bool = False) -> None:
            spans.append((tokens[first].start, tokens[last].end, is_mark))

        # (2) model marks, with the product they are put on: "Pantalla para juegos XL"
        for pattern in _MARKS:
            for m in pattern.finditer(rest):
                first = bisect_right(starts, m.start()) - 1
                last = bisect_right(starts, m.end() - 1) - 1
                if pattern is _PRO and tokens[first].first:
                    continue
                if m.group() == "x3" and re.search(rf"[{_NAME}{_SETTLED}]\W*$", rest[:m.start()]):
                    continue        # "Wireless Mouse Pro x3" is a quantity
                left = first
                for i in range(first - 1, max(first - 6, -1), -1):
                    token = tokens[i]
                    if not token.text[0].isalnum() or (
                            token.fold in _STOP and token.fold not in _CONNECTORS):
                        break
                    if product_word[i] or loud[i]:
                        left = i
                while last + 1 < len(tokens) and (product_word[last + 1] or loud[last + 1]):
                    last += 1
                spans.append((min(tokens[left].start, m.start()),
                              max(tokens[last].end, m.end()), True))

        # (3) blocks of product words and capitals
        blocks: list[list[int]] = []
        for i, token in enumerate(tokens):
            member = product_word[i] or capital[i] or self._is_neutral(token)
            if member and blocks and blocks[-1][1] == i - 1:
                blocks[-1][1] = i
            elif member:
                blocks.append([i, i])
        for a, b in blocks:
            block = range(a, b + 1)
            if not any(product_word[i] for i in block):
                continue
            head = next(i for i in block if product_word[i])
            # English puts the describing word first: "the mouse Ana chose" is no name.
            counted = [i for i in block if loud[i] and (
                language != "en" or i <= head or capital[head] or product_word[i])]
            if counted:
                add(a, b)
        for (a, b), (c, d) in zip(blocks, blocks[1:]):
            between = [t.fold for t in tokens[b + 1:c]]
            if not 1 <= len(between) <= 2 or not set(between) <= _CONNECTORS:
                continue
            if any(product_word[i] and capital[i] for i in range(a, b + 1)) and any(
                    loud[i] for i in range(c, d + 1)):
                add(a, d)           # "Suporte para Notebook"

        # (2) other distinctive words of a name
        for i, token in enumerate(tokens):
            parts = set(re.split(r"[-'’]", token.fold))
            if (loud[i] and parts & self._distinctive) or (
                    capital[i] and parts & self._foreign[language]):
                add(i, i)
        for short in self._short:
            for m in re.finditer(rf"\b{re.escape(short)}\b", rest):
                spans.append((*m.span(), False))

        # A word added to an exact name: "Wireless Mouse Pro Max", "Teclado Mechanical …"
        for i, token in enumerate(tokens):
            if token.text[0] != _NAME:
                continue
            after = i + 1
            while after < len(tokens) and self._is_neutral(tokens[after]):
                after += 1          # "… K200 RGB Edition"
            if after < len(tokens) and loud[after] and re.fullmatch(
                    rf"[\s{_DASH}\w]+", rest[token.end:tokens[after].start]):
                add(i, after)
            if i and loud[i - 1]:
                add(i - 1, i)

        # (3) bold, quoted or listed, whatever its case
        for start, end in shown:
            inside = [i for i, t in enumerate(tokens) if start <= t.start and t.end <= end]
            words = [tokens[i] for i in inside if tokens[i].text[0].isalnum()]
            if not words or len(words) > 6 or any(tokens[i].text[0] == _NAME for i in inside):
                continue
            if words[0].fold in _DETERMINERS or any(
                    t.fold in _STOP and t.fold not in _CONNECTORS for t in words):
                continue
            if any(product_word[i] for i in inside):
                spans.append((start, end, False))
        return sorted(set(spans), key=lambda s: (s[0] - s[1], s))

    @staticmethod
    def _is_excused(phrase: str, is_mark: bool, said: Mapping[Any, list[str]]) -> bool:
        """The visitor, or this turn's product text, has the same phrase. Capitals count:
        "wireless mouse" is no licence for "Wireless Mouse". For a model mark they do not."""
        if _NAME in phrase:
            return False
        form = _loose if is_mark or phrase.islower() else _words
        return any(form(phrase) in source for source in said[form])

    @staticmethod
    def _is_spec_label(rest: str, start: int, end: int, words: frozenset[str],
                       sources: list[str]) -> bool:
        """A listed or bold label reworded from a specification line of the product's page
        ("Tela AMOLED de 1,4 polegada" from "Tela: AMOLED …"), not a product with a price."""
        if _amounts(rest):
            return False
        label = next((w for w in re.findall(r"\w[\w-]*", rest[start:end])
                      if w.casefold() in words), "")
        return bool(label) and any(
            re.search(rf"(?:^|[\n.;|•*-])\s*(?:\w+ ){{0,3}}{re.escape(label)}(?: \w+){{0,2}}\s*:",
                      source)
            for source in sources)

    # --- amounts --------------------------------------------------------------------------------

    def _check_amounts(self, text: _Text, facts: TurnFacts, before: str) -> list[Fault]:
        rest = self._without_names(text.plain)
        found = _amounts(rest)
        if not found:
            return []
        judge = _AmountJudge(self, text.plain, rest, found, facts)
        wrong = [a for i, a in enumerate(found) if not judge.is_right(i)]
        if any(a.cents == self._free_from for a in wrong):
            # "The subtotal has not reached $150": a figure of the rule, not the subtotal.
            settled = settled_limits(*self._shipping_view(rest, found, facts, before)[:4],
                                     products=[(s, e) for s, e, _ in judge.mentions])
            wrong = [a for a in wrong if a.start not in settled]
        named = [f'"{n}"' for n in dict.fromkeys(judge.named)]
        beside = f" for {' or '.join(named)}" if named else ""
        return [Fault("amount", a.text,
                      f'"{a.text}" does not match the shop\'s figures{beside}. Use only amounts '
                      f'from the cart, the shop\'s rules or a tool result of this turn, with the '
                      f'product or label they belong to, or leave the amount out.')
                for a in wrong]

    # --- counts ---------------------------------------------------------------------------------

    def _settled(self, text: _Text) -> str:
        """The sentence with its exact names and amounts masked."""
        rest = self._without_names(text.plain)
        return _mask(rest, [(a.start, a.end) for a in _amounts(rest)], _SETTLED)

    def _names_in(self, text: _Text) -> dict[int, str]:
        return {m.start(): m.group() for m in self._exact.finditer(text.plain)}

    def _mentions(self, text: _Text, facts: TurnFacts
                  ) -> list[tuple[int, int, frozenset[str] | None]]:
        rest = self._without_names(text.plain)
        return _AmountJudge(self, text.plain, rest, _amounts(rest), facts).mentions

    @staticmethod
    def _held(facts: TurnFacts) -> tuple[list[tuple[str, int]], list[list[tuple[str, int]]]]:
        """Names and quantities of the cart and of each order."""
        return ([(i["name"], i["quantity"]) for i in facts.cart.get("items", ())],
                [[(name, quantity) for name, quantity, _ in _order_lines(o)]
                 for o in facts.orders])

    def _check_counts(self, text: _Text, facts: TurnFacts, talk: Talk, later: str) -> list[Fault]:
        cart, orders = self._held(facts)
        asked = set(self._exact.findall(facts.visitor_message))
        found = wrong_counts(
            self._settled(text), self._names_in(text), self._any_category, cart, orders,
            spoken_of=asked.pop() if len(asked) == 1 else None, talk=talk,
            sums=self._sums(text, [(("cart", cart), facts.cart),
                                   *((("order", o), f) for o, f in zip(orders, facts.orders))]),
            seen=Seen(self._mentions(text, facts), frozenset(self._exact.findall(later)),
                      facts.visitor_message, "items" in facts.cart,
                      text.is_item or _is_line_of_list(text.plain)))
        return [self._count_fault(text.plain[w.start:w.end], w) for w in found]

    @staticmethod
    def _count_fault(words: str, wrong: WrongCount) -> Fault:
        why = (f'"{words}" leaves out part of what is there. {wrong.right}. Name all of it with '
               f'these numbers, or say only what you changed.' if wrong.leaves_out else
               f'"{words}" is wrong. {wrong.right}. Give the right numbers, or leave the '
               f'count out.')
        return Fault("count", words, why, of_cart=wrong.of_cart)

    def _sums(self, text: _Text, carts: Iterable[tuple[Held, Mapping[str, Any]]]
              ) -> dict[int, list[Held]]:
        """Where an amount stands that is the subtotal or total of the cart or an order: which.
        One that is also the price of a product counts only if the sentence speaks of a sum."""
        rest, carts = self._without_names(text.plain), [c for c in carts if c[0][1]]
        prices = set() if _OF_A_SUM.search(rest) else set(self._price.values())
        out = {a.start: [held for held, figures in carts
                         if a.cents in [_cents(figures.get(f, -1)) for f in ("subtotal", "total")]]
               for a in _amounts(rest) if a.cents not in prices}
        return {at: held for at, held in out.items() if held}

    # --- comparisons ----------------------------------------------------------------------------

    def _check_comparison(self, text: _Text, facts: TurnFacts, before: str) -> list[Fault]:
        cart = [(i["name"], i["quantity"], _cents(i["price"])) for i in facts.cart.get("items", ())]
        found = wrong_comparison(
            self._read(text, facts), self._read(_Text(before), facts) if before else None,
            cart, facts.visitor_message, [p["name"] for p in facts.prices])
        return [Fault("compare", text.plain[found.start:found.end], found.message,
                      of_cart=True)] if found else []

    # --- shipping -------------------------------------------------------------------------------

    def _check_shipping(self, text: _Text, facts: TurnFacts, before: str) -> list[Fault]:
        rest = self._without_names(text.plain)
        amounts = [a for a in _amounts(rest) if not a.foreign]
        after_rule = any(a.cents == self._free_from and not a.foreign for a in _amounts(before))
        if not (speaks_of_shipping(rest) or after_rule
                or any(a.cents == self._free_from for a in amounts)):
            return []
        masked, subtotals, limit, totals, noun = self._shipping_view(rest, amounts, facts, before)
        mentions = _AmountJudge(self, text.plain, rest, _amounts(rest), facts).mentions
        held = {i["name"] for i in facts.cart.get("items", ())}
        found = wrong_shipping(
            masked, subtotals, limit, totals=totals,
            supposed=self._supposed(rest, facts, subtotals, mentions, held),
            shows_sum=bool({a.cents for a in amounts} & {*subtotals, *totals}),
            products=[(s, e) for s, e, _ in mentions], after_rule=after_rule)
        if found is None:
            return []
        words = text.plain[slice(*found)]
        return [Fault("shipping", words,
                      f'"{words}" does not fit the {noun} as it is now. Write the sentence again '
                      f'without any remark on shipping or on the amount from which it is free.',
                      of_cart=noun == "cart")]

    def _shipping_view(self, rest: str, amounts: Iterable[_Amount], facts: TurnFacts, before: str
                       ) -> tuple[str, list[int], int, list[int], str]:
        """What `shop_shipping` reads: the text with the shop's three figures marked, and the
        subtotals and totals the sentence is held against; then what they are of."""
        sign = {self._free_from: LIMIT, self._shipping: FEE, 0: ZERO}
        amounts = [a for a in amounts if not a.foreign]
        for a in amounts:
            rest = _mask(rest, [(a.start, a.end)], sign.get(a.cents, _SETTLED))
        carts, noun = self._meant(rest, facts, before, {a.cents for a in amounts})
        return (rest, [_cents(c.get("subtotal", 0)) for c in carts] or [0], self._free_from,
                [_cents(c.get("total", 0)) for c in carts], noun)

    @staticmethod
    def _meant(text: str, facts: TurnFacts, before: str, cents: set[int]
               ) -> tuple[list[Mapping[str, Any]], str]:
        """The cart, or the orders if the cart is empty or the words speak of an order already
        placed; and which of the two it is. Both, where a sentence speaks of both."""
        cart = [facts.cart] if facts.cart.get("items") else []
        if not facts.orders:
            return cart, "cart"
        its_own = {_cents(o.get(f, -1)) for o in facts.orders for f in ("subtotal", "total")}
        its_own -= {_cents(c.get(f, -1)) for c in cart for f in ("subtotal", "total")}
        if cart and not (is_placed(text) or cents & its_own or (
                is_placed(before) and not names_cart(text))):
            return cart, "cart"
        if cart and names_cart(text):
            return [*cart, *facts.orders], "cart"
        return list(facts.orders), "order"

    def _supposed(self, text: str, facts: TurnFacts, subtotals: list[int],
                  mentions: Sequence[tuple[int, int, frozenset[str] | None]], held: set[str]
                  ) -> list[int]:
        """Subtotals with a product the sentence speaks of that is not in the cart; also one that
        is, if the sentence speaks of adding another."""
        named = {n for _, _, m in mentions if m and len(m) == 1 for n in m}
        prices = {p["name"]: _cents(p["price"]) for p in facts.prices}
        if not mentions and _OF_IT.search(text):
            named = set(prices)
        if not (_ONE_MORE.search(text) or (_IF.search(text) and _ADDED.search(text))):
            named -= held
        if _IS_IN.search(text) and not _IF.search(text):
            named = set()       # it is said to be in the cart
        quantities = {1} | _quantities(text, facts.language)
        return [base + price * q for n in named
                if (price := prices.get(n) or self._price.get(n)) for q in quantities
                for base in {0, *subtotals}]

    def _read(self, text: _Text, facts: TurnFacts) -> Read:
        rest = self._without_names(text.plain)
        amounts = _amounts(rest)
        return Read(self._settled(text),
                    _AmountJudge(self, text.plain, rest, amounts, facts).mentions,
                    {a.start: a.cents for a in amounts if not a.foreign})

    def _rule_shipping(self, subtotal: int) -> int:
        return 0 if subtotal == 0 or subtotal >= self._free_from else self._shipping


def _order_lines(order: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    """(name, quantity, price in cents) of an order as the services return it, or as a cart."""
    if "lines" in order:
        return [(i["name"], i["quantity"], _cents(i["unitPrice"])) for i in order["lines"]]
    if "items" in order:
        return [(i["name"], i["quantity"], _cents(i["price"])) for i in order["items"]]
    raise ValueError("an order needs its lines")


def _cart_fields(labels: set[str]) -> tuple[str, ...]:
    """The cart figures an amount can be; "before shipping" it is never the total."""
    return ("subtotal",) if "before" in labels else ("subtotal", "shipping", "total")


class _AmountJudge:
    """Decides for each amount of one sentence whether it is a figure of the shop."""

    def __init__(self, shop: ShopChecks, plain: str, rest: str, amounts: list[_Amount],
                 facts: TurnFacts):
        self.shop, self.rest, self.amounts, self.facts = shop, rest, amounts, facts
        self.names = [(m.start(), plain[m.start():m.end()])
                      for m in re.finditer(f"{_NAME}+", rest)]
        self.named = [n for _, n in self.names]
        self.results = {p["name"]: _cents(p["price"]) for p in facts.prices}
        self.in_cart: dict[str, int] = {}
        cart_lines = [(i["name"], i["quantity"], _cents(i["price"]))
                      for i in facts.cart.get("items", ())]
        for name, quantity, price in cart_lines:
            self.results.setdefault(name, price)
            self.in_cart[name] = quantity
        self.ordered = [line for order in facts.orders for line in _order_lines(order)]
        self.quantities = _quantities(rest, facts.language)
        self.carts = [
            {f: _cents(c.get(f, 0)) for f in ("subtotal", "shipping", "total")}
            for c in ([facts.cart] if facts.cart else []) + list(facts.orders)]
        self.lines = {price * n for _, quantity, price in cart_lines + self.ordered
                      for n in (1, quantity)}
        subtotal = _cents(facts.cart.get("subtotal", 0)) if facts.cart else 0
        self.missing = max(shop._free_from - subtotal, 0)
        said = facts.visitor_message
        self.visitor = {_read_number(m) for m in re.findall(_NUMBER, shop._without_names(said))}
        self._said: dict[re.Pattern[str], bool] = {}
        self.labels = self._find_labels()
        self.mentions = self._find_mentions()
        self.owners = self._pair_with_names()

    def _negated(self, text: str) -> bool:
        # In Portuguese "no carrinho" is "in the cart".
        return any(m.group().casefold() != "no" or self.facts.language != "pt-BR"
                   for m in _NOT.finditer(text))

    def _says(self, pattern: re.Pattern[str]) -> bool:
        """Whether the sentence contains the pattern; asked once, not once per amount."""
        if pattern not in self._said:
            self._said[pattern] = bool(pattern.search(self.rest))
        return self._said[pattern]

    # what each amount stands beside

    def _find_labels(self) -> list[tuple[str, int, int]]:
        rest, out = self.rest, []
        for label, pattern in _LABELS:
            for m in pattern.finditer(rest):
                out.append((label, *m.span()))
                rest = _mask(rest, [m.span()], _SETTLED)
        return out

    def _find_mentions(self) -> list[tuple[int, int, frozenset[str] | None]]:
        """Each product the sentence speaks of, by exact name or by an ordinary word, with the
        products it can mean; None if the word could mean any of them."""
        out: list[tuple[int, int, frozenset[str] | None]] = [
            (s, s + len(n), frozenset([n])) for s, n in self.names]
        index, heads = self.shop._described[self.facts.language]
        alone: dict[int, frozenset[str]] = {}
        last: tuple[int, int] | None = None
        for token in _tokens(self.rest):
            if not self.shop._is_product(token, self.facts.language):
                continue
            fold = token.fold
            key = next((k for k in (fold, _PLURALS.get(fold, ""), fold[:-1], fold[:-2])
                        if k in index), "")
            means = index.get(key)
            if last is not None:
                start, end = last
                gap = self.rest[end:token.start].split()
                before = out[-1][2]
                # "mouse pad", "alfombrilla de mouse" are one thing.
                if len(gap) <= 1 and set(gap) <= {"de", "do", "da", "del", "para", "for"}:
                    both = means & before if means and before else means or before
                    if both or not gap:
                        out[-1] = (start, token.end, both or None)
                        last = (start, token.end)
                        alone.pop(start, None)
                        continue
            out.append((token.start, token.end, means))
            last = (token.start, token.end)
            if key in heads:
                alone[token.start] = heads[key]
        out = with_kinds([(s, e, alone.get(s, m)) for s, e, m in out], self.rest, self.shop._names)
        # "The hub" is the one this turn is about, if only one of them is.
        return sorted(((s, e, m and (m & self.results.keys() or m)) for s, e, m in out),
                      key=lambda m: m[0])

    def _spoken_of(self) -> set[str]:
        """The products of `_find_mentions`; empty if one of them is not clear."""
        if any(m[2] is None for m in self.mentions):
            return set()
        return {n for m in self.mentions for n in m[2] or ()}

    @cached_property
    def _asked_about(self) -> set[str]:
        """The one product the visitor just spoke of, by exact name or by its kind."""
        said = self.facts.visitor_message
        means = {n for m in kinds_in(self.shop._without_names(said), self.shop._names)
                 for n in m[2] or ()} | set(self.shop._exact.findall(said))
        return means if len(means) == 1 else set()

    def _segment(self, amount: _Amount) -> tuple[int, int]:
        start, end = 0, len(self.rest)
        for m in _SEGMENT.finditer(self.rest):
            if m.end() <= amount.start:
                start = m.end()
            elif m.start() >= amount.end:
                end = m.start()
                break
        return start, end

    def _labels_of(self, index: int) -> tuple[set[str], bool]:
        """The labels an amount can belong to, and whether they are in its own clause. No
        other amount may stand between."""
        amount = self.amounts[index]
        start, end = self._segment(amount)
        low = self.amounts[index - 1].end if index else 0
        high = self.amounts[index + 1].start if index + 1 < len(self.amounts) else len(self.rest)
        # "$15 for shipping": such a label belongs to the amount it follows.
        free = [(lb, s, e) for lb, s, e in self.labels
                if not (index and low <= s < amount.start and _OF.fullmatch(self.rest[low:s]))]
        near = {lb for lb, s, e in free if s >= max(start, low) and e <= min(end, high)}
        # "$134.98, shipping included" and "$119.98, without shipping" say which total it is.
        for label, s, e in free:
            if label in ("total", "before") and s >= amount.end and s < high and re.fullmatch(
                    r"[\s,(–—-]*", self.rest[amount.end:s]) and self._speaks_of_shipping(s):
                near = {"total"} if label == "total" else near | {"before"}
            # "With shipping, it's $44.99": the comma does not end what the label says.
            if label == "total" and low <= s and e <= start and self._speaks_of_shipping(
                    s) and re.fullmatch(r"\s*,(?: [\w']+){0,4}\s*", self.rest[e:amount.start]):
                near.add("total")
        if near:
            return near, True
        return {lb for lb, s, e in free if low <= s and e <= amount.start}, False

    def _speaks_of_shipping(self, start: int) -> bool:
        return any(s == start and _ANY_SHIPPING.search(self.rest[s:e]) for _, s, e in self.labels)

    def _pair_with_names(self) -> dict[int, str]:
        """With several names: which name an amount belongs to, where the order shows it."""
        if len(set(self.named)) < 2:
            return {}
        free = [i for i in range(len(self.amounts)) if not self._labels_of(i)[0] - {"cart"}]
        marks = sorted([(s, "N", n) for s, n in self.names]
                       + [(self.amounts[i].start, "A", i) for i in free])
        kinds = "".join(k for _, k, _ in marks)
        names = [v for _, k, v in marks if k == "N"]
        indexes = [v for _, k, v in marks if k == "A"]
        count = len(names)
        if kinds in ("NA" * count, "AN" * count, "N" * count + "A" * count):
            return dict(zip(indexes, names))
        return {}

    # what is right

    def _price(self, name: str) -> int:
        return self.results.get(name, self.shop._price[name])

    @cached_property
    def _visitor_quantities(self) -> set[int]:
        return _quantities(self.facts.visitor_message, self.facts.language)

    def _multiples(self, price: int, name: str) -> set[int]:
        """The price once, or as often as the sentence, the visitor or the cart says; if the
        sentence gives no number, up to 20 times or what the cart holds."""
        held = self.in_cart.get(name, 0)
        if self.quantities:
            said = self.quantities | self._visitor_quantities
            counts = {1, held} | said
            if self._says(_ADDED):
                counts |= {held + n for n in said | {1}}
        else:
            counts = set(range(1, max(MAX_MULTIPLE, held) + 1))
        return {price * n for n in counts if n}

    def _own(self, names: Iterable[str]) -> set[int]:
        return {v for n in names for v in self._multiples(self._price(n), n)}

    @cached_property
    def _sums(self) -> set[int]:
        """The named products together, each once or in a quantity of the sentence or cart."""
        names = list(dict.fromkeys(self.named))
        return self._add_up([{n} for n in names]) if 2 <= len(names) <= 5 else set()

    def _add_up(self, choices: Sequence[Iterable[str]]) -> set[int]:
        said = {q for q in self.quantities if q < 10}
        said = said if len(said) <= 3 else set()
        out = {0}
        for names in choices:
            out = {total + self._price(n) * q for total in out for n in names
                   for q in {1, self.in_cart.get(n) or 1} | said}
        return out

    def _joined_sums(self, index: int) -> set[int]:
        """Products named or described together: "the hub and the stand come to $74.98". They
        stand side by side, on one side of the amount, with nothing said in between."""
        amount = self.amounts[index]
        low = self.amounts[index - 1].end if index else 0
        high = self.amounts[index + 1].start if index + 1 < len(self.amounts) else len(self.rest)
        group = [m for m in self.mentions if low <= m[0] and m[1] <= amount.start] or [
            m for m in self.mentions if amount.end <= m[0] and m[1] <= high]
        unclear = sum(m[2] is None for m in group)
        if not 2 <= len(group) <= 4 or unclear > 1 or (unclear and len(self.results) > 6):
            return set()
        if self._says(_EACH):
            return set()
        joined = False
        for one, other in zip(group, group[1:]):
            gap = [t.fold for t in _tokens(self.rest[one[1]:other[0]])]
            joined = joined or bool(_JOIN & set(gap))
            if len(gap) > 5 or not gap or any(
                    (w in _STOP and w not in _JOIN | _DETERMINERS | _CONNECTORS | _PREPOSITIONS)
                    or (not w[0].isalnum() and w not in ",&+") for w in gap):
                return set()
        return self._add_up([m[2] or set(self.results) for m in group]) if joined else set()

    def _result_sums(self) -> set[int]:
        prices = list(self.results.values())
        if not 2 <= len(prices) <= 5:
            return set()
        return {sum(prices)} | {a + b for a, b in combinations(prices, 2)}

    @cached_property
    def _differences(self) -> set[int]:
        named = {self._price(n) for n in self.named}
        others = set(self.results.values()) if len(self.results) <= 6 else set()
        out = {abs(a - b) for a in named or others for b in named | others}
        return out | {abs(v - p) for v in self.visitor for p in named or others}

    @cached_property
    def _left_over(self) -> set[int]:
        """What stays of an amount the visitor wrote after buying what is spoken of."""
        about = self._spoken_of()
        spent = self._sums | {self._price(n) for n in about or self.results}
        if not about:
            spent |= {c[f] for c in self.carts[:1] for f in ("subtotal", "total")}
        return {v - s for v in self.visitor for s in spent if v > s > 0}

    @cached_property
    def _changed(self) -> set[int]:
        """Subtotals of the cart after the change the sentence speaks of."""
        return {s for change in ("add", "remove", "reduce") for s in self._after(change)}

    def _after(self, change: str) -> set[int]:
        if not self.carts or not self.facts.cart:
            return set()
        now, about, out = self.carts[0]["subtotal"], self._spoken_of(), set()
        if change == "add" and not self.mentions:
            about = self._asked_about      # "Then your subtotal would be …"
        if change == "remove":
            if not any(m for m in _REMOVE.finditer(self.rest) if not any(
                    s < m.end() and m.start() < e for _, s, e in self.labels)):
                return set()
            # "Without extra fees" takes no product out.
            if not self.mentions and not self._says(_TAKE_IT):
                return set()
            taken = self.quantities | ({1} if self._says(_ONE) else set())
            lines = {n: q for n, q in self.in_cart.items() if n in about or not about}
            for name, held in lines.items():
                out |= {now - self._price(name) * q
                        for q in taken or {held} if q <= held}
            if about and len(lines) > 1:
                out.add(now - sum(self._price(n) * q for n, q in lines.items()))
        elif change == "reduce":
            if self._says(_JUST) and self._says(_WHAT_IF):
                out |= {now - self._price(n) * (held - q) for n, held in self.in_cart.items()
                        if n in about for q in {1} | self.quantities if q < held}
        elif self._says(_WHAT_IF):
            more = self._says(_ADDED) or self._says(_IF)
            for name in about or self.results:
                if name in self.in_cart and not more:
                    continue        # "with the mouse, your total is …": it is counted already
                out |= {now + self._price(name) * q for q in {1} | self.quantities}
        return out

    def _is_gap(self, amount: _Amount) -> bool:
        """Exactly what the cart lacks to free shipping, or has above it, where the sentence says
        the one or the other."""
        if not self.facts.cart.get("items") or not (
                self._says(_FREE_OR_LIMIT)
                or any(a.cents == self.shop._free_from for a in self.amounts if a is not amount)):
            return False
        above = self.carts[0]["subtotal"] - self.shop._free_from
        return amount.cents > 0 and (amount.cents == above and self._says(_IS_ABOVE)
                                     or amount.cents == -above and self._says(_IS_SHORT))

    def _is_threshold(self, amount: _Amount, before: str, after: str) -> bool:
        """The amount from which shipping is free, said of the cart and true of it. Said of a
        product ("the mouse pad costs over $150") it is a price, and wrong."""
        if amount.cents != self.shop._free_from:
            return False
        limit = _REACH.search(before)
        marked = bool(_THE_MARK.match(after))
        # "The mouse pad reaches the $150 minimum" promises free shipping, so it must be true.
        if marked and not (limit and self._spoken_of()):
            return True
        if not limit:
            return False
        head = self.rest[:amount.start - len(before) + limit.start()]
        start = max([m.end() for m in _SEGMENT.finditer(head)], default=0)
        clause = head[start:]
        name = clause.rfind(_NAME)
        said_of_it = clause[name + 1:] if name >= 0 else clause
        if not marked and _PRICED.search(head) and not _COMPANY_IS.search(head):
            return False
        if not marked and name >= 0 and not (
                _COMPANY.search(said_of_it) or _BRINGING.search(clause[:name])):
            return False
        if not marked and name < 0 and not (self._says(_COMPANY) or self.labels):
            return False
        now = self.carts[0]["subtotal"] if self.facts.cart else 0
        added = {now + self._price(n) * q for n in self._spoken_of()
                 for q in {1} | self.quantities}
        reached = {now} | self._after("remove") | added
        short = bool(_SHORT_OF.search(before)) != self._negated(clause)
        if short and added and _BRINGING.search(head):      # "with the pad you're still under"
            reached = added
        return min(reached) < amount.cents if short else max(reached) >= amount.cents

    def is_right(self, index: int) -> bool:
        amount = self.amounts[index]
        if amount.foreign:
            return amount.cents in self.visitor
        # Only the words next to the amount matter; the whole text would cost too much.
        before = self.rest[max(0, amount.start - NEARBY):amount.start]
        after = self.rest[amount.end:]
        start, end = self._segment(amount)
        clause = self.rest[start:end]
        about = bool(_ABOUT.search(before))
        if index and not about:         # "about $60 versus $30"
            last = self.amounts[index - 1]
            words = self.rest[max(0, last.start - NEARBY):last.start]
            about = bool(_ABOUT.search(words) and _VERSUS.fullmatch(
                self.rest[last.end:amount.start]))

        def matches(values: Iterable[int]) -> bool:
            if amount.cents in (values := set(values)):
                return True
            return about and amount.cents % 100 == 0 and any(
                abs(amount.cents - v) <= max(100, v * 0.03) for v in values)

        labels, own_clause = self._labels_of(index)
        if _BRINGS_TO.search(before):       # "shipping brings it to $44.99"
            labels = labels - {"shipping"} | {"total"}
        general = bool(self._says(_IN_GENERAL)) or any(
            a.cents == self.shop._free_from for a in self.amounts if a is not amount)

        if self._is_gap(amount):
            return True
        # "$30.02 more" on the way to free shipping: exactly what is missing.
        says_free = any(lb == "free" for lb, _, _ in self.labels)
        if _MISSING_BEFORE.search(before) or _AWAY_AFTER.match(after) or (
                says_free and (_MORE_BEFORE.search(before) or _MISSING_AFTER.match(after))):
            values = {self.missing} - {0} | self._own(self.named)
            # "Restam $110.01 dos seus $200": the same verb, but of the visitor's money.
            if not labels and not says_free and _LEFTOVER.search(clause):
                values |= self._left_over
            return matches(values)

        if self._is_threshold(amount, before, after):
            return True
        if (self.named and amount.cents == self.shop._free_from not in self.visitor
                and _REACH.search(before)
                and _COMPANY.search(self.rest[start:amount.start])):
            return False        # false of the cart; that the product costs less does not help
        if amount.cents == self.shop._free_from and _THE_MARK.match(after):
            return False
        # "If an order comes to $150 or more": the shop's rule, not this order.
        is_rule = amount.cents == self.shop._free_from and _OR_MORE.match(after)
        paid = None if is_rule else self._order_figures(before, labels)
        if paid is not None:
            return matches(paid)
        joined = self._joined_sums(index)
        if (joined and not labels and (
                _AS_ONE.search(clause) or self._says(_AS_ONE_ASIDE))
                and amount.cents in self.results.values() and amount.cents not in self.visitor):
            return matches(joined)      # "the mouse and the keyboard are $29.99 together"
        if self._pays_the_subtotal(amount, labels, before, after, clause):
            return False
        is_visitors = self._is_visitors(amount, labels, before, clause)
        if not labels - {"cart", "before"} and (
                _EACH_AFTER.match(after) or _EACH_BEFORE.search(before)):
            names = set(self.named) or set(self.results)
            return is_visitors or matches({self._price(n) for n in names} | {
                price for n, _, price in self.ordered if not self.named or n in names})
        return (matches(self._labelled(labels, general, before, after))
                or matches(self._unlabelled(index, labels, own_clause, about, clause))
                or is_visitors)

    def _order_figures(self, before: str, labels: set[str]) -> set[int] | None:
        """What the amount can be if the visitor's order or cart is the subject of the verb
        right before it; None if it is not. An order costs its total. The subtotal is right
        for a cart, and where the sentence speaks of shipping."""
        said = _ORDER_IS.search(before)
        if not said or not labels <= {"cart"} or not self.carts or len(set(self.named)) > 1:
            return None
        if _INSIDE.search(before[:said.start()]) or self._says(_ADDITION):
            return None
        out = {c["total"] for c in self.carts}
        out |= {s + self.shop._rule_shipping(s) for s in self._changed}
        if said["cart"] or self._says(_ANY_SHIPPING):
            out |= {c["subtotal"] for c in self.carts} | self._changed
        return out

    def _pays_the_subtotal(self, amount: _Amount, labels: set[str], before: str, after: str,
                           clause: str) -> bool:
        """ "You'll pay $119.98" where shipping comes on top, and nothing in the sentence says
        that the amount is for the goods alone."""
        if not self.facts.cart or labels or self.mentions or self._says(_ANY_SHIPPING):
            return False
        cart = self.carts[0]
        return bool(
            amount.cents == cart["subtotal"] != cart["total"]
            and amount.cents not in self.results.values()
            and _YOU_PAY.search(before) and re.match(r"\s*(?:$|[.!?,;])", after)
            and not self._negated(clause))

    def _labelled(self, labels: set[str], general: bool, before: str, after: str) -> set[int]:
        shop, out = self.shop, set()
        fields = _cart_fields(labels)
        limit = bool(_LOWER.search(before) or _UPPER.search(before))
        if "free" in labels:
            out |= {shop._free_from, 0}
            out |= {c[f] for c in self.carts for f in ("subtotal", "total")}
            # Without free shipping one pays it: "no free shipping yet, so it is $15".
            now = bool(self.facts.cart.get("items")) and self.carts[0]["shipping"] > 0
            if (general or now) and not limit:
                out.add(shop._shipping)
        if "shipping" in labels:
            out |= {c["shipping"] for c in self.carts}
            out |= {shop._rule_shipping(s) for s in self._after("remove")}
            if general or not any(c["subtotal"] for c in self.carts):
                out |= {shop._shipping, 0}
            # "Shipping costs $150" and "$150 for shipping" name the wrong rule.
            follows = len(self.rest) - len(after) + _FOR.match(after).end()
            is_price = _IS_SHIPPING_PRICE.search(before) or any(
                lb == "shipping" and s == follows for lb, s, _ in self.labels)
            if (limit or general) and not is_price:
                out.add(shop._free_from)
        if "subtotal" in labels or "before" in labels or self._says(_GOODS_TOTAL):
            out |= {c["subtotal"] for c in self.carts}
        if "total" in labels and "before" not in labels:
            out |= {c["total"] for c in self.carts}
            prices = self._own(self.named) if self.named else set(self.results.values())
            if any(lb != "before" and _ANY_SHIPPING.search(self.rest[s:e])
                   for lb, s, e in self.labels):
                out |= {v + shop._rule_shipping(v) for v in prices | self._sums}
        if "cart" in labels and labels <= {"cart", "before"}:
            out |= {c[f] for c in self.carts for f in fields if f != "shipping"}
        # The cart after a change. "Total" includes shipping, "subtotal" does not.
        stands = not labels and _YOU_STAND_AT.search(before)
        if labels & {"subtotal", "before", "cart"} - {"total"} and labels != {"total"} or stands:
            if labels != {"cart", "total"}:
                out |= self._changed
        if (labels & {"total", "cart"} and "before" not in labels) or stands:
            out |= {s + shop._rule_shipping(s) for s in self._changed}
        return out

    def _unlabelled(self, index: int, labels: set[str], own_clause: bool, about: bool,
                    clause: str) -> set[int]:
        """Prices, and without any label also cart figures and shop rules. A cart label in the
        same clause leaves only prices that the sentence itself asks for."""
        shop = self.shop
        named = list(dict.fromkeys(self.named))
        difference = self._differences if self._says(_DIFFERENCE) else set()
        if not labels and _LEFTOVER.search(clause):
            difference = difference | self._left_over
        joined = self._joined_sums(index)
        sums = self._sums | joined | (
            self._result_sums() if self._says(_TOGETHER) else set())
        if named:
            if index in self.owners:
                return self._own([self.owners[index]]) | sums | difference
            included = labels == {"total"} and (own_clause or len(named) > 1) and any(
                lb == "total" and self._speaks_of_shipping(s) for lb, s, _ in self.labels)
            if included:
                return set()        # `_labelled` has the prices with their shipping
            out = self._own(named) | sums | difference
            if any(lb == "cart" for lb, _, _ in self.labels):
                out |= {price * n for name, held, price in self.ordered if name in named
                        for n in (1, held)}
            tokens = [t for t in _tokens(clause) if shop._is_product(t, self.facts.language)]
            if _NAME not in clause and tokens:
                out |= set(self.results.values())      # "…, and the pad is $19.99"
            return out
        # "about $40" is no loose match for just any multiple, nor is the price of two things.
        prices = (set(self.results.values()) if (about or joined) and not self.quantities else
                  {v for n, p in self.results.items() for v in self._multiples(p, n)})
        if labels & {"subtotal", "total", "shipping"} and own_clause:
            if "cart" in {lb for lb, _, _ in self.labels} or self._says(_YOUR_TOTAL):
                return set()
            return prices | sums | difference if self.quantities else sums
        out = prices | sums | difference
        if not labels - {"cart", "before"}:
            out |= {c[f] for c in self.carts for f in _cart_fields(labels)}
            out |= {shop._free_from, shop._shipping, self.missing} | self.lines
        return out

    def _is_visitors(self, amount: _Amount, labels: set[str], before: str, clause: str) -> bool:
        """An amount the visitor wrote, or a true "under $100" beside a name."""
        said = amount.cents in self.visitor
        limit = _UPPER.search(before) or _LOWER.search(before)
        upper = bool(_UPPER.search(before))
        lower = bool(limit) and not upper
        budget = bool(_BUDGET.search(clause) or _YOURS_BEFORE.search(before))
        if not self.named:
            return said and (not labels - {"cart"} or upper or lower or budget)
        if not (said or (limit and amount.cents % 100 == 0)) or labels & {
                "free", "shipping"}:
            return False
        if said and _OUT_OF.search(before) and self._says(_LEFTOVER):
            return True         # "$20.01 of your $200"
        prices = [self._price(n) for n in self.named]
        first = amount.start < self.names[0][0]
        head = self.rest[:amount.start - len(before) + limit.start()] if limit else ""
        if limit and not self._negated(head + self.rest[amount.end:]):
            return all(p <= amount.cents if upper else p >= amount.cents for p in prices) or (
                said and _NAME not in clause)
        return said and (upper or lower or budget or (
            first and all(p <= amount.cents for p in prices)))
