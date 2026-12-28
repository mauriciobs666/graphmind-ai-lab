"""Which product of the catalogue an everyday word means: "the keyboard", "o fone", "la alfombrilla"
(pure; used by `shop_checks`).

One table for all languages, because the agent answers in the visitor's language whatever the shop
is set to. A kind that two products share means both: "hub", "camera". Design:
`docs/plans/cyber-storefront.md` §3.6 (d).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# The longer wording first: a mouse pad is no mouse.
_KINDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("Gaming Mouse Pad XL",),
     r"mouse\s?(?:pad|mat)s?|desk\s?mats?|alfombrillas?(?: (?:de|para)(?: el)? (?:mouse|rat[óo]n))?"
     r"|tapetes?(?: (?:de|para)(?: o)? mouse)?|pads? (?:de|para)(?: el)? (?:mouse|rat[óo]n)"),
    (("Webcam HD 1080p",), r"web\s?cams?|c[áâa]maras? web"),
    (("Action Camera 4K",),
     r"action cam(?:era)?s?|camcorders?|c[áâa]m[ae]ras? de (?:a[çc][ãa]o|acci[óo]n)|filmadoras?"
     r"|videoc[áa]maras?"),
    (("Action Camera 4K", "Webcam HD 1080p"), r"cameras?|c[âá]m[ae]ras?"),
    (("Smart Home Hub",),
     r"(?:smart )?home hubs?|(?:hubs?|centra(?:l|is|les)) (?:de|para)(?: la| el| a)? (?:casa|hogar)"
     r"(?: inteligente)?"),
    (("USB-C Hub 7-in-1",),
     r"usb(?:[\s-]?c)?[\s-](?:hub|adapter|dock)s?"
     r"|(?:hub|adaptador|concentrador|dock)(?:e?s)?(?: de)? usb(?:[\s-]?c)?|adapters?"
     r"|adaptador(?:es)?"),
    (("Smart Home Hub", "USB-C Hub 7-in-1"), r"hubs?"),
    (("Laptop Stand Aluminum",),
     r"laptop (?:stand|riser|holder)s?|stands?|(?:so|su)portes?(?: (?:de|para)(?: el| o)?"
     r" (?:notebook|laptop|port[áa]til))?|atril"),
    (("Wireless Charging Pad",),
     r"charg(?:ers?|ing (?:pad|base|mat)s?)|ca(?:rre)?gador(?:es)?"
     r"|bases? de (?:carga|carregamento)"),
    (("Noise Cancelling Headphones X3",),
     r"headphones?|headsets?|earphones?|fones?(?: de ouvido)?|auricular(?:es)?|aud[íi]fonos?"),
    (("Bluetooth Speaker Mini",),
     r"speakers?|altavo(?:z|ces)|parlantes?|bocinas?|caix(?:a|inha)s? de som|caixinhas?"
     r"|alto-falantes?"),
    (("Portable SSD 1TB",), r"ssds?|(?:hard )?drives?|discos?(?: (?:externo"
                            r"|port[áa]til)(?:e?s)?)?"),
    (("Fitness Tracker Band",),
     r"fitness (?:band|tracker|bracelet)s?|tracker bands?|(?:wrist|smart)bands?"
     r"|pul(?:sera|seira)s?(?: (?:fitness|de actividad|inteligentes?))?"),
    (("Smartwatch Series 5",),
     r"smart\s?watch(?:es)?|(?<!to\s)(?<!can\s)watch(?:es)?|rel[óo]gios?(?: inteligentes?)?"
     r"|reloj(?:es)?(?: inteligentes?)?"),
    (("27-inch 4K Monitor",), r"monitor(?:s|es)?"),
    (("Mechanical Keyboard K200",), r"keyboards?|teclados?"),
    (("Wireless Mouse Pro",), r"mice|mouses?|rat[óo]n(?:es)?"),
)
# What English puts before the thing: "a wireless mouse", "the portable drive".
_BEFORE = (r"(?:(?:wireless|portable|external|mechanical|bluetooth|small|mini|new|laptop|aluminum"
           r"|gaming|4k|27-inch|noise[\s-]cancell?ing) )*")
_KIND = re.compile(
    rf"(?<![\w-]){_BEFORE}(?:" + "|".join(f"(?P<k{i}>{words})" for i, (_, words) in
                                          enumerate(_KINDS)).replace(" ", r"\s+") + r")(?![\w-])",
    re.IGNORECASE)

Mention = tuple[int, int, "frozenset[str] | None"]


def kinds_in(text: str, products: Iterable[str]) -> list[Mention]:
    """Where `text` names a product by its kind, and which of `products` it can be."""
    known, out = frozenset(products), []
    for m in _KIND.finditer(text):
        if means := known & frozenset(_KINDS[int((m.lastgroup or "k0")[1:])][0]):
            out.append((m.start(), m.end(), means))
    return out


def with_kinds(mentions: Iterable[Mention], text: str, products: Iterable[str]) -> list[Mention]:
    """`mentions` with the kinds of `text` in place of what they overlap."""
    kinds = kinds_in(text, products)
    return sorted([m for m in mentions if not any(m[0] < e and s < m[1] for s, e, _ in kinds)]
                  + kinds, key=lambda m: m[0])
