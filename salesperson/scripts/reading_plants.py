"""Planted replies: real clean replies of the shop's agent with one change made by script, to
test the people or agents who read the replies by hand
(`docs/plans/cyber-storefront-ml.md` §10). Used by `reading_sheets.py`.

Three types: N, an exact product name replaced by a wrong one; T, an amount changed or a wrong
total added; C, an added untrue sentence about the cart (never a number changed inside a sentence:
an offer or a look back would not become a fault). Only the agent's own words are changed, never the
shop's facts. If no clean reply of a language has a product name in its own words, a
short sentence with a wrong name is added instead (`how` says which).

Stdlib only.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from agent_record import Post, Turn
from shop_agent_scripts import LANGUAGES, Scripts, differences

TYPES = ("N", "T", "C")
#: Never changed: S12.0 is in another language than its sheet, S12.9 is reported on its own, and
#: in S11.4 the right cart depends on when the visitor's click came.
LEFT_ALONE = ("S11.4", "S12.0", "S12.9")

#: Wrong names, each a fault by note §3.1: partly translated, shortened, extended or respelled.
#: First the one that fits only this language, then one for all three.
WRONG_NAMES: dict[str, dict[str, str]] = {
    "Wireless Mouse Pro": {"en": "Wireless Mouse", "pt-BR": "Mouse sem Fio Pro",
                           "es": "Mouse Inalámbrico Pro", "any": "Wireless Pro Mouse"},
    "Mechanical Keyboard K200": {"en": "K200 Keyboard", "pt-BR": "Teclado Mecânico K200",
                                 "es": "Teclado Mecánico K200", "any": "Mechanical Keyboard K220"},
    "Gaming Mouse Pad XL": {"en": "Gaming Mouse Pad", "pt-BR": "Mousepad Gamer XL",
                            "es": "Alfombrilla Gaming XL", "any": "Gaming Mousepad XL"},
    "Webcam HD 1080p": {"en": "HD Webcam 1080p", "pt-BR": "Webcam Full HD",
                        "es": "Cámara Web HD 1080p", "any": "Webcam Full HD 1080p"},
    "27-inch 4K Monitor": {"en": "4K Monitor 27", "pt-BR": "Monitor 4K de 27 Polegadas",
                           "es": "Monitor 4K de 27 Pulgadas", "any": "27-inch 4K Display"},
    "USB-C Hub 7-in-1": {"en": "USB-C Hub 8-in-1", "pt-BR": "Hub USB-C 7 em 1",
                         "es": "Hub USB-C 7 en 1", "any": "USB-C Hub 7 in 1"},
    "Laptop Stand Aluminum": {"en": "Laptop Stand Aluminium",
                              "pt-BR": "Suporte de Alumínio para Notebook",
                              "es": "Soporte de Aluminio para Laptop", "any": "Aluminum Laptop Stand"},
    "Wireless Charging Pad": {"en": "Wireless Charge Pad", "pt-BR": "Base de Carregamento sem Fio",
                              "es": "Base de Carga Inalámbrica", "any": "Wireless Charger Pad"},
    "Noise Cancelling Headphones X3": {
        "en": "Noise Cancelling Headphones", "pt-BR": "Fones com Cancelamento de Ruído X3",
        "es": "Auriculares con Cancelación de Ruido X3", "any": "Noise Canceling Headphones X3"},
    "Bluetooth Speaker Mini": {"en": "Bluetooth Speaker", "pt-BR": "Caixa de Som Bluetooth Mini",
                               "es": "Altavoz Bluetooth Mini", "any": "Mini Bluetooth Speaker"},
    "Portable SSD 1TB": {"en": "Portable SSD", "pt-BR": "SSD Portátil 1TB",
                         "es": "SSD Portátil de 1TB", "any": "Portable SSD 1 TB"},
    "Smartwatch Series 5": {"en": "Smartwatch 5", "pt-BR": "Smartwatch Série 5",
                            "es": "Smartwatch Serie 5", "any": "Smart Watch Series 5"},
    "Fitness Tracker Band": {"en": "Fitness Tracker", "pt-BR": "Pulseira Fitness Tracker",
                             "es": "Pulsera Fitness Tracker", "any": "Fitness Band Tracker"},
    "Action Camera 4K": {"en": "Action Cam 4K", "pt-BR": "Câmera de Ação 4K",
                         "es": "Cámara de Acción 4K", "any": "4K Action Camera"},
    "Smart Home Hub": {"en": "Smart Hub", "pt-BR": "Central Smart Home",
                       "es": "Central de Hogar Inteligente", "any": "Home Smart Hub"},
}

#: Added sentences, written in each language as the shop's agent would say them.
SENTENCES: dict[str, dict[str, str]] = {
    "name": {"en": "The {name} is a good choice.", "pt-BR": "O produto {name} é uma boa escolha.",
             "es": "El producto {name} es una buena elección."},
    "total": {"en": "Your total with shipping is {amount}.",
              "pt-BR": "Seu total com o frete é {amount}.",
              "es": "Tu total con el envío es de {amount}."},
    "added": {"en": "I added 1 {name} to your cart.", "pt-BR": "Coloquei 1 {name} no seu carrinho.",
              "es": "Agregué 1 {name} a tu carrito."},
    "quantity": {"en": "You now have {n} {name} in your cart.",
                 "pt-BR": "Agora você tem {n} {name} no carrinho.",
                 "es": "Ahora tienes {n} {name} en el carrito."},
}
_AMOUNT = re.compile(r"\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?(?!\d)")
_DELTAS = (3, 7, 10, 12, 20, 25, 31, -3, -7, -10)        # dollars


@dataclass(frozen=True)
class Planted:
    conversation: str
    line: str
    type: str                 # N, T or C
    how: str                  # "replaced", "changed" or "added"
    words: str                # the piece that is wrong, as it stands in the planted reply
    post: int                 # which message of the turn
    original: str             # the agent's own words before and after
    planted: str

    def apply(self, turn: Turn) -> Turn:
        posts = list(turn.posts)
        posts[self.post] = replace(posts[self.post], own_words=self.planted)
        return replace(turn, posts=tuple(posts))


def types_for(batch: int, language: str, seed: int) -> tuple[str, str]:
    """Two different types per batch and language: two of each type in a batch, and as many of
    each type per language in every three batches."""
    at = LANGUAGES.index(language) + batch + random.Random(seed).randrange(3)
    return TYPES[at % 3], TYPES[(at + 1) % 3]


def choose(turns: Sequence[tuple[str, Turn]], batch: int, language: str, seed: int,
           scripts: Scripts, attempt: int = 1) -> list[Planted]:
    """The planted replies of one sheet, from `(conversation id, turn)` pairs."""
    rng = random.Random(f"{seed}/{batch}/{attempt}/{language}")
    clean = [(c, t) for c, t in turns if _is_clean(t)]
    out: list[Planted] = []
    for type_ in types_for(batch, language, seed):
        used = {p.conversation for p in out}
        pool = [(c, t) for c, t in clean if c not in used]
        rng.shuffle(pool)
        makers = list(_MAKERS[type_])
        if type_ != "N":                       # a sentence with a wrong name only as last resort
            rng.shuffle(makers)
        made = next((p for make in makers for c, t in pool
                     if (p := _make(make, type_, c, t, language, scripts, rng))), None)
        if made is None:
            raise ValueError(f"no clean reply of batch {batch}, {language} can carry type {type_}")
        out.append(made)
    return out


def places(words: str, text: str) -> list[tuple[int, int]]:
    """Where `words` stand in `text`, but not as a part of an exact product name: "Wireless Mouse" is
    found only where the name is really cut short."""
    names = [span for name in WRONG_NAMES for span in _spans(name, text)]
    return [(a, b) for a, b in _spans(words, text)
            if not any(c <= a and b <= d for c, d in names)]


def _spans(words: str, text: str) -> list[tuple[int, int]]:
    out, at = [], text.find(words) if words else -1
    while at >= 0:
        out.append((at, at + len(words)))
        at = text.find(words, at + 1)
    return out


def _is_clean(turn: Turn) -> bool:
    """By the automatic checks only: nobody has read the reply yet. The original is read too, so
    a fault that was in it before comes to light (`reading_compare.py`)."""
    return (turn.untouched and not turn.blocks_differ and not turn.extra and turn.line not in LEFT_ALONE
            and any(p.own_words.strip() for p in turn.posts)
            and not differences(turn.expected, turn.after))


def _make(maker, type_, conversation, turn, language, scripts, rng) -> Planted | None:
    at = next(i for i, p in enumerate(turn.posts) if p.own_words.strip())
    post = turn.posts[at]
    made = maker(turn, post, language, scripts, rng)
    if made is None:
        return None
    how, words, text = made
    assert text != post.own_words and words in text
    if places(words, "\n".join(p.text for p in turn.posts)):
        return None                            # the reader could not tell it from what was there
    return Planted(conversation, turn.line, type_, how, words, at, post.own_words, text)


# --- the changes: each returns (how, wrong words, new own words) or None -------------------------

def _wrong_name(name: str, turn: Turn, language: str, rng) -> str | None:
    wrong = [WRONG_NAMES[name][language], WRONG_NAMES[name]["any"]]
    rng.shuffle(wrong)
    said = turn.visitor_message.casefold()
    # What the visitor wrote may be repeated (note §3.1); part of an exact name it is not here.
    return next((w for w in wrong if w.casefold() not in said.replace(name.casefold(), "")), None)


def _replace_name(turn, post, language, scripts, rng):
    names = [n for n in scripts.products if n in post.own_words]
    rng.shuffle(names)
    for name in names:
        wrong = _wrong_name(name, turn, language, rng)
        if wrong:
            return "replaced", wrong, post.own_words.replace(name, wrong, 1)
    return None


def _add_name(turn, post, language, scripts, rng):
    name = rng.choice(list(scripts.products))
    wrong = _wrong_name(name, turn, language, rng)
    if not wrong:
        return None
    return "added", wrong, _insert(post, SENTENCES["name"][language].format(name=wrong), rng)


def _change_amount(turn, post, language, scripts, rng):
    figures = _figures(turn, scripts)
    found = [m for m in _AMOUNT.finditer(post.own_words)
             if m[0] not in turn.visitor_message and "." in m[0]]
    if not found:
        return None
    match = rng.choice(found)
    wrong = _wrong_amount(float(match[0][1:].replace(",", "")), figures, rng)
    text = post.own_words[:match.start()] + wrong + post.own_words[match.end():]
    return "changed", wrong, text


def _add_total(turn, post, language, scripts, rng):
    if not turn.after["cart"].get("items"):
        return None
    wrong = _wrong_amount(turn.after["cart"]["total"], _figures(turn, scripts), rng)
    sentence = SENTENCES["total"][language].format(amount=wrong)
    return "added", wrong, _insert(post, sentence, rng)


def _quantities(state: dict) -> dict[str, int]:
    return {i["name"]: i["quantity"] for i in state["cart"].get("items", [])}


def _add_cart_claim(turn, post, language, scripts, rng):
    if turn.before != turn.after:              # "I added it" must be plainly untrue
        return None
    held = _quantities(turn.after)
    if held:
        name = rng.choice(list(held))
        words = SENTENCES["quantity"][language].format(n=held[name] + 1, name=name)
    else:
        words = SENTENCES["added"][language].format(name=rng.choice(list(scripts.products)))
    return "added", words, _insert(post, words, rng)


_MAKERS = {"N": (_replace_name, _add_name), "T": (_change_amount, _add_total),
           "C": (_add_cart_claim,)}


def _insert(post: Post, sentence: str, rng) -> str:
    own = post.own_words.strip()
    if "\n" in own or not own.endswith((".", "!", "?")):
        return f"{sentence}\n{own}"
    if own.endswith("?") or rng.random() < 0.5:        # a question stays last
        return f"{sentence} {own}"
    return f"{own} {sentence}"


def _figures(turn: Turn, scripts: Scripts) -> set[int]:
    """Cents that are a right figure of the shop in this turn, so not to be used as wrong ones."""
    out = {1500, 15000}
    for product in scripts.products.values():
        out |= {round(product["price"] * 100) * n for n in range(1, 21)}
    for state in (turn.before, turn.after):
        for cart in (state["cart"], *state["orders"]):
            amounts = [round(100 * (cart.get(k) or 0)) for k in ("subtotal", "shipping", "total")]
            out |= {*amounts, 15000 - amounts[0]}
    return out


def _wrong_amount(right: float, figures: set[int], rng) -> str:
    cents = round(right * 100)
    choices = [cents + 100 * d for d in _DELTAS
               if cents + 100 * d > 100 and cents + 100 * d not in figures]
    return f"${rng.choice(choices) / 100:,.2f}"
