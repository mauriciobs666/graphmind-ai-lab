"""Finds an untrue price comparison about the visitor's cart in a sentence of the shop's agent
(pure; `shop_checks` finds the products and amounts first).

Two closed forms are judged, said of the present cart as it is, in three languages:

- *only*: "the hub is the only item in your cart under $50", either way round. True if that
  product alone is under (over) the amount, which is itself neither under nor over;
- *extreme*: "the cheapest (most expensive) item in your cart is the hub", either way round. True
  if no product of the cart is cheaper (dearer), so each of two equal ones passes.

The price is that of one piece. A comparison is about the cart if it says so itself, or if the
visitor's message is a plain question about the whole cart and no tool of the turn returned a
product outside it. The words of a plain question are a closed list, because what makes a question
narrower (a category, a use, two products, "besides the hub") is not. "It" is the one product of the
sentence before. Anything unsure is left alone: a denial, question, condition or earlier cart, a
narrower noun ("the only SSD"), the shop, a list, an order, the price of a whole line, and a product
that is not clear.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence, Set
from dataclasses import dataclass, field
from itertools import islice

from .shop_counts import SETTLED

MAX_COMPARISONS = 4     # of one form in a sentence, so that the time grows with the length only

Line = tuple[str, int, int]     # (product name, quantity, price of one piece in cents)


@dataclass(frozen=True)
class Read:
    """A sentence as `shop_checks` reads it."""

    text: str       # exact names and amounts masked
    # Where a product is spoken of, and which it can be; None if it can be any.
    products: Sequence[tuple[int, int, Set[str] | None]] = ()
    amounts: Mapping[int, int] = field(default_factory=dict)    # position -> cents


@dataclass(frozen=True)
class WrongComparison:
    start: int
    end: int
    message: str    # what the model is told


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# --- words ----------------------------------------------------------------------------------------

_CART = r"(?:(?:shopping )?(?:cart|basket)|carrito|carrinho)\b"
_THE = r"(?:the|your|(?:o|a)(?: seu| sua)?|seu|sua|el|la|lo|tu)"
_PLACE = (r"(?:\s+(?:that )?(?:you have|que (?:tienes|hay|você tem)))?"
          r"\s+(?:in|of|en|del?|em|no|do)\s+"
          rf"(?:(?:{_THE}|su|seu)\s+)?{_CART}(?: de (?:la )?compras?\b)?")
_THING = r"(?:[íi]tem|product|one|thing|produto|producto|artigo|art[íi]culo|coisa|cosa)"
_OF_ALL = (r"(?:\s+(?:of (?:your|the) (?:items|products|two|three|four)"
           r"|d[oa]s (?:seus )?(?:itens|produtos|dois|duas|tr[êe]s|quatro)"
           r"|de (?:tus|los|las) (?:art[íi]culos|productos|tres|cuatro)))")
_ADVERB = (r"(?:still|also|now|currently|actually|by far|ainda|tamb[ée]m|agora|todav[íi]a|a[úu]n"
           r"|tambi[ée]n|ahora)")
_IS = (r"(?:\bis|'s|\bé|\bes|\b(?:continua|contin[úu]a|segue|sigue) si?endo"
       r"|(?P<plural>\bare|\bs[ãa]o|\bson))")

_COSTS = (r"(?:\s+(?:that(?:'s)?|which|que|is|costs?|priced|at|for|custa|cuesta|vale|é|es|est[áa]"
          r"|fica|por|de|com|con|un|pre[çc]o|precio)){0,4}")
_UNDER = r"(?:under|below|less than|(?:abaixo|(?:por )?debajo|menos) d[eo]s?)"
_OVER = r"(?:over|above|more than|(?:acima|(?:por )?encima|mais|m[áa]s) d[eo]s?)"
_ONLY = _rx(rf"\b{_THE}\s+(?:only|[úu]nic[oa])(?:\s+{_THING})?{_OF_ALL}?(?P<place>{_PLACE})?"
            rf"{_COSTS}\s+(?:(?P<under>{_UNDER})|{_OVER})\s+(?P<amount>{SETTLED}+)")
_LOW = r"(?:cheapest|least expensive|m[áa]i?s (?:barat[oa]|econ[ôoó]mic[oa]))"
_HIGH = r"(?:most expensive|m[áa]i?s (?:car[oa]|costos[oa]))"
_EXTREME = _rx(rf"(?<!of )\b{_THE}\s+(?:{_THING}\s+)?(?:(?P<low>{_LOW})|{_HIGH})\b"
               rf"(?:\s+{_THING}\b)?")

_IN_CART = _rx(_PLACE)
_IS_NEXT = _rx(rf"(?:\s+{_ADVERB}){{0,2}}\s*{_IS}(?:\s+{_ADVERB}){{0,2}}(?=\s)")
_IS_BEFORE = _rx(rf"{_IS}(?:\s+{_ADVERB}){{0,2}}\s+$")
_CLAUSE_END = _rx(r"[,;:()—–.!?]|\s-\s|\b(?:and|so|because|but|e|y|pero|mas|porque|ent[ãa]o)\b")
# After the comparison; another word would narrow it: "the cheapest item with GPS".
_ENDS = _rx(rf"\s*(?:$|(?:(?:right )?now|agora|ahora)\b|(?:(?:at|por|a|for)\s+)?{SETTLED}"
            rf"|{_CLAUSE_END.pattern})")
# From the verb to the product, so that it is not "cheaper than the band" or "made for the band".
# Up to three words may describe it ("the 27-inch 4K monitor"), none of which starts another thing:
# "the item beside your camera", "o item ligado ao teclado".
_OTHER_THING = (r"(?:the|your|tus?|seus?|suas?|sus?|l[ao]s?|d?el|al|(?:[adn]|pel)?[oa]s?|à"
                r"|than|of|to|with|for|in|one|that|which|que|com|con|para|de|em|en)\b")
_TO_PRODUCT = _rx(r"\W*(?:(?:(?:[oa]\s+)?(?:seus?|suas?)|the|th(?:is|at)|your|[oa]s?|uma?|el"
                  r"|l[ao]s?|tus?|una?|es[ts]?[ea])"
                  rf"\s+(?:(?!{_OTHER_THING})[\w-]+\s+){{0,3}})?")
_AND_ANOTHER = _rx(r"[\s,]*(?:and|y|e)\s+(?:\w+\s+){0,2}")

# "It", with what may stand beside it.
_IT = frozenset("""it this that one which item product also still now currently
ele ela este esta esse essa isso que o produto também ainda agora
él ella ese esa eso el la producto artículo también todavía aún ahora yes sim sí""".split())

# Words that can mean one product of the catalogue only, but are not on its page. `shop_checks`
# leaves them unclear. The recorded ones, with those of the other languages for the same things.
_ALSO_CALLED = {word: frozenset([name]) for name, words in {
    "Bluetooth Speaker Mini": "alto-falante caixinha bocina parlante",
    "Smartwatch Series 5": "watch relógio reloj",
    "Noise Cancelling Headphones X3": "fone audífonos",
    "Wireless Charging Pad": "charger carregador cargador",
    "Wireless Mouse Pro": "ratón",
}.items() for word in words.split()}

# --- what is left alone ---------------------------------------------------------------------------

_ELSEWHERE = _rx(r"\b(?:shop|store|catalog(?:ue)?|list|search|results?|category|orders?"
                 r"|we (?:sell|have)|loja|cat[áa]logo|lista|busca|resultados?|categor[íi]a|pedidos?"
                 r"|vendemos|temos|tienda|b[úu]squeda|orden|tenemos)\b")
_AMONG = _rx(r"\W*(?!in fact\b|na verdade\b|de hecho\b|en realidad\b)(?:among|between|of|for|in"
             r"|with|next to|com|con|entre|dentre|dos|das|del?|para|em|na|en|fora|salvo"
             r"|\w+[aei]ndo)\b[^,]*")
# "Of all the items in your cart", but not "of the peripherals in your cart" or "of all the items in
# your cart that you can wear".
_AMONG_ALL = _rx(r"\W{0,3}(?:(?:of|de|dos)(?:\s+(?:everything|all|the|los)){0,2}"
                 rf"(?:\s+(?:itens|{_THING}s?))?)?{_PLACE}"
                 rf"(?=(?:\s+(?:(?:right )?now|agora|ahora))?(?:,|$|\s+{_THE}\s))")
_SUPPOSED = _rx(r"\b(?:if|when|removing|excluding|ignoring|leaving|not counting|without|besides"
                r"|aside|apart from|other than|except|after|si|se|cuando|quando"
                r"|(?:sin|sem)(?! fio\b| cable\b| hilos\b)|excepto|exceto"
                r"|(?:aparte|adem[áa]s|despu[ée]s) del?|(?:al[ée]m|depois) d(?:e|[oa]s?))\b")
_NOT_SAID = _rx(r"n't\b|\b(?:not|never|n[ãa]o|nem|nunca|said|disse|dije"
                r"|no(?! (?:seu )?(?:carrinho|momento)))\b")
_LINE = _rx(r"\b(?:both|together|junt[oa]s|amb[oa]s|as duas|os dois|las dos|los dos)\b")

# --- a plain question of the visitor about the whole cart -----------------------------------------

_NUMBER = _rx(r"\d+(?:[.,]\d+)*")
_ASKS = (rf"what|which|any(?:thing)?|something|qual|quais|qu[eé]|cu[áa]l(?:es)?|algo"
         rf"|alg[úu][mn]a?|{_LOW}s?|{_HIGH}s?")
_ASKED = _rx(rf"\b(?:{_ASKS})\b")
# With "more" and "mais" only as "most", or before an amount: "what else" is narrower.
_PLAIN = _rx(rf"\b(?:{_ASKS}|{_CART}|(?:{_UNDER}|{_OVER})(?= ?\$? ?\d)|{_THING}s?|itens"
             r"|costs?(?: the (?:most|least))?|custam?(?: mais| menos)?|cuestan?(?: m[áa]s| menos)?"
             r"|is|are|do|i|have|there|the|that|s|in|of|my|and|now|right|total|dollars"
             r"|é|s[ãa]o|est[áa]o?|tem|tenho|eu|o|a|os|as|no|de|meu|e|agora|d[óo]lares|compras"
             r"|es|son|est[áa]n|hay|tengo|el|la|lo|los|las|del|en|mi|y|ahora|por"
             r"|hi|hello|hey|tell me|please|thanks|oi|ol[áa]|obrigad[oa]|hola|gracias|favor)\b")


# --- the check ------------------------------------------------------------------------------------

def wrong_comparison(said: Read, before: Read | None, cart: Sequence[Line], visitor: str,
                     returned: Collection[str]) -> WrongComparison | None:
    """The first untrue comparison of `said`. `before` is the sentence before it, `cart` the cart
    at this moment, `visitor` the message of the turn, `returned` the products its tools gave."""
    price = {name: cents for name, _, cents in sorted(cart, key=lambda line: line[2])}
    text = said.text.replace("’", "'")
    if len(price) < 2 or any(p.search(text) for p in (_ELSEWHERE, _SUPPOSED, _LINE)) or (
            "?" in text):
        return None
    outside = not price.keys() >= set(returned)
    of_cart = bool(_AMONG_ALL.match(f" {text}"))
    for match in sorted((m for form in (_ONLY, _EXTREME)
                         for m in islice(form.finditer(text), MAX_COMPARISONS)),
                        key=re.Match.start):
        place = match.groupdict().get("place") or _IN_CART.match(text, match.end())
        end = max(match.end(), place.end() if isinstance(place, re.Match) else 0)
        limit = said.amounts.get(match.start("amount")) if match.re is _ONLY else None
        of_cart = of_cart or bool(place)        # and so are those after it
        if not (of_cart or not outside and _asks_about_cart(visitor, limit)):
            continue
        if match.re is _ONLY and limit is None or _is_of_a_line(said, cart, limit):
            continue
        product = _compared(said, text, before, cart, match.start(), end)
        if product is None:
            continue
        if match.re is _ONLY:
            under = bool(match["under"])
            right = [n for n, p in price.items() if (p < limit if under else p > limit)]
            told = (_told_only(right, "under" if under else "over", limit)
                    + " Leave this comparison out.")
        else:
            best = min(price.values()) if match["low"] else max(price.values())
            right = [n for n, p in price.items() if p == best]
            told = (f"The {'cheapest' if match['low'] else 'most expensive'} "
                    f"{'is' if len(right) == 1 else 'are'} {', '.join(right)}. "
                    "Say that instead, or leave it out.")
        if product not in right or match.re is _ONLY and len(right) > 1:
            return WrongComparison(match.start(), end, f"Not true of the cart. {told}")
    return None


def _told_only(right: list[str], side: str, limit: int) -> str:
    amount = _dollars(limit)
    if not right:
        return f"Nothing in it is {side} {amount} for one piece."
    return (f"{side.capitalize()} {amount} for one piece {'is' if len(right) == 1 else 'are'}: "
            f"{', '.join(right)}.")


def _dollars(cents: int) -> str:
    return f"${cents / 100:.2f}".removesuffix(".00")


def _asks_about_cart(visitor: str, limit: int | None) -> bool:
    """Whether the message is a plain question about the whole cart. One with an amount is about
    the items on one side of it: only "the only one" under or over that `limit` is said of all."""
    amounts = {number.replace(",", ".").removesuffix(".00") for number in _NUMBER.findall(visitor)}
    rest = _NUMBER.sub(" ", _PLAIN.sub(" ", visitor))
    return (not re.search(r"\w", rest) and bool(_ASKED.search(visitor))
            and bool(re.search(rf"\b{_CART}", visitor, re.IGNORECASE))
            and amounts <= ({_dollars(limit)[1:]} if limit is not None else set()))


def _is_of_a_line(said: Read, cart: Sequence[Line], limit: int | None) -> bool:
    """Whether the sentence gives the price of all pieces of a line."""
    lines = {quantity * cents for _, quantity, cents in cart if quantity > 1}
    return any(cents in lines and cents != limit for cents in said.amounts.values())


def _compared(said: Read, text: str, before: Read | None, cart: Sequence[Line], start: int,
              end: int) -> str | None:
    """The one product of the cart that the comparison at `start` to `end` is said of."""
    clauses = [0, *(m.end() for m in _CLAUSE_END.finditer(text, 0, start))]
    first = clauses[-1]
    # ", and of the wearables, the band is": but in "the band, with 2 units, is" the verb follows.
    part = first
    if text[:first].endswith(",") and not _IS_NEXT.match(text, first):
        part = text.rfind(",", 0, first - 1) + 1
    if _NOT_SAID.search(text, first, start) or any(
            (m := _AMONG.match(text, at, start)) and not _AMONG_ALL.match(f" {m.group()}")
            for at in clauses if not at or at >= part):
        return None
    if verb := _IS_NEXT.match(text, end):
        first, last = verb.end(), len(text)
        if stop := _CLAUSE_END.search(text, first):
            last = stop.start()
        following = min((s for s, _, _ in said.products if s >= last), default=last)
        if _NOT_SAID.search(text, first, last) or (
                _AND_ANOTHER.fullmatch(text, last, following)):
            return None
    elif (verb := _IS_BEFORE.search(text, max(first, start - 40), start)) and (
            _ENDS.match(text, end)):
        last = verb.start()
    else:
        return None
    if verb.re is _IS_NEXT:
        product = min((s for s, _, _ in said.products if s >= first), default=None)
        if product is not None and (
                product >= last or not _TO_PRODUCT.fullmatch(text, first, product)):
            return None
    named = _products(said, first, last)
    if not named and set(re.findall(r"\w+", text[first:last].casefold())) <= _IT:
        named = _products(said, 0, first) or (
            _products(before, 0, len(before.text)) if before else [])
    in_cart = {name for name, quantity, _ in cart if quantity == 1 or not verb["plural"]}
    found = {frozenset(in_cart if can is None else can & in_cart) for can in named}
    [only] = found if len(found) == 1 else [None]
    return min(only) if only and len(only) == 1 else None


def _products(read: Read, start: int, end: int) -> list[Set[str] | None]:
    return [_ALSO_CALLED.get(read.text[s:e].casefold()) if can is None else can
            for s, e, can in read.products if start <= s < end]
