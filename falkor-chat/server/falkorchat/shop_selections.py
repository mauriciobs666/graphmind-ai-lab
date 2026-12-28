"""Products that the shop's agent says it has or has found, in everyday words instead of their
exact names (pure).

`everyday_products` reads one sentence of the agent's own words, for a turn whose tools returned
a selection of products; `shop_checks` calls it. "We have three options: a mouse, a webcam and a
speaker" is wrong there, because the visitor asked which products the shop has. Design:
`docs/plans/cyber-storefront.md` §3.6 (d); the rule: `docs/plans/cyber-storefront-ml.md` §3.1
("A list").

`listed_product` reads a line of a list that a sentence such as "We sell, among others:" announces,
in any turn. Such a line holds exact names, sections of the shop and facts of the named product;
any other product word, also in the plural, stands where a name belongs. A list of the
specifications of a product, of steps or of rules is none of these.

In a sentence only closed forms are judged: words that announce products, then at least one of
them with an article or a number of one ("a mouse"). So kinds of goods ("we sell mice and
keyboards") pass, and so does a sentence that has an exact name, asks, or speaks of the cart, of an
order or of a change just made. The known limits stand in the design.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

NAME, _SETTLED = "\ue000", "\ue001"     # stand for each character of an exact name, an amount


@dataclass(frozen=True)
class Announced:
    """What the sentences before this one have said about products."""

    counted: bool = False       # how many there are: "Two products are under $210."
    listing: bool = False       # the list they announce follows, line by line
    named: bool = False         # an exact name
    goods: str = ""             # the lines of a list are "products" or "sections" of the shop


@dataclass(frozen=True)
class _Words:
    """The closed word lists of one language, as patterns."""

    strong: str         # the shop has or was found to have, followed by what
    weak: str           # there is, or a choice; can be about anything, so two products are needed
    these: str          # "these are", with the products as what is said of them
    our: str            # "our", after `these` and before a category
    adverbs: str
    before: str         # a word before `strong` or `weak` that denies it
    place: str          # begins "in that range", "for your desk"
    numbers: str        # from one up; the position is the number
    many: str
    option: str         # nouns for products of the shop, never of a cart
    product: str        # nouns that need more to be about the shop: "product"
    thing: str          # nouns that need words such as `strong`: "item"
    yours: str          # "you have 2 products" is the cart
    are: str            # the noun is the subject: "2 products are under $210"
    only: str           # "the only"
    be: str             # "are", after "our bestsellers" or "the options in that range"
    single: str         # "is", after "the only product in that range"
    top: str            # "our bestsellers", a noun by itself
    more: str           # a comparison between the noun and its verb
    article: str
    some: str           # an article that says one thing only before a pair: "unos auriculares"
    ordinal: str        # "the first is a", also "one is a"
    comma: str          # between two products
    stop: str           # ends a description before its product word
    verb: str           # after the product word: a statement about it, not an item of a list
    about: str          # words for a list of anything but products
    sections: str       # the list is of the shop's sections, in any words
    shop: str           # "our shop", "you will find": what follows is what the shop has
    other: str          # the sentence is about a cart, an order or a change just made
    open: str           # the visitor asks what there is


_WORDS = {
    "en": _Words(
        strong=r"(?:we|i)(?:'ve| have) got|(?:we|i) (?:{adv})*"
               "(?:have|carry|sell|stock|offer|found)",
        weak=r"there(?:'s| is| are)|you(?: can|'ll)? (?:choose|pick|find)(?: between| from)?",
        these="(?:these|those|they) are",
        our="our|the",
        adverbs="also|only|just|currently|do|still|now|even",
        before="if|that|not|never",
        place="in|under|over|below|above|between|for|within|around|near|at|from|up to",
        numbers="one two three four five six seven eight nine ten",
        many="several|some|a few|a couple of|these|those|your|the|our",
        option="options?|choices?|alternatives?|ideas?|suggestions?|picks?|matches",
        product="products?|models?",
        thing="things?|items?",
        yours="you(?:'ve got| have)",
        are="are|is|in|under|over|between|for|within|that|fit|match|fall|cost|near|around",
        only="the only",
        be="are|include",
        single="is",
        top=r"(?:our|the|current) (?:\w+ )?(?:best-?\s?sellers|new products|new arrivals)",
        more="most|least|cheapest|best|with",
        article="an?|one|1|the",
        some=r"(?!)",
        ordinal=r"(?:the (?:first|second|third|fourth|fifth|other|last)|one|another)"
                r"(?: (?:one|product|option))? is an? ",
        comma="and|or",
        stop="for with that which to in on at of from by under over is are has have and or but who"
             " if as than more less cheaper better worse per your my not no it",
        verb="is are has have was costs cost comes works weighs lasts can will would lets",
        about=r"specifications?|specs|features?|details|steps?|rules|policy|policies|benefits"
              r"|reasons|differences|comes with|includes",
        sections="categor(?:y|ies)|sections?|departments?",
        shop="shop|store|catalog(?:ue)?|you(?: will|'ll)? find|we (?:have|sell|carry|offer)|found",
        other="cart|basket|order|ordered|added|removed|took|changed|replaced",
        open=r"what|whats|what's|which|anything|something|show|any|ideas?|got"),
    "pt-BR": _Words(
        strong=r"temos|a gente tem|encontrei|achei|separei|vendemos|oferecemos|trabalhamos com",
        weak=r"h[áa]|existem?|(?:pode |para )?escolher entre|encontra",
        these="(?:ess[ea]s |est[ea]s |el[ea]s )?são",
        our="(?:[oa]s )?noss[oa]s|[oa]s",
        adverbs="também|só|somente|apenas|hoje|atualmente|ainda|agora|aqui|sim",
        before="não|nem|nunca|se|que",
        place="em|até|entre|por|para|pra|pro|de|dentro|abaixo|acima|ness[ae]s?|nest[ae]s?|n[ao]s?"
              "|perto",
        numbers="uma? d(?:oi|ua)s três quatro cinco seis sete oito nove dez",
        many="várias|vários|alguns|algumas|as|os|suas|seus|nossas|nossos|estas|estes|essas|esses",
        option="opç(?:ão|ões)|alternativas?|ideias?|sugest(?:ão|ões)|escolhas?",
        product="produtos?|modelos?",
        thing="coisas?|itens|item|artigos?",
        yours="(?:você|vc) tem",
        are="são|é|em|até|entre|por|para|pra|abaixo|acima|ness[ae]|nest[ae]|n[ao]|que|servem|custam"
            "|ficam|cabem|perto",
        only="[oa] únic[oa]",
        be="são|incluem",
        single="é",
        top="(?:os|nossos|os nossos) (?:produtos )?(?:mais vendidos|campeões de venda|novos)"
            "|as novidades",
        more="mais|menos|melhor(?:es)?|com",
        article="uma?|1|[oa]s?",
        some="uns|umas",
        ordinal=r"(?:[oa] (?:primeir[oa]|segund[oa]|terceir[oa]|quart[oa]|quint[oa]|outr[oa]"
                r"|últim[oa])|uma?)(?: (?:produto|opção))? é uma? ",
        comma="e|ou",
        stop="para pra pro com que de do da dos das em no na nos nas por até sem é são tem têm e ou"
             " mas se mais menos melhor pior seu sua meu minha não ele ela",
        verb="é são tem têm custa custam vem dura duram funciona funcionam serve pesa sai fica pode"
             " deixa",
        about="especificaç(?:ão|ões)|características?|recursos|detalhes|passos?|regras?|política"
              "|vantagens|motivos|diferenças|vem com|inclui",
        sections="categorias?|seç(?:ão|ões)|departamentos?",
        shop="loja|catálogo|encontra|encontrei|achei|temos|vendemos|oferecemos",
        other=r"carrinho|sacola|pedido|compra|adicionei|coloquei|incluí|pus|removi|tirei|troquei",
        open="o que|oq|q|qual|quais|algo|alguma coisa|mostr[ae]|ideias?|tem"),
    "es": _Words(
        strong=r"tenemos|encontré|hallé|vendemos|ofrecemos|manejamos|contamos con",
        weak=r"hay|existen?|(?:puedes |para )?elegir entre|encuentras",
        these="(?:est[oa]s |es[oa]s |ell[oa]s )?son",
        our="nuestr[oa]s|l[oa]s",
        adverbs="también|solo|sólo|solamente|actualmente|ahora|aquí|además",
        before="no|ni|nunca|tampoco|si|que",
        place="en|hasta|entre|por|para|de|dentro|debajo|cerca",
        numbers="un[ao]? dos tres cuatro cinco seis siete ocho nueve diez",
        many="varias|varios|algunos|algunas|unas|unos|las|los|tus|nuestras|nuestros|estas|estos"
             "|esas|esos",
        option="opci(?:ón|ones)|alternativas?|ideas?|sugerencias?",
        product="productos?|modelos?",
        thing="cosas?|artículos?",
        yours="tienes?",
        are="son|es|en|hasta|entre|por|para|de|que|sirven|cuestan|quedan|cerca|te",
        only="(?:el|la) únic[oa]",
        be="son|incluyen",
        single="es",
        top="(?:los|nuestros) (?:productos )?(?:más vendidos|nuevos)|las novedades",
        more="más|menos|mejor(?:es)?|con",
        article="una?|1|el|l[oa]s?",
        some="unos|unas",
        ordinal=r"(?:(?:el|la) (?:primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|otr[oa]"
                r"|últim[oa])|un[oa]?)(?: (?:producto|opción))? (?:es una?|son un[oa]s) ",
        comma="y|e|o|u",
        stop="para con que de del en por hasta sin es son tiene tienen y e o u pero si más menos"
             " mejor peor tu su mi no él ella",
        verb="es son tiene tienen cuesta cuestan viene vienen dura duran funciona funcionan sirve"
             " pesa sale queda está puede deja",
        about="especificaci(?:ón|ones)|características?|detalles|pasos?|reglas?|política|ventajas"
              "|motivos|diferencias|viene con|incluye",
        sections="categorías?|secci(?:ón|ones)|departamentos?",
        shop="tienda|catálogo|encuentras|encontrarás|encontré|hallé|tenemos|vendemos|ofrecemos"
             "|manejamos",
        other=r"carrito|pedido|orden|compra|agregué|añadí|puse|quité|saqué|cambié",
        open="qué|que|q|cuál|cuáles|cual|cuales|algo|muéstrame|muestra|ideas?"),
}
# Words in the plural for one thing.
_PAIRS = frozenset("headphones earphones earbuds fones auriculares audífonos cascos".split())
_PAIR_OF = frozenset("pair par set kit".split())
_WORD = re.compile(r"\w+(?:[-'’.]\w+)*")
_AFTER_COLON = r"\s*:\s*"
_AFTER_COMMA = r"\s*(?:[,(—–]|\s-\s)\s*"


class _Reader:
    """The patterns of one language."""

    def __init__(self, words: _Words):
        def rx(pattern: str) -> re.Pattern[str]:
            return re.compile(pattern, re.IGNORECASE)

        numbers = words.numbers.split()
        number = rf"\d{{1,2}}|{'|'.join(numbers)}"
        adverbs = rf"(?:(?:{words.adverbs}) )*"
        strong = words.strong.replace("{adv}", rf"(?:{words.adverbs}) ")
        denied = "".join(rf"(?<!\b{w} )" for w in words.before.split("|"))
        # "…, in that range," between the verb and what there is.
        place = rf"(?:,? ?(?:{words.place})\b(?: [^\s,:;]+){{1,6}}?,? )?"
        self.numbers = [rx(n) for n in numbers]
        article = rf"(?:(?P<some>{words.some})|{words.article}) "
        self.direct = [(rx(rf"\b{denied}(?:{verb}) {adverbs}{place}(?={article})"), is_strong)
                       for verb, is_strong in ((strong, True), (words.weak, False))]
        nouns = rf"{words.option}|{words.product}|{words.thing}"
        count = rf"(?:(?P<count>{number})|{words.many}) (?:[\w-]+ ){{0,2}}?"
        says = rf"(?:{strong}|{words.weak})"
        counted = rf"{count}(?:(?P<option>{words.option})|(?P<product>{words.product})" \
                  rf"|{words.thing})\b"
        self.counted = rx(rf"(?:\b{denied}(?P<says>(?P<strong>{strong})|{words.weak}) "
                          rf"{adverbs}{place}"
                          rf"|\b(?P<yours>{words.yours}) {adverbs})?\b{counted}"
                          rf"(?P<are> (?:[\w-]+ )?(?:{words.are})\b)?")
        # "We have what you need: …"; "there are" only with a number of products, of a category or
        # in a place, "these are" also with "our" and a category.
        self.announces = rx(
            rf"\b{denied}(?:(?P<strong>{strong})\b[^:;]{{0,80}}?"
            rf"|(?:{words.weak}|{words.these}) (?:{number}|{words.our})"
            rf"(?P<noun>(?: \w+){{0,3}}?)(?: (?:{words.place})\b[^:;]{{0,60}}?)?){_AFTER_COLON}")
        self.these = rx(rf"(?:^|[,;] )\W*(?:{words.these}) ")
        self.number_alone = rx(rf"\b{denied}{says} {adverbs}(?:{number}) (?:{words.place})\b")
        self.to_list = rx(rf"[^:;]{{0,80}}?(?:(?P<colon>{_AFTER_COLON})|{_AFTER_COMMA})")
        self.subject = rx(
            rf"\b(?:(?:{words.top})|(?:{words.many}) (?:{nouns})(?P<rest>[^,:;]{{0,60}}?)) "
            rf"(?:{words.be}) ")
        self.only = rx(rf"\b{words.only} (?:{nouns}) (?:{words.place})\b(?P<rest>[^,:;]{{0,60}}?) "
                       rf"(?:{words.single}) ")
        self.more = rx(rf"\b(?:{words.more})\b")
        self.ordinal = rx(rf"(?:^|[,;] ?|\b(?:{words.comma}) )(?:{words.ordinal})")
        self.article = rx(article)
        self.next = rx(rf"\s*[,;]\s*(?:(?:{words.comma}) )?|\s+(?:{words.comma}) ")
        self.stop = frozenset(words.stop.split())
        self.verb = frozenset(words.verb.split())
        self.other = rx(rf"\b(?:{words.other})\b")
        self.open = rx(rf"\b(?:{words.open})\b")
        self.about = rx(rf"\b(?:{words.about})\b")
        self.sections = rx(rf"\b(?:{words.sections})\b")
        self.shop = rx(rf"\b(?:{words.shop}|{words.option}|{words.product})\b")


_READERS = {language: _Reader(words) for language, words in _WORDS.items()}


@dataclass(frozen=True)
class _Item:
    kind: str       # "one": with an article; "bare": without; "pair"; "kind": "mice"
    end: int


def _item_at(text: str, start: int, reader: _Reader, is_product: Callable[[str], bool]
             ) -> _Item | None:
    """The product in everyday words that begins at `start`: "a pair of over-ear headphones"."""
    article = reader.article.match(text, start)
    at = article.end() if article else start
    found, pair_of = None, False
    for word in _WORD.finditer(text, at):
        fold = word.group().casefold()
        if text[at:word.start()].strip():
            break
        if found is not None and not is_product(fold):
            if fold in reader.verb:
                return None
            break
        if is_product(fold):
            found = word
        elif fold in ("of", "de") and pair_of:
            pass
        elif fold in reader.stop:
            break
        pair_of, at = fold in _PAIR_OF, word.end()
    if found is None:
        return None
    word = found.group().casefold()
    if article and (not article["some"] or word in _PAIRS):
        return _Item("one", found.end())
    if word in _PAIRS:
        return _Item("pair", found.end())
    return _Item("kind" if word.endswith("s") or word == "mice" else "bare", found.end())


def _items(text: str, start: int, reader: _Reader, is_product: Callable[[str], bool]
           ) -> list[_Item | None]:
    """What the list that begins at `start` has, `None` for anything but a product."""
    starts = [start] + [m.end() for m in reader.next.finditer(text, start)]
    return [_item_at(text, at, reader, is_product) for at in starts]


def _span(start: int, items: list[_Item | None]) -> tuple[int, int]:
    return start, max(item.end for item in items if item)


def _is_elsewhere(text: str, reader: _Reader) -> bool:
    return NAME in text or text.rstrip().endswith("?") or bool(reader.other.search(text))


def _announcements(text: str, reader: _Reader, of_cart: bool,
                   is_category: Callable[[str], object]) -> list[re.Match[str]]:
    """Where a colon follows "we have …", "there are four peripherals" or "these are our …"."""
    return [m for m in reader.announces.finditer(text)
            if (m["strong"] or not of_cart) and (not m["noun"] or is_category(m["noun"].strip()))]


def _counts(text: str, reader: _Reader, of_cart: bool) -> list[re.Match[str]]:
    """Where the sentence says how many products there are, or that there are options."""
    out = []
    for m in reader.counted.finditer(text):
        about_shop = m["says"] or (m["product"] and not m["yours"])
        if m["option"] or m["strong"] or (about_shop and not of_cart):
            out.append(m)
    return out


def everyday_products(text: str, language: str, is_product: Callable[[str], bool],
                      is_category: Callable[[str], object], *,
                      visitor: str = "", is_item: bool = False, of_cart: bool = False,
                      before: Announced = Announced()) -> tuple[int, int] | None:
    """The span in which `text`, a sentence with masked names, says in everyday words which
    products the shop has. `is_item`: it is a line of a list. `of_cart`: the words before are
    about the cart."""
    reader = _READERS[language]
    if _is_elsewhere(text, reader):
        return None

    def items(start: int) -> list[_Item | None]:
        return _items(text, start, reader, is_product)

    if is_item:
        first = _item_at(text, 0, reader, is_product) if before.listing else None
        return (0, first.end) if first and first.kind == "one" else None

    # "We have three options: a mouse, …"
    for m in _counts(text, reader, of_cart):
        listed = reader.to_list.match(text, m.end())
        if listed is None or not (listed["colon"] or m["says"] or m["are"]):
            continue
        found = items(listed.end())
        kinds = [item.kind if item else "" for item in found]
        if kinds[0] in ("one", "pair") and "one" in kinds:
            return _span(listed.end(), found)
        # "Four products: mouse, keyboard, mouse pad and webcam": as many words as products.
        if m["count"] and set(kinds) <= {"one", "bare", "pair"} and (
                len(kinds) == _number(m["count"], reader)):
            return _span(listed.end(), found)

    # "We have four peripherals: a mouse, …", "These are a speaker and a pair of headphones"
    these = () if of_cart else reader.these.finditer(text)
    for m in (*_announcements(text, reader, of_cart, is_category), *these):
        found = items(m.end())
        kinds = [item.kind for item in found if item and item.kind != "kind"]
        if found[0] and found[0].kind in ("one", "pair") and "one" in kinds and len(kinds) > 1:
            return _span(m.end(), found)

    # "We have a mouse and a webcam"; one product only as the answer to "What do you have?".
    # "There is a stand and a screen" can be parts, if the visitor asked about a product.
    names_one = any(is_product(w.casefold()) for w in _WORD.findall(visitor))
    asked = bool(reader.open.search(visitor)) and not names_one
    for pattern, is_strong in reader.direct:
        for m in pattern.finditer(text):
            if not is_strong and (of_cart or names_one):
                continue
            found = items(m.end())
            if found[0] and found[0].kind == "one" and (
                    sum(bool(i) and i.kind in ("one", "pair") for i in found) > 1
                    or (is_strong and asked)):
                return _span(m.end(), found)

    # "Our bestsellers are the headphones and the smartwatch"
    for pattern, least in ((reader.subject, 2), (reader.only, 1)):
        for m in pattern.finditer(text):
            if of_cart or (m["rest"] and reader.more.search(m["rest"])):
                continue
            found = items(m.end())
            if found[0] and found[0].kind == "one" and sum(map(bool, found)) >= least:
                return _span(m.end(), found)

    # "Two products are under $210. The first is a speaker …"
    if before.counted and not before.named:
        for m in reader.ordinal.finditer(text):
            start = text.rindex(" ", 0, m.end() - 1) + 1
            item = _item_at(text, start, reader, is_product)
            if item:
                return start, item.end
    return None


_HEAD_ENDS = re.compile(r"\s*:\s*|\s+[–—-]\s+|\s*(?=\()")
_ASIDE = re.compile(r"\([^()]*\)")
_HOW_MANY = re.compile(r"\s*\d{1,3}\s*(?:[×x]\s*)?")
_NAME_AND_PRICE = re.compile(rf"{NAME}*(?:\s*:?\s*{_SETTLED}+)?")
_ENTRY_END = re.compile(r"\s*(?:[,;:()]|\s[–—-]\s|[.]?\s*$)")


def listed_product(text: str, language: str, is_product: Callable[[str], bool],
                   is_section: Callable[[str], object], means: Callable[[int, int], bool],
                   goods: str) -> tuple[int, int] | None:
    """Where a line of a list of the shop's products (`goods`) says one in other words than its
    name. `is_section`: the words are one of the shop's sections. `means`: the words between two
    places are said of a product that the line names."""
    reader = _READERS[language]
    head = _HEAD_ENDS.search(text)
    first = text[:head.start()] if head else text.rstrip(" .;,")
    if not goods or NAME in first:
        return _beside_name(text, 0, reader, is_product, means) if goods else None
    if head and NAME in text[head.end():]:
        return _beside_name(text, text.index(NAME), reader, is_product, means)
    lead = _HOW_MANY.match(text)
    begin = lead.end() if lead else 0
    is_heading = any(is_section(part.strip()) for part in re.split(
        r",|&|/|\b(?:and|y|e)\b", first)) or (goods == "sections" and not _is_one(
            text, begin, reader, is_product))
    if not is_heading:
        return _entry(text, begin, reader, is_product)
    if head is None:
        return None
    # What the section holds; its name in other words may stand in brackets.
    start = head.end() + (text[head.end():head.end() + 1] == "(")
    if is_section(text[start:].split(")")[0].strip()):
        return None
    for at in (start, *(m.end() for m in reader.next.finditer(text, start))):
        if found := _entry(text, at, reader, is_product):
            return found
    return None


def _is_one(text: str, start: int, reader: _Reader, is_product: Callable[[str], bool]) -> bool:
    item = _item_at(text, start, reader, is_product)
    return item is not None and item.kind != "kind"


def _entry(text: str, start: int, reader: _Reader, is_product: Callable[[str], bool]
           ) -> tuple[int, int] | None:
    item = _item_at(text, start, reader, is_product)
    if item is None:
        return None
    end = _ENTRY_END.search(text, item.end)
    joined = reader.next.search(text, item.end)
    return start, min([m.start() for m in (end, joined) if m], default=len(text))


def _beside_name(text: str, start: int, reader: _Reader, is_product: Callable[[str], bool],
                 means: Callable[[int, int], bool]) -> tuple[int, int] | None:
    """The product in a chain that begins with an exact name: "Wireless Mouse Pro, keyboard and
    webcam". What describes a named product is no item of its own."""
    text = _ASIDE.sub(lambda m: " " * len(m.group()), text)
    at = start
    while True:
        at = _NAME_AND_PRICE.match(text, at).end()
        joined = reader.next.match(text, at)
        if not joined:
            return None
        at = joined.end()
        if text.startswith(NAME, at):
            continue
        found = _entry(text, at, reader, is_product)
        if not found:
            return None
        if not means(*found):
            return found
        at = found[1]


def _goods(text: str, reader: _Reader, of_cart: bool, before: str,
           is_section: Callable[[str], object]) -> str:
    """What the list is of that follows `text`."""
    plain = text.strip(" *_")
    if not plain.endswith(":"):
        return before if is_section(plain) else ""
    if is_section(plain[:-1]):
        return before or "products"
    if of_cart or NAME in text or reader.other.search(text) or reader.about.search(text):
        return ""
    if reader.sections.search(text):
        return "sections"
    return "products" if reader.shop.search(text) else ""


def _number(text: str, reader: _Reader) -> int:
    if text.isdigit():
        return int(text)
    return next(n for n, word in enumerate(reader.numbers, 1) if word.fullmatch(text))


def announced_after(text: str, language: str, before: Announced,
                    is_category: Callable[[str], object], *, is_item: bool = False,
                    of_cart: bool = False) -> Announced:
    """What the sentence after `text` can go on with."""
    reader = _READERS[language]
    named = before.named or NAME in text
    if is_item:
        return Announced(before.counted, before.listing, named, before.goods)
    goods = _goods(text, reader, of_cart, before.goods, is_category)
    if reader.other.search(text):
        return Announced(before.counted, False, named, goods)
    counts = bool(_counts(text, reader, of_cart) or reader.number_alone.search(text)
                  or _announcements(text, reader, of_cart, is_category))
    return Announced(before.counted or counts, counts, named, goods)
