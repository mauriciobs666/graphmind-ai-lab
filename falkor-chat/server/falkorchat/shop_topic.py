"""Does a sentence of the shop's agent speak of the visitor's cart, order or address, or of a
change to one of them? The shop alone writes about those (`docs/plans/cyber-storefront.md`
§3.6 d2), so the agent's words end before the first such sentence (`before_the_cart`).

Pure. One table of words for all languages, because the agent answers in the visitor's language
whatever the shop is set to. It reads what a sentence is about, never whether it is true, and it
knows usual phrasings only ("Both mice are gone." passes): the tools the agent called decide
first, in `shop_turn`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

_MARKS = re.compile(r"[*_`~]+")


def unaccented(text: str) -> str:
    """Lower case without accents."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _plain(text: str) -> str:
    return unaccented(_MARKS.sub("", text)).replace("\u2019", "'")


def _any(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(patterns))


# ── the shop's rules, which are about no visitor's cart ──────────────────────

# Shipping: said of orders in general, or of the limit.
_SHIPPING_RULE = _any(
    r"\b(?:orders|purchases) "
    r"(?:of|over|above|under|below|from|that|with|total?l?ing|at)\b",
    r"\b(?:per|any|each|every|an) order\b|\bpor (?:pedido|compra)\b|\bcada pedido\b",
    r"\$ ?150 (?:or more|and (?:up|over)|o mas|ou mais)\b"
    r"|\b(?:desde|a partir de|from|under|below|abaixo de|debajo de)(?: los)? \$ ?150\b",
    r"\b(?:pedidos|compras|ordenes) (?:de|desde|por|acima|a partir|abaixo|com|con|que|menores"
    r"|maiores|mayores|inferiores|superiores|iguais|iguales)\b")
# Returns and warranty, also with "your order": what may be done, or the words with the period …
_MAY_RETURN = _any(
    r"\b(?:can|may|could|able to)(?:n't|not| not)? (?:(?:also|still|always|only|it|them|be) )*"
    r"(?:return(?:ed)?|send(?:s)? (?:it |them |your \w+ )?back|sent back)\b",
    r"\b(?:pode[mr]?|podera|consegue|possivel) (?:(?:ser|tambem|ainda|so) )*(?:devolv\w+)\b",
    r"\b(?:puedes?|pueden|podras?|posible) (?:(?:ser|tambien|todavia|solo) )*"
    r"(?:devolver\w*|devuelt\w+)\b")
_RETURN_OR_WARRANTY = _any(
    r"\breturn(?:s|ed|able)?\b|\bdevol\w+\b|\bdevuelt\w+\b|\bwarrant\w+\b|\bguarantee\w*\b"
    r"|\bgarant\w+\b")
_PERIOD = _any(
    r"\b(?:7|seven|sete|siete)[ -](?:days?|dias?)\b",
    r"\b(?:2|two|dois|dos)[ -](?:years?|anos?)\b")
# … and nothing beside: no amount, no cart or address, nothing that happened, no other number.
_NO_RULE = _any(
    r"\$|\b(?:cart|basket|address|carrinho|sacola|carrito|cesta|enderecos?|direccion)\b",
    r"\b(?:was|were|has been|have been|already|foi|foram|ja|fue|fueron|ya)\b"
    r"(?! deliver| entreg)",
    r"\b(?!(?:7|2)\b)\d+\b")

# ── what a sentence can say of the visitor's ─────────────────────────────────

_THING = _any(
    r"\b(?:cart|basket|checkout|check(?:ing)? out|receipt|sub-?total|grand total)\b",
    r"\b(?:carrinho|sacola|cesta|carrito|recibo)\b",
    r"\b(?:your|delivery|shipping|this|the|an|new) address\b|\benderecos?\b"
    r"|\bdireccion(?:es)?\b",
    r"\b(?:order|ordered|ordering|you bought|(?:your|this|the) purchases?)\b",
    r"\b(?:pedido|pediu|pediste|pidio|pedir|comprou|compraste|encomenda|orden)\b",
    r"\b(?:sua|esta|essa|a sua|tu|su) compra\b")
_TOTAL = _any(
    r"\b(?:the|your|new|a|o|seu|novo|el|tu|su|nuevo) total\b"
    r"|\btotal (?:is|e|es|fica|comes|now|agora|ahora|with|com|con)\b|\bin total\b",
    r"\$ ?[\d.,]+ (?:more|short|away|left|a mais|mais|mas)\b|\bfalta[mn]?\b")
_SHIPPING = re.compile(r"\b(?:shipping|ships?|frete|envio)\b")
_OWN = re.compile(
    r"\b(?:your|yours|you're|seu|sua|tu|su|tuyo|this|este|esta|esse|essa|now|agora|ahora|it"
    r"|it's|its|that's|ele|ela|current\w*|atual\w*|actual\w*|still|continua|segue|sigue)\b")

_MAKE = (r"add|remove|take|place|save|update|change|clear|empty|put|delete|swap|replace|reduce"
         r"|increase|cancel|submit|finali[sz]e|complete")
_MADE = (r"added|removed|taken|took|placed|saved|updated|changed|cleared|emptied|put|deleted"
         r"|swapped|replaced|reduced|increased|cancell?ed|confirmed|ordered")
_CHANGE = _any(
    r"\bi(?:'ve|'ll|'d| have| will| can| could| would|'m| am)?"
    r"(?: (?:just|already|now|also|not|n't|only|happy to|glad to|go ahead and|have))*"
    rf" (?:{_MAKE}|{_MADE}|adding|removing|placing|saving)\b",
    rf"\b(?:me|us) to (?:{_MAKE})\b|\b(?:shall|should|may|can) (?:i|we) (?:{_MAKE})\b"
    rf"|\b(?:been|is now|are now|was|were|got) (?:{_MADE})\b|\blike to (?:{_MAKE})\b",
    r"\b(?:adicionei|acrescentei|coloquei|inclui|removi|tirei|retirei|esvaziei|salvei|guardei"
    r"|atualizei|alterei|troquei|mudei|cancelei|registrei|finalizei|confirmei|reduzi"
    r"|aumentei)\b",
    r"\b(?:que eu|posso|quer|deseja|gostaria de|devo) (?:ja |tambem )?"
    r"(?:adicion|acrescent|coloqu|coloc|inclu|remov|tir|retir|salv|guard|atualiz|alter|troc|mud"
    r"|cancel|finaliz|fech)\w*",
    r"\b(?:foi|foram|esta|estao|sido) (?:adicionad|removid|salv|guardad|atualizad|cancelad"
    r"|registrad|feit|finalizad|confirmad|colocad)\w*",
    r"\b(?:(?:lo|la|los|las|ya) quite"      # and not the English word
    r"|quite (?=\d|(?:el|la|los|las|un|una|uno|tu|tus|su|sus|es[eao]s?|est[eao]s?|todos?|dos"
    r"|tres|ambos)\b)"
    r"|agregue|anadi|saque|elimine|retire|vacie|guarde|actualice|cambie|cancele"
    r"|registre|puse|confirme|finalice|reduje|aumente)\b",
    r"\bhe (?:agregado|anadido|quitado|sacado|eliminado|retirado|vaciado|guardado|actualizado"
    r"|cambiado|puesto|registrado|cancelado|reducido)\b",
    r"\b(?:que|puedo|quieres|quiere|deseas|desea|gustaria|debo) (?:yo |lo |la |los |las |te |que )*"
    r"(?:agreg|anad|quit|sac|elimin|retir|vaci|guard|actualic|actualiz|cambi|cancel|pon|finali)\w*",
    r"\b(?:fue|fueron|esta|estan|queda|quedo|sido) (?:agregad|anadid|quitad|eliminad|guardad"
    r"|actualizad|cancelad|registrad|realizad|confirmad)\w*")

_NUMBER = (r"(?:\d+|an?|one|two|three|four|five|both|only|just|no|nothing|all|uma?s?|dois|duas"
           r"|tres|quatro|cinco|ambos|apenas|so|nenhum\w*|nada|un[ao]?|dos|cuatro|solo"
           r"|ningun\w*)")
# "You have 7 days", "you have two options" count nothing the visitor holds.
_NO_ITEMS = (r"(?! (?:\w+ )?(?:days?|weeks?|months?|years?|dias?|semanas?|mes(?:es)?|anos?"
             r"|options?|choices?|questions?|opc\w+|perguntas?|preguntas?|duvidas?|dudas?)\b)")
_HAS = _any(
    rf"(?<!if )\byou(?:'ve| have)(?: got)? {_NUMBER}\b{_NO_ITEMS}",
    rf"\byou (?:now|currently|already|still|only|just) have {_NUMBER}\b{_NO_ITEMS}"
    r"|\byou have (?:now|only|just|already) ",
    r"(?<!se )\b(?:voce|vc)(?: (?:agora|ja|ainda|so|apenas|tambem))* (?:tem|esta com|ficou com)"
    rf"(?: (?:agora|so|apenas))* {_NUMBER}\b{_NO_ITEMS}"
    r"|\b(?:agora|ainda) (?:tem|ha|sao|restam?|ficam?)\b",
    r"(?<!si )\b(?:tienes|tiene usted|te quedan?)(?: (?:ahora|solo|ya))*"
    rf" {_NUMBER}\b{_NO_ITEMS}"
    r"|\b(?:ahora|ya|aun|todavia) (?:tienes|hay|te quedan?|quedan?)\b",
    r"\b(?:one|1|two|2) of each\b|\b(?:uma?|1|uno|una) de cada\b")


def speaks(sentence: str) -> frozenset[str]:
    """Why `sentence` counts as speaking of the visitor's cart, order or address: `thing` (it
    names one), `total`, `ship`, `change` (one made or offered), `has`. Empty if it does not."""
    text = _plain(sentence)
    found = {
        "thing": _THING.search(_SHIPPING_RULE.sub(" ", text)),
        "total": _TOTAL.search(text),
        "ship": _SHIPPING.search(text) and (
            not _SHIPPING_RULE.search(text) or _OWN.search(text)),
        "change": _CHANGE.search(text),
        "has": _HAS.search(text),
    }
    reasons = frozenset(reason for reason, match in found.items() if match)
    return frozenset() if reasons == {"thing"} and _is_rule_on_returns(text) else reasons


def _is_rule_on_returns(text: str) -> bool:
    says_it = _MAY_RETURN.search(text) or (
        _RETURN_OR_WARRANTY.search(text) and _PERIOD.search(text))
    return bool(says_it) and not _NO_RULE.search(text)


# ── what a cut leaves behind ─────────────────────────────────────────────────

# A sentence that only says yes, no or nothing: the short answers to "is it …?", "do I have …?",
# "how much more …?" and "how many …?".
_MERE_ANSWER = re.compile(
    r"[\W_]*(?:(?:yes|yeah|yep|sure|no|nope|of course|absolutely|exactly|correct|definitely"
    r"|that['’]?s (?:right|correct)|you bet|no problem|not (?:yet|at all)"
    r"|(?:it|they|you) (?:is|are|does|do|has|have)(?: not|n['’]t)?"
    r"|(?:nothing|none)(?: at all| more)?|zero"
    r"|sim|claro|isso(?: mesmo)?|exato|exatamente|com certeza|nao|ainda nao"
    r"|(?:voce )?(?:ja )?(?:e|esta|tem)|nada(?: mais)?|nenhum|nenhuma"
    r"|si|por supuesto|exacto|exactamente|correcto|asi es|efectivamente|que si"
    r"|(?:todavia|aun) no|(?:ya )?(?:lo|la|los|las) (?:es|son|esta|estan|tienes)"
    r"|nada mas|ningun[oa]|cero)(?![^\W_])[\W_]*)+")
_COURTESY = re.compile(
    r"[\W_]*(?:(?:sure(?: thing)?|of course|absolutely|certainly|okay|ok|great|perfect|got it"
    r"|alright|all right|done|no problem|thanks|thank you|my pleasure"
    r"|claro(?: que (?:sim|si))?|com certeza|certo|perfeito|otimo|pronto|entendi|obrigad[oa]"
    r"|sem problemas?|por supuesto|desde luego|vale|perfecto|genial|listo|entendido|gracias"
    r"|con gusto|com prazer|hi|hello|ola|oi|hola)(?![^\W_])[\W_]*)+")


def is_mere_answer(sentence: str) -> bool:
    """Whether `sentence` only says yes, no or nothing, so that it means what stands after it."""
    return bool(_MERE_ANSWER.fullmatch(_plain(sentence)))


def before_the_cart(sentences: Sequence[str], *, product_result: bool, declared_product: bool
                    ) -> tuple[int, str | None]:
    """How many of the agent's `sentences` stay, and if none do, what was cut first: a
    `"statement"` or a `"question"`.

    They end before the first one that speaks of the visitor's cart, order or address. The very
    first may name the cart or an order, and no more, if a product tool returned something in
    the turn (`product_result`) and the agent declares its message to be about a product.
    A short answer before a cut statement belongs to it, unless a product tool returned
    something; mere courtesy is never left alone."""
    first = next((n for n, sentence in enumerate(sentences) if (reasons := speaks(sentence))
                  and not (n == 0 and product_result and declared_product
                           and reasons == {"thing"})), None)
    if first is None:
        return len(sentences), None
    asked = sentences[first].rstrip(" *_\"'").endswith("?")
    kept = first
    while not asked and not product_result and kept and is_mere_answer(sentences[kept - 1]):
        kept -= 1
    if all(_COURTESY.fullmatch(_plain(sentence)) for sentence in sentences[:kept]):
        return 0, "question" if asked else "statement"
    return kept, None
