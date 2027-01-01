"""Is the visitor's message a clear no to the shop's question for the order, or a clear yes to its
question whether to add something, and nothing else (`docs/plans/cyber-storefront.md` §3.6)? And
does it want something out of the cart, more of it, or all left in it (§3.2)?

Pure. The whole message must be made of the closed forms below, in English, Portuguese and
Spanish at once: a word of no proves nothing ("No problem, go ahead", "Não, só isso, pode
finalizar", "¿Por qué no?"). What is not known is no refusal: a yes that is held costs an order,
and a no that is missed is left to the agent. So is a yes that is missed. The three about the cart
look for words anywhere in the message: a mistake there costs one question.

A pause counts: "No, confirme" and "Não, finalize" order what "no confirme" and "não finalize"
refuse, and people leave the comma out. Such forms are therefore not listed, except those with
"want" ("não quero finalizar", "no quiero confirmar el pedido"): without the comma they are the
ordinary way to say no.
"""

from __future__ import annotations

import re

from .shop_topic import plain


def _one_of(*forms: str) -> str:
    return rf"(?:{'|'.join(forms)})"


_COURTESY = _one_of(
    "please", "thanks", "thank you", "sorry",
    "por favor", "(?:muito )?obrigad[oa]", "desculp[ea]", "(?:muchas )?gracias", "perdon",
    "disculpa")
_LEAD = _one_of(_COURTESY, "actually", "oh", "um", "well", "na verdade", "en realidad")

_ORDER_EN = "(?:the|this|my) order"
_ORDER_PT = "(?:o|este|esse|meu|o meu) pedido"
_ORDER_ES = "(?:el|este|ese|mi) pedido"
#: What says no by itself. After a plain "no" it needs no pause: "no not yet".
_REFUSAL = _one_of(
    "not (?:just )?yet", "not (?:right )?now", "not for now", "not at the moment", "not today",
    "better not", "(?:i'd |i would )?rather not", "(?:of course|absolutely|definitely) not",
    f"i (?:don't|do not) want (?:it|this|{_ORDER_EN})(?: yet| now)?",
    f"i (?:don't|do not) want to(?: (?:order|buy|place|confirm)(?: it| this| {_ORDER_EN})?)?"
    "(?: yet| now)?",
    f"(?:don't|do not) (?:order|buy|place|confirm|do)(?: it| this| that| {_ORDER_EN})?"
    "(?: yet| now)?",
    "(?:ainda|agora|hoje|por enquanto|por agora|no momento|melhor|claro que) nao",
    "nao por enquanto", "(?:eu )?prefiro nao",
    f"(?:eu )?nao quero(?: (?:mais )?{_ORDER_PT}| isso)?(?: ainda| agora)?",
    f"(?:eu )?nao quero (?:finalizar|fechar|confirmar|fazer|comprar|pedir)(?: isso| {_ORDER_PT})?"
    "(?: ainda| agora)?",
    "(?:todavia|aun|ahora|hoy|por ahora|de momento|por el momento|mejor|claro que) no",
    "no (?:todavia|por ahora|por el momento)", "(?:yo )?prefiero (?:que )?no",
    f"(?:yo )?(?:ya )?no quiero {_ORDER_ES}", "(?:yo )?no quiero", "(?:yo )?(?:ya )?no lo quiero",
    "(?:yo )?no quiero (?:confirmar|finalizar|hacer|comprar|pedir|ordenar)"
    f"(?:lo| {_ORDER_ES})?(?: todavia| aun| ahora)?",
    # only where the same words with a pause are no wish to order
    "no lo (?:confirmes?|finalices?|hagas?|pidas?)(?: todavia| aun| ahora)?",
    f"no (?:confirmes|finalices|hagas)(?: {_ORDER_ES})?(?: todavia| aun| ahora)?")
#: The same, but turned round by a "no" or "don't" right before it: "don't cancel it".
_CANCEL = _one_of(
    f"cancel(?: it| {_ORDER_EN})?", f"cancel[ae](?:r)?(?: {_ORDER_PT}| {_ORDER_ES})?",
    "cancel[ae]lo")
_PLAIN_NO = _one_of("no", "nope", "nah", "nao")
_BY_ITSELF = _one_of(
    rf"{_PLAIN_NO}(?: {_PLAIN_NO}){{0,3}}(?: {_REFUSAL})?", _REFUSAL, _CANCEL, "don't", "do not",
    "no i (?:don't|do not)")
#: What only puts the order off, and may stand beside a no.
_LATER = _one_of(
    "wait", "(?:maybe )?later", "maybe another time", "i (?:don't|do not)",
    "esper[ea]", "(?:talvez )?mais tarde", "depois",
    "(?:quizas? |tal vez )?mas tarde", "luego", "despues")

_NO_PART = re.compile(rf"(?:{_LEAD} )*{_BY_ITSELF}(?: {_COURTESY})*")
_OTHER_PART = re.compile(rf"(?:{_LEAD} )*{_LATER}(?: {_COURTESY})*|{_LEAD}(?: {_LEAD})*")
_PAUSE = re.compile(r"[.,;:!\u2026]+|\s[-\u2013\u2014]+\s")
#: Longer than any such message.
_MAX_LENGTH = 120


_IT = "(?: it| them| that| this| both)?(?: to (?:my|the) cart)?"
_PT_CART = "(?: (?:ao|no) (?:meu )?carrinho)?"
_ES_CART = "(?: (?:a|en) (?:mi|el) carrito| al carrito)?"
_YES = _one_of(
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "of course", "certainly", "absolutely",
    "definitely", f"(?:please )?add(?: it| them| that| this| both){_IT}", f"please add{_IT}",
    "go ahead", "(?:please )?do(?: it| that)?", "exactly(?: that| this)?", "that's right",
    "sim", "claro(?: que (?:sim|si))?", "com certeza", "pode(?: sim)?",
    f"(?:pode )?(?:adicionar|colocar|adicion[ae]|coloque){_PT_CART}",
    "(?:e )?(?:exatamente )?isso(?: mesmo)?", "exatamente", "(?:eu )?quero",
    "si", "por supuesto", "dale", "de acuerdo", "exacto", "(?:exactamente )?eso(?: mismo)?",
    f"(?:agregal|anadel|ponl)[oa]s?{_ES_CART}", f"agregue(?:l[oa]s?)?{_ES_CART}", "hazlo",
    "adelante",
    "(?:si )?l[oa]s? quiero")
_YES_PART = re.compile(rf"(?:{_LEAD} )*{_YES}(?: {_YES})*(?: {_COURTESY})*")
_BOTH = re.compile(r"\b(?:both(?: of them)?|(?:os|as) (?:dois|duas)|(?:los|las) dos|amb[oa]s)\b")
_BESIDE_YES = re.compile(rf"{_LEAD}(?: {_LEAD})*")


#: To take something out of the cart.
_ES_ENDING = "(?:me|te|nos)?(?:l[oa]s?)?"
_TAKE_OUT = (
    r"(?:(?:remov(?:e|ing)|delet(?:e|ing)|drop|get rid of"
    r"|(?:take|taking)\b[^.,;:?!]*?(?<!\bcheck)[ ](?:out|off|away)"
    r"|tir(?:e|a|ar|em)|remov(?:a|er)|retir(?:e|em)|exclu(?:a|i|ir)"
    rf"|(?:quit|sac|elimin|borr|retir)(?:a|ar|en){_ES_ENDING}"
    rf"|(?:elimin|borr|saqu)e{_ES_ENDING}|(?:quit|saqu|elimin|borr|retir)es"
    rf"|quite(?:me|l[oa]s?|(?= (?:el|la|l[oa]s|un[oa]?|es[ea]|est[ea])\b))"
    r")\b(?! (?:\w+ ){0,3}(?:duvidas?|dudas?|fotos?|look)\b))")
_THAT_ONE = (
    r"(?:d?[oa]s?|d?(?:est|ess)[ea]s?|d?eles?|d?elas?|um|uma|el|la|l[oa]s|es[ae]|es[oa]s|una?|uno|dois"
    r"|duas|dos|de (?:um|uma|uno|una|o|a|el|la|l[oa]s|ess?[ae]))\b(?! (?:pedido|orden|compra)\b)")
_NO_LONGER = (
    r"\b(?:no longer (?:want|need)|(?:don't|do not) (?:want|need)\b.*\bany ?more"
    r"|(?:don't|do not) (?:want|need) (?:the|this|that|these|those|my|it|them|one|two|both)\b"
    r"(?! order\b)"
    rf"|nao quero mais|nao (?:quero|preciso) (?:mais )?{_THAT_ONE}"
    rf"|ya no (?:quiero|necesito)|no (?:quiero|necesito) (?:mas )?{_THAT_ONE}"
    r"|(?:one|two|\d+) (?:less|fewer)|(?:um|uma|dois|duas|\d+) a menos"
    r"|(?:un[oa]?|dos|\d+) menos)\b")
_WANTS_OUT = re.compile(rf"\b{_TAKE_OUT}|{_NO_LONGER}")
_TAKES_NONE_OUT = re.compile(
    r"\b(?:don't|do not|no need to|nao(?: precisa| quero)?|no(?: hace falta| quiero)?) "
    rf"(?:(?:me|te|l[oa]s?|se) )?{_TAKE_OUT}")
_MORE = re.compile(
    r"\b(?:add|another|put|(?:one|two|\d+) more|adicion\w+|acrescent\w+|coloc\w+|coloqu\w+"
    r"|mais (?:um|uma|dois|duas|\d+)|agreg\w+|anad\w+|pon(?:me|er|ga)?(?:l[oa]s?)?|otr[oa] mas"
    r"|(?:un[oa]|dos|\d+) mas)\b")

_JUST_YES = re.compile(r"\b(?:all right|tudo (?:bem|certo|ok)|todo (?:bien|correcto|ok))\b")
_TO_ORDER = (
    r"(?:order|place|buy|confirm|check ?out|finaliz\w+|confirm\w+|fech\w+|compr\w+|pedir|pida"
    r"|pide(?:l[oa]s?)?|haz(?:lo)?|haga(?:lo)?|fac?a|faz)")
_KEEP = (
    r"(?:leave|keep|deix[ae]|deixar|mante(?:r|nha|m)|dej[ae]|dejal[oa]s?"
    r"|manten(?:er|l[oa]s?)?)")
_FORGET = r"(?:forget|esquec[ae]|olvid[ae](?:l[oa])?)"
#: One product, not the cart, the order or both products.
_ONE_OF_THEM = (
    r" (?:the|o|a|os|as|el|la|los|las)\b"
    r"(?! (?:carts?|orders?|rest|two|both|dois|duas|dos|carrinho|carrito|pedido|compra)\b)")
_ALL = r"(?:all|everything|tudo|todos|todas|todo)"
_LEAVES_ALL = re.compile(
    rf"\b(?:{_KEEP}|{_FORGET})\b(?!{_ONE_OF_THEM}| (?:eu|me|que|ver)\b)"
    r"|\b(?:never ?mind|as (?:it|they) (?:is|are)|as is|just (?:order|place|buy|confirm)"
    r"|como esta[o]?|como estan|so (?:finaliz|confirm|fech|fa[cz])\w*"
    r"|solo (?:haz|confirma|finaliza|pide)\w*"
    r"|neither|none|nenhuma?|ningun[oa]?)\b"
    rf"|\b{_ALL}\b.*\b{_TO_ORDER}\b|\b{_TO_ORDER}\b.*\b{_ALL}\b"
    # with its pause: "no confirme" says the opposite
    rf"|\A\W*(?:no|nao)[,.!;]\W*(?:\w+ ){{0,2}}{_TO_ORDER}\b")
_ONLY_LOOKS = re.compile(r"\?|\b(?:show|list|mostr\w+|muestr\w+)\b")
#: With one of these it is not all that stays.
_NOT_ALL = re.compile(
    r"\b(?:out|without|but|except|only|one|sem|menos|mas|exceto|apenas|somente|um|uma"
    r"|sin|pero|excepto|salvo|solamente|uno|una)\b")


def wants_something_out(message: str) -> bool:
    """Whether `message` asks to take something out of the cart."""
    return bool(_WANTS_OUT.search(_TAKES_NONE_OUT.sub(" ", plain(message))))


def wants_more(message: str) -> bool:
    """Whether `message` asks to add something, or one more of it."""
    return bool(_MORE.search(plain(message)))


def leaves_all_in(message: str) -> bool:
    """Whether `message` wants the cart left as it is, after "which one?". Whether it names one
    of the products is for the caller: then it does not."""
    said = _JUST_YES.sub(" ", plain(message))
    rest = _TAKES_NONE_OUT.sub(" ", said)
    found = _LEAVES_ALL.search(rest)
    if found and _ONLY_LOOKS.search(rest) and re.search(rf"\b{_ALL}\b", found[0]):
        found = None
    return bool(rest != said or found) and not (
        _WANTS_OUT.search(rest) or _NOT_ALL.search(rest))


def _parts(message: str) -> list[str]:
    """What stands between the pauses; nothing for a message that is too long."""
    if len(message) > _MAX_LENGTH:
        return []
    parts = [" ".join(part.split()) for part in _PAUSE.split(plain(message))]
    return [part for part in parts if part]


def is_clear_yes(message: str) -> bool:
    """Whether `message` says yes and nothing else: no number, no product, no question."""
    parts = [part.lstrip("\u00a1") for part in _parts(message)]
    agreed = [bool(_YES_PART.fullmatch(part)) for part in parts]
    return any(agreed) and all(
        yes or _BESIDE_YES.fullmatch(part) for part, yes in zip(parts, agreed, strict=True))


def says_both(message: str) -> bool:
    """Whether `message` is a clear yes with "both", which fits an offer of two products only."""
    said = plain(message)
    rest = _BOTH.sub(" ", said, count=1)
    return rest != said and (not re.search(r"\w", rest) or is_clear_yes(rest))


def is_clear_refusal(message: str) -> bool:
    """Whether `message` says no to the open question for the order, and nothing else. A mark of
    any other kind, a question mark above all, makes it unclear."""
    said = _parts(message)
    refused = [bool(_NO_PART.fullmatch(part)) for part in said]
    return any(refused) and all(
        no or _OTHER_PART.fullmatch(part) for part, no in zip(said, refused, strict=True))
