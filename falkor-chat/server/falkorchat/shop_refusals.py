"""Is the visitor's message a clear no to the shop's question for the order, and nothing else
(`docs/plans/cyber-storefront.md` §3.6 c)?

Pure. The whole message must be made of the closed forms below, in English, Portuguese and
Spanish at once: a word of no proves nothing ("No problem, go ahead", "Não, só isso, pode
finalizar", "¿Por qué no?"). What is not known is no refusal: a yes that is held costs an order,
and a no that is missed is left to the agent.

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


def is_clear_refusal(message: str) -> bool:
    """Whether `message` says no to the open question for the order, and nothing else. A mark of
    any other kind, a question mark above all, makes it unclear."""
    if len(message) > _MAX_LENGTH:
        return False
    parts = [" ".join(part.split()) for part in _PAUSE.split(plain(message))]
    said = [part for part in parts if part]
    refused = [bool(_NO_PART.fullmatch(part)) for part in said]
    return any(refused) and all(
        no or _OTHER_PART.fullmatch(part) for part, no in zip(said, refused, strict=True))
