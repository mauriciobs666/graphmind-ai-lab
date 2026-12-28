"""Whether a visitor's message asks for the order and for nothing else
(`docs/plans/cyber-storefront.md` §3.6 c).

When an order is held, the shop shows the cart and asks its question. If the visitor asked for
nothing else, there is nothing left for the agent to say, and its words are left out. This module
decides that without a model, on closed forms in the shop's three languages: every part of the
message must be one of them. Whatever else is in it, such as a product, a "but" or another
question, makes it no plain order, and the agent's words stay.

The forms (without accents, capitals and punctuation):

- the order: "I want to order", "place the order", "can you complete my order", "check out",
  "buy everything"; "quero fazer o pedido", "pode fechar a compra"; "quiero hacer el pedido",
  "confirma mi pedido";
- where to: the address on file, word for word, alone or after "deliver it to", "my address is"
  and the like. The order must be asked for beside it, or by the agent just before;
- a yes ("yes", "OK", "sim, pode fazer", "si, dale"): beside the order only if the agent's last
  message asked or offered nothing else, alone only if it asked whether to place the order or for
  the address, in one of the closed forms of `asks_only_about_the_order`;
- a greeting, "please", "thanks", "then", "now".

"Order it" is no such form: "it" may be something that is not in the cart yet.
"""

from __future__ import annotations

import re
import unicodedata

#: A plain order is short; a longer message is not read.
_MAX_WORDS = 40
_ADDRESS = "\ua66e"      # stands for the address on file: a letter that nobody writes


def _words(text: str) -> str:
    """The words of `text`, without accents, capitals and punctuation, one space between."""
    folded = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text).casefold())
    letters = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", re.sub(r"['’]", "", letters)))


_THE_ORDER = {
    "en": r"(?:the|my|this|that|an|our) (?:order|purchase)",
    "pt": r"(?:o|a|meu|minha|o meu|a minha|este|esse|esta|essa|um) (?:pedido|compra)",
    "es": r"(?:el|la|mi|este|esta|ese|esa|un) (?:pedido|compra|orden)",
}
_ORDER = "|".join([
    # English
    r"(?:(?:i )?(?:want|would like|need) to |i(?:d| would) like to |id like to "
    r"|(?:im |i am )?ready to |lets |can (?:i|we|you) |could (?:i|we|you) |may i |go ahead and )?"
    r"(?:(?:place|submit|make|complete|confirm|finish|finali[sz]e|proceed with) "
    rf"{_THE_ORDER['en']}|order|check ?out|proceed to checkout"
    r"|(?:buy|order) (?:everything|it all|all of it|the cart|my cart)"
    r"(?: in (?:my|the) cart)?)",
    # Portuguese
    r"(?:(?:eu )?(?:quero|queria|gostaria de|desejo|vou|posso|podemos|pode|poderia|vamos) )?"
    r"(?:ja )?(?:(?:fazer|fechar|finalizar|concluir|confirmar|realizar|faca|faz|feche|fecha"
    rf"|finalize|finaliza|conclua|confirme|confirma|realize) {_THE_ORDER['pt']}"
    r"|comprar tudo|pedir tudo)",
    r"(?:eu )?(?:quero|queria|gostaria de) (?:pedir|finalizar|fechar)",
    # Spanish
    r"(?:(?:yo )?(?:quiero|quisiera|me gustaria|deseo|voy a|vamos a|puedo|podemos|puedes|puede"
    r"|podrias|podria|(?:estoy )?list[oa] para) )?(?:ya )?"
    r"(?:(?:hacer|realizar|confirmar|finalizar|completar|cerrar|terminar|haz|haga|hace|realiza"
    rf"|realice|confirma|confirme|finaliza|finalice|completa|complete|cierra) {_THE_ORDER['es']}"
    r"|comprar todo|pedir todo)",
    r"(?:quiero|quisiera|me gustaria) pedir",
])
_WHERE = "|".join([
    r"(?:(?:my|the) )?(?:(?:delivery|shipping) )?address(?: is)?",
    r"(?:please )?(?:deliver|ship|send)(?: (?:it|them|everything|(?:the|my) order))? to", r"to",
    r"i live (?:at|in)",
    r"(?:(?:o )?meu |o )?endereco(?: de entrega)?(?: e)?",
    r"(?:pode )?(?:entregue|entregar|entrega|envie|enviar|mande|mandar|manda)"
    r"(?: (?:tudo|o pedido))?"
    r" (?:em|no|na|para|pra|para o|para a|(?:neste|nesse|para este|no) endereco)",
    r"(?:eu )?moro (?:em|no|na)",
    r"(?:(?:mi|la) )?direccion(?: de (?:entrega|envio))?(?: es)?",
    r"(?:entrega|envia|manda|entregue|envie|mande)(?:lo|los|la|las|melo|melos|mela|melas)?"
    r"(?: (?:todo|el pedido))? (?:en|a|para|a esta direccion|en esta direccion)",
    r"vivo en",
])
_POLITE = "|".join([
    "please", "thanks", "thank you", "thanks a lot", "hi", "hello", "hey", "now", "then", "so",
    "and", "for me",
    "por favor", "obrigad[oa]", "muito obrigad[oa]", "oi", "ola", "bom dia", "boa tarde",
    "boa noite", "agora", "entao", "e",
    "gracias", "muchas gracias", "hola", "buenos dias", "buenas tardes", "buenas noches",
    "ahora", "entonces", "pues", "y",
])
_YES = "|".join([
    "yes", "yeah", "yep", "sure", "ok", "okay", "great", "perfect", "good", "fine", "all right",
    "alright", "sounds good", "of course", "go ahead", "do it", "place it", "i agree",
    "i confirm", "confirmed", "confirm",
    "sim", "claro", "certo", "perfeito", "otimo", "beleza", "blz", "isso", "tudo certo",
    "pode ser", "pode", "pode (?:mandar )?(?:fazer|finalizar|confirmar|fechar)", "confirmo",
    "confirmado", "de acordo", "vai em frente",
    "si", "vale", "dale", "bien", "esta bien", "todo bien", "perfecto", "listo", "genial",
    "correcto", "de acuerdo", "hazlo", "hagalo", "adelante", "confirmado",
])
_PARTS = [re.compile(forms) for forms in (
    _ORDER, rf"(?:(?:{_WHERE}) )?{_ADDRESS}", _POLITE, _YES)]
_ORDERS, _DELIVERS, _POLITELY, _AGREES = range(4)


def _kinds(words: str) -> set[int] | None:
    """The kinds of forms that `words` can be cut into without a rest; `None` if it cannot. Of
    several ways the one with an order is taken, then the one with the fewest kinds, because a
    form with a "yes" in it is held against more."""
    cuts = [0, *(space.end() for space in re.finditer(" ", words)), len(words) + 1]
    ways: dict[int, set[frozenset[int]]] = {cut: set() for cut in cuts}
    ways[0].add(frozenset())
    for n, start in enumerate(cuts):
        for end in cuts[n + 1:]:
            for kind, part in enumerate(_PARTS):
                if ways[start] and part.fullmatch(words, start, end - 1):
                    ways[end] |= {way | {kind} for way in ways[start]}
    found = sorted(ways[cuts[-1]], key=lambda way: (_ORDERS not in way, len(way)))
    return set(found[0]) if found else None


# The agent's questions that a yes, or the address, answers with nothing but the order. The list is
# closed: that "order" is in a question says little ("Would you like two of them in your order?").
# Never tried again in another way (`*+`): some words are in it twice, and a long row of them
# would take for ever. "Confirmo este pedido?" begins the question itself.
_LEAD = rf"(?:(?!confirm)(?:{_POLITE}|{_YES}) )*+"
_THIS_ORDER = {
    "en": r"(?:the|this|your|my) (?:order|purchase)",
    "pt": r"(?:o|este|esse|seu|o seu) pedido|(?:a|esta|essa|sua|a sua) compra",
    "es": r"(?:el|este|tu|su) pedido|(?:la|esta|tu|su) (?:compra|orden)",
}
_WHITHER = rf"(?: (?:to|para|em|a) (?:this address|este endereco|esta direccion|{_ADDRESS}))?"
_ASKS_TO_PLACE = "|".join([
    r"(?:(?:shall|should|may|can) (?:i|we)|(?:do|would) you (?:want|like) (?:me|us) to"
    r"|(?:do you want|would you like|(?:are you )?ready) to) (?:go ahead and |now )?"
    r"(?:(?:place|submit|complete|confirm|finish|finali[sz]e)"
    rf" (?:{_THIS_ORDER['en']}|it)|check ?out)(?: now| for you)?{_WHITHER}",
    r"(?:(?:posso|podemos|devo|(?:voce )?(?:quer|deseja|gostaria de)) (?:ja )?"
    r"(?:fazer|fechar|confirmar|finalizar|concluir)"
    r"|(?:voce )?(?:quer|deseja|gostaria) que eu (?:ja )?(?:faca|feche|confirme|finalize|conclua)"
    r"|(?:ja )?(?:faco|fecho|confirmo|finalizo|concluo)|(?:voce )?confirma)"
    rf" (?:{_THIS_ORDER['pt']})(?: agora| para voce)?{_WHITHER}",
    r"(?:(?:puedo|podemos|debo|(?:confirmas? que )?(?:quieres|quiere|deseas|desea)) (?:ya )?"
    r"(?:hacer|realizar|confirmar|finalizar|completar)"
    r"|(?:quieres|quiere|deseas|desea|te gustaria) que (?:ya )?"
    r"(?:haga|realice|confirme|finalice|complete)"
    r"|(?:ya )?(?:hago|realizo|confirmo|finalizo|completo)|confirmas?)"
    rf" (?:{_THIS_ORDER['es']})(?: ahora| por ti)?{_WHITHER}",
])
_FOR_IT = {
    "en": r"(?: for (?:the|this|your) order)?", "pt": r"(?: para (?:o|este|seu|o seu) pedido)?",
    "es": r"(?: para (?:el|este|tu|su) pedido)?",
}
_ASKS_WHERE = "|".join([
    rf"(?:what is|whats) (?:your|the) (?:(?:delivery|shipping) )?address{_FOR_IT['en']}",
    r"where (?:should|shall|do|can|would) (?:i|we|you)(?: (?:want|like) (?:me|us) to)?"
    r" (?:send|ship|deliver) (?:it|them|(?:the|this|your) order)(?: to)?",
    r"(?:(?:can|could|will|would) you )?(?:please )?(?:tell|give|send) me"
    rf" your (?:(?:delivery|shipping) )?address{_FOR_IT['en']}",
    r"(?:may|can|could) (?:i|we) have your (?:(?:delivery|shipping) )?address",
    rf"qual (?:e )?(?:o )?(?:seu )?endereco(?: de entrega)?{_FOR_IT['pt']}",
    r"(?:para |a)?onde (?:devo |posso )?(?:envio|enviar|entrego|entregar|mando|mandar)"
    r"(?: (?:o|este|seu|o seu) pedido)?",
    r"(?:(?:voce )?(?:pode|poderia) )?me (?:diga|informe|passe|informar|dizer|passar)"
    r" (?:o )?(?:seu )?endereco(?: de entrega)?",
    rf"cual es (?:tu|su|la) direccion(?: de (?:entrega|envio))?{_FOR_IT['es']}",
    r"(?:a |adonde |donde )*(?:debo |puedo )?(?:te )?(?:lo )?(?:envio|enviar|enviarlo|entrego"
    r"|entregar|entregarlo|mando|mandar|mandarlo)(?: (?:el|este|tu|su) pedido)?",
    r"(?:(?:me )?(?:das|dices|indicas|puedes (?:dar|decir|indicar))|dame|dime|indicame)"
    r" (?:tu|su|la) direccion(?: de (?:entrega|envio))?",
])
_ASKS_FOR_IT = re.compile(rf"{_LEAD}(?:{_ASKS_TO_PLACE}|{_ASKS_WHERE})")
#: Words that offer or ask something also without a question mark.
_OFFERS = re.compile(
    r"\b(?:i (?:can|could|would)|id|if you|would you|do you want|let me know|tell me|shall i"
    r"|should i|(?:how|what) about|or|maybe|perhaps|instead"
    r"|posso|se (?:voce )?(?:quiser|precisar|preferir)|quer|gostaria|me (?:diga|avise|fale)"
    r"|que tal|talvez|ou"
    r"|puedo|si (?:lo )?(?:quieres|quiere|deseas|desea|necesitas|prefieres)|quieres|deseas"
    r"|dime|avisame|tal vez|quizas?)\b")


def asks_only_about_the_order(own: str | None, address: str | None = None) -> bool | None:
    """What a yes to the agent's message `own` can mean: placing the order as it is, or its
    `address`, and nothing else (`True`), something else (`False`), or nothing, because it asks
    and offers nothing (`None`). Each question and offer must be one of the closed forms."""
    asks = None
    text = (own or "").replace(address, _ADDRESS) if address else own or ""
    for sentence in re.findall(r"[^.!?\n]+[.!?]*", text):
        words = _words(sentence)
        if "?" in sentence or _OFFERS.search(words):
            if not _ASKS_FOR_IT.fullmatch(words):
                return False
            asks = True
    return asks


def asks_only_for_the_order(message: str, address: str | None, *, asked: str | None) -> bool:
    """Whether `message` asks to place the order, maybe with the delivery `address` that is on
    file now, and for nothing else. `asked` is the agent's own last message, or `None`."""
    words = _words(message)
    if address and (on_file := _words(address)):
        words = re.sub(rf"\b{re.escape(on_file)}\b", _ADDRESS, words)
    if not words or words.count(" ") >= _MAX_WORDS:
        return False
    kinds = _kinds(words)
    if kinds is None:
        return False
    about = asks_only_about_the_order(asked, address)
    if _AGREES in kinds and about is False:
        return False
    return _ORDERS in kinds or about is True and not kinds.isdisjoint({_AGREES, _DELIVERS})
