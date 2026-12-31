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
from collections.abc import Collection, Sequence

_MARKS = re.compile(r"[*_`~]+")


def unaccented(text: str) -> str:
    """Lower case without accents."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def plain(text: str) -> str:
    """`unaccented` without the marks of bold and code, and with a plain apostrophe."""
    return unaccented(_MARKS.sub("", text)).replace("\u2019", "'")


def _any(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(patterns))


# ── the shop's rules, which are about no visitor's cart ──────────────────────

# Shipping: said of orders in general, or of the limit.
_SHIPPING_RULE = _any(
    r"\bif_order\b|\bflat\b|\btaxa fixa\b|\btarifa fija\b|\b(?:once|when) an order\b",
    r"\b(?:orders|purchases) "
    r"(?:of|over|above|under|below|from|that|with|total?l?ing|at)\b",
    r"\b(?:per|any|each|every|an) order\b|\bpor (?:pedido|compra)\b|\bcada pedido\b",
    r"\$ ?150 (?:or more|and (?:up|over)|o mas|ou mais)\b"
    r"|\b(?:desde|a partir de|from|under|below|over|above|abaixo de|acima de|debajo de"
    r"|(?:por )?encima de)(?: los)? \$ ?150\b",
    r"\b(?:pedidos|compras|ordenes) (?:de|desde|por|acima|a partir|abaixo|com|con|que|menores"
    r"|maiores|mayores|inferiores|superiores|iguais|iguales)\b")
# A condition is a rule too: "if your order is $150 or more". It is read as `if_order`.
_IF_ORDER = re.compile(
    r"\b(?:if|when|once|se|quando|si|cuando)"
    r" (?:your|the|an|o seu|a sua|seu|sua|o|um|tu|su|el|un|la)"
    r" (?:order|purchase|pedido|compra|orden)\b[^.,;:$\d]{0,40}\$ ?150\b"
    r"(?: or more| and up| ou mais| o mas)?")
# Not to know about shipping, if no amount is said with it.
_UNKNOWN = _any(
    r"\b(?:i|we|the shop) (?:don't|do not|doesn't|does not) (?:have (?!to\b)|know\b)",
    r"\bnao (?:tenho|temos|sei|sabemos)\b",
    r"\bno (?:tengo|tenemos|sabemos|se (?:si|quien|cuanto|cuando|como|donde|a que)\b)")
_FREE_OR_AMOUNT = re.compile(r"\$|\b(?:free|gratis|gratuit[oa])\b")
# "It" is the shipping where it has a price, unless that follows from what was said before.
_IT_IS_SHIPPING = re.compile(
    r"(?<!so )(?<!entao )(?<!portanto )(?<!therefore )\b(?:it|ele)"
    r"(?:'s| is| costs?| will be|'ll be| still costs| e| custa| fica| sai| continua)"
    r"(?: (?:always|only|just|also|then|a flat|sempre|so|apenas|por|de))*"
    r" (?:free\b|\$ ?15\b(?!\.\d)|gratis\b|gratuito\b|o mesmo\b|the same\b)"
    r"|\bit ships free (?:on|for|with|from) (?:all )?(?:orders|\$ ?150)\b"
    r"|\bships it to\b|\bits (?:price|cost)\b")
# What makes a rule one about these goods: the goods, a reason, something that happened, a place
# above or below the limit, another amount. In doubt it is no rule: that costs an answer of the
# shop, and a false word on the visitor's shipping is a fault.
_THESE = _any(
    r"\b(?:both|items|products|package|parcel|together|everything|these|those|they|them"
    r"|you are|you have|because|since|here|became|reached|passed|was|were|tracking)\b",
    r"\bso (?:shipping|it|the|there|you)\b",
    r"\b(?:itens|produtos|pacote|os dois|as duas|juntos|juntas|tudo|estes|estas|esses|essas|eles"
    r"|elas|voce esta|porque|pois|por isso|entao|aqui|foi|foram|rastre\w+)\b",
    r"\b(?:articulos|(?<!agrega )productos|paquete|los dos|las dos|estos|esos|esas|ellos"
    r"|ellas|asi que|fue|fueron|seguimiento)\b",
    r"\b(?:is|are|esta|estao|estan)(?: (?:already|now|ja|agora|ya|ahora))?"
    r" (?:over|above|under|below|acima de|abaixo de|(?:por )?(?:encima|debajo) de) \$ ?150\b",
    r"\$ ?(?!150?(?:\.00)?(?![\d.,]*\d))\d")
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
    r"\bhas shipped\b|\bon (?:its|the) way\b|\ba caminho\b|\ben camino\b",
    r"\b(?!(?:7|2)\b)\d+\b")
# The same rule in words of giving back. "You" give it and "we" take it, never the other way round,
# and where "we take" may also be read as "we took", only with a limit.
_ORDER = (r"(?:(?:your|the|o seu|a sua|seu|sua|o|a|tu|su|el|la)"
          r" (?:order|purchase|pedido|compra|orden))")
_7_DAYS = r"(?:(?:up to|ate|hasta) )?(?:7|seven|sete|siete) (?:days|dias)\b"
_GIVE = rf"(?:give|send|bring) (?:(?:it|{_ORDER}) back|back {_ORDER})\b"
_TAKE = rf"(?:take|accept) (?:(?:it|{_ORDER}) back|back {_ORDER})\b"
_MANDAR = (rf"(?:(?:mandar|enviar|trazer) (?:{_ORDER} de volta|de volta {_ORDER})"
           r"|(?:manda|envia|traze)-l[oa] de volta)\b")
_REGRESAR = (rf"(?:regresar(?:l[oa]| {_ORDER})"
             rf"|(?:mandar|enviar|traer) (?:{_ORDER} de vuelta|de vuelta {_ORDER}))\b")
_GIVES_BACK = _any(
    rf"\byou (?:can|may) {_GIVE}",
    rf"\bwe can {_TAKE}",
    r"\b(?:can|may) be (?:given|taken|brought) back\b",
    rf"\bwe {_TAKE}",
    rf"\bwe(?:'ll| will) {_TAKE}[^.;]*\b{_7_DAYS}",
    rf"\byou(?: have|'ve got) {_7_DAYS}[^.;]* to {_GIVE}",
    rf"\bpode {_MANDAR}",
    rf"\bpodemos (?:aceitar|receber) (?:{_ORDER} de volta|de volta {_ORDER})\b",
    r"\bpode ser (?:mandad|enviad|trazid|aceit)[oa]? de volta\b",
    rf"\baceita(?:mos)? (?:{_ORDER} de volta|de volta {_ORDER}) (?:(?:em |por )?ate|dentro de) {_7_DAYS}",
    rf"\btem {_7_DAYS}[^.;]* para {_MANDAR}",
    rf"\bpuedes? {_REGRESAR}",
    r"\bse puede regresar\b(?! al?\b)|\bpuede ser regresad[oa]\b",
    rf"\bpodemos (?:aceptar|recibir) (?:{_ORDER} de vuelta|de vuelta {_ORDER})\b",
    rf"\bacepta(?:mos)? (?:{_ORDER} de vuelta|de vuelta {_ORDER}) (?:dentro de los|hasta) {_7_DAYS}",
    rf"\btienes? {_7_DAYS}[^.;]* para {_REGRESAR}")
# The time from which the 7 days count, unless it is dated: then it is news of this order.
_DATED = r"(?! (?:tomorrow|today|on|in|amanha|hoje|em|na|no|manana|hoy|en|el)\b)"
_AFTER = _any(
    r"\b(?:after|once) (?:it|your order|your purchase)(?: arrives|(?: is|'s) delivered)\b" + _DATED,
    r"\bdepois que (?:o (?:seu )?pedido|a (?:sua )?compra|ele|ela) (?:chegar|for entregue)\b" + _DATED,
    rf"\bdespues de que llegue\b(?: (?:tu|el|la) (?:pedido|compra)\b{_DATED}|(?! (?:tu|la) ){_DATED})",
    rf"\bdesde que te llega\b(?: tu (?:pedido|compra)\b{_DATED}|(?! tu ){_DATED})")
# Beside such words also nothing of where this order is or what is in it.
_ITS_STATE = _any(
    r"\b(?:delivered|arriv\w+|entregue|entregad[oa]|cheg\w+|lleg\w+)\b",
    r"\b(?:contains?|includes?|contem|inclui|contiene|incluye)\b")

# ── what a sentence can say of the visitor's ─────────────────────────────────

# Phrases with a word of the cart that say nothing of one.
_OTHER_SENSE = _any(
    r"\bin order to\b|\bminimum order\b|\b(?:valor )?minimo de (?:pedido|compra)\b"
    r"|\b(?:pedido|compra|valor de pedido) minim[oa]\b",
    r"\btotal (?:weight|width|height|length|thickness|power|capacity)\b"
    r"|\b(?:peso|largura|altura|comprimento|espessura|ancho|alto|largo|grosor|potencia"
    r"|capacidade|capacidad) total\b")
# Where a product is. The exception for the first sentence is for these words only …
_IN_CART = re.compile(
    r"\b(?:in|from) (?:your|the) (?:cart|basket)\b"
    r"|\b(?:no|na|do|da) (?:seu |sua )?(?:carrinho|sacola|cesta)\b"
    r"|\b(?:en|de) (?:tu|su|el|la) (?:carrito|cesta)\b|\bdel carrito\b")
# … and not where being there, or not, is all that the sentence says.
_IS_IN_CART = re.compile(
    r"\bthere(?: is| are|'s)\b[^.,;]*<in_cart>"
    r"|(?<!\bthat )(?<!\bwhich )(?<!\bque )(?:\b(?:is|are|isn't|aren't|esta|estao|estan)|'s)"
    r"(?: \w+)?(?: \w+)? <in_cart>[\W_]*$")

_THING = _any(
    r"\b(?:cart|basket|checkout|check(?:ing)? out|receipt|sub-?total|grand total)\b",
    r"\b(?:carrinho|sacola|cesta|carrito|recibo)\b",
    r"\b(?:your|delivery|shipping|this|the|an|new) address\b|\benderecos?\b"
    r"|\bdireccion(?:es)?\b",
    r"\b(?:order|ordered|ordering|you bought|(?:your|this|the) purchases?)\b",
    r"\b(?:pedido|pediu|pediste|pidio|pedir|comprou|compraste|encomenda|orden)\b",
    r"\b(?:sua|esta|essa|a sua|tu|su) compra\b")
_RETURN_UNDER_WAY = _any(
    # a return under way, and not "your return window"
    r"\byour (?:return|refund) (?:is|was|has|will)\b"
    r"|\b(?:sua devolucao|seu reembolso) (?:esta|foi|sera|vai|ja)\b"
    r"|\b(?:tu|su) (?:devolucion|reembolso) (?:esta|fue|sera|va|ya)\b")
_TOTAL = _any(
    r"\b(?:the|your|new|a|o|seu|novo|el|tu|su|nuevo) total\b"
    r"|\btotal (?:is|e|es|fica|comes|now|agora|ahora|with|com|con)\b|\bin total\b",
    r"\$ ?[\d.,]+ (?:more|short|away|left|a mais|mais|mas)\b|\bfalta[mn]?\b")
_SHIPPING = re.compile(r"\b(?:shipping|ships?|frete|envio)\b")
_OWN = re.compile(
    r"\b(?:your|yours|you're|seu|sua|tu|su|tuyo|this|este|esta|esse|essa|now|agora|ahora|it"
    r"|it's|its|that's|ele|ela|already|ja|ya|current\w*|atual\w*|actual\w*|still|continua|segue|sigue)\b")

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
    r"\bwe(?:'ve| have)? refunded\b|\bgave back \$|\bdevolvemos \$|\bdevolvimos \$",
    r"\b(?:it|they)(?:'ll| will) be (?:sent|shipped|delivered)\b"
    r"|\b(?:vai|vao) ser (?:entregue|enviad)|\bsera[on]? (?:entreg|enviad)"
    r"|\bse (?:entregara|enviara)n?\b|\bte l[oa]s? (?:agrego|anado|pongo|quito|saco|sumo)\b",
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
    text = _OTHER_SENSE.sub(" ", _IF_ORDER.sub("if_order", plain(sentence)))
    found = {
        "thing": _THING.search(_SHIPPING_RULE.sub(" ", text))
        or (_RETURN_UNDER_WAY.search(text) and not _UNKNOWN.search(text)),
        "total": _TOTAL.search(text),
        "ship": _SHIPPING.search(text) and not _is_rule_on_shipping(text),
        "change": _CHANGE.search(text),
        "has": _HAS.search(text),
    }
    reasons = frozenset(reason for reason, match in found.items() if match)
    return frozenset() if reasons == {"thing"} and _is_rule_on_returns(text) else reasons


def _is_rule_on_shipping(text: str) -> bool:
    if _THESE.search(text):
        return False
    if _UNKNOWN.search(text) and not _FREE_OR_AMOUNT.search(text):
        return not _OWN.search(re.sub(r"\bit\b", " ", text))
    return bool(_SHIPPING_RULE.search(text)) and not _OWN.search(_IT_IS_SHIPPING.sub(" ", text))


def _only_says_where(sentence: str) -> bool:
    """Whether `sentence` names the cart only to say where a product is: "the keyboard in your
    cart"."""
    text = _IN_CART.sub("<in_cart>", _OTHER_SENSE.sub(" ", plain(sentence)))
    return "<in_cart>" in text and not _IS_IN_CART.search(text) and not _THING.search(
        text.replace("<in_cart>", " "))


def _is_rule_on_returns(text: str) -> bool:
    says_it = _MAY_RETURN.search(text) or (
        _RETURN_OR_WARRANTY.search(text) and _PERIOD.search(text))
    if not says_it:
        says_it = _GIVES_BACK.search(text) and not _ITS_STATE.search(_AFTER.sub(" ", text))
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


# ── "The shop does not sell toasters, so I can't add one to your cart." ──────

# The whole of such a sentence is known. What stays says one thing, that the shop lacks something:
# no second statement, and nothing of the visitor's, because the net does not know every wording
# ("Both mice are gone and we don't …").
_REGRET = (r"(?:(?:(?:i'm |i am |we're )?(?:very |so )?sorry|unfortunately|no|desculp[ea]"
           r"|sinto muito|lamento|infelizmente|nao|lo siento|lo lamento|lamentablemente"
           r"|desafortunadamente|perdon)(?:,? (?:but|mas|pero))?[,:;]? )?")
_LACKING = (
    r"(?:(?:(?:the|our|this) (?:shop|store)|we)"
    r" (?:(?:does not|doesn't|do not|don't) (?:currently |actually )?"
    r"(?:sell|have|carry|offer|stock)|has no|have no)"
    r"|(?:(?:a|nossa|a nossa|esta) loja|a gente) nao (?:vende|tem|oferece)"
    r"|(?:nos )?nao (?:vendemos|temos|oferecemos)"
    r"|(?:la|nuestra|esta) tienda no (?:vende|tiene|ofrece)"
    r"|(?:nosotros )?no (?:vendemos|tenemos|ofrecemos))")
_SOMETHING = (r"(?: (?!(?:and|but|so|because|while|only|you|your|yours|which|who|that(?= )"
              r"|e|mas|porque|so|seus?|suas?|voce|que|y|pero|tus?|sus?|solo)\b)"
              r"[\w'&/-]+){1,8}")
_LACK = re.compile(
    rf"{_REGRET}(?:{_LACKING}{_SOMETHING}"
    rf"|there(?: is|'s| are) no{_SOMETHING} (?:in|at) (?:the|our) (?:shop|store))")
_WHAT_EN = (r"(?:it|one|that|them|any|this|those|these|anything"
            r"|(?:an?|the|any|that|this)(?: [\w-]+){1,4})")
_WHAT_PT = r"(?:uma?|isso|ele|ela|nada|nenhuma?|(?:uma?|o|a|essa?|esse)(?: [\w-]+){1,4})"
_WHAT_ES = r"(?:un[oa]?|eso|nada|ningun[oa]?|(?:un[oa]?|el|la|es[ea])(?: [\w-]+){1,4})"
_NOT_ADDED = re.compile(
    r"\W*(?:"
    r"(?:so|and|therefore),? (?:i|we) (?:(?:can't|cannot|can not|couldn't|could not"
    r"|(?:wasn't|was not|am not|weren't|were not|aren't|are not) able to|(?:am|was|are) unable to)"
    r" (?:add|put)|(?:haven't|have not) (?:added|put)|(?:didn't|did not) (?:add|put))"
    rf" {_WHAT_EN} (?:to|in|into) (?:your|the) (?:shopping )?(?:cart|basket)"
    r"(?: (?:right now|now|at the moment|for you))?"
    r"|(?:entao|por isso|portanto|e),?(?: eu| nos)? nao (?:(?:posso|consigo|pude|consegui|podemos"
    r"|conseguimos|e possivel|foi possivel)"
    r" (?:adicionar?|colocar?|incluir?|acrescentar?)(?:-?l[oa]s?)?"
    rf"|adicionei|coloquei|inclui)(?: {_WHAT_PT})? (?:ao|no) (?:seu )?(?:carrinho|sacola|cesta)"
    r"(?: (?:agora|no momento))?"
    r"|(?:asi que|por eso|por lo que|por lo tanto|entonces|y),? no (?:(?:puedo|pude|podemos"
    r"|pudimos|es posible|fue posible) (?:agregar|anadir|poner|incluir)(?:te)?(?:l[oa]s?)?"
    rf"|agregue|anadi|puse)(?: {_WHAT_ES})? (?:al|a tu|a su|en tu|en su|en el) (?:carrito|cesta)"
    r"(?: (?:ahora|por ahora|en este momento))?)")
_AND_SO = re.compile(
    r"\s*[,;:\u2013\u2014-]?\s+"
    r"(?=(?:so|and|therefore|ent[ãa]o|por|portanto|e|as[íi]|entonces|y)\b)",
    re.IGNORECASE)
#: Longer than any such sentence: each "and" in it is tried.
_LONGEST_LACK = 400
_LAST_MARK = re.compile(r"[.!]?[*_`~]*$")
# "Your cart" is not named any more: what may mean it, right after that sentence …
_LEANS_ON_IT = re.compile(
    r"\W*(?:(?:and|but|so|however|e|y|mas|pero|entao|asi que),? )?"
    r"(?:it|its|it's|that|that's|this|there|there's|inside|nothing|everything|all|both|only|just"
    r"|now|right now|currently|still|for now"
    r"|el[ea]s?|isso|nel[ea]|la (?:tem|ha|esta|estao|continuam?)|ali|estao"
    r"|esta(?! (?:tienda|loja|sec))|continuam?|segue|fic\w+|tem|ha|so|apenas|tudo|nada"
    r"|agora|ainda"
    r"|ellos|ellas|eso|ahi|alli|estan|siguen?|queda\w*|tiene|hay|solo|todo|ahora|todavia|aun)\b")
# … and in any later one.
_AS_IT_WAS = re.compile(
    r"\b(?:still|unchanged|untouched|empty|as (?:it was|before)|the same|remain\w*|stay\w*|in there"
    r"|in it|gone|continua\w*|ainda|vazi[oa]|mesm[oa]s?|permanec\w*|siguen?|todavia|aun|vaci[oa]"
    r"|mism[oa]s?|la dentro|ahi)\b")


def only_the_lack(sentence: str) -> tuple[str, str] | None:
    """`sentence` without its end, and that end, if it says that the shop lacks something and
    then only that this was therefore not put in the cart; `None` for any other."""
    if len(sentence) > _LONGEST_LACK:
        return None
    last = _LAST_MARK.search(sentence)
    body = sentence[:last.start()]
    for joint in _AND_SO.finditer(body):
        lack = body[:joint.start()]
        if (_NOT_ADDED.fullmatch(plain(body[joint.start():])) and _LACK.fullmatch(plain(lack))
                and not speaks(lack)):
            return lack + last[0], body[joint.start():]
    return None


def is_mere_answer(sentence: str) -> bool:
    """Whether `sentence` only says yes, no or nothing, so that it means what stands after it."""
    return bool(_MERE_ANSWER.fullmatch(plain(sentence)))


def before_the_cart(sentences: Sequence[str], *, product_result: bool, declared_product: bool,
                    shortened: Collection[int] = ()) -> tuple[int, str | None]:
    """How many of the agent's `sentences` stay, and if none do, what was cut first: a
    `"statement"` or a `"question"`.

    They end before the first one that speaks of the visitor's cart, order or address. The very
    first may say that a product is in the cart, and no more, if a product tool returned
    something in the turn (`product_result`) and the agent declares its message to be about a
    product.
    A short answer before a cut statement belongs to it, unless a product tool returned
    something; mere courtesy is never left alone.

    `shortened` has the numbers of the sentences that `only_the_lack` shortened: after them, one
    that may lean on the cart they named ("It still has 2 mice.") counts as speaking of it."""
    def leans(n: int, sentence: str) -> bool:
        text = plain(sentence)
        return bool(n - 1 in shortened and _LEANS_ON_IT.match(text)
                    or any(before < n for before in shortened) and _AS_IT_WAS.search(text))
    first = next((n for n, sentence in enumerate(sentences) if leans(n, sentence)
                  or (reasons := speaks(sentence))
                  and not (n == 0 and product_result and declared_product
                           and reasons == {"thing"} and _only_says_where(sentence))), None)
    if first is None:
        return len(sentences), None
    asked = sentences[first].rstrip(" *_\"'").endswith("?")
    kept = first
    while not asked and not product_result and kept and is_mere_answer(sentences[kept - 1]):
        kept -= 1
    if all(_COURTESY.fullmatch(plain(sentence)) for sentence in sentences[:kept]):
        return 0, "question" if asked else "statement"
    return kept, None
