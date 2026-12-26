"""Finds wrong counts of the cart in a sentence of the shop's agent (pure; used by
`shop_checks`, which removes product names and amounts first).

A count is a number with a noun such as "items", "units" or "products", or a bare number in
"you have 1 left in your cart". It is judged only where the words round it say that it is a
count of the visitor's present cart, or of the order: the forms are a closed list, and anything
else between them ("2 items *from Audio*", "your cart *will* have 5 items") leaves the sentence
alone. Where the cart is not named beside the count ("that makes 5 items"), the sentence before must
speak of the cart as it is, the visitor must have asked how many items are in it, or, for a count
"in total", the shop's own cart must stand above the words (`Talk`). "Your cart is empty" is a wrong
count of a cart with items. Right is:

- items, articles and units: the quantities added up;
- different products: the number of lines;
- plain "products": either, but the number of lines beside a count of items;
- a bare number, or units "now" or "left": also the quantity of one line, because it can be said
  of the product just spoken of. If the visitor named one product of the cart, only of that one;
- "the 2 items are in your cart", which can be about those just added: no more than all items;
- a number beside an exact product name: the quantity of its line.

All three languages share the patterns, because the agent answers in the visitor's language
whatever the shop is set to.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

NAME, SETTLED = "\ue000", "\ue001"      # a product name, an amount of money (masked)
_THERE = "\ue002"                         # "in there", said of the cart

Lines = Sequence[tuple[str, int]]       # (product name, quantity)


@dataclass(frozen=True)
class WrongCount:
    start: int
    end: int
    right: str      # what the model should know


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(re.sub(r"\s*\n\s*", "", pattern), re.IGNORECASE)


# --- words ----------------------------------------------------------------------------------------

_WORDS: dict[str, int] = {}
for _row in (
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty",
        "zero um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze "
        "dezesseis dezessete dezoito dezenove vinte",
        "cero un dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
        "dieciséis diecisiete dieciocho diecinueve veinte"):
    _WORDS |= {_word: _value for _value, _word in enumerate(_row.split())}
_WORDS |= {"uma": 1, "duas": 2, "una": 1, "uno": 1, "tres": 3, "a single": 1}
_ONE = frozenset({"1", *(w for w, v in _WORDS.items() if v == 1)})
_ARTICLES = frozenset({"un", "una", "um", "uma"})       # also "a", so no quantity beside a name

_NUMBER = (r"(?:(?<![\w.,:/$#×-])\d{1,4}(?![\d\w]|[.,:/-]\d)|\b(?:"
           + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b(?!-(?!item)|\s+total\b))")
_DIFFERENT = r"(?:different|distinct|separate|unique|distint[oa]s?|diferentes?)"
_PLAIN = r"(?:total|whole|individual|single|solo|sola|[úu]nic[oa]s?)"
_THING = {
    "items": r"(?:items?|[íi]tems?|itens|articles?|art[íi]culos?|artigos?)",
    "units": r"(?:units?|unidad(?:es)?|unidades?|pieces?|piezas?|peças?)",
    "products": r"(?:products?|productos?|produtos?)",
    "things": r"(?:things?|cosas?|coisas?)",
}
_KINDS_OF = (r"(?:(?:types?|kinds?|tipos?|clases?) (?:of|de) (?:products?|items?|productos?"
             r"|produtos?|art[íi]culos?|itens|artigos?)|(?:product|item) (?:types?|lines?)|types"
             r"|kinds|tipos|clases)")
# "3 (different) items (different)"; without any noun it is the bare number.
_COUNT = _rx(rf"""(?P<number>{_NUMBER})(?:(?:-|\s+)(?P<before>(?:(?:{_DIFFERENT}|{_PLAIN})\s+)*)
    (?:(?P<kinds>{_KINDS_OF})|(?P<items>{_THING["items"]})|(?P<units>{_THING["units"]})
    |(?P<products>{_THING["products"]})
    |(?P<things>{_THING["things"]}))\b(?P<after>\s+{_DIFFERENT}\b)?
    |\s+(?:of them\s+|de ell[oa]s\s+
    |del[ea]s\s+)?(?P<alone>{_DIFFERENT})\b(?: ones)?(?!\s+\w))?""")
_PORTUGUESE = _rx(r"(?:itens|produtos?|artigos?|coisas?|peças?)$")
_IS_DIFFERENT = _rx(rf"\b{_DIFFERENT}\b")

_TOTAL = (r"(?:(?:in|en|no) total|altogether|in all|ao todo|por todo|overall|combined|ao total"
          r"|(?:contando|sumando) todo"
          r"|(?:contando|somando) tudo|counting everything|(?:a|un|um) "
          r"total (?:of|de)|total)")
_ADVERB = rf"""(?:{_TOTAL}|now|right now|currently|still|already|only|just|exactly|actually
    |at the moment|so far|also|today|here|ahora(?: mismo)?|actualmente|todav[íi]a|a[úu]n|ya
    |s[óo]lo|solamente|exactamente|en este momento|por ahora|hasta ahora|en realidad|tambi[ée]n
    |agora|atualmente|ainda|j[áa]|s[óo]|somente|apenas|exatamente|no momento|neste momento
    |por enquanto|at[ée] agora|na verdade|tamb[ée]m|aqu[íi]|aqui|that is|es decir|o sea|ou seja)"""
_ADVERBS = rf"(?:[\s,]*\b{_ADVERB}\b)*[\s,]*"
_DET = (r"(?:(?:your|this|the|tu|este|el|su|la|esta|teu|seu|o|a|sua|tua)\s+"
        r"(?:current |shopping |updated )?)")
_CART = (r"\b(?:cart|basket|bag|carrito|carro|cesta|bolsa|carrinho|sacola)\b"
         r"(?: actual| atual| actualizado| atualizado)?(?: de (?:la )?compras?)?(?: actual| atual)?"
         r"(?: (?:shown |you see )?above| (?:que ves |de )?arriba| (?:mostrado )?acima)?")
_ORDER = r"\b(?:order|pedido|orden|compra|purchase|encomenda)\b"
_IN = r"\b(?:in|inside|within|on|en|dentro de|dentro del|em|no|na|dentro do|dentro da)\b"
_OF = r"\b(?:of|de|del|do|da)\b"
_IN_CART = rf"(?:{_IN}\s+{_DET}?{_CART}|{_THERE}+)"
_OF_CART = rf"(?:(?:{_IN}|{_OF})\s+{_DET}?{_CART})"
_OF_ORDER = rf"(?:(?:{_IN}|{_OF})\s+{_DET}?{_ORDER})"

# "Your cart … 3 items"
_HOLDS = r"""(?:'s got|has got|has|holds|contains|includes|shows|lists|totals|comes to|adds up to
    |is at|stands at|is up to|is down to|is holding|tiene|contiene|incluye|lleva|muestra|suma
    |(?:queda|qued[óo]|sigue|cuenta|est[áa]|va)\s+con|es de|tem|cont[ée]m|inclui|mostra|soma
    |possui|leva|(?:est[áa]|fica|ficou|continua|segue|conta)\s+com|[ée] de|is|son|s[ãa]o)"""
_YOU_HAVE = r"""(?:you(?:'ve(?: now| already| still)? got|(?: now| still| already
    | currently)* have(?: got)?
    |(?:'re| are)(?: now| currently| about to)? (?:buy(?:ing)?|tak(?:e|ing)|get(?:ting)?
    |order(?:ing)?|ready to order|checking out with|(?:all )?set with|hold(?:ing)?|at)|(?:'ll
    | will)? (?:find|see))
    |encuentras|encontrar[áa]s|ver[áa]s
    |cuentas con|est[áa]s con|te quedas(?:te)? con|vas con|sumas|acumulas|sigues con
    |voc[êe] (?:possui|encontra|ver[áa]
    |continua com
    |segue com)|(?:te )?llevas|tienes|est[áa]s (?:comprando|llevando|pidiendo)|vas a (?:llevar
    |comprar|pedir)|te qued[ao]n?|usted tiene|le quedan?|voc[êe](?: agora| j[áa]| ainda)* (?:tem
    |leva
    |vai (?:levar|comprar|pedir)|est[áa] (?:levando|comprando|pedindo|com)|ficou com|fica com)
    |tens)"""
# These may also be said of one product: "the mouse has 2 units in your cart".
_IT_HAS = r"(?:has|tiene|tem|lleva|leva|est[áa]\s+com|est[áa]\s+con|com|con|with)"
_THERE_ARE = r"""(?:there(?:'s| is| are)|there exist|that's|that makes|(?:that )?leaves|leaving
    |dejando|deixando|contamos|(?:brings|takes
    |puts|leaves) you (?:to|at|with)
    |there should be|we(?:(?: now| still| currently)? have|'ve got| count)|it's|d[áa]|deu
    |(?:continua
    |segue|ficou|fica) com|(?:they )?make
    |somam|total (?:is|es|[ée])(?: de)?|existen?|existem
    |i (?:see|count(?:ed)?)|cont[ée]|contei|hay|son|suman|est[áa]n?|quedan?|qued[óo]|van?|veo
    |cuento|tenemos|h[áa]|s[ãa]o
    |est[ãa]o|ficam?|ficou|ficaram|restam?|sobram?|sobrou|temos|vejo|conto)"""
_FINDS = _rx(r"find|see|enc(?:ue|o)ntra|ver[áa]")      # also said of the shop's products
_LEFT = _rx(r"""\b(?:left|remaining|remains?|still|now|already|ahora|todav[íi]a|a[úu]n|ya|qued\w+
    |restantes?|agora|ainda|j[áa]|rest\w+|sobr\w+|fic\w+)\b""")

# What may follow a count of the whole cart. Another word would narrow it: "2 items from Audio".
_READY = r"""(?:left|remaining|restantes?|waiting|sitting|in stock|en stock|em estoque|saved
    |selected|ready|guardad[oa]s
    |seleccionad[oa]s
    |selecionad[oa]s|list[oa]s|pront[oa]s|agregad[oa]s|a[ñn]adid[oa]s|adicionad[oa]s|added)"""
_DONE = _rx(r"\b(?:added|agregad|a[ñn]adid|adicionad)")
_VALUE = rf"""(?:for|por|worth|valued at
    |(?:with|for|por|no|con|com)(?: an?| un| um)? val(?:ue|or) (?:of|de)|at|totall?ing|coming to
    |which come to|that (?:total|(?:come
    |add up) to)
    |(?:que |, )?(?:suman|somam|sumando|somando|totaliza\w*))
    \s+(?:(?:a|un|um)\s+)?(?:(?:sub)?total\s+(?:of|de)\s+)?{SETTLED}"""
_SHIPPING_TOO = r"""(?:with|con|com)\s+(?:an? |un |um |el |o )?(?:free |sub)?(?:total|shipping
    |delivery|env[íi]o|frete|entrega)"""
_TO_ORDER = (r"(?:to (?:order|check ?out|buy)|for checkout"
             r"|para (?:pedir|comprar|finalizar|confirmar|(?:o|el|la|tu|seu) (?:pedido|compra)))")
_SPREAD = rf"""(?:(?:spread |split )?(?:of|from|across|in|over)|(?:repartid\w+ |divid\w+
    |distribu\w+ )?(?:de|en|em|entre))\s+(?:{_NUMBER}|{_DIFFERENT})"""
_AND = (r"(?:and|y|e|but|pero|mas|so|as[íi] que|ent[ãa]o|plus|because|since|as|while|now that"
        r"|ahora que|agora que|porque|ya que|pues|pois|j[áa] que|after|depois|ap[óo]s|despu[ée]s"
        r"|tras|m[áa]s el|mais o|including|incluindo|inclu[íi]d[oa]s?|incluyendo"
        r"|instead of|rather than|en vez de|en lugar de|em vez de)")
_END = rf"""(?:\s*(?:$|[.,;:!)(…—–|]|-\s)|\s+(?:{_AND}\b|{_VALUE}|{_SHIPPING_TOO}\b|{_TO_ORDER}\b
    |{_SPREAD}\b))"""
_THAT_YOU_HAVE = r"(?:(?:that )?you have|(?:los |las )?que (?:tienes|llevas|hay)|que voc[êe] tem)"
_MORE_OF_IT = (rf"(?:[\s,]*(?:\b(?:{_ADVERB}|{_READY}|{_TO_ORDER}|{_THAT_YOU_HAVE}"
               rf"|in it|in there|dentro)\b|{_THERE}+))*")
_REST = _rx(rf"{_MORE_OF_IT}(?:\s*{_OF_CART}|\s*{_OF_ORDER})?{_MORE_OF_IT}{_END}")
_REST_IN_CART = _rx(rf"""{_MORE_OF_IT}\s*(?:(?:(?:are|remain|stay|est[áa]n|quedan|siguen|est[ãa]o
    |restam|ficam)
    (?: {_READY})?\s+)?(?P<cart>{_IN_CART})
    |(?P<order>{_IN}\s+{_DET}?{_ORDER})){_MORE_OF_IT}(?:{_END}|\s+(?P<sum>{_VALUE}))""")
_REST_IS_SAID = _rx(r"\s+(?:is|was|has|comes?|suma|soma|ya|j[áa]|est[áa]|qued[óo]|fue|foi|ficou)\b")
_NARROWS = _rx(r"""\s*,?\s*(?:that|which|with|without|sin|sem|under|over|below|above|from|priced
    |costing|for|you|que|con|com|de|por debajo|abaixo|acima|menores|para)\b""")
_COMES_TO = _rx(r"""\s+(?:come|comes|add up|total|cost|are|ship|suman?|somam?|cuestan|custam
    |est[áa]n
    |est[ãa]o|totalizam?|totalizan?|d[ãa]o|son|s[ãa]o)\b""")
_TOTAL_NEAR = _rx(rf"\b{_TOTAL}\b")

# Between two counts that belong together: "4 items, 3 different products, 4 units in total".
# It gives nothing back ("*+"): "in total" can also be read as two words, so time would explode.
_LINK = _rx(rf"""(?:[\s,(—–]|{_IN_CART}|\b(?:{_ADVERB}|of|from|across|in|over|de|en|em|entre|with
    |con|com|and|y|e
    |making|making up|sendo|siendo|being|spread|split|repartid\w+|divid\w+|distribu\w+|somando
    |sumando|que suman
    |que somam|son|s[ãa]o|for|para)\b)*+""")

# Forms before the count, each up to the number.
_CART_HAS = _rx(rf"""(?P<within>(?:{_IN}|{_OF}|\bto\b|\ba\b|\bwith\b|\bao\b|\bal\b)\s+)?
    (?:{_DET})?(?P<cart>{_CART}|{_DET}{_ORDER})(?:,?\s+(?:which|que)\b)?{_ADVERBS}
    {_HOLDS}{_ADVERBS}$""")
# "Your cart consists of 3 items": whatever is said, but for the words of `_NOT_NOW`.
_CART_SOMEHOW = _rx(rf"""(?P<within>(?:{_IN}|{_OF}|\bto\b|\ba\b|\bwith\b|\bao\b|\bal\b)\s+)?
    (?:{_DET})?(?P<cart>{_CART}|{_DET}{_ORDER})(?P<words>(?:[\s,]+[\w']+){{1,6}})\s*$""")
_NOT_NOW = _rx(r"""\b(?:had|was|were|wasn't|will|would|could|can|may|might|should|must|used
    |(?<!gone )(?<!is )(?<!went )(?<!made )up|by
    |hasta|at[ée]|going|m[íi]nim\w+|pode\w*|pued\w+|podr\w+|permit\w+
    |admit\w+|allow\w*|accept\w*|acept\w+|aceit\w+|vai|vamos|not|never|no
    |n[ãa]o|nunca|jam[áa]s|\w+n't|\w+'ll|\w+'d|i|i've|we|if|when|once|si|cuando|quando|and|or|y|e
    |o|u
    |ou|than|from|between|entre|for|with|room|space|limit|about|around|roughly|almost|nearly
    |approximately|least|most|over|under|below|above|fewer|less|more|another|other|each|every|per
    |these|those|both|any|next|first|espa[cç]\w+|l[íi]mite|casi|quase|unos|uns|cerca|aprox\w*
    |m[áa]s
    |mais|menos|estos|esos|esses|estes|otros|outros|cada|que|that|which|page|p[áa]gina|desde
    |miss\w*|need\w*|lack\w*|los[et]\w*|chang\w+|updat\w+|replac\w+|receiv\w+|remov\w+|add\w*|put
    |gets?
    |match\w*|go|goes|recommend\w*|suggest\w*|falt\w+|perd\w+|necesit\w+|precis\w+|cambi\w+
    |actualiz\w+|atualiz\w+|recib\w+|receb\w+|agreg\w+|a[ñn]ad\w+|adicion\w+|coloc\w+|puse|puso
    |quit\w+
    |tir\w+|elimin\w+|sac\w+|recom\w+|sugier\w+|sugir\w+|combin\w+|teve|tuvo|hubo|foi|fue|foram
    |fueron
    |held|contained|included|start\w*|beg[au]n|empez\w+|comen[zcç]\w+|come[çc]\w+|inici\w+
    |era|eram|eran|ten[gh]a\w*|(?!todav[íi]a\b)\w+(?:[íi]a[ns]?|ab[ae]n?|r[áã]o?|rán|[aei]ria[ms]?
    |ava[ms]?
    |inha[ms]?|i[óo]|r[ãa]o))\b""")
# The same for "you … 3 items in your cart".
_SOMEHOW = _rx(r"""[\s¡]*(?:you|we|there|that|this|it|usted|has|eso|esto|voc[êe]|isso|assim)\b
    (?P<words>(?:[\s,]+[\w']+){1,5})\s*$""")
_OF_SOME = _rx(r"""\b(?:counts? as|cover\w*|appl(?:y|ies)|affect\w*|fits?|suits?|connect\w*
    |work\w*|\w+ed|lets?
    |cubr\w*|cobre\w*|aplic\w*|afect\w*|afet\w*|conect\w*|sirv\w*|serv\w*|vale|chose|like|want
    |\w+[ae]ste|the|of|to|los|las|os|as|my|two|same|ordered|bought|eleg\w*|escolh\w*
    |compr\w*)\b""")
_CART_LABEL = _rx(rf"""(?P<cart>{_CART}|{_DET}{_ORDER})(?:\s+(?:total|items?))?
    \s*[:(=–—-]+\s*{_ADVERBS}$""")
_CART_WITH = _rx(rf"""(?P<cart>{_CART}|{_DET}{_ORDER}),?\s+(?:of|with|with|con|com|de|(?:is
    |was) for
    |(?:es|[ée]) de){_ADVERBS}(?:(?:all|todos (?:os|los))\s+)?$""")
_BRINGS_CART = _rx(rf"""\b(?:brings|takes|puts|gets|leaves|makes|deja|lleva|sube|deixa
    |leva)\s+{_DET}?
    (?P<cart>{_CART}|{_ORDER})(?:\s+(?:up|down))?\s+(?:to|at|with|con|com|en|em|a
    |para){_ADVERBS}$""")
_IN_CART_ARE = _rx(rf"""(?P<cart>{_IN_CART})[\s,:]*{_ADVERBS}[:\s]*
    (?:(?:{_YOU_HAVE}|{_THERE_ARE}|(?P<has>{_IT_HAS})){_ADVERBS})?$""")
_HAVE_IN_CART = _rx(rf"""(?<!\w)(?:{_YOU_HAVE}|{_THERE_ARE}){_ADVERBS}(?P<cart>{_IN_CART}|{_IN}\s+
    {_DET}?{_ORDER}){_ADVERBS}$""")
_SO = r"(?:and|y|e|so|as[íi] que|ent[ãa]o)"
_IT_HOLDS = (rf"(?:(?:(?:it|ele|ela|[ée]l)\s+)?{_HOLDS}|with|there are|you have|tienes|con|hay"
             rf"|voc[êe] tem|com|h[áa])\b{_ADVERBS}")
_LATER = _rx(rf"""(?P<cart>{_CART})(?=(?P<between>[^.;!?]{{0,60}}?)
    (?:[,:;()–—]+\s*(?:{_SO}\b\s*)?{_ADVERBS}
    (?:{_IT_HOLDS})?|\s{_SO}\s+{_ADVERBS}{_IT_HOLDS})$)""")
_HAVE = _rx(rf"""(?<!\w)(?:(?P<you>{_YOU_HAVE})|{_THERE_ARE}|(?P<has>{_IT_HAS})){_ADVERBS}$""")
_ONLY_ADVERBS = _rx(rf"[\s¡]*{_ADVERBS}$")
_THE = _rx(r"""\b(?:all(?: of)?(?: the| your)?|the|todos (?:los|os|tus|seus)|los|las|os|dos|das
    |(?<!count )(?<!counts )as|your|tus|sus|seus|suas|teus)\s+$""")
_NUMBER_OF = _rx(rf"""\b(?:{_THING["items"]}|{_THING["units"]}
    |(?P<products>{_THING["products"]}))\b(?P<different>\s+{_DIFFERENT})?\s+
    {_OF_CART}(?:\s+(?:is|are|es|son|[ée]|s[ãa]o)\b|\s*[:=])+{_ADVERBS}(?P<number>{_NUMBER})
    (?=\s*(?:$|[.,;!)])|\s+{_TOTAL})""")

# What makes a count one of another cart: a condition, a report, a denial, an offer.
_HARD = re.compile(r"[;.!?…]\s|\b(?:but|pero|mas|however|sino|now that|aunque|though)\b",
                   re.IGNORECASE)
_SOFT = re.compile(r"[,:;()—–]|[.!?…]\s|\s-\s|\b(?:and|y|e|so|because|así que|então|porque)\b"
                   r"(?!\s+\d)", re.IGNORECASE)
_IF = _rx(r"""\b(?:(?:if|when|whenever|once|until|unless|whether|in case|suppose|si|cuando
    |hasta que|en cuanto(?! a\b|\s*$)|una vez que|caso|quando|assim que|at[ée] que)\b
    |se (?=voc[êe]\b|o\b|a\b|seu\b|eu\b|quis|adic|tir|rem|incl|coloc|for\b))""")
_ANOTHER = (r"(?:another|one more|\d+ more|two more|otr[oa]s?|un[oa]? más|\d+ más|outr[oa]s?|"
            r"mais (?:uma?|\d+)|uma? a mais)")
_CHANGE = _rx(rf"""\b(?:add|adds|remove|take|put|drop|delete|agreg\w+|a[ñn]ad\w+|sumas?|sumamos
    |quit\w+
    |sac[ao]s?|pon\w+|elimin\w+|adicion\w+|coloc\w+|inclu\w+|tir\w+|remov\w+|{_ANOTHER})\b""")
_ADDING = _rx(rf"""(?<!after )(?<!al )(?<!ao )(?<!tras )(?<!después de )(?<!depois de )\b(?:adding
    |removing|taking out|agregar\w*|a[ñn]adir\w*|quitar\w*|adicionar|remover|tirar|colocar
    |(?:with|con|com) {_ANOTHER})\b|^\W*(?:(?:just|only|s[óo]lo|apenas)\s+)?{_ANOTHER}\b""")
# "Besides the hub, you have 2 items": the rest of the cart.
_BUT_FOR = _rx(rf"""\b(?:besides|apart from|aside from|other than|except(?: for)?|excluding|without
    |(?:without|not) counting|adem[áa]s de|aparte de|fuera de|salvo|excepto|sin(?: contar)?
    |al[ée]m d[eo]
    |fora|sem(?: contar)?|exceto|tirando)(?:l\b|\s+(?:the|that|those|el|la|los|las|es[eao]s?|o|a
    |os|as)\b
    |\s*{NAME})|\bal[ée]m d[oa]s?\b""")
_SAID = _rx(r"""\b(?:said|says?|saying|told|tell|wrote|claimed|stated|mention\w*|dij\w+|decir|dice
    |mencion\w+|escrib\w+|diss\w+|dizer|falei|falou|escrev\w+|not|no es|no creo|n[ãa]o|nunca|never
    |would|will|could|can|may|might|let me|want|podr[íi]a\w*|puedo|puedes|posso|pode|vou|voy a
    |\w+r[íi]a(?:s|n|m|mos)?
    |quiero|quieres|quer|once|earlier|before|previously|antes|anteriormente|previous|last)\b
    |n't\b""")
# "I can confirm that your cart has …": what follows is said now.
_CONFIRM = _rx(r"""\b(?:(?:i )?can|let me|puedo|posso)\s+(?:also |tambi[ée]n |tamb[ée]m )?
    (?:confirm\w*|tell you|see|say|decir(?:te|le)?|ver|asegurar\w*|dizer|afirmar|garantir)\b""")
_FILTER = _rx(rf"""\b(?:under|below|less than|over|above|between|menos de|m[áa]s de|por debajo de
    |por encima de|entre|hasta|at[ée]|abaixo de|acima de|mais de|up to|from)\s+
    (?:los |os )?{SETTLED}""")

# A question asks; what stands before it is still said.
_ASKS = r"""(?:shall|should|do|does|did|is|are|would|want|can|could|may|ready|what|which|how
    |anything
    |need|right|correct|ok(?:ay)?|yes|quer|deseja|posso|podemos|certo|est[áa]|gostaria|prefere
    |precisa|o que|qual|vamos|confirma\w*|tudo|quieres|deseas|puedo|hacemos|te|lo|seguimos)\b"""
_STARTS_ASKING = _rx(rf"[\W_]*{_ASKS}")
_QUESTION = _rx(rf"(?:[,;:—–(]|\s-|\b(?:and|so|e|y|ent[ãa]o)\b)\s*{_ASKS}[^,;:—–(]*$")

# "2 Smart Home Hub, 1 …"
_UNITS_OF = r"(?:\s+(?:units? of(?: the)?|unidad(?:es)? del?|unidades? d[eoa]))?"
_BESIDE_NAME = _rx(rf"""(?P<number>{_NUMBER})\s*(?:[×x]\s*)?(?:{_UNITS_OF}\s+)?
    (?P<name>{NAME}+)""")
_BESIDE_WORDS = _rx(rf"""{_NUMBER}(?:\s+(?!(?:and|y|e)\b)[\w-]+){{1,4}}
    (?=\s*[,;]|\s+(?:and|y|e)\s)""")
_LIST_COMMA = _rx(r"\s*(?:[,;]\s*(?:(?:and|y|e)\s+)?|(?:and|y|e)\s+)")
_LIST_START = _rx(rf"(?:{_MORE_OF_IT}(?:\s*{_OF_CART})?{_MORE_OF_IT})\s*[:(–—-]\s*")

# Small ones for the judge.
_LINKED_COUNT = _rx(rf"{_LINK.pattern}{_NUMBER}")
_NEXT_COUNT = _rx(rf"{_LINK.pattern}{_COUNT.pattern}")
_AND_NUMBER = _rx(rf"\s+(?:and|y|e)\s+{_NUMBER}")
_NAMED_NEXT = _rx(rf",\s*(?:(?:the|your|el|la|tu|o|a|seu|sua)\s|{NAME})")
_QUANTITY = _rx(r"\b(?:total )?(?:quantity|cantidad|quantidade)(?: total)? (?:of|de)$")
_MORE_THAN = _rx(r"\s+(?:more|less|fewer|extra|m[áa]s|mais|menos|a mais|a menos|too many)\b")
# "The $289.96 total is for 4 items", "free shipping on your 4 items".
_TOTAL_IS_FOR = _rx(rf"""\b(?:total\b[^.;:!?,]{{0,20}}\b(?:is for|covers
    |(?:es|[ée]) (?:de|por|para))|{_CART} total (?:is|comes to) {SETTLED}+ for
    |total d(?:el|[eo] (?:tu |seu )?)\s*{_CART} (?:es|[ée]) {SETTLED}+ (?:por|para)){_ADVERBS}$""")
_COSTS = _rx(r"\b(?:total|shipping|delivery|env[íi]o|frete|entrega)\b")
_LINK_TO_LIST = _rx(r"\s*,\s*")
_ADDED_TO = _rx(r"\b(?:add|agreg|adicion)\w*\b")
_OF_ONE = _rx(rf"""\s+(?:of|de)\s+(?:one|un|um|uno|the same|el mismo|o mesmo)\s+
    (?:{_THING["products"]}|{_THING["items"]})\b""")
# "Added to your cart: 2 items" is about what was added, "added the hub to your cart: 4 items" not.
_JUST_PUT = _rx(rf"""\b(?:added|adds?|put|placed|agreg\w+|a[ñn]ad\w+|pus[eo]|adicion\w+|coloquei
    |coloc\w+|inclu[íi]d?\w*)\s+(?:in|into|to|a|al|ao|[àa]|en|em|no|na)\s+{_DET}?{_CART}\W*$""")
_OF_THAT = _rx(r"\b(?:de|of|from|del) [^,]*$")
_BEFORE_NOW = _rx(r"\b(?:before|earlier|antes|previously)\b\W*$")

# "Your cart is empty", "There is nothing in your cart", "Your cart has no items".
_NO = r"(?:no|zero|n[ãa]o|nenhum|ning[úu]n|any|0|cero)"
_NOTHING = rf"""(?:(?:nothing|anything|nada)|(?:{_NO}\s+)?(?:{"|".join(_THING.values())}))"""
_EMPTY = _rx(rf"""(?:{_DET}{_CART}{_ADVERBS}(?:'s|is|(?:seems|appears|looks)(?: to be)?
    |parece(?: estar)?|est[áa]|(?:se )?qued[óao]|fic(?:a|ou)
    |se enc(?:ue|o)ntra|s[ei]gue|contin[úu]a)
    {_ADVERBS}(?:(?:complete(?:ly|mente)|completamente|total(?:ly|mente)|perfectly)\s+)?
    (?:empty|vac[íi][oa]|vazi[oa]|zerad[oa])
    |(?:leaves|have|deja|dejó|deixa|deixou|tienes|tem|est[áa] com)\s+(?:{_DET}{_CART}\s+
    (?:empty|vac[íi][oa]|vazi[oa])|(?:an|un|una|um|uma)\s+(?:empty\s+{_CART}
    |{_CART}\s+(?:vac[íi][oa]|vazi[oa])))
    |{_DET}{_CART}{_ADVERBS}(?:(?:has|contains|holds)\s+(?:no\s+(?:{"|".join(_THING.values())})
    |nothing)|(?:doesn't|does not)\s+(?:have|contain|hold)\s+(?:any\s+
    (?:{"|".join(_THING.values())})|anything)|(?:no|n[ãa]o)\s+(?:tiene|contiene|tem|cont[ée]m|possui)
    \s+{_NOTHING})(?:\s+(?:in it|a?dentro|{_THERE}+))?
    |(?:you haven't|you have not)\s+(?:added|put)\s+(?:anything
    |any\s+(?:{"|".join(_THING.values())}))\s+(?:to|in)\s+{_DET}{_CART}
    |\b(?:no|n[ãa]o)\s+(?:has )?(?:agregado|a[ñn]adido|puesto|agregaste|a[ñn]adiste|pusiste
    |adicionou|colocou)\s+{_NOTHING}\s+(?:a|al|en|ao|no|na)\s+{_DET}?{_CART}
    |^\W*(?:(?:nothing|nada)|(?:no|nenhum|ning[úu]n)\s+(?:{"|".join(_THING.values())}))
    (?:'s|\s+(?:is|are))?\s+{_IN_CART}
    |(?:(?:there(?:'s| is| are)|you(?:'ve got| have| currently have)){_ADVERBS}(?:no\s+
    (?:{"|".join(_THING.values())})|nothing)|(?:there (?:isn't|aren't)|you don't have)\s+(?:any\s+
    (?:{"|".join(_THING.values())})|anything)|\b(?:no|n[ãa]o)\s+(?:hay|tienes|h[áa]|tem)\s+
    {_NOTHING}){_ADVERBS}{_IN_CART})(?={_ADVERBS}(?:\byet\b)?{_END})""")

# What a sentence says of the cart for the one after it. An offer or a condition is about another
# cart, and after "I added 2 items to your cart" the words "that's 2 items" can be about those.
_OFFERS = _rx(rf"""\b(?:would|will|could|can|may|might|let me|shall|should|want|like|need
    |quer(?:es|o|ia|ías?)?|quier\w+|gostaria|deseas?|deseja|puedo|puedes|podr[íi]a\w*|posso|pode
    |podemos|vou|voy a|{_ANOTHER})\b|\w'll\b|\w'd\b""")
_PUT_IN = _rx(r"""\b(?:added|adding|removed|took|taken|put|agreg\w+|a[ñn]ad\w+|quit\w+|sac[óo]
    |saqu[ée]|pus[eo]|adicion\w+|coloquei|colocou|remov\w+|tirei|tirou|elimin\w+|inclu[íi]\w*)\b""")
_THEIRS = _rx(rf"{_CART}")
_HOW_MANY = _rx(rf"""\b(?:how many|cu[áa]nt[oa]s|quant[oa]s)\s+(?P<different>{_DIFFERENT}\s+)?
    (?:(?P<products>{_THING["products"]})|{_THING["items"]}|{_THING["units"]}|{_THING["things"]})
    (?:\s+(?P<after>{_DIFFERENT}))?\b""")
_ENOUGH = _rx(rf"\b(?:{_TOTAL}|now|ahora|agora)\b")
_STOCKED = _rx(r"\b(?:in stock|en stock|em estoque)\b")

# The forms that need such a sentence, or the shop's cart in the same message: "that makes 5
# items", "in total there are 5 items", "it has 5 items", or no more than the count.
_THAT_IS = _rx(rf"""[\s¡(]*{_ADVERBS}(?:(?:(?P<it>it|ele|ela|[ée]l)|they|this|that|eso|esto
    |ellos|isso|isto|the total|the count|el total|o total|all)\b{_ADVERBS})?(?:{_HOLDS}|{_THERE_ARE}
    |{_YOU_HAVE}|we're|you're looking|es|[ée]|makes|comes? to|hacen?|cont[áa]m)?{_ADVERBS}
    (?:\b(?:at|for|por|de)\s+)?:?\s*$""")
_TOTAL_ITEMS = _rx(rf"""\W*(?:(?:the|el|o)\s+)?(?:(?:(?:total|number|count|n[úu]mero)\s+
    (?:of\s+|de\s+)?)+(?:{_THING["items"]}|{_THING["units"]})|{_THING["items"]}\s+(?:count|total))
    (?:\s*:|\s+(?:is|es|[ée]))\s*""")
_ANSWERS = _rx(rf"[\s¡]*(?:{_THERE_ARE}|{_YOU_HAVE}|{_HOLDS})?{_ADVERBS}$")

# Others that say what the cart holds.
_ALL_OF = _rx(r"\b(?:all|todos|todas)\s+$")
_YOURS_ARE_IN = _rx(rf"""\s+(?:of|de|dos|das)\s+(?:your|the|tus|los|las|seus|suas|os|as)\s+
    (?:{"|".join(_THING.values())})\s+(?:are|est[áa]n|est[ãa]o)
    {_MORE_OF_IT}\s*{_IN_CART}{_END}""")
_YOURS_ARE = _rx(rf"""\s+(?:are|est[áa]n|est[ãa]o){_ADVERBS}{_IN_CART}{_END}""")
_YOUR = _rx(r"\b(?:your|tus|sus|seus|suas|teus)\s+$")
_YOU_ADDED = _rx(rf"""(?:\byou(?:'ve| have)?{_ADVERBS}(?:added|put|placed|chosen|picked|selected)
    |\bhas{_ADVERBS}(?:agregado
    |a[ñn]adido|puesto|elegido)|\b(?:agregaste|a[ñn]adiste|pusiste
    |elegiste)|\bllevas (?:agregad|a[ñn]adid)[oa]s
    |\bvoc[êe]{_ADVERBS}(?:adicionou|colocou|escolheu|p[ôo]s)){_ADVERBS}$""")
_TO_THE_CART = rf"\b(?:to|in|into|a|al|ao|[àa]|en|em|no|na)\s+{_DET}?{_CART}"
_SO_FAR = (rf"(?:{_TOTAL}|so far|until now|up to now|hasta (?:ahora|el momento)|at[ée] "
           r"(?:agora|o momento))")
_ALL_THERE = (rf"[\s,]*(?:(?:and|y|e)\s+(?:they(?:'re| are)|est[áa]n|est[ãa]o)\b{_ADVERBS})?"
              rf"(?:all\s+|tod[oa]s\s+)?{_IN_CART}")
_IN_ALL = _rx(rf"(?:[\s,]*(?:{_TO_THE_CART}|\b{_SO_FAR}\b))*(?:{_ALL_THERE})?{_END}")
_TO_CART = _rx(_TO_THE_CART)
_SAID_SO_FAR = _rx(rf"\b{_SO_FAR}\b")
_ORDER_WOULD = _rx(rf"""(?:{_SO}\s+)?{_ADVERBS}(?:placing\s+)?{_DET}(?:whole\s+)?{_ORDER}
    (?:\s+(?:would|will|is going to)
    (?:\s+(?:be|have|include|contain|cover|come (?:to|with)))?|'d be|'ll be
    |\s+(?:ser[íi]?[áa]|va a ser|vai ser|tendr[íi]?[áa]|ter[íi]?[áa]|incluir[íi]?[áa]|va a tener
    |vai ter|quedar[íi]?[áa] (?:con|en)|ficar(?:ia|[áa]) (?:com|em)))
    (?:\s+(?:for|of|de|por|para))?{_ADVERBS}$""")
_ORDER_NOW = _rx(rf"""\W*(?:if|when|si|se|quando|cuando)\s+(?:you\s+|voc[êe]\s+)?(?:
    (?:want|like|wish) to\s+|quieres\s+|deseas\s+|quiser\s+|quer\s+)?(?:order
    |check out|buy|pedir|pides|comprar|finalizar)
    {_ADVERBS}(?:like this|as it is|así|assim)?\W*""")
_WITH = _rx(r"\b(?:with|without|plus|con|sin|com|sem|then|entonces|a[íi])\b")
_SHIPS = _rx(r"""\b(?:shipping|delivery|env[íi]o|frete|entrega)(?:\s+(?:is|es|[ée]))?
    (?:\s+(?:free|gratis|gr[áa]tis|gratuit[oa]))?\s+(?:on|for|en|por|para|de|em|nos|dos|nas|das)\s+
    (?:all\s+)?(?:(?:the|your|los|las|tus|os|as|seus)\s+)?$""")
_IS_FREE = _rx(r"\s+(?:is|es|[ée]|sale|sai)\s")
_DOWN_FOR = _rx(rf"\b(?:we|i)(?:'ve got| have(?: got)?) you(?: down)? (?:for|at){_ADVERBS}$")
_IN_THERE = _rx(r"""\b(?:in there|inside it|in it|ah[íi] dentro|all[íi] dentro|ah[íi]|aí|all[íi]
    |en él
    |en ella|lá dentro|lá|nele|nela)\b""")

_PIECE_END = re.compile(r"[.!?…]+[\"'”’»)]*\s+")

_CLOSE = 30      # characters before a count in which "in total" belongs to it
_NEAR = 160      # characters before and after a count that can say what it counts


# --- the check ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Talk:
    """What the words so far are about, for the sentence that follows them."""

    of_cart: bool = False
    in_total: bool = False      # only a count "in total" or "now" is clearly of the whole cart
    just_put: bool = False      # they say that something was put in or taken out
    how_many: str = ""          # they ask how many there are: "items", "products" or "lines"
    offered: bool = False       # they are about a cart as it could be


@dataclass(frozen=True)
class _Found:
    """A count the sentence gives for the whole cart (`of` = "cart"), order or either."""

    start: int
    end: int
    value: int
    kind: str           # "items" | "units" | "products" | "things" | "lines" | "bare"
    of: str
    one_line: bool      # it can also be the quantity of one line
    beside: str = ""    # the kind of the count it is linked with
    at_most: bool = False       # it can be a part of the cart


def _value(word: str) -> int:
    return int(word) if word.isdigit() else _WORDS[word.casefold()]


def _kind(match: re.Match[str]) -> str:
    if match["kinds"] or match["after"] or match["alone"] or (
            match["before"] and _IS_DIFFERENT.search(match["before"])):
        return "lines"
    return next((k for k in ("items", "units", "products", "things") if match[k]), "bare")


def _pieces(text: str) -> Iterable[tuple[int, str]]:
    """The sentences in `text`, each with its place."""
    start = 0
    for end in _PIECE_END.finditer(text):
        yield start, text[start:end.end()]
        start = end.end()
    if text[start:].strip():
        yield start, text[start:]


def _without_quotes(text: str) -> str:
    return re.sub(r"[\"“”«][^\"“”»]*[\"“”»]", lambda m: SETTLED * len(m.group()),
                  text.replace("’", "'"))


def _talk_after(piece: str, talk: Talk) -> Talk:
    asks = "?" in piece
    if _IF.search(piece) or _OFFERS.search(piece) or (asks and _CHANGE.search(piece)):
        return Talk(offered=True)
    how_many = ""
    if asks and (m := _HOW_MANY.search(piece)):
        how_many = "lines" if m["different"] or m["after"] else (
            "products" if m["products"] else "items")
    if _THEIRS.search(piece):
        put = not asks and bool(_PUT_IN.search(piece))
        return Talk(True, put, put, how_many)
    if len(re.findall(r"\w+", piece)) <= 3 and NAME not in piece:
        return talk     # "Done!"
    return Talk()


def talk_after(text: str, talk: Talk, *, is_item: bool = False) -> Talk:
    """What the sentence after `text`, a sentence with masked names and amounts, can be about.
    A line of a list belongs to what stands above it."""
    for _, piece in _pieces(_without_quotes(text)):
        after = _talk_after(piece, talk)
        talk = after if after.of_cart or not is_item else talk
    return talk


def talk_of_visitor(text: str) -> Talk:
    """The answer to "how many items are in my cart?" can be a number alone."""
    # A visitor often leaves out the question mark.
    piece = _without_quotes(text) + "?"
    talk = _talk_after(piece, Talk())
    return talk if talk.how_many else Talk()


def _spoken_part(text: str) -> str:
    """The sentence without its question."""
    if "?" not in text:
        return text
    if "¿" in text:
        return text[:text.index("¿")]
    asks = _QUESTION.search(text[:text.rindex("?")])
    if asks is None or _STARTS_ASKING.match(text):
        return ""
    return text[:asks.start() + 1]


class _CountJudge:
    """Judges the counts of one sentence, `text`, in which names and amounts are masked.

    `names` gives the exact name that starts at a position. `categories` finds a category of the
    shop. `spoken_of` is the one product of the cart that the visitor named, if any."""

    def __init__(self, text: str, names: dict[int, str], categories: re.Pattern[str], cart: Lines,
                 orders: Sequence[Lines], spoken_of: str | None, talk: Talk):
        self.talk = talk
        if talk.of_cart and not talk.in_total or _THEIRS.search(text):
            text = _IN_THERE.sub(lambda m: _THERE * len(m.group()), text)
        self.text = _spoken_part(text)
        self.names, self.categories, self.spoken_of = names, categories, spoken_of
        self.cart, self.orders = cart, [o for o in orders if o]

    def wrong(self) -> list[WrongCount]:
        found = self._counts()
        out = []
        for count in found:
            carts = self._carts(count.of)
            if carts and not any(self._fits(count, lines) for lines in carts):
                out.append(WrongCount(count.start, count.end, _told(carts[0], count.of)))
        for start, end, name, value, of in self._beside_names(found):
            carts = self._carts(of)
            if carts and all(sum(q for n, q in lines if n == name) != value for lines in carts):
                out.append(WrongCount(start, end, _told(carts[0], of)))
        if self.cart and (m := _EMPTY.search(self.text)) and not self._is_of_another_cart(
                m.start(), m.start(), ""):
            out.append(WrongCount(m.start(), m.end(), _told(self.cart, "cart")))
        return sorted(set(out), key=lambda w: w.start)

    def _carts(self, of: str) -> list[Lines]:
        """What a count is compared with. After an order the cart is empty, and the words can
        still be about what was in it."""
        if of == "order":
            return [c for c in (self.cart, *self.orders) if c]
        if self.cart:
            return [self.cart]
        return list(self.orders) or ([self.cart] if of == "cart" else [])

    def _fits(self, count: _Found, lines: Lines) -> bool:
        total = sum(q for _, q in lines)
        if count.at_most:
            return count.value <= total
        if count.kind == "lines":
            return count.value == len(lines)
        if count.kind == "products" and count.beside:       # "4 products, 3 different"
            return count.value == (total if count.beside == "lines" else len(lines))
        if count.kind in ("products", "things"):
            return count.value in (total, len(lines))
        if count.one_line:
            about = [q for n, q in lines if n == self.spoken_of] or [q for _, q in lines]
            return count.value in (total, *about)
        return count.value == total

    # which numbers count the cart

    def _counts(self) -> list[_Found]:
        out: list[_Found] = []
        end_of_last = -1
        for match in _COUNT.finditer(self.text):
            if match["number"].casefold() == "dos" and _PORTUGUESE.search(match.group()):
                continue        # "o total dos produtos"
            kind = _kind(match)
            if kind == "bare" and _value(match["number"]) > 99:
                continue
            before = self.text[max(0, match.start() - _NEAR):match.start()]
            after = self.text[match.end():match.end() + _NEAR]
            of = one_line = None
            linked = out and end_of_last == out[-1].end and kind not in ("bare", out[-1].kind) and (
                _LINK.fullmatch(self.text[end_of_last:match.start()]))
            if linked and match["number"].casefold() in _ONE and _AND_NUMBER.match(after):
                continue        # "2 units of one product and 1 each of two others"
            if out and kind == "units" and _OF_ONE.match(after):
                continue        # "4 items: 2 units of one product and …"
            if linked and _REST.match(after):
                of, one_line = out[-1].of, False
            elif form := (self._form(before, after, kind, match)
                          or self._plain_form(before, after, kind)):
                of, one_line, start = form
                # "I added a second hub to your cart. You now have 2 units in total."
                one_line = one_line or (kind == "units" and of == "either" and self.talk.just_put)
                if self._is_of_another_cart(match.start() - len(before) + start, match.start(),
                                            after):
                    of = None
            if of:
                if kind == "bare" and not one_line and self.talk.how_many:
                    kind = self.talk.how_many
                if linked:
                    out[-1] = replace(out[-1], beside=kind, one_line=False)
                out.append(_Found(match.start(), match.end(), _value(match["number"]), kind, of,
                                  bool(one_line), out[-1].kind if linked else "",
                                  of != "order" and kind != "bare" and self._can_be_part(
                                      before, after)))
                end_of_last = match.end()
        for match in _NUMBER_OF.finditer(self.text):
            if not self._is_of_another_cart(match.start(), match.start(), ""):
                kind = "lines" if match["different"] else (
                    "products" if match["products"] else "items")
                out.append(_Found(match.start("number"), match.end("number"),
                                  _value(match["number"]), kind, "cart", False))
        return out

    def _form(self, before: str, after: str, kind: str, match: re.Match[str]
              ) -> tuple[str, bool, int] | None:
        """What the count is of, whether it can be the quantity of one line, and where the words
        that say so begin in `before`. None if it is no count of the whole cart."""
        # "4 items of 3 products in your cart": the place stands behind the last one.
        while not (_REST_IN_CART.match(after)) and (m := _NEXT_COUNT.match(after)) and (
                _kind(m) not in ("bare", kind)):
            after = after[m.end():]
        if _JUST_PUT.search(before):
            return None
        rest, in_cart = _REST.match(after), _REST_IN_CART.match(after)
        whole = kind not in ("units", "bare") or bool(_TOTAL_NEAR.search(before[-30:]) or any(
            m and _TOTAL_NEAR.search(m.group()) for m in (rest, in_cart)))
        left = bool(_LEFT.search(before[-40:]) or _LEFT.match(after.lstrip()))
        now = kind == "bare" or left

        def of(found: re.Match[str]) -> str:
            return "order" if re.search(_ORDER, found["cart"], re.IGNORECASE) else "cart"

        if "-" in match.group()[len(match["number"]):][:1]:     # "your 4-item cart"
            shaped = re.match(rf"\s+({_CART}|{_ORDER})", after, re.IGNORECASE)
            return None if not shaped else (
                "order" if re.fullmatch(_ORDER, shaped[1], re.IGNORECASE) else "cart",
                False, len(before))
        if rest:
            if m := _CART_HAS.search(before):
                # "The hub in your cart has 2 units" is about the hub.
                inside = m["within"] and before[m.end("cart"):][:1] != "," and not re.search(
                    r"\b(?:total|count|contents?|contenido|conteúdo|number|número)\s*$",
                    before[:m.start()], re.IGNORECASE)
                clause = _ONLY_ADVERBS.fullmatch(_last_part(before[:m.start()]))
                if not inside or clause:
                    return of(m), kind == "bare" and not whole and left, m.start()
                return None if whole else (of(m), True, m.start())
            if m := _CART_LABEL.search(before) or _BRINGS_CART.search(before):
                return of(m), False, m.start()
            if m := _HAVE_IN_CART.search(before):
                return of(m), not whole and now, m.start()
            if (m := _CART_SOMEHOW.search(before)) and not _NOT_NOW.search(m["words"]):
                if not m["within"] or _ONLY_ADVERBS.fullmatch(_last_part(before[:m.start()])):
                    if kind != "bare" or _QUANTITY.search(m["words"]):
                        return of(m), not whole and now, m.start()
            if m := _IN_CART_ARE.search(before):
                clause = _ONLY_ADVERBS.fullmatch(_last_part(before[:m.start()]))
                if m["has"] and not clause:
                    return None if whole else ("cart", True, m.start())
                # Not "I put it in your cart 2 items …", where nothing says what the cart has.
                if clause or m.end("cart") < len(before.rstrip(" ,:")):
                    return "cart", not whole and now, m.start()
        if m := _CART_WITH.search(before):
            if rest or (of(m) == "order" and _REST_IS_SAID.match(after)):
                return of(m), False, m.start()
        have = _HAVE.search(before)
        if in_cart:
            place = "order" if in_cart["order"] else "cart"
            if have and have["has"] and whole and not _ONLY_ADVERBS.fullmatch(
                    _last_part(before[:have.start()])):
                return None         # "it works with 2 items in your cart"
            if have:
                return place, not whole and (now or bool(have["has"])), have.start()
            some = _SOMEHOW.fullmatch(_last_part(before))
            if some and kind != "bare" and not _NOT_NOW.search(some["words"]) and (
                    not _OF_SOME.search(some["words"])):
                return place, not whole and now, len(before) - len(some.group())
            alone = _ONLY_ADVERBS.fullmatch(_last_part(before))
            # "One item in your cart, the webcam, …" is about that one.
            one = match["number"].casefold() in _ONE and _NAMED_NEXT.match(
                after, in_cart.end() - 1)
            if alone and kind != "bare" and not one and not _DONE.search(in_cart.group()):
                return place, not whole, len(before)
        if the := _THE.search(before):
            place = re.match(rf"\s*{_OF_CART}|\s*{_OF_ORDER}", after, re.IGNORECASE)
            if place and kind != "bare" and not _NARROWS.match(after[place.end():]):
                is_order = re.search(_ORDER, place.group(), re.IGNORECASE)
                return "order" if is_order else "cart", not whole, the.start()
            if _YOUR.search(before) and kind == "items" and (_COMES_TO.match(after) or (
                    rest and _COSTS.search(before))):
                return "either", False, the.start()
            return None
        if not rest or kind == "bare":
            return None
        if have and have["you"] and not _FINDS.search(have["you"]):
            # "You have two products: …" may present a list.
            if kind != "products" or whole and _TOTAL_NEAR.search(before[-30:] + after[:30]) or (
                    re.match(r"\s*(?:[.!…]|$|,?\s*\d)", after)) or _LINKED_COUNT.match(after):
                return "either", not whole, have.start()
            return None
        if m := _TOTAL_IS_FOR.search(before):
            return "either", False, m.start()
        if (m := _LATER.search(before)) and kind != "products" and not _DONE.search(rest.group()):
            if not _ADDED_TO.search(m["between"]):
                return "cart", not whole, m.start()
        return None

    @staticmethod
    def _can_be_part(before: str, after: str) -> bool:
        """ "The 2 items are in your cart" can be about those just added."""
        return bool(_THE.search(before) and not _YOUR.search(before) and _YOURS_ARE.match(after))

    def _plain_form(self, before: str, after: str, kind: str) -> tuple[str, bool, int] | None:
        """The same for the forms that do not name the cart beside the count."""
        clause = _last_part(before)
        start = len(before) - len(clause)
        rest = _REST.match(after)
        whole = kind not in ("units", "bare")
        if kind == "bare":
            if _ALL_OF.search(before) and _YOURS_ARE_IN.match(after):
                return "cart", False, start
        else:
            if self._can_be_part(before, after) or (
                    _YOUR.search(before) and _YOURS_ARE.match(after)):
                return "cart", False, start
            if m := _YOU_ADDED.search(before):
                all_of = _IN_ALL.match(after)
                if all_of and _TO_CART.search(all_of.group()) and (
                        _SAID_SO_FAR.search(before[-_NEAR // 2:] + all_of.group())):
                    return "cart", False, m.start()
            if m := _SHIPS.search(before):
                if _YOUR.search(before) and _IS_FREE.match(after):
                    return "either", False, m.start()
                if _REST_IN_CART.match(after) or re.match(rf"\s*{_OF_CART}{_END}", after,
                                                          re.IGNORECASE):
                    return "cart", False, m.start()
            if rest and (m := _DOWN_FOR.search(before)):
                return "either", False, m.start()
            if rest and (m := _ORDER_WOULD.fullmatch(clause)) and not (
                    self.talk.offered or _WITH.search(before[:start]) or (
                        _IF.search(before[:start])
                        and not _ORDER_NOW.fullmatch(before[:start]))):
                # Its "would" is no condition; one before it is.
                return "cart", False, len(before) - len(m.group().lstrip())
        if not rest or _STOCKED.search(rest.group()) or _DONE.search(rest.group()):
            return None
        talk = self.talk
        if start and _WITH.match(before.lstrip()):
            return None         # "With the mouse, that makes 5 items"
        if start:       # "Here is your cart: that makes 4 items"
            talk = _talk_after(before[:start], talk)
        if not talk.of_cart:
            return None
        if kind == "bare" and _TOTAL_ITEMS.fullmatch(before):
            return "cart", False, start
        if talk.how_many and kind == "bare" and _ANSWERS.fullmatch(clause):
            return "cart", False, start
        enough = bool(_ENOUGH.search(before[-_CLOSE:] + rest.group()))
        you = _HAVE.search(before)
        if kind == "bare":
            if you and you["you"]:
                return "cart", True, start
            return None
        if talk.in_total and not enough and not (you and you["you"]) and not (
                _LEFT.search(clause + rest.group())):
            return None
        m = _THAT_IS.fullmatch(clause)
        # "Your cart has the kit, it has 2 items".
        if m and not (m["it"] and start and not enough):
            return "cart", not whole and not _TOTAL_NEAR.search(clause + rest.group()), start
        return None

    def _is_of_another_cart(self, start: int, count: int, after: str) -> bool:
        """Whether the count, whose form begins at `start`, is supposed, reported, denied, offered
        or narrowed by the words before it, or supposed by those after it."""
        said = self.text[:start]
        hard = max((m.end() for m in _HARD.finditer(said)), default=0)
        said = said[hard:]
        soft = max((m.end() for m in _SOFT.finditer(said)), default=0)
        same, earlier = said[soft:], said[:soft]
        same = _CONFIRM.sub(lambda m: SETTLED * len(m.group()), same)
        if _IF.search(same) or _SAID.search(same) or _ADDING.search(said) or (
                _FILTER.search(said) or _BUT_FOR.search(said)):
            return True
        if _IF.search(earlier) and _CHANGE.search(earlier):
            return True
        if self.categories.search(same) or _BEFORE_NOW.search(said[-20:]):
            return True
        if _OF_THAT.search(same) and _HAVE.match(self.text[start:count]):
            return True         # "of that model you have 2 units in your cart"
        later = re.split(r"[,;:.!?…(]", after)[0]
        return bool(_IF.search(later) and _CHANGE.search(later))

    # quantities beside names

    def _beside_names(self, counts: list[_Found]) -> Iterable[tuple[int, int, str, int, str]]:
        """The products listed as what the cart holds, after "your cart has" or after a count of
        it. An ordinary word for a product is passed over."""
        starts: dict[int, str] = {}
        for count in counts:
            if m := _LIST_START.match(self.text, count.end, count.end + _NEAR):
                starts[m.end()] = count.of
            elif m := _LINK_TO_LIST.match(self.text, count.end):
                starts[m.end()] = count.of
        for match in _BESIDE_NAME.finditer(self.text):
            before = self.text[max(0, match.start() - _NEAR):match.start()]
            after = self.text[match.end():match.end() + _NEAR]
            if _MORE_THAN.match(after) or _JUST_PUT.search(before):
                continue
            m = _CART_HAS.search(before)
            if m and m["within"] and not _ONLY_ADVERBS.fullmatch(_last_part(before[:m.start()])):
                m = None
            m = m or _CART_LABEL.search(before) or _IN_CART_ARE.search(before)
            of = "order" if m and re.search(_ORDER, m["cart"], re.IGNORECASE) else "cart"
            if not m and _REST_IN_CART.match(after):
                m = _HAVE.search(before)
            if m and not self._is_of_another_cart(
                    match.start() - len(before) + m.start(), match.start(), after):
                starts.setdefault(match.start(), of)
        for position, of in sorted(starts.items()):
            while True:
                if m := _BESIDE_NAME.match(self.text, position):
                    if m["number"].casefold() not in _ARTICLES:
                        yield (m.start(), m.end(), self.names[m.start("name")],
                               _value(m["number"]), of)
                elif not (m := _next_in_list(self.text, position)):
                    break
                comma = _LIST_COMMA.match(self.text, m.end())
                if not comma:
                    break
                position = comma.end()


def _last_part(text: str) -> str:
    """The clause that `text` ends in."""
    return text[max((m.end() for m in _SOFT.finditer(text)), default=0):]


def _next_in_list(text: str, position: int) -> re.Match[str] | None:
    """ "1 hub USB-C" in a list: a number and up to four words, up to the next separator."""
    return _BESIDE_WORDS.match(text, position)


def _told(lines: Lines, of: str) -> str:
    """The right counts, for the model."""
    where = "order" if of == "order" else "cart"
    if not lines:
        return f"The {where} is empty"
    total, products = sum(q for _, q in lines), len(lines)
    held = ", ".join(f"{q} × {n}" for n, q in lines)
    return (f"The {where} holds {total} item{'s' * (total != 1)} of {products} "
            f"{'different products' if products != 1 else 'product'} ({held})")


def wrong_counts(text: str, names: dict[int, str], categories: re.Pattern[str], cart: Lines,
                 orders: Sequence[Lines], spoken_of: str | None,
                 talk: Talk = Talk()) -> list[WrongCount]:
    """The wrong counts of one sentence, in which names and amounts are masked. `talk` is what
    the words before it are about."""
    out = []
    for start, piece in _pieces(_without_quotes(text)):
        here = {at - start: name for at, name in names.items() if at >= start}
        judge = _CountJudge(piece, here, categories, cart, orders, spoken_of, talk)
        out += [WrongCount(w.start + start, w.end + start, w.right) for w in judge.wrong()]
        talk = _talk_after(piece, talk)
    return out
