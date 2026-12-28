"""Finds wrong counts of the cart in a sentence of the shop's agent (pure; used by
`shop_checks`, which removes product names and amounts first).

A count is a number with a noun such as "items", "units" or "products", or a bare number in
"you have 1 left in your cart". It is judged only where the words round it say that it is a
count of the visitor's present cart, or of the order: the forms are a closed list, and anything
else between them ("2 items *from Audio*", "your cart *will* have 5 items") leaves the sentence
alone. Where the cart is not named beside the count ("that makes 5 items"), the sentence before must
speak of the cart as it is, the visitor must have asked how many items are in it, or, for a count
"in total", the shop's own cart must stand above the words (`Talk`). "Your cart is empty" is a wrong
count of a cart with items. A label ("different products in your cart: 3") counts, but not that of a
part ("wireless items in your cart: 1"). What is spoken of first ("of the hubs, there are 2 in your
cart") leaves the sentence alone or, if it is an exact name, asks for that line's quantity. A count
joined to an amount ("3 items for $289.96") is one of the whole cart if the amount is its subtotal
or total, and of the order whose amount it is. An order, its free shipping and its way to the
visitor are always of all items, so "shall I place the order for 3 items?" counts them too. A count
of the cart is never held against an order. Right is:

- items, articles and units: the quantities added up;
- different products: the number of lines;
- plain "products": either, but the number of lines beside a count of items;
- a bare number, or units "now" or "left": also the quantity of one line, because it can be said
  of the product just spoken of. If the visitor named one product of the cart, only of that one;
- "the 2 items are in your cart", which can be about those just added: no more than all items;
- a number beside an exact product name: the quantity of its line;
- a list of what the cart or an order holds, in a sentence or in lines (`_List`): products it holds,
  in their quantities, and all of them, unless the words mark it as a part ("also", "including",
  "among others") or it names one product only. An everyday word stands for any product it can
  mean, and one that is not known for any product.

All three languages share the patterns, because the agent answers in the visitor's language
whatever the shop is set to.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

NAME, SETTLED = "\ue000", "\ue001"      # a product name, an amount of money (masked)
_THERE = "\ue002"                         # "in there", said of the cart

Lines = Sequence[tuple[str, int]]       # (product name, quantity)
Held = tuple[str, Lines]                # "cart" or "order", and what it holds


@dataclass(frozen=True)
class WrongCount:
    start: int
    end: int
    right: str      # what the model should know
    of_cart: bool   # it can only be a count of the cart
    leaves_out: bool = False    # a list without a product that is there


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
# The only list of adverbs that leave a count one of the present cart, for every verb and place.
_ADVERB = rf"""(?:{_TOTAL}|(?:as of )?(?:right )?now|currently|still|already|only|just|exactly
    |actually|(?:at|for) (?:the|this) (?:moment|point|time)|at present|presently|for now|so far|also
    |today|here|ahora(?: mismo)?|actualmente|todav[íi]a|a[úu]n|ya|s[óo]lo|solamente|exactamente
    |en est(?:e|os) (?:momento|instante)s?|(?:de|por el|hasta el|no|neste|at[ée] o) momento
    |neste instante|a d[íi]a de hoy|hoy|hoje|por (?:ahora|lo pronto|ora|enquanto)|hasta ahora
    |en realidad|tambi[ée]n|agora|atualmente|presentemente|ainda|j[áa]|s[óo]|somente|apenas
    |exatamente|at[ée] agora|na verdade|tamb[ée]m|aqu[íi]|aqui|that is|es decir|o sea|ou seja)"""
_ADVERBS = rf"(?:[\s,]*\b{_ADVERB}\b)*[\s,]*"
_NOW = rf"(?:[\s,]+{_ADVERB}\b)*"             # inside a verb: "you now have"
_DET = (r"(?:\b(?:your|this|the|tu|este|el|su|la|esta|teu|seu|o|a|sua|tua)\s+"
        r"(?:current |shopping |updated )?)")
# "all your 3 items", "todos os seus 3 itens"
_ALL = (r"(?:(?:all|of|the|your|these|tod[oa]s|los|las|tus|sus|est[oa]s|es[oa]s|os|as|seus|suas"
        r"|teus|tuas|estes|ess[ea]s)\s+)*")
_CART = (r"\b(?:cart|basket|bag|carrito|carro|cesta|bolsa|carrinho|sacola)\b"
         r"(?: actual| atual| actualizado| atualizado)?(?: de (?:la )?compras?)?(?: actual| atual)?"
         r"(?: (?:shown |you see )?above| (?:que ves |de )?arriba| (?:mostrado )?acima)?")
_ORDER = r"\b(?:order|pedido|orden|compra|purchase|encomenda)\b"
_IN = r"\b(?:in|inside|within|on|en|dentro de|dentro del|em|no|na|dentro do|dentro da)\b"
_OF = r"\b(?:of|de|del|do|da)\b"
_IN_CART = rf"(?:{_IN}\s+{_DET}?{_CART}|{_THERE}+)"
_TO_THE_CART = rf"\b(?:to|in|into|a|al|ao|[àa]|en|em|no|na)\s+{_DET}?{_CART}"
_OF_CART = rf"(?:(?:{_IN}|{_OF})\s+{_DET}?{_CART})"
_OF_ORDER = rf"(?:(?:{_IN}|{_OF})\s+{_DET}?{_ORDER})"

# "Your cart … 3 items"
_HOLDS = rf"""(?:'s got|has got|has|holds|contains|includes|shows|lists|totals|comes to|adds up to
    |(?:is|was){_NOW} left with|end(?:s|ed) up with|is{_NOW} at|stands at|is up to|is down to
    |is holding|tiene|contiene|incluye|lleva|muestra|suma
    |(?:queda|qued[óo]|sigue|cuenta|est[áa]|va)\s+con|es de|tem|cont[ée]m|inclui|mostra|soma
    |possui|leva|(?:est[áa]|fica|ficou|continua|segue|conta)\s+com|[ée] de|is|son|s[ãa]o)"""
_YOU_HAVE = rf"""(?:you(?:'ve{_NOW} got|{_NOW} have(?: got)?
    |(?:'re| are){_NOW}(?: about to)? (?:buy(?:ing)?|tak(?:e|ing)|get(?:ting)?
    |order(?:ing)?|ready to (?:order|check ?out)(?: with)?|checking out with
    |(?:all )?set with|hold(?:ing)?|(?:down |up )?to|at)|(?:'ll
    | will)? (?:find|see))
    |encuentras|encontrar[áa]s|ver[áa]s
    |cuentas con|est[áa]s con|te quedas(?:te)? con|vas con|sumas|acumulas|sigues con
    |voc[êe] (?:possui|encontra|ver[áa]
    |continua com
    |segue com)|(?:te )?llevas|tienes|est[áa]s (?:comprando|llevando|pidiendo)|vas a (?:llevar
    |comprar|pedir)|te qued[ao]n?|usted tiene|le quedan?|voc[êe]{_NOW} (?:tem
    |leva
    |vai (?:levar|comprar|pedir)|est[áa] (?:levando|comprando|pedindo|com)|ficou com|fica com)
    |tens)"""
# These may also be said of one product: "the mouse has 2 units in your cart".
_IT_HAS = r"(?:has|tiene|tem|lleva|leva|est[áa]\s+com|est[áa]\s+con|com|con|with)"
_THERE_ARE = rf"""(?:there(?:'s| is| are)|there exist|that's|that makes|(?:that )?leaves|leaving
    |dejando|deixando|contamos|(?:brings|takes
    |puts|leaves) you (?:to|at|with)
    |there should be|we(?:{_NOW} have|'ve got| count)|it's|d[áa]|deu
    |(?:continua
    |segue|ficou|fica) com|(?:they )?make
    |somam|total (?:is|es|[ée])(?: de)?|existen?|existem
    |i (?:see|count(?:ed)?)|cont[ée]|contei|hay|son|suman|est[áa]n?|quedan?|qued[óo]|van?|veo
    |cuento|tenemos|h[áa]|s[ãa]o
    |est[ãa]o|ficam?|ficou|ficaram|restam?|sobram?|sobrou|temos|vejo|conto)"""
# What a change came to, only with the cart in the same clause: "which makes 4 items in your cart".
_CAME_TO = rf"""(?:there{_NOW} remain(?:s|ed)?|(?:that|this|which|it){_NOW} (?:makes|made|leaves
    |left|gives|gave)(?: you)?(?: with)?|making|(?:you|we)(?:'re| are){_NOW} left with
    |(?:you|we) end(?:ed)? up with|(?:brought|took|put|left) you (?:to|at|with)
    |(?:eso|esto|lo que|lo cual)(?: te| nos)? (?:deja|dej[óo]|hace|hizo|da|dio|suma)(?: con)?
    |(?:isso|isto|o que)(?: te| nos)? (?:deixa|deixou|faz|fez|soma)(?: voc[êe])?(?: com)?
    |quedaron|permanece[nm]?|rest(?:an|[óo]|aron|ou|aram)|sobr(?:an|[óo]|aron|aram))"""
_WAS_LEFT = _rx(r"""\b(?:remained|were|made|gave|(?:that|this|which|it) left
    |(?:left|brought|took|put) you|was left|ended|dej[óo]|hizo|dio|deixou|fez|deu
    |qued(?:[óo]|aron)|rest(?:[óo]|aron|ou|aram)|sobr(?:[óo]|aron|ou|aram)|fic(?:ou|aram))\b""")
_AT_FIRST = _rx(r"""\b(?:before|earlier|previously|at first|initially|originally|yesterday|antes
    |al (?:principio|inicio)|inicialmente|ayer|ontem|no (?:come[çc]o|in[íi]cio)
    |a princ[íi]pio)\b""")
# After "Shall I add the mouse?" they are about that.
_THAT_MAKES = _rx(r"(?:that|this|eso|esto|isso|isto|(?:leaves|makes|d[áa]|deu|son|s[ãa]o)\b)")
_FINDS = _rx(r"find|see|enc(?:ue|o)ntra|ver[áa]")      # also said of the shop's products
_LEFT = _rx(r"""\b(?:left|leaves|remain\w*|still|now|already|ahora|todav[íi]a|a[úu]n|ya|qued\w+
    |agora|ainda|j[áa]|rest\w+|sobr\w+|fic\w+|deja|dej[óo]|deix\w+|permane\w+)\b""")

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
_END = rf"""(?:\s*(?:$|[.,;:!)(…—–|]|-\s)|\s+(?:{_AND}\b|{_VALUE}|{_SHIPPING_TOO}\b
    |{_TO_ORDER}\b|{_SPREAD}\b))"""
_THAT_YOU_HAVE = r"(?:(?:that )?you have|(?:los |las )?que (?:tienes|llevas|hay)|que voc[êe] tem)"
# "the 4 items that are in your cart"
_THAT_ARE = rf"""(?:(?:(?:that|which) )?you(?:{_NOW} have|'ve{_NOW} got)|(?:that|which) are
    |que{_NOW} (?:se enc(?:ue|o)ntra[mn]|tienes|llevas|hay|est[áa]n|siguen|quedan|h[áa]|est[ãa]o
    |continuam)
    |que voc[êe]{_NOW} tem)"""
_MORE_OF_IT = (rf"(?:[\s,]*(?:\b(?:{_ADVERB}|{_READY}|{_TO_ORDER}|{_THAT_YOU_HAVE}"
               rf"|in it|in there|dentro)\b|{_THERE}+))*")
_REST = _rx(rf"{_MORE_OF_IT}(?:\s*{_OF_CART}|\s*{_OF_ORDER})?{_MORE_OF_IT}{_END}")
_REST_IN_CART = _rx(rf"""{_MORE_OF_IT}\s*(?:(?:(?:are|remain(?:ed)?|stay|were left|est[áa]n|quedan
    |quedaron|siguen|est[ãa]o|continuam|ficam|ficaram|permanece[nm]|resta[nm]|restaron|restaram
    |sobra[nm]|sobraron|sobraram)
    (?: {_READY})?\s+)?(?P<cart>{_IN_CART})
    |(?P<order>{_IN}\s+{_DET}?{_ORDER})){_MORE_OF_IT}(?:{_END}|\s+(?P<sum>{_VALUE}))""")
_PLACE = _rx(rf"""(?:\s*(?P<that_are>\b{_THAT_ARE}\b{_ADVERBS}))?\s*
    (?:{_OF_CART}|(?P<order>{_OF_ORDER}))
    (?:[\s,]*\b{_ADVERB}\b)*""")
# "that are in your cart and have Bluetooth", "that are also in your cart"
_AND_MORE = _rx(r"\s+(?:and|y|e|but|pero|mas)\b")
_ALSO = _rx(r"\b(?:also|tambi[ée]n|tamb[ée]m)\b")
_REST_IS_SAID = _rx(r"""\s+(?:is|was|has|comes?|ships?|qualifies|gets|suma|soma|ya|j[áa]|est[áa]
    |qued[óo]|fue|foi|ficou|tem|tiene|sai|sale)\b""")
_NARROWS = _rx(r"""\s*,?\s*(?:twice|dos veces|duas vezes|that|which|with|without|sin|sem|under|over
    |below|above|from|priced|costing|for|you|que|con|com|de|por (?:debajo|menos|m[áa]s|mais)|abaixo
    |acima|menores|para)\b""")
_COMES_TO = _rx(r"""\s+(?:come|comes|add up|total|cost|are|ship|will (?:ship|arrive|be)|have|get
    |qualify|ser[ãa]o|ser[áa]n|suman?|somam?|cuestan|custam|est[áa]n|est[ãa]o|totalizam?|totalizan?
    |d[ãa]o|son|s[ãa]o|van|v[ãa]o|t[êe]m|tienen|salen|saem|llegan|llegar[áa]n|chegam
    |chegar[ãa]o)\b""")
_TOTAL_NEAR = _rx(rf"\b{_TOTAL}\b")

# Between two counts that belong together: "4 items, 3 different products, 4 units in total".
# It gives nothing back ("*+"): "in total" can also be read as two words, so time would explode.
_LINK = _rx(rf"""(?:[\s,(—–/]|{_IN_CART}|\b(?:{_ADVERB}|or|ou|of|from|across|in|over|de|en|em|entre
    |with|con|com|and|y|e
    |making|making up|that's|that is|which (?:is|are)|sendo|siendo|being|spread|split
    |repartid\w+|divid\w+|distribu\w+|somando|sumando|que suman|que somam|son|s[ãa]o|for
    |para)\b)*+""")

_SO = (r"(?:and|y|e|so|as[íi] que|ent[ãa]o|(?:de (?:modo|manera|forma)|por lo) que"
       r"|con (?:eso|esto)|com (?:isso|isto)|por (?:eso|isso))")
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
_CART_WITH = _rx(rf"""(?P<cart>{_CART}|{_DET}{_ORDER}|\b(?:placed|made|fiz|fechei|hice|realic[ée])
    \s+(?:an|uma?|una?)\s+{_ORDER}),?\s+(?:of|with|con|com|de|d[oa]s|(?:is|was) for|(?:es|[ée]) de
    |(?P<for>for|por|para|pel[oa]s)){_ADVERBS}{_ALL}$""")
# "Your order is confirmed: 3 items", "your cart is ready with 3 items".
_IS_READY = _rx(rf"""(?P<cart>{_CART}|{_ORDER})\s+(?:(?:is|was|has been|[ée]|est[áa]|foi|fue
    |qued[óo]|ficou|ha sido)\s+(?:{_ADVERB}\s+)?)?(?:all\s+)?(?:placed|confirmed|complete|done|ready
    |set|feito|confirmad[oa]|conclu[íi]d[oa]|realizad[oa]|registrad[oa]|pront[oa]|hech[oa]
    |list[oa]|complet[oa])(?:\s+{_TO_ORDER})?(?:\s*[:,(–—-]\s*|,?\s+)
    (?:(?:with|for|com|con|de|por|para)\s+)?{_ADVERBS}{_ALL}$""")
_ORDER_HAD = _rx(rf"{_DET}{_ORDER}\s+(?:had|was for|ten[íi]a|tuvo|tinha|teve|era de){_ADVERBS}$")
_WILL = _rx(r"\s+(?:will|ser[áa])\b")
_IN_CART_ARE = _rx(rf"""(?P<cart>{_IN_CART})[\s,:]*{_ADVERBS}[:\s]*
    (?:(?:{_YOU_HAVE}|{_THERE_ARE}|(?P<has>{_IT_HAS})){_ADVERBS})?$""")
_HAVE_IN_CART = _rx(rf"""(?<!\w)(?:{_YOU_HAVE}|{_THERE_ARE}|{_CAME_TO}){_ADVERBS}
    (?P<cart>{_IN_CART}|{_IN}\s+
    {_DET}?{_ORDER}){_ADVERBS}$""")
_IT_HOLDS = (rf"(?:(?:(?:it|ele|ela|[ée]l)\s+)?{_HOLDS}|with|there are|you have|tienes|con|hay"
             rf"|voc[êe] tem|com|h[áa])\b{_ADVERBS}")
_LATER = _rx(rf"""(?P<cart>{_CART})(?=(?P<between>[^.;!?]{{0,60}}?)
    (?:[,:;()–—]+\s*(?:{_SO}\b\s*)?{_ADVERBS}
    (?:{_IT_HOLDS})?|\s{_SO}\s+{_ADVERBS}{_IT_HOLDS})$)""")
_HAVE = _rx(rf"""(?<!\w)(?:(?P<you>{_YOU_HAVE})|{_THERE_ARE}|{_CAME_TO}|(?P<has>{_IT_HAS}))
    {_ADVERBS}$""")
_ONLY_ADVERBS = _rx(rf"(?:[\s¡]*{_SO}\b)?[\s¡]*{_ADVERBS}$")
_THE = _rx(r"""\b(?:all(?: of)?(?: the| your)?|the|todos (?:los|os|tus|seus)|los|las|os|dos|das
    |(?<!count )(?<!counts )as|your|tus|sus|seus|suas|teus)\s+$""")
# "Different products in your cart: 3", "the number of items in your cart is 4"; beside
# another count of the cart also "different products: 3".
_LABEL = _rx(rf"""(?P<different>\b{_DIFFERENT}\s+)?\b(?:(?P<kinds>{_KINDS_OF})
    |(?P<products>{_THING["products"]})|{_THING["items"]}|{_THING["units"]})\b
    (?P<after>\s+{_DIFFERENT}\b)?(?:\s+(?:count|total|restantes|actuales|atuais))?
    (?:\s+(?:(?P<cart>{_OF_CART})|(?P<order>{_OF_ORDER})))?
    (?:\s+(?:is|are|es|son|[ée]|s[ãa]o)\b|\s*[:=])+{_ADVERBS}$""")
_HOW_MUCH = r"(?:total|number|count|quantity|n[úu]mero|cantidad|quantidade)"
# What may stand before a label. Another word would narrow it: "wireless items in your cart: 1".
_BEFORE_LABEL = _rx(rf"""(?:^[^\w{NAME}]*|\b(?:the|your|el|la|los|las|o|os|as|tus|sus|seus|suas
    |{_HOW_MUCH})\b\s*)(?:(?:{_ADVERB}|the|your|of|de|d[oa]s|los|las|tus|sus|seus|suas|remaining
    |current|{_HOW_MUCH})\b\s*)*$""")
_AT_MOST = _rx(r"\b(?:m[áa]x\w*|m[íi]n\w*|limit\w*|l[íi]mite)\b")
# "Items in your cart: 4, different products: 3"
_BESIDE_LABEL = _rx(r"[\s,;(—–-]+(?:(?:and|y|e)\s+)?")
# "Total in your cart: 4", but not "hubs in your cart: 2"
_WHAT_IS_IN = _rx(rf"""[^\w{NAME}]*(?:.*\b{_HOW_MUCH}\s+)?(?:{_ADVERBS}|here(?:'s| is)|this is
    |aqu[íi] (?:est[áa]|tienes)|est[ea] (?:es|[ée]))?\s*(?:(?:{_IN}|{_OF})\s+)?(?:{_DET})?""")
_LABEL_END = _rx(rf"\s*(?:$|[.,;!)(—–])|\s+(?:{_TOTAL}|and|y|e)\b")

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
    |removing|(?:taking|leaving) (?:[^,;.]{{1,40}} )?out|agregar\w*|a[ñn]adir\w*
    |quitar\w*|adicionar|remover|tirar|colocar|agregando|a[ñn]adiendo|quitando|sacando|adicionando
    |removendo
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
_UNITS_OF = (r"(?:\s+(?:units? of(?: the)?|unidad(?:es)? del?|unidades? d[eoa]|of the"
             r"|d[eoa]s?|del))?")
_BESIDE_NAME = _rx(rf"""(?P<number>{_NUMBER})\s*(?:[×x]\s*)?(?:{_UNITS_OF}\s+)?
    (?P<name>{NAME}+)""")
# "Smart Home Hub (2)", "Smart Home Hub x2", or the name alone, in a list.
_NAME_FIRST = _rx(rf"""(?:(?:the|your|an?|el|la|una?|tu|o|uma?|seu|sua)\s+)?(?P<name>{NAME}+)
    (?:\s*\((?:[×x]\s*)?(?P<number>\d{{1,3}})(?:\s*[×x]|\s+(?:units?|unidade?s?))?\)
    |\s*[×x]\s*(?P<times>\d{{1,3}})\b)?""")
_BESIDE_WORDS = _rx(rf"""{_NUMBER}(?:\s+(?!(?:and|y|e)\b)[\w-]+){{1,4}}
    (?=\s*[,;]|\s+(?:and|y|e)\s)""")
_LIST_COMMA = _rx(r"\s*(?:[,;]\s*(?:(?:and|y|e)\s+)?|(?:and|y|e)\s+)")
_LIST_START = _rx(rf"(?:{_MORE_OF_IT}(?:\s*{_OF_CART})?{_MORE_OF_IT})\s*[:(–—-]\s*")

# What a list of the cart's contents is made of, and what makes it one of a part.
_A = (r"(?:(?:an? pair of|un par de|um par de|the|your|an?|el|la|los|las|una?|unos|unas|tu|tus|o|a"
      r"|os|as|uma?|uns|umas|seus?|suas?|este|esta|this)\s+)")
_QUANTITY_AFTER = _rx(rf"""\s*[:,(–—-]*\s*(?:(?:qty|quantity|cantidad|quantidade)\W{{0,3}})?[×x]?\s*
    (?P<number>{_NUMBER})(?:\s*[×x](?!\w)|\s+(?:units?|unidad(?:es)?|unidades?)\b)?
    (?=\s*(?:$|[.,;)(–—-]))""")
_AMOUNT_ASIDE = _rx(rf"""\s*(?:\([^()]{{0,60}}\)|(?:(?:at|for|por|a|de|–|—|-|:)\s*)?{SETTLED}+
    (?:\s+(?:each|apiece|cada un[oa]|c/u|cada))?)""")
_AND_NEXT = _rx(r"""\s*(?:[,;]\s*)?(?:(?:and|y|e|plus|m[áa]s|mais|as well as|along with
    |together with
    |alongside|junto (?:con|com|al?o?)|adem[áa]s del?|al[ée]m d[eoa])\s+
    (?:(?:also|then|now|tamb[ée]m|tambi[ée]n)\s+)?)?""")
_ITEM_HEAD = _rx(rf"(?:(?P<number>{_NUMBER})\s*(?:[×x]\s*)?(?:{_UNITS_OF}\s+)?)?{_A}?")
_ENDS_ITEM = (r"(?:and|y|e|or|o|ou|for|por|to|a|al|ao|in|en|em|no|na|with|con|com|plus|m[áa]s|mais"
              r"|from|out|off|of|de|del|d[oa]|next|beside|now|ya|j[áa]|ahora|agora|only|only|also"
              r"|too|still|yet|here|there|left"
              r"|is|are|was|were|has|have|isn|aren|joins?|sits?|sit|stays?|remains?|goes|go"
              r"|will|would"
              r"|added|adicionad\w+|agregad\w+|a[ñn]adid\w+|inclu[íi]d\w+|joined|made|got|went"
              r"|into|entr(?:ou|aram|[óo]|aron)|can|could|est[áa]n?|est[ãa]o|es|son|s[ãa]o|[ée]"
              r"|foi|foram|fue|fueron|ha|han|se|sigue[n]?"
              r"|segue[m]?|qued\w+|fic\w+|rest\w+|sobr\w+|acompa\w+|sali\w+|sa[íi]\w+|ainda"
              r"|todav[íi]a|a[úu]n|tamb[ée]m|tambi[ée]n|junto|n[ãa]o|so|as[íi]|ent[ãa]o|because"
              r"|que|that|which)")
_ITEM_TAIL = _rx(rf"(?:\s+(?!{_ENDS_ITEM}\b)[\w-]+){{0,4}}")
_ITEM_ENDS = _rx(rf"\s*(?:$|[.,;:!?'()–—-])|\s+{_ENDS_ITEM}\b")
_IS_PART = _rx(r"""\b(?:also|too|as well|besides|among|includ(?:es|ing)|such as|like|for example
    |at least|both
    |these|those|the (?:two|three|\d+)|still|ainda|todav[íi]a|a[úu]n|tambi[ée]n|tamb[ée]m
    |adem[áa]s|al[ée]m|entre (?!\ue001)|incluid[oa]s?
    |incluindo|incluyendo|inclusive|por e(?:jemplo|xemplo)|como|al menos|pelo menos|ambos|ambas
    |est[oea]s|ess[ea]s
    |l[oa]s dos|[oa]s (?:dois|duas))\b""")
_AND_OTHERS = _rx(r"""\b(?:among|others?|more|the rest|everything else|etc|also|too|as well
    |besides|entre|otr[oa]s?
    |outr[oa]s?|el resto|o resto|dem[áa]s|demais|tambi[ée]n|tamb[ée]m|adem[áa]s|(?:algo|un[oa]?
    |uma?) m[áa]s
    |mais (?:alg\w+|uma?))\b|…|\.\.\.""")
_ONLY = _rx(r"\b(?:only|just|solo|s[óo]lo|s[óo]|solamente|[úu]nicamente|apenas|somente)\b")
_IS_THINGS = _rx(rf"\b(?:{'|'.join(_THING.values())})\b")
_SUPPOSED_WITH = _rx(r"with|con|com")
_IS_LEFT = _rx(r"\b(?:left|remain\w*|qued\w+|rest\w+|sobr\w+|fic\w+)\b")
_NOW_IS = _rx(r"\b(?:of each|de cada|now|currently|ahora|actualmente|ya|agora|atualmente|j[áa])\b")
_SEVERAL_ARE = _rx(r"""\b(?:both|two|three|all|\d+|ambos|ambas|dos|tres|dois|duas|tr[êe]s|these
    |the|los|las|os|as|est[oea]s
    |ess[ea]s)\s+(?:\w+\s+){0,2}?(?:are|est[áa]n|est[ãa]o)\b""")
_SAYS_HOLDS = _rx(rf"""(?:(?<!\w)(?:{_HOLDS}|{_YOU_HAVE}|{_THERE_ARE}|are|est[áa]n|est[ãa]o)
    |\w's)(?!\w)""")
_YOU_HOLD = _rx(rf"(?<!\w){_YOU_HAVE}(?!\w)")
_LABEL_ONLY = _rx(rf"""[\s¡*]*(?:(?:in|en|em|no|na)\s+)?(?:(?:summary|contents|resumen|resumo
|contenido|conte[úu]do)
    \s+(?:of|del?|d[oa])\s+)?(?:{_DET})?(?:{_CART}|{_ORDER})(?:\s+summary)?{_ADVERBS}[\s*]*""")
_OFFERS_ELSE = _rx(r"""\b(?:options?|choices?|opci(?:[óo]n|ones)|opç(?:[ãa]o|[õo]es)
    |alternativ\w+|choose|elegir|escolher
    |there|ah[íi]|a[íi]|al[íi]|ideas?|ideias?|need|necesit\w+|precis\w+|suggest\w*|sug[ei]r\w*
    |recom\w+|(?:for|para) (?:your|tu|seu|o|el)
    |before|antes|previously)\b""")
_ASKS_WHAT = _rx(rf"""\b(?:what|whats|which|show|see|view|qu[ée]|cu[áa]les|muestra\w*
    |mu[ée]stra\w*|ver|o que|quais|mostr\w+)
    \b.*(?:{_CART})""")
_ASKS_HOW_MANY = _rx(r"\b(?:how many|cu[áa]nt[oa]s|quant[oa]s)\b")

# What a sentence states of products it names, in words around them: that they are in the cart,
# that they are not, or that nothing else is. Each is one closed form; a wish, a condition or a
# denial between the words ends it.
_PRESENT = r"(?:is|are|'s|est[áa]n?|est[ãa]o)"
_BEEN = (r"(?:(?:has|have|had)(?: \w+)? been|was|were|is|are|foi|foram|fue|fueron|ha[ns]? sido"
         r"|qued[óo]|quedaron|ficou|se)")
_PLACED_THERE = (r"(?:added|put|placed|adicionad[oa]s?|colocad[oa]s?"
                 rf"|inclu(?:ded|[íi]d[oa]s?)(?=\s*{_TO_THE_CART})"
                 r"|agregad[oa]s?|a[ñn]adid[oa]s?|puest[oa]s?|agreg(?:ó|aron)"
                 r"|a[ñn]adi(?:ó|eron)|sum(?:ó|aron))")
_TAKEN = (r"(?:removed|taken out|taken off|removid[oa]s?|retirad[oa]s?|tirad[oa]s?|eliminad[oa]s?"
          r"|quitad[oa]s?|sacad[oa]s?|quit(?:ó|aron)|elimin(?:ó|aron)|sac(?:ó|aron))")
_JOINS = (r"(?:is|are|joined|made it|got|went|foi|foram|fue|fueron|entr(?:ou|aram|[óo]|aron)"
          r"|sits?|stays?|joins?|goes|waits?|rests?|est[áa]n?|est[ãa]o|se (?:junta[mn]?"
          r"|suma[n]?|une[mn]?)|acompa[ñn]\w+|fica[m]?|segue[m]?|sigue[n]?|continua[m]?)")
_THERE_IN = r"\b(?:in there|(?:ah[íi]|a[íi]) dentro|l[áa] dentro|all[íi] dentro)\b"
_NO_LONGER = (r"(?:(?:is|are)(?: not|n't)|(?:is|are) no longer|(?:ya )?no est[áa]n?"
              r"|(?:j[áa] )?n[ãa]o est(?:[áa]|[ãa]o))")
_AFTER_HERE = _rx(rf"""{_ADVERBS}(?<!\w)(?:{_PRESENT}{_ADVERBS}|{_JOINS}
    (?P<mid>(?:(?!\b(?:not|no longer|never|would|could|if|n[ãa]o|nunca
    |se for)\b)[^.;:!?]){{0,80}}?)\s+)
    (?P<cart>{_IN_CART}|{_THERE_IN}|(?:into|to|para|a|al|ao)\s+{_DET}?{_CART})""")
_AFTER_PUT = _rx(rf"""{_ADVERBS}(?<!\w)(?:{_BEEN}){_ADVERBS}{_PLACED_THERE}(?!\w)""")
# "is placed on your desk": what the words after it say must not be about the cart.
_ELSEWHERE = _rx(rf"""{_ADVERBS}(?:{_BEEN}){_ADVERBS}(?:placed|put)\s+(?:on|under|over)\b
    (?!.*(?:{_CART}|{_ORDER}))""")
# "goes great with the mouse", "is cheaper than the watch", up to that product; then "(that is) in
# your cart" is said of it alone. Without such a word, "is now with the mouse" is said of both.
_COMPARED = _rx(r"""(?:\bgoes\s+|\b(?:great|good|nice(?:ly)?|perfect(?:ly)?|well|ideal(?:ly)?
    |match|fit|companion|partner|pick|choice|addition)
    (?:\s+(?!(?:and|but|now)\b)\w+){0,2}\s+)(?:with|for|to)\s+(?:\w+\s+)?$
    |\bthan\s+(?:\w+\s+)?$""")
_THAT_IS_THERE = _rx(rf"""{_ADVERBS}(?:(?:that|which)(?:'s|\s+(?:is|are))
    |(?:(?:that|which)\s+)?you(?:'ve{_NOW} got|{_NOW} have))?{_ADVERBS}""")
# "the extra speaker", "el altavoz de más": one too many, so the others stay.
_SPARE = r"(?:extra|additional|adiciona(?:l|is)|surplus|spare)"
_SPARE_BEFORE = _rx(rf"\b(?:{_SPARE}|second|third|segund[oa]|tercer[oa]?|terceir[oa])\s+$")
_SPARE_AFTER = _rx(rf"""\s+(?:{_SPARE}|de m[áa]s|a mais|sobrante
    |que\s+(?:(?:estava|est[áa]|estaba)\s+)?sobr\w+)\b""")
_AFTER_NOT = _rx(rf"""{_ADVERBS}(?<!\w)(?:{_NO_LONGER}(?:{_ADVERBS}|\s+(?:anymore|yet|mais)\s+)
    (?P<cart>{_IN_CART}|{_THERE_IN})|(?:{_PRESENT}{_ADVERBS})?(?:out of|gone from)\s+{_DET}?{_CART}
    |(?:sali(?:ó|eron)|sai(?:u|ram)|sa[íi]ram)\s+(?:del?|d[oa]|de tu)\s+(?:{_DET})?{_CART}
    |(?:{_BEEN}){_ADVERBS}{_TAKEN}(?!\w)(?!\s+(?:from|do|del|de)\s+(?!{_DET}?{_CART})))""")
_AFTER_LEFT = _rx(rf"""{_ADVERBS}(?<!\w)(?:(?:is
    |are)\s+(?:now\s+)?(?P<only>the only \w+(?: that(?:'s| is|
     are))?\s+)?(?:all that(?:'s| is)\s+)?left|remains?|(?:es|[ée])\s+(?P<unico>(?:lo|o|el|la|a)
    \s+[úu]nic[oa]) (?:\w+ )?que\s+(?:qued\w+|rest\w+|sobr\w+|ficou)|qued(?:a|an|[óo]|aron)
    |rest(?:a|am|an|ou|aram)|sobr(?:a|am|an|ou|aram)|fic(?:a|am|ou|aram))(?!\w)""")
_NOTHING_ELSE = _rx(r"\b(?:nothing (?:else|more)|nada (?:m[áa]s|mais))\b")
_BEFORE_PUT = _rx(rf"""(?:\b(?:i|we)(?:'ve| have)?(?:{_ADVERBS}|\s+)(?:added|put|placed|included
    |popped|slipped|dropped
    |tossed|thrown|threw)
    |\b(?:coloquei|adicionei|pus|inclu[íi]|agregu[ée]|a[ñn]ad[íi]|puse|(?:he|hemos)\s+(?:puesto
    |agregado|a[ñn]adido|incluido)))\s+(?:for you\s+|also\s+|now\s+|tamb[ée]m\s+
    |tambi[ée]n\s+)?(?:(?:that|this|those|these|ess[ea]s?|aquel[ea]s?|es[ea]|est[ea])\s+)?$
    |^\W*(?:\w+[!,]\s+)?added(?::|\s)\s*$""")
# "Keyboard added!"
_TAKING = _rx(r"""(?:^|[.,;:!]\s)\W*(?:(?:so|now|ent[ãa]o|agora|as[íi] que|ahora|hasta ahora)\s+)?
    (?:voc[êe] (?:j[áa] )?est[áa] levando|(?:ya )?(?:est[áa]s llevando|llevas)
    |you(?:'re| are) (?:already )?(?:taking|buying|getting))\s+$""")
_JUST_ADDED = _rx(rf"""\s+(?:added|adicionad[oa]s?|agregad[oa]s?|a[ñn]adid[oa]s?)
    (?:\s*{_TO_THE_CART}|\s*(?:$|[.,;!)]))""")
_FIND_IN = _rx(r"""\b(?:find|see|encontra\w*|encuentra\w*|ver[áa]?s?|vai ver)\s+$""")
_IS_PUT = _rx(rf"""{_ADVERBS}(?:(?:for you|para voc[êe]|para ti|por "
                  "ti)\b{_ADVERBS})?(?:\s*{_TO_THE_CART}|\s*(?:$|[.,;!)]))""")
_BEFORE_TOOK = _rx(r"""\b(?:(?P<took>took)|removed|(?:i|we)(?:'ve| have) taken|saqu[ée]|quit[ée]
    |elimin[ée]|retir[ée]|tirei|removi|retirei|eliminei)\s+$""")
_IS_OUT = _rx(r"\s+(?:back )?(?:out|off|away|from)\b")
_BEFORE_NOT = _rx(rf"""(?:{_CART}|{_ORDER}){_ADVERBS}(?:no longer (?:has|holds|contains)
    |(?:does not|doesn't) (?:have|hold|contain)|(?:ya )?no (?:tiene|contiene|lleva)
    |(?:j[áa] )?n[ãa]o (?:tem|cont[ée]m)(?: mais)?)\s+$""")
_THERE_IS_NO = _rx(r"""\b(?:there(?:'s| is| are)\s+(?:no|not an?y?)|no\s+hay(?:\s+ning[úu]n\w*)?
    |n[ãa]o\s+(?:h[áa]|tem)(?:\s+nenhum\w*)?)\s+$""")
_ONLY_WORD = r"(?:only|just|solo|s[óo]lo|s[óo]|solamente|[úu]nicamente|apenas|somente)"
_BEFORE_LEFT = _rx(rf"""\b(?:(?:that|this|which|eso|esto|isso|isto)\s+)?(?:leaves|deja|deixa
    |(?:te\s+)?qued(?:a|an|[óo]|aron)|(?:te\s+)?rest(?:a|am|an|ou|aram)|sobr(?:a|am|an|ou|aram)
    |fic(?:a|am|ou|aram)|(?P<all>(?:what|all)(?: that)?(?:'s| is) left is|(?:todo )?lo que queda es
    |(?:tudo )?o que (?:resta|sobrou|ficou) [ée])
    |(?:agora|ahora)\s+(?:es|[ée])(?=\s+(?:s[óo](?:lo)?|apenas))|what remains is
    |(?:it's|it is|that's)
    (?=\s+(?:now\s+)?(?:just|only)))
    (?:\s+(?:you|you with|voc[êe]|com|con|with|now))*(?:\s+(?P<only>{_ONLY_WORD}))?{_ADVERBS}$""")
_ONLY_NOW = _rx(rf"\b{_ONLY_WORD}\b\W*(?:\w+\W+){{0,2}}$")
_NO_FACT = _rx(r"""\b(?:would|could|can|can't|cannot|couldn't|may|might|want|like|let me|shall
|should
    |did not|didn't|haven't|have not|puedo|puedes|pued[ea]|pud[eo]\w*|podr\w+|quier\w+|desea\w*
    |posso
    |pode\w*|consegui\w*|quer|queria|vou|voy|will|tried|said|told|when|cuando|quando|once
    |earlier|before
    |previously|antes|anteriormente|without|sin|sem|one of|un[oa]? de l[oa]s|uma? d[oa]s
    |in stock|en stock|em estoque)\b|n't\b|\bpara (?:\w+ )?(?:quitar|sacar|remover|tirar)""")
# "Remove the mouse and only the SSD is left."
_TELLS_TO = _rx(r"""^\W*(?:remove|take|drop|add|put|quita|saca|elimina|agrega|a[ñn]ade|pon|tir[ea]
    |remov[ea]|adicione|coloque|deix[ea])\b""")
_DENIES = _rx(r"\b(?:not|never|no|n[ãa]o|nunca|nem|ni|tampoco)\s+(?:\w+\s+)?$")
_ONE_WORD = _rx(r"\b(?:one|1|an?|un[oa]?|uma?)\b")
# "One of each", "uno de cada uno".
_OF_EACH = _rx(r"""\b(?:one|1|un[oa]?|uma?)(?:\s+(?:units?|unidade?|item|pieza))?\s+(?:of each
    |each|de cada(?: (?:un[oa]?|uma?|produto|producto|item|art[íi]culo))?)\b""")
# In a list that answers the question, Portuguese and Spanish "um", "un" is the number one.
_ONE_THING = _rx(r"(?:um|uma|un|una|one)\s")
_ARE_THERE = _rx(r"""\s+(?:are|is|est[áa]n?|est[ãa]o)(?:\s+(?:all|both|todos|ambos))?
    \s+(?:in there|there|in|ah[íi]|a[íi]|l[áa])\b""")
_YOU_HAVE_IT = _rx(r"(?:you(?:'ve got| have)|voc[êe] tem|tem|(?:t[úu] )?tienes|hay|h[áa])\s+")
_ASKS_IN = _rx(r"""\b(?:what(?:'s| is| do i have| have i got)? in (?:there|it)|(?:qu[ée]
    |o que) (?:hay|tem|h[áa]|tengo
    |tenho) (?:ah[íi]|a[íi]|l[áa]|en [ée]l|nele))\b""")
_ASKS_ALL = _rx(r"""\b(?:everything|all (?:there|in|of it|set)|is that all|anything missing|tudo
    |todo|falta (?:algo|alguma coisa))\b""")
_IS_ALL = _rx(r"""\b(?:everything(?:'s| is)|(?:it's|it is|they're|they are)? ?all (?:there|in)
    |(?:est[áa]|esta)\s+(?:todo|tudo)|(?:todo|tudo)\s+(?:est[áa]|ah[íi]|a[íi]|l[áa]|certo))\b""")
_YES = _rx(r"[\W_]*(?:(?:yes|yep|sure|right now|both|ambos|os dois|los dos|s[íi]|sim|claro|isso"
           r"|exato)\b[\W_]*){0,3}")
# A heading that leaves open what follows.
_NEUTRAL = _rx(r"""[\W_]*(?:here(?:'s| is| are)?|aqu[íi]|a[íi]|this is|est[ea] [ée]s?|segue)?\W*
    (?:(?:the|your|you|a|el|la|tu|o|seu|est[áa]|tienes|vai|um|un)\s+)*
    (?:summary|resum(?:en|o)|so far|at[ée] agora|hasta ahora|for now|por ahora|por enquanto|done
    |listo|pronto|now|ahora|agora|total|in total)[\W_]*""")

_CART_HEADING = _rx(r"""[\W_]*(?:(?:here(?:'s| is| are)|this is|these are|est[oa]s? (?:es|son
    |[ée])|isto [ée]
    |aqu[íi] (?:est[áa]|tienes)|aqui est[áa]o?|a[íi] est[áa]o?|eis)\s+)?
    (?:(?:what|everything|all) (?:you have|you've got|is|'s)|(?:o
    |tudo o) que (?:voc[êe] )?(?:tem|est[áa])
    |(?:todo )?lo que (?:tienes|llevas|hay)
    |(?:your|the|my|seu|o|o seu|tu|el)\s+(?:current |complete |updated )?(?:cart|basket|carrinho
    |sacola
    |carrito)(?: (?:actual|atual|actualizado|atualizado|completo))?)
    (?:\s+(?:in|en|no|n[oa]) (?:(?:your|the|tu|el|seu) )?(?:cart|basket|carrinho|carrito))?
    (?:\s+(?:now|so far|right now|at the moment|only has|has only|agora|at[ée] agora|no momento
    |s[óo] tem|ahora|hasta ahora|por ahora|solo tiene|s[óo]lo tiene|contents|summary))?[\W_]*""")

# Small ones for the judge.
_WE_SELL = _rx(r"\b(?:we|temos|tenemos)\b")
_NEXT_COUNT = _rx(rf"{_LINK.pattern}{_COUNT.pattern}")
_IN_BRACKETS = _rx(rf"\(\s*{_NUMBER}\b")
_CLOSED = _rx(rf"(?:\s*\b{_ADVERB}\b)*\s*[),—–]")
_AND_NUMBER = _rx(rf"\s+(?:and|y|e)\s+{_NUMBER}")
_NAMED_NEXT = _rx(rf",\s*(?:(?:the|your|el|la|tu|o|a|seu|sua)\s|{NAME})")
_QUANTITY = _rx(r"\b(?:total )?(?:quantity|cantidad|quantidade)(?: total)? (?:of|de)$")
_MORE_THAN = _rx(r"\s+(?:more|less|fewer|extra|m[áa]s|mais|menos|a mais|a menos|too many)\b")
# "The $289.96 total is for 4 items", "free shipping on your 4 items".
_TOTAL_IS_FOR = _rx(rf"""\b(?:total\b[^.;:!?,]{{0,20}}\b(?:is for|covers
    |(?:es|[ée]) (?:de|por|para))|{_CART} total (?:is|comes to) {SETTLED}+ for
    |total d(?:el|[eo] (?:tu |seu )?)\s*{_CART} (?:es|[ée]) {SETTLED}+ (?:por|para)){_ADVERBS}$""")
# A count and the amount of a cart, joined: "$289.96 for your 3 items", "3 items come to $289.96".
_FREE = r"""(?:(?:free|your)\s+shipping|shipping\s+is\s+(?:also\s+)?free
    |(?:o\s+|el\s+)?(?:frete|env[íi]o)\s+(?:[ée]s?\s+|sai\s+|sale\s+)?gr[áa]tis)"""
_FREE_TOO = (r"(?:,?\s*(?:(?:with|and|including|com|con|e|y|incluindo|incluyendo)\s+)?"
             rf"{_FREE}\b,?)")
_AMOUNT_BEFORE = _rx(rf"""(?P<amount>{SETTLED}+)(?:\s+{_TOTAL})?{_FREE_TOO}?(?:,?\s+
    (?:for|of|with|por|para|pel[oa]s|de|d[oa]s|com|con
    |(?:and\s+)?(?:(?:that|which|it)\s+)?covers)\s+{_ADVERBS}{_ALL}|(?P<loose>\s*[,:(–—-]+\s*))$""")
_AMOUNT_AFTER = _rx(rf"""{_MORE_OF_IT}(?:\s*(?:{_OF_CART}|{_OF_ORDER}))?{_MORE_OF_IT}{_FREE_TOO}?
    (?:\s+(?:for|at|por|no valor|is|are|was|were|will be|comes? to|came to|totals?|totall?ing
    |adds? up to|costs?|[ée]|es|son|s[ãa]o|foi|fue|suman?|somam?|sumando|somando|d[áã]o?|deu
    |cuestan?|custam?
    |fica(?:m|ram)?(?: em| por)?|ficou(?: em| por)?|qued(?:a|an|[óo])(?: en)?|sai(?: por)?|saem por
    |salen?(?: en| por)?)\s+{_ADVERBS}(?:(?:(?:an?|um|un)\s+)?(?:total\s+(?:of\s+|de\s+)|de\s+))?
    |(?P<first>\s*,\s*(?:(?:your|the|o|a|seu|el|tu)\s+)?(?:(?:cart|order)\s+)?total\s+
    (?:is|comes to|[ée]|es|fica em|queda en)\s+{_ADVERBS}(?:de\s+)?)
    |(?P<loose>\s*[,:)(=–—-]+\s*:?\s*(?:total\s*:?\s*)?))(?P<amount>{SETTLED}++)
    (?!\s*(?:each|apiece|cada|per\b|por\s+unid))""")
_AT_A_PRICE = _rx(rf"\s+(?:at|for|por)\s+(?P<amount>{SETTLED})")
_CLAUSE_END = _rx(r"\s*(?:$|[.!)])")
_FOR_SO_MANY = _rx(rf"\b(?:for|with|por|para|com|con)\s+{_ALL}$")     # "For 3 items, your total is"
_SUM_LABEL = _rx(rf"(?:\b(?:sub)?total\b[\s:(]*|^[\s¡(]*{_ADVERBS}(?:{_THERE_ARE}\s+)?)$")
_COSTS = _rx(r"\b(?:total|shipping|delivery|env[íi]o|frete|entrega)\b")
_LINK_TO_LIST = _rx(r"\s*,\s*")
_ADDED_TO = _rx(r"\b(?:add|agreg|adicion)\w*\b")
_OF_ONE = _rx(rf"""\s+(?:of|de)\s+(?:one|un|um|uno|the same|el mismo|o mesmo)\s+
    (?:{_THING["products"]}|{_THING["items"]})\b""")
# "Added to your cart: 2 items" is about what was added, "added the hub to your cart: 4 items" not.
_JUST_PUT = _rx(rf"""\b(?:added|adds?|put|placed|agreg\w+|a[ñn]ad\w+|pus[eo]|adicion\w+|coloquei
    |coloc\w+|inclu[íi]d?\w*)\s+(?:in|into|to|a|al|ao|[àa]|en|em|no|na)\s+{_DET}?{_CART}\W*$""")
# "Of the hubs, there are 2 in your cart": what stands first is what is counted.
_SPOKEN_OF_FIRST = _rx(rf"""(?:^[\W_]*|[,;:.!?(—–]\s*|\b(?:and|y|e|but|pero|mas|so)\s+)(?:
    (?P<about>as for|regarding|concerning|about|speaking of|among|when it comes to
    |quanto (?:ao?s?|[àa]s?)|sobre|en cuanto al?|(?:con )?respecto (?:al?|del?)|entre
    |hablando del?|falando (?:em|de|d[oa]s?))
    |(?P<part>(?:of|from)(?= (?:the|this|that|these|those|your|them|all)\b)|del
    |do(?! (?:not|you)\b)|dos|das?|des[st][ea]
    |daquel[ea]s?|(?=(?:del|des[st])[ea]s\b)
    |de(?= (?:l[oa]s|es[aeo]s?|est[aeo]s?|aquel\w*|tus|ell[oa]s)\b))
    |of|from|in|under|for|de|en|em|n[oa]s?|para)(?:\s+|(?=(?:del|des[st])[ea]s\b))
    (?P<what>[^,;:.!?()\s][^,;:.!?()]{{0,80}}?)\s*{_ADVERBS}$""")
_NARROWS_NOTHING = _rx(rf"""\b(?:que|course|hecho|fato|acuerdo|acordo|nuevo|novo|contr[áa]rio
    |maneras?|maneiras?|formas?|modos?|todo|tudo|total|shipping|env[íi]o|frete|question|pregunta
    |pergunta
    |summary|resum\w+|looks?)\b|{_CART}|{_ORDER}|(?:^|\s)(?:the|your|el|tu|su|la|o|a|teu|seu)$""")
# Portuguese "dos" is "of the"; Spanish "dos" is the number: "Dos de los 3 artículos …".
_IN_PORTUGUESE = _rx(
    r"\b(?:carrinho|sacola|voc[êe]|itens|produtos?|seus?|suas?|tem|há|são|estão)\b")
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
    (?:{"|".join(_THING.values())})|anything)|(?:no|n[ãa]o)\s+(?:tiene|contiene|tem|cont[ée]m
    |possui)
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
_SHIPS = _rx(rf"""\b(?:shipping|delivery|env[íi]o|frete|entrega)(?:\s+(?:is|es|[ée]))?
    (?:\s+(?:free|gratis|gr[áa]tis|gratuit[oa]))?\s+(?:on|for|applies to|se aplica a|vale para|en
    |por|para|de|em|nos|dos|nas|das)\s+{_ALL}$""")
_ALL_THE = _rx(rf"\b(?:all|tod[oa]s)\s+{_ALL}$")
_ALL_THESE = _rx(r"\b(?:all(?: of)?(?: the)?|os|los)\s+$")
_SHIP_TOGETHER = _rx(rf"""\s+(?:ship (?:for )?(?:free|to)|will ship|qualify for free
    |(?:get|have|t[êe]m|tienen|ganham|llevan)\s+{_FREE})\b""")
_ON_THE_WAY = _rx(r"""\s+(?:(?:are|est[áa]n|est[ãa]o|van|v[ãa]o)\s+(?:now\s+)?
    (?:on (?:the|their) way|en camino|a caminho)
    |will (?:ship|be (?:shipped|sent)) to|ser(?:[ãa]o|[áa]n) enviad[oa]s)\b""")
_WITH_FREE = _rx(_FREE_TOO)
_ALL_IS_WELL = _rx(r"""\b(?:everything|all set|looks? (?:good|great)|tudo|todo|pronto|listo
    |perfect\w*|done|great)\b[^,;:]*[:,–—-]\s*$""")
# "Shall I place the order for all 3 items?" An order is always of the whole cart.
_TO_PLACE = _rx(rf"""(?:{_DET}{_ORDER}\s+(?:for|with|of|de|d[oa]s|com|con|por|para|pel[oa]s)
    |\b(?:check\s?out|finalizar)\s+(?:with|com|con)|\b(?:order|buy|pedir|comprar)\s+
    (?=(?:all\s+)?(?:your|tus|seus|sus)\b))\s*{_ADVERBS}{_ALL}$""")
# "Should I leave out the speaker and place the order for 3 items?", "keep one hub and …", but not
# "keep the address and …".
_LESS = _rx(rf"""\b(?:skip|swap|cambi\w+|troc\w+)\b|\b(?:leave|keep|dej\w+|deix\w+)\b
    (?:(?!{_ORDER})[^?])*?\b(?:out|off|behind|fora|fuera|just|only|s[óo]|s[óo]lo|apenas
    |{_NUMBER})\b""")
_ASKED = _rx(rf"{_MORE_OF_IT}(?:\s+{_VALUE}{SETTLED}*)?\s*[?,]")
_IS_FREE = _rx(r"\s+(?:is|es|[ée]|sale|sai)\s")
_DOWN_FOR = _rx(rf"\b(?:we|i)(?:'ve got| have(?: got)?) you(?: down)? (?:for|at){_ADVERBS}$")
_IN_THERE = _rx(r"""\b(?:in there|inside it|in it|ah[íi] dentro|all[íi] dentro|ah[íi]|aí|all[íi]
    |en él
    |en ella|lá dentro|lá|nele|nela)\b""")

_PIECE_END = re.compile(r"[.!?…]+[\"'”’»)]*\s+")

_LAST = re.compile(r"$")
# "The hub is in your cart": after the products, so they are not all that is there.
_ARE_IN_CART = _rx(rf"""{_ADVERBS}(?<!\w)(?:is|are|est[áa]n?|est[ãa]o|sigue[n]?|continuam?
    |quedan?){_ADVERBS}
    \s*(?P<cart>{_IN_CART})""")
_LONGEST_LIST = 40      # products read in one list; the shop has 15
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
    held: Sequence[Held] = ()   # what the amount beside it is the sum of
    line: str = ""      # the one product it is said of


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


Mention = tuple[int, int, "frozenset[str] | None"]     # a product word and what it can mean


@dataclass(frozen=True)
class _Entry:
    """One product of a list: what it can be (`None`: anything), and how many are said."""

    start: int
    end: int
    means: frozenset[str] | None
    number: int | None = None


@dataclass(frozen=True)
class _List:
    """What a sentence, or lines below it, say the cart or an order holds."""

    entries: tuple[_Entry, ...]
    of: str
    whole: bool         # it names everything that is there


@dataclass(frozen=True)
class Seen:
    """What the judge knows beside the sentence: the product words in it, the exact names in the
    text that follows, and the visitor's message."""

    mentions: Sequence[Mention] = ()
    later: frozenset[str] = field(default_factory=frozenset)
    visitor: str = ""
    cart_known: bool = True      # what the cart holds was given, be it nothing
    is_line: bool = False        # the sentence is a line of a list


class _CountJudge:
    """Judges the counts of one sentence, `text`, in which names and amounts are masked.

    `names` gives the exact name that starts at a position. `categories` finds a category of the
    shop. `spoken_of` is the one product of the cart that the visitor named, if any. `sums` gives,
    where an amount starts that is the subtotal or total of the cart or an order, which."""

    def __init__(self, text: str, names: dict[int, str], categories: re.Pattern[str], cart: Lines,
                 orders: Sequence[Lines], spoken_of: str | None, talk: Talk,
                 sums: Mapping[int, Sequence[Held]], seen: Seen = Seen()):
        self.talk, self.sums, self.seen = talk, sums, seen
        self.read: dict[int, _Entry | None] = {}        # what `_entry` found at a place
        if talk.of_cart and not talk.in_total or _THEIRS.search(text):
            text = _IN_THERE.sub(lambda m: _THERE * len(m.group()), text)
        self.whole_text, self.text = text, _spoken_part(text)
        self.names, self.categories, self.spoken_of = names, categories, spoken_of
        self.cart: Held = ("cart", cart)
        self.orders: list[Held] = [("order", o) for o in orders if o]

    def wrong(self) -> list[WrongCount]:
        found = self._counts() + self._asked_counts()
        out = []
        for count in found:
            carts = count.held or self._carts(count.of)
            if carts and not any(self._fits(count, lines) for _, lines in carts):
                told = self._told(carts, and_cart=count.of == "either" and not count.held)
                out.append(WrongCount(count.start, count.end, told, carts == [self.cart]))
        for listed in (*self._lists(found), *filter(None, [self._answer()])):
            out += self.wrong_in(listed)
        out += [w for w in self._statements() if not any(
            w.start < o.end and o.start < w.end for o in out)]
        if self.cart[1] and (m := _EMPTY.search(self.text)) and not self._is_of_another_cart(
                m.start(), m.start(), ""):
            out.append(WrongCount(m.start(), m.end(), self._told([self.cart]), True))
        return sorted(set(out), key=lambda w: w.start)

    def _carts(self, of: str) -> Sequence[Held]:
        """What a count is compared with. "Your order" can be the cart about to be ordered or an
        order placed; "you have" is the cart, or after an order also what was in it."""
        if of == "cart":
            return [self.cart]
        if of == "either" and self.cart[1]:
            return [self.cart]
        return [held for held in (self.cart, *self.orders) if held[1]]

    def _told(self, carts: Sequence[Held], *, and_cart: bool = False) -> str:
        """The right counts, for the model: an order first, then the cart. Each is named, so that
        the model does not say of the cart what is true of the order."""
        order = next((lines for name, lines in reversed(carts) if name == "order"), None)
        told = [] if order is None else [f"The latest order holds {_content(order)}"]
        if order is not None and order is not self.orders[-1][1]:
            told = [f"That order holds {_content(order)}"]
        if and_cart or self.cart in carts:
            told.append(f"The cart holds {_content(self.cart[1])}" if self.cart[1]
                        else "The cart is empty")
        return ". ".join(told)

    def _fits(self, count: _Found, lines: Lines) -> bool:
        total = sum(q for _, q in lines)
        if count.line:
            units = sum(q for n, q in lines if n == count.line)
            # "As for the hub, you have 4 items": perhaps all.
            return count.value == units or count.kind == "items" and count.value == total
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
            held: Sequence[Held] = ()
            line = ""
            if kind == "bare" and (label := self._label(before, after, match, out)):
                kind, of, start = label
                if of and not self._is_of_another_cart(match.start() - len(before) + start,
                                                       match.start(), after):
                    beside = out and _BESIDE_LABEL.fullmatch(
                        self.text, out[-1].end, match.start() - len(before) + start)
                    if beside:
                        out[-1] = replace(out[-1], beside=kind, one_line=False)
                    out.append(_Found(match.start(), match.end(), _value(match["number"]), kind, of,
                                      False, out[-1].kind if beside else ""))
                    end_of_last = match.end()
                continue
            linked = out and end_of_last == out[-1].end and kind not in ("bare", out[-1].kind) and (
                _LINK.fullmatch(self.text[end_of_last:match.start()]))
            if not linked and before.endswith("(") and not _CART_LABEL.search(before) and len(
                    _IN_BRACKETS.findall(self.text)) > 1:
                continue        # "In your cart: the hub (2 items) and the speaker (1 item)"
            if linked and match["number"].casefold() in _ONE and _AND_NUMBER.match(after):
                continue        # "2 units of one product and 1 each of two others"
            if out and kind == "units" and _OF_ONE.match(after):
                continue        # "4 items: 2 units of one product and …"
            if linked and _REST.match(after):
                of, one_line, held = out[-1].of, False, out[-1].held
            elif found := self._joined_to_a_sum(before, after, kind, match):
                held, start = found
                of = None if self._is_of_another_cart(match.start() - len(before) + start,
                                                      match.start(), after) else "either"
            elif form := self._any_form(before, after, kind, match):
                of, one_line, start = form
                # "I added a second hub to your cart. You now have 2 units in total."
                one_line = one_line or (kind == "units" and of == "either" and self.talk.just_put)
                start += match.start() - len(before)
                if first := self._spoken_of_first(start):
                    start, line = first
                said = self.text[start:match.start()] + _SOFT.split(after)[0]
                if _WAS_LEFT.search(said) and _AT_FIRST.search(self.text[:start]):
                    of = None       # "At first 5 items were left in your cart"
                elif self._is_of_another_cart(start, match.start(), after) or first and (
                        not line or kind in ("lines", "products")):
                    of = None
            if of:
                if kind == "bare" and not one_line and self.talk.how_many:
                    kind = self.talk.how_many
                if linked:
                    out[-1] = replace(out[-1], beside=kind, one_line=False)
                out.append(_Found(match.start(), match.end(), _value(match["number"]), kind, of,
                                  bool(one_line), out[-1].kind if linked else "",
                                  of != "order" and kind != "bare" and self._can_be_part(
                                      before, after), held, line))
                end_of_last = match.end()
        return out

    def _label(self, before: str, after: str, match: re.Match[str], found: list[_Found]
               ) -> tuple[str, str, int] | None:
        """ "Different products in your cart: 3": what the number counts, of the "cart" or the
        "order", or "" if of a part of it, and where the label begins in `before`. None if no label
        stands before the number."""
        if not _LABEL_END.match(after):
            return None
        if m := _LABEL.search(before):
            clause = _last_part(before[:m.start()])
            whole = _BEFORE_LABEL.search(clause) and not _AT_MOST.search(clause)
            kind = "lines" if m["different"] or m["after"] or m["kinds"] else (
                "products" if m["products"] else "items")
            of = "cart" if m["cart"] else "order" if m["order"] else ""
            start = m.start() - len(clause)
            if of:
                return kind, of if whole else "", start
            place = match.start() - len(before) + start
            if found and _BESIDE_LABEL.fullmatch(self.text, found[-1].end, place):
                return kind, found[-1].of if whole else "", start
            if self.talk.of_cart and not place and (
                    kind == "lines" or re.search(_HOW_MUCH, before, re.IGNORECASE)):
                return kind, "cart" if whole else "", start
        elif (m := _CART_LABEL.search(before)) and not _WHAT_IS_IN.fullmatch(
                _last_part(before[:m.start()])):
            return "bare", "", m.start()        # "Hubs in your cart: 2"
        return None

    def _spoken_of_first(self, start: int) -> tuple[int, str] | None:
        """The words before the form at `start` that say what is counted, "of the hubs", if any:
        where they begin, and the exact name in them, if it is one."""
        m = _SPOKEN_OF_FIRST.search(self.text[:start])
        if not m or _NARROWS_NOTHING.search(m["what"]):
            return None
        if (m["part"] or "").casefold() == "dos" and not _IN_PORTUGUESE.search(self.text):
            return None
        names = re.findall(f"{NAME}+", m["what"])
        if names:
            return m.start(), self.names[m.start("what") + m["what"].index(NAME)] if (
                len(names) == 1) else ""
        if m["about"] or m["part"] is not None or self.categories.search(m["what"]):
            return m.start(), ""
        return None

    def _asked_counts(self) -> list[_Found]:
        """ "Shall I place the order for all 3 items?" """
        text = self.whole_text
        if "?" not in text or self.talk.offered or any(
                p.search(text) for p in (_IF, _CHANGE, _LESS, _ADDING, _BUT_FOR)):
            return []
        return [_Found(m.start(), m.end(), _value(m["number"]), _kind(m), "cart", False)
                for m in _COUNT.finditer(text, len(self.text))
                if _kind(m) != "bare" and _ASKED.match(text, m.end())
                and _TO_PLACE.search(text[max(0, m.start() - _NEAR):m.start()])]

    def _joined_to_a_sum(self, before: str, after: str, kind: str, match: re.Match[str]
                         ) -> tuple[Sequence[Held], int] | None:
        """What a count beside the subtotal or total of a cart is of, "3 items for $289.96", and
        where the words that say so begin in `before`. Goods that cost as much as the whole cart
        are the whole cart, whatever else the sentence says."""
        if kind == "bare":
            return None
        first, end = match.start() - len(before), match.end()       # of `before`, of the count
        while (m := _NEXT_COUNT.match(after)) and _kind(m) not in ("bare", kind):
            after, end = after[m.end():], end + m.end()
        rest = _REST.match(after)
        if (m := _AMOUNT_BEFORE.search(before)) and rest and not _STOCKED.search(rest.group()):
            held = self.sums.get(first + m.start("amount"))
            price = _AT_A_PRICE.match(after)        # "$549.94, with 3 items at $29.99 each"
            if price and end + price.start("amount") not in self.sums:
                held = None
            if held and (not m["loose"] or _CLAUSE_END.match(after)):
                return held, m.start()
        if m := _AMOUNT_AFTER.match(after):
            held = self.sums.get(end + m.start("amount"))
            if held and not _DONE.search(m.group()) and (
                    _SUM_LABEL.search(before) if m["loose"] else
                    not m["first"] or _FOR_SO_MANY.search(before)):
                return held, len(before)
        return None

    def _any_form(self, before: str, after: str, kind: str, match: re.Match[str]
                  ) -> tuple[str, bool, int] | None:
        """What the count is of, whether it can be the quantity of one line, and where the words
        that say so begin in `before`. None if it is no count of the whole cart."""
        def form(after: str) -> tuple[str, bool, int] | None:
            return self._form(before, after, kind, match) or self._plain_form(before, after, kind)

        found = form(after)
        # "Your 4 items (3 different products) ship free": the count beside it is passed over.
        if not found and (m := _NEXT_COUNT.match(after)) and _kind(m) not in ("bare", kind) and (
                closed := _CLOSED.match(after, m.end())):
            found = form(after[closed.end():])
        return found

    def _form(self, before: str, after: str, kind: str, match: re.Match[str]
              ) -> tuple[str, bool, int] | None:
        """The forms that name the cart or the order, or say that all of it is meant."""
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
                    r"\b(?:total|count|contents?|contenido|conteúdo|number|número"
                    r"|what (?:remains|is left|'s left|you(?: now)? have)"
                    r"|lo que (?:queda|tienes|hay|llevas)"
                    r"|o que (?:resta|sobra|fica|h[áa]|tem|voc[êe] tem))\s*$",
                    before[:m.start()], re.IGNORECASE)
                clause = _ONLY_ADVERBS.fullmatch(_last_part(before[:m.start()]))
                if not inside or clause:
                    return of(m), kind == "bare" and not whole and left, m.start()
                return None if whole else (of(m), True, m.start())
            if m := _CART_LABEL.search(before):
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
        if (m := _CART_WITH.search(before)) and not (m["for"] and of(m) == "cart"):
            if rest or _REST_IS_SAID.match(after) or (
                    _WILL.match(after) and not self.talk.offered):
                return of(m), False, m.start()
        if rest and (m := _ORDER_HAD.search(before)):
            return "order", False, m.start()
        if rest and whole and (m := _IS_READY.search(before)):
            return of(m), False, m.start()
        have = _HAVE.search(before)
        if in_cart and have and self.talk.offered and _THAT_MAKES.match(have.group()):
            return None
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
            if alone and not one and not _DONE.search(in_cart.group()) and (
                    kind != "bare" or self._spoken_of_first(match.start())):
                return place, not whole, len(before)
        if the := _THE.search(before):
            place = _PLACE.match(after)
            if place and kind != "bare" and not _NARROWS.match(after, place.end()) and not (
                    place["that_are"] and (_ALSO.search(place["that_are"])
                                           or _AND_MORE.match(after, place.end()))):
                return "order" if place["order"] else "cart", not whole, the.start()
            if _YOUR.search(before) and kind in ("items", "lines") and (_COMES_TO.match(after) or (
                    rest and _COSTS.search(before))):
                return "order", False, the.start()
            if kind == "items" and not self.talk.offered and (_ON_THE_WAY.match(after) or (
                    _ALL_THE.search(before) and _SHIP_TOGETHER.match(after))):
                return "order", False, the.start()
            return None
        if not rest or kind == "bare":
            return None
        if have and have["you"] and not _FINDS.search(have["you"]):
            # "You have two products: …" may present a list.
            if kind != "products" or whole and _TOTAL_NEAR.search(before[-30:] + after[:30]) or (
                    re.match(r"\s*(?:[.!…]|$|,?\s*\d)", after)):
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
                if rest and kind == "items" and _ALL_THESE.search(before) and not (
                        self.talk.offered):
                    return "order", False, m.start()
            if rest and (m := _DOWN_FOR.search(before)):
                return "either", False, m.start()
            if rest and (m := _ORDER_WOULD.fullmatch(clause)) and not (
                    self.talk.offered or _WITH.search(before[:start]) or (
                        _IF.search(before[:start])
                        and not _ORDER_NOW.fullmatch(before[:start]))):
                # Its "would" is no condition; one before it is.
                return "cart", False, len(before) - len(m.group().lstrip())
        if kind == "items" and _ON_THE_WAY.match(after) and _ONLY_ADVERBS.fullmatch(clause):
            return "order", False, start
        if not rest or _STOCKED.search(rest.group()) or _DONE.search(rest.group()):
            return None
        talk = self.talk
        if kind == "items" and _WITH_FREE.match(after) and _THAT_IS.fullmatch(clause) and not (
                talk.offered or talk.just_put):
            # "That's 3 items, and shipping is free": what an order costs depends on all of it.
            if not start or _ALL_IS_WELL.search(before[:start]):
                return "order", False, start
        if start and _WITH.match(before.lstrip()):
            return None         # "With the mouse, that makes 5 items"
        if start:       # "Here is your cart: that makes 4 items"
            talk = _talk_after(before[:start], talk)
        if not talk.of_cart:
            return None
        # "Your cart is empty. We have 15 products": those of the shop.
        if kind in ("items", "products") and not self.cart[1] and _WE_SELL.search(clause) or (
                kind == "products" and (not self.cart[1] or _WE_SELL.search(clause))):
            return None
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
        later = re.split(r"[,;:.!?…(]", after)[0]
        return bool(_IF.search(later) and _CHANGE.search(later))

    # quantities beside names

    def _lists(self, counts: list[_Found]) -> Iterable[_List]:
        """The lists of what the cart or an order holds, after "your cart has", "you now have" or a
        count of it."""
        starts: dict[int, tuple[str, bool]] = {}       # of what, and whether it can be whole
        for count in counts:
            if m := _LIST_START.match(self.text, count.end, count.end + _NEAR):
                starts[m.end()] = count.of, not count.at_most
            elif m := _LINK_TO_LIST.match(self.text, count.end):
                starts[m.end()] = count.of, False
        firsts = [m.start() for p in (_BESIDE_NAME, _NAME_FIRST) for m in p.finditer(self.text)]
        firsts += [self._item_start(start) for start, _, _ in self.seen.mentions
                   if start < len(self.text)]
        firsts += [m.start() for m in _BESIDE_WORDS.finditer(self.text)]
        end = -1
        for start in sorted({*firsts, *starts}):
            if start < end and start not in starts:
                continue        # inside the list before
            entries, stop = self._entries(start)
            said = starts.get(start) or self._list_form(start, stop, entries)
            if not said or not any(e.means for e in entries):
                continue
            end = max(end, stop)
            of, whole = said
            yield _List(tuple(entries), of, whole and self._is_whole(start, stop, entries))

    def _statements(self) -> Iterable[WrongCount]:
        """The wrong statements that products are in the cart, are not, or are all that is left."""
        if not self.seen.cart_known:
            return
        end = -1
        starts = sorted({self._item_start(m[0]) for m in self.seen.mentions
                         if m[0] < len(self.text)})
        for start in starts:
            if start < end:
                continue
            entries, stop = self._entries(start)
            if not any(e.means for e in entries):
                continue
            end = stop
            hard = max((m.end() for m in _HARD.finditer(self.text[:start])), default=0)
            before = self.text[max(hard, start - _NEAR):start]
            after = self.text[stop:stop + _NEAR]
            yield from self._stated(before, after, entries, stop)

    def _stated(self, before: str, after: str, entries: list[_Entry], stop: int
                ) -> Iterable[WrongCount]:
        whole = self.text
        if _NO_FACT.search(before) or _IF.search(before) or _TELLS_TO.search(whole) or (
                _AT_FIRST.search(before)):
            return
        near = re.split(r"[;:.!?]", after)[0]
        own = self.talk.of_cart or bool(
            re.search(rf"{_CART}|{_THERE_IN}", before + near, re.IGNORECASE))
        cart = self.cart[1]
        if not own and not cart and self.orders:
            return          # perhaps an order
        absent = _BEFORE_NOT.search(before) or _THERE_IS_NO.search(before) and (
            re.match(rf"\s+{_IN_CART}", after, re.IGNORECASE | re.VERBOSE))
        if (m := _AFTER_NOT.match(after)) or absent or (
                (took := _BEFORE_TOOK.search(before)) and not _DENIES.search(before[:took.start()])
                and (_IS_OUT.match(after) or not took["took"])):
            if not m and not absent and _ONE_WORD.search(self.seen.visitor):
                return      # "Remove one mouse"
            for e in entries:
                one = _ONE_WORD.match(self.text, e.start) and not absent     # the other one stays
                if e.number is None and not one and e.means and len(e.means) == 1 and any(
                        n in e.means for n, _ in cart) and not self._is_spare(e):
                    yield self._statement(e)
            return
        if (m := _AFTER_LEFT.match(after)) or _BEFORE_LEFT.search(before):
            # "Of the two the keyboard remains cheaper": only what is said to be all.
            only = _ONLY_NOW.search(before) or (m and (m["only"] or m["unico"])) or (
                _NOTHING_ELSE.search(after)) or (left := _BEFORE_LEFT.search(before)) and (
                left["only"] or left["all"] or len(entries) > 1)
            alone = len(entries) == 1 and (     # "only one speaker is left": of the speakers
                entries[0].number or _ONE_WORD.match(self.text, entries[0].start))
            if only and not alone and not _STOCKED.search(after) and not (
                    _IS_PART.search(before) or _AND_OTHERS.search(near)):
                listed = _List(tuple(entries), "cart", True)
                yield from self.wrong_in(listed)
            return
        put = _BEFORE_PUT.search(before)
        if put and _DENIES.search(before[:put.start()]):
            return
        m = _AFTER_HERE.match(after)
        if m and m["mid"]:
            low, high = stop + m.start("mid"), stop + m.end("mid")
            others = [_Entry(s, e, means) for s, e, means in self.seen.mentions if low <= s < high]
            compared = others and _COMPARED.search(self.text[stop:others[0].start]) and (
                _THAT_IS_THERE.fullmatch(self.text[others[-1].end:high]))
            entries = others if compared else entries + others
        if m or _TAKING.search(before) or (
                _AFTER_PUT.match(after) and not _ELSEWHERE.match(after)) or (
                _JUST_ADDED.match(after) and not re.search(r"\w[^,;:.!?]*$", before)) or (
                _FIND_IN.search(before) and re.match(
                    rf"\s+{_IN_CART}", after, re.IGNORECASE | re.VERBOSE)) or (
                put and _IS_PUT.match(after)):
            for e in entries:
                held = [q for n, q in cart if e.means and n in e.means]
                if e.means and (not held or (put and (e.number or 0) > sum(held))):
                    yield self._statement(e)

    def _is_spare(self, entry: _Entry) -> bool:
        """Whether the words beside a removed product say that it was one too many."""
        start, end = next(((s, e) for s, e, _ in self.seen.mentions
                           if entry.start <= s < entry.end), (entry.start, entry.end))
        return bool(_SPARE_BEFORE.search(self.text[max(0, start - 30):start])
                    or _SPARE_AFTER.match(self.text, end))

    def _statement(self, entry: _Entry) -> WrongCount:
        return WrongCount(entry.start, entry.end, self._told([self.cart]), True)

    def _answer(self) -> _List | None:
        """A sentence that is only a list, after the question what or whether everything is in
        the cart: "Yes: the keyboard and the SSD." """
        if self.seen.is_line:
            return None         # judged with the other lines
        visitor, start = self.seen.visitor, _YES.match(self.text).end()
        what = _ASKS_WHAT.search(visitor) or _ASKS_IN.search(visitor)
        asks = what or _ASKS_ALL.search(visitor)
        if all_there := _IS_ALL.match(self.text, start):
            start = all_there.end() + len(re.match(rf"\W*(?:(?:there|in|here|ah[íi]"
                                                   rf"|a[íi])\b)?(?: (?:in|en"
                                                   rf"|no) (?:\w+ )?{_CART})?[\s:,–—-]*",
                                                   self.text[all_there.end():]).group())
        elif not asks:
            return None
        elif has := _YOU_HAVE_IT.match(self.text, start):
            start = has.end()
        entries, stop = self._entries(start)
        if not entries or not any(e.means for e in entries) or (
                not what and len(entries) < 2):
            return None
        rest = _ARE_THERE.sub("", self.text[stop:], count=1)
        entries = [replace(e, number=e.number or 1) if _ONE_THING.match(self.text, e.start) else e
                   for e in entries]
        if m := _AMOUNT_ASIDE.match(rest):
            rest = rest[m.end():]
        if re.search(r"\w", rest) and not _OF_EACH.fullmatch(rest.strip(" ,.;!")):
            return None
        return _List(tuple(entries), "cart", True)

    def _item_start(self, at: int) -> int:
        """Where the item begins whose product word is at `at`: "2 " or "a " before it."""
        for m in _ITEM_HEAD.finditer(self.text, max(0, at - 30), at):
            if m.end() == at and m.group():
                return m.start()
        return at

    def _list_form(self, start: int, stop: int, entries: list[_Entry]) -> tuple[str, bool] | None:
        """Of what the list at `start` is, if the words before it say so."""
        before = self.text[max(0, start - _NEAR):start]
        after = self.text[stop:stop + _NEAR]
        if not entries or _MORE_THAN.match(self.text, entries[0].end) or (
                _JUST_PUT.search(before) or _THERE_IS_NO.search(before)):
            return None
        m, whole = _CART_HAS.search(before), True
        if m and m["within"] and not _ONLY_ADVERBS.fullmatch(_last_part(before[:m.start()])):
            m = None
        if not m and (m := _CART_LABEL.search(before) or _IN_CART_ARE.search(before)):
            # "Both are in your cart: …" is about those two.
            whole = not _SEVERAL_ARE.search(before[:m.end("cart")])
        of = "order" if m and re.search(_ORDER, m["cart"], re.IGNORECASE) else "cart"
        if not m and (m := _HAVE.search(before)):
            place = _REST_IN_CART.match(self.text, entries[0].end) or _REST_IN_CART.match(after)
            you = m["you"] and not _FINDS.search(m["you"])
            numbers = [e.number is not None for e in entries]
            # "You now have 1 …": nothing but the cart is counted so.
            if place and entries[0].number is None and _SUPPOSED_WITH.fullmatch(m["has"] or ""):
                m = None        # "With the mouse in your cart, …"
            elif place:
                of = "order" if place["order"] else "cart"
            elif you and (all(numbers) or _IS_LEFT.search(m["you"])) and (
                    len(numbers) > 1 or _NOW_IS.search(before[-40:]) or self.talk.of_cart) and not (
                    self.talk.offered):
                of = "order" if re.search(_ORDER, self.text, re.IGNORECASE) else "either"
            else:
                m = None
        if not m and _ARE_IN_CART.match(self.text, entries[-1].end) and not _JUST_PUT.search(
                before):
            other = _IF.search(before) or self._is_of_another_cart(0, start, after)
            return None if other else ("cart", False)
        begin = m.start() if m else 0
        if not m and re.search(r":\s*$", before) and NAME not in before:
            lead = re.split(r"[.;!?]\s", before)[-1]
            if found := self.intro(lead):
                of, whole = found
                m, begin = _LAST.search(before), len(before) - len(lead)
        if m and not self._is_of_another_cart(start - len(before) + begin, start, after):
            return of, whole
        return None

    def intro(self, lead: str) -> tuple[str, bool] | None:
        """Of what a list is that `lead`, the words before a colon, announces, and whether it can
        be whole: "Your cart has the following:", "Ahora tienes:"."""
        lead = lead.rstrip(" :*\n")
        if _LABEL_ONLY.fullmatch(lead):
            return "cart" if _THEIRS.search(lead) else "order", True
        if (_PUT_IN.search(lead) or _OFFERS_ELSE.search(lead) or _IF.search(lead)
                or self.categories.search(lead) or _WE_SELL.search(lead) or not
                _SAYS_HOLDS.search(lead)):
            return None
        whole = not _SEVERAL_ARE.search(lead) and not _IS_PART.search(lead)
        if _THEIRS.search(lead):
            return "cart", whole
        if re.search(_DET + _ORDER, lead, re.IGNORECASE):
            return "order", whole
        you = _YOU_HOLD.search(lead)
        if you and not _FINDS.search(you.group()) and (
                _NOW_IS.search(lead) or self.talk.of_cart) and not self.talk.offered:
            return "either", whole
        return None

    def _entries(self, position: int) -> tuple[list[_Entry], int]:
        """The products listed from `position` on, and where the list ends."""
        out: list[_Entry] = []
        end = position
        while len(out) < _LONGEST_LIST and position < len(self.text):
            if position not in self.read:
                self.read[position] = self._entry(position)
            if not (entry := self.read[position]):
                break
            out.append(entry)
            end = entry.end
            if m := _AMOUNT_ASIDE.match(self.text, end):
                end = m.end()
            joined = _AND_NEXT.match(self.text, end)
            if m := _REST_IN_CART.match(self.text, end):       # "2 … in your cart, plus your …"
                place = m.end("cart") if m["cart"] else m.end("order")
                joined = _AND_NEXT.match(self.text, place)
            if not joined or joined.end() == joined.start() or not joined.group().strip():
                break
            position = joined.end()
        return out, end

    def _entry(self, position: int) -> _Entry | None:
        if m := _BESIDE_NAME.match(self.text, position):
            number = None if m["number"].casefold() in _ARTICLES else _value(m["number"])
            return _Entry(m.start(), m.end(), frozenset([self.names[m.start("name")]]), number)
        if m := _NAME_FIRST.match(self.text, position):
            number = m["number"] or m["times"]
            return _Entry(m.start(), m.end(), frozenset([self.names[m.start("name")]]),
                          int(number) if number else None)
        head = _ITEM_HEAD.match(self.text, position)
        first = head.end() if head else position
        word = next((x for x in self.seen.mentions if x[0] == first), None)
        if word is None:
            m = _BESIDE_WORDS.match(self.text, position)
            if not m or _IS_THINGS.search(m.group()):
                return None
            word = next((x for x in self.seen.mentions if m.start() <= x[0] < m.end()), None)
            return _Entry(m.start(), m.end(), word[2] if word else None,
                          _value(m.group().split()[0]) if word and (
                              m.group().split()[0].casefold() in _WORDS or
                              m.group().split()[0].isdigit()) else None)
        tail = _ITEM_TAIL.match(self.text, word[1])
        end = tail.end() if tail and _ITEM_ENDS.match(self.text, tail.end()) else word[1]
        number = head["number"] if head else None
        return _Entry(position, end, word[2],
                      _value(number) if number and number.casefold() not in _ARTICLES else None)

    def _is_whole(self, start: int, stop: int, entries: Sequence[_Entry], in_lines: bool = False
                  ) -> bool:
        """Whether a list says that nothing else is there. One product alone does only with
        "only", as the answer to what is in the cart, or as a list in lines."""
        before = re.split(r"[.;!?]\s", self.text[max(0, start - _NEAR):start])[-1]
        after = re.split(r"[.;!?](?:\s|$)", self.text[stop:])[0]
        if _IS_PART.search(before) or _AND_OTHERS.search(after) or _BUT_FOR.search(before):
            return False
        visitor = self.seen.visitor
        if _ASKS_HOW_MANY.search(visitor) and not talk_of_visitor(visitor).how_many:
            return False        # "How many mice do I have?"
        # "There is only one speaker left": of the speakers.
        only = _ONLY.search(before[-40:]) and not _IS_LEFT.search(
            self.text[start - len(before):stop + len(after)])
        return in_lines or len(entries) > 1 or bool(only or _ASKS_WHAT.search(visitor))

    def wrong_in(self, listed: _List) -> list[WrongCount]:
        """What is wrong with a list; nothing if it fits one of the carts it can be about."""
        if _OF_EACH.search(self.text):
            listed = replace(listed, entries=tuple(
                replace(e, number=e.number or 1) for e in listed.entries))
        carts = self._carts(listed.of) or [self.cart]
        found = [self._wrong_with(listed, lines) for _, lines in carts]
        if not found or not all(found):
            return []
        told, of_cart = self._told(carts), carts == [self.cart]
        return [WrongCount(e.start, e.end, told, of_cart, leaves_out) for e, leaves_out in found[0]]

    def _wrong_with(self, listed: _List, lines: Lines) -> list[tuple[_Entry, bool]]:
        out, left = [], dict(lines)
        for entry in listed.entries:
            if entry.means is None:
                continue
            here = [q for n, q in lines if n in entry.means]
            if not here or (entry.number is not None and len(here) == 1
                            and here[0] != entry.number):
                out.append((entry, False))
        if out or not listed.whole:
            return out
        exact = [e for e in listed.entries if e.means and len(e.means) == 1]
        for entry in exact:
            left.pop(next(iter(entry.means)), None)
        for name in self.seen.later:
            left.pop(name, None)
        for entry in listed.entries:
            if entry not in exact and left:
                left.pop(next((n for n in left if not entry.means or n in entry.means), ""), None)
        if not left:
            return []
        first, last = listed.entries[0], listed.entries[-1]
        return [(replace(first, end=last.end), True)]


def _last_part(text: str) -> str:
    """The clause that `text` ends in."""
    return text[max((m.end() for m in _SOFT.finditer(text)), default=0):]


def _content(lines: Lines) -> str:
    total, products = sum(q for _, q in lines), len(lines)
    held = ", ".join(f"{q} × {n}" for n, q in lines)
    return (f"{total} item{'s' * (total != 1)} of {products} "
            f"{'different products' if products != 1 else 'product'} ({held})")


def wrong_counts(text: str, names: dict[int, str], categories: re.Pattern[str], cart: Lines,
                 orders: Sequence[Lines], spoken_of: str | None,
                 talk: Talk = Talk(), sums: Mapping[int, Sequence[Held]] | None = None,
                 seen: Seen = Seen()) -> list[WrongCount]:
    """The wrong counts of one sentence, in which names and amounts are masked. `talk` is what
    the words before it are about, `sums` the amounts that are the sum of the cart or an order,
    `seen` what else the judge needs to know."""
    out = []
    for start, piece in _pieces(_without_quotes(text)):
        here = {at - start: name for at, name in names.items() if at >= start}
        judge = _CountJudge(piece, here, categories, cart, orders, spoken_of, talk,
                            {at - start: held for at, held in (sums or {}).items()},
                            replace(seen, mentions=[(s - start, e - start, m) for s, e, m in
                                                    seen.mentions if s >= start]))
        out += [replace(w, start=w.start + start, end=w.end + start) for w in judge.wrong()]
        talk = _talk_after(piece, talk)
    return out


@dataclass(frozen=True)
class ListLine:
    """A line of a list: its text with masked names and amounts, the names, the product words."""

    text: str
    names: Mapping[int, str]
    mentions: Sequence[Mention]


def is_cart_heading(text: str) -> bool:
    """A line above a list that says no more than that this is the cart: "**Your cart**"."""
    return bool(_CART_HEADING.fullmatch(text))


def wrong_list(intro: str, lines: Sequence[ListLine], categories: re.Pattern[str], cart: Lines,
               orders: Sequence[Lines], talk: Talk, later: frozenset[str], visitor: str
               ) -> WrongCount | None:
    """What is wrong with a list in lines below `intro`, "Your cart has:", if that says what the
    cart or an order holds."""
    piece = ([p for _, p in _pieces(_without_quotes(intro))] or [""])[-1]
    judge = _CountJudge(piece, {}, categories, cart, orders, None, talk, {},
                        Seen(later=later, visitor=visitor))
    # Without words that say what it is, a list of quantities is the cart's.
    neutral = not piece or bool(_NEUTRAL.fullmatch(piece))
    heading = is_cart_heading(intro)
    of_cart = bool(cart) or re.search(_CART, intro, re.IGNORECASE)
    said = ("cart" if of_cart else "either", True) if heading else (
        "either", True) if neutral else judge.intro(piece)
    if not said or judge._is_of_another_cart(0, len(piece), ""):
        return None
    of, whole = said
    entries = []
    for line in lines:
        reader = _CountJudge(line.text, dict(line.names), categories, cart, orders, None, talk, {},
                             Seen(line.mentions))
        entry = reader._entry(len(line.text) - len(line.text.lstrip()))
        if entry is None:
            if _AND_OTHERS.search(line.text):
                whole = False
            continue
        if entry.number is None and (m := _QUANTITY_AFTER.match(line.text, entry.end)):
            entry = replace(entry, number=_value(m["number"]))
        entries.append(entry)
    if not entries or neutral and not heading and (
            not piece and len(entries) < 2 or any(e.number is None for e in entries)):
        return None
    whole = whole and not any(_IS_PART.search(line.text) for line in lines) and (
        heading or judge._is_whole(0, len(piece), entries, in_lines=said[0] == "cart"))
    wrong = judge.wrong_in(_List(tuple(entries), of, whole))
    return wrong[0] if wrong else None
