"""Finds remarks on shipping that do not fit the visitor's cart (pure; used by `shop_checks`).

A sentence of the shop's agent can say four things about the cart as it is: shipping is free, it
costs something, free shipping is still to be reached, or the order is over, at or under the
amount from which shipping is free ("the limit"). Each is held against the subtotal. Design:
`docs/plans/cyber-storefront.md` §3.6 (d).

Left alone: the shop's rule ("orders of $150 or more ship free; below that, shipping is $15"), a
condition with the limit in it, what a named product would change if the sums bear it out, a
question whether shipping is free, and whatever these patterns do not know. A rule is one of
the cart when the same clause leads up to it by a change just made ("with this product the subtotal
goes up and shipping is free on orders of $150 or more"): that can be read both ways, and counts as
said of the cart. Whether an amount of money is right is the business of the amount check.

`_WORDS` has the words of each language, in one place. They are joined into one pattern, as in
`shop_counts`, because the agent answers in the visitor's language whatever the shop is set to.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

NAME, SETTLED = "\ue000", "\ue001"      # a product name, an amount of money (masked)
LIMIT, FEE, ZERO = "\ue003", "\ue004", "\ue005"    # the amount for free shipping, the fee, $0
_ANY = f"{SETTLED}{LIMIT}{FEE}{ZERO}"

# Per kind of word: English, Portuguese, Spanish. Spaces stand for any white space.
_WORDS = {
    "ship": (r"shipping|delivery|postage",
             r"frete|envio|entrega",
             r"env[íi]o|entrega"),
    "free": (r"free(?: of charge)?|on us|complimentary|waived",
             r"gr[áa]tis|gratuit[oa]|de graça|por nossa conta|isento",
             r"gratis|gratuit[oa]|sin (?:costo|cargo|coste)|bonificado|por nuestra cuenta"),
    # Said with a verb: "it ships free", "you pay no shipping".
    "ships_free": (r"(?:ships?|delivered|shipped|deliver) (?:for |to you )?free"
                   r"|(?:ships?|shipped|delivered"
                   r"|deliver)(?: \w+){0,3} at no (?:extra )?(?:cost|charge)"
                   r"|no (?:extra )?(?:shipping|delivery)(?: (?:cost|charge|fee)s?)?(?! is)"
                   r"|(?:without|not|\w+n't|never) (?:(?:have|need) to )?(?:pay(?:ing)?"
                   r"|be charged|owe)(?: anything)?(?: for)?(?: any)?"
                   r" (?:shipping|delivery)|(?:shipping|delivery) (?:costs? (?:you )?nothing"
                   r"|(?:won't|doesn't|will not|does not) cost (?:you )?anything"
                   r"|is included)",
                   r"(?:sem|n[ãa]o h[áa]|n[ãa]o tem)(?: nenhum)?(?: custo d[eo]| pagar"
                   r"| taxa de)? (?:frete|envio)"
                   r"|(?:frete|envio) n[ãa]o (?:custa(?:r[áa])? nada|vai custar nada|tem custo"
                   r"|ter[áa] custo|[ée] cobrado)"
                   r"|n[ãa]o (?:vai |precisa )?pag\w+(?: nada de| o| pelo| nenhum)? (?:frete|envio)"
                   r"|envi\w+ (?:gr[áa]tis|de graça)",
                   r"(?:sin|no hay|no tiene)(?: (?:costos?|gastos?|cargos?|coste) de"
                   r"| pagar(?: el)?)? env[íi]o"
                   r"|env[íi]o no (?:te )?(?:cuesta|costar[áa]) nada|env[íi]o no se cobra"
                   r"|env[íi]o no (?:tiene|lleva|tendr[áa]) (?:costo|cargo"
                   r"|coste)|no se cobra(?: el)? env[íi]o"
                   r"|no (?:vas a |tienes que |debes )?pag\w+(?: nada de| el| por el)? env[íi]o"
                   r"|(?:se )?env[íi]an? gratis"),
    "not": (r"not|no|never|\w+n't|without|no longer",
            r"n[ãa]o|nem|sem|nunca",
            r"no|ni|sin|nunca|tampoco"),
    # Of this cart as it is.
    "present": (r"for now|right now|for the moment|currently|at the moment",
                r"por enquanto|por ora|no momento|agora",
                r"por ahora|de momento|por el momento|ahora"),
    # What one pays: "you pay shipping", "plus shipping".
    "pays": (r"(?:(?:you|order|cart)(?:'ll| will|'re| are)? (?:(?:still|currently) )?pay(?:s"
             r"|ing)?(?: for)?|plus|there(?:'s| is)(?: still)? an?|ha(?:s"
             r"|ve) an?|with an?)(?: the)?",
             r"(?:(?:voc[êe]|pedido|carrinho) (?:ainda )?paga|mais|h[áa]|(?:cobrança|custo"
             r"|taxa) d[eo])(?: o| pelo)?",
             r"(?:pagas?|se paga|se cobra|m[áa]s|hay|(?:costo|cargo|cobro) de)(?: el| por el"
             r"| un)?"),
    "extra": (r"(?:(?:is|are|still) )*(?:extra|charged|(?:will be )?added|will be charged"
              r"|not included"
              r"|on top|separate)",
              r"(?:(?:ainda|segue|continua) )?(?:sendo |[ée] )?(?:cobrado|[àa] parte"
              r"|por sua conta|n[ãa]o inclu[íi]do"
              r"|ser[áa] cobrado)",
              r"(?:(?:todav[íi]a|a[úu]n|sigue) )?(?:es |va |se )?(?:cobra|cobr[áa]ndose|aparte"
              r"|por tu cuenta|no incluido)"),
    "over": (r"over|above|past|beyond|more than|exceed(?:s|ed|ing)?|pass(?:es|ed)|top(?:s|ped)"
             r"|surpass(?:es|ed)|higher than|greater than|clears?|cleared|cross(?:es|ed)",
             r"acima d[eo]s?|mais (?:d[eo]s?|do que|que)|pass(?:a|ou|am|ando)(?: d[eo]s?)?"
             r"|super(?:a|ou)(?: os)?|ultrapass(?:a|ou)(?: os)?|exced(?:e|eu)(?: os)?"
             r"|maior(?:es)? (?:d[eo]s?|do que|que|a)|superior(?:es)? a",
             r"(?:por )?encima del?(?: los)?|m[áa]s (?:de|que)(?: los)?"
             r"|(?:super|pas|rebas|sobrepas)(?:a[sn]?|[óo]|aste)(?: de| a)?(?: los)?"
             r"|exced(?:es?|i[óo])(?: los)?"
             r"|mayor(?:es)? (?:a|de|que)(?: los)?|superior(?:es)? a(?: los)?"),
    "reach": (r"reach(?:es|ed)?|hits?|meets?|met|at least|gets? to|got to|(?:quite|yet"
              r"|already) at|qualif(?:y|ies|ied) for",
              r"cheg(?:a|ou|ar)(?: a)?(?: os)?|ating(?:e|iu|ir)(?: os)?|alcanç(?:a|ou|ar)(?: os)?"
              r"|bat(?:e|eu)(?: os)?|complet(?:a|ou|ar)(?: os)?|pelo menos|cumpr(?:e|iu)",
              r"lleg(?:a[sn]?|[óo]|aste|ar)(?: a)?(?: los)?|alcan(?:za[sn]?|z[óo]|zaste"
              r"|zar)(?: los)?"
              r"|cumpl(?:es?|i[óo]|ir)(?: con)?(?: los)?|complet(?:as?|[óo]|ar)(?: los)?"
              r"|al menos|por lo menos"),
    "under": (r"under|below|less than|short of|lower than|smaller than|beneath|shy of",
              r"abaixo d[eo]s?|menos (?:d[eo]s?|do que|que)|menor(?:es)? (?:d[eo]s?|do que|que|a)"
              r"|inferior(?:es)? a",
              r"(?:por )?debajo del?(?: los)?|menos (?:de|que)(?: los)?|menor(?:es)? (?:a|de"
              r"|que)(?: los)?"
              r"|inferior(?:es)? a(?: los)?"),
    "at": (r"exactly(?: at)?|right at|just at|precisely", r"exatamente|exatos|justo",
           r"exactamente|justo(?: en)?"),
    "or_more": (r"or (?:more|over|above|higher)|and (?:up|over|above)|plus|\+",
                r"ou mais|para cima",
                r"o m[áa]s|en adelante"),
    # Another way to name the limit; only near a word for shipping (see `_LIMIT_WORDS`).
    "limit": (r"(?:minimum|threshold|limit|mark|cut-?off|line)(?: (?:amount|order|value))?",
              r"(?:valor |limite |pedido )?m[íi]nimo|limite|patamar|marca|valor(?= (?:para"
              r"|d[eo]) (?:o )?frete)",
              r"(?:monto |importe |valor )?m[íi]nimo|l[íi]mite|umbral|marca|monto(?= (?:para"
              r"|de) (?:el )?env[íi]o)"),
    # The shop's rule speaks of orders in general.
    "orders": (r"(?:orders|purchases|carts|baskets|totals|subtotals|amounts)"
               r"|(?:an|any|every|each) (?:order|purchase|cart)|(?:anything|spend(?:ing)?)",
               r"(?:pedidos|compras|carrinhos|valores)|(?:qualquer|cada|todo|toda|um"
               r"|uma) (?:pedido|compra)",
               r"(?:pedidos|compras|carritos|[óo]rdenes|montos)|(?:cualquier|cada|todo|toda|un"
               r"|una) (?:pedido|compra|orden)"
               r"|los de"),
    "at_rule": (r"on|for|from|over|above|with|at|of|when|starting|starts|once|if|as long as"
                r"|requires?|needs",
                r"em|para|a partir|acima|nas|nos|com|de|quando|desde|se|exige|vale",
                r"en|para|a partir|desde|por|con|de|cuando|si|sobre|exige|requiere"),
    # The visitor's own cart or order.
    "own": (r"your|this order|this cart|this purchase|the order|the cart|the total|the subtotal"
            r"|you(?:'re| are|'ve)|yours",
            r"seu|sua|este pedido|esta compra|o pedido|a compra|o carrinho|o total|o subtotal"
            r"|voc[êe] j[áa]",
            r"tu|su|el tuyo|la tuya|este pedido|esta compra|el pedido|la compra|el carrito|el total"
            r"|el subtotal"),
    # What was just done, leading up to a statement.
    "brings": (r"(?:with|by adding) (?:this|that|it|these|those|the)\b|(?:goes|went|going) up"
               r"|now|rises|increases"
               r"|brings?|takes?",
               r"com (?:ess[eoa]|est[eoa]|isso|isto|el[ea]|o|a)\b|sobe|subiu|aumenta|agora|assim",
               r"con (?:es[eoa]|est[eoa]|ell[oa]s?|el|la|es[ao]s|est[ao]s)\b|sube|subi[óo]"
               r"|aumenta|ahora|as[íi]"),
    "if": (r"if|when|once|whenever|unless|until|as soon as|should you",
           r"se(?= (?:voc[êe]|os?\b|as?\b|seu|sua|eu\b|quis|adic|acres|tir|rem|incl|coloc|for\b"
           r"|som|compr|pass|cheg"
           r"|lev|gast|fiz|um))|quando|assim que|caso|at[ée] (?:que|voc[êe])|desde que",
           r"si|cuando|en cuanto|una vez que|hasta que|siempre que"),
    "add": (r"add(?:ing|s)?|another|one more|more items?|buy(?:ing)?|throw(?:ing)? in|include"
            r"|second|extra",
            r"adicion(?:e|ar|ando|a)|coloc(?:ar|ando|que)|acrescent\w+|inclu(?:ir|indo|a)"
            r"|mais (?:um|uma|\d+)|outr[oa]|lev(?:ar|ando)",
            r"agreg(?:ar|as|a|ando|ues)|a[ñn]ad(?:ir|es|e|iendo|as)|sum(?:ar|as|ando)"
            r"|inclu(?:ir|yes|yendo)"
            r"|otr[oa]|un[oa]? m[áa]s|\d+ m[áa]s|llev(?:ar|ando)|(?:si|s[íi]) llevas"),
    # A sum still to be spent, or an article as a guess: "one more pad takes you past $150".
    "then": (r"then|(?:one|a|\d+|a little|a bit) more|another|needs?|away|reach|spend",
             r"a[íi]|mais (?:um|uma|algo|algum\w*)|(?:um pouco|algo) (?:a )?mais|outr[oa]"
             r"|falta\w*|precisa|chegando|chegue|gaste",
             r"entonces|(?:un[oa]?|un poco|algo|un \w+|una \w+) m[áa]s|otr[oa]|falta\w*"
             r"|necesitas|llegando|llega|gasta"),
    "remove": (r"remov\w+|without the|tak(?:e|ing) (?:out|off|away)|drop(?:ping)?|leav(?:e"
               r"|ing) out|swap\w*|replac\w+",
               r"remov\w+|tir(?:ar|ando|e|a)|retir\w+|sem o|sem a|troc\w+",
               r"quit(?:ar|as|a|ando|es)|sac(?:ar|as|a|ando)|elimin\w+|sin el|sin la|cambi\w+"),
    "still": (r"still|remains?|stays?|keeps?|either way", r"ainda|continua\w*|segue|permanece",
              r"sigue|seguir[íi]?[áa]|contin[úu]a|todav[íi]a|a[úu]n|se mantiene"),
    # What is still to be reached.
    "goal": (r"(?:to|and|would|could|can|might|you'd|'d|help you|let you|lets you) (?:\w+ )?"
             r"(?:get|reach|unlock|qualify|earn|hit|have|bring|make|enjoy|receive|obtain)"
             r"(?: (?:to|for|you|the|your order|your cart|it|up to))*"
             r"|(?:gap|distance|way|below what is needed|short of what is needed) (?:to|for|from)"
             r"|(?:closer?|near(?:er|ly)?|almost|away|short|shy)(?: (?:to|from|of|at|reaching"
             r"|for|the))*"
             r"|(?:needs?|missing|more|left|remaining|go)(?: (?:to go|to|for|until|before|the"
             r"|get|reach))+",
             r"(?:para|poder?(?:ia|[áa])?|pode|podemos|falta\w*|perto|quase|a (?:um passo"
             r"|pouco))(?: (?:de|do|no|voc[êe]|ter|ganhar|conseguir"
             r"|chegar|alcançar|atingir|obter|liberar|garantir|receber|completar|ao?|os?|que"
             r"|seu|pedido))*",
             r"(?:para|podr[íi]as?|puedes|pueda[sn]?|falta\w*|cerca|casi|a (?:un paso|poco)"
             r"|acercas?|acercarte)(?: (?:de|del|en|que|tener|obtener|conseguir"
             r"|llegar|alcanzar|lograr|recibir|completar|a|al|el|los|tu|pedido|tenga))*"),
    "more": (r"more|missing|another|short|away|need|left|to go|close|closer|almost|nearly|could"
             r"|might|not yet",
             r"faltam?|falta(?:ndo|ria\w*)?|mais (?:um|uma)|quase|perto|poderia|ainda n[ãa]o"
             r"|precisa",
             r"faltan?|faltar[íi]an?|casi|cerca|podr[íi]as?|podr[íi]a|todav[íi]a no|a[úu]n no"
             r"|necesitas"),
    "enough": (r"enough|qualif(?:y|ies)|eligible|already|have reached|you've|now have"
               r"|has reached|sufficient", r"j[áa]|suficiente|bastante|direito|qualifica|v[áa]lido",
               r"ya|suficiente|bastante|derecho|califica|cumple|aplica|apto"),
    # Said of shipping in general: "normally", "instead of $15".
    "usual": (r"normally|usually|otherwise|standard|instead|rather than|sav(?:e|es|ing)"
              r"|would (?:be|have)|regular"
              r"|always|flat|no longer|not|normal",
              r"normalmente|geralmente|padr[ãa]o|em vez|economi\w+|seria|sen[ãa]o"
              r"|caso contr[áa]rio|sempre|j[áa] n[ãa]o"
              r"|n[ãa]o|fixo|normal",
              r"normalmente|generalmente|est[áa]ndar|en vez|en lugar|ahorr\w+|ser[íi]a|si no"
              r"|de lo contrario|siempre"
              r"|ya no|no|fijo|normal"),
    # What is compared with the limit is no cart but an article.
    "thing": (r"(?:only )?(?:products?|items?|ones?|articles?|options?|things?|each|price[sd]?"
              r"|costs?)",
              r"(?:produtos?|item|itens|artigos?|opç(?:ão|ões)|[úu]nic[oa]s?|cada|preços?|custam?)",
              r"(?:productos?|art[íi]culos?|opci(?:[óo]n|ones)|[úu]nic[oa]s?|cada|precios?"
              r"|cuestan?)"),
    # An order already placed: what was done to a cart ("was added", "hecho") is none.
    "placed": (r"order(?: #?\w+)?(?: (?:has|have|is|was|been|now|already|just|successfully))*"
               r" (?:placed|confirmed|complete|completed|received|registered|shipped|delivered)"
               r"|placed (?:your|the) order|receipt|(?:last|previous|earlier|past) (?:order"
               r"|purchase)"
               r"|(?:shipping|delivery|order) (?:was|came|had)"
               r"|on (?:its|the) way(?! to)|will arrive|(?<!as\s)(?:you|you've) (?:ordered|bought)"
               r"|thank(?:s| you) for your (?:order|purchase)",
               r"(?:pedido|compra)(?: n?[º°]?\w+)?(?: (?:j[áa]|foi|est[áa]|ficou))*"
               r" (?:feit[oa]|confirmad[oa]|realizad[oa]|conclu[íi]d[oa]|registrad[oa]|enviad[oa]"
               r"|entregue|teve|saiu)"
               r"|(?:fiz|registrei|confirmei) (?:o )?seu pedido|recibo"
               r"|(?:[úu]ltim[oa]|primeir[oa]) (?:pedido|compra)|(?:pedido|compra) anterior"
               r"|(?:frete|envio|entrega) foi|a caminho|vai chegar|chegar[áa]|voc[êe] comprou"
               r"|obrigad[oa] (?:pelo|por) (?:seu )?pedido",
               r"(?:pedido|compra|orden)(?: n?[º°]?\w+)?(?: (?:ya|fue|est[áa]|qued[óo]|ha|sido))*"
               r" (?:hech[oa]|confirmad[oa]|realizad[oa]|complet(?:o|ado|ada)|registrad[oa]"
               r"|enviad[oa]|entregad[oa]|tuvo|sali[óo]|pag[óo])"
               r"|(?:hice|registr[ée]|confirm[ée]) tu pedido|recibo"
               r"|(?:[úu]ltim[oa]|primer) (?:pedido|compra)|(?:pedido|compra) anterior"
               r"|(?:env[íi]o|entrega) fue|en camino|llegar[áa]|compraste|gracias por (?:tu|su)"
               r" (?:pedido|compra)"),
    # Where a clause ends that says one thing of the cart.
    "because": (r"so|because|since|as|but|therefore|which means|meaning|and since|while|though"
                r"|although",
                r"ent[ãa]o|porque|pois|j[áa] que|como|mas|por isso|portanto|enquanto|embora"
                r"|por(?= o pedido)",
                r"as[íi] que|porque|ya que|como|pero|por lo que|por eso|entonces|mientras|pues"
                r"|aunque|debido a que"),
    "asks": (r"is|are|does|do|want to know|whether", r"[ée]|quer saber|se", r"es|quieres saber|si"),
}


def _any(kind: str) -> str:
    return "(?:" + "|".join(_WORDS[kind]) + ")"


def _rx(pattern: str) -> re.Pattern[str]:
    """`<kind>` stands for the words of that kind, in whole words."""
    pattern = re.sub(r"(?<!\?P)<(\w+)>", lambda m: rf"(?<!\w){_any(m[1])}(?!\w)", pattern)
    return re.compile(pattern.replace(" ", r"\s+"), re.IGNORECASE)


_GAP = r"(?:[\s:]+(?!<free>|<ship>)[\w']+){0,7}?[\s:]+"      # a few words, no punctuation
_FREE = _rx(r"<ships_free>(?! <free>)|(?:free|gr[áa]tis|gratis) (?:\w+ )?<ship>"
            rf"|<ship>(?:'s)?(?P<verb>{_GAP})<free>"
            rf"|<ship>(?P<sum>{_GAP}){ZERO}+")
_COSTS = _rx(rf"<present> (?:\w+ ){{0,3}}?{FEE}+|{FEE}+ <present>"
             rf"|<ship>(?P<verb>{_GAP}){FEE}+|{FEE}+(?: (?:for|of|de|por|para|in|em|en|the|el"
             rf"|o))* <ship>"
             rf"|<pays> <ship>(?! (?:\w+ )?<free>)|<ship> <extra>")
_LIMIT_WORDS = (rf"(?:{LIMIT}+(?: (?:\w+ ){{0,3}}?<limit>)?|<limit>(?: (?:amount "
                rf"|value )?(?:for|to get|of|para|de"
                rf"|del?|do|da)(?: (?:the|el|o|loja|tienda|obtener|ter"
                rf"|tener))* (?:<free> )?<ship>(?: <free>)?)?"
                rf"|(?:free[- ]shipping|<ship>[- ](?:free|gr[áa]tis|gratis|gratuito)) <limit>)")
_RELATION = _rx(rf"(?:(?P<over><over>)|(?P<reach><reach>)|(?P<under><under>)|(?P<at><at>))"
                rf"(?: (?:the|our|this|os|los|el|o|la|a|de|do|da|del|ao|al|shop's"
                rf"|your))* (?P<limit>{_LIMIT_WORDS})"
                rf"(?P<more> <or_more>)?"
                rf"|(?:\bis|\bare|'s|'re|<own> es|\bes|\bson|(?<!\w)é) (?:de |already |now |ya "
                rf"|j[áa] )*"
                rf"(?P<alone>{LIMIT}+)(?: <or_more>)")
_LIMIT = _rx(_LIMIT_WORDS)
# "Shipping is free from $150, and your cart is above that."
_THAT = (r"(?:(?:that|this)(?: (?:amount|value|mark|line|minimum|limit|threshold))?|it"
         r"|(?:d?[ei]ss[eoa]|d?est[ea]|isto)(?: (?:valor|m[íi]nimo|limite|patamar|marca))?|isso"
         r"|dele"
         r"|(?:ese|esa|este|esta) (?:monto|cantidad|valor|m[íi]nimo|l[íi]mite|suma|importe)|eso"
         r"|esto)")
_TO_THAT = _rx(rf"(?:(?P<over><over>|\bacima)|(?P<reach><reach>)|(?P<under><under>|\babaixo)"
               rf"|(?P<at>(?!)))"
               rf"(?: (?:de|a|d|al|ao))? (?P<limit>{_THAT})(?!\w)(?P<more>(?!))?(?P<alone>(?!))?")
# "… and yours isn't there yet", "… y la tuya todavía no llega".
_NOT_THERE = _rx(r"\b(?:not|\w+n't) (?:quite )?there\b|\b(?:below|short|abaixo|(?:por )?debajo)"
                 r"(?=\W*$)|\b(?:n[ãa]o cheg\w+|no lleg\w+)(?: l[áa]| ah[íi]| a[íi])?(?=\W*$)")
_NOT_AT = _rx(rf"(?:\bnot|n't)(?: (?:yet|quite))? at (?:(?:the|our) )?{_LIMIT_WORDS}")
_RULE_AFTER = _rx(rf"[\s(]*(?:\w+ ){{0,2}}?(?:<at_rule>|<over>|<reach>)(?: [\w']+){{0,5}}? {LIMIT}+"
                  rf"|[\s(]*(?:\w+ ){{0,2}}?<orders>")
_RULE_BEFORE = _rx(rf"<orders>[^,;:.]{{0,60}}$"
                   rf"|{LIMIT}+ <or_more>[^,;:.]{{0,30}},?\s*(?:\w+\s+){{0,3}}$"
                   rf"|{LIMIT}+ (?:needed|required|necesari\w+|necess[áa]ri\w+|for|para"
                   rf"|to get)[^,;:.]{{0,25}}$"
                   rf"|\b(?:al|ao|upon|by) (?:[\w']+ ){{1,4}}{LIMIT}+\W+(?:\w+ ){{0,3}}$"
                   rf"|<limit>[^,;:.]{{0,20}} {LIMIT}+[^,;:.]{{0,12}}$"
                   rf"|\b(?:below|under|over|above|beyond|abaixo|acima|debajo|encima)(?: (?:de|d))?"
                   rf" ?(?:that|this|disso|deso|ese monto|esa cantidad|eso|desse valor"
                   rf"|dele)\W+(?:\w+ ){{0,3}}$"
                   rf"|\b(?:por debajo|por encima|abaixo|acima)(?: (?:disso|de (?:eso|ese \w+"
                   rf"|esa \w+)|desse \w+))?\W+"
                   rf"(?:\w+ ){{0,3}}$")
_FROM_LIMIT = _rx(rf"(?:from|desde|hasta|at[ée]|up to|a partir de|over|above|acima de|under"
                  rf"|below|abaixo de|menos de|m[áa]s de)"
                  rf"(?: los| dos)? {LIMIT}+(?: <or_more>)?\W+(?:\w+ ){{0,3}}$")
_BELOW_LIMIT = _rx(rf"[\s,(]*(?:[\w']+ ){{0,3}}?<under> (?:the |los |os )?{LIMIT}+")
# "Delivery costs $15, but above $150 it is on us."
_BUT_FROM = _rx(rf"\W+(?:(?:but|and|mas|e|pero|y) )?(?:<over>|<reach>|from|desde"
                rf"|a partir de) {LIMIT}+")
# "Free shipping does not apply yet."
_DENIED_AFTER = _rx(rf"\s+(?:is |est[áa] )?(?:not|\w+n't|within reach|n[ãa]o|ainda n[ãa]o"
                    r"|no(?! (?:seu|teu|carrinho|pedido|momento|total))"
                    rf"|(?:(?:a|just|only|s[óo]|apenas|solo|still|ainda|todav[íi]a) )*[{_ANY}]+"
                    r" (?:away|off|de dist[âa]ncia|de distancia)"
                    r"|todav[íi]a no|a[úu]n no"
                    r"|al alcance|ao alcance)(?!\w)")
_FREE_FROM = _rx(rf"<free>(?: (?:\w+ ){{0,3}}(?:<at_rule>|<over>|<reach>)"
                 rf"|,? if) (?:[\w']+ ){{0,4}}{LIMIT}+")
_ORDERS_OF = _rx(r"<orders>(?: [\w']+){0,4} ?$")
_BREAK = _rx(r"[;.!?…](?=\s|$)|\s[—–-]\s|[()]|(?<!\w)<because>(?!\w)|, (?:and|y|e)(?!\w)")
_IF, _ADD, _REMOVE, _STILL = _rx("<if>"), _rx("<add>"), _rx("<remove>"), _rx("<still>")
_THEN = _rx(rf"<then>|[{_ANY}]+ (?:more|m[áa]s|mais)(?!\w)|(?<!\w)(?:m[áa]s|mais) [{_ANY}]+")
_WITH_MORE = _rx(r"\s+(?:[\w']+ ){0,2}(?:with|con|com) <then>")
_DONE = _rx(r"\b(?:added|agregu[ée]|a[ñn]ad[íi]|adicionei|coloquei|puse|inclu[íi]|you've"
            r"|your cart now|ahora tienes)\b")
_NOT = _rx(r"<not>")
_GOAL_BEFORE = _rx(rf"(?:<goal>|[{_ANY}]+ (?:away )?(?:from|do|del|para o|para el"
                   rf"|to))[\s,]*(?:(?:the|el|o|al|ao|un|um|with|on|a|of|de) )*$")
_MORE, _ENOUGH, _USUAL, _OWN = _rx("<more>"), _rx("<enough>"), _rx("<usual>"), _rx("<own>")
_THIS_ONE = _rx(r"<present>|<still>|\b(?:your|this) (?:current )?(?:order|cart|basket|purchase)"
                r"|\b(?:seu|[nd]?es[ts]e|teu) (?:pedido|carrinho)|\besta compra|\b(?:tu|este|su)"
                r" (?:pedido|carrito)|\bsigues\b")
_NOT_NOW = _rx(r"\b(?:normally|usually|otherwise|instead|rather than|sav(?:e|es|ing)|no longer|not"
               r"|\w+n't|always|would|geralmente|normalmente|em vez|economi\w+|sen[ãa]o|n[ãa]o"
               r"|sempre"
               r"|sin|sem|generalmente|en vez|en lugar|ahorr\w+|si no|siempre|no(?! (?:seu|teu"
               r"|momento"
               r"|carrinho|pedido)))\b")
# "You don't lose free shipping": it stays.
_LOSES = _rx(r"\b(?:lose|losing|lost|perd\w+|pierd\w+)(?: (?:the|your|o|a|el|la|seu|tu))*\s*$")
_EMPTY_CART = _rx(r"\b(?:empty|vac[íi][oa]|vazi[oa])\b")
_TAKING = _rx(r"\b(?:taking|buying|getting|ordering|levando|leva|comprando|llevas|llevando"
              r"|compras)\b")
_SINCE = _rx(r"\b(?:since|as|because|como|j[áa] que|ya que|porque|pois|pues)\s*$")
_MORE_THAN_ENOUGH = _rx(r"\b(?:more than|mais (?:do )?que|m[áa]s (?:de|que)) (?:(?:what|you|is"
                        r"|was|o|lo"
                        r"|the|voc[êe]|que) )*(?:need(?:ed|s)?|necess[áa]ri[oa]|necesari[oa]"
                        r"|precisa"
                        r"|necesitas|hac[ei]a? falta)(?: (?:for|to get|para|el|o|the|obtener"
                        r"|ter))*\s*$")
_BRINGS, _THING, _PLACED = _rx("<brings>"), _rx("<thing>"), _rx("<placed>")
_TOTAL = _rx(r"(?<!sub)(?<!sub-)\btotal(?:es|s)?\b")
_CART_WORD = _rx(r"\b(?:cart|basket|carrito|carrinho|sacola|cesta)\b")
_COMPANY = _rx(r"<own>|\b(?:order|cart|total|subtotal|pedido|carrito|carrinho|compra|valor"
               r"|monto|you|te|voc[êe]"
               r"|(?:super|pas|rebas|lleg|alcanz)(?:as|aste))\b")
_AS_IT_IS = _rx(r"(?:if|si|se) (?:you |voc[êe] )?(?:order|check out|lo pides|pides|confirmas"
                r"|pedir|finalizar|confirmar)"
                r"(?: it)?(?: now| ahora| agora| like this| as is| as[íi]| assim)?")
_SUPPOSES = _rx(r"\b(?:would|'d|could|ser[íi]a|ficaria|quedar[íi]a|tendr[íi]a|teria|podr[íi]as?"
                r"|poderia)\b")


@dataclass(frozen=True)
class _Claim:
    start: int
    end: int
    kind: str       # "free" | "then free" | "costs" | "short" | "rule" |
    #                 "over" | "reached" | "under" | "at" | "not over"


def speaks_of_shipping(text: str) -> bool:
    return bool(_rx_ship.search(text))


def names_cart(text: str) -> bool:
    return bool(_CART_WORD.search(text))


def is_placed(text: str) -> bool:
    """Whether the words speak of an order already placed."""
    return bool(_PLACED.search(text))


def _spoken_end(text: str) -> int:
    """Where a question begins that asks whether, and says nothing."""
    if "?" not in text:
        return len(text)
    if "¿" in text:
        return text.index("¿")
    end = text.rindex("?")
    breaks = [m.end() for m in re.finditer(r"[,;:.!—–]\s", text[:end])]
    return breaks[-1] if breaks else 0


class _Reader:
    """The claims of one sentence, in which names and amounts are masked."""

    def __init__(self, text: str, shows_sum: bool, products: Sequence[tuple[int, int]],
                 after_rule: bool = False):
        self.after_rule = after_rule        # the sentence before gave the limit
        self.text, self.shows_sum, self.products = text, shows_sum, products
        self.spoken = _spoken_end(text)
        self.breaks = [(m.start(), m.end()) for m in _BREAK.finditer(text)]
        self.limits = [m.span() for m in _LIMIT.finditer(text)]

    def _clause(self, start: int, end: int) -> tuple[str, str]:
        """What stands before and after a claim in its clause."""
        low = max((e for _, e in self.breaks if e <= start), default=0)
        high = min((s for s, _ in self.breaks if s >= end), default=len(self.text))
        return self.text[low:start], self.text[end:high]

    def claims(self) -> Iterator[_Claim]:
        for m in _FREE.finditer(self.text):
            if any(s <= m.start() and m.end() <= e if self.text[s] == LIMIT else
                   s < m.end() and m.start() < e for s, e in self.limits):
                continue        # "the minimum for free shipping"
            if kind := self._free(m):
                yield _Claim(m.start(), m.end(), kind)
        for m in _COSTS.finditer(self.text):
            before, after = self._clause(*m.span())
            whole = before + m.group() + after
            # "Shipping on your order is the usual $15, and it is free from $150."
            of_this = _THIS_ONE.search(whole) and _rx_ship.search(self.text)
            if m.end() <= self.spoken and (of_this or not m.group().startswith(FEE)
                                           or _rx_ship.search(whole)) and not (
                    not of_this and (
                        self._is_rule(before, after) or _BELOW_LIMIT.match(after)
                        or _BUT_FROM.match(self.text, m.end())
                        or _FREE_FROM.search(self.text, m.end()) or _USUAL.search(whole))
                    or _IF.search(whole) or _NOT_NOW.search(whole)
                    or _REMOVE.search(whole) or _ADD.search(before) or _SUPPOSES.search(whole)):
                yield _Claim(m.start(), m.end(), "costs")
        for m in _RELATION.finditer(self.text):
            if kind := self._relation(m):
                yield _Claim(m.start(), m.end(), kind)

        first = 0 if self.after_rule else self.text.find(LIMIT)
        for m in _TO_THAT.finditer(self.text) if first >= 0 else ():
            part = re.split(r"[,:]", self._clause(*m.span())[0])[-1]
            if m.start() >= first and _COMPANY.search(part) and (kind := self._relation(m)):
                yield _Claim(m.start(), m.end(), kind)
        for m in _NOT_THERE.finditer(self.text) if first >= 0 else ():
            part = self._clause(*m.span())[0]
            if m.start() > first and _OWN.search(part) and not _IF.search(part):
                yield _Claim(m.start(), m.end(), "under")
        for m in _NOT_AT.finditer(self.text):
            if not _IF.search(self._clause(*m.span())[0]) and _rx_ship.search(self.text):
                yield _Claim(m.start(), m.end(), "under")

    def _is_rule(self, before: str, after: str) -> bool:
        return bool(_RULE_AFTER.match(after) or _RULE_BEFORE.search(before)
                    or _FROM_LIMIT.search(before))

    def _free(self, m: re.Match[str]) -> str | None:
        before, after = self._clause(*m.span())
        asks = m.end() > self.spoken
        rule = self._is_rule(before, after)
        verb = m.groupdict().get("verb") or ""
        if _SINCE.search(self.text[:m.start() - len(before)]):
            before = _TAKING.sub(lambda t: SETTLED * len(t.group()), before)
        if _MORE_THAN_ENOUGH.search(before) and not _IF.search(before):
            return "free"
        if loses := _LOSES.search(before):
            if _IF.search(before) or _REMOVE.search(before) or _SUPPOSES.search(before) or asks:
                return None
            return "free" if _NOT.search(before[:loses.start()]) else "costs"
        denied = bool(_NOT.search(verb) or _rx_denies.search(before) or _DENIED_AFTER.match(after))
        condition = _IF.search(before) or _IF.match(after.lstrip(" ,"))
        if _GOAL_BEFORE.search(before) and not _ENOUGH.search(before):
            # "You can get free shipping on orders of $150 or more" is the rule; "with that you
            # could reach free shipping of $150 or more" is not.
            if rule and not (_MORE.search(before) and (
                    _BRINGS.search(before) or re.search(r"falta|more|missing", before, re.I))):
                return None
            if condition and LIMIT in before + after:
                return None
            return None if denied and not _rx_almost.search(before) else "short"
        if condition and not _AS_IT_IS.search(before + after):
            around = before + after
            if _ADD.search(around) and LIMIT not in around and not _STILL.search(
                    verb + around) and not denied:
                return "then free"
            return None
        if asks:
            return None
        if rule:
            if not (_BRINGS.search(before) and not self.shows_sum and not denied):
                return None
        if denied:
            return "costs"
        if _REMOVE.search(before):
            return None
        # "You need $60.01 more, and then your order ships free": supposed by the clause before.
        lead = self.text[:m.start()]
        if _THEN.match(after.lstrip()) or _WITH_MORE.match(after):
            return "then free"
        if _THEN.search(lead) and not _DONE.search(lead):
            return None if _STILL.search(verb) else "then free"
        if _ADD.search(before) and (_SUPPOSES.search(before + verb) or not _OWN.search(before)):
            return None if _STILL.search(verb) else "then free"
        return "free"

    def _relation(self, m: re.Match[str]) -> str | None:
        before, after = self._clause(*m.span())
        if m.end() > self.spoken and not _GOAL_BEFORE.search(before):
            return None
        part = re.split(r"[,:]", before)[-1]
        if not m["alone"] and self.text[m.start("limit")] != LIMIT and not (
                _rx_ship.search(self.text) or self.after_rule):
            return None
        if _IF.search(before) and not _IF.search(part):
            return None         # "If you add the pad, your order passes $150."
        if _ORDERS_OF.search(part) or _IF.search(part) or _REMOVE.search(before) or re.search(
                r"\b(?:al|ao)\s*$", part, re.I):
            return "rule"
        if _THING.search(part) or any(s >= m.start() - len(part) and e <= m.start()
                                      for s, e in self.products):
            return None
        goal = _GOAL_BEFORE.search(before) or re.search(
            r"(?:\bto|\bpara|\buntil|\bhasta|\bat[ée]|podr[íi]as?|could|poderia)\s+$", before, re.I)
        if m["reach"] and (goal or re.search(r"r(?:\s+(?:a|os|los|con))*$", m["reach"], re.I)):
            return "short" if not _rx_denies.search(before) else None
        if m["reach"] and not re.search(r"\w", part) and _rx_bare.fullmatch(m["reach"]):
            return None         # "Reach $150 and we ship it for free."
        # Without a subject only next to words on shipping: "under $150 you will find …".
        if not (_COMPANY.search(part + m.group()) or _rx_ship.search(self.text)):
            return None
        if _rx_free_near.search(part):
            return None         # "free shipping over $150"
        if not (_rx_verb.search(part) or _rx_passes.match(m.group())) and not _COMPANY.search(part):
            return None
        denied = bool(_rx_denies.search(part))
        if m["over"]:
            # Whoever is past the minimum has reached it; "over $150" excludes the $150.
            worded = not m["limit"].startswith(LIMIT)
            return ("under" if worded else "not over") if denied else (
                "reached" if worded else "over")
        if m["under"]:
            return "reached" if denied else "under"
        if m["at"]:
            return None if denied else "at"
        return "under" if denied else "reached"


_rx_ship = _rx(r"<ship>|<ships_free>|\bships?\b")
_rx_free_near = _rx(r"(?:<free>|<ship>|<ships_free>)[^,;:]{0,20}$")
_rx_verb = _rx(r"(?:\w+'(?:s|re|ve)|is|are|goes|went|comes?|es|est[áa]\w*|queda\w*|sigue"
               r"|fica\w*|[ée]"
               r"|continua|segue|como|as|since)(?!\w)")
_rx_passes = _rx(r"(?:exceed|pass|top|surpass|clear|cross|super(?!ior)|pas|rebas|sobrepas"
                 r"|ultrapass|reach|hit|meet|lleg"
                 r"|alcan|cumpl|complet|cheg|ating|bat|cumpr)")
_rx_bare = _rx(r"(?:reach|hit|meet|chegando|llegando).*")
_rx_denies = _rx(r"(?<!\w)(?:not|no|never|\w+n't|n[ãa]o|nem|ni|sin|sem|tampoco|without"
                 r"|no longer)(?: [\w']+){0,3}\s*$")
_rx_almost = _rx(r"\b(?:quase|perto) n[oa]\s*$")


_WITH = re.compile(r"\W*(?:with|com|con)\b", re.IGNORECASE)


def _is_true(kind: str, subtotal: int, limit: int) -> bool:
    return {"rule": True, "free": subtotal >= limit, "then free": subtotal < limit,
            "costs": subtotal < limit, "short": subtotal < limit,
            "over": subtotal > limit, "reached": subtotal >= limit, "under": subtotal < limit,
            "at": subtotal == limit, "not over": subtotal <= limit}[kind]


def settled_limits(text: str, subtotals: Sequence[int], limit: int, totals: Sequence[int],
                   products: Sequence[tuple[int, int]] = ()) -> set[int]:
    """Where the amount for free shipping stands rightly: beside "over", "under" and the like in
    a statement true of the cart, or in a condition or the shop's rule. Not after "with the
    mouse, you …": that is about another cart."""
    text = text.replace("’", "'")
    values = [*subtotals, *(totals if _TOTAL.search(text) else ())]
    return {at for claim in _Reader(text, False, products).claims()
            if claim.kind in ("rule", "over", "reached", "under", "at", "not over")
            and any(_is_true(claim.kind, value, limit) for value in values)
            and not (_WITH.match(text) and any(e <= claim.start for _, e in products))
            for at in range(claim.start, claim.end) if text[at] == LIMIT}


def wrong_shipping(text: str, subtotals: Sequence[int], limit: int, *, totals: Sequence[int] = (),
                   supposed: Sequence[int] = (), shows_sum: bool = False,
                   products: Sequence[tuple[int, int]] = (),
                   after_rule: bool = False) -> tuple[int, int] | None:
    """The first words of `text` that do not fit any of `subtotals`, those of the cart (or orders)
    the sentence is about. `totals`: the same with shipping, for "the total is over $150".
    `supposed`: subtotals with a product the sentence names and the cart does not hold.
    `shows_sum`: the sentence gives the cart's own figure, so a rule beside it misleads nobody.
    `products`: where products stand. `after_rule`: the sentence before named the limit."""
    text = text.replace("’", "'")
    if _EMPTY_CART.search(text) and not any(subtotals):
        return None         # nothing is shipped, so nothing is paid
    for claim in _Reader(text, shows_sum, products, after_rule).claims():
        values = [*subtotals, *supposed]
        if claim.kind in ("over", "reached", "under", "at", "not over") and _TOTAL.search(text):
            values += totals
        if not any(_is_true(claim.kind, value, limit) for value in values):
            return claim.start, claim.end
        if claim.kind == "then free" and supposed and max(supposed) < limit:
            return claim.start, claim.end
    return None
