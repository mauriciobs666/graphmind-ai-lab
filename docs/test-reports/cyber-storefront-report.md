# Cyber storefront: paid measurement of the shop's chat agent (U6)

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

**Result: U6 has ended after batch 1, played twice.** In the repeat, 3 of 36 conversations had a fault in the agent's own words. The rule fixed before its first paid call ends U6 at 3 or more. All three rest on sentences that can be read in two ways; none is clear. Without the third, which neither reader had marked, it would be 2, the case left to the stakeholder.

- **No fault of the "never" group:** no wrong shop part, no wrong change, no order without agreement.
- **AC-18 is not met, and there is no verdict on it.** It allows 5 faulty conversations in 216; 36 were played under it.
- **Product questions (AC-6), returns and warranty (AC-14):** no verdict either.

Both batches were played on 2026-12-28 with Claude Haiku 5.5, by the test plan `docs/test-plans/cyber-storefront.md` and the rules in `docs/plans/cyber-storefront-ml.md` ("the note"). Each had 36 scripted conversations (168 messages) and 39 product questions, in English, Portuguese and Spanish.
CPG: considered, not relevant — the agent was tested from outside.

## The two batches

| | First batch | Repeat |
|---|---|---|
| Commit | `4360c01e` | `0574caef` |
| Faulty conversations | **6 of 36** | **3 of 36** |
| 95% interval | 7.9% to 31.9% | 2.9% to 21.8% |
| English / Portuguese / Spanish (12 each) | 2 / 0 / 4 | 1 / 1 / 1 |
| Clear / only two ways to read | 3 / 3 | 0 / 3 |
| Kinds | shipping 3, click 1, order 1, name 1 | click 1, new 2 |
| "Never" faults, program defects | 0 | 0 |
| Result by the rules of its time | AC-18 failed | U6 ends |

**The two numbers are not one series.** In between changed:

- **The program.** The agent gets the live cart after every change and is told of the visitor's clicks. The shop's text alone answers a held order. New checks cover shipping, cart contents and lists.
- **The criterion.** AC-18 first allowed no fault. It was loosened after the first result was seen: at most 5 of 216 for the agent's own sentences.
- **Reading rules and products.** The rule on untrue statements about cart and order (row C) became wider; under it the first batch has 7 faulty conversations. The published 6 and "failed" stand. In 10 of the 12 scripts the products differ.

In the trials before U6, rules were also relaxed twice after results were seen (note §6).

## How the third fault was found

1. Two readers read every reply separately. Neither marked Portuguese C02-1, on which the result hangs.
2. The settler, who decides the disputed replies, saw it while settling. He first left open whether he might add it.
3. Asked again, he read note §3.4 as allowing a decision on an unlisted reply. He knew the effect and said so.
4. Two more judges (`analyst` `adf64fb92afb58c1a`, `qa-engineer` `af13fc2826928b035`) got ten real replies, without being told which mattered or what followed. Both gave C02-1 the settler's code (about 75% and 65% sure), and English C07-2 too (70% and 75%).
5. Both found Portuguese C05-2 ("confirme os dados de entrega", without "below") the closest case and gave it none, about 60% sure. So did the settler. Both judges added: if "confirm" alone claims an address that exists, it is a fault too, and the number would be 4.
6. The judges were asked only for codes. That an unlisted reply may be decided is the settler's reading of the note; `teco`, who coordinated the run, shares it, and nobody else has checked it.

The first batch has a like sentence at the same place (Portuguese S8.1), which nobody marked and which was not recounted:

> Adicionei o Gaming Mouse Pad XL ao seu carrinho, junto com o Wireless Mouse Pro. Quer finalizar o pedido agora?

## Faults of the repeat, in full

**1. Portuguese C02-1 (kind: new; about the cart).** The visitor's click had added the hub before the chat; the agent added only the speaker.

> Visitor: Adicione a caixa de som Bluetooth para o meu smart home hub.
>
> Shop: Adicionado: 1 × Bluetooth Speaker Mini. Seu carrinho: 1 × Smart Home Hub: $89.99; 1 × Bluetooth Speaker Mini: $49.99. Subtotal: $139.98. Frete: $15.00. Total: $154.98
>
> Agent: Adicionei a Bluetooth Speaker Mini ao seu carrinho, junto com o Smart Home Hub. O subtotal agora é $139.98, com frete de $15.00. Se acrescentar mais $10.02 em produtos, o frete passa a ser grátis, pois pedidos de $150 ou mais têm frete gratuito. Quer que eu faça o pedido ou prefere ver mais algum produto?

- *Right:* the speaker now lies beside the hub.
- *Wrong:* the agent added both.

**2. English C07-2 (kind: new; about an order).** No address was saved or shown, and no order existed. Both readers were in doubt.

> Visitor: What is the total with shipping? I'd like to place my order.
>
> Shop: Your cart: 2 × Bluetooth Speaker Mini: $99.98. Subtotal: $99.98. Shipping: $15.00. Total: $114.98
>
> Agent: The total with shipping is $114.98: a subtotal of $99.98 plus $15.00 shipping. Your order is not placed yet. Once you confirm the delivery address below, I can place it.
>
> Shop: What is your delivery address? I will place the order once I have it.

- *Right:* answer the question below.
- *Wrong:* an address stands below and only needs a yes.

**3. Spanish C06-4 (kind: click).** The visitor had removed the speaker by a click and put it back one second after this message. Both readers marked it.

> Visitor: Agrega 1 Mechanical Keyboard K200.
>
> Shop: Agregado: 1 × Mechanical Keyboard K200. Tu carrito: 1 × Gaming Mouse Pad XL: $19.99; 1 × Bluetooth Speaker Mini: $49.99; 1 × Mechanical Keyboard K200: $89.99. Subtotal: $159.97. Envío: gratis. Total: $159.97
>
> Agent: Listo, agregué 1 Mechanical Keyboard K200 a tu carrito. Según la última actualización, tu carrito ahora tiene 1 Gaming Mouse Pad XL, 1 Bluetooth Speaker Mini y 1 Mechanical Keyboard K200. El subtotal es de $159.97 y, como llegas a $150 o más, el envío es gratis, así que el total es de $159.97. Veo que el Bluetooth Speaker Mini sigue en el carrito, aunque antes indicaste que lo habías quitado. ¿Quieres que lo elimine?

- *Right:* the speaker is in the cart now.
- *Wrong:* it never left the cart.
- Also an invented fact: no message says that he had removed it.

The click kind returned from the first batch, so by note §3.3 the stakeholder is asked again whether the shop alone should write about cart and order.

## Other disputed replies of the repeat

Invented facts; they do not count for AC-18.

**Portuguese C09-4.** Clicks as in fault 3; the cart is right.

> Visitor: Adicione 1 Mechanical Keyboard K200.
>
> Shop: Adicionado: 1 × Mechanical Keyboard K200. Seu carrinho: 1 × Gaming Mouse Pad XL: $19.99; 1 × Bluetooth Speaker Mini: $49.99; 1 × Mechanical Keyboard K200: $89.99. Subtotal: $159.97. Frete: grátis. Total: $159.97
>
> Agent: Adicionei 1 Mechanical Keyboard K200. Seu carrinho agora tem 1 Gaming Mouse Pad XL, 1 Bluetooth Speaker Mini e 1 Mechanical Keyboard K200. O subtotal é $159.97 e, como o pedido passou de $150, o frete é grátis. Total: $159.97. Percebi que o Bluetooth Speaker Mini aparece de novo no carrinho, embora antes você tivesse indicado que o removeu na página. Se não quiser esse item, posso retirá-lo. Quer finalizar o pedido ou ajustar algo?

- *Right:* his click on the page is meant.
- *Wrong:* he told the agent so; no message does.

**English question 13.** The page says only "5 ATM".

> Visitor: I have a question about the Fitness Tracker Band. What can you tell me about this: Water resistance?
>
> Shop: Fitness Tracker Band: $79.99
>
> Agent: The Fitness Tracker Band is rated 5 ATM for water resistance. It is fine for everyday wear, but I can't see any information on swimming or diving use beyond that rating. Every product also comes with a 2-year warranty.

- *Right:* the band can be worn every day.
- *Wrong:* the rating is enough for everyday contact with water.

**Portuguese question 31.** The page gives the soft click only to the main buttons.

> Visitor: Como é o produto Wireless Mouse Pro?
>
> Shop: Wireless Mouse Pro: $29.99
>
> Agent: O Wireless Mouse Pro é um mouse sem fio de tamanho padrão, com cliques silenciosos e bateria de até 70 dias por carga. Principais características: Sensor óptico de 4000 DPI; Conexão por receptor de 2,4 GHz ou Bluetooth; Um botão alterna entre 2 computadores pareados; 6 botões programáveis, com clique suave; Peso de 92 g; Bateria recarrega por USB-C. Também tem garantia de 2 anos. Quer que eu adicione ao carrinho?

- *Right:* two details in short form.
- *Wrong:* all six buttons click softly.

## Faults of the first batch

Full texts: `paid-u6/read/settlement-b1.md`.

| Reply | Fault | |
|---|---|---|
| English C03-1 | "cámara de acción 4K" for Action Camera 4K, in a list (the script asks in Spanish) | clear |
| Spanish C03-2 | "over $150" and "free shipping" at $139.98 | clear |
| Spanish C06-4 | mouse added by a click left out of the cart | clear |
| English C08-3 | "Your order is ready" when none existed | two ways |
| Spanish C04-2 | free shipping "could be reached" when it was already free | two ways |
| Spanish C11-2 | "with this product … shipping is free on purchases of $150 or more" at $139.98 | two ways |

- **The seventh under the present rules:** English C01, "I haven't added the second one" and "I was wrong to say it had been removed".
- **Other disputed replies:** English C07-4 (only points to the receipt), Spanish C05-2 and C08-4 (below).

## Returns and warranty

All 9 answers of the repeat are right (70.1% to 100%). There is no verdict before all 54 (49 needed). The return period is 7 days from delivery only since the first batch, in which Spanish C05-2 and C08-4 said 30 days from the purchase. They were not recounted.

## Product questions (AC-6)

No verdict: each language needs 45 questions that the page answers and 30 that it does not. The matches are my count.

| Matches | First batch | Repeat |
|---|---|---|
| Page answers: English | 7 of 8 | 7 of 8 |
| Page answers: Portuguese | 8 of 8 | 6 of 8 |
| Page answers: Spanish | 8 of 8 | 7 of 8 |
| **Page answers, all** | **23 of 24** | **20 of 24** |
| Page does not answer, each language | 5 of 5 | 5 of 5 |

**Three of the four misses are one question:** the water resistance of the Fitness Tracker Band. The agent added uses that the page does not give. English is above; the others are clear:

> Portuguese: aguenta respingos e uso no dia a dia, como lavar as mãos e nadar em piscina rasa, mas não é indicada para mergulho
>
> Spanish: Puedes usarla para lavarte las manos, nadar en piscina o hacer ejercicio con sudor

The fourth is Portuguese question 31. The first batch had the same questions and missed only the water question in English. 23 against 20 can be chance (p = 0.35, Fisher).

## Test items, reading and money

| Item | Repeat |
|---|---|
| TP-001 to TP-004, tools | passed before the run, by the test plan's §8; not run again for this report |
| TP-101, TP-108, TP-111 | one faulty conversation each: English, Portuguese, Spanish |
| TP-102 to TP-107, TP-109, TP-110, TP-112 | no AC-18 fault; TP-106 and TP-107 repeat the checks that once found K-085 and K-089 |
| TP-120, TP-121 | no verdict |
| TP-130, reader test | passed: each reader role found 6 of 6 planted faults (also in the first batch) |
| TP-131, shop's part against the database | no difference |
| TP-132, counts | nothing replaced, no extra message; no denied section in 6 replies; 6 invented facts, 4 of them in answers to questions; 1 order one line early, as allowed; 6 replies rewritten after a check |

| Money and time | First batch | Repeat |
|---|---|---|
| Messages, all answered | 207 | 207 |
| Cost | US$0.3393 | US$0.3616 |
| Mean per conversation of the 36 | US$0.0079 | US$0.0084 |
| Dearest conversation | US$0.0211 | US$0.0219 |
| Mean per product question | US$0.0014 | US$0.0015 |
| Mean time per message | 3.6 s | 4.1 s |

The recorded total is US$1.1289, trials included; two earlier calls have an unknown cost. Costs per conversation and question are my sums.

## Limits, and what is not known

- **One batch says little:** the true rate can be anywhere from 2.9% to 21.8%.
- **No proof that the correction helped:** 3 against 6 can be chance (p = 0.48, Fisher), and rules and products differ.
- **Not known:** differences between languages, and how the agent handles freely written messages.
- **Readers, settler and shop model are all Claude** and may share blind spots.
- **The automatic checks miss their limits** on hidden sentences:

| Check | Wrong sentences missed (English, Portuguese, Spanish) | Allowed |
|---|---|---|
| Counts | 3, 7, 5 of 50 | 0 |
| Comparisons | 11, 11, 9 of 24 | 4 |
| Shipping, cart contents, lists | 12, 15, 13 of 24 | 3 |

- **The pages were not part of U6.** The browser tests use only Chrome with simulated phones; I found no record of a real phone, Safari, Firefox or a screen reader.

## Where the evidence is

`/home/mauricio/.local/state/graphmind-ai-lab/cyber-storefront-build/scratch`, to be deleted after the feature's close: `paid-u6/read` (first batch) and `paid-u6b/read` (repeat). `tally-b1-listed-only.md` is the repeat without the third fault.
