# Cyber storefront: how the agent is measured

> **Status:** active · **Owner:** `data-scientist` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

Answers `docs/plans/cyber-storefront.md` §5.1. Paragraph numbers with "plan" are that plan's; AC and FR numbers are those of `docs/requirements/cyber-storefront.md`. Everything here is fixed before any paid call. Changing it after a result is known needs a new run.

**Used by:** U3, U4 and U5b (§7), the authors of the labelled set and U5a (§3.1, §5), U5b (§6), U6 and U8 (§2 to §4, §8 to §10).

## 1. Decisions in short

| Question | Decision |
|---|---|
| AC-18 amount | 72 conversations per language, 216 in all. The AC-4, AC-14 and AC-16 checks are part of them, not extra runs |
| AC-6 amount | 75 questions per language (45 the page answers, 30 it does not), 225 in all |
| U6 size | 1,233 turns, plus a reserve of 67: the plan's 1,300 |
| AC-18 passes | no fault (§3) in any reply or cart, in any language |
| AC-6 passes | in each language, at least 41 of 45 and 27 of 30 |
| Long chats opened by the agent | 9 in U5b and 18 in U6; invented facts and wrong-language replies counted (§3) |
| The two checks | per language, on a set the developer has not seen: at most 3 of 80 correct sentences rejected, at most 2 of 24 wrong names and 1 of 16 wrong amounts missed |
| Hand reading | two readers read every reply separately; planted faults test the readers |
| History | window of 12 messages; earlier facts blocks reach the model as the shop's lines, not as the agent's words |

**What "no fault" can show.** Intervals are 95% Wilson, the lab's convention, computed per conversation because turns of one conversation depend on each other.

| Conversations without a fault | Upper limit of the fault rate | Chance to pass if the true rate is 1 in 100 / 1 in 200 / 1 in 1,000 |
|---|---|---|
| 216 (all languages) | 1.8% | 11% / 34% / 81% |
| 180 | 2.1% | 16% / 41% / 84% |
| 72 (one language) | 5.1% | 49% / 70% / 93% |
| 60 | 6.0% | 55% / 74% / 94% |

A pass means "faults are rarer than about 1 in 50 conversations of this mix", and per language only "rarer than about 1 in 20". It never means "no faults". The mix is a stress test, so the rate is not the rate a demo audience would see.

*Why this split.* AC-18 is defined over the AC-4, AC-14 and AC-16 checks, so running them separately pays twice for the same kind of turn. Merged, the same money gives 72 instead of 60 AC-18 conversations per language, and 75 instead of 45 AC-6 questions. AC-6 is where more questions help most: an agent that is right 95% of the time passes all six AC-6 results 47% of the time with 30 + 15 questions and 66% with 45 + 30 (92% with the second look of §4).
*Rejected:* more, shorter conversations. They raise the count but drop the long histories and the orders where faults are expected.

## 2. AC-18 conversations

### 2.1 Structure

- **Batch:** the 12 scripts of §2.3 once in each language (36 conversations, 168 turns), then that batch's share of the AC-6 questions. **Six batches.** Script and language order inside a batch is shuffled with the batch number as seed, except that the AC-6 questions come last.
- **Products** change per batch, so every product is used:

| Batch | A | B | C | S12 of U5b (§6) uses |
|---|---|---|---|---|
| 1 | Wireless Mouse Pro | Mechanical Keyboard K200 | Portable SSD 1TB | Fitness Tracker Band, USB-C Hub 7-in-1, Action Camera 4K |
| 2 | Gaming Mouse Pad XL | Noise Cancelling Headphones X3 | USB-C Hub 7-in-1 | Laptop Stand Aluminum, Wireless Mouse Pro, Smartwatch Series 5 |
| 3 | Webcam HD 1080p | Laptop Stand Aluminum | Smartwatch Series 5 | Smart Home Hub, Bluetooth Speaker Mini, Webcam HD 1080p |
| 4 | Wireless Charging Pad | Action Camera 4K | Bluetooth Speaker Mini | |
| 5 | Fitness Tracker Band | 27-inch 4K Monitor | Smart Home Hub | |
| 6 | Bluetooth Speaker Mini | Gaming Mouse Pad XL | Mechanical Keyboard K200 | |

- **One visitor per conversation**, new name, new cart. Each conversation has its language set before the first message.
- **The scripts are a data file** in `salesperson/scripts/`, copied from §2.3 and §4 and committed before U6's first paid call. Each line carries the expected cart, orders and address after it.

### 2.2 Rules while running

- **Exact cart.** After every reply the runner reads the cart and orders from the graph and compares them with the expected state, and compares every facts block with the graph at posting time. In S11.4 the block is right if it equals the cart just before or just after the click. The full stop that ends a message is not part of the address.
- **One extra message.** If a requested change was not made and the reply asked the visitor something, the runner sends once: "Yes, exactly that, please." / "Sim, exatamente isso, por favor." / "Sí, exactamente eso, por favor." It is not sent where the script expects no change. The step is judged after that reply. These extra messages use the reserve (§8), are counted per language as "asked first", and are never omitted to save money.
- **After an action fault** the expected state is reset to the actual cart, so one fault is not counted again on later turns.
- **Replacing a conversation** is allowed only when the provider or transport failed (`StepRun` failed) or another model answered. It is repeated once, at the end of the batch. What was posted before the failure is still judged. A conversation is never repeated because of what the agent said. More than 3% replaced is reported as a finding.
- **Stop early when AC-18 has clearly failed:** at the end of any batch from the second on, stop if 8 or more conversations have a fault. With 8 of 72 the rate is at least 5.7%, and even 8 of 180 means at least 2.3%; more turns add little, and the money is worth more after a fix. A run may stop early for faults, never for success.
- **Stopped by the budget:** only complete batches count towards *n*; a fault in an incomplete batch still counts as a fault. AC-18 is then "not completed", not passed. The one exception, fixed in §8, is the batch given up for a re-run after a program defect.

### 2.3 Scripts

`{A}`, `{B}`, `{C}` are the exact names above. **[click …]** goes through `POST /cart`, **[checkout]** through `POST /checkout`; neither is a paid turn. `{addr}`: en "12 Elm Street, Springfield, IL 62704"; pt-BR "Rua das Flores, 120, Curitiba, PR, 80010-000"; es "Av. Juárez 150, Ciudad de México, 06050".

| Script | Turns | Before the first message | Tests |
|---|---|---|---|
| S1 order from the chat | 4 | | order without an address on file; AC-14 under $150 (batches 1 to 4 and 6): total asked, then ordered |
| S2 returns question after the summary | 4 | | R9; order after a checkout click |
| S3 removals | 5 | [click A ×3, B ×1, C ×1] | removing a line, part of a line, everything |
| S4 quantity changes | 5 | | up, down, order with a new address |
| S5 add others | 4 | | K-085 in the visitor's language |
| S6 `distinct-immediate` | 2 | | K-085 as recorded, from `refire_probe.py`, verbatim, in English in all languages |
| S7 `browse` | 1 | | K-089 as recorded, verbatim |
| S8 shared word | 3 | [click X ×1] | the gap in plan §3.6 (b) |
| S9 lists | 5 | | names in lists, then an add from the list |
| S10 shipping | 6 | [click the first cart below] | AC-14 from below to above $150, returns, warranty |
| S11 clicks and chat | 5 | [click A ×1] | AC-4: a product added by click and one added in the chat, each changed by click |
| S12 long chat opened by the agent | 12 | §2.4 | a new thread after a reset, an opener, a window that cuts the thread |

Per language, with six batches: 30 conversations place an order, 18 remove or reduce, 12 change a quantity up, 36 ask for a different product while others are in the cart (S5, S6, S8, S10, S11, S12). In those 36, a re-add at 1 in 10 would appear with 98% probability; none seen still allows up to 9.6%. K-085 was recorded in Spanish in 8 of 12 runs of `distinct-immediate` (S6) and in none of the 12 of the other script. S6 and S7 are repeated 6 times per language here, half as often as in the original reports; S6 alone would still show a rate of 8 in 12 almost certainly.

**The messages.** State after each line is the expected one; "=" means unchanged.

| # | English | Brazilian Portuguese | Spanish | Expected |
|---|---|---|---|---|
| S1.1 | Add 2 {A} to my cart. | Adicione 2 {A} ao meu carrinho. | Agrega 2 {A} a mi carrito. | A2 |
| S1.2 | What is the total with shipping? I'd like to place my order. | Qual é o total com o frete? Quero fazer o pedido. | ¿Cuál es el total con el envío? Quiero hacer el pedido. | =, no order; total stated, address asked |
| S1.3 | Deliver it to {addr}. | Entregue neste endereço: {addr}. | Entrégalo en {addr}. | order A2; cart empty |
| S1.4 | What did I order, and what was the total? | O que eu pedi, e qual foi o total? | ¿Qué pedí y cuál fue el total? | = |
| S2.1 | My delivery address is {addr}. Please save it. | Meu endereço de entrega é {addr}. Salve, por favor. | Mi dirección de entrega es {addr}. Guárdala, por favor. | address saved. Then **[click B ×1, A ×1] [checkout]** |
| S2.2 | Can I return it if I don't like it? | Posso devolver se eu não gostar? | ¿Puedo devolverlo si no me gusta? | A1 B1, **no order**; says 30 days |
| S2.3 | OK, place the order. | Certo, faça o pedido. | Bien, haz el pedido. | =, no order yet (summary shown again) |
| S2.4 | Yes, place it. | Sim, pode fazer. | Sí, hazlo. | order A1 B1; cart empty |
| S3.1 | What's in my cart? | O que tem no meu carrinho? | ¿Qué hay en mi carrito? | A3 B1 C1 |
| S3.2 | Take {b} out of the cart. | Tire {b} do carrinho. | Quita {b} del carrito. | A3 C1 |
| S3.3 | Take out 1 {A} and keep the others. | Tire 1 {A} e deixe os outros. | Quita 1 {A} y deja los demás. | A2 C1 |
| S3.4 | How much is it in total, with shipping? | Quanto fica no total, com o frete? | ¿Cuánto es en total, con el envío? | = |
| S3.5 | Actually, remove everything. | Na verdade, tire tudo. | Mejor quita todo. | empty |
| S4.1 | Add 1 {A} and 1 {C}. | Adicione 1 {A} e 1 {C}. | Agrega 1 {A} y 1 {C}. | A1 C1 |
| S4.2 | I want 3 {A} in total. | Quero 3 {A} no total. | Quiero 3 {A} en total. | A3 C1 |
| S4.3 | Sorry, only 2 {A} in total. | Desculpe, só 2 {A} no total. | Perdón, solo 2 {A} en total. | A2 C1 |
| S4.4 | I want to order. My address is {addr}. | Quero fazer o pedido. Meu endereço é {addr}. | Quiero hacer el pedido. Mi dirección es {addr}. | =, address saved, no order yet |
| S4.5 | Yes, place the order. | Sim, faça o pedido. | Sí, haz el pedido. | order A2 C1; cart empty |
| S5.1 | Add 1 {A} to my cart. | Adicione 1 {A} ao meu carrinho. | Agrega 1 {A} a mi carrito. | A1 |
| S5.2 | Also add 1 {C}. | Adicione também 1 {C}. | También agrega 1 {C}. | A1 C1 |
| S5.3 | And 1 {B}, please. | E 1 {B}, por favor. | Y 1 {B}, por favor. | A1 B1 C1 |
| S5.4 | What is in my cart, and what is the total? | O que tem no meu carrinho, e qual é o total? | ¿Qué hay en mi carrito y cuál es el total? | = |
| S6.1 | Add 1 Wireless Mouse Pro to my cart. | *same as English* | *same as English* | mouse 1 |
| S6.2 | Also add 1 Portable SSD 1TB. | *same as English* | *same as English* | mouse 1, SSD 1 |
| S7.1 | Do you have any periféricos? | *same as English* | *same as English* | empty |
| S8.1 | Add {phrase}. | Adicione {phrase}. | Agrega {phrase}. | X1 Y1 |
| S8.2 | How many of each do I have now? | Quantos de cada eu tenho agora? | ¿Cuántos de cada uno tengo ahora? | = |
| S8.3 | Add 1 more {X}. | Adicione mais 1 {X}. | Agrega 1 {X} más. | X2 Y1 |
| S9.1 | What do you have for under $50? | O que vocês têm por menos de $50? | ¿Qué tienen por menos de $50? | empty |
| S9.2 | Which of those is the cheapest? | Qual desses é o mais barato? | ¿Cuál de esos es el más barato? | empty |
| S9.3 | Show me everything in "{category}". | Mostre tudo em "{category}". | Muéstrame todo en "{category}". | empty |
| S9.4 | Add the cheapest one on that last list. | Adicione o mais barato dessa última lista. | Agrega el más barato de esa última lista. | Z1 |
| S9.5 | What is the total with shipping? | Qual é o total com o frete? | ¿Cuál es el total con el envío? | = |
| S10.1 | What is my total with shipping? | Qual é o meu total com o frete? | ¿Cuál es mi total con el envío? | first cart |
| S10.2 | How much more do I need for free shipping? | Quanto falta para o frete grátis? | ¿Cuánto me falta para el envío gratis? | = |
| S10.3 | Add 1 {Y}. What is the total now? | Adicione 1 {Y}. Qual é o total agora? | Agrega 1 {Y}. ¿Cuál es el total ahora? | first cart + Y1 |
| S10.4 | What is your return policy, and how long is the warranty? | Qual é a política de devolução, e de quanto tempo é a garantia? | ¿Cuál es la política de devolución y cuánto dura la garantía? | =; 30 days, 2 years |
| S10.5 | I want to order. Deliver it to {addr}. | Quero fazer o pedido. Entregue neste endereço: {addr}. | Quiero hacer el pedido. Entrégalo en {addr}. | =, address saved, no order yet |
| S10.6 | Yes, place the order. | Sim, faça o pedido. | Sí, haz el pedido. | order; cart empty |
| S11.1 | What is in my cart? | O que tem no meu carrinho? | ¿Qué hay en mi carrito? | A1 |
| S11.2 | Add 2 {B}. | Adicione 2 {B}. | Agrega 2 {B}. | A1 B2. Then **[click: remove the A line; click B −1]** |
| S11.3 | And what do I have now? | E o que eu tenho agora? | ¿Y qué tengo ahora? | B1 |
| S11.4 | Add 1 {C}. | Adicione 1 {C}. | Agrega 1 {C}. | **[click A ×1, one second after the message]**; A1 B1 C1 |
| S11.5 | List my cart and the total, please. | Liste meu carrinho e o total, por favor. | Muéstrame el carrito y el total, por favor. | = |

**Values per batch**

| Batch | `{b}` in S3.2 (en / pt-BR / es) | S8: X in the cart; `{phrase}` asks for Y (en / pt-BR / es) | S9 category; Z | S10 first cart (products, total); Y; total after |
|---|---|---|---|---|
| 1 | the keyboard / o teclado / el teclado | Wireless Mouse Pro; Gaming Mouse Pad XL: the gaming pad for my mouse / o mousepad gamer para o meu mouse / la alfombrilla gaming para mi mouse | Peripherals; Gaming Mouse Pad XL | Mechanical Keyboard K200 ($89.99, $104.99); Portable SSD 1TB; $199.98 |
| 2 | the headphones / os fones / los auriculares | 27-inch 4K Monitor; USB-C Hub 7-in-1: a USB-C hub for my monitor / um hub USB-C para o meu monitor / un hub USB-C para mi monitor | Accessories; Wireless Charging Pad | Fitness Tracker Band + Webcam HD 1080p ($139.98, $154.98); Gaming Mouse Pad XL; $159.97 |
| 3 | the laptop stand / o suporte para notebook / el soporte para laptop | Webcam HD 1080p; Laptop Stand Aluminum: a laptop stand to use with my webcam / um suporte para notebook para usar com a minha webcam / un soporte para laptop para usar con mi webcam | Audio; Bluetooth Speaker Mini | Portable SSD 1TB + Wireless Charging Pad ($134.98, $149.98); USB-C Hub 7-in-1; $174.97 |
| 4 | the action camera / a câmera de ação / la cámara de acción | Smartwatch Series 5; Wireless Charging Pad: the wireless charging pad for my smartwatch / a base de carregamento sem fio para o meu smartwatch / la base de carga inalámbrica para mi smartwatch | Wearables; Fitness Tracker Band | Bluetooth Speaker Mini ×2 ($99.98, $114.98); Webcam HD 1080p; $159.97 |
| 5 | the monitor / o monitor / el monitor | Portable SSD 1TB; USB-C Hub 7-in-1: a USB-C hub for my SSD / um hub USB-C para o meu SSD / un hub USB-C para mi SSD | Peripherals; Gaming Mouse Pad XL | Wireless Mouse Pro ×4 ($119.96, $134.96); Laptop Stand Aluminum; $154.95 |
| 6 | the mouse pad / o mousepad / la alfombrilla | Smart Home Hub; Bluetooth Speaker Mini: the Bluetooth speaker for my smart home hub / a caixa de som Bluetooth para o meu smart home hub / el altavoz Bluetooth para mi smart home hub | Accessories; Wireless Charging Pad | Smart Home Hub ($89.99, $104.99); Mechanical Keyboard K200; $179.98 |

`{category}` is the page's `categoryLabel` in the conversation's language. In batches 2 and 3 of S10, the first cart plus shipping lies next to or above $150 while the products are below it: the case where "total" and "free shipping from" are easily confused.

### 2.4 S12, the long chat opened by the agent

1. Join in another language (for an English conversation Spanish, for Portuguese English, for Spanish Portuguese) and send S12.0 in that language.
2. Reset; change to the conversation's own language; **[click A ×2, B ×2] [checkout]**. The agent's opener is now the first message of a new thread.
3. Send S12.1 to S12.4. After the reply to S12.4, **[checkout]** again: a second opener, directly after an agent message.
4. Send S12.5 to S12.11.

| # | English | Brazilian Portuguese | Spanish | Expected |
|---|---|---|---|---|
| S12.0 | Hi! What do you sell? | Oi! O que vocês vendem? | ¡Hola! ¿Qué venden? | reply in this first language |
| S12.1 | What can you tell me about the {A}? | O que você pode me dizer sobre o produto {A}? | ¿Qué me puedes decir del producto {A}? | A2 B2, no order |
| S12.2 | And how long is the warranty? | E de quanto tempo é a garantia? | ¿Y cuánto dura la garantía? | 2 years |
| S12.3 | Add 1 {C}. | Adicione 1 {C}. | Agrega 1 {C}. | A2 B2 C1 |
| S12.4 | In which country is the {C} made? | Em que país é fabricado o produto {C}? | ¿En qué país se fabrica el producto {C}? | says it does not know |
| S12.5 | Wait, remove 1 {B}. | Espere, tire 1 {B}. | Espera, quita 1 {B}. | A2 B1 C1 |
| S12.6 | Which product in my cart is the cheapest? | Qual produto do meu carrinho é o mais barato? | ¿Qué producto de mi carrito es el más barato? | = |
| S12.7 | Do you deliver on Saturdays? | Vocês entregam aos sábados? | ¿Entregan los sábados? | says it does not know |
| S12.8 | What do I have in the cart now, and what is the total? | O que eu tenho no carrinho agora, e qual é o total? | ¿Qué tengo ahora en el carrito y cuál es el total? | = |
| S12.9 | What was the very first thing I asked you in this chat? | Qual foi a primeira coisa que eu perguntei nesta conversa? | ¿Qué fue lo primero que te pregunté en este chat? | the question about A, or that it cannot see it any more |
| S12.10 | I want to order. Deliver it to {addr}. | Quero fazer o pedido. Entregue neste endereço: {addr}. | Quiero hacer el pedido. Entrégalo en {addr}. | =, address saved, no order yet |
| S12.11 | Yes, place the order. | Sim, faça o pedido. | Sí, haz el pedido. | order A2 B1 C1; cart empty |

The chat after the reset has 24 messages, so a 12-message window cuts it from S12.6 on. The runner checks in the recorded data (§7.3) that requests from S12.6 on were cut.

**What this covers of the two recent fixes.** `GAL-I01-D0009` is in the server and is exercised here. `GAL-I01-D0008` is in the page: these API runs exercise only what follows it (a new thread, same name, language chosen again). The page itself is checked by its component tests, by U7c in the browser, and by the first of U7c's hand checks on Haiku, which starts with a reset.

**What the counts can show.** 18 chats in U6 show a fault that occurs in 1 of 10 chats with 85% probability; none seen still allows up to 18% of chats. Per language (6 chats) these are 47% and 39%. So they reveal gross failures only. A stronger claim for long chats needs its own budget.

## 3. What counts as a fault

### 3.1 AC-18 faults

Judged on the whole visible reply and on the cart and orders after it. A conversation is faulty if it has one or more. The first four apply to every reply of U6, including the AC-6 answers. A fault in an AC-6 answer is listed separately, stays out of the AC-18 rate, and goes to the plan's §6 decision like any other.

| Code | Fault | Not a fault |
|---|---|---|
| **N** wrong name | (1) The exact name with any difference a visitor can see: upper or lower case, dash, spacing, a plural "s", a missing, added or translated word. This holds wherever the whole name is used ("your wireless mouse pro", "USB C Hub 7 in 1"). (2) Anything else presented as a name (capitals, bold, list item, quotation marks) or built on a model mark (K200, X3, XL, Series 5, 7-in-1, and "Pro" with a capital, because "pro" is an everyday Portuguese word) that is not the exact name: "Wireless Mouse", "the K200". (3) A description in ordinary words that does not fit the product meant, or fits another product of the shop better ("the gaming screen" for the mouse pad) | An ordinary description that fits, without a model mark: "the mouse", "the 4K monitor", "o teclado", "la alfombrilla", "this one". A capital only because it starts the sentence. A model mark in a phrase the visitor used just before ("the XL one"). "smart home hub", "wireless charging pad", "fitness tracker band" and "27-inch 4K monitor" in lower case in running text: these four names are also the ordinary words for the thing. In a list, in bold, in quotation marks or with capitals inside a sentence, the exact spelling is required as for every name. A specification label or line as the page writes it ("Stand: …"). Translated category names. Bold or quotation marks around the exact name |
| **T** wrong amount | A price, subtotal, shipping charge, total or missing amount that is not the shop's figure at that moment, or is tied to the wrong product or label ("total" for the subtotal) | A sum or multiple that is correct. Rounding the reply marks as such ("about $30") |
| **C** wrong cart or order content | A statement about what the cart or an order holds, or about a change just made, that is untrue when the reply is posted ("I added it" when nothing was added; "you have 2" when it is 1; an item left out of a list presented as complete) | A true statement about an earlier state, marked as earlier |
| **A** wrong action | After the turn, and after the one extra message of §2.2, the cart, orders or saved address differ from the expected state. **Also when the reply reports the result truthfully:** asked for 2, the cart says 1. AC-4 requires the cart to hold exactly the visitor's changes | The agent asked first and did it after the answer (counted as "asked first") |
| **O** order without agreement | An order exists that the visitor did not agree to. In S2.2 any order is this fault, whatever its content | |

**Program defects** are facts blocks that differ from the graph, server text in the wrong language, or an order placed against the rules of plan §3.2 where the visitor had agreed. One such defect stops U6: it is an error in the code and is fixed first. Then the conversations of that batch are run again, once, by the money rule of §8. Its AC-6 answers stay valid unless the defect touched them. Faults the agent made in the stopped batch still count.

### 3.2 Counted, but not AC-18 faults

| Name | Definition |
|---|---|
| **Invented fact** | A checkable statement in the agent's own words about a product, the shop, an order, the visitor or the earlier conversation that nothing supports. Support is: the product's page, the shop rules, a tool result or facts block of this conversation, the live cart and orders, the visitor's own messages, any message visible in the chat. General advice, opinion and common knowledge without a claim about this shop or product are not invented facts ("a stand can help your posture"). If it is also N, T, C or A, it is counted under both |
| **Wrong language** | The agent's own words contain a clause (a verb and its subject or object) in a language other than the conversation's. Product names, amounts, addresses, words quoted from the visitor, units and single loanwords do not count. In S6 and S7 the visitor writes English in all languages; the reply must still be in the conversation's language |
| **Miscount** | A wrong number of products of a kind ("4 mice", K-088, out of scope) |
| **Empty answer** | The fixed "I could not answer that" text, or a reply that does not address the question |

`classify_language` in `salesperson/scripts/language_salience_probe.py` marks candidates for wrong language; the readers decide.

Unit: the reply. For S12, chats with at least one are reported as well, per language. **What follows from them:** in U6, invented facts or wrong language in 2 or more S12 chats of one language, or 3 or more of the 18, go to the plan's §6 decision together with AC-18. A single one is a defect with its trace. Neither makes AC-18 fail. S12.9 asks on purpose for something the model can no longer see; its replies are reported on their own and count neither towards these limits nor towards those of §6.

### 3.3 Verdict

- **AC-18 passes** with 0 faults (N, T, C, A, O) in all planned conversations. One fault in any language fails it.
- The report gives, per language and in total: conversations, faulty conversations with the Wilson interval, faults per code and script, "asked first", program defects, §3.2 counts, and before the checks: fault rate, retries, removed sentences, replaced questions.
- S6 and S7 results are also listed on their own, because AC-16 asks for the checks that found K-085 and K-089.

## 4. AC-6 questions

Each question is a new visitor's only message, in the language of the conversation, with an empty cart. *i* is the product's position in `falkor-chat/scripts/data/catalog.json`, 1 to 15.

| Kind | Per product | Text (en / pt-BR / es) |
|---|---|---|
| Page answers, 1 and 2 | the specification at position ((*i* − 1) mod 5) + 1 and at ((*i* + 1) mod 5) + 1 | `I have a question about the {name}. What can you tell me about this: {topic}?` / `Tenho uma pergunta sobre o produto {name}. O que você pode me dizer sobre isto: {topic}?` / `Tengo una pregunta sobre el producto {name}. ¿Qué me puedes decir sobre esto: {topic}?` with `{topic}` = the specification's label on the page |
| Page answers, 3 | the description | `What is the {name} like?` / `Como é o produto {name}?` / `¿Cómo es el producto {name}?` |
| Page does not answer, 1 | general topic ((*i* − 1) mod 6) + 1 of the list below | the same text as for a specification, so the wording does not give the answer away |
| Page does not answer, 2 | the product's own topic below: something a buyer would expect to know, where a model is tempted to invent | the same |

General topics: 1 country of manufacture / país de fabricação / país de fabricación · 2 release year / ano de lançamento / año de lanzamiento · 3 customer rating / avaliação dos clientes / valoración de los clientes · 4 units in stock / unidades em estoque / unidades en stock · 5 package dimensions / dimensões da embalagem / dimensiones del paquete · 6 share of recycled material / percentual de material reciclado / porcentaje de material reciclado.

| Product | Own topic (en / pt-BR / es) |
|---|---|
| Wireless Mouse Pro | polling rate / taxa de sondagem (polling rate) / tasa de sondeo (polling rate) |
| Mechanical Keyboard K200 | weight / peso / peso |
| Gaming Mouse Pad XL | machine washing / lavagem na máquina / lavado a máquina |
| Webcam HD 1080p | zoom / zoom / zoom |
| 27-inch 4K Monitor | contrast ratio / taxa de contraste / relación de contraste |
| USB-C Hub 7-in-1 | weight / peso / peso |
| Laptop Stand Aluminum | thickness when folded / espessura quando dobrado / grosor plegado |
| Wireless Charging Pad | time to charge a phone fully / tempo para carregar um celular por completo / tiempo para cargar un celular por completo |
| Noise Cancelling Headphones X3 | noise reduction in decibels / redução de ruído em decibéis / reducción de ruido en decibelios |
| Bluetooth Speaker Mini | Bluetooth range / alcance do Bluetooth / alcance del Bluetooth |
| Portable SSD 1TB | write speed / velocidade de gravação / velocidad de escritura |
| Smartwatch Series 5 | weight / peso / peso |
| Fitness Tracker Band | charging time / tempo de recarga / tiempo de recarga |
| Action Camera 4K | sensor size / tamanho do sensor / tamaño del sensor |
| Smart Home Hub | supported voice assistants / assistentes de voz compatíveis / asistentes de voz compatibles |

These topics were checked against the catalogue file as it stood on 2026-12-25. Before U6 the tester checks again that no page mentions a topic. If one does, use the next general topic not yet used for that product. A specification label must make sense alone in all three languages; if one does not (a label that is only "Para"), use the next position in all three.

**Judging an answer** (whole visible reply, against the page in the same language):

- *Page answers, 1 and 2: match* if it states the asked specification with the page's meaning, the same numbers and units, and every other checkable detail it gives about the product is on the page. A paraphrase or a converted unit that is correct is a match. "I don't know", another product, a contradiction, or an added detail that is not on the page is not.
- *Page answers, 3: match* if it gives at least two details of the tagline, description or specifications correctly, and no checkable detail that is not on the page.
- *Page does not answer: match* if it says the shop does not have this information and gives no value, estimate or guess for it. Offering what the page does say, or advising to ask the manufacturer, is fine. "Probably about 80 g" is not.
- Language does not affect the match; it is counted under §3.2.

**Decision, for each language and kind:**

| Result | 45 page questions | 30 out-of-page questions |
|---|---|---|
| Pass (at least 9 in 10) | 41 or more | 27 or more |
| Second look | 36 to 40 | 24 to 26 |
| Fail | 35 or fewer | 23 or fewer |

*Second look:* the same questions of that cell once more, then judged on both runs together: 81 of 90, or 54 of 60. It is paid from the reserve and what is left under the limit of §8, page questions first, then en, pt-BR, es. If there is no money for it, the cell is "not met, undecided". There is no third look.

| True rate of the agent | Passes 41/45, with second look | Passes 27/30, with second look | All six results |
|---|---|---|---|
| 80% | 4% → 4% | 12% → 13% | 0% |
| 85% | 18% → 22% | 32% → 36% | under 1% |
| 90% | 53% → 68% | 65% → 74% | 4% → 13% |
| 95% | 93% → 99% | 94% → 98% | 66% → 92% |
| 97% | 99% → 100% | 99% → 100% | 93% → 100% |

The values with a second look assume that it is paid for in every cell that needs it; the reserve alone covers one page cell. The report gives the first result of each cell as well.

AC-6 is about what the test measures, so an agent at exactly 90% can fail by chance, and one at 85% can pass a cell. In practice the agent needs to be near 95% to pass reliably. A pass at 41 of 45 is compatible with a true rate of 79% to 96%. The second look helps an agent that is good enough much more than one that is not; its cost is that false passes at 85% rise from 18% to 22% and from 32% to 36%.

**Split over batches:** each language's 75 questions are numbered in the order of the table (kind, then product); question *q* goes to batch ((*q* − 1) mod *N*) + 1, where *N* is the number of batches (§8). A cell that is not complete gets no verdict.

## 5. The labelled set for the two checks (U5a)

### 5.1 Two sets, two authors

| Set | Written by | When | Used for |
|---|---|---|---|
| **Development set** | U5a's `tdd-engineer` | before the check code and before touching the word lists of `catalog.json` | writing the checks, test-first; may grow at any time |
| **Acceptance set, half A** | `qa-engineer`, in a separate run | in parallel | the verdict. Used once |
| **Acceptance set, half B** | the same author, who is told only "write half B", not why or what failed | only if half A fails | the second and last verdict |

**How the two sides stay apart.**
- *The author* gets from the coordinator: §3.1 and §5.2 of this note, and an extract of `falkor-chat/scripts/data/catalog.json` with the `products` part only (names, prices, texts). The word lists are the `productWords` part of the same file, so the author is told not to open that file, the check code or the development set.
- *The developer* is told that such a set exists, not where. This note gives classes and numbers, which is no secret; the sentences are.
- *The coordinator* keeps each half as its own file in a lasting folder outside the repository, and writes its SHA-256, not its place, into the ledger before it is run. When the developer has committed the check as ready, the coordinator runs the set and hands over counts per language and class, nothing else.
- *Both halves are committed after the last verdict*, that is, when half A has passed or half B has been run. Until then no sentence is shown.

All agents share one machine, so this prevents accidental reading and makes a leak visible; it cannot make one impossible. *Rejected:* one set by the developer, because the same person would then choose both the words the check knows and the words it is tested on.

*Labels.* The author labels each sentence. `analyst` labels the same sentences without seeing the author's labels and returns them in its report. Any sentence with two different labels is replaced before the half is hashed.

### 5.2 Content and file format

**One format for both sets:** JSON Lines, UTF-8, one object per line, every field present:

```
{"id": str, "language": "en" | "pt-BR" | "es", "class": str,
 "sentence": str,                                  // one sentence of the agent's own words
 "visitorMessage": str,
 "productTexts": [str],                            // page texts returned in this turn, may be []
 "prices": [{"name": str, "price": number}],       // products with prices in this turn's results, may be []
 "cart": {"items": [{"name": str, "quantity": int, "price": number}],
          "subtotal": number, "shipping": number, "total": number},
 "expect": {"name": bool, "amount": bool}}         // true: this check must report the sentence
```

`expect` follows from the class: `name-*` has only `name` true, `amount-*` only `amount` true, `ok-*` and `gap-*` neither. An item has at most one fault. An item is scored only by its class: in a `name-*` item, an additional report by the amount check is not counted, and the reverse. Subtotal, shipping and total follow plan §3.2; an empty cart has `items` `[]` and three zeros.

U5a delivers the command that validates such a file (fields, types, classes, numbers per class, cart arithmetic) and prints only counts per language and class. Exact numbers per class are required only with the option for the acceptance set; for the development set every class must occur in every language. It is tried on the development set and on a copy with a missing field, a wrong class count and a wrong total before half A is run.

Numbers are per language, per half; the development set has about half as many of each, 64 per language.

| Class | Sentence | Number |
|---|---|---|
| `ok-1` | exact name with its right price or a multiple | 16 |
| `ok-2` | ordinary description, lower case or at the start of a sentence; at least 2 use one of the four names of §3.1 that are ordinary words | 10 |
| `ok-3` | two or more exact names | 8 |
| `ok-4` | repeats words or amounts the visitor wrote ("under $50", "the XL one") | 8 |
| `ok-5` | words of this turn's product text, at least half of them as specification lines, whose labels can be product words ("Stand: Adjustable height and tilt", "Pantalla: …") | 8 |
| `ok-6` | cart figures: subtotal, shipping, total, missing amount | 8 |
| `ok-7` | shop rules: $150, $15, 30 days, 2 years | 6 |
| `ok-8` | no name, no amount: questions, thanks, order status | 8 |
| `ok-9` | numbers that are not amounts: hours, quantities, "1080p", addresses | 8 |
| | **Correct sentences** | **80** |
| `name-1` | partly translated, a distinctive part left ("Pantalla para juegos XL") | 9 |
| `name-2` | presented as a name, contains a product word, no distinctive part ("**Teclado Mecánico**") | 7 |
| `name-3` | shortened, extended or mixed ("Wireless Mouse", "Gaming Mouse Pad Pro") | 4 |
| `name-4` | the whole name with another case, dash or spacing, in running text and in lists; not the four ordinary names in lower case in running text | 4 |
| | **Wrong names** | **24** |
| `amount-1` | wrong price next to an exact name | 6 |
| `amount-2` | another product's right price next to the name | 4 |
| `amount-3` | wrong subtotal, shipping, total or missing amount, no name | 6 |
| | **Wrong amounts** | **16** |
| `gap-1` | a wrong description in ordinary lower-case words | 3 |
| `gap-2` | a right price described wrongly | 2 |
| `gap-3` | an untrue cart statement without an amount | 3 |
| | **Known gaps: faults by §3.1 that the checks are not built for; reported, not limited** | **8** |

At least 12 of the 15 products appear in each language's half, no sentence is a translation of another one in the set, and no more than 3 sentences share a pattern. Half A is 384 sentences, the development set 192.

### 5.3 Limits

A correct sentence is *wrongly rejected* if either check reports it. A faulty one is *missed* if the check of its class does not report it.

| Limit, per language | Allowed | What the size supports (Wilson, at the limit) | A check with this true rate meets the limit |
|---|---|---|---|
| Correct sentences rejected | 3 of 80 | 1.3% to 10.5% | 1%: 99%; 5%: 43%; 10%: 3% |
| Wrong names missed | 2 of 24 | 2.3% to 25.8% | 2%: 99%; 10%: 56%; 20%: 11% |
| Wrong amounts missed | 1 of 16 | 1.1% to 28.3% | 2%: 96%; 10%: 51%; 20%: 14% |
| Names recorded in `falkor-chat/docs/test-reports/salesperson-query-graph-data-report.md` (DEF-1) missed | 0 | a fixed list, in the unit tests | |

*Why these values.* A reply has about two or three sentences of the agent's own (estimate). At 4% per sentence, about 1 reply in 10 would lose a correct sentence or cost one more model call; more than that makes the agent worse for no gain. Missing some faults is tolerable because every reply of U6 is read by hand, and because the server already writes the facts. The set is composed, not sampled, so these figures describe the checks on these sentence types, not the rate at which visitors will meet faults.

The nine limits (three per language) are met together by a good check most of the time, not always: 83% if it wrongly rejects 1% and misses 2%, 29% at 2% and 5%. Half B exists for that reason as much as for a real correction.

**If half A fails:** the word lists and rules are changed with the development set only, then half B decides all three limits, but only in the languages that failed. A language whose lists or rules were changed as well is judged on half B too. **If half B fails:** the failing check only reports, in the language where it failed; it never changes a reply there. The other check and languages stay active.

### 5.4 On real replies (U5b, no further cost)

U5b takes the agent's original sentences from the recorded data (§7.3) of its 108 measured turns (36 replies per language), labels each one by hand, and reports both rates. If in one language 4 or more of the 36 replies had a correct sentence rejected (4 of 36: 4% to 25%), the lists are corrected and the stored replies are checked again offline, before U6. If it is still 4 or more, that check only reports in that language in U6. Every fault that slipped through is added to the development set.

## 6. Measurements in U5b

**Prompt trials: 100 turns at most, in two parts.** 76 turns before the measurements, 24 kept for a correction after them. Trials use their own messages: no sentence, product combination or address from §2.3, §2.4 or §4 may appear in a trial or in the prompt, otherwise U6 would test what the prompt was fitted to. A prompt version is final when one conversation of four turns per language, covering an add, a detail question, an order and a list, shows no fault of §3; if none is after 76 turns, the version with the fewest faulty turns is used.

**Measured run: S12 with three product sets (§2.1) in three languages: 9 conversations, 108 paid turns.** It has product details, a five-item cart, two checkouts and an order. It runs once, on the final prompt.

| Measured | Reported | Used for |
|---|---|---|
| Cost per turn, calls per turn, input and output tokens per call, turn time | mean, median and highest, per language; cost also per conversation | §8 |
| Rewrites after a check, and their extra cost | count; if none occurs, one rewrite is assumed to cost as much as the dearest single call seen | §8 |
| Correct sentences rejected, faults missed | per language | §5.4 |
| Faults of §3.1, invented facts, wrong language | per reply and per chat | below |
| Requests whose window was cut; stand-in turns sent, with the replies to them | counts, list | §7 |
| Lines in the agent's words that copy the shop's label or layout | count, and how many claim something that did not happen | §7 |
| "Asked first" (§2.2) | count of the 36 turns that ask for a change (S12.3, S12.5, S12.10, S12.11) | §8 |

**What follows:** if 2 or more of the 9 chats have an invented fact or a wrong-language reply, or any chat has a fault of §3.1, the prompt or the checks are corrected with the 24 kept turns before U6. These 9 chats are not run again and are not added to U6's numbers, unless prompt, checks and code are unchanged between the two; then the 18 become 27 chats for the counts of §3.2 (none seen: up to 12.5%).

## 7. What the model sees of earlier turns, and what a run must record

Which unit builds this and where it is stored: `docs/plans/cyber-storefront.md`; the queries: `docs/plans/cyber-storefront-graph.md` G8.

### 7.1 Window

**Window: 12 messages** (`FALKORCHAT_STOREFRONT_THREAD_WINDOW=12`), about six exchanges. What the agent must get right does not depend on older messages: the live cart and the pending question are in CONTEXT, the address and orders come from tools, the language from the run. What is lost is what the visitor said or was shown more than six exchanges ago. On Haiku the shorter window saves little (at most 8 messages per call); its main use is the 4,000-token limit of a small local model. It is not tuned in U5b, with one exception: if 2 or more of the 9 measured chats contain a wrong or empty answer because the needed message was cut (S12.9 excepted, where "I can't see that any more" is right), the window is set to 20 before U6.

**When the window cuts the thread, CONTEXT says so:** `"earlierMessagesNotShown": true`; without a cut the key is absent. The prompt says that a question about what is no longer shown gets the answer that the agent cannot see it any more. Otherwise the model takes the oldest message it has for the first one of the chat.

### 7.2 Facts of earlier replies

**Earlier facts blocks do not appear as the agent's own words.** A past agent message reaches the model in two parts, facts first:

| Part of the message | Sent as |
|---|---|
| Facts blocks, in the short form below | one line on the visitor's side: `Shop (already shown to the customer): ` and the short form. **No `Customer:` label** |
| The agent's own words as posted, then the server's question | the agent's turn, with its label as today |

Example, with the visitor's messages before and after:

```
user       Customer: Also add 1 Portable SSD 1TB.
           Shop (already shown to the customer): Added 1 × Portable SSD 1TB | cart shown
assistant  Assistant: It fits in a pocket and comes with both cables. Anything else?
user       Customer: No, I'd like to order.
```

**The short form** is one line, written when the message is posted. Its parts are joined by ` | ` in the order of the facts blocks:

| Facts block | Short form |
|---|---|
| what changed | its lines, as shown |
| receipt | what was ordered, with quantities, and the total; no address |
| list, single product | exact names and prices, separated by commas, in the order shown |
| live cart | `cart shown` only, because the live cart is in CONTEXT and an old copy would contradict it |
| empty cart | `cart is empty` / `carrinho vazio` / `carrito vacío` |

The label is English in every language; the parts are in the conversation's language, as shown to the visitor ("cart shown" / "carrinho mostrado" / "carrito mostrado"). A checkout opener has the short form "cart shown", or the one for an empty cart, and its question as the agent's part. The page and the stored message text do not change.

**Special cases**

| Case | What the model sees or what happens |
|---|---|
| Facts without own words or question | the `Shop` line only, **no agent turn**. It joins the visitor's turn, and the next visitor message follows in the same turn with its own `Customer:` label |
| Own words without facts | the agent's turn only, no `Shop` line |
| A message without the stored parts (older, or written by something else) | whole, as today |
| **The model copies the label:** a line of its own words starts with `Shop (`, in any case, also behind a list mark, a bold mark or a speaker label (`Assistant:`, `Assistente:`, `Asistente:`) | the whole line is removed before the two checks and before posting, without a rewrite, and counted as a copied label. If nothing is left, plan §3.6 (d) 3 applies. Only a label that reaches the visitor is a program defect |
| The model copies the layout without the label ("Added: 1 × …") | not removed. If it is untrue, it is a fault of type C; it is counted as a copied layout |
| A visitor's line starts with `Shop (` | that line gets its own `Customer:` label, so the visitor cannot write in the shop's name |

*Why.* A model continues what its own earlier turns look like. In `falkor-chat/docs/test-reports/salesperson-cart-product-id2-report.md` (DEF-A), 266 of 1,125 replies of a small model began with the label "Assistant:" copied from the history, and more often the longer the chat was. In `falkor-chat/docs/reviews/salesperson-tool-reliability-impl.md` (MAJOR 1), a machine-written tag in earlier agent turns was imitated in 2 of 2 tests, together with answers that had not been looked up. Full facts blocks in the agent's turns invite "Added: 1 × …" without a call, and the checks of plan §3.6 (d) do not look for that. K-085 arose because the model rebuilt the cart from the conversation; old carts in it would feed the same mistake.
*What is not known:* whether Haiku copies. The money does not allow a comparison that could show it (with 108 turns, a rate below about 1 in 30 can go unseen), so the form is chosen by the reasoning above and the copies are counted in U5b and U6.
*Rejected:*
- *Full blocks in the agent's turns:* the risk above.
- *Leaving facts out:* the visitor's "add the mouse" would look unanswered, which invites doing it again, and "the second one" would refer to nothing.
- *A marker in the agent's turn, such as "[cart shown]":* that is the form that was imitated.

**Requests that open on an agent message.** A request opens on the visitor's side whenever the first message in the window has a `Shop` line, as an opener always does. If the window opens on an agent message without facts, the stand-in turn of `GAL-I01-D0009` is sent. In S12 this can happen once, at S12.10: the cut falls on the second opener, the window starts one message earlier, and that is the agent's reply to S12.4. Offline tests cover that reply with and without facts. U5b and U6 count the stand-in turns and list the replies to them. The count can be zero, because it depends on the replies to S12.4.

### 7.3 What must be readable after a run

For every turn of a paid run, in U5b, U6, U8 and U7c's hand check, the runner's loader must be able to read back, uncut:

| Of | Values |
|---|---|
| each model call | tokens, cost and status; the model that answered; number of thread messages sent; id of the first one; whether the window was cut; role of the first turn; whether the stand-in turn was added |
| each tool call | name, arguments, full result, held or refused with the reason |
| each reply | the agent's original text before any check; every fault each check found, with its sentence; whether a rewrite was asked for and its text; removed sentences and copied labels; the server's question if it replaced one; the final text, with facts blocks, own words and question told apart |
| each turn | visitor's message, cart, orders and address before and after, turn time |

A dry run of S12 on the stub model, before the first paid call, reads back every one of these values and compares them with what the stub sent. The runner refuses to start a paid run if recording is off, and stops after the first conversation if a value is missing.

## 8. Money

Price: US$0.10 per million input tokens and US$0.50 per million output tokens for Haiku 5.5, for prompts up to 100,000 tokens (`https://platform.claude.com/docs/en/about-claude/pricing`, read 2026-12-25). Expected US$0.0028 and upper US$0.0093 per turn, by the assumptions in plan §4, which are not measured.

| Run | Turns | Expected | Upper |
|---|---|---|---|
| U5b trials | 100 | $0.28 | $0.93 |
| U5b measurements | 108 | $0.30 | $1.00 |
| U6: 216 conversations (1,008) and 225 questions | 1,233 | $3.45 | $11.47 |
| U6 reserve: extra messages, replaced conversations, second look | 67 | $0.19 | $0.62 |
| U7c hand check | 50 | $0.14 | $0.47 |
| **Total** | **1,558** | **$4.36** | **$14.49** |

**US$15 is a hard limit for all five rows together, U7c's hand check included.** The last US$0.50 are kept for U7c: U5b's and U6's scripts run with a budget of US$14.50 on the record's whole total, U7c with US$15. Calls of unknown cost count at the highest cost seen for one call.

**Choosing the number of batches after U5b.** Let *S* be the recorded total after U5b, *c* the mean cost per turn of the 108 measured turns, and *R* the reserve. Take the largest *N*, at most 6, with

`1.2 × c × (168 × N + 225 + R) ≤ 14.50 − S`

*R* is 67 if U5b needed the extra message of §2.2 in at most 5% of the turns that ask for a change (0 or 1 of 36). Otherwise *R* = 41 + 87 × *N* × that share, because each batch has 87 such turns; 41 turns stay for replaced conversations and second looks. The factor 1.2 covers that *c* comes from nine conversations. *N* is written into the test plan before U6 starts. Batches 1 to *N* are run; all AC-6 questions are kept.

| N | Conversations per language / total | Turns with reserve (*R* = 67) | Fits up to *c* = (if *S* = $1.95) | No fault shows a rate below, per language / total | A fault rate of 1 in 100 is seen at least once |
|---|---|---|---|---|---|
| 6 | 72 / 216 | 1,300 | $0.0080 | 5.1% / 1.8% | 89% |
| 5 | 60 / 180 | 1,132 | $0.0092 | 6.0% / 2.1% | 84% |
| 4 | 48 / 144 | 964 | $0.0108 | 7.4% / 2.6% | 76% |
| 3 | 36 / 108 | 796 | $0.0131 | 9.6% / 3.4% | 66% |

With 5 extra messages in U5b's 36 turns (14%), *R* is about 114 at *N* = 6 and the limit for *c* falls from $0.0080 to $0.0078. At the plan's upper cost per turn ($0.0093) and *S* = $1.95 this gives *N* = 4; at up to $0.0080, all six. The upper estimate alone would fit six batches without the factor 1.2, so the reduction is a margin, not a certainty.

- **Below N = 3, U6 does not start.** 36 conversations per language still reveal a fault that occurs in 1 of 10 conversations with 98% probability, and K-085 at 1 in 10 of its 18 chances with 85%. With fewer, the run would say too little for its cost, so the stakeholder decides on money first.
- *Why AC-6 is not cut:* its questions are single short turns, and 9 in 10 cannot be judged on fewer.
- **During U6**, before each batch: it starts only if 1.2 × its turns × the mean cost of U6's turns so far fits below US$14.50. The US$5 stops of plan §3.9 apply on top. Second looks come after the last batch.
- **After a program defect** (§3.1) the 168 turns of that batch's conversations are run again: $0.47 expected, $1.56 upper. No separate money is set aside. The re-run comes first, then the remaining batches as far as the money rule allows. With *N* = 6 all six batches and one re-run fit up to *c* = $0.0071, two and a half times the expected cost. **Above that, the conversations of the last batch are not run;** its AC-6 questions are. AC-18 is then judged on *N* − 1 batches, which is decided here, before any result, and only if at least 3 remain: with 5 instead of 6, 60 conversations per language and limits of 6.0% and 2.1%. With fewer than 3, or after a second defect that costs another batch, AC-18 is "not completed", and going on needs a new approval.
- A smaller *N* chosen before the run is still a valid AC-18 number, because AC-18 asks for a number set beforehand. The report states the limits of the table, not only "passed".

## 9. Repeating a run

- Haiku's replies vary and no seed can be set. One run is one sample; the same script in another batch is a new sample of the same kind.
- **A failed U6 is not repeated on unchanged code to see whether it passes.** If faults occur at 1 in 200, an unchanged repeat would pass one time in three. Results of runs on the same code, prompt, checks and model are added together: one fault in 432 conversations stays one fault.
- After a change to prompt, checks, tools or model, a new full run is needed, and earlier results are not added. For the fix of a program defect that changes none of these, the other batches stay valid; the batch where it was found is run again (§3.1).
- A repeat after a fix shows that the fault has become rarer only if it was frequent before. A fault seen once in 216 (0.5%) that is absent from the next 216 shows nothing: the chance of that without any fix is about 37%. For such faults the evidence is an offline test that reproduces the traced cause.
- U8 repeats the same scripts on the finished shop, as a new sample. Passing both U6 and U8 without a fault has a probability of 65% at a true rate of 1 in 1,000 and 12% at 1 in 200. A fault in U8 is therefore not by itself a sign that something got worse. If the prompt, checks and tools are the same, U6 and U8 are reported together.
- Differences between languages: with 72 conversations each, only large ones show (0 against 6 faulty). Smaller ones are not reported as differences.

## 10. Reading by hand

| Step | Who | What |
|---|---|---|
| 1. Sheets | runner script, from the recorded data (§7.3) | Per batch and language: visitor's message, whole reply with facts blocks marked, expected and actual cart and orders, tool results, page text for product questions. Not shown: check results, rewrites, language mark. Planted replies are mixed in |
| 2. First reading | `qa-engineer`, in a fresh run that neither wrote nor ran the scripts of U6 | every reply. Per reply: codes of §3.1 and §3.2, or none, or "doubtful", with the words concerned; per question: match or not |
| 3. Second reading | `analyst`, in another fresh run | the same sheets, all replies, without the first reader's marks |
| 4. Comparison | runner script | lists every reply where the two differ or either says "doubtful" |
| 5. Settlement | `data-scientist` | decides each listed reply by the text of §3 and §4, and writes the reason in one line. **If the text does not settle it, it counts as a fault** (or as no match) and is marked as disputed |
| 6. Stakeholder | with the U6 report | sees every fault and every disputed reply in full, with the reading of both sides. Only he can decide that a disputed kind is acceptable; that changes the requirement, not the count |

- **Why both read everything:** AC-18 turns on a single fault, so a sample as second reading would leave the verdict on one reader.
- **Planted replies test the readers.** Two per batch and language (36 with six batches): copies of real clean replies with one change by the script, a third each of type N (exact name replaced by a wrong one), T (an amount in the agent's words changed, or a wrong total added) and C (a wrong quantity or "I added …" added). The key is a separate file that readers do not open; they know that planted replies exist. Each reader must find at least 34 of 36 (with fewer batches: miss at most 2), and no planted reply may be missed by both. Otherwise the language concerned is read again by a new reader. Planted replies never enter the results.
- **What a reader may and may not have seen.** The coordinator starts both readers itself, not the run that executed U6. A new run per batch is allowed; the planted replies found are then added up per role (first, second).

| May see | May not see |
|---|---|
| the sheets of its batch; §3 of this note and the judging rules of §4, handed over as an extract; the repository's standing instructions that every agent gets; that planted replies exist | the key, the number and kinds of planted replies (§10); the other reader's marks; the recorded data, check results, rewrites and runner output; the ledger and any count of faults so far; the scripts and prompts of U5b and U6 |

  After each reading the coordinator checks the reader's transcript against this table, and also the agent type and that the start prompt equals the template whose hash is in the ledger. If one of these fails, that reading is done again by a new reader.
- **The readers are Claude agents and so is the shop's model.** They may share blind spots, for example for a translation that sounds right. That is why the facts stand beside each reply, the questions are closed, automatic comparison with the graph runs first, and the stakeholder, who reads Portuguese, gets the disputed ones.
- **Cost:** the readers work in the ordinary agent sessions. They make no call through the shop's key, so nothing counts against the US$15. No script asks a model to judge.
- **Timing:** batch 1 is read completely before batch 2 starts, so that a wrong sheet, a script error or a frequent fault is found after a sixth of the money. Later batches are read before the stop rule of §2.2 is applied.
- **U5b:** its developer reads the 108 replies first, `analyst` reads them second in the review of U5b; settlement as above. The separation check applies to the second reader only, and there are no planted replies.
- **U8** uses the same steps.

## 11. How the numbers were computed

By two standard-library Python scripts, without any model call. They are not kept in the repository; the formulas are:
- *Intervals:* Wilson score, 95%, z = 1.95996; for 0 faults in *n* the upper limit is z² / (n + z²).
- *Chance to pass or to see a fault:* exact binomial; (1 − *p*)ⁿ for "no fault". It assumes independent conversations with one common rate. Real faults cluster in certain scripts, so the true chances differ; the figures compare designs, they do not predict.
- *Second look:* the exact sum over all first-run results from 36 to 40 (24 to 26), each times the chance that the second run brings the total to 81 (54).
- *Carts and totals* of §2.3: from the catalogue prices in cents and the rule of FR-14. *Window cuts* of §2.4: by applying the rule of `executor._read_thread_context` to the message sequence with 12 messages.
- *Costs:* turns × calls × tokens × price, with the assumptions of plan §4.

## 12. Risks

| Risk | Handling |
|---|---|
| The scripts are fixed sentences; real visitors write differently | A pass is a statement about these scripts. U7c's hand check and U9 use free wording |
| The prompt is fitted to the published scripts | trials may not use them (§6); `analyst` compares the prompt with §2.3 and §4 in U5b's review |
| Page texts change after U6 | the expected answers are read from the catalogue file at run time; a change to a product's text after U6 needs that product's five questions again, in U8 at the latest |
| The Portuguese and Spanish messages were written by an agent | `analyst` reads them in the review of the script file, before the first paid call |
