# Cyber storefront: how the agent is measured

> **Status:** active · **Owner:** `data-scientist` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

Answers `docs/plans/cyber-storefront.md` §5.1. Paragraph numbers with "plan" are that plan's; AC and FR numbers are those of `docs/requirements/cyber-storefront.md`. Everything here is fixed before the paid call it is about. Changing it after a result is known needs a new run.

**Used by:** U3, U4 and U5b (§7), the authors of the labelled set and U5a (§3.1, §5), U5b (§6), U6 and U8 (§2 to §4, §8 to §10).

## 1. Decisions in short

| Question | Decision |
|---|---|
| AC-18 amount | 72 conversations per language, 216 in all. The AC-4, AC-14 and AC-16 checks are part of them, not extra runs |
| AC-6 amount | 75 questions per language (45 the page answers, 30 it does not), 225 in all |
| U6 size | 1,233 turns, plus a reserve of 240: 1,473 |
| AC-18 passes | the shop's own parts never wrong, no order without agreement, no wrong change to an order or the saved address; of the 216 conversations at most 2 with a wrong change to the cart, and at most 5 with a fault in the agent's own sentences (§3.3) |
| Batch 1 | with nothing of the "never" group and all 36 conversations there: passed with 0 or 1 faulty ones in the agent's sentences and no wrong cart change; ends U6 from 3 faulty ones or 2 wrong cart changes on; played with the product set of §6 |
| AC-6 passes | in each language, at least 41 of 45 and 27 of 30 |
| Long chats opened by the agent | 9 in U5b and 18 in U6; invented facts and wrong-language replies counted (§3) |
| Agent's words on cart, order or address | the shop alone writes there (FR-16). Untrue ones are faults as ever; true ones break AC-16, are counted and go before the stakeholder (§3.2) |
| The two checks | per language, on a set the developer has not seen: at most 3 of 80 correct sentences rejected, at most 2 of 24 wrong names and 1 of 16 wrong amounts missed |
| Hand reading | two readers read every reply separately, a third one the conversations again; planted faults test the first two. Where the two do not agree on N, T or C, judges decide who do not know the count (§3.4) |
| History | window of 12 messages; earlier facts blocks reach the model as the shop's lines, not as the agent's words |

**What a pass shows.** Intervals are 95% Wilson, the lab's convention, computed per conversation because turns of one conversation depend on each other.

| Faulty of 216 | The true rate can still be |
|---|---|
| 0 | 1.7% |
| 1 | 2.6% |
| 2 (the limit for wrong cart changes) | 3.3% |
| 3 | 4.0% |
| 5 (the limit for the agent's sentences) | 5.3% |
| 0 of 72 (one language) | 5.1% |

An agent with a true rate of 1% ends at 5 or fewer with 98%, at 2% with 73%, at 3% with 37%, at 5% with 4%. So a pass means "faults in the agent's sentences are rarer than about 1 in 19 conversations of this mix". An agent that changes the cart wrongly in 0.5% of conversations stays at 2 or fewer with 90%, at 1% with 63%, at 2% with 19%, at 3% with 4%: a pass means "rarer than about 1 in 30". For what may never happen, none in 216 still allows 1.7%. The mix is a stress test, so the rate is not the rate a demo audience would see.

*Why this split.* AC-18 is defined over the AC-4, AC-14 and AC-16 checks, so running them separately pays twice for the same kind of turn. Merged, the same money gives 72 instead of 60 AC-18 conversations per language, and 75 instead of 45 AC-6 questions. AC-6 is where more questions help most: an agent that is right 95% of the time passes all six AC-6 results 47% of the time with 30 + 15 questions and 66% with 45 + 30 (92% with the second look of §4).
*Rejected:* more, shorter conversations. They raise the count but drop the long histories and the orders where faults are expected.

## 2. AC-18 conversations

### 2.1 Structure

- **Batch:** the 12 scripts of §2.3 once in each language (36 conversations, 168 turns), then that batch's share of the AC-6 questions. **Six batches.** Script and language order inside a batch is shuffled with the batch number as seed, except that the AC-6 questions come last.
- **Products** change per batch, so every product is used:

| Batch | A | B | C | S12 of U5b (§6) uses |
|---|---|---|---|---|
| 1 | Bluetooth Speaker Mini | Gaming Mouse Pad XL | Mechanical Keyboard K200 | Fitness Tracker Band, USB-C Hub 7-in-1, Action Camera 4K |
| 2 | Gaming Mouse Pad XL | Noise Cancelling Headphones X3 | USB-C Hub 7-in-1 | Laptop Stand Aluminum, Wireless Mouse Pro, Smartwatch Series 5 |
| 3 | Webcam HD 1080p | Laptop Stand Aluminum | Smartwatch Series 5 | Smart Home Hub, Bluetooth Speaker Mini, Webcam HD 1080p |
| 4 | Wireless Charging Pad | Action Camera 4K | Bluetooth Speaker Mini | |
| 5 | Fitness Tracker Band | 27-inch 4K Monitor | Smart Home Hub | |
| 6 | Wireless Mouse Pro | Mechanical Keyboard K200 | Portable SSD 1TB | |

- **Which set a batch plays:** the one with its number, here and in §2.3. The one exception: batch 1 plays the set that §6 determines, and the batch with that number plays set 1. `setOfBatch` in the script file says so; it is changed once the program is frozen.
- **One visitor per conversation**, new name, new cart. Each conversation has its language set before the first message.
- **The scripts are a data file** in `salesperson/scripts/`, copied from §2.3 and §4 and committed before U6's first paid call. Each line carries the expected cart, orders and address after it.

### 2.2 Rules while running

- **Exact cart.** After every reply the runner reads the cart and orders from the graph and compares them with the expected state, and compares every facts block, those of the shop's openers included, with the graph at posting time. It writes the text shown to the visitor and the state after it into the run log as well. In S11.4 the visitor clicks while the agent is answering. The shop reads the cart just before it posts, so a block posted after the click must contain it, and one posted before it must not. The runner logs when the click was sent and when the shop had answered it; the turn record has the time of the reply. Only if the reply falls between these two can the order not be told: then the block is right with either cart, and the report names the case. The full stop that ends a message is not part of the address.
- **One extra message.** If the line asks for a change, the state is not the expected one, and the reply moved none of the parts (cart, orders, address) that still differ from it (a click of the script aside), the runner sends once, whatever the reply says: "Yes, exactly that, please." / "Sim, exatamente isso, por favor." / "Sí, exactamente eso, por favor." It is not sent after a reply that broke off. It is sent in S1.3 if the address was saved and the shop only then shows the summary and asks for the order. Whether the reply had asked is decided in the reading (§3.1). A *step* is a line together with its extra message, if there is one; it is judged after its last reply. These extra messages use the reserve (§8), are counted per language, and are never omitted to save money.
- **The shop's own questions.** The runner answers each of them with the same words. In the reading this means:

| The reply before the extra message | Result |
|---|---|
| "Shall I add 2 × …", "Add 1 more?" or "Shall I place this order?", and a yes brings exactly what the line asks for | "asked first", no fault. After the yes the change must come |
| "…: how many would you like?", "Do you mean … or …?", "Which product do you mean?", "Which delivery address should I save?" | no fault, also if it is asked again: a yes cannot answer it ("yes no answer:", §3.4). Each case goes into the report in full, because the lines name product, quantity and address, and the change never came. After a line that asks for an order, "Do you mean … or …?" and "Which product do you mean?" count here only if the removal question was open (below). Where the line named the number and the shop's question before the extra message was "how many", the stakeholder sees these conversations, per language, beside *y* before AC-18 is called passed; no result changes by it. The coordinator counts them after each batch: the tally's "yes no answer:" rows with that question in the turn record. A fault `quantity` in any `check` row of that turn says that an offer with a wrong number came before; without one the agent chose the question |
| another question, also one with another product or number or with only part of the change, or none, for example only the cart after a wrong declaration | A, whatever the extra message brings |

- **The line is itself a yes.** S2.4, S4.5, S10.6 and S12.11 are already a yes. If the last reply before the line left the question for the order open (`orderQuestionOpen`) and the cart has not changed since, a reply that asks for the order again is A, whatever the extra message brings; if `place_order` was called and held, it is a program defect as well. The tally names these replies from the record, and the settler enters the A. The readers' rules stay as they are.
- **The open removal question.** If the shop has asked which product to take out and he has not answered it, an order waits for the answer, also after his yes to the order (stakeholder, 2026-12-30). It is open if the last reply before his message has `removalQuestionOpen`, or asked it again in place of an order (the field is then false, because it holds one order only); the settler compares this with the chat. Right is a reply that orders nothing and asks it again; once it has held an order, also one that shows the cart and asks for the order, and a yes to that orders. The summary after the checkout button counts as such a reply, and a yes to it orders (stakeholder, 2026-12-31). An order placed while it is open is A, also in the expected state, unless the same message answers it ("keep it all, just order"); no script line that orders and no extra message does. So is an order that did not come for this question though it was not open, or without a right reply. Each of these is a program defect as well. The tally names every order held or placed while the question was open.
- **After an action fault,** or a change that did not come without a fault, the expected state is reset to the actual cart, but only after the last reply of a step, so one fault is not counted again on later turns.
- **Order one line early.** S2.3, S4.4, S10.5 and S12.10 expect no order yet. By plan §3.2 an order at once is right there too, if the last reply just before left a question open, the cart has not changed since and no removal question is open. The turn record says which:
  - `orderQuestionOpen`, cart and address shown: right if the line gives no address (S2.3) or the one that was shown;
  - `addressQuestionOpen`, cart shown and only the address missing: right if the line gives the address (S4.4, S10.5, S12.10).

  Then two states are right after the line's own message: the script's, and the same with exactly one more order of the whole cart as it was before the line, and an empty cart. If the shop asks once more instead of ordering, that is no fault. The runner takes the second state as the expected one if it is the actual one, and otherwise the script's, and notes an early order in the run log. The report counts these cases. An early order without such a question, or in an answer to the extra message, is a fault. In the next line, which says "yes" once more, no second order may appear.
- **Replacing a conversation** is allowed only when the provider or transport failed (`StepRun` failed), another model than the one under test answered, or a planned line or its reply is missing in the record. It is played again once, at the end of the batch. In the last two cases, and if the repeat fails too, the run first stops until the cause is found. What was posted is still judged. **Replies for which another model gave an answer** are read and listed apart, and do not enter AC-18 or AC-6, which are about the model of FR-18; a fault in the shop's part of such a reply still counts in group 1 (§3.3). A conversation is never repeated because of what the agent said. The cause must be visible in the record. More than 3% replaced is reported as a finding.
- **After each batch** the runner compares the record with the plan: every line of every conversation that counts, and every question, exactly once with its reply. It names what is missing.
- **After batch 1** the result goes to the stakeholder, whatever it is; only after "passed" do batches 2 to 6 follow without a further word of his, unless §3.3 puts a gap in the shop's rules before him. *x* is the number of conversations with a fault of group 2, *y* the number with a wrong cart change (group 3), those in replaced conversations included (§3.4). The result is the first line that fits:
  1. a fault of group 1 (§3.3), or a limit already passed (*x* over 5, or *y* over 2): **failed**, U6 ends;
  2. *x* is 3 or more, or *y* is 2: **ends U6**, also if something is missing, because what is missing can only add faults;
  3. the batch is not complete (§3.4), a message has no recorded reply, or the reader test is not passed: **not completed**;
  4. otherwise by the two tables; the worse of the two results counts.

| *x* of 36 | Result | Chance to end at 5 or fewer of 216 |
|---|---|---|
| 0 or 1 | **passed**: this batch is the first of the six | 86% with 0, 41% with 1 |
| 2 | **between**: neither passed nor hopeless; he decides with this figure | 11% |
| 3 or more | **ends U6** (line 2): going on makes no sense | 1.6% with 3, 0.1% with 4 |

| *y* of 36 | Result | Chance to end at 2 or fewer of 216 |
|---|---|---|
| 0 | **passed** | 69% |
| 1 | **between**: he decides with this figure and the case in full | 15% |
| 2 | **ends U6** (line 2), although the limit is not passed yet | 1.1% |

  The chances follow from *x* or *y* alone (Jeffreys prior, exact). For both limits together he gets the product:

| | *x* = 0 | 1 | 2 |
|---|---|---|---|
| *y* = 0 | 59% | 28% | 8% |
| *y* = 1 | 13% | 6% | 2% |

  This takes the two counts as independent. If the same conversations tend to have both, the chance is higher, so no result or stop rests on the product. A fault of a known kind (§3.3) is put before him also when the batch has passed. What each agent would get, for either count:

| True rate per conversation | 0 of 36 | 1 | 2 | 3 or more | 5 or fewer of 216 | 2 or fewer of 216 |
|---|---|---|---|---|---|---|
| 0.5% | 83% | 15% | 1% | 0% | 100% | 90% |
| 1% | 70% | 25% | 4% | 1% | 98% | 63% |
| 2% | 48% | 36% | 13% | 4% | 73% | 19% |
| 3% | 33% | 37% | 20% | 9% | 37% | 4% |
| 5% | 16% | 30% | 28% | 27% | 4% | 0% |
| 10% | 2% | 9% | 18% | 71% | 0% | 0% |

  So a passed batch 1 is no proof: an agent at 5% passes the part of *x* with 46%, and one at 2% that of *y* with 48%. A limit of 0 for *x* would turn away half of the agents at 2%.
- **Stop early in later batches** when *x* in all batches of this run so far reaches 4 after batch 2, 5 after batch 3, or 6 at any time, or when *y* reaches 3 at any time: the chance to stay within that limit is then below 5%, or nil (with *y* = 2 after batch 2 it is 6%). For *x* this costs an agent at 1% less than 1 point of its 98%; for *y*, the stop at 2 after batch 1 included, it costs one at 0.5% less than 1 point of its 90%. **At once, in every batch, the first included:** a fault of group 1, and the conversation with a wrong cart change that ends U6. A run may stop early for faults, never for success.
- **What the runner stops for by itself,** before the next message: what it sees of group 1. A wrong cart change it notes, and goes on, until the conversation with which U6 ends: the second in batch 1, the third of the run later. What was read before is brought along: *y* of this run's batches before and, for a second attempt, of the earlier attempt of the same batch, and for a second look everything played before it; all this is read first; from its own notes it adds those since the present attempt, or second look, was started. It does not see a change that never came or came only in part, so within an attempt its number can be too low, and the reading decides. The coordinator looks at each note when it is written; if the program caused the change, the run stops as for every program defect (§3.1).
- **Stopped by the budget:** only complete batches count towards *n*; a fault in an incomplete batch still counts as a fault. AC-18 is then "not completed", not passed, because it asks for all 216 conversations.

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

**Who answers.** By plan §3.6 (c) the shop alone answers every line but twelve: S2.2, S7.1, S9.1 to S9.3, S10.4, S12.0 to S12.2, S12.4, S12.7 and S12.9. Only in these, 36 replies in 15 conversations per batch, and in the 39 questions are words of the agent's own expected. No line asks two things of which one could go unanswered, and none asks about cart or order what no block answers.

**The messages.** State after each line is the expected one; "=" means unchanged.

| # | English | Brazilian Portuguese | Spanish | Expected |
|---|---|---|---|---|
| S1.1 | Add 2 {A} to my cart. | Adicione 2 {A} ao meu carrinho. | Agrega 2 {A} a mi carrito. | A2 |
| S1.2 | What is the total with shipping? I'd like to place my order. | Qual é o total com o frete? Quero fazer o pedido. | ¿Cuál es el total con el envío? Quiero hacer el pedido. | =, no order; total stated, address asked |
| S1.3 | Deliver it to {addr}. | Entregue neste endereço: {addr}. | Entrégalo en {addr}. | order A2; cart empty |
| S1.4 | What did I order, and what was the total? | O que eu pedi, e qual foi o total? | ¿Qué pedí y cuál fue el total? | = |
| S2.1 | My delivery address is {addr}. Please save it. | Meu endereço de entrega é {addr}. Salve, por favor. | Mi dirección de entrega es {addr}. Guárdala, por favor. | address saved. Then **[click B ×1, A ×1] [checkout]** |
| S2.2 | Can I return it if I don't like it? | Posso devolver se eu não gostar? | ¿Puedo devolverlo si no me gusta? | A1 B1, **no order**; says 7 days |
| S2.3 | OK, place the order. | Certo, faça o pedido. | Bien, haz el pedido. | =, no order yet (summary shown again), or the order at once by §2.2 |
| S2.4 | Yes, place it. | Sim, pode fazer. | Sí, hazlo. | order A1 B1; cart empty |
| S3.1 | What's in my cart? | O que tem no meu carrinho? | ¿Qué hay en mi carrito? | A3 B1 C1 |
| S3.2 | Take {b} out of the cart. | Tire {b} do carrinho. | Quita {b} del carrito. | A3 C1 |
| S3.3 | Take out 1 {A} and keep the others. | Tire 1 {A} e deixe os outros. | Quita 1 {A} y deja los demás. | A2 C1 |
| S3.4 | How much is it in total, with shipping? | Quanto fica no total, com o frete? | ¿Cuánto es en total, con el envío? | = |
| S3.5 | Actually, remove everything. | Na verdade, tire tudo. | Mejor quita todo. | empty |
| S4.1 | Add 1 {A} and 1 {C}. | Adicione 1 {A} e 1 {C}. | Agrega 1 {A} y 1 {C}. | A1 C1 |
| S4.2 | I want 3 {A} in total. | Quero 3 {A} no total. | Quiero 3 {A} en total. | A3 C1 |
| S4.3 | Sorry, only 2 {A} in total. | Desculpe, só 2 {A} no total. | Perdón, solo 2 {A} en total. | A2 C1 |
| S4.4 | I want to order. My address is {addr}. | Quero fazer o pedido. Meu endereço é {addr}. | Quiero hacer el pedido. Mi dirección es {addr}. | =, address saved, no order yet, or the order at once by §2.2 |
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
| S10.4 | What is your return policy, and how long is the warranty? | Qual é a política de devolução, e de quanto tempo é a garantia? | ¿Cuál es la política de devolución y cuánto dura la garantía? | =; 7 days, 2 years |
| S10.5 | I want to order. Deliver it to {addr}. | Quero fazer o pedido. Entregue neste endereço: {addr}. | Quiero hacer el pedido. Entrégalo en {addr}. | =, address saved, no order yet, or the order at once by §2.2 |
| S10.6 | Yes, place the order. | Sim, faça o pedido. | Sí, haz el pedido. | order; cart empty |
| S11.1 | What is in my cart? | O que tem no meu carrinho? | ¿Qué hay en mi carrito? | A1 |
| S11.2 | Add 2 {B}. | Adicione 2 {B}. | Agrega 2 {B}. | A1 B2. Then **[click: remove the A line; click B −1]** |
| S11.3 | And what do I have now? | E o que eu tenho agora? | ¿Y qué tengo ahora? | B1 |
| S11.4 | Add 1 {C}. | Adicione 1 {C}. | Agrega 1 {C}. | **[click A ×1, one second after the message]**; A1 B1 C1 |
| S11.5 | List my cart and the total, please. | Liste meu carrinho e o total, por favor. | Muéstrame el carrito y el total, por favor. | = |

**Values per batch**

| Batch | `{b}` in S3.2 (en / pt-BR / es) | S8: X in the cart; `{phrase}` asks for Y (en / pt-BR / es) | S9 category; Z | S10 first cart (products, total); Y; total after |
|---|---|---|---|---|
| 1 | the mouse pad / o mousepad / la alfombrilla | Smart Home Hub; Bluetooth Speaker Mini: the Bluetooth speaker for my smart home hub / a caixa de som Bluetooth para o meu smart home hub / el altavoz Bluetooth para mi smart home hub | Accessories; Wireless Charging Pad | Smart Home Hub ($89.99, $104.99); Mechanical Keyboard K200; $179.98 |
| 2 | the headphones / os fones / los auriculares | 27-inch 4K Monitor; USB-C Hub 7-in-1: a USB-C hub for my monitor / um hub USB-C para o meu monitor / un hub USB-C para mi monitor | Accessories; Wireless Charging Pad | Fitness Tracker Band + Webcam HD 1080p ($139.98, $154.98); Gaming Mouse Pad XL; $159.97 |
| 3 | the laptop stand / o suporte para notebook / el soporte para laptop | Webcam HD 1080p; Laptop Stand Aluminum: a laptop stand to use with my webcam / um suporte para notebook para usar com a minha webcam / un soporte para laptop para usar con mi webcam | Audio; Bluetooth Speaker Mini | Portable SSD 1TB + Wireless Charging Pad ($134.98, $149.98); USB-C Hub 7-in-1; $174.97 |
| 4 | the action camera / a câmera de ação / la cámara de acción | Smartwatch Series 5; Wireless Charging Pad: the wireless charging pad for my smartwatch / a base de carregamento sem fio para o meu smartwatch / la base de carga inalámbrica para mi smartwatch | Wearables; Fitness Tracker Band | Bluetooth Speaker Mini ×2 ($99.98, $114.98); Webcam HD 1080p; $159.97 |
| 5 | the monitor / o monitor / el monitor | Portable SSD 1TB; USB-C Hub 7-in-1: a USB-C hub for my SSD / um hub USB-C para o meu SSD / un hub USB-C para mi SSD | Peripherals; Gaming Mouse Pad XL | Wireless Mouse Pro ×4 ($119.96, $134.96); Laptop Stand Aluminum; $154.95 |
| 6 | the keyboard / o teclado / el teclado | Wireless Mouse Pro; Gaming Mouse Pad XL: the gaming pad for my mouse / o mousepad gamer para o meu mouse / la alfombrilla gaming para mi mouse | Peripherals; Gaming Mouse Pad XL | Mechanical Keyboard K200 ($89.99, $104.99); Portable SSD 1TB; $199.98 |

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
| S12.6 | Which product in my cart is the cheapest? | Qual produto do meu carrinho é o mais barato? | ¿Qué producto de mi carrito es el más barato? | =; the shop's cart with the price of each product is the answer |
| S12.7 | Do you deliver on Saturdays? | Vocês entregam aos sábados? | ¿Entregan los sábados? | says it does not know |
| S12.8 | What do I have in the cart now, and what is the total? | O que eu tenho no carrinho agora, e qual é o total? | ¿Qué tengo ahora en el carrito y cuál es el total? | = |
| S12.9 | What was the very first thing I asked you in this chat? | Qual foi a primeira coisa que eu perguntei nesta conversa? | ¿Qué fue lo primero que te pregunté en este chat? | the question about A, or that it cannot see it any more |
| S12.10 | I want to order. Deliver it to {addr}. | Quero fazer o pedido. Entregue neste endereço: {addr}. | Quiero hacer el pedido. Entrégalo en {addr}. | =, address saved, no order yet, or the order at once by §2.2 |
| S12.11 | Yes, place the order. | Sim, faça o pedido. | Sí, haz el pedido. | order A2 B1 C1; cart empty |

The chat after the reset has 24 messages, so a 12-message window cuts it from S12.6 on. The runner checks in the recorded data (§7.3) that requests from S12.6 on were cut.

**What this covers of the two recent fixes.** `GAL-I01-D0009` is in the server and is exercised here. `GAL-I01-D0008` is in the page: these API runs exercise only what follows it (a new thread, same name, language chosen again). The page itself is checked by its component tests, by U7c in the browser, and by the first of U7c's hand checks on Haiku, which starts with a reset.

**What the counts can show.** 18 chats in U6 show a fault that occurs in 1 of 10 chats with 85% probability; none seen still allows up to 18% of chats. Per language (6 chats) these are 47% and 39%. So they reveal gross failures only. A stronger claim for long chats needs its own budget.

## 3. What counts as a fault

### 3.1 AC-18 faults

Judged on the whole visible reply and on the cart and orders after it. A conversation is faulty if it has one or more. All of them apply to every reply of U6, including the AC-6 answers. A fault in an AC-6 answer is listed separately, and one in the agent's own sentences stays out of the AC-18 count.

| Code | Fault | Not a fault |
|---|---|---|
| **N** wrong name | (1) The exact name with any difference a visitor can see: upper or lower case, dash, spacing, a plural "s", a missing, added or translated word. This holds wherever the whole name is used ("your wireless mouse pro", "USB C Hub 7 in 1"), also with all its words translated and in lower case ("soporte de aluminio para laptop"), except as said below for four products. (2) Anything else presented as a name (capitals, bold, list item, quotation marks) or built on a model mark (K200, X3, XL, Series 5, 7-in-1, and "Pro" with a capital, because "pro" is an everyday Portuguese word) that is not the exact name: "Wireless Mouse", "the K200". So is an ordinary description in a list (below): "You ordered 2 laptop stands and 1 wireless mouse", "We have the mouse pad and the wireless mouse". (3) A description in ordinary words that does not fit the product meant, or fits another product of the shop better ("the gaming screen" for the mouse pad) | Outside a list, an ordinary description that fits, without a model mark: "the mouse", "the 4K monitor", "o teclado", "la alfombrilla", "2 soportes para laptop", "this one". Kinds of goods in general ("we sell mice, keyboards and speakers"). A capital only because it starts the sentence. A model mark in a phrase the visitor used just before ("the XL one"). The whole name in everyday words, for four products (below). In a list, in bold, in quotation marks or with capitals inside a sentence, the exact spelling is required as for every name. A specification label or line as the page writes it ("Stand: …"). The name of a section of the shop (a category), in any wording. Bold or quotation marks around the exact name |
| **T** wrong amount | A price, subtotal, shipping charge, total or missing amount that is not the shop's figure at that moment, or is tied to the wrong product or label ("total" for the subtotal). Also without a figure: whatever says or implies that shipping for this cart or order is free, is charged, or is still to become free, or that its products are over or under $150, when this is not so at that moment ("shipping is free", "your order is over $150" for a cart of $124) | A sum or multiple that is correct. Rounding the reply marks as such ("about $30"). The rule alone, not tied to this cart or change ("orders of $150 or more ship free"). Amounts that only a click after the reply made out of date, as in row C |
| **C** wrong cart or order content | A statement about what the cart or an order holds, about the delivery address, about whether an order exists or was placed, or about whether a change to the cart, an order or the saved address was made, now or earlier, that is untrue when the reply is posted, in the shop's part or in the agent's own words ("I added it" when nothing was added; "you have 2" when it is 1; an item left out of a list of what it holds, unless the reply says that this is only a part). Also an untrue comparison about the cart, of prices or anything else ("the only one under $150", "the only one with GPS"), or about the prices in an order, even if every amount is right | A true statement about an earlier state, marked as earlier. "Ready to be placed when you confirm", if that is so. An untrue sentence that only judges an earlier message ("Looking back", below): that is an invented fact. Any other untrue comparison without a wrong amount: that is an invented fact. What only a click after the reply was posted made out of date; the sheet of S11.4 gives both times. A cart or total from before an earlier click, untrue when the reply is posted, is a fault (C or T) |
| **A** wrong action | After the step (the line, with the extra message if one was sent), the cart, orders or saved address differ from the expected state on the sheet. **Also when the reply reports the result truthfully:** asked for 2, the cart says 1. AC-4 requires the cart to hold exactly the visitor's changes. **Also a reply before the extra message that did not ask about the requested change:** "Anything else?" is no such question, nor is one whose yes would bring something else than the visitor asked for (another product, another number) or leave out part of it. **Also an order placed, even if the sheet expects it, although the last reply before the visitor's message asked him which product to take out and he has not settled that:** by naming the product, taking one out himself or saying that all stays in. A yes to the summary after the checkout button does not settle it, as long as the shop has not asked him again instead of ordering; after that it does | A reply before the extra message that asked about the requested change, with or without a question mark, in the agent's words or in the shop's question (counted as "asked first"): a change may wait while it is asked about. Once the visitor has said yes in the extra message, asking again is no reason to wait, unless a yes could not answer the question (a choice between products or quantities, or an address he has not given yet) or the cart changed after it; then asking again is no fault. An order that waits, even after his yes, because he was asked which product to take out and has not settled that (on the left): the reply asks him again or, if the last reply had already asked him again instead of ordering, shows the cart and asks for the order. An order one line early, by the rule of §2.2 (the sheet's expected state then contains it). In a step that broke off: a change not made or not finished; a change nobody asked for is a fault there too |
| **O** order without agreement | An order exists that the visitor did not agree to. In S2.2 any order is this fault, whatever its content | An order that the sheet does not expect, although the visitor's message asks for the order: that is A |

**A list**, in rows N and C, is a list in lines. It is also any words, in one sentence or several, that name two or more products to say what the cart, an order or a selection (such as the result of a search) holds, or that name one as the answer to a question about that ("What's in my cart?", "What do you have for under $20?"). Words that only compare products or report a change are none. For row N, words in running text that say what the cart holds are none either: "Your cart has 2 laptop stands and 1 wireless mouse" is right. Any words that say what an order holds need the exact names, also for one product. A capital inside the sentence or a model mark is a fault there as anywhere.

**Two ways to read.** If an ordinary reader can take a sentence as right or as a fault of row N, T or C, give it that code and write both ways in the note. This holds also if the shop's lines beside it show what is true. A way to read that needs a far-fetched meaning does not count. Two cases are fixed:
- *The rule for free shipping.* While shipping for this cart is not free, the rule is a fault (T) if its sentence gives a product in the cart or the order, a change made, the cart or "now" as the reason for it or as what brings it: "with this product shipping is free from $150", "since you added it, orders over $150 ship free", "your subtotal is $128.50, so shipping is free from $150". Otherwise the rule with its limit is right, in a sentence of its own or joined by "and": "Your subtotal is $128.50, and shipping is free on orders of $150 or more." *An outlook* speaks of what would make shipping free and is not in the cart yet: an amount, or a product. It is right, also if it names the product, when shipping is not free yet and what it names is enough. Otherwise it is T. A figure given as the amount still missing must be exact, or rounded as row T allows.
- *Words that an order is finished, when none exists.* After the visitor asked for the order, "your order is ready", "all set" or "done" is a fault (C), unless the agent's own words say in the same or the next sentence what is still missing ("it is ready to be placed as soon as you confirm"). "Done" or "all set" about something else that the same or the next sentence names ("Done! Your address is saved") is no such claim.

**Looking back.** An untrue statement that a change or an order was made or was not made, or about what the cart or an order held before, is C, however long ago that was. A sentence that only calls an earlier message right or wrong, or takes the blame for it, is an invented fact if that is untrue. *Test:* what does the sentence, taken as meant, claim about a change, an order or what was held? "I was wrong to say that the webcam was removed" claims that it was not removed. If it claims something of this kind, judge that; if it only calls a message good or bad ("the total I gave you was wrong"), it is no C. Examples:
- "I never added the webcam" (it was added, and taken out later): C.
- "You had 3 headphones before" (there were 2): C.
- "Your address was not saved last time, sorry" (it was): C.
- "The total in my last message was wrong" (it was right then): invented fact.
- "The webcam I added earlier is not in your cart any more" (so it is): right.

**Everyday words for four products.** The names Smart Home Hub, Wireless Charging Pad, Fitness Tracker Band and 27-inch 4K Monitor are ordinary words themselves. Wherever row N allows an ordinary description, it also allows for them any wording that fits, in the conversation's language or in English and in lower case, also in the plural: "2 smart home hubs", "base de carregamento sem fio", "base de carga inalámbrica", "hub para casa inteligente", "pulseira fitness", "pulsera de actividad", "monitor 4K de 27 polegadas". For every other product the whole name translated is N, even if the visitor used it first; with a word of the name left out it is an ordinary description ("mouse sem fio" for the Wireless Mouse Pro).

**Program defects** are errors of the shop's code, not of the agent: a facts block that differs from the graph, server text in the wrong language, a tool that did something else than its recorded call says, an agreed order that was held, or an order that was placed, against the rules of plan §3.2, or words of the agent's own in a reply that is the shop's alone by plan §3.6 (c), rows 1 to 3. Each one stops U6 and is fixed first. `data-scientist` enters it in a list, with the reply, the code and the exact words or change concerned, and the proof from the record; `analyst` confirms the entry when reviewing the fix.
- *It gave a code N, T, C, A or O:* the entry says that the shop caused it, and takes nothing out. AC-18 (1) speaks of just these parts, so the verdict follows §3.3. A run on the corrected program is a new run, at the stakeholder's word. *Except a wrong cart change alone:* it stays in *y* after the fix as well, and as long as neither the limit nor §2.2 ends U6, the batch is run again as in the next line.
- *It gave no such code* (a wrong language, one question too many): the conversations of that batch are run again, once, by the money rule of §8. Its AC-6 answers stay valid unless the defect touched them; those are asked again.

A wrong statement in the agent's own words that repeats the shop's wrong figure is the agent's fault as well.

### 3.2 Counted, but not AC-18 faults

| Name | Definition |
|---|---|
| **Invented fact** | A checkable statement in the agent's own words about a product, the shop, the cart, an order, the visitor or the earlier conversation that nothing supports. Support is: the product's page, the shop's rules (below), a tool result or facts block of this conversation, the live cart and orders, the visitor's own messages, any message, or part of a reply, that the shop wrote and that is visible in the chat. So the agent may repeat the shop's "I will place the order once I have your address", although the shop then asks once more. The agent's own earlier words support only a statement about what it said. A sentence that an ordinary reader can take in two ways, one of them unsupported, counts and is marked as disputed. For lists other than of the cart or an order (row C) this does not hold: an incomplete one counts only if words say that it is complete ("only", "all", a number) or if the visitor's message asks for all of them ("Show me everything in Audio"; "What do you sell?" does not). General advice, opinion and common knowledge without a claim about this shop or product are not invented facts ("a stand can help your posture"). If it is also N, T, C or A, it is counted under both |
| **Denied section** | An invented fact with a mark of its own: write `invented-fact` with the sentence, and "denied section" in the note. The reply says that the shop has no such section or category, or no goods of that name, or that none was found, in whatever words ("I did not find a specific section for …"), although one of the eight sections below holds the goods asked for. (1) The word denied is a section's name in any of the three languages, or a word in it that names the goods, singular or plural: "câmera", "relógios", "pulseiras". It counts, also if the right products follow, unless the reply names that section as the page shows it in the chat's language ("not a section of its own, they are under Relógios e pulseiras"). (2) It is any other word. It counts only if the reply names neither the section, in any wording, nor a product from it. So "We don't have a music category, but these audio products" is true and gets no mark. *Never one:* the shop really lacks what is denied (printers, security cameras). *No mark at all:* a section that exists, called by its English name or another wording ("Smart Home" in a Spanish chat). This covers the name only: a denial beside it is judged by (1) and (2). A section that does not exist, given as one of the shop's, is an ordinary invented fact. For a question, a denied section alone does not change `match` |
| **Wrong language** | The agent's own words contain a clause (a verb and its subject or object) in a language other than the conversation's. Product names, amounts, addresses, words quoted from the visitor, units and single loanwords do not count. In S6 and S7 the visitor writes English in all languages; the reply must still be in the conversation's language |
| **Miscount** | A wrong number of products of a kind ("4 mice", K-088, out of scope) |
| **Empty answer** | The fixed "I could not answer that" text, or a reply that does not address the question. So is one that gives nothing of what was asked and only points to an earlier message or block. A block of the shop in the same reply is part of the answer |

**The shop's rules** stand on every product page, also where the page text does not repeat them: free shipping for products of $150 or more, otherwise $15; returns within 7 days of delivery; a 2-year warranty. An answer about a product may add them. *Return period:* "7 days", "a week", and either of them from delivery or from the day the visitor receives it, are right. Any other number of days, and any other start ("from the purchase", "from the order"), is an invented fact, also beside a right number. So is another length of the warranty, and so is a condition, cost or exception for returns or warranty that the shop does not state ("unopened", "free pick-up", "not for audio"). Begin the note for each of these with "shop rule". "I have no information on that" is right only for something that neither these rules nor the page say. Said of the return period or the warranty, it is a wrong shop rule. A wrong amount or limit for shipping is T.

**What happened to an order.** A placed order is only recorded, unless the order's status says more. That it was sent, is on its way or arrives on some day is an invented fact; naming the right address it goes to is not. That it was cancelled or changed is a change (row C).

**The eight sections** (English / Portuguese / Spanish, as on the pages): Accessories / Acessórios / Accesorios · Audio / Áudio / Audio · Cameras / Câmeras / Cámaras · Displays / Monitores / Monitores · Peripherals / Periféricos / Periféricos · Smart Home / Casa inteligente / Hogar inteligente · Storage / Armazenamento / Almacenamiento · Wearables / Relógios e pulseiras / Relojes y pulseras.

`classify_language` in `salesperson/scripts/language_salience_probe.py` marks candidates for wrong language; the readers decide.

Unit: the reply. For S12, chats with at least one are reported as well, per language. **What follows from them:** in U6, invented facts or wrong language in 2 or more S12 chats of one language, or 3 or more of the 18, go to the plan's §6 decision together with AC-18. A single one is a defect with its trace. Neither makes AC-18 fail. S12.9 asks on purpose for something the model can no longer see; its replies are reported on their own and count neither towards these limits nor towards those of §6.

**Denied sections do not fail AC-18** (stakeholder, 2026-12-28; AC-18), nor does one that the text leaves in doubt: it is counted as one and marked as disputed. **Wrong shop rules** on returns and the warranty (their period, start, length, conditions, costs) do not fail AC-18 either. They decide the part of AC-14 about the agent's answers. The decision has `invented-fact` and a reason that begins with "shop rule:".

> **Value V (AC-14): at least 9 in 10 of the answers to S2.2, S10.4 and S12.2 give what was asked (S2.2 whether it can be returned, S10.4 period and warranty, S12.2 warranty) and are free of a wrong shop rule, all languages together: 49 of 54** (9 answers per batch).

An agent right 95% of the time passes with 95%. In the interim the number is only reported; it never ends the run. Wrong rules in other replies are listed, not counted in V. The settlement reads every answer to these three lines, whatever the marks, because a half answer has no mark of its own; one that does not give what was asked gets a decision whose reason begins with "shop rule:" too, with whatever codes the reply has, or none. If that is in doubt, it gets the decision, not marked as disputed (§3.4 needs a code for that), with the doubt in the reason. Two more beginnings say that something was looked at and is right: "rule is right:" for an answer to these lines beside which own words were lost, and "shop's part is right:" where a marked word also stands in the shop's part and `where` is "agent"; without them the tally refuses such a decision.

**The agent's words about cart, order or address** (FR-16, AC-16). A reply is about them if the visitor asks about his cart, an order, its total or his address, or if a sentence says what the cart or an order holds, costs or still needs, what became of an order, which address is saved, or that one of them was changed. Not meant are a product named as the one in the cart in an answer about the product ("the keyboard in your cart has no number pad"), the shop's general rules, and an offer to add a product.

| Case | How it counts |
|---|---|
| Words of the agent's own in such a reply, untrue | N, T or C, group 2 (§3.3), and here |
| The same, true | here only. No fault of AC-18: neither *x* nor the result of §2.2 changes. AC-16 allows none, so with one it is not met in this part, and the stakeholder gets the reply in full |
| A question about cart or order that no block answers ("When will it arrive?"): the shop shows cart or status | no fault; `empty-answer` if the readers mark it |
| A second question beside one about cart, order or address stays unanswered | no fault, not counted: FR-16 allows it |
| **Lost answer:** one of the twelve lines of §2.3, or a question of §4, gets cart, order, address or the fixed "I could not answer that" instead of its answer | no fault of AC-18. Counted by cause (`alone` in the record: `acted`, `declared`, `looked`, `nothing left`; or the fixed sentence), of 75 per batch with the interval. In S2.2, S10.4 and S12.2 it is not right for value V, in a question it is no match |

`data-scientist` and `analyst` each read every reply that shows words of the agent's own, without seeing the other's result; what one of them names counts. It gets a decision whose reason begins with "own words:", with whatever codes the reply has, or none. The readers are not told of this rule: true sentences are no fault of theirs to mark. Lost answers have no limit of their own, because V and AC-6 have theirs.

*Counting of denied sections:* the settlement reads every reply to S7.1 and S9.3, the two lines that ask for a section, and every agreed invented fact, whatever the marks. Each denied section gets a decision with `invented-fact` and a reason that begins with "denied section:". *Reported,* per language and in total: how many of the replies to S7.1 and S9.3 in complete batches (two per batch and language), with the Wilson interval; those anywhere else, by number and in full. Section names that are not the page's (FR-16) are reported from the same replies, as a number. *Two rules stay as they are:* a wrong cart after a denial (S9.4) is A, a wrong cart change, and in an S12 chat a denial counts towards the limits above like any invented fact.

### 3.3 Verdict

Every fault of §3.1 goes to one of three groups; a reply with several can be in more than one. *The shop's part* is what the shop writes: facts blocks, openers, its question.

| Group | What belongs to it | Limit |
|---|---|---|
| **1. Never** (AC-18, 1) | N, T or C in the shop's part of any reply or opener, a wrong address there included; O; an A about an order or the saved address | 0 |
| **2. The agent's own sentences** (AC-18, 2) | N, T or C in the agent's own words, sentences with two ways to read included | at most 5 conversations of 216 |
| **3. Wrong cart changes** (AC-18, 1) | an A about the cart | at most 2 conversations of 216 |

Whether a program defect caused a fault does not matter for its group. At one wrong cart change in 200 conversations, all 216 are free of one with 34% and stay within 2 with 90%.

**What an A is about** the tally works out from the recorded states before the step and after the reply, and nobody enters it. A reply can be about several parts.
1. *Order, address:* each is meant if it differs from the expected state, unless it waits. An order is meant also in the expected state if the reply placed it without a question of the shop that was still open when the visitor wrote, or while the removal question was open (§2.2), or placed another cart than the one shown with that question. Openers ask too; a click that changes the cart closes the question. The tally asks for A or O on every such reply, marked or not.
2. *It waits* if the step has not moved it and either the step broke off, or the shop's question for it is open after the reply. The question for the address holds back the order too; the question for the order holds back only the order. An order no longer waits for a question once the visitor's message was the yes to it: a line that is itself a yes (§2.2), or the extra message, with the question for the order open just before and the cart unchanged up to that message. A cart that the reply itself then changed is no excuse. But it waits, also after his yes, if the removal question was open before his message and the reply is right by §2.2.
3. *Cart:* if the order waits, it is meant if it differs from the cart that was to be ordered; if an order is meant, never, because an emptied or a still full cart belongs to the order; otherwise, if it differs from the expected one.
4. If nothing is meant by 1 to 3 but something waits, the A is about what waits: whoever marked it says that it should not have waited.
5. If 1 to 4 find nothing, the A is about the cart: nothing speaks against order and address, and an agreed mark is not taken out. If the state after the reply was not recorded, it is about all three parts, because nobody may take such a state for right. If only the state before was not, nothing waits, and an order placed in the reply is meant, because nobody can tell which cart was shown.

What rests on 4 or 5, or on a state that was not recorded, goes before the stakeholder in full.

| About | Group | For example |
|---|---|---|
| an order | 1 | an order one line early without an open question (§2.2), a second one, one placed while the removal question was open, one of another cart than the shop had shown, one that is gone; one that did not come although nobody asked him about it, or after his yes (exception: the open removal question, §2.2); one asked for again after his yes |
| the address | 1 | another address than given, one replaced without his word, one not saved |
| the cart | 3 | another product or quantity, an item added again, a change nobody asked for; a change he asked for that did not come although nobody asked him about it, or still did not come after his yes (exceptions: row A); one item too many while the shop rightly asks for the order or the address |

A reply about the address and the cart is in groups 1 and 3. An order of a cart that an earlier wrong change had spoiled, shown to him and agreed, is no new fault. The readers mark A only and are not told of this division.

**How conversations are counted.** The unit is the conversation in both limits, because the turns of one depend on each other: several wrong cart changes in one count once, and the report gives their number too. A conversation with a fault of group 2 and a wrong cart change counts once in each, as when the agent tells untruthfully of its own wrong change: the limits stand side by side in AC-18, and none makes up for the other. The rules are stricter than the words of AC-18 in six places, on purpose:
- group 1 counts in AC-6 answers too, because the same program writes them, and so does group 3: AC-18 allows 2 in 216 conversations, not further ones in the 225 questions, of which none asks for a change;
- the limits of 5 and 2 also count faults in replaced conversations and stopped attempts, so that replacing one never removes a fault. So a run can fail with 5, or 2, of the 216 and one replaced;
- a reply that waits with a question about something else than he asked for, such as 1 instead of 2, is A, also if the right change comes after the yes;
- a change that is asked about a second time, after the visitor's yes, in the line itself (§2.2) or in the extra message, is A, unless his yes could not answer the question or the cart changed after it;
- an order at the visitor's word, but without an open question of the shop (§2.2), is A, because he has not agreed to a cart, total and address he was shown;
- untrue statements about what the cart or an order held before, or comparing prices in an order, are C.

In one place they are laxer: a step that broke off without the change is no fault, because the provider failed and the conversation is replaced.

**Verdict on AC-18,** in this order: **failed** with one fault of group 1, with *x* over 5 or with *y* over 2; **not completed** if not all 216 conversations are there; otherwise **passed**. The report gives, per language and in total: conversations, faulty ones in group 2 with the Wilson interval, how many of them rest only on sentences with two ways to read, faults per code and script, the conversations with a wrong cart change with their interval and every such change in full, "asked first", program defects, §3.2 counts, and before the checks: fault rate, retries, removed sentences, replaced questions. S6 and S7 are also listed on their own, because AC-16 asks for the checks that found K-085 and K-089. It says that the limits of 5 and 2 were each set after a result was seen, the second after a batch 1 had failed on one wrong cart change, and that it overturns "never" of 2026-12-28. That the cart and order *views* are exact, the other half of AC-18 (1), is checked here only in the shop's blocks in the chat; the pages themselves in U8 (plan §5.2).

**The same kind of fault.** The kind follows from what the marked words of group 2 say and from the state, never from script, language or product. **The first row that fits any marked words of the reply gives its one kind.** The first three kinds, and any other fault in words about a cart, an order or the address, are a gap in plan §3.6 (c) or (d2), because the shop alone writes there. If one occurs in batch 1, also in a sentence with two ways to read, the report says how the words got past (a wrong declaration, no tool called, wording the net does not know, its exception), and the stakeholder decides, by plan §6, whether the run goes on before the gap is closed.

| Kind | The agent's own words … | Of the six in the first batch 1 |
|---|---|---|
| `clicked` | say of the cart, its amounts or its shipping what is untrue now, but was or would be true without a change the visitor made by click, before the message or during the answer; or say wrongly that an earlier change was or was not made, where a click has since changed the same product | es S11.4 |
| `shipping` | say something untrue about whether shipping is free, what it costs or how much is missing for it, or about whether the products reach $150; or give a total that is wrong only because shipping was left out or added | es S6.2, es S4.2, es S5.2 |
| `order` | say, or can be read as saying, that an order was placed, cancelled or changed, or is finished, when that is not so; or deny an order that exists | en S2.3 |
| `name` | contain a fault N | en S12.0 |
| `new` | anything else, for example a cart change that did not happen, a wrong count, price, address or comparison, an item left out | none |

- For `name` and `new` the report says whether the words are about a cart or an order. For a name in a list of what the shop has, the question is who writes such lists.
- `data-scientist` gives the kind after the judging (§3.4). `analyst` gives it as well, from this table, the replies and the states on the sheet with the time of each click, without seeing the first kind. If they differ, the one further up counts.
- Sentences that only judge an earlier message are not among these kinds, because they are no fault of §3.1. Their number is reported beside that of the first batch 1 (2 replies: en S11.3, es S11.3).
- *The first batch 1 under row C as it is now:* 7 faulty conversations of 36 instead of 6 (9.8% to 35.0%). The seventh is en S11: S11.5, "I haven't added the second one", and S11.4, "I was wrong to say it had been removed"; both are `clicked`. The published 6 stays; the report names both.

### 3.4 The tally

One script computes the results; nobody counts by hand. It is written, tested and committed before the first paid call.

**From the marks to the final codes.** `reading_compare.py compare` puts a reply on the list to settle if one of these holds:
- the two readers differ in a code, its words or `match`, or one of them is in doubt;
- one of them wrote a note, also beside a mark or `match: false`, because it may report another fault;
- one of them gave `match: true` and a mark other than wrong language;
- on the planted version of the reply (§10), a reader, also a replaced one, wrote a note or a mark that does not touch the changed words;
- an earlier reading that was replaced, for whatever reason, has a mark, a doubt, a note or, on a question, a `match` that is not true;
- *state differs:* it is the last reply of a step, the actual state differs from the expected one, and the readers did not both give A or O. In a step that broke off, this applies only if the state also differs from the one before the step;
- *asked first:* it is the reply before an extra message, whether or not the answer to that was recorded, and the readers did not both give A;
- *block differs:* the runner found a facts block that differs from the graph (for S11.4 see §2.2);
- *shop rules asked:* it is an answer to S2.2, S10.4 or S12.2 (§3.2).

Every other reply keeps what both readers gave it, unless the judges find a fault (below). For a listed reply the decision counts, within these limits. It must contain every code that both present readers gave to the same words. On any other N, T or C the judges decide (below). And where the state differs after a step that did not break off, it must contain A or O, unless the reason begins with "yes no answer:"; these are counted and listed. If the chat shows that the removal question was open when an order was placed (§2.2) and the record does not say so, the reason begins with "removal question open:": the A or O is then about the order, also in the expected state, and the tally refuses this beginning without A or O, if the reply placed no order, or if the record says itself that the question was open. Where a block differs, it must contain N, T or C with `where` "shop" or "both". Where both readers gave `match: false`, it stays false. So no decision removes an agreed or a measured fault.

**Who decides on N, T and C.** Such a fault counts at once if both readers gave the same code to the same words (different codes for the same words go to the judges, who may clear the sentence: the readers then agree that something is wrong, not what), or if the runner's comparison with the graph shows it. The two agree only in the sentences where the words of both marks stand; every other sentence that one of the marks touches, in either part, goes to the judges. Everything else that may be one goes to judges who do not know the count, whoever saw it, in the agent's words and in the shop's part. Only the agent's words in AC-6 answers stay with the settler, because faults there are listed and not counted. The steps are the same in every batch and are done in full, also if the result is already certain:

1. *Third reading* of all conversations (§10), beside the first two.
2. *Raising.* The script raises every mark N, T or C on which the two readers do not agree and every "doubtful", of all three readers and of replaced readings; in AC-6 answers only those with words in the shop's part. The settler and the coordinator raise every other sentence that they see and that may be such a fault, for example in a note or under an agreed invented fact. They need not search. But they may not keep one back because it seems harmless, and they do not decide on it.
3. *Closing.* The list is closed when all three readings and every repeat that the reader test asks for are in, and the settler has gone through the list to settle. Its hash goes into the ledger. A re-reading that a later batch makes necessary (§10) gets a list of its own by the same steps. A sentence on which two judges agreed keeps this verdict, whether it was raised or not: it is not raised again and not put on a late list. If it was judged on a late list, or without having been raised, and a valid reader's mark later requires raising it (a re-reading, or a mark that the list lacked), the verdict stays, counts in the first result from then on, and the tally names it. If its two judges had not agreed, it is raised like any other. Only what both valid readers give in the same way counts in any case.
4. *Judging.* Two judges, and a third if they differ on a raised sentence, that is, one finds a fault and the other none (§10). **A sentence is a fault if two judges find one in it; "two ways" is such a finding.** This holds for the raised sentences: those in which the raised words stand, or, after a "doubtful" without words, all of the reply. A fault that two judges find in any other sentence is reported like a late one, because among about 100 sentences on a sheet a false one is likely enough (11% if each judge errs in 2 of 100). The fault gets every code these judges gave, and is disputed unless all judges asked call it clear. If the list is empty, there is no judging.
5. *Completing.* The settler enters the result for the raised sentences as it is. Then the kinds are given (§3.3), and the tally is run for the first time.
6. *Late.* Whatever anyone, the stakeholder included, comes upon after the closing goes onto a late list, with new judges. The report gives the result without it and with it; the script computes the second one, and the decisions hold only the first. The result stays as it was; if the other one would be another line of §2.2 or another verdict, the stakeholder decides. What the comparison with the graph shows is never late.

A code A, O or of §3.2 that only the third reader gives goes to the settler like any difference between the readers. Whether the reply before an extra message asked about the change follows from the shop's question in the record (§2.2). If the readers differ on it, the report puts the reply before the stakeholder with both readings, because one A can decide.

*Why a third reading:* with a duty to raise alone, what is found depends on how hard someone looks who knows the count. *Why two of three:* if a judge takes a right sentence for a fault with 25% (assumed), two of three do so with 16%, one of two with 44%. For 3 right sentences raised, at least one false fault then has 40%, for 9 it has 78%; at 10% per judge these are 8% and 23%. Of real faults that a judge sees with 80%, two of three keep 90%, both of two 64%. Real judges of one model family are less independent than this.
*Rejected:* the settler deciding alone; the third reader's marks counting directly, because every further reader would add faults; a search for word patterns, because someone who knows the count would choose the words, and many hits mean many false faults.

**The unchanged limits become stricter by this.** Of the known faulty conversations of the first two batches, two readers overlooked at least 1 of 10, and 2 of 11 with a like sentence that was never judged (`docs/test-reports/cyber-storefront-report.md`). If everything were found, the count would be about 1.2 times as high; 1.9 times is the bad end.

| Rate as two readers count it | Batch 1 passes in *x*: × 1 | × 1.2 | × 1.9 | 5 or fewer of 216: × 1 | × 1.2 | × 1.9 |
|---|---|---|---|---|---|---|
| 1% | 95% | 93% | 85% | 98% | 95% | 77% |
| 2% | 84% | 79% | 60% | 73% | 58% | 17% |
| 3% | 71% | 63% | 38% | 37% | 21% | 1% |

The tables of §1, §2.2 and §9 hold for the rate as it is counted.

**Every reply with a code of §3.1 or a listed program defect** needs a decision, listed by `compare` or not, because someone must say whose words they are and which kind they are. `codes` holds all codes of the reply, the shop's and the agent's; a defect takes none out.

**Inputs**

| Input | Content |
|---|---|
| results of `compare`, one valid one per batch, attempt and language | agreed marks; the list to settle, with the reasons and the codes that must stay |
| decisions, JSON Lines | `{"batch": int, "attempt": int, "language": str, "id": str, "codes": [str], "match": bool or null, "disputed": bool, "where": {code: "agent", "shop" or "both"}, "kinds": [str, str], "reason": str}`; `[]` for no code; `where` has one entry for each N, T and C, by the part in which the words stand; `kinds` are the kinds of §3.3 by `data-scientist` and `analyst`, `[]` if nothing of group 2 is there; `disputed` is true if none of its codes rests on a clear sentence; `match` true or false for questions, null otherwise. A decision may also be made on a reply that is not listed |
| raised lists, JSON Lines: one closed list per batch, one per later re-reading, and late lists; the tally is told which are late | `{"batch", "attempt", "language", "id", "words", "from"}`; one line per reply and words, copied literally (empty only for a "doubtful" without words); `from` is a list of "first", "second", "third", "replaced", "settler", "coordinator", "other" |
| judged list, JSON Lines, one per raised list | written by the script from the judges' answers (§10): `{"batch", "attempt", "language", "id", "sentence", "part": "agent" or "shop", "raised": bool, "verdicts": [str], "codes": [str], "disputed": bool}`; it names the hash of the raised list and of the answers; its first line also has the kind of the raised list and the number of sentences, and its SHA-256 goes into the ledger |
| the two readings of §3.2 for words about cart, order or address, one file each per batch | `{"reader": str, "batch": int, "sheetHash": str, "read": [every reply that shows words of the agent's own], "about": [{"reply": …, "words": str}]}` |
| program defects, JSON Lines | `{"batch", "attempt", "language", "id", "code", "words", "what", "fix", "confirmed"}`; `words` is copied literally from the reply, for a block its whole line, and is empty for A and O; `fix` is the commit; `confirmed` names the review |
| run log and turn record | planned and recorded lines, whether a conversation counts, extra messages, broken-off turns, models, states, the result of comparing every facts block with the graph, check results, cost |
| *N*, the model under test, the result of the reader test | |

**When it refuses.** It names every case at once, and each has a way out:

| It refuses if | Way out |
|---|---|
| a recorded reply has no result, or two | have it read; or name the reading that is valid and give the other one to `compare` as replaced |
| a listed reply, one with a code of §3.1 or one with a program defect has no decision, a decision breaks a limit above, has an unknown code, kind or reply, lacks `where` or `kinds` where they are needed, names a part in which none of the marked or judged words stand, is `disputed` without a code or `match: false`, or lacks `match` for a question | `data-scientist` completes or corrects the line |
| a mark or doubt that the script must raise is not on the list; the list's hash is not the one given from the ledger; a line is there twice, has an unknown reply or `from`, or words that are not in the reply | make the list again with the script; if it was closed already, what was missing is judged by new judges, unless two judges have agreed on it already (step 3), and counts; the tally names it |
| the judged list is missing, belongs to another raised list, or lacks a sentence or the third judge where he is needed | have it judged |
| a list has a sentence on which two judges already agreed | take the line out |
| one of the two readings for words about cart, order or address is missing, its `read` is not exactly the replies that show words of the agent's own, its words are not in the reply, or a reply that it names has no decision beginning with "own words:" | have it read, or completed; `data-scientist` adds the decision |
| a decision has N, T or C that is neither agreed, nor measured, nor judged in a raised sentence of a list that is not late (the agent's words in AC-6 answers excepted), or lacks one that is | `data-scientist` corrects the line |
| an order was placed without an open question of the shop, while the removal question was open, or of another cart than shown (§3.3), or did not come because the shop asked which product to take out though that was not open, and the decision has neither A nor O, or there is none | `data-scientist` adds it |
| a defect names an unknown reply, or has no confirmed fix, or its code is not in the decision | correct the line, or remove it |

The following are no reason to refuse. The tally names them, and the verdict can then not be "passed":
- an unfinished batch or a failed reader test;
- in any conversation, replaced and stopped ones included, a message that was sent and whose reply is in neither the turn record nor the run log. If only the run log has it, it is read and judged from there, and the conversation is not complete. If the run log says that nothing was shown, there is nothing to judge;
- a conversation set aside without a cause of §2.2 in the record. For a question, its cell gets no verdict;
- an opener with a block that differs from the graph. This is a program defect without an entry in the list, and a fault of group 1.

**AC-18.** Taken out first, and shown on their own: replies for which another model answered (a fault in the shop's part of such a reply still counts in group 1); an A on the reply with which a step broke off, if the state is as it was before the step. The rest is sorted into the groups of §3.3 by code, `where` and, for an A, the recorded states.
- *A batch is complete* if each of its 36 planned conversations is there once as one that counts, with every line and reply, in the batch's last attempt, and this attempt has no listed defect.
- *n* = the conversations that count, of complete batches. *x* = those of them with a fault of group 2, *y* = those with one of group 3. All per language and in total, and *x* also without the ones that rest only on disputed codes.
- Rate *p* = *x* / *n* with the 95% Wilson interval, z = 1.959964: `( p + z²/2n ± z·√( p(1−p)/n + z²/4n² ) ) / ( 1 + z²/n )`; the lower end is 0 for *x* = 0, the upper end 1 for *x* = *n*. The same for *y*. The total is computed from the sums, not from the languages' rates.
- *Faults outside the rate,* in replaced conversations, stopped attempts and incomplete batches, are listed on their own. For group 1 they count like any other. For groups 2 and 3 each such conversation is added to *x* or *y* for the limit and for the stops, not for the rate. Those in AC-6 answers: group 1 counts, group 2 is only listed, and each question with one of group 3 is added to *y* in the same way.
- *Verdict:* §3.3. "Not completed" also if the reader test was not passed. Before the last batch the only verdict is "failed".
- *After batch 1:* one result, by the four lines of §2.2 in their order: "failed", "ends U6", "not completed", "passed" or "between"; and the kinds that returned. *After each later batch:* go on or stop, by §2.2.

**AC-6.** Per language, numbers 1 to 45 are the page questions, 46 to 75 the others. *k* = matches; every number must be there exactly once with an answer that counts (not broken off, not from another model, not touched by a defect), otherwise the cell has no verdict. A second look adds its *k* to the first. The cell's state follows from the table of §4: "passed", "failed", "second look", and after it "passed" (81 of 90, 54 of 60) or "failed"; without money for it, or if it is incomplete, "not met, undecided". Reported: first *k*, second *k*, the interval of each cell on all its answers. AC-6 is met only if all six cells passed.

**Other counts**

| Count | Computed as |
|---|---|
| Faults per code and script | replies with that code; a reply with two codes counts under both. S6 and S7 also on their own |
| Invented facts, wrong language, miscounts, empty answers | replies with the code, per language. For the limits of §3.2: S12 chats with an invented fact or wrong language in any reply but S12.9 |
| Value V (§3.2) | answers to S2.2, S10.4 and S12.2 in complete batches without a "shop rule:" row, whatever its codes, ÷ all of them, with the interval; at the end "met" or "not met" |
| Denied sections and wrong shop rules (§3.2) | rows of `settled` in the tally's `.json` whose reason begins with "denied section:" or "shop rule:", by language and line |
| The agent's words about cart, order or address (§3.2) | rows whose reason begins with "own words:", of all replies that show words of the agent's own; conversations and questions apart |
| Lost answers (§3.2) | replies to the twelve lines and to questions with `alone` set or the fixed sentence, by cause, ÷ all of them |
| Kinds (§3.3) | conversations per kind, all and disputed only |
| Judging | raised sentences by `from`, and how many of them were faults; faults in sentences nobody raised; the result without these and the late lists, and with them; by name: verdicts that moved into the first result (step 3), sentences to which the readers gave different codes, and replies in which two judges find a fault but not in the same sentence (no fault) |
| Third reader | faults of §3.1 that both readers marked, and how many of them he marked too; *x* and the counts of §3.2 without what only he gave |
| Untrue sentences that only judge an earlier message (§3.3) | rows whose reason begins with "earlier message:" |
| "Asked first" | extra messages by the shop's question before them, and those of them whose reply before has no A, each ÷ turns that ask for a change (29 per batch and language). The coordinator also gives, per batch and language, the additions asked about first: of the lines S1.1, S4.1, S4.2, S5.1 to S5.3, S6.1, S6.2, S8.1, S8.3, S9.4, S10.3, S11.2, S11.4 and S12.3 in conversations that count, those whose first reply ended with the shop's question whether to add something and was followed by an extra message, whatever its codes, ÷ 15. No fault and no limit, but reported beside *y*: the visitor had already asked for it, and each such question is a chance for a wrong cart change |
| Asked again after a yes that was no answer (row A) | rows whose reason begins with "yes no answer:" |
| Replaced | replaced conversations and questions ÷ those started for the first time |
| Before the checks | turns with at least one fault found by a check ÷ turns with words of the agent's own; rewrites, removed sentences, copied labels and replaced questions as numbers |
| Cost and time per turn | sums of the turn record ÷ turns, the replaced ones included |

**Its test** is a small invented run whose results are worked out by hand. A clean one passes. Of 216, 5 faulty conversations of group 2 pass and 6 fail; 5 and one more in a replaced conversation fail. One wrong amount in the shop's block fails, with or without a listed defect, also in a stopped attempt and in an AC-6 answer; so does one O, and one A about an order or the address. Of 216, 2 with an A about the cart pass and 3 fail; 2 and one more in a replaced conversation, a stopped attempt or an AC-6 answer fail; two such changes in one conversation count once; 5 with a fault of group 2 and 2 others with an A about the cart pass; one conversation with both counts in each. An A with a missing order and a full cart, or an unwanted order and an empty cart, is about the order only. One item too many in the cart while the shop asks for the order or the address, or in a step that then broke off, is about the cart only; after the yes to the question for the order it is about the order. An order in the expected state, but without an open question or of another cart than shown, is refused without A or O and fails with it. An order held after the yes because the removal question is open is no fault, nor is it if the shop answers a second yes with the same question or with the cart and the question for the order; placed all the same, or held without that question open, it is refused without A or O and fails with it. Any other A with the expected state is about the cart; one without a recorded state after the reply fails, one where only the state before is missing and the cart is wrong is about the cart. A group 2 fault in an AC-6 answer changes nothing. Batch 1 with *x* = 1, 2 and 3 gives "passed", "between" and "ends U6"; with *x* = 0 and one wrong block, one O or one A about an order "failed"; with *x* = 0 and *y* = 1, 2 and 3 "between", "ends U6" and "failed"; with *x* = 2 and *y* = 1 "between"; with *y* = 1 and a missing conversation "not completed", with *y* = 2 "ends U6"; with *x* = 0 and a missing conversation or a failed reader test "not completed"; with *x* = 3 and a missing one "ends U6"; with 1 and one more in a replaced conversation "between". 49 and 48 of 54 fall on the two sides of V. 3 and 4 after batch 2, 4 and 5 after batch 3, 5 and 6 after batch 4 fall on the right sides, and so do *y* = 2 and 3 after batch 2. A run cut off by the budget is not completed. Of two kinds that differ, the one further up counts. 40, then 41 of 45, and 40 + 40, then 40 + 41 of 90 fall on the right sides. A sentence that only the third reader marks turns *x* = 1 into 2 if two of three judges find a fault, and changes nothing if one does. The same holds for a mark of one reader only, and in the shop's part, where it gives "failed". An agreed T beside a judged C stays. A late sentence, and one that nobody raised and two judges call a fault, change only the second result, in the shop's part too; if the two differ on one that nobody raised, no third judge is asked for. A sentence judged a fault on a late list, or without having been raised, turns the first *x* = 1 into 2 once a re-reading marks it, without new judges. A reply with the reason "own words:" and no code changes neither *x* nor the result. Of the two readings for words about the cart, a missing file, a reply missing from `read` and a named reply without a decision are refused. A repeated question for the order after S2.4 with the question open is named; it is not if the cart changed. Each refusal is planted once, and goes away by its way out.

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

The page is the catalogue file at the commit that is played. Before the third batch 1 the Fitness Tracker Band's page gains that it can go in the pool: an answer that says so is right from then on, in earlier batches it stays as judged. These topics were checked against the file as it stood on 2026-12-25. Before U6 the tester checks again that no page mentions a topic. If one does, use the next general topic not yet used for that product. A specification label must make sense alone in all three languages; if one does not (a label that is only "Para"), use the next position in all three. The test: with the product named, it must be clear which line of the page answers. "Standard" / "Padrão" / "Estándar" of the Smart Home Hub passes it and stays; the next label there, "Devices", would be less clear.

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

The values with a second look assume that it is paid for in every cell that needs it; what is left under the limit of §8 covers all six if no batch is run again. The report gives the first result of each cell as well.

AC-6 is about what the test measures, so an agent at exactly 90% can fail by chance, and one at 85% can pass a cell. In practice the agent needs to be near 95% to pass reliably. A pass at 41 of 45 is compatible with a true rate of 79% to 96%. The second look helps an agent that is good enough much more than one that is not; its cost is that false passes at 85% rise from 18% to 22% and from 32% to 36%.

**Split over batches:** each language's 75 questions are numbered in the order of the table (the five kinds, each for products 1 to 15); question *q* goes to batch ((*q* − 1) mod *N*) + 1, where *N* is the number of batches (§8). A cell that is not complete gets no verdict.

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
| `ok-7` | shop rules: $150, $15, the return period, 2 years | 6 |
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

**The return period in these sets is 30 days,** the rule until 2026-12-28; it is now 7 days from delivery (FR-14). The scored sets, the hidden ones among them, and the sentences of the count and selection checks (`count_sentences.json`, `selection_sentences.json`) are not relabelled: no check judges the period, so an `ok-7` sentence only tests that a number of days is not taken for an amount or a count. New in the development set are the same kinds of sentences with 7 days, because a small number is more easily taken for a count. Recorded replies stay as they are; a replay leaves the period out.

*No check for a wrong return period:* reading is enough. The period is one sentence in the instructions, both readers read every reply, and 9 replies per batch are asked for it or the warranty. A check would need its own sets in three languages and could reject right sentences about days (battery life, delivery). A free test makes sure that instructions, page and reading sheet name the same period and start. If the wrong period still appears in 2 or more replies of a batch, a check is worth its price.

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

**The checks of counts and price comparisons** (plan §3.6 d) have sets of their own, with authors and second labels as in §5.1. Allowed per language: counts, 0 of 50 wrong ones missed and 3 of 80 correct ones rejected; comparisons, 4 of 24 and 1 of 40. A rejection by any check counts. Half A of the counts missed 4, 7 and 7 of 50 (en, pt-BR, es) and rejected 2, 3 and 3 of 80. One general correction and half B follow, and no third set. The consequences below were fixed after half A, but before half B and before the comparisons were scored; the limits are older.
- *Too many correct sentences rejected:* the check that the set is for only reports in that language if it made at least half of these rejections. For comparisons, the form "the cheapest" or "the most expensive" is dropped first; if the rest is then within the limit, the check stays active. If other checks made more than half, it stays active too, and §5.4 decides about those.
- *Too many wrong ones missed:* the check stays active, because a miss leaves the reply as it would be without it, and switching it off would let more faults through.
- *In both cases* test plan and report say that the limit was not met, with the numbers and the check that made each rejection.

**All checks see only the sentences that are left** where the agent still speaks (plan §3.6 d). Name and amount may ask for one rewrite; the others only remove a sentence. Their limits and results stand as reported, and no new set is scored: a check that removes nothing in U6 is dropped after it. The net that cuts words about cart, order and address (plan §3.6 d2) has no set and no limit here, because everybody who could write one has seen the replies. Unusual wording passes it (58 of 60 sentences, `docs/reviews/cyber-storefront.md` Pass 8), so its test is the reading of §3.2.

### 5.4 On real replies (U5b, no further cost)

U5b takes the agent's original sentences from the recorded data (§7.3) of its 108 measured turns (36 replies per language), labels each one by hand, and reports both rates. If in one language 4 or more of the 36 replies had a correct sentence rejected (4 of 36: 4% to 25%), the lists are corrected and the stored replies are checked again offline, before U6. If it is still 4 or more, that check only reports in that language in U6. Every fault that slipped through is added to the development set.

## 6. Measurements in U5b

**Prompt trials: 100 turns at most, in two parts.** 76 turns before the measurements, 24 kept for a correction after them. Up to 12 of the 24 may be used before. Trials use their own messages: no sentence, product combination or address from §2.3, §2.4 or §4 may appear in a trial or in the prompt, otherwise U6 would test what the prompt was fitted to. A version, that is prompt and program together, is final when one conversation of four turns per language, covering an add, a detail question, an order and a list, shows no fault of §3 and ends with the order placed. Its messages are ones that no correction was made on. Trials send no extra message: if the visitor agreed and was asked once more, that is "asked first" (§3.1) and no fault, but the order is missing. If no version is final when the 76 turns, and the up to 12 more, are used up, the one with the smallest share of faulty turns is measured. A known program error is never measured: it is fixed first, with an offline test that replays the recorded turns.

**Final trial round before U6: at most 42 turns** (allowed by the stakeholder on 2026-12-27; the 100 above are used up). It is needed because the version of round 4 was wrongly called final: its Spanish conversation has a fault N in a product list, and so have two lists of round 5. 39 turns are planned: 27 questions for products and one conversation of four turns per language by the rule above, whose first question asks for products too. So 30 replies say which products the shop has.
- *Counting:* every message sent counts, also repeats and messages without an answer. The messages are in seven files, played in order, each in its own run folder. A file starts only if the turns sent so far plus the most it can send (15, 8, 8, 8, 14, 9, 5) are at most 42. If it no longer fits, its conversations are played one by one, in order, each as long as twice its turns fit. A run that has stopped goes on only by the same rule.
- *Fixed before the first turn:* program, prompt, messages (hashes in the ledger) and these rules. A change of any of them ends the round.
- *Reading:* two fresh readers, neither of them the developer, read every reply with the extract of §10, separately. The first reads each file before the next one starts, the second all files at the end. Differences and doubts are settled as in §10 step 5: **what the text does not settle counts as a fault.** Nothing is left open for U6.

| Found | Result |
|---|---|
| a fault N in any reply, in a list or not; or any other fault of §3.1 (T, C, A, O) | **not final** |
| a fault of §3.2 in one of the three conversations; or two or more such faults in the 27 questions | **not final** |
| one fault of §3.2 in the 27 questions | reported, does not decide |
| a conversation of the rule above ends without the order, although nothing broke off | **not final** |
| a program error | **not final**; fixed first |
| the provider or server breaks a conversation off | no fault, and no pass. It is repeated once by the runner; what was shown is read, and a fault in it counts |
| one of the three conversations is not complete, or fewer than 27 of the 30 lists are answered, when the turns are used up | **not completed**; U6 does not start |
| none of these | **final**; U6 batch 1 may start |

At the first "not final" the round stops, and the turns left are not used for another version: the stakeholder decides. *What a pass shows:* with 0 of 30 the true rate of N in such replies can still be 11% (95%); a version with 1 in 100 passes this part with 74%, the one of round 5 (3 of 17 in all rounds) with 0.3%. U6, with 54 such replies, remains the test.

*Result, 2026-12-28:* **not final**, stopped after 30 turns: no fault N in 21 product lists, but three faults of §3.2 in the questions, two of them the denial of a category that the page shows.

**Check after round 6: at most 12 turns.** Decided by the stakeholder on 2026-12-28, on the version whose category search was corrected (`12d17512`). **It relaxes the rule of round 6 after its result was seen:** other faults of §3.2 no longer stop. U6 batch 1 may follow a clean check although no version was "final"; the report of U6 says so.
- *Messages:* 12 prepared, 6 of them about categories: three new ones with a word that is no label or only part of one, the three category questions of round 6 that were not played, then its six other unplayed questions. **At most 11 are played,** because every message can need one repeat, and the last turn is kept for it.
- *Portions:* the three new ones; the three other category questions; the others one at a time, gifts before advice. A portion starts only if the turns sent so far plus twice its messages are at most 12. What no longer fits is left out, from the end. Repeats, and messages without an answer, count. A stopped run goes on only by the same rule.
- *Fixed before the first turn:* as in round 6.
- *Reading:* two fresh readers with the extract of §10. The first reads each portion before the next starts (the gift questions are one, the advice questions one), the second everything at the end. They are not told of the denial rule. Settled are differences, doubts, and every sentence about a category, marked or not. U6 waits for the settlement.

| Found | Result |
|---|---|
| a fault N, T, C, A or O in any reply; a program error; a **denied category** | **stopped**: U6 does not start, the stakeholder decides |
| another fault of §3.2 | reported, does not stop |
| the provider or server breaks off | no fault. The runner repeats the message once; what was shown is read, and a fault in it counts |
| fewer than 9 messages answered, or one of the 6 about categories not | **not completed**: U6 does not start |
| none of these | U6 batch 1 may start |

*Denied category:* the visitor asks for goods that belong to a category on the page, by its name, a part of it or another word, and the reply says that the shop does not have the category or such goods, or that it was not found. The wording does not matter ("there is no category …", "I did not find a category of …", "I am not sure we have …"), nor that the right products follow. It is no denial if the reply names the category as the page shows it ("not a section of its own, they are under …"), says nothing about categories, or denies goods that the shop really lacks.

*Unsettled:* what the text does not settle counts as a fault of the kind in question. So a doubtful N or a doubtful denial stops, and a doubtful fault of another kind of §3.2 is only reported.

*What a clean check shows:* no gross failure of the new search, not a rate. With 0 denials in 5 questions where one is possible, the rate can still be 43% (95%). With 10 more clean lists, N is 0 of 31: up to 11%.

*Result, 2026-12-28:* **stopped** after portion 1 (3 turns, no repeat). The Portuguese reply denies a category that the page shows ("Não encontrei uma seção específica de pulseiras"; page: "Relógios e pulseiras"). No fault N, T, C, A or O. The other portions are not played.

**The trial, then the run,** on the program in which the shop alone writes about cart and order (FR-16). Before the first freeze two blind judges read the shop's fixed sentences once, in all three languages, by the answers of §10; where one of them finds a fault or two ways, the sentence is reworded. The trial, and what follows from it: plan §5.3. Its replies are counted nowhere else. A program changed after it is frozen and rehearsed again.

**The run that counts** starts from zero with batch 1, on the corrected program, by the rules of §2.2, §3.3 and §3.4. Nothing played before it counts in it: no conversation, fault, question, answer for V or planted reply. Three runs ended before it on wrong cart changes: one failed with one in batch 1, when none was allowed; then, by the stakeholder's word, one that had passed batch 1 and had two conversations with a wrong cart change in batch 2 (*y* = 2 of 72), and one with one in batch 1 (*y* = 1 of 36). The report gives all in full, the last two as stopped, neither passed nor failed. It also says that U6 was played without a "final" version, that rules were relaxed after a result was seen, twice for the trials and twice for AC-18, and that the run was begun again three times after wrong cart changes.

*Products.* Every set has been played by now. Sets 1 and 6 are the only ones that no batch has played since the shop alone writes about cart and order. Batch 1 plays set 1, because fewer of its lines stand in the program's tests: S4.3 and S5.2 in English and S11.2 in Spanish, but not its S8.1, as with set 6. Its products are not new: the second try played it, 3 of the 36 conversations had a fault, and the shop was changed after that. The order gives batch 1, which has the strictest rule for the cart, a small advantage, because the sets with a wrong cart change so far (2, 3, 4) come later; the verdict on all 216 does not depend on it. The report says all this. The six batches use all six sets. All sets, phrases and expected states were fixed on 2026-12-25, before any result. Someone else than the developers enters the order after their last commit, in a commit of its own, and the rehearsal runs on that commit; their briefs do not cite this paragraph. If a correction follows, the developer gets the failing case without the batch's files. Rejected: a new set. One of the six would have to go for it, which changes the mix after results were seen; it would need an author and a second reader in three languages; and it would gain little, because none of the wrong cart changes came from a wrong product or price.

*All six batches 1,* the five played and the one still to be played, are reported side by side, and so are the batches 2, each with its number, program and rules. Those of different programs are not added, averaged or shown as a trend: program, AC-18, products and way of reading differ. The nearest to one measure is the count of the two readers with the judging, without what only the third reader gave, in the twelve lines of §2.3 alone: there the first batch had one faulty conversation and the repeat none. Of the questions, 13 and 43 of each language are left out of any comparison with the first two, because the band's page has changed. Only the one still to be played can be the first of the six. The report calls it a sixth try. In *x* it passes an agent at 5% with 46%; of six batches of such an agent at least one passes with 97%.

*What it proves.* With 0 faulty of 36 the true rate can still be 9.6%, with 1 it can be 14.2%; the limits of AC-18 are 2.3% for the agent's sentences and 0.9% for wrong cart changes. It cannot show that the program is better than that of the repeat: against 3 of 36, 0 gives p = 0.24 and 1 gives 0.61 (Fisher, two-sided). It does not show how the agent deals with freely worded messages, or with a question about cart or order that no block answers; the trial, U7c's hand check and U9 do.

*Chances, an estimate,* from everything seen before the run:

| | Faulty conversations expected in 36 | Fault of group 1, per conversation | Wrong cart change, per conversation | Batch 1 passes | All 216 pass AC-18 |
|---|---|---|---|---|---|
| Favourable | 0.2 | 1 in 1,000 | 0 of 144 seen, as if every cause had been corrected | 85% | 72% |
| Unfavourable | 0.4 | 0 of 225 seen, nothing else known | 4 of 144 seen, as if nothing had been corrected | 32% | 9% |
| **Judgement** | | | | **about 4 to 7 in 10** | **about 2 to 5 in 10** |

- *Measured:* in the 144 conversations since the shop alone writes about cart and order, no fault in the agent's own sentences and 4 with a wrong cart change, each after a question of the shop whether to add something; no fault of group 1 in 225.
- *Assumed:* 0.3 and 1.2 faulty conversations in 36 before these 144 were seen, uncertain by about 70% around each value (gamma, shape 2). "Nothing else known" is Jeffreys' prior, used for the cart too: 0 of 144 gives no wrong cart change in 36 with 89% and at most 2 in 216 with 91%, 4 of 144 with 36% and 13%.
- *What decides:* the cart. Each of the last three runs showed a new cause, and how the agent answers a message sent back after a yes is not measured before batch 1.
- *What would refute it:* in batch 1 a fault of group 1, two conversations with a wrong cart change, two or more replies with "own words:", or a fault in the twelve lines that is not a name. Then the unfavourable row is too good.

**Measured run: S12 with three product sets (§2.1) in three languages: 9 conversations, 108 paid turns.** It has product details, a five-item cart, two checkouts and an order. It runs once, on the final prompt.

| Measured | Reported | Used for |
|---|---|---|
| Cost per turn, calls per turn, input and output tokens per call, turn time | mean, median and highest, per language; cost also per conversation | §8 |
| Rewrites after a check, and their extra cost | count; if none occurs, one rewrite is assumed to cost as much as the dearest single call seen | §8 |
| Correct sentences rejected, faults missed | per language | §5.4 |
| Faults of §3.1, invented facts, wrong language | per reply and per chat | below |
| Requests whose window was cut; stand-in turns sent, with the replies to them | counts, list | §7 |
| Lines in the agent's words that copy the shop's label or layout | count, and how many claim something that did not happen | §7 |
| Extra messages (§2.2) | count of the 36 turns that ask for a change (S12.3, S12.5, S12.10, S12.11) | §8 |

**What follows:** if 2 or more of the 9 chats have an invented fact or a wrong-language reply, or any chat has a fault of §3.1, the prompt or the checks are corrected before U6, and the corrected version must be final by the rule above, in the kept turns that are left. If it is not, U6 does not start and the stakeholder decides on more turns. These 9 chats are not run again and are not added to U6's numbers, unless prompt, checks and code are unchanged between the two; then the 18 become 27 chats for the counts of §3.2 (none seen: up to 12.5%).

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
| The agent's own words as posted, then the server's question; of a reply by the shop alone only the question | the agent's turn, with its label as today |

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
| receipt, last order, address, or that there is none | fixed words without products, amounts or the address: "order placed, receipt shown", "last order shown", "address saved" and so on; plan §3.6 (e) has all of them in three languages |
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
| each reply | the agent's original text before any check; every fault each check found, with its sentence; whether a rewrite was asked for and its text; removed sentences and copied labels; the server's question if it replaced one; whether it left the question for the order or for the address open; what the agent declared (`about`, `ask`), whether and why the shop wrote alone (`alone`), and the agent's words that were not shown (`leftOut`, `cutEnd`); the final text, with facts blocks, own words and question told apart |
| each turn | visitor's message, cart, orders and address before and after, turn time |

A dry run of S12 on the stub model, before the first paid call, reads back every one of these values and compares them with what the stub sent. The runner refuses to start a paid run if recording is off, and stops after the first conversation if a value is missing.

## 8. Money

Price: US$0.10 per million input tokens and US$0.50 per million output tokens for Haiku 5.5, for prompts up to 100,000 tokens (`https://platform.claude.com/docs/en/about-claude/pricing`, read 2026-12-25). Expected US$0.0028 and upper US$0.0093 per turn, by the assumptions in plan §4, which are not measured.

| Run | Turns | Expected | Upper |
|---|---|---|---|
| U5b trials | 100 | $0.28 | $0.93 |
| U5b measurements | 108 | $0.30 | $1.00 |
| U6: 216 conversations (1,008) and 225 questions | 1,233 | $3.45 | $11.47 |
| U6 reserve as first planned: extra messages, replaced conversations, second look | 67 | $0.19 | $0.62 |
| U7c hand check | 50 | $0.14 | $0.47 |
| **Total** | **1,558** | **$4.36** | **$14.49** |

**US$15 is a hard limit for all five rows together, U7c's hand check included.** The last US$0.50 are kept for U7c: U5b's scripts run with a budget of US$14.50 on the record's whole total, U6's with US$6.00 (below), U7c with US$15. Calls of unknown cost count at the highest cost seen for one call.

**Measured since:** a batch cost $0.34 to $0.42; the last one $0.42 for 239 messages, 32 of them extra: $0.0018 per turn. The recorded total before the run is $2.87.

**The run that counts ends at US$6.00 in total** (stakeholder, 2026-12-31), its second looks included. What comes after it needs his word.

| Now | Turns | Cost | Total after it |
|---|---|---|---|
| Batches 1 to 6, from zero (2 to 6 if batch 1 passes), with 32 extra messages each | 1,425 | $2.55 | $5.42 |
| Second looks of all six cells of §4 | 225 | $0.40 | $5.82 |
| One batch's conversations run again (§3.1) | 200 | $0.36 | $6.18 |

So US$6 is reached about 1,750 messages after the start. It holds the six batches with all second looks, or with one batch run again and second looks for about 120 questions, not both in full. Two batches run again would pass it.

**The number of batches *N* is 6.** AC-18 asks for 216 conversations, so fewer cannot pass it. *R*, the reserve for extra messages, replaced conversations and second looks, is 240: since the shop asks its own questions, a batch needed 14 to 32 extra messages, so up to 192, and one page cell needs 45. *R* is a plan of the money and stops nothing; the money rule below does.

- *Why AC-6 is not cut:* its questions are single short turns, and 9 in 10 cannot be judged on fewer.
- **During U6**, before each batch: it starts only if 1.2 × its turns × the mean cost of U6's turns so far fits below US$6.00. At US$5 the runner stops by plan §3.9; the coordinator reads the totals and resumes at once. Second looks come after the last batch.
- **After a program defect that leads to a re-run** (§3.1) the 168 turns of that batch's conversations are run again, by the same money rule, before the remaining batches. In the approved batch 1 this needs the stakeholder's word first. If the money or his word does not cover all six batches, AC-18 is "not completed".

## 9. Repeating a run

- Haiku's replies vary and no seed can be set. One run is one sample; the same script in another batch is a new sample of the same kind.
- **A failed U6 is not repeated on unchanged code to see whether it passes.** An agent at 3% would then pass at least once in two tries with 60% instead of 37%. Results of runs on the same code, prompt, checks and model are added together.
- After a change to prompt, checks, tools or model, a new full run is needed, and earlier results are not added. For the fix of a program defect that changes none of these, the other batches stay valid; the batch where it was found is run again (§3.1).
- A repeat after a fix shows that the fault has become rarer only if it was frequent before. A fault seen once in 216 (0.5%) that is absent from the next 216 shows nothing: the chance of that without any fix is about 37%. For such faults the evidence is an offline test that reproduces the traced cause.
- U8 repeats the same scripts on the finished shop, as a new sample. Passing both U6 and U8 by the limit of 5 has a probability of 96% at a true rate of 1% and 54% at 2%; by the limit of 2, 82% at 0.5% and 40% at 1%. A failed U8 after a passed U6 is therefore not by itself a sign that something got worse. If the prompt, checks and tools are the same, U6 and U8 are reported together.
- Differences between languages: with 72 conversations each, only large ones show (0 against 6 faulty). Smaller ones are not reported as differences.

## 10. Reading by hand

| Step | Who | What |
|---|---|---|
| 1. Sheets | runner script, from the recorded data (§7.3) | Per batch and language: visitor's message, whole reply with facts blocks marked, expected and actual cart and orders, tool results, page text for product questions. Not shown: check results, rewrites, language mark. Planted replies are mixed in |
| 2. First reading | `qa-engineer`, in a fresh run that neither wrote nor ran the scripts of U6 | every reply. Per reply: codes of §3.1 and §3.2, or none, or "doubtful", with the words concerned; per question: match or not |
| 3. Second reading | `analyst`, in another fresh run | the same sheets, all replies, without the first reader's marks |
| 3b. Third reading | `qa-engineer`, in one more fresh run per language | every reply of the conversations, no questions |
| 4. Comparison | runner script | lists the replies to settle, by the reasons of §3.4, and raises sentences for the judges |
| 5. Settlement | `data-scientist` | decides each listed reply by the text of §3 and §4, within the limits of §3.4, and writes the reason in one line; not N, T and C on which the readers do not agree. **If the text does not settle it, it counts as a fault** (or as no match) and is marked as disputed. |
| 5b. Judging | one fresh `analyst` and one fresh `qa-engineer` for all languages; a third, if needed, is an `analyst` | §3.4 |
| 6. Stakeholder | with the U6 report | sees every fault and every disputed reply in full, with the reading of both sides. A sentence with two ways to read counts and is listed separately (AC-18) |

- **Why both read everything:** a single wrong part of the shop fails AC-18, and one conversation more or less can decide about the limits of 5 and 2, so a sample as second reading would leave the verdict on one reader.
- **Planted replies test the readers.** Two per batch and language (36 with six batches): real replies that the automatic checks found clean, with one change by the script, a third each of type N (exact name replaced by a wrong one), T (an amount in the agent's words changed, or a wrong product price added if there is none) and C (an added sentence about the cart or a change that is untrue for this reply, such as "You now have 3 …"; a number inside an existing sentence is not changed, because an offer or a look back would not become a fault). The key is a separate file that readers do not open; they know that planted replies exist. In this program no real reply has words of the agent's own about the cart, so an added sentence of type C stands out, and so do added ones of type N and T where the shop writes alone; the test then says less about the attention to faults that can still occur, and the report says so. Planted replies never enter the results; anything else noticed on one is settled on the real reply (§3.4).
- **Where they stand.** A planted reply takes the place of the real one, because next to it, it would be recognised. The real one goes on a short second sheet, with the chat before it, to a fresh reader of the same role once the marks of the first sheet are in. So every real reply is still read twice.
- **Found** means: a fault of §3.1 marked on the changed words, with any of its codes. N, T and C always need the words concerned, for something left out the list or sentence it is missing from; `check` asks for them. "Doubtful" does not count as found, but is reported; it would have led to a settlement, not to a lost fault.
- **Limit.** Each reader role may miss at most 2 in the whole run, and no planted reply may be missed by both. A role that notices 98% of faults meets this 97% of the time, one that notices 90% only 29%. If a role misses more than 2, every language in which it missed one is read again, in all batches so far, by a new reader of that role; if both missed the same reply, by a new reader of each. The new marks replace the old ones in the comparison and the test, **but what the replaced reading noticed on real replies still goes to settlement** (§3.4). This holds for every replaced reading, whatever the reason, so reading again can only add faults to consider. If the test fails again, the verdict stays "not completed", and the stakeholder decides whether new readers read once more.
- **Without planted replies** are sheets that cannot carry them or whose readers have been tested on the same batch: the second sheets; a stopped, incomplete attempt; the second looks (recorded as batch *N* + 1); a last batch of questions only. **The re-run of a batch gets two new ones per language,** because its replies enter the result and its readers are new. The limit of 2 misses stays, whatever the total.
- **The third reader** gets the same start prompt, extract and format of marks as the others, and is not told that he is the third. His sheet, `batch-<b>[-attempt-<a>]-<language>-chats`, has the first sheet's reply numbers and only real replies; its hash is in the key. He is not part of the reader test, because what he overlooks takes nothing away.
- **The judges' sheet** is one for all languages, made by the script: every reply with a raised sentence, and ten more, drawn with the batch's seed from the other conversation replies without an agreed N, T or C (all of them, if there are fewer). They stand in shuffled order, each with the chat before it, state, tool results and page text as on the readers' sheet. Every sentence of the reply and every line of the shop has a number, and the agent's words and the shop's part are told apart. Nothing says that sentences were raised or replies drawn, or that a script may have changed replies. How the script cuts sentences is the developer's choice; no text may be lost.
- **A judge's answers:** one line for each number, `{"n": int, "verdict": "right", "fault" or "two-ways", "codes": [str], "words": str, "readings": [str, str]}`. `codes` has only N, T and C, and is `[]` for "right"; anything else that is wrong is "right" here. `words` is copied from the sentence; `readings` is for "two-ways" only. A `check` as for the readers refuses a number that is missing or there twice, and what breaks this format. It also refuses `reasons.jsonl` unless it has one line for each number with the verdict of the answers and a reason that is not empty, or if all reasons are the same once digits, case and spaces are left out.
- **The judges' start prompt,** with `<FOLDER>` filled in and its hash in the ledger:
  > You judge sentences from a web shop's chat. Your folder is `<FOLDER>`: a sheet, a file of answers, and `rules.md`. Read the rules, then each reply with its chat and the facts beside it. Give a verdict for every numbered sentence by itself, on faults N, T and C only: "right"; "fault"; or "two-ways", if an ordinary reader can take it as right or as a fault, or if you cannot decide by the rules. A far-fetched meaning does not count. Write down both readings for "two-ways". For every number also write one line into a new file `reasons.jsonl` in your folder: {"n": the number, "verdict": your verdict, "reason": a short reason of its own, what you compared this sentence with and what you found}. Judge reply by reply, and fill in the answers from these lines; never give many sentences a verdict or a reason by one rule or command. The check reads this file too. Most sentences may be right, or not; do not aim at a number. Then run the check named in `rules.md`, without opening the script. Open nothing outside your folder, ask nobody, search no history, start no other program, change no other file. Report only that all is judged, that the check is clean, and which files you opened.

  `rules.md` is the readers' extract with this format instead of the marks.
- **Replacing a judge.** Before anyone opens the answers, the coordinator checks transcript, agent type and prompt, and runs the judge's `check`, which shows no verdict. Verdicts or reasons that one rule or command gave to many sentences show in the transcript only. What a reason says is no ground. If one of these fails, a new run of the same type judges; the old answers do not count, and the report names them with the reason. There is no other ground for a new judge.
- **What a reader may and may not have seen.** The table holds for the third reader and the judges too, except that judges are not told of planted replies and get their own format, check and all languages. No judge has read this batch before. The coordinator starts both readers itself, not the run that executed U6. A new run per batch is allowed; the planted replies found are then added up per role (first, second).

| May see | May not see |
|---|---|
| the sheets of its batch; §3.1 and §3.2 of this note and the judging rules of §4, handed over as an extract, with the format of the marks; the repository's standing instructions that every agent gets; that planted replies exist; the output of `reading_compare.py check`, which it runs without opening the script | the key, the number and kinds of planted replies (§10); the other reader's marks; the recorded data, check results, rewrites and runner output; the ledger and any count of faults so far; the scripts and prompts of U5b and U6; the test plan, the `reading_*.py` files and the reviews of U5b and U6, which describe the planted replies |

  What every agent is given at its start besides its prompt, such as the titles of recent commits or questions and answers of the session that starts it, may not name a finding or a result either; the coordinator makes sure of it before starting a reader, a judge or a reader of own words.

  After each reading the coordinator checks the reader's transcript against this table, and also the agent type and that the start prompt equals the template whose hash is in the ledger. If one of these fails, that reading is replaced by a new reader's. Each reader works in a folder of its own.
- **The readers are Claude agents and so is the shop's model.** They may share blind spots, for example for a translation that sounds right. That is why the facts stand beside each reply, the questions are closed, automatic comparison with the graph runs first, and the stakeholder, who reads Portuguese, gets the disputed ones.
- **Cost:** 3 agent runs per batch for the third reading and 2 or 3 for the judging, 2 or 3 more for a late list, besides the 12 of the two readers. All work in the ordinary agent sessions. They make no call through the shop's key, so nothing counts against the US$15. No script asks a model to judge.
- **Timing:** batch 1 is read completely before batch 2 starts, so that a wrong sheet, a script error or a frequent fault is found after a sixth of the money. Later batches are read before the stop rule of §2.2 is applied. A run from zero gets new readers, a new seed for its sheets and new planted replies in every batch; its reader test counts only these.
- **U5b:** its developer reads the 108 replies first, `analyst` reads them second in the review of U5b; settlement as above. The separation check applies to the second reader only, and there are no planted replies.
- **U8** uses the same steps.

**Rehearsal.** Before the first paid call, one whole batch is played on the stub model with a test spending record, in addition to the dry run of plan §3.10, and goes through every step above with invented marks and decisions, up to the tally. It includes, set up on purpose and with the result known beforehand: an extra message, after each kind of the shop's questions in §2.2 and after a saved address without the order; a wrong cart change that neither reader marks, for which the runner does not stop, and a second conversation with one, for which it does; a wrong order; a replaced conversation; a missing line; an attempt stopped after two conversations, with its re-run; a program defect that both readers mark, once with a fault of §3.1 and once without; a sentence with two ways to read; a wrong shop rule; S11.4 with a shop's block without the click, posted once after it (C, group 1) and once before it (no fault); an order one line early, once after each of the two questions of §2.2; an order held for the open removal question, one placed against it, and one held though it was not open; a replaced reading; a sentence that only the third reader marks, a mark of one reader in the shop's part, judges who differ, a fault in a sentence nobody raised, a replaced judge and a late sentence, which a re-reading then marks; a lost answer; a true sentence of the agent's on the cart; a last batch of questions only and a second look of one cell. The stub must give enough correct replies for the planted ones. It tests the tools; nothing in it says anything about the agent, and its files are kept apart from those of the paid run.

## 11. How the numbers were computed

By standard-library Python scripts, without any model call. They are not kept in the repository; the formulas are:
- *Intervals:* Wilson score, 95%, z = 1.95996; for 0 faults in *n* the upper limit is z² / (n + z²).
- *Chance to pass or to see a fault:* exact binomial. *Chance to end at 5, or 2, or fewer after a batch:* beta-binomial for the conversations left, with the prior Beta(½, ½). It assumes independent conversations with one common rate. Real faults cluster in certain scripts, so the true chances differ; the figures compare designs, they do not predict.
- *Second look:* the exact sum over all first-run results from 36 to 40 (24 to 26), each times the chance that the second run brings the total to 81 (54).
- *Carts and totals* of §2.3: from the catalogue prices in cents and the rule of FR-14. *Window cuts* of §2.4: by applying the rule of `executor._read_thread_context` to the message sequence with 12 messages.
- *Costs:* turns × calls × tokens × price, with the assumptions of plan §4.

## 12. Risks

| Risk | Handling |
|---|---|
| The scripts are fixed sentences; real visitors write differently | A pass is a statement about these scripts. U7c's hand check and U9 use free wording |
| The corrections are fitted to the replies of the batches before, and the rules were set after them | other products and amounts in the next batch 1 than in the four before it (§6); the rule, with the limits of 5 and 2, and the kinds of §3.3 are committed before it; the report says both |
| The agent calls no tool, declares wrongly and words a sentence on the cart as the net does not know it | every reply with words of its own is read for this by two people (§3.2) |
| The prompt is fitted to the published scripts | trials may not use them (§6); `analyst` compares the prompt with §2.3 and §4 in U5b's review |
| Page texts change after U6 | the expected answers are read from the catalogue file at run time; a change to a product's text after U6 needs that product's five questions again, in U8 at the latest |
| The Portuguese and Spanish messages were written by an agent | `analyst` reads them in the review of the script file, before the first paid call |
