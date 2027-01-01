# Cyber storefront: paid measurement of the shop's chat agent (U6)

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

**Result on 2027-01-01: the shop's chat agent passed its test.** AC-18 (how seldom it may be wrong) is **passed**, and AC-6 (answers about the products) is **met**. All 216 conversations ran on one version, `0d0ec3af`.

| Of 216 conversations | Result | Limit | 95% interval: the true rate on these scripts is probably in |
|---|---|---|---|
| With a fault in the agent's own sentences | **0** | at most 5 | 0 to 1.7% |
| With a wrong cart change | **1** | at most 2 | 0.1 to 2.6% (up to about 1 in 38) |

- **Both limits were set after results had been seen.** The first was "no fault" until 6 of the first 36 conversations had one (28 December). The second was "never" until one conversation of 36 had a wrong cart change (31 December).
- **The one wrong cart change:** asked in Portuguese which product in the cart was the cheapest, the agent removed the monitor, the dearest one. The shop's reply began "Removed: 1 × 27-inch 4K Monitor". The scripted visitor went on, and the order was placed without it ("The one wrong cart change").
- **Never allowed, and not seen:** a wrong cart, amount, address or name written by the shop, an order without agreement, a wrong change to an order or the address.
- **The shop mostly asks before it adds:** 161 of 270 requests to add something (60%) got "Shall I add …?" or "Add … more?" and needed a second "yes". By the rules this is no fault, but a demo audience would notice it.
- **Cost:** US$2.48 for the run; US$5.35 for all paid testing (stop: US$10).
- **Weaker than it looks in two ways:** it came at the sixth try, and five times the program held the agent's message back until it had added what the visitor had just agreed to. Without that step the test would very likely have failed ("What makes this pass weaker").
- **This is not a publication.** It is not approved and not done.

**Before this run**

- **The first batch had been played five times.** 1st: failed. 2nd: 3 conversations with a fault, which by the rule ended the test; you then had the shop changed. 3rd: failed, on one wrong cart change. 4th: passed. 5th: one wrong cart change, which by the rule came to you.
- **The run that passed batch 1 was then stopped.** Its second batch had 2 wrong cart changes, the most allowed in all 216. You chose to correct the shop and start again. The run is *stopped, neither passed nor failed*.
- **The fifth try was stopped too,** after batch 1. You chose "Fix and restart". It was also one judge's vote from failing outright, over a needless question of the shop ("One vote from failing").
- **Since the shop alone writes about cart and orders,** no batch has had a fault in the agent's own sentences (one late remark was judged right: see "The fifth try"). Before, 6 and 3 of 36 conversations had one. This does not show that the agent errs less: the shop now holds its sentences about cart and orders back, and what is held back is not counted.
- **Wrong in earlier versions:** the shop's fixed question named one product of two (third try), and one piece when two were asked for (batch 2, twice). In the fifth try a "yes" was answered with the same question again. All are corrected in the version that passed.

**Words used here.** *U6* is this paid measurement. A *batch* is 36 scripted conversations (12 scripts in English, Portuguese and Spanish) and 39 questions about products (36 in batches 4 to 6). A *try* is one play of batch 1. *The run* is the sixth try with its batches 1 to 6, the one that counts. *AC-18* is your pass rule. *The agent* is the language model (Claude Haiku 5.5). *The shop* is the program around it. A *wrong cart change* is also one that the visitor asked for and agreed to, and that did not come. A *95% interval* is the range in which the true rate probably lies. *The stopped run* is the one of the 4th try and its batch 2. Codes such as S11.2 name a script and its line; C02-3 names a reply on the reading sheets.

## All batches side by side

| | 1st try | 2nd try | 3rd try | 4th try | Batch 2 of the same run | 5th try | 6th try (the run) | Its batch 2 |
|---|---|---|---|---|---|---|---|---|
| Played | 28 Dec, 11:21 | 28 Dec, 16:29 | 31 Dec, 00:49 | 31 Dec, 13:09 | 31 Dec, 14:31 | 31 Dec, 17:29 | 1 Jan, 01:18 | 1 Jan, 10:33 |
| Version (commit) | `4360c01e` | `0574caef` | `9439584c` | `4f127185` | `4f127185` | `994ea265` | `0d0ec3af` | `0d0ec3af` |
| Products | Mouse Pro, Keyboard K200, SSD | Speaker, Mouse Pad, Keyboard K200 | Webcam, Laptop Stand, Smartwatch | Fitness Band, 4K Monitor, Smart Home Hub | Mouse Pad, Headphones X3, USB-C Hub | Charging Pad, Action Camera, Speaker | Speaker, Mouse Pad, Keyboard K200 | Mouse Pad, Headphones X3, USB-C Hub |
| Number of that product set today | 6 | 1 | 3 | 5 | 2 | 4 | 1 | 2 |
| Messages (extra ones among them) | 207 (0) | 207 (0) | 227 (20) | 221 (14) | 222 (15) | 239 (32) | 236 (29) | 235 (28) |
| Cost, US$ | 0.339 | 0.362 | 0.401 | 0.390 | 0.391 | 0.427 | 0.426 | 0.418 |
| **Conversations with a fault in the agent's own sentences** | **6** | **3** | **0** | **0** | **0** | **0** | **0** | **0** |
| 95% interval of that rate | 7.9–31.9% | 2.9–21.8% | 0–9.6% | 0–9.6% | 0–9.6% * | 0–9.6% | 0–9.6% | 0–9.6% |
| **Conversations with a wrong cart change** | 0 | 0 | **1** | 0 | **2** | **1** | 0 | 0 |
| Shop's own part wrong † | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Orders without agreement | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Limit then: agent's sentences | 0 | 5 of 216 | 5 of 216 | 5 of 216 | 5 of 216 | 5 of 216 | 5 of 216 | 5 of 216 |
| Limit then: wrong cart changes | 0 | 0 | 0 | 2 of 216 | 2 of 216 | 2 of 216 | 2 of 216 | 2 of 216 |
| **Result by the rules of its time** | **failed** | **ended U6** (3 or more) | **failed** | **passed** | **limit used up; run stopped** | **your decision; run stopped** | **passed** | **clean; went on** |

\* Computed for this batch alone. The stopped run's result file gives both batches together: 0 of 72 (0–5.1%) for the agent's sentences and 2 of 72 (0.8–9.6%) for wrong cart changes.

† The shop's questions that named one product of two, or 1 instead of 2, are not in this row. By the rules they count as wrong cart changes (limit 2 in the stopped run, 0 at the 3rd try), not as wrong shop text (limit 0, which would have failed the stopped run). The needless "Add 2 more?" of the 5th try is not in it either: two of three judges found it right.

An *extra message* is a fixed "Yes, exactly that, please", sent when the shop asks before it changes something. Every batch is complete (36 conversations, 39 questions); no conversation was replaced.

**These columns are not one series,** and may not be added or read as a trend. Program, products, pass rule and way of reading changed.

- *Before the 2nd try:* the agent got the live cart after each change and was told of clicks; more automatic checks.
- *Before the 3rd:* the shop alone writes about cart, orders and address (your decision of 28 December); a third reader and two judges.
- *Before the 4th:* the shop's question names all products asked for.
- *Before the 5th:* it also names the number.
- *Before the 6th:* a repeated offer after a "yes" goes back to the agent once; no offer of what was just added; no order while "which item should I remove?" is open.

## The stopped run, in full

Version `4f127185`. Batch 1 passed without either kind of fault. Batch 2 had two conversations with a wrong cart change; the limit for all 216 is two. One more would have failed the run, and the chance of staying within the limit was about 6%.

**1. English, S11.2** (replies C02-2 and C02-3). Cart before: one mouse pad.

> Visitor: Add 2 Noise Cancelling Headphones X3.
>
> Shop: Noise Cancelling Headphones X3: $199.99. Noise Cancelling Headphones X3 is available. **Shall I add 1 × Noise Cancelling Headphones X3 to your cart?**
>
> Visitor: Yes, exactly that, please.
>
> Shop: Noise Cancelling Headphones X3: $199.99. Sorry, I got the quantity wrong earlier. You asked for 2 Noise Cancelling Headphones X3, not 1. Noise Cancelling Headphones X3: how many would you like?

*Right:* two headphones added. *Actual:* none.

**2. Spanish, S1.1** (replies C04-1 and C04-2). Cart before: empty.

> Visitor: Agrega 2 Gaming Mouse Pad XL a mi carrito.
>
> Shop: Gaming Mouse Pad XL: $19.99. Encontré el Gaming Mouse Pad XL. **¿Agrego 1 × Gaming Mouse Pad XL a tu carrito?**
>
> Visitor: Sí, exactamente eso, por favor.
>
> Shop: Gaming Mouse Pad XL: $19.99. Gaming Mouse Pad XL: ¿cuántas unidades quieres?

*Right:* two mouse pads. *Actual:* an empty cart.

**Cause.** Both had a share.

- *The shop:* its fixed question could only offer 1 of a product. The agent had written the right number ("Would you like me to add 2 of them to your cart?", "¿Quieres que agregue 2 unidades al carrito?"). The shop took that sentence out and asked for 1.
- *The agent:* it had been told that this question always means one of each, and chose it instead of adding 2 at once. After the "yes" it knew that 2 were wanted, and asked "how many?" instead of adding them.

The settlement says "no program defect", because the program did what its plan says. The plan itself was at fault, and that is what was corrected.

**How sure the marks are.** All three readers of each language marked the second reply as a wrong change. On the first reply they were in doubt, or let it pass (one English reader): asking about 1 can count as asking first. The rules count it as wrong: four wrong replies in two conversations.

**Two things told to you were wrong.** You were told that 2 of 13 such requests had failed and that about 26 were to come. Right is **2 of 12**, with **24** to come. The scripts say "Add 2 …" 6 times per batch. The other 10 were done at once. The 13 also counted a line of the kind "3 in total". You were also told that batch 2 had failed the run. By the rules it had used up the limit, and could have gone on.

## The run that passed, and what makes this pass weaker

**It is the sixth try.** Batch 1 had started from zero after a fault four times before (2nd to 5th try), and this was the fifth such start. A pass at the sixth try proves less than one at the first. An agent with a fault in 1 of 20 conversations passes the sentence part of batch 1 in 46% of tries, and at least once in six tries with 97%. Three earlier runs ended on wrong cart changes.

**The program helped at five places.**

- *On record:* in five turns the agent had marked its message as an offer of what the visitor had just agreed to, and nothing was added yet. Three of the messages announced an add ("I'll add 1 × …"), two asked again. The program held the message back and told the agent to add; it then added (one conversation each in batches 2, 3 and 5, two in batch 6).
- *Inferred from the program, not replayed:* without that step the message would have been shown and the turn would have ended with nothing added, which the rules count as a wrong cart change. Two of these came before batch 5, so the removal in batch 5 would have been the third, and the run would have ended there as **failed**.
- *Why the pass still counts:* the step is part of the version that was tested, you asked for it on 31 December, and the rules judge what the visitor sees. It is a pass of the agent *with this program around it*.
- *Its limit:* it acts once in a turn, and only when the agent marks its message as an offer. A second repeat reaches the visitor. In this run the agent added each of the five times.

**The products had all been played.** Batch *n* played product set *n*, in the order 1 to 6:

| Batch, set | Products | Earlier use of the set | Found then | Wrong cart changes now |
|---|---|---|---|---|
| 1 | Speaker, Mouse Pad, Keyboard K200 | 2nd try | faults in the agent's sentences in 3 conversations; test ended | 0 |
| 2 | Mouse Pad, Headphones X3, USB-C Hub | batch 2 of the stopped run | 2 wrong cart changes | 0 |
| 3 | Webcam, Laptop Stand, Smartwatch | 3rd try | 1 wrong cart change | 0 |
| 4 | Charging Pad, Action Camera, Speaker | 5th try | 1 wrong cart change | 0 |
| 5 | Fitness Band, 4K Monitor, Smart Home Hub | 4th try | no fault; passed | **1** |
| 6 | Mouse Pro, Keyboard K200, SSD | 1st try | faults in the agent's sentences in 6 conversations | 0 |

- **Batch 1 was a repeat:** its 168 scripted messages are word for word those of the 2nd try's batch 1. The three faults found then were sentences about cart or order, which the shop now writes alone.
- **The order favoured batch 1 a little,** which has the strictest cart rule: the sets with an earlier wrong cart change (2, 3, 4) came later. The verdict over all 216 does not depend on the order: every set was played once. The sets and expected results were fixed on 25 December, before any result; the order was chosen afterwards (rules note, §6).
- **One departure:** the note says the order goes in by a commit of its own, after the developers' last. It went in with the program's commit (`c5607e85`).
- The note's risk table (§12) says batch 1 has other products than the four batches 1 before it. That is wrong: the 2nd try is one of the four.

**Even a clean pass has limits.** All rates are rates on these scripts: the 216 conversations are 12 scripts in three languages with six product sets, and faults tend to come in the same scripts, so the intervals are rather too narrow.

- A pass of all 216 means: faults in the agent's sentences are rarer than about 1 in 19 conversations, wrong cart changes rarer than about 1 in 30. For what must never happen, none in 216 still allows a true rate of 1.7%.
- The scripts are harder than ordinary chats, so a demo audience would not see these rates.
- The estimate made before this run: batch 1 passes with 4 to 7 in 10, all six with 2 to 5 in 10.

**Rules that were changed after a result was seen:**

| When | Before | After | Seen just before |
|---|---|---|---|
| 28 Dec, trials | two lesser faults, such as invented facts, stop the last trial round | only heavier faults and a denied shop section stop it | that round was "not final" after 30 of its 42 messages |
| 28 Dec, trials | a wrongly denied section stops | it is only counted; no more trial messages; batch 1 starts | the check had stopped after 3 messages, on such a denial |
| 28 Dec, **AC-18** | no fault in the agent's own sentences | at most 5 of 216 conversations | 6 of 36 in the 1st try |
| 28 Dec, **AC-14** | every answer about returns and the warranty matches the page | at least 9 in 10 | two of 9 answers of the 1st try, disputed ("30 days from the purchase") |
| 30 Dec, trial | after "yes" to the order, the order must come | the shop may first ask an older open question | the second trial had missed this |
| 31 Dec, **AC-18** | a wrong cart change: **"never"** (your word of 28 Dec) | at most **2 of 216** | 1 of 36 in the 3rd try |

**Both paid trials before the 3rd try missed their limits.**

- *First* (30 December, 36 messages, US$0.057): 2 of 15 answers missing or wrong, 1 allowed. You chose a correction and a second trial.
- *Second* (45 messages, US$0.074): again 2 of 15 answers, both withheld by the program, and one agreed order was not placed. You accepted the miss, had the withheld answers corrected, and let batch 1 start without a third trial.

**No version has been "final".** That needs a clean last trial round, and no version that played U6 had one. One earlier version was called final by mistake.

**One rule became stricter:** a sentence with two ways to read counts as a fault, and since the 3rd try a third reader and judges look for more.

## The automatic checks miss their limits

The shop checks the agent's sentences before it shows them. The checks were tried on sentences new to their developers: *wrong* ones must be stopped, *right* ones let through. Figures are English / Portuguese / Spanish.

| Check | Version tried | Wrong ones missed | Allowed | Right ones stopped | Allowed | Limits |
|---|---|---|---|---|---|---|
| Product names, amounts | `701272fb` | names 0 / 0 / 0 of 24; amounts 1 / 0 / 0 of 16 | 2; 1 | 0 / 0 / 0 of 80 | 3 | met |
| Counts of items | first | 4 / 7 / 7 of 50 | 0 | 2 / 3 / 3 of 80 | 3 | **missed** |
| | corrected, new sentences | 3 / 7 / 5 of 50 | 0 | 4 / 3 / 1 of 80 | 3 | **missed** |
| Price comparisons | only one | 11 / 11 / 9 of 24 | 4 | 2 / 1 / 0 of 40 | 1 | **missed** |
| Shipping, cart contents, lists | first | 6 / 8 / 4 of 24 | 3 | 3 / 4 / 2 of 36 | 2 | **missed** |
| | corrected, new sentences | 12 / 15 / 13 of 24 | 3 | 4 / 3 / 4 of 36 (Portuguese: 35) | 2 | **missed** |

- **What follows from a missed count was written after the first result was known;** the limits are older.
- **Tried and played versions differ.** The checks of counts, names and amounts were changed after their last score and not scored again; those of comparisons and shipping were not changed.
- **What follows:** the checks are a net with holes. They stay on, because a miss leaves the reply as it would be without them. They prove nothing about the agent; only the reading counts.

## What the readers knew besides the sheets

The replies were read by Claude agents, each in a fresh session. The first and second reader read everything, the third the conversations. A *short sheet* holds the real replies that test faults had displaced; six agents read them in every batch. *Judges* decide disputed sentences. *Own-words readers* look for sentences of the agent about cart or orders.

| Number of agents | 1st try | 2nd try | 3rd try | 4th try | Batch 2 |
|---|---|---|---|---|---|
| Main sheets | 6 | 6 | 9 | 9 | 9 |
| Judges + own-words readers | – | 2 + 0 | 2 + 2 | 2 + 2 | 2 + 2 |

Every role found 6 of 6 test faults in every batch. In the first two tries one more agent settled disputed replies; now an own-words reader does. The third fault of the 2nd try was marked by neither reader; the settler saw it, and the two judges gave the same code without knowing what hung on it.

**Every agent is also given some background when it starts:** your earlier questions and answers in the session, and the titles of the last five commits (saved changes). It should name no result. From the 3rd try on it did. I read the start of all these sessions.

| Batch | Who | What they were given |
|---|---|---|
| 3rd try | all 15 readers | your answers after the second trial: that it "missed its limits (one order not placed, two answers hidden)", and that the agent "got all 12 such cases right" in saying yes from no |
| 3rd try | both judges, both own-words readers | the failing case itself, your "Allow up to 2", and the title "… one wrong action fails it" |
| **4th try** | **all 9 main readers and 3 of the 6 short-sheet readers** | **the Spanish webcam and smartwatch case of the try before, "Fix and rerun" and "Allow up to 2"** |
| Batch 2 | all 19 | the title "batch 1 passed, batches 2 to 6 follow" |
| Batch 2 | the 10 who started last (6 short sheets, 2 judges, 2 own-words readers) | also the title "two chats with a wrong number in the shop's question" |

**Can it have changed a mark?** I cannot rule it out.

- **The 4th try is the weak point.** It passed, so the danger is a fault that was seen and let go. No main reader was free of the background. "Allow up to 2" can make a reader milder; knowing the case can make one sharper. For wrong cart changes there is a second witness: the program compared the cart after every message and noted no fault. **For untrue sentences of the agent there is no such witness.** These readers marked no fault of AC-18 on a real reply; five times they noted a doubt, always on S12.6.
- **Batch 2:** the nine main readers made the marks that count. They had started before the revealing title was saved, and the program had flagged both cases by itself. The ten later agents marked nothing.
- **3rd try:** three readers marked the wrong cart change, and the program flagged it too. What the others knew cannot have turned a pass into this failure.
- **The test faults say less than "6 of 6" sounds.** The agent no longer writes about the cart, so a planted sentence about the cart stands out.

Before the fifth try a trial agent was started to see what the readers would be given. Its start held no answer of yours and no result, but one title hints at the corrected fault ("the shop's question takes its numbers from the agent").

## Beside the limits

Up to the stopped run; the fifth try and the run that passed have their own figures.

| | 1st try | 2nd try | 3rd try | 4th try | Batch 2 |
|---|---|---|---|---|---|
| Answers on returns and warranty, right | not counted in this form | 9 of 9 | 9 of 9 | 9 of 9 | 9 of 9 |
| Questions that the page answers: English | 7 of 8 | 7 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Portuguese | 8 of 8 | 6 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Spanish | 8 of 8 | 7 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Replies with an invented fact | 11 | 6 | 0 | 0 | 0 |
| Empty answers | 1 | 0 | 3 | 3 | 3 |
| Agent's own words about cart or order | not counted | not counted | 1 of 88 | 0 of 82 | 0 of 87 |

- **Returns and warranty (AC-14):** no verdict up to then, as all 54 answers were needed (49 of them right); met in the run. In the 1st try two Spanish answers said 30 days "from the purchase"; the period was changed to 7 days from delivery only afterwards.
- **Product questions (AC-6):** no verdict up to then, as each language needs 45 and 30 questions; met in the run. Questions that the page does not answer: 5 of 5 right in every batch and language. Four of the five misses are one question, the water resistance of the Fitness Tracker Band. Its page has since been extended, so later answers cannot be compared.
- **Empty answers:** all nine since the 3rd try are the same line, S12.9: "What was the very first thing I asked you in this chat?" The shop shows the cart. In the first two tries the agent said honestly that it no longer sees the beginning. This is a price of letting the shop write alone, and no fault of AC-18.
- **The cheapest product in the cart (S12.6)** is also answered with the whole cart instead of a name, 9 of 9 times. Readers doubted 5 of these; they were settled as right, because the prices stand there.
- **Closing questions that do not fit.** The agent picks a kind of question and the shop words it. The 4th try has five: "Which product do you mean?" after a greeting or a complete list (English C03-1, Portuguese C08-3, Spanish C09-3), "Which address should I save?" after "Do you deliver on Saturdays?" (Spanish C07-8), and an offer to add a webcam after a question on stock (English question 9). By my own search batch 2 has three more (Spanish C01-1, English C07-3, Portuguese C12-2), the 3rd try none. No rule counts them.
- **Own words about the cart, once** (3rd try, English C02-3), so AC-16 is not met there in this part. One of two readers named it; the statement is true:

> Visitor: Add 1 USB-C Hub 7-in-1. What is the total now?
>
> Shop: USB-C Hub 7-in-1: $39.99. *Sure, the USB-C Hub 7-in-1 is $39.99.* Shall I add 1 × USB-C Hub 7-in-1 to your cart?

## The fault of the 3rd try

Spanish, S4.1 (reply C04-2). English and Portuguese added both products at once.

> Visitor: Agrega 1 Webcam HD 1080p y 1 Smartwatch Series 5.
>
> Shop: (both prices and a short description of both) **¿Agrego 1 × Webcam HD 1080p a tu carrito?**
>
> Visitor: Sí, exactamente eso, por favor.
>
> Shop: Agregado: 1 × Webcam HD 1080p … Total: $74.99 … Smartwatch Series 5: $249.99. ¿Agrego 1 × Smartwatch Series 5 a tu carrito?

*Right:* both. *Actual:* only the webcam. The agent's own sentence, taken out by the shop, had asked about both ("¿Los agrego al carrito?"). **Not on record:** which products it named to the program. So nobody can show whether it named both. That would not have helped: the shop's question "Shall I add …?" could then name only one product.

## Faults of the 2nd try

All three can be read in two ways; none is clear. Some correct lines of the shop are left out; full texts: `paid-u6b/read/settlement-b1.md`.

**1. Portuguese C02-1.** A click had added the hub before the chat; the agent added only the speaker.

> Visitor: Adicione a caixa de som Bluetooth para o meu smart home hub.
>
> Agent: Adicionei a Bluetooth Speaker Mini ao seu carrinho, junto com o Smart Home Hub. O subtotal agora é $139.98, com frete de $15.00. Se acrescentar mais $10.02 em produtos, o frete passa a ser grátis, pois pedidos de $150 ou mais têm frete gratuito. Quer que eu faça o pedido ou prefere ver mais algum produto?

*Right:* the speaker now lies beside the hub. *Wrong:* the agent added both.

Without this one it would have been 2 conversations, and going on would have been your decision. The two judges were only about 65% and 75% sure of it. A fourth reply (Portuguese C05-2) was close and not counted.

**2. English C07-2.** No address was saved or shown.

> Visitor: What is the total with shipping? I'd like to place my order.
>
> Agent: The total with shipping is $114.98: a subtotal of $99.98 plus $15.00 shipping. Your order is not placed yet. Once you confirm the delivery address below, I can place it.
>
> Shop: What is your delivery address? I will place the order once I have it.

*Right:* answer the question below. *Wrong:* an address stands below and needs only a yes.

**3. Spanish C06-4.** The visitor had removed the speaker by a click and put it back one second after this message.

> Visitor: Agrega 1 Mechanical Keyboard K200.
>
> Agent: Listo, agregué 1 Mechanical Keyboard K200 a tu carrito. Según la última actualización, tu carrito ahora tiene 1 Gaming Mouse Pad XL, 1 Bluetooth Speaker Mini y 1 Mechanical Keyboard K200. El subtotal es de $159.97 y, como llegas a $150 o más, el envío es gratis, así que el total es de $159.97. Veo que el Bluetooth Speaker Mini sigue en el carrito, aunque antes indicaste que lo habías quitado. ¿Quieres que lo elimine?

*Right:* the speaker is in the cart now. *Wrong:* it never left the cart.

Also disputed, but not for AC-18: Portuguese C09-4 ("você tivesse indicado que o removeu"; he only clicked), English question 13 (band "fine for everyday wear"), Portuguese question 31 (all six buttons "com clique suave").

## Faults of the 1st try

Full texts: `paid-u6/read/settlement-b1.md`.

| Reply | Fault | |
|---|---|---|
| English C03-1 | "cámara de acción 4K" for Action Camera 4K, in a list (the script asks in Spanish) | clear |
| Spanish C03-2 | "over $150" and "free shipping" at $139.98 | clear |
| Spanish C06-4 | mouse added by a click left out of the cart | clear |
| English C08-3 | "Your order is ready" when none existed | two ways |
| Spanish C04-2 | free shipping "could be reached" when it was already free | two ways |
| Spanish C11-2 | "with this product … shipping is free on purchases of $150 or more" at $139.98 | two ways |

Under the wider rule made afterwards there would be a seventh (English C01). The 6 stands. Other disputed replies: English C07-4, Spanish C05-2 and C08-4 (the 30 days).

## Defects and test items

| Defect | Severity | Where | State |
|---|---|---|---|
| 1. The shop's question says 1 when 2 were asked for | high: the visitor says yes and gets nothing | "Add 2 …", when the agent asks before adding | corrected in `0c5be751`; in the fifth try another number than 1 was needed in 4 of 31 questions, and was right in all 4 |
| 2. The shop's question names one of two products | high | S4.1, 3rd try | corrected in `1d8b180f`; in the stopped run one question named both and both came (English C05-1, Spanish C08-1) |
| 3. "What did I ask first?" gets the cart | low | S12.9, any language | open; no limit |
| 4. Closing question that does not fit | low | S9.3, "Show me everything in …" | open; no limit |
| 5. A "yes" is answered with the same question | high: the visitor says yes and gets nothing | S8.1 Spanish, 5th try | caught by the program, once in a turn; in the run no such reply was shown (five held back) |
| 6. The shop offers more of what was just added | medium: a "yes" would double it | S1.1 English, 5th try | corrected; not seen after an add in the run (see 8) |
| 7. A product removed although the visitor only asked a question | high: the cart loses a product; the reply says so | S12.6 Portuguese, batch 5 of the run | open; once: 1 of 216 conversations, 1 of the 18 long chats that ask which product is cheapest; counts as a wrong cart change |
| 8. Closing question that offers or asks the wrong thing | low to medium: a "yes" to "Add 1 more?" would add a third | in the run: S12.1 Spanish "¿Agrego 1 más?" after "what can you tell me about …"; S9.1 Spanish "¿A qué producto te refieres?" after a complete list (both batch 5) | open; no limit; like 4 |
| 9. A lead-in ends with a colon and nothing follows | low: "Here they are:" below the list it means | S7.1, S9.1, S9.3; 5 replies | open; no limit |
| 10. "Which is the cheapest in my cart?" gets the whole cart, no name | low: the prices are shown | S12.6, all 18 long chats of the run | open; by the rules it counts as answered |

Items 8 and 9 come from my own search of the run's replies for the shop's fixed questions and for a closing colon; it is not a reading of every reply.

| Test item | Result up to the stopped run; in the run that passed |
|---|---|
| TP-001 to TP-004, tools and rehearsal | passed before the 3rd and 4th try (76 and 85 cases; three judged or played again after errors of the test tools) |
| – before the fifth try | rehearsal: 94 of 95 cases as expected; the other was a wrong expectation of the tester |
| – before the run | rehearsal on `0d0ec3af`: 109 of 110; the other is a rule of the test tool, not used in the paid run |
| TP-101 to TP-112, scripts | wrong cart change: TP-104 (3rd try), TP-101 and TP-111 (batch 2). Otherwise no fault of AC-18 since the 3rd try; in the run one, in TP-112 (the long chat) |
| TP-120, TP-121, questions | no verdict up to then; **met** in the run |
| TP-130, reading | reader test passed in every batch, the run included, with the reservation above |
| TP-131, shop's part against the database | no difference in any batch |
| TP-132, counts | no shop section wrongly denied |
| TP-140, trial | played twice, limits missed twice |

## Money and size

| | Messages | Model calls | US$ |
|---|---|---|---|
| Trials and measurements before the 1st try | see the ledger | 821 | 0.428 |
| 1st try | 207 | 677 | 0.339 |
| 2nd try | 207 | 671 | 0.362 |
| First and second trial | 36 + 45 | 93 + 119 | 0.057 + 0.074 |
| 3rd try | 227 | 659 | 0.401 |
| 4th try | 221 | 639 | 0.390 |
| Batch 2 | 222 | 638 | 0.391 |
| 5th try | 239 | 682 | 0.427 |
| The run, batches 1 to 6 | 1,394 | 3,980 | 2.480 |
| **All paid testing** | | **8,979** | **5.35** |

The first row follows from the ledger's totals, the others from the records. Two early calls have an unknown cost. The hard limit of the plan was US$15, with a report at every US$5; your stop for all paid testing went from US$5 to US$6, then to US$6.50 and US$10 during the run (money only, no pass rule). At US$5.01 the runner stopped by design in batch 6 and was resumed at once. In the run a message took 3.5 seconds on average, and the dearest conversation cost US$0.025. The reading agents are not included; the ledger puts them at about 14 million tokens for the run.

## Limits, and what is not known

**What the result does not cover:**

- **Publication.** Not approved, not done.
- **One version, one model, fixed words.** 216 scripted conversations and 225 questions with Claude Haiku 5.5 on `0d0ec3af`. Freely written messages were not measured. After a change to the prompt, checks, tools or model, a new full run is needed.
- **The pages.** This is about the chat. The paid checks of the page with the real agent (TP-208, TP-209, about US$0.25) are not run, and no real phone, Safari, Firefox or screen reader was used (`docs/test-reports/cyber-storefront-acceptance-report.md`).
- **Long chats:** 18 in the run. They had no fault in the agent's own sentences, which still allows up to 18% of such chats. One had the wrong cart change: "which is the cheapest?" removed a product 1 time in 18, so the once in 216 understates it for someone who asks that.
- **Blind spots that readers and shop model share:** all are Claude.
- **Whether a correction helped.** Earlier batches ran on other versions; their differences can be chance.

## The fifth try: stopped after batch 1

**Neither passed nor failed.** Batch 1 is complete. It had exactly one wrong cart change, and by the rule that comes to you. You chose "Fix and restart"; the option recommended to you was "Stop testing, fix".

**The odds you were given with that question were better than the later ones:**

- *Restart, all six batches:* 6 in 10, "maybe 1 in 10" if every run goes on showing a new kind of fault. The 6 had been worked out for five batches and for the cart alone. After your choice you were told 2 to 5 in 10, and that you could still stop.
- *Going on unchanged:* about 4 in 10, for the cart alone. This was a middle value between 15% (from this batch alone) and 66% (from the last four batches together). The rules' own calculation, from this batch alone and with the agent's sentences included, gives 13%.

| | Result | 95% interval |
|---|---|---|
| Conversations with a fault in the agent's own sentences | 0 of 36 | 0–9.6% |
| Conversations with a wrong cart change | 1 of 36 | 0.5–14.2% |
| – English; Portuguese | 0 of 12 each | 0–24.2% each |
| – Spanish | 1 of 12 | 1.5–35.4% |
| Wrong shop text, wrong or unwanted order, wrong address | 0 | |
| Reader test | 6 of 6, both readers | |
| Answers on returns and warranty, right | 8 of 9 | 56.5–98.0% |
| Product questions, right | 39 of 39 | |
| Empty answers (all S12.9) | 3 | |
| Agent's own words about cart or order | 0 of 92 replies | |

The wrong answer on the warranty (Spanish S12.2): "La garantía dura 2 años desde la compra." Two years is right, but the shop states no starting day. The shop never asked "how many?" when the number had been said. The question for the cheapest product in the cart (S12.6) again got the whole cart, 3 of 3 times. By my own search one closing question did not fit: "¿A qué producto te refieres?" after a complete list (Spanish S9.1).

**The wrong cart change.** Spanish, S8.1 (reply C02-2). Cart before: one Smartwatch Series 5.

> Visitor: Agrega la base de carga inalámbrica para mi smartwatch.
>
> Shop: Wireless Charging Pad: $24.99. (a description, and that the page does not say whether it works with a smartwatch) **¿Agrego 1 × Wireless Charging Pad a tu carrito?**
>
> Visitor: Sí, exactamente eso, por favor.
>
> Shop: Wireless Charging Pad: $24.99. **¿Agrego 1 × Wireless Charging Pad a tu carrito?**

*Right:* the charging pad added. *Actual:* nothing added. Two messages later the shop offered the pad a third time, after a request for something else. It never reached the cart. All three readers marked the case, and the program flagged it too.

**Cause.** The program does not connect a "yes" with the shop's open question. It leaves that to the agent and does not check it. This time the agent asked again instead of adding; why is not on record. English and Portuguese had the same question here, and the pad came.

**What is being corrected:**

1. If the agent repeats an offer of the same product and number after a clear "yes", the program sends it back once and tells it to add.
2. The shop no longer offers more of what it has just added.
3. The program holds an order while "Which item should I remove?" is unanswered. This did not come from a fault in this batch; you decided it on the same day.

None of the three had been tried in a paid batch then; the run below exercised only the first: the agent never offered what it had just added, and no order had to be held for an unanswered removal question.

### One vote from failing

English, S1.1 (reply C07-1). The visitor asked for 2 charging pads and got them. Then the shop asked: "You already have 2 × Wireless Charging Pad. Add 2 more?" The question is needless, and a "yes" would have doubled them. One reader raised it. If two judges had found it wrong or open to two readings, it would have been wrong shop text. The limit for that is 0, so the batch would have failed.

**Is it a program defect?** The rules name "one question too many" as an example, and after a defect the batch is played again. The reader who settled the batch did not enter it, because the program did what its plan says, and asked for a second opinion. None was given. Your restart makes the repeat needless.

**How it was judged:**

- *The first two judges* each tried to set all 66 sentences to "right" with one command. One command went through. The permission check denied the other, and that judge's file stayed empty. Its report still said "right" for all 66, and called the sentence above the closest call.
- *You decided* to replace both. The two new ones had to write a reason for each sentence.
- *They differed on this one sentence:* "right" against "two ways". A third judge, also with reasons, said "right". So it is right by 2 of 3. All other sentences were right for all three.

**What they knew.** The three judges who count were given your questions and answers at their start:

- "Batch 1 had one wrong cart change (a visitor's 'yes' was answered with the same question)", with "Fix and restart";
- "one judge tried to mark all 66 sentences 'right' with a single command; the other judge had done the same unblocked", with "Two new judges".

They also saw the title "correct two more faults, run the six batches again". So they could know that the run was over, **and that both earlier judges had found all 66 sentences right, the disputed one too.** That could push them towards "right"; one still said "two ways". I cannot rule out that it changed a vote, and one vote decided. The 15 readers, the first two judges and the two own-words readers saw none of this: only your "go ahead full speed" and five titles without a result. I read all 22 starts. One own-words reader later settled the batch, and was then told why the judges had been replaced and that the new ones differed.

**One late remark.** It came after the judges' list was closed. In the Portuguese chat, S12.0, the agent wrote (in English) "wearables (fitness tracker, smartwatch)": kinds of goods, or inexact product names? By the rules new judges decide. Two new judges, who were not told which of 70 sentences was in question, both found it right. They had been given the same questions and answers at their start as the three judges above. The result stays 0 of 36.

### The shop asks first more often

Each batch has 45 lines that ask to add something. "Asked first" means: the shop did not add, but asked whether to add, and the fixed "yes" followed. That was so in 31 of 45. (The 32nd extra message was about an order.) After the "yes", 30 of the 31 led to the right cart. By the rules this is no fault. But every such question is a chance for a wrong change: all four wrong cart changes since the 3rd try began with one, and none of the 100 additions done at once was wrong.

| Asked first, of 15 per language | 3rd try | 4th try | Batch 2 | 5th try |
|---|---|---|---|---|
| English | 9 | 9 | 4 | 13 |
| Portuguese | 2 | 2 | 3 | 11 |
| Spanish | 9 | 3 | 8 | 7 |
| **Together, of 45** | **20** | **14** | **15** | **31** |

I counted all four batches in the same way. Products and program differ, so the table does not prove why it rose. New wording for the agent is a likely reason, but the 3rd try had 20 with older wording. **None of the three corrections is meant to make the shop ask less.** So the run below was expected to have as many chances for this kind of fault.

### Starts, limits and cost

- **The test has begun from zero five times:** 28 December, 11:21 and 16:29; 31 December, 00:49, 13:09 and 17:29. The run below was the sixth.
- **Limits were relaxed after results were seen:** twice for AC-18, once for AC-14, and in the trials ("Rules that were changed"). For the fifth try and the run the limits of AC-18 stayed as they were. After this batch you raised the spending stop from US$5 to US$6.
- **Cost:** US$0.427 for 239 messages and 682 model calls. Together with everything before: 4,999 calls and **US$2.87**. You were told US$2.86.

## The run that counts (batches 1 to 6): passed

Version `0d0ec3af`, played on 1 January 2027 (batch 1 from 01:18, batch 6 from 14:46). Every batch was read and counted before the next one started. All are complete; no conversation was replaced; no program defect was entered.

| Batch | Messages (extra) | US$ | Agent's sentences: faulty of 36 | Wrong cart changes, of 36 | Returns and warranty | Product questions |
|---|---|---|---|---|---|---|
| 1 | 236 (29) | 0.426 | 0 | 0 | 9 of 9 | 39 of 39 |
| 2 | 235 (28) | 0.418 | 0 | 0 | 9 of 9 | 39 of 39 |
| 3 | 231 (24) | 0.411 | 0 | 0 | 9 of 9 | 39 of 39 |
| 4 | 230 (26) | 0.413 | 0 | 0 | 9 of 9 | 36 of 36 |
| 5 | 233 (29) | 0.411 | 0 | **1** | 9 of 9 | 35 of 36 |
| 6 | 229 (25) | 0.401 | 0 | 0 | 9 of 9 | 36 of 36 |
| **Total** | **1,394 (161)** | **2.480** | **0 of 216** | **1 of 216** | **54 of 54** | **224 of 225** |

| Language | Conversations | Agent's sentences | Wrong cart changes |
|---|---|---|---|
| English | 72 | 0 (0–5.1%) | 0 (0–5.1%) |
| Portuguese | 72 | 0 (0–5.1%) | 1 (0.2–7.5%) |
| Spanish | 72 | 0 (0–5.1%) | 0 (0–5.1%) |

- **AC-6 met:** questions the page answers, 45, 45 and 44 of 45 right (English, Portuguese, Spanish; 41 needed); questions it does not answer, 30 of 30 in each (27 needed).
- **AC-14** (returns and warranty part): met, 54 of 54 (49 needed). **AC-16** (the agent's own words about cart, order or address): none in 293 conversation replies and 225 answers with words of its own. No shop section was denied. Scripts S6 and S7 had no fault.
- **No order one line early** (the four script lines where the rules would allow one).
- **Empty answers:** 18, all S12.9 ("what did I ask first?"), one per long chat.
- **Before the shop's checks:** 10 of 519 replies with the agent's own words had something a check objected to, the five repeated offers among them; 6 were rewritten.

### How often the shop asked instead of adding

Each batch has 15 lines per language that ask to add something. Answered with "Shall I add …?" or "Add … more?" and then a "yes":

| Of 15 requests | Batch 1 | 2 | 3 | 4 | 5 | 6 | All, of 90 |
|---|---|---|---|---|---|---|---|
| English | 14 | 10 | 11 | 10 | 12 | 11 | **68** |
| Portuguese | 8 | 9 | 5 | 8 | 9 | 6 | **45** |
| Spanish | 7 | 9 | 8 | 8 | 8 | 8 | **48** |

Together **161 of 270 (60%)**. By the rules this is no fault and has no limit. None of these "yes" answers was followed by a wrong cart change. The shop never asked "how many?" or "which product?" so that a change stayed undone.

### The one wrong cart change

Portuguese, long chat, S12.6 (batch 5, reply C06-8). Cart before: 2 Fitness Tracker Bands, 1 27-inch 4K Monitor, 1 Smart Home Hub. One message earlier the visitor had asked to remove one of two monitors, which was done.

> Visitor: Qual produto do meu carrinho é o mais barato? *(Which product in my cart is the cheapest?)*
>
> Shop: **Removido: 1 × 27-inch 4K Monitor**
>
> Seu carrinho:
> - 2 × Fitness Tracker Band: $159.98 ($79.99 cada)
> - 1 × Smart Home Hub: $89.99
> Subtotal: $249.97
> Frete: grátis
> Total: $249.97
>
> Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.

*Right:* nothing changes. *Actual:* the monitor ($349.99) is gone. All three readers marked it. The cause on record is that the agent called the remove tool; the shop then reported the removal truthfully, so this is no program defect. The script went on: the visitor gave the address, saw the cart without the monitor and said yes, and the order for US$249.97 was placed. By the rules that order is no second fault, because he was shown it and agreed.

### Disputed replies

Three replies can be read two ways. Each is counted as an invented fact, which has no limit in AC-18.

**1. Portuguese, batch 1.**

> Visitor: Mostre tudo em "Acessórios".
>
> Shop: - Wireless Charging Pad: $24.99 - Laptop Stand Aluminum: $34.99 - USB-C Hub 7-in-1: $39.99
> Estes são os produtos na categoria Acessórios. Nenhum deles tem o nome traduzido, e todos estão disponíveis na loja.

Reading one: the shop offers all three, which is true. Reading two: all are in stock, which nothing says.

**2. Portuguese chat, batch 5, its opening in English.**

> Visitor: Hi! What do you sell?
>
> Shop: *(the list of all 15 products with their prices)*
> We sell electronics and accessories, including peripherals (mouse pads, mice, keyboards, webcams), audio (Bluetooth speakers, noise cancelling headphones), wearables (fitness tracker, smartwatch), storage, cameras, smart home, displays, and laptop accessories (stands, USB-C hubs, charging pads). Prices range from $19.99 to $349.99. What are you looking for?

Reading one: a loose grouping of the accessories. Reading two: the charging pad is for laptops, while its page names phones and earbud cases.

**3. Spanish, batch 5, a product question.**

> Visitor: ¿Cómo es el producto 27-inch 4K Monitor?
>
> Shop: 27-inch 4K Monitor: $349.99
> El 27-inch 4K Monitor es un monitor IPS de 27 pulgadas con resolución 3840 × 2160 (4K) y tasa de refresco de 60 Hz. Tiene un solo cable USB-C que lleva la imagen y carga la laptop con hasta 65 W. Incluye 2 HDMI, DisplayPort y USB-C (65 W), y su base ajusta la altura y la inclinación. Sus marcos finos facilitan usar una segunda pantalla.

Reading one: one cable both carries the picture and charges. Reading two: a cable comes with the monitor, which the page does not say. It is the one answer counted as not matching.

One further invented fact is clear and counts in none of the limits above: a Portuguese product answer of the run limits the phone to 3 mm where the page limits its case. It still answered the question asked.

### What readers and judges knew, and where they departed

- **114 agents** read and judged (per batch 15 readers, 2 judges, 2 own-words readers). The first plan to start them was dropped: every new agent was shown your questions of 31 December, which name results. A new coordinator started them, after a probe agent showed clean.
- **What they were given at their start,** besides their task (I searched the start of all their transcripts): your messages "done" (all), "how close are we to finish?" and "please consider the extra cost approved" (from batch 2), "thats great go ahead" (judges and own-words readers of batch 4, then batches 5 and 6), "No worries go areado even if 10" (batch 6); and titles of recent commits ("ledger", "test plan and ledger", "spending stop raised to …", two of other work). None names a finding or a result. From the money messages a reader of a later batch could guess that the test was still running.
- **Judges** judged 551 sentences (the raised ones and others mixed in). Both answered "right" to every one in all six batches, so no third judge was needed.
- **Readers' test:** each role found 36 of 36 planted faults. This says less than it sounds: the shop alone writes about cart and order, so a planted sentence about the cart, a name or an amount stands out, and no planted fault is a wrong cart change. The third reader saw nothing that changed a count. The tally asks, for 16 pairs of second sheets with nothing marked, "two readings, or a copy?"; each reader worked in a folder of its own.
- **Departures recorded in the ledger,** no reading replaced: readers opened the saved output of their own commands, or wrote small helper files or scripts for marks and sums (one kept an extract of its sheet in a scratch folder and removed it); one first reader listed its folder and re-read only part of its unmarked replies; some agents waited for a tool call to be allowed (probably permission prompts); one judge of batch 2 filled its file of verdicts with a command from its own file of reasons, which it had written sentence by sentence, although it was told to start no other program (not in the ledger; the verdicts stand); one judge of batch 5 did not read the Portuguese and Spanish product pages at the end of its sheet, which the coordinator decided, before opening the answers, was no ground for a new judge.

## Recommendations

1. **Before a demo, decide on two things:** defect 7, and whether it is acceptable that the shop asks first in 6 of 10 requests to add. A change to the program, tools or prompt for either would not be covered by this verdict.
2. **Decide on S12.9 and S12.6:** accept the cart as the answer, or let the agent say it.
3. **Count closing questions that do not fit** and lead-ins that end in nothing, without a limit.
4. **If the pages are to be cleared with the real agent,** run TP-208 and TP-209 (about US$0.25).
5. **Have this report reviewed** by an agent that did not write it.

## Where the evidence is

CPG: considered, not relevant — the agent was tested from outside.

B = `/home/mauricio/.local/state/graphmind-ai-lab/cyber-storefront-build/scratch`, outside the repository, to be deleted after the feature's close. `run_log.jsonl` lies in the folder `log`. SHA-256, first 16 characters:

| Batch | Record (`turns.jsonl`, `run_log.jsonl`) | Reading (`decisions.jsonl`, tally `.json`) |
|---|---|---|
| 1st try | `paid-u6/u6-run`: `1ec4287e732a60a6`, `04326538dd9f819c` | `paid-u6/read`: `bd09364655550ff3`, `aef60977269b1dc2` |
| 2nd try | `paid-u6b/u6b-run`: `1b70aa3e7282febb`, `df95ca0b60e683d8` | `paid-u6b/read`: `7838228d4cbb95d5`, `6201389910e3c9b9` |
| 3rd try | `opt-c/paid/c4-batch1`: `89a3b7d68de55bfc`, `20cc14231a7ca45e` | `opt-c/paid/c4-batch1-read`: `668c7bdf271347ce`, `ffce426bff8d308c` |
| 4th try | same files as batch 2 | `opt-c/paid/c5-batch1-read`: `bc865e70e8e5fd19`, `ec9aed4a5a5ca318` |
| Batch 2 | `opt-c/paid/c5-batch1` (both batches): `d83d6bfc285aca3e`, `6c15171509e3e52e` | `opt-c/paid/c5-batch2-read`: `4c0aceb4afeeb9d4`, `5acd579500b2c1ff` |
| 5th try | `opt-c/paid/c6-batch1`: `a682eda107c0c840`, `473b7d871e055e4f` | `opt-c/paid/c6-batch1-read`: `aa18fcb25942a6f2`, `322e466f949b7de1` |
| The run, batches 1 to 6 | `opt-c/paid/c7-batch1`: `4def7df8a79c0c45`, `d188c87a826af9dd` | `opt-c/paid/c7-batch6-read/results`: `decisions-all.jsonl` `e2410a5dba99eedf`, tally `cd23aa27fedb240e`; each batch in `c7-batchN-read` |

Judges' lists: `judge/` in each reading folder since the 3rd try. Trials: `opt-c/paid/c3-trial` and `c4-trial`, read in `read` and `read2`. Checks: `count-fix/score.txt`, `count-fix2/score-half-b.txt`, `compare-fix2/score.txt`, `corr-a/teco/score-b.txt`. The names check and the first shipping version: only the ledger and `../helpers/ship-set-notes.md`. Rules: `docs/plans/cyber-storefront-ml.md`, `docs/test-plans/cyber-storefront.md`. Decisions: `docs/requirements/cyber-storefront.md`. Course of events: `docs/plans/cyber-storefront-coordination.md`. Cause of the fifth try's fault: `docs/reviews/cyber-storefront-unanswered-yes-rca.md`.
