# Cyber storefront: three replies of the second trial, root causes

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0081

2026-12-30. Program `2b8622e4` (the server is unchanged at `8afc99b9`), record `c4-trial` (45 messages), compared with `c3-trial` (36 messages, `ed28e669`). No paid call, no database, no server. The folders `read` and `read2` were not opened.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker and counts as stale; the paths were read and replayed instead.

## 1. Result

**Two causes, not one. The hypothesis explains case 3 only.**

| Case | Cause | Where | Confidence |
|---|---|---|---|
| 1, message 6 | The visitor's "take one out" was never settled, and nothing tells the model that he then pressed the checkout button himself. The model put the open removal before the yes. Nothing withheld plays a part. | history, and the model's choice | what was sent: confirmed; why it chose so: its own withheld words say it |
| 2, message 9 | The agent added "so I can't add one to your cart" to a right answer. The word net cuts from the first sentence that names the cart, so nothing was left. | agent's wording, against the prompt; the net works as planned | confirmed |
| 3, message 10 | Follows from 2. The history shows "Add a toaster." with only "cart is empty" after it, so the request looks open. The agent took it up in its first sentence, again with "to your cart", and the net cut the swimming answer too. | history without the answer, then the same rule as 2 | the cut: confirmed; the reason for the retake: inferred, one conversation |

## 2. Evidence

**How it was checked.** The record keeps the number of messages sent, not their text (plan §3.10). I rebuilt the history with the program's own `_assemble_messages`; number of messages and window cut agree with the record for messages 6, 10 and 11. I then replayed both records through the real `ShopTurnPolicy` with stand-in services: 77 of 81 replies come out letter for letter. The other 4 differ only in the order of the products in "Do you mean …?", which the record does not keep.

**Case 1.** The end of what the model was sent:

```
Customer: Take one of them out.
Shop (already shown to the customer): cart shown
Assistant: Do you mean Mechanical Keyboard K200, Laptop Stand Aluminum or Wireless Charging Pad?
Shop (already shown to the customer): cart shown
Assistant: Delivery address: 85 Maple Avenue, … Shall I place this order?
Customer: Yes, please do.
CONTEXT: … "pendingQuestion": "… Shall I place this order?"
```

- So it was told, twice, that the order was asked about last. It was not told of the button: the shop seems to ask two questions in a row, the first unanswered.
- It called `view_cart`, then `post_message` with `about: cart_order_address`, `ask: which`. Withheld: "Before I place the order, which item should I take out? Your cart still has all three." It understood the yes and chose to settle the removal first.
- It never called `place_order`. If it had, the order would have run (replayed): no guard stopped it. Its words were withheld by row 2 of §3.6 (c), and its `ask` comes before the open question for the order (question 3 before 4).
- *Ruled out:* missing withheld text. The only withheld words before it ("I can't post that question here, so I'll end this turn.") hold no answer. In `c3-trial` "Which item should I take out of your cart?" was withheld at the same place, and the order was placed.

**Case 2.** `lookup_product_fact("Toaster")` found nothing. `about: product` was right. "Sorry, the shop does not sell toasters, so I can't add one to your cart." names the cart: `speaks` gives `thing`. The exception for a first sentence needs a product result and "in your cart", so it does not apply. The next sentence, about other products, was harmless and went as well. Row 3 then shows the cart. In the other five plays of this message the agent did not name the cart, and the answer was shown.

The model was then told "not posted: the shop answers the customer itself when you end your turn; end your turn now". For the toaster that is not true, and it bars a second try: once a message has nothing left, later words of the turn are never shown.

**Case 3.** What the model was sent: "Customer: Add a toaster. / Shop …: cart is empty / Customer: Can I swim with …?", all in one visitor's turn. It looked up the toaster again, then the band, and wrote "The shop does not have a toaster, so I could not add one to your cart. The Fitness Tracker Band's details say …". The first sentence was cut, and everything after it.

**The hypothesis tested.** It would be refuted by a request that stays unanswered in the history and is not taken up again, or by answers that were shown and are still repeated.

| Whole reply withheld, another message follows | Taken up again |
|---|---|
| the shop's line or question says what became of the request (address saved, cart after a "no", question asked): 18 turns in both trials | 1: case 1, where the question itself was open |
| the shop's line does not say it: messages 9 and 10 | 2 of 2: message 11 takes up toaster **and** swimming |

- After message 11 its words were shown, and message 12 took up neither. That supports it.
- Against it: in pt-BR, message 2 looked the keyboard up again although that answer had been shown (once; the answer was not repeated).
- So the exact form is: a withheld answer does harm only if the shop's line does not say how the request ended. There is no unanswered request outside this one conversation, so the record cannot refute it.

## 3. How frequent, and did the last correction make it worse?

| | `c3-trial` | `c4-trial` | Both, with 95% interval |
|---|---|---|---|
| Case 1 | 0 of 3 | 1 of 3 | 1 of 6 (0.4% to 64%) |
| Case 2 | 0 of 3 | 1 of 3 | 1 of 6 (0.4% to 64%) |
| Case 3, after an unanswered request | none occurred | 2 of 2, one conversation | no rate |

- **The first trial does not show that these were absent.** A fault of 1 in 6 stays unseen in 3 plays with 58%.
- **The same input gave both outcomes.** At English messages 6 and 9 the first call is longer by 81 and 86 tokens, exactly as at the first message of each conversation. So these requests differ only in the added text (inferred from the token counts).
- **Is the correction to blame? Not shown, not excluded.** It says nothing on removals, orders or missing products. Two weak signs: (a) "In any other answer, do not mention the cart" now stands behind the sentence on returns, so "other" is less clear; (b) before the yes the agent looked at the cart in 3 of 3 plays, before in 1 of 3. Two independent faults of 36 against none: p = 0.49 (Fisher). The languages are no evidence either: 1 of 3 against 0 of 3.
- The correction did what it was made for: all 12 answers on returns and warranty were given in words, with the right period.
- **Batch 1 will not measure this.** No script of the method note §2.3 and §2.4 asks to add something the shop lacks, or answers yes to an order while a "which" is open. It can neither fail on these cases nor clear them.

## 4. Fixes

**Cases 2 and 3: F1, in the program (recommended).** Before the net, take off the end of a sentence that says the shop lacks something: "…, so I can't add one to your cart". The rest is shown only if it does not speak of the cart. FR-16 holds, because the words on the cart still go.
- *Tried on a copy:* messages 9 and 10 become "Sorry, the shop does not sell toasters. Our electronics range …" and "Fitness Tracker Band: $79.99 / The shop does not have a toaster. The Fitness Tracker Band's details say it can go in the pool …". No other of the 81 replies changes, and none of the 563 messages of the older paid records. 7 planted sentences in three languages are shortened; 7 that must stay as they are do so ("I added the mouse, but …", "… and your total stays $5").
- *Free proof:* yes, by a test from the two recorded turns. Whether message 10 then drops the toaster is the model's doing; with the answer in the history it has no reason to take it up.
- *Limit:* it knows closed forms. "I can't add a toaster to your cart because the shop does not sell them" is cut as today. Require a probe over language, verb, object, tense and order of the clauses, not only my list. What it does not know fails as today, to the safe side.
- *Could break:* nothing on orders or changes; it touches no tool call. The clause taken off must be recorded (`cutEnd`), or the readers miss it.

**F2, wider, instead of or after F1.** If nothing is left of a message declared `product`, and the turn did nothing and looked at no cart, the tool answers "not sent; write it again without cart, order or address", once per turn, in place of "end your turn now". This covers every wording. Tried on a copy with a scripted second answer: it applies to messages 9 and 10 and to no other of the 81. One more call (about US$0.0006, 1 second). The program part can be proven free, the model's second wording cannot. It changes the plan's rule that withheld words are not written again.

**Not recommended for case 3:** sending the withheld words back as history (the model would believe the visitor saw them), or keeping sentences after the first one on the cart (that undoes §3.6 d2).

**Case 1.** Three ways:

| | What | Free proof | Risk |
|---|---|---|---|
| F3 | leave it | – | one more question in this rare order of events |
| F4 | a shop's note in the history before a checkout message: "the customer pressed the checkout button" | only that the line is there | the model may order more readily |
| F5 | a prompt sentence: a yes answers `pendingQuestion`, older questions are settled | no | the same, in every conversation; new prompt, new trial |

**The risk is real.** After a checkout message the program places the order whenever the agent calls `place_order`; it does not read the visitor's words. Replayed with such a call: "No, not yet." **runs**, "Take one of them out." **runs**. That is the design (§3.2 checks that cart and address are those shown). So only the model separates a yes from a no. It did so in 12 of 12 such messages, with today's prompt and history. F4 or F5 must therefore not come alone: first a rule in the program that holds `place_order` when the message is plainly a no or asks for a change (free to prove; when in doubt the shop asks again), then a paid check.

## 5. Is asking again the safer behaviour in case 1?

- **For asking again:** he had just wanted something out, and nobody settled it. A wrong question costs one message; a wrong order must be found and cancelled on the order page. No order without agreement is a hard limit, a question too many is not.
- **For ordering:** he saw the question "which", did not answer it, pressed checkout himself, was shown all three products with total and address, and said yes to exactly that. That is agreement to this cart. The trial's rule (plan §5.3, message 6) expects the order without another question. And the reply he got does not mention his yes: he sees only "Do you mean …?" and must ask for the order again.

## 6. Recommendation

1. F1, test first from the two recorded turns (`tdd-engineer`), then review, freeze and rehearsal. The prompt stays as it is. F2 only if the stakeholder wants every wording covered and accepts a paid check.
2. Case 1: F3, leave it for now. The error is on the safe side, and each cure pushes towards ordering. If he wants it cured: the hold for a plain no first, then F4.
3. By plan §5.3 this is "anything else", not a program fault: message 6 brought another question instead of the order, and two answers (9 and 10) are missing where one is allowed. So the stakeholder decides before batch 1.

**Prevention.** The record should keep the text of each request, at least the shop's lines; today the history can only be rebuilt.

## 7. Open question for the stakeholder

When a visitor leaves "which one?" unanswered, presses checkout and says yes: order at once, or ask about the removal first?

## Appendix: how to repeat it

Scripts in `/tmp/claude-1000/s/797006989254/scratchpad/rca/` (temporary): `recon.py` (token differences, withheld sentences and why), `hist.py` (history), `replay.py` (both records, F1, F2, the order guard), `reach.py` (older records, planted sentences). Not run: the test suites, because F1 and F2 were tried as wrappers around the policy, not in its source.
