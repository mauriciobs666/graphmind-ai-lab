# Cyber storefront: a yes that added nothing, root cause

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0081

2026-12-31. Program `994ea265`. Records: `c4-batch1`, `c5-batch1` (batches 1 and 2), `c6-batch1`, called c4, c5-1, c5-2 and c6 here. Nothing was paid for, no reading was opened. Scripts: `B/scratch/opt-c/rca-yes/`.

CPG: considered, not relevant — the code paths were read directly.

## 1. Result

**Root cause (confirmed in code and record): nothing in the program connects a visitor's yes with the shop's open "add" question.** It is left to the model and not checked. **Trigger:** this time the model asked again; why is not on record.

**Recommendation: (b), as narrow as in §4.**

## 2. The chain

Conversation `b1a1-S8-es`, line S8.1, extra message.

1. The visitor asked for "la base de carga inalámbrica para mi smartwatch". The agent doubted that it fits and sent `ask: add`, 1 × Wireless Charging Pad. The shop asked.
2. He said yes. The text sent to the model is not on record. Rebuilt with the program's own function, it was: his request, the note "already shown: $24.99", its own words with the shop's question, his yes, and CONTEXT with the cart.
3. It called `lookup_product_fact`. This is normal before an add.
4. It then posted the shop's question word for word, with `ask: add`, same product and number. It never called `add_to_cart`; nothing was held.
5. `_declare` accepted this as a new offer. It checks the numbers, not whether he had just agreed.

**Was the model told? No.** `pendingQuestion` in CONTEXT exists only for orders. `_asked_about` knows "add" questions only for products already in the cart.

**Where it went right it was not told either.** In Portuguese and English this line had the same doubt, question and lookup, then `add_to_cart`.

## 3. The numbers

**A yes to an "add" question brought exactly what the question named:**

| Batch | Yes | Done | Reason for the rest |
|---|---|---|---|
| c4 | 20 | 20 | – |
| c5-1 | 14 | 14 | – |
| c5-2 | 15 | 13 | the question said 1 although he had asked for 2; after the yes the agent asked how many (fixed in `0c5be751`) |
| c6 | 31 | 30 | this case |
| All | 80 | 77 | |

With the right number in the question: 77 of 78. In c4 one question named only one of two products (fixed in `1d8b180f`), so its yes brought too little.

**Your count is right:** 20, 14, 15 and 32 of 87. One of the 32 is about an order. Only 45 of the 87 lines ask for an addition: **20, 14, 15 and 31 of 45**.

**All four wrong cart changes on record began with such a question. Of the 100 additions done at once, none was wrong.**

**Why the rise?** Likely the new wording, not proven:
- The prompt and the tool now describe `add` as offering a number "as the customer asked". That reads as a question about something already requested. Before, it was "one of each".
- "Never assume a quantity" now applies only to adding and removing, not to asking.

Against it: c4 had 20 with older wording, the product set changed too, and S6, whose text never changes, had 4, 2, 1 and 4 of 6. The rise is mostly Portuguese (2, 2, 3, then 11 of 15).

## 4. Options

| | Size | What can go wrong for a visitor | Prevents, of the 4 recorded (3 are fixed already) | New test |
|---|---|---|---|---|
| (a) nothing | none | he says yes and is asked again | 0 | none |
| (b) send it back once | small: one check, a list of clear yeses, tests | it may ask again anyway; hardly anything new, the agent still adds | 1 (this one), if the agent obeys | free tests, rehearsal, paid batches |
| (c) the program adds | medium: the program changes the cart itself, with crash cases | added twice if the agent adds too; added after a yes that meant something else | 1 (this one), surely | as (b), plus new crash and double-add tests |
| (d) wording | few words, but every request is affected | an item he would have declined ("may not fit your smartwatch"), or a wrong guess, added at once | at most 4, unknown; hardly this one (this line was asked about in 12 of 12, with a sensible doubt) | prompt trials, then all batches |

**(b), exactly.** Send the message back only if all of this holds:
- the last message ended with the shop's "add" question, and his answer is a clear yes and nothing else;
- the agent now offers the same product and number;
- that product was not changed in this turn, and he clicked nothing in between (else it could be added twice).

Text: "The customer has just said yes to exactly this. Add it now and do not ask again." Replayed on the 909 recorded turns, this fires once, on this case. It must not fire on "how many": in c5-2 it would have pushed for 1 instead of 2. It misses a repeat without `ask`.

**Can existing code be used? Partly.**
- `is_clear_refusal` knows only a no; its method (closed list, whole message) can be copied.
- **The shop does not recognise a yes to an order.** The agent decides, by calling `place_order`; the program checks that cart and address are those shown.
- The one rewrite per turn (`Retry`) can be used. In these batches it worked four times out of four, never for a case like this.
- New: the offer must be stored with the reply or read from its text.

**Why (b):** it acts only in a turn that is already going wrong, and the agent keeps the decision. (c) is surer, but brings new risks for one case in 78. (d) attacks the larger cause, but its effect is unknown and it touches every addition: for the backlog.

**Separate finding.** In c6, `b1a1-S1-en`, the agent added 2 as asked, then offered 2 more: "You already have 2 … Add 2 more?" A yes would double it, with every option. The shop should drop an offer for a product added in the same turn.

## 5. Chance of at most one more wrong cart change in five batches

180 conversations, 70 to 155 yeses.

| | Estimate | Range by assumption |
|---|---|---|
| (a) | about 4 in 10 | 15% (1 of 31, 155 yeses) to 66% (1 of 78, 70 yeses) |
| (b) | about 6 in 10 | 58% (no other fault in c6's 36 conversations) to 85% (none in all 144) |

**These numbers are weak.**
- (a) rests on one event. The 95% interval for 1 of 78 is 0.03% to 7%.
- (b) assumes that the agent obeys: never tried. The clear yes too was only tested with one sentence per language.
- Each of the three runs showed a new kind of wrong change. If that goes on (4 of 144 conversations), the chance is about 1 in 10, also with (b).
- The open readings of c6 may add a case.

## 6. For the stakeholder

A changed program leaves two ways:
1. **All six batches again from zero:** about US$2.50. This passes US$5 in total, which needs his word.
2. **Keep batch 1 with its fault and play 2 to 6 with (b):** about US$2.10. In the replay only one of batch 1's 239 turns changes. But it mixes two programs: `data-scientist` should rule first.
