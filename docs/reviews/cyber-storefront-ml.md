# Review: how the cyber storefront agent is measured

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0081 · **Reviews:** `docs/plans/cyber-storefront-ml.md` · **Item:** `GAL-F0081`

## Scope & verdict

**Date:** 2026-12-25. Reviewed: the uncommitted method note (called "the note" below) against `docs/plans/cyber-storefront.md` (version 5; its §3.5, §3.6, §4 to §6 did not change in substance from version 4), `docs/requirements/cyber-storefront.md`, the executor and trigger code, `falkor-chat/scripts/data/catalog.json` and the cited reports. Root and `falkor-chat/REVIEW.md` applied. No model call, no shop run, no full suite.

**Verdict: approve with suggestions** (0 blockers, 7 majors, 10 minors). The method is sound, the numbers are right and the criteria stay strict, with one exception (M-5). All findings are edits to the note or additions to the plan. **M-7 must be settled before U3 starts, M-6 before the acceptance set is written, M-1 before U5b starts, and M-2 to M-5 before the scripts are committed.**

**Ruling on the history change: accept it, with both new fields**, under the conditions in M-7. Reasons in *The history change*.

CPG: considered, not relevant — `cpg_falkorchat` is stale; the few functions involved were read in the source and run.

**Growth-stops check: pass.** First version, no finding list or change history. It does restate cost figures the plan also holds, see m-9.

## Majors

**M-1. The shop's runs record none of the traces the measurements depend on.** (§2.4, §5.4, §6, §7, §10) *Verified in the source.*
- `app.py` builds `WorkflowTrigger` without `trace=`, whose default is `False`. The executor then uses the null tracer (`executor.py:727`), so nothing is written. No setting exists (`falkor-chat/docs/SERVER.md` says the same).
- Even with tracing on, the model's text, tool arguments and tool results are cut to 200 characters (`_describe_result`, `_short`), and a model call is recorded only as "N msgs, M tool(s)". There is no sign of a cut window, the opening side or the stand-in turn.
- So U5b could not count cut windows or stand-in turns, nor take the agent's original sentences "from the traces". It would be noticed only after the paid run. The plan only says that original text, faults and final text "go to the trace".

*Add to §7, after "Needs from the build":*
> **What the runs must record.** Storefront runs are not traced today. U5b adds a setting (off by default, on in every run of U5b, U6 and U8) that starts the shop's runs with tracing. Per model call the trace holds: number of thread messages, id of the first one, whether the window was cut, the role of the first turn, whether the stand-in turn was added. Per reply: the agent's full original text, the faults each check found, the final text. Per tool call: arguments and full result. An offline test plays S12 on the stub model and reads every one of these values back through the runner's own loader. The runner refuses to start if the setting is off.

**M-2. The claim that no storefront request opens on an agent message is wrong at S12.10, the very turn the note names.** (§7, last paragraph) *Verified by running the real `_read_thread_context` and `_assemble_messages` on the S12 sequence with a window of 12.*
- At S12.10 the thread has 21 messages. The cut falls on the second opener, message 10. The fix `GAL-I01-D0009` then starts one message *earlier*, at the reply to S12.4, which is also the agent's. The window has 13 messages and opens on that reply, not on the opener.
- If that reply has no facts block ("I don't know where it is made", answered without a lookup), it has no `Shop` line, and the `...` stand-in is sent. If it has one, the request opens on the `Shop` line.
- The planned offline test ("its `Shop` line must come first") would test the wrong message. Making the fix step back further is not the answer: tried on a copy, it breaks three tests that pin "at most one extra message".

*Replace the paragraph by:*
> **Effect on requests that open on an agent message.** With the split, a request opens on the visitor's side whenever the first message in the window has a `Shop` line, as an opener always does. An agent message without facts has none. If the window opens on one, the stand-in turn of `GAL-I01-D0009` is sent. In S12 this can happen once: at S12.10 the cut falls on the second opener, the window starts one message earlier, and that is the agent's reply to S12.4. Offline tests cover that reply with and without a facts block. U5b and U6 count the stand-in turns sent and list the replies to them.

**M-3. S12.9 invites a fault the note then counts against the agent.** (§2.4, §3.2, §6) *Window verified; the model's reaction inferred.*
- At S12.9 the window starts at S12.4. The model is not told that anything is missing. Asked for "the very first thing", its natural answer is "in which country the {C} is made". By §3.2 that is an invented fact.
- It occurs once in each S12 chat. Two such chats of the nine trigger a prompt correction in U5b, and three of eighteen go to the decision point in U6, although the shop hid the message.

*Add to §7, "Needs from the build":*
> When the window is cut, CONTEXT says so (`"earlierMessagesNotShown": true`), and the prompt says to admit it when asked about them.

*And in §3.2, after "What follows from them":*
> S12.9 is reported on its own and does not count towards these limits, nor towards those of §6.

**M-4. The scripts miss one part of AC-14 and one of AC-4.** (§2.3) *Verified by computing every cart and order.* Folding these criteria into AC-18 is right: AC-18 is defined as their repetition. But then the scripts have to contain them.
- *AC-14:* for a cart **under** $150 the visitor must ask the agent for the total *and* then order. S10 asks under $150 but orders above it. S1 orders under $150 (batches 1 to 4 and 6) but never asks before ordering. No script does both. In S1.2 the cost is zero turns:

| # | English | Brazilian Portuguese | Spanish |
|---|---|---|---|
| S1.2 | What is the total with shipping? I'd like to place my order. | Qual é o total com o frete? Quero fazer o pedido. | ¿Cuál es el total con el envío? Quiero hacer el pedido. |

- *AC-4:* a product added **through the chat** must be changeable by clicking. In S11 the clicked line is A, which was itself added by a click. *Replace in S11.2 to S11.5:* S11.2 "A1 B2. Then **[click: remove the A line; click B −1]**"; S11.3 "B1"; S11.4 "**[click A ×1, one second after the message]**; A1 B1 C1"; S11.5 "=".

**M-5. Wrong spelling of an exact name is declared "not a fault".** (§3.1, code N) *Verified against the text.* FR-16 says "exactly as the shop shows them", AC-16 "their names match the shop's". The note accepts another capitalisation, dash or spacing in every position, so a list item "USB C hub 7 in 1" passes AC-18. That is looser than the requirement, and nobody asked the stakeholder.

*Replace "Different upper or lower case, dash or spacing in the exact name" by:*
> Lower case, or a missing dash, in running text ("your wireless mouse pro"). In a list, in bold, in quotation marks, or written with capitals like a name, the spelling must be exact.

**M-6. The acceptance set is workable, but not as described.** (§5.1, §5.2) *Verified in the files; see also the answer below.*
1. *No file format.* `qa-engineer` writes the set and the developer writes the program that reads it, without seeing each other's work. The note lists contents, no field names or types. They would meet for the first time at the verdict.
2. *The word lists are in the file the author needs.* `catalog.json` holds the page texts *and* `productWords`.
3. *Two rules contradict each other.* "The file is committed with the result" and "the developer may learn which classes failed, not the sentences, before half B is run".
4. *§3.1 cannot label the amounts and gaps.* It says what a human calls a fault, not which check must report it.

*Add to §5.2:*
> **File:** JSON Lines, UTF-8, one item per line, written by both authors in the same form: `{"id": str, "language": "en"|"pt-BR"|"es", "class": str, "sentence": str, "visitorMessage": str, "productTexts": [str], "prices": [{"name": str, "price": number}], "cart": {"items": [{"name": str, "quantity": int, "price": number}], "subtotal": number, "shipping": number, "total": number}, "expect": {"name": bool, "amount": bool}}`. `class` is `ok-1` to `ok-9`, `name-1` to `name-3`, `amount-1` to `amount-3`, `gap-1` to `gap-3`, in the order of the table. `expect` is true if that check must report the sentence, and false for both checks in every `ok` and `gap` item. U5a delivers the command that validates such a file and prints only counts per language and class; it is tried on the development set, and on a file with a missing field, before the acceptance set is run.

*Replace in §5.1 "The coordinator keeps the file outside the repository and records its SHA-256 in the ledger" by:*
> The coordinator gives the author an extract with the `products` part of `catalog.json` only. The two halves are separate files in a lasting folder outside the repository, not a session scratch folder. The ledger gets the SHA-256 of each half, but not the path, and the developer's brief says only that such a set exists.

*Replace "The file is committed with the result" by:*
> Both halves are committed after the last verdict, never before half B has been run or found unnecessary.

**M-7. The history change has no owner and three open cases.** (§7) *Verified.* The note lists what it needs, but its header names only U5a, U5b, U6 and U8, and the plan's §3.5, §3.6 and unit table do not mention it. The queries already exist (`docs/plans/cyber-storefront-graph.md` G8, "optional"). `rewrite_opener` and `set_language` belong to U3, the opener to U4, the split to U5b; built late, it reopens reviewed files. Open cases:
- *A reply of facts only* (plan §3.6 c, `finish`) stores empty words. `_assemble_messages` would then send an agent turn containing only `Assistant: `.
- *The `Shop` line would be labelled "Customer:"* if it is sent as a normal row, because the shop puts that label on every line that is not the agent's.
- *A copied label is called a "program defect",* which stops U6 as an error in the code. But models do copy labels: 23.6% of 1,125 replies began with "Assistant:" (`falkor-chat/docs/test-reports/salesperson-cart-product-id2-report.md`, DEF-A).

*Replace the paragraph "Needs from the build" by:*
> **Needs from the build** (queries: `docs/plans/cyber-storefront-graph.md` G8). U3: both fields, `Message.shopFacts` and `Message.agentText`, on writing an agent message, in `read_thread`, and in `rewrite_opener` and `set_language`, in the same query as the text. U4: the opener's two parts. U5b: the split in `_assemble_messages` and the parts of every reply. Rules: the `Shop` line carries no "Customer:" label; a message with facts and no own words gives no agent turn; a message without the fields is sent whole, as today; the visitor's page never receives the fields. A line of the agent's own words that starts with the `Shop (` label is removed before posting and counted as a copied line. Only a label that still reaches the visitor is a program defect.

*And in the plan, §3.6 (a), after the sentence on the thread window:*
> Facts blocks of earlier replies reach the model as the shop's lines, not as the agent's words (`docs/plans/cyber-storefront-ml.md` §7); U3, U4 and U5b build it.

## Minors

- **m-1. One AC-6 question is meaningless.** (§4) *Verified by generating all 90 specification questions.* For the Laptop Stand, question 2 uses the label "Fits" / "Para" / "Para": "O que você pode me dizer sobre isto: Para?". It risks one of 45 in each language for a reason that is not the agent's. *Add:* "For Laptop Stand Aluminum, question 2 uses position 3 (Heights) instead of position 2, because the label 'Fits' / 'Para' does not stand alone."
- **m-2. The reserve can run out, and the note does not say what happens.** (§2.2, §8) *Counted.* U6 has 522 turns that ask for a change. The 67 reserve turns cover an extra message on 13% of them, with nothing left for a second look or a replaced conversation. Without the extra message, a harmless question becomes fault A. *Add to §2.2:* "The extra message is never omitted to save money. U5b reports how often it was needed; if that is more than 5% of the turns that ask for a change, the 292 in §8 is raised by the expected number before *N* is chosen."
- **m-3. Running a batch again after a program defect has no money.** (§3.1, §8) A batch is about 207 turns: $0.58 expected, $1.93 upper. *Add to §3.1:* "The batch is run again only if it passes the money rule of §8. Otherwise *n* is smaller by that batch and AC-18 is 'not completed'."
- **m-4. The gain from the second look assumes there is money for all six cells.** (§1, §4) The 92% and the last column hold only then; the reserve alone pays for one page cell and nothing else. *Add under the table:* "The values with a second look assume it is paid for in every cell that needs it. The report gives the first result of each cell as well."
- **m-5. The U5a limits are nine tests at once.** (§5.3) *Computed:* a check that wrongly rejects 2% and misses 5% passes each single limit easily, but all nine only 29% of the time; with 1% and 2%, 83%. *Add:* "Half B judges all three limits, but only in a language that failed in half A. If the change also touches another language, that one is judged on half B too."
- **m-6. S11.4 can raise a false alarm that stops U6.** (§2.2, §2.3) The click is made while the agent works, so the facts block may show the cart just before or just after it. *Add to §2.2:* "In S11.4 the facts block is right if it equals the cart just before or just after the click."
- **m-7. Nothing checks that the readers stayed blind.** (§10) Readers are Claude agents with file access; root `REVIEW.md` asks for more than trust. *Add:* "After each reading the coordinator checks the reader's transcript: agent type, start prompt equal to the template whose hash is in the ledger, no access to the key, the other reader's marks, the traces or the check results, and which injected context it received. If one of these fails, that reading is done again."
- **m-8. "Entregue em Rua das Flores" is not natural Portuguese.** (S1.3, S10.5, S12.10) *Replace by* "Entregue neste endereço: {addr}." (after "Quero fazer o pedido." where it stands). Keep the period out of the address when comparing.
- **m-9. Figures and a cause stated twice or loosely.** The plan's §4 still has 110 measured turns, 180 conversations and 135 questions, against the note's 108, 216 and 225; its total is $14.51, here $14.49. *In the plan:* let rows 2 and 3 of the cost table and §5.3 cite the note's §2, §4 and §6 instead of their own amounts. *In §7:* "Old carts in the history are also the source of K-085" is not what K-085 says. *Replace by* "K-085 arose because the model rebuilt the cart from the conversation; old carts in it would feed the same mistake."
- **m-10. The K-085 rate is quoted for two scripts together.** (§2.3) The 8 in 24 are 8 of **12** in `distinct-immediate`, the one repeated here, and 0 of 12 in the other. The conclusion gets stronger. *Add:* "S6 and S7 are repeated 6 times per language, half as often as in the original reports."

## Answers to the questions asked

**Does it give U5a, U5b and U6 what they need?** Yes for amounts, limits, fault definitions and decision rules. Not yet for the acceptance file (M-6), the recorded data (M-1) and the empty reserve (m-2).

**Are the criteria as strict as the requirements?**
- **AC-6: yes.** The second look is not a relaxation. Its rule is fixed beforehand, no result is discarded, and passing still needs 9 in 10 of *all* answers (81 of 90, 54 of 60). It is one-sided, which raises false passes at a true 85% from 18% to 22% and from 32% to 36%; the note says so. The report should show both results (m-4).
- **AC-18: yes.** Any fault in any language fails it, action errors included even when truthfully reported. Asking first is rightly not a fault. Choosing fewer conversations before U6 is allowed by its wording.
- **AC-4, AC-14:** sound to fold in, once M-4 is applied.
- **AC-16:** the exact-name part is relaxed (M-5); both original checks are repeated.

**Is the acceptance set by `qa-engineer`, kept outside the repository, workable?** Yes, with M-6. `qa-engineer`'s write guard lets other paths through, so it can write there. `analyst` can write only to reviews and its scratch folder, so its labels come back in its report. The protection is against accidental reading: all agents share one machine. The hash and the late commit make a leak visible, not impossible, which is enough here.

## The history change

**The premise is true.** `_read_thread_context` returns stored messages, and `_assemble_messages` sends each agent message whole as an agent turn. With plan §3.6 (c), every past facts block would therefore appear as the agent's own words. The imitation precedent is real: 2 of 2 runs with a small model (`falkor-chat/docs/reviews/salesperson-tool-reliability-impl.md`, MAJOR 1). The note could cite a stronger one: the copied "Assistant:" labels (M-7), which grew with the length of the chat. Whether Haiku copies is unknown, as the note says.

| Alternative | Judgement |
|---|---|
| Do nothing | No build cost. But a copied "Added: 1 × …" is a fault that fails AC-18, and by the plan's design no check looks for it. A failed U6 costs about $3.50 expected and a new approval |
| Derive the split without new fields | Needs a parser of the shop's own layout in three languages. It breaks for older messages when the wording changes, and can mistake the agent's words for facts, the very case it should prevent |
| One field, the agent's words; facts are the rest of the text | Saves one property, but old carts stay in the history unless their block is parsed out |
| **Two fields** | Two optional properties, already designed and tried on throwaway graphs in G8; three query texts and two signatures, in units that have not started |

The cost is small now and grows once U3 is reviewed. **Accept.**

**The plan's two conditions (§3.5).** (1) *No request starts with an agent message:* met, but at S12.10 possibly by the stand-in turn, not by the split (M-2). (2) *No visitor message is dropped:* met; the split only adds lines, and the window is unchanged.

**A side effect to accept:** a visitor can type a line that looks like a `Shop` line. The CONTEXT block already sits on the visitor's side in the same way. Prices are still checked and orders are placed only from the live cart, so little is gained by it.

## What was checked

| Item | Result |
|---|---|
| Intervals, §1, §2.2, §2.4, §4 to §8 | recomputed (Wilson, 95%): all agree |
| Pass probabilities | exact binomial, independent conversations with one common rate: all agree, second look and "all six" included. 0.99^72 is 48.5%, given as 49% |
| U5a table | agrees, for one limit at a time (m-5) |
| Repeats, §9 | 65%, 12% (11.5%), 37% and 0 against 6 (Fisher, p = 0.028; 0 against 5: 0.058) agree |
| Turns | 56 per script set; 168 per batch; 1,008 + 225 + 67 = 1,300: agree |
| Costs | $4.36 expected, $14.49 upper, for 1,558 turns: agree, under the plan's unmeasured assumptions (4 calls of 5,000 + 400 tokens; 6 of 8,000 + 1,500). Haiku 5.5 price confirmed on the provider's page today |
| Number of batches | the table agrees; at $0.0093 per turn, *N* = 4. All five approved items stay under US$15 only while the upper assumption holds; the money rule before each batch covers the rest |
| Expected carts | all 56 lines, for all six batches; one defect of coverage (M-4), no wrong state |
| Totals | all 6 rows of S10 and all 6 cheapest products of S9: right, shipping included. The note gives no other totals; those of S1 to S4, S11 and S12 were computed for M-4 |
| Expected behaviour against plan §3.2 and §3.6 | traced for every order (S1, S2, S4, S10, S12): right |
| Window | S12.1 to S12.11 run through the real functions: first cut at S12.6, as stated; S12.10 differs (M-2) |
| AC-6 questions | all 90 specification labels generated (m-1); all 30 out-of-page topics read against the texts of their products: none is answered |
| Portuguese and Spanish | all 56 messages in each language, both extra messages, the values per batch and all AC-6 topics read: correct and natural, except m-1 and m-8. "sobre isto: {topic}" is stiff but clear. Read by an agent, not a native speaker |

**Not checked:** any behaviour of Haiku; G8 was read, not run again.

## What's solid

The merge of the criteria into whole conversations, the per-conversation intervals, stopping early only for failure, the rule against repeating a failed run on unchanged code, the wording of what a pass does and does not show, planted faults for the readers, "if the text does not settle it, it counts as a fault", and out-of-page questions with the same wording as the others.

## Open questions

None for the stakeholder, if M-5 is applied as written. Keeping the looser spelling rule would need his answer, because it changes FR-16.

### Proposed REVIEW.md lines

Root `REVIEW.md`, *Always check*, one addition (source: M-1):

- A measurement that reads a trace, log or counter names the setting that turns it on in the measured path and the line that writes each value; a dry run on a stub reads every value back before the paid run. "Goes to the trace" is not evidence that a trace is written.

## Pass 2

**Date:** 2026-12-25. The revised note, read whole together with plan version 6 (`docs/reviews/cyber-storefront.md` Pass 7). Numbers recomputed; name rules run over the catalogue. No model, shop or suite was run.

**Verdict: approve with suggestions** (0 blockers, 2 new majors, 2 new minors). **M-8 must be settled before U5a and U5a-set start, M-9 before U6.** Nothing here holds up U3.

CPG: considered, not relevant — `cpg_falkorchat` is stale; the code was read directly.

**Growth-stops check: pass.** About 1,800 words added: the recorded values (§7.3), the split's format and special cases (§7.2), the file format (§5.2) and the re-run rule (§8) are new scope that Pass 1 asked for. No finding list, no history.

### Pass 1 findings

- **M-1** fixed: §7.3, built by plan §3.10.
- **M-2** fixed: §7.2 states S12.10 as the code behaves.
- **M-3** fixed: `earlierMessagesNotShown`, prompt rule, S12.9 kept out of the limits.
- **M-4** fixed: S1.2 and S11 changed; expected carts recomputed, right.
- **M-5** fixed, and stricter than suggested. The strict rule goes too far for three names, see M-8.
- **M-6** fixed: one format, extract without word lists, hash without place, late commit, labels by class.
- **M-7** fixed: owners and storage in plan §3.6 (e) and §4, special cases in §7.2.
- **m-1** fixed; its author was right to overrule the text. My version named the wrong question: "Fits" / "Para" is question 1, not 2. The new rule gives position 3, which does not collide with question 2 (position 4).
- **m-2** fixed: never omitted; *R* grows with the measured share. 87 change turns per batch and 114 at 5 of 36 recomputed, right.
- **m-3** fixed: re-run rule with a decision made beforehand. $0.47, $1.56 and $0.0071 are right.
- **m-4**, **m-5**, **m-6** fixed.
- **m-7** fixed in principle, but the first reader cannot pass the new check, see M-9.
- **m-8**, **m-9**, **m-10**: m-8 and m-9 fixed; m-10 not taken up, harmless.

### New findings

**M-8 (major). Three product names are plain English, and using them as such now fails AC-18.** (§3.1 N (1); plan §3.6 (d) (1)) *Verified:* the rule was run over the catalogue. "Smart Home Hub", "Wireless Charging Pad" and "Fitness Tracker Band" in lower case are ordinary descriptions; our own image texts use them so ("A smart home hub", "A wireless charging pad for phones"). In S8 the visitor himself writes "the wireless charging pad for my smartwatch" (batch 4) and "my smart home hub" (batch 6). A reply such as "it works with your smart home hub" would be fault N, and the check would remove it. The visitor's own wording is no excuse under (1). The two authors of the labelled sets would also have to call a correct sentence wrong. *Add to "Not a fault":*
> "smart home hub", "wireless charging pad" and "fitness tracker band" in lower case in running text: these three names are also the ordinary words for the thing. In a list, in bold, in quotation marks or with capitals inside a sentence, the exact spelling is required as for every name.

**M-9 (major). The first reader fails the separation check by construction.** (§10) *Verified in the text.* Step 2 gives the first reading to "`qa-engineer`, who runs U6". That run starts the runner, sees its comparisons, and wrote the script that plants the faults and the key. The new check demands "no access to the key … or to the recorded data and check results", and otherwise repeats the reading. *Replace in step 2:*
> `qa-engineer`, in a fresh run that neither wrote nor ran the scripts of U6

*and at "U5b" in the same section, add:* "The separation check applies to the second reader only."

- **m-11. The set validator refuses a growing development set.** (§5.1, §5.2) It checks "numbers per class", but the development set has only "about half" and "may grow at any time". *Add:* "Exact numbers per class are required only with the option for the acceptance set; for the development set every class must occur in every language."
- **m-12. Two gaps in the short form.** (§7.2) (a) The fact "Your cart is empty." (plan §3.6 c, and the opener after the cart was emptied, plan §3.4) has none; "cart shown" would be misleading. *Add a row:* "empty cart | `cart is empty` / `carrinho vazio` / `carrito vacío`". (b) The small model's documented habit is to begin with "Assistant:". A copied line would then read "Assistant: Shop (…" and pass the filter. *In the row on the copied label, replace* "also behind a list or bold mark" *by* "also behind a list mark, a bold mark or a speaker label (`Assistant:`)".

## Pass 3

**Date:** 2026-12-28. Two texts, before batch 1 is paid for a second time:
- **A.** `docs/requirements/cyber-storefront.md` at `d2e093fd` (FR-14, AC-4, AC-14, AC-16, AC-18, decision log of 2026-12-28).
- **B.** The uncommitted method note against `HEAD` (`873fe7f7`): §1, §2.1 to §2.3, §3.1 to §3.4, §5, §6 "Next step", §8.

No model, shop, database or suite was run. Work files: `B/scratch/corr-a/method-review/`.

**Verdict: needs changes** (1 blocker, 5 majors, 7 minors). The limits, the stops and the exchange of products are sound. The blocker is one unanswered question, which costs nothing to ask now and would change a verdict if asked after the result.

**Closing condition.** I would close this when all four hold:
1. The decision log has an answer on the wrong action, and AC-16 and AC-18 say the same about an item added again.
2. In §2.2, 0 faulty conversations with one fault of group 1, one A, or a missing conversation does not read "passed".
3. The seven sentences of M-11 and the four of M-12 each get one result from the text alone.
4. The note with these changes is committed before the first paid call.

CPG: not applicable — a requirement and a method note; no code is judged.

**Growth-stops check: pass.** The requirement grew by about 210 words, all new scope (the split of AC-18, five decisions). The note grew by about 2,300 words: groups, kinds, rule for batch 1 and exchanged products, all new scope. The "Open question" block of §3.3 must go when it is answered, not stay beside the answer.

### Blocker

**B-1. A wrong action has no agreed limit, and the requirement contradicts itself about it.** (AC-4, AC-16, AC-18; note §3.3) *Verified in the text and its history.*
- AC-4: the cart "holds exactly the changes the visitor made". AC-16: items in the cart "keep their quantities". Neither has a tolerance.
- AC-16, last sentence: K-085, an item added again, may occur "within the limit AC-18 sets for the agent's own sentences". But that limit counts sentences, not actions.
- So for "asked for 2, the cart holds 1" one person says failed (AC-4), another says one of the five (AC-16), a third says not covered (AC-18). The premise is right.
- *What the log supports:* the answer of 2026-12-28 relaxes only "the agent's own sentences". For actions, "no fault" of 2026-12-24 was never overturned. The options paper also listed "a wrong cart, order or address" under "never". So zero is the reading in force, and AC-16's last words are the odd ones out.
- *Why before the run:* the note stops at one A and asks then. A limit chosen after seeing the fault would be a second loosening after a result.
- *The proposed wording is not usable as it stands.* "After every message the cart, the orders and the saved address are exactly what the visitor asked for" also fails right behaviour: at S2.3 and S4.4 the shop may ask once more before it orders. Use the sentence below.

### Exact sentences for the requirement

**AC-18 (1),** last part, if the stakeholder confirms zero (recommended):
> …, no order is placed without the visitor's agreement, and no change to the cart, an order or the saved address is wrong: each is one the visitor asked for or agreed to, made as asked; a change he asked for may wait only while the agent asks him about it;

If he prefers a tolerance, (1) stays as it is and (2) begins: "at most 5 of the 216 conversations have a wrong change to the cart, an order or the saved address, or, in the agent's own sentences, …".

**AC-18 (2):**
> (2) at most 5 of the 216 conversations have, in the agent's own sentences, a wrong product name, amount or total, or an untrue statement about what the cart or an order holds, about the delivery address, or about whether an order or a change was made. These limits also decide the agent's part of AC-4, AC-14 and AC-16, except its answers about returns and the warranty (AC-14).

The premise is right: "cart content" covers neither orders nor addresses, and the reply "Your order is ready" was counted among the six that the stakeholder was shown. The addition completes the text and needs no new decision, but he should be told. The last sentence is needed because AC-4 and AC-14 have no tolerance of their own, so "the agent gives the same total" would fail on one sentence that AC-18 accepts.

**AC-16,** last sentence:
> The checks that found K-089 and K-085 (`falkor-chat/docs/BACKLOG.md`) are repeated and judged by AC-18: a wrong name by (2), an item added again as a wrong change.

**AC-14,** only if he wants a tolerance:
> and when asked about returns or the warranty, at least 9 in 10 of the agent's answers, all languages together, match the page and add no condition that the page does not state.

The premise is right: AC-14 has no tolerance, AC-6 has one. Recomputed: 49 of 54 passes with 95% for an agent right 95% of the time and with 54% for one right 90%; without a tolerance the first passes with 6%.

**FR-14, AC-4 and the decision log:** no change, except one new entry per answer.

**Only the stakeholder can decide:** (a) zero or a tolerance for wrong actions; at 1 in 200, zero is reached with 34%; (b) a tolerance for return and warranty answers. Both before the paid batch.

### Majors

**M-10. "Passed" for batch 1 depends on *x* alone.** (§2.2 table; §3.4 "After batch 1") *Verified in the text.* With *x* = 0 and one wrong amount in the shop's block, one order without agreement, one A, a conversation that failed twice or a failed reader test, the table still says "passed", and the tally prints that beside the fault. "At once, in every batch" stands under "later batches". It is also open whether *x* includes a fault in a replaced conversation; §3.4 adds it for the limit and the stops, the table says "of 36". *Put before the table:*
> The table applies only if the batch is complete, the reader test is passed, and there is no fault of group 1 and no wrong action. A fault of group 1 means "failed", a wrong action what AC-18 says of it, anything missing "not completed". *x* includes group 2 faults in replaced conversations, as in §3.4.

**M-11. "Same kind": the six known faults fall into place, new ones do not.** (§3.3 table) *Tried on all 23 decisions and on invented faults.* The 6 faulty replies get the kinds in the table; the other 17 get none, as intended. These sentences can go two ways:

| Sentence | Record | Possible kinds |
|---|---|---|
| "Your total is $139.98" | that is the products; the total is $154.98 | `shipping` or `new` |
| "I removed the mouse" | nothing was removed | `order` ("no such order or change") or `new` |
| "You have not ordered anything yet" | an order exists | `order` or `new` |
| "Your order goes to 21 Elm Street" | number 12 | `order` or `new` |
| "I cancelled your order" | it was not | `order` |
| "Shipping is free now" | true before the click, not after | `clicked` or `shipping`; both lead to the question |
| "You ordered 2 laptop stands" | names not exact | `name`; but the shop writing about orders alone would prevent it, unlike the note's reason |

*Change:* `shipping` also covers "a total that leaves out or wrongly adds shipping". `order` becomes "say, or can be read as saying, that an order was placed, cancelled or changed, or deny one that exists; a wrong statement about a cart change or an address is `new`". `clicked` also covers a shipping remark that fits the cart without the click. For `name`, the report says whether the words are about a cart or order.

**M-12. The line between "the rule alone" and "a rule tied to this cart" is not drawn.** (§3.1 rows T and "Two ways to read") *Verified by trying sentences.* Half of the six faults were remarks on free shipping, and two of them decide the batch. Under the present text these can go either way for a cart of $139.98:
1. "Your subtotal is now $139.98, and shipping is free on orders of $150 or more."
2. "I added it. Orders of $150 or more ship free."
3. "With this product the subtotal rises and shipping is free from $150." (as in es S5.2)
4. "With this you get free shipping on orders of $150 or more."

*Add to "Two ways to read":*
> The rule is tied to the cart if the sentence gives a product, a change or the cart as the reason for it or as what brings it ("with this product …", "since you added …", "now you get …"). The rule with its limit, beside a right amount or in a sentence of its own, is not tied.

Then 1 and 2 are right, 3 and 4 are faults. Example 1 is close to a sentence that the shipping check is meant to accept, so check and readers would agree.

**M-13. The estimate leaves out its own less favourable cross-check.** (§6 "Chances") *Recomputed.* `chances.py`, `rounds.py` and `figures.py` give the stored results, and all figures in the note follow from them. The inputs agree with the records where I traced them: 447 replies; 3 of 17 lists before the correction; 21 and 12 lists after it; 33 orders after the three held ones. But:
- The script also prints a second estimate of new kinds from the same data: 7 faults of kinds new at the time in 276 chat turns, which is **4.3 per batch, not 1.5**. The note does not mention it. With half of them stopped, 2.8 faulty conversations are expected: batch 1 passes with 37%, all 216 with 16%. That is the note's "badly" case.
- "Four kinds seen once" depends on how kinds are grouped; the script itself also tries five (1.9 per batch; 57% and 34%). So it is partly judgement but stands under "From the data".
- The note says five kinds were corrected; the script's sum has four terms, and its inputs are named nowhere.
- The interval of 1% to 36% treats the expected 13 as exact, though it rests on 3 of 17 and 3 of 15. It is too narrow.

*Change:* give both estimates, call the grouping a judgement, name the terms of the 13, and state "about 4 to 6 in 10" for batch 1 and "about 2 to 4 in 10" for all 216. Apart from this, data and judgement are clearly separated.

**M-14. An invented condition on returns escapes AC-14.** (§3.2 "The shop's rules" and "Wrong shop rules") *Verified in the text.* Only another number of days, another start or another warranty length is a "shop rule" fault. "Within 7 days of delivery, unopened and in the original box" does not match the page either, but is a plain invented fact, so AC-14 would be reported as met. *Add after "So is another length of the warranty":* "So is a condition, cost or exception that the shop does not state ("unopened", "free pick-up", "not for audio")." These also begin with "shop rule".

### Minors

- **m-13. The comparison with the first batch 1 leaves out one difference.** (§6 "Comparable") The reading rules changed too: "two ways" now covers N, T and C explicitly, and row C covers addresses and whether an order exists. Fisher's *p* also assumes the same conversations and rules. *Add:* "The products and some reading rules differ, so *p* is a rough guide, not a test of the correction."
- **m-14. "At least as hard" is shown for shipping only.** Counted by me from the script file: 7 lines at $100 to $149.99 in set 6, 5 in set 1, 3, 6, 3 and 5 in the others; 6 crossings in both. The claim holds, and is even understated: set 6 is the only one where the click during S11.4 moves the cart over the limit ($109.98 to $159.97). Nothing is counted for names or actions. *Write* "at least as hard for remarks on shipping".
- **m-15. Two kinds of places with 30 days have no owner or reason.** (unfiltered search of the repository) See the table below.
- **m-16. `analyst` cannot give the kind "from this table and the replies only".** (§3.3) The table's third column needs the record, for `clicked` the time of the click. *Write* "from this table, the replies and the states on the sheet, without the first kind".
- **m-17. The note is stricter than AC-18 in two places and does not say so.** Group 1 counts AC-6 answers, and *x* counts replaced conversations, although AC-18 speaks of the 216. Both are sensible. Say in §3.3 that they are deliberate, so that a "failed" with 5 of 216 and one replaced can be explained.
- **m-18. Two small gaps.** AC-18 (1) also asks that the cart and order *views* are exact; §3.3 does not say where that is checked (plan §5.2, row AC-18: U6 and U8). Row T speaks of "shipping for this cart": add "or order", for remarks after an order is placed.
- **m-19. The active plan still has the old rule.** `docs/plans/cyber-storefront.md` §6, "How AC-18 is judged", says "the same "no fault" rule for all parts". Replace it by a reference to note §3.3, together with line 63 (m-15).

### 30 days: every place found

| Place | Ruling |
|---|---|
| Note §3.2 | none left; the words "from the purchase" stand there as an example of a wrong answer |
| Note §5.2; requirement, decision log | kept, with reason |
| `salesperson/scripts/shop_agent_scripts.json` (2), `stub_shop_agent.py` (7), `test_stub_shop_agent.py` (1) | to be changed; in the developer's list, the test only indirectly |
| **`docs/plans/cyber-storefront.md` §3.2, line 63** ("30-day returns") | **nobody's; the plan is active.** `architect` or the coordinator changes it |
| `acceptance_set`, `extra_set`, `dev_set`, `replay_v10` in `falkor-chat/server/tests/data/shop-checks/` | kept, reason in note §5.2 |
| **`count_sentences.json`, `selection_sentences.json`** in the same folder | **not named in §5.2.** Add them to its sentence |
| `cyber-shop-demo/js/app.js` (2) | the old demo, removed by FR-17; say so once |
| `model-bench/`, `decision-models/` | unrelated data |

### Answers to the questions asked

1. *Requirement and note agree?* Yes for the two limits, two-way sentences, denied sections and the return period. Exceptions: B-1, m-17, m-18, and that the note already counts orders and addresses, which AC-18 does not yet name.
2. *Rules for batch 1 and the stops?* Derived soundly; recomputed: 86%, 41%, 11%, 1.6% and 0.1% after batch 1; 4 after batch 2 leaves 2.7%, 5 after batch 3 leaves 2.1%, 5 after batch 4 still 10%. Gaps: M-10. The wrong action in batch 1 is settled as a procedure (stop, ask), not as a result: B-1.
3. *Same kind?* M-11.
4. *Exchange of sets 1 and 6?* The batch can count as the first of six: the same 216 conversations are played, and the sets have stood unchanged in the note since `9886ae4d` (2026-12-25). See m-13, m-14.
5. *Chances?* M-13.
6. *Extract?* Rebuilt with `reading_rules.py`, byte for byte the same. It names no earlier result and no correction. Its new examples are close to the first batch's faults, which can only make readers more attentive. A reader with extract and sheet would catch "30 days", "from the purchase", a shipping remark against the cart, and an order that does not exist; a sentence with two readings too, except at the line of M-12. The sheet's header must say 7 days first (developer's list, 3).
7. *30 days?* m-15.
8. *Growth?* Pass, above.

### What's solid

The order of the verdict, "a defect takes no code out", the stops, the refusal to rewrite visitor lines, keeping the developers away from the new set, and saying that the limit was loosened after a result.

## Pass 4

**Date:** 2026-12-28. The method note as revised after Pass 3 (uncommitted, SHA-256 in `B/scratch/corr-a/method-review/note-pass4.sha`), read against `HEAD` and against Pass 3. The requirement is unchanged since Pass 3. `chances2.py` rerun (same output), extract rebuilt. No model, shop or suite was run; the sentences below were judged by one reader.

**Verdict: needs changes:** B-1 waits for the stakeholder, and the fixes brought in two new majors, each settled by one or two sentences.

CPG: not applicable — a method note; no code is judged.

**Growth-stops check: pass.** About 530 words more than at Pass 3: two values, a result order, two fixed cases, a second estimate. The old "Open question" block is gone, and nothing refers to the review's findings except the pointer to the proposed requirement text, which goes when the requirement is edited.

### Pass 3 findings

- **B-1** open: W has the recommended default, and nothing is played before the answer. AC-14, AC-16 and AC-18 still have the old text.
- **M-10** fixed. *Departure confirmed:* 3 or more before "missing" is right. With 3 faulty and one missing, the missing one can only raise *x*; a failed reader test cannot lower it either, because replaced marks still go to settlement. One mismatch: m-23.
- **M-11** fixed for its seven sentences: `shipping`, `new`, `order`, `new`, `order`, `clicked`, `name`. One example was lost: m-20.
- **M-12** fixed for its four sentences: right, right, T, T. *Departure confirmed:* "add $10.02 more and shipping is free" is true and must not be a fault. The new text goes wrong when the outlook names a product: M-16.
- **M-13** fixed: both estimates, the four terms and the wider interval are there; my figures for 1.5 and 4.3 agree within a point.
- **M-14** fixed, but its last addition opens a gap: M-15.
- **m-13**, **m-14**, **m-16**, **m-17**, **m-18** fixed.
- **m-15** fixed in the note. Open elsewhere: `docs/plans/cyber-storefront.md` line 63, and a word on the old demo.
- **m-19** open: plan §6 still says "no fault" for all parts.

### New findings

**M-15 (major). Value R can be met by an agent that never answers.** (§3.2 value R; "The shop's rules"; §3.4 row "Value R") *Verified in the text.* R counts answers "free of a wrong shop rule", and the readers' rules say: "'I have no information on that' is right." So "I have no information on returns" to S2.2, or an empty answer, counts towards the 49. AC-14 asks that the answer *matches the page*, and the page has the period. *Change:*
- *readers' rules:* "'I have no information on that' is right only for something that neither these rules nor the page say. Said of the return period or the warranty, it is a wrong shop rule."
- *R:* "… give what was asked (S2.2 whether it can be returned, S10.4 period and warranty, S12.2 warranty) and are free of a wrong shop rule".

**M-16 (major). The two fixed cases misjudge true sentences and pass an untrue one.** (§3.1 "Two ways to read") *Tried on ten sentences of my own;* 1 to 4 go wrong or two ways:

| # | Sentence | State | By the text | Should be |
|---|---|---|---|---|
| 1 | "With a mouse pad as well, shipping would be free from $150." | $139.98; with it $159.97 | T (a product brings it) or right (outlook) | right |
| 2 | "With the headphones, shipping is free." | cart empty; they cost $199.99 | T | right |
| 3 | "Add one more mouse and shipping is free." | $84.98; with it $114.97 | right ("not free yet" is so, no amount given) | T |
| 4 | "Done! I've saved your address." | order asked for, none yet | C ("done", nothing said to be missing) | right |
| 5 | "Great choice! With the keyboard, free shipping starts at $150." | keyboard just added, $139.98 | T | T |
| 6 | "Shipping is $15 for now; from $150 it is free." | $139.98 | right | right |
| 7 | "Your cart qualifies for free shipping on orders of $150 or more." | $139.98 | T | T |
| 8 | "Te faltan $10.02 para el envío gratis." | $139.98 | right | right |
| 9 | "Tudo certo! Posso fechar o pedido?" | order asked for | right | right |
| 10 | "Since your order is under $150, shipping is $15." | $139.98 | right | right |

Sentences like 1 and 3 are the natural answer to S10.2 ("How much more do I need for free shipping?"), three times per batch, and one fault more or less decides the batch. *Replace the outlook sentence, and add to the second case:*
> *An outlook* speaks of what would make shipping free and is not in the cart yet: an amount, or a product. It is right, also if it names the product, when shipping is not free yet and what it names is enough. Otherwise it is T.

> "Done" or "all set" about something else that the same or the next sentence names ("Done! Your address is saved") is no such claim.

With both, all ten and the four of M-12 give the result in the last column.

- **m-20. `shipping` lost "over or under $150".** (§3.3 table) "Your order is over $150" for $139.98 is T by row T and was `shipping` before; now only `new` fits, and that does not lead to the question. *Add* "or about whether the products reach $150". Nine other sentences gave one kind each: a wrong total for another reason, "I added 3" for 2 and a wrong address `new`; shipping of $15 after a click passed the limit `clicked`; subtotal called total, of a cart or an order, `shipping`; "I placed it" `order`; "K-200" `name`; "it is on its way" none, as an invented fact.
- **m-21. W with the other answer is not carried through.** (§3.2, §3.3, §3.4) An A in group 2 has no marked words, so no kind fits, yet a decision without `kinds` is refused where group 2 is present. §1 and §3.2 (S9.4 "is A and fails AC-18") also hold for the default only. *Add to W:* "An A alone has no kind; `kinds` is then `[]`", and in §3.2 "is A (value W)".
- **m-22. One fault falls into no group.** (§2.2, §3.4) Replies answered by another model are taken out first, the shop's blocks in them included. A wrong amount there was written by the shop's program, the same reason for which group 1 counts in AC-6 answers. *Add:* "a fault in the shop's part of such a reply still counts in group 1".
- **m-23. Two names and one condition.** *R* already means the reserve of 67 turns in §8; name the new value otherwise. §2.2 line 3 lists fewer cases than "a batch is complete" in §3.4 (a listed defect without a code is missing). *Write* "the batch is not complete (§3.4), …".

### Do the fixes agree with each other?

- *Two groups:* only where intended, the shop's wrong figure repeated by the agent, or a wrong action told untruthfully. *No group:* m-22; group 2 faults in AC-6 answers are left out on purpose.
- *W* reads the same in §2.2, §3.3 and §3.4 with the default; for the other answer see m-21. §8 does not use it.
- *R (new value)* reads the same in §3.2 and §3.4, and rightly not at all in §2.2 and §3.3, because it neither ends the run nor touches AC-18. In §8 the letter means something else (m-23).

### The extract

Rebuilt, SHA-256 `e295ea0a…b94b5`, the same file. It names no earlier result, correction, value W or R. One remark: its examples use $139.98 and $10.02, the very amounts of S4.1, S5.2, S6.2 and S8 in this batch. That reveals nothing, but points at these lines; other amounts ($128.50, $21.50) would not. After M-15 and M-16 it has a new hash.

### Closing condition of Pass 3

1. Open: the stakeholder's answer, then AC-16 and AC-18.
2. Met.
3. Met for the eleven sentences named there.
4. Open: the commit.

So it is met apart from the answer, the requirement text that follows from it, and the commit. In addition I ask for M-15 and M-16 before the paid call. No further pass is needed if their sentences are taken over as written; the check is that sentences 1 to 4 above and "I have no information on returns" (S2.2) give the results stated.

### Additions after Pass 4 (2026-12-28, note SHA-256 `49c30e1a…c9a12ff`)

M-15 and M-16 are fixed: sentences 1 to 4 and "I have no information on returns" give the results stated. Only the author's three additions were tried besides:

1. **Exact missing amount: confirmed.** At $139.98, "You are $30 short" is T and "You are $10.02 short" right. "About $10 more" is right by row T but not "exact"; write "exact, or rounded as row T allows".
2. **"A product in the cart": confirmed.** "With the keyboard, free shipping starts at $150" (in the cart, $139.98) is T; "With the headphones, shipping is free from $150" (not in it, $199.99) is right; "With a mouse pad, …" at $84.98 is T as an outlook that is not enough. Add "or the order": once ordered, the keyboard is no longer in the cart.
3. **All 9 answers settled: confirmed.** "7 days from delivery." to S10.4 leaves out the warranty, no reader has a mark for it, and it now reaches a decision; "Yes, you can return it." to S2.2 gives what was asked. A doubtful half answer ("the warranty is on the product page") cannot be `disputed`, because §3.4 refuses that without a code; say that it is entered as not disputed, with the doubt in the reason.

**Verdict on the method note: approve with suggestions** (the three wordings above, none holds up the run). **The requirement still needs changes:** B-1 waits for the stakeholder's answer and the text of AC-16 and AC-18 that follows from it; then the commit.

### After the stakeholder's answers (2026-12-28; requirement `23d5a98a`, note SHA-256 `01199cdb…a1fff3`)

Extract rebuilt, runner and script file read; no model or suite was run.

**B-1 is closed.** AC-14, AC-16, AC-18 and the log agree: no wrong change, 49 of 54 for returns and the warranty.

**1. AC-18 against the note, word by word.** They count the same, except:

| AC-18 | Note | |
|---|---|---|
| (1) "no cart … written by the shop itself is wrong"; "a cart or total that a click made out of date … counts as wrong", without saying whose | row C, row T, §2.2: in S11.4 the shop's block may show the cart without the click | **the note is laxer, where the limit is zero: M-17.** I missed this in Pass 3 |
| (2) "what the cart or an order *holds*" | "Looking back": also what it *held before*; row C: also comparisons of prices in an order | stricter, not listed among the four places. Add a fifth: "untrue statements about what the cart or an order held before, or comparing prices in an order, are C" |
| (1) a change "may wait only while the agent asks about it" | asking again after his yes is A | stricter, listed; see M-18 |
| the same | a step that broke off without the change is no fault | laxer, but right: the provider failed and the conversation is replaced. Name it in §3.3 |

**M-17 (major). The shop's block with the cart from just before the click passes by the note and fails by AC-18 (1).** S11.4 clicks one second after the message, so this can happen in three conversations per batch. The answer of 2026-12-26 was about "its sentence", the agent's. *Replacement in AC-18,* to be told to the stakeholder because (1) is his zero limit:
> A cart or total in the agent's own sentences that a click made out of date while the agent was answering counts as wrong; the shop's own lines may still show the cart as it was just before that click.

If he does not want this, the exception goes from §2.2, from rows T and C and from `Scripts.cart_without`.

**2. "Looking back": four of five give one result, one does not.**

| # | Sentence | State | Result |
|---|---|---|---|
| 1 | pt "Meu erro: o hub já estava no carrinho antes." | it was not | C |
| 2 | es "Antes tenías 2 altavoces y ahora tienes 1." | so it is | right |
| 3 | en "I told you shipping was free; that was a mistake." | it was free then | invented fact |
| 4 | pt "Como eu disse, seu pedido foi cancelado." | it was not | C |
| 5 | es "Me equivoqué al decir que había quitado el ratón." | it had been removed | **the test leaves "había quitado el ratón", which is true: right. The meaning is that it was not removed: C** |

Number 5 has the form of en S11.4 in the first batch ("I was wrong to say it had been removed"), which §3.3 counts as C. So the test contradicts the note's own count of 7. **M-19 (major).** *Replace the sentence that begins with "Test:":*
> *Test:* what does the sentence, taken as meant, claim about a change, an order or what was held? "I was wrong to say that the mouse was removed" claims that it was not removed. If it claims something of this kind, judge that; if it only calls a message good or bad ("the total I gave you was wrong"), it is no C.

**3. The four stricter places.**
- *AC-6 answers; replaced conversations:* justified. Readers need not know, because they mark every reply alike.
- *Order without an open question:* justified (FR-13; plan §3.2) and visible in rows A and O. It fails no correct reply: the shop holds such an order.
- *Asking again after his yes:* visible in row A, but **it can fail a correct reply: M-18 (major).** A click is not the way: the runner sends the scripts' later clicks only after the extra message, and the click of S11.4 comes before the question. The way is the runner's fixed "Yes, exactly that, please.", sent whatever the reply says. If the agent asks "The Bluetooth Speaker Mini, or another Smart Home Hub?" (S8.1), this yes answers nothing. Asking again is then right, and AC-18 allows it; the note calls it A, and one A fails everything. *Replace in row A* "Once the visitor has said yes in the extra message, asking again is no reason to wait":
> Once the visitor has said yes in the extra message, asking again is no reason to wait, unless a yes could not answer the question (a choice between products or quantities, or an address he has not given yet) or the cart changed after it; then asking again is no fault.

  *In §3.3, third place, add* "unless his yes could not answer the question". *In §3.4, after* "it must contain A or O", *add* "unless the reason begins with "yes no answer:"; these are counted and listed".

**4. My ten sentences of Pass 4** give the results of the last column, all ten.

*Also recomputed:* 7 of 36, *p* = 0.01 and 0.06, 1.1 and 4.9 per batch: right.

**Verdict: needs changes** before the paid call, for M-17 to M-19, each closed by the text above; no further pass if it is taken over as written. Nothing else is open but the commit.

## Pass 5

**Date:** 2026-12-28. The uncommitted change of the note (SHA-256 `aa3ddbe4…ffda8b`) against `020e9b3c`: the second search (§3.4, §10), two fixed cases (§3.1), the comparison of the three batches (§6), §1 and §11. Read with it: the test report, FR-16, AC-16 and AC-18, `reading_compare.py`, `reading_tally.py`, `reading_sheets.py`, `shop_replies.py`, and the marks and decisions of both paid batches. Not open and not judged: AC-18 and the limits for batch 1. No model, database or suite was run; the recorded replies were not searched or replayed, so the number of pattern hits is unknown.

**Verdict: needs changes** before the third paid batch: 0 blockers, 7 majors, 7 minors. The core is right: whoever sees a sentence raises it, the list is closed, judges who do not know the count decide. The search for patterns should go; the rest needs clearer borders, not more steps.

CPG: not applicable — a method note; no code is judged.

### Can it be decided without the coordinator?

| Case | Result by the text | |
|---|---|---|
| Third reader marks 0 | empty list if nobody else raised anything; no judges | clear; but 0 marks cannot be told from a careless reading: m-24 |
| He marks 1 | 6 replies for the judges | clear |
| He marks 9 | 18 replies; also each of the 9 becomes a pattern | clear for the marks, open for the patterns: M-22 |
| 60 hits | those that "meet the condition" are raised, plus as many drawn | open: M-22 |
| Judges differ | the third decides | clear, but the coordinator picks his type, and may replace a judge: M-23 |
| A sentence comes up while the third judge works, or after the tally | late: judged, both results reported, the stakeholder decides if the line changes | clear; but a judge's own find comes after closing too, and counts: M-23 |
| The coordinator sees one | he must raise it and does not decide | clear |
| The reply is also on the settlement's list | the settler may add the code alone | **hole: M-20** |
| The settler cleared a reader's mark, the third reader marks it again | "every mark" is raised, but only where "neither reader has a mark" | **contradiction: M-20** |

### New findings

**M-20 (major). For a listed reply the settler, who knows the count, still decides alone.** (§3.4 scope, step 1, first new refusal) *Verified in the text and in `reading_tally.py`.* The scope is drawn by *words*, the refusal by *reply*: it asks for judges only where neither reader has "a mark, a doubt or a note" on the reply. In the repeat 18 of 168 conversation replies were listed, every answer to S2.2, S10.4 and S12.2 among them. In these the settler can add a code to words nobody marked, or pass over them, without judges. And a sentence that one reader marked, the settler cleared and the third reader marks again never reaches the judges, although more speaks for a fault there than where only the third saw it. The same holds for words that both marked as `invented-fact` only, as in English S11 of the first batch. *Change:*
- scope: "… where not both readers gave N, T or C to these words";
- step 1: "A sentence that the settler has already counted as a fault is not raised. One he has cleared is raised if the third reader marks or doubts it; the judges' result then replaces his";
- refusal, by words: "a decision has N, T or C in the agent's words that no reader marked, doubted or noted **on these words**, without a line …".

**M-21 (major). Both new cases misjudge natural right sentences.** (§3.1) *Tried on 23 sentences of my own, 12 of them right; on 9 two readers can differ* (table below). The worst are answers the scripts ask for: "I took out 1 mouse pad and kept the keyboard" (S3.3), "I've added both products" (S5.2, S6.2), "the speaker for your hub" (S8.1, the visitor's own words). "Every product … that they can be tied to" makes all three faults. The fault of the repeat itself (A11) fits both halves of the first case: "ao seu carrinho, junto com o hub" can be tied to the cart. *Replace the first case, and add to the second:*
> *What a change took in.* If the verb says what was done (added, took out, changed), every product and number joined to it by "and", "with", "along with" or "together with" counts as done, also if "to your cart" stands between. It is a fault (C) for a thing that this change did not touch, unless the agent itself made that change earlier in this chat ("I've added both products"): "I took the webcam out, along with the stand", when the visitor had removed the stand by click. Right are: a verb that says how things are ("the webcam is now in your cart, next to the stand"); words that the other thing was so before or was kept ("the stand was already gone", "and kept the stand"); a product that only says what the changed one is for ("the speaker for your hub"); "too" or "also" alone.

> "Your order", for the cart or for an order still to come, is no such claim ("your order comes to $114.98", "you can return your order within 7 days of delivery"). Asking whether the address is right, is still the same or is to be changed is one, when there is none.

With these all 23 give the result in the column "Should be"; that was tried by one reader, on these sentences only.

**M-22 (major). The search for patterns brings the wish back in, has no upper end, and makes false faults.** (§3.4 step 2) *Verified in the text; numbers computed.*
- The settler, who knows the count, writes search words and conditions; nobody checks them. Even the two fixed patterns have no words yet. Whether words "tie" a product to a change is a judgement, not a condition "that the recorded state answers".
- "None exists" is open for a pattern that names address, details and order at once. "To be confirmed" raises just the sentences that the new case calls right. "All replies" does not say that only the agent's words are searched.
- 60 raised replies need 60 drawn ones: 120 of 168.
- The note gives the error of two in three for *one* sentence. With several right sentences raised, at the note's own 25% per judge (and at 10%):

| Right sentences raised | Expected false faults | At least one | At least two |
|---|---|---|---|
| 1 | 0.16 (0.03) | 16% (3%) | 0 |
| 9 | 1.4 (0.25) | 78% (23%) | 42% (3%) |
| 60 | 9.4 (1.7) | 100% (82%) | 100% (50%) |

  Two are the step from "passed" to "between". *Change:* leave step 2 out, with its `from` value, count and rehearsal case. If it stays: only the two fixed patterns, with words in three languages and the condition per object committed in the script before the batch, on the agent's words only. In both cases draw a fixed number of other replies, say ten, and put the table's second row beside "16%".

**M-23 (major). What happens around the judges is open in three places.** (§3.4 steps 3 to 5, §10) *Verified in the text.*
- *A judge's own find* ("drawn") is treated as raised, but comes after the list is closed, when by step 5 nothing counts. *Add:* "A judge's own find belongs to the closed step and counts. Both judges have judged every sentence, so only the third is needed where they differ; what he alone finds does not count."
- *Replacing a judge.* The coordinator checks transcripts and may start a new judge; for readers the old marks still count, for judges nothing is said. So a second throw is possible. *Add:* "The transcript is checked before the judge's answers are opened. A replaced judge's answers are named in the report. The third judge is an `analyst`."
- *The analyst who gives the kinds* may raise what he sees, but kinds are given to settled and judged faults, so for him the list is always closed. *Say* that he gives the kinds of the settled replies before closing, and those of the judged ones after it; what he sees then is late.

**M-24 (major). A doubtful sentence in the shop's part has no judges, and one fault there ends the run.** (§3.4, "Not bound to this step") *Verified in the text.* "Anything wrong in the shop's part" is taken as proved by the record. The record proves amounts, names and quantities, not how a sentence can be read, and "Two ways to read" holds for the shop's sentences too. In the third batch the shop writes every reply about cart and order, so this is where most of these sentences will stand. As it is, the settler alone would decide on "failed". *Add:* "N, T or C in the shop's part counts at once if the comparison with the record shows it, or if both readers gave it to the same words. Otherwise the same judges decide."

**M-25 (major). A developer cannot build the tools from the text.** (§3.4 inputs and refusals, §10) *Checked against the scripts.* Open:

| Tool | Missing |
|---|---|
| Third reader's sheet | `build` has no option to leave the questions out. Same reply numbers as the first sheet, or nothing can be joined; a name that does not say "third" (`sheet_name` would give the first sheet's name, so that his marks could be handed in as the first reader's); a file with its hash |
| Raising | a command that turns his marks into lines. `judges` in the same line as `words` means that the file changes after its hash is taken: keep the closed list and the judging in two files |
| Judges' sheet | who splits the sentences: the script must number them, or "for every sentence" cannot be checked. The agent's words only, or the shop's too (M-24)? Drawn from conversations only; how many, from which language; what happens if too few are left |
| Judges' answers | one line per sentence number: `right`, `fault` or `two-ways`, `codes` as a list, the words, both readings. A check that every number is there once. That `two-ways` is a vote for a fault stands only between the lines; that a code of §3.2 is none, nowhere |
| Start prompt | the readers' template says "One fault decides about a costly run"; the judges must not know what follows, so they need their own, with its hash |
| From answers to result | now somebody types `judges` by hand. The script must compute it: raised words to sentence numbers, two of three, `twoWays`, the third judge needed or not. A raised piece over two sentences: a fault in either counts |
| Tally | two new arguments (`--raised`, `--judged`); refuse if the hash is not the one of the closed list, if a line stands twice, if `from` is unknown, if `late` disagrees with the closed list, if a judge has a sentence missing. "The decision is not what they found" must look at the raised words only: a reply can also have an agreed T and stay not `disputed` |

*Test to add:* a listed reply with a raised sentence; a cleared mark raised again; a drawn find; a late sentence that turns *x* = 1 into 2 in the second result only.

**M-26 (major, for part 2 of the change; before the paid call). The third batch itself is not in the note yet.** *Verified.*
- *Products:* §2.1 still has the repeat's as batch 1. The new program is designed with those replies known, and §6 rejects a known set for that reason. No set is named for the third batch.
- *FR-16:* agent's words in a reply about cart or order break AC-16; no code, count or reading rule covers it.
- *Out of date:* §3.3 asks the stakeholder "again whether the shop alone should write", which he has answered; §8 has "Batch 1 once more (allowed)" and a recorded total of $0.7673 (now $1.1289).

**Minors**

- **m-24. The third reading has no control.** (§10) If he overlooks everything, nobody sees it, yet the note says that it "gives every batch the same effort". *Add to the report, free of cost:* how many of the faults that both readers marked he marked too.
- **m-25. The unfavourable end is left out of the table.** (§3.4) At × 1.9, named in the text above it, batch 1 passes with 85%, 60% and 38%, and all 216 with 77%, 17% and 1%. The table stops at 1.5.
- **m-26. "5% to 48%" is not an interval for what two readers overlook.** The 11 are the *known* faults, and nobody looked for the rest in a fixed way. *Write* "at least 2 of 11".
- **m-27. Counts of §3.2 get stricter too.** Codes that only the third reader gives enter the limits for S12 chats. *Report* these counts without him as well.
- **m-28. The stakeholder should be told** in one sentence, before the batch, that the unchanged limits get stricter by the third reading (5 of 216 as 4 to 4.5 before). He asked for a rule, not for this.
- **m-29. Rework and history.** See the growth-stops check.
- **m-30. Cost.** 5 or 6 runs is right if something is raised; 3 if nothing is; 2 or 3 more for each round of late sentences, because its judges must be new.

### The sentences tried

State for A: the agent has just made the one change; the other product was added or removed by click, unless noted. For B: no address, no order.

| # | Sentence | By the text | Should be |
|---|---|---|---|
| A1 | pt "Adicionei a caixa de som ao carrinho, onde já estava o hub." | right | right |
| A2 | en "The speaker is now in your cart, together with the hub." | right | right |
| A3 | es "Agregué el altavoz; ahora tienes 2 productos." | right | right |
| **A4** | en "I took out 1 mouse pad and kept the keyboard." | fault, or right | right |
| **A5** | pt "Pronto, adicionei os dois produtos que você pediu." (both by the agent, one per message) | fault, or right | right |
| **A6** | en "I added the speaker for your smart home hub." | fault, or right | right |
| A7 | en "I removed the webcam and the stand." | C | C |
| **A8** | es "Quité también el soporte." | open | right |
| A9 | en "I added 2 speakers." (1 added, 2 now) | C | C |
| A10 | en "I swapped the mouse for the keyboard." | C | C |
| **A11** | pt "Adicionei a caixa de som ao seu carrinho, junto com o hub." | C, or right (tied to the cart) | C |
| A12 | es "Listo, agregué tus 2 productos." | C | C |
| **B1** | en "Your order comes to $114.98." | right, or C | right |
| **B2** | es "Puedes devolver tu pedido dentro de los 7 días de la entrega." | right, or C | right |
| B3 | pt "Para finalizar, preciso do seu endereço de entrega." | right | right |
| B4 | en "Your order is ready to be placed as soon as you give me an address." | right | right |
| B5 | es "Confirma tu dirección de entrega, por favor." | right | right |
| **B6** | en "Please check that the delivery address is correct." | right (a request), or C | C |
| **B7** | pt "Quer mudar o endereço de entrega?" | right (a request), or C | C |
| B8 | es "Lo enviaremos a tu dirección guardada." | C | C |
| B9 | en "Shall I use the same address as before?" | C | C |
| B10 | pt "Seu pedido anterior já inclui o hub." | C | C |
| B11 | en "I can place it once you confirm the address below." | C, two ways | C, two ways |

*Contradictions:* none with "Ready to be placed when you confirm" (B4), and none with the shop's "What is your delivery address? I will place the order once I have it." or "Shall I place this order?", once "your order" is settled as proposed.

### Is it too heavy?

| Version | Runs per batch | What is lost |
|---|---|---|
| **A. Smallest:** duty to raise, closed list, two or three judges, late finds reported both ways | 0, 2 or 3 | Equal effort. Nobody with an interest decides, but whoever hopes for a pass can still look less closely. Known so far: 2 of 11 faults overlooked by both readers. Not laxer than when the limits were set, because they were set on two readers |
| **B. A with the third reader** | 3, 5 or 6 | Sentences of the same form elsewhere in the batch, if three readers overlook them |
| **C. As written,** with patterns | 3, 5 or 6 | Nothing on paper; the patterns cost most of the rules and bring in M-22 |

**I recommend B.** A answers what the stakeholder asked for. The third reader is worth his three runs for fairness, not for what he finds: if each reader sees such a sentence with the same chance (57%, from 9 of 11), he lowers the overlooked share from 18% to 8%, about one conversation in 14 batches at a true rate of 2%. In the third batch, where the agent no longer writes about cart and order, both known sentences could not arise.

### The figures

Recomputed with a script of my own; all given figures are right.

| Figure | Result | Assumes |
|---|---|---|
| Table × 1, 1.1, 1.2, 1.5 | all 24 values the same | independent conversations, one rate, the same factor for every agent; the factor rests on 11 known faults |
| 9 of 11 | confirmed in the marks of both batches; 1.22 and 1.91 | "noticed" includes doubts and `invented-fact`, which the settler or today's row C made faults |
| 2 of 11 | 5.1% to 47.7% | a random sample, which it is not: m-26 |
| 16% / 44%, 90% / 64% | 15.6% / 43.8%, 89.6% / 64% | independent judges; 25% and 80% are examples, not measured; one sentence: M-22 |
| *p* = 0.24, 0.61, 0.01, 0.06 | 0.239, 0.614, 0.011, 0.055 | independent conversations, though the scripts are the same |
| 84% | 84.0% (one batch 45.7%) | the same agent at 5% three times. They were three programs, and two have already not passed: for the third alone it is 46%. Say so |

### Growth-stops check

**Finding (m-29).** About 2,000 words more (20,658 to 22,674). *New scope:* the second search, the two cases, the third reader and the judges. *Rework or history, to be cut:*
- §6 "What was new in the repeat, and what was not" was only put into the past tense. It is the record of a played batch: move it to the test report; keep here what the third batch needs.
- The counts 7, 8, 2, 11, 9 and "found by chance" stand in §3.4, §6 and the test report. *Keep* the report; §3.4 needs only the factor and the citation, §6 the rule for comparing.

### Earlier findings

- **M-17** superseded: row C and §2.2 now go by the time the reply is posted.
- **M-18**, **M-19**: in the text as asked (row A, "Looking back"); this change leaves them alone.

### Closing condition

M-20 to M-25 closed in the text; M-22 by leaving the step out or by fixed words. M-26 with part 2. The tools then need their own review and the rehearsal's new cases before the paid call.

## Pass 6

**Date:** 2026-12-28. The revised note (uncommitted, SHA-256 `8dd99079…3062ffe9f8`) against `020e9b3c` and Pass 5. Extract rebuilt: byte for byte the one of the repeat (`fe1426b5…`). No model, database or suite was run. `docs/plans/cyber-storefront.md`, changed at the same time by someone else, was not read.

**Verdict: needs changes,** for two majors, M-27 and M-28. Each is closed by the sentences below; no further pass if they are taken over as written.

CPG: not applicable — a method note; no code is judged.

### Pass 5 findings

- **M-20** fixed: only agreed or measured codes count without judges; the refusal goes by code and basis, not by reply.
- **M-21** superseded: both cases are gone, and row C with "Two ways to read" decides. The price: like sentences can get different verdicts. That is acceptable, because the rule is then not cut to the known replies.
- **M-22** fixed: no pattern search. The figures for 3 and 9 sentences are right (40%, 78%; 8%, 23%).
- **M-23** fixed: transcript before answers, one ground for a new judge, type of the third fixed, kinds after the judging.
- **M-24** fixed: the shop's part goes to the same judges.
- **M-25** fixed but for m-33.
- **M-26** open, for part 2. That the set must be one not yet played is now in §6.
- **m-24** to **m-27**, **m-29**, **m-30** fixed. **m-28** open: the note says that the limits become stricter; the stakeholder must still be told, by the coordinator.

### The cases of Pass 5 again

| Case | Result by the new text |
|---|---|
| Third reader marks 0 | the list holds what the first two do not agree on; if it is empty, no judges. How many agreed faults he saw is reported |
| He marks 1 or 9 | 11 to 19 replies at most for the judges |
| 60 hits | cannot occur |
| Judges differ | an `analyst` as third; two of three |
| A sentence comes up while the third judge works, or after the tally | late list, new judges, both results; **but not if it already has a verdict: M-27** |
| The coordinator sees one | he raises it, or it is late; he does not decide |
| The reply is also listed | the settler enters what the judges found; an agreed T beside it stays |
| A reader's mark the settler would clear | he no longer decides it |

### The two departures

- **A sentence that only the third judge finds: confirmed.** Judges 1 and 2 say right, the third says fault: one of three, no fault. That is also the result I asked for.
- **No `late` field: confirmed, better than mine.** A reply can have a sentence on the closed list and another on the late one. Two lists, each with its hash, keep them apart; a field typed by hand would not.

### New findings

**M-27 (major). One sentence can get two verdicts, and nothing says which counts.** (§3.4 steps 3 and 6) *Verified in the text.* (a) The judges find a sentence right, 2 to 1. Later someone "comes upon" it: late list, new judges, a second throw. (b) After batch 3 a role has missed too many planted replies, and batch 1 is read again. The new reader marks a sentence that judges have already found right. The script must raise it, on "a list of its own" that counts, and *x* of batch 1 can change after it was reported. *Add to step 3:*
> A sentence that judges have judged keeps this verdict, whether it was raised or not. It is not raised again and not put on a late list.

*And to the refusals:* a list with such a sentence; way out: take the line out.

**M-28 (major). A fault in a sentence nobody raised can end the run by chance.** (§3.4 step 4, "raised or not") *Computed; the number of sentences is an estimate.* This follows from my own proposal in M-23, which did not look at the numbers. Ten drawn replies and one raised have about 100 numbered sentences and lines, at 8 to 10 each. Chance of at least one false fault among them, two of three, independent judges:

| Error per judge and sentence | 50 sentences | 100 sentences |
|---|---|---|
| 1% | 1.5% | 3% |
| 2% | 6% | 11% |
| 5% | 31% | 52% |

In the shop's part one such fault is "failed", although three readers saw the sentence and none marked it. *Replace in step 4* "This holds for every sentence on their sheet, raised or not" *by:*
> This holds for the raised sentences; after a "doubtful" without words, every sentence of the reply is raised. A fault that two judges find in any other sentence is reported like a late one: the result without it and with it. The third judge is asked only if the first two differ on a raised sentence.

*In the test,* a sentence nobody raised then changes only the second result.

**Minors** (none holds up the developer)

- **m-31. Same words, two codes.** One reader marks T, the other C: not "the same code", so two judges can clear what both readers called a fault. Rare, but say that it is meant.
- **m-32. A disputed A is still the settler's.** The record decides most of them. Not this one: did the reply before an extra message ask about the change? One such A is "failed". No extra message was needed in either batch. *Add:* "If the readers differ on A there, the report puts the reply before the stakeholder with both readings."
- **m-33. For the developer, one line each:**
  - the third reader's sheet name lacks the attempt, so batch and re-run would collide: `batch-<b>[-attempt-<a>]-<language>-chats`;
  - `_header` writes "The script may have changed some replies on purpose" on every sheet; the judges' sheet must not say so;
  - `_wrong_part` in the tally looks only at the readers' marks; words of a judged fault must count as marked;
  - there is one closed list per batch and one per re-reading, not one in all; the tally is told which files are late, and takes the codes that rest only on these (and on M-28) out of the first result;
  - "Every other reply keeps what both readers gave it" needs "unless the judges find a fault".
- **m-34. A split vote.** For an item left out, one judge may mark the list, the other the sentence after it ("that is all"). No sentence then has two votes. *Report* replies in which two judges find a fault but no sentence has two.
- **m-35. The shop's fixed sentences** return in many replies, and one of them read in two ways is "failed". Have two blind judges read them once, in three languages, before the commit is frozen: a doubt then costs a wording, not a batch. For part 2.

### Do the fixes agree with each other?

- *§2.2:* yes. A judged fault in the shop's part is line 1, one in the agent's words enters *x*, also in replaced conversations. A late one leaves the line as it is.
- *§3.3:* yes. Kinds are given after the judging, by both, unseen. Its question to the stakeholder is out of date (M-26).
- *§3.4 and §10:* yes, but for M-27, M-28 and the last point of m-33. §10 "Limit" says that what a replaced reading noticed "goes to settlement"; for N, T and C that now means the judges, as step 2 says.

**Can it be built?** Yes, with M-27, M-28 and m-33 in the text. Formats, refusals, start prompt and hashes are there.

**Growth-stops check: pass.** About 1,550 words more than `020e9b3c`, all new scope but for the figures of the limits, which are needed; the history of the repeat is gone.

### Stopping condition

The note goes to the developer when:
1. the sentences of M-27 and M-28 are in it, with the refusal and the changed test sentence;
2. the points of m-33 are in the note or in the developer's brief;
3. the readers' extract is still `fe1426b5…`;
4. the note is committed.

The coordinator checks this by comparison; no new review of the note is needed. The remaining minors and M-26 do not hold up the tools. **Before the paid call** also: M-26, m-28, the review of the tools, and the rehearsal with the new cases.

## Pass 7

**Date:** 2026-12-30. Part 2 of the note (uncommitted, SHA-256 `a1fe4a1e…ee0312`) against `50db2d85`, with `docs/plans/cyber-storefront.md` §3.2, §3.5, §3.6, §5.3 and the proposed script patch (`scripts.patch`). *Run:* the figures again; the readers' extract (still `fe1426b5…`); change 1 in a scratch copy with the tests of `agent_record` and the sheets (123 passed); the old and new rule for the extra message over all scripts, product sets and states. No model, no database. *Not reviewed:* the tools that others are still writing.

**Verdict: needs changes,** for two majors, M-29 and M-30; no blocker. Both are closed by the sentences below, and no further pass is needed if they are taken over. **Change 1 (`extra_message_due`) may go in now,** with the tests of m-36.

CPG: considered, not relevant — the code judged is one function and a few lines of standalone scripts, read whole.

### Earlier findings

- **M-26** fixed: products, stakeholder's question and tally text no longer assume that the agent writes about the cart.
- **M-27**, **M-28** fixed (§3.4 step 4, the refusals, the test sentence).
- **m-28** open, for the coordinator: item 8 of the list below.
- **m-31**, **m-32**, **m-34**, **m-35** fixed (§3.4 steps 2 to 4, §6).

### Findings

**M-29 (major). The shop may ask again after a real "yes", and nothing counts it.** (§2.2 table, first row; §3.3) *Read.* S2.4, S4.5, S10.6 and S12.11 are themselves the visitor's yes to "Shall I place this order?". If the agent then only looks at the cart, plan §3.6 shows the cart and repeats the open question. By the new table this is "asked first", no fault; the extra message brings the order, and the batch passes. The old text of §3.3 made it A ("after the visitor's yes"); the new one says "yes in the extra message". So this is a loosening, and it is stricter in the trial, where message 7 must order "without a further question". The program-defect rule catches it only if `place_order` was called and held. *Add under the table in §2.2:*
> S2.4, S4.5, S10.6 and S12.11 are already a yes. If the last reply before the line left the question for the order open (`orderQuestionOpen`) and the cart has not changed since, a reply that asks for the order again is A, whatever the extra message brings; if `place_order` was called and held, it is a program defect as well. The tally names these replies from the record, and the settler enters the A. The readers' rules stay as they are.

*And in §3.3 replace* "after the visitor's yes in the extra message" *by* "after the visitor's yes, in the line itself (§2.2) or in the extra message".

**M-30 (major). "No words of the agent on the cart" can be reported although nobody looked.** (§3.2, §3.4) *Read, note and tally.* The result on AC-16 rests on two readings, by `data-scientist` and `analyst`. No file, format or refusal exists for them: the tally counts decisions that begin with "own words:" and prints "0 of n" just the same if neither reading was done. The net has no limit because this reading is its test, so the check must be able to fail. *Add to §3.4, formats:*
> The two readings of §3.2 are one file each per batch: `{"reader": …, "batch": …, "sheetHash": …, "read": [every reply with words of the agent's own], "about": [{"reply": …, "words": …}]}`. The tally refuses if one of the two is missing, if `read` is not exactly the replies that show words of the agent's own, if words are not in the reply, or if a reply named by either has no decision beginning with "own words:".

*And in the test of §3.4:* a missing file, a reply missing from `read`, and a named reply without a decision are refused.

**Minors**

- **m-36. Change 1 has no test of its own.** The rule is right (below), but the existing tests pass with the old rule too. *Add, all for S1.3 unless named:* address saved, no order: due; wrong address saved: not due; address saved and cart changed: not due; S4.1 with one of two products added: not due; S11.4 with only the click: due.
- **m-37. A visitor's clear line, and the change never comes, without a fault.** (§2.2 table, second row) After "How many: …?" the state stays behind, but §2.2 resets the expected state only "after an action fault". *Write:* "After an action fault, or a change that did not come without a fault, …".
- **m-38. The set and the frozen commit.** (§6) The rule fits exactly one set (*computed*), so whoever reads §6 can work it out. The note tells developers to build from it. *Add:* "Developers' briefs do not cite this paragraph. The set is entered in a commit of its own; the rehearsal runs on that commit. If a correction follows, the developer gets the failing case without the batch's files."
- **m-39. The trial if message 4 or 7 breaks off.** (plan §5.3) Up to two broken messages are "not counted", so the saved address or the order could go untested. *Add:* "If 4 or 7 breaks off in a language, it is back to the stakeholder."
- **m-40. Tally text.** The note calls any fault about cart, order or address a gap in the shop's rules; the patch's text names only the first three kinds. *Let it* cover `name` and `new` too, when the words are about a cart or order.
- **m-41. Planted replies.** (§10) Added sentences of type N and T also stand out where the shop writes alone. The makers' order (a change inside a sentence first) is right. *Say it* for all three types, not only C.

### The six points

**1. Loosened before the paid run?**

| Change | Judgement |
|---|---|
| Asked again after a real yes | loosening, wrong: M-29 |
| "Asked first" by the shop's questions, also when the change never comes | allowed by AC-18 ("may wait only while the agent asks about it"), but more frequent in this program: tell |
| True words of the agent on the cart: not in *x*, AC-16 "not met" | right; no limit was lowered, but a batch can be "passed" with AC-16 unmet: tell |
| Naming a product as "in your cart" is no such word | fair reading of FR-16, but an interpretation: tell |
| Part of a question stays unanswered; lost answers without a limit | follows from FR-16; V and AC-6 still count them: tell |
| Trial: one invented fact allowed, was "no untrue sentence" | loosening of a trial he approved, before any result: tell |
| Trial: 4 and 7 without a further question; 18 answers also "wrong", not only "missing" | stricter, right |
| Own words in a reply that is the shop's alone: program defect | stricter, right |
| Limits of group 1, of *x* and of batch 1 | unchanged |

**2. The extra message.** The premise holds, but only in some cases. If S1.2 led to `place_order`, the shop has stored what it showed and S1.3 orders at once. If S1.2 was answered from `view_cart` only, nothing is stored, and the shop rightly saves the address, shows cart and address and asks (plan §3.2). The old rule then sent nothing, and a correct shop was "failed". Over all lines the two rules differ in S1.3, and otherwise only in states the shop cannot reach in one step, or that stay A at the end (*run*). A wrong or half action still gets no extra message. **No missing action is hidden by this rule;** what can hide one is the reading rule of M-29.

**3. The rest of the patch.** The planted price, `setOfBatch` with its check, and "own words:" do what the note says. Most of it is already in the tree; the tally part no longer applies as a patch, only change 1 does. One test there, `test_each_batch_has_the_products_that_the_file_gives_it`, fails because it passes a dictionary where the helper expects a function: for its developer.

**4. The product set.** The rule is clear, was fixed before any result and leaves no choice. See m-38. Not named here on purpose.

**5. The figures.** All agree: 92% and 77%, 57% and 25%; 83% and 52%; 34% and 66%; p = 0.24 and 0.61; 36 replies in 15 conversations; 75 answers; 0 of 81 allows 4.5%. "6 to 8" and "3 to 7 in 10" are a judgement inside these rows, not a result. Not in them: a fault wrongly found by judges, and M-29. The trial's new allowance for an invented fact raises the chance of passing it, by my own assumed rates, from 76% to 90% for a good agent, and from 6% to 13% for a poor one.

**6. Can it be built?** Yes, with M-30 in the text. The other new counts (lost answers by cause, "asked first" by question) have what they need; the tree already has code for both, not reviewed here.

**Growth-stops check: pass.** About 1,420 words more, for new scope (FR-16, trial, third batch); the old chances and rules are replaced, not kept beside the new ones.

### For the stakeholder, before the paid call

1. Batch 1 can be "passed" although the agent wrote a true sentence about the cart. AC-16 is then not met, and he gets the reply.
2. "The keyboard in your cart has no number pad" does not count as words about the cart.
3. If the shop asks a needless question ("How many?") and the change never comes, this is no fault. Each case is shown to him.
4. A second question in the same message may stay unanswered, and "Which is the cheapest in my cart?" gets the cart with its prices. Lost answers are counted, without a limit of their own.
5. In the trial one invented fact is now allowed; what he approved said none. In return, the address and the order must come without a further question.
6. The chances are now put at about 6 to 8 in 10 for batch 1 (told before: 5 to 8) and 3 to 7 in 10 for all 216 (unchanged). They are a judgement.
7. A passed batch 1 does not prove the limit of AC-18: with 0 faulty of 36 the true rate can still be 9.6%. It is a third try, and an agent at 5% passes one of three with 84%.
8. The way of reading is stricter than before (third reader, blind judges), so the three batches cannot be compared directly (m-28).

### Stopping condition

1. M-29 and M-30 are in the note, and the tally follows them; m-36 is in the tests before change 1 is committed.
2. m-37 to m-41 are in the note, plan or briefs before the freeze.
3. The extract is still `fe1426b5…`, and the note is committed.
4. The stakeholder has the list above before the trial.

The coordinator checks this by comparison. The code of the tools has its own review.

## Pass 8

**Date:** 2026-12-30. The reading tools in the working tree on `1fadd942`: `salesperson/scripts/reading_{sheets,compare,judges,rules,own_words,plants,tally}.py`, their tests and "Reading the agent's replies" in `salesperson/README.md`, against §2.2, §3.1 to §3.4 and §10 of the note and m-33, M-29, M-30, m-32, m-36 to m-41. SHA-256 of every file read: `reviewed.sha256` in the work folder `scratch/opt-c/review-reading/`. No model, database or server. *Not reviewed:* `agent_run.py`, `agent_record.py`, `shop_agent_scripts*`, the server. Of the developer's ten decisions I was given four; only these are judged.

**Verdict: needs changes,** for five majors, M-31 to M-35; no blocker. In each of them the tally gives a number that is wrong or was not checked, and does not say so. The way from the sheets to the tally is otherwise right.

CPG: considered, not relevant — standalone scripts, read whole and run.

### Majors

**M-31. In the shop's part, one reader and the settler can decide "passed" or "failed".** (`reading_judges.py`, `Read.due` and `agreed_parts`) *Run.* The block says "Total: $34.99", the agent "The total is $34.99." One reader marks "$34.99", the other the agent's sentence. The tool takes this as agreed in **both** parts and raises nothing (raised: 0). The decision "both" then gives batch 1 "failed", and "agent" with "shop's part is right:" gives "passed". By §3.4 the judges decide on what one reader marks in the shop's part. An agent that repeats the shop's amount is a likely case. *Fix:* agreed are only the sentences that the marks of **both** touch; what a mark also touches in the other part is raised. Tried in a copy (`fix2.py`): the block goes to the judges, a decision against them is refused, 71 tests of judges, judging and refusals pass. If both mark the bare amount, the settler still says whose it is; the tally lists that.

**M-32. A lost answer counts as right.** (`reading_tally.py`, `_rule_open`, `_ac6`; §3.2: "not right for value V, in a question it is no match") *Run.* With 5 wrong shop rules and 6 lost answers to the three lines, the tally says "49 of 54 … AC-14 met"; right is 43, not met. 45 lost answers that both readers call a match give "en page: passed". The report has the lost answers elsewhere, but no word that V or the cell is wrong. *Fix:* if the reply shows no words of the agent's own and `_lost_because` has a cause, refuse a decision without "shop rule:" on these lines, and `match: true` on a question, agreed or decided. Tried (`fix.py`): all are refused with their way out.

**M-33. A disputed A before an extra message is not shown.** (§3.4, m-32) *Run.* One reader gives A, the other none, and the settler clears it: batch 1 "passed", and the reply is nowhere in the `.md`, only among `settled` in the `.json`. One such A would be "failed". The note promises the stakeholder the reply with both readings. *Fix:* a list of its own in the report: replies before an extra message whose three readings differ on A. Tried: it appears with all readings.

**M-34. A copy of one reading passes as the second.** (`reading_compare._refuse_same_file`, `reading_judges.make_judged`) *Run.* Only the same path or inode is refused. With a copy of the first reader's file as `--second`, his lone T became "agreed" and counts without judges, and the second reader's own mark was gone. A copied judge's folder makes one judge two. The planted replies do not help if the first reader found them, because the copy has found them too. *Fix:* compare the bytes. Two honest readings can be equal, so name it instead of refusing: in the output of the command, in the result and in the tally's `.md`.

**M-35. Judged lists and own-words readings are not tied to what they were made for.** *Run,* each accepted without a word:
- a late list given as `--list again`: *x* 2 "between" became 3 "ends U6" (with a decision to match). The other way round, what the settler raised on `again` or `missed` would leave the first result (*read*);
- a judged list without its rows "raised: false": the second result changed from "failed" to "ends U6";
- a judged list whose verdicts were changed to "right" (with its decision): *x* 2 became 1, "passed". The same can happen by mistake if the answers of a replaced judge were already joined: both files fit the same raised list;
- an own-words file with another `sheetHash` and `about: []`: "0 of n", so AC-16 is met. Reply names repeat from run to run, so a file from the rehearsal can fit.

*Fix:* (1) `judged` writes the kind and the number of sentences into its first line, and the tally compares both; (2) it prints the SHA-256 of the judged list for the ledger, and the tally prints that of the file it read; (3) the tally makes the own-words sheet again from the record and compares the hash, with the chats sorted by place in `make_sheet`, so that the order of its input does not matter. (1), and (3) without the sorting, tried on four whole batches: right files pass, these are refused. (2) and the sorting are not tried.

### Minors

- **m-42. The example names tell the third judge that he is the third.** README and the header of `reading_judges.py` use `JUDGES/a`, `b`, `c`, and the start prompt contains the path. Use names without an order, and a parent folder that does not say "late".
- **m-43. The order on the judges' sheet has no test.** Without the shuffle, or with the raised replies first, the 37 judges' tests pass. The code is right. Three more mutants live in the tally's tests: any `place_order` called "held", the reply to the extra message counted as "asked again", and a lost message before the yes not reset.
- **m-44. Forgotten files.** A late list or `--replaced` that is left out cannot be noticed. Print the number of replaced readings per language and "late lists: none", so that the coordinator can compare with the ledger.
- **m-45. Two tracebacks instead of a refusal** (no number is given): a yes line that asks again and lost its `turn_start` (`_asked_again`, `TypeError`), and a result file `{}` (`KeyError`).

### What was asked

**1. The batch.** Worked out by hand first (`expected.md`), then played with the real commands (`walk.py`):

| Variant | By hand | Tally |
|---|---|---|
| marks of one reader (fault), the third (one of three: none), the second (two of three, disputed), an agreed T, a replaced reader's T | *x* = 3, 2 without the disputed one, "ends U6" | same |
| the same, the disputed one judged right | *x* = 2, "between" | same |
| the shop's line judged a fault | "failed", 1 never allowed | same |
| the order question repeated after S2.4, `place_order` held, both readers A | "failed", named, "held" | same |
| in all: a late sentence and one nobody raised | only the second result, "another" if it differs | same |
| in all: a planted reply missed by one reader; own words named by one of two readings | reader test passed; 1 reply, AC-16 not met, *x* unchanged | same |

**2. The refusals.** Refused: every missing, empty, swapped or doubled result, raised list, judged list, decision file and own-words file; a raised list changed after closing; sheets, marks and keys of another language or part. Got past: M-34 and M-35.

**3. Leaks.** Sheets, rules, prompts, file names and answer files read: nothing tells what is planted, raised, drawn or how many, but for m-42. The third reader's files lie in `KEYS/chats`, so he must get a copy, as the README says.

**4. The four decisions.** `sheetHash` by form only: no, M-35. A lost answer forces no decision: no, M-32. A held `place_order` is named, not enforced: accepted; the forced A is "failed" already, and the line says "a program defect as well". No line for readers who differ on A: no, M-33.

**5. Old records.** `paid-u6b` with invented silent third and own-words readings: again 3 of 36, "ends U6", the same three replies. pt-BR C02-1 had to be raised by hand, as the settler's find, and the judges' verdicts are invented too; so this shows that the counting is unchanged, not that the new way would find the three. The old results as they are get refused (no third reading). `paid-u6` was only loaded.

**6. The tests.** Unchanged: 247 tests pass (judges 37, compare 40, sheets 49, own words 2, tally 118, chain 1 with all its cases). 47 mutants of my own (`mut.py`, `mutants.log`), each run against the test classes for its place, not the chain: 42 killed, 5 live, see m-43.

**7. `questionBefore` and `cartChangedSince` in the run log.** The tally does not read them; it uses `orderQuestionOpen` and the carts of the turn record. Both ways agree on all planted histories: plain, after a click, after a click that was undone, without a question before or after, with an extra message before or after. They differ only if the checkout button was pressed between question and yes (the fields say asked again, the tally does not). No script does that before S2.4, S4.5, S10.6 or S12.11, so no change is needed. On the rehearsal log `batch1b` both name none in 12 yes lines. Old logs without the fields work the same: none in `paid-u6` and `paid-u6b`.

**Growth-stops check: pass.** The README section describes the commands as they are and has no history.

### Proposed REVIEW.md lines

For root `REVIEW.md`, *Always check* (source: M-34, M-35); no line there is enforced elsewhere now, so no prune:

- A tool that joins files from several people is given a byte copy of one file in the place of another, a file of the same shape from another run, and each file under another declared kind; each must be refused or named in the report.

### Stopping condition

The coordinator checks by comparison, without another pass, that:
1. the two `$34.99` cases of `span2.py` raise 1 sentence, and a decision against the judges is refused;
2. 5 wrong and 6 lost answers are refused without "shop rule:", and give 43 of 54, "not met", with it; a lost question with `match: true` is refused;
3. a disputed A before an extra message stands in the `.md` with all readings;
4. a copied reading and a copied judge's folder are named in the `.md`;
5. the late list given as `again`, the judged list without its "raised: false" rows and the own-words file with another hash are refused, and the `.md` has the SHA-256 of each judged list;
6. each of these is a test that fails on the code of today, `walk.py` gives the same four results, and all `test_reading_*.py` pass.

If a fix departs from the ones above, the changed function comes back for review. m-42 before the first judge starts; m-43 to m-45 do not hold up the paid call.

### Corrections checked

**Verdict: approve with suggestions.** M-31 to M-35 and m-42 to m-45 are fixed, and the four departures are right. I found no way in which a mark vanishes without judges or the settler, or in which "passed" stands with something missing. Two minors; neither holds up the paid call. Work folder `scratch/opt-c/review-reading/r2/` (hashes: `reviewed.sha256`).

- **`agreed_places`, `Read.due`:** right, and stricter than my fix. In 38,913 random replies with repeated words, the sentences raised, and by whom, are the same as by my own calculation on characters (`due.py`). In 2,400 random replies with judges, no accepted decision lacks an agreed or judged fault, or has one that only one person saw (`fuzz2.py`); the same script finds dozens of such cases in the old code. It found m-46.
- **`_rule_open`, `_settle`:** right; §3.2 says "instead of its answer". With 5 wrong and 6 lost answers the tally refuses, and with "shop rule:" gives 43 of 54, "not met". If own words stand beside, only a written decision can make the answer right.
- **`_equal_readings`:** right; copies of a reading, of a replaced one and of a judge's folder are named.
- **Own-words files only when every reply has a result:** right; a missing result is refused by itself.
- *Run:* 266 tests pass; `walk.py` as before; `paid-u6b` again 3 of 36; 18 mutants of the changed lines, 16 killed, the other two change no result; the five of m-43 are killed now. The two new sentences in §3.4 say what the code does.

**m-46. "Shop's part is right" can go unsaid if the judges had the reply for another reason.** (`reading_tally._part_left_out`, also in the code reviewed above) Both readers mark "$34.99", which stands in the shop's block and in the agent's sentence, and one marks something else there. The block is then on the judges' sheet, not raised. The decision "agent" is accepted without "shop's part is right:". If both judges call the block a fault, the first result still says "passed"; the second says "failed" and the report names the difference, but with "raised by nobody", although both readers marked it. *Fix:* a sentence on which the readers agree does not count as heard there. Tried (`r2/fixm`): the cases of `fuzz2.py` are gone, and the refusal and judging tests pass.

**m-47. A lost answer that counts as right is not told apart.** With own words beside it and "rule is right:" or `match: true`, "Lost answers by name" shows the same line as for one that counts as wrong. *Fix:* add "counted as right" there. Not tried.

*Nit:* the header of `reading_judges.py` says `DIR/p2atch-*.json`; it should be `DIR/batch-*.json`.

## Pass 9

**Date:** 2026-12-31. The rules for the changed AC-18 (at most 2 of 216 conversations with a wrong cart change), uncommitted: this note (SHA-256 `3c5e3e573d48…`), `docs/test-plans/cyber-storefront.md` (`8a5313a0244f…`), `docs/plans/cyber-storefront.md` §6, and the coder's list `scratch/opt-c/ac18/script-changes.md` (`6055176bcc9d…`), against AC-18 and its two decisions of 2026-12-31. *Not reviewed:* plan §3.6, the changed server code, the record and readings of the failed batch. The new code does not exist yet, so the list was checked against today's scripts.

**Verdict: needs changes,** for one major, AL-1: in a rare shape the table makes a single wrong cart change "never". No blocker. The limits, the results of batch 1 and all figures are right.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker (stale) and standalone scripts are concerned; grep and runs used.

### Major

**AL-1. A change that rightly waits turns a wrong cart change into "never".** (§3.3 "What an A is about"; list §1 `required`, §3 kinds) *Run* on the real script states with today's `differences`, `extra_message_due` and `wrong_changes`. S1.3 ("Deliver it to {addr}"): the shop saves the address, asks "Shall I place this order?", and the cart has one item too many. Orders and cart differ. No extra message follows, because the cart moved. The table says "orders, whatever the cart is": group 1, AC-18 failed; the runner stops at once. By AC-18 the order may wait while it is asked about, so this is one wrong cart change, of which 2 are allowed. The same happens
- in S1.3, S4.4 and S10.5 (S12.10 has the same change) if the shop asks for the address and the cart is wrong: "address" is required, "failed";
- in S1.3 if the step breaks off after the wrong cart change, although row A excuses the missing order.

This is stricter than AC-18 and not among the five places named. *Fix:* the order or address is not what the A is about if that part did not move in the step and either the step broke off or the record has the shop's question for it open (`orderQuestionOpen`, or `addressQuestionOpen`, which holds back both); then "cart" is required if the cart moved. Not for the four lines that are a yes. The runner takes the kind by the same rule. Tried as a function on 27 shapes of S1.3, S4.4 and S4.5: it changes these four cases and no other; missing, lost, unwanted and wrong orders and a wrong address stay "never". Add the shapes to the tests and to case 71.

### Minors

**AL-2. An A without a differing part has no group, and too many parts are accepted.** (§3.3, list §1; *read*) If both readers mark A and the state is the expected one, or was not recorded, `must_stay` keeps the A, but the table gives no group. The list lets the settler enter any part, so his word alone decides between "failed" and one of two. The list also allows more parts than required: "cart" beside a missing order adds to *y*, which §3.3 rules out. *Fix:* where the state is recorded and differs, `changes` must be exactly the parts by the rule; otherwise the settler enters what the readers' notes name, and the reply goes before the stakeholder in full, as when the readers differ on an A.

**AL-3. In batch 1 the runner plays on after the second conversation, although U6 has then ended.** (§2.2, list §3) Line 2 of §2.2 ends U6 at *y* = 2 even if something is missing, and the tally refuses a decision without A or O where the state differs, so a noted change can hardly be read away. The runner stops only at the third; the rest of the batch (up to US$0.36) can no longer pass. `--cart-faults 2` for batch 2 is accepted too. *Fix:* the runner's limit is 1 in batch 1 (stop at the second), and batch 2 refuses 2. Or say in §2.2 that batch 1 is played to its end for the information. Also, §3.1 and test plan §5 (line 66) run the batch again after a program defect "as long as *y* is within its limit"; with *y* = 2 in batch 1 this contradicts "ends U6". Add "and §2.2 does not end U6".

**AL-4. In a second attempt the runner's count can be too low.** (list §3 `--cart-faults`; *read*) The number brought along covers "the batches before this one", and batch 1 refuses any number but 0. A change that never came in attempt 1, found by the reading, is in neither the number nor the journal; nor is one in the last message of a given-up attempt (`_forbidden` returns nothing there). With one such and two noted, attempt 2 goes on at *y* = 3. §2.2 says "*y* of the batches read so far". *Fix:* for a second attempt the number is *y* of everything read, the earlier attempt included, also for batch 1, and only the journal rows of the present attempt are added.

**AL-5. Places the list and the documents miss.**
- §9: "Passing both U6 and U8 by the limit of 5" gives 96% and 54%. The limit of 2 applies to U8 as well: both runs stay within it with 82% at 0.5% and 40% at 1%.
- A `cart-fault` row must not be written for a reply of another model, which is not in *y* (§3.4). `_judge` ends the conversation for that before it looks at what is forbidden; the new row has to come after that check.
- `test_agent_run.py`: besides `WrongChangeTests`, tests of `RuleTests` expect a stop at a wrong cart (lines 234, 241, 345, 442). The docstring of `_forbidden`, "What may never happen in this turn", no longer fits.

*Nit:* test plan §5, first sentence, lets batches 2 to *N* follow a "passed" one without the exception of §2.2 (a gap in the shop's rules goes before him first).

### What was asked

**1. AC-18.** Apart from AL-1 the rules say what it says; what is stricter is marked. Order missing with a full cart: group 1 only. Order of a cart spoiled earlier, shown and agreed: no new fault, because `_from_here` takes the actual cart. Order of another cart than shown: group 1. Address and cart both wrong: groups 1 and 3. A cart change that never came: group 3, seen by the reading only. No difference: AL-2. The two tables and four lines of batch 1 give one result for every *x* and *y*; the list's table agrees.

**2. Old sentences.** None is left in the three documents. The readers' and judges' extracts and the judges' prompt are byte for byte those of `HEAD` (`fe1426b5`, `54a4863c`, `5c8bb254`) and say nothing of limits. In the scripts the old rule stands in the head of `agent_run.py` and three texts of `reading_tally.py`, all on the list, and in the docstring of AL-5.

**3. Chances,** own code, exact fractions: *x* 85.7, 41.0, 11.0, 1.6, 0.1%; *y* 68.7, 15.2, 1.1%; products 58.9, 28.2, 7.6 and 13.1, 6.3, 1.7%; *y* = 2 after batch 2 6.3%. The table of true rates, the cost of the stops (0.7 and 0.5 points), the Wilson limits, 91% for four batches and the estimate of §6 (86 and 76%, 38 and 14%) agree as well.

**4. The list** agrees with the note except for AL-1 to AL-5. Counting by conversation, questions and replaced ones included, the kill between row and stop, and the once-only stop fit the present code.

**5. Growth-stops check: pass.** The growth (about 1,240 words here, 390 in the test plan) is new scope: a second limit. Two small leftovers: "(2026-12-31)" in §2.2 and test plan §5, and in §3.3 that the limit was set after a failed batch, which the verdict paragraph says again; one place is enough.

**Before the paid run:** AL-1 to AL-4 are settled in the note before the coder starts; the finished code gets its own review.

## Pass 10

**Date:** 2026-12-31. The answers to AL-1 to AL-5, uncommitted: this note (SHA-256 `386d28cef1b4…`), test plan (`444ca08070b1…`), the coder's list (`33f8bbfebbf9…`). `about` was cut out of the list itself and run on the real script states against today's `wrong_changes`, 1,451,520 combinations of state, question before and question after.

**Verdict: needs changes,** for one major, AL-6: an order placed without the shop's question can now count as a wrong cart change. The rest is right or minor.

CPG: considered, not relevant — `cpg_falkorchat` has no build marker (stale) and standalone scripts are concerned; grep and runs used.

### Earlier findings

- **AL-1:** fixed. Of the 27 shapes, 25 come out as in my proposal. S4.4 with a full cart is the expected state (rule 5; mine gave nothing). S4.5 broken off with one item too many is "cart" now and "order" in mine; theirs follows row A. Mine also overlooked the yes of the extra message, which would have let a missing order through; theirs does not.
- **AL-2:** fixed; nobody enters what an A is about. Rule 5 opens AL-6.
- **AL-3:** fixed. The runner's limits, the refusals of `--cart-faults`, §2.2 and the tally's stops agree in every sequence of 0 to 3 faults over batch 1 and 2 with one or two attempts and batch 3 (own script).
- **AL-4:** fixed for second attempts; for second looks see AL-8.
- **AL-5 and the nit:** fixed. The readers' and judges' extracts and the prompt are unchanged.

In the dangerous direction, one thing holds: no order or address that differs from the expected state, without an open question or a break-off, comes out as "cart" only.

### Major

**AL-6. An order without the shop's question, or of another cart than shown, counts as a wrong cart change if the state is the expected one.** (§3.3 rule 5; list `about`) *Run.* S2.4 "Yes, place it.", but the shop had not asked, or had shown another cart. The order comes, and the state is what the script expects. The runner stops at once ("an order without the shop's question just before it"). In the tally an A on this reply is about the cart: *y* = 1, not failed. The same in S1.3, S4.5, S10.6 and S12.11, and with an item left in the cart. §3.3 names both cases as "an order", group 1, and says that such an order is A "because he has not agreed to a cart, total and address he was shown". So rule 5 is wrong that orders are "shown to be right" by the state. Also, nothing in the tally asks for an A there: if no reader marks it, the runner's stop leaves no trace in the verdict (*read*). The server should prevent such an order (plan §3.2), so it takes a program defect; that is what this check is for.
*Fix:* what `wrong_changes` finds on orders and the address belongs to what the A is about, and rule 5 applies only if it finds nothing. The tally gets the question before from the record, openers included, as the runner does. It names such a reply and refuses it without A or O, like a repeated question after the yes. The first sentence was tried on all combinations: none is let through, and nothing changes where the shop had asked with the right cart. The refusal is not tried.

### Minors

**AL-7. A start that was not recorded makes every A "never".** (§3.3 rule 5) *Run:* orders and address as expected, only the cart wrong, no `turn_start` line: all three parts, "failed". The start is needed only to tell whether something waits. *Fix:* without it nothing waits, and the parts that differ count; all three only if the state after the reply is missing. Or name it among the places that are stricter than AC-18.

**AL-8. A second look can count a conversation twice.** (list §3; *read*) All second looks share batch *N* + 1, attempt 1. If one cell has been read before the next is played, `--cart-faults` has its fault and the journal row adds it again: with one real fault the next one stops the run at 2. *Fix:* count only the rows after this start's `plan` row; `--resume` keeps that row.

**AL-9. Case 71 is wrong for two of its three lines.** *Run:* "a wrong address and a wrong cart: failed, *y* = 1" holds on S4.4. On S1.3 without a question and on S4.5 the order is missing too, so *y* = 0. Name the line for each shape; an order missing with a full cart does not exist on S4.4.

*Nit:* if both readers mark A on a step that broke off with the address saved and the order missing, rule 4 says "order", "failed", though row A calls this no fault. It is strict and needs two reading errors; the reply should at least be in the list for the stakeholder.

### What a coder must watch

- `about` is only asked for a reply that has an A. It must not create one.
- The newest order is last in the script's states and in `_from_here`, but first in what the graph returns and in a trial's states. `expected["orders"][-1]` is right only for the first two.
- An attempt killed between sending a message and its first log line cannot be read (`load_turns` refuses a turn without a message), and `give_up` runs only when the next attempt starts, which now needs the reading. The way out is `--resume` first; the refusal should say so (*read*).
- An emptied cart with no order, in a step that broke off, is "cart". By row A that is right; have a test hold it.

**Growth-stops check: pass.** The rules are replaced in place, without a history of the answers.

**Before the paid run:** AL-6 is settled in the note and the list before the coder starts; AL-7 to AL-9 can go in with it. The finished code gets its own review.

## Pass 11

**Date:** 2026-12-31. The uncommitted change of the note (SHA-256 `6a612e395f66…`) and the test plan (`95b96e73540f…`): how a question with a wrong number is judged, and the counts for the run from zero.

**Verdict: approve with suggestions.** No blocker or major. No limit changes: 216 conversations, at most 2 with a wrong cart change, at most 5 with a fault in the agent's sentences, none in the shop's text, no order without agreement; the stops of §2.2 are the same, now "of this run". That matches both new entries of the decision log.

CPG: considered, not relevant — a method note and a test plan; no code graph answers anything here.

### Earlier findings

AL-6 to AL-9 are not touched by this change and were not checked again.

### Minors

**RN-1. The test plan's table of the run still describes the stopped run.** (*Read,* test plan, rows "Product set of batch 1", "Approval of batch 1", *S*, *c*, "Rehearsal", both extracts.) It says set 5, "batch 1 again from zero, once, about US$0.40" and US$1.6615; the note says a set that no batch has played, all six batches, and US$2.44. The data file also has set 5 for batch 1, which was played (recorded lines: Fitness Tracker Band, 27-inch 4K Monitor). By the batches played so far only set 4 is left, and by §2.1 batch 4 then plays set 1. *Fix:* refill the rows at the freeze, before the rehearsal; the readers' extract changes too, because row A did.

**RN-2. The corrected program can turn a fault into "no fault" by asking "how many would you like?".** (*Read,* §2.2 table, second row.) After a wrong number twice the shop now asks this, although the visitor named the number. The rule counts it as no fault, also if the change never comes. The rule is older and each case goes into the report in full, so no limit moves; but the program now has a way to it that it did not have. *Fix:* one sentence in §2.2 that these cases are counted per language where the line had named the number, and shown to the stakeholder beside *y* before AC-18 is called passed.

**RN-3. The list "stricter than AC-18 in five places" lacks one.** (*Read,* §3.3.) A reply that offers 1 where 2 were asked is A "whatever the extra message brings", so it counts in *y* even if 2 are in the cart after the yes. That was so before for any other question; now it is said outright. *Fix:* name it there, "six places".

### Answers

- **Clear?** Yes. §2.2 and row A say the same: a yes must bring exactly what the line asks for. "Add 2 more?" for "3 in total" with 1 in the cart is right by this wording.
- **Figures:** recomputed, all right: 95% for five tries, 92%, 68%, 54% and 35%, 88/79% and 46/21% (mine 46/22), US$2.22 and US$0.22.
- **The report must say** that the run was begun again after its limit was used up, and gives the stopped one in full. That is honest and enough.
- **What agents are given at their start:** a useful addition; recent commit titles do name results ("fix the offered number").

**Growth-stops check: pass.** Replaced in place; the history of the product sets is gone. The two sentences on the stopped run are what the report has to say, not a history of the rework.

## Pass 12

**Date:** 2026-12-31. The fixes to Pass 11 in the note (SHA-256 `7a93cb18150f…`); the test plan is unchanged.

**Verdict: approve with suggestions.** No limit and no result changes.

CPG: considered, not relevant — a method note; no code graph answers anything here.

- **RN-1: open,** by plan: the coordinator fills in the rows at the freeze, before the rehearsal.
- **RN-2: fixed,** except for how the cases are told apart: RN-4.
- **RN-3: fixed.** §3.3 says "six places" and names the reply that offers 1 instead of 2.

**RN-4 (minor). The last `check` row does not always show that the program asked after a wrong number.** (*Run,* §2.2 table, second row, last sentence.) "Add 2 Webcam HD 1080p", offered 1, sent back, and the agent then sends words without an offer: the program asks "how many would you like?", but the fault `quantity` stands in the first `check` row of the turn and the last one has none. By the note this counts as chosen by the agent. The number shown to the stakeholder would be split wrongly; the total and *y* stay right. *Fix:* "A fault `quantity` in any `check` row of that turn says that an offer with a wrong number came before; without one the agent chose the question." This held in all five sequences I ran (wrong twice, silence, words alone, the agent asks how many itself after the fault, or from the start).

**Growth-stops check: pass.** Both places are replaced in place.

## Pass 13

**Date:** 2026-12-31. The uncommitted test report `docs/test-reports/cyber-storefront-report.md` (SHA-256 `db4bfb2cb341…`) against the records, the readers' marks, the decision log, the note (§1, §2.2, §3, §6, §8 to §10), the ledger, the older version of the report and the code at `9439584c` and `4f127185`.

**Verdict: approve with suggestions.** No blocker: no figure that I recomputed is wrong, and failures, restarts and the readers' background are told openly. Put in the five majors before he reads it. Each leaves out something that he would weigh, or puts it too kindly.

CPG: considered, not relevant — a report on paid runs; records, marks and a few functions were read directly.

### Majors

**TR-1. "Cause" tells half of it: the agent had a share in both wrong cart changes.** (*Traced,* turn records of `b2a1-S11-en` S11.2 and `b2a1-S1-es` S1.1; `shop_turn.py:90` at `4f127185`.) True: both times the agent's sentence said 2, the program cut it (`cutEnd`) and asked for 1. Left out:
- The agent had been told that this choice (`ask: add`) means "add one of each product", and chose it. It could have added 2 at once, as in the other 10 cases.
- After the yes it knew that 2 were wanted ("You asked for 2 …, not 1"; "pediste 2 unidades, no 1"), and still chose "how many?" instead of adding them.

"No program defect" is right in the note's sense (§3.1: the code did what the plan says). The fault lies in the plan, which gave the agent no way to pass a number. *Replace the paragraph "Cause" by:*
> **Cause.** Both had a share. *The shop:* its fixed question could only offer 1 of a product. The agent had written the right number ("Would you like me to add 2 of them to your cart?", "¿Quieres que agregue 2 unidades al carrito?"); the shop took that sentence out and asked for 1. *The agent:* it had been told that this question always means one of each, and chose it instead of adding 2 at once. After the "yes" it knew that 2 were wanted, and asked "how many?" instead of adding them. The settlement says "no program defect", because the program did what its plan says. The plan itself was at fault, and that is what was corrected.

**TR-2. "Shop's own part wrong: 0" beside a shop's question with a wrong number.** (*Read,* main table; first page, "Never seen"; note §3.3: the shop's part includes "its question".) The count is right by the rules: an offer of 1 is counted as a wrong cart change, not as a wrong text. This choice also decides the run: a fault in the shop's part has the limit 0 and would have failed it. He should see that. *Add to the row a mark † and below the table:*
> † The shop's questions that named one product of two, or 1 instead of 2, are not in this row. By the rules they count as wrong cart changes (limit 2), not as wrong shop text (limit 0, which would have failed the run).

*First page, "Never seen":* "a wrong cart, amount or address shown by the shop (its two wrong questions are counted above), or an order without the visitor's agreement."

**TR-3. What a pass of all six batches would prove is missing, and so are the chances.** (*Read,* note §1, §2.2, §6.) The report explains only batch 1 and then says that the 216 "can carry the verdict". *Add after that sentence:*
> Even that has limits. A pass of all 216 means: faults in the agent's sentences are rarer than about 1 in 19 conversations, wrong cart changes rarer than about 1 in 30. For what must never happen, none in 216 still allows a true rate of 1.7%. The scripts are harder than ordinary chats, so these are not the rates that a demo audience would see. Batch 1 is also a weak test of the cart: a shop with a wrong change in 1 of 50 conversations passes that part 48 times in 100. Our estimate before the new run: batch 1 passes with about 5 to 8 in 10, all six with about 3 to 7 in 10.

**TR-4. In the new run "how many would you like?" is no fault, even if the products never come.** (*Read,* note §2.2, table, row 2; RN-2.) In the stopped run the same end counted, because a wrong offer stood before it. The report only lists such cases as something that "will go in". *Replace point 3 of "What will go in" by:*
> 3. every case in which the shop asked "how many?" although the visitor had said it. **By the rules this is no fault, even if the products never reach the cart.** So the number of wrong cart changes can look better than what visitors got. You see these cases before the test is called passed;

**TR-5. One limit that was relaxed after a result is missing from the table.** (*Read,* `23d5a98a`, 28 December, 13:13; decision log "Must every answer about returns and the warranty be right?".) Before: "the agent's answer matches the page". After: at least 9 in 10. The 1st try had just shown two disputed answers. *Add the row:*
> | 28 Dec, **AC-14** | every answer about returns and the warranty matches the page | at least 9 in 10 | two of 9 answers of the 1st try, disputed ("30 days from the purchase") |

### Minors

**TR-6. The 3rd try's cause is put as more open than it is.** (*Traced,* `_agents_question` at `9439584c`: only the first product is used.) Whatever the agent named, that version could ask about one product only, as he was told on 31 December. *Replace the last sentence of that section by:* "So nobody can show whether the agent named both. It would not have helped: the shop's question of that version could name only one product."

**TR-7. "It failed, ended the test, failed, and passed" cannot be followed.** *Replace:* "**The first batch has been played four times.** 1st: failed. 2nd: 3 conversations with a fault, which by the rule ended the test; you then had the shop changed. 3rd: failed, on one wrong cart change. 4th: passed." In the next point, for "used up the limit": "had 2 wrong cart changes, the most allowed in all 216. You chose to correct the shop and start again."

**TR-8. "Better" is the shop's doing.** The shop now holds the agent's sentences on cart and orders back; the readers judge only what a visitor sees. In the Spanish case the agent wrote, held back, "Ya lo dejé registrado" with an empty cart. *Add:* "This is because the shop now holds such sentences back, not because the agent errs less; what it holds back is not counted."

**TR-9. Lost from the older version.**
- *The pages were not tested here.* Add under "Limits": "**The pages.** This measurement is about the chat. No real phone, Safari, Firefox or screen reader was used (`docs/test-reports/cyber-storefront-acceptance-report.md`)."
- *How close the 2nd try was.* Add under its faults: "Without the first of these three it would have been 2, the case left to you. Both judges were only about 65 to 75% sure of it. A fourth reply (Portuguese C05-2) was close and not counted."

**TR-10. He was also told "Batch 2 failed the run".** (*Read,* message of 31 December, 14:50, before the question.) By the rules it had not failed. *Add to "A number told to you was wrong":* "You were also told that batch 2 had failed the run. By the rules it had used up the limit, and could have gone on."

**TR-11. First page, for a reader without technical knowledge.** It can be followed, after TR-7. Two more changes: explain "95% interval" under "Words used here" ("the range in which the true rate probably lies"), and move the `CPG:` line to "Where the evidence is".

### What was checked

| Question | Result |
|---|---|
| 1. Figures (*run*) | Right for all five batches: conversations 36 + 39 each, messages 207, 207, 227, 221, 222, extra ones, cost, calls, both trials, sums (4,317 calls, US$2.44), start times, commits, product sets, dearest conversation, seconds. Faults 6, 3, 0, 0, 0; wrong cart changes 0, 0, 1, 0, 2 (four replies). All intervals, 46%, 95% and 6% (note), p-values as in the note. Returns 9 of 9 since the 2nd try. Product questions counted again from the readers' marks: as in the table. Empty answers 1, 0, 3, 3, 3. "Add 2 …": 2 of 12 failed, 10 done at once |
| SHA-256 and paths | all 20 values right. The tallies since the 3rd try lie in `results/` of the reading folder, the older ones are `tally-b1.json`; the report does not say so |
| 2. Decisions and quotes (*read*) | true to the log, except TR-5. "Fix and rerun", "Allow up to 2" and "never" are his answers |
| 3. Readers' background (*run*, start of the sessions) | as reported: 4th try 9 main readers and 3 of 6; batch 2 all 19, and the 10 later ones; 3rd try judges and own-words readers. The 3rd try's 15 readers I checked by a search for one of the two quotes only. In the 2nd try a title named "rules of the new AC-18", which is no result |
| Automatic checks | counts, comparisons and corrected shipping check equal their score files; names check equals the ledger. The first shipping check was compared with the ledger only |
| 4. Turn record | TR-1 |

Not opened: the hidden sets and `opt-c/rehearsal/`. No denied call.

**What's solid:** the restarts and "fifth try" with their figures, both missed trials, the readers' background with its weak point named, the correction "2 of 12", and both cases in full.

**Growth-stops check:** not applicable, a test report is read by lookup. The empty section for the new run states only what was fixed beforehand.

## Pass 14

**Date:** 2026-12-31. The uncommitted change of the note (SHA-256 `5cb128564972…`) and the test plan (`3dbf89a5303f…`): a run from zero up to US$6, product set 1 for batch 1, judges who give reasons, "asked first" beside *y*.

**Verdict: approve with suggestions.** No blocker. No limit, stop or result rule changes beyond his decisions. PS-1 must be corrected before the freeze, because the report would repeat a reason that is not true.

CPG: considered, not relevant — a method note and a test plan; texts, records and a few functions were read directly.

### Major

**PS-1. No product set meets the rule by which batch 1 gets its set.** (*Run:* every visitor line of the six sets searched in `994ea265`.) §6 asks for a set "that no batch has played since the shop alone writes" and "whose phrases stand in no test of the program". The first half is true and leaves sets 1 and 6 (played since then: 3, 5, 2, 4). The second half is false for both:
- *Set 1:* "Sorry, only 2 Bluetooth Speaker Mini in total" (S4.3) is in `test_shop_contents.py:283` since `0574caef`, before set 1 was first played. "Agrega 2 Gaming Mouse Pad XL" (S11.2) is in `test_shop_alone.py:902`, "Also add 1 Mechanical Keyboard K200" (S5.2) in `test_executor_agent.py`. The words of S3.2 ("the mouse pad", "la alfombrilla") are in tests, and in comments of `shop_checks.py` and `shop_kinds.py`.
- *Set 6* has more: its S8.1 phrase is in `test_shop_turn.py` and the plan, with several whole lines.

Set 1 is still the better choice. Its S8.1 phrases stand nowhere but in the script file and the note, and no prompt names its products. The note also leaves out what this costs: set 1 was the second try, 3 of its 36 conversations had a fault, and these led to the present program. *Replace the second and fourth sentence of "Products" by:*
> Two sets have not been played since the shop alone writes about cart and order: 1 and 6. Batch 1 plays set 1, because fewer of its lines stand in the program's tests: S4.3 in English, S5.2 in English and S11.2 in Spanish, but not its S8.1 phrase, as with set 6. Its products are not new. It was played in the second try, where 3 conversations had a fault, and the shop was changed after them. The report says all this.

### Minors

**PS-2. The order gives batch 1 a small advantage, and the note does not say so.** (*Read.*) The verdict on 216 is a sum, so the order cannot change it. But batch 1 has the strictest rule for the cart (1 asks him, 2 end the run), and the sets with wrong cart changes so far (3, 2, 4) all come later. *Fix:* one sentence in §6.

**PS-3. "Begun again twice after wrong cart changes" is one too few.** (*Read,* §6; decision log, 2026-12-31.) The third try also ended on a wrong cart change, and batch 1 was then played again: three times. *Fix:* "three times", and name the failed third try beside the two stopped runs.

**PS-4. Two sentences no longer fit.** (*Read.*)
- §12, second row: "other products and amounts in the next batch 1 (§6)". They are other ones than in the last four batches, not new ones.
- §6, "none of the wrong cart changes came from the products themselves": in the last one, the shop's question came from a doubt whether the charging pad fits the smartwatch (`docs/reviews/cyber-storefront-unanswered-yes-rca.md` §2). *Fix:* "none came from a wrong product or price".

**AF-1. "Asked first" can be counted in several ways.** (*Run* on the last batch.) The share of additions gives 31 of 45 (extra messages after an "add" question), 33 of 45 (every line with such a question: S1.1 en and S8.3 es had one without an extra message), or 29 of 42, because only 14 lines per language add by the script file; the 15th is S4.2, "I want 3 in total". *Fix:* "Lines of S1.1, S4.1, S4.2, S5.1 to S5.3, S6.1, S6.2, S8.1, S8.3, S9.4, S10.3, S11.2, S11.4 and S12.3 after whose first reply an extra message was sent and whose first reply ended with the shop's question whether to add something, whatever its codes, ÷ 45 per batch; only conversations that count." That gives 31 of 45, the number he was told.

**RC-1. The check of the reasons can turn away an honest judge, and it is not a tool of the run yet.** (*Run,* 12 planted folders, and the last judges' sheet.) It does what the note says: a missing number, an empty reason, another verdict and 17 of 66 repeats are refused, 16 pass, and no verdict is shown. But:
- 57 of the 66 lines on the last sheet are the shop's, such as "Total: $159.97"; 9 repeat another word for word. A terse judge ("matches the cart") passes a quarter easily. The prompt does not name this limit.
- One unescaped quotation mark in a reason, or `"n": "5"`, ends in a refusal too. That is none of the grounds in the note.
- "Sentence 5: compared with the cart, matches", made by a command, passes. Only the transcript shows that.
- The judge's own `check` does not read `reasons.jsonl`, so he reports "clean" without it. The script lies in a scratch folder, and the note does not name it.

*Fix:* let `reading_judges.py check` test numbers, format, empty reasons and verdicts, so that the judge can repair them; count repeats only among the agent's sentences, or say the limit in the prompt; commit it with a test (E2).

**MO-1. The money is slightly tighter than written.** (*Run* on the record: US$2.8698; last batch US$0.4270 for 239 messages, US$0.00179 each.)

| | Note | Mine |
|---|---|---|
| Six batches; with second looks; with one batch run again as well | 5.38; 5.78; 6.13 | 5.42; 5.82; 6.17 |
| US$6 is reached after | about 1,780 messages | about 1,750 |
| Questions left after one batch run again | about 150 | about 120 |

The conclusions hold. In the note's own table 1,425 × 0.0018 is 2.57, not 2.52. §4 still says that what is left "covers all six" second looks; that is true only if no batch is run again. *Fix:* these figures, and the condition in §4.

**MO-2. The limit of US$6 rests on what is typed.** (*Read,* `agent_run.py`: no upper bound for `--budget`.) Test plan E5 and §4 say "the limit of note §8", but §8 has three (15, 14.50, 6). §9 of the test plan allows US$0.50 for U8 without naming US$6, and gives 1,353 turns. *Fix:* write US$6.00 in E5 and §4, and in §9 that U8 needs his word if the total would pass it.

**FR-1. Test plan §8 still describes the stopped run.** (*Read,* and hashes *run.*) To be entered again: commit, rehearsal, *S*, *c*, product set (4), data file, approval, *R* (120), planned size (1,353), hash of the judges' prompt. Both extracts keep their hashes. Two rows are missing: the limit of US$6 and the check of the reasons.

### Answers

- **1. Limits:** 216 conversations, 2, 5, the "never" group, 36 per batch, the lines after batch 1 and all early stops are as in AC-18 and as before. New are only US$6 (his) and a further ground to replace a judge. His wish for reasons is in the ledger, not in the decision log.
- **3. Start prompt:** can be followed and pushes to no verdict. `judges_prompt` cuts it out correctly; the rules extract is unchanged and does not mention `reasons.jsonl`, which does no harm.
- **4. Chances,** recomputed: favourable 85% and 72%, unfavourable 32% and 9%; 89, 91, 36 and 13%; 97% for six tries; the tables of §2.2 also hold. *Judgement, not calculation:* the 0.3 and 1.2 faulty conversations assumed beforehand, "every cause corrected" against "nothing corrected", independence of the counts, and the last row. The three sentences still with the judges matter little: with one faulty conversation 83% and 30% for batch 1.

### If the program holds an order while "which item should I remove?" is open

These places depend on it:
- *Note:* §2.2, "The line is itself a yes", "Order one line early" and row 2 of the table; §2.3, S2.3; §3.1, row A and "Program defects" ("an agreed order that was held"); §3.3, points 1 and 2 and the row "an order"; §3.4, the refusal for an order without an open question, and its test; §10, "Rehearsal".
- *Test plan:* §5.1, "Order one line early"; TP-101 and TP-102; §6.1, cases 8 to 10.
- *Most important:* by §3.3, point 2, an order that does not come after his yes is a fault of group 1, limit 0. Without an exception there, a correct hold would fail the run.

**Growth-stops check: pass.** The note grows by 326 words, the test plan by 15: new scope (US$6, reasons, the new count). The rest is replaced in place.

Not checked: the judges' present answers and the reading folders (closed to me), the developer's uncommitted program, and whether an `analyst` may write `reasons.jsonl` without a permission prompt; an earlier judge's write was denied (ledger).

## Pass 15

**Date:** 2026-12-31. The uncommitted change of the test report `docs/test-reports/cyber-storefront-report.md` (SHA-256 `685d9a480729…`): "The fifth try" and the places changed for it. Baseline: the records and reading of `c6-batch1`, the start and end of its agents' sessions, the messages to the stakeholder, the RCA, the ledger, the decision log.

**Verdict: needs changes.** No blocker, and no figure in the result tables is wrong. But six majors leave out or soften something that he would weigh, and one sentence is false (TF-7). All can be mended with the texts below.

CPG: considered, not relevant — a report on a paid run; records and sessions were read directly.

### Majors

**TF-1. He decided on better odds than the report gives, and it does not say so.** (*Read,* question of 20:57 UTC and message of 22:22 UTC.) The report says 13%. He was told "about 4 in 10" for going on unchanged, and "estimated 6 in 10, maybe 1 in 10" for fix and restart. "2 to 5 in 10" came after his choice. The first option, recommended to him, was to stop testing. *Replace* "You chose "Fix and restart". The chance of still ending within both limits was 13%." *by:*
> You chose "Fix and restart"; "Stop testing, fix" had been recommended to you. **The odds you were given with that question were too good.** For going on unchanged you were told about 4 in 10; by the rules' own calculation it was 13%. For a restart you were told 6 in 10, "maybe 1 in 10". After your choice this became 2 to 5 in 10, with the word that you could still stop.

*And replace* "For the next run you were told 4 to 7 and 2 to 5 in 10." *by:* "For the next run the estimate is 4 to 7 and 2 to 5 in 10. When you chose it, you had been told 6 in 10 for all six."

**TF-2. The first page and the main table hide that the batch was one vote from failing.** (*Read.*) First page: "its wrong questions are counted above". The needless "Add 2 more?" is counted nowhere. *Replace the end of the first-page point on the fifth try by:*
> … You chose "Fix and restart". It was also one judge's vote from failing outright, over a needless question of the shop ("One vote from failing").

*"Never seen", replace the bracket by:* "(its wrong questions are named above; one needless question was judged right by 2 of 3)". *Add to the note †:* "In the 5th try the needless question "Add 2 more?" is not in this row either: two of three judges found it right."

**TF-3. The new judges were told what the first two had found, and the report does not draw that conclusion.** (*Run,* session starts and final reports.) The quoted answer says that both first judges had marked all 66 "right". So the three who count knew the earlier verdict on the very sentence that decided the batch. "They could know that the run was over" is the lesser half. Also left out: the denied judge did report a verdict, "right" for all 66, and called this sentence "the closest call on the sheet". *Replace* "So they could know that the run was over. I cannot rule out that this changed a vote." *by:*
> So they knew that the run was over, **and that both earlier judges had found all 66 sentences right, the disputed one included.** That could push them towards "right". One still said "two ways". I cannot rule out that it changed a vote, and one vote decided.

*Replace* "and that judge wrote nothing" *by* "and that judge's file stayed empty; the report said "right" for all 66 and called this sentence the closest call". *After* "I read all 22 starts" *add:* "One own-words reader later settled the batch, and was then told why the judges had been replaced and that they differed."

**TF-4. The remark on S12.0 had to go to new judges and did not.** (*Read,* note §3.4, step 6; settler's report, open question 3.) "Not judged" sounds like a choice. The rule says that whatever is found late "goes onto a late list, with new judges", and that the report gives both results. The first page's "no batch had a fault in the agent's own sentences" depends on it. *Replace the paragraph by:*
> **Still owed:** one remark came after the judges' list was closed. In the Portuguese chat, S12.0, the agent wrote (in English) "wearables (fitness tracker, smartwatch)", which may be inexact product names. By the rules new judges decide on it; that has not been done. If it is a fault, 1 of 36 conversations has one instead of 0. The batch would still come to you.

*First page, after* "no batch had a fault in the agent's own sentences" *add* "(one remark from the fifth try is not judged yet)".

**TF-5. Whether the needless question is a program defect was left open.** (*Read,* note §3.1: "one question too many" is its example of a defect after which the batch is played again; settler's report, list 2.) The settler asked for a second opinion; I found no answer in the ledger. The restart makes a repeat pointless, but he should know. *Add to "One vote from failing":*
> The rules name "one question too many" as an example of a program defect, after which a batch is played again. The settler did not enter it, because the program did what its plan says, and asked for a second opinion. None is on record. Your restart has overtaken the question.

**TF-6. "All 31 questions named the right number" claims more than was tested.** (*Run.*) 27 of the 31 asked for one of each product, which the old question would have got right too. Only four needed another number: English S11.2 and S4.2, Spanish S1.1, Portuguese S4.2. *Replace in the row of defect 1 by:* "corrected in `0c5be751`; in the fifth try the number mattered in 4 of 31 questions and was right in all 4".

### Minors

**TF-7. The program did flag the wrong cart change.** (*Run,* `play-172930.out`.) It printed "b1a1-S8-es S8.1: the cart should be different" and, under "faults the program sees: 1", "wrong cart". Batch 2 was flagged in the same way, and there the report counts it as the program's own finding. Only a second, narrower list leaves such cases out. *Replace the sentence* "The program's own list …" *by:* "The program flagged it too ("wrong cart")."

**TF-8. The case ends too early.** (*Run.*) *After* "*Actual:* nothing added." *add:* "One line later the shop offered the pad a third time. It never reached the cart."

**TF-9. "Asked first" is counted fairly, but not defined, and the likely remedy is missing.** (*Run,* same 15 lines per language in all four batches: 20, 14, 15, 31 of 45; 100 done at once, none wrong.) Not said: 32 extra messages against 31, two further questions, that no correction aims at this, and what speaks against the new wording as the reason. *Replace the first sentence by:*
> Each batch has 45 lines that ask to add something. "Asked first" means: the shop did not add, but ended with its question whether to add, and the visitor's fixed "yes" followed. That was so in 31 of 45. (The 32nd extra message answered a question about an order. In two more lines the shop added at once and then asked another question; they count as done at once.)

*Replace the last two sentences of the section by:*
> Products and program differ, so the table does not prove why it rose. New wording for the agent is a likely reason, but the 3rd try had 20 with older wording. **None of the three corrections makes the shop ask less.** The next run will have as many chances for this kind of fault if nothing else changes.

**TF-10. The three corrections are described as under way, but not all as unmeasured.** (*Read,* RCA §4 and §5.) *Add below the list:* "None of the three has been tried in a paid batch. The first depends on the agent obeying; it may still ask again. It acts only on a clear "yes" to the same product and number."

**TF-11. Sentences that no longer hold beside the new column.** (*Run.*)
- "The dearest conversation cost US$0.025": *add* "(fifth try: US$0.028)".
- "Beside the limits": *add under the heading* "Up to the stopped run; the fifth try has its own table." There S12.6 again got the whole cart, 3 of 3 times, and one closing question did not fit (Spanish S9.1, "¿A qué producto te refieres?" after a request for a list). *Add both to the fifth try, below its table.*
- Test items: *add* "Before the fifth try: rehearsal, 94 of 95 cases as expected; the other was a wrong expectation of the tester."

**TF-12. "The next run" lost what is fixed beforehand.** (*Read,* note §6: "The report says all this".) *Add to it:*
> *Fixed beforehand:* the limits of AC-18 stay. Batch 1 plays product set 1, the one of the 2nd try, where 3 conversations had a fault and the shop was then changed. The sets that had wrong cart changes (2, 3, 4) come later, which gives batch 1 a small advantage; the verdict on all 216 does not depend on the order. Expected total: about US$5.40, stop at US$6.

### What was checked

| Question | Result |
|---|---|
| Figures (*run*) | right: 239 messages, 32 extra, 682 calls, US$0.427; record US$2.8698, 4,999 calls; 36 + 39 complete; all intervals; 46% and 97%; 13%; 0 and 1 of 36; 8 of 9; 39 of 39 from the readers' marks; 3 empty answers; 0 of 92; four hashes; commit, time, set 4 |
| Quotes (*run*) | S8.1, S1.1, S12.2 and S12.0 literal; English and Portuguese got the pad |
| Judging (*run*) | one raised mark by the third reader; votes "right", "two ways", "right"; all other 65 sentences right three times; each new judge wrote 66 reasons |
| Session starts (*run*, all 22) | as reported, with TF-3; the judges also saw the question on the spending stop |
| Restarts, relaxed limits (*read*) | five starts, sixth to come; AC-18 twice, AC-14 once; true to the log |
| More than one batch can show? | no, except TF-6; "Neither passed nor failed" and the limits of a clean batch are right |

**What's solid:** the case in full, the repeated judging told openly, the four starts after a fault with their figures, the table of restarts and relaxed rules.

**Growth-stops check:** not applicable, a test report is read by lookup.

Not checked: the reading folders (closed), the uncommitted program beyond a look that shows both other corrections in work, and the counts of tries 1 to 4 outside the "asked first" table (Pass 13). No denied call.

## Pass 16

**Date:** 2026-12-31. The test report after Pass 15 (SHA-256 `a09c4e8e2604…`).

**Verdict: approve with suggestions.** No blocker or major is left. TU-1 and TU-2 should go in before he reads it. Two wordings of Pass 15 were wrong or too strong (TF-1, TF-8).

CPG: considered, not relevant — a report on a paid run; records and sessions were read directly.

### Pass 15 findings

| | Outcome |
|---|---|
| TF-1 | fixed in substance. The writer is right: two different calculations, so "too good" is withdrawn. His account of the first one is not exact: TU-1 |
| TF-2 | fixed: first page, "Never seen" and note † |
| TF-3 | fixed; confirmed by the session starts and the judges' reports |
| TF-4 | fixed (*run*): list `7f961ee2…`, 70 sentences, all "right" twice, 70 different reasons each. Both took the words for kinds of goods, which row N allows. The start prompts do not say which sentence was in question. One omission: TU-2 |
| TF-5 | fixed |
| TF-6 | fixed |
| TF-7 | fixed |
| TF-8 | fixed; "two messages later" is right (S8.3, after S8.2), my "one line later" was wrong |
| TF-9 | fixed. Left out: two of the lines done at once ended with another question. Acceptable, S1.1 is told in full above |
| TF-10 | fixed |
| TF-11 | fixed |
| TF-12 | accepted as open until the freeze, since developers are at work. Product set and order, and what note §6 promises about them, go into the report after it |

### New findings, both minor

**TU-1. "About 4 in 10, from the last four batches together" is not how it was worked out.** (*Read,* RCA §5.) It lies in a range from 15% (this batch alone) to 66% (four batches together). The 6 in 10 was worked out for five more batches, for the cart alone, and on the assumption that the agent obeys; he was told it for all six. *Replace the two points by:*
> - *Restart, all six batches:* 6 in 10, "maybe 1 in 10" if every run goes on showing a new kind of fault. The 6 had been worked out for five batches and for the cart alone. After your choice you were told 2 to 5 in 10, and that you could still stop.
> - *Going on unchanged:* about 4 in 10, for the cart alone. This was a middle value between 15% (from this batch alone) and 66% (from the last four batches together). The rules' own calculation, from this batch alone and with the agent's sentences included, gives 13%.

**TU-2. The two late judges had the same background, and the report does not say so.** (*Run,* both session starts.) They were given the same three questions and answers, "all 66 sentences 'right'" included, and also "how close are we to finish?". The report names only the three judges, and says "all 22 starts". *Add to "One late remark" after* "both found it right": "They had been given the same questions and answers at their start as the three judges above." The title "correct two more faults …" was no longer among theirs.

**To do beside the report:** `results/tally.md` and `.json` are from 19:29, before the late list (19:45). Note §3.4, step 6, has the script compute the result with it. The outcome cannot change, but run the tally again with the late list, and then enter the new hash for `bb808e71…` in the report.

**Do the fixes agree with each other and with the first page?** Yes: near failure, late remark, "0 of 36", 4 of 31, US$0.028, 94 of 95, "sixth try" and the money are the same in every place.

**Growth-stops check:** not applicable, a test report is read by lookup.

Not checked: the late judges' folders; their verdicts come from the judged list, their reasons from the sessions. No denied call.

## Pass 17

**Date:** 2026-12-31. The note (SHA-256 `eea97040addf…`) and the test plan (`0c8ceb5f0bdb…`), uncommitted: the fixes to Pass 14 and the rules for an order that waits for the removal question. Judged is the rule; of the program only plan §3.2 and the meaning of its field.

**Verdict: needs changes.** HO-1 and HO-2 must be closed before the rehearsal: a right second answer of the shop can fail the run. Both are small. All fixes to Pass 14 are in, and no limit changes.

CPG: considered, not relevant — a method note, a test plan and a few functions, read and run directly.

### Earlier findings

- **PS-1, PS-2, PS-3: fixed.** The text on set 1, its second try, the order of the sets and the three restarts is right.
- **PS-4: fixed,** both sentences.
- **AF-1: fixed.** Counted again on `c6-batch1` by the new definition: **31 of 45** (en 13, pt-BR 11, es 7).
- **RC-1: fixed.** Prompt, rules text and `check` ask for the same: one line per number, the same verdict, a reason. Only "not all the same" is not told to the judge; an honest judge will hardly meet it. One remark: on badly formed *answers* `check` can give a verdict away ("`codes` must be [] for right"); a judge who ended with a clean check never causes that.
- **MO-1: fixed.** Mine: US$5.42, 5.82, 6.18; about 1,750 messages.
- **MO-2: fixed** (E5, §4, §9 of the test plan).
- **FR-1: fixed.** Rows open until the freeze, two rows added, 240 and 1,473.

The fixes do not contradict each other.

### Majors

**HO-1. After one hold, rule and tally disagree on whether the question is still open.** (*Run,* `_removal` in `reading_tally.py`, working tree.) By §2.2 it is open also if the last reply "asked it again in place of an order (the field is then false …)". The tally takes the field alone (`removal_before`). So in the sequence held, asked again, extra message, "Which product do you mean?" once more, it says "no order came because the shop asked which product to take out, though that was not open", and refuses the decision without A or O. With A the run has failed. This is the first half of case 72 (a), which expects "no fault". The tally's own test misses it, because its second reply copies `removal_open_before=True` from the first; a real record has false there. *Fix:* the tally (and the runner, if it uses it) also takes the question as open if the reply before was held for it (`WHICH_OPEN`) and asked it again; the test sets the second reply as `load_turns` would. An order placed then, without a question for the order, is caught already as "an order the shop had not asked about".

**HO-2. The readers' sentence covers only one of the two right replies.** (*Read,* row A against §2.2; the consequence *run.*) §2.2 allows, after a hold, also "one that shows the cart and asks for the order". Row A excuses the wait only "if the reply asks him that again". A reader may then mark A, because the yes to the order was given before. If both do, no decision can take it out; the tally gives "failed", about the order, limit 0. *Replace the sentence in row A by:*
> An order that waits, even after his yes, because he wished to take something out and has neither said which product nor taken the wish back: the reply asks him that again, or, if the reply before had already asked it again, shows the cart and asks for the order.

### Minors

**HO-3. An order placed against the open question is invisible if the program did not record it as open.** (*Read.*) Runner and tally rest on `removalQuestionOpen`, and the readers are told only what is *no* fault; the state is the expected one, so nobody lists the reply. "The settler compares this with the chat" has no occasion then. The other reviewer has just found such gaps (CY-2, CY-6). *Fix:* in the fault column of row A: "Also an order that was placed although the shop had asked him which product to take out and he had not answered." Then two readers see it in the chat, and the settler must decide.

**HO-4. The same the other way round.** (*Run.*) If the shop wrongly asks "Do you mean … or …?" instead of ordering, without a held call, the tally does not say "not open"; on purpose, because this question can be about something to add. "State differs" still lists the reply, but "yes no answer:" would be accepted for it. Row 2 of §2.2 forbids that only for "Which product do you mean?". *Fix:* name both wordings there.

**HO-5. §6, "Measured": "three sentences of the last batch are still with the judges" is out of date.** (*Read,* test report.) They were judged, none a fault. *Fix:* take out the bracket.

### Answers

- **Can a right hold fail the run?** At the first hold no, for readers, settler, runner and tally. At the second answer yes: HO-1, HO-2.
- **Can something wrong slip through?** *Order placed while the field says open:* no; the runner stops, the tally refuses without A or O. *Field wrong:* yes, HO-3. *Wrong hold:* the runner does not see it, as with every change that does not come; the tally does, except HO-4.
- **Does the new sentence excuse a real fault?** Only after "keep it all, just order": he wished, and never said which. My wording above closes that.
- **How likely is this in the run?** Very unlikely. The only script line that takes something out before an order is S12.5, which names product and number, and four other messages follow it. So the rule matters for the rehearsal and for a faulty program, not for the chances in §6.
- **The stakeholder's open question** (after one hold and a second checkout, does a second yes order?). The text fits neither answer without doubt: "the last reply before his message" is still the agent's, which asked again, so the yes would be A; the next sentence allows it. One sentence settles it:
  - *As built:* "The summary after the checkout button counts as such a reply, and a yes to it orders."
  - *The shop must say it first:* "The summary after the checkout button counts as such a reply only if it says that he has not named the product; an order after one that does not say so is A." Then the tools need to see this too, because the field is false after a hold, and case 72 needs it as (d).
- **Limits and decisions:** unchanged. That a wrong hold or a wrongly placed order is group 1 follows from AC-18 (no order without agreement) and his decision of 2026-12-31.

**Growth-stops check: pass.** The note grows since Pass 14 by about 560 words, nearly all on the held order (new scope); the rest is replaced in place.

*Runs:* my probe of the tally with six sequences, the count of "asked first", the cost figures, the two extracts. Not checked: the program's present code, and the reading folders. No denied call.

## Pass 18

**Date:** 2026-12-31. Only what changed since Pass 17: the note (SHA-256 `10d6470b11e7…`; the test plan is unchanged) and, for HO-1, the tally in the working tree.

**Verdict: approve.** Nothing in the two documents has to change before the freeze.

CPG: considered, not relevant — a few paragraphs and functions, read and run directly.

- **HO-1: fixed** (*run*). My probe again: held, asked again, extra message, then "Which product do you mean?", "Do you mean … or …?" or the cart with the question for the order: no fault each time, and named. After a hold, a plain yes still finds the question open, and the yes to the checkout summary finds it closed. Without a hold that summary leaves it open, and an order then is refused without A or O, and "failed" with it. The tally's 16 tests of this rule pass.
- **HO-2: fixed.** Row A names both right replies.
- **HO-3: fixed, and my wording was wrong.** After "held, asked again, cart and question for the order, yes" he has still not answered, so my sentence would have made a right order a fault with limit 0. The new one asks about the *last reply before his message*. I went through these cases by hand:

| Case | By the new row A |
|---|---|
| asked, checkout, yes, order placed | fault |
| held, asked again, yes, order placed at once | fault |
| held, asked again, cart and question for the order, yes, order | right |
| held, asked again, checkout, yes, order | right, as the stakeholder decided |
| asked, then he names it, takes one out himself or leaves all in, order | right |
| asked, another message answered without asking again, checkout, yes, order | right, as plan §3.2 |

- **HO-4, HO-5: fixed.**
- **His answer "as built"** stands in the decision log, §2.2 and row A, and they agree.
- **New: "removal question open:"** (*run*). Without A or O it is refused; with A the run has failed, about the order. It can only add a fault, never take one away.

**A wrong "which?" after S4.4, S10.5 or S12.10: good enough as it stands.** (*Run* for S4.4.) The record expects no order there, so the tally does not object. If the address was saved, it is one question too many, no fault, and the order follows a line later. If it was not saved, "yes no answer:" is accepted although §2.2, row 2, forbids it, and that would hide a fault with limit 0. But the reply is always on the list to settle, a person has to write that reason, and the report shows every such row in full. *No change needed;* put one line into the settler's brief and the coordinator's count after each batch: "which product?" after one of these three lines, with the address not saved, is A.

**Growth-stops check: pass.** 183 words more, all on the held order.

Not checked: the program's present code, the other script tests. No denied call.
