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
