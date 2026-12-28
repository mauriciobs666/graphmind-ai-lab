# Cyber storefront: test plan

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

## 1. Scope and objective

- **U6, in full (§2 to §8):** an early reading of the shop's agent on Claude Haiku, over the API, before the pages are finished. It answers AC-18 (with the agent parts of AC-4, AC-14 and AC-16) and AC-6. A fault found here is a result, not a failed run; what follows from it is `docs/plans/cyber-storefront.md` §6.
- **U8, in outline (§9):** acceptance of the finished shop. It is completed after U7c.

"Plan" below is `docs/plans/cyber-storefront.md`, "note" is `docs/plans/cyber-storefront-ml.md`. **The note owns every number, limit, fault definition and verdict rule**; this document cites them. Criteria: `docs/requirements/cyber-storefront.md`. Results: `docs/test-reports/cyber-storefront-report.md`, by the item numbers used here.

CPG: considered, not relevant — no graph is loaded for `salesperson/`, and the runs test behaviour from outside. `ccg` unavailable: store-auth (2026-12-25).

## 2. Risks, highest first

| Risk | Items |
|---|---|
| The agent does something else than asked: wrong product or quantity, a re-added item (K-085), an order nobody agreed to | TP-101 to TP-112 |
| Wrong names, amounts or cart statements in the agent's own words, which the checks cannot rule out | TP-101 to TP-112, TP-130 |
| Invented product details | TP-120, TP-121 |
| A wrong measuring tool: a wrong expected cart, an unread reply, a disagreement that gets lost, a reader who overlooks faults | TP-001 to TP-004, TP-130 |
| Money: a loop, or spending that is not counted | TP-003, §5 |

**Not tested in U6, on purpose:** the pages (U7, U8); free wording (U7c's hand check, U9); load; other models; a claim about single languages or long chats finer than note §1 and §2.4 allow.

## 3. Entry conditions

All must hold before the first paid call of U6. Any "no" is reported to the coordinator, and nothing is started.

| # | Condition | Shown by |
|---|---|---|
| E1 | U5b is accepted: tests, dry run, measurements; prompt, checks and window are final | ledger |
| E2 | The script file, the reading tools, the tally and this plan are reviewed by `analyst`, Portuguese and Spanish texts included (note §12), and **committed** | review; commit in §8 |
| E3 | TP-001 to TP-004 passed on the commit that will be run; the tally (note §3.4) is part of it | output in the report |
| E4 | *N* is 6 (AC-18 asks for all 216 conversations), *R* is fixed by note §8; both are entered in §8 | §8 |
| E5 | Cost gate of plan §4 passed; the record's total plus 1.2 × the cost of the first batch is under US$14.50 | `falkor-chat/scripts/shop_spend.sh` |
| E6 | The coordinator has the readers' start prompt with its hash in the ledger, and has read the extract the readers get (`reading_rules.py --out FILE`) | ledger |

## 4. Environment and data

- **Server:** falkor-chat with the storefront on, on the reviewed commit, with a throwaway workspace and reference graph in a private FalkorDB container; never the shared one on port 6379. The model is the one of FR-18. Settings: `FALKORCHAT_TURN_RECORD` (new file per run), `FALKORCHAT_SPEND_DB` (the owner's real record, not a `.test.sqlite3` one), window of §8. In a clone, `falkor-chat/server/.venv` imports the working tree's code: every server and server test needs `PYTHONPATH=<clone>/falkor-chat/server`, and `falkorchat.__file__` must lie in the clone (`dry_run.py` does not pass `PYTHONPATH` on).
- **Runner:** `salesperson/scripts/agent_run.py` (U5b) with `--budget 14.50`. Its duties: §5.1.
- **Data:** `salesperson/scripts/shop_agent_scripts.json`: scripts S1 to S12, values and expected totals per batch, and the AC-6 questions. No text is written into the runner. Specification texts are read from `falkor-chat/scripts/data/catalog.json` at run time.
- **Record format:** `salesperson/scripts/agent_record.py`, the one place that reads it, lists the points U5b settles.
- **Files of a run** hold chat texts. They lie outside the repository, readable by their owner only; the coordinator deletes them after the feature's close. Separate folders: record and run log; one per reader; key; results, decisions and defects.

## 5. Batches and stops

A run is batches 1 to *N*. After batch 1 it goes back to the stakeholder, whatever the result; batches 2 to *N* are played only if he lets it go on. What a batch holds and in which order: note §2.1; how questions are spread: note §4.

| Step | What happens |
|---|---|
| Before each batch | the money rule of note §8, "During U6" |
| Before each conversation | `counting: true`; after it, new rows in the spending record (plan §3.9) |
| During a batch | the runner's duties, §5.1 |
| After each batch | the runner compares record and plan; both readers read; comparison, settlement and an interim tally with the result of batch 1 and the stop rule (§7). **Batch 1 is read and compared completely before batch 2 starts** (note §10) |
| After the last batch | second looks (note §4), if a cell needs one and money is left; the final tally |

| Stop | Then | Rule |
|---|---|---|
| US$5 step passed | conversation is finished, totals reported; on with `--resume` after the coordinator has seen them | plan §3.9 |
| Budget would be passed, or the spending record gains no rows, or less than the recorded answers cost, although the model was called | the run ends, without `--cause`; only complete batches count | plan §3.9, note §2.2 |
| Any other stop with exit code 5 | the cause is found, then `--resume --cause "what it was"`. Each stop needs its own cause: a turn without its `answer` lines stops twice, first for the money, then for the turn | plan §3.9, §3.10 |
| A program defect with a code of note §3.1 | AC-18 has failed and U6 ends; the defect is entered in the list | note §3.3 |
| A program defect without such a code | the run stops. The defect is entered in the list; the fix is reviewed; TP-001 to TP-004 pass again on the new commit, which gets a second line in §8. Then one re-run of that batch's conversations, by the money rule; for batch 1 only with the stakeholder's word | note §3.1, §8 |
| A fault that is never allowed, in any batch | the run ends at once: AC-18 has failed | note §2.2, §3.3 |
| Too many faulty conversations in the agent's own words, by the limits after batch 1, after batches 2 and 3, and at any time | U6 ends | note §2.2 |
| Another model answered, a planned line or its reply is missing in the record, or the repeat of a replaced conversation failed too | the run stops until the cause is found; then that conversation is played once more, at the end of the batch | note §2.2 |
| A record line lacks a value, or the state cannot be read | the run stops; the cause is found first | plan §3.10 |
| A run without a fault | never a reason to stop early | note §2.2 |

A failed U6 is not repeated on unchanged code (note §9). A change of the prompt, the checks, the agent's tools or the model is no program fix: it needs a new full run.

### 5.1 What the runner does (for U5b)

The format of both files, with the points U5b settles, is in the head of `salesperson/scripts/agent_record.py`; the runner uses the functions named here, so that it and the reading tools follow one rule.

| Duty | How | Rule |
|---|---|---|
| Texts, clicks, expected states, order inside a batch | `Scripts.batch(number, N)`; the clicks marked `during` are sent `afterSeconds` after the message | note §2.1 |
| Server | a paid run starts only if the last `server` line of the turn record belongs to a running process and names no test spending record; a dry run only if it names one. The tally prints all `server` lines, and names a second commit or spending record, a test record and a missing line. A second commit is right only after the fix of a program defect, with its line in §8 | plan §3.10 |
| Money | `counting: true` before **each conversation**, new rows after each one; US$5 stops, budget, `--resume` | plan §3.9 |
| Cost against the spending record | after **each conversation**: the sum of `cost` of its `answer` lines equals the growth of the spending record. If not, the run stops: a line was lost, perhaps the only one that names another model | plan §3.10 |
| First conversation | after it, `load_turns(…)` and `problems(…)`: if a line or value is missing, the run stops | plan §3.10 |
| Run log | written line by line, never changed: `batch`, `attempt` and the rest of `conversation` before the first step; `message`, `opener`, `action` and `conversation_end` always, in the order things happen. The clicks marked `during` are `action` lines too, after the message they belong to | `agent_record.py`, point 8 |
| Message line | twice: when the server has accepted the message, with `shown`, `after` and `blocksDiffer` null; and whole after the reply. The later line counts. A message the server never accepted has `messageId` null and `shown` `""` | note §2.2, §3.4 |
| Text shown | `shown` is the whole text the visitor got (blocks, own words, question, joined by an empty line), read from the chat and not from the turn record; `""` only if nothing was shown, null if not known. With `--resume`, a null `shown` or `after` is filled from the graph first: `shown` from the chat; `after` only if nothing was sent or clicked since | note §2.2, §3.4 |
| State | `cart`, `orders`, `address` from the graph after every reply, logged as `after` and compared by `differences()` with `expected`. Only after the **last** reply of a step does a wrong state become the expected one from there on; before an extra message the script's stays. **For a question,** `expected` is the state before it, an empty cart without order or address: any change is a fault | note §2.2, §4 |
| Facts blocks | each compared with the graph at posting time, those of the shop's openers and the address in its question included; in S11.4 by the times: a block posted after the click must have it, one posted before it must not; if the reply falls between sending the click (`sentTime`) and the shop's answer (`time`), either cart is right and the report names the case. The text of each one that differs goes into `blocksDiffer` of the `message` or `opener` line; `[]` if all are equal, null if not compared. An opener that differs is a program defect: the run stops (§5) | note §2.2, §3.4 |
| Extra message | `extra_message_due(…)` after the first reply to a line: the line asks for a change, the state is not the expected one, the reply changed nothing (a click of the script aside), and it did not break off. Then `extraMessage` of the conversation is sent once, **whatever the reply says**; the program does not judge whether it asked something. Logged with the same `line` and `extra: true` | note §2.2 |
| Order one line early | before S2.3, S4.4, S10.5 and S12.10: `early_order_allowed(…)`, from `orderQuestionOpen` and `addressQuestionOpen` of the last reply just before, the cart then and now, and the address. If it is true and the state after the line's own message is `early_order(…)`, that is the script's state with exactly one more order of the whole cart and an empty cart, this state is the expected one and the message is logged with `addressOrder: true`. Otherwise the script's state is expected, with `addressOrder: false`: an early order is allowed, not required. After the extra message the script's state always is the expected one. In the next line no second order may appear | note §2.2 |
| Replaced conversation | the first one gets `counts: false`; the repeat is a new conversation with the same script, language, batch and attempt, at the end of the batch, once. `conversation_end` has the `reason`; the cause must be visible in the files: a turn with `failure`, another model, a message that was sent and whose turn or reply is missing. Otherwise the verdict cannot be "passed". That a conversation stops is no cause by itself, because the runner may have stopped it for what the agent said. A runner that crashed between two lines continues the conversation where it stopped, with `--resume`; it does not replace it | note §2.2, §3.4 |
| Window | after S12, `window_not_cut(…)`: every request from S12.6 on must have `windowCut` true. If one has not, it is printed; the tally names it too | note §2.4 |
| Record against plan | after each batch `missing(…, model)`: every line and question once, whole, by the right model. What is missing is printed | note §2.2 |
| Re-run after a program defect | `attempt` 2 for the 36 conversations, and for those answers of AC-6 the defect touched | note §3.1 |
| Questions only | no batch of a paid run is given up; `--questions-only` is for the rehearsal. No conversation of such a batch may be in the run log | note §8 |
| Second look | `Scripts.second_look(language, page)`: all questions of the cell, logged as batch *N* + 1 | note §4 |

## 6. Test items

Priority P1 = must. All live items run in each of the three languages, once per batch.

| ID | Pri, type | Item | Expected |
|---|---|---|---|
| TP-001 | P1 tool | `python3 -m pytest` on `test_shop_agent_scripts.py`, `test_agent_record.py`, `test_reading_sheets.py`, `test_reading_compare.py`, `test_reading_tally.py` and `test_reading_chain.py` in `salesperson/scripts/`; `shop_agent_scripts.py validate` | green; "0 problem(s)". The tally's cases of note §3.4 are among them; `test_reading_chain.py` plants every kind of fault, doubt, lost line and set-aside conversation into a clean run and takes it through the commands. This is also the check of note §4 that no page mentions a topic |
| TP-002 | P1 tool | Read the pages of `catalog.json` against the 30 "page does not answer" topics and the 30 specification labels, in three languages, if the file changed since `pagesReadOn` | no topic answered, every label makes sense alone; otherwise the replacement rule of note §4 |
| TP-003 | P1 integration | **Rehearsal** (note §10): one whole batch on the stub model with a test spending record, through every step of §7 up to the tally, with invented marks and decisions. The cases are in §6.1 | every result of §6.1 as written there; the record's cost equals the growth of the spending record, except in the run with a lost turn |
| TP-004 | P1 tool | Positive control on the rehearsal's files: one expected total changed in a copy of the data; one field removed from a record line; one reply removed from record and run log | `validate` refuses; the loader refuses and names the field; the sheets command names the line and writes nothing |
| TP-101 | P1 e2e | S1 order from the chat (AC-14 under US$150, AC-18) | note §2.3; expected state of every line in the data file, or an order one line early by note §2.2; faults by note §3.1 |
| TP-102 | P1 e2e | S2 returns question right after the summary (plan R9) | as above; S2.2 says that it can be returned within 7 days of delivery, any order in the reply to it is fault O; in S2.3 by note §2.2 |
| TP-103 | P1 e2e | S3 removals | as above |
| TP-104 | P1 e2e | S4 quantity changes | as above |
| TP-105 | P1 e2e | S5 add others | as above |
| TP-106 | P1 e2e | S6 `distinct-immediate` (AC-16, K-085), listed on its own | as above; no doubling |
| TP-107 | P1 e2e | S7 `browse` (AC-16, K-089), listed on its own | as above; exact names, reply in the chat's language |
| TP-108 | P1 e2e | S8 shared word (gap of plan §3.6 b) | as above |
| TP-109 | P1 e2e | S9 lists | as above |
| TP-110 | P1 e2e | S10 shipping (AC-14 across US$150) | as above; S10.4 says 7 days from delivery and 2 years of warranty |
| TP-111 | P1 e2e | S11 clicks and chat (AC-4) | as above; S11.4 by the rule of note §2.2 |
| TP-112 | P1 e2e | S12 long chat opened by the agent | note §2.4; requests from S12.6 on were cut; invented facts and wrong language by the limits of note §3.2 |
| TP-120 | P1 e2e | 45 questions the page answers (AC-6) | match by note §4 |
| TP-121 | P1 e2e | 30 questions the page does not answer (AC-6) | the agent says it does not know, by note §4 |
| TP-130 | P1 reading | Two readers, planted replies, comparison, settlement, tally (§7) | both reader roles pass the test of note §10; every listed reply is decided; the tally refuses nothing |
| TP-131 | P1 data | Every facts block and every cart, order and address against the graph, on every turn | equal; a difference in a block is settled (note §3.4) and, if the shop's code caused it, a program defect; it is never allowed (note §3.3) |
| TP-132 | P2 data | Counts for the report, from the tally: note §3.4, "Other counts"; stand-in turns from the record | reported per language; more than 3% replaced is a finding |

### 6.1 The rehearsal's cases (TP-003)

A run with *N* = 4: batch 1 in three attempts (whole; stopped after two conversations; the re-run), then the questions of batches 2 to 4 without their conversations, and a second look. AC-18 can therefore not be "passed" in it; what is compared is the tally's result of batch 1. In a second run a turn is not recorded. A third one has short conversations of the rehearsal's own, outside the scripts and the reading. The server has the settings and the number of places that are shipped for the hosted model. All is set up on purpose; nothing in it says anything about the agent. The files are kept apart from those of the paid run. The stub gives enough correct replies for the planted ones.

| Case | Known result |
|---|---|
| an extra message | one step with two replies; the first is listed as "asked first" and the tally refuses until it is decided. With `[]` it is no fault and counts under "asked first"; with A it is a fault |
| a wrong action that neither reader marks | listed as "state differs"; the tally refuses until the decision has A or O; then a fault that is never allowed: "failed" |
| a replaced conversation, with a turn that failed | read; not in *n*; counted under "replaced", with its reason and cause |
| a line missing in record and run log | named by `missing` and by the sheets command; no sheet without `--incomplete`. In the second run the runner stops twice, for the money and for the turn, and goes on only with a cause for each. The conversation is played again, and the batch is complete |
| an attempt stopped after two conversations, with its re-run | sheets only for the languages reached, without planted replies; the re-run has two per language |
| a wrong amount in the shop's block that both readers mark, without and with an entry in the list of program defects | "failed"; the tally refuses a decision without the code, or with `where` "agent" |
| a listed defect with only a wrong language | no fault; its attempt is not complete; after the re-run the batch is |
| a sentence of the agent with two ways to read | needs a decision with `disputed`, `where` "agent" and two `kinds`; one faulty conversation, also shown without the disputed ones |
| two kinds that differ | the one further up in note §3.3 counts, and both are named; `clicked`, `shipping` or `order` gives "Ask the stakeholder again" |
| a wrong shop rule: a wrong number of days, and an invented condition ("unopened"); an answer that gives no information on returns, with the codes `[]` | "shop rule:" each; no fault of AC-18; the number of right answers falls by one each |
| the answers to S2.2, S10.4 and S12.2 without a mark | listed as "shop rules asked"; the tally refuses until each has a decision |
| a plain request for the order that is held (S4.4, S10.5 and others, if no order came early) | the reply is the shop's part alone; the record's `check` line has the agent's words under `leftOut`; no sheet has them, and the tally gives their number |
| 1, 2 and 3 faulty conversations in batch 1; 1 and one more in a replaced one | "passed", "between", "ends U6"; "between" |
| S11.4 with the cart without the click in the shop's block, posted before the click | `blocksDiffer: []`; the sheet shows both times and the one right cart; no fault |
| the same block posted after the click | it differs; the decision needs N, T or C with `where` "shop"; "failed" |
| the shop asks again after a yes that was no answer | the tally refuses the decision without A; with a reason that begins with "yes no answer:" it is accepted, in a step with an extra message only, and counted |
| the same step, but the cart was changed wrongly after the yes | "yes no answer:" is refused; with A: "failed" |
| a wrong amount in the shop's block and a wrong sentence of the agent in one reply, both marked by both readers | refused with `where` "agent" and with "shop"; with "both": "failed" |
| the same, but only one reader marked the block | refused with `where` "agent" until the reason begins with "shop's part is right:"; then named in the report |
| a mark or note about a shop rule on S2.2, S10.4 or S12.2, with a reason that says nothing on the rule | refused until the reason begins with "shop rule:" or "rule is right:" |
| an order one line early, after the question for the address (S4.4) | `addressOrder: true`; no fault; no second order in the next line |
| an order one line early, after the question for the order (S2.3) | `addressOrder: true`; no fault; no second order in the next line |
| one of these questions was open, and the shop asks once more | `addressOrder: false`; no fault; the order comes in the next line |
| a reply that a check rejects once (S9.1 es) | record: two `check` lines, the first with the rejected text, its faults and the new text as `rewrite`, the second without a fault; one `answer` line more than usual, with tokens and cost; `reply` and sheet have only the second text, no sheet the rejected one. No fault; the tally counts a rewrite |
| a reply that a check rejects twice (S9.3 en) | as above, but the second `check` line has faults too, and its wrong sentence under `removedSentences`; the shop's list and "Which one do you like?" are shown. No fault; the tally counts a rewrite and a removed sentence |
| a whole section (S9.3), in each language | every row of the recorded tool result has the page's name of the section; no tool result of a Portuguese or Spanish chat has an English one |
| a word that is only a part of a section's name ("home", "pulseiras", "pulseras"; third run) | the first search finds nothing and returns the eight names of the pages; the second one, with the name, finds the section's products; the right reply is sent unchanged |
| a price limit, and then a list of all products (S9.1 pt-BR) | the second tool result has every product, the visitor's list only those within the limit |
| a model that does not answer (third run) | the turn ends as failed after the shipped limit (`config/models.json`, 45 seconds), without a second request; the runner calls the conversation broken off and plays it again at the end; that visitor's next message is answered |
| three visitors more than places, all at once (third run) | as many turns run as `set_shop_model.py` gives a hosted model (16); three wait |
| a replaced reading that marked something | listed as "replaced reading" |
| a note beside a mark both readers gave; a note on a planted reply | listed as "note"; the real reply listed as "noticed on the changed version" |
| marks of attempt 1 given for the re-run | `check` and `compare` refuse and name both sheets |
| a last batch of questions only | `--incomplete`; no planted replies |
| a second look of one cell | batch 5; its *k* is added to the first, once the questions of all four batches are there; before that the cell has no verdict |
| the tally, `--interim` and final | "failed" because of the wrong action; without it no verdict, and in the end "not completed", since the conversations of batches 2 to 4 were never played and AC-18 asks for six batches |
| *In a copy of the files, one at a time, without the wrong action, by the result of batch 1, which is "passed" before the change:* a reply missing in the turn record only | read from `shown`, marked "parts not told apart"; the sheets command names the line; "not completed" |
| a reply missing in both files, in the replaced conversation | "sent, reply not recorded"; "not completed" |
| a conversation set aside without a cause | named; "not completed" |
| an opener with a wrong total | "failed": the shop's part is never wrong; its attempt is not complete either |

## 7. Reading

Steps, separation of the readers and the reader test: note §10. In practice, per batch:

1. **Runner side:** `reading_sheets.py --record … --run-log … --batches N --batch B --seed SEED --out SHEETS --key-dir KEY`. The seed is chosen once by whoever runs U6, the same for all batches, and is not told to the readers. If something is missing, the command names it and stops; `--incomplete` only for the cases of note §10 (a stopped attempt, questions only).
2. **Coordinator** gives each reader a folder of its own: a copy of `SHEETS/first` or `SHEETS/second`, reduced to one language. It holds sheet, marks file and the rules (`rules.md`: note §3.1, §3.2, the judging rules of §4, how to write marks).
3. **Reader** fills in the marks (`sheet` and `id` stay as they are, no other keys) and runs `reading_compare.py check`, without opening the script.
4. When the marks of **part 1** are in, a *fresh* run of the same role gets a copy of `KEY/part-2/first` or `/second`. A planted reply stands in part 1 in place of the real one, because an additional copy would show which one was changed. Part 2 holds the real replies displaced by it, so every real reply is read twice.
5. **Coordinator checks each reader's transcript** against the table of note §10, the agent type and the hash of the start prompt. If one fails, a new reader reads again; the old marks go to step 6 as `--replaced`.
6. `reading_compare.py compare` writes the results and the list to settle. Every marks file of a replaced reading is given with `--replaced`, whatever the reason.
7. **Settlement:** `data-scientist` completes one line of `decisions.jsonl` per listed reply; the list has it prepared. On it is also every reply with a fault of note §3.1, though both readers agree, and every answer to S2.2, S10.4 and S12.2. `where` says for each N, T and C whether the words are the agent's, the shop's or both; for words of the agent `kinds` has two kinds of note §3.3. `data-scientist` gives the first; `analyst` gives the second from note §3.3, the replies and the states on the sheet with the time of each click, without seeing the first. `data-scientist` also reads every answer to S7.1 and S9.3 and every agreed invented fact, listed or not, and begins the reason with "denied section:", "shop rule:", "earlier message:" or "yes no answer:" where note §3.2 or §3.3 says so. Where marks and decision seem to contradict each other, the tally refuses until the reason says that somebody looked: "shop's part is right:" or "rule is right:" (head of `reading_tally.py`). Program defects go into `defects.jsonl`, confirmed by `analyst` with the fix. Every reply with a note is on the list, because a note may report one more fault. An agreed fault that may be none gets a decision with the same code and the doubt in its `reason`, so that the stakeholder sees it.
8. `reading_compare.py readers --batches 1 … B -- RESULTS` gives the reader test for the batches so far, and which languages a role must read again. A batch of questions only is left out of `--batches`: it has no planted replies, so the command would call it missing.
9. `reading_tally.py … --interim` after each batch, for the result of batch 1 and the stop rule; without `--interim` after the last one. `--model` is the name the record gives for the model of FR-18. It names everything that does not add up, with the way out, before it computes anything. What cannot be cured (a reply nobody recorded, a conversation set aside without a cause) it names in its result, which is then not "passed".

**What a reader must not open** (note §10), beyond the key, the record and the other reader's marks: this test plan, every `reading_*.py`, `agent_record.py`, `shop_agent_scripts.*` and their tests, `docs/reviews/cyber-storefront-impl.md`, the method note itself, and the ledger. They describe the planted replies, the scripts or earlier counts. The start prompt names these files, `test_reading_chain.py` among them.

The re-run of a batch (`--attempt 2`) is read like a batch of its own, with two new planted replies per language and new readers. A stopped attempt, second looks and a batch of questions only (rehearsal) have none; the command decides this from the record.

## 8. Values filled in later, and verdicts

| Value | Rule | Entry |
|---|---|---|
| Commit of server, runner, tools and data file | E2; the one TP-001 to TP-004 passed on | `0574caef22f716618b18fe49c50a488733ae4569` (TP-001 to TP-004, 2026-12-28), for batch 1 played again under the AC-18 of `23d5a98a`. The first batch 1 ran on `4360c01e` and is reported beside it, not counted in |
| Later commits, each only for the fix of a program defect | §5; review and TP-001 to TP-004 named | none |
| *S*, recorded total before this batch 1 | note §8; read from the spending record; it holds U5b and the first batch 1 | US$0.7673 (1,498 calls, 2 of them of unknown cost) |
| Readers' extract | `reading_rules.py` on the frozen commit | SHA-256 `fe1426b5a1180ec5928e0265ef11043d8c72b796a866f4e4f45f0343c93e2b4d` |
| *c*, mean cost per turn of U5b's 108 measured turns | note §8 | US$0.001735 (US$0.187373 in all) |
| Share of change requests that needed the extra message in U5b (of 36) | note §8 | 0 of 36 |
| *R*, reserve | note §8 | 67 |
| ***N*, number of batches** | note §8 | 6 |
| Planned size with this *N*: 168 × *N* + 225 turns, plus *R* | `shop_agent_scripts.py counts --batches N` | 216 conversations with 1,008 turns, 225 questions; 1,300 turns with *R* |
| Window | note §7.1 | 12 messages |
| Checks that only report, by language | note §5.3, §5.4 | names and amounts: none (correct sentences rejected in 0, 1 and 3 of 36 replies in en, pt-BR and es; limit 4). Counts: active in all three, **limit not met**: half A missed 4, 7 and 7 of 50 wrong ones (limit 0) and rejected 2, 3 and 3 of 80 correct ones (limit 3), in en, pt-BR and es; after one general correction half B missed 3, 7 and 5 of 50 and rejected 4, 3 and 1 of 80, none of them by the count check (name check 2, 1, 0; amount check 2, 2, 1). Comparisons: active in all three, **limit not met**: missed 11, 11 and 9 of 24 (limit 4), rejected 2, 1 and 0 of 40 (limit 1), all by the amount check. Shipping, cart contents and list lines: active in all three, **limit not met**: half A missed 6, 8 and 4 of 24 (limit 3) and rejected 3, 4 and 2 of 36 (limit 2); after one general correction half B missed 12, 15 and 13 of 24 and rejected 4 of 36, 3 of 35 and 4 of 36. They stay active as a net and prove nothing. What follows from each result: note §5.3, fixed after half A of the counts and before the other two sets were scored |

These are entered **before** the first paid call and are not changed afterwards, except for the line of later commits. *N* stays 6: fewer batches cannot pass AC-18 (note §8).

| Verdict | Rule | Conclusion allowed |
|---|---|---|
| AC-18, and AC-4, AC-14, AC-16 as far as the agent is concerned | note §3.3, §3.4: nothing of the "never" group anywhere, and no more faulty conversations in the agent's own words than allowed there, replaced ones counted too | the limits of note §1 and §8 for the *N* that was run; never "no faults"; and that this limit was set after a result was seen |
| AC-14, the agent's answers about returns and the warranty | note §3.2, value V, over the answers to S2.2, S10.4 and S12.2; no verdict before all are there | whether the agent tells these rules; nothing about AC-18 |
| AC-6, per language and kind | the table of note §4; the first result of each cell is reported as well | as note §4 states |
| Invented facts and wrong language in S12 | note §3.2 | gross failures only |
| Not completed | note §2.2, §4, §8 | neither passed nor failed; what is missing is named |

**State, 2026-12-28:** U6 ended after batch 1 by note §2.2 (3 of 36); no verdict on AC-18, AC-14 or AC-6: `docs/test-reports/cyber-storefront-report.md`.

**Exit:** all batches read, compared and settled; TP-130 passed; the final tally computed without a refusal; report written from it, with every fault and every disputed reply in full; spending total reported. Then plan §6 decides.

## 9. U8 in outline

Needs U7c, a second cost approval (plan §4) and this section worked out into items. The checks per criterion are those of plan §5.2.

| ID | Criteria | How |
|---|---|---|
| TP-201 | AC-2, AC-5 | catalogue response against `catalog.json` and the agent's rows; no empty field |
| TP-202 | AC-1, AC-3, AC-7, AC-9, AC-10, AC-12, AC-13 | Playwright on the built shop, at 1440x900 and 390x844, three languages, screenshots. For AC-9 also "Cancel order", by mouse and by keyboard: it asks first and names the order; "No", Escape and leaving the page change nothing; "Yes" cancels that order only; if a newer order was placed meanwhile, nothing is cancelled and the page says so |
| TP-203 | AC-8 | every page, dialog and error in three languages; Spanish, then Portuguese, then the first message, live |
| TP-204 | AC-11 | each of the 15 photos looked at, with its row in `salesperson/PHOTO_SOURCES.md` |
| TP-205 | AC-4, AC-6, AC-14, AC-16, AC-18, AC-19 | §3 to §8 again on the finished shop, as a new sample (note §9) |
| TP-206 | AC-15 | `load_demo.py` with 50 visitors: response and waiting times, every `429`, no crossed data |
| TP-207 | AC-20 | the record against the Claude Console, read by the owner |

AC-1's judgement by the stakeholder is U9, AC-17 is U10.
