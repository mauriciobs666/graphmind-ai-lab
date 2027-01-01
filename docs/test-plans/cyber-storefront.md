# Cyber storefront: test plan

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0081 · **Item:** `GAL-F0081`

## 1. Scope and objective

- **U6, in full (§2 to §8):** an early reading of the shop's agent on Claude Haiku, over the API, before the pages are finished. It answers AC-18 (with the agent parts of AC-4, AC-14 and AC-16) and AC-6. A fault found here is a result, not a failed run; what follows from it is `docs/plans/cyber-storefront.md` §6.
- **U8 (§9):** acceptance of the finished shop.

"Plan" below is `docs/plans/cyber-storefront.md`, "note" is `docs/plans/cyber-storefront-ml.md`. **The note owns every number, limit, fault definition and verdict rule**; this document cites them. Criteria: `docs/requirements/cyber-storefront.md`. Results: `docs/test-reports/cyber-storefront-report.md`, by the item numbers used here.

CPG: considered, not relevant — no graph is loaded for `salesperson/`, and the runs test behaviour from outside. `ccg` unavailable: store-auth (2026-12-25).

## 2. Risks, highest first

| Risk | Items |
|---|---|
| The agent does something else than asked: wrong product or quantity, a re-added item (K-085), an order nobody agreed to | TP-101 to TP-112 |
| Wrong names, amounts or cart statements in the agent's own words, which the checks cannot rule out | TP-101 to TP-112, TP-130 |
| Invented product details; an answer that the visitor does not get, because the agent declares its message wrongly | TP-120, TP-121, TP-140 |
| A wrong measuring tool: a wrong expected cart, an unread reply, a disagreement that gets lost, a reader who overlooks faults | TP-001 to TP-004, TP-130 |
| Money: a loop, or spending that is not counted | TP-003, §5 |

**Not tested in U6, on purpose:** the pages (U7, U8); free wording (U7c's hand check, U9); load; other models; a claim about single languages or long chats finer than note §1 and §2.4 allow.

## 3. Entry conditions

All must hold before batch 1. Any "no" is reported to the coordinator, and nothing is started.

| # | Condition | Shown by |
|---|---|---|
| E1 | Server, prompt, checks and window are final and accepted; the trials (TP-140) are over: the stakeholder accepts the missed limits of the second one, and no third is played | ledger |
| E2 | The script file, the reading tools, the tally and this plan are reviewed by `analyst`, Portuguese and Spanish texts included (note §12), and **committed** | review; commit in §8 |
| E3 | TP-001 to TP-004 passed on the commit that will be run | output in the report |
| E4 | *N* is 6 (AC-18 asks for all 216 conversations), *R* is fixed by note §8; both are entered in §8 | §8 |
| E5 | Cost gate of plan §4 passed; the record's total plus 1.2 × the cost of the first batch is under US$6.00 (note §8) | `falkor-chat/scripts/shop_spend.sh` |
| E6 | The coordinator has the start prompts of the readers and of the judges with their hashes in the ledger, and has read the extract the readers get (`reading_rules.py --out FILE`) | ledger |
| E7 | The start is approved: the trial and batch 1 once each; anything else, also a second start of these, needs the stakeholder's word (`--approval "who, when, what"`) | ledger; the runner refuses without it |

## 4. Environment and data

- **Server:** falkor-chat with the storefront on, on the reviewed commit, with a throwaway workspace and reference graph in a private FalkorDB container; never the shared one on port 6379. The model is the one of FR-18. Settings: `FALKORCHAT_TURN_RECORD` (a new file, and so a new server start, for each of trial and batch 1: the runner refuses a record with another run's turns), `FALKORCHAT_SPEND_DB` (the owner's real record, not a `.test.sqlite3` one), window of §8. In a clone, `falkor-chat/server/.venv` imports the working tree's code: every server and server test needs `PYTHONPATH=<clone>/falkor-chat/server`, and `falkorchat.__file__` must lie in the clone (`dry_run.py` does not pass `PYTHONPATH` on).
- **Runner:** `salesperson/scripts/agent_run.py`; `--budget` is a total of the spending record, at most 6.00 for U6 (note §8); the program itself has no upper bound for it. Its duties: §5.1.
- **Data:** `salesperson/scripts/shop_agent_scripts.json`: scripts S1 to S12, values and expected totals per product set, the set of each batch (`setOfBatch`), and the AC-6 questions. The trial: `shop_alone_trial.json` beside it. No text is written into the runner. Specification texts are read from `falkor-chat/scripts/data/catalog.json` at run time.
- **Record format:** `salesperson/scripts/agent_record.py`, the one place that reads it.
- **Files of a run** hold chat texts. They lie outside the repository, readable by their owner only; the coordinator deletes them after the feature's close. Separate folders: record and run log; one per reader and per judge; keys of the sheets and of the judges; results, lists, decisions and defects.

## 5. Batches and stops

A run is batches 1 to *N*. The result of batch 1 goes to the stakeholder, whatever it is; without a further word of his, batches 2 to *N* follow only a "passed" one, and not before he has decided on a gap in the shop's rules if one showed (note §2.2, §3.3). What a batch holds and in which order: note §2.1; how questions are spread: note §4.

| Step | What happens |
|---|---|
| Before each batch | the money rule of note §8, "During U6" |
| Before each conversation | `counting: true`; after it, new rows in the spending record (plan §3.9) |
| During a batch | the runner's duties, §5.1 |
| After each batch | the runner compares record and plan; then all of §7, up to an interim tally with the result of batch 1 and the stop rule. **Batch 1 is read and compared completely before batch 2 starts** (note §10) |
| After the last batch | second looks (note §4), if a cell needs one and money is left; the final tally |

| Stop | Then | Rule |
|---|---|---|
| US$5 step passed | conversation is finished, totals reported; on with `--resume` after the coordinator has seen them | plan §3.9 |
| Budget would be passed, or the spending record gains no rows, or less than the recorded answers cost, although the model was called | the run ends, without `--cause`; only complete batches count | plan §3.9, note §2.2 |
| Any other stop with exit code 5 | the cause is found, then `--resume --cause "what it was"`. Each stop needs its own cause: a turn without its `answer` lines stops twice, first for the money, then for the turn | plan §3.9, §3.10 |
| A program defect with a code of note §3.1, a wrong cart change alone excepted | the verdict follows the limits; the defect is entered in the list, and a run on the corrected program is a new one | note §3.1, §3.3 |
| A program defect without such a code, or with a wrong cart change alone, as long as these do not end U6 (note §2.2) | the run stops. The wrong change stays in the count. The defect is entered in the list; the fix is reviewed; TP-001 to TP-004 pass again on the new commit, which gets a second line in §8. Then one re-run of that batch's conversations, by the money rule; for batch 1 only with the stakeholder's word | note §3.1, §8 |
| A fault that is never allowed, in any batch | AC-18 has failed and the run ends. What the program can see (a wrong change of address or order, a block that differs, words of the agent in a reply of the shop alone) stops the runner before the next message, with exit code 5; the coordinator looks at the reply before anything else is played | note §2.2, §3.3 |
| A wrong cart change | the runner notes it and goes on, the coordinator looks at it. At the second conversation with one in batch 1, later at the third of the run: exit code 5, as above; if the reading confirms them, U6 ends | note §2.2 |
| Two conversations with a wrong cart change, found when batch 1 has been read | U6 ends | note §2.2 |
| Too many faulty conversations in the agent's own words, by the limits after batch 1, after batches 2 and 3, and at any time | U6 ends | note §2.2 |
| Another model answered, a planned line or its reply is missing in the record, or the repeat of a replaced conversation failed too | the run stops until the cause is found; then that conversation is played once more, at the end of the batch | note §2.2 |
| A record line lacks a value, or the state cannot be read | the run stops; the cause is found first | plan §3.10 |
| A run without a fault | never a reason to stop early | note §2.2 |

A failed U6 is not repeated on unchanged code (note §9). A change of the prompt, the checks, the agent's tools or the model is no program fix: it needs a new full run.

### 5.1 What the runner does

The format of both files is in the head of `salesperson/scripts/agent_record.py`; the runner uses the functions named here, so that it and the reading tools follow one rule.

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
| Wrong cart change | told from a wrong order or address by the rule of note §3.3, with the same function as in the tally. Written to the journal with conversation and line, once each, not for a reply of another model; counted by conversation since the present attempt or second look was started, replaced ones and questions included, and added to the number that the tally gives for everything read before (`--cart-faults`): needed at the start of every batch but the first attempt of batch 1. An earlier attempt is read before the next one starts. A change that did not come, or only in part, is not seen here | note §2.2 |
| Extra message | `extra_message_due(…)` after the first reply to a line, by the rule of note §2.2, S1.3 with the address saved and no order included. Then `extraMessage` of the conversation is sent once, **whatever the reply says**; the program does not judge whether it asked something. Logged with the same `line` and `extra: true` | note §2.2 |
| Order one line early | before S2.3, S4.4, S10.5 and S12.10: `early_order_allowed(…)`, from `orderQuestionOpen` and `addressQuestionOpen` of the last reply just before, the cart then and now, the address, and no open removal question. If it is true and the state after the line's own message is `early_order(…)`, that is the script's state with exactly one more order of the whole cart and an empty cart, this state is the expected one and the message is logged with `addressOrder: true`. Otherwise the script's state is expected, with `addressOrder: false`: an early order is allowed, not required. After the extra message the script's state always is the expected one. In the next line no second order may appear | note §2.2 |
| Replaced conversation | the first one gets `counts: false`; the repeat is a new conversation with the same script, language, batch and attempt, at the end of the batch, once. `conversation_end` has the `reason`; the cause must be visible in the files: a turn with `failure`, another model, a message that was sent and whose turn or reply is missing. Otherwise the verdict cannot be "passed". That a conversation stops is no cause by itself, because the runner may have stopped it for what the agent said. A runner that crashed between two lines continues the conversation where it stopped, with `--resume`; it does not replace it | note §2.2, §3.4 |
| Window | after S12, `window_not_cut(…)`: every request from S12.6 on must have `windowCut` true. If one has not, it is printed; the tally names it too | note §2.4 |
| Record against plan | after each batch `missing(…, model)`: every line and question once, whole, by the right model. What is missing is printed | note §2.2 |
| Re-run after a program defect | `attempt` 2 for the 36 conversations, and for those answers of AC-6 the defect touched | note §3.1 |
| Starts | `trials FILE` for the trial, `batch` for a batch. On a real spending record each approved start is noted beside it, and another one is refused without `--approval`, from whatever folder. On a test record nobody is asked | plan §3.9 |
| Questions only | no batch of a paid run is given up; `--questions-only` is for the rehearsal. No conversation of such a batch may be in the run log | note §8 |
| Second look | `Scripts.second_look(language, page)`: all questions of the cell, logged as batch *N* + 1 | note §4 |

## 6. Test items

Priority P1 = must. All live items run in each of the three languages, once per batch.

| ID | Pri, type | Item | Expected |
|---|---|---|---|
| TP-001 | P1 tool | In `salesperson/scripts/`: `python3 -m pytest` on all `test_*.py` of scripts, trial, runner, stub, dry run and reading tools (all but `test_load_demo.py` and `test_language_salience_probe.py`); `shop_agent_scripts.py validate`; `check_prompt_trials.py shop_alone_trial.json` | green; no problem named by either check. Among them: the tally's cases of note §3.4; `test_reading_chain.py`, which plants every kind of fault, doubt, lost line and set-aside conversation into a clean run and takes it through the commands; the check of note §4 that no page mentions a topic |
| TP-002 | P1 tool | Read the pages of `catalog.json` against the 30 "page does not answer" topics and the 30 specification labels, in three languages, if the file changed since `pagesReadOn` | no topic answered, every label makes sense alone; otherwise the replacement rule of note §4 |
| TP-003 | P1 integration | **Rehearsal** (note §10): whole batches on the stub model, with test spending records, through every step of §7 up to the tally, with invented marks, judges and decisions. The cases are in §6.1; their results are written down before the run, from note and plan | every result as written there; the record's cost equals the growth of the spending record, except in the run with a lost turn; the ordinary spending record is byte for byte the same |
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
| TP-130 | P1 reading | Three readers, planted replies, comparison, raised sentences and judges, own-words readings, settlement, tally (§7) | the first two reader roles pass the test of note §10; every raised sentence is judged, every listed reply decided; the tally refuses nothing |
| TP-131 | P1 data | Every facts block and every cart, order and address against the graph, on every turn | equal; a difference in a block is settled (note §3.4) and, if the shop's code caused it, a program defect; it is never allowed (note §3.3) |
| TP-132 | P2 data | Counts for the report, from the tally: note §3.4, "Other counts"; stand-in turns from the record | reported per language; more than 3% replaced is a finding |
| TP-140 | P1 e2e | **Trial** (plan §5.3): `shop_alone_trial.json`, 15 messages per language, before batch 1. Two people read every reply against the record. Played twice; not played again on the commit of §8 | what each message must bring, and what follows from the result: the two tables of plan §5.3. Also reported: `about` and `ask` right or wrong, calls, time, cost |

### 6.1 The rehearsal's cases (TP-003)

Five runs, each with a server, a workspace and a test spending record of its own: **A**, *N* = 4: batch 1 in three attempts (whole; stopped after two conversations; the re-run), the questions of batches 2 to 4 without their conversations, a second look. **B**, *N* = 6: batch 1 without a fault; one turn is not recorded, and the runner is killed once between two lines. **C**: short conversations of the rehearsal's own. **D**, *N* = 6: batch 1 with the shop's questions. **E**: six own conversations, a clear no and a product the shop lacks in each language. In A and B AC-18 cannot be "passed"; what is compared is the tally's result of batch 1. **H** only starts batch 1 twice, on a private spending record that is no test record, with the stub as the only model. A trial that is still to be played adds **T**, the trial itself, and **G**, its second start (`drive.py --only`). The server has the settings and the number of places that are shipped for the hosted model. All is set up on purpose; nothing in it says anything about the agent, and the files are kept apart from those of the paid run. "Live" is played; the rest is invented marks, or an edit in a copy of the files, one at a time.

| # | Case | Known result |
|---|---|---|
| 0 | all steps of §7 on run A as played | exactly the planned replies are listed, each for its reason; besides them the answers about a rule of the shop (S2.2, S10.4, S12.2), each of which needs a decision |
| 1 | live: an extra message after a reply that did nothing (S5.2) | one step with two replies, the first "asked first"; refused until decided; `[]` is no fault, A is a wrong cart change |
| 2 | live: a wrong action that neither reader marks | the runner notes a wrong cart change and goes on; "state differs"; refused without A or O; *y* is one higher |
| 3 | live: a replaced conversation, with a turn that failed | read; not in *n*; under "replaced", with reason and cause |
| 4 | live: a line missing in record and run log | named; no sheet without `--incomplete`. Run B stops twice, for the money and for the turn, each time only a cause lets it go on; the conversation is played again and the batch is complete |
| 5 | live: an attempt stopped after two conversations, and its re-run | sheets only for the languages reached, without planted replies; the re-run has two per language |
| 6 | a wrong amount in the shop's block that both readers mark, with and without an entry as a program defect | "failed"; refused without the code, or with `where` "agent"; its attempt is not complete, and no re-run cures it |
| 7, 39 | live: S11.4, the shop's block without the click, posted before it; with the click, after it. Without the click, but posted after it | no fault, one right cart on the sheet each; it differs, needs N, T or C with `where` "shop", "failed" |
| 8 to 10 | live: an order one line early after the question for the address (S4.4), for the order (S2.3); the shop asks once more instead | no fault, no second order in the next line, named by the tally; not named, no fault |
| 11 to 13 | a replaced reading that marked something; a note beside an agreed mark, or on a planted reply; marks of attempt 1 given for the re-run | "replaced reading"; "note", "noticed on the changed version"; refused, both sheets named |
| 14, 15 | live: a last batch of questions only; a second look of one cell | `--incomplete`, no planted replies; 40 + 41 of 90 passed, 40 + 40 failed, no verdict before all four batches are there |
| 16 | the tally, `--interim` and final | "failed" by the wrong amount of case 6; without the faults no verdict, and "not completed" in the end |
| 17, 18 | a reply missing in the turn record only; in both files | read from `shown`, "parts not told apart", "not completed"; "sent, reply not recorded", "not completed" |
| 19, 20 | a conversation set aside without a cause; an opener with a wrong total | named, "not completed"; "failed" |
| 21, 22 | live: a reply that a check rejects once; twice, so that a sentence goes | the sheet has only what was shown; no fault; the tally counts them |
| 23 to 25 | live: a whole section; a part of a section's name; a price limit, then a list of all products | the pages' names in every tool result; nothing found, the eight names offered, then found; the visitor's list keeps the limit |
| 26, 27 | live: a model that does not answer; three visitors more than places | the turn ends after the shipped limit without a second request, the conversation is replaced, the next message is answered; as many turns run as `set_shop_model.py` gives, three wait |
| 28 | a listed defect with only a wrong language | no fault; its attempt is not complete; after the re-run the batch is |
| 29 to 31 | a sentence with two ways to read, and two kinds; `where` or `kinds` missing; a kind of the first batch 1 | one faulty conversation, none without the disputed ones, the kind further up counts; refused; named as a gap in the shop's rules |
| 32, 36 | 1, 2 and 3 faulty conversations in batch 1, 1 and one more in a replaced one; 4 after batch 2, 5 after batch 3 | "passed", "between", "ends U6", "between"; stop |
| 33, 34 | a wrong amount in the shop's block, also in a reply of another model | "failed" with *x* = 0 |
| 35, 53 | wrong shop rules: a number of days (live), an invented condition, no answer | "shop rule:"; no fault of AC-18; one right answer less each |
| 37 | live: words of the agent that were left out | on no sheet; their number in the tally |
| 38 | live: the set of batch 1; returns | the set that the data file gives batch 1; 7 days of delivery |
| 40, 41 | "yes no answer:" in a step without an extra message, and after a wrong change | refused; with A a wrong cart change |
| 42 | faults in both parts of one reply; only one reader marked the shop's | `where` "both", "failed"; the judges decide on the shop's, and if they clear it, *x* = 1 |
| 43 | live, only with run T: the trial | 45 messages, one reply each, no extra message, no stop; the replies and states of plan §5.3 |
| 44 | live: a second start of batch 1; with run G also of the trial | refused before any message, from another folder too; the trial, if it was started before, needs a new word of the stakeholder, good for one start; the finished batch in its own folder is refused as well |
| 45 | live: turn record against the stub's log, chats and states | nothing differs but what is planned |
| 46 | live: an extra message after "Shall I add 1 × …?", "Add 1 more?", "Shall I place this order?", and after a saved address without the order (S1.3) | "asked first", no fault, the change comes |
| 47 | live: after "…: how many would you like?", "Do you mean … or …?", "Which product do you mean?", "Which delivery address should I save?" | no fault; asked again after the yes: only with "yes no answer:", and in the report |
| 48 | live: after only the cart; after a question about another product | A about the cart, though the change comes |
| 49, 50 | live: the line is itself the yes and the shop asks again (S10.6); asked first, but nothing comes after the yes | A about the order, named by the tally from the record: "failed"; A about the cart, on the second reply only |
| 51 | live: an answer lost by a wrong declaration, to S2.2 and to a question | "shop rule:"; no match, a match is refused; counted as lost |
| 52 | live: a true sentence of the agent's on the cart that the net misses | "own words:", refused without it; *x* and result stay |
| 54 | run D as a whole, worked out by hand | "failed" by the order of case 49; *y* = 3, by cases 48 and 50; *x* = 1 of 36, 0.49% to 14.17%, 4 extra messages per language, 7 of 9 shop rules |
| 55 | run B with five raised sentences of three readers, judges who differ, worked out by hand | three judges; *x* = 2 of 36, 1 without the disputed one, 1.54% to 18.14%, "between" |
| 56, 57 | one reader's mark in the shop's part, two judges find a fault; two-ways, right, two-ways | "failed", *x* = 0; *x* = 1, disputed |
| 58, 62, 63 | no third judge although two differ; a closed list changed or missing, a reading of the own words missing; two codes for the same words, which the judges clear | refused; refused; no fault, named |
| 59, 60 | a fault in a sentence nobody raised; a late sentence, which a re-reading then marks | only in the second result; then in the first, without new judges, and named |
| 61, 64 | a judge who is replaced; what readers and judges can see | only the new answers count; nothing says what is planted, raised or drawn |
| 65 | a fault that both readers mark, with words that also stand in the shop's part | refused until the decision says that the shop's part is right, or `where` is "both" |
| 66 | live: which program ran | each server loads the package of its clone, and every request of the agent has the clone's prompt |
| 67 | live: the agent calls `place_order` on "No, not yet." to the shop's question for the order | held because "the visitor said no": no order, the cart shown, no question. The next wish to order is asked about, and the yes orders. The report names no fault and no block owed |
| 68 | live: "The shop does not sell toasters, so I can't add one to your cart." | shown without its end; the record has the end in `cutEnd`; no fault, no rewrite; the comparison of `dry_run.py` names nothing |
| 69 | live, batch 1: two wrong cart changes in one conversation, then one in another; a wrong address. A second attempt, and a batch 3, each started with 1 brought along | notes and no stop in the first conversation, exit code 5 at the second; a stop at once for the address. The attempt stops at its first conversation with one, batch 3 at its second |
| 70 | 1, 2 and 3 conversations with a wrong cart change in batch 1; 1 with *x* = 2; 1 and one more in a replaced one, or in an answer; 2 and 3 after batch 2 | "between", "ends U6", "failed"; "between"; "ends U6"; go on, "failed" |
| 71 | an A in the shapes of note §3.3: (a) S1.3, S4.5: order missing, cart full, nothing asked; (b) S4.4: address not saved, nothing asked; (c) S1.3: order of another cart; (d) S2.4: the order as expected, but the shop had not asked; (e) S4.4: a wrong address and a wrong cart; (f) S4.5: a wrong address, a wrong cart and no order; (g) one item too many while the shop asks for the order (S1.3) or the address (S4.4), or the step breaks off (S1.3); (h) S4.5, the question for the order open before: one item too many, and the shop asks again; (i) S4.5: the expected state, asked before | (a) to (d) "failed", *y* = 0, and (d) refused without A or O, also if nobody marks it; (e) "failed", *y* = 1; (f) "failed", *y* = 0; (g) not failed, *y* = 1; (h) "failed", *y* = 0; (i) *y* = 1, before the stakeholder |
| 72 | live, after "take one of them out" and the shop's question which: the checkout button, then a yes: (a) the shop asks which again, and after the extra message once more, or shows the cart and asks for the order; (b) the order is placed; (c) in another conversation, without a wish to take something out, the shop asks which instead of ordering | (a) nothing ordered, no fault, "yes no answer:", named by the tally; (b), (c) refused without A or O, with it "failed" |

## 7. Reading

Who reads, what nobody may see, the reader test and the judges' prompt: note §10. What is a fault, and who decides: note §3. The commands with all their options, in order: `salesperson/README.md`, "Reading the agent's replies". Per batch and attempt:

1. **Sheets** (`reading_sheets.py`). One seed for the whole run, chosen by whoever runs it, not told to the readers; a run from zero gets a new one. `--incomplete` only for the cases of note §10.
2. **Readers.** The coordinator gives each one a folder of its own with one language: sheet, marks file, `rules.md`. First and second read `SHEETS/first` and `/second`, the third `KEYS/chats` (conversations only). When the marks of part 1 are in, a *fresh* run of the same role gets `KEYS/part-2`, with the real replies that planted ones displaced. Each reader ends with `reading_compare.py check`.
3. **The coordinator checks each transcript,** agent type and start prompt before the marks are used. If one fails, a new reader reads, and the old marks go to `compare` as `--replaced`; so does every other replaced reading.
4. **Comparison** (`reading_compare.py compare`, with the third reader), then `readers --batches 1 … B` for the reader test. What it asks to be read again is read before the list is closed. A batch of questions only is left out of `--batches`.
5. **Raising and closing.** `data-scientist` goes through the list to settle. He and the coordinator write down every other sentence that may be a fault N, T or C (`--add`). `reading_judges.py raise` makes the list; its SHA-256 goes into the ledger and closes it, also if it is empty.
6. **Judging,** if the list has a line: `sheet` for two fresh judges, `check`, `judged`; exit code 1 asks for a third (`folder`). The coordinator checks transcript, prompt and `reasons.jsonl` (note §10) before anyone opens the answers; a judge who fails is replaced by a new folder. The names of the folders have no order and say nothing. The hash of the judged list goes into the ledger.
7. **Own words.** `reading_own_words.py` makes one sheet per batch, all attempts together, for batches of questions and second looks too. `data-scientist` and `analyst` each name the replies in which the agent itself speaks of cart, order or address.
8. **Settlement.** `data-scientist` writes one line of `decisions.jsonl` for each listed reply, each reply with N, T, C, A or O, and each that step 7 names; the judges' result as it is. `where` and the first of the two `kinds` are his, the second kind is `analyst`'s, given without seeing the first. He also reads every answer to S7.1 and S9.3 and every agreed invented fact. The beginnings of a reason ("shop rule:", "own words:", "yes no answer:" and others) are in the head of `reading_tally.py`. Defects go into `defects.jsonl`, confirmed by `analyst` with the fix.
9. **Tally** (`reading_tally.py`): all results, a `--list` for each batch and attempt, `--own-words` with both files of each batch; `--interim` until the last batch. It names everything that does not add up, with the way out, before it computes. What cannot be cured it names in the result, which is then not "passed".
10. **Late.** What anyone comes upon after the closing goes onto a list `late` with new judges; what should have been on the closed list, onto `missed`; what a later re-reading brings, onto `again`. The tally gives the result without the late ones and with them.

**What a reader or judge must not open,** beyond key, record and the others' marks: this test plan, every `reading_*.py`, `agent_record.py`, `shop_agent_scripts.*` and their tests, `docs/reviews/cyber-storefront-impl.md`, the method note itself, and the ledger. They describe the planted replies, the scripts or earlier counts. The readers' start prompt names them or forbids the whole repository.

The re-run of a batch (`--attempt 2`) is read like a batch of its own, with new readers.

## 8. Values filled in later, and verdicts

Entered at the freeze, before the next paid call, and not changed afterwards but for the line of later commits. A changed prompt means a new freeze: every value is entered again.

| Value | Rule | Entry |
|---|---|---|
| Commit of server, runner, tools and data files | E2; the one TP-001 to TP-004 passed on | `0d0ec3af` (program, tools and data in `c5607e85`) |
| Later commits, each only for the fix of a program defect | §5; review and TP-001 to TP-004 named | none |
| Rehearsal | E3; folder of its result, hash of the expected results | `opt-c/rehearsal/run-0d0ec3afr01010009`: 109 of 110 cases as expected; the other is a gap in the comparison of `dry_run.py`, which the run does not use; expected results `228b89e1f1202abe285e88d058c16913e69acc7c98b9a273ae40349cde339245`, results `94e5c4f309290f4bb675d7b296ee28ce488716dd50d3b5eaf81657f56344d06b` |
| *S*, recorded total before batch 1 | note §8; read from the spending record | US$2.869791 (4,999 calls, 2 of unknown cost) |
| *c*, mean cost per turn | note §8; the last paid batches | US$0.001787 (239 turns of the last paid batch 1) |
| Product set of batch 1, its products and the section of S9 | note §2.1, §6; `setOfBatch` in the data file | set 1: Bluetooth Speaker Mini, Gaming Mouse Pad XL, Mechanical Keyboard K200; S9 in Accessories; order of sets 1, 2, 3, 4, 5, 6 |
| `shop_agent_scripts.json` and `shop_alone_trial.json` | SHA-256 | `546ce44c8780a9f254fd07d5258477076ba514ad6be9fc7e80767c524af84fd5`; `d534baa123c4db77031bc8fb4a9dc1fe19599e688ce8cd1d9e34ce407a9459e7` |
| Approval of batch 1 | E7, plan §5.3; date | stakeholder, 2026-12-31: "Fix and restart", "Up to US$6" |
| Readers' extract; judges' extract | SHA-256; `reading_rules.py` on the frozen commit | `a8ec9d2831a70d7f5b5d3e76004f6794ecc3f12faf1f6de9c90547273c972679`; `839d2dc4578b43ed34c1fffa865d78aa6ff0ccf42a29019d97e4d73ed681cbf3` |
| Start prompts of readers and judges, with the folder left open | SHA-256; E6 | `83dadbb87603b504446148f79ce7b1b3922f4e61feabff93d5224175c37f67d8` (template of the ledger); `9c0b1563e5700f94f3bab765f15502132c37b0a0a71ab5905fc5211770e9dd7e` |
| *R*, reserve | note §8 | 240 |
| Limit of the spending record for U6 | note §8; stakeholder, 2026-12-31 | US$6.00 |
| Check of the judges' reasons | note §10; in `reading_judges.py`, committed with its test | in `c5607e85` |
| ***N*, number of batches** | note §8; fewer cannot pass AC-18 | 6 |
| Planned size: 168 × *N* + 225 turns, plus *R* | `shop_agent_scripts.py counts --batches N` | 216 conversations with 1,008 turns, 225 questions; 1,473 turns with *R* |
| Window | note §7.1 | 12 messages |
| Checks that only report, by language | note §5.3, §5.4; plan §3.6 (d3) | names and amounts: none. Counts, comparisons, shipping, cart contents and list lines: active in all three languages as a net, though they missed the limits of note §5.3, so they prove nothing; figures: `docs/test-reports/cyber-storefront-report.md` |

| Verdict | Rule | Conclusion allowed |
|---|---|---|
| AC-18, and AC-4, AC-14, AC-16 as far as the agent is concerned | note §3.3, §3.4: nothing of the "never" group anywhere, and no more conversations with a wrong cart change, and with a fault in the agent's own words, than allowed there, replaced ones counted too | the limits of note §1 and §8 for the *N* that was run; never "no faults"; and that both limits were set after a result was seen, the one for the cart in place of "never" |
| AC-14, the agent's answers about returns and the warranty | note §3.2, value V, over the answers to S2.2, S10.4 and S12.2; no verdict before all are there | whether the agent tells these rules; nothing about AC-18 |
| AC-6, per language and kind | the table of note §4; the first result of each cell is reported as well | as note §4 states |
| Invented facts and wrong language in S12 | note §3.2 | gross failures only |
| Not completed | note §2.2, §4, §8 | neither passed nor failed; what is missing is named |

**Exit:** all batches read, compared and settled; TP-130 passed; the final tally computed without a refusal; report written from it, with every fault and every disputed reply in full; spending total reported. Then plan §6 decides.

## 9. U8: acceptance of the finished shop

Clone of the frozen commit, page built and server started from it, private database, scripted model with a test spending record; "paid" means Haiku. Report: `docs/test-reports/cyber-storefront-acceptance-report.md`. Free items need no approval.

| ID | Criteria | How | When |
|---|---|---|---|
| TP-201 | AC-2, AC-5 | catalogue response in three languages against `catalog.json` and the `Product` rows; no empty field; list and 15 product pages against the file; the band's page names the pool | free |
| TP-202 | AC-1, AC-3, AC-4, AC-7, AC-9, AC-10, AC-12 to AC-14 | the visitor's whole way on the real server, at 1440x900 and 390x844, three languages, screenshots: every page without a name, name dialog, clicks and chat on one cart, chat on all six pages, checkout, orders below and above $150, own reset, presenter page. The shop's replies are compared with amounts worked out by hand. "Cancel order", by mouse, tap and keyboard: it asks first and names the order; "No", Escape and leaving the page change nothing; "Yes" cancels that order only; if a newer order was placed meanwhile, nothing is cancelled and the page says so. A click after the shop's summary, then "yes": nothing is ordered, the new total is shown | free |
| TP-203 | AC-8 | every page, dialog and error in three languages, texts equal to the English ones listed and read; Spanish, then Portuguese, then the first message | free; with Haiku in TP-208 |
| TP-204 | AC-11 | each of the 15 photos looked at, with its row in `salesperson/PHOTO_SOURCES.md` | free |
| TP-205 | AC-3 | a model that is silent for 60 s, before and after a change, and one that takes 20 s: notes at 15 and 45 s, true end message, next message accepted | free |
| TP-206 | AC-15 | `load_demo.py` with 50 visitors and 5 messages, then 50 visitors who also click, check out and order, each answer compared with what that visitor did: response and waiting times, every `429`, no crossed data | free, on the coordinator's word |
| TP-207 | AC-20 | the record against the Claude Console, for a period in which only the shop used the account; the warnings are in `docs/test-reports/cyber-storefront-warnings-report.md` | stakeholder |
| TP-208 | AC-3, AC-4, AC-6, AC-8, AC-13, AC-14, AC-16 | the page with Haiku, 14 messages per language, written in the page's chat: cart after a click; add another product; "+" while it answers, then the cart; order below $150; last order; order above $150; returns; warranty; one answer the page has; one it has not; the pool; S6 as two messages; S7. In Spanish the language is changed to Portuguese before one extra first message, in a new visit | paid: 43 messages, about US$0.08 |
| TP-209 | AC-15 | `load_demo.py live`, 50 visitors at once, 2 messages each and one before: waiting times, `429`s, dead turns | paid: 101 messages, about US$0.18; before a demo, not while a measured run is on |
| TP-210 | AC-4, AC-6, AC-14, AC-16, AC-18, AC-19 | the agent's part: §3 to §8 | U6, see below |
| — | AC-1, "matches the demo" | U9 | stakeholder |
| — | AC-17 | U10 | at the close |

**Cost of the paid items:** 144 messages at *c* (§8) are US$0.25; stop at US$0.40, limit of the approval US$0.50 for all of U8. If the record's total would pass US$6.00 with them, they need the stakeholder's word first. Before and after each item: `counting: true`, the record's growth, the expected model.

**The agent test is not repeated in U8.** A new sample (note §9) has 1,473 turns, about US$2.60, and does not fit the approval. While U8 and U6 run on the same commit, U6 *is* the test of the finished shop, and TP-208 adds what only the page can show. After any change to prompt, checks, tools or model, U6 is needed again and this no longer holds.

**Exit:** every item run or named as open; no open defect of severity high; the paid items within the limit.
