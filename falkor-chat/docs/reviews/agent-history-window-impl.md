# Agent history window: implementation review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** `GAL-I01-D0009`

## Scope & verdict

**Date:** 2026-12-24. Reviewed: the uncommitted change to `server/falkorchat/executor.py` and `server/tests/test_executor_agent.py` against `33539f29`, plus the proposed `docs/DESIGN.md` sentence and the full-suite claim. Root and `falkor-chat/REVIEW.md` applied. All runs used copies outside the tree. No model, service or full suite was run.

**Verdict: approve with suggestions** (0 blockers, 0 majors, 2 minors, 2 nits). The defect is fixed for the published template of the model. How the model *answers* after a `...` turn is unmeasured.

CPG: considered, not relevant — one static method with one caller, read in the source.

## Findings

**m-1 (minor) — `...` is sent far more often than needed.** Frequency and remedy verified; effect on replies inferred.
- With one reply per message, an even window always opens on an agent message once it is full. A visitor-opened chat therefore gets `...` on every turn from the 11th on (35 of 45 turns), although the visitor's real question is the message just before the cut. An agent-opened chat gets it on all 45.
- The model then sees the agent stating a price or a cart change in answer to `...`. `docs/reviews/salesperson-tool-reliability-ml.md` §4.1 already blames replayed history with no visible tool use for invented answers; this could add to it.
- *Improve:* in `_read_thread_context`, when the cut falls on an agent message, start one message earlier. Keep `...` for what remains:
  ```python
  start = max(0, len(msgs) - THREAD_CONTEXT_WINDOW)
  if start and msgs[start].get("role") == "assistant":
      start -= 1
  return msgs[start:]
  ```
  Run on a copy: no rejection in messages 1 to 45, all 111 tests of the file pass, and `...` drops to 0 of 45 turns (visitor opens) and 10 of 45 (agent opens). The guard judge is unaffected, since it takes only the last 6 rows. No current test would catch this being wrong, so add one: at the 11th message the first turn is the visitor's own first question. The spec would then say "20 messages, or 21 when the 20th from the end is the agent's".
- If it is not taken, the fix is still acceptable: record the risk (see *The neutral turn*).

**m-2 (minor) — No test pins that the neutral turn stays out of the guards' window.** Verified. The docstring promises it, but a mutant that also inserts `...` into `thread_msgs` passes all 111 tests. That list becomes `StepResult.thread`, the guard judge's evidence, where the row would read as a message from "member". *Improve:* assert in `ShopChat.say` that the returned `StepResult.thread` equals the window of stored rows.

**n-1 (nit) — The window size is not pinned in this test file.** Verified: a window of 21 passes all 111 tests. The long-chat test reads the constant itself, and with an odd window its visitor-opens case never reaches the defect. The new shop plans to make the size a setting; run that case with an even and an odd size then.

**n-2 (nit) — The proposed spec sentence leaves one contradiction.** Verified. The same bullet says the storefront puts the fixed label on "every non-assistant turn"; the neutral turn has none. Write "an unlabelled neutral user turn, `...`,".

## Answers to the questions asked

1. **Template: they agree.** The template was fetched again from the published LM Studio build (`lmstudio-community/Ministral-3-3B-Instruct-2512-GGUF`, `94b49547`) and is identical to the earlier copy. The real `_run_agent_node` was driven with the v9 settings and every request rendered, with 0 or 2 tool rounds, with and without text beside the calls.

   | Rejected visitor messages, 1 to 45 | Before | After |
   |---|---|---|
   | Visitor opens | 11, 22, 33, 44 | none |
   | Agent opens (1, 3 or 25 messages) | 1 to 19, 30, 41 | none |

   The fake client's rule and the template gave the same answer on every request, on 40,000 lists assembled from random threads, and on 20,000 raw random lists (9,157 accepted, 10,843 rejected by both).
2. **The neutral turn: acceptable if recorded.** Inferred. A wrong language is unlikely: `...` has no words, and the system prompt and CONTEXT name the language. A reply to `...` itself is unlikely: the last turn is always the visitor's message with CONTEXT. An invented fact is the open risk (m-1). I found no evidence for a better text, in the repository or in one web search; words would bring their own language or request. `falkor-chat/REVIEW.md` makes such text major when it *invites* these faults; I found nothing that shows it does, and the alternative is a failed turn. Record it as unmeasured in `HISTORY.md`, with a check when a model is available: same scripts, turns 11 and later, invented facts and language counted.
3. **Edge cases hold** (run): no system prompt, empty thread, consecutive agent messages, more agent messages than the window. **Other callers:** the implementer's list is right and complete. An unfiltered search for `.chat(` and `.complete(` in `server/falkorchat` finds five sites. The responder, guard judge, `query_graph_data` and extraction each send one system and one user message; only the executor sends history.
4. **Tests drive the real path.** On the old code 5 of the 7 new cases fail, the long-chat ones at messages 11, 1 and 1 with the template's error; the other two (visitor-first chat, empty thread) pin what must not change. Of 12 mutants, 10 turn a test red: dropping the message, always inserting, only short or only full windows, both wrong positions, other text, empty text, relabelling the agent's turn, and skipping the case without a system prompt. The two survivors are m-2 and n-1.
5. **Spec sentence: correct** against the code, with n-2. "Always starts with a user turn and alternates" held on all 40,000 random lists. No other sentence in `DESIGN.md`, `SERVER.md` or `QUERIES.md` becomes wrong.
   **Suite claim: matches its log** (3906 passed, 1 failed, 2 skipped, 14 deselected, 2 expected failures), and the change cannot plausibly cause the failure: it adds one constant and code inside a method that importing never runs. Importing the app with the unreachable address took 9.8 and 12.3 s on the old code, 8.1 and 11.3 s on the new, against the 15 s limit at a load of about 27. The test passed alone. The suite uses `reference-test`, so live `reference` needs no re-seed.

## What's solid

The insert is one condition at the one place that builds the list. It keeps the agent's text, leaves visitor-opened short chats unchanged, and meets both conditions the new shop needs (`docs/plans/cyber-storefront.md` §3.5).

## Not checked

The model file on the demo machine, a live request, any reply quality, and whether Claude Haiku rejects an agent-first conversation.

## Pass 2

**Date:** 2026-12-24. Reviewed: the revised code and tests, the "Prompt." bullet in `docs/DESIGN.md` and the `GAL-I01-D0009` entry in `docs/HISTORY.md`, against `33539f29`. This is also the feature-close spec check. Same method and limits as Pass 1.

**Verdict: approve** (0 blockers, 0 majors, 0 minors, 1 nit). The spec bullet matches the shipped code. The feature can close.

CPG: considered, not relevant — one reader of the window outside the executor, read in the source.

### Pass 1 findings

- m-1 — fixed: the window starts one message earlier. A visitor-opened chat with one reply per message never gets `...`; an agent-opened one gets it on messages 1 to 10.
- m-2 — fixed: the guards' window is compared with the stored rows; the leak mutant now fails 6 cases.
- n-1 — fixed: tests set sizes 20 and 19 themselves. The shipped value 20 is pinned by no test here (a constant of 21 passes all 126); accepted, since the code is safe at either parity.
- n-2 — fixed in the spec text ("message", "unlabelled").

### The two mechanisms together (run)

The real path, each request rendered through the published template (fetched again, same revision), 45 visitor messages, one tool round per turn. Rejected messages:

| Agent's posts per turn | Before: visitor opens / agent opens (1, 3, 25) | After: all | Turns with `...` after: visitor / agent opens |
|---|---|---|---|
| one | 4 / 21 | 0 | 0 / 10 |
| two at message 3 | 3 / 21 | 0 | 1 / 10 |
| none at message 3 | 3 / 21 | 0 | 0 / 10 |
| two at 3, none at 5 | 9 / 21 | 0 | 0 / 10 |
| two always | 5 / 22 | 0 | 38 / 45 |

Sixty more chats with 0 to 3 posts per turn: 1,504 rejections before, 0 after. In every accepted turn the window was the stored rows, 20 or 21, and `...` appeared exactly when that window opened on an agent message. Seven mutants of the two mechanisms (each one removed, always shifting, shifting two, shifting through a whole run, no thread-start check, leaking into the window) each turn a test red.

### Other readers of the window

The claim holds. `StepResult.thread` has one reader, `guards._recent_turns`, which drops unusable rows and then takes the last 6. Over 20,000 random windows the extra row changed the result 923 times, never with 6 or more usable rows among the last 20.

### Spec and record

- **"Prompt." bullet:** every sentence is true, the unchanged ones included. No other sentence in `DESIGN.md`, `SERVER.md` or `QUERIES.md` becomes wrong; the guard's "last 6 thread turns" (`DESIGN.md`, `TRANSITION.guard`) still holds.
- **`HISTORY.md` entry:** true apart from n-3. The suite figures match the log of a run that started after the last code edit (it also deselected 14 tests).

### New finding

**n-3 (nit) — Two phrases in the `HISTORY.md` entry are too narrow.** Verified. "Red at message 11 before the fix" holds only for the chat the visitor opens; those the agent opens were red at message 1. The check left for later counts faults "in agent-opened chats", but a chat where the agent posts twice in a turn can get `...` too. Suggested: "red at message 11 (visitor opens) or 1 (agent opens)", and "in chats where `...` was sent".

### When another pass is needed

If `_read_thread_context`, `_assemble_messages` or `_append_turn` changes again, if a second reader of `StepResult.thread` is added, or if a live request to the model is rejected with the alternation error. Applying n-3 needs none.
