# Agent history window: coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** `GAL-I01-D0009` · **Reviews:** `falkor-chat/docs/reviews/agent-history-window-impl.md`

Goal: a salesperson chat of any length keeps working, including one opened by the agent. Evidence: F6 in `docs/plans/cyber-storefront.md` §2 and in Pass 3 of `docs/reviews/cyber-storefront.md`. Baseline sha: `33539f29`. Separate from `GAL-F0081` and `GAL-I01-D0008`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 Fix with reproduction test | `tdd-engineer` | `a2036cd57de04ff18` | accepted | `falkor-chat/server/falkorchat/executor.py`, `falkor-chat/server/tests/test_executor_agent.py` | `analyst` `a4d31901044ae6a77` → approve with suggestions (Pass 1); m-1, m-2, n-1 closed; → approve (Pass 2) | 174k / 36 |
| U2 Live spec and record | `tdd-engineer` | `a2036cd57de04ff18` (text), placed by `teco` | accepted | `falkor-chat/docs/DESIGN.md` "Prompt." bullet, `falkor-chat/docs/HISTORY.md` entry; after U1's gate | `analyst` `a4d31901044ae6a77` (spec check) → approve (Pass 2); n-3 applied | — |

## Live check

Not possible on this machine under the limits given: LM Studio is not installed, and the only local model server (port 11434) holds one embedding model. The work rests on the offline reproduction. Past storefront turns in `ws:demo` were answered by `anthropic/claude-haiku-5-5`, not by the model the shop's definition names; whether that model rejects the same conversation is not known, and no hosted call was made to find out.
