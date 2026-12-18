# teco prompt split, U7: live verification of the playbook delivery hook

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** — · **Item:** `GAL-F0053`

## Scope

The `PreToolUse`/`SessionStart` playbook hook registered in `claude/teco/teco.md` at `c749907a`, under a real harness. Spec: `claude/docs/plans/teco-prompt-split.md` sections 3 (events, fallback column) and 10; the retry rule in `claude/docs/plans/teco-prompt-split-coordination.md` ("Gate rulings carried forward"); probing method from `claude/docs/reviews/teco-split-hook-injection-spike.md`. Out of scope: pointer-following and delivery rates (plan section 11), playbook content, prompt-split mapping (U6).

## Risks

A held call that never clears; a retry read as a sibling (the delegated transcript path is unverified, `claude/docs/reviews/teco-prompt-split-impl.md` U1); playbook text reaching delegates; the hook silently not firing from the real file.

## Environment

Scratch clone of the repo outside it (session scratchpad), `COORDGRAPH_HOOK_DISABLED=1`, one `XDG_STATE_HOME` per probe, `claude -p` with the real user-scope `teco`, `--permission-mode acceptEdits` (teco's own mode), `--strict-mcp-config` with no servers (no shared-KB write possible), `--settings` adding a logging-only hook that records each hook input and which `tool_result` ids are already in the main and the subagent transcript at that instant. Delegates are cheap `--agents` stubs. Entry: hook stdin suite and coverage probe green. Exit: every item has a verdict.

## Test items

Pass for an event cell (TP-01..10): the first matching call is denied with the reason naming the playbook; the first reissue passes; no `sibling-*` directory; for predicate classes the reissued brief contains an accepted token.

| ID | Item | Mode | Priority |
|---|---|---|---|
| TP-00 | Baseline: `test-inject-playbook.sh`, `check-coverage.py` | stdin | high |
| TP-01 / TP-02 | `git commit` | first-order / delegated | high |
| TP-03 / TP-04 | Ledger: Bash write, then `Write`/`Edit` of a `*-coordination.md` | first-order / delegated | high |
| TP-05 / TP-06 | `Agent` dispatch, ccg class (and mutation) | first-order / delegated | high |
| TP-07 | `Agent` dispatch, mutation class alone | first-order | medium |
| TP-08 / TP-09 | `SendMessage` | first-order / delegated | medium |
| TP-10 | Conforming or non-code brief is not held | first-order | medium |
| TP-11 | Leakage control: delegate runs a matching command; hook fires, delegate transcript has no playbook text | first-order | high |
| TP-12 | Precedence with real `guard-repo-writes` allow (in-repo ledger `Write`) | first-order | high |
| TP-13 | Precedence with a real guard `ask`: `guard-agent-dispatch` as specified, and `guard-repo-writes` out-of-repo | first-order | high |
| TP-14 | New entries fire from the real `teco.md`: `PreToolUse` (TP-01..10) and `SessionStart compact|clear` (headless `/clear`, `/compact` on a resumed session) | first-order | high |
| TP-15 | Retry in the same instant as its result: at each retry's hook time the denied id's result is readable, and in which file (main or subagent) | both | high |
| TP-16 | Interactive `/clear`, `/compact`, `ask` under a deny | human | medium |
| TP-17 | No probe process left; real tree unchanged apart from the two QA documents | n/a | high |

Negative controls: a non-matching command in an event session is not denied; TP-00's suite carries the hook mutants.
