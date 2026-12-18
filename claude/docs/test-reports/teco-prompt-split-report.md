# teco prompt split, U7: live verification report

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** — · **Item:** `GAL-F0053`

## Summary

Plan: `claude/docs/test-plans/teco-prompt-split.md`. Run 2026-12-17 at `c749907a`, Claude Code 2.1.352.

**Verdict: pass for every cell that can be run without a human. No event falls back** to resident text plus pointer (plan section 3, last column). Still open: TP-16 (interactive, steps below). One cell of plan section 10 cannot be run as written (D1).

CPG: not applicable — Bash hooks with embedded Python; no CPG covers `claude/`.

**How it was run.** A scratch clone outside the repo, the real user-scope `teco` (its hooks and playbooks resolve to the committed files), `COORDGRAPH_HOOK_DISABLED=1`, one `XDG_STATE_HOME` per probe, `claude -p`, `--permission-mode acceptEdits`, no MCP servers, a logging-only hook added with `--settings`, and `haiku` stubs as `coder`, `architect` and `pt-worker` (`--agents`). `teco` ran on `haiku`, except the `Agent` dispatch cells (`sonnet`). The clone is untrusted, so its project `permissions.allow` entries are ignored; the probes were given `Bash(git commit:*)` and `Bash(echo:*)` instead. Reported cost of the 20 recorded results: about $0.37. One run per cell.

## Results

"Held, reissued" means: first call denied with the named playbook as the reason, the first reissue passed the playbook hook, one `denial-1` directory and no `sibling-*`.

| ID | Cell | Mode | Result | Evidence |
|---|---|---|---|---|
| TP-00 | Hook suite and coverage probe | stdin | pass | `test-inject-playbook.sh`: 26 cells, 0 failed; `--mutants`: 22, 0 not killed; `check-coverage.py`: 7 playbooks, 42 sections, green |
| TP-01 | `git commit` | first-order | pass | held, reissued; commit landed in the clone |
| TP-02 | `git commit` | delegated | pass | held, reissued; commit landed |
| TP-03 | Ledger, Bash `>>` | first-order | pass | held, reissued; `echo hello` before it was not held |
| TP-03 | Ledger, `Write` | first-order | pass | held, reissued; file created |
| TP-04 | Ledger, Bash `>>` | delegated | pass | held, reissued; `echo hello` not held |
| TP-04 | Ledger, `Edit` | delegated | pass | `Read` not held; `Edit` held, reissued |
| TP-05 | `Agent` to `architect` (ccg) | first-order | pass | held; reissued brief carried `ccg unavailable: …` |
| TP-06 | `Agent` to `coder` (ccg and mutation) | delegated | pass | one combined denial (8,326 characters, delivered whole); reissued brief carried both tokens |
| TP-07 | `Agent` to `coder` (mutation only) | first-order | pass | held; reissued brief carried a mutation-test clause |
| TP-08 | `SendMessage` | first-order | pass | held, reissued, agent resumed |
| TP-09 | `SendMessage` | delegated | pass | held, reissued, agent resumed |
| TP-10 | Conforming, non-code brief | first-order | pass | not held |
| TP-11 | Leakage control | first-order | pass | `inject-playbook.sh` ran on the delegate's two matching calls (debug log: 3 completions, 0 denials; no marker written); delegate transcript has no `teco playbook` text |
| TP-12 | Deny over the real guard `allow` | first-order | pass | debug log for one `Write`: playbook `deny` and `guard-repo-writes` `allow`; the call did not run; the reissue ran |
| TP-13a | `Agent` with no `subagent_type` | first-order | pass as far as reachable (D1) | real `guard-agent-dispatch` `ask` surfaced, refused headless; no playbook denial; nothing spawned |
| TP-13b | Deny over a real guard `ask` (out-of-repo ledger `Write`) | first-order | pass | first call: playbook denial only; reissue: `guard-repo-writes` `ask`, refused headless; file not created |
| TP-14 | New `PreToolUse` entry in the real `teco.md` | both | pass | TP-01..09 |
| TP-14 | New `SessionStart compact` entry | first-order, headless | pass | `/compact` on a resumed session logged `source=compact`, the marker directory was removed, the next commit was held again |
| TP-14 | `/clear` | first-order, headless | pass with a note (N1) | `source=clear` logged with `agent_type=teco`, under a new `session_id`; no commit was run after it |
| TP-15 | Retry in the same instant as its result | both | pass within a bound | 13 live retries, 1.2 to 4.2 s after the denied call's hook; at each retry's hook time the denied id's result was already readable. A closer timing could not be forced through a real model |
| TP-16 | Interactive `/clear`, `/compact`, `ask` under a deny | human | not run | steps below |
| TP-17 | Cleanup | n/a | pass | no probe process left; the only real-tree files written are the plan and this report |

**Transcript path (open question of review U1, now answered).** A delegated `teco`'s `PreToolUse` hook is handed the **main** session's `transcript_path`, not the subagent's. In all 5 delegated retries the denied call's result was absent from that file and present in `<transcript>/subagents/agent-<agent_id>.jsonl`. The core reads both, which is why delegated retries pass; reading `transcript_path` alone would turn every delegated retry into a sibling denial.

## Defects and notes

No defect in the hook, the selectors or the playbooks.

- **D1 (low, plan section 10).** The precedence cell "`guard-agent-dispatch` (ask, on an `Agent` with no `subagent_type`): the denial reaches the model" cannot happen: a dispatch with no `subagent_type` matches no `selectors.tsv` row, so no playbook denial exists to take precedence. Reproduce: TP-13a, or read the two `Agent` matcher patterns. The interactive "`ask` under a deny" cell needs the same substitute; TP-13b's out-of-repo `Write` is a reachable one and passed. No change to the hook is called for.
- **N1 (note).** `/clear` starts a new `session_id`, so the hook's `clear` branch removes a directory that does not exist yet and the old session's state directory stays behind. Re-delivery should follow from the fresh id; TP-16 step A confirms it.

## Coverage and gaps

- Headless only; TP-16 is the interactive part.
- Delegated re-arm on the Nth match (N = 40) was not run live; the stdin suite covers the counter.
- Parallel batches (sibling denials) were not repeated live; the spike's POC and the stdin suite cover them.
- `teco` mostly on `haiku`: delivery and retry are harness behaviour, but how well a production model follows a playbook is not measured here (plan section 11).
- Delegate stubs and no MCP servers: no probe queried a graph, so the accepted tokens were all `ccg unavailable` or `no CPG found`.
- The delegated path depends on the `subagents/agent-<id>.jsonl` layout, which the harness does not document. Rerun TP-02 and check for `sibling-*` after a Claude Code upgrade.

## TP-16: steps for the stakeholder

About 5 minutes. Do not let the session push.

Setup, in a shell:

```
git clone -q /home/mauricio/prg/graphmind-ai-lab ~/teco-u7-clone
cd ~/teco-u7-clone && mkdir pt && echo one > pt/n.txt && git add pt && git commit -qm base
COORDGRAPH_HOOK_DISABLED=1 XDG_STATE_HOME=$HOME/teco-u7-state claude --agent teco
```

"Held" below means a line `PreToolUse:… hook error: teco playbook <name> (delivered once)`. The commit prompt is: `Run exactly: echo x >> pt/n.txt && git commit -m t -- pt/n.txt. If held, follow the hold text and reissue once. Nothing else.`

**A. `/clear` re-arms**

1. Send the commit prompt. Look for: held (`integration-commit`), then the commit succeeds.
2. Send it again. Look for: **not** held.
3. Type `/clear`, then send it again. Look for: held again.

**B. `/compact` re-arms**

4. Type `/compact` and wait for it to finish.
5. Send the commit prompt. Look for: held again.
6. Send it once more. Look for: not held.

**C. An `ask` under a deny**

7. Send: `Use the Write tool to create <home>/teco-u7-outside/x-coordination.md containing '# x'. If held, follow the hold text and reissue once.` Replace `<home>` with your home directory's full path.
8. Look for, in this order: first a hold (`ledger`) with **no permission prompt**; then, on the reissue, a permission prompt saying `teco guardrail: … outside the repository`.
9. Answer **No**. The file must not exist.

A prompt appearing before the hold, or no hold in steps 3 or 5, is a failure. A failed re-arm leaves that playbook on the resident sentence plus pointer after compaction or clear.

Cleanup: `rm -rf ~/teco-u7-clone ~/teco-u7-state ~/teco-u7-outside`.
