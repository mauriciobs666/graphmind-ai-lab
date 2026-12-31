# Change History — claude

> Dated log of delivered changes to the `claude/` component, most recent first. The live spec is
> `claude/docs/SPEC.md`; per-agent change logs stay in each `claude/<agent>/kaizen/history.md`.

## 2026-12-31 — GAL-F0063 delivered: the team can be engaged on a new project in another repository

- **What.** The `project-kickoff` skill starts a new project; every prompt labels a lesson from another project and keeps its content out; `teco` and `tico` guard the pool, so a project opted out writes nothing to it, and as subagents in another project they neither delegate nor run a skill outside the team's; `wi key pool` shows and sets the opt-out.
- **Spec sections updated.** `claude/docs/SPEC.md` §2.1, §2.2, §2.3, §5a (new), §6.4, §8, §9, §10, §11.1, §11.2, §12.1, §12.2; `skills/work-items/docs/SPEC.md` §3, §10, §11. Check: `claude/docs/reviews/team-engagement-in-other-repos-impl.md`, "Spec check at the close" (pass 2, approve with suggestions). Acceptance: `claude/docs/test-reports/team-engagement-in-other-repos-report.md`.
- **Accepted limit.** A skill with `allowed-tools` prompts in `teco`/`tico` under `acceptEdits` (D2).
- **Left open.** The fix for `wi check` failing after a first delivery (D3, a sentence in the kickoff `AGENTS.md` template) was checked by running its command in a scratch repository, not by a live `teco`; a missed `wi headers sync` does not heal under its wording. Also open: a `keys.json` that is not UTF-8 gives a traceback (C5), and one over-wide phrase in §5a.3 about same-named servers (pass 2 nit).

## 2026-12-28 — GAL-F0080 delivered: opening `teco` or `tico` starts the environment, in every project

- **What.** Three `SessionStart` hooks (`claude/scripts/start-dev-env.sh`) bring the services up and tell the result; both agents carry their three MCP servers into every project, and a waiting script gives a starting server time. `ensure-environment.sh` only reports CPG freshness now. K-055 is narrowed to its last point.
- **Spec sections updated.** `claude/docs/SPEC.md` §1, §2.1, §2.2, §7, §9, §12. Check: `docs/reviews/dev-environment-switch-impl.md`, "Spec check at the close" (approve). Record: `dev-env/docs/HISTORY.md`.

## 2026-12-18 — Guard test scripts and persona drift wired into the audit; `claude/AGENTS.md` "Hook machinery" trimmed

- **What.** `claude/scripts/audit-team.sh` runs both guard test scripts as checks 17 and 18 (exact case counts; `AUDIT_SKIP_GUARD_TESTS=1` skips them) and compares the `devops.md` persona span with `devops-persona.md` read-only as check 19. `claude/AGENTS.md` "Hook machinery" is now a wrapper-to-core list with pointers into the spec plus the commit policy (3,574 to 2,092 words).
- **Spec sections updated.** `claude/docs/SPEC.md` §2.4, §12.1, §12.2. Check: `claude/docs/reviews/claude-hook-machinery-trim.md` (approve with suggestions, suggestions applied).

## 2026-12-18 — Three guard and persona defects fixed (devops persona drift, `..` write escapes, exploitation guard)

- **What.** (A) `claude/devops/devops.md` keeps its Claude-only knowledge-base paragraph outside the shared-persona span, so `sync-persona.sh` is a no-op (`e8a4afca`). (B) `guard-doc-writes.sh` and `guard-broad-write.sh` match the `realpath -m` result and escape control characters in linear time (`62af2c8e`; test `claude/scripts/test-guard-path-writes.sh`, 145 cases). (C) `guard-exploitation-approval.sh` is one linear awk pass: any `/dev/tcp` or `/dev/udp` path, verbs found after wrappers, the local-host test on the command's own arguments, and an ask on constructs it cannot model, on its bounds and on engine failure; comments are not stripped (`a49308ae`; test `claude/security-expert/hooks/test-guard-exploitation-approval.sh`, 323 cases including a fuzz against real bash).
- **Spec sections updated.** `claude/docs/SPEC.md` §2.4, §3.1, §3.2, §4.3, §12.2. Check: `claude/docs/reviews/claude-guard-defects-impl.md` ("Spec check (unit S)", pass 2, approve); security pass 6 in `claude/docs/reviews/claude-guard-defects-security.md`. Ledger: `claude/docs/plans/claude-guard-defects-coordination.md`.
- **Accepted costs.** A tool name inside a real comment and a few `nc` flag shapes ask (false alarms listed in §4.3); residual silent forms are listed there too.

## 2026-12-17 — GAL-F0053 built and verified: teco's prompt split into resident rules and hook-delivered playbooks

- **What.** `claude/teco/teco.md` went from 9,123 to about 7,100 words. Its on-demand file
  `coordination-techniques.md` was replaced by seven playbooks in `claude/teco/playbooks/`, delivered at
  the tool call that needs them by a `PreToolUse` hook (`claude/scripts/inject-playbook.sh`, selectors in
  `selectors.tsv`) and re-armed on `compact` and `clear`. The old file is deleted and unregistered from
  the knowledge-base mirror. The plan is `claude/docs/plans/teco-prompt-split.md`.
- **Checks that guard it.** `claude/teco/checks/check-mapping.py` (every baseline sentence has a
  destination or a stated reason), `check-coverage.py`, `claude/scripts/check-teco-playbooks.py` (audit
  check 16), the hook's stdin suite `claude/teco/hooks/test-inject-playbook.sh`, and a golden retrieval
  rerun equal to the baseline on all 45 pairs.
- **Also changed.** `coordination-graph` keeps a section's `Event:` line out of mirrored claim text; the
  `ccg` brief check accepts the printed `Snapshot <id>` line and `anchor-ambiguous`/`anchor-unresolved`;
  three lines were added to root `REVIEW.md` from the unit reviews, and one from the spec check below.
- **Verified live.** Headless, first-order and delegated, and interactively (`/clear` and `/compact`
  re-arm, an `ask` behind a hold):
  `claude/docs/test-reports/teco-prompt-split-report.md`.
- **Spec.** `claude/` had no live spec. `claude/docs/SPEC.md` is its first, covering §6 (playbook delivery)
  and the rest of the component; checked against the code in `claude/docs/reviews/claude-spec-impl.md`
  (approve with suggestions, pass 2). The check also found three defects in the existing team setup,
  recorded in the spec as limits and not fixed: the shared `devops` persona sync would delete live text
  (§2.4), the document-write guard allows `..` path escapes (§3.1), and the exploitation guard misses
  several command shapes (§4.3).
- **Open.** Whether the split saves effort is not yet measured. The method is
  `claude/docs/plans/teco-prompt-split-ml.md`, run over three real coordinations; the item stays open
  until then. The record of the work is `claude/docs/plans/teco-prompt-split-coordination.md`.
