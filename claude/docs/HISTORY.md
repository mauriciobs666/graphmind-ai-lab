# Change History — claude

> Dated log of delivered changes to the `claude/` component, most recent first. The live spec is
> `claude/docs/SPEC.md`; per-agent change logs stay in each `claude/<agent>/kaizen/history.md`.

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
