# claude guard and persona defects: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** —

Source: the spec check `claude/docs/reviews/claude-spec-impl.md` (pass 1, F1 and F3, and the `..` finding confirmed there), stated as limits in `claude/docs/SPEC.md` §2.4, §3.1, §3.2, §4.3. Stakeholder, 2026-12-17: route the three defects as separate fixes.

Documentation impact: when a fix lands, the limit it removes leaves `claude/docs/SPEC.md` (unit S, after the fixes, not in a build unit); `claude/README.md` ("byte-identical" persona claim, guard lists) and `claude/AGENTS.md` are checked by unit S; each agent's `kaizen/history.md` by its owner.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| A devops persona drift (`devops.md` lines 43-46 sit inside the shared markers but not in the persona) | `cobb` | ac9da7ed3c72a8828 | accepted | `claude/devops/devops.md` | `analyst` aadbbc03118a7d653 → approve | — |
| B `..` path escapes in the doc-write and broad-write guard cores, with committed tests | `tdd-engineer` | a7c5958fa7abfdf30 | accepted | `claude/scripts/guard-doc-writes.sh`, `claude/scripts/guard-broad-write.sh`, `claude/scripts/test-guard-path-writes.sh` (145 pass, re-run by teco) | `analyst` a334f956703b0bcdb → approve with suggestions (pass 2; json_escape made linear, re-timed by teco: 180 KB path 0.2 s coder wrapper) | — |
| C exploitation-approval guard misses (and over-matches), with committed tests | `tdd-engineer` | addb0804ace8c3e6d | accepted | `claude/security-expert/hooks/guard-exploitation-approval.sh`, `claude/security-expert/hooks/test-guard-exploitation-approval.sh` (233 pass, 235 with OLD_GUARD; re-run by teco) | `analyst` adab8d21ed99c600c, `security-expert` aca871c1636bc6b10 → pass 3 both needs changes (per-command `nc` loosening let `nc` forms through that HEAD asked on); `nc` reverted to HEAD rules, last round; final: `analyst` pass 4 approve with suggestions; `security-expert` pass 6 approve with suggestions (B2, M4, M5 closed by removing comment stripping; fresh-seed fuzz vs real bash, no new silent pass vs HEAD); tests 323/0 re-run by teco | — |
| S spec and doc update for A, B, C | `cobb` | `a82fd4c72854c8431` | accepted | `claude/docs/SPEC.md` and the docs named above | `analyst` a9b7445b27a9d3a75 → pass 1 needs changes (S1 blocker: stale "no test suite" line), pass 2 approve; REVIEW.md line applied | — |

Order: A, B, C in parallel (disjoint files; neither B nor C edits `claude/scripts/audit-team.sh`); S needs A, B, C accepted.

Rulings:
- A: the paragraph moves out of the marked span (it names `ws:agent-team`, which the OpenCode `tank` agent that reads the persona does not have); reversible, decided by `teco` on the review's recommendation.
- B also covers `guard-broad-write.sh`: the same missing normalisation makes `/r/docs/x/../plans/a.md` allow where its deny list means ask (spec §3.2).
- C revision ruling: both reviews found ask->none regressions from the new quote-aware parser and a quadratic cost. Done-conditions set for the revision: unmodelled constructs ask, a differential run against HEAD where every ask->none difference is justified and limited to intentional over-match removals, bounded cost (timeout and size cap ask outright), the cheap closes the reviews named, tests that kill the surviving mutants. Re-gate with the same two reviewers.
- C stopping rule (2026-12-18): each review round found defects created by the previous round's loosenings. Pass 3 found the per-command `nc` change regressed asks the original guard held; it is reverted to the original matching and no further loosening is accepted. After this round both reviewers re-check the delta only; "approve with suggestions" with no blocker or major closes C.
- 2026-12-18: `analyst`'s pass-3 probe file leaked into the shell (unquoted heredoc terminator also inside the file): a few `curl evil.com` calls reached a real host (403 responses), one `ssh localhost` was refused; nothing destructive, no file outside the scratchpad changed (its own disclosure).
- Not in scope: wiring the new test scripts into `audit-team.sh` and shrinking `claude/AGENTS.md` "Hook machinery" (both delivered afterwards, `claude/docs/HISTORY.md` 2026-12-18).
