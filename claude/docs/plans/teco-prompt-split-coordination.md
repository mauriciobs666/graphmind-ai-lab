# teco prompt split: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** — · **Item:** `GAL-F0053`

Build of `claude/docs/plans/teco-prompt-split.md` (plan section numbers below), design gate `claude/docs/reviews/teco-prompt-split.md`. Code chain: each verified unit is committed by explicit path.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 hook core, wrapper, selectors, test (§9.1) | `cobb` | a17dd9527a4dad238 | accepted | `claude/scripts/inject-playbook.sh`, `claude/teco/hooks/`, `claude/teco/playbooks/selectors.tsv` | `analyst` a12568d9efa958285 → approve with suggestions (pass 2) | 148k / 15 |
| U2 playbook files (§9.2) | `cobb` | af10ee77274e1bda6 | accepted | `claude/teco/playbooks/*.md` | `analyst` a4e408427ad64fa51, with U4 → approve (pass 2) | 156k / 26 |
| U3 `ensure-environment.sh` and tests (§9.3) | `cobb` | a55e18ba90b30194a | accepted | `claude/teco/hooks/ensure-environment.sh` | `analyst` a12568d9efa958285 → approve (pass 2) | 133k / 15 |
| U4 `teco.md` rewrite, coverage probe, mapping check (§9.4) | `cobb` | a0b4989fff252236d | accepted | `claude/teco/teco.md` | `analyst` a4e408427ad64fa51 → approve (pass 2) | 257k / — |
| U5 KB order, steps 0-4 (§7) | `cobb` | a71f8ca52d743ba47 | accepted | `coordination-graph/kb-files.txt`, golden fixtures | `analyst` a9af0d30017c910e9 → approve (pass 2) | 186k / 34 |
| U5b keep `Event:` lines out of mirrored claim text | `tdd-engineer` | a52615b8a98f9f872 | accepted | `coordination-graph/coordgraph/parse/kb.py` | `analyst` a9af0d30017c910e9 → approve with suggestions | 113k / 14 |
| U6 audit check, catalogs, kaizen (§9.6, §8) | `cobb` | afa4c4cd1fc925bda | accepted | `claude/scripts/audit-team.sh` | `analyst` a49eba7bd66c01db1 → approve with suggestions (pass 2; F6 fixed) | — |
| U7 live verification (§10) | `qa-engineer` | aab8df6b1f6ed3f8e | accepted | `claude/docs/test-reports/teco-prompt-split-report.md` (TP-16 A, B, C pass; N2 not reproduced) | — → — | — |
| U8 delete the old techniques file (§7 step 5) | `cobb` | ae2dea0576940ab74 | accepted | `coordination-graph/kb-files.txt` (file deleted, line removed) | `analyst` a81608e6738153f36 → approve with suggestions (F3 fixed by teco) | 131k / 19 |
| U9 measurement method note (§11 rules) | `data-scientist` | ad0f8bc9e36ddc8bf | accepted | `claude/docs/plans/teco-prompt-split-ml.md` | `analyst` a0308f579ede58ab7 → approve (pass 3) | — |
| U10 whole-component live spec for `claude/` (stakeholder, 2026-12-17) | `cobb` | a3acb025ace2efc12 | accepted | `claude/docs/SPEC.md`, `claude/AGENTS.md`, `claude/cobb/kaizen/history.md` | `analyst` ad721530e62ba2143 → approve with suggestions (pass 2; N1 fixed by teco) | — |
| U11 `claude/docs/HISTORY.md` entry, after U10 is gated | `teco` | — | accepted | `claude/docs/HISTORY.md` | — | — |

Order: U1, U2, U3 in parallel; U4 needs U1 and U2; U5 needs U4; U6 needs U5; U7 needs U6; U8 needs U7, because §10's red route is decided before the old file goes. Phase 4 (§11) follows over three real coordinations; its decision rules still need the stakeholder's confirmation.

Live-tree note: `~/.claude/agents/teco` is a symlink into this tree, so U3 and U4 edits reach any teco session started afterwards.

## Gate rulings carried forward

The plan has been gated and executed against, so it is not edited; units are briefed with these alongside it. Source: `claude/docs/reviews/teco-prompt-split-impl.md`.

- U4: hook handlers carry no `if` pre-filter (overrides plan §2) and set `timeout: 5`; `teco.md` must name the `ccg-impact-brief` playbook the live stale-CPG report already cites.
- U4: the §3 coverage probe must allow for pointer-only events, which no `selectors.tsv` row can name; the pointer lines also need the two events U2 found unlisted (K21, K31).
- U6: the size-budget audit counts only playbooks delivered together.
- U7: the §10 retry probe passes only if the first reissue passes and leaves no `sibling-*` directory.
- Follow-up outside this item: `cypher-mcp/server.py`'s unreachable error still suggests `docker start falkordb-dev`.
- U4: append `|| true` to the registered `PreToolUse` command (no `args`), and in the same change make `audit-team.sh` check 3 strip that suffix (review F7).
- U6: the size audit covers the `integration-commit` + `ledger` pair as well.
- Feature close: the U4 review proposes one root `REVIEW.md` line under *Always check* (text in the review), to apply then.
- U6: two nits from the U2/U4 pass 2 (the `check-coverage.py` docstring; a brief carrying `anchor-*` candidates has no accepted predicate token, optional change).
- U5 (stakeholder, 2026-12-17): keep `Event:` lines out of mirrored claim text, against the U5 review's advice to accept the C4 regression; delete the two unmapped documents `ef4c32cc…`, `9b4b886d…`. Guard: a golden pair that hits now and misses after U5b goes back to the stakeholder. U5 closes after the resync and golden rerun.
- U6: the U5 review's F3 (three minors). Feature close: its proposed `REVIEW.md` line too.
- U6: U5b review F2 (require a blank line or section end after an `Event:` line in `check-coverage.py`).
- U5 closed: stakeholder accepted R5 missing (same as the step-0 run). Still open: the stakeholder's manual deletion of `ef4c32cc…` and `9b4b886d…`, then one more golden rerun compared pair by pair.
- U5 rerun done after both documents were gone (404): 45 of 45 pairs identical to the step-0 record and to the pre-delete run (30/39 floor hits).
- U8 review F1 (plan §1.4): the connected-code-graph ledger still owes a note that the path cited by `cpg/eval/dev/ac5-http.jsonl` line 1 and `ac5-scripts.jsonl` line 23 was dissolved; not written while another session has that ledger uncommitted.
- U8 review F2 (`architect`, outside this item): `docs/plans/agent-reading-cost.md` §"docs-only commit-once rule" still lists the deleted file; the text is now in `claude/teco/playbooks/delegate-recovery.md` and `integration-commit.md`.
- U8 review F1 done: note appended to `docs/plans/connected-code-graph-coordination.md` (the P3 ledger is another session's, uncommitted).
- U10 review confirmed two code defects, outside this item and not fixed: `claude/devops/sync-persona.sh` would delete `devops.md` lines 43-46 (absent from `devops-persona.md`), and `claude/scripts/guard-doc-writes.sh` allows `..` path escapes for its six wrappers; the exploitation guard (`security-expert`) also misses several command shapes (review F1). Stakeholder to decide routing. The spec records them as limits.
- 2026-12-17: the three proposed `REVIEW.md` lines (U4, U5, U6 reviews) applied to root `REVIEW.md` ahead of the close; integrity: three proposed, three added, no prune. The close proper (spec, `HISTORY.md`) waits for Phase 4.
- §11 decision rules: stakeholder accepted them as written (2026-12-17). `data-scientist` (ad0f8bc9e36ddc8bf), asked in parallel, returned "needs changes" afterwards; stakeholder chose its revision (2026-12-17), U9. Measurement not started.
- Follow-up outside this item (`cobb`): most golden expected ids outside C1-C5 are not mapped by any KB section (U5 pass 2).
- Before U7 (stakeholder, 2026-12-17): the `ccg-impact-brief` predicate must accept the renderers' `Snapshot <id>, verdict log offset` line; then remove the known-gap note in `claude/docs/manuals/teco-coordination.md` (a parallel session's manual; that edit was asked for by the stakeholder). Fixed in the U6 fix round.
- Plan section 11 (ruling, the plan is not edited): a `ccg-impact-brief` brief also conforms with the rendered `Snapshot <32 hex>, verdict log offset <n>` line, `anchor-ambiguous` or `anchor-unresolved`.
- U8: `flag_split_candidates.py:117` has a usage example on the file to be deleted (U6 review).
