# Grounding scorer wordings — Coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** GAL-F0018

Goal: `chat-responder-grounded-answers` accepts correct wordings without letting wrong answers through.
Done: the rule is implemented as the method note states it, the held-out wrong answers fail, the stored
Haiku replies are re-scored offline (old and new per item), a new score cannot be mistaken for an old one,
suite green, live spec, backlog and history updated. Approved by the owner on 2026-12-27.

Limits: no model run, no paid call, stored results never rewritten, no runtime dependency.
Gate: one review pass; a repeat only for a finding that makes scores wrong or breaks use.

## Ledger

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 method note and held-out fixtures | `data-scientist` | `aa65fa9abd3d96b3e` | accepted | `model-bench/docs/plans/grounding-scorer-wordings-ml.md`, `model-bench/tests/fixtures/grounding-wordings.jsonl` | `analyst`, with U2 → approve with suggestions | 214k tokens / 32 tools |
| U2 scorer, version, tests | `tdd-engineer` | `ac2b67c281d342e45` | accepted | `model-bench/modelbench/scoring/grounding.py`, pack, tests | `analyst` `afbb8b15f9edf78be` → approve with suggestions (Pass 3) | — |
| U3 close: live spec, backlog, history | `tdd-engineer` | `ac2b67c281d342e45` | accepted | `model-bench/docs/DESIGN.md` §6.5, `BACKLOG.md`, `HISTORY.md` | `analyst` `afbb8b15f9edf78be` → approve with suggestions (Pass 3) | — |

## Log

- 2026-12-27 Opened. The owner's second hosted result is committed unchanged (`f1cc397a`).
- 2026-12-27 U1 delivered. Open for the owner, not part of this build: cr-19's answer key (the note's last section).
- 2026-12-27 U2 first delivery: 28/30, 80/80 fixtures, suite green. Before the one review: U1's author rules on the
  false passes that the implementer probed, and `scripts/consolidate_sweep_reports.py` must warn when versions mix.
- 2026-12-27 U1's rulings are in the note (112 fixtures). U2 also adds a warning to `rank`/`compare` when the runs are of an
  older pack version than the pack's current one: without it a report made only of old runs carried the new version in its title.
- 2026-12-27 Review pass 1: one blocking finding (F1), being fixed once and rechecked alone; S1 to S7 go to the backlog.
- 2026-12-28 Pass 2 found that the F1 fix let a refusal pass on an answerable item (F2), fixed; Pass 3 approves code and texts.
  Final suite 5093 passed. The first round of `BACKLOG.md` edits was made by script and so skipped the owner's "ask" rule for
  that file; reported to him. Open: `GAL-I02-K0105`.
