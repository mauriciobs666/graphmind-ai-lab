# Team engagement in other repos: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0063

Design (P, P2) was a docs-only chain run by `tico`. The build below follows `claude/docs/plans/team-engagement-in-other-repos.md` §4 and commits each verified unit; `analyst` gates every unit, `security-expert` also gates U2 and the hook wiring. Feature-close baseline sha: `8c02f9fa`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P design plan | `architect` | aa5f46e66659000f4 | accepted | `claude/docs/plans/team-engagement-in-other-repos.md` | `analyst` a164f47b7e9d2a344 → pass 2 needs changes | — |
| P2 plan revision for review pass 2 | `architect` | aa5f46e66659000f4 | accepted | same plan | `analyst` a164f47b7e9d2a344 → pass 3 approve with suggestions; P11-P13 folded in | — |
| U0 harness probe | `cobb` | a310a253eb0ce0930 | accepted | all 3 premises pass in `auto` mode; premise 3 prompts for some skills in `default`/`acceptEdits` | — → — | 149.6k / 44 |
| U1 `wi key pool` | `tdd-engineer` | a004ecbc791b5190e | delivered | `skills/work-items/` | `analyst` a027155374b20feff → pass 1 approve with suggestions; F1-F3 being fixed | 93.7k / 11 |
| U2 pool hook, graph skip | `tdd-engineer` | a72b7a67d0f1cef6c | in-flight | plan §4 U2 (after U0) | `analyst`, `security-expert` → — | — |
| U3a kickoff skill | `coder` | a4bd3fc53f0d68886 | in-flight | plan §4 U3a.1 | `analyst` → — | — |
| U3a.2 check and mapping | `coder` | — | queued | plan §4 U3a.2, with U3b's text | `analyst` → — | — |
| U3a link the skill | `devops` | — | queued | plan §4 U3a.3 | — → — | — |
| U3b prompts, maintenance | `cobb` | — | queued | plan §4 U3b (after U2, U3a) | `analyst`, `security-expert` (hook wiring) → — | — |
| U4 acceptance | `qa-engineer` | — | queued | plan §5 | — → — | — |
| Feature close | per root `AGENTS.md` | — | queued | live specs, `HISTORY.md` | `analyst` → — | — |

Order: P, then P2, then the re-review.

U2 carries F1 of `claude/docs/reviews/team-engagement-in-other-repos-impl.md`: the hook allows only when every entry for the key has `feeds_pool` true (tighter than plan §3.5).

Rulings:
- 2026-12-27, stakeholder: a new project gets the full feature close (FR-4).
- 2026-12-27, stakeholder: the requirements document may be written during the kickoff interview (AC-1).
- 2026-12-27, stakeholder: the build is handed to `teco`, with `cobb` on the units the plan gives it. `teco` runs this ledger from here.
