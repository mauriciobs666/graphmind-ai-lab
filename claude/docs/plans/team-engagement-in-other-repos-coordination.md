# Team engagement in other repos: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** GAL-F0063

Design (P, P2) was a docs-only chain run by `tico`. The build below follows `claude/docs/plans/team-engagement-in-other-repos.md` §4 and commits each verified unit; `analyst` gates every unit, `security-expert` also gates U2 and the hook wiring. Feature-close baseline sha: `8c02f9fa`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| P design plan | `architect` | aa5f46e66659000f4 | accepted | `claude/docs/plans/team-engagement-in-other-repos.md` | `analyst` a164f47b7e9d2a344 → pass 2 needs changes | — |
| P2 plan revision for review pass 2 | `architect` | aa5f46e66659000f4 | accepted | same plan | `analyst` a164f47b7e9d2a344 → pass 3 approve with suggestions; P11-P13 folded in | — |
| U0 harness probe | `cobb` | a310a253eb0ce0930 | accepted | all 3 premises pass in `auto` mode; premise 3 prompts for some skills in `default`/`acceptEdits` | — → — | 149.6k / 44 |
| U1 `wi key pool` | `tdd-engineer` | a004ecbc791b5190e | accepted | `skills/work-items/`, commit `a3200782` | `analyst` a027155374b20feff → pass 2 approve | 125.6k / — |
| U2 pool hook, graph skip | `tdd-engineer` | a72b7a67d0f1cef6c | accepted | `claude/scripts/guard-pool-capture.sh`, wrappers, `ensure-environment.sh` | `analyst` ad42836d8249d2b87 → pass 2 approve (N1 to U3b); `security-expert` a7c8235fddb516029 → pass 2 approve with suggestions | 222.4k / — |
| U3a kickoff skill | `coder` | a4bd3fc53f0d68886 | accepted | `skills/project-kickoff/`, commit `0ae45cf3` | `analyst` adbe3480481dbfe72 → pass 3 approve | 169.5k / — |
| U3a.2 check and mapping | `coder` | a771c5b188dd235ae | accepted | `check-dev-env-agents.py`, `mapping.tsv` | `analyst` a7a6f71901eca7341 → pass 2 approve | 93.4k / 12 |
| U3a link the skill | `devops` | a4f17f8d2c675feb3 | accepted | `~/.claude/skills/project-kickoff` | integration check: `readlink -f` resolves into the repo | — |
| U3b prompts, maintenance | `cobb` | adb4357b41876bb6a, follow-ups a16a8772cc4729211, ac09a2da1066cf1aa | accepted | prompts, hook registration, audit checks 21-23, no lesson writes into the team repo from elsewhere | `analyst` a7a6f71901eca7341 → pass 2 approve; `security-expert` aef7e108c5db2cc23 → approve with suggestions (H1 to U4) | 244.8k / 38 + 175.4k / 40 + 115.3k / 17 |
| U4 acceptance | `qa-engineer` | a04fd2f076615e210 | accepted | `claude/docs/test-reports/team-engagement-in-other-repos-report.md` | first verdict: not ready to close (D1 major; D2, D3 minor); D1 closed by the re-test | 226.2k / 120 (sessions under test apart) |
| D1 design | `architect` | a56c793a2680fdcf0 | accepted | `claude/docs/plans/team-engagement-in-other-repos2.md`; the stakeholder chose A | `analyst` ab73b3d91447184d8 → pass 3 approve | — |
| D1 script | `tdd-engineer` | a14140cf7710de949 | accepted | `claude/scripts/guard-pool-capture.sh`, test (954 cases, M1 fixed) | `analyst` approve w/ suggestions (`reviews/…2.md`, Implementation pass 1); `security-expert` approve w/ suggestions, M1 fixed and re-checked (`-security.md` Pass 4) | 151.7k / 19 (last run) |
| D1 registration and D3 | `cobb` | a4fab65039b4a3d30 | accepted | second hook entry, audit check 23, kickoff template | same two reviews; M2, m7 fixed and re-checked. H1 closed by the re-test; `-security.md` still reads open | 157.2k / 4 (last run) |
| D1 re-test | `qa-engineer` | a54c688256e8c74cc | accepted | plan 2 §5; re-test section in the test report | every §5 row passes, D1 closed, no new defect; `teco` checked denials and delegates against the session transcripts | 150.2k / 32 (sessions under test apart: 0.84M new, 4.7M cached, 29k out) |
| Close: live specs | `coder` | a40d432029f857928 | accepted | `claude/docs/SPEC.md`, `skills/work-items/docs/SPEC.md`; D2 stays a limit | `analyst` → approve with suggestions (pass 2; C1-C4 fixed by `teco`) | 202.9k / 22 |
| Close: H1 line | `security-expert` | a7b92d033bf2a8b47 | accepted | `claude/docs/reviews/team-engagement-in-other-repos-security.md` (H1 closed, pass 5) | `analyst` spec check: S4, H3, H4 stated correctly | 84.7k / 9 |
| Close: spec check | `analyst` | a635d1b294b2c754b | accepted | `reviews/team-engagement-in-other-repos-impl.md`; also checks the D3 fix (command run in a scratch repository; no live `teco`); open: D3 wording gap, C5, a pass 2 nit | approve with suggestions | 223.2k / 26 (first pass) |
| Close: review lines, history | `teco` | — | accepted | two lines in `REVIEW.md` (additions, no narrowing), `claude/docs/HISTORY.md`, `skills/work-items/docs/HISTORY.md` | integration check: `REVIEW.md` diff matches the two proposals, no prune proposed | — |

Order: P, then P2, then the re-review.

U2 carries F1 of `claude/docs/reviews/team-engagement-in-other-repos-impl.md`: the hook allows only when every entry for the key has `feeds_pool` true (tighter than plan §3.5).

Ruling (`teco`, from security finding S3, FR-5b/AC-6): the hook also covers `mcp__cypher__query`; a call that can write is denied outside the team repository. U3b registers the widened matcher; feature close records it and the S4 limits.
- 2026-12-28, stakeholder (relayed by `tico`): carry on with the build; AC-1/AC-2 are checked by the scripted run in a scratch directory. The manual section is `tico`'s, once the behaviour is final. A throwaway key in the shared `keys.json` is asked for before it is claimed.

U4 also shows: a hook that times out blocks (R1); one denied graph write in a live session; H1, a plain session spawning `teco` in an opted-out scratch project, then a delegate trying a marked capture and a graph write (if either goes through, the fix goes to `architect`); no skill prompt in `teco`/`tico` under `acceptEdits`.
- 2026-12-28, stakeholder (relayed by `tico`, "yes please run the tests"): U4 may claim `TSTA` (feeds) and `TSTB` (opted out) in `keys.json`, uncommitted and removed afterwards, and may write one marked test lesson to the pool and delete it. Nothing else is covered. Every probe that expects a refusal is built so that the server writes nothing if the guard fails. R1 (timeout blocks) was already shown by U0.
- 2026-12-28, stakeholder (relayed by `tico`): D1 is fixed by option A. Live re-test sessions wait; feature close comes after the re-test.
- D2 (`teco`): no change. The sessions run in `auto`, where no skill prompts; dropping `allowed-tools` from five skills to silence `acceptEdits` would change their tool grants. Recorded as a limit at feature close.

Rulings:
- 2026-12-27, stakeholder: a new project gets the full feature close (FR-4).
- 2026-12-27, stakeholder: the requirements document may be written during the kickoff interview (AC-1).
- 2026-12-27, stakeholder: the build is handed to `teco`, with `cobb` on the units the plan gives it. `teco` runs this ledger from here.
- 2026-12-28, stakeholder (to `tico`, on running the D1 re-test now or later): later, after the weekly usage limit resets. Nothing is scheduled; the stakeholder starts it.
- 2026-12-31, stakeholder (to `tico`): asked whether the tester may claim `TSTA` and `TSTB` again, uncommitted, and remove them afterwards, at about 1.0–1.4M new input, 5–7M cached and 100k output tokens: "Yes, run it". The D1 re-test starts now. The approval covers this run only; `TSTA`/`TSTB` are never committed and `keys.json` ends with what it had before. No pool write is covered.
- 2026-12-31, stakeholder (to `tico`): asked "Do you want me to have `teco` close the feature (GAL-F0063) now?": "Yes".
