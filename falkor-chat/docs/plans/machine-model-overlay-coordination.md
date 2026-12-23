# Per-machine model overlay: coordination

> **Status:** archived · **Owner:** `teco` · **Tracks:** GAL-F0077

Goal (stakeholder, 2026-12-23): a falkor-chat server started with no session environment uses this machine's own chat-model choice, found in an untracked per-machine overlay file the way the providers file is. The stakeholder chose this approach; the hook's environment allowlist (`claude/teco/hooks/ensure-environment.sh`) stays unchanged. Baseline commit: `7c6cb0c4`.

Acceptance: with the local file present and `FALKORCHAT_MODEL_CONFIG` unset, a server started under the hook's exact stripped environment uses the local chat model and the unchanged embedding model; without the file, behaviour is as today; a present but broken file fails loudly; an explicit variable still wins. Proved on an isolated stack with a fake provider, never the live services or the paid key.

Documentation impact: `falkor-chat/docs/SERVER.md`, `falkor-chat/README.md`, `falkor-chat/AGENTS.md`, `falkor-chat/docs/manuals/llm-provider-config.md` (`tico`), script headers, `claude/docs/manuals/team-knowledge-base.md`, `falkor-chat/docs/HISTORY.md`; the plan's own sweep decides the final list.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 plan | `architect` | `ac48310c4427369c6`, then `af648a5477e9ae1d6` | accepted | `falkor-chat/docs/plans/machine-model-overlay.md` | `analyst` `ad093cfbb389d4511` → Pass 2 (`a57ade918456ecde7`) needs changes, 2 majors, stopping condition set, no Pass 3 needed; Pass 1 needs changes (1 blocker, 3 majors; `falkor-chat/docs/reviews/machine-model-overlay.md`) | 270k / 35, 316k / 11, 194k / 25 |
| U2 implementation and tests (plan B1 to B6) | `coder` | `a0d1684e24f5abe68`, fixes `a04dde0120956864f` | accepted | B1 to B3 (179 tests in T8); B4 to B6 (`falkor-chat/scripts/test_machine_model_overlay.sh`, seed recipes, docs) | `analyst` `a3b4cbb66d53f5183` → Pass 1 approve with suggestions (2 minors, 2 nits), all four fixed and checked by teco (`falkor-chat/docs/reviews/machine-model-overlay-impl.md`) | 148k / 16, 245k / 74, 338k / 32; review 234k / 32; fixes 133k / 31 |
| U3 acceptance on an isolated stack | `qa-engineer` | `ab8054523cfd5d8cc` | accepted | `falkor-chat/docs/test-reports/machine-model-overlay-report.md` | PASS, AC1 to AC6; D-1 fixed in the manual, D-2 a follow-up | 231k / 34 |
| U4a manuals (plan §8) | `tico` | `a70b9dfe0dbe22689` | accepted | `falkor-chat/docs/manuals/llm-provider-config.md`, `falkor-chat/docs/manuals/embedding-migration.md`, `claude/docs/manuals/team-knowledge-base.md` | `qa-engineer` (walkthroughs, with U3) and `analyst` (facts) → Pass 2 approve with suggestions, and walked by `qa-engineer`: PASS; last texts checked by teco | 219k / 51 |
| U4b plan pointers (plan §8) | `architect` | `a54bbc6a5a0696f7e` | accepted | `claude/docs/plans/agent-knowledge-base-strategy.md`, `docs/plans/python-web-quirks-kb-prod-migration.md` | `analyst` Pass 2 → no finding | 97k / 10 |
| U4 feature close: spec, REVIEW.md, history | `coder` (spec), `teco` | `ac439900baec70cf5` | accepted | `falkor-chat/docs/SERVER.md` §1.3, §1.7, §1.8 | `analyst` `a3b4cbb66d53f5183` Pass 2 → approve with suggestions (3 minors, 2 nits); spec texts applied by teco | 141k / 25 |

## Notes

- 2026-12-23: U1's Pass 2 by `ad093cfbb389d4511` ran silent from 12:53 (one long traced run, no permission prompt involved), so a fresh `analyst` took Pass 2 over. The first reviewer's late run of the section 7 design is an evidence addendum in the review: isolation confirmed, all five cases as expected, two corrections applied to section 7 by teco.
- U1 accepted on Pass 2's stopping condition, checked by teco. Rule 5's stand-in catalog is newer than Pass 2: the diff review must judge it.
- B1 check: teco read the code and re-ran 63 tests. Decided: an unsearchable `$HOME/.config` is refused too (a present file never falls back). Accepted as a follow-up: `modelconfig.py`'s own error text can quote a key written inside a provider's `baseURL`; the server prints the same text today.
- B4 check: teco read the whole proof script and re-ran it with `--controls`: exit 0 in 55 s, three controls red, live container, ports, graphs and volumes unchanged, nothing left running.
- Follow-up from U4b, for the 4b migration plan's next revision (`docs/plans/python-web-quirks-kb-prod-migration.md`): a relaunch between its step 2(b) and stage 2 starts at 2560 dimensions on 1024 indexes; its §8 approval list omits the per-machine edit; one line citation is stale.
- Follow-ups from U4a, older manual errors outside this feature (`tico`): `llm-provider-config.md` Walkthrough 6 swaps `agentModelOverride` and `responderModelOverride`; `embedding-migration.md` says no existing workspace is pinned; `team-knowledge-base.md` claims a providers-file fallback of its own.
- U2 accepted by teco: proof with `--controls` exit 0 (four controls red), full server suite on a throwaway FalkorDB 3884 passed, 0 failed, live graphs unchanged.
- Stakeholder decision relayed by the coordinator (2026-12-23): both live servers (8200, 8000) are restarted by `devops` after this feature closes, not by this coordination. This machine's own file passes the shipped check unchanged and is already at the location the scripts read.
- Closed 2026-12-23. Follow-ups: reword the invalid-JSON refusal (D-2); a `start_server.sh` case in `falkor-chat/scripts/test_machine_model_overlay.sh`; provider `baseURL` printed in the server log and errors (`modelconfig.py`); the older manual and migration-plan errors noted above; `salesperson/README.md` manual sequence runs `cd salesperson` from `falkor-chat/`.
