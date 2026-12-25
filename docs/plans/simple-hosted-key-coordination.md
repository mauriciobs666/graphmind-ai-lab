# Simple hosted key: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0079` · **Reviews:** `docs/reviews/simple-hosted-key.md`, `docs/reviews/simple-hosted-key-security.md`

Plan (units, order, tests, owner steps): `docs/plans/simple-hosted-key.md`. Requirements: `docs/requirements/simple-hosted-key.md`. Handed over by the stakeholder on 2026-12-24. Baseline sha: `9eaebe87`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1a Guard program, premise probe | `tdd-engineer` | `a4e887b5f8aa6df66` | accepted | `llm-gateway/guard/hosted_guard.py`, `tests/proof/broken_guard_proof.py`; proof passed 6 of 6; uncommitted until gated; 35 probes run by teco | `security-expert` `a49c2ffdd453da876` → approve with suggestions (Pass 3; G1 to G3 close before a real key); `cobb` `afc0b46909e2bcba8` → needs small changes; `analyst` `abd278549a43e70f6` → approve with suggestions (impl Pass 1); revision in flight | 326k / 75 |
| U1c Guard revision | `tdd-engineer` | `a25f2ffbd676bcabc` | accepted | closes the U1a review findings (security Pass 3, impl Pass 1, cobb); row 3 of plan §3.2 loosened to text-only pipes by teco on the security review's answer 2 | `security-expert` `a49c2ffdd453da876` → approve with suggestions (Pass 4); final condition stated there; H1 closes before a real key, in U1e | 305k / 60 |
| U1e Guard last fixes, comparison with bash | `tdd-engineer` | `a85fef82bb5c1ec8c` | accepted | security Pass 4 H1, H2, H4 and its final condition | four checks of Pass 4 met on sha256 3f5a1007; teco re-ran the bash comparison (seed 90210: 4 misses, all in an accepted class); `security-expert` `ad67f71551e66180e` → approve (Pass 7), gate closed; backlog lines there | 352k / 117 |
| U1d Plan alignment | `architect` | `a1d4b305f94da6cec` | accepted | `docs/plans/simple-hosted-key.md` wording: §2, §3.2, §3.3, §4, §7 | teco read the diff | 127k / 21 |
| U1b Guard install and check, full proof | `tdd-engineer` | `a585e713fe8d8bcc0` | gated | `bin/simple-key guard, check`, `simplekey.py` (`simple_dir`, `refuse_in_agent_session`), broken-guard proof; after U1a | `analyst` `a564a85466ff11d88` → approve with suggestions (impl Pass 3), fixes in U2b; `security-expert` Pass 4 → in review | 270k / 74 |
| U2a Core module, spend command | `tdd-engineer` | `ae67007f89e792e4e` | accepted | `simplekey.py`, `spend.py`, `engine.py` `wait_s`, shared case table (plan §3.3) | `security-expert` `ad67f71551e66180e` → approve with suggestions (Pass 5); `analyst` `a6fe6261fc9c19f05` → approve with suggestions (impl Pass 4); revision in U2c; 408, 504 and 524 count as unknown, not refused (teco, on K6) | 341k / 72 |
| U2c Core revision | `tdd-engineer` | `a21af602dd35b2a6d` | accepted | closes K1 to K8, M1, m1 to m5 | `analyst` `a6fe6261fc9c19f05` → approve with suggestions, gate final (impl Pass 7; the condition that reopens it stands there); m1 goes to U7, m2 to U7 or the backlog | 251k / 53 |
| U2b Owner commands `key` and `setup` | `tdd-engineer` | `a63c425265f002186` | gated | U1b review fixes, then `key` and `setup` (plan §3.3) | `security-expert` → approve with suggestions (Pass 6; L1 closes before a real key); `analyst` `a564a85466ff11d88` → needs changes (impl Pass 5); both close in U2d | 313k / 56 |
| U2d Owner commands revision | `tdd-engineer` | `adca7e64bd5f60ad4` | in-flight | closes impl Pass 5 and security Pass 6 | `analyst` + `security-expert` re-check → — | — |
| U3 Adapter | `tdd-engineer` | `a0a63753952e26098` | accepted | plan §3.3, §4 U3; after U1 | `analyst` `a96108e32cbf82cfc` → approve with suggestions (impl Pass 2); m1 (unsendable tool arguments) goes to U2, m2 to U4 and U5 | 311k / 54 |
| U4 Hosted run | `coder` | `a3771eb4bd0acd68e` | gated | `model-bench/modelbench/hosted.py`, `cli.py`, `fingerprint.py`, `setup.sh --with-gateway`; two fields beyond the plan: `hostedJoinedMessagesCount`, `hostedReplyCount` | `analyst` `ab0ff9b966e3a607b` → approve with suggestions (impl Pass 6); M2 to U5, the rest to U4b | 273k / 100 |
| U5 Reports | `coder` | `a8d6df4c4525019c9` | delivered | `report.py`, `side-by-side`, usage fields may hold "unknown" | `analyst` `ab0ff9b966e3a607b` → in review | 316k / 58 |
| U4b Hosted run revision | `coder` | `a0b6081f56efeece7` | in-flight | closes impl Pass 6 M1, m1 to m5; after U5 (same files) | `analyst` re-check → — | — |
| U6 Step 1 docs | `coder` | — | queued | plan §4 U6, without the owner steps; after U5 | `analyst` (AC-12) → — | — |
| U7 Broker | `tdd-engineer` | — | queued | plan §3.5, §4 U7 | `analyst` + `security-expert` → — | — |
| U8 Entry point | `tdd-engineer` | — | queued | plan §3.6, §4 U8; unblocks `GAL-F0080` | `analyst` + `security-expert` → — | — |
| U9 Front | `coder` | — | queued | plan §3.5, §4 U9 | `analyst` → — | — |
| U10 Step 2 docs, first question | `coder` | — | queued | plan §4 U10 | `analyst` → — | — |
| U11 Dashboard | `frontend-engineer` | — | queued | optional; not started without the stakeholder's word | `analyst` → — | — |

## Standing limits

From the stakeholder, in every brief: no real key read, asked for, created or used; no hosted or paid call (U1's `claude -p` proof excepted); nothing installed into the real `~/.claude`; no owner command run; no owner step added; the key-holder installation unchanged; the running `falkordb-dev`, `ccg-falkordb` and falkor-chat server untouched. Learnings are collected in the reports, not ingested, because ingestion here calls paid Haiku.

## Open for the feature close

- First whole-component spec for `llm-gateway/` and `cpg/` before their first close (root `AGENTS.md`): undecided by the stakeholder.
