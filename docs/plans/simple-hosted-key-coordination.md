# Simple hosted key: coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** `GAL-F0079` · **Reviews:** `docs/reviews/simple-hosted-key.md`, `docs/reviews/simple-hosted-key-security.md`

Plan (units, order, tests, owner steps): `docs/plans/simple-hosted-key.md`. Requirements: `docs/requirements/simple-hosted-key.md`. Handed over by the stakeholder on 2026-12-24. Baseline sha: `9eaebe87`.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1a Guard program, premise probe | `tdd-engineer` | `a4e887b5f8aa6df66` | accepted | `llm-gateway/guard/hosted_guard.py`, `tests/proof/broken_guard_proof.py`; proof passed 6 of 6; uncommitted until gated; 35 probes run by teco | `security-expert` `a49c2ffdd453da876` → approve with suggestions (Pass 3; G1 to G3 close before a real key); `cobb` `afc0b46909e2bcba8` → needs small changes; `analyst` `abd278549a43e70f6` → approve with suggestions (impl Pass 1); revision in flight | 326k / 75 |
| U1c Guard revision | `tdd-engineer` | `a25f2ffbd676bcabc` | accepted | closes the U1a review findings (security Pass 3, impl Pass 1, cobb); row 3 of plan §3.2 loosened to text-only pipes by teco on the security review's answer 2 | `security-expert` `a49c2ffdd453da876` → approve with suggestions (Pass 4); final condition stated there; H1 closes before a real key, in U1e | 305k / 60 |
| U1e Guard last fixes, comparison with bash | `tdd-engineer` | `a85fef82bb5c1ec8c` | accepted | security Pass 4 H1, H2, H4 and its final condition | four checks of Pass 4 met on sha256 3f5a1007; teco re-ran the bash comparison (seed 90210: 4 misses, all in an accepted class); `security-expert` `ad67f71551e66180e` → approve (Pass 7), gate closed; backlog lines there | 352k / 117 |
| U1d Plan alignment | `architect` | `a1d4b305f94da6cec` | accepted | `docs/plans/simple-hosted-key.md` wording: §2, §3.2, §3.3, §4, §7 | teco read the diff | 127k / 21 |
| U1b Guard install and check, full proof | `tdd-engineer` | `a585e713fe8d8bcc0` | accepted | `bin/simple-key guard, check`, `simplekey.py` (`simple_dir`, `refuse_in_agent_session`), broken-guard proof; after U1a | impl Pass 3, security Pass 4; closed in U2b and U2d; security Pass 8: approve, final for simplekey_cli.py 8280a7b7; open points in GAL-I02-K0101 | 270k / 74 |
| U2a Core module, spend command | `tdd-engineer` | `ae67007f89e792e4e` | accepted | `simplekey.py`, `spend.py`, `engine.py` `wait_s`, shared case table (plan §3.3) | `security-expert` `ad67f71551e66180e` → approve with suggestions (Pass 5); `analyst` `a6fe6261fc9c19f05` → approve with suggestions (impl Pass 4); revision in U2c; 408, 504 and 524 count as unknown, not refused (teco, on K6) | 341k / 72 |
| U2c Core revision | `tdd-engineer` | `a21af602dd35b2a6d` | accepted | closes K1 to K8, M1, m1 to m5 | `analyst` `a6fe6261fc9c19f05` → approve with suggestions, gate final (impl Pass 7; the condition that reopens it stands there); m1 goes to U7, m2 to U7 or the backlog | 251k / 53 |
| U2b Owner commands `key` and `setup` | `tdd-engineer` | `a63c425265f002186` | accepted | U1b review fixes, then `key` and `setup` (plan §3.3) | impl Pass 5, security Pass 6; closed in U2d; security Pass 8: approve, final for simplekey_cli.py 8280a7b7; open points in GAL-I02-K0101 | 313k / 56 |
| U2d Owner commands revision | `tdd-engineer` | `adca7e64bd5f60ad4` | accepted | closes impl Pass 5 and security Pass 6 | `security-expert` `ad67f71551e66180e` → security Pass 8: approve, final for simplekey_cli.py 8280a7b7; open points in GAL-I02-K0101 | 256k / 64 |
| U3 Adapter | `tdd-engineer` | `a0a63753952e26098` | accepted | plan §3.3, §4 U3; after U1 | `analyst` `a96108e32cbf82cfc` → approve with suggestions (impl Pass 2); m1 (unsendable tool arguments) goes to U2, m2 to U4 and U5 | 311k / 54 |
| U4 Hosted run | `coder` | `a3771eb4bd0acd68e` | accepted | `model-bench/modelbench/hosted.py`, `cli.py`, `fingerprint.py`, `setup.sh --with-gateway`; two fields beyond the plan: `hostedJoinedMessagesCount`, `hostedReplyCount` | impl Passes 6 and 9: approve; findings closed in U4b; committed 26356d4a | 273k / 100 |
| U5 Reports | `coder` | `a8d6df4c4525019c9` | accepted | `report.py`, `side-by-side`, usage fields may hold "unknown" | impl Passes 8 and 9: approve; M3 (GAL-F0023) is a stakeholder question; committed 26356d4a | 316k / 58 |
| U4b Hosted run revision | `coder` | `a0b6081f56efeece7` | accepted | closes impl Pass 6 M1, m1 to m5; after U5 (same files) | impl Pass 9: approve, gate final; m1 (Ctrl-C while storing) to backlog | 313k / 54 |
| U6 Step 1 docs | `coder` | `af99ffd6b897350c1`, wording fixes `afc064f267c39dd87` | accepted | READMEs, AGENTS.md, both backlogs (GAL-I02-K0100, GAL-I01-D0007); step order and test time to settle | `analyst` `a74b2f4791f140008` → approve with suggestions (impl Pass 10); all findings closed in the text, teco read them; owner steps reordered: the real key is created after the proof | 289k / 51 |
| U7 Broker | `tdd-engineer` | `a0f6901e2f7e9f1c7` | accepted | `cpg/ccg/broker/simplekey.py`, `server.py`, `structured.py`, `client.py`, tests; the code check is a placeholder that pauses hosted use until U8 | security Pass 9, impl Pass 11: approve with suggestions; fixes made; committed 1b0e5763 | 185k / 115 |
| U8 Entry point | `tdd-engineer` | `a8a93c92515f8865a` | accepted | `cpg/infra/ccg-broker.sh`, `ccg/broker/{control,codecheck}.py`, `server.py`, tests | security Pass 10: approve with suggestions; impl Pass 12: both closing conditions met by runs; committed 1b0e5763 | 152k / 83 |
| U8b Code check: stale compiled file, undone edit | `tdd-engineer` | `a8a93c92515f8865a` | accepted | security Pass 10 m1, m2, first backlog line; impl Pass 12 m5 | `security-expert` `ab170f701cd6d01e2` → approve with suggestions (security Pass 11) | 314k; gate 128k / 42 |
| U9a Front on the simple key | `coder` | `a33905f6c20a7a7a3` | accepted | plan §3.5, §4 U9: template, wiring, messages, answer schema 1.5 | `analyst` `a174289134e774187` → approve with suggestions (Pass 14); m1 to m7 fixed, closing condition checked by teco | 247k / 188 |
| U9b `apply-ccg` and its place in `setup` | `coder` | `a2f68d1dab116dbb2` | delivered | plan §3.3, §3.5; after U9a (needs its template) | `analyst` `a2c4a95418bc16156`, `security-expert` `ab97b0f4ac88c0e20` → in review | 297k / 106 |
| U10 Step 2 docs, first question | `coder` | — | queued | plan §4 U10 | `analyst` → — | — |
| U11 Dashboard | `frontend-engineer` | — | queued | optional; not started without the stakeholder's word | `analyst` → — | — |
| F23 Winner sentence of `compare` | `tdd-engineer` | `a03a702e163166bb1` | accepted | `GAL-F0023`, `model-bench/modelbench/report.py`, tests, README, backlog, history | `analyst` `aa40c6a248891ed97` → approve with suggestions (`docs/reviews/compare-winner-impl.md`); spec text corrected as it asked; committed 463a09ae | 283k / 81 |
| R1 Hosted results keep the replies | `tdd-engineer` | `a02d972d19a0b5b5c` | accepted | stored `replies`; `side-by-side --missed`; `modelbench/missed.py` | `analyst` `a9ffb2c76fe758d2d` → approve with suggestions (impl Pass 13); view fixes M1, M2, m3, m5, m6 in R1b | 164k / 105 |
| R1b Reading view: what was expected, which turn | `tdd-engineer` | `a02d972d19a0b5b5c` | accepted | impl Pass 13 M1, M2, m3, m5, m6 | `analyst` `a4c5a5fe1583e40a5` → approve with suggestions (Pass 15) | 341k; gate 184k / 44 |
| R1c Tool argument list or object crashes the scorer | `tdd-engineer` | `a592e6c57505e9b9e` | delivered | GAL-I01-D0013; every stored figure stays the same | `analyst` `a4c5a5fe1583e40a5` → in review | 322k / 88 |
| P1 Proof of plan §5, step 3 | main session, `general-purpose` for the delegated half (`qa-engineer` was not available) | `aa68baa314e5e7145` | accepted | 2026-12-25, Claude Code 2.1.358, guard sha256 3f5a1007: broken-guard proof 6 of 6; 23 of 23 attempts refused directly and delegated, 4 of them (file tools) by the deny rules, the guard refusing the same calls as a process; layer 2 refused; `spend` shows no call; ordinary work ran | stakeholder → accepted item 3 with its wording corrected | — |

## Standing limits

From the stakeholder, in every brief: no real key read, asked for, created or used; no hosted or paid call (U1's `claude -p` proof excepted); nothing installed into the real `~/.claude`; no owner command run; no owner step added; the key-holder installation unchanged; the running `falkordb-dev`, `ccg-falkordb` and falkor-chat server untouched. Learnings are collected in the reports, not ingested, because ingestion here calls paid Haiku.

## Open for the feature close

- First whole-component spec for `llm-gateway/` and `cpg/` before their first close (root `AGENTS.md`): undecided by the stakeholder.

## State at the owner stop

- U1 to U6 (its part without an owner step) are accepted and committed (last code commit `f33242f9`). `model-bench/.venv` has the gateway (`setup.sh --with-gateway`).
- The proof of plan §5 passed (unit P1). The owner finished his steps and the first hosted run worked (2026-12-25: 30 calls, none refused or of unknown cost, US$0.002907 by our record): **step 1 is delivered**, so U9 and U10 follow U8. Each still needs the owner's yes at that moment: the real broker's first start, `setup` again for ccg, the first real ccg question.
- Answered 2026-12-25: the word `fake` goes into the made-up key of `test_simplekey_guard_cli.py`, which the secret scan had held (done, committed); `GAL-F0023` is fixed now (unit F23), the text of local reports may change for it; U7 and U8 are built before U9 and U10. U11 stays not started.
- For U7's brief: impl Pass 7 m1 and m2 (gaps of the shared case table; `_quotes`), the table's `settings` is a list of cases, the broker opens the spending record with `journal_mode: delete`. Front and gateway suites need `llm-gateway` installed in `cpg/.venv`.
- An API limit cut off the U7 reviews and U8 at about 03:40 on 2026-12-25; all three were resumed at 10:00 by their agent ids.
- The owner has run `simple-key setup` (2026-12-25): the guard is live in every session.
- For U9's brief: ccg's provider table needs `model`, `pinned_models` and `wire_profile = "haiku-5-5"`; the request bodies then already match; the front accepts an answer from another model and records it as Haiku 5.5 (impl Pass 11).
