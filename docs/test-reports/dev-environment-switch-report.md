# One command to start and stop the development environment: live acceptance report

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0080 · **Item:** `GAL-F0080`

## Summary

Run on 2026-12-27, 13:22 to 13:30, on the owner's real machine, branch `main`, commit `08f2740c`. Plan: `docs/test-plans/dev-environment-switch.md`.

**Verdict: accepted for what was run, with one check still open.** One stop and one full start of all six services lost nothing and touched nothing else. Opening `teco` in another project brought everything up by itself in 10 seconds. Both failure cases were told. No defect was found that loses data, touches others' things, weakens the key guard or breaks normal use.

**Open:** the knowledge-base search of AC-11 was not run (below). The reboot and the dashboard from another device are the owner's checks.

CPG: considered, not relevant — this run drives the shipped command from outside and reads no code graph.

## Acceptance criteria

"Live" was seen today. "Earlier" rests on throwaway databases and stand-ins and was not repeated: `docs/reviews/dev-environment-switch-impl.md` (sections named) and the unit table of `docs/plans/dev-environment-switch-coordination.md`.

| AC | Result | Seen live today | Rests on earlier tests, or not run |
|---|---|---|---|
| AC-1 all up, each answers; one failure is reported | passed, reboot not run | From everything down, all six ready after `teco` was opened. With the dashboard's port taken, it was reported with the reason and the other five were ready | Other services failing in turn: U4a, U4 Pass 2. **Reboot: owner** |
| AC-2 data survives; failed save; unfinished document | passed in its first part | Stop with a confirmed save, start, same counts (below) | Failed save and unfinished document: U5a, U5b, combined review |
| AC-3 others' things untouched | passed in part | The other program on the dashboard's port got no connection and kept running, twice. The stop left the local model server, the open session and its container alone, and named all three | Look-alikes, storefront demo, foreign database: U4a, U5a, U5b |
| AC-4 no sample data | not run live | No count grew over the start | U1, U1b |
| AC-5 opening an agent starts everything and says so | passed, one part not run live | All of TP-04, TP-07 and TP-08. `/clear` launched no start. A start waited 29 s for a held lock, and said so to the agent | Opening while a real stop runs: U6a |
| AC-6 broker ready after an agent's start | passed in its first part | The real broker was ready with no action by the owner; hosted use is off, which is no failure | Planted fake key: U8, combined review |
| AC-7 a second start changes nothing | passed in part | Three more openings: the same process and container for every service that ran | Two starts at once, a changed file: U4a, U4 Pass 2 |
| AC-8 rebuild reported and offered, never started | passed, with a remark | The empty graph was reported and never rebuilt. `tico` in this repository offered it with "about 36 minutes" and started none. `teco` in another project got no offer | The rebuild itself and a second ccg project: U3, U4 |
| AC-9 list, question, no terminal | passed in part | Without a terminal: a list, exit 3, nothing stopped. `--yes` stopped without asking | Question in a terminal, "no", another open session: U5a, U5b |
| AC-10 rule in the instructions | passed | The rule stands once in each of `teco`, `tico` and `devops` (read) | Check in `audit-team.sh`: U6a |
| AC-11 use from another project | **half passed, half not run** | `teco` and a delegate, both in a scratch project, each queried the main database and got an answer | **Knowledge-base search: not run,** neither by `teco` nor by the delegate |
| AC-12 saves itself; crash log | passed in part | The database's setting is "every 300 s if anything changed". After the ordinary stop, the next start said "saved when it ended" and gave no warning | Crash and kept log: U5c, U5d |

## Test items

| ID | Result | Evidence |
|---|---|---|
| TP-01 | pass | the copy loads and holds 8 graphs; same database run before and after |
| TP-02 | pass | exit 3 in 0.7 s, nothing stopped. Listed: the owner's session, its `cypher` container, six services. The container was marked as a reason to ask (remark 1); its process is a child of that session |
| TP-03 | pass | exit 0; "every write that it had confirmed is saved"; ports 6379, 8200, 8000, 6390, 8300, 3000 closed; no unit left; process and container lists before and after differ only by the six services |
| TP-04 | pass | see Times. Shown at once: "The development environment is being brought up. You can work meanwhile." A message typed meanwhile was answered. The knowledge-base tools were there at the first message with nothing typed. On the next message the session said that every service was reported ready, and that hosted use of the broker is off |
| TP-05 | pass / not run | answers 1 and 2 from graph `reference`; search not run |
| TP-06 | pass | no graph missing, no count lower, no database setting changed |
| TP-07 | pass | `tico` was in a 60 s command; the failure arrived 23 s into it and was told as soon as it ended: port 8300 held by another process, which one, and that `devops` would take it |
| TP-08 | pass | `/clear` 12 s after the opening, start still pending; the failure woke the idle session and was told 3 s later, with nothing typed. Only one start was launched |
| TP-09 | pass | the offer came with the second answer, not the first (remark 2). "No" was accepted; no rebuild ran |
| TP-10 | pass | `dev-env status` exit 0, six running |

## Data before and after

Nodes / relationships. Indexes and constraints were compared too and are the same.

| Graph | Before the stop | After the stop | After the start |
|---|---|---|---|
| `coordination` | 2659 / 1942 | 2659 / 1942 | 2659 / 1942 |
| `cpg_falkorchat` | 79581 / 522182 | 79581 / 522182 | 79581 / 522182 |
| `reference` | 34 / 31 | 34 / 31 | 34 / 31 |
| `reference-test` | 0 / 0 | 0 / 0 | 0 / 0 |
| `reference-u2rev2` | 60 / 45 | 60 / 45 | 60 / 45 |
| `ws:acme` | 41 / 93 | 41 / 93 | 41 / 93 |
| `ws:agent-team` | 6895 / 13635 | 6895 / 13635 | 6895 / 13635 |
| `ws:demo` | 42 / 78 | 42 / 78 | 42 / 78 |

`ws:test` is left out on purpose by the tool. ccg's graph was empty before the stop too.

## Times

- Stop: 4.1 s. Full start, launched by opening `teco`: 10.0 s. No start by hand was needed.
- A start with everything already up: 1.9 s. The two starts behind the held lock: 30.4 s and 30.5 s, of which 29 s waiting.

## Sessions and model responses

Counted from the transcripts. All on Haiku (`claude-haiku-5-5`), no other model. Limit: 4 sessions, 60 responses.

| Session | Agent, place | Responses |
|---|---|---|
| 1 | `teco`, scratch project | 7, of them 2 by the delegate |
| 2 | `tico`, scratch project | 2 |
| 3 | `teco`, scratch project | 3 |
| 4 | `tico`, this repository | 3 |
| Total | 4 sessions | 15 |

No session began work of its own, and no guard or permission rule refused anything.

## Defects and remarks

**Defects that lose data, touch others' things, weaken the key guard or break normal use: none.** For the backlog:

1. A session opened before the switch has a `cypher` container without the new label, so `stop` asks about it although it is the caller's own. This ends when that session is closed.
2. The rebuild offer can be missed in a very short answer: asked to answer in one line, `tico` told that all is ready and left the offer out; it made it one message later. The one-line request came from this test and is the likely cause, not a proven one.
3. `dev-env/README.md` still says "Until the environment has been moved over to this command … the agents' hook still starts the agents' server". That is over.

## Why the knowledge-base search was not run

The approval allowed it only if the model server listens on port 1234, and nothing did. During the run it turned out that this condition looks at the wrong port: the agents' server is configured for a model server on port 11434, and `dev-env status` says that one answers. So the search could probably be tested now. It was not tried, because the condition was not met and a fifth session was not approved.

## Left for the owner

- **Knowledge-base search:** agree to one more short Haiku session, in which `teco` and a delegate each search once.
- **Reboot:** after the next restart, check that nothing runs, then run `dev-env/dev-env start` or open `teco` or `tico`.
- **Dashboard** from another device on the network, port 8300.
- In sessions that were open during the stop: `/mcp reconnect falkor-chat-agent-team`.
- Both backup folders (`20261227T123724` and `20261227T132258`, in `~/.local/state/graphmind-ai-lab/backup/`) can go once this is accepted.
