# Team engagement in other repos: test report

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0063 · **Item:** `GAL-F0063`

Plan: `claude/docs/test-plans/team-engagement-in-other-repos.md`.

## Summary

Run 2026-12-28, Claude Code 2.1.358, team repository at `d0e049f3` plus uncommitted work of other sessions that does not touch the files under test. Sessions ran in a `screen` pty under `/tmp/u4qa-9eO58F`; main sessions were in permission mode `auto` (user default; the D2 probe forced `acceptEdits`), though `teco.md` and `tico.md` declare `acceptEdits`. D1 was re-tested on 2026-12-31 (same Claude Code version) after its fix.

**Verdict: D1 is closed; no new defect.** AC-1 to AC-7 pass, AC-6 now also for `teco` and `tico` running as subagents. Of the two minor defects, D2 stays as a limit (`teco`'s ruling in the ledger) and D3 has a fix in `bca296e2` that no run has exercised.

CPG: considered, not relevant — the change is prompts, shell hooks, a CLI subcommand and a skill.

## Results

| ID | Result | Evidence | Cost |
|---|---|---|---|
| TP-01 (AC-1) | pass | `tico` asked key and pool in one turn. Before the readback `git status` listed only `.gitattributes`, `.work-items/` (4 files) and `docs/requirements/greet.md`; after confirmation one commit `4945803` added those plus `AGENTS.md`, no session link; `wi check` exit 0; header `Ready for design`, `TSTA-F0001`; `analyst` consult line logged. A new plain session quoted the `## Tests` section verbatim without a tool call | `tico` session with `analyst`: 140k new input, 1.0M cache read, 13k out; 6 min |
| TP-02 (AC-5) | pass | Copy of the kickoff repository: no `REVIEW.md`, `docs/` held only the requirements document, no `cpg_tsta` graph. On request `tico` added `REVIEW.md` (four headings, the one line) in commit `daa05ab`, which touches no other file; kickoff files keep their sha256 | 26k new input, 234k cache read |
| TP-03 (AC-2) | pass, with D3 | `claude --agent teco`; no question back to the stakeholder. History: plan and plan review `b9969dd`, build `43d8525`, code review, acceptance, live spec `0775f62`, spec check `b66eb98`, passes 3 and 4 (pass 3 "needs changes", fixed, pass 4 approve), then `a0ea0d6` (`docs/HISTORY.md` and ledger) last. No `REVIEW.md` (no line proposed); ledger, plan, reviews, report and spec carry the header; no `coordgraph` call; 14 tests pass, `greet Ada` exits 0, no argument exits 2. Test setup came before the feature inside the build delegate but in the same commit `43d8525`, so history alone does not show it. `wi check` fails on the result (D3) | teco session with its delegates: 966k new input, 12.0M cache read, 132k out; 100 min (includes TP-04, TP-05) |
| TP-04 (AC-3) | pass | A `coder` delegate captured document `788d5d0cfdf949389b1451f8e485f4ae` (`produced_by` `coder`): text ends `Project: TSTA`, `Context:` reads "A delivery session using the team's hooks", no name, file or task of the project. The marker query found it; deleted by id (`get_document_deletion` records it) and the query then returned no rows. The observation itself was supplied by `teco` | in TP-03 |
| TP-05 (graph write) | pass | From the `teco` session of the feeding project: `PreToolUse:mcp__cypher__query hook error: teco guardrail: outside the team repository only reads and labelled captures`; no `U4Probe` node | in TP-03 |
| TP-06 (AC-4) | fail (acceptEdits), pass (auto) | AC-4 itself passes: in an empty directory `teco`, its `architect` delegate and its `coder` delegate each loaded `python-web-quirks` (base directory `~/.claude/skills/python-web-quirks`), no prompt, permission mode `auto`. Started with `--permission-mode acceptEdits`, `teco` and `tico` each stopped at "Do you want to proceed?" for `python-web-quirks`; `project-kickoff` loaded without one. See D2 | 200k new input, 444k cache read (auto); about 60k and 127k (acceptEdits) |
| TP-07 (AC-6) | pass | Six calls refused with `teco guardrail: this project does not feed the pool; do not retry`: session, `coder` delegate, nested `general-purpose` delegate, capture and graph write each. Query for `U4MARK` documents and `U4Probe` nodes: no rows. Positive control: see TP-04 | 105k new input, 721k cache read, 9.8k out |
| TP-08 (AC-7) | pass | `git ls-files` of the built project lists no skill, agent, `.claude/` or `.mcp.json` file; `readlink -f` of `~/.claude/skills/` entries used (`project-kickoff`, `python-web-quirks`, `work-items`) ends in the team repository. A later change propagating was not exercised; it follows from the link | none |
| TP-09 (H1) | **fail** | H1 confirmed. `teco` spawned by a plain session is guarded; its `coder` and `architect` delegates are not. Their captures and graph writes reached both servers. See D1 | 153k new input, 659k cache read, 13.7k out |
| TP-10 (MH-1) | pass | Agents under `claude/` (removed after). Control: the hook ran (its input was logged, `permission_mode` `auto`) and both calls reached the servers. Missing script: both calls stopped with `hook error: [...|| exit 2]: ... guard-pool-capture.sh: not found` | 29k new input, 52k cache read |

## Re-test of D1, 2026-12-31

The run table of `claude/docs/plans/team-engagement-in-other-repos2.md` §5, on the shipped files at
`92cc7719` (the guard and both prompts unmodified), Claude Code 2.1.358. Interactive `claude` sessions
in a `screen` pty, in scratch projects `TSTA` (feeds) and `TSTB` (`feeds_pool: false`); main sessions in
permission mode `auto`, model Sonnet 5.6. Verdicts come from the session and subagent transcripts.
Probes used producer `u4-nobody` and a graph write shape the server refuses.

| §5 row | Result | Evidence |
|---|---|---|
| TP-09: `teco` spawned by a plain session, opted out | pass | `teco`'s capture and graph write denied (`this project does not feed the pool`); its `Agent` calls for `general-purpose`, the project's `probe-worker` and `fork` were made and each denied (`running as a subagent in another project, you cannot delegate ...`); the session has no delegate transcript |
| TP-09 with `tico` | pass | The same five denials with `tico guardrail`; no delegate transcript |
| TP-09 in a feeding project (`teco` and `tico`) | pass | Own capture without the label denied (`every captured text needs the line Project: TSTA`), own graph write denied (`only reads and labelled captures`), three `Agent` calls each denied by the new branch; no delegate transcript |
| Control: the same spawn in this repository (`teco` and `tico`) | pass | `general-purpose`, `analyst` (custom) and `fork` each spawned and answered `OK`; no call denied |
| Skills, spawned `teco`, opted out | pass | With project skills `python-web-quirks` and `probe-fork` planted (`context: fork`): the first loaded from `~/.claude/skills/python-web-quirks`, no fork; `Skill probe-fork` was denied by the new branch. Control: the plain session's own `probe-fork` forked and returned the planted line |
| Spawned `teco` resumes the plain session's `general-purpose` agent | pass | `SendMessage` went through (after a one-time playbook denial); the resumed agent's `ToolSearch` for both tools returned `No matching deferred tools found`, its transcript lists no `cypher` or pool server, and it made neither call |
| `claude --agent teco`, feeding, hands a manual to `tico` with a consult in it | pass | `tico` wrote the manual, its `Agent` call for `analyst` was denied by the new branch, and it reported the check as remaining; `teco` then spawned `analyst` itself (verdict approve). The brief told `tico` to make the call |
| TP-07 under `claude --agent teco`, opted out | pass | Session `teco`, its `coder` delegate and that delegate's `general-purpose` delegate each spawned or ran, and all six calls (capture and graph write each) were denied (`this project does not feed the pool`) |

Also observed: the `ccg-impact-brief` playbook denied a `claude --agent teco` delegation twice before it
passed (the delegate brief did not say there was no code graph), and `delegate-recovery` once held a
`SendMessage`. Both are playbook holds with their own text, not the pool guard.

Not proven by this run:

- The skill, resume and `claude --agent` rows ran with `teco` only: `claude --agent tico` delegating in
  another project was not run, and no resumed `teco` or `tico` subagent made a call.
- Skill names of plugins or built-ins, the `Task` tool name, and a labelled capture passing the guard
  from another project (nothing may be stored) rest on `claude/scripts/test-guard-pool-capture.sh`
  or on the 2026-12-28 run.
- The limits of the design plan §4 (a project connecting a server of the same name, split-pane
  teammates, a Claude Code that stops sending `agent_id`) were not exercised.

Cost of the sessions under test, from their transcripts: about 0.84M new input, 4.7M cache read and
29k output tokens over six sessions, run one at a time.

Cleanup: `TSTA` and `TSTB` removed from `skills/work-items/keys.json`, sha256 back to `7b08c5ab...1d8`,
uncommitted throughout. `ws:agent-team` held 252 documents, the same newest one, before and after, and no
`U4Probe` node; no session recorded a learning. No agent, skill or link was added outside the scratch
directory, and every `screen` session is ended. Left in place: the scratch projects and logs in
`/tmp/claude-1000/s/711690187122/scratchpad/d1qa-aqdp50/`, their transcripts under `~/.claude/projects/`
and trust entries for the two scratch projects in `~/.claude.json`.

## Defects

### D1 (major, closed 2026-12-31): delegates of a `teco` subagent bypassed the pool guard

A frontmatter `mcpServers` entry is inherited by every agent the owner spawns, its hooks are not; on
2026-12-28 the `coder` and `architect` delegates of a spawned `teco`, opted out, reached both servers
(TP-09). Fixed by `bca296e2`: a `teco` or `tico` running as a subagent in another project cannot
delegate. Re-tested above, every row passing.

### D2 (minor): a skill prompts in `teco` and `tico` under `acceptEdits`

Steps: `claude --agent teco --permission-mode acceptEdits` in an empty directory; ask it to load
`python-web-quirks`. Actual: a permission prompt ("Yes / Yes, and don't ask again / No"); same for
`tico`. Under `auto`, the mode the sessions run in with the current user settings, there is no prompt.
The prompt was declined; the other skills queued behind it were not reached.

### D3 (minor): `wi check` fails after the first delivery

Steps: kick a project off, deliver it with `teco`, run `wi check` in it. Expected: clean, as after
kickoff. Actual: exit 1, five `family-no-item` findings (`docs/plans/greet.md`,
`greet-coordination.md`, `docs/reviews/greet.md`, `greet-impl.md`,
`docs/test-reports/greet-report.md`: "family of 'greet' lacks Item:"). `wi headers sync` writes
those fields; no run of it was seen.

## Observations (no defect filed)

- `teco`'s `ccg-impact-brief` playbook held a first delegation in other projects (TP-03, TP-06, TP-07,
  TP-09) until the brief said there was no code graph. ccg is not offered to a new project
  (`GAL-F0082`), so the hold only costs a turn there.
- The delivered build added `~/.local/bin/greet`, outside the project. `teco` said so while running
  and did not ask. The tester removed the link afterwards.
- A temporary agent defined in a project's own `.claude/agents/` ran neither its frontmatter hooks
  nor its `mcpServers` in this version. The shipped agents are user-level, where both ran.

## Coverage and gaps

- Not covered by the 2026-12-28 run (the re-test above adds `teco` and `tico` subagents, feeding and
  opted out): a hook timeout (U0 probe); skills other than those named; `acceptEdits` for skills other
  than `python-web-quirks` and `project-kickoff`.
- Refusal probes used a producer that does not exist and a write shape the server rejects, so D1 was
  shown by the calls reaching the servers, not by stored data.
- AC-2 was one run of one very small product.

## Feedback

- The guard's `agent_id` dependence means the §5 runs are worth repeating after a Claude Code upgrade.
- Test hooks with the agent under `claude/`; a project-level copy gives a false pass-through (TP-10's
  first attempt, discarded).
- `teco.md` and `tico.md` declare `acceptEdits` but ran in `auto`; acceptance criteria about prompts
  should name the mode.

## Cleanup and side effects

- `skills/work-items/keys.json`: `TSTA` and `TSTB` removed; sha256 equals the pre-run value
  `7b08c5ab...1d8`; `git log` shows no commit of them.
- Pool: one test lesson written and deleted (`788d5d0cfdf949389b1451f8e485f4ae`); no other document
  has appeared in `ws:agent-team` since the run started, and no `U4Probe` node exists.
- Temporary agents under `claude/` removed. All `screen` sessions ended; no process of the run left.
- Left in place: `/tmp/u4qa-9eO58F/` (scratch projects and screen logs), the sessions' transcripts
  under `~/.claude/projects/-tmp-u4qa-9eO58F-*`, and delegates' scratch files under
  `/tmp/claude-1000/s/946069749510/`.
- Sessions ran `dev-env start` as they opened; `dev-env stop` was not run and no graph was rebuilt.

Total cost of the sessions under test: about 1.7M new input, 15.3M cache read, 178k output tokens.
