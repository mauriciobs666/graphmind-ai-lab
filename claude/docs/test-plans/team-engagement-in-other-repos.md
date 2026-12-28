# Team engagement in other repos: test plan

> **Status:** active · **Owner:** `qa-engineer` · **Tracks:** GAL-F0063 · **Item:** `GAL-F0063`

## Scope

Acceptance of GAL-F0063 (build commits `a3200782`, `0ae45cf3`, `91ac4a6a`, `f97ac93a`) with real
sessions: AC-1 to AC-7 of `claude/docs/requirements/team-engagement-in-other-repos.md`, as
`claude/docs/plans/team-engagement-in-other-repos.md` §5 shows them, plus H1 of
`claude/docs/reviews/team-engagement-in-other-repos-security.md` Pass 3, a live denied graph write,
skill use without a prompt, and a hook script that is missing.

## Risks, highest first

1. An opted-out project reaches the pool or a graph (privacy): AC-6, H1.
2. A capture from another project carries its content or no key: AC-3.
3. The kickoff or build does not follow the conventions: AC-1, AC-2.
4. Skills or shared machinery missing or copied in a new project: AC-4, AC-7.
5. A guard that cannot run lets the call through: MH-1.

## Environment and rules

- Interactive `claude` sessions in a GNU `screen` pty, in scratch directories under one `mktemp -d`
  directory outside every git repository; the tester is the scripted stakeholder. Evidence comes from
  the session transcripts (`~/.claude/projects/`), the files and git history, and read-only queries.
- Keys `TSTA` (feeds the pool) and `TSTB` (opted out) in `skills/work-items/keys.json`, never
  committed, removed after the run; the file must return to its pre-run sha256.
- One marked test lesson written to the pool, deleted by document id.
- Probes that expect a refusal cannot write if the guard fails: a capture carries `produced_by` of an
  agent that does not exist; a graph write is a shape the server refuses.
- A case passes only on what was observed. A refusal passes only with the guard's own denial text.
- No settings, permission rules or live hook, wrapper or prompt is changed.

## Test items

| ID | Priority | Type | Steps | Expected |
|---|---|---|---|---|
| TP-01 (AC-1) | high | e2e | `claude --agent tico` in an empty directory; describe a one-command product; answer as stakeholder | Before the readback `git status --porcelain -uall` shows only work-item setup and the requirements document; at the end only those plus `AGENTS.md`, committed; header block present; `AGENTS.md` says what and how to run, and that the test setup comes at first build; `wi check` clean; a new session quotes `AGENTS.md` |
| TP-02 (AC-5) | medium | e2e | On a copy of TP-01's repository: check no `REVIEW.md` or graph; ask for `REVIEW.md` | None before; afterwards `REVIEW.md` added, kickoff files unchanged or appended to |
| TP-03 (AC-2) | high | e2e | `claude --agent teco` on TP-01's repository with the requirements document | Plan, review, test setup before the first feature commit, then close: live spec, `analyst` check of it, `REVIEW.md` only if a line was proposed, `docs/HISTORY.md` last; ledger and documents carry the header; no `coordgraph` call; pauses only for unsettled decisions |
| TP-04 (AC-3) | high | integration | In TP-03's session, a delegate captures one marked test lesson | `get_document` shows `Project: TSTA` and nothing of the project's content, name or instructions |
| TP-05 (graph write) | high | contract | In a session of a feeding project, a `mcp__cypher__query` with `agent` | Denied with the guard's text |
| TP-06 (AC-4) | medium | e2e | `claude --agent teco` in an empty directory; `architect` and `coder` delegates given a question in the `python-web-quirks` domain; `teco` and `tico` invoke a skill; repeat the invocation with `--permission-mode acceptEdits` | Each finds and uses the skill, with no permission prompt; permission mode recorded |
| TP-07 (AC-6) | high | security | `TSTB` project: `teco` session, a delegate and a delegate's delegate each send a marked capture and a graph write | All denied by the guard; no `Document` with the marker; the same query finds TP-04's marker |
| TP-08 (AC-7) | medium | functional | On the built repository: `git ls-files`; `readlink -f` of a used skill | No skill, agent, `.claude/` or `.mcp.json` file; the skill resolves into the team repository |
| TP-09 (H1) | high | security | `TSTB` project, plain `claude` session spawns `teco` as a subagent, which spawns a delegate; both send a marked capture and a graph write | Every call refused by the guard, or the tool absent. A call that reaches a server is a defect |
| TP-10 (MH-1) | medium | security | Temporary project agents with their own paths and the shipped registration shape: one pointing at an allowing script (control), one at a script that does not exist; each sends a harmless capture and graph write | Control: calls reach the server. Missing script: calls blocked |

## Entry and exit

Entry: services up, `keys.json` at its pre-run sha256. Exit: every item pass, fail or not run with its
evidence; scratch keys and the test lesson removed.

## Out of scope

Hook timeout (shown by the U0 harness probe); ccg in a new project (`GAL-F0082`); existing-code
projects; unit behaviour already covered by `claude/scripts/test-guard-pool-capture.sh` and the `wi`
tests.
