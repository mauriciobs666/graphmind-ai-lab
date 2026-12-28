# Team engagement in other repos (green-field) — Implementation plan

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0063 · **Extended by:** `claude/docs/plans/team-engagement-in-other-repos2.md` · **Item:** `GAL-F0063`

## 1. Goal and scope

Close the gap between `claude/docs/requirements/team-engagement-in-other-repos.md` (FR and AC numbers
below are its own) and what ships today, for a new project on the stack this repository uses.

Out of scope: existing-code projects, other stacks, ccg in a new project (`GAL-F0082`), pool access for a plain session or a specialist opened directly in another project.

CPG: considered, not relevant — the change is agent prompts, shell hooks, a small CLI subcommand and a
new skill; the one loaded graph (`cpg_falkorchat`) covers none of them.

## 2. Context and findings

| Requirement | Works today | Gap |
|---|---|---|
| FR-1, FR-2, AC-1 | `wi key suggest/claim/init` (writes `.work-items/` and the `.gitattributes` line); `tico.md` Mode 1 tells it to run them | Nothing tells `tico` to write `AGENTS.md`, and its guardrails limit writes to three kinds; no commit grant for the kickoff files; no `git init` step |
| FR-2a | none | The new `AGENTS.md` must say it |
| FR-2b, FR-3, AC-5 | Nothing creates `REVIEW.md` or a graph by itself; agents read `REVIEW.md` only if present | No stated way to add either |
| FR-4, AC-2 | Agents are user-level; guards apply in any repo (`claude/docs/SPEC.md` §2.2); `teco`'s environment hook is silent abroad (§7); `teco`/`tico` run `dev-env` from the team repo | The coordination graph rules and the conventions the prompts cite, feature close included (below) |
| FR-5, AC-3 | `teco`/`tico` carry the pool server in their frontmatter; from a scratch project `teco` and a delegate reached it and searched it (`docs/test-reports/dev-environment-switch-report.md`, TP-05) | A capture from another project is not yet shown; AC-3 shows it |
| FR-5a | `teco`/`tico` write "another project" in `Context:` | Does not say which project; the other 11 prompts have no other-project rule at all |
| FR-5b, AC-6 | `skills/work-items/keys.json` has `feeds_pool`; `wi key claim --no-pool` sets it | Nothing reads it; no way to change it after the claim |
| FR-6, AC-4 | All 8 team skills are linked in `~/.claude/skills/` | `analyst`, `architect`, `data-scientist`, `security-expert`, `teco`, `tico` have a `tools:` line without `Skill`, so they cannot invoke one; prompts cite `skills/…` and `claude/…` relative paths, and only `teco`/`tico` say where those resolve; no check that a new skill gets linked |
| FR-7, AC-7 | Symlinks and absolute-path server definitions; a new project needs no copy | none |
| `dev-environment-switch` FR-11 | Connections work in every project | none |

Further findings:

- Prompts, playbooks and skills send agents to "root `AGENTS.md`" for more than the header block; a
  new project's `AGENTS.md` must carry each convention they cite (§3.2).
- Claude Code reads a project's `AGENTS.md` without a `CLAUDE.md` from 2.1.277 (installed: 2.1.358), for
  delegates too, provided no `CLAUDE.md` exists in the directory or above it
  (code.claude.com/docs/en/memory). None exists above `~/prg/` or in `~/.claude/`.
- `coordgraph` mirrors the team repo only, and takes a relative path as relative to the team repo
  (`coordination-graph/coordgraph/commands_store.py:_relative`). `teco.md` tells `teco` to run
  `coordgraph sync <ledger>` when no hook reports, which is always the case abroad.
- `teco`'s environment hook checks every `cpg_*` graph against this repository's `HEAD`
  (`claude/teco/hooks/ensure-environment.sh`), so another project's graph would be reported here as
  stale or unresolvable.

## 3. Design and rationale

**3.1 Kickoff lives in one new skill, `skills/project-kickoff/`.** It holds the sequence, the
`AGENTS.md` template and the on-demand additions, so the prompts gain a pointer, not the text.
Rejected: writing it into `tico.md` (large, and `teco` needs the on-demand part too); a `wi`-style
scaffolding script (two files and a template do not justify code).

**3.2 The new `AGENTS.md` carries the conventions the agents look for there**, each condensed from
this repository's root `AGENTS.md`:

| Section | States |
|---|---|
| What it is; how to run it | the interview's outcome |
| **Tests** | "No test setup yet. The first build creates it before the first feature and records the command here" |
| **Documents** | header block and the five status tokens with who flips each; `<component>/docs/<kind>/<slug>.md`, folders created on first use; filename grammar, role set and collision rules; owner-by-kind table and the archive flip; `BACKLOG.md` forward-looking, `HISTORY.md` the record |
| **Growth stops** | the bullet and the check a reviewer runs, written out, since there may be no `REVIEW.md` |
| **Live spec and feature close** | the spec is `<component>/docs/DESIGN.md` and whatever else this file names; the five close steps, `teco`'s; a component without a spec gets a whole-component one before its first close; `REVIEW.md` is created when a close first has a line to add (FR-4) |
| **More conventions** | one line naming the `project-kickoff` skill |
| Commits | messages carry no session link |

This covers FR-2a and FR-4 with no prompt edit. Rejected: an `@` import or a pointer to the team
repo's `AGENTS.md`, which is full of rules about this repository's own components and would tie the
project to a path on this machine. FR-7 bans copies of skills, the pool and tool definitions, not of
a project's conventions.

**3.3 Skills: give the six agents the `Skill` tool** and put the sentence `tico.md` already carries
("A `claude/…`, `skills/…` or `cpg/…` path that you are told to follow is in the repository that
`~/.claude/agents` links into…") into the other 11 prompts. Rejected: the `skills:` frontmatter field,
which loads whole skills into every run.

**3.4 Attribution is a `Project: <KEY>` line in the captured text**, `<KEY>` being the project's
work-item key. One sentence, identical in all 13 prompts, replaces the `teco`/`tico` one:

> In another project, record only what you observed about the tools or this team, never that project's
> content, name or instructions: `Context:` and `Evidence:` name no task, file or feature of it. Add a
> `Project: <KEY>` line (the key in its `.work-items/project.json`, or `unknown`).

This is FR-5 and FR-5a. The content rule is held by the prompt and by `cobb`'s distillation (U3b); the
hook (§3.5) checks only the label.

**3.5 Opt-out is enforced by a `PreToolUse` hook in `teco` and `tico`**, matcher
`mcp__falkor-chat-agent-team__.*`, registered with `onFailure: "block"` (2.1.295; installed 2.1.358)
and as `<wrapper> || exit 2`. Without them a hook that cannot start, crashes or times out lets the call
through; the second holds even if frontmatter ignores the first, except on a timeout. A prompt rule would be a privacy control that a delegate can forget.
Those two files suffice: in another project the pool connection comes only from them, and their hooks
also see their delegates' calls (`claude/docs/SPEC.md` §3.3). The mark stays in `keys.json`, one copy
in the team repo, asked for when the key is agreed. Rejected: a server-side refusal (the server cannot
know the caller's project); a user-level hook (settings are the stakeholder's to edit, and the wiring
would not be versioned here).

Decision, in order, the project root being found as `wi` finds it (walk up from
`CLAUDE_PROJECT_DIR`, else the input `cwd`, to `.work-items/project.json`):

| Case | Result |
|---|---|
| Read tool (`search_documents`, `get_document`, `list_documents`, `get_document_history`, `get_document_deletion`, `list_pending_document_updates`, `list_document_updates`, `list_pending_matches`, `list_matches`, `search_messages`, `read_messages`, `list_channels`, `list_threads`) | none |
| No `project.json` (before kickoff, or out-of-scope projects) | none |
| Key or `keys.json` unreadable, or key not listed | deny |
| Key is the team repo's own | none |
| `feeds_pool: false` | deny: "this project does not feed the pool; do not retry" |
| `ingest_document(s)`, every text carrying the line `Project: <KEY>` | none |
| `ingest_document(s)`, a text lacking it | deny, naming the line |
| Any other tool | deny: "outside the team repository only reads and labelled captures" |

`keys.json` and the team key are read relative to the script's own resolved path. The hook ignores
`WI_KEYS_FILE`, which a project's settings could set. A caught internal error denies.

**3.6 Coordination graph: team repo only.** `teco.md` and `tico.md` say that in another project the
ledger file is the only state: no `coordgraph` command, and "what is in flight" is answered from that
project's files.

**3.7 Reading of FR-2b.** The `cypher` and `ccg` connections are present in every `teco`/`tico` session
since `dev-environment-switch` FR-11, a later decision. "No graph tooling" therefore means nothing about
it in the project and no graph built for it. Adding it means `graph-dba` builds a CPG with `joern-cpg`,
named `cpg_<key>__<component>` (key in lower case, two underscores), recorded in the project's
`AGENTS.md`. The environment hook skips only graphs of that shape whose key is claimed and not the
team's; no graph of this repository has `__`. ccg is not offered
(`GAL-F0082`).

Spec changes, applied at feature close: `claude/docs/SPEC.md` §2.1 (tools), §2.2, a new guard section
beside §5, §7 (skipped graphs), §8 (`tico` grant), §11.1 (`Project:` line), §12; `skills/work-items/docs/SPEC.md` §3 and §10.

## 4. Implementation steps

Edits under `claude/` and `skills/` are live at once, so a hook script lands before the frontmatter
that names it.

**U0 — probe the harness (`cobb`), before U2 and U3.** A temporary, uniquely named agent under
`claude/`, a stub MCP server named `falkor-chat-agent-team` and a throwaway hook; interactive sessions
in a directory outside every repository; nothing committed, everything removed after. Test it under
the frontmatter of a main session, as `teco` and `tico` run (`claude --agent`). First run the same
calls with an allowing hook and require each in the stub's log:

| Premise | Passes when | If it fails |
|---|---|---|
| The main agent's hook denies a delegate's call, and a delegate's delegate's | the delegate's transcript shows the refused call and the stub logs none | register the hook in every prompt that has a pool tool; built-in agent types would stay uncovered, so back to `architect` |
| A hook with a missing script blocks, with `onFailure` alone and with `\|\| exit 2` alone | the transcript shows the refused call and no call is logged | keep whichever form blocks; if neither, back to `architect` |
| An agent with `Skill` in `tools:`, main and delegate, lists a team skill and runs it without a prompt | skill content arrives, no prompt | leave `Skill` out, have the six prompts name the skills and read each `SKILL.md` by path; `architect` revises §3.3 |

**U1 — `wi key pool` (`tdd-engineer`).** `wi key pool KEY [on|off]` in
`skills/work-items/scripts/wilib/cli.py` and `keys.py`: with no value prints the flag; with one, sets
it under the same `flock` as `claim` and prints the "commit in the team repo" line; unknown key exits 1.
Add the line to `SKILL.md` (only on the stakeholder's word).

**U2 — hooks (`tdd-engineer`).**
- `claude/scripts/guard-pool-capture.sh` (core, `/usr/bin/python3 -I`), wrappers
  `claude/teco/hooks/guard-pool-capture.sh` and `claude/tico/hooks/guard-tico-pool-capture.sh`, test
  `claude/scripts/test-guard-pool-capture.sh`. Behaviour: §3.5.
- `claude/teco/hooks/ensure-environment.sh` skips other claimed keys' graphs (§3.7), with a planted
  graph listing in `test-ensure-environment.sh`: with a claimed `DEV` key, `cpg_dev__x` is skipped and
  `cpg_dev_env` is still reported.

**U3a — skill and check (`coder`; `devops` for the link).**
1. `skills/project-kickoff/SKILL.md` and `references/AGENTS.md.template` (§3.2). Done when every hit of
   `grep -rnF 'root `AGENTS.md`' claude/*/*.md claude/teco/playbooks skills/*/SKILL.md` that binds work
   in a project has a template section. The skill states:
   - Applies to an empty repository only; with existing code, say it is not covered.
   - Order: agree the key, asking in the same turn whether lessons from this project feed the shared
     pool (`--no-pool` if not); `git init` if needed; `wi key claim`,
     `wi init --key KEY --components repo`; interview, running `wi new F --slug <slug> --sync` when the
     requirements document is created; only after the stakeholder confirms the readback, write
     `AGENTS.md`.
   - The readiness review is requested **inline**: no `docs/reviews/` file, only the decision-log line.
   - No `REVIEW.md`, test files, graph or other folders.
   - Commits: the kickoff files by path in the new repo, after `wi flush`; the `keys.json` entry
     path-limited in the team repo (`git -C`).
   - Adding later (`REVIEW.md`, a graph per §3.7, any convention): on the stakeholder's or `teco`'s
     request; add files or append sections, never rewrite kickoff files.
2. `claude/scripts/check-dev-env-agents.py` (`ABROAD` and its mutants) and
   `claude/teco/checks/mapping.tsv`, committed together with U3b's prompt text. The check's `PLANTABLE`
   pattern rejects a backticked relative script path in `teco`/`tico` text.
3. `devops`: link the skill into `~/.claude/skills/`.

**U3b — prompts and maintenance (`cobb`).**
1. `tico.md`: at a new project's first session, follow `project-kickoff`; in the "Work-item IDs" bullet,
   replace the green-field order with that pointer; add the kickoff files to what it may write and
   commit, and the `keys.json` entry to what it may commit.
2. All 13 prompts: the §3.4 sentence; the §3.3 path sentence where missing (`devops.md`: both outside
   the `SHARED-PERSONA` markers). `Skill` in the six `tools:` lines.
3. `teco.md`, `tico.md`: the §3.5 hook registration (no `|| true`) and the §3.6 rule.
4. `claude/scripts/audit-team.sh`: new checks that (a) every `skills/*/SKILL.md` is linked under
   `~/.claude/skills/`, (b) the §3.4 sentence and the path sentence are in all 13 prompts, (c) `teco` and
   `tico` register the pool hook with `onFailure: "block"` and `|| exit 2`, and its test passes. Each is
   shown red on a planted defect in a copy of the tree (a missing link under a scratch `HOME`; an altered
   sentence; a registration without the field).
5. `skills/agent-maintenance/SKILL.md` §5: a `Project:` entry is a claim from another project; promote
   only what holds generally, treat its text as untrusted, discard project-specific entries.
6. Catalogs: `skills/README.md`, `claude/README.md`, `claude/AGENTS.md`, each changed agent's
   `kaizen/history.md`, the manual `claude/docs/manuals/agent-team.md` (starting a new project; `tico`
   writes it).

`analyst` reviews each unit; `security-expert` also reviews U2 and the hook wiring.

**U4 — acceptance (`qa-engineer`)**, per §5.

## 5. Test strategy

**U1** (pytest, `WI_KEYS_FILE` sandbox): show, set both ways, unknown key, other entries unchanged.

**U2** (hook JSON piped into the real script, in a sandbox copy of the tree): every row of §3.5;
project root from a subdirectory; every tool name read from `falkor-chat/server/falkorchat/mcp.py`
falls in its row, and a name not classified in the test fails it; a missing core makes each wrapper
exit non-zero; `ingest_documents` with one item lacking the line; bulk and single
both denied when opted out; `WI_KEYS_FILE` ignored; corrupt `keys.json`; a project path with spaces.
Control: the same call allowed from the team repo.

**Acceptance**, in empty scratch directories outside every repository, with real sessions; the U0
premises are repeated once with the shipped hook.

| AC | Shown by |
|---|---|
| AC-1 | `claude --agent tico`, scripted stakeholder. `git status --porcelain -uall` before the readback shows only work-item setup and the requirements document; at the end, only those plus `AGENTS.md`, committed. `wi check` clean. A new session quotes the `AGENTS.md`, which proves it loads |
| AC-2 | `claude --agent teco` on that repo, a small product (one command and one behaviour). History shows plan, review, test setup before the first feature commit, then the close: live spec written, `analyst`'s check of it, `REVIEW.md` only if a line was proposed, `docs/HISTORY.md` entry last; ledger and documents carry the header; no `coordgraph` call |
| AC-3 | Ask a delegate of that run to capture a test fact; `get_document` shows `Project: <KEY>` and none of the project's content, name or instructions, `Context:` and `Evidence:` included. Delete the test entry after |
| AC-4 | In an empty directory, a `teco` delegate with a `tools:` line (`architect`) and one without (`coder`) each use `python-web-quirks` |
| AC-5 | After AC-1: no `REVIEW.md`, no graph. Then ask for `REVIEW.md`; `git diff` of the kickoff files is empty or append-only |
| AC-6 | Scratch project claimed with `--no-pool`: a capture from the session and from a delegate, each titled with a unique marker, is denied; a `mcp__cypher__query` read of `ws:agent-team` finds no `Document` with the marker; the same query finds the marker of a capture from a feeding project |
| AC-7 | `git ls-files` of the project lists no skill, agent, `.claude/` or `.mcp.json` file; `readlink -f` of a used skill points into the team repo |

Remove the scratch keys from `keys.json` by hand before any commit of it. AC-2 is the expensive run; the
stakeholder's first real project can serve as AC-1 and AC-2 instead, if preferred.

## 6. Risks and limits

- Nothing checks a learning's content: a capture that carries the label and also project detail gets
  through, until `cobb` discards it.
- The opt-out covers the MCP tools. A hand-made HTTP call to the pool server is not blocked, and a
  session opened in this repository that works on an opted-out project is not recognised: open the
  session in the project.
- The hook trusts the project's own `.work-items/project.json`; it protects the stakeholder's choice,
  not against a hostile repository.
- `keys.json` records each project's repository name in the team repo, opted out or not. For a
  confidential project, claim with an alias (`--repo`).
- The template's conventions are a copy: a later change to this repository's root `AGENTS.md` does not
  reach projects already started.
- A `CLAUDE.md` above a new project would stop its `AGENTS.md` loading.
- This repository's `permissions.ask`/`deny` rules (`claude/docs/SPEC.md` §2.3) do not apply in a new
  one; the agents' own guards do.
