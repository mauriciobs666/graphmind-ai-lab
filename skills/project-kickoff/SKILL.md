---
name: project-kickoff
description: >-
  Start a new project in an empty repository: agree the work-item key and whether its lessons
  feed the shared pool, set up the registry, interview for requirements, then write the minimal
  AGENTS.md from the template. Use at a new project's first session, and when the stakeholder or
  teco asks to add a REVIEW.md, a code graph or another convention to a project started this
  way. Not for a repository with existing code.
---

# project-kickoff: start a new project

Run every command from the new project's root unless it says otherwise. No commit made under this
skill, in either repository, carries a session link.
`wi` means `python3 <work-items skill dir>/scripts/wi.py`.

## Scope

An empty repository only: nothing in the directory beyond `.git/`, `.claude/`, a README, a licence
or a `.gitignore`. With existing code, tell the stakeholder that this is not covered and stop.

- A repository holding only this kickoff's own files is an interrupted kickoff: resume at the first
  step not done. With `.work-items/project.json` present, the key is already claimed: do not claim
  or initialise again, but make step 2's key-list commit if it is still missing.
- If a `CLAUDE.md` exists in this directory or any directory above it, tell the stakeholder:
  the project's `AGENTS.md` will not load while it is there.

## Sequence

Nothing is set up before step 1's key is agreed, and no `AGENTS.md` before step 5.

### 1. Agree the key and the pool, in one turn

An earlier session may have claimed a key and stopped before writing any file. So first ask the
project's name if you do not have it, and read the key list, `<work-items skill dir>/keys.json`, for
an entry whose `repo` is this directory's name or the project's name.

- No such entry: propose the key from `wi key suggest "<name>"`.
- An entry: propose its key and ask whether that claim is this project's. Run `suggest` only if the
  answer is no.

In the same turn ask the stakeholder:

- to agree the key or give another (2 to 6 capitals);
- whether an earlier session already claimed a key for this project that you did not find, and under
  which key or recorded name;
- whether lessons from this project feed the team's shared learnings pool. A lesson records only
  what was observed about the tools or the team, never the project's content, and carries the key.

The key list lives in the team repository and records `NAME` for each project: this directory's
name, or, for a confidential project, an alias to ask for.

Run no other `wi` command and write nothing until the stakeholder answers.

### 2. Set up

```bash
git init                                  # only if this directory is not yet a git repository
wi key claim KEY --repo NAME              # add --no-pool if lessons must not feed the pool
wi init --key KEY --components repo
```

If the stakeholder confirmed an earlier claim as this project's, do not claim: keep that key and
apply the pool answer to it. `wi key pool KEY` prints the current setting; if it differs from the
answer, or the command refuses the entry, run `wi key pool KEY on` (feeds) or `off` (does not).

If `claim` answers that the key is already claimed and the stakeholder has not confirmed that claim,
read its entry, ask them whether it is this project's, and go by the answer: keep it as above, or
agree another key.

Then commit the key list at once, path-limited, in the team repository:

```bash
git -C <work-items skill dir> diff HEAD -- keys.json  # must show your project's entry only
git -C <work-items skill dir> commit -m "work-items: key KEY" -- keys.json
```

An empty diff means there is nothing to commit. If it shows other changes, do not commit; tell the
stakeholder.

### 3. Interview

Interview for requirements and write `docs/requirements/<slug>.md`, header block under the H1:

```markdown
> **Status:** Interviewing · **Owner:** `tico` · **Tracks:** — · **Last updated:** YYYY-MM-DD
```

As soon as the document exists:

```bash
wi new F --slug <slug> --sync
```

It prints the feature ID and writes `Item:` into the header. Put the ID in `Tracks:`.

### 4. Readiness review and readback

Ask `analyst` for the readiness review **inline**: the brief says to return the verdict and findings
in its answer and to write no file. The project has no `AGENTS.md` yet, so paste the template's
"Growth stops" section into the brief and ask for that check. Record only the decision-log line:
`Consult: analyst on readiness review → <verdict> (FR/AC affected)`.

Then walk the stakeholder through the requirements and ask for explicit confirmation. Flip
`Status:` to `Ready for design` only with that confirmation and a latest verdict that is not
"needs changes". Without both, stop here: write no `AGENTS.md`, and commit what exists (step 6).

### 5. Write `AGENTS.md`

Read `references/AGENTS.md.template` (in this skill's directory) and `Write` it as `AGENTS.md` at the
project root, replacing every `{{…}}` from the interview. Leave the other sections as they are. `<component>`,
`<slug>` and the other angle-bracket names are part of the conventions, not blanks.

Create nothing else: no `CLAUDE.md`, `REVIEW.md`, test files, code graph, `BACKLOG.md`,
`HISTORY.md` or further folders.

### 6. Commit and hand off

```bash
wi flush
wi check                                  # must print nothing and exit 0
git add .gitattributes .work-items/.gitignore .work-items/project.json .work-items/baseline.txt \
  .work-items/registry.jsonl docs/requirements/<slug>.md AGENTS.md
git commit -m "Project kickoff: requirements and conventions" -- .gitattributes .work-items \
  docs/requirements/<slug>.md AGENTS.md
```

Leave `AGENTS.md` out of both commands if it was not written. A README, licence or `.gitignore` that
was already there stays as it was. Then tell the stakeholder the next step: `claude --agent teco` in
this repository, naming the requirements document.

## Adding later

Only on the stakeholder's or `teco`'s request. An addition is new files or sections appended to
`AGENTS.md`; it never rewrites or replaces what kickoff wrote. (Later updates of the run and test
commands are ordinary upkeep.) Commit what you added by explicit path.

- **`REVIEW.md`** (project root, or a component's folder): the project's standing review
  instructions. Create it with the headings `## What counts as serious`, `## Always check`,
  `## Do not report`, `## Evidence bar`, holding only the lines requested.
- **Code graph:** `graph-dba` builds a Code Property Graph with the `joern-cpg` skill, named
  `cpg_<key>__<component>` (the work-item key in lower case, two underscores; `repo` as the component
  without component folders). Append a `## Code graph` section to `AGENTS.md` naming the graph.
  `ccg` is not offered to a new project.
- **Any other convention:** append its section to `AGENTS.md`.
