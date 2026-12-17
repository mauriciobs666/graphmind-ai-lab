# How teco works

> **Status:** active · **Owner:** `tico` · **Tracks:** GAL-F0053

## Who this is for

You hand work to `teco`, the team's technical coordinator, and want to know what happens after you
press Enter: how it plans, who it asks, what it checks, when it stops to ask you, and what the
"playbook" messages in its session mean.

For the whole team and who does what, start with
[`agent-team.md`](./agent-team.md). This manual looks inside one member of it.

## Overview

Think of `teco` as a site foreman. It doesn't lay the bricks. It splits the job, hands each piece to
the right specialist, has someone else inspect the result, and only then signs it off.

```mermaid
flowchart LR
    you(["You"]) -->|"goal"| teco["teco<br/>plans, briefs,<br/>checks, commits"]
    teco -->|"a brief"| spec["a specialist<br/>does the work"]
    spec -->|"result"| teco
    teco -->|"please review"| rev["a different agent<br/>reviews it"]
    rev -->|"verdict"| teco
    teco -->|"report, or a question"| you
    teco <--> ledger[("ledger file<br/>the job's memory")]
```

The only specialist work it does itself is a truly trivial fix: one file, no design judgment,
obviously safe.

Start it with `claude --agent teco` and ask for an **outcome** ("deliver the feature in
`falkor-chat/docs/requirements/x.md`"), not a list of steps. It can also be called by another agent
as a delegate, which changes a few things. Those are flagged below.

## What teco keeps in its head

This is what changed in **GAL-F0053**. teco's instructions used to mix *rules* ("always re-check a
number") with *techniques* ("here is exactly how, and the trap to avoid"), and the deepest
techniques sat in a separate file that teco was supposed to remember to open. In practice it almost
never did.

Now they are split:

| Layer | What it holds | When teco sees it |
|---|---|---|
| **Its main instructions** (`claude/teco/teco.md`) | Every rule, in a few lines each | Always |
| **Seven playbooks** (`claude/teco/playbooks/`) | The technique behind a group of rules | When the situation arises |
| **The ledger** | The state of *this* job | Read and written as the job moves |

A useful comparison: a pilot knows the rules by heart, and pulls out the checklist for the landing
when landing. The new part is that for some situations **the checklist is now handed to teco
automatically**, at the very moment it is about to act.

### The seven playbooks

| Playbook | What it helps with | How it arrives |
|---|---|---|
| `integration-commit` | Committing safely while other sessions share the folder | Automatically, at `git commit` |
| `ledger` | Editing the job table without corrupting it | Automatically, at a write to a ledger file |
| `ccg-impact-brief` | Telling a specialist what else a code change may affect, or how fresh the code map is | Automatically, when briefing `architect` or an implementer |
| `mutation-testing` | Proving tests really test something | Automatically, when briefing an implementer on code |
| `delegate-recovery` | A silent, crashed or confused specialist | Automatically, at the first follow-up message to one |
| `integration-verification` | Traps when checking a specialist's claims | teco opens the file itself |
| `review-gates` | Repeat reviews, suggested fixes, audits | teco opens the file itself |

"Implementer" means `coder`, `tdd-engineer` or `frontend-engineer`.

"Automatically" covers only the action listed. `delegate-recovery` is pushed only when teco sends a
follow-up message. For a silent specialist, a crash notice or a missing file, teco has to open the
file itself. The same goes for the end-of-job part of `mutation-testing`.

`integration-verification` and `review-gates` have no single action a machine could watch for, so teco relies on its main
instructions to point there.

## How a playbook is delivered

A small script (a *hook*) watches teco's actions. The first time it sees a matching one, it
**blocks that single action once** and returns the playbook as the reason. teco reads it, adjusts,
and does the action again.

```mermaid
sequenceDiagram
    participant T as teco
    participant H as playbook hook
    participant R as your repository
    T->>H: git commit ...
    H-->>T: Denied. Here is the integration-commit playbook
    Note over T: reads it, runs the checks
    T->>H: git commit ... (again)
    H->>R: allowed through
```

So if you see this in a session, **nothing is wrong and you have nothing to approve**:

```
teco playbook integration-commit (delivered once):
# Integration commit
...
Run these checks, then reissue the commit in its path-limited form.
```

### Two kinds of delivery

**"Delivered once"** (commit, ledger, follow-up message): one block, then every later action of that
kind passes.

**"Held until the brief contains …"** (the two briefing playbooks): these check what teco is about
to send. A brief that already has what's needed goes straight through, with no block and no
playbook. The block limit is counted **per playbook for the whole session**, not per brief. After
three blocks, later briefs go through unchecked until the session is compacted or cleared.

| Playbook | The brief passes when it contains |
|---|---|
| `ccg-impact-brief` | an impact answer's `snapshotId`, or `ccg unavailable: <reason>`, or `CPG: <graph>, built <date>`, or `no CPG found` |
| `mutation-testing` | a mutation instruction (any wording containing "mutat"). Only checked when the brief is about changing code |

Those phrases are meant to record a fact teco actually obtained, not to be typed to get past the
check.

**Known gap:** the impact tool's plain-text answer prints `Snapshot <id>`, while the check looks for
`snapshotId`. So a correct brief that pastes the answer as it is can still be blocked. This needs a
fix in the hook.

```mermaid
flowchart TD
    A["teco is about to brief a specialist"] --> B{"Does a briefing<br/>playbook apply?"}
    B -->|no| S["sent"]
    B -->|yes| C{"Brief already<br/>has what's needed?"}
    C -->|yes| S
    C -->|no| D{"3 blocks already<br/>in this session?"}
    D -->|no| E["blocked, with the playbook<br/>as the reason"]
    E --> F["teco revises the brief"]
    F --> A
    D -->|yes| S
```

### It helps, it doesn't police

- **It can't trap teco.** The held kind blocks at most three times per session, then lets actions
  through.
  Several actions sent at the same instant share one delivery, with a short "sibling of a denied
  call" note on the others.
- **If the script breaks, work continues.** teco still has the rule in its main instructions and can
  open the file.
- **It checks no work.** It only hands over text. It can't tell whether a commit is correct.
- **Only teco gets it.** The specialists teco calls are never blocked by it.
- **It comes back after memory loss.** When a long session is compacted or cleared, the playbooks
  are delivered again. A teco that was itself delegated has no such signal, so it gets a playbook
  again after many matching actions (40 by default).

> **How proven is this?** As of 2026-12-17 the delivery hook and playbooks are built, reviewed and
> switched on, but **not yet verified in a live session**. Follow-up checks and catalog updates, the
> live verification and removal of the old techniques file are still open in
> `claude/docs/plans/teco-prompt-split-coordination.md`.

## A job from start to finish

```mermaid
flowchart LR
    S0["0 · Start up<br/>services, warnings"] --> S1["1 · Understand"]
    S1 --> S2["2 · Decompose"]
    S2 --> S3["3 · Brief and dispatch"]
    S3 --> S4["4 · Track"]
    S4 --> S5["5 · Verify and commit"]
    S5 --> S6["6 · Report"]
    S5 -->|"not good enough:<br/>back to the same agent"| S4
```

The examples below follow one imaginary request: *"Add an export button to the chat history."*

### 0 · Start-up

A second hook checks the environment as the session opens. If the graph database (FalkorDB) or the
team's learnings server is **down**, it starts it in the background. It also warns about code graphs
that are out of date.

It only ever **starts** things. It never stops, restarts or resets a service, because other
sessions may be using it. teco also runs the same script by hand once for every goal, which is the
only check a delegated teco gets. The script acts only inside this repository.

### 1 · Understand

teco doesn't see your earlier conversations, including your interview with `tico`. It works from
your request and the repository: the project notes, the requirements document, and **any ledger
already open for this job**. An existing ledger wins over everything else, so finished work isn't
redone.

If your request is too vague, it won't guess. It will suggest a `tico` interview. If the whole job
is documents only, it will suggest `tico` run it.

### 2 · Decompose

It cuts the goal into **units**. Each has an owner, inputs, a definition of "done" and a reviewer.
For the export button:

| Unit | Owner | Done when | Reviewed by |
|---|---|---|---|
| U1 design | `architect` | a plan exists | `analyst` |
| U2 build | `coder` | tests pass, affected docs updated | `analyst` |
| U3 try it for real | `qa-engineer` | the button works in the running app | — |

It also lists the documents the change will make stale, and writes them into "done".

Steps that depend on each other are kept small: more than about three steps or five files gets
split, so a crash costs one piece, not the whole run. Independent items go the other way and are
batched together, each saved as it finishes.

### The ledger

With **three or more units, any review, or any question for you**, teco writes a ledger at
`<component>/docs/plans/<slug>-coordination.md`:

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 | `architect` | `a1b2…` | accepted | `docs/plans/export.md` | `analyst` → approve | 180k / 15 |
| U2 | `coder` | `c3d4…` | paused | ⏸ "Export deleted messages too?" | — → — | — |

You can open it at any time to see where things stand. The **Agent id** lets teco return to the
same specialist, with everything it already knows.

```mermaid
stateDiagram-v2
    state "in-flight" as inflight
    [*] --> queued
    queued --> inflight: dispatched
    inflight --> paused: needs your decision
    paused --> inflight: you answer
    inflight --> delivered: result arrives
    delivered --> gated: reviewer gives a verdict
    gated --> inflight: needs changes
    gated --> accepted: approved
    inflight --> abandoned: no longer needed
```

### 3 · Brief and dispatch

Each specialist starts with a blank memory, so the brief has to stand on its own:

- the goal, the constraints, and where to write the result;
- the upstream document **by path**, never retold;
- numbers marked as estimates to be re-checked, and open questions asked as questions;
- "save your work to disk as you go", because long runs can be killed without warning;
- the **stop-and-ask rule**: handle routine choices yourself, but if a wrong guess would change the
  scope, do something hard to undo, or waste a lot of work, stop and return the question.

This is where the two briefing playbooks show up. For the export button, teco asks `coder` to break
the new code on purpose and confirm a test notices. It also adds one line about the existing code:

- where the impact tool (`ccg`) covers the system, its answer listing what the change may affect;
- otherwise, only how fresh the code map (CPG) is, which says nothing about impact.

Even an impact answer is never proof that nothing else is affected.

Independent units run **in parallel**. They run one after another if they share a file or a
database, or if one decides something the other has to write down. Purely mechanical chores can go
to a cheaper model.

### 4 · Track

Specialists run in the background and report when done. teco never guesses a pending result.

```mermaid
flowchart TD
    Q{"Something looks off"} --> A["Specialist is silent"]
    Q --> B["'Done', but reads like<br/>a progress note"]
    Q --> C["Crash, timeout<br/>or server error"]
    Q --> D["It asked a question"]
    A --> A1["check whether it is still writing<br/>before calling it failed"]
    B --> B1["ask the same agent<br/>what state it is really in"]
    C --> C1["resume the same agent;<br/>if that fails, brief a new one<br/>from what's on disk"]
    D --> D1["mark it paused and ask you"]
```

### 5 · Verify and commit

A specialist saying "done" is not enough. teco:

1. checks the result against "done" and against the review checklists (`REVIEW.md`);
2. **re-checks reported numbers** and opens every document said to be updated;
3. gets an **independent review**;
4. sends failures back to the **same** specialist (a very large, expensive one may be swapped for a
   fresh one on a small follow-up).

| What was made | Who reviews it |
|---|---|
| Plan or code | `analyst` |
| ML method | `data-scientist` |
| Behaviour | `qa-engineer` |
| User manual | `qa-engineer` for the steps, `analyst` for the facts |

Reading code is not running it. Anything that depends on how a live AI model words its answer needs
a real run before teco accepts it. A review is skipped only for trivial, low-risk work, and teco
says so.

**Commits** name exact files. Work touching code is committed one verified unit at a time. A
documents-only chain is committed once, at the end. Before each commit teco checks that the changes
in each file are really its own. If another session edited the same file, it may leave it
uncommitted and tell you.

### 6 · Report

You get what was delivered, who did it, **what was verified versus assumed**, and what's left over.

When a whole feature closes, teco also has the component's main reference documents updated and
checked against what shipped. At a milestone it marks finished documents `archived` and lists what
could be removed. Removing is your call.

## When teco stops to ask you

It keeps going by default. It stops when:

- the decision is really yours (scope, a product trade-off, anything irreversible);
- a specialist hits a blocker that changes direction;
- the request is ambiguous enough to change what gets built.

Run directly, it asks a multiple-choice question with its recommendation. As a delegate it can't ask
mid-run, so it returns a summary with the options. It also puts the same question to a suitable
specialist for an unbiased second view.

Only the paused unit waits. Everything unrelated carries on, and there is no deadline.

## What teco will never do

These are teco's rules. **Only the third is enforced by a script**; the others rest on teco following
its instructions.

- Push, rewrite history, stash, or revert your files.
- Stop, restart or reset a running service.
- Delegate without naming which specialist it wants (you'd be asked to approve that).
- Treat its own "go ahead" as your approval when the system asks for a human.
- Record a milestone or apply a milestone plan without your explicit yes.

Most writes inside the repository don't prompt you. Writes outside it or into `.git/` do, and so do
a few protected files (such as `docs/BACKLOG.md`) and destructive commands. So the "trivial fixes only" rule is teco's own discipline, not a fence. If you see it editing
code in several files itself, that's worth questioning.

## Common tasks

**See what's in flight.** Open the ledger, or run this from the repository root (after running
`coordination-graph/setup.sh` once):

```bash
coordination-graph/coordgraph.sh inflight --confirm coordination
```

Add `--waiting` for items waiting on you. If the output and the ledger disagree, the ledger file is
the truth.

**Resume after a crash or a new day.** Run `claude --agent teco` and say: *resume
`<component>/docs/plans/<slug>-coordination.md`*. Old agent ids don't survive a new session, so it
briefs fresh specialists from the files where needed.

**Answer a paused question.** Just answer. In the same session, teco resumes the same specialist;
in a new one, it briefs a fresh one from the files. If teco was called by another agent, your answer
goes to that caller, which passes it on.

**Change your mind mid-job.** Say so. A unit that no longer makes sense is marked `abandoned` and
its result discarded.

## FAQ / troubleshooting

**teco's commit or message was "denied". Did something fail?**
If the reason starts with `teco playbook`, no. It's a playbook delivery and teco reissues the
action. Any other denial is a real permission block.

**The same kind of action was blocked more than once.**
Possible for the two briefing playbooks, up to three times per session, if a brief lacks what's
needed (or hits the known `Snapshot` gap above). Actions sent together can also each show a short "sibling" denial.

**teco says it couldn't get an impact answer.**
It writes `ccg unavailable: <reason>` into the brief, falls back to a code-graph freshness line and
carries on.

**The learnings server started but its tools are missing.**
Run `/mcp` and reconnect `falkor-chat-agent-team`.

**There are uncommitted documents in `git status`.**
Usually a documents-only chain still waiting on a review. Check its ledger.
