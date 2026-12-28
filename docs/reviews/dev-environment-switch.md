# One command to start and stop the development environment: requirements review

> **Status:** archived · **Owner:** `analyst` · **Tracks:** GAL-F0080 · **Reviews:** `docs/requirements/dev-environment-switch.md`, `docs/plans/dev-environment-switch.md` · **Last updated:** 2026-12-24

## Pass 1 — 2026-12-24

### Scope and verdict

**Verdict: needs changes** (2 blockers, 7 majors, 6 minors). Not ready for "Ready for design".

Reviewed: the requirements document on disk (uncommitted, first version) against the start scripts, falkor-chat server and web code, `claude/teco/hooks/ensure-environment.sh`, `cpg/infra/`, `dashboard/`, `opencode/agents/tank/`, the backlogs and `docs/requirements/simple-hosted-key.md`. In `docs/plans/simple-hosted-key.md` only the broker entry point and its dependencies were read; that plan is not reviewed here. The stakeholder's settled decisions are not reopened.

Evidence: static reading plus read-only probes of the running services. Nothing was started, stopped or changed, no paid call was made and no suite was run. Findings are verified unless marked *inferred*. Root `REVIEW.md` and `falkor-chat/REVIEW.md` applied; `cpg/`, `dashboard/` and `claude/` have none.

CPG: considered, not relevant — `cpg_falkorchat` is loaded, but the questions concern scripts, services and process lifecycle, answered by direct reading.

**Growth-stops check: pass.** This is a first version, so there is no rework growth. The decision log holds one question and one answer per entry, and no entry silently overturns another.

### Blockers

**B1. "Without losing stored data" leaves out three outcomes a safe stop must define (FR-2, AC-2).**
- **Failed save.** `falkordb-dev` has no append-only log and saves only at intervals (21 unsaved changes when probed). `falkor-chat/README.md` requires `SAVE` to print OK before the stop. The document does not say what happens when it fails.
- **Work in progress.** Embedding, extraction and mention replies requested over MCP run on threads that die with the server, without a log line (`falkor-chat/server/falkorchat/mcp.py`, `_default_schedule`; `falkor-chat/docs/SERVER.md:709`). The document text survives but stays `processing` and only partly searchable. A workflow run cut off while `running` is never resumed: resume and the sweep accept only `waiting` runs. AC-2 would pass in both cases.
- **ccg's graph.** It is data written since the start, and every stop destroys it, so AC-2 is false as written. A rebuild took about 36 minutes when last measured (`docs/manuals/ccg-getting-started.md`).

The stop also needs a time limit. The start scripts set no uvicorn shutdown timeout, uvicorn then waits for open connections without limit, and agent sessions hold one open. *Inferred* from uvicorn's `Server.shutdown`; not run.

Suggested FR-2:
> One command stops the services listed in FR-1. It stops accepting new work, gives work in progress a limited time to finish, and lists what did not finish (documents still processing, workflow runs still running). It saves the main database and confirms the save before stopping it. If the save fails, the database keeps running and the command reports failure. It says what it stopped, what it left running and why. ccg's graph is not kept: every stop loses it, and the command says so.

Suggested AC-2:
> Given documents, messages and workflow records written since the start, when the owner stops and later starts, then every graph in the main database holds what it held before the stop. Given a save made to fail, then the database is still running and the command reports failure. Given a document still being processed after the time limit, then it is listed.

**B2. FR-9 cannot be satisfied as worded: "still using" is not detectable, and an agent that runs the stop always triggers it (FR-9, FR-10, AC-9).**
- **Detectable:** open Claude Code sessions whose working directory is in this repository (both current ones were found this way), a running ccg refresh (it holds a lock), and unfinished documents and workflow runs.
- **Not reliable:** `cypher` containers, because the dashboard's own health check starts one too. Connections, because containers reach the database through one shared bridge address, and only one of the two open sessions had a connection to the agents' server.
- **Not detectable:** whether an open session is idle or working, or which delegated agents run inside it.
- An agent asked to run the stop is itself an open session, and it cannot answer an interactive question.

Suggested FR-9:
> Before stopping anything, the command lists the agent sessions open in this repository, idle ones included, and the work in progress it can see (a ccg rebuild, documents being processed, running workflows, and another server of this repository, such as the storefront demo, using the main database). If there is any, it asks for confirmation. The session running the command is marked as its own and does not by itself cause the question. Without a terminal to answer from, the command stops nothing, prints the list and exits with an error; an agent then shows the list to the owner and uses the skip option only after the owner agrees. The document states that agents in other tools may not be seen.

Add to AC-9: run without a terminal and without the option, it stops nothing; with only the caller's session open, it does not ask.

### Majors

**M1. "Already running" is not defined, and today's scripts accept any database on the port (FR-1, FR-3, AC-7).** `start_server.sh` and `start_agent_team.sh` treat whatever answers `PONG` on 6379 as this database, then create schema and seed records in it. On a machine shared with other projects that can write into another project's store. Port 8000 is also the default of `start_demo.sh`, so a storefront there could be reported as the main server. Add to FR-1:
> A service counts as running only when it is identified as this repository's and answers. If something else holds its port, the command writes nothing to it, leaves it alone and reports the service as not started, naming the port.

Add an AC with a foreign database on 6379 and a foreign server on 8000. In AC-3, use look-alikes: a container of the same FalkorDB image under another name, and a `uvicorn` process from another directory. Ownership is decidable: `ccg-falkordb` carries a label, `falkordb-dev` can be recognised by name plus its data volume, and the host processes by their path.

**M2. FR-4 is not true of two existing start paths (FR-2, FR-4).**
- `falkor-chat/compose.yaml` sets `restart: unless-stopped` on both services, so a stack left running (`tank` starts this one) returns after a reboot.
- `dashboard/README.md` tells the owner to install `dashboard/deploy/dashboard.service`, which starts at boot or login and restarts the dashboard five seconds after it is killed. It would defeat FR-2 as well.

Neither is active now (no unit installed, no compose container, both databases with restart policy `no`). Say that this command replaces the unit as the way to run the dashboard, and that the compose stack must not return after a reboot either, or is a named exception.

**M3. The `teco` hook does not match FR-6, and `tico`'s instructions contradict it (FR-4, FR-6, AC-5).** `ensure-environment.sh` starts two of the six services whenever a `teco` session opens, resumes, clears or forks here, needed or not. FR-6 says "when their work needs it". After a deliberate stop, opening `teco` just to read something brings back the database and a server. The hook must not simply be widened to all six: it is limited to 30 seconds, and it would start the paid-capable main server and the network-visible dashboard on every opening. `tico` has no hook, and `claude/tico/tico.md` says it never brings an environment up unannounced and sends the work to `devops`. `teco.md` tells `teco` to use only the hook script. Add to FR-6, depending on Q1:
> Opening a session does not by itself start the environment; `teco` and `tico` use the start command when their work needs a service. The existing hook then only reports what is down.

**M4. FR-5 is feasible, but it has visible effects the document omits.** The answers to the questions in the brief:
- **What a mention needs: confirmed, with one addition.** The user, the agent and `triage`, both published and copied into the workspace. Channel membership is not needed. The server creates the user itself. A reply also needs a reachable model.
- **The split: feasible.** `seed_workflows.sh` loops over two independent definitions and `seed_demo.sh` has separate steps. `start_demo.sh` does not call `seed_workflows.sh`, so it is unaffected as long as `seed_demo.sh` keeps its behaviour. Overlap: falkor-chat K-029 moves the `triage` definition.
- **The removed channel returning: confirmed.** `seed_demo.sh` uses `MERGE` with fixed ids. There is no delete function for channels, so "removed" means by a direct database command.
- **What depends on it:** (1) the web UI's badge and `GET /workspaces/{ws}/readiness` require `access-request`, so a new workspace shows **"Not ready"** permanently, and `verify_workflows.sh` fails; (2) `mcp-monitor/scripts/demo_falkor_chat.sh` and the Kiro demo agent use the fixed thread `demo-welcome`; (3) `falkor-chat/README.md` quick start and `falkor-chat/docs/manuals/workflows.md`. No automated test was found that needs the everyday start to load either; the start-script tests replace the seed scripts with stubs.

Add to FR-5: "Sample data already loaded stays until the owner removes it. The web UI and the readiness check do not report a workspace as not ready because sample data is absent. Documents and demos that rely on the demo thread say to run the sample data command first." Add an AC for the badge on an empty workspace.

**M5. Starting everything makes paid calls possible, and the document does not say so (FR-1).** On this machine `~/.config/graphmind-ai-lab/models.json` sets Haiku as the default for agent, step, guard and **extraction**, with a key configured. Both falkor-chat servers use it.
- **Document ingestion is the live path:** every document an agent saves to the agents' server is configured to call Haiku.
- **A mention on the main server** does the same, and its MCP endpoint needs no login.
- **The workflow sweep is a small risk today.** It resumes only waiting runs whose step declares a time limit. No shipped definition does, and `ws:acme` holds one finished run. An owner-made timed workflow could be resumed with a paid call after a start.

This conflicts in spirit with the stakeholder's rule that agents spend only through ccg (`docs/requirements/simple-hosted-key.md` FR-14, which leaves falkor-chat out of scope). See Q2. Whatever the answer, add: "Starting makes no paid call by itself. The report names each server's configured models that are paid. Overdue timed workflows resume after a start."

**M6. FR-7's zero touch hides one dependency and two steps (FR-1, FR-7, FR-8, AC-6).**
- **Broker.** This feature needs only `cpg/infra/ccg-broker.sh`, unit U8 of `docs/plans/simple-hosted-key.md`; that script does not exist yet and its unit follows others there. The other five services can ship first. Say so: "Until that entry point exists, the broker is reported as not available yet; AC-6 and the broker part of AC-1 close when it lands."
- **ccg's database users.** They vanish at every stop, and `ccg-falkordb.sh up` does not recreate them; `cpg/README.md` lists that as a separate administrator step. Without them ccg cannot read the graph, even to report it empty. Add: "ccg's database is ready only when ccg can read it; the command recreates its access after a stop."
- **Open sessions.** After a stop and start, a session may need the owner's `/mcp` reconnect for the agents' server (cobb K-055). Exempt it: "a session that was already open may need a reconnect; the command says so."

**M7. Several requirements have no check that can fail.**
- **AC-1** passes if all six services fail with a reason. Use: "with the one-time setup done and nothing else on the ports, all six are ready and each address answers; with one made to fail, it is reported with its reason, the others that do not need it still start, and the command exits with an error." Mark the reboot part as an owner check.
- **FR-4** is only cited. Add: "after a reboot and before the command runs, none of the six is running."
- **FR-1 and FR-2 reporting** (address, reason, what was stopped or left) has no AC.
- **AC-10** is not enough on its own. "Still running" after one agent finishes shows little, and it covers only `teco` and `tico`, while `devops` is the agent `tico.md` sends environment cleanup to. As accepted policy it is workable if the document says so: "This rule is held by instructions, not enforced." Put the rule where every agent here reads it, name `devops`, and rely on the testable half from B2: without a terminal, nothing stops unless the skip option is given. A stronger, optional choice for design is a permission prompt for the stop command in `.claude/settings.json`, as already used for `GRAPH.DELETE`; not tested here.

### Minors

- **m1. The list of what is not stopped is missing.** Name the storefront demo, the compose stack, temporary test containers, `cypher` containers (they belong to sessions) and the local model server. If a listed server still uses the main database, FR-9 reports it.
- **m2. `tank`.** Its `falkor-chat` environment uses the same ports and the same data volume as `falkordb-dev`, and two engines on one volume corrupt it (`compose.yaml` header). State that the two are alternatives, that start refuses while the compose stack runs, and that `tank` keeps its own stop. `tank` is not superseded.
- **m3. Dashboard exposure.** State that starting the environment, by an agent too, opens the dashboard to the local network with no login, as already accepted in `docs/requirements/dashboard.md` FR-9.
- **m4. Auto-reload.** `start_server.sh` restarts the server whenever a file under `falkor-chat/` changes, killing work in progress. While agents edit there, this matters. Add: "started by this command, a service does not restart because a file changed."
- **m5. Two starts at once.** The owner and an agent may both start. Extend AC-7 with two simultaneous starts giving one copy of each service. A stop during a start needs a stated result too.
- **m6. Documents to align at delivery.** cobb K-055 (b) is overtaken by FR-6; (a) remains. Also `claude/docs/SPEC.md` (hook section), `teco.md`, `tico.md`, `devops.md`, the `dashboard/README.md` service section, and the `falkor-chat/README.md` start and stop sections. falkor-chat GAL-I02-K0006 (a failed database start reported only as a 30-second timeout) affects FR-1's "why it is not". Add `Reviews:` to the header.

### What is solid

The intent, the scope limits and the two user stories are clear. FR-8 is right to keep a rebuild on request, given its cost. "A stop does not block a later start" is simple and testable. The separation of sample data from what the server needs is correct in the code. Both databases can be stopped and started without touching the data volume.

### Questions only the stakeholder can answer

- **Q1.** Opening a `teco` session here currently starts the main database and the agents' server at once, even right after you stopped everything. Keep that, or start only when the work needs it? Recommended: only when needed.
- **Q2.** On this machine, documents agents save to the shared knowledge base, and mentions in falkor-chat, are set to use paid Haiku calls outside ccg. Is that acceptable, or should the environment start those servers on local models? Recommended: local models, unless you chose Haiku there on purpose.
- **Q3.** If work is still unfinished when the stop's waiting time ends, should it stop anyway and list what was cut off, or keep running and ask? Recommended: ask, and stop anyway when the skip option is used.
- **Q4.** The local model server is not one of the six services, though it probably uses the most memory and graphics capacity. Leave it alone and say so in the report, or stop it too? Recommended: leave it, since other projects may use it.

## Pass 2 — 2026-12-24

**Verdict: approve with suggestions** (0 blockers, 2 majors, 7 minors). Both blockers are fixed. Fold in M8 and M9 before "Ready for design"; each is a wording change. Evidence: static reading, read-only probes and the recorded hook tests in `skills/agent-standards/claude-code.md`; nothing was started or stopped.

CPG: considered, not relevant — a requirements document about scripts and session hooks.

**Growth-stops check: pass, with m13.** The text grew from 1,228 to 1,857 words. The growth is new scope (session opening, foreign ports, what a stop leaves alone) or behaviour that Pass 1 found missing. No finding is re-argued in the document.

### Earlier findings

- **B1** fixed: FR-2 and AC-2 cover the failed save, the time limit, unfinished work and ccg's lost graph.
- **B2** fixed: FR-9 lists what can be seen, marks the caller's session and stops nothing without a terminal. One check is missing (m10).
- **M1** fixed: FR-1 and AC-3 cover a foreign service on a port. The compose stack is left ambiguous (m9).
- **M2** fixed: FR-4 names both start paths.
- **M3** superseded by the stakeholder's answer; the new FR-6 is reviewed in M8 and M9.
- **M4** fixed in FR-5; no check for the "Not ready" badge (m10).
- **M5** fixed by "Accepted effects"; its source is weak (m12).
- **M6** partly fixed: broker dependency and reconnect are stated; ccg's access is not (m8).
- **M7** partly fixed: AC-1, AC-2, AC-9 and AC-10 can now fail; gaps in m10.
- **m1, m3, m4** fixed. **m2** partly (m9). **m5** partly: two starts are covered, a start during a stop is not (M8). **m6** `Reviews:` is still missing from the header; the document alignments are left for delivery, which is fine.

### Stakeholder answers

- Q1, start on opening or when needed? → On opening (FR-6).
- Q2, paid Haiku in falkor-chat? → Accepted, per the coordinator (Accepted effects; see m12).
- Q3, unfinished work at a stop? → Ask, and stop anyway with the skip option (FR-2).
- Q4, the local model server? → Left alone and listed (FR-3, Out of scope).

### New findings

**M8 (major). "Opening" is undefined, so clearing a session could undo a deliberate stop (FR-4, FR-6, FR-9, AC-5).** `teco`'s hook runs on `startup`, `resume`, `clear` and `fork`. The session that ran the stop normally stays open. If "opening" keeps today's four triggers, clearing that conversation brings all six services back while the owner uses the machine for something else. Clearing or forking continues in a session that is already open; starting or resuming one is the owner coming back to work. The hook can tell these apart, because its matcher is that value. A start that arrives while a stop is still running has no stated result either. Add to FR-6:
> Opening means starting a new session or resuming a closed one. Clearing, compacting or forking a session that is already open starts nothing, so the session that ran the stop does not bring the environment back by itself. A start and a stop never overlap: the later one waits for the earlier to finish and says so.

Add to AC-5: "Given the session that ran the stop is still open, when it is cleared, nothing starts. Given a session opened while a stop is running, the stop completes first and then the environment comes up."

**M9 (major). AC-5's "with no further step" cannot be promised, and a failed start could go unnoticed (FR-6, FR-7, AC-5).** Opening is feasible as the trigger for both agents: a hook in an agent's own frontmatter fires for a main session, `tico` can have one like `teco`'s, and the 30-second limit does not matter if the start is detached, as it is today. Two limits remain:
- Claude Code tries the agents' server for about 7 seconds and then gives up until the owner reconnects by hand. A cold start of six services can miss that. The open `tico` session shows it: it started 13 minutes before the server and had no connection to it when probed in Pass 1.
- When the session opens, the hook can only say the start has begun, not that a service failed later.

Suggested AC-5 text: "…then the environment comes up and the owner is told, with no further step except the reconnect of FR-7." Add to FR-6:
> What the agents need to connect to comes up first. A service that fails to start is reported in the session, not only in a log.

A delegated `teco` has no session opening; "may also start it later" covers it.

**m7. "Accepted effects" describes a running environment, but not that opening a session now causes it.** Suggested replacement:
> **Accepted effects.** Opening a `teco` or `tico` session is enough to cause all of this, also after a deliberate stop, and the environment stays up when the session closes. On this machine falkor-chat uses paid Haiku for mentions and for documents agents save, ccg may use it for questions, and a running server may resume an overdue workflow, so having the environment up can cost money. It uses memory the other projects may want. The dashboard is visible, with no login, on whatever network the machine is connected to. After every stop or reboot ccg has no graph and cannot answer until a rebuild is requested.

Memory today: the machine has 7.2 GB; the main database uses about 250 MB, the agents' server about 90 MB and the empty ccg store about 10 MB. The other three were not running, so not measured. A ccg rebuild needs about 1.8 GB more (`docs/manuals/ccg-getting-started.md`).

**m8. ccg's database can look ready while unusable (FR-1, FR-7).** Its users vanish at every stop and `ccg-falkordb.sh up` does not recreate them. Add to FR-7: "ccg's database counts as ready only when ccg can read it."

**m9. The compose stack is "of this repository", so FR-1 could accept it as running.** It uses the same port and data volume. Add to FR-1: "The `tank` agent's stack counts as something else holding the port." In FR-3 add: "Another server of this repository that uses the main database stops working when that database stops; the list says so."

**m10. Checks still missing.**
- AC-1: if the main database fails, the falkor-chat servers cannot be ready. Write "the others that do not depend on it are ready".
- AC-3: use look-alikes, a container of the same database image and a server process from another directory; and check that a running storefront demo is listed and left running.
- AC-4: on an empty workspace the web UI does not show "Not ready" because sample data is missing.
- AC-7: changing a file under `falkor-chat/` restarts nothing.
- AC-9: with only the caller's session open and no work in progress, the command does not ask.

**m11. The five-services-first delivery conflicts with "all six" in AC-1 and with AC-6.** Add to FR-7: "Until then the broker is reported as not available, and AC-6 and the broker part of AC-1 stay open."

**m12. The source cited for paid Haiku does not cover falkor-chat.** "Which hosted model?" belongs to `docs/requirements/simple-hosted-key.md`, whose Out of scope excludes falkor-chat and whose FR-14 says agents cause hosted spending only by asking ccg. Once this document accepts the falkor-chat spending, the two contradict each other. Record the acceptance as its own question and answer here, and limit FR-14's sentence to that mode.

**m13. Stale text and log form.**
- Intent and user stories still speak of one command only; add opening a session.
- The last log entry narrows two earlier ones without naming them: "only when required" and "nothing automatic after a reboot". Root `AGENTS.md` requires a reversing entry to name what it overturns.
- The unfinished-work and Haiku answers sit inside the "Consult" entry, and the model-server answer has none. Give each its own entry.
- Add `Reviews: docs/reviews/dev-environment-switch.md` to the header.

FR-10 raises no conflict: opening a session only starts things.

### Questions only the stakeholder can answer

- **Q5.** Confirm the reading: opening `teco` **or** `tico` brings up **all six** services, the main falkor-chat server and the network-visible dashboard included, even after you stopped everything. Recommended: yes, with clearing a session not counting as opening.
- **Q6.** Confirm that documents agents save and mentions in falkor-chat may use paid Haiku, although you said agents spend only through ccg.
- **Q7.** After each stop or reboot ccg stays empty until someone asks for a rebuild of about 36 minutes. You said the agents are of little use without the environment: keep the rebuild on request, or have the agent offer it when a session opens? Recommended: offer it, never start it unasked.

## Pass 3 — 2026-12-24: the implementation plan

### Scope and verdict

**Verdict: needs changes** (1 blocker, 6 majors, 11 minors). The design is sound and does not need rework; every finding is a local change to the text. B3 comes first, because U0 is the first unit.

This pass reviews `docs/plans/dev-environment-switch.md` (first version, uncommitted) against the requirements, `docs/plans/simple-hosted-key.md` and the code. It also covers the FR-6, FR-8, FR-9 and FR-11 text that changed after Pass 2. `devops` reviews service identification, saving and stopping in parallel, so depth there is left to it. The requirements gained one decision during this pass (remove the dashboard unit); it is taken into account.

Evidence: static reading, the raw Claude Code documentation fetched today, the installed `claude` 2.1.358, and read-only probes. No service was changed, no suite was run, no Claude session or paid call was made. Findings are verified by reading or probe unless marked *inferred*. Root and `falkor-chat/` `REVIEW.md` applied.

CPG: considered, not relevant — `cpg_falkorchat` is loaded, but the change is scripts, hooks and process control; the few falkor-chat functions were read directly.

**Growth-stops check: pass.** The plan is a first version stating the current design only. The requirements grew by new scope (any project, the offer, connections), and the entries log it as one question, one answer. One stale item: the dashboard question in the plan's §3.9, §6 and U7 is now answered and must be folded in and removed.

### Earlier findings and answers

- **M8, M9, m7 to m13** fixed in the requirements. **m6** documents to align: covered by the plan's U6, U7 and close list, with the gaps in m17 and m21.
- Q5, all six services on opening? → Yes, in any project. Q6, paid Haiku in falkor-chat? → Accepted. Q7, rebuild? → Offered, never started unasked. Dashboard unit? → Removed.

### Blocker

**B3. U0 cannot give the answers the plan depends on (§2, §3.4, §3.7, U0).**
- **Wrong conditions.** It describes a temporary agent *in a scratch project*. Production uses an agent in `~/.claude/agents/`. The documentation treats the two differently: an inline server or hook in a project's `.claude/agents/` waits for folder trust, a user-level one does not. A project-level probe tests another path.
- **Session type not stated.** With `-p`, a background hook still running at the end is killed, and there is no idle session to wake. The wake-up must be probed in an interactive session.
- **A premise is missing.** §2 and §6 call it documented that delegates of the *main* session get its inline servers. The documentation says that delegates inherit the MCP tools "available in the main conversation", and that an inline definition is "scoped to this subagent only". It never says what a delegate of a main agent with inline servers gets. AC-11 rests on this and is first tested in U9, after everything is built.
- **A premise has no fallback.** "Permission prompts in other projects" is on the list, but no branch is given. `mcp__cypher__query` and `Bash` are allowed only in this repository's `.claude/settings.json`. The obvious remedy, a user-level allow rule, becomes an owner step once the guard of `docs/plans/simple-hosted-key.md` §3.2 is installed, because agents may then not edit `~/.claude/settings.json`. That would break "Setup: none".
- **A premise is used but not listed.** "Calling one of its tools by name connected again" contradicts the documentation (Reconnect from `/mcp`) and `skills/agent-standards/claude-code.md`. U6 rewrites `teco`'s instructions on it.

Suggested U0: a uniquely named temporary agent under `claude/`, started from a scratch folder, interactively, with stub servers, removed afterwards. One table row per premise, with its pass sign, its fail sign and the branch taken:

| Premise | If it fails |
|---|---|
| exit 2 wakes an idle interactive session | §3.4's fallback |
| `additionalContext` arrives on the next turn | same |
| same server name in both files: one connection | back to `architect` |
| delegate of a main `teco` in another project calls the inline server, with a `tools:` list and without one | back to `architect` before U6; user-scope servers are the known alternative |
| delegate of a delegated `teco` | the FR-11 limit |
| no permission prompt for the MCP tools and for `dev-env start`, main and delegate | an allow decision from a hook in the two agents' own frontmatter (*not verified, probe it too*); failing that, one owner step, named in §6 |
| a failed server reconnects when its tool is called | the instructions name `/mcp` only |

### Majors

**M10. A new workspace on this machine would still show "Not ready" (§3.8, AC-4).** The plan ignores `access-request` when "absent" but reports it when "present but out of step". Definitions are published in the shared `reference` graph and copied into each workspace. `reference` here already holds `access-request@v1`, so in a workspace that never loaded the sample it is published but not copied. The running agents' server shows exactly that state today (`GET /workspaces/agent-team/readiness`: `defPresent` true, `snapshotPresent` false, a problem listed). AC-4's test on an empty store would pass and miss it. Define "sample not loaded" as **no copy in this workspace**, whatever `reference` holds. Compare only when a copy exists. Add the test: load the sample in workspace A, then check that B is ready.

**M11. The FR-2 limit on untracked replies is avoidable; do not relax the requirement for it (§3.5, §6).** A reply started through MCP is a background thread. Step 4 waits only for documents and runs, so it would not wait for that reply, and up to 5 s at shutdown is short for a model call. U2 already keeps those threads in a set. Let each server report how many are unfinished, plus the write requests still in progress (REST background work runs inside its request), for example as `pendingJobs` on `/health`, which stays readable while draining. Step 2 lists the number and step 4 waits for it. The assertion that catches a wrong version: a reply held open makes the count 1, the stop lists it, and without a terminal nothing is stopped.

**M12. The test sandbox can start the live database (§5).** `start_server.sh` and `start_agent_team.sh` start `start_falkordb.sh -d` whenever the database does not answer. Its defaults are the live name `falkordb-dev` and the live volume `falkordb-data`. AC-1's own mutant ("a dependent is started without the database") does exactly this. Checking the harness's `Config` does not help, because the launch environment comes from an allowlist without `FALKORDB_CONTAINER_NAME`, `FALKORDB_VOLUME` or `FALKORDB_WEB_PORT`. Two changes: `dev-env` passes those three to every falkor-chat launch from its `Config`, and tests with a dead database run with Docker unreachable (`falkor-chat/REVIEW.md`; model: case 1 of `falkor-chat/scripts/test_machine_model_overlay.sh`).

**M13. AC-6's test cannot be written as described (U8, §5).** The broker finds its private directory from the password database, never from `HOME`, and its script accepts no other location (`docs/plans/simple-hosted-key.md` §3.1, §3.6). A temporary home therefore does not redirect it: the test would use the real key folder and the real broker, and the guard refuses an agent that writes there. Split it. `dev-env` is tested against a stub `ccg-broker.sh` that prints a planted marker, to prove what `dev-env` prints and logs. The real entry point with a fake key is covered by the other plan's launcher (its AC-6). Name the mutant too; that cell is empty for AC-6 and AC-8.

**M14. Building and accepting this would disturb the live machine, and the plan does not say so (§4, §5).** U9's "one real session in each agent" starts the whole live environment, and proving a stop there cuts off everyone. `teco` is working under a rule that the running databases and server stay untouched (`docs/plans/simple-hosted-key-coordination.md`, *Standing limits*). Once U6 lands, *any* opening of `teco` or `tico` starts all services. State which U9 steps are live, that they need the owner's word at that moment, and that U6 and U9 wait until the other plan has no unit in flight. Also, a server started before U2 ignores `drain`: the one now on port 8200 is such a server, and `start` would report it as "already running". `status` and `stop` must say "started without drain support", or the switch-over must include one approved restart.

**M15. The start hides that knowledge-base search may not work (FR-7, FR-11, AC-11).** Search and saved documents use an embedding model from the local model server, on this machine too (`~/.config/graphmind-ai-lab/models.json`). `dev-env` rightly does not manage that server, but as designed it would report "ready" while AC-11's search fails. Add a note to `start` and `status`, "local model server: answering / not answering, so knowledge-base search will not work", and make it a precondition of AC-11's test.

### Minors

- **m14. The rebuild left running.** The limit is acceptable, but a rebuild inside a session can keep about 1.8 GB after a stop made to free the machine (*how soon it fails is inferred, not measured*). The stop report should name that session and say that closing it ends the rebuild.
- **m15. New questions during a stop.** `drain` covers falkor-chat only; ccg still accepts questions and a new rebuild until its own stop. Say so in §3.5, or stop the broker before the wait.
- **m16. `/resume` and forks.** Choosing another conversation with `/resume` inside the session that ran the stop starts everything again. `claude --resume <id> --fork-session`, which does open a closed session, starts nothing. Both follow from the matcher; list them as limits in §6.
- **m17. The renamed hook loses rules.** `claude/teco/checks/mapping.tsv` maps 27 rows to text inside `ensure-environment.sh`. Most belong to the launches being removed: retry once after PONG, never restart a shared service, `docker start` is not a recovery path, destructive steps go to `devops`. Name where each rule lives afterwards. Not renaming the script is cheaper; the name is the only thing wrong with it.
- **m18. The report may not reach the owner.** A background hook's messages go to the agent only and are never shown to the user. The notice should therefore be shown directly (`systemMessage`), as today. An identical background message is dropped on a later resume unless other hook text came between, so put the time in it.
- **m19. Paths through the link.** `cd "$HOME/.claude/agents/../cpg"` works in `bash` but fails in `sh` and in `bash --posix` (run). The hooks, the server definitions and their tests must use `bash` or resolve the path first. Instructions to agents should give the resolved path, because file tools shorten `..` textually (*inferred*).
- **m20. Project check in ccg.** Say what happens when `CLAUDE_PROJECT_DIR` is not set (other clients, tests): today's behaviour. Say that `refresh`, `preview` and `raw_query` are covered too; a rebuild started from another project is the costliest mistake.
- **m21. What a new component needs.** Beyond the root `AGENTS.md` rows (Structure *and* the entry-doc table): `dev-env/CLAUDE.md` with `@AGENTS.md`, `dev-env/docs/HISTORY.md` for the delivery entry (root `docs/HISTORY.md` belongs to `cpg/`), `dev-env` in `.work-items/project.json`, and a regenerated `cpg/tests/golden/system-units.json`, whose test compares it with the units found in the repository. Assign each to U4.
- **m22. Sample-data list.** Missing: `salesperson/README.md` (says `start_server.sh` loads both workflows), the prompt in `kiro/.kiro/agents/falkor-chat-demo.json` (fixed thread; at least a note in its README), `falkor-chat/docs/SERVER.md` §1 for the changed readiness response, and the existing readiness tests in `test_services.py` and `test_api.py`, which expect both workflows. The panel text in `falkor-chat/web/app.js` would also claim that "all expected definitions" are published.
- **m23. Checks still missing.** The sweep pausing during a drain; the 10-minute lock limit and its exit code; `stop --yes` from an agent, which can outlast the shell tool's default 2 minutes (tell the agents to run it in the background or raise the limit); the list of what `stop` leaves running, of which only the storefront demo is tested.
- **m24. Requirement text that lags.** AC-1 still says a session "opened here"; it should say "in any project". Intent says "when working here". The plan has no `Reviews:` field.

### The three reported limits

| Limit | Judgement | Wording for the requirement |
|---|---|---|
| Rebuild inside a session | Accept. FR-9 asks only that it is listed, which holds | FR-2, add: "A ccg rebuild is not waited for: it is listed and is lost with the graph. One started inside an agent session cannot be ended by the command, which names the session." |
| Untracked replies | Do not accept; fix it (M11) | none |
| Delegates of a delegated `teco` | Accept, if U0 confirms it. In this repository they are covered by `.mcp.json` | FR-11, add: "In another project this covers a `teco` or `tico` opened as the session and the agents it starts. When `teco` is itself started by another agent, the agents it starts there may lack the connections." |

A wording change to a confirmed requirement goes through `tico` and the stakeholder.

### Coverage

Every FR and AC has a unit and a test. The gaps are M10 (AC-4), M11 (FR-2), M13 (AC-6), B3 (AC-11's delegate) and m23. The changed requirements are consistent with each other apart from m24:
- **FR-6, FR-8:** met. An "all ready" report and the rebuild offer reach an idle session only at its next message (documented); a failure wakes it at once.
- **FR-9:** met. `claude agents --json` returned project folder, state and process id for both open sessions, idle one included.
- **FR-11:** depends on B3.

### Claude Code claims

- **Confirmed in the documentation:** user-level frontmatter hooks and servers need no trust step and work for a main session and a delegate; the five `SessionStart` sources; `asyncRewake` with exit code 2 waking an idle session, with its time limit enforced; retries of a failed first connection; `CLAUDE_PROJECT_DIR` set for stdio servers.
- **Confirmed locally:** version 2.1.358; the `~/.claude/agents` link; a frontmatter `SessionStart` hook firing for a main session and not for a delegate (recorded in `skills/agent-standards/claude-code.md`; the delegate part is inferred there). A delegated `teco` therefore relies on its step 1, which the plan covers.
- **Not documented:** the rows of B3.

### Over-building

The new component is justified. The command spans four components, needs a lock, process identity and session listing, and no existing script stops anything. Cuts worth making: the rename (m17), and the search of ports 3001 to 3009 for the console, which no requirement asks for (one fixed second choice, or a reported failure, is enough). `status`, `--only` and the drain switch earn their place.

### Conflicts with `docs/plans/simple-hosted-key.md`

- **The guard blocks nothing `dev-env` runs.** It judges agents' tool calls, not hooks or what a program does inside. `claude agents --json`, `ccg-broker.sh` and the rebuild command are all allowed. It does block two things around it: a permission added to the user settings (B3) and a key planted in the real folder (M13).
- **Hosted use is not paused by this work.** U3's files (`cpg/clients/mcp/server.py`, `cpg/ccg/store/ready.py`) are outside the broker's list of watched files.
- **Shared files:** root `AGENTS.md` (U4 here, U10 there) and, only if the optional U11 is built, `dashboard/` documents and guard tests (U7 here). `cpg/README.md` is changed there by U10 and needs a line here for the new readiness step. No overlap in code. One tree and one coordinator: commit by explicit path and do not run the overlapping units together.
- **Order.** U8 here waits for U8 there, as stated; add M14's rule for U6 and U9.

### What is solid

Reusing the existing scripts, the lock shared by start and stop, "all signs must match", `SAVE` accepted only on `OK`, no reload, the separate notice and run hooks, and keeping `.mcp.json` as it is. The mutants named for most ACs are the right ones.

### Questions only the stakeholder can answer

- **Q8.** The offer to rebuild ccg would appear on every opening in every project while the graph is empty, although the graph covers only this repository. Offer it everywhere as confirmed, or only here? Recommended: only here. That changes FR-8 and AC-8.
- **Q9.** Accept the two wording changes above (rebuild inside a session, delegates of a delegated `teco`)? Recommended: yes.
- **Q10.** When may the live acceptance run, which stops and starts everything once? Recommended: after the hosted-key work has nothing in flight.

## Pass 4 — 2026-12-24: the implementation plan, version 2

**Verdict: approve with suggestions** (0 blockers, 3 majors, 6 minors). B3 and all six majors of Pass 3 are fixed. The new majors are local, and each must be in the text before the unit it names. `devops` re-checks the service side in parallel; saving, stopping and transient units are judged here only for safety before the live gate.

Evidence: static reading and read-only probes; one ccg path check was run. No service, session or suite was started. *Inferred* is marked.

CPG: considered, not relevant — scripts, hooks and process control; the ccg and falkor-chat code was read directly.

**Growth-stops check: pass, with m30.** The plan grew from 4,106 to 6,266 words. The growth is new behaviour (counts, transient units, live gate, probe tables). No finding is re-argued, and there is no disposition list. The requirements' new log entries name the entries they correct or narrow.

### Earlier findings and answers

- **B3** fixed: §4.1 has real conditions, a pass sign and a branch for each premise. One pass sign is too weak (m25).
- **M10** fixed: "no copy in this workspace" decides, with the two-workspace test (§3.8, AC-4).
- **M11** fixed: `/health` counts requests, MCP threads and sweeps; the wait and AC-2 use the count.
- **M12** fixed: the three database variables are passed explicitly, the harness reads the launch environment, and Docker is unreachable in dead-database tests.
- **M13** fixed: stub broker here, the real one in the other plan, mutants named.
- **M14** mostly fixed by the gate. Gaps: M16, M17, m27.
- **M15** fixed: the note in `start` and `status`, and a precondition in AC-11.
- **m14 to m24** fixed. The offer of m18 and AC-8 now depend on M18.
- Q8, where is the rebuild offered? → Only in a project ccg is set up for, extending as ccg does (FR-8, AC-8). The plan does not reflect it yet (M18).
- Q9, wording? → Applied in FR-2, FR-11 and AC-1. Q10, when may the live run happen? → At the gate, with the owner's word.

### Majors

**M16. The first live stop has no copy, no inventory and no way back (U6b; before U6b).** U6b runs `dev-env stop` and `start` on the real database for the first time. Root `REVIEW.md` asks five things of a step that restarts a shared stateful service. The plan has the confirmed save, but not the copy, the inventory, the rollback, or a rehearsal of "restarted, but with wrong data". "Rollback: no data format changes" does not cover lost data. Add to U6b:
1. record every graph with its node and relationship counts;
2. after a good `SAVE`, copy the saved file out of the volume and check the copy;
3. compare the inventory after the start, for all graphs;
4. on a difference, stop using the environment and restore the copy with the database down, so that a later save cannot overwrite it;
5. rehearse once on a throwaway volume, with a planted missing graph that the comparison must catch.

This is for the activation only, not for every everyday stop.

**M17. Two kinds of test before the gate still touch live state (§4, §5; before U1 and U0b).**
- **The falkor-chat suites.** U1 and U2 must leave them green. By default they connect to port 6379, delete `ws:test` and rebuild it, which is a write to the live database (`falkor-chat/server/tests/conftest.py`, `config.py`); `scripts/test_queries.sh` does the same. The harness refusal covers only `dev-env`'s own tests. State that every suite run before the gate sets `FALKORDB_PORT` to a throwaway database.
- **The user manager.** U0b and U4 plant variables in "the user manager's environment", and U4's list includes `PYTHONPATH`, `LD_PRELOAD` and `BASH_ENV`. That is the owner's real desktop session: any program it starts meanwhile inherits them. Plant only a harmless, uniquely named variable there and remove it in a cleanup that also runs on failure. Prove the dangerous names from the built command and in the caller's shell only. Note also that `env -i` cannot protect itself: a preload set in the manager already acts on `env` (*inferred*). If that matters, clear those names in the unit's own settings.

**M18. The rebuild offer and the project check need one list, owned by ccg (§3.4, §3.6; before U3's project check and U4).** `OFFER_REBUILD` cannot express FR-8: "everywhere" is wrong, and `this-repo` would need a change here for each new project.

Reading `cpg/ccg/system.yaml` directly from `dev-env` is not enough either. One manifest is one system, and its paths must lie under one root: `../other` and an absolute path are both refused (run). A project outside this repository will therefore need its own manifest and root, and ccg has no list of systems today.

Use one lookup in ccg, for example `python -m ccg.projects --for <dir>`: it returns the system, its manifest and root, or "none". Today it reads the one default manifest; later only ccg changes. Its callers:

| Place in the plan | Hard-coded today | Instead |
|---|---|---|
| offer hook (§3.4) | the constant | offer only when the lookup finds a system **and** that system's graph is empty |
| `no-graph-for-project` (§3.6) | compares with one manifest | same lookup |
| server definition (§3.7) | copies `CCG_SYSTEM: graphmind-ai-lab`, so a second project would be answered from this one | a call without `system` uses the system found for the project; `CCG_SYSTEM` applies only when there is no project directory |
| `--rebuild-ccg`, `status`, `ready` (§3.1, §3.6) | one graph, one `graph=` value, one rebuild unit | one line per known system; the rebuild takes an optional system, and the offer passes the one found |
| rebuild lock at a stop (§3.5) | "its lock file" | the lock is per system (`refresh-<system>.lock`): look at each |

Keep it small: no registry file and no second system now. Test it with **two** fixture manifests with different roots: a session in the second project gets the offer for the second system, and a third folder gets none. The mutant that returns the default system must turn it red. Remove the constant, its two-value test and the open question in §6.

### Minors

- **m25. "No prompt appears" can pass when the call was refused (§4.1; before U0a).** This machine's default mode is `auto`, where a call can be denied without a prompt. Pass only when the stub logs the call **and** no prompt appears, main and delegate, several calls each. `dev-env start` does not exist at U0a: put a stub at its real path, since the check judges the command text, and remove it afterwards.
- **m26. U6a's patch can be lost or go stale.** The scratchpad belongs to one session and is cleared by a reboot, and the gate may stay shut for days while others edit `teco.md`. Keep the patch in `docs/reviews/dev-environment-switch-evidence/`. At U6b, re-apply it, and have it reviewed again if it no longer applies cleanly.
- **m27. The command is advertised before it may be used.** U4 adds it to root `AGENTS.md`, which every session here loads, and U7 points `falkor-chat/README.md` at `dev-env stop`. An agent or the owner could then run it live before the gate. Move both edits to U6b.
- **m28. Edits to existing scripts are live at once.** Until U6b the old hook runs `start_agent_team.sh` from the working tree when the server is down, and each new session here loads ccg's server code from it. A half-edited file in U1 to U3 can break those. Build these units in a separate git worktree, or say that the risk is accepted.
- **m29. U6b's done-condition cannot be met yet.** "Six lines, all managed" fails while the broker is not built. Say five managed, and the broker "not available yet" or ready.
- **m30. The gate is stated in six places** (§4 table, *Order*, §4.1, §5, §6, §7). Keep the table row and *Order*; elsewhere cite them.

### The brief's questions

- **U0a and owner steps:** every undocumented premise has a test, a sign and a branch. No branch adds an owner step silently: the two that would need one stop and ask. The fallback for delegates (definitions in their own files) is documented to work and needs no owner step.
- **U0a's temporary agent:** safe through the link. It shows in other sessions' agent lists while it exists, but its hooks and servers act only when it runs. Give it a "do not use" description and never commit it.
- **U6a:** safe. The new script is called by nothing until U6b.
- **Before the gate, therefore:** nothing in the plan starts, stops or restarts a live service. Writes and live changes remain possible through M17, m27 and m28.
- **Difference 1, session containers listed but not asked about: accept.** Their sessions are listed and already cause the question, and asking about the caller's own container would break AC-9. Two conditions: a `cypher-mcp` container whose `docker run` process belongs to no listed session, nor to the dashboard's own check, counts as an unknown user and causes the question. And FR-9 now says "anything else connected", so it needs this addition: "The containers that listed agent sessions start for themselves are listed with them and do not by themselves cause the question."
- **Difference 2, a broker still stopping does not hold back the database: accept.** Its code has no use of either database (searched), and the exit code still reports it.

### Which units may start

| Unit | Start |
|---|---|
| U0b | after M17's second point |
| U0a | after m25 |
| U1, then U2 | after M17's first point, and m28 decided |
| U3 | the limits repair and `ready` for one system now; the project check and per-system output after M18 |
| U4, U5 | after U0b passes and M18 is in the text |
| U6a | after U0a passes and M18 is in the text |
| U7 | in its place, without the README pointer (m27) |
| U6b, U9 | only through the gate, with M16 in the text |

### Questions only the stakeholder can answer

None new. The FR-9 sentence above is a wording change for `tico` to confirm with the stakeholder.

## Pass 5 — 2026-12-24: plan version 4 and the U0a results

**Verdict: approve with suggestions** (0 blockers, 2 majors, 5 minors). Both majors are local to §3.4 and must be in the text before U6a.

Evidence: diff from `3e6732ff`, U0a's logs, transcripts and scripts, Claude Code documentation, read-only process listings. Nothing was started.

CPG: considered, not relevant — hooks, shell and process control.

**Growth-stops check: pass.** 7,998 to 9,454 words, nearly all new behaviour (third hook, unit states, waiter, label). Nit: §6 repeats two §3.4 facts; cite them.

### Earlier points

- **M3** and **m1** of `docs/reviews/dev-environment-switch-impl.md` (U0b): fixed in §3.2, §3.9, §5. The plan side of its **M2** (printed number, waiter ended): fixed in §3.5.

### U0a results: supported

- **Wake on exit 2:** 3 of 3, session idle, nothing typed to trigger it; exit 0 in S1r stayed silent.
- **Exit 0 output lost:** shown on a resume (S1r) and a startup (S3). Control in S3: the `async: true` hook's text arrived.
- **No refusal:** 121 is 11 runs of 11 calls; every result carries an "accept" decision and matches the stub log. A silent refusal would show as an error; the planted `ask` rule proves that prompts are seen.
- The other rows match.

### Majors

**M19 (verified by reading). The reconnect step is left out when another start launched the server (§3.4, FR-7).** The report gives it only "when this start launched that server". Open two sessions together: both give up after about 4 s, the second start finds the server "already running", and its session has no tools and no remedy. *Fix:* always include the sentence, which already says "if the tools are missing". Test: two openings, the second report carries it.

**M20 (verified by reading). A failure is never told if the run hook dies after leaving its ticket (§3.4, FR-6).** The success hook then reads a result other than 0 and stays silent. *Fix:* the run hook leaves a "told" mark just before exit 2; on any other outcome than 0, the success hook waits 30 s for that mark and otherwise reports the failure itself. Test: kill the run hook after the ticket, with a failing stub.

Every other ending examined is told, apart from m31 to m33: partial failure, limit reached, launcher killed, two sessions, start after a stop.

### Minors

- **m31 (unmeasured premise).** Exit 2 was measured only on an idle session. A turn still running, the common case, and `/clear` before the start ends are untested. Say so in §4.1; add both to U9's live row.
- **m32 (inferred).** A session closed before its ticket is taken and resumed within 60 s can read the old result as new. Accept only a ticket launched no earlier than 5 s before the success hook's own start.
- **m33.** The offer is lost in the "not finished" and "no ticket" texts, which only name `dev-env status`. Add the project lookup and the offer to both. "Exactly one speaks" is also untrue after the limit. The report should say when the start waited for a stop (FR-6).
- **m34. `headersHelper`.** The plan is complete without it: FR-7 allows the reconnect. But U6a's done-condition requires the measurement: write "measured if the owner agrees, otherwise left out". "Four attempts, about 40 s" does not match S1 and S6r, which open only two connections, 4 to 5 s apart; expect about 24 s (*inferred*). Without it, §6's "may have to type" is "will usually have to" after a cold start.
- **m35.** §6 should state that `auto` mode can still refuse a tool call later; the start itself runs from a hook and is not affected.

### The label (§3.5): sound

Both live `docker run` processes are direct children of listed sessions. A reused number fails the same-label check. The image tag does not cover `docker-run.sh`: no rebuild. Containers opened before the change have no label: `stop` lists them, asks, and leaves them running. That is safe and ends when the session is reopened.

### Consistency and owner decisions

- **U1 and U3:** nothing changes; §3.6 and §3.8 are untouched. U0a confirms that `CLAUDE_PROJECT_DIR` is the opened project, as U3 needs.
- **Owner decisions:** kept, but "nothing lost silently" needs M20.

### Which units may start

This revision holds back only U6a (M19, M20, m34's wording first; then after U5). In plan order: U2 after U1; U4 after U0b's re-check and U1 to U3; U5 after U4; U7 after U0b and U4.

**Optional question for the owner:** two more short Haiku sessions to measure `headersHelper`?

## Pass 6 — 2026-12-25: plan version 9, an end of the main database that no stop made

**Verdict: approve with suggestions** (0 blockers, 5 majors, 4 minors). The core is right: id, `StartedAt` and boot id, kept between calls, close the three cases in which `stop` exited 0 after a loss. M21 to M25 must be in the text before the code is written.

Scope: the uncommitted diff from `9cc59bcd`, the committed `dev-env/devenv/`, `claude/scripts/start-dev-env.sh`, falkor-chat's `/health`, and the crash study's script and results. Own experiments: throwaway containers with no published port, removed afterwards; `mark.settle` with a stub look; Docker's journal, read only. No service of the environment was touched, and no `dev-env` was run. The rehearsal of §4.5 does not exist yet and was not judged.

CPG: considered, not relevant — process control and shell outside the loaded graph.

**Growth-stops check: pass.** 13,667 to 14,281 words; the growth is new scope. The cuts in §4.1 and §4.2 lose nothing still needed: the results are in the ledger and in the evidence `README.md`, and the two things §5 cites (`temp-1.rdb`, the harmless variable) are still there.

### Majors

**M21 (verified by reading). The record does not hold the notice (§3.3, §3.5).** `db-run` holds "the last run, the boot id and its end". `start` writes the new run "as soon as it sees it". If that `start` is then killed, or its output is lost, the old run is gone from the file and nobody is ever told. "A notice that `start` has already given" cannot be decided either, and that decides between exit 0 and 1. *Fix:* "The file also holds the notice of an unproven end, written in the same atomic replacement as the new run, and whether a `start` has given it. That is set only after `start` has written its result." Test: `start` killed between the record and its output; the next call gives the notice, and a `stop` exits 1.

**M22 (partly verified). The notice would come after every ordinary shutdown (§3.3).** All of the last 8 boots ended with Docker stopped in order, and six boots fall on 22 to 24 December. Each would give "may be missing" with nothing lost, and it stays until the next proven stop, so every session opened that day repeats it. It would soon mean nothing. There is a cheap way to tell:
- Docker's journal, readable by this user, names the container's end (`task-delete`, full id) and Docker's own stop (`Processing signal 'terminated'`), with times.
- The new container logs `RDB age`. Measured: after `docker stop` the loaded file's time was the second of the stop. Control with a refused save: the file kept its old time, and the late write was missing.

*Fix:* "After a reboot, `start` reads Docker's journal of the recorded boot. If the recorded container has exactly one end there, after Docker's own stop began, and the loaded file was saved no earlier than that, the run counts as ended: 'saved when the machine was shut down, at <time>'. In any other case, an unreadable journal included, the notice is given." And: "`start` gives a notice once; `status` and `stop` show it until the next proven end." *Not verified:* a real shutdown, where Docker's daemon sends the signal; the owner's reboot check (§6) can confirm it.

**M23 (verified, except where marked). The relaunch has the wrong trigger and is more than the finding needs (§3.2).**
- `/health` answers 503 on **any** failure of one `RETURN 1` (`falkor-chat/server/falkorchat/api.py:61-68`), so also on a database with a full queue (*inferred*). The server and its unfinished work are then ended with no question, against FR-1 ("left as it is").
- It misses the case it is for. One write creates the workspace graph, and `/health` is 200 again while the user and the workflow are still missing. The study's own run shows that write (channel 201, then `UnknownActorError`); a throwaway showed the reply change.
- The case needs a database whose last save has no setup data: a new volume before its first save, at most about an hour. The live volume has held that data for months (*inferred*).

*Fix:* cut the relaunch and its test. "A server older than the database's run whose workspace graph is not in `GRAPH.LIST` is 'not ready, its setup data is gone', with the way out: `dev-env stop`, then `start`." If zero touch must cover this too, relaunch on that sign only, never on 503, and only with all counts at zero.

**M24 (verified by reading). After a crash, §4.5 cannot reach its own condition.** Crash after the first list of step 5, which has recorded the run. The plan then says `start_falkordb.sh -d` and "again from step 1". That script writes no record, so the next `stop` finds the recorded run gone, with a notice that no `start` has given, and exits 1. Step 5 demands exit 0. Also, no list prints the run, so "the same in both lists" cannot be checked from them. *Fix:* "Before the merge `start_falkordb.sh -d`, after it `dev-env start --only database`, which gives the notice." And: "`devops` reads the run with `docker inspect` (id, `State.StartedAt`) in step 1, after steps 2, 3 and 4, and right after each list." In step 7, add "tell the owner" before "repeat", and stop after a second crash. The rehearsal then covers this path.

**M25 (verified by reading). At an opening the notice can be dropped (§3.4).** The report passes on only three kinds of general notes (`leftover-drain`, `no-drain`, `model-server`), but every note of a service. An opening is the owner's usual way to start. *Fix*, in "What a report says": "and the notice of §3.3, which `start` gives as a note of the main database". Test: that note, with exit 0, is in the success report.

### Minors

- **m36 (verified by running). A leftover mark and an exited container block every `start`.** §3.5 waits until "the container is gone". One without `--rm` stays, exited, and `mark.settle` then waits to its limit and keeps the mark, each time. *Fix:* "gone or exited", with a test. It needs a stop that did not see the end and a container made by hand.
- **m37.** An exited container that is not the recorded run is itself a run with no proven end; §3.3 speaks only of the recorded one. *Fix:* "An exited container of ours that is not the recorded run is treated the same way." And a record that exists but cannot be read is said also when a database runs.
- **m38.** No row of §4 builds this version. Add one (files, done-condition: the "Runs" row of §5, `dev-env/README.md` and `AGENTS.md`), or name the ledger's unit. §6 should state the limit that a run begun and ended between two calls is not seen: `start_server.sh` and `start_agent_team.sh` can begin one.
- **m39. What else could be cut:** the comparison of `FALKORDB_ARGS` (§3.2). It has nothing to do with a crash or a loss. It is useful after a container made by hand, so keep it only as a wish of the owner.

### The sequences

| Sequence | Result |
|---|---|
| No record, database running (activation) | sound: `status` writes nothing, the first `stop` records before its question; what came before is covered by hand in §4.5, with M24 |
| Made again by hand, as on 2026-12-25 | seen: another id; "may be missing" is right |
| Same container started again | seen: another `StartedAt` |
| Plain `docker stop` | notice, no loss claimed; acceptable, because it is rare |
| Reboot | seen; M22 |
| Two `dev-env` at once | sound: both writers hold the lock, `status` only reads |
| `start` killed before the record | the running database is adopted by the next call |
| `start` killed after the record | M21 |
| `stop` killed after the shutdown, before the record | false notice, the safe side |
| Run begun and ended between two calls | not seen; the text says so and claims nothing (m38) |

No text claims a loss as a fact. "Every write … is saved" is said only of the run that was stopped, after `docker wait` printed `0`.

### The other removals

- **Exited container:** safe. By id, without `--force` or `-v`, only with all signs; Docker refuses if it runs by then. Its log is lost, which is already with the owner.
- **Restart policy:** within FR-4 and FR-3. `docker update --restart=no` on a `--rm` container succeeds and changes nothing (run).
- **Exit codes:** "database down, end not proven" is exit 0 in the committed `shutdown.py` and 1 in the plan; that is the change to build, not a contradiction.

## Pass 7 — 2026-12-25: plan version 9, reworked

**Verdict: approve with suggestions** (0 blockers, 1 new major, 3 new minors). M26 is one clause and must be in the text before U5c; the minors can go into U5c's brief.

Evidence: diff from `9cc59bcd`; Docker's journal of the last 14 boots, read only; throwaway containers, removed afterwards; the seed and start scripts. No service of the environment was touched, its data was not read, and no `dev-env` was run.

CPG: considered, not relevant — process control and shell outside the loaded graph.

**Growth-stops check: pass.** 14,281 to 14,675 words; the growth is new scope (image digest, `stop` from inside a unit, files that cannot be written, the shutdown check). The rework replaced its text in place.

### Earlier findings

- **M21:** fixed. Notice and "given" are in the record, in one replacement, with the test; one gap left, m40.
- **M22:** fixed, and the architect's upper limit is **confirmed**. On a throwaway, a second run saved and was killed after the first one's end: the next start loaded a file 7 s newer than that end. My "no earlier than" would have called it saved at the shutdown. Seven real shutdowns with this database running (boots -1 to -5, -8, -10) fit the rule: one end each, 0.46 to 1.52 s after Docker's stop began. Their files' times can no longer be read. M26 is about the comparison.
- **M23:** fixed, and the architect's sign is **confirmed**. See below.
- **M24, M25:** fixed.
- **m36, m37, m38:** fixed. **m39:** fixed, the comparison is gone.

**The `Agent` sign.** No healthy server lacks the node, by reading: both start scripts seed it before they start uvicorn, whatever `FALKORCHAT_ENABLE_AGENT` says, and nothing in the server creates or deletes an `Agent`. On a new database: before seeding the graph is missing, afterwards `acme` has 1 and `agent-team` 14 (seed scripts only; the schema step did not run in my test). A second workspace is not judged wrongly: a server with another workspace is "not managed" (§3.3), and each of ours is asked about its own graph. A server started by hand without its script can lack the node; then the message and its way out are right.

### New major

**M26 (verified by running). The two times cannot be compared as they stand (§3.3).** `RDB age` gives whole seconds, rounded down; the journal gives fractions. On the throwaway the stop was asked at …028.39 and the file's time was …028, so "saved between those two times" is false after a good save. A save follows the signal within a fraction of a second, so most ordinary shutdowns would still give the notice, which is M22 again. *Fix:* "compared in whole seconds, both limits included". Test: a planted signal at .39 and a file of the same second is "saved"; one second earlier gives the notice. It must fail when fractions are compared.

### New minors

- **m40 (by reading).** `start` removes an exited container that is not the recorded run, and writes the record only when the database is ready. Killed in between, that notice is lost with the container. *Fix:* "its notice is written to `db-run` before it is removed".
- **m41 (by reading).** After a reboot the database can be started by hand and then stopped with `dev-env stop`, with no `start` between. §3.3 names only `start` for the shutdown check. *Fix:* "`stop` makes the same check before it replaces the record"; otherwise it exits 1 for a run that was saved.
- **m42 (by reading).** "Missing" must mean the answer `Invalid graph operation on empty key`. Any other failed answer (loading, full queue, time limit) is "still starting", not "setup data is gone".

### The fixes together

| Case | `stop` |
|---|---|
| Reboot, save proven, `start`, `stop` | exit 0, no notice |
| Reboot, then `stop` with the database down | exit 1, "ended with the machine"; the record stays, and the next `start` still checks it |
| Reboot, database started by hand, `stop` | m41 |
| Crash, `start` gave the notice, `stop` | exit 0, notice repeated |
| Crash, `start` killed before its output, `stop` | exit 1 |
| Crash, `start`, crash again, `stop` | exit 1: the second notice is new and not given |

No other conflict found.

### When no further pass is needed

With M26 in the text, the plan needs no Pass 8. What is left is shown by code: U5c's gate, with the "Runs" row green, M26's test included, and each rule turned red by its own mutant (the "given" flag, both time limits, the exit code). The plan comes back only if U5c has to change the fields of `db-run`, the rule for exit 0 or the order of §4.5, or if the owner's first reboot gives a notice after an ordinary shutdown.

## Pass 8 — 2026-12-25: plan version 10, the save rule and the kept log

**Verdict: approve with suggestions** (0 blockers, 3 majors, 2 minors, 2 simplifications). M27 to M29 must be in the text before U5c touches `start_falkordb.sh`. S1 is best decided now, while the shutdown check is not built yet.

Scope: the uncommitted diff from `d82e3f0f`, FR-12 and AC-12 on `main`, `start_falkordb.sh` and its callers, `dev-env/devenv/`. The cost of the save rule and the operation are `devops`'s and were not judged. Evidence: throwaway containers of the pinned image, removed afterwards. No service of the environment was touched and no `dev-env` was run.

CPG: considered, not relevant — shell and container control outside the loaded graph.

**Growth-stops check: pass.** 14,734 to 15,393 words, all new scope. Nothing of version 9 is lost: M26 and m40 to m42 are in the text.

### Majors

**M27 (verified by reading). Clearing up can delete the live logs from a test (§3.2).** The new name is fixed, `falkordb-dev-ended-<time>`, but `dev-env`'s own tests run with `FALKORDB_MAIN=1` and other names. Their ended containers get the live prefix. "Keeps the newest 5 … removes the rest" does not say of which containers. *Fix:* "to `<its name>-ended-<time of its end>`", and "of the ended containers with that prefix **and** that volume and mount point it keeps …; it removes no others, by id and without `--force`". Test: a planted ended container with the live prefix on another volume survives the clearing-up of a throwaway. The harness (`dev-env/tests/guard.py`) refuses the live prefix.

**M28 (verified by running). Two removals in the script can hit the wrong container (§3.2).**
- **"If `docker run` fails"** is also true after a crash in the foreground, the script's default form: `docker run` ended with 139, and `--cidfile` names the crashed container. Its log, the one to keep, would be deleted. With a taken port the exit code was 125 and the container had never run.
- **"If the container still has the name afterwards"**, with two starts at once: the first has moved the old one and just created the new one. The second one's rename fails, it sees the name still in use, and removes the new container: without `--force`, Docker removes one that is only created.

*Fix:* "It removes the container of this call only if it never ran (state `created`)." And: "If **that id** still has the name, it is removed by id, without `--force`. A name held by another container is left alone." Tests: a crash in the foreground keeps its log; the second start's rename fails after the first has created its container.

**M29 (verified by reading). A dry run can block the live database (§3.2).** The script documents `FALKORDB_VOLUME` with a scratch folder "for a dry run", under the default name. Today `--rm` clears that container away. Now it stays as `falkordb-dev`, and since it is on another volume no start moves it: every start is "something else" until somebody removes it by hand. *Fix:* "the default only for the container name `falkordb-dev` **with the volume `falkordb-data`**"; any other call keeps today's command, `--rm` included. Test: a dry run that ended, then a live start (on throwaway names).

### Minors

- **m43.** A notice stays "until the next proven end". Say that an end proven by the shutdown check counts too. Otherwise an owner who only shuts the machine down sees one crash in `status` for ever, and its log is meanwhile cleared away. "Or says that there is none" is decided each time it is shown.
- **m44.** `stop` can delete a crash's log that nobody has reported: a crash and a `docker start` by hand, both between two `dev-env` calls and after a proven end. The record knows no earlier run of that container, so there is no notice to protect it. S2 removes the case.

### Simplifications

**S1. The kept log proves the save itself; the journal and the comparison of times can go (§3.3).** Measured:

| End | Exit code | Last lines of the log |
|---|---|---|
| `docker stop` | 0 | `User requested shutdown`, `Saving the final RDB snapshot`, `DB saved on disk`, `ready to exit, bye bye` |
| `SHUTDOWN NOSAVE` | 0 | `User requested shutdown`, `ready to exit`, **no** `DB saved on disk` |
| `docker stop`, save refused | 137 | `Error trying to save the DB, can't exit` |

This is direct proof about the run itself. A database started later cannot disturb it, so the reason for the upper time limit is gone, and so is M26. It works with the database down and covers a plain `docker stop`, which then needs no notice. *Text, replacing the bullet on a shutdown of the machine:* "**An end that saved.** If the recorded container has exited with code 0, still has the recorded `StartedAt`, and its log ends with `DB saved on disk` followed by `ready to exit`, the end is proven: `start` says once 'saved when it ended, at <time>'. Anything else gives the notice." The boot id is then not needed. *Not verified:* that these last lines reach the log when Docker itself is shut down with the machine. If they do not, the notice is given, which is the safe side; the owner's reboot check (§6) shows it.

**S2. `stop` need not remove the container (§3.5).** The next start moves it aside and keeps 3 with exit code 0, so nothing piles up. The removal, its exception and its failure message go, with m44. The cost: one ended container after a stop, and AC-12's test says "no message" instead of "no message, no container". Before a revert the container must be renamed, which §6 already says.

### The questions

- **Three ways of starting:** the rule holds for all. `dev-env`, `start_server.sh`, `start_agent_team.sh` and a call by hand end in `start_falkordb.sh`. `docker start` by hand keeps the container's own settings. The old script gets nothing until the merge, as decided. The tank stack is another service and does not get the rule.
- **The rule's effect:** between two containers of the image, with and without `REDIS_ARGS`, `CONFIG GET *` differs only in `save`.
- **Version 9's rules without `--rm`:** they agree. An exited container counts as ended, `docker wait` still prints the number, and only running containers count as sharing the volume. §4.5's comparison holds, and it says that the first container still has `--rm`.
- **Log named by a notice:** at most five newer failed ends can push it out; the text then says that there is none.
- **Two starts at once:** two `dev-env` calls are safe through the lock; two scripts need M28.
- **`FALKORDB_MAIN`:** reaches every start. Throwaways under another name keep today's command; M27 and M29 are the exceptions.

### When no further pass is needed

With M27 to M29 in the text, no Pass 9 is needed, also if S1 and S2 are taken as worded. The rest is shown at U5c's gate: the rows "Runs", "Kept logs" and AC-12 green, each new test turned red by its own mutant, and for S1 the three ends of the table. The plan comes back only if `devops`'s measurement changes the save rule, or in the cases named in Pass 7.
