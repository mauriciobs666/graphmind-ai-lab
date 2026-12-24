# One command to start and stop the development environment: requirements review

> **Status:** active · **Owner:** `analyst` · **Tracks:** GAL-F0080 · **Reviews:** `docs/requirements/dev-environment-switch.md` · **Last updated:** 2026-12-24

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
