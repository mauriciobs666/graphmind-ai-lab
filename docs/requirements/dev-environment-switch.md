# One command to start and stop the development environment — Feature Requirements

> **Status:** Ready for design · **Owner:** `tico` · **Tracks:** — · **Reviews:** `docs/reviews/dev-environment-switch.md` · **Last updated:** 2026-12-24 · **Item:** `GAL-F0080`

## Intent
The stakeholder shares this machine with other projects. They want to bring the whole development environment up with one command, or simply by opening `teco` or `tico`, when working here, and stop it safely with one command when the machine is needed for something else.

## Problem & current state
- After a reboot nothing runs, and there is no single way to bring everything up: each service has its own start script or steps, and some scripts also load sample data (`falkor-chat/scripts/start_server.sh`).
- There is no single way to stop. The database must be saved before its container is stopped (`falkor-chat/README.md`).
- ccg's database keeps nothing when it stops, so ccg cannot answer until its graph is rebuilt (`cpg/README.md`).
- Partly covered today: `claude/teco/hooks/ensure-environment.sh` starts the main database and the agents' falkor-chat server when a `teco` session opens and never stops anything; the `tank` agent (`opencode/agents/tank/README.md`) handles one Docker Compose environment and needs a local chat model.

## User stories
- As the lab owner, I want one command that brings everything up, so that I can start working without remembering each service's steps.
- As the lab owner, I want the environment to come up when I open `teco` or `tico`, because they are of little use without it.
- As the lab owner, I want one command that safely stops what is running, so that I can use the machine for other projects and lose nothing.

## Functional requirements
- **FR-1** — One command brings the development environment up and says, per service, whether it is ready and where to reach it, or why it is not. The services: the main database, the agents' falkor-chat server, the main falkor-chat server (web UI), ccg's database, ccg's broker and the dashboard. A service of this repository already running is left as it is, also when two starts run at once. If something else, the `tank` agent's stack included, holds a service's port, the command writes nothing to it and reports it. Services started this way do not restart themselves when files change.
- **FR-2** — One command stops the services listed in FR-1. It stops accepting new work, gives work in progress a limited time to finish, and lists what did not finish. If something is still unfinished, it asks before stopping anyway; the skip option of FR-9 answers yes. It saves the main database and confirms the save before stopping it; if the save fails, the database keeps running and the command reports failure. It says what it stopped, what it left running and why. ccg's graph is not kept: every stop loses it, a rebuild took about 36 minutes when last measured, and the command says so.
- **FR-3** — Stopping touches only services identified as this repository's, never another project's containers or processes. It also leaves alone, and lists if running, the local model server, the containers agent sessions start for themselves, the storefront demo and the `tank` agent's stack.
- **FR-4** — Nothing starts by itself after a reboot, until the start command is run or an agent session of FR-6 is opened, including what an existing start path would bring back (the falkor-chat compose stack's restart policy, the dashboard's start-at-login unit).
- **FR-5** — Starting falkor-chat never loads sample data, through this command or its own everyday start script (`falkor-chat/scripts/start_server.sh`): no demo channel or thread, and no example workflow. Sample data is loaded only by a separate command run by hand; the storefront demo (`falkor-chat/scripts/start_demo.sh`) still loads its own. What the server needs to work (the user, the AI agent and the workflow that answers a mention) is not sample data and is created when missing. The web UI, checks, demos and instructions that expect the sample data either work without it or say to load it first.
- **FR-6** — Opening a `teco` or `tico` session, in any project on this machine, brings the whole environment up right away, through the start command, and says so; the session is usable while it starts. Opening means starting a new session or resuming a closed one: clearing, compacting or forking a session already open starts nothing, so the session that ran a stop does not bring the environment back by itself. A deliberate stop does not prevent a start, and either agent may also start it later in a session. What the agents need to connect to comes up first, and a service that fails to start is reported in the session, not only in a log. A start and a stop never overlap: the later one waits for the earlier and says so.
- **FR-7** — The start command needs no manual step, whoever runs it, once the one-time setup is done. That includes ccg's broker, which holds the hosted key (`docs/requirements/simple-hosted-key.md` FR-14): the command never shows the key, and with no key saved the broker still starts for local models. An agent session already open may need to reconnect to a server, and the command says so. ccg's database counts as ready only when ccg can read it. The broker depends on that feature's entry point; the other five services can be delivered first, with the broker reported as not available yet.
- **FR-8** — An empty ccg graph is reported as empty; rebuilding it is an option of the start command, never done unasked. When a `teco` or `tico` session opens and the graph is empty, the agent offers the rebuild and says how long it takes.
- **FR-9** — Before stopping anything, the stop command lists the agent sessions open on this machine, with their project, idle ones included, and the work in progress it can see (a ccg rebuild, documents being processed, running workflows, another server of this repository using the main database). If there is any, it asks for confirmation; an option skips the question. The session running the command is marked as its own and does not by itself cause the question. With no terminal to answer from, the command stops nothing, prints the list and exits with an error; an agent then shows the owner the list and uses the skip option only after the owner agrees. Agents in other tools may not be seen, and the command says so.
- **FR-10** — Only the owner runs the stop command, or an agent when the owner asks it to. An agent never stops the environment because its own work is done. The agents' instructions hold this rule; nothing enforces it.
- **FR-11** — `teco` and `tico`, and the agents they delegate to, can use the environment from any project: the connections defined today only in this repository (`.mcp.json`) work everywhere, set up once. In a project ccg has no graph for, ccg says so.

**Accepted effects.** Opening `teco` or `tico` is enough to cause these, and the environment stays up after the session closes:
- It can cost money: on this machine falkor-chat uses paid Haiku for mentions, for documents agents save and for overdue workflows it resumes, and ccg questions are paid too.
- A stop made to free the machine lasts only until `teco` or `tico` is next opened, in any project.
- The dashboard is visible, with no login, on whatever network the machine joins.
- It uses memory, on a machine with about 7 GB; a ccg rebuild needs about 1.8 GB.
- ccg cannot answer after a stop or a reboot until its graph is rebuilt.

## Out of scope
- Starting automatically after a reboot.
- Freeing disk space (old Docker images, build leftovers).
- Resetting to a fresh state, or deleting any data. Sample data already stored stays.
- Starting or stopping the local model server.

## Acceptance criteria
- **AC-1** — Given a machine just rebooted with the one-time setup done, then none of the services runs until the start command is run or a `teco` or `tico` session is opened here; after it, all services delivered so far are ready and each answers at the address reported. Given one service that cannot start, it is reported with the reason, and every service that does not depend on it is ready. (FR-1, FR-4)
- **AC-2** — Given data written to the main database since the start, when the environment is stopped and started again, then that data is there. Given a save that fails, the database is still running and the command reports failure. Given a document still being processed when the waiting time ends, it is listed and nothing more is stopped until confirmed. (FR-2)
- **AC-3** — Given a container and a process of another project running, when the stop command runs, also when their names resemble this repository's, and the storefront demo running, then all are still running and the demo is listed. Given another project's database on the main database's port, when the start command runs, then nothing is written to it and it is reported. (FR-1, FR-3)
- **AC-4** — Given an empty workspace, when falkor-chat is started by this command or by its everyday start script, then it holds no demo channel, thread or example workflow, and a mention of the AI agent in a newly created channel is still picked up (a stand-in model is enough), and the web UI does not show the workspace as not ready. Given the sample data command is run by hand, the sample data is there. Given a demo channel the owner removed, a restart does not bring it back. (FR-5)
- **AC-5** — Given the owner stopped the environment, when a `teco` or `tico` session is opened in this repository or in another project, then the environment comes up and the owner is told, with no further step except the reconnect of FR-7. Given the session that ran the stop is still open, when it is cleared, nothing starts. Given a session opened while a stop is running, the stop completes first and then the environment comes up. Given a service that fails to start, the session says so. (FR-6)
- **AC-6** — Given the one-time setup is done and the broker's entry point exists, when an agent runs the start command, then ccg's broker is ready with no action by the owner, and a planted fake key appears nowhere in the command's output or logs. (FR-7)
- **AC-7** — Given the environment running, when the start command runs again, or twice at the same moment, then no service is restarted or duplicated; a change to a file of a running service restarts nothing. (FR-1)
- **AC-8** — Given an empty ccg graph, when the start command runs, then it is reported and not rebuilt; given the rebuild option, it is rebuilt. Given a `teco` or `tico` session opened with the graph empty, the agent offers the rebuild and starts none until the owner agrees. (FR-8)
- **AC-9** — Given another agent session open, in this repository or another project, when the stop command runs in a terminal, then it lists the session and stops nothing until confirmed; declined, everything keeps running; with the skip option, it stops without asking. Given only the session running the command is open and no work is in progress, it does not ask. Run without a terminal, it stops nothing, prints the list and exits with an error. (FR-9)
- **AC-10** — The instructions of `teco`, `tico` and `devops` state the rule of FR-10. (FR-10)
- **AC-11** — Given a `teco` session in another project with the environment up, when it, or an agent it delegates to, searches the agents' knowledge base and queries the main database, then both answer. (FR-11)

## Open questions
None.

## Decision log
2026-12-24 — Start automatically after a reboot, by command, or both? → One command brings everything up; nothing automatic after a reboot. (FR-1, FR-4, AC-1)
2026-12-24 — What does cleanup mean? → Safely stop what is running, for example when the machine is needed for other projects. Freeing space and resetting were offered and not chosen. (FR-2, FR-3, Out of scope)
2026-12-24 — Which services does the start command bring up? → All: the main database, both falkor-chat servers, ccg's database and the dashboard, without loading sample data and with the ccg rebuild only on request. (FR-1, FR-5, FR-8, AC-4, AC-8)
2026-12-24 — Should a deliberate stop keep agents from starting the environment again? → No: `teco` or `tico` may bring it up again when required. (FR-6, AC-5)
2026-12-24 — Is ccg's broker left for the owner to start when an agent runs the command? → No exception: it comes up with everything else, zero touch. (FR-1, FR-7, AC-6)
2026-12-24 — Should falkor-chat keep loading sample data on every start? → No, skip it; it is triggered by hand when needed. (FR-5, AC-4)
2026-12-24 — What does the stop command do when an agent is still using the environment? → Warn, list what is in use and ask first, with an option to skip the question. (FR-9, AC-9)
2026-12-24 — Who may run the stop command? → The owner, or an agent when the owner asks it to. (FR-10, AC-10)
2026-12-24 — Consult: `analyst` on readiness for design → needs changes (2 blockers, 7 majors, 6 minors); folded in except the open question. (FR-1 to FR-5, FR-7, FR-9, FR-10, AC-1 to AC-4, AC-7, AC-9, AC-10)
2026-12-24 — Should opening a `teco` session start things at once, or only when the work needs it? → Right away: the agents are of little use without the environment. Applied to `tico` too, and to the whole environment, as confirmed the same day. Narrows the 2026-12-24 entries on starting after a reboot and on a deliberate stop. (FR-4, FR-6, AC-1, AC-5)
2026-12-24 — May falkor-chat use paid Haiku on this machine, agents included? → Yes: no local chat model is available, so a hosted model is used for everything, agents included. (Accepted effects)
2026-12-24 — What happens to work still unfinished at a stop? → Following from the ask-first answer: it is listed and the owner is asked; the skip option stops anyway. (FR-2, AC-2)
2026-12-24 — Consult: `analyst`, second pass → approve with suggestions; folded in, two questions open. (FR-1, FR-6, FR-7, Accepted effects, AC-1, AC-3 to AC-7, AC-9)
2026-12-24 — Is starting on opening limited to this repository? → No: the owner uses `teco` and `tico` in other projects, so it applies everywhere and their connections are set up everywhere. (FR-6, FR-9, FR-11, Accepted effects, AC-5, AC-9, AC-11)
2026-12-24 — Should the agent offer to rebuild ccg when a session opens? → Yes, without starting it by itself. (FR-8, AC-8)
2026-12-24 — Is the document ready for design? → Yes, confirmed at the readback. (Status)
