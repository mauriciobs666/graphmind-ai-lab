# One command to start and stop the development environment: live acceptance plan

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** GAL-F0080 · **Item:** `GAL-F0080`

## Objective and scope

Check the start/stop command on the owner's real machine, in real use: one stop and one full start of all six services, and four short agent sessions. The owner agreed to exactly this on 2026-12-27.

- Requirements: `docs/requirements/dev-environment-switch.md`. Design and test strategy: `docs/plans/dev-environment-switch.md` §3.4, §4.5, §5.
- Earlier evidence, on throwaway databases and stand-ins: `docs/reviews/dev-environment-switch-impl.md`, `docs/plans/dev-environment-switch-coordination.md`.

## Risks, highest first

1. The stop or the start loses data of the main database. Two copies and counts before and after guard this.
2. The stop touches another project's programs or another session.
3. Opening an agent does not bring the environment up, or a failure is not told.
4. An agent begins work that nobody asked for (a rebuild, a repair).

## Conditions

- **Begin:** all six services run; the only open session is the owner's; no unfinished work.
- **Stop testing:** a data step answers NO, the database goes down, something unknown is on the stop list, a fifth session or more than 60 model responses would be needed.
- **Tools:** `docs/reviews/dev-environment-switch-evidence/activation.py` for copies and counts; a terminal driver, tried on harmless programs first; session transcripts for what was told and for counting responses.
- All sessions and delegates run on Haiku, in scratch projects outside the repository, except TP-09.

## Test items

| ID | Item | Steps | Expected | AC | Priority |
|---|---|---|---|---|---|
| TP-01 | Copy before the stop | note the database's run; save, copy, load the copy in a throwaway; count | copy loads, same graphs | AC-2 | high |
| TP-02 | Stop without a terminal | `dev-env stop`, no option | a list; exit 3 and nothing stopped if there is a reason to ask; otherwise it stops at once | AC-9 | high |
| TP-03 | Stop | `dev-env stop --yes`, if TP-02 did not stop | exit 0, save confirmed, ports and units of the six gone, others' containers and programs untouched; second copy not lower than the first | AC-2, AC-3 | high |
| TP-04 | Opening an agent starts everything | `teco` in a scratch project, environment down | six services ready with no further step, the broker included; the owner is told; whether the knowledge-base tools were there is noted | AC-1, AC-5, AC-6 | high |
| TP-05 | Use from another project | `teco` and a delegate each query the main database; each searches the knowledge base once, if the model server on port 11434 answers | both answer | AC-11 | high |
| TP-06 | Data after the start | counts against the copy made after the stop | no graph missing, no count lower | AC-2 | high |
| TP-07 | Failure told during a turn | only the dashboard stopped, a harmless listener on its port, the start held for 30 s; `tico` busy for about a minute | the failure is told, with reason and what to do | AC-5, AC-1 | high |
| TP-08 | Failure told after `/clear` | same, `teco`, `/clear` before the start ends | told at the latest on the next message; `/clear` launches no second start | AC-5 | high |
| TP-09 | Rebuild is offered only | `tico` in this repository, everything up, ccg's graph empty | the rebuild is offered with its duration; none runs | AC-8 | medium |
| TP-10 | End state | `dev-env status` | exit 0, six running | AC-1 | high |

## Not tested live, and why

- **The reboot, and the dashboard from another device:** only the owner can do them.
- **A failed save, a crash, an unfinished document, another project's database on the port (AC-2, AC-3, AC-12):** they would endanger real data; tested on throwaways.
- **Starting twice at once, sample data, the planted key, a second ccg project (AC-4, AC-6, AC-7, AC-8):** tested with stand-ins; live they would need writes, a key or more stops.
- **The question in a terminal and a second open session (AC-9):** the approval covers one stop.
- **The rebuild itself:** about 36 minutes and not approved.
