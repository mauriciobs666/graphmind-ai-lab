# Change History — dev-env

> Dated log of actual changes to the `dev-env` component. Most recent first.

## 2026-12-26 — How the main database last ended is told, and proven for exit 0 of `stop` (GAL-F0080, U5c)

**What:** the main database's container stays after its end, blocks no start, and its log tells whether its last save
is proven. After any other end, as a crash, `start` says that writes since the last save may be missing and names the
kept log, which the session-start report passes on; `status` and `stop` name the command that shows it. `stop` ends
with 0 only if it proved the save itself, or that container does; it compares runs (id and start time), so a database
that was started again meanwhile is seen. A restart policy is taken off, and a database that refuses writes because
its last save failed is "not ready". Plan `docs/plans/dev-environment-switch.md` §3.2, §3.3, §3.5.

## 2026-12-25 — ccg's broker is the sixth service, not yet in use (GAL-F0080, U8)

**What:** `start` brings ccg's broker up through `cpg/infra/ccg-broker.sh`, in a control group of its own, and
tells whether hosted use is on, and if not why; `status` shows it; `stop` counts its open calls as unfinished
work, waits for them and stops it by its own command, never by force. A broker that is still stopping gives exit
1 and does not hold back the main database; one of another checkout is left alone. Only the known fields of its
answer are used, and its second line is quoted for the owner. Plan `docs/plans/dev-environment-switch.md` §3.2,
§3.3, §3.5.

## 2026-12-25 — `stop`: one unanswered question proves nothing (GAL-F0080, U5b)

**What:** a rebuild of another checkout is no longer ended when systemd misses one answer about its unit, and a
main database that is gone, after Docker could not say whether it ran, gives exit 1. The orphaned child of a
`--reload` server and an unreadable container after a rebuild count as not ended; a checkout inside this one is
another one. Review `docs/reviews/dev-environment-switch-impl.md`, "U5b and U4c, Pass 2" (M3, M4, m7 to m9, m12).

## 2026-12-25 — `stop` built, not yet in use (GAL-F0080, U5)

**What:** one command takes the environment down. It lists the open agent sessions, the unfinished work and
every program connected to the main database, asks when something would be cut off, makes both servers refuse
new work until they have finished (at most 90 s) and looks once more for what has begun since. Then it stops
the servers, ccg's database and the main database, and reports what became of each. The main database is left
running when its save is not proven or a server still uses it; one that ended by itself is told as "last save
not confirmed". Exit 0 needs the proof that nothing of it runs any more, whichever question to Docker,
systemd, ccg or a server fails; what belongs to another checkout is left alone and named, and then the main
database goes on for it. A `start` right after waits for a shutdown that may still complete.
`cypher-mcp/docker-run.sh` labels its container with the process that started it and uses this machine's
Docker only. Names that other programs choose are shown in ‹ ›. Plan `docs/plans/dev-environment-switch.md`
§3.5; reviews as below.

**`start` and `status` since:** a missing image of the databases is downloaded in a unit of its own
(`image-pull`), by the digest that both start scripts name; `ccg-falkordb.sh status` compares image ids, so a
container started by the tag is no drift. An interrupted `start` says that the download goes on. One foreign
container that cannot be read no longer hides the others. A rebuild that built only parts is `incomplete`, one
that was cut off `interrupted`. New notes: `ccg-sandbox`, `still-starting`, `start-again`, `image-pull`.
Docker's accepted endpoint is passed on as `DOCKER_HOST`, and ccg's credentials are only checked (`ready.py
--check`), never made anew, by `status`.

## 2026-12-25 — `start` and `status` built, not yet in use (GAL-F0080, U4)

**What:** one command starts the main database, both falkor-chat servers, ccg's database and the
dashboard, each server in its own systemd user unit with an explicit environment, and says per
service whether it is ready. `status` shows what runs, how a service ended, a leftover drain file and
ccg's rebuild; `start --rebuild-ccg` launches one. Nothing of the caller's environment reaches a service,
and a Docker that is not on this machine is refused. Plan `docs/plans/dev-environment-switch.md` §3.1 to
§3.3 and §3.6; reviews `docs/reviews/dev-environment-switch-impl.md`,
`docs/reviews/dev-environment-switch-security.md`; cold start times
`docs/reviews/dev-environment-switch-evidence/README.md`.

**Open:** the agents' hooks, and the activation on the live environment.
