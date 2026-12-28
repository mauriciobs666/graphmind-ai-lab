"""The command line of `dev-env`: arguments, output and exit codes (plan 3.1)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections.abc import Sequence

from devenv import ccg, identity, image, launch, notes as notes_, services, sessions, status as status_, stop as stop_
from devenv.clock import Clock
from devenv.config import BY_NAME, CCG, DATABASE, Config
from devenv.lock import Busy, Lock
from devenv.text import shown

EXIT_READY, EXIT_NOT_READY, EXIT_BUSY, EXIT_USAGE = 0, 1, 2, 64
SCHEMA = 1


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: {message}\n")


def parser() -> Parser:
    p = Parser(prog="dev-env", description="Starts, shows and stops this repository's development environment.",
               allow_abbrev=False)
    commands = p.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="start what is down", allow_abbrev=False)
    start.add_argument("--only", choices=list(BY_NAME), metavar="SERVICE",
                       help="one service: " + ", ".join(BY_NAME))
    start.add_argument("--rebuild-ccg", nargs="?", const="", metavar="SYSTEM",
                       help="also rebuild ccg's graph, in the background (about 36 minutes, several hours on a busy machine)")
    start.add_argument("--json", action="store_true", help="the result as one JSON object")
    status = commands.add_parser("status", help="what runs and what does not; changes nothing",
                                 allow_abbrev=False)
    status.add_argument("--json", action="store_true", help="the result as one JSON object")
    stop = commands.add_parser("stop", help="list what is open, ask, and stop everything", allow_abbrev=False)
    stop.add_argument("--yes", action="store_true", help="do not ask: only after the owner has agreed")
    return p


def main(argv: Sequence[str], cfg: Config) -> int:
    args = parser().parse_args(argv)
    for number in (signal.SIGTERM, signal.SIGHUP):  # the second when its terminal is closed
        if signal.getsignal(number) != signal.SIG_IGN:  # as under nohup
            signal.signal(number, lambda number, _: sys.exit(128 + number))
    try:
        return {"start": start, "status": status, "stop": stop}[args.command](args, cfg)
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
    finally:
        launch.end_children()


class Refused(Exception):
    """Nothing was looked at and nothing was done."""


def refusal(cfg: Config) -> str | None:
    """Why this command does nothing at all, or None. Asked before anything is looked at."""
    if "=" in cfg.repo:
        return f"this repository's path {cfg.repo} has a '=' in it, which `env` takes for a variable"
    return identity.docker_refusal(cfg, os.environ)


def start(args: argparse.Namespace, cfg: Config) -> int:
    began, waited, results, notes, error = time.time(), None, [], [], None
    show = (lambda result: None) if args.json else show_service
    rebuild = system = None
    wants_rebuild = args.rebuild_ccg is not None
    if wants_rebuild and args.only not in (None, CCG):
        return usage(f"--rebuild-ccg needs {CCG}: leave --only out, or name that service")
    try:
        if why_not := refusal(cfg):
            raise Refused(why_not)
        if wants_rebuild:
            try:  # before anything is done, so that a wrong name does nothing
                known = ccg.systems(cfg, os.environ)
                system = next((s for s in known if s.name == args.rebuild_ccg), None)
                if not args.rebuild_ccg and len(known) == 1:
                    system = known[0]
                if not system:
                    return usage("--rebuild-ccg needs one of ccg's systems: " + ", ".join(s.name for s in known))
            except ccg.LookupFailed as exc:
                rebuild = not_rebuilt(args.rebuild_ccg or None, str(exc))
        with Lock(cfg.lock_file, "start", cfg.lock_wait_s, say) as lock:
            clock = Clock(cfg.start_wait_s)
            waited = lock.waited
            if not args.json:
                say(f"this can take up to {cfg.start_wait_s / 60:.0f} minutes")
            drained = services.remove_leftover_drain(cfg)
            if drained:
                notes.append({"kind": "leftover-drain", "text": drained})
            try:
                results = services.start(cfg, os.environ, clock, args.only, show)
            except (KeyboardInterrupt, SystemExit):
                if image.goes_on(cfg, os.environ):
                    say(f"the download of the databases' image goes on in {cfg.unit(launch.IMAGE_PULL)}; "
                        "`dev-env status` shows it, and the next `dev-env start` waits for it")
                raise
            if system:
                little = notes_.little_memory(cfg)
                if any(r.name == CCG and r.ready for r in results):
                    left = notes_.sandboxes(cfg, os.environ, clock.left())
                    rebuild = ccg.rebuild(cfg, os.environ, system, clock)
                    notes += [little] if little else []
                    notes += left if rebuild["outcome"] != ccg.ALREADY else []
                else:
                    rebuild = not_rebuilt(system.name, "ccg's database is not ready")
        failed = any(r.ready is False for r in results) or (rebuild and not rebuild["outcome"])
        code = EXIT_NOT_READY if failed else EXIT_READY
        notes += notes_.not_yet(results)
        notes += common_notes(cfg, results) + sessions.with_sessions(notes_.reconnect(results), cfg, os.environ)
    except Refused as exc:
        code, error = EXIT_NOT_READY, f"{exc}; nothing was done"
    except Busy as exc:
        code, waited, error, rebuild = EXIT_BUSY, exc.waited, f"{exc}; nothing was done", None
    except OSError as exc:
        code, error = EXIT_NOT_READY, f"cannot use {exc.filename}: {exc.strerror}"
    if args.json:
        put(json.dumps({
            "schema": SCHEMA, "command": "start", "exit": code, "startedAt": round(began, 3),
            "finishedAt": round(time.time(), 3), "waited": waited, "error": error,
            "services": [r.to_dict() for r in results], "rebuild": rebuild, "notes": notes}))
    else:
        if rebuild:
            show_rebuild_asked(rebuild)
        for note in notes:
            put(f"note: {note['text']}")
        if waited and not error:
            put(f"note: waited {waited['seconds']:.0f} s for: {', '.join(waited['for'])}")
    if error:
        say(error)
    return code


def not_rebuilt(system: str | None, reason: str) -> dict:
    return {"system": system, "outcome": None, "reason": reason, "unit": None, "log": None, "minutes": None}


def common_notes(cfg: Config, results: Sequence[services.Result]) -> list[dict]:
    graphs = next((r.graphs for r in results if r.name == CCG), None)
    memory = notes_.memory(cfg)
    return [*notes_.graphs(cfg, graphs), *notes_.no_drain(results), *([memory] if memory else []),
            notes_.model_server(cfg, os.environ)]


def usage(text: str) -> int:
    say(text)
    return EXIT_USAGE


def status(args: argparse.Namespace, cfg: Config) -> int:
    began = time.time()
    error = refusal(cfg)
    found = status_.Status() if error else status_.look(cfg, os.environ)
    code = EXIT_NOT_READY if error or any(s.ready is False for s in found.services) else EXIT_READY
    notes = []
    if found.running:
        who = {"start": "a start", "stop": "a stop"}.get(found.running["command"], "another dev-env")
        notes.append({"kind": "running", "text": f"{who} is running now"})
    if found.drain and found.drain["leftover"]:
        notes.append({"kind": "leftover-drain", "text":
                      f"the drain file {found.drain['path']} was left behind by an interrupted stop: the "
                      "servers refuse new work until `dev-env start` clears it"})
    if found.lookup_error:
        notes.append({"kind": "ccg-systems", "text": f"no rebuild can be shown: {found.lookup_error}"})
    if not error:
        down = any(s.name in (DATABASE, CCG) and s.state == status_.NOT_RUNNING for s in found.services)
        notes += image.note(cfg, launch.kept_environment(os.environ), down)
        notes += common_notes(cfg, found.services)
        if not any(r["state"] == "running" for r in found.rebuilds):
            notes += notes_.sandboxes(cfg, os.environ, cfg.command_limit_s)
    if args.json:
        put(json.dumps({
            "schema": SCHEMA, "command": "status", "exit": code, "startedAt": round(began, 3),
            "finishedAt": round(time.time(), 3), "running": found.running, "drain": found.drain,
            "error": error, "services": [s.to_dict() for s in found.services], "rebuilds": found.rebuilds,
            "notes": notes}))
    else:
        for seen in found.services:
            show_seen(seen)
        for entry in found.rebuilds:
            show_rebuild(entry)
        for note in notes:
            put(f"note: {note['text']}")
    if error:
        say(error)
    return code


def stop(args: argparse.Namespace, cfg: Config) -> int:
    stop_.hold_signals()
    try:
        if why_not := refusal(cfg) or stop_.from_within(cfg):
            raise Refused(why_not)
        with Lock(cfg.lock_file, "stop", cfg.lock_wait_s, say):
            return stop_.run(cfg, os.environ, args.yes, put, say)
    except (Refused, Busy) as exc:
        say(f"{exc}; nothing was done")
        return EXIT_BUSY if isinstance(exc, Busy) else stop_.EXIT_FAILED
    except OSError as exc:
        say(f"cannot use {exc.filename}: {exc.strerror}")
        return stop_.EXIT_FAILED


def put(text: str, stream=None) -> None:
    """A reader that has gone away is no reason to stop halfway."""
    stream = stream or sys.stdout
    try:
        print(text, file=stream, flush=True)
    except OSError:  # nobody reads any more, and the flush at exit must not fail either
        nowhere = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nowhere, stream.fileno())
        os.close(nowhere)


def say(text: str) -> None:
    put(f"dev-env: {shown(text)}", sys.stderr)


def show_service(r: services.Result) -> None:
    if r.ready is None:
        word, rest = r.reason, []
    elif r.ready:
        word = services.RUNNING if r.outcome == services.RUNNING else "ready"
        rest = [r.address]
    else:
        word, rest = "not ready", [r.address, r.reason]
    show_line(r, word, rest)


def show_seen(s: status_.Seen) -> None:
    if s.state in (status_.GAVE_UP, status_.BY_FORCE):
        show_line(s, f"{status_.NOT_RUNNING}, {s.reason}", [])
    elif s.state == status_.RUNNING:
        show_line(s, s.state if s.ready else "not ready", [s.address, s.reason])
    else:
        show_line(s, s.state, [s.reason])


def show_rebuild_asked(r: dict) -> None:
    text = r["reason"] or f"about {r['minutes']} minutes; {ccg.WHEN_BUSY}"
    if r["outcome"]:
        text = f"{r['outcome']}, {text}" + (f"; log: {r['log']}" if r["log"] else "")
    else:
        text = f"not launched, {text}"
    put(f"{'ccg rebuild':<15}  {r['system'] or 'unknown system'}: {text}")


def show_rebuild(r: dict) -> None:
    """Nothing is shown of a system that was never rebuilt by `dev-env`."""
    if r["state"] == "never":
        return
    when = status_.moment(r["at"]) if r["at"] else ""
    text = {
        "running": f"running since {when}" if when else f"running, {r['reason']}",
        "finished": f"finished at {when} after {(r['seconds'] or 0) / 60:.0f} minutes",
        "interrupted": f"launched at {when}, and cut off: {r['reason']}",
        "failed": f"failed at {when}{(r['reason'] or '').removeprefix('it ended')}",
    }.get(r["state"], f"{r['state']}{' at ' if when else ''}{when}, {r['reason']}")
    lines = [f"{'ccg rebuild':<15}  {r['system']}: {text}", *(f"    | {ln}" for ln in r["logTail"])]
    if r["logTail"]:
        lines.append(f"    log: {r['log']}")
    put("\n".join(lines))


def show_line(r: services.Result, word: str, rest: list) -> None:
    text = "  ".join([f"{BY_NAME[r.name].title:<15}", f"{word:<15}", *filter(None, rest)]).rstrip()
    lines = [text, *(f"    | {ln}" for ln in r.log_tail)]
    if r.log and r.log_tail:
        lines.append(f"    log: {r.log}")
    put("\n".join([*lines, *(f"    note: {n}" for n in r.notes)]))
