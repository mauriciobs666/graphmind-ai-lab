"""The command line of `dev-env`: arguments, output and exit codes (plan 3.1)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections.abc import Sequence

from devenv import launch, services
from devenv.config import BY_NAME, Config
from devenv.lock import Busy, Lock

EXIT_READY, EXIT_NOT_READY, EXIT_BUSY, EXIT_USAGE = 0, 1, 2, 64
SCHEMA = 1


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: {message}\n")


def parser() -> Parser:
    p = Parser(prog="dev-env", description="Starts this repository's development environment.",
               allow_abbrev=False)
    commands = p.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="start what is down", allow_abbrev=False)
    start.add_argument("--only", choices=list(BY_NAME), metavar="SERVICE",
                       help="one service: " + ", ".join(BY_NAME))
    start.add_argument("--json", action="store_true", help="the result as one JSON object")
    return p


def main(argv: Sequence[str], cfg: Config) -> int:
    args = parser().parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    try:
        return start(args, cfg)
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
    finally:
        launch.end_children()


def start(args: argparse.Namespace, cfg: Config) -> int:
    began, waited, results, notes, error = time.time(), None, [], [], None
    show = (lambda result: None) if args.json else show_service
    try:
        with Lock(cfg.lock_file, "start", cfg.lock_wait_s, say) as lock:
            waited = lock.waited
            drained = services.remove_leftover_drain(cfg)
            if drained:
                notes.append({"kind": "leftover-drain", "text": drained})
            results = services.start(cfg, os.environ, args.only, show)
        code = EXIT_NOT_READY if any(r.ready is False for r in results) else EXIT_READY
        # Part 2 of U4 adds its notes here: the graph of each ccg system (from `graphs` of
        # ccg-database), sessions that may need to reconnect, memory, the model server.
    except Busy as exc:
        code, waited, error = EXIT_BUSY, exc.waited, f"{exc}; nothing was done"
    except OSError as exc:
        code, error = EXIT_NOT_READY, f"cannot use {exc.filename}: {exc.strerror}"
    if args.json:
        print(json.dumps({
            "schema": SCHEMA, "command": "start", "exit": code, "startedAt": round(began, 3),
            "finishedAt": round(time.time(), 3), "waited": waited, "error": error,
            "services": [r.to_dict() for r in results], "notes": notes}))
    else:
        for note in notes:
            print(f"note: {note['text']}")
        if waited and not error:
            print(f"note: waited {waited['seconds']:.0f} s for: {', '.join(waited['for'])}")
    if error:
        say(error)
    return code


def say(text: str) -> None:
    print(f"dev-env: {text}", file=sys.stderr, flush=True)


def show_service(r: services.Result) -> None:
    if r.ready is None:
        word, rest = r.reason, []
    elif r.ready:
        word = services.RUNNING if r.outcome == services.RUNNING else "ready"
        rest = [r.address]
    else:
        word, rest = "not ready", [r.address, r.reason]
    text = "  ".join([f"{BY_NAME[r.name].title:<15}", f"{word:<15}", *filter(None, rest)]).rstrip()
    lines = [text, *(f"    | {ln}" for ln in r.log_tail)]
    if r.ready is False and r.log and r.log_tail:
        lines.append(f"    log: {r.log}")
    print("\n".join([*lines, *(f"    note: {n}" for n in r.notes)]), flush=True)
