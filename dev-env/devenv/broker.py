"""ccg's broker, through its own entry point only (plan 3.2, 3.3, 3.5): `cpg/infra/ccg-broker.sh start|status|stop`.

The contract is in cpg/ccg/broker/control.py. Of the first line only the fields below are used, each checked; the
second one is foreign text for the owner. Everything else, its error output included, is dropped unseen: neither
shown nor written to a log. The entry point would also stop a broker of another checkout, so whose it is is read
from the process before each question that does something.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from devenv import launch, units
from devenv.config import Config
from devenv.identity import Process
from devenv.text import quoted
from devenv.tools import NoAnswer

MODULE = "ccg.broker.server"
FIELDS = ("state", "socket", "hosted", "reason", "open", "cut", "settings", "guard")
STATES = {"start": {0: ("started", "already-running"), 4: ("not-ready",)},
          "status": {0: ("running",), 3: ("not-running",)},
          "stop": {0: ("stopped", "not-running"), 5: ("still-stopping", "not-stopped")}}
VALUES = {"settings": ("applied", "not-applied", "not-set-up", "unsafe", "invalid", "unknown", "-"),
          "guard": ("ok", "missing", "changed", "unknown", "-")}
STILL_STARTING, STARTING, BUSY = "still-starting", "starting", "busy"
ONE_START_S = 10     # a `start` gives up after this, while the broker goes on

_COUNT = re.compile(r"[0-9]{1,9}|unknown|-", re.ASCII)
_REASON = re.compile(r"[a-z0-9-]{1,40}")
_ADDRESS = re.compile(r"/[A-Za-z0-9_.~%/+@:-]{1,300}")


@dataclass(frozen=True)
class Reply:
    verb: str
    code: int
    state: str
    address: str | None      # percent-encoded, as it came
    hosted: str
    reason: str
    open: str
    cut: str
    settings: str
    guard: str
    todo: str = ""           # its second line, foreign text: show it with `advice`

    @property
    def calls(self) -> int | None:
        """The open calls; None: not known, which is never zero."""
        return int(self.open) if self.open.isdigit() else None

    @property
    def answers(self) -> bool:
        """The broker itself has answered: its process alone proves nothing."""
        return self.code == 0 and self.hosted in ("on", "off") and self.calls is not None


def read(verb: str, code: int, out: str) -> Reply | None:
    """None: not the answer that belongs to this verb and exit code, so nothing is known."""
    first, second = (*out.split("\n"), "", "")[:2]
    pairs = [word.partition("=")[::2] for word in first.split(" ")]
    got = {name: value for name, value in pairs if name in FIELDS}
    if [name for name, _ in pairs if name in FIELDS] != list(FIELDS):
        return None
    if got["state"] not in STATES[verb].get(code, ()) or got["hosted"] not in ("on", "off", "unknown", "-") \
            or not (_COUNT.fullmatch(got["open"]) and _COUNT.fullmatch(got["cut"])):
        return None
    if not _REASON.fullmatch(got["reason"]):
        got["reason"] = "unknown"
    for name, known in VALUES.items():
        if got[name] not in known:
            got[name] = "unknown"
    address = got.pop("socket")
    return Reply(verb, code, address=address if _ADDRESS.fullmatch(address) else None, todo=second.strip(), **got)


def ask(cfg: Config, environ: Mapping[str, str], verb: str, limit_s: float) -> Reply:
    """NoAnswer or launch.TooSlow: nothing is known, and for a start or stop not even whether it was done."""
    what = launch.broker(cfg, environ, verb)
    try:
        if verb == "start" and units.has_manager(what.env):  # a control group that outlives the caller's
            done = launch.in_scope(cfg, what, limit_s)
        else:
            done = launch.as_child(what, limit_s, log=False)
    except launch.TooSlow:
        raise launch.TooSlow(f"its entry point did not end within {limit_s:.0f} s") from None
    except OSError as exc:
        raise NoAnswer(f"its entry point cannot be run: {exc.strerror}") from None
    reply = read(verb, done.returncode, done.stdout)
    if not reply:
        raise NoAnswer(f"its answer cannot be read (exit status {done.returncode})")
    return reply


# For the owner

def advice(reply: Reply | None) -> list[str]:
    """Its second line. It can hold a command that only the owner runs, such as the setup of the key."""
    if not reply or not reply.todo:
        return []
    return [f"for the owner (an agent shows it to him, and runs none of it by itself): {quoted(reply.todo, 1200)}"]


def notes(reply: Reply) -> list[str]:
    said = []
    if reply.code == 0:
        said = ["hosted use is on" if reply.hosted == "on" else
                f"hosted use is off: {quoted(reply.reason)}" if reply.hosted == "off" else
                "whether hosted use is on is not known"]
        if reply.settings not in ("applied", "-"):
            said.append(f"ccg's settings: {reply.settings}")
        if reply.guard not in ("ok", "-"):
            said.append(f"the guard of the saved key: {reply.guard}")
    return ["; ".join(said)] * bool(said) + advice(reply)


# Whose it is

WHOSE = "whose it is cannot be told"


def brokers(cfg: Config, address: str | None = None) -> tuple[list[Process], list[Process]]:
    """This user's brokers: those of this checkout, and the others. One that was given a socket of its own is
    neither, unless that is `address`, the one that the entry point named. By the command line alone: the
    kernel shows nothing else of a broker that holds the key."""
    ours, others = [], []
    for p in _running():
        given, wanted = _socket(p.argv), cfg.broker_socket or unquote(address or "")
        at_the_address = wanted and os.path.normpath(given) == os.path.normpath(wanted) if given is not None \
            else not cfg.broker_socket
        if at_the_address:
            (ours if _of_this_checkout(cfg, p) else others).append(p)
    return ours, others


def _of_this_checkout(cfg: Config, p: Process) -> bool:
    return os.path.realpath(os.path.dirname(p.argv[0])) == os.path.realpath(cfg.broker_entry.parents[1] / ".venv/bin")


def not_known_whose(cfg: Config, address: str | None, now: Look, ours: Sequence[Process]) -> str:
    """Why the broker that the entry point would act on is not known to be this checkout's, or "". Without
    its address, one of another checkout at a socket of its own could be the one."""
    if now.reply and now.reply.code == 0 and not ours:
        return WHOSE
    hidden = [p for p in _running() if _socket(p.argv) is not None and not _of_this_checkout(cfg, p)]
    return f"it does not tell its address, and {WHOSE}" if hidden and not address and not cfg.broker_socket else ""


def _running() -> Iterator[Process]:
    """All brokers of this user."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.stat(f"/proc/{pid}").st_uid != os.getuid():
                continue
            argv = tuple(os.fsdecode(a) for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1])
        except (FileNotFoundError, ProcessLookupError):  # it has ended; any other error is no answer
            continue
        if _is_broker(argv):
            yield Process(int(pid), os.getuid(), argv, {}, "")


def _is_broker(argv: Sequence[str]) -> bool:
    """`<python> <options> -m ccg.broker.server ...`, as control.py has it."""
    if not argv or not os.path.basename(argv[0]).startswith("python") or "-m" not in argv:
        return False
    at = argv.index("-m")
    return all(a.startswith("-") for a in argv[1:at]) and argv[at + 1:at + 2] == (MODULE,)


def _socket(argv: Sequence[str]) -> str | None:
    for i, word in enumerate(argv):
        if word == "--socket":
            return "".join(argv[i + 1:i + 2])
        if word.startswith("--socket="):
            return word.removeprefix("--socket=")
    return None


def elsewhere(others: Sequence[Process]) -> str:
    """To go before "is left alone", or ""."""
    if not others:
        return ""
    checkout = others[0].argv[0].partition("/cpg/.venv/")[0]
    return (f"it runs from another checkout of this repository, {quoted(checkout, 300)} "
            f"(process {others[0].pid}), and ")


# What is there

RUNNING, DOWN, COMING, ELSEWHERE, NOT_YET, UNKNOWN = \
    "running", "down", "coming or going", "elsewhere", "not yet", "unknown"


@dataclass(frozen=True)
class Look:
    kind: str
    what: str = ""                   # for the owner, when it does not simply run or not run
    reply: Reply | None = None
    process: Process | None = None   # ours


def look(cfg: Config, environ: Mapping[str, str], limit_s: float) -> Look:
    """It only asks, and not one of another checkout. DOWN is proven; whatever is not is UNKNOWN."""
    ours, others = brokers(cfg)
    if others:
        return Look(ELSEWHERE, elsewhere(others))
    if not os.path.isfile(cfg.broker_entry):
        return Look(UNKNOWN, f"its entry point is missing, and process {ours[0].pid} still runs",
                    process=ours[0]) if ours else Look(NOT_YET)
    try:
        reply = ask(cfg, environ, "status", limit_s)
    except (NoAnswer, launch.TooSlow) as exc:
        return Look(UNKNOWN, f"it cannot be told whether it runs: {exc}")
    ours, others = brokers(cfg, reply.address)
    if others:
        return Look(ELSEWHERE, elsewhere(others))
    process = ours[0] if len(ours) == 1 else None
    if reply.code == 0 and not ours:
        return Look(UNKNOWN, f"it runs, and {WHOSE}", reply)
    if reply.code == 0:
        return Look(RUNNING, "" if reply.answers else "it runs, and does not answer", reply, process)
    if reply.reason == STARTING:
        return Look(COMING, "it is starting or stopping", reply, process)
    if reply.reason != "-" or reply.calls != 0:
        return Look(UNKNOWN, f"it cannot be told whether it runs: {quoted(reply.reason)}", reply, process)
    if ours:
        return Look(UNKNOWN, f"nothing answers for it, and process {ours[0].pid} still runs", reply, process)
    return Look(DOWN, reply=reply)
