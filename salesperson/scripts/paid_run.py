"""The money rules of every live script that calls a paid model (`docs/plans/cyber-storefront.md`
§3.9, §3.10). Used by `agent_run.py`, `load_demo.py`, `language_salience_probe.py`,
`refire_probe.py` and `routing_smoke.py`; it is no program of its own.

- `SpendBook` reads the shop's spending record. A paid run is refused on a test record, a dry
  run on any other, before the file is opened.
- `check_server` compares the last `server` line of the turn record with the running processes
  and with that spending record.
- `Money` decides whether a conversation may start, and checks it afterwards. What it knows is
  in a `Journal` on disk, written before the money can be spent, so a run that was killed goes
  on with what it had spent. A second file, `RECORD.runner.jsonl` beside the spending record, is
  shared by all runs that count in it: it keeps two of them from running at once, and knows
  which US$5 steps were reported, whatever folder the next run uses.

Every refusal is a `Stop`. Its `kind` says how to go on; `EXIT_CODES` is what a script exits with:

    refused  2  nothing was started: see the message
    step     3  a US$5 step was reached: read the report, then the same command with --resume
    budget   4  the next conversation or batch could pass --budget: this run is over
    cause    5  something is wrong: find out what, then --resume --cause "what it was"
    again    6  the server did not answer: start it again, then --resume

All amounts in here are whole billionths of a dollar, as in the record. Stdlib only.
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SERVER_PACKAGE = REPO / "falkor-chat/server/falkorchat"
#: What a paid run must find as committed: the server, its scripts with the catalogue they seed, and
#: the runner with its texts.
CODE = ("falkor-chat/server", "falkor-chat/scripts", "salesperson/scripts")
EXIT_CODES = {"refused": 2, "step": 3, "budget": 4, "cause": 5, "again": 6}

#: What one turn costs at most by the plan's assumption: 6 calls of 8,000 and 1,500 tokens.
UPPER_CALLS, UPPER_INPUT, UPPER_OUTPUT = 6, 8_000, 1_500
#: A batch must fit with this margin (method note §8), written as a ratio of whole numbers.
BATCH_MARGIN = (12, 10)


def load_by_path(name: str, path: Path):
    """A module of the server that uses only the standard library."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


spend = load_by_path("shop_spend", SERVER_PACKAGE / "spend.py")
USD = spend.NANOS_PER_USD
STEP = 5 * USD
#: More than this needs the owner's approval, so no paid run takes a larger `--budget`.
HIGHEST_BUDGET = 15 * USD
LOCK_WAIT_S = 5.0


class Stop(Exception):
    """The run ends here. The text says why, and what has to happen first."""

    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind = kind


def nanos(usd: Any) -> int:
    """`14.50`, as typed, in billionths of a dollar."""
    try:
        amount = Decimal(str(usd))
        if amount.is_finite() and amount > 0:
            return int(amount * USD)
    except InvalidOperation:
        pass
    raise Stop("refused", f"not an amount in US dollars: {usd!r}")


def usd(amount: int) -> str:
    """At least two decimals, and as many as it takes to be exact."""
    whole = f"{Decimal(amount) / USD:.9f}".rstrip("0")
    places = len(whole.partition(".")[2])
    return f"US${whole}{'0' * (2 - places)}"


def _calls(number: int, what: str = "") -> str:
    return f"{number} call{'' if number == 1 else 's'}{what}"


# --- the spending record and the server ------------------------------------------------------

@dataclass(frozen=True)
class Reading:
    total: int
    calls: int
    unknown: int
    highest: int | None


class SpendBook:
    """The spending record this run is counted in. Read only."""

    def __init__(self, path: str | Path | None, *, dry_run: bool):
        self.path = str(path or spend.db_path_from_env())
        self.dry_run = dry_run
        test = spend.is_test_record(self.path)
        if test and not dry_run:
            raise Stop("refused", f"{self.path} is a test spending record: a paid run needs the real one "
                                  "(FALKORCHAT_SPEND_DB). For a run on the stub model use --dry-run")
        if dry_run and not test:
            raise Stop("refused", f"{self.path} is a real spending record: a dry run needs one whose name ends "
                                  f"in {spend.TEST_SUFFIX} (FALKORCHAT_SPEND_DB)")
        self._record = spend.SpendRecord(self.path)

    def read(self) -> Reading:
        try:
            now = self._record.read()
        except spend.SpendRecordError as error:
            raise Stop("refused", f"the spending record cannot be read: {error}") from error
        return Reading(now.total, now.calls, now.unknown_calls, now.highest_cost)


def overlay_in_use() -> Path:
    """The model settings of the shop, found as `start_demo.sh` finds them
    (falkor-chat/scripts/shlib/model_overlay.sh)."""
    own = Path(os.environ.get("HOME") or "/nowhere") / ".config/graphmind-ai-lab/models.json"
    if os.environ.get("FALKORCHAT_MODEL_CONFIG"):
        return Path(os.environ["FALKORCHAT_MODEL_CONFIG"])
    return own if os.path.lexists(own) else REPO / "falkor-chat/config/models.json"


def known_price(model: str, config: str | Path | None = None):
    """The price of `model` by the shop's own rule: the overlay's, else the constant, else None."""
    path = Path(config or overlay_in_use())
    try:
        settings = json.loads(path.read_text(encoding="utf-8")).get("models", {}).get(model, {})
    except (OSError, ValueError, AttributeError) as error:
        raise Stop("refused", f"the model settings {path} cannot be read: {error}") from error
    return spend.price_for(model, settings)


def price_of(model: str, config: str | Path | None = None):
    price = known_price(model, config)
    if price is None:
        raise Stop("refused", f"{model} has no known price, so its calls could not be counted. Set "
                              f"models.\"{model}\".price in {config or overlay_in_use()}")
    return price


def _process_started(pid: int) -> int | None:
    """When the running process `pid` started, in UTC milliseconds; None if there is none."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()
        boot = re.search(r"^btime (\d+)$", Path("/proc/stat").read_text(encoding="utf-8"), re.MULTILINE)
    except OSError:
        return None
    if fields[0] in "ZX":
        return None
    return int(boot[1]) * 1000 + int(fields[19]) * 1000 // os.sysconf("SC_CLK_TCK")


def last_server_line(record: str | Path) -> dict:
    last = None
    try:
        with open(record, encoding="utf-8") as lines:
            for text in lines:
                if '"server"' in text:
                    try:
                        row = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict) and row.get("event") == "server":
                        last = row
    except OSError as error:
        raise Stop("refused", f"no turn record at {record} ({error.strerror}): start the server with "
                              "FALKORCHAT_TURN_RECORD set to it") from error
    if last is None:
        raise Stop("refused", f"{record} has no server line: start the server with FALKORCHAT_TURN_RECORD set to it")
    return last


def check_code(commit: str | None, overlay: Path) -> None:
    """Before a paid run: the server's code, the seeds with the catalogue, and the model settings
    in use are those of the commit the server names, so the numbers can be traced to a version."""
    if not commit:
        raise Stop("refused", "the server does not name its commit")

    def git(*words: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(REPO), *words], capture_output=True, check=check)
    try:
        lines = git("status", "--porcelain", "--", *CODE).stdout.decode().splitlines()
        changed = [line[3:] for line in lines]
        changed += git("diff", "--name-only", commit, "HEAD", "--", *CODE).stdout.decode().split()
        settings = Path(os.path.realpath(overlay))
        if not settings.is_relative_to(os.path.realpath(REPO)):
            raise Stop("refused", f"the model settings {overlay} are in no commit, so nobody could name them later: "
                                  "start the server and this run with FALKORCHAT_MODEL_CONFIG set to a committed file")
        name = settings.relative_to(os.path.realpath(REPO))
        committed = git("show", f"{commit}:{name}", check=False)
        if committed.returncode or committed.stdout != settings.read_bytes():
            changed.append(str(name))
    except (OSError, subprocess.CalledProcessError) as error:
        raise Stop("refused", f"the code cannot be compared with commit {commit}: {error}") from error
    if changed:
        raise Stop("refused", f"these files differ from commit {commit}, which the server names: {', '.join(changed)}. "
                              "Commit them and start the server again")


def code_of(server: dict, overlay: Path, *, compared: bool) -> dict:
    """What the journal keeps at each start, so that a reviewer can name the code of a run."""
    try:
        text = overlay.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        raise Stop("refused", f"the model settings {overlay} cannot be read: {error}") from error
    return {"commit": server["commit"], "compared": compared, "serverProcess": server["processId"],
            "serverStarted": server["time"], "overlay": str(overlay), "overlayText": text}


_DATED = r"[-@]\d{4}-?\d{2}-?\d{2}"


def other_reported(rows: list[dict], model: str) -> list[str | None]:
    """The names of other models that the provider gave in `answer` lines. Only a date may be the
    difference: `claude-x` is an alias of `claude-x-20260930`. None: it answered without a name."""
    asked = model.partition("/")[2]

    def same(name: str | None) -> bool:
        return name is not None and bool(
            name == asked or re.fullmatch(re.escape(asked) + _DATED, name) or re.fullmatch(re.escape(name) + _DATED, asked))
    names = [r.get("reportedModel") for r in rows if r["event"] == "answer" and r["model"] is not None]
    return [name for name in dict.fromkeys(names) if not same(name)]


def other_reported_text(names: list[str | None], model: str) -> str:
    return f"the provider says that {', '.join(repr(n) if n else 'an unnamed model' for n in names)} answered, not {model}"


def running_server(record: str | Path, base_url: str) -> dict:
    """The last `server` line, if it belongs to a running process that answers at `base_url`."""
    line = last_server_line(record)
    started = _process_started(line["processId"])
    # A process that is younger than the line only got the number of the one that wrote it.
    if started is None or started > line["time"] + 2_000:
        raise Stop("refused", f"the server that wrote {record} last (process {line['processId']}) is not running")
    check_address(line["processId"], base_url)
    return line


def check_server(record: str | Path, book: SpendBook, base_url: str) -> dict:
    """The running server that answers at `base_url`, if it counts in `book`."""
    line = running_server(record, base_url)
    if bool(line["testRecord"]) != book.dry_run:
        raise Stop("refused", "the server uses a " + (
            "real spending record: no dry run on it" if book.dry_run else "test spending record: no paid run on it"))
    check_same_record(line, book.path)
    return line


def check_same_record(server: dict, path: str) -> None:
    theirs = server["spendingRecord"]
    if theirs is None or os.path.realpath(theirs) != os.path.realpath(path):
        raise Stop("refused", f"the server counts in another spending record: {theirs}, not {path}")


def check_address(process: int, base_url: str) -> None:
    """Is it this process that answers at `base_url`? The turn record names the process; the
    address is what the visitors' messages are sent to."""
    try:
        url = urllib.parse.urlsplit(base_url)
        host, port = url.hostname, url.port or 80
    except ValueError:
        host, port = None, 0
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise Stop("refused", f"{base_url} is not an address of this machine such as http://127.0.0.1:8000, so nobody "
                              "can tell whether the server of the turn record answers there")
    listening = set()
    for name in ("tcp", "tcp6"):
        try:
            rows = Path(f"/proc/net/{name}").read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for row in map(str.split, rows):
            address, _, at = row[1].rpartition(":")
            if row[3] == "0A" and int(at, 16) == port and (address.strip("0") == "" or address in _LOOPBACK):
                listening.add(f"socket:[{row[9]}]")
    if not listening:
        raise Stop("refused", f"nothing listens at {base_url}")
    theirs = set()
    try:
        for file in os.scandir(f"/proc/{process}/fd"):
            try:
                theirs.add(os.readlink(file.path))
            except OSError:
                continue                        # closed meanwhile
    except OSError:
        pass
    if not listening <= theirs:
        raise Stop("refused", f"another program than the server of the turn record (process {process}) answers at "
                              f"{base_url}: see --base-url and --record")


#: 127.0.0.1, ::1 and ::ffff:127.0.0.1 as /proc/net writes them.
_LOOPBACK = ("0100007F", "00000000000000000000000001000000", "0000000000000000FFFF00000100007F")


# --- the journal -----------------------------------------------------------------------------

class Journal:
    """A private file of the runner, one JSON object per line, each on disk before `write`
    returns. Holding it open keeps a second runner out."""

    def __init__(self, path: str | Path, *, wait: float | None = None, of: str = ""):
        self.path = Path(path)
        wait = LOCK_WAIT_S if wait is None else wait
        if Path(os.path.realpath(self.path)).is_relative_to(REPO):
            raise Stop("refused", f"{self.path.parent} is in the repository: a run holds chat texts and access "
                                  "tokens and belongs outside")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._file = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o600)
        until = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    os.close(self._file)
                    raise Stop("refused", f"another run is using {of or self.path.parent}") from None
                time.sleep(0.05)
        try:
            self.rows, self._cut = read_lines(self.path)
        except UnicodeDecodeError as error:
            self.close()
            raise Stop("refused", f"{self.path} cannot be read: {error}") from error

    def write(self, event: str, **values: Any) -> dict:
        row = {"event": event, "time": spend.now_ms(), **values}
        append(self._file, row, after_cut=self._cut)
        self._cut = False
        self.rows.append(row)
        return row

    def close(self) -> None:
        if self._file is not None:
            os.close(self._file)
            self._file = None


def read_lines(path: Path) -> tuple[list[dict], bool]:
    """The whole lines of a file, and whether its last one was cut off by a kill."""
    text = path.read_text(encoding="utf-8")
    rows = []
    for line in text.split("\n"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows, bool(text) and not text.endswith("\n")


def append(file: int, row: dict, *, after_cut: bool = False) -> None:
    data = (b"\n" if after_cut else b"") + json.dumps(row, ensure_ascii=False).encode() + b"\n"
    while data:
        data = data[os.write(file, data):]
    os.fsync(file)


def notes(rows: list[dict]) -> list[str]:
    """For the report: every cause that was given, with what it was given for, and every
    difference in the money that was let through."""
    out, stopped = [], "nothing had stopped the run"
    for row in rows:
        if row["event"] == "stop":
            stopped = row["text"].partition("\n")[0]
        elif row["event"] == "resumed" and row["cause"]:
            out.append(f"cause given: {row['cause']} (for: {stopped})")
        elif row["event"] == "end" and row["difference"]:
            out.append(f"accepted: {row['difference']}")
    return out


# --- the rules -------------------------------------------------------------------------------

class Money:
    """`open`, then for each conversation `begin`, `before_message` before each message, `end`.
    `counting` returns the body of `GET /presenter/spend`."""

    def __init__(self, book: SpendBook, journal: Journal, *, model: str, budget: int,
                 counting: Callable[[], dict], price: Any = None):
        self.book, self.journal, self.model, self.budget = book, journal, model, budget
        self.counting = counting
        self.price = price or price_of(model)
        self.dearest_turn = max((r["dearestTurn"] for r in self._rows("end")), default=0)
        self.shared: Journal | None = None

    def close(self) -> None:
        if self.shared is not None:
            self.shared.close()

    def _rows(self, event: str) -> list[dict]:
        return [row for row in self.journal.rows if row["event"] == event]

    # .. start and stop ........................................................................

    def open(self, *, resume: bool, cause: str | None = None) -> None:
        """Begin a run, or go on with one. The next part of it, after the journal line `finished`,
        needs no `--resume`. A `cause` allows the one thing that stopped the run, and no other."""
        if cause is not None and len(re.findall(r"\w", cause)) < 2:
            raise Stop("refused", f"--cause must say what it was, not {cause!r}")
        begun = self._rows("opened")
        done = max((n for n, r in enumerate(self.journal.rows) if r["event"] == "finished"), default=-1)
        in_the_middle = any(r["event"] in ("plan", "begin", "step") or (r["event"], r.get("kind")) == ("stop", "cause")
                            for r in self.journal.rows[done + 1:])
        if in_the_middle and not resume:
            raise Stop("refused", f"{self.journal.path.parent} holds a run that began: go on with --resume, "
                                  "or choose another folder")
        if resume and not begun:
            raise Stop("refused", f"nothing to resume in {self.journal.path.parent}")
        now, record = self.book.read(), os.path.realpath(self.book.path)
        if not begun:
            self._share(record)
            self.journal.write("opened", model=self.model, budget=self.budget, record=record, total=now.total)
            return
        had = max(r["total"] for r in self.journal.rows if "total" in r)
        if begun[0]["record"] != record:
            raise Stop("refused", f"this run counts in {begun[0]['record']}, not in {record} (FALKORCHAT_SPEND_DB)")
        if now.total < had:
            raise Stop("refused", f"{record} has {usd(now.total)}, but it had {usd(had)} before: it is not the same record")
        if begun[0]["model"] != self.model:
            raise Stop("refused", f"this run is one of {begun[0]['model']}, not of {self.model}")
        stops = [r for r in self.journal.rows if r["event"] in ("stop", "resumed")]
        if stops and stops[-1]["event"] == "stop" and stops[-1]["kind"] == "cause" and not cause:
            raise Stop("refused", f"the run stopped because: {stops[-1]['text']}\nFind out why, then go on with "
                                  "--resume --cause \"what it was\"")
        self._share(record)
        self.journal.write("resumed", cause=cause, budget=self.budget)

    def _share(self, record: str) -> None:
        """Take the file that all runs with this record share."""
        self.shared = Journal(f"{record}.runner.jsonl", of=record)

    def stop(self, kind: str, text: str) -> Stop:
        """The `Stop` to raise, noted in the journal first."""
        self.journal.write("stop", kind=kind, text=text)
        return Stop(kind, text)

    @property
    def _steps_reported(self) -> int:
        """None, if the shared file is new, lost or damaged: one stop too many is the smaller harm."""
        return max((r["steps"] for r in self.shared.rows if isinstance(r, dict) and isinstance(r.get("steps"), int)),
                   default=0)

    @property
    def step_due(self) -> bool:
        """Was a multiple of US$5 reached that nobody has been told of?"""
        return self.book.read().total // STEP > self._steps_reported

    def stop_at_step(self) -> None:
        now = self.book.read()
        self.journal.write("step", steps=now.total // STEP, total=now.total)
        self.shared.write("step", steps=now.total // STEP)
        raise Stop("step", f"the record has reached {usd(now.total // STEP * STEP).removesuffix('.00')}: "
                           f"{usd(now.total)} so far. Go on with --resume after the report was read")

    # .. what may still be spent ................................................................

    @property
    def _upper_call(self) -> int:
        return self.price.cost(UPPER_INPUT, UPPER_OUTPUT)

    @property
    def upper_turn(self) -> int:
        """What one turn may cost: the plan's assumption, or the dearest turn seen, if dearer."""
        return max(UPPER_CALLS * self._upper_call, self.dearest_turn)

    @property
    def highest(self) -> int:
        """What a call of unknown cost counts as."""
        return self.book.read().highest or self._upper_call

    def _spent(self) -> tuple[int, str]:
        """The record's whole total, with calls of unknown cost at the highest cost seen."""
        now = self.book.read()
        highest = self.highest
        text = usd(now.total)
        if now.unknown:
            text += f" and {_calls(now.unknown, ' of unknown cost')} at {usd(highest)} each"
        return now.total + now.unknown * highest, text

    def _must_fit(self, amount: int, what: str, limit: int | None = None, name: str = "the budget") -> None:
        limit = self.budget if limit is None else limit
        spent, text = self._spent()
        if spent + amount > limit:
            raise self.stop("budget", f"{what} could cost {usd(amount)} and pass {name} of {usd(limit).removesuffix('.00')}"
                                      f": the record has {text}")

    def before_batch(self, batch: int, *, turns: int, mean: int | None) -> None:
        """Method note §8: 1.2 x turns x the mean cost of a turn so far must fit."""
        times, by = BATCH_MARGIN
        self._must_fit(times * turns * (mean or self.upper_turn) // by, f"batch {batch} ({turns} turns)")

    def saw_turn(self, cost: float) -> None:
        """What a turn cost, in US dollars: the next one may cost as much, also in the same
        conversation."""
        self.dearest_turn = max(self.dearest_turn, round(cost * USD))

    def before_message(self) -> None:
        self._must_fit(self.upper_turn, "the next message")

    def before_load(self, turns: int) -> None:
        """A load run is not interrupted, so all of it must fit before the next US$5 step too."""
        self._must_fit(turns * self.upper_turn, "the load run")
        total = self.book.read().total
        self._must_fit(turns * self.upper_turn, "the load run", (total // STEP + 1) * STEP, "the next step")

    # .. one conversation .......................................................................

    def _started(self, name: str) -> dict | None:
        return next((r for r in self._rows("begin") if r["conversation"] == name), None)

    def ended(self, name: str) -> bool:
        return any(r["conversation"] == name for r in self._rows("end"))

    def give_up_open(self) -> None:
        """For a script that begins a conversation anew after a kill: the open ones end unchecked.
        What they cost is in the record's total, and so in the budget and the steps."""
        for name in [r["conversation"] for r in self._rows("begin")]:
            if not self.ended(name):
                self.journal.write("end", conversation=name, growth=None, calls=None, dearestTurn=self.dearest_turn,
                                   difference=f"{name}: given up after a kill, so its cost was not checked")

    def _accepted(self, name: str, wrong: str) -> bool:
        """Was a cause given for exactly this difference? Stops of another kind have a `key`."""
        at = max((n for n, r in enumerate(self.journal.rows) if r["event"] == "stop" and "key" not in r
                  and r.get("conversation") == name and r["text"] == wrong), default=len(self.journal.rows))
        return any(r["event"] == "resumed" and r["cause"] for r in self.journal.rows[at + 1:])

    def _check_counting(self) -> None:
        shown = self.counting()
        if shown.get("counting") is not True:
            raise self.stop("cause", "the server is not counting its calls (counting: "
                                     f"{json.dumps(shown.get('counting'))})")
        now = self.book.read()
        total = shown.get("total")
        if total is None or round(total * USD) != now.total or shown.get("unknownCalls") != now.unknown:
            raise self.stop("cause", f"the server shows {total} US dollars and {shown.get('unknownCalls')} unknown "
                                     f"calls, this record has {usd(now.total)} and {now.unknown}: it counts in "
                                     "another spending record, or something else is using the shop")

    def begin(self, name: str, turns: int) -> None:
        """Before the first call of a conversation of at most `turns` turns. For one that was
        begun before a kill, what the record had at its beginning stays."""
        self._check_counting()
        self._must_fit(turns * self.upper_turn, f"{name} ({turns} turns)")
        if self._started(name) is None:
            now = self.book.read()
            self.journal.write("begin", conversation=name, total=now.total, calls=now.calls, unknown=now.unknown)

    def end(self, name: str, costs: list[float | None] | None, *, broke_off: bool = False) -> None:
        """After its last reply. `costs` are those of its `answer` lines in the turn record,
        None for one of unknown cost; `costs=None` if the script has no turn record. Stops at a
        US$5 step, once the conversation is noted as checked. `broke_off`: the server went away
        during a turn, so a call may have a row and no answer."""
        begun, now = self._started(name), self.book.read()
        calls, growth = now.calls - begun["calls"], now.total - begun["total"]
        wrong = None
        if calls <= 0:
            wrong = f"{name}: the spending record gained no rows, so its calls were not counted"
        elif costs is not None:
            known = [round(cost * USD) for cost in costs if cost is not None]
            if sum(known) != growth:
                wrong = (f"{name}: its answers cost {usd(sum(known))}, but the spending record grew by "
                         f"{usd(growth)}: a line of the turn record is lost, or something else used the shop")
            elif calls != len(costs) and not broke_off:
                wrong = (f"{name}: the spending record has {_calls(calls)}, the turn record "
                         f"{len(costs)} answer{'' if len(costs) == 1 else 's'}: a line is lost")
        if wrong and not self._accepted(name, wrong):
            self.journal.write("stop", kind="cause", text=wrong, conversation=name)
            raise Stop("cause", wrong)
        self.journal.write("end", conversation=name, growth=growth, calls=calls, dearestTurn=self.dearest_turn,
                           difference=wrong)
        if self.step_due:
            self.stop_at_step()
