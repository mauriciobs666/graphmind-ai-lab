"""What every live script does before, between and after its conversations: the start checks, the
expected model, and the money rules of `paid_run.py`. The scripts add their own arguments.

    script.py … --expect-model anthropic/claude-haiku-5-5 --budget 14.50 --ws WS --graph-port PORT \\
                --record TURN_RECORD                                                 a paid model
    script.py … --expect-model lmstudio/… --local-model --ws WS --graph-port PORT \\
                --record TURN_RECORD                                                 one on this machine

No run plays in the owner's demo (workspace `demo`, database port 6379), and none takes a budget over
US$15. The one exception is `load_demo.py` on a model of this machine.

A run on a model of this machine costs nothing and is not counted, so it has no budget; a model with
a price is refused, and the run stops if the spending record grows all the same. `--dry-run` is for a stub model with a price and a test
spending record. What is spent is noted beside the script's output, in the folder `OUT.money`.
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import paid_run
from paid_run import Journal, Money, SpendBook, Stop
from shop_client import Graph, GraphError, Shop, http_request


def add_server_arguments(ap: argparse.ArgumentParser) -> None:
    env = os.environ.get
    ap.add_argument("--record", type=Path, default=env("FALKORCHAT_TURN_RECORD"), help="the server's turn record")
    ap.add_argument("--ws", default=env("FALKORCHAT_WS_ID"), help="the workspace of the server")
    ap.add_argument("--graph-host", default=env("FALKORDB_HOST") or "127.0.0.1")
    ap.add_argument("--graph-port", type=int, default=env("FALKORDB_PORT"))
    ap.add_argument("--expect-model", metavar="REF", help="provider/model; any other one ends the run")
    ap.add_argument("--budget", metavar="USD", help="of the record's whole total, not of this run")
    ap.add_argument("--dry-run", action="store_true", help="on the stub model and a test spending record")
    ap.add_argument("--cause", help="with --resume, after a stop for a cause: what it was")


def add_arguments(ap: argparse.ArgumentParser) -> None:
    add_server_arguments(ap)
    ap.add_argument("--local-model", action="store_true", help="the model runs on this machine and costs nothing")


#: The provider that runs on this machine (falkor-chat/config/opencode.example.json) and costs nothing.
LOCAL_PROVIDER = "lmstudio/"


def _to_stderr(text: str) -> None:
    print(text, file=sys.stderr)                    # standard output is for what the script measured


def refuse_demo(a: argparse.Namespace) -> None:
    if a.ws == "demo" or a.graph_port == 6379:
        raise Stop("refused", f"ws:{a.ws} on port {a.graph_port} is the owner's demo or its database: a run needs a "
                              "workspace of its own on a test database (--ws, --graph-port)")


def check_model(graph: Any, a: argparse.Namespace) -> None:
    chosen = graph.model()
    if chosen != a.expect_model:
        raise Stop("refused", f"the shop's model in ws:{a.ws} is {chosen or 'not chosen'}, not {a.expect_model}: "
                              "see falkor-chat/scripts/set_shop_model.sh")


def check_record(a: argparse.Namespace) -> None:
    if a.record is None:
        raise Stop("refused", "no turn record: set FALKORCHAT_TURN_RECORD as for the server, or --record")


def start_paid(a: argparse.Namespace, request=None, graph=None, say=_to_stderr) -> tuple[SpendBook, Any, Shop, Any, dict]:
    """Every check a run needs before its first call: `(record, price, shop, graph, code)`."""
    missing = [name for name, value in (("--expect-model", a.expect_model), ("--budget", a.budget), ("--ws", a.ws),
                                        ("--graph-port", a.graph_port)) if not value]
    if missing:
        raise Stop("refused", f"{', '.join(missing)} must be given")
    refuse_demo(a)
    if not a.dry_run and paid_run.nanos(a.budget) > paid_run.HIGHEST_BUDGET:
        raise Stop("refused", f"--budget {a.budget}: more than {paid_run.usd(paid_run.HIGHEST_BUDGET)} needs the owner's approval")
    check_record(a)
    book = SpendBook(None, dry_run=a.dry_run)
    server = paid_run.check_server(a.record, book, a.base_url)
    overlay = paid_run.overlay_in_use()
    if not a.dry_run:
        paid_run.check_code(server["commit"], overlay)
    price = paid_run.price_of(a.expect_model)
    graph = graph or Graph(a.graph_host, a.graph_port, a.ws)
    check_model(graph, a)
    shop = Shop(request or http_request(a.base_url), presenter_key=os.environ.get(
        "FALKORCHAT_STOREFRONT_PRESENTER_KEY", ""))
    shop.spend()                        # refuses a wrong or missing presenter key before anything is noted
    say(f"plays in ws:{a.ws} on {a.graph_host}:{a.graph_port}, shop at {a.base_url} (process {server['processId']}); "
        f"{book.path} has {paid_run.usd(book.read().total)}, the budget is {paid_run.usd(paid_run.nanos(a.budget))}")
    return book, price, shop, graph, paid_run.code_of(server, overlay, compared=not a.dry_run)


class LiveRun:
    """The rules around the conversations of a script that has no turn record of its own to read."""

    def __init__(self, a: argparse.Namespace, *, resume: bool, request=None, graph=None, demo: bool = False):
        """`demo`: this script may also be used in the owner's demo, on a model that is free."""
        self.model, self.visitors, self.turns, self.failed = a.expect_model, [], 0, 0
        self.money, self._journal, self._record = None, None, a.record
        if a.local_model:
            if not (a.expect_model and a.ws and a.graph_port):
                raise Stop("refused", "--expect-model, --ws, --graph-port must be given")
            if not demo:
                refuse_demo(a)
                check_record(a)
            self.graph = graph or Graph(a.graph_host, a.graph_port, a.ws)
            self._check_free(a)
            check_model(self.graph, a)
            self._before = self._recorded()
            self._check_workspace(request or http_request(a.base_url))
            return
        book, price, shop, self.graph, code = start_paid(a, request, graph)
        self._journal = Journal(Path(f"{a.out}.money").absolute() / "runner.jsonl")
        try:
            self.money = Money(book, self._journal, model=a.expect_model, budget=paid_run.nanos(a.budget),
                               counting=shop.spend, price=price)
            self.money.open(resume=resume, cause=a.cause)
            self._journal.write("code", **code)
            self._check_workspace(shop.request)
            self.money.give_up_open()           # a killed script begins its next conversation anew
            if self.money.step_due:
                self.money.stop_at_step()
        except BaseException:
            self.close()
            raise

    def _check_free(self, a: argparse.Namespace) -> None:
        """No call of this run costs anything, as far as that can be known before the first one."""
        server = a.record and paid_run.running_server(a.record, a.base_url)
        if server and server["testRecord"]:
            raise Stop("refused", "the server uses a test spending record: use --dry-run")
        if server:
            paid_run.check_same_record(server, paid_run.spend.db_path_from_env())
        if paid_run.known_price(a.expect_model) is not None:
            raise Stop("refused", f"{a.expect_model} has a price, so it is a paid model: give --budget, not --local-model")
        if not a.expect_model.startswith(LOCAL_PROVIDER):
            raise Stop("refused", f"{a.expect_model} has no known price and is not one of {LOCAL_PROVIDER}…, so nobody "
                                  "would see what it costs")

    def _check_workspace(self, request) -> None:
        """Does the server put its visitors into the graph that is looked at here?"""
        status, body = request("POST", "/session", None, {"displayName": "Start check", "language": "en"})
        if status != 200:
            raise Stop("again", f"a visitor cannot join ({status or 'no answer'})")
        if self.graph.thread(body["participantId"]) is None:
            raise self._stop("a visitor who just joined is not in this workspace graph: the server uses another "
                             "database or workspace")

    def _stop(self, text: str) -> Stop:
        return self.money.stop("cause", text) if self.money else Stop("cause", text)

    def close(self) -> None:
        if self.money is not None:
            self.money.close()
        if self._journal is not None:
            for note in paid_run.notes(self._journal.rows):
                _to_stderr(note)
            self._journal.close()

    def __enter__(self) -> LiveRun:
        return self

    def __exit__(self, kind, *_rest) -> None:
        if kind is None and self._journal is not None:
            self._journal.write("finished")
        self.close()

    @staticmethod
    def _recorded() -> tuple[int, int]:
        """The record's total and its number of calls, where there is a record."""
        path = paid_run.spend.db_path_from_env()
        try:
            now = paid_run.spend.SpendRecord(path).read()
            return now.total, now.calls
        except paid_run.spend.SpendRecordMissingError:
            return 0, 0
        except paid_run.spend.SpendRecordError as error:
            raise Stop("refused", f"the spending record cannot be read: {error}") from error

    def first_alone(self, play: Callable[[], Any]) -> None:
        """Before a load run on a model of this machine: one turn, so that a paid model that answers
        all the same is found out by its first calls."""
        if self.money is None:
            play()
            self.check_nothing_spent("the first visitor")

    def check_nothing_spent(self, name: str) -> None:
        if self._recorded() != self._before:
            raise Stop("cause", f"{name}: the spending record grew, so {self.model} is no model of this machine")

    def watch(self, writer):
        """`writer`, noting each visitor and turn that a script writes down."""
        run = self

        class Watching:
            def write(self, record: dict) -> None:
                if record.get("type") == "turn":
                    run.saw(record["participantId"], turns=1, failed=int(bool(record.get("dead_turn"))))
                writer.write(record)
        return Watching()

    def saw(self, visitor: str, *, turns: int, failed: int = 0) -> None:
        if visitor not in self.visitors:
            self.visitors.append(visitor)
        self.turns, self.failed = self.turns + turns, self.failed + failed

    def conversation(self, name: str, turns: int, play: Callable[[], Any], *, load: bool = False) -> Any:
        """Plays one conversation, or several at once, of `turns` turns in all."""
        if self.money:
            again = sum(r["event"] == "begin" and r["conversation"].partition(" ")[0] == name for r in self._journal.rows)
            name += f" ({again + 1})" if again else ""      # a trial that a kill cut off, once more
            if load:
                self.money.before_load(turns)
            self.money.begin(name, turns)
        self.visitors.clear()
        begun = os.path.getsize(self._record) if self.money else 0
        result = play()
        self._check_models(name)
        if self.money:
            with open(self._record, "rb") as file:
                file.seek(begun)
                others = paid_run.other_reported(
                    [json.loads(line) for line in file.read().split(b"\n") if line.strip()], self.model)
            if others:
                raise self.money.stop("cause", f"{name}: {paid_run.other_reported_text(others, self.model)}")
        if self.money:
            try:
                self.money.end(name, None)
            except Stop as stop:
                raise Stop(stop.kind, f"{stop}\n{self.turns} turns done in this start, {self.failed} failed") from stop
        else:
            self.check_nothing_spent(name)
        return result

    def _check_models(self, name: str) -> None:
        steps = [step for visitor in self.visitors for step in self.graph.step_models(self.graph.thread(visitor) or "none")]
        others = sorted({model for _status, model in steps if model not in (None, self.model)})
        if others or not any(model == self.model for _status, model in steps):
            raise self._stop(f"{name}: {', '.join(others) or 'no model'} answered instead of {self.model}")


def exit_code(work: Callable[[], int], say=print) -> int:
    """Runs a script's work; a `Stop` is printed and becomes its exit code."""
    try:
        return work()
    except (Stop, GraphError) as error:
        kind = error.kind if isinstance(error, Stop) else "again"
        say(f"\nstopped ({kind}): {error}")
        return paid_run.EXIT_CODES[kind]
