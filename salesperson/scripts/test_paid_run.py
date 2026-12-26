"""Offline tests for paid_run.py: the money rules of every live script. The spending records here
are files made in a temporary folder; "real" and "test" is their name only.

    python3 -m unittest salesperson/scripts/test_paid_run.py -v
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paid_run  # noqa: E402
from paid_run import Journal, Money, SpendBook, Stop, spend  # noqa: E402

HAIKU = "anthropic/claude-haiku-5-5"
USD = 1_000_000_000


def pay(path, *costs, status="known"):
    """One finished call per cost, in billionths of a dollar, as the server writes them."""
    entries = []
    for cost in costs:
        now = spend.now_ms()
        outcome = spend.Outcome(status, cost if status == "known" else None, 1, 1)
        entries.append(spend.Entry(os.urandom(8).hex(), HAIKU, now, outcome, now))
    spend.SpendRecord(path).write(entries)


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "spend.sqlite3"
        self.counting = True
        self.opened = []
        pay(self.path)

    def assertStops(self, kind, *words):
        test = self

        class Caught:
            def __enter__(self):
                return self

            def __exit__(self, _type, error, _trace):
                test.assertIsInstance(error, Stop, "it did not stop")
                test.assertEqual(error.kind, kind, str(error))
                for word in words:
                    test.assertIn(word, str(error))
                return True
        return Caught()

    def shown(self):
        now = spend.SpendRecord(self.path).read()
        return {"counting": self.counting, "total": now.total / USD, "unknownCalls": now.unknown_calls}

    def money(self, budget="14.50", *, resume=False, cause=None, out="run", dry_run=False):
        for before in self.opened:                  # the runner before this one is gone
            before.close()
            before.journal.close()
        journal = Journal(self.folder / out / "runner.jsonl")
        money = Money(SpendBook(self.path, dry_run=dry_run), journal, model=HAIKU,
                      budget=paid_run.nanos(budget), counting=self.shown)
        self.opened = [money]
        self.addCleanup(journal.close)
        self.addCleanup(money.close)
        money.open(resume=resume, cause=cause)
        return money


class RecordTests(Folder):
    def test_a_paid_run_is_refused_with_a_test_record(self):
        path = self.folder / "x.test.sqlite3"
        pay(path)
        with self.assertStops("refused", "test spending record"):
            SpendBook(path, dry_run=False)

    def test_a_dry_run_is_refused_on_a_real_record_before_it_is_read(self):
        path = self.folder / "none.sqlite3"
        with self.assertStops("refused", "dry run", ".test.sqlite3"):
            SpendBook(path, dry_run=True)
        self.assertFalse(path.exists())

    def test_a_link_with_a_test_name_to_a_real_record_is_refused_both_ways(self):
        link = self.folder / "l.test.sqlite3"
        link.symlink_to(self.path)
        for dry_run in (True, False):
            with self.assertStops("refused"):
                SpendBook(link, dry_run=dry_run).read()

    def test_a_missing_or_unreadable_record_refuses_and_creates_nothing(self):
        for name, content in (("missing.sqlite3", None), ("bad.sqlite3", "no database, just text " * 99)):
            path = self.folder / name
            if content:
                path.write_text(content)
            with self.assertStops("refused", "spending record"):
                SpendBook(path, dry_run=False).read()
            self.assertEqual(path.exists(), content is not None)

    def test_the_path_is_the_shops_own_setting(self):
        with mock.patch.dict(os.environ, FALKORCHAT_SPEND_DB=str(self.path)):
            self.assertEqual(SpendBook(None, dry_run=False).path, str(self.path))


class PriceTests(Folder):
    def test_the_constant_the_overlay_and_no_price(self):
        overlay = self.folder / "models.json"
        overlay.write_text(json.dumps({"models": {"stub/a": {"price": {"input": 3, "output": 7}},
                                                  "stub/b": {}, HAIKU: {"timeout": 60}}}))
        self.assertEqual(paid_run.price_of(HAIKU, overlay).cost(1_000_000, 0), 500_000_000)  # over 100,000: long
        self.assertEqual(paid_run.price_of(HAIKU, overlay).cost(10_000, 0), 1_000_000)
        self.assertEqual(paid_run.price_of("stub/a", overlay).cost(1_000_000, 0), 3 * USD)
        with self.assertStops("refused", "stub/b", "price"):
            paid_run.price_of("stub/b", overlay)
        with self.assertStops("refused", "models.json"):
            paid_run.price_of(HAIKU, self.folder / "nowhere" / "models.json")

    def test_the_upper_cost_of_a_turn_is_the_one_of_the_plan(self):
        self.assertEqual(self.money().upper_turn, 9_300_000)     # US$0.0093, plan §4

    def test_a_dearer_turn_raises_the_upper_cost(self):
        money = self.money()
        money.begin("c1", 1)
        pay(self.path, 20_000_000)
        money.saw_turn(0.02)
        self.assertEqual(money.upper_turn, 20_000_000)
        money.saw_turn(0.01)
        money.end("c1", [0.02])
        self.assertEqual(money.upper_turn, 20_000_000)
        self.assertEqual(self.reopened().upper_turn, 20_000_000)

    def reopened(self):
        return self.money(resume=True)


class ServerTests(Folder):
    def setUp(self):
        super().setUp()
        self.asked = []

    def line(self, **values):
        row = {"event": "server", "processId": os.getpid(), "time": spend.now_ms(), "commit": "abc",
               "spendingRecord": str(self.path), "testRecord": False, **values}
        record = self.folder / "turns.jsonl"
        with open(record, "a") as out:
            out.write(json.dumps(row) + "\n")
        return record

    def check(self, record, dry_run=False):
        with mock.patch.object(paid_run, "check_address", lambda *asked: self.asked.append(asked)):
            return paid_run.check_server(record, SpendBook(self.path, dry_run=dry_run), "http://a")

    def test_a_running_server_on_the_same_record_is_accepted(self):
        self.assertEqual(self.check(self.line())["commit"], "abc")
        self.assertEqual(self.asked, [(os.getpid(), "http://a")])

    def test_no_record_and_no_server_line_are_refused(self):
        with self.assertStops("refused", "FALKORCHAT_TURN_RECORD"):
            self.check(self.folder / "none.jsonl")
        (self.folder / "turns.jsonl").write_text('{"event": "turn_end"}\n')
        with self.assertStops("refused", "server"):
            self.check(self.folder / "turns.jsonl")

    def test_a_dead_server_is_refused(self):
        done = subprocess.Popen([sys.executable, "-c", ""])
        done.wait()
        with self.assertStops("refused", "not running"):
            self.check(self.line(processId=done.pid))

    def test_a_process_that_got_the_id_of_a_dead_server_is_not_that_server(self):
        with self.assertStops("refused", "not running"):
            self.check(self.line(time=spend.now_ms() - 40 * 86_400_000))

    def test_only_the_last_server_line_counts(self):
        self.line()
        with self.assertStops("refused", "not running"):
            self.check(self.line(processId=2 ** 22 + 5))

    def test_a_server_with_a_test_record_or_another_record_is_refused(self):
        with self.assertStops("refused", "test spending record"):
            self.check(self.line(testRecord=True))
        with self.assertStops("refused", "another spending record", "other.sqlite3"):
            self.check(self.line(spendingRecord=str(self.folder / "other.sqlite3")))
        with self.assertStops("refused", "another spending record"):
            self.check(self.line(spendingRecord=None))

    def test_a_dry_run_needs_a_server_with_a_test_record(self):
        self.path = self.folder / "x.test.sqlite3"
        pay(self.path)
        self.assertTrue(self.check(self.line(testRecord=True), dry_run=True)["testRecord"])
        with self.assertStops("refused", "real"):
            self.check(self.line(testRecord=False), dry_run=True)


class AddressTests(Folder):
    def listen(self, host="127.0.0.1", family=socket.AF_INET, port=0):
        listener = self.enterContext(socket.socket(family))
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen()
        return listener.getsockname()[1]

    def other(self, port=0):
        """A server in another process: its number and its port."""
        code = ("import socket, sys; s = socket.socket(); s.setsockopt(1, 2, 1); s.bind(('127.0.0.1', int(sys.argv[1])));"
                " s.listen(); print(s.getsockname()[1], flush=True); sys.stdin.read()")
        process = subprocess.Popen([sys.executable, "-c", code, str(port)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(lambda: (process.communicate(), process.wait()))
        return process.pid, int(process.stdout.readline())

    def test_the_process_that_listens_at_the_address_is_accepted(self):
        paid_run.check_address(os.getpid(), f"http://127.0.0.1:{self.listen()}")
        paid_run.check_address(os.getpid(), f"http://localhost:{self.listen('0.0.0.0')}/")
        pid, port = self.other()
        paid_run.check_address(pid, f"http://127.0.0.1:{port}")

    def test_a_connection_that_was_closed_a_moment_ago_does_not_matter(self):
        with socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
            with socket.create_connection(("127.0.0.1", port)) as client:
                listener.accept()[0].close()            # the server's end closes first and waits, without an owner
                client.recv(1)
            paid_run.check_address(os.getpid(), f"http://127.0.0.1:{port}")

    def test_another_process_at_the_address_is_refused(self):
        _pid, port = self.other()
        with self.assertStops("refused", f"http://127.0.0.1:{port}", str(os.getpid())):
            paid_run.check_address(os.getpid(), f"http://127.0.0.1:{port}")
        mine = self.listen()
        with self.assertStops("refused"):
            paid_run.check_address(1, f"http://127.0.0.1:{mine}")

    def test_nobody_at_the_address_and_another_machine_are_refused(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        with self.assertStops("refused", "nothing listens"):
            paid_run.check_address(os.getpid(), f"http://127.0.0.1:{port}")
        for url in ("http://192.0.2.7:8000", "http://shop.example", "shop"):
            with self.assertStops("refused", "this machine"):
                paid_run.check_address(os.getpid(), url)


class CodeTests(Folder):
    """A repository of its own, so nothing here depends on what others are changing."""

    def setUp(self):
        super().setUp()
        self.git("init", "-q")
        self.save("falkor-chat/server/a.py", "one")
        self.save("other/b.py", "one")
        self.save("salesperson/scripts/run.py", "one")
        self.overlay = self.save("falkor-chat/config/models.json", "{}")
        self.commit = self.commit_all()
        patch = mock.patch.object(paid_run, "REPO", self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def git(self, *words):
        return subprocess.run(["git", "-C", str(self.folder), "-c", "user.name=t", "-c", "user.email=t@t", *words],
                              check=True, capture_output=True, text=True).stdout.strip()

    def save(self, name, text):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def check(self, commit="own", overlay=None):
        paid_run.check_code(self.commit if commit == "own" else commit, overlay or self.overlay)

    def commit_all(self):
        self.git("add", ".")
        self.git("commit", "-q", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def test_the_code_must_be_the_commit_the_server_names(self):
        self.save("other/b.py", "two")
        self.check()
        self.save("falkor-chat/server/a.py", "two")
        with self.assertStops("refused", "falkor-chat/server/a.py", self.commit):
            self.check()
        self.commit_all()                           # committed, but the server runs the older one
        with self.assertStops("refused", "falkor-chat/server/a.py"):
            self.check()

    def test_the_runner_and_its_texts_must_be_in_the_commit_too(self):
        self.save("salesperson/scripts/run.py", "two")
        with self.assertStops("refused", "salesperson/scripts/run.py"):
            self.check()

    def test_the_model_settings_in_use_must_be_in_the_commit_too(self):
        self.save("falkor-chat/config/other.json", "x")
        self.check()                                # not in use
        with self.assertStops("refused", "other.json"):
            self.check(overlay=self.folder / "falkor-chat/config/other.json")
        self.save("falkor-chat/config/models.json", '{"a": 1}')
        with self.assertStops("refused", "falkor-chat/config/models.json"):
            self.check()
        self.commit_all()
        with self.assertStops("refused", "falkor-chat/config/models.json"):
            self.check()
        outside = Path(self.enterContext(tempfile.TemporaryDirectory())) / "models.json"
        outside.write_text("{}")
        with self.assertStops("refused", str(outside), "FALKORCHAT_MODEL_CONFIG"):
            self.check(overlay=outside)

    def test_the_settings_in_use_are_found_as_start_demo_finds_them(self):
        home = self.folder / "home"
        with mock.patch.dict(os.environ, {"HOME": str(home)}):
            os.environ.pop("FALKORCHAT_MODEL_CONFIG", None)
            self.assertEqual(paid_run.overlay_in_use(), self.folder / "falkor-chat/config/models.json")
            own = self.save("home/.config/graphmind-ai-lab/models.json", "{}")
            self.assertEqual(paid_run.overlay_in_use(), own)
            os.environ["FALKORCHAT_MODEL_CONFIG"] = "/x/y.json"
            self.assertEqual(paid_run.overlay_in_use(), Path("/x/y.json"))

    def test_a_new_file_and_an_unknown_commit_are_refused(self):
        self.save("falkor-chat/scripts/new.sh", "x")
        with self.assertStops("refused", "falkor-chat/scripts"):
            self.check()
        for commit in (None, "", "f" * 40):
            with self.assertStops("refused", "commit"):
                self.check(commit)


class ReportedModelTests(unittest.TestCase):
    def test_only_a_date_may_be_added(self):
        def other(*names, model="anthropic/claude-haiku-5-5"):
            return paid_run.other_reported([{"event": "answer", "model": model, "reportedModel": n} for n in names], model)
        self.assertEqual(other("claude-haiku-5-5", "claude-haiku-5-5-20260930", "claude-haiku-5-5@20260930"), [])
        self.assertEqual(other("claude-haiku-5-5", model="anthropic/claude-haiku-5-5-20260930"), [])
        wrong = ["claude-haiku-5", "claude-haiku-5-5-fast", "claude-haiku-5-5-2026", "xclaude-haiku-5-5", None]
        for name in wrong:
            self.assertEqual(other(name), [name])
        self.assertEqual(other("claude-haiku-5-5-20260101", model="anthropic/claude-haiku-5-5-20260930"),
                         ["claude-haiku-5-5-20260101"])
        self.assertEqual(other("qwen/qwen3-4b", model="lmstudio/qwen/qwen3-4b"), [])
        self.assertEqual(paid_run.other_reported([      # an attempt that failed names nobody
            {"event": "answer", "model": None, "reportedModel": None, "failure": "http 429"}], "a/b"), [])


class ConversationTests(Folder):
    def test_counting_is_required_before_each_conversation(self):
        money = self.money()
        money.begin("c1", 1)
        pay(self.path, 5)
        money.end("c1", [5e-9])
        for answer in (False, None, "true"):
            self.counting = answer
            with self.assertStops("cause", "counting"):
                money.begin("c2", 1)

    def test_a_server_that_shows_another_total_is_refused(self):
        pay(self.path, USD)
        money = self.money()
        for wrong in ({"total": 2.0}, {"total": None}, {"unknownCalls": 4}):
            money.counting = lambda wrong=wrong: {**self.shown(), **wrong}
            with self.assertStops("cause", "another spending record"):
                money.begin("c1", 1)

    def test_no_new_rows_stop_the_run(self):
        money = self.money()
        money.begin("c1", 1)
        with self.assertStops("cause", "gained no rows"):
            money.end("c1", None)

    def test_the_cost_of_the_answers_must_be_the_growth_since_this_conversation_began(self):
        pay(self.path, 700)
        money = self.money()
        money.begin("c1", 2)
        pay(self.path, 30, 11)
        money.end("c1", [30e-9, 11e-9])
        money.begin("c2", 2)
        pay(self.path, 17, 19)
        with self.assertStops("cause", "c2", "US$0.000000017", "US$0.000000036"):
            money.end("c2", [17e-9])

    def test_more_rows_than_answers_stop_the_run_even_if_the_known_cost_is_right(self):
        money = self.money()
        money.begin("c1", 2)
        pay(self.path, 30)
        pay(self.path, 0, status="unknown")
        with self.assertStops("cause", "2 calls", "1 answer"):
            money.end("c1", [30e-9])

    def test_an_unknown_cost_in_both_is_no_difference(self):
        money = self.money()
        money.begin("c1", 2)
        pay(self.path, 30)
        pay(self.path, 0, status="unknown")
        money.end("c1", [30e-9, None])

    def test_what_a_killed_run_had_spent_is_still_counted_for_its_conversation(self):
        self.money().begin("c1", 3)
        pay(self.path, 100)                         # then the runner is killed
        money = self.money(resume=True)
        money.begin("c1", 3)
        pay(self.path, 23)
        with self.assertStops("cause", "US$0.000000123"):
            money.end("c1", [23e-9])
        again = self.money(resume=True, cause="looked at it")
        again.begin("c1", 3)
        again.end("c1", [100e-9, 23e-9])

    def test_a_conversation_that_ended_is_not_checked_twice(self):
        money = self.money()
        money.begin("c1", 1)
        pay(self.path, 5)
        money.end("c1", [5e-9])
        pay(self.path, 9)
        self.assertTrue(money.ended("c1"))
        self.assertFalse(money.ended("c2"))
        self.assertTrue(self.money(resume=True).ended("c1"))


class CauseTests(Folder):
    """A cause allows the one thing that stopped the run, and nothing else."""

    def foreign(self, money, cost=470_000_000):
        """A conversation in which something else spent money too."""
        pay(self.path, 10, cost)
        money.end("c1", [10e-9])

    def test_a_cause_for_another_stop_does_not_accept_a_difference(self):
        money = self.money()
        money.begin("c1", 1)
        money.journal.write("stop", kind="cause", text="the opener", conversation="c1", key="before.0")
        money = self.money(resume=True, cause="opener text")
        with self.assertStops("cause", "US$0.47"):
            self.foreign(money)

    def test_the_difference_itself_is_accepted_with_a_cause_and_reported(self):
        money = self.money()
        money.begin("c1", 1)
        with self.assertStops("cause"):
            self.foreign(money)
        money = self.money(resume=True, cause="a test call by hand")
        money.end("c1", [10e-9])
        notes = "\n".join(paid_run.notes(money.journal.rows))
        self.assertIn("cause given: a test call by hand", notes)
        self.assertIn("accepted: c1: its answers cost US$0.00000001, but", notes)
        self.assertIn("US$0.47", notes)

    def test_a_difference_that_grew_after_the_cause_stops_again(self):
        money = self.money()
        money.begin("c1", 1)
        with self.assertStops("cause"):
            self.foreign(money)
        money = self.money(resume=True, cause="a test call by hand")
        pay(self.path, 5_000)
        with self.assertStops("cause"):
            money.end("c1", [10e-9])

    def test_the_clock_does_not_matter(self):
        money = self.money()
        money.begin("c1", 1)
        with self.assertStops("cause"):
            self.foreign(money)
        with mock.patch.object(spend, "now_ms", lambda: 1_000):
            money = self.money(resume=True, cause="a test call by hand")
        money.end("c1", [10e-9])

    def test_a_cause_must_say_something(self):
        money = self.money()
        money.begin("c1", 1)
        with self.assertStops("cause"):
            money.end("c1", None)
        for nothing in ("", " ", "-", "x", " x ", "...", "- -"):
            with self.assertStops("refused", "--cause"):
                self.money(resume=True, cause=nothing)
        self.assertEqual(paid_run.notes(self.opened[0].journal.rows), [])
        self.money(resume=True, cause="ok")


class SharedTests(Folder):
    """What holds for all runs that count in one spending record, whatever their folder."""

    def test_two_runs_at_once_are_refused(self):
        self.money()
        journal = Journal(self.folder / "other" / "runner.jsonl")
        self.addCleanup(journal.close)
        second = Money(SpendBook(self.path, dry_run=False), journal, model=HAIKU, budget=USD, counting=self.shown)
        with mock.patch.object(paid_run, "LOCK_WAIT_S", 0), self.assertStops("refused", "another run", "spend.sqlite3"):
            second.open(resume=False)
        self.assertEqual(journal.rows, [])
        self.opened[0].close()
        second.open(resume=False)
        second.close()

    def test_a_link_to_the_record_is_the_same_record(self):
        self.money()
        link = self.folder / "link.sqlite3"
        link.symlink_to(self.path)
        journal = Journal(self.folder / "other" / "runner.jsonl")
        self.addCleanup(journal.close)
        with mock.patch.object(paid_run, "LOCK_WAIT_S", 0), self.assertStops("refused", "another run"):
            Money(SpendBook(link, dry_run=False), journal, model=HAIKU, budget=USD, counting=self.shown).open(resume=False)

    def test_a_step_that_was_not_reported_is_due_in_another_folder_too(self):
        self.money()
        pay(self.path, 6 * USD)
        money = self.money(out="other")
        self.assertTrue(money.step_due)
        with self.assertStops("step", "US$5"):
            money.stop_at_step()
        self.assertFalse(self.money(out="third").step_due)
        self.assertFalse(self.money().step_due)

    def test_without_a_usable_shared_file_no_step_counts_as_reported(self):
        self.money()
        pay(self.path, 11 * USD)                        # killed before the report
        shared = Path(f"{os.path.realpath(self.path)}.runner.jsonl")
        for n, content in enumerate((None, "", "no JSON\n", '{"event": "st', '{"event": "step"}\n', "7\n",
                                     '{"event": "step", "steps": "2"}\n')):
            with self.subTest(content):
                shared.unlink(missing_ok=True)
                if content is not None:
                    shared.write_text(content)
                money = self.money(out=f"new-{n}")
                self.assertTrue(money.step_due)
                with self.assertStops("step", "US$10"):
                    money.stop_at_step()
                self.assertFalse(self.money(out=f"next-{n}").step_due)
        shared.unlink()
        self.assertTrue(self.money(out="next-0", resume=False).step_due)

    def test_a_shared_file_that_is_no_text_is_refused_with_its_name(self):
        Path(f"{os.path.realpath(self.path)}.runner.jsonl").write_bytes(b"\xff\xfe\n")
        for out in ("run", "other"):                    # the second time too: the lock is free again
            with mock.patch.object(paid_run, "LOCK_WAIT_S", 0), \
                    self.assertStops("refused", "spend.sqlite3.runner.jsonl", "cannot be read"):
                self.money(out=out)

    def test_the_run_names_its_record_and_goes_on_with_no_other(self):
        pay(self.path, 77)
        money = self.money()
        (opened,) = money._rows("opened")
        self.assertEqual((opened["record"], opened["total"]), (os.path.realpath(self.path), 77))
        self.path = self.folder / "second.sqlite3"
        pay(self.path, 99)
        with self.assertStops("refused", "second.sqlite3", "spend.sqlite3"):
            self.money(resume=True)

    def test_a_record_that_has_less_than_before_is_refused(self):
        pay(self.path, 77)
        money = self.money()
        money.begin("c1", 1)
        pay(self.path, 10)
        money.end("c1", [10e-9])
        money.begin("c2", 1)
        self.path.unlink()
        pay(self.path, 80)
        with self.assertStops("refused", "US$0.00000008", "US$0.000000087"):
            self.money(resume=True)


class StepTests(Folder):
    def spend_one(self, money, cost, name="c1"):
        money.begin(name, 1)
        pay(self.path, cost)
        money.end(name, [cost / USD])

    def test_it_stops_at_exactly_five_dollars_and_not_before(self):
        money = self.money()
        self.spend_one(money, 5 * USD - 1)
        with self.assertStops("step", "US$5"):
            self.spend_one(money, 1, "c2")

    def test_it_goes_on_only_with_resume_and_only_until_the_next_step(self):
        with self.assertStops("step"):
            self.spend_one(self.money(), 6 * USD)
        with self.assertStops("refused", "--resume"):
            self.money()
        money = self.money(resume=True)
        self.spend_one(money, USD, "c2")
        with self.assertStops("step", "US$10"):
            self.spend_one(money, 4 * USD, "c3")

    def test_a_kill_before_the_report_does_not_lose_the_stop(self):
        self.money().begin("c1", 1)
        pay(self.path, 5 * USD)                     # killed here
        money = self.money(resume=True)
        self.assertTrue(money.step_due)
        with self.assertStops("step", "US$5"):
            money.stop_at_step()
        self.assertFalse(self.money(resume=True).step_due)

    def test_a_step_reached_before_the_first_run_is_reported_once(self):
        pay(self.path, 5 * USD + 3)
        with self.assertStops("step", "US$5"):
            self.money().stop_at_step()
        self.spend_one(self.money(resume=True), 7)

    def test_resume_without_a_run_is_refused(self):
        with self.assertStops("refused", "nothing to resume"):
            self.money(resume=True)

    def test_the_next_part_of_a_finished_run_needs_no_resume_and_keeps_the_steps(self):
        money = self.money()
        money.journal.write("finished", items=[])
        pay(self.path, 5 * USD)
        money = self.money()
        self.assertTrue(money.step_due)
        money.begin("c1", 1)
        with self.assertStops("refused", "--resume"):
            self.money()

    def test_a_run_that_stopped_for_a_cause_needs_the_cause_to_go_on(self):
        money = self.money()
        money.begin("c1", 1)
        with self.assertStops("cause"):
            money.end("c1", None)
        with self.assertStops("refused", "--cause"):
            self.money(resume=True)
        self.money(resume=True, cause="the record's disk was full")
        self.money(resume=True)
        self.assertIn("the record's disk was full", (self.folder / "run/runner.jsonl").read_text())


class BudgetTests(Folder):
    def test_the_budget_is_compared_with_the_whole_record_not_with_this_run(self):
        pay(self.path, 14_400_000_000)
        money = self.money()                        # 0.10 left; 10 turns at 0.0093 fit, 11 do not
        money.begin("c1", 10)
        with self.assertStops("budget", "US$14.50", "US$14.40"):
            money.begin("c2", 11)

    def test_a_run_may_reach_the_budget_and_not_pass_it(self):
        pay(self.path, 14_500_000_000 - 9_300_000)
        self.money().begin("c1", 1)
        pay(self.path, 1)
        with self.assertStops("budget"):
            self.money(out="other").begin("c1", 1)

    def test_unknown_calls_count_at_the_highest_cost_seen(self):
        pay(self.path, 9_000_000_000, 1_000_000_000)
        pay(self.path, 0, status="unknown")
        with self.assertStops("budget", "1 call of unknown cost"):
            self.money(budget="19").begin("c1", 1)
        self.money(budget="19.01", out="other").begin("c1", 1)

    def test_unknown_calls_without_any_known_cost_count_at_the_upper_cost_of_a_call(self):
        pay(self.path, 0, 0, status="unknown")
        # 2 calls at 8,000 and 1,500 tokens (0.00155 each) and one turn (0.0093)
        self.money(budget="0.0124").begin("c1", 1)
        with self.assertStops("budget"):
            self.money(budget="0.0123", out="other").begin("c1", 1)

    def test_no_message_is_sent_that_could_pass_the_budget(self):
        money = self.money(budget="1")
        money.begin("c1", 3)
        pay(self.path, 995_000_000)
        with self.assertStops("budget"):
            money.before_message()

    def test_a_batch_starts_only_if_its_turns_fit_with_the_factor_of_the_note(self):
        pay(self.path, 13 * USD)
        money = self.money()                        # 1.5 left; 1.2 x 200 x 0.00625 = 1.5
        money.before_batch(2, turns=200, mean=6_250_000)
        with self.assertStops("budget", "batch 2"):
            money.before_batch(2, turns=201, mean=6_250_000)

    def test_without_a_mean_the_upper_cost_is_used(self):
        pay(self.path, 13 * USD)
        self.money().before_batch(1, turns=134, mean=None)       # 1.2 x 134 x 0.0093 = 1.4954
        with self.assertStops("budget"):
            self.money(out="other").before_batch(1, turns=135, mean=None)

    def test_a_load_run_must_fit_before_the_next_step_and_the_budget(self):
        pay(self.path, 4_900_000_000)
        money = self.money()
        money.before_load(10)                       # 0.093 fits before US$5
        with self.assertStops("budget", "US$5"):
            money.before_load(11)
        with self.assertStops("budget", "US$4.95"):
            self.money(budget="4.95", out="other").before_load(6)


class JournalTests(Folder):
    def test_one_runner_at_a_time(self):
        self.money()
        with self.assertStops("refused", "another"):
            Journal(self.folder / "run" / "runner.jsonl", wait=0)

    def test_it_is_private_and_a_cut_line_does_not_swallow_the_next(self):
        path = self.folder / "j" / "runner.jsonl"
        journal = Journal(path)
        journal.write("one", n=1)
        journal.close()
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        self.assertEqual(path.parent.stat().st_mode & 0o077, 0)
        with open(path, "a") as out:
            out.write('{"event": "tw')
        journal = Journal(path)
        journal.write("three", n=3)
        self.assertEqual([r["event"] for r in journal.rows], ["one", "three"])
        journal.close()
        again = Journal(path)
        self.assertEqual([r["event"] for r in again.rows], ["one", "three"])
        again.close()

    def test_it_refuses_a_folder_in_the_repository(self):
        with self.assertStops("refused", "repository"):
            Journal(Path(paid_run.__file__).parent / "never" / "runner.jsonl")
        self.assertFalse((Path(paid_run.__file__).parent / "never").exists())


if __name__ == "__main__":
    unittest.main()
