"""ccg's broker in `start`, `status` and `stop`, against a stand-in for its entry point (fakes/ccg-broker.sh)
that keeps the contract of cpg/ccg/broker/control.py. No test runs the real one (guard.check_program)."""

import json
import os
import re
import time
import unittest
from pathlib import Path

from tests.stub.test_shutdown import ShutdownCase
from tests.stub.test_start import StartCase
from tests.support import alive

ENTRY = "cpg/infra/ccg-broker.sh"
MARKER = "PLANTED-a7f3"
SETUP = "‹not set up: the owner runs `llm-gateway/bin/simple-key setup`.›"
UNKNOWN = {"hosted": "unknown", "open": "unknown"}
SILENT = {"code": 0, "fields": {"state": "running", "reason": "no-answer"} | UNKNOWN,
          "second": "the broker does not answer; it may be stopping: run `cpg/infra/ccg-broker.sh restart`."}
SLOW = {"code": 4, "after": True, "fields": {"state": "not-ready", "reason": "still-starting"} | UNKNOWN,
        "second": "still starting: run `cpg/infra/ccg-broker.sh start` again."}


class BrokerCase(StartCase):
    def start(self, *args, **kw):
        code, result = self.box.start("--only", "broker", *args, **kw)
        return code, result["services"]["broker"], result

    def status(self):
        code, result = self.box.status()
        return code, result["services"]["broker"], result


class Start(BrokerCase):
    def test_it_comes_up_in_a_control_group_of_its_own(self):
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"], s["outcome"], s["reason"]), (0, True, "launched now", None), s)
        pid = self.box.broker_pid()
        self.assertEqual((s["pid"], s["unit"], s["log"]), (pid, None, None))
        self.assertEqual(s["address"], f"{self.box.tree}/broker/broker%20sock")
        group = Path(f"/proc/{pid}/cgroup").read_text()
        self.assertRegex(group, r"\.scope$")
        self.assertNotEqual(group, Path("/proc/self/cgroup").read_text())
        code, again, _ = self.start()
        self.assertEqual((code, again["outcome"], again["pid"]), (0, "already running", pid))
        self.assertEqual(self.box.broker_calls().count("start"), 1)

    def test_hosted_use_that_is_off_is_told_and_is_no_failure(self):
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"]), (0, True))
        self.assertIn("hosted use is off: ‹not-enabled›; ccg's settings: not-set-up", s["notes"])
        (note,) = [n for n in s["notes"] if SETUP in n]
        self.assertRegex(note, "^for the owner.*an agent shows it.*runs none of it")
        done = self.box.dev_env("start", "--only", "broker")
        self.assertRegex(done.stdout, rf"(?m)^ccg's broker +already running +{self.box.tree}/broker/broker%20sock$")
        self.assertIn(SETUP, done.stdout)

    def test_a_slow_start_is_asked_again_and_only_one_is_launched(self):
        self.box.broker_says(start=[SLOW, SLOW | {"after": False}, {}])
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"], s["outcome"]), (0, True, "launched now"), s)
        self.assertEqual(self.box.broker_calls().count("start"), 3)
        self.assertEqual(s["pid"], self.box.broker_pid())

    def test_one_that_is_too_slow_goes_on(self):
        self.box.broker_says(start=[SLOW])
        self.change(broker_start_wait_s=10.5)
        code, s, result = self.start()
        self.assertEqual((code, s["ready"], s["outcome"]), (1, False, "launched now"))
        self.assertIn("still starting", s["reason"])
        self.assertTrue([n for n in s["notes"] if "‹still starting: run `cpg/infra/ccg-broker.sh start` again.›" in n])
        (note,) = [n for n in result["notes"] if n["kind"] == "still-starting"]
        self.assertEqual(note["services"], ["broker"])
        self.assertTrue(self.box.broker_pid())

    def test_the_whole_start_ends_its_waiting(self):
        self.box.broker_says(start=[SLOW])
        self.change(start_wait_s=12)
        began = time.monotonic()
        self.assertEqual(self.start()[0], 1)
        self.assertLess(time.monotonic() - began, 60)

    def test_a_failure_is_its_reason_and_its_remedy(self):
        for reason, second in (("configuration", "the broker ended while it started (exit code 64): `tail -n 3 /x`"),
                               ("settings-unsafe", "/x is not safe to use (mode): the owner corrects that"),
                               ("no-python", "the Python environment cpg/.venv is missing")):
            with self.subTest(reason):
                self.box.broker_says(start=[{"code": 4, "fields": {"state": "not-ready", "reason": reason},
                                             "second": second}])
                code, s, _ = self.start()
                self.assertEqual((code, s["ready"], s["outcome"]), (1, False, None))
                self.assertIn(f"‹{reason}›", s["reason"])
                self.assertTrue([n for n in s["notes"] if f"‹{second}›" in n], s["notes"])

    def test_an_answer_without_sense_is_not_ready(self):
        good = {"state": "started"}
        for name, reply in {"garbage": {"raw": MARKER, "code": 0}, "nothing": {"raw": "", "code": 0},
                            "another code": {"code": 1, "fields": good}, "no answer": SILENT | {"fields": good | UNKNOWN},
                            "bytes": {"raw": "\udcff\udcfe", "code": 0}}.items():
            with self.subTest(name):
                self.box.broker_says(start=[reply])
                code, s, _ = self.start()
                self.assertEqual((code, s["ready"]), (1, False), s)
                self.assertNotIn(MARKER, json.dumps(s))

    def test_a_hang_is_ended(self):
        self.box.broker_says(start=[{"sleep": 100}])
        self.change(broker_call_wait_s=2)
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"]), (1, False))
        self.assertIn("did not end within 5 s", s["reason"])
        self.assertFalse([p for p in Path("/proc").iterdir() if p.name.isdigit() and self.names(p, ENTRY)])

    def names(self, p, word):
        try:
            text = (p / "cmdline").read_bytes().decode(errors="replace")
        except OSError:
            return False
        return word in text and str(self.box.tmp) in text

    def test_the_user_manager(self):
        self.change(systemctl="/bin/false")
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"], s["outcome"]), (1, False, None))
        self.assertIn("user manager does not answer, so nothing is launched", s["reason"])
        self.assertNotIn("start", self.box.broker_calls())
        by_hand = self.box.broker_by_hand()  # one that runs needs no manager
        self.assertEqual(self.start()[1]["pid"], by_hand.pid)
        self.change(systemctl="/usr/bin/systemctl")

    def test_without_a_user_manager(self):
        code, s, _ = self.start(env=self.box.environ(XDG_RUNTIME_DIR=str(self.box.tmp)))
        self.assertEqual((code, s["ready"]), (0, True), s)
        self.assertTrue([n for n in s["notes"] if "shares the control group" in n])
        self.assertTrue(self.box.broker_pid())

    def test_the_scope_is_refused(self):
        self.systemd_run(f"echo {MARKER} >&2; exit 1")
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"]), (1, False))
        self.assertIn("exit status 1", s["reason"])
        self.assertNotIn(MARKER, json.dumps(s))

    def test_nothing_of_the_caller_reaches_it(self):
        self.start(env=self.box.environ(LD_PRELOAD="", PYTHONPATH="/x", CCG_AUDIT_DIR="/x", CLAUDE_CODE_SESSION_ID="s"))
        for verb in ("status", "start"):
            names = {ln.split("=")[0] for ln in (self.box.tree / f"broker/{verb}.env").read_text().split("\n")}
            self.assertLessEqual(names, {"HOME", "PATH", "USER", "LOGNAME", "LANG", "XDG_RUNTIME_DIR", "LC_CTYPE",
                                         "DOCKER_HOST"})  # the last: as `start` itself accepted it

    def test_one_of_another_checkout_is_left_alone(self):
        other = self.box.broker_by_hand(self.box.tmp / "other")
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"], s["outcome"]), (1, False, None))
        self.assertIn(f"another checkout of this repository, ‹{self.box.tmp}/other›", s["reason"])
        self.assertIn(f"process {other.pid}", s["reason"])
        self.assertEqual(self.box.broker_calls(), [])  # nothing was sent to it
        self.assertEqual(self.status()[1]["state"], "something else")
        self.assertEqual(self.box.broker_calls(), [])

    def test_one_of_another_checkout_that_came_up_at_that_moment(self):
        """Between the look and the launch."""
        self.box.broker_venv(self.box.tmp / "other")
        self.box.broker_says(start=[{"python": str(self.box.tmp / "other/cpg/.venv/bin/python3")}])
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"]), (1, False))
        self.assertIn("another checkout", s["reason"])

    def test_the_entry_point_is_missing(self):
        (self.box.tree / ENTRY).unlink()
        code, s, _ = self.start()
        self.assertEqual((code, s["ready"], s["reason"]), (0, None, "not available yet"))
        code, s, _ = self.status()
        self.assertEqual((s["state"], s["ready"]), ("not available yet", None))
        self.box.broker_by_hand()  # with one of ours alive, that would be untrue
        self.assertIs(self.start()[1]["ready"], False)
        self.assertEqual(self.status()[1]["state"], "unknown")


class Status(BrokerCase):
    def test_it_runs(self):
        self.start()
        before = self.box.broker_calls()
        _, s, _ = self.status()
        self.assertEqual((s["state"], s["ready"], s["reason"], s["pid"]), ("running", True, None, self.box.broker_pid()))
        self.assertTrue([n for n in s["notes"] if SETUP in n])
        self.assertEqual(self.box.broker_calls()[len(before):], ["status"])
        self.assertRegex(self.box.dev_env("status").stdout, r"(?m)^ccg's broker +running +/.*broker%20sock$")

    def test_what_else_it_can_say(self):
        def says(code, state, reason, second="x", **more):
            return {"code": code, "fields": {"state": state, "reason": reason} | more, "second": second}
        for reply, state, words in (
                (says(3, "not-running", "-"), "not running", None),
                (says(3, "not-running", "starting", **UNKNOWN), "starting", "starting or stopping"),
                (says(3, "not-running", "other-program", **UNKNOWN), "unknown", "‹other-program›"),
                (says(3, "not-running", "no-python", hosted="-", open="-"), "unknown", "‹no-python›"),
                (says(3, "not-running", "-", **UNKNOWN), "unknown", "cannot be told"),
                (SILENT, "unknown", "whose it is cannot be told"),  # no process of it is there
                ({"raw": MARKER, "code": 0}, "unknown", "cannot be read"),
                ({"sleep": 100}, "unknown", "did not end within 6 s"),
                (SILENT, "running", "does not answer")):
            with self.subTest(reply, state=state):
                if state == "running":
                    self.box.broker_by_hand()
                self.box.broker_says(status=[reply])
                self.change(command_limit_s=6)
                code, s, _ = self.status()
                self.assertEqual((s["state"], s["ready"]), (state, False), s)
                if words:
                    self.assertIn(words, s["reason"])
                if "second" in reply:
                    self.assertTrue([n for n in s["notes"] if f"‹{reply['second']}›" in n], s["notes"])

    def test_it_is_not_running_although_a_process_of_ours_lives(self):
        by_hand = self.box.broker_by_hand()
        (self.box.tree / "broker/pid").unlink()
        _, s, _ = self.status()
        self.assertEqual((s["state"], s["ready"]), ("unknown", False))
        self.assertIn(f"process {by_hand.pid}", s["reason"])


class Marker(ShutdownCase):
    def test_nothing_that_is_not_known_is_passed_on(self):
        """AC-6: its error output, and fields and lines beyond the contract. The state and the remedy are told,
        and the same search finds a copy that belongs there."""
        extra = {"stderr": f"error {MARKER}", "fields": {"key": MARKER, "note": f"x\t{MARKER}"}, "more": f"{MARKER}\n",
                 "second": "the way out"}
        failed = extra | {"code": 4, "fields": extra["fields"] | {"state": "not-ready", "reason": "configuration"}}
        verbs = ("start", "status", "stop")
        for found, plan in ((False, dict.fromkeys(verbs, [extra])),
                            (False, {"start": [failed], "status": [{"code": 0, "raw": MARKER}],
                                     "stop": [{"code": 5, "raw": MARKER, "stderr": MARKER}]}),
                            (True, dict.fromkeys(verbs, [{"second": f"the way out {MARKER}"}]))):
            with self.subTest(found=found, plan=plan):
                self.box.broker_says(**plan)
                for call in (["start"], ["start", "--only", "broker", "--json"], ["status"], ["status", "--json"],
                             ["stop", "--yes"]):
                    done = self.box.dev_env(*call, env=self.env())
                    said = done.stdout + done.stderr
                    self.assertIn("ccg's broker", said)
                    self.assertEqual(MARKER in said, found, call)
                    if plan.get(call[0])[0].get("second"):
                        self.assertIn("‹the way out", json.loads(done.stdout)["services"][-1]["notes"][-1] if "--json" in call
                                      else said, call)
                files = [p for p in (self.box.tmp / "state").rglob("*") if p.is_file()]
                self.assertGreater(len(files), 3)
                self.assertFalse([p for p in files if MARKER in p.read_text(errors="replace")])


class Stop(ShutdownCase):
    def broker(self, text):
        return self.line(text, "ccg's broker")

    def test_it_is_stopped_by_its_own_verb(self):
        self.up()
        pid = self.box.broker_by_hand().pid
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        self.assertIn("would be stopped: Main server, Agents' server, ccg's broker, Main database", text)
        self.assertEqual(self.broker(text), "ccg's broker: stopped")
        self.assertFalse(alive(pid))
        self.assertEqual(self.box.broker_calls().count("stop"), 1)

    def test_what_start_launched_goes_with_everything(self):
        self.assertEqual(self.box.start()[0], 0)
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertEqual((self.broker(text), self.box.broker_pid()), ("ccg's broker: stopped", 0))

    def test_open_calls_are_a_reason_to_ask(self):
        self.box.broker_by_hand()
        self.box.broker_open(2)
        self.assertIn("ccg's broker: 2 open calls", self.asks_for("open call"))
        self.box.broker_open(1)
        self.assertIn("ccg's broker: 1 open call", self.asks_for("open call"))
        self.assertTrue(self.box.broker_pid())
        self.assertNotIn("stop", self.box.broker_calls())

    def test_unknown_is_never_zero(self):
        for reply in (SILENT, {"fields": {"open": "unknown"}}, {"fields": {"open": "-"}}):
            with self.subTest(reply):
                self.box.broker_by_hand()
                self.box.broker_says(status=[reply])
                line = self.asks_for("how many calls are open")
                if "second" in reply:
                    self.assertIn(f"‹{reply['second']}›", line)

    def test_what_is_not_known_of_it_is_a_reason_to_ask(self):
        for reply, words in (({"raw": MARKER, "code": 0}, "cannot be told whether it runs"),
                             ({"sleep": 100}, "did not end within 6 s"),
                             ({"code": 3, "fields": {"state": "not-running", "reason": "no-python"}}, "‹no-python›"),
                             ({"code": 3, "fields": {"state": "not-running", "reason": "starting"} | UNKNOWN},
                              "starting or stopping")):
            with self.subTest(words):
                self.change(command_limit_s=6)
                self.box.broker_says(status=[reply])
                self.assertIn("ccg's broker", self.asks_for(words))

    def test_the_drain_waits_for_its_calls(self):
        self.box.broker_by_hand()
        calls = [{"fields": {"open": n}} for n in ("1", "1", "1", "0")]
        self.box.broker_says(status=calls)
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertNotIn("Not finished", text)
        self.assertNotIn("cut off", text[text.index("Stopping the dashboard"):])
        self.assertGreaterEqual(self.box.broker_calls().count("status"), 5)

    def test_calls_that_do_not_end_in_time(self):
        self.box.broker_by_hand()
        self.box.broker_open(1)
        self.box.broker_says(stop=[{"fields": {"cut": "1"},
                                    "second": "calls cut off: 1. See `python3 llm-gateway/bin/spend`."}])
        t = self.box.terminal("stop", env=self.env())
        t.until("[y/N]")
        t.type("y\n")
        text = t.until("Stop now and cut that off?")
        self.assertIn("  ! ccg's broker: it did not confirm that nothing is unfinished: 1 open call", text)
        t.type("y\n")
        code, text = t.ended()
        self.assertEqual(code, 0, text)
        line = self.broker(text)
        self.assertIn("stopped; 1 open call was cut off", line)
        self.assertIn("‹calls cut off: 1. See `python3 llm-gateway/bin/spend`.›", line)
        self.assertEqual(len(self.lines(text[text.index("Stopping the dashboard"):], "cut off")), 1, text)

    def test_whether_calls_were_cut_off_is_not_known(self):
        self.box.broker_by_hand()
        self.box.broker_says(stop=[{"fields": {"cut": "unknown"}}])
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("whether open calls were cut off is not known", self.broker(text))

    def test_calls_that_begin_after_the_drain_are_asked_about(self):
        """It refuses nothing while it drains, unlike the servers."""
        self.box.broker_by_hand()
        calls = [{"fields": {"open": n}} for n in ("1", "0", "3")]
        self.box.broker_says(status=calls)
        t = self.box.terminal("stop", env=self.env())
        t.until("[y/N]")
        t.type("y\n")
        text = t.until("Stop now and cut that off?")
        self.assertIn("Since the list:\n  ! ccg's broker: 3 open calls", text)
        t.type("n\n")
        self.assertEqual(t.ended()[0], 3)
        self.assertTrue(self.box.broker_pid())

    def test_still_stopping_does_not_hold_back_the_database(self):
        self.up()
        self.box.broker_by_hand()
        self.box.broker_says(stop=[{"code": 5, "fields": {"state": "still-stopping"} | UNKNOWN,
                                    "second": "still stopping, 10 s waited: run `cpg/infra/ccg-broker.sh stop` again."}])
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("not stopped: it is still stopping", self.broker(text))
        self.assertIn("‹still stopping, 10 s waited: run `cpg/infra/ccg-broker.sh stop` again.›", self.broker(text))
        self.assertIn("Main database: stopped", text)
        self.assertNotIn(self.cfg.db_container, self.names())
        self.assertTrue(self.box.broker_pid())  # never by force

    def test_no_proof_no_exit_0(self):
        """Every way in which the last question can fail, with the database gone all the same."""
        stopped = {"state": "stopped"}
        for name, reply in {
                "not stopped": {"code": 5, "fields": {"state": "not-stopped", "reason": "no-answer"} | UNKNOWN},
                "hangs": {"sleep": 100}, "garbage": {"raw": MARKER, "code": 0}, "nothing": {"raw": "", "code": 0},
                "a code of its own": {"code": 1, "fields": stopped},
                "says so, and it lives": {"code": 0, "fields": stopped}}.items():
            with self.subTest(name):
                self.change(broker_call_wait_s=3)
                self.db = self.box.our_database()
                pid = self.box.broker_by_hand().pid
                self.box.broker_says(stop=[reply])
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertIn("not stopped: ", self.broker(text))
                self.assertIn("Main database: stopped", text)
                self.assertNotIn(MARKER, text)
                os.kill(pid, 9)

    def test_it_ends_or_goes_silent_between_the_questions(self):
        for status, wanted in (([{}, SILENT], 0), ([{}, {"raw": "", "code": 0}], 0), ([{}, {"sleep": 100}], 0)):
            with self.subTest(status[1]):  # its own stop is the proof
                self.change(command_limit_s=6)
                self.box.broker_by_hand()
                self.box.broker_says(status=status)
                code, text = self.stop("--yes")
                self.assertEqual((code, self.box.broker_pid()), (wanted, 0), text)
                self.assertIn("ccg's broker: it did not confirm", text)
        self.box.broker_says()
        self.box.broker_open(1)
        p = self.box.broker_by_hand()
        t = self.box.terminal("stop", env=self.env())
        t.until("[y/N]")
        p.kill()
        p.wait()
        t.type("y\n")
        text = t.until("Stop now and cut that off?")
        self.assertIn("ccg's broker: it did not confirm that nothing is unfinished: it ended by itself meanwhile", text)
        t.type("y\n")
        code, text = t.ended()
        self.assertEqual(code, 0, text)
        said = text.replace("ccg's broker: what it had not finished was cut off", "PLACE")
        self.assertIn("PLACE", said)
        self.assertEqual(self.broker(said), "ccg's broker: was not running")

    def test_one_of_another_checkout_is_left(self):
        self.up()
        other = self.box.broker_by_hand(self.box.tmp / "other")
        self.assertIn(f"another checkout of this repository, ‹{self.box.tmp}/other›", self.asks_for("ccg's broker"))
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.broker(text), "not stopped: it runs from another checkout .*was left alone")
        self.assertIn("Main database: stopped", text)
        self.assertIsNone(other.poll())
        self.assertEqual(self.box.broker_calls(), [])

    def test_one_of_another_checkout_that_came_after_the_list(self):
        self.up()
        self.list_sessions({})
        t = self.box.terminal("stop", env=self.env())
        t.until("[y/N]")
        other = self.box.broker_by_hand(self.box.tmp / "other")
        t.type("y\n")
        text = t.until("Stop now and cut that off?")
        self.assertIn("Since the list:\n  ! ccg's broker: it runs from another checkout", text)
        t.type("y\n")
        self.assertEqual(t.ended()[0], 1)
        self.assertIsNone(other.poll())

    def test_one_that_came_up_after_the_list(self):
        self.up()
        self.list_sessions({})
        t = self.box.terminal("stop", env=self.env())
        t.until("[y/N]")
        self.box.broker_by_hand()
        t.type("y\n")
        text = t.until("Stop now and cut that off?")
        self.assertIn("  ! ccg's broker: it has come up since the list, and would be stopped", text)
        t.type("y\n")
        self.assertEqual((t.ended()[0], self.box.broker_pid()), (0, 0))

    def test_the_entry_point_is_missing(self):
        entry = self.box.tree / ENTRY
        text = entry.read_text()
        entry.unlink()
        code, said = self.unasked()
        self.assertEqual(code, 0, said)
        self.assertEqual(self.broker(said), "ccg's broker: was not running; its entry point is not there")
        entry.write_text(text)
        entry.chmod(0o755)
        by_hand = self.box.broker_by_hand()
        self.list_sessions({})
        t = self.box.terminal("stop", env=self.env())
        t.until("[y/N]")
        entry.unlink()  # between the list and the end
        t.type("y\n")
        t.until("Stop now and cut that off?")
        t.type("y\n")
        code, said = t.ended()
        self.assertEqual(code, 1, said)
        self.assertIn(f"process {by_hand.pid}", self.broker(said))
        self.assertIsNone(by_hand.poll())

    def test_nothing_else_was_drained(self):
        """The line on refused work is about the servers only."""
        self.box.broker_by_hand()
        _, text = self.stop("--yes")
        self.assertNotIn("The servers refuse", text)
        self.assertRegex(text, r"Waiting until nothing is unfinished, at most 6 s\.")


if __name__ == "__main__":
    unittest.main()
