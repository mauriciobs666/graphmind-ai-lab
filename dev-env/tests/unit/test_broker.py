"""What the broker's entry point says, and how it is read (devenv/broker.py)."""

import ast
import dataclasses
import os
import re
import subprocess
import unittest
from unittest import mock

from tests.support import FAKES, HERE, StubTree

from devenv import broker, ending, launch
from devenv.config import Config

CPG = HERE.parents[1] / "cpg"
GOOD = "state=running socket=/x/broker%20sock hosted=on reason=- open=2 cut=0 settings=applied guard=ok"


def constants(source: str) -> dict:
    """The names that a file gives a value written out in it, by reading it only."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                continue
            target = node.targets[0]
            names = [target] if isinstance(target, ast.Name) else target.elts
            found |= dict(zip([n.id for n in names], [value] if len(names) == 1 else value))
    return found


class Contract(unittest.TestCase):
    """cpg/ccg/broker/control.py is the truth. It is read as text and never run."""

    def setUp(self):
        self.control = (CPG / "ccg/broker/control.py").read_text()
        self.shell = (CPG / "infra/ccg-broker.sh").read_text()
        self.stub = constants((FAKES / "ccg-broker.sh").read_text())
        self.real = constants(self.control)
        self.head = ast.get_docstring(ast.parse(self.control))

    def test_the_fields_and_their_order(self):
        written = re.search(r"values = \{(.*?)\}\n", self.control, re.S)[1]
        fields = tuple(re.findall(r'"(\w+)": ', written))
        self.assertEqual(len(fields), 8)
        self.assertEqual(broker.FIELDS, fields)
        self.assertEqual(self.stub["FIELDS"], fields)
        self.assertEqual(tuple(re.findall(r"^    (\w+) +\S", self.head, re.M)), fields)
        for line in re.findall(r'echo "(state=.*?)"', self.shell):
            self.assertEqual(tuple(w.split("=")[0] for w in line.split()), fields)

    def test_the_exit_codes(self):
        names = ("EXIT_OK", "EXIT_NOT_RUNNING", "EXIT_NOT_READY", "EXIT_STILL_STOPPING", "EXIT_USAGE")
        self.assertEqual([self.real[n] for n in names], [0, 3, 4, 5, 64])
        self.assertEqual([self.stub[n] for n in names], [0, 3, 4, 5, 64])
        shell = {verb: (int(code), state) for verbs, code, state in
                 re.findall(r"^  ([\w:| ]+)\) failed=(\d+) state=([\w-]+)", self.shell, re.M)
                 for verb in re.findall(r"1:(\w+)", verbs)}
        for verb in ("start", "status", "stop"):
            code, state = shell[verb]
            self.assertIn(state, broker.STATES[verb][code])

    def test_the_states(self):
        self.assertEqual(self.stub["STATES"], broker.STATES)
        told = " ".join(re.search(r"^    state(.*?)^    socket", self.head, re.M | re.S)[1].split())
        starting, asked, stopping = re.fullmatch(r"start, restart: (.*); status: (.*); stop: (.*)", told).groups()
        for verb, text in (("start", starting), ("status", asked), ("stop", stopping)):
            words = set(text.split(" | ")) - {"still-stopping (restart)"}
            self.assertEqual({s for states in broker.STATES[verb].values() for s in states}, words)

    def test_the_closed_values(self):
        for name in ("settings", "guard"):
            told = re.search(rf"^    {name} +(.*?);", self.head, re.M)[1]
            self.assertEqual(set(broker.VALUES[name]), {*told.split(" | "), "-"})
        for reason in (broker.STILL_STARTING, broker.STARTING, broker.BUSY):
            self.assertIn(f'"{reason}"', self.control)

    def test_one_start_gives_up_within_the_time_that_is_counted_for_it(self):
        self.assertEqual(float(re.search(r"^START_LIMIT_S = ([\d.]+)", self.control, re.M)[1]), broker.ONE_START_S)
        lock = float(re.search(r"^LOCK_LIMIT_S = ([\d.]+)", self.control, re.M)[1])
        stop = float(re.search(r"^STOP_LIMIT_S = ([\d.]+)", self.control, re.M)[1])
        self.assertGreater(Config.live("/r").broker_call_wait_s, lock + max(stop, broker.ONE_START_S))

    def test_what_a_broker_is(self):
        """The sign in its command line is the one that control.py goes by."""
        self.assertEqual(re.search(r'^MODULE = "(.*)"', self.control, re.M)[1], broker.MODULE)


class Read(unittest.TestCase):
    def test_a_sound_answer(self):
        r = broker.read("status", 0, f"{GOOD}\nrun this\nand a third\n")
        self.assertEqual((r.state, r.address, r.hosted, r.reason, r.open, r.cut, r.settings, r.guard, r.todo),
                         ("running", "/x/broker%20sock", "on", "-", "2", "0", "applied", "ok", "run this"))
        self.assertEqual(r.calls, 2)

    def test_open_calls_that_are_not_a_number_are_not_zero(self):
        for text in ("unknown", "-"):
            r = broker.read("status", 0, GOOD.replace("open=2", f"open={text}"))
            self.assertIsNone(r.calls)
            self.assertFalse(r.answers)

    def test_what_is_no_sound_answer(self):
        for code, text in ((0, ""), (0, "\n"), (0, "running"), (0, GOOD.replace(" cut=0", "")),
                           (0, f"{GOOD} state=running"), (0, GOOD.replace("open=2", "open=-1")),
                           (0, GOOD.replace("open=2", "open=2\u0662")), (0, GOOD.replace("open=2", "open=many")),
                           (0, GOOD.replace("running", "not-running")), (3, GOOD), (1, GOOD), (0, f"\n{GOOD}"),
                           (0, GOOD.replace("hosted=on", "hosted=maybe")), (64, ""), (-9, GOOD)):
            with self.subTest(code=code, text=text):
                self.assertIsNone(broker.read("status", code, text))

    def test_a_field_that_is_not_known_is_left_out(self):
        r = broker.read("status", 0, f"{GOOD} key=PLANTED")
        self.assertEqual(r.state, "running")
        self.assertNotIn("PLANTED", repr(r))

    def test_a_value_that_is_not_known(self):
        """Only its place is kept: a newer broker may have more words, and none of them is shown as it stands."""
        text = GOOD.replace("applied", "PLANTED").replace("guard=ok", "guard=PLANTED").replace(
            "/x/broker%20sock", "PLANTED").replace("reason=-", "reason=PLANTED!")
        r = broker.read("status", 0, text)
        self.assertEqual((r.settings, r.guard, r.address, r.reason), ("unknown", "unknown", None, "unknown"))
        self.assertNotIn("PLANTED", repr(r))
        for address in ("relative/x", "/x\x1b[31m", "/x<y>", "/" + "x" * 400, "/x‹y"):
            self.assertIsNone(broker.read("status", 0, GOOD.replace("/x/broker%20sock", address)).address)

    def test_the_second_line_is_foreign_text(self):
        r = broker.read("status", 0, f"{GOOD}\nrun \x1b[31mthis\x07 › password=PLANTED\n")
        (note,) = [n for n in broker.notes(r) if "run" in n]
        self.assertIn("‹run this password=***›", note)
        self.assertRegex(note, "for the owner.*an agent shows it.*runs none of it")
        self.assertEqual(broker.advice(broker.read("status", 0, GOOD)), [])


class Notes(unittest.TestCase):
    def note(self, **values):
        text = GOOD
        for name, value in values.items():
            text = re.sub(rf"\b{name}=\S+", f"{name}={value}", text)
        return broker.notes(broker.read("status", 0, text))

    def test_hosted_use_is_told(self):
        self.assertEqual(self.note(), ["hosted use is on"])
        self.assertEqual(self.note(hosted="off", reason="not-enabled", settings="not-set-up"),
                         ["hosted use is off: ‹not-enabled›; ccg's settings: not-set-up"])
        self.assertEqual(self.note(guard="changed"), ["hosted use is on; the guard of the saved key: changed"])
        self.assertEqual(self.note(hosted="unknown", open="unknown"), ["whether hosted use is on is not known"])


class Ask(unittest.TestCase):
    def test_the_command_for_a_start(self):
        cfg = Config.live("/repo", {"HOME": "/home/x"})
        what = launch.broker(cfg, {"HOME": "/home/x", "PATH": "/bin", "LD_PRELOAD": "p"}, "start")
        self.assertEqual(what.argv, ("/repo/cpg/infra/ccg-broker.sh", "start"))
        argv = launch.scope_command(cfg, what)
        self.assertEqual(argv[:3], ["/usr/bin/systemd-run", "--user", "--scope"])
        self.assertIn("--description=broker", argv)
        self.assertFalse([a for a in argv if a.startswith("--unit") or "LD_PRELOAD" in a])
        at = argv.index("/usr/bin/env")
        self.assertEqual(argv[at:], ["/usr/bin/env", "-i", "PATH=/bin", "HOME=/home/x", *what.argv])

    def test_the_limits(self):
        cfg = Config.live("/repo")
        self.assertEqual((cfg.broker_start_wait_s, cfg.broker_call_wait_s), (40, 45))
        self.assertEqual(cfg.broker_script + cfg.broker_socket, "")


STOPPED = "state=stopped socket=/x/sock hosted=- reason=- open=0 cut=0 settings=- guard=-\n"


class Whose(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)

    def found(self, address=None, socket=""):
        """Of this test's own: with the everyday setting, others on this machine are seen too."""
        cfg = dataclasses.replace(self.box.cfg, broker_socket=socket)
        mine = {p.pid for p in self.box.processes}
        return tuple([p.pid for p in some if p.pid in mine] for some in broker.brokers(cfg, address))

    def test_by_the_checkout_in_its_command_line(self):
        mine, other = (self.box.broker_by_hand(r, "--simple-key") for r in (None, self.box.tmp / "other"))
        self.assertEqual(self.found(), ([mine.pid], [other.pid]))
        self.assertEqual(self.found("/x/y"), ([mine.pid], [other.pid]))
        self.assertEqual(self.found(socket="/x/y"), ([], []))

    def test_one_with_a_socket_of_its_own_is_another_matter(self):
        self.box.broker_by_hand(None, "--socket", "/x/y")
        far = self.box.broker_by_hand(self.box.tmp / "other", "--socket=/x/a b")
        self.assertEqual(self.found(), ([], []))
        self.assertEqual(self.found("/x/a%20b"), ([], [far.pid]))
        self.assertEqual(self.found(socket="/x/a b"), ([], [far.pid]))

    def test_the_end_of_one_that_the_list_could_not_look_at(self):
        """An error in the look itself, not in an answer."""
        self.box.broker_by_hand()
        result = ending.end_broker(self.box.cfg, self.box.environ(), None, "x")
        self.assertEqual((result.stopped, self.box.broker_pid()), (True, 0))

    def test_through_a_link_to_the_checkout(self):
        link = self.box.tmp / "link"
        link.symlink_to(self.box.tree)
        mine = self.box.broker_by_hand(link, "--simple-key")
        self.assertEqual(self.found(), ([mine.pid], []))

    def test_one_that_cannot_be_looked_at_is_not_passed_over(self):
        with mock.patch.object(broker.os, "stat", side_effect=PermissionError):
            self.assertRaises(PermissionError, broker.brokers, self.box.cfg)

    def end(self, status, foreign=(), ours=()):
        """`end_broker` with a planted answer to `status`; (what the entry point was asked, what is left)."""
        asked = []

        def ask(cfg, environ, verb, limit_s):
            asked.append(verb)
            if verb == "status" and status is None:
                raise broker.NoAnswer("planted")
            return broker.read(*(status if verb == "status" else ("stop", 0, STOPPED)))
        found = [broker.Process(1, os.getuid(), (f"{root}/cpg/.venv/bin/python", "-I", "-m", broker.MODULE, *more), {}, "")
                 for root, more in (*((self.box.tmp / "other", f) for f in foreign), *((self.box.tree, o) for o in ours))]
        cfg = dataclasses.replace(self.box.cfg, broker_socket="")
        with mock.patch.object(broker, "ask", ask), mock.patch.object(broker, "_running", lambda: found):
            return asked, ending.end_broker(cfg, self.box.environ(), None, "x").left

    def test_whose_it_is_is_asked_again_before_the_end(self):
        """One unanswered question is no proof that it is ours. The entry point would stop any."""
        running = ("status", 0, "state=running socket=/x/sock hosted=off reason=- open=0 cut=0 settings=- guard=-\n")
        own = ("--socket", "/x/sock")
        for name, status, foreign, ours, words in (
                ("another's, at the address it tells", running, [own], [], "another checkout"),
                ("another's, and no answer", None, [own], [], "whose it is cannot be told"),
                ("another's beside ours, and no answer", None, [own], [()], "whose it is cannot be told"),
                ("it answers, and no process of it is found", running, [], [], "whose it is cannot be told")):
            with self.subTest(name):
                asked, left = self.end(status, foreign, ours)
                self.assertNotIn("stop", asked)
                self.assertIn(words, left)
        asked, left = self.end(None, [], [()])  # ours by its process, and no other
        self.assertIn("stop", asked)

    def test_a_program_that_only_names_the_module(self):
        for argv in (["/bin/sleep", "60"], ["/usr/bin/python3", "-c", "import time; time.sleep(60)", "-m", broker.MODULE]):
            self.box.spawn(argv)
        self.box.spawn(["/bin/bash", "-c", "read x; : -m ccg.broker.server"], stdin=subprocess.PIPE)
        self.assertEqual(self.found(), ([], []))


if __name__ == "__main__":
    unittest.main()
