"""Parts of `stop` that need no services."""

import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests.support import CLEAN, HERE, SCRATCH

from devenv import database_end, ending, identity, mark, sessions, stop, units
from devenv.config import Config

LIVE = Config.live("/repo", {"HOME": "/home/x"})


class Everyday(unittest.TestCase):
    def test_the_limits(self):
        """Every test shortens them, so a wrong everyday value would show nowhere else."""
        self.assertEqual((LIVE.answer_wait_s, LIVE.drain_wait_s, LIVE.drain_pause_s, LIVE.status_wait_s),
                         (120, 90, 1, 12))
        self.assertEqual((LIVE.stop_wait_s, LIVE.unit_stop_wait_s, LIVE.save_wait_s, LIVE.shutdown_wait_s),
                         (45, 60, 120, 60))
        self.assertEqual((mark.PINGS, mark.APART_S), (3, 1))
        self.assertEqual((LIVE.ss, LIVE.claude), ("/usr/bin/ss", "/home/x/.local/bin/claude"))


class Managed(unittest.TestCase):
    def test_a_child_of_a_server_that_was_started_by_hand(self):
        """No unit says whose it is; only its parent does."""
        parent = subprocess.Popen(["/bin/bash", "-c", "sleep 60 & echo $!; wait"], env=CLEAN,
                                  stdout=subprocess.PIPE, start_new_session=True)
        self.addCleanup(parent.stdout.close)
        self.addCleanup(parent.wait)
        self.addCleanup(os.killpg, parent.pid, signal.SIGKILL)
        child = int(parent.stdout.readline())
        for ours, expected in ((True, True), (False, False)):
            look = stop._Look.__new__(stop._Look)
            look.cfg = LIVE
            look.found = stop.Found(services={"main-server": SimpleNamespace(
                ours=ours, finding=SimpleNamespace(process=SimpleNamespace(pid=parent.pid)))})
            self.assertEqual((look._managed(parent.pid), look._managed(child)), (expected, expected))
        self.assertTrue(look._managed(os.getpid()))
        self.assertFalse(look._managed(os.getppid()))


class Ending(unittest.TestCase):
    def test_a_process_that_is_no_longer_the_one_gets_no_signal(self):
        """The number is somebody else's by now, which only the second look shows."""
        p = subprocess.Popen(["sleep", "60"], env=CLEAN)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        result = ending.Ended("x")
        ending.end_process(LIVE, p.pid, lambda: False, result)
        with self.assertRaises(subprocess.TimeoutExpired):
            p.wait(1)
        ending.end_process(LIVE, p.pid, lambda: True, result)
        self.assertEqual((p.wait(5), result.texts), (-signal.SIGTERM, []))
        ending.end_process(LIVE, p.pid, lambda: True, result)  # it has gone: nothing to do

    def test_a_database_that_is_not_the_listed_container_is_left(self):
        """Compared again just before it would be ended: by its id, whatever its other signs say."""
        def finding(id_, kind=identity.OURS):
            return identity.Finding(kind, "what" if kind != identity.OURS else "",
                                    container=SimpleNamespace(id=id_) if id_ else None)
        gone = finding(None, identity.ABSENT)
        for listed, now, left in ((finding("a"), finding("a"), False), (finding("a"), finding("b"), True),
                                  (gone, finding("a"), True), (finding("a"), finding(None, identity.UNKNOWN), True)):
            with self.subTest(listed=listed, now=now):
                self.assertEqual(bool(database_end.look(listed, lambda name: now)[1]), left)
                if now.kind == identity.OURS and left:
                    with mock.patch.object(ending.launch, "ccg_down") as down:
                        result = ending.end_ccg(LIVE, {}, lambda name: now, listed, "ccg's database")
                    self.assertIn("another container has taken its place", result.left)
                    down.assert_not_called()

    def test_a_process_beyond_its_number(self):
        """A number that another process has by now is not the one of the list."""
        first, second = (subprocess.Popen(["sleep", "60"], env=CLEAN) for _ in range(2))
        for p in (first, second):
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
        before = sessions.birth(first.pid)
        self.assertEqual((before[0], before[1].isdigit()), (first.pid, True))
        self.assertEqual(sessions.birth(first.pid), before)
        self.assertNotEqual(sessions.birth(1)[1], before[1])

    def test_the_unit_of_a_process(self):
        group = Path("/proc/self/cgroup").read_text().strip().rsplit("/", 1)[-1]
        self.assertEqual(units.unit_of(os.getpid()), group.removesuffix(".service") if ".service" in group else "")
        self.assertEqual(units.unit_of(2 ** 22 + 1), "")


class Signals(unittest.TestCase):
    def test_another_one_does_not_cut_the_cleanup_short(self):
        program = f"""if True:
            import os, signal, sys
            sys.path.insert(0, {str(HERE.parent)!r})
            from devenv import stop
            signal.signal(signal.SIGQUIT, signal.SIG_DFL)  # ignored when the tests run in the background
            stop.hold_signals()
            try:
                os.kill(os.getpid(), int(sys.argv[1]))
                signal.pause()
            finally:
                for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
                    os.kill(os.getpid(), number)
                print("cleaned up")"""
        for number, code in ((signal.SIGHUP, 129), (signal.SIGTERM, 143), (signal.SIGQUIT, 131),
                             (signal.SIGINT, -signal.SIGINT)):
            with self.subTest(number):
                done = subprocess.run(["/usr/bin/python3", "-I", "-c", program, str(int(number))], env=CLEAN,
                                      capture_output=True, text=True, timeout=60)
                self.assertEqual(done.returncode, code)
                self.assertEqual(done.stdout, "cleaned up\n", done.stderr)


class Showing(unittest.TestCase):
    def test_the_list(self):
        found = stop.Found(parts={"One": [], "Two": [stop.Line("a\x1b[2J b"), stop.Line("c", False)]})
        self.assertEqual(found.text(), "One: none\nTwo:\n  ! a[2J b\n    c")
        self.assertTrue(found.asks)
        self.assertFalse(stop.Found(parts={"Two": [stop.Line("c", False)]}).asks)

    def test_a_program_is_named_without_its_arguments(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            here = os.path.realpath(d)
            Path(here, "tool.py").write_text("import time; print(flush=True); time.sleep(60)\n")
            for argv, expected in ((["/usr/bin/python3", "-I", "tool.py", "secret"], "python3 tool.py"),
                                   (["/usr/bin/python3", "-c", "import time; print(flush=True); time.sleep(60)", "secret"],
                                    "python3"),
                                   (["/bin/bash", "-c", "echo; read -t 60 <> <(:)", "secret"], "bash"),
                                   (["/usr/bin/tail", "-f", "tool.py"], "tail")):
                with self.subTest(argv):
                    p = subprocess.Popen(argv, cwd=here, env=CLEAN, stdout=subprocess.PIPE)
                    try:
                        p.stdout.readline()
                        self.assertEqual(stop.described(LIVE, p.pid, "x"), f"{expected} (process {p.pid}, in {here})")
                    finally:
                        p.kill()
                        p.wait()
                        p.stdout.close()
            self.assertEqual(stop.described(LIVE, p.pid, "redis-cli"), f"redis-cli (process {p.pid})")


if __name__ == "__main__":
    unittest.main()
