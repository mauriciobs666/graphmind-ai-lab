"""Parts of `stop` that need no services."""

import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.support import CLEAN, HERE, SCRATCH

from devenv import stop
from devenv.config import Config

LIVE = Config.live("/repo", {"HOME": "/home/x"})


class Everyday(unittest.TestCase):
    def test_the_limits(self):
        """Every test shortens them, so a wrong everyday value would show nowhere else."""
        self.assertEqual((LIVE.answer_wait_s, LIVE.drain_wait_s, LIVE.drain_pause_s, LIVE.status_wait_s),
                         (120, 90, 1, 12))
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


class Signals(unittest.TestCase):
    def test_another_one_does_not_cut_the_cleanup_short(self):
        program = f"""if True:
            import os, signal, sys
            sys.path.insert(0, {str(HERE.parent)!r})
            from devenv import stop
            stop.hold_signals()
            try:
                os.kill(os.getpid(), int(sys.argv[1]))
                signal.pause()
            finally:
                for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
                    os.kill(os.getpid(), number)
                print("cleaned up")"""
        for number, code in ((signal.SIGHUP, 129), (signal.SIGTERM, 143), (signal.SIGINT, -signal.SIGINT)):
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
