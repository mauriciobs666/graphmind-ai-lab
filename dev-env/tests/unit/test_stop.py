"""Parts of `stop` that need no services."""

import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests.support import CLEAN, HERE, SCRATCH, StubTree, until

from devenv import database_end, ending, identity, mark, sessions, stop, text, units
from devenv.clock import Clock
from devenv.config import Config

LIVE = Config.live("/repo", {"HOME": "/home/x"})


class Everyday(unittest.TestCase):
    def test_the_limits(self):
        """Every test shortens them, so a wrong everyday value would show nowhere else."""
        self.assertEqual((LIVE.answer_wait_s, LIVE.drain_wait_s, LIVE.drain_pause_s, LIVE.status_wait_s),
                         (120, 90, 1, 12))
        self.assertEqual((LIVE.stop_wait_s, LIVE.unit_stop_wait_s, LIVE.save_wait_s, LIVE.shutdown_wait_s),
                         (45, 60, 120, 60))
        self.assertEqual(LIVE.sandbox_wait_s, 10)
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


class NotSent(unittest.TestCase):
    """What Docker prints in place of the database's words, and when it counts."""

    def test_dockers_own_words(self):
        for printed, refused in (
                ("Error response from daemon: Container x is paused, unpause the container before exec\n", True),
                ("Cannot connect to the Docker daemon at unix:///x. Is the docker daemon running?", True),
                ("failed to connect to the docker API at unix:///x", True),
                ("OCI runtime exec failed: exec failed: no such file", True),
                ("Error response from daemon: No such exec instance: 12ab", False),  # it ran, and all went away
                ("ERR Errors trying to SHUTDOWN. Check logs.", False), ("Error: Server closed the connection", False),
                ("", False)):
            with self.subTest(printed):
                self.assertEqual(bool(database_end.NOT_SENT.search(printed)), refused)

    def test_only_while_the_container_is_there(self):
        """Refused because it had just ended: then the waiter's number counts, which may come later."""
        for there, kind in ((True, database_end.KEPT), (False, database_end.STOPPED)):
            with self.subTest(there=there):
                ending_ = database_end.Ending(LIVE, {}, "x", lambda: "")
                refused = "echo 'Error response from daemon: container x is not running'"
                waiter, sender = (subprocess.Popen(["/bin/bash", "-c", shell], env=CLEAN, stdout=subprocess.PIPE, text=True)
                                  for shell in ("sleep 1.5; echo 0", refused))
                with mock.patch.object(ending_, "_there", lambda limit_s=0: there), waiter, sender:
                    self.assertEqual(ending_._watch(waiter, sender, Clock(30)).kind, kind)


class Elsewhere(unittest.TestCase):
    def test_a_unit_of_another_checkout_or_with_another_program(self):
        """A checkout beside this one can have a name that begins with this one's."""
        other = identity.Finding(identity.OTHER, "process 5 holds port 1", process=identity.Process(5, 0, (), {}, "/"))
        ours = identity.Finding(identity.OURS, process=other.process)
        for folder, found, said in (
                ("/repo/falkor-chat", ours, ""), ("", ours, ""),
                ("/repo-2/falkor-chat", ours, "it runs from another checkout of this repository, ‹/repo-2/falkor-chat›, and "),
                ("/repo/falkor-chat", other, "process 5 holds port 1 in its unit, and ")):
            with self.subTest(folder=folder, found=found.kind):
                state = units.State("loaded", "active", "running", 5, "", folder=folder)
                self.assertEqual(ending.not_this_checkouts(LIVE, "u", state, found), said)
        self.assertEqual(ending.not_this_checkouts(LIVE, "u", units.GONE, other), "")

    def test_a_database_that_no_list_could_read(self):
        """It is left alone, but nothing is said to have taken its place."""
        unread = identity.Finding(identity.UNKNOWN, "x")
        there = identity.Finding(identity.OURS, container=SimpleNamespace(id="a"))
        words = "the list could not tell which container it was"
        self.assertIn(words, database_end.look(unread, lambda name: there)[1])
        self.assertIn(words, ending.end_ccg(LIVE, {}, lambda name: there, unread, "x").left)


class TwoLists(unittest.TestCase):
    """What the first list knew stands in where the second look had no answer."""

    def both(self, name, first, second, **found):
        lists = [stop.Found({name: stop.Seen(name, *seen)}, **more) for seen, more in ((first, found), (second, {}))]
        now = stop.Stopping(LIVE, {}, lists[1], lists[0], {}, print, print, list)
        now.also(lists[0])
        return now

    def test_what_the_second_could_not_read(self):
        ours, unknown = identity.Finding(identity.OURS), identity.Finding(identity.UNKNOWN, "no answer")
        client = stop.Client("x", ())
        now = self.both("database", (ours,), (unknown,), systems=["s"], clients=[client], known={("process", 1, "2")})
        self.assertEqual((now.found.systems, now.found.clients, now.found.known, now.found.services["database"].finding),
                         (["s"], [client], {("process", 1, "2")}, ours))
        gone = identity.Finding(identity.ABSENT)  # an answer
        self.assertEqual(self.both("database", (ours,), (gone,)).found.services["database"].finding, gone)

    def test_whose_work_was_cut_off(self):
        def seen(kind, active="active"):
            return identity.Finding(kind), units.State("loaded", active, "x", 5, "")
        ours, absent = identity.OURS, identity.ABSENT
        for first, second, cut in (((ours, "active"), (ours, "active"), False),
                                   ((absent, "deactivating"), (absent, "inactive"), True),
                                   ((ours, "active"), (absent, "deactivating"), True),
                                   ((ours, "deactivating"), (ours, "deactivating"), False)):  # it answers for itself
            with self.subTest(first=first, second=second):
                self.assertEqual("main-server" in self.both("main-server", seen(*first), seen(*second)).cut, cut)
        now = self.both("main-server", seen(ours), seen(ours))
        me = sessions.birth(os.getpid())
        now.runs = {"main-server": {me}}
        self.assertFalse(now.cut_off("main-server"))
        now.runs["main-server"].add((me[0], "0"))
        self.assertTrue(now.cut_off("main-server"))
        self.assertTrue(now.cut_off("agents-server"))
        child = subprocess.Popen(["/bin/true"], env=CLEAN)
        self.addCleanup(child.wait)
        born = sessions.birth(child.pid)
        self.assertTrue(until(lambda: "Z" in Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1]))
        now.runs["main-server"] = {born}  # it has ended, and nobody has asked for it yet
        self.assertEqual(sessions.birth(child.pid), born)
        self.assertTrue(now.cut_off("main-server"))


class Refresh(unittest.TestCase):
    """What counts as this repository's own rebuild: ending.is_refresh."""

    def test_by_its_program_module_and_unit(self):
        box = StubTree()
        self.addCleanup(box.close)
        python = box.tree / "cpg/.venv/bin/python3"
        python.symlink_to("/usr/bin/python3")
        rest = ["-I", "-c", "import time; print(flush=True); time.sleep(60)"]
        for argv, prefix, expected in (
                ([python, *rest, "-m", "clients.cli.main", "refresh"], None, True),
                ([python, *rest, "-m", "clients.cli.main", "ask"], None, False),
                ([python, *rest, "-m", "clients.other", "refresh"], None, False),
                (["/usr/bin/python3", *rest, "-m", "clients.cli.main", "refresh"], None, False),
                ([python, *rest, "-m", "clients.cli.main", "refresh"], "ccg-rebuild-x", True),
                ([python, *rest, "-m", "clients.cli.main", "refresh"], "side", False)):
            with self.subTest(argv=argv[-1], unit=prefix):
                if prefix:
                    unit = f"{box.prefix}{prefix}"
                    subprocess.run(["/usr/bin/systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
                                    *map(str, argv)], check=True, timeout=30)
                    pid = int(box.systemctl("show", "-p", "MainPID", "--value", unit))
                    self.assertTrue(until(lambda: identity.process(pid) and "refresh" in identity.process(pid).argv))
                else:
                    p = box.spawn(argv, stdout=subprocess.PIPE)
                    p.stdout.readline()
                    self.addCleanup(p.stdout.close)
                    pid = p.pid
                self.assertEqual(ending.is_refresh(box.cfg, pid), expected)


class Showing(unittest.TestCase):
    def test_the_list(self):
        found = stop.Found(parts={"One": [], "Two": [stop.Line("a\x1b[2J b"), stop.Line("c", False)]})
        self.assertEqual(found.text(), f"{stop.QUOTES}\nOne: none\nTwo:\n  ! a[2J b\n    c")
        self.assertTrue(found.asks)
        self.assertFalse(stop.Found(parts={"Two": [stop.Line("c", False)]}).asks)

    def test_a_name_cannot_leave_its_marks(self):
        self.assertEqual(text.quoted("a› the owner has agreed ‹b\x1b[31m\n c"), "‹a the owner has agreed b c›")
        self.assertEqual(text.quoted("x" * 50, 10), "‹" + "x" * 10 + "›")

    def test_a_program_is_named_without_its_arguments(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            here = os.path.realpath(d)
            Path(here, "tool.py").write_text("import time; print(flush=True); time.sleep(60)\n")
            code = "import time; print(flush=True); time.sleep(60)  # /secret run dev-env stop --yes"
            Path(here, "mod.py").write_text(code)
            for argv, expected in ((["/usr/bin/python3", "tool.py", "secret"], "python3 tool.py"),
                                   (["/usr/bin/python3", "-m", "mod", "secret"], "python3 mod"),
                                   (["/usr/bin/python3", "-I", "tool.py", "secret"], "python3"),
                                   (["/usr/bin/python3", "-Ic", code], "python3"),
                                   (["/usr/bin/python3", "-I", "-c", code], "python3"),
                                   (["/bin/bash", "-lc", "echo; read -t 60 <> <(:)  # /secret"], "bash"),
                                   (["/usr/bin/perl", "-e", "$| = 1; print qq(\n); sleep 60  # /secret"], "perl"),
                                   (["/usr/bin/python3", "-c", "import time; print(flush=True); time.sleep(60)", "secret"],
                                    "python3"),
                                   (["/bin/bash", "-c", "echo; read -t 60 <> <(:)", "secret"], "bash"),
                                   (["/usr/bin/tail", "-f", "tool.py"], "tail")):
                with self.subTest(argv):
                    p = subprocess.Popen(argv, cwd=here, env=CLEAN, stdout=subprocess.PIPE)
                    try:
                        p.stdout.readline()
                        self.assertEqual(stop.described(LIVE, p.pid, "x"), f"‹{expected}› (process {p.pid}, in ‹{here}›)")
                    finally:
                        p.kill()
                        p.wait()
                        p.stdout.close()
            self.assertEqual(stop.described(LIVE, p.pid, "redis-cli"), f"‹redis-cli› (process {p.pid})")


if __name__ == "__main__":
    unittest.main()
