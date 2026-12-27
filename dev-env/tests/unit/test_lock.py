"""The one lock of start and stop (plan 3.2, step 1)."""

import fcntl
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.support import until

from devenv.lock import Busy, Lock, holder, is_held, holders


def held(path) -> bool:
    """Asked of the kernel through a second descriptor, not of the class under test."""
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


class LockTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name, "state/dev-env.lock")

    def test_it_is_held_inside_and_free_after_also_after_an_error(self):
        with self.assertRaises(ZeroDivisionError):
            with Lock(self.path, "start", 1) as lock:
                self.assertTrue(held(self.path))
                self.assertIsNone(lock.waited)
                1 / 0
        self.assertFalse(held(self.path))

    def test_a_later_caller_waits_and_records_for_what_and_how_long(self):
        said = []
        first = Lock(self.path, "stop", 1)
        first.__enter__()
        threading.Timer(0.6, first.__exit__, (None, None, None)).start()
        with Lock(self.path, "start", 10, said.append) as lock:
            self.assertEqual(lock.waited["for"], ["stop"])
            self.assertGreater(lock.waited["seconds"], 0.3)
            self.assertLess(lock.waited["seconds"], 5)
        self.assertEqual(len(said), 1)
        self.assertIn("stop", said[0])

    def test_after_the_limit_it_gives_up_and_the_holder_keeps_it(self):
        with Lock(self.path, "start", 1):
            began = time.monotonic()
            with self.assertRaises(Busy) as caught:
                Lock(self.path, "start", 0.5).__enter__()
            self.assertGreaterEqual(time.monotonic() - began, 0.5)
            self.assertEqual(caught.exception.waited["for"], ["start"])
            self.assertTrue(held(self.path))

    def test_a_holder_that_says_nothing_is_still_waited_for(self):
        self.path.parent.mkdir(parents=True)
        for content in ("", "not json", "[]", '{"command": 5}'):
            self.path.write_text(content)
            with self.subTest(content), open(self.path) as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                with self.assertRaises(Busy) as caught:
                    Lock(self.path, "start", 0.2).__enter__()
                self.assertEqual(caught.exception.waited["for"], ["another dev-env"])

    def test_a_child_that_outlives_it_does_not_keep_it(self):
        with Lock(self.path, "start", 1):
            child = subprocess.Popen(["sleep", "30"], close_fds=False)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertFalse(held(self.path))
        links = [os.readlink(f"/proc/{child.pid}/fd/{fd}") for fd in os.listdir(f"/proc/{child.pid}/fd")]
        self.assertNotIn(str(self.path), links)

    def test_a_killed_holder_leaves_it_free(self):
        code = (f"import sys; sys.path.insert(0, {str(Path(__file__).parents[2])!r})\n"
                "from pathlib import Path; from devenv.lock import Lock; import time\n"
                f"Lock(Path({str(self.path)!r}), 'stop', 1).__enter__(); time.sleep(60)")
        child = subprocess.Popen(["/usr/bin/python3", "-B", "-c", code])
        self.assertTrue(until(lambda: self.path.exists() and held(self.path)))
        child.kill()
        child.wait()
        with Lock(self.path, "start", 1) as lock:
            self.assertIsNone(lock.waited)

    def test_is_held_sees_a_lock_and_takes_none(self):
        self.assertFalse(is_held(self.path))  # no file
        with Lock(self.path, "start", 1):
            self.assertTrue(is_held(self.path))
        self.assertFalse(is_held(self.path))
        shared = self.path.with_name("other")
        with open(shared, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertFalse(is_held(self.path))
        stop = threading.Event()
        looking = threading.Thread(target=lambda: [is_held(self.path) for _ in iter(stop.is_set, True)])
        looking.start()
        try:
            for _ in range(2000):
                self.assertFalse(held(self.path))
        finally:
            stop.set()
            looking.join()

    def test_the_processes_that_hold_a_lock(self):
        self.assertEqual(holders(self.path), [])
        with Lock(self.path, "start", 1):
            self.assertEqual(holders(self.path), [os.getpid()])
        self.assertEqual(holders(self.path), [])

    def test_who_holds_it(self):
        self.assertIsNone(holder(self.path))
        with Lock(self.path, "stop", 1):
            self.assertEqual(holder(self.path), {"command": "stop", "pid": os.getpid()})
            for text in ("", "[]", '{"command": "stop"}', '{"command": ["x"], "pid": "1"}'):
                self.path.write_text(text)
                self.assertEqual(holder(self.path), {"command": None, "pid": None}, text)
        self.assertIsNone(holder(self.path))

    def test_the_moment_between_two_holders_is_none_of_them(self):
        lock = Lock(self.path, "start", 1)
        seen = iter(("another dev-env", "stop", "another dev-env", "stop", "another dev-env", "start"))
        with mock.patch.object(lock, "_holder", lambda: next(seen)):
            for n in range(6):
                lock._waiting(n)
        self.assertEqual(lock.waited["for"], ["stop", "start"])

    def test_a_file_that_cannot_be_written_holds_all_the_same(self):
        """As on a full disk: only its name is missing."""
        with mock.patch("os.pwrite", side_effect=OSError(28, "No space left on device")), \
                Lock(self.path, "stop", 1):
            self.assertTrue(held(self.path))
            self.assertEqual(holder(self.path), {"command": None, "pid": None})
        self.assertFalse(held(self.path))


if __name__ == "__main__":
    unittest.main()
