"""How the main database last ended (devenv/last_end.py). The lines are those of the real image."""

import unittest
from unittest import mock

from tests.support import StubTree

from devenv import identity, last_end

SHUTDOWN = "1:M 26 Dec 2026 03:39:49.799 * User requested shutdown..."
SAVED = "1:M 26 Dec 2026 03:39:49.819 * DB saved on disk"
READY = "1:M 26 Dec 2026 03:39:49.819 # Redis is now ready to exit, bye bye..."
CHILD = "71:C 26 Dec 2026 03:39:49.819 * DB saved on disk"


class Log(unittest.TestCase):
    def test_what_proves_the_save(self):
        for lines, proven in (
                ([SHUTDOWN, SAVED, READY], True),
                ([SAVED, SHUTDOWN, "1:M x * BGSAVE done", SAVED, "x", READY], True),
                ([SAVED, SHUTDOWN, READY], False),                       # an earlier save
                ([SHUTDOWN, CHILD, READY], False),                       # a background save's child
                ([SHUTDOWN, SAVED], False),
                ([SHUTDOWN, READY, SAVED], False),
                ([SHUTDOWN, SAVED, READY, SHUTDOWN], False),             # the last request counts
                ([SAVED, READY], False), ([], False)):
            with self.subTest(lines):
                self.assertEqual(last_end.proves("\n".join(lines)), proven)
                self.assertEqual(last_end.proves("\r\n".join(lines) + "\r\n"), proven)


class Read(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)

    def read(self, *args, **state):
        self.box.ended_database(*args, **state)
        found = identity.find(self.box.cfg, "database", self.box.environ())
        self.assertEqual((found.kind, found.container), (identity.ABSENT, None))
        return last_end.read(self.box.cfg, self.box.environ(), found.ended)

    def test_saved(self):
        end = self.read()
        self.assertTrue(end.saved)
        self.assertRegex(end.text, r"^saved when it ended, at 2026-12-25 \d\d:00:00$")

    def test_everything_else(self):
        """An earlier run of the same container can have ended well: only what came after the last start counts."""
        for args, state in (((139, []), {}), ((137,), {}), ((0, []), {}),
                            ((0,), {"StartedAt": "2026-12-25T11:00:00Z"})):
            with self.subTest(args=args, state=state):
                end = self.read(*args, **state)
                self.assertFalse(end.saved)
                self.assertRegex(end.text, r"^ended without `dev-env stop`; writes since its last save may be missing "
                                           rf"\(exit code {args[0]}, at 2026-12-25 \d\d:00:00\)$")

    def test_a_log_that_cannot_be_read(self):
        self.box.docker_says("fail", "logs")
        self.assertFalse(self.read().saved)
        self.box.docker_says("fail")
        self.assertTrue(self.read().saved)
        ended = identity.find(self.box.cfg, "database", self.box.environ()).ended
        with mock.patch.object(last_end.subprocess, "run", side_effect=last_end.subprocess.TimeoutExpired("x", 1)):
            self.assertFalse(last_end.read(self.box.cfg, {}, ended).saved)


class Name(unittest.TestCase):
    def test_an_ended_container_does_not_hold_the_name(self):
        """With another mount it is not ours, and a running one on our volume counts all the same."""
        box = StubTree()
        self.addCleanup(box.close)
        db = box.ended_database()
        db["Mounts"][0]["Destination"] = "/data"
        box.set_containers([db])
        found = identity.find(box.cfg, "database", box.environ())
        self.assertEqual((found.kind, found.ended), (identity.OTHER, None))
        self.assertIn("exited", found.what)
        ours, other = box.ended_database(), box.ended_database()
        other["Name"], other["Id"] = "/somebody", "a" * 64
        other["State"]["Status"] = "running"
        box.set_containers([ours, other])
        found = identity.find(box.cfg, "database", box.environ())
        self.assertEqual((found.kind, found.ended.id), (identity.OTHER, ours["Id"]))
        self.assertIn("is using the volume", found.what)


if __name__ == "__main__":
    unittest.main()
