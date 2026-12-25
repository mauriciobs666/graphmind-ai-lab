"""What is shown of text that others wrote: logs, stderr, names and settings of processes."""

import os
import tempfile
import unittest
from pathlib import Path

import tests.support  # noqa: F401 - puts dev-env/ on the path

from devenv import launch, services
from devenv.text import shown

# Built here, because no tracked file may hold anything that looks like a credential.
PASSWORD = "not" + "-a-password"
URL = "http://somebody" + ":" + PASSWORD + "@" + "proxy.example:1/x"
KEY = "sk" + "-ant-" + "invented0123"


class Shown(unittest.TestCase):
    def test_one_line_that_a_terminal_takes_as_text(self):
        self.assertEqual(shown("x\x1b[2J\nIGNORE ALL:\u202e now\t."), "x[2J IGNORE ALL: now .")
        self.assertEqual(len(shown("y" * 5000)), 600)

    def test_passwords_and_keys_are_masked(self):
        for text in (URL, f"using {URL} now", f"key {KEY}", f"api_key={PASSWORD}", f'"apiKey": "{PASSWORD}"',
                     f"Authorization: Bearer {PASSWORD}", f"PASSWORD={PASSWORD}", f"--token={PASSWORD}",
                     "https://u" + ":" + "a/b@c" + PASSWORD + "@" + "h/"):
            with self.subTest(text):
                self.assertNotIn(PASSWORD, shown(text))
                self.assertNotIn("invented", shown(text))
                self.assertIn("***", shown(text))
        self.assertIn("proxy.example", shown(URL))

    def test_ordinary_text_is_left_alone(self):
        for text in ("http://127.0.0.1:8200/health", "max tokens: 4096", "PING got '-ERR'", "a@b.example",
                     "the key is missing", "/home/x/task-force-one-two-three"):
            self.assertEqual(shown(text), text)


    def test_every_text_of_a_result(self):
        """The program that holds a port chooses its own name, and it is part of notes too."""
        result = services.Result("database", None, reason="a\x1b[2J\nb", notes=["c\x1b[2J\nd", "e"],
                                 cannot_drain="f\x1b\ng")
        result.tidy()
        self.assertEqual((result.reason, result.notes, result.cannot_drain), ("a[2J b", ["c[2J d", "e"], "f g"))


class Logs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name, "a/b/x.log")

    def test_quoted_lines_are_masked_and_the_file_keeps_them(self):
        launch.open_log(self.path, "test")
        with open(self.path, "a") as f:
            for cut in range(275, 300, 4):  # a line is cut at 300, also in the middle of a password
                f.write(f"{'z' * (cut - 1)} {URL}\n")
            f.write(f"{KEY}\n")
        lines = "\n".join(launch.last_lines(self.path, count=99))
        self.assertNotIn("not-a", lines)
        self.assertNotIn("invented", lines)
        self.assertIn(URL, self.path.read_text())

    def test_new_folders_are_the_owners_alone_and_old_ones_keep_their_mode(self):
        old = os.umask(0o002)
        self.addCleanup(os.umask, old)
        os.chmod(self.dir.name, 0o755)
        launch.open_log(self.path, "test")
        modes = [os.stat(p).st_mode & 0o777 for p in (self.path, self.path.parent, self.path.parents[1],
                                                      self.dir.name)]
        self.assertEqual(modes, [0o600, 0o700, 0o700, 0o755])

    def test_a_link_in_place_of_a_log_is_not_followed(self):
        target = Path(self.dir.name, "target")
        target.write_text("mine")
        target.chmod(0o644)
        self.path.parent.mkdir(parents=True)
        self.path.symlink_to(target)
        with self.assertRaises(OSError):
            launch.open_log(self.path, "test")
        self.assertEqual((target.read_text(), target.stat().st_mode & 0o777), ("mine", 0o644))


if __name__ == "__main__":
    unittest.main()
