"""What is shown of text that others wrote: logs, stderr, names and settings of processes."""

import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from tests.support import HERE  # and it puts dev-env/ on the path

from devenv import launch, services
from devenv.text import shown

# Built here, because no tracked file may hold anything that looks like a credential.
PASSWORD = "not" + "-a-password"
URL = "http://somebody" + ":" + PASSWORD + "@" + "proxy.example:1/x"
KEY = "sk" + "-ant-" + "invented0123"
KEYHEAD, KEYTAIL = ("-----" + f"{word} RSA PRIVATE" + " KEY-----" for word in ("BEGIN", "END"))
REPO = Path(os.environ.get("DEVENV_TEST_REPO") or HERE.parents[1])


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
                     "the key is missing", "/home/x/task-force-one-two-three", "NOAUTH Authentication required.",
                     "store-auth: it says why", "http://127.0.0.1:1/x, asked by a@b.example",
                     "redis-cli --no-auth-warning PING", "FALKORCHAT_AUTHOR=me", "ccg-toolchain:73b9fb76bd2a"):
            self.assertEqual(shown(text), text)

    def test_the_shapes_of_this_repository_and_common_ones(self):
        """The first ones are the lines that its own scripts write, or commands that they run."""
        rest = "x" * 30
        for text in (f"requirepass {PASSWORD}", f'requirepass "{PASSWORD}"', f"REDISCLI_AUTH={PASSWORD}",
                     f"export REDISCLI_AUTH='{PASSWORD}'", f"AUTH ccg_engine_x {PASSWORD}", f"AUTH {PASSWORD}",
                     f"ACL SETUSER ccg_engine_x reset on >{PASSWORD} ~x", f"--password {PASSWORD}",
                     *(f"--{name} {PASSWORD}" for name in ("db-passwd", "passphrase", "pass", "client-secret", "api-key")),
                     f"--requirepass {PASSWORD}", f"mysql --password '{PASSWORD}'", f"aws_secret_access_key={PASSWORD}",
                     f"AWS_SECRET_ACCESS_KEY: {PASSWORD}", f"private_key={PASSWORD}", f"DB_PASS={PASSWORD}",
                     f'password="a,b {PASSWORD}"', f"password='a b;{PASSWORD}'", f"token=ab,{PASSWORD}",
                     f'{{"password": "a\\"b {PASSWORD}"}}', f'password="never closed {PASSWORD}',
                     "github" + f"_pat_{rest}", "AIza" + rest, "ghp" + f"_{rest}",
                     "eyJ" + f"hbGciOiJ9.{rest}.{rest}", f"{KEYHEAD} {rest}\n{rest}\n{KEYTAIL} after"):
            with self.subTest(text):
                self.assertNotIn(PASSWORD, shown(text))
                self.assertNotIn(rest, shown(text))
                self.assertIn("***", shown(text))
        self.assertTrue(shown(f"{KEYHEAD} {rest} {KEYTAIL} after").endswith("after"))

    def test_colours_do_not_hide_one(self):
        """`key=value` in colours is what several log libraries and `grep --color` write."""
        for text in (f"api_key\x1b[31m=\x1b[0m{PASSWORD}", f"\x1b[1;32mpassword\x1b[m\x1b[K: \x1b[38:5:1m{PASSWORD}\x1b[0m",
                     "sk-ant" + "\x1b[0m-" + PASSWORD, f"pass\u200bword={PASSWORD}",
                     "http://somebody" + "\x1b[1m:\x1b[0m" + PASSWORD + "@" + "h/"):
            with self.subTest(text):
                self.assertNotIn(PASSWORD, shown(text))
        self.assertEqual(shown("a \x1b[1;31mred\x1b[0m word"), "a red word")

    def test_a_secret_at_the_limit_is_masked_before_the_cut(self):
        """Its first characters alone would no longer look like one."""
        self.assertNotIn("sk-", shown("x " * 297 + "sk-" + "planted" * 5))

    def test_a_cut_never_hides_that_it_was_one(self):
        """What marks an address with a password is the `@` after it, and that can be cut away."""
        for length in (5000, 100_000):
            address = "http://somebody" + ":" + PASSWORD + "z" * length + "@" + "h/"
            for text in (address, f"see {address}", "k=1 " * 1000 + address):
                self.assertNotIn(PASSWORD, shown(text))
                self.assertNotIn("zzz", shown(text))
        masked_away = f"password={PASSWORD} " * 400
        self.assertNotIn(PASSWORD, shown(masked_away + "http://somebody" + ":" + PASSWORD + "@" + "h/"))

    def test_a_long_line_of_its_own_triggers_takes_no_time(self):
        for trigger in ("://", "://@", "password=", "password= ", "bearer ", "eyJ-", "eyJa.b", "sk-", "setuser ", "AUTH ",
                        "requirepass ", "--password ", KEYHEAD, 'password="', "\x1b[", "\x1b[0", "password:\n"):
            with self.subTest(trigger):
                text = trigger * (300_000 // len(trigger))
                began = time.process_time()
                shown(text)
                self.assertLess(time.process_time() - began, 2)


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

    def lines(self, text, **kw):
        launch.open_log(self.path, "test")
        with open(self.path, "a") as f:
            f.write(text)
        return launch.last_lines(self.path, **kw)

    def test_a_line_cut_at_the_edge_of_the_window_is_not_shown(self):
        """Without its beginning, what makes it an address with a password is gone."""
        for short in range(4, 40, 5):  # the window begins inside the first line, at each of these places
            with self.subTest(short):
                secret = "http://somebody" + ":" + PASSWORD + "@" + "proxy.example/"
                tail = "".join(f"{n:03} {'y' * 95}\n" for n in range(80))
                self.path.unlink(missing_ok=True)
                self.assertEqual(self.lines(f"{secret:<{8192 - len(tail) + short - 1}}\n{tail}", count=99),
                                 tail.splitlines())

    def test_a_line_that_begins_exactly_at_the_edge_is_shown(self):
        whole = "".join(f"{n:03} {'y' * 27}\n" for n in range(256))  # 8192 bytes
        self.assertEqual(self.lines("before\n" + whole, count=999), whole.splitlines())

    def test_one_line_longer_than_the_window(self):
        self.assertEqual(self.lines("password" + "=" + "z" * 9000 + "\n"), ["(a line too long to be shown)"])
        self.assertEqual(self.lines("y" * 9000 + "\nafter\n"), ["after"])

    def test_the_body_of_a_private_key(self):
        body = "".join("MIIEvInvented0123" + "A" * 47 + "\n" for _ in range(200))
        for text in (f"{KEYHEAD}\n{body[:500]}\n{KEYTAIL}\nafter\n", f"{KEYHEAD}\n{body}{KEYTAIL}\nafter\n",
                     f"before\n{KEYHEAD}\n{body[:500]}\n"):  # whole, its head outside the window, its end not written yet
            with self.subTest(text[:20], length=len(text)):
                found = self.lines(text, count=99)
                self.assertNotIn("Invented", " ".join(found))
                self.assertIn(found[-1], ("after", KEYHEAD + " ***"))

    def test_a_password_that_ccgs_own_script_would_write(self):
        """The line comes from the script itself, with an invented value in its place."""
        text = (REPO / "cpg/infra/ccg-falkordb.sh").read_text()
        (line,) = re.findall(r"(?m)^requirepass .*$", text)
        written = subprocess.run(["bash", "-c", f'pass="$1"; echo "{line}"', "-", PASSWORD], text=True,
                                 capture_output=True, check=True).stdout
        self.assertIn(PASSWORD, written)
        self.assertEqual(self.lines(written), ["requirepass ***"])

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
