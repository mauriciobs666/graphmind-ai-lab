"""Nothing in this repository starts by itself (plan 3.9, AC-1), as far as text can show it.

The checks read every file that Git tracks or would track, not a list of known ones, for: restart
settings in Compose files; `docker … --restart`; units with an activation line, also inside scripts;
commands that enable a unit or lingering; crontab and autostart entries. Not seen: a name or value
put together at run time, and Docker's API (`restart_policy=` in Python). Comments are left out, and
so are documents: old plans and evidence quote settings that nothing runs.
"""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# The full gateway installation writes and names its units, but enables none, and only the owner runs
# it, as root. It is parked (root AGENTS.md, `llm-gateway/`).
EXCEPTIONS = ("llm-gateway/deploy/install.sh", "llm-gateway/tests/deploy/",
              # Command lines that this test gives to the hosted-key guard to judge, and nothing runs. Of this one
              # kind only: `found` lists a file and a kind.
              "llm-gateway/tests/test_hosted_guard_shell.py: crontab")
SELF = "dev-env/tests/unit/test_nothing_by_itself.py"  # holds the planted cases

# The value may stand on the next line, and the key may be quoted.
RESTART = re.compile(r"""["']?\brestart["']?[ \t]*:\s*(?P<value>"[^"]*"|'[^']*'|[^\s,}#]+)""")
RESTART_POLICY = re.compile(r"""\brestart_policy["']?[ \t]*:""")

# Between two words of a command: also a line continuation, or the quotes and commas of a list.
GAP = r"""[\s\\"',=]+"""
STARTERS = {
    "docker --restart": rf"--restart{GAP}(?:always|unless-stopped|on-failure|[$%{{])",
    "unit activation": r"(?:Wanted|Required|Upheld)By[ \t]*=",
    "enable": rf"\bsystemctl\b[^\n;|&]{{0,120}}?{GAP}(?:enable|reenable|preset|preset-all|add-wants){GAP}",
    "lingering": r"\bloginctl\b[^\n;|&]{0,120}?\benable-linger\b",
    "crontab": r"@reboot\b|\bcrontab[ \t]+-(?=[\s\"']|$)|/etc/crontab|/etc/cron\.d/|/var/spool/cron",
    "autostart": r"\.config/autostart|/xdg/autostart|X-GNOME-Autostart",
}
# Git looks for these first, which is fast.
WORDS = ("--restart", "WantedBy", "RequiredBy", "UpheldBy", "systemctl", "enable-linger", "@reboot",
         "crontab", "/etc/cron", "/var/spool/cron", "autostart", "Autostart")


def git(root: Path, *args: str) -> list[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(["git", "-C", root, *args], env=env, capture_output=True, text=True)
    if done.returncode > 1 or done.stderr:  # 1: `git grep` found nothing
        raise RuntimeError(done.stderr)
    return [p for p in done.stdout.split("\0") if p]


def is_document(path: str) -> bool:
    return path.endswith(".md") or "docs" in Path(path).parts[:-1]


def without_comments(path: Path) -> str:
    return re.sub(r"(?m)^[ \t]*(#|//|;).*", "", path.read_text(errors="replace"))


def compose_files(root: Path) -> list[str]:
    names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                "--", "*.yaml", "*.yml")
    return sorted({p for p in names if not is_document(p) and Path(root, p).is_file()
                   and re.search(r"""^["']?services["']?[ \t]*:""", Path(root, p).read_text(), re.M)})


def restarting(text: str) -> list[str]:
    """Every restart setting but the quoted `"no"`; Compose's default is not to restart."""
    text = re.sub(r"(^|\s)#.*", r"\1", text)
    found = [m["value"] for m in RESTART.finditer(text) if m["value"] not in ('"no"', "'no'")]
    return found + [m.group() for m in RESTART_POLICY.finditer(text)]


def starters(root: Path) -> list[str]:
    words = [part for word in WORDS for part in ("-e", word)]
    found = []
    for path in git(root, "grep", "-z", "-l", "-I", "-F", "--untracked", *words):
        if path != SELF and not is_document(path):
            text = without_comments(Path(root, path))
            found += [f"{path}: {name}" for name, pattern in STARTERS.items() if re.search(pattern, text, re.M)]
    return found


def self_starting(root: Path) -> list[str]:
    services = [f"{p}: {value}" for p in compose_files(root)
                for value in restarting(Path(root, p).read_text())]
    return services + [found for found in starters(root) if not found.startswith(EXCEPTIONS)]


class NothingByItself(unittest.TestCase):
    def found(self, path: str, text: str) -> list[str]:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            git(root, "init", "-q")
            Path(root, path).parent.mkdir(parents=True)
            Path(root, path).write_text(text)
            return self_starting(root)

    def test_this_repository(self):
        self.assertIn("falkor-chat/compose.yaml", compose_files(REPO))
        self.assertEqual(self_starting(REPO), [])

    def test_the_guards_test_is_excepted_for_its_crontab_lines_alone(self):
        """It feeds the hosted-key guard with them; nothing runs them."""
        path, line = "llm-gateway/tests/test_hosted_guard_shell.py", "echo x | crontab -\n"
        self.assertEqual(self.found(path, line), [])
        self.assertEqual(self.found(path, line + "docker run --restart=always x\n"), [f"{path}: docker --restart"])
        other = "llm-gateway/tests/test_hosted_guard_tools.py"
        self.assertEqual(self.found(other, line), [f"{other}: crontab"])

    def test_compose_files(self):
        compose = "services:\n  a:\n    image: x\n"
        for path, text, found in (
                ("a/compose.yaml", compose, False),
                ("a/compose.yaml", compose + '    restart: "no"\n', False),
                ("a/compose.yaml", compose + "    restart: 'no'  # not always\n", False),
                ("a/compose.yaml", compose + "    # restart: always\n", False),
                ("a/compose.yaml", compose + "    restart: always\n", True),
                ("a/any-name.yml", compose + "    restart: unless-stopped\n", True),
                ("a/compose.yaml", compose + '    restart: "on-failure:3"\n', True),
                ("a/compose.yaml", compose + '    "restart":\n      always\n', True),
                ("a/compose.yaml", compose + "    restart: ${POLICY:-always}\n", True),
                ("a/compose.yaml", "x-all: &all\n  restart: always\n" + compose, True),
                ("a/compose.yaml", "services: {a: {image: x, restart: always}}\n", True),
                ("a/compose.yaml", compose + "    deploy:\n      restart_policy:\n", True),
        ):
            with self.subTest(path=path, text=text):
                self.assertEqual(bool(self.found(path, text)), found)

    def test_everything_else(self):
        unit = "[Service]\nExecStart=/bin/true\n[Install]\n"
        for text, name in (
                ("docker run --restart=always x\n", "docker --restart"),
                ("docker create --restart unless-stopped x\n", "docker --restart"),
                ("docker update --restart 'on-failure:3' x\n", "docker --restart"),
                ("docker run -d \\\n  --restart \\\n  always x\n", "docker --restart"),
                ('docker run --restart="$POLICY" x\n', "docker --restart"),
                ('["docker", "run", "--restart",\n "always"]\n', "docker --restart"),
                ("docker run --restart=no x\n", None),
                ("start [--restart]\n--restart) restart=1 ;;\nrun --restart --session-id 1\n", None),
                (unit, None),
                (unit + "#WantedBy=default.target\n", None),
                (unit + "WantedBy=default.target\n", "unit activation"),
                (unit + " RequiredBy = timers.target\n", "unit activation"),
                ("printf '[Install]\\nUpheldBy=x.service\\n' > x\n", "unit activation"),
                ("systemctl --user enable --now x\n", "enable"),
                ('run(["systemctl", "--user", "reenable", "x"])\n', "enable"),
                ("systemctl \\\n  enable x\n", "enable"),
                ("systemctl --user is-enabled x; enable=1\n", None),
                ("# systemctl --user enable x\n", None),
                ("loginctl enable-linger me\n", "lingering"),
                ("(crontab -l; echo '0 0 * * * x') | crontab -\n", "crontab"),
                ("cp x /etc/cron.d/x\n", "crontab"),
                ("crontab -l\n", None),
                ("@reboot x\n", "crontab"),
                ("cp x ~/.config/autostart/x.desktop\n", "autostart"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.found("a/x", text), [f"a/x: {name}"] if name else [])
        self.assertEqual(self.found("a/docs/reviews/evidence/x", unit + "WantedBy=default.target\n"), [])


if __name__ == "__main__":
    unittest.main()
