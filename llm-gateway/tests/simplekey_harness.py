"""A private home, a committed checkout and a stand-in `claude`, for tests of `bin/simple-key`."""

import atexit
import contextlib
import fcntl
import functools
import json
import os
import pathlib
import pty
import select
import shlex
import shutil
import signal
import subprocess
import tempfile
import termios
import time
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
COMPONENT = HERE.parent
CPG = COMPONENT.parent / "cpg"
# What `simple-key` takes from the `cpg/` beside it.
CCG_FILES = ("ccg/system.yaml", "ccg/gateway/gateway.simple.toml")
LAUNCHER = HERE / "simplekey_launcher.py"
PROMPT = "[y/N]"
GIT_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
}
FAKE_CLAUDE = """\
#!/bin/sh
here=$(dirname "$0")
quiet() {  # otherwise the real one contacts Anthropic
  [ "$CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC" = 1 ] || exit 9
}
case "$*" in
  --version) . "$here/version.sh" ;;
  "plugin list --json") quiet; cat "$here/plugins.json" ;;
  doctor) quiet; . "$here/doctor.sh" ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
"""
# What `claude doctor` 2.1.358 prints, as far as it matters: it reads the user's and the project's
# settings, and here knows one kind of mistake.
DOCTOR = """\
echo "Claude Code doctor"; echo; echo "API connectivity"; echo "- Not tested"; echo
bad=$(for f in "$HOME/.claude/settings.json" "$PWD/.claude/settings.json"; do
  if grep -q '"cleanupPeriodDays": "' "$f"; then
    echo "- $f › cleanupPeriodDays: Expected number, but received string"
    echo "  Suggested fix: use a number"
  fi
done)
if [ -n "$bad" ]; then echo "Invalid settings"; echo "$bad"; echo; fi
echo "This machine"; echo "- Shell start: not timed"
"""
# The shape of the owner's file: other permissions, nested values, booleans, text beyond ASCII.
OWNER_SETTINGS = {
    "permissions": {"defaultMode": "auto"},
    "model": "opus[1m]",
    "effortLevel": "low",
    "inputNeededNotifEnabled": True,
    "autoMode": {"environment": ["$defaults", "Máquina do dono: <lab> & mais"], "n": 0.25},
    "voiceEnabled": False,
    "voice": {"enabled": True, "mode": "hold"},
}
# In the place of `cpg/infra/ccg-broker.sh`: it notes the verb and says what the test wants.
FAKE_BROKER = """\
#!/bin/sh
here=$(dirname "$0")
echo "$*" >> "$here/calls"
. "$here/$1.sh"
"""


def broker_line(**fields) -> str:
    """The line of fields of the real script (`cpg/ccg/broker/control.py`)."""
    line = {"state": "running", "socket": "/x/broker.sock", "hosted": "on", "reason": "-"}
    line |= {"open": "0", "cut": "0", "settings": "applied", "guard": "ok"} | fields
    return " ".join(f"{name}={value}" for name, value in line.items())


NOT_RUNNING = "not running: run `cpg/infra/ccg-broker.sh start`."


class FakeBroker:
    """The stand-in script in a copy of `cpg/`; at first no broker runs."""

    def __init__(self, cpg: pathlib.Path):
        self.folder = cpg / "infra"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.script = self.folder / "ccg-broker.sh"
        self.script.write_text(FAKE_BROKER)
        self.script.chmod(0o755)
        self.says("status", 3, broker_line(state="not-running", hosted="off"), NOT_RUNNING)

    def says(self, verb: str, status: int, *lines: str, then: str = "") -> None:
        """`then` is more shell, before the end."""
        shell = "".join(f"echo {shlex.quote(line)}\n" for line in lines)
        (self.folder / f"{verb}.sh").write_text(f"{shell}{then}\nexit {status}\n")

    def runs(self, **fields) -> None:
        """A broker that runs and restarts well."""
        self.says("status", 0, broker_line(**fields))
        self.says("restart", 0, broker_line(state="started", **fields))

    def calls(self) -> list[str]:
        noted = self.folder / "calls"
        return noted.read_text().split("\n")[:-1] if noted.exists() else []


@dataclass
class Done:
    status: int
    out: str  # both streams


def _as_a_terminal_does() -> None:
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    # A shell starts a background job with Ctrl-C ignored, and a program started from it inherits
    # that: in such a test run the command under test would never see a Ctrl-C.
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def git(folder: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=folder, env=GIT_ENV, check=True, capture_output=True, text=True
    ).stdout


def tree(folder: pathlib.Path) -> dict:
    """Every path below, with its kind, mode, times and content: equal means nothing was written."""
    found = {}
    for path in sorted(folder.rglob("*")):
        st = path.lstat()
        content = os.readlink(path) if path.is_symlink() else None
        if not path.is_symlink() and path.is_file() and os.access(path, os.R_OK):
            content = path.read_bytes()
        found[str(path)] = (st.st_mode, st.st_ino, st.st_mtime_ns, content)
    return found


@functools.cache
def _checkout() -> pathlib.Path:
    """One committed copy of the files per test run; each box gets its own copy."""
    folder = tempfile.TemporaryDirectory(prefix="simple-key-checkout-")
    atexit.register(folder.cleanup)
    lab = pathlib.Path(folder.name) / "lab"
    for part in ("bin", "src/llmgateway", "guard"):
        shutil.copytree(
            COMPONENT / part,
            lab / "llm-gateway" / part,
            ignore=shutil.ignore_patterns("__pyc*"),
        )
    for name in CCG_FILES:
        (lab / "cpg" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CPG / name, lab / "cpg" / name)
    git(lab, "init", "-q")
    git(lab, "add", "-A")
    git(lab, "commit", "-q", "-m", "x")
    return lab


class Box:
    def __init__(self, root: pathlib.Path):
        self.root = root
        self.home = root / "home" / "owner"
        self.claude_dir = self.home / ".claude"
        self.settings = self.claude_dir / "settings.json"
        self.guard = self.claude_dir / "hooks" / "hosted_guard.py"
        self.key = self.home / ".config" / "llmgateway" / "simple" / "simple-mode.key"
        self.note = self.key.with_name("guard-note.json")
        self.claude_dir.mkdir(parents=True)  # without `hooks`, as on the owner's machine
        self.home.chmod(0o755)  # ccg refuses settings in a home that others may change
        self.write_settings(OWNER_SETTINGS)

        shutil.copytree(_checkout(), root / "lab")
        self.component = root / "lab" / "llm-gateway"
        self.cpg = root / "lab" / "cpg"
        self.broker = FakeBroker(self.cpg)
        self.script = self.component / "bin" / "simple-key"
        self.source = self.component / "guard" / "hosted_guard.py"
        self.committed = self.source.read_bytes()

        self.bin = root / "bin"
        self.bin.mkdir()
        self.claude = self.bin / "claude"
        self.claude.write_text(FAKE_CLAUDE)
        self.claude.chmod(0o755)
        self.version_says('echo "2.1.358 (Claude Code)"')
        self.plugins_say('[{"id": "helper@market", "enabled": true, "scope": "user"}]')
        self.doctor_says(DOCTOR)
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": "/nonexistent/decoy",
            "LANG": "C.UTF-8",
        }

    def write_settings(self, value: object, **format) -> None:
        text = json.dumps(value, ensure_ascii=False, **({"indent": 2} | format)) + "\n"
        self.settings.write_text(text)

    def version_says(self, shell: str) -> None:
        (self.bin / "version.sh").write_text(shell + "\n")

    def doctor_says(self, shell: str) -> None:
        (self.bin / "doctor.sh").write_text(shell + "\n")

    def plugins_say(self, text: str) -> None:
        (self.bin / "plugins.json").write_text(text)

    def commit_guard(self, content: bytes) -> None:
        """Committed, whether it works or not."""
        self.source.write_bytes(content)
        git(self.component, "commit", "-q", "-am", "guard")
        self.committed = content

    def entries_become(self, entries: str) -> None:
        """The checkout's `guard_settings_entries` returns this Python expression from now on;
        `command` in it is the hook command for the given guard path."""
        source = self.component / "src" / "llmgateway" / "simplekey_cli.py"
        source.write_text(
            source.read_text() + "\n\n_entries_before = guard_settings_entries\n"
            "def guard_settings_entries(guard_path):\n"
            "    command = f'/usr/bin/python3 -I {guard_path}'\n"
            f"    return {entries}\n"
        )

    def save_key(self, text: str) -> None:
        self.key.parent.mkdir(parents=True, exist_ok=True)
        self.key.write_text(text)

    def argv(self, args: tuple[str, ...]) -> list:
        return ["/usr/bin/python3", "-I", LAUNCHER, self.home, self.script, *args]

    def run(self, *args: str, env: dict | None = None, stdin: str = "", cwd=None) -> Done:
        """Without a terminal, as an agent's shell."""
        done = subprocess.run(
            self.argv(args), env=self.env | (env or {}), input=stdin, text=True,
            cwd=cwd or self.root, capture_output=True, timeout=90,
        )  # fmt: skip
        return Done(done.returncode, done.stdout + done.stderr)

    def terminal(
        self, *args: str, answer: str | None = "y\n", env: dict | None = None, at_prompt=None,
        prompt: str = PROMPT,
    ) -> Done:  # fmt: skip
        """In a pseudo-terminal of its own. `answer` is typed at the question; with None a
        question fails the test. `at_prompt` runs first."""
        master, slave = pty.openpty()
        self.terminal_side = master  # shows the modes of the program's side
        child = subprocess.Popen(
            self.argv(args), env=self.env | (env or {}), cwd=self.root,
            stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
            preexec_fn=_as_a_terminal_does,
        )  # fmt: skip
        os.close(slave)
        out, asked, until = b"", False, time.monotonic() + 90
        try:
            while True:
                assert time.monotonic() < until, f"no end: {out[-2000:]!r}"
                if not select.select([master], [], [], 0.5)[0]:
                    continue
                try:
                    data = os.read(master, 65536)
                except OSError:  # the other side is closed
                    break
                if not data:
                    break
                out += data
                if not asked and prompt.encode() in out:
                    asked = True
                    assert answer is not None, f"a question was asked: {out[-2000:]!r}"
                    if at_prompt:
                        at_prompt()
                    os.write(master, answer.encode("latin-1"))
            assert out.count(prompt.encode()) <= 1, "asked more than once"
            text = out.decode(errors="replace").replace("\r\n", "\n")
            return Done(child.wait(timeout=30), text)
        finally:
            child.kill()
            child.wait()
            os.close(master)

    def installed(self) -> "Box":
        done = self.terminal("guard")
        assert done.status == 0, done.out[-3000:]
        return self

    def planted(self) -> "Box":
        """The installed state, written here from the plan's values, without the installer."""
        self.guard.parent.mkdir()
        self.guard.parent.chmod(0o755)
        self.guard.write_bytes(self.committed)
        self.guard.chmod(0o644)
        self.noted(expected_deny())
        self.write_settings(right_settings(self.guard))
        return self

    def noted(self, rules: list[str], empty: tuple[str, ...] = ()) -> None:
        self.note.parent.mkdir(parents=True, exist_ok=True)
        self.note.touch(0o600)
        self.note.write_text(json.dumps({"rules": rules, "empty": empty}))

    def read_settings(self) -> dict:
        return json.loads(self.settings.read_text())

    def backups(self) -> list[pathlib.Path]:
        return sorted(p for p in self.claude_dir.iterdir() if ".bak-simple-key-" in p.name)

    def leftovers(self) -> list[pathlib.Path]:
        return [p for p in self.home.rglob("*") if ".tmp" in p.name]


class Shell:
    """An interactive shell with job control in a pseudo-terminal of its own, where `simple-key` is
    typed as the owner does. bash sets the terminal again after every command; dash leaves it as
    the command left it, so it shows a terminal that was not put right."""

    def __init__(self, box: Box, name: str):
        self.box, self.history, self.out = box, box.root / "history", b""
        command = box.bin / "simple-key"
        words = " ".join(shlex.quote(str(word)) for word in box.argv(()))
        command.write_text(f'#!/bin/sh\nexec {words} "$@"\n')
        command.chmod(0o755)
        argv = {"bash": ["bash", "--norc", "--noprofile", "-i"], "dash": ["dash", "-i"]}[name]
        self.terminal, side = pty.openpty()
        env = box.env | {
            "PS1": "READY> ", "TERM": "xterm", "HISTFILE": str(self.history),
            "HOME": str(box.root), "NO_COLOR": "1",
        }  # fmt: skip
        self.child = subprocess.Popen(
            argv, env=env, cwd=box.root, stdin=side, stdout=side, stderr=side,
            start_new_session=True, preexec_fn=_as_a_terminal_does,
        )  # fmt: skip
        os.close(side)
        self.until("READY> ")

    def __enter__(self) -> "Shell":
        return self

    def __exit__(self, *_) -> None:
        if self.child.poll() is None:
            with contextlib.suppress(OSError):
                self.signal_job(signal.SIGKILL)
        self.child.kill()
        self.child.wait()
        os.close(self.terminal)

    def job(self) -> int:
        """The process group in the foreground; `simple-key` is its only process."""
        return os.tcgetpgrp(self.terminal)

    def signal_job(self, number: int) -> None:
        job = self.job()
        assert job > 1, "no job in the foreground"  # 0 would be the test run itself
        os.killpg(job, number)

    def type(self, text: str) -> None:
        self.shown = len(self.out)
        os.write(self.terminal, text.encode())

    def look(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if select.select([self.terminal], [], [], left)[0]:
                self.out += os.read(self.terminal, 65536)

    def until(self, text: str, seconds: float = 60) -> str:
        """Waits until `text` appears after what was typed last."""
        start, end = getattr(self, "shown", 0), time.monotonic() + seconds
        while text.encode() not in self.out[start:]:
            assert time.monotonic() < end, f"no {text!r}: {self.out[-2000:]!r}"
            self.look(0.05)
        return self.out[start:].decode(errors="replace")

    def run(self, line: str) -> str:
        """A command of the shell's own, to its end."""
        self.type(f"{line}; echo done-$((40+2))\n")
        return self.until("done-42").replace("\r", "")

    def hidden(self, wanted: bool, seconds: float = 20) -> None:
        """Waits until the terminal hides what is typed, or shows it."""
        end = time.monotonic() + seconds
        while bool(termios.tcgetattr(self.terminal)[3] & termios.ECHO) is wanted:
            assert time.monotonic() < end, f"hidden is not {wanted}: {self.out[-2000:]!r}"
            self.look(0.02)

    def everything(self) -> str:
        """All that was ever on the screen, and the history the shell wrote as it ended."""
        self.type("exit\n")
        with contextlib.suppress(OSError):
            self.look(1)
        self.child.wait(timeout=10)
        history = self.history.read_text() if self.history.exists() else ""
        return self.out.decode(errors="replace") + history


# The entries as the settings file holds them, written out from the plan, §3.2. They change with
# `guard_settings_entries`, never by reading it.


def expected_deny() -> list[str]:
    return [
        "Read(~/.config/llmgateway/**)",
        "Edit(~/.config/llmgateway/**)",
        "Edit(~/.claude/settings.json)",
        "Edit(~/.claude/settings.local.json)",
        "Edit(~/.claude/hooks/hosted_guard.py)",
    ]


EXPECTED_MATCHERS = {
    "PreToolUse": [
        "Bash|PowerShell|Monitor|Read|Grep|Glob|Edit|Write|NotebookEdit|Artifact|SendUserFile|LSP",
        "mcp__.*",
    ],
    "PreSkillShellCommand": ["Bash|PowerShell"],
}
GROUPS = sum(map(len, EXPECTED_MATCHERS.values()))


def expected_hooks(guard: pathlib.Path) -> dict:
    return {
        event: [
            {
                "matcher": matcher,
                "hooks": [
                    {
                        "type": "command",
                        "command": f"/usr/bin/python3 -I {guard}",
                        "timeout": 10,
                        "onFailure": "block",
                    }
                ],
            }
            for matcher in matchers
        ]
        for event, matchers in EXPECTED_MATCHERS.items()
    }


def right_settings(guard: pathlib.Path) -> dict:
    return (
        OWNER_SETTINGS
        | {"permissions": {"defaultMode": "auto", "deny": expected_deny()}}
        | {"hooks": expected_hooks(guard)}
    )


# Another set of entries: two events, three groups, another time limit and list of rules.
_HANDLER = '{"type": "command", "command": command, "timeout": 7, "onFailure": "block"}'
THREE_GROUPS = f"""{{
        "permissions": {{"deny": ["Read(~/one)", "Edit(~/two)"]}},
        "hooks": {{
            "PreToolUse": [
                {{"matcher": "Bash|Read", "hooks": [{_HANDLER}]}},
                {{"matcher": "mcp__.*", "hooks": [{_HANDLER}]}},
            ],
            "PreSkillShellCommand": [{{"matcher": "Bash|PowerShell", "hooks": [{_HANDLER}]}}],
        }},
    }}"""


def three_groups(guard: pathlib.Path) -> dict:
    handler = {
        "type": "command",
        "command": f"/usr/bin/python3 -I {guard}",
        "timeout": 7,
        "onFailure": "block",
    }
    return {
        "PreToolUse": [
            {"matcher": "Bash|Read", "hooks": [handler]},
            {"matcher": "mcp__.*", "hooks": [handler]},
        ],
        "PreSkillShellCommand": [{"matcher": "Bash|PowerShell", "hooks": [handler]}],
    }
