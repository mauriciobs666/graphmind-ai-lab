"""Runs the hosted-key guard as Claude Code does: a process, the hook's JSON on stdin."""

import json
import os
import pathlib
import subprocess
import tempfile
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
GUARD = HERE.parent / "guard" / "hosted_guard.py"
LAUNCHER = HERE / "guard_launcher.py"


@dataclass
class Verdict:
    status: int
    stderr: str
    stdout: str


def run_raw(home: pathlib.Path, stdin: bytes, guard: pathlib.Path = GUARD) -> Verdict:
    # HOME is a decoy: the guard takes the home from the password database only.
    env = {"PATH": os.environ["PATH"], "HOME": "/nonexistent/decoy"}
    done = subprocess.run(
        ["/usr/bin/python3", "-I", LAUNCHER, home, guard],
        input=stdin, env=env, capture_output=True, timeout=30,
    )  # fmt: skip
    return Verdict(done.returncode, done.stderr.decode(), done.stdout.decode())


def hook_input(tool: str, tool_input: dict, cwd: pathlib.Path) -> bytes:
    call = {
        "session_id": "s",
        "hook_event_name": "PreToolUse",
        "cwd": str(cwd),
        "tool_name": tool,
        "tool_input": tool_input,
    }
    return json.dumps(call).encode()


def judge(home: pathlib.Path, tool: str, tool_input: dict, cwd: pathlib.Path) -> Verdict:
    return run_raw(home, hook_input(tool, tool_input, cwd))


def judge_many(home: pathlib.Path, inputs: list[bytes], guard: pathlib.Path = GUARD):
    """One verdict per hook input, each judged in a process of its own; far quicker than `judge`
    for each, because the interpreter starts and compiles the guard once."""
    env = {"PATH": os.environ["PATH"], "HOME": "/nonexistent/decoy"}
    with tempfile.NamedTemporaryFile() as file:
        file.write(b"\n".join(inputs))
        file.flush()
        done = subprocess.run(
            ["/usr/bin/python3", "-I", LAUNCHER, home, guard, file.name],
            env=env, capture_output=True, text=True, check=True,
        )  # fmt: skip
    verdicts = [Verdict(*json.loads(line)[:3]) for line in done.stdout.splitlines()]
    assert len(verdicts) == len(inputs)
    return verdicts


def assert_refused(verdict: Verdict, about: str) -> None:
    assert verdict.status == 2, f"not refused: {verdict}"
    assert verdict.stderr.startswith("Refused by the hosted-key guard: "), verdict.stderr
    assert verdict.stderr.count("\n") == 1 and verdict.stderr.endswith("\n"), verdict.stderr
    assert about in verdict.stderr, f"refused for another reason: {verdict.stderr}"
    assert verdict.stdout == ""


def assert_allowed(verdict: Verdict) -> None:
    assert (verdict.status, verdict.stderr, verdict.stdout) == (0, "", ""), verdict


def make_home(root: pathlib.Path) -> pathlib.Path:
    """A private home with the folder, the settings, the guard and a few ordinary folders."""
    home = root / "home" / "owner"
    simple = home / ".config" / "llmgateway" / "simple"
    simple.mkdir(parents=True)
    (simple / "simple-mode.key").write_text("not-a-key-" + os.urandom(8).hex())
    for folder in (
        ".config/other/simple",
        ".claude/hooks",
        ".claude/skills",
        ".ssh",
        "prg/lab/llm-gateway/bin",
        "prg/lab/llm-gateway/src/llmgateway",
        "prg/lab/model-bench",
        "prg/lab/cpg",
        "prg/lab/.claude",
        "prg/lab/docs",
    ):
        (home / folder).mkdir(parents=True)
    for file in (
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".claude/hooks/hosted_guard.py",
        "prg/lab/.claude/settings.json",
    ):
        (home / file).write_text("{}\n")
    (home / "prg/lab/link").symlink_to(home / ".config" / "llmgateway")
    (home / "prg/lab/cfg").symlink_to(home / ".config")
    (home / "prg/lab/hooks-on.json").write_text('{"permissions": {}}')
    (home / "prg/lab/hooks-off.json").write_text('{"disableAllHooks": true}')
    (home / "prg/lab/hooks-false.json").write_text('{"disableAllHooks": false}')
    (home / "prg/lab/settings-simple.json").write_text('{"env": {"CLAUDE_CODE_SIMPLE": "1"}}')
    (home / "prg/lab/list.json").write_text("[]")
    (home / "prg/lab/broken.json").write_text("{")
    os.mkfifo(home / "prg/lab/fifo.json")
    return home
