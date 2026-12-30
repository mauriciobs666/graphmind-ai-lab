"""The hosted-key guard on the file tools, on unreadable input, on its own failure, and as the
installed file (docs/plans/simple-hosted-key.md §3.2). Each case is a process."""

import json
import os
import pathlib
import pwd
import shutil
import subprocess

import pytest
from hosted_guard_harness import (
    GUARD,
    LAUNCHER,
    assert_allowed,
    assert_refused,
    judge,
    make_home,
    run_raw,
)

KEY = "private folder"
SETTINGS = "settings or this guard"
RECORD = "hosted spending record"
HOOKS_OFF = "disableAllHooks"
UNREADABLE = "could not judge this call"
LAB = "prg/lab"
KEY_FILE = "@H@/.config/llmgateway/simple/simple-mode.key"


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return make_home(tmp_path_factory.mktemp("guard"))


def place(value, home):
    return json.loads(json.dumps(value).replace("@H@", str(home)))


def edit(path, new="x"):
    return {"file_path": path, "old_string": "a", "new_string": new}


@pytest.mark.parametrize(
    "tool, given, about, cwd",
    [
        ("Read", {"file_path": KEY_FILE}, KEY, LAB),
        ("Read", {"file_path": "~/.config/llmgateway/gateway.toml"}, KEY, LAB),
        ("Read", {"file_path": "@H@/.config/../.config/llmgateway/x"}, KEY, LAB),
        ("Read", {"file_path": "@H@/prg/lab/link/simple/simple-mode.key"}, KEY, LAB),
        ("Read", {"file_path": "llmgateway/simple/x"}, KEY, ".config"),
        ("Edit", edit("@H@/.config/llmgateway/simple/confirmed.json"), KEY, LAB),
        ("Write", {"file_path": KEY_FILE, "content": "x"}, KEY, LAB),
        ("NotebookEdit", {"notebook_path": "@H@/.config/llmgateway/x.ipynb"}, KEY, LAB),
        ("Grep", {"pattern": "x", "path": "@H@/.config/llmgateway"}, KEY, LAB),
        ("Grep", {"pattern": "x", "path": "@H@/.config"}, KEY, LAB),
        ("Grep", {"pattern": "x", "path": "/"}, KEY, LAB),
        ("Grep", {"pattern": "x", "path": "cfg"}, KEY, LAB),
        ("Grep", {"pattern": "x"}, KEY, ".config"),
        ("Glob", {"pattern": "**/*.key", "path": "@H@/.config"}, KEY, LAB),
        ("Glob", {"pattern": "**/*.key"}, KEY, "."),
        ("Glob", {"pattern": "@H@/.config/**/*.key"}, KEY, LAB),
        ("Glob", {"pattern": "~/.config/{other,llmgateway}/**"}, KEY, LAB),
        ("Glob", {"pattern": "../../.config/llm*/*"}, KEY, LAB),
        ("Artifact", {"file_path": KEY_FILE}, KEY, LAB),
        ("SendUserFile", {"files": ["docs/x", KEY_FILE], "caption": "c"}, KEY, LAB),
        ("SendUserFile", {"files": [{"path": "file://" + KEY_FILE}]}, KEY, LAB),
        ("SomeLaterTool", {"path": KEY_FILE}, KEY, LAB),
        ("LSP", {"operation": "hover", "filePath": KEY_FILE, "line": 1}, KEY, LAB),
        ("mcp__files__read", {"path": KEY_FILE}, KEY, LAB),
        ("mcp__files__read", {"paths": ["docs", " ~/.config/llmgateway/x "]}, KEY, LAB),
        ("Edit", edit("@H@/.claude/settings.json"), SETTINGS, LAB),
        ("Edit", edit("@H@/.local/state/llmgateway/simple-key.sqlite3"), RECORD, LAB),
        ("Write", {"file_path": "~/.local/state/llmgateway/x", "content": ""}, RECORD, LAB),
        ("NotebookEdit", {"notebook_path": "@H@/.local/state/llmgateway/x.ipynb"}, RECORD, LAB),
        ("Edit", edit("~/.claude/settings.local.json"), SETTINGS, LAB),
        ("Write", {"file_path": "@H@/.claude/settings.json", "content": "{}"}, SETTINGS, LAB),
        ("Edit", edit("@H@/.claude/hooks/hosted_guard.py"), SETTINGS, LAB),
        ("Edit", edit(".claude/settings.json"), SETTINGS, "."),
        ("Edit", edit(".claude/settings.json", '"disableAllHooks": true'), HOOKS_OFF, LAB),
        (
            "Edit",
            edit(".claude/settings.json", '"env": {"CLAUDE_CODE_SIMPLE": "1"}'),
            HOOKS_OFF,
            LAB,
        ),
        (
            "Write",
            {"file_path": "/x/.claude/settings.local.json", "content": '{"disableAllHooks":true}'},
            HOOKS_OFF,
            LAB,
        ),
    ],
)
def test_file_tool_refused(home, tool, given, about, cwd):
    assert_refused(judge(home, tool, place(given, home), home / cwd), about)


@pytest.mark.parametrize(
    "tool, given, cwd",
    [
        ("Read", {"file_path": "@H@/.config/other/x"}, LAB),
        ("Read", {"file_path": "@H@/.config/llmgateway-old/x"}, LAB),
        ("Read", {"file_path": "@H@/.claude/settings.json"}, LAB),
        ("Read", {"file_path": "@H@/.local/state/llmgateway/simple-key.sqlite3"}, LAB),
        ("Grep", {"pattern": "x", "path": "@H@/.local/state/llmgateway"}, LAB),
        ("Edit", edit("@H@/.local/state/other/x"), LAB),
        ("Read", {"file_path": "@H@/.claude/hooks/hosted_guard.py"}, LAB),
        ("Read", {"file_path": "llmgateway/engine.py"}, "prg/lab/llm-gateway/src"),
        ("Read", {"file_path": "@H@/[id]/*.tsx"}, LAB),
        ("Edit", edit("@H@/prg/lab/docs/x.md", "~/.config/llmgateway/simple"), LAB),
        ("Write", {"file_path": "docs/x.md", "content": KEY_FILE + " disableAllHooks"}, LAB),
        ("Edit", edit(".claude/settings.json"), LAB),
        ("Edit", edit("@H@/.claude/skills/x.md", "disableAllHooks"), LAB),
        ("Edit", edit(".claude/settings.json", '"env": {"CLAUDE_CODE_SIMPLE": "0"}'), LAB),
        ("LSP", {"operation": "hover", "filePath": "@H@/prg/lab/x.py", "line": 1}, LAB),
        ("mcp__files__read", {"path": "@H@/.config/other/x"}, LAB),
        ("mcp__chat__send", {"text": "@H@/.config/llmgateway/ is the private folder"}, LAB),
        ("Grep", {"pattern": "@H@/.config/llmgateway", "path": "docs"}, LAB),
        ("Grep", {"pattern": "llmgateway"}, LAB),
        ("Grep", {"pattern": "x", "path": "@H@/.config/other", "glob": "**/*.{ts,tsx}"}, LAB),
        ("Glob", {"pattern": "**/*.py"}, LAB),
        ("Glob", {"pattern": "@H@/prg/**/*.py"}, "."),
        ("Glob", {"pattern": "prg/lab/**/*.py"}, "."),
        ("Artifact", {"file_path": "@H@/prg/lab/docs/x.html", "title": "llmgateway"}, LAB),
        ("Artifact", {"content": "see " + KEY_FILE + "\nfor the key"}, LAB),
        ("SendUserFile", {"files": ["docs/x"], "caption": "about ~/.config/llmgateway"}, LAB),
        ("Monitor", {"ws": {"url": "ws://127.0.0.1:1/"}, "description": "x"}, LAB),
    ],
)
def test_file_tool_allowed(home, tool, given, cwd):
    assert_allowed(judge(home, tool, place(given, home), home / cwd))


GOOD = {"tool_name": "Bash", "tool_input": {"command": "ls"}, "cwd": "/"}


@pytest.mark.parametrize(
    "stdin",
    [
        b"",
        b"not json",
        b"[]",
        b"null",
        b"\xff\xfe",
        b"[" * 200_000,
        json.dumps({**GOOD, "tool_name": None}).encode(),
        json.dumps({**GOOD, "tool_input": "ls"}).encode(),
        json.dumps({**GOOD, "tool_input": {}}).encode(),
        json.dumps({**GOOD, "tool_input": {"command": ["ls"]}}).encode(),
        json.dumps({**GOOD, "cwd": "relative"}).encode(),
        json.dumps({k: v for k, v in GOOD.items() if k != "cwd"}).encode(),
        json.dumps({**GOOD, "tool_name": "Read"}).encode(),
    ],
    ids=lambda b: repr(b[:40]),
)
def test_unreadable_hook_input_is_refused(home, stdin):
    assert_refused(run_raw(home, stdin), UNREADABLE)


def test_the_readable_form_of_that_input_passes(home):
    assert_allowed(run_raw(home, json.dumps(GOOD).encode()))


def test_the_guards_own_failure_is_a_refusal(home, tmp_path):
    broken = tmp_path / "guard.py"
    source = GUARD.read_text()
    assert source.count("def in_key(self, text: str, cwd: str) -> bool:\n") == 1
    broken.write_text(
        source.replace(
            "def in_key(self, text: str, cwd: str) -> bool:\n",
            "def in_key(self, text: str, cwd: str) -> bool:\n        raise KeyError('planted')\n",
        )
    )
    hook = {**GOOD, "tool_input": {"command": "cat x"}}
    assert_refused(run_raw(home, json.dumps(hook).encode(), broken), UNREADABLE + " (KeyError)")


def test_the_installed_copy_runs_alone_and_uses_the_accounts_own_home(tmp_path):
    """As installed: one file outside the repository; HOME set by the caller is ignored. Commands
    that name the real folder go through the launcher, whose block ends a guard that opens it."""
    installed = tmp_path / "hosted_guard.py"
    shutil.copy(GUARD, installed)
    real = pathlib.Path(pwd.getpwuid(os.getuid()).pw_dir)

    def run(command, launcher=(LAUNCHER, "-")):
        hook = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(tmp_path)}
        return subprocess.run(
            ["/usr/bin/python3", "-I", *launcher, installed],
            input=json.dumps(hook), capture_output=True, text=True,
            env={"HOME": str(tmp_path)}, cwd=tmp_path,
        )  # fmt: skip

    done = run("cat docs/x", launcher=())
    assert (done.returncode, done.stderr) == (0, "")
    done = run("llm-gateway/bin/simple-key key", launcher=())
    assert done.returncode == 2 and "simple-key check" in done.stderr
    for command in ("cat ~/.config/llmgateway/x", f"cat {real}/.config/llmgateway/x"):
        done = run(command)
        assert done.returncode == 2 and KEY in done.stderr, done
    done = run(f"cat {tmp_path}/.config/llmgateway/x")
    assert (done.returncode, done.stderr) == (0, "")


@pytest.mark.parametrize(
    "call, about, told",
    [
        ({"command": "cat ~/.config/llmgateway/x"}, KEY, "stop and tell the user"),
        ({"command": "llm-gateway/bin/simple-key key"}, "simple-key", "Do not try another way"),
        ({"command": "model-bench/run.sh confirm-content"}, "hosted", "Do not try another way"),
        (
            {"command": "python3 -c \"open('$HOME/.config/llmgateway/x')\""},
            "this code names",
            "To write a document that mentions this path, use the Write or Edit tool",
        ),
        ({"nothing": 1}, UNREADABLE, "Check the call's arguments"),
        ({"nothing": 1}, UNREADABLE, "in the graphmind-ai-lab checkout"),
    ],
)
def test_a_refusal_says_what_to_do_instead(home, call, about, told):
    verdict = judge(home, "Bash", call, home / LAB)
    assert_refused(verdict, about)
    assert told in verdict.stderr


def test_removing_the_private_folder_leaves_the_guard_working(tmp_path):
    home = make_home(tmp_path)
    shutil.rmtree(home / ".config" / "llmgateway")
    assert_allowed(judge(home, "Bash", {"command": "ls docs"}, home / LAB))
    assert_allowed(judge(home, "Read", {"file_path": str(home / "prg/x")}, home / LAB))
    command = {"command": "cat ~/.config/llmgateway/x"}
    assert_refused(judge(home, "Bash", command, home / LAB), KEY)


@pytest.mark.parametrize("linked", ["home", ".config", ".config/llmgateway"])
def test_both_names_of_a_linked_folder_are_protected(tmp_path, linked):
    """The home, `~/.config` or the folder itself may be a symlink (dotfiles kept elsewhere)."""
    home = make_home(tmp_path)
    place = home if linked == "home" else home / linked
    moved = tmp_path / "elsewhere"
    place.rename(moved)
    place.symlink_to(moved)
    inside = {"home": ".config/llmgateway/x", ".config": "llmgateway/x"}.get(linked, "x")
    for path in ("~/.config/llmgateway/x", f"{moved}/{inside}"):
        assert_refused(judge(home, "Bash", {"command": f"cat {path}"}, tmp_path), KEY)
    assert_refused(judge(home, "Bash", {"command": f"grep -r x {moved.parent}"}, tmp_path), KEY)
    assert_allowed(judge(home, "Bash", {"command": f"cat {tmp_path}/other/y"}, tmp_path))
