"""`simple-key guard` and `guard --remove`, run as a process in a private home
(docs/plans/simple-hosted-key.md §3.2, §3.3)."""

import ctypes
import functools
import json
import operator
import os
import pathlib
import resource
import select
import shutil
import signal
import subprocess
import sys
import threading
import time

import hosted_guard_harness
import pytest
from simplekey_harness import (
    COMPONENT,
    GIT_ENV,
    OWNER_SETTINGS,
    THREE_GROUPS,
    Box,
    expected_deny,
    expected_hooks,
    git,
    three_groups,
    tree,
)

from llmgateway import simplekey_cli

TEST_KEY = "simple-mode-test-key-fake-0123abcd"
GUARD_IN_HEAD = "HEAD:./guard/hosted_guard.py"


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def other_hook(command="/usr/bin/true"):
    return {"type": "command", "command": command}


# --- installing -------------------------------------------------------------------------------


def test_installs_the_file_and_the_entries_and_ends_with_a_passing_check(box):
    done = box.terminal("guard")
    assert done.status == 0, done.out[-3000:]
    assert box.guard.read_bytes() == box.committed
    assert box.guard.stat().st_mode & 0o777 == 0o644
    settings = box.read_settings()
    assert settings["permissions"]["deny"] == expected_deny()
    assert settings["hooks"] == expected_hooks(box.guard)
    assert "The guard is installed and works in this folder" in done.out
    assert box.leftovers() == []


def test_every_other_setting_keeps_its_place_and_value(box):
    box.installed()
    settings = box.read_settings()
    assert list(settings) == [*OWNER_SETTINGS, "hooks"]
    assert list(settings["permissions"]) == ["defaultMode", "deny"]
    del settings["hooks"], settings["permissions"]["deny"]
    assert settings == OWNER_SETTINGS
    assert "Máquina do dono" in box.settings.read_text()  # not rewritten as escapes


@pytest.mark.parametrize("indent", [2, 4, "\t"])
def test_the_file_only_gains_lines(box, indent):
    box.write_settings(OWNER_SETTINGS, indent=indent)
    before = [line.rstrip(",") for line in box.settings.read_text().splitlines()]
    box.installed()
    after = [line.rstrip(",") for line in box.settings.read_text().splitlines()]
    assert [line for line in before if line not in after] == []


def test_installing_twice_changes_and_asks_nothing(box):
    box.installed()
    before = tree(box.home)
    done = box.terminal("guard", answer=None)
    assert done.status == 0 and "already installed" in done.out, done.out
    assert tree(box.home) == before


def test_existing_rules_and_hooks_stay_first_and_a_rule_already_there_is_not_doubled(box):
    theirs = {"matcher": "Bash", "hooks": [other_hook()]}
    present = expected_deny()[1]
    box.write_settings(
        {
            "hooks": {"Stop": [{"hooks": [other_hook("x")]}], "PreToolUse": [theirs]},
            "permissions": {"deny": ["Read(~/.ssh/**)", present], "allow": ["Read"]},
        }
    )
    box.installed()
    settings = box.read_settings()
    rest = [rule for rule in expected_deny() if rule != present]
    assert settings["permissions"] == {
        "deny": ["Read(~/.ssh/**)", present, *rest],
        "allow": ["Read"],
    }
    ours = expected_hooks(box.guard)
    assert settings["hooks"] == ours | {
        "Stop": [{"hooks": [other_hook("x")]}],
        "PreToolUse": [theirs, *ours["PreToolUse"]],
    }


def test_no_settings_file_yet_and_no_claude_folder(box):
    box.settings.unlink()
    box.claude_dir.rmdir()
    done = box.terminal("guard")
    assert done.status == 0, done.out[-3000:]
    assert set(box.read_settings()) == {"permissions", "hooks"}
    assert box.settings.stat().st_mode & 0o777 == 0o600
    assert box.backups() == []


def test_two_versions_of_our_entry_become_the_current_one(box):
    ours = expected_hooks(box.guard)
    old = ours["PreToolUse"][0] | {"matcher": "Bash|Read"}
    shared = {"matcher": "Bash", "hooks": [other_hook(f"python3 {box.guard}"), other_hook()]}
    misplaced = {"hooks": [other_hook("/usr/bin/python3 -I ~/.claude/hooks/hosted_guard.py")]}
    last = {"matcher": "Write", "hooks": [other_hook("last")]}
    box.write_settings({"hooks": {"PreToolUse": [old, shared, last], "PostToolUse": [misplaced]}})
    box.installed()
    assert box.read_settings()["hooks"] == ours | {
        "PreToolUse": [{"matcher": "Bash", "hooks": [other_hook()]}, last, *ours["PreToolUse"]]
    }


def test_any_number_of_events_groups_and_rules_is_installed_upgraded_checked_and_removed(box):
    theirs = {"matcher": "Bash", "hooks": [other_hook()]}
    owner = OWNER_SETTINGS | {"hooks": {"PreToolUse": [theirs]}}
    box.write_settings(owner)
    before = box.settings.read_bytes()
    box.installed()  # the present entries
    box.entries_become(THREE_GROUPS)
    stale = box.run("check")
    assert stale.status == 1 and "PreSkillShellCommand" in stale.out and "mcp__.*" in stale.out

    done = box.terminal("guard")
    assert done.status == 0, done.out[-3000:]
    settings = box.read_settings()
    new = three_groups(box.guard)
    assert settings["hooks"] == new | {"PreToolUse": [theirs, *new["PreToolUse"]]}
    assert settings["permissions"]["deny"][-2:] == ["Read(~/one)", "Edit(~/two)"]
    assert "already installed" in box.terminal("guard", answer=None).out

    box.write_settings(owner | {"permissions": {"defaultMode": "auto"}})
    box.installed()  # from nothing
    assert box.read_settings()["permissions"]["deny"] == ["Read(~/one)", "Edit(~/two)"]
    assert box.terminal("guard", "--remove").status == 0
    assert box.settings.read_bytes() == before


@pytest.mark.parametrize("damage", ["changed", "missing", "unreadable", "link", "fifo"])
def test_a_damaged_guard_is_repaired_and_right_settings_are_left_alone(box, damage):
    box.planted()
    before = box.settings.stat()
    if damage == "changed":
        box.guard.write_bytes(b"import sys\n")
    elif damage == "unreadable":
        box.guard.chmod(0)
    else:
        box.guard.unlink()
        if damage == "link":  # the same content, but whoever changes the target changes the guard
            elsewhere = box.root / "elsewhere.py"
            elsewhere.write_bytes(box.committed)
            box.guard.symlink_to(elsewhere)
        elif damage == "fifo":
            os.mkfifo(box.guard)
    done = box.terminal("guard")
    assert done.status == 0, done.out[-3000:]
    assert not box.guard.is_symlink() and box.guard.read_bytes() == box.committed
    after = box.settings.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert box.backups() == []


@pytest.mark.parametrize("key, value", [("onFailure", None), ("timeout", 600), ("async", True)])
def test_damaged_settings_are_repaired_and_a_right_guard_is_left_alone(box, key, value):
    box.planted()
    inode = box.guard.stat().st_ino
    settings = box.read_settings()
    handler = settings["hooks"]["PreToolUse"][0]["hooks"][0]
    handler.pop(key, None)
    if value is not None:
        handler[key] = value
    box.write_settings(settings)
    assert box.terminal("guard").status == 0
    assert box.read_settings()["hooks"] == expected_hooks(box.guard)
    assert box.guard.stat().st_ino == inode


def test_a_folder_in_the_place_of_the_guard_is_an_error_and_not_a_crash(box):
    box.guard.mkdir(parents=True)
    before = box.settings.read_bytes()
    done = box.terminal("guard")
    assert done.status == 1 and "Traceback" not in done.out, done.out[-3000:]
    assert str(box.guard) in done.out.splitlines()[-1]
    assert box.settings.read_bytes() == before and box.leftovers() == []


# --- which guard ------------------------------------------------------------------------------


def test_the_committed_guard_is_installed_and_a_changed_working_copy_is_named(box):
    clean = box.terminal("guard", answer="n\n")
    assert "uncommitted" not in clean.out.replace(box.committed.decode(), "")
    box.source.write_bytes(b"print('edited by an agent')\n")
    done = box.terminal("guard")
    assert done.status == 0, done.out[-3000:]
    assert box.guard.read_bytes() == box.committed
    assert "uncommitted" in done.out and "edited by an agent" not in done.out
    box.source.unlink()
    assert "uncommitted" in box.terminal("guard", answer=None).out


def test_an_upgrade_installs_the_new_commit(box):
    box.planted()
    box.commit_guard(box.committed + b"# next version\n")
    done = box.terminal("guard")
    assert done.status == 0 and "+# next version" in done.out
    assert box.guard.read_bytes() == box.committed


def test_the_question_names_the_commit_and_branch_the_guard_comes_from(box):
    commit = git(box.component, "rev-parse", "HEAD")[:10]
    git(box.component, "checkout", "-q", "-b", "odd/name")
    text = shown_before_the_question(box.terminal("guard", answer="n\n").out)
    assert commit in text and "branch odd/name" in text
    git(box.component, "checkout", "-q", "--detach")
    assert "no branch" in shown_before_the_question(box.terminal("guard", answer="n\n").out)


@pytest.mark.parametrize(
    "source",
    ["", "import sys\nprint('Refused by the hosted-key guard: x', file=sys.stderr)\nsys.exit(2)\n"],
    ids=["allows everything", "refuses everything"],
)
def test_a_committed_guard_that_does_not_work_is_not_installed(box, source):
    box.planted()
    box.commit_guard(source.encode())
    before = tree(box.home)
    done = box.terminal("guard", answer=None)
    assert done.status == 1 and "does not work, so nothing was changed" in done.out, done.out
    assert "test call" in done.out and "commit" in done.out
    assert tree(box.home) == before


@pytest.mark.parametrize("which", ["file", "folder"])
@pytest.mark.parametrize("bits", [0o020, 0o002], ids=["group", "all"])
def test_a_guard_others_may_change_is_a_fault_and_is_repaired(box, which, bits):
    box.planted()
    path = box.guard if which == "file" else box.guard.parent
    path.chmod(path.stat().st_mode | bits)
    found = box.run("check")
    assert found.status == 1 and found.out.count("FAULT ") == 1
    assert "other accounts may change" in found.out
    done = box.terminal("guard")
    assert done.status == 0, done.out[-2000:]
    assert not path.stat().st_mode & 0o022 and box.run("check").status == 0


def test_no_committed_guard_installs_nothing(box):
    git(box.component, "rm", "-q", "--cached", "guard/hosted_guard.py")
    git(box.component, "commit", "-q", "-m", "gone")
    before = tree(box.home)
    done = box.terminal("guard", answer=None)
    assert done.status == 1 and "last commit" in done.out, done.out
    assert tree(box.home) == before


def test_git_variables_of_the_caller_do_not_choose_the_guard(box):
    other = Box(box.root / "other")
    other.commit_guard(b"print('foreign')\n")
    env = {
        "GIT_DIR": str(other.root / "lab" / ".git"),
        "GIT_WORK_TREE": str(other.root / "lab"),
        "GIT_OBJECT_DIRECTORY": str(other.root / "lab" / ".git" / "objects"),
    }
    naive = subprocess.run(
        ["git", "cat-file", "blob", "HEAD:llm-gateway/guard/hosted_guard.py"],
        cwd=box.component, env=GIT_ENV | env, capture_output=True,
    )  # fmt: skip
    assert naive.stdout == b"print('foreign')\n"  # the plant works on a plain call
    assert box.terminal("guard", env=env).status == 0
    assert box.guard.read_bytes() == box.committed


def test_a_replaced_object_does_not_choose_the_guard(box):
    foreign = box.root / "foreign"
    foreign.write_text("print('foreign')\n")
    new = git(box.component, "hash-object", "-w", str(foreign)).strip()
    git(box.component, "replace", git(box.component, "rev-parse", GUARD_IN_HEAD).strip(), new)
    assert git(box.component, "cat-file", "blob", GUARD_IN_HEAD) == "print('foreign')\n"
    assert box.terminal("guard").status == 0
    assert box.guard.read_bytes() == box.committed


def test_a_program_named_in_the_repository_configuration_is_not_run(box):
    """With a promisor remote, a plain read of a missing object runs the remote's command."""
    trace = box.root / "ran"
    blob = git(box.component, "rev-parse", GUARD_IN_HEAD).strip()
    (box.root / "lab" / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    for name, value in {
        "core.repositoryFormatVersion": "1",
        "extensions.partialClone": "origin",
        "remote.origin.promisor": "true",
        "remote.origin.url": f"ext::touch {trace}",
        "protocol.ext.allow": "always",
    }.items():
        git(box.component, "config", name, value)
    subprocess.run(
        ["git", "cat-file", "blob", blob], cwd=box.component, env=GIT_ENV, capture_output=True
    )
    assert trace.exists()  # the plant works on a plain call
    trace.unlink()
    done = box.terminal("guard", answer=None)
    assert done.status == 1 and "last commit" in done.out, done.out
    assert not trace.exists()


# --- what is shown and asked --------------------------------------------------------------------


def test_the_whole_change_is_shown_before_the_question(box):
    done = box.terminal("guard", answer="n\n")
    shown = done.out[: done.out.index("[y/N]")]
    lines = set(shown.splitlines())
    assert [x for x in box.committed.decode().splitlines() if "+" + x not in lines] == []
    for text in (*expected_deny(), '"onFailure": "block"', str(box.settings), str(box.guard)):
        assert text in shown


SECRETS = {
    "TOKEN": "tok-5f1c",
    "lines": "first-9a\nsecond-9b",
    "accent": "ségredo-7",
    "NUMBER": 918273,
    "list": ["in-a-list-3"],
    "deep": {"env": {"x": "in-the-deep-4"}},
}
SHOWN_SECRETS = ["tok-5f1c", "first-9a", "second-9b", "gredo-7", "918273", "in-a-list-3",
                 "in-the-deep-4"]  # fmt: skip


LAYOUTS = {
    "one line": {},
    "wide": {"indent": 7, "separators": (" , ", " : "), "ensure_ascii": False},
    "escaped": {"indent": 2},
    "as written": {"indent": 2, "ensure_ascii": False},
}


@pytest.mark.parametrize("layout", ["one line", "as written"])
@pytest.mark.parametrize("args", [("guard",), ("guard", "--remove"), ("setup",)], ids="-".join)
def test_no_value_of_an_env_entry_is_on_the_screen(box, layout, args):
    """The owner may copy what he sees to an agent. `env` stands beside what changes."""
    deny, hooks = ["Read(~/.ssh/**)"], {}
    if args[-1] == "--remove":
        box.guard.parent.mkdir()
        box.guard.write_bytes(box.committed)
        box.noted(expected_deny())
        deny, hooks = deny + expected_deny(), {"hooks": expected_hooks(box.guard)}
    owner = {"permissions": {"deny": deny}, "env": SECRETS} | hooks
    box.settings.write_text(json.dumps(owner, **LAYOUTS[layout]) + "\n")
    done = box.terminal(*args)
    assert done.status == 0, done.out[-3000:]
    assert [text for text in SHOWN_SECRETS if text in done.out] == []
    assert '"deep": "(not shown)"' in done.out
    assert box.read_settings()["env"] == SECRETS
    changed = [line for line in done.out.splitlines() if "~/.config/llmgateway" in line]
    assert any(line.startswith("-" if args[-1] == "--remove" else "+") for line in changed)
    assert ("is also laid out anew" in done.out) is (layout != "as written")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_whatever_part_of_the_settings_is_shown_holds_no_value_of_an_env_entry(tmp_path, layout):
    owner = {
        "env": SECRETS,
        "statusLine": {"command": "date", "env": {"T": "tok-5f1c"}},
        "servers": [{"env": ["tok-5f1c", {"x": 918273}]}, {"env": "tok-5f1c"}],
        "environment": "is shown",
    }
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps(owner, **LAYOUTS[layout]) + "\n")
    change = simplekey_cli.guard_changes(tmp_path, b"guard")[-1]
    old, new = map(json.loads, change.shown)
    nothing = "(not shown)"
    assert old == {
        "env": dict.fromkeys(SECRETS, nothing),
        "statusLine": {"command": "date", "env": {"T": nothing}},
        "servers": [{"env": nothing}, {"env": nothing}],
        "environment": "is shown",
    }
    assert new == old | {
        "permissions": {"deny": expected_deny()},
        "hooks": expected_hooks(tmp_path / ".claude/hooks/hosted_guard.py"),
    }
    assert json.loads(change.after) == owner | {k: new[k] for k in ("permissions", "hooks")}
    assert change.new_layout is (layout != "as written")


def test_control_characters_are_shown_escaped_and_installed_as_they_are(box):
    box.write_settings(OWNER_SETTINGS | {"zz": "a\x9bb"})
    # In a text at the end, so that the guard still works.
    odd = '\n"""\n# \x1b[2J hidden \r over \u202e left \t tab\n'.encode() + b'# \xff\n"""\n'
    box.commit_guard(b"# coding: latin-1\n" + box.committed + odd)
    done = box.terminal("guard")
    assert done.status == 0, done.out[-2000:]
    assert r"+# \x1b[2J hidden \r over \u202e left \t tab" in done.out
    assert r"+# \udcff" in done.out
    assert r"a\x9bb" in done.out
    assert not set("\x1b\u202e\x9b\t") & set(done.out)
    assert box.guard.read_bytes() == box.committed
    assert box.read_settings()["zz"] == "a\x9bb"


@pytest.mark.parametrize("answer", ["n\n", "\n", "\x03", "\x04", "yess\n", "\xff\n"])
def test_anything_but_yes_changes_nothing(box, answer):
    before = tree(box.home)
    # An ordinary locale: under C.UTF-8 Python accepts an invalid byte in the input.
    done = box.terminal("guard", answer=answer, env={"LANG": "en_US.UTF-8"})
    assert done.status == 1 and "Nothing was changed" in done.out, done.out[-3000:]
    assert "Traceback" not in done.out
    assert tree(box.home) == before


@pytest.mark.parametrize("answer", ["yes\n", " Y \n"])
def test_other_ways_to_say_yes(box, answer):
    assert box.terminal("guard", answer=answer).status == 0


@pytest.mark.parametrize("args", [("guard",), ("guard", "--remove")])
def test_a_terminal_is_needed(box, args):
    if len(args) == 2:
        box.planted()
    before = tree(box.home)
    done = box.run(*args, stdin="y\n")
    assert done.status == 1 and "terminal" in done.out, done.out[-3000:]
    assert tree(box.home) == before


@pytest.mark.parametrize("redirect", ["</dev/null", ">/dev/null"])
def test_half_a_terminal_is_not_enough(box, redirect):
    script = box.root / "half.sh"
    script.write_text("'" + "' '".join(map(str, box.argv(("guard",)))) + f"' {redirect}\n")
    before = tree(box.home)
    box.argv = lambda args: ["/bin/sh", script]
    done = box.terminal("guard", answer=None)
    assert done.status == 1 and "terminal" in done.out, done.out[-3000:]
    assert tree(box.home) == before


@pytest.mark.parametrize("args", [("guard",), ("guard", "--remove")])
def test_an_agent_session_is_refused_even_with_a_terminal(box, args):
    if len(args) == 2:
        box.planted()
    before = tree(box.home)
    done = box.terminal(*args, answer=None, env={"CLAUDE_CODE_CHILD_SESSION": "1"})
    assert done.status == 1 and "agent" in done.out, done.out
    assert tree(box.home) == before


def test_a_setting_saved_while_the_files_are_written_is_not_lost(box):
    """Planted after the check that follows the question: when the guard, the first file, is
    already in its place."""
    source = box.component / "src" / "llmgateway" / "simplekey_cli.py"
    source.write_text(
        source.read_text() + "\n\n_backup_of = _write_backup\ndef _write_backup(change):\n"
        "    made = _backup_of(change)\n"
        '    change.path.write_text(\'{"model": "saved meanwhile"}\')\n    return made\n'
    )
    done = box.terminal("guard")
    assert done.status == 1 and "another program changed" in done.out, done.out[-3000:]
    assert "Nothing was written" not in done.out and "same command again" in done.out
    assert box.read_settings() == {"model": "saved meanwhile"}
    assert box.guard.read_bytes() == box.committed and box.leftovers() == []


def test_a_ctrl_c_just_before_the_terminal_is_read_is_not_lost(monkeypatch):
    """The signal arrives inside C code, after Python last looked for one and before it waits:
    `map` calls both C functions without returning to Python code. A plain wait, or `input()`,
    would go on until the next key."""
    wait, raise_signal = select.select, getattr(ctypes.PyDLL(None), "raise")

    def interrupted(*args):
        steps = [functools.partial(raise_signal, 2), functools.partial(wait, *args)]
        return list(map(operator.call, steps))

    steps = os.pipe()
    monkeypatch.setattr(os, "read", lambda handle, size: pytest.fail("it waited for a key"))
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # it may be ignored here
    saved = os.dup(0)
    os.dup2(steps[0], 0)
    late = threading.Timer(3, os.write, (steps[1], b"y\n"))
    late.start()
    try:
        monkeypatch.setattr(simplekey_cli.select, "select", interrupted)
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            simplekey_cli._read_line("? ")
        assert time.monotonic() - started < 2
        assert signal.set_wakeup_fd(-1) == -1
    finally:
        late.cancel()
        signal.signal(signal.SIGINT, before)
        os.dup2(saved, 0)
        for handle in (saved, *steps):
            os.close(handle)


def test_after_a_signal_that_does_not_end_the_question_it_waits_as_before(monkeypatch):
    """`fg` sends one. A plain read from then on could miss a Ctrl-C again."""
    wait, steps, waits = select.select, os.pipe(), []

    def waiting(*args):
        waits.append(args)
        if len(waits) == 1:
            signal.raise_signal(signal.SIGCONT)
        else:
            os.write(steps[1], b"y\n")
        return wait(*args)

    before = signal.signal(signal.SIGCONT, lambda *_: None)
    saved = os.dup(0)
    os.dup2(steps[0], 0)
    late = threading.Timer(3, os.write, (steps[1], b"late\n"))
    late.start()
    try:
        monkeypatch.setattr(simplekey_cli.select, "select", waiting)
        assert simplekey_cli._read_line("? ") == b"y\n" and len(waits) == 2
    finally:
        late.cancel()
        signal.signal(signal.SIGCONT, before)
        os.dup2(saved, 0)
        for handle in (saved, *steps):
            os.close(handle)


def test_a_file_changed_while_the_question_waits_is_not_overwritten(box):
    def edit():
        box.write_settings({"model": "changed meanwhile"})

    done = box.terminal("guard", at_prompt=edit)
    assert done.status == 1 and "changed while" in done.out, done.out[-3000:]
    assert box.read_settings() == {"model": "changed meanwhile"}
    assert not box.guard.exists() and box.backups() == []


def shown_before_the_question(out: str) -> str:
    """The lines between the full text and the question."""
    return out[out.index("In short") : out.index("[y/N]")]


def test_the_question_says_in_plain_words_what_it_decides(box):
    box.source.write_bytes(b"print('edited')\n")
    text = shown_before_the_question(box.terminal("guard", answer="n\n").out)
    for part in (
        *(str(box.guard), str(box.settings), "every project", "a copy of the file is kept"),
        *("agents stop working in all projects", "guard --remove", "uncommitted"),
    ):
        assert part in text
    assert len(text.splitlines()) < 12

    box.source.write_bytes(box.committed)
    box.settings.unlink()
    text = shown_before_the_question(box.terminal("guard", answer="n\n").out)
    assert "uncommitted" not in text and "a copy" not in text


def test_the_question_names_only_what_changes(box):
    box.planted()
    box.guard.unlink()
    text = shown_before_the_question(box.terminal("guard").out)
    assert str(box.guard) in text and str(box.settings) not in text
    box.write_settings(OWNER_SETTINGS)
    text = shown_before_the_question(box.terminal("guard").out)
    assert str(box.guard) not in text and str(box.settings) in text


def test_a_path_with_control_characters_is_shown_escaped(tmp_path):
    box = Box(tmp_path / "odd\x1b[2J")
    done = box.terminal("guard", answer="n\n")
    assert "\x1b" not in done.out and "odd\\x1b[2J" in done.out
    box.settings.write_text("{")
    done = box.terminal("guard", answer=None)
    assert done.status == 1 and "\x1b" not in done.out and "odd\\x1b[2J" in done.out


# --- the settings file --------------------------------------------------------------------------


def test_the_settings_file_is_backed_up_byte_for_byte_with_its_mode(box):
    box.settings.chmod(0o640)
    before = box.settings.read_bytes()
    done = box.terminal("guard")
    (backup,) = box.backups()
    assert backup.read_bytes() == before
    assert backup.stat().st_mode & 0o777 == 0o640 == box.settings.stat().st_mode & 0o777
    assert str(backup) in done.out


def test_a_second_change_keeps_the_first_backup(box):
    first = box.settings.read_bytes()
    box.installed()
    second = box.settings.read_bytes()
    assert box.terminal("guard", "--remove").status == 0
    assert sorted(p.read_bytes() for p in box.backups()) == sorted([first, second])


def test_two_backups_in_the_same_second_are_both_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(simplekey_cli.time, "strftime", lambda form: "20261224-120000")
    place = tmp_path / "settings.json.bak-simple-key-"
    for content in (b"first", b"second", b"third"):
        change = simplekey_cli.Change(tmp_path / "x", content, b"new", 0o600, place)
        simplekey_cli._write_backup(change)
    assert {p.name.removeprefix(place.name): p.read_bytes() for p in tmp_path.iterdir()} == {
        "20261224-120000": b"first",
        "20261224-120000-2": b"second",
        "20261224-120000-3": b"third",
    }


def test_the_file_is_replaced_and_never_rewritten_in_place(box):
    before = box.settings.read_bytes()
    os.link(box.settings, box.root / "same-inode")
    box.installed()
    assert (box.root / "same-inode").read_bytes() == before


def test_a_linked_settings_file_stays_a_link_and_its_target_is_changed(box):
    target = box.home / "dotfiles" / "claude.json"
    target.parent.mkdir()
    box.settings.rename(target)
    box.settings.symlink_to("../dotfiles/claude.json")
    box.installed()
    assert os.readlink(box.settings) == "../dotfiles/claude.json"
    assert json.loads(target.read_text())["permissions"]["deny"] == expected_deny()
    assert [p.name for p in target.parent.iterdir()] == ["claude.json"]
    assert len(box.backups()) == 1


UNREADABLE = pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        '{"a": 1,}',
        '// note\n{"a": 1}',
        "[]",
        '{"a": 1, "a": 2}',
        '{"x": {"b": 1, "b": 2}}',
        '{"a": NaN}',
        '{"a": 1e999}',
        '{"permissions": []}',
        '{"permissions": {"deny": "x"}}',
        '{"hooks": []}',
        '{"hooks": {"PreToolUse": {}}}',
        "[" * 100_000,
        b'{"a": "\xff"}',
        b'\xef\xbb\xbf{"a": 1}',
    ],
    ids=lambda c: ascii(c)[:30],
)


@UNREADABLE
def test_a_settings_file_it_cannot_read_surely(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    with pytest.raises(simplekey_cli.SimpleKeyError) as error:
        simplekey_cli._read_settings(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("args", [("guard",), ("guard", "--remove")], ids=["add", "remove"])
def test_a_settings_file_it_cannot_read_surely_is_refused_untouched(box, args):
    if len(args) == 2:
        box.guard.parent.mkdir()
        box.guard.write_bytes(box.committed)
    box.settings.write_text('{"a": 1,}')
    before = tree(box.home)
    done = box.terminal(*args, answer=None)
    assert done.status == 1 and str(box.settings) in done.out, done.out[-500:]
    assert "Traceback" not in done.out
    assert tree(box.home) == before


@pytest.mark.parametrize("kind", ["folder", "loop", "fifo", "no-permission"])
def test_a_settings_path_that_is_no_readable_file_is_refused(box, kind):
    box.settings.unlink()
    if kind == "folder":
        box.settings.mkdir()
    elif kind == "loop":
        box.settings.symlink_to("settings.json")
    elif kind == "fifo":
        os.mkfifo(box.settings)
    else:
        box.write_settings({})
        box.settings.chmod(0)
    before = tree(box.home)
    done = box.terminal("guard", answer=None)
    assert done.status == 1 and str(box.settings) in done.out, done.out[-3000:]
    assert tree(box.home) == before


def test_unusual_values_survive(box):
    text = '{\n  "big": 123456789012345678901234567890,\n  "lone": "\\ud800",\n  "odd": 1.5\n}'
    box.settings.write_text(text)
    box.installed()
    after = box.settings.read_text()
    assert after.startswith(text[:-2] + ",")
    assert after.endswith("}")  # no last newline before, none after


def test_a_failed_write_says_so_and_leaves_the_settings(box):
    box.guard.parent.mkdir()
    before = box.settings.read_bytes()
    box.claude_dir.chmod(0o555)
    try:
        done = box.terminal("guard")
    finally:
        box.claude_dir.chmod(0o755)
    assert done.status == 1 and "could not" in done.out and "again" in done.out, done.out[-900:]
    assert "Traceback" not in done.out
    assert box.settings.read_bytes() == before and box.leftovers() == []
    assert box.guard.read_bytes() == box.committed  # the file comes first, then its entries


def test_a_file_that_does_not_fit_leaves_the_old_one(tmp_path):
    """The write ends part-way. A cut-off guard could end well and so allow every call."""
    target = tmp_path / "guard.py"
    target.write_bytes(b"old")
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (16_384, limits[1]))
    try:
        with pytest.raises(OSError, match="File too large"):
            simplekey_cli._write(target, b"old", b"x" * 40_000, 0o644)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert target.read_bytes() == b"old" and list(tmp_path.iterdir()) == [target]


def test_no_room_to_try_the_guard_out_changes_nothing(box):
    before = tree(box.home)
    script = box.root / "small.sh"
    script.write_text("ulimit -f 16\nexec '" + "' '".join(map(str, box.argv(("guard",)))) + "'\n")
    box.argv = lambda args: ["/bin/bash", script]
    done = box.terminal("guard")
    assert done.status == 1 and "could not" in done.out, done.out[-900:]
    assert not box.guard.exists() and box.leftovers() == []
    assert box.settings.read_bytes() == before[str(box.settings)][3] and box.backups() == []


@pytest.mark.parametrize(
    "at_fsync, status",
    [("os._exit(9)", 9), ("os.ftruncate(handle, 3)", 1), ("None", 0)],
    ids=["killed", "bytes lost", "undisturbed"],
)
def test_a_disturbed_write_never_takes_the_place_of_the_old_file(tmp_path, at_fsync, status):
    target = tmp_path / "guard.py"
    target.write_bytes(b"old")
    code = (
        "import os, pathlib, sys\n"
        f"sys.path.insert(0, {str(COMPONENT / 'src')!r})\n"
        "from llmgateway import simplekey_cli\n"
        f"os.fsync = lambda handle: {at_fsync}\n"
        f"simplekey_cli._write(pathlib.Path({str(target)!r}), b'old', b'new content', 0o644)\n"
    )
    argv = ["/usr/bin/python3", "-IB", "-c", code]
    done = subprocess.run(argv, capture_output=True, text=True)
    assert done.returncode == status, done.stderr
    assert target.read_bytes() == (b"old" if status else b"new content")


# --- removing -----------------------------------------------------------------------------------


def test_remove_undoes_the_installation_exactly(box):
    before = box.settings.read_bytes()
    box.installed()
    done = box.terminal("guard", "--remove")
    assert done.status == 0, done.out[-3000:]
    assert box.settings.read_bytes() == before
    assert not box.guard.exists() and not box.note.exists()
    again = box.terminal("guard", "--remove", answer=None)
    assert again.status == 0 and "not installed" in again.out


def test_remove_undoes_an_installation_that_was_repaired(box):
    """A rule of ours is gone, `check` says so, `guard` puts it back, and then all goes."""
    before = box.settings.read_bytes()
    box.installed()
    settings = box.read_settings()
    lost = settings["permissions"]["deny"].pop(2)
    box.write_settings(settings)
    assert lost in box.run("check").out
    box.installed()
    assert sorted(json.loads(box.note.read_text())["rules"]) == sorted(expected_deny())
    done = box.terminal("guard", "--remove")
    assert done.status == 0, done.out[-3000:]
    assert box.settings.read_bytes() == before


def test_a_note_that_names_a_rule_twice_does_not_stop_the_removal(box):
    """As an earlier version of the repair wrote it."""
    box.planted()
    box.noted([*expected_deny(), expected_deny()[2]])
    done = box.terminal("guard", "--remove")
    assert done.status == 0, done.out[-3000:]
    assert box.read_settings() == OWNER_SETTINGS


def test_what_was_empty_before_a_repair_of_the_settings_is_empty_again(box):
    owner = {"permissions": {"deny": []}, "hooks": {"PreToolUse": []}}
    box.write_settings(owner)
    box.installed()
    settings = box.read_settings()
    settings["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"] = 600
    box.write_settings(settings)
    box.installed()
    assert box.terminal("guard", "--remove").status == 0
    assert box.read_settings() == owner


def test_remove_takes_only_our_entries_wherever_they_stand(box):
    """Ours is neither first nor last, and one shares its group with two of theirs."""
    groups = expected_hooks(box.guard)["PreToolUse"]
    ours = groups[0]["hooks"][0]
    lookalikes = [
        other_hook("/usr/bin/python3 -I /home/x/other/hosted_guard.py"),
        other_hook(f"sha256sum {box.guard}"),
        other_hook(f"/usr/bin/python3 -I /opt/wrap.py {box.guard}"),
        other_hook("unbalanced ' quote"),
        {"type": "http", "url": "http://localhost/"},
    ]
    first = {"matcher": "Read", "hooks": lookalikes}
    last = {"matcher": "Write", "hooks": [other_hook()]}
    shared = {"matcher": "Bash", "hooks": [other_hook("a"), ours, other_hook("b")]}
    deny = ["Read(~/.ssh/**)", *expected_deny(), "Read(~/.config/other/**)"]
    box.write_settings(
        {
            "hooks": {"PreToolUse": [first, shared, *groups, last, "odd"]},
            "permissions": {"deny": deny},
        }
    )
    box.guard.parent.mkdir()
    box.guard.write_bytes(box.committed)
    box.noted(expected_deny())
    done = box.terminal("guard", "--remove")
    assert done.status == 0, done.out[-3000:]
    assert box.read_settings() == {
        "hooks": {
            "PreToolUse": [
                first,
                {"matcher": "Bash", "hooks": [other_hook("a"), other_hook("b")]},
                last,
                "odd",
            ]
        },
        "permissions": {"deny": ["Read(~/.ssh/**)", "Read(~/.config/other/**)"]},
    }


def test_remove_leaves_a_rule_the_owner_had_before_and_says_so(box):
    theirs = expected_deny()[2]
    owner = {"permissions": {"deny": [theirs]}}
    box.write_settings(owner)
    before = box.settings.read_bytes()
    box.installed()
    assert sorted(box.read_settings()["permissions"]["deny"]) == sorted(expected_deny())
    box.guard.write_bytes(b"old")  # a repair in between keeps what was noted
    box.installed()
    done = box.terminal("guard", "--remove")
    text = shown_before_the_question(done.out)
    assert done.status == 0 and "These deny rules stay" in text and theirs in text
    assert expected_deny()[0] not in text
    assert box.settings.read_bytes() == before


@pytest.mark.parametrize(
    "owner",
    [
        {"permissions": {}},
        {"permissions": {"deny": []}},
        {"permissions": {"deny": [], "allow": []}, "hooks": {}},
        {"hooks": {"PreToolUse": [], "Stop": []}},
        {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": []}]}},
        {"model": "x"},
        {},
    ],
    ids=str,
)
def test_what_was_empty_before_is_empty_again_and_what_was_not_there_is_gone(tmp_path, owner):
    """Through the plans of both commands; the process cases show that they are carried out."""
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps(owner, indent=2))
    before = path.read_bytes()
    for plan in (
        lambda: simplekey_cli.guard_changes(tmp_path, b"guard"),
        lambda: simplekey_cli.guard_changes(tmp_path, b"next guard"),
        lambda: simplekey_cli.removal_changes(tmp_path)[0],
    ):
        assert (changes := plan())
        for change in changes:
            change.path.parent.mkdir(parents=True, exist_ok=True)
            if change.after is None:
                change.path.unlink()
            else:
                change.path.write_bytes(change.after)
                change.path.chmod(change.mode)
    assert path.read_bytes() == before
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]


def test_remove_takes_the_rules_of_an_earlier_set_of_entries_too(box):
    box.entries_become(THREE_GROUPS)
    box.installed()
    source = box.component / "src" / "llmgateway" / "simplekey_cli.py"
    source.write_text(source.read_text() + "\n\nguard_settings_entries = _entries_before\n")
    box.installed()
    assert box.read_settings()["permissions"]["deny"] == [
        "Read(~/one)", "Edit(~/two)", *expected_deny(),
    ]  # fmt: skip
    assert box.terminal("guard", "--remove").status == 0
    assert box.read_settings() == OWNER_SETTINGS


def test_a_note_others_could_write_does_not_count(box):
    """An agent cannot write there; the guard refuses it."""
    box.planted()
    box.note.chmod(0o666)
    out = box.terminal("guard", "--remove").out
    assert "These deny rules stay, because there is no record that this command added them" in out
    assert box.read_settings()["permissions"]["deny"] == expected_deny()


@pytest.mark.parametrize("note", [None, "{", "[]", '{"rules": 5, "empty": []}', '{"rules": []}'])
def test_without_a_readable_note_the_rules_stay(box, note):
    """They may be the owner's; left in place they harm nothing."""
    box.planted()
    box.note.unlink()
    if note is not None:
        box.note.touch(0o600)
        box.note.write_text(note)
    done = box.terminal("guard", "--remove")
    assert done.status == 0 and "These deny rules stay" in done.out, done.out[-3000:]
    settings = box.read_settings()
    assert "hooks" not in settings and settings["permissions"]["deny"] == expected_deny()
    assert not box.guard.exists() and not box.note.exists()


def test_a_note_left_over_from_an_earlier_time_does_not_count(box):
    """The guard is out, so an equal rule there now was added by the owner."""
    box.planted()
    owner = OWNER_SETTINGS | {"permissions": {"deny": expected_deny()[:1]}}
    box.write_settings(owner)
    box.installed()
    assert box.terminal("guard", "--remove").status == 0
    assert box.read_settings() == owner

    box.noted(expected_deny())
    assert box.terminal("guard", "--remove").status == 0
    assert box.read_settings() == owner and not box.note.exists()


def test_remove_works_with_one_half_already_gone(box):
    box.planted()
    box.guard.unlink()
    assert box.terminal("guard", "--remove").status == 0
    assert "hooks" not in box.read_settings()
    box.guard.write_bytes(box.committed)
    box.write_settings(OWNER_SETTINGS)
    assert box.terminal("guard", "--remove").status == 0
    assert not os.path.lexists(box.guard)


def test_remove_takes_a_damaged_guard_too(box):
    box.planted()
    box.guard.unlink()
    box.guard.symlink_to("/nonexistent/guard.py")
    assert box.terminal("guard", "--remove").status == 0
    assert not os.path.lexists(box.guard)


def test_remove_declined_changes_nothing(box):
    box.planted()
    before = tree(box.home)
    done = box.terminal("guard", "--remove", answer="n\n")
    assert done.status == 1 and tree(box.home) == before


def test_remove_takes_the_entries_first_so_a_failure_never_blocks_every_call(box):
    """Entries without a file would refuse every call of every agent."""
    box.planted()
    box.guard.parent.chmod(0o555)
    try:
        done = box.terminal("guard", "--remove")
    finally:
        box.guard.parent.chmod(0o755)
    assert done.status == 1 and "could not" in done.out, done.out[-3000:]
    assert box.read_settings() == OWNER_SETTINGS and box.guard.exists()


@pytest.mark.parametrize("text", [TEST_KEY, f"  {TEST_KEY}\n", "", "\n"])
def test_remove_goes_ahead_with_the_test_key_or_an_empty_file(box, text):
    box.planted()
    box.save_key(text)
    assert box.terminal("guard", "--remove").status == 0


def _random_key() -> str:
    return "fake-" + os.urandom(8).hex()


@pytest.mark.parametrize(
    "make",
    [
        _random_key,
        lambda: _random_key() + TEST_KEY,
        lambda: TEST_KEY + "\n" + _random_key(),
        lambda: "simple-mode-test-key",  # the prefix without its last character
    ],
    ids=["real", "prefix-later", "second-line", "short-prefix"],
)
def test_remove_is_refused_while_a_real_key_is_saved(box, make):
    box.planted()
    box.save_key(make())
    before = tree(box.home)
    done = box.terminal("guard", "--remove", answer=None)
    assert done.status == 1 and "key --remove" in done.out, done.out
    assert "fake-" not in done.out
    assert tree(box.home) == before


@pytest.mark.parametrize("saved", [TEST_KEY, None], ids=["test key", "no key"])
def test_remove_is_refused_while_a_killed_save_may_have_left_a_key(box, saved):
    box.planted()
    if saved:
        box.save_key(saved)
    left = box.key.with_name(".simple-mode.key.x1y2.tmp")
    left.write_text(_random_key())
    done = box.terminal("guard", "--remove", answer=None)
    assert done.status == 1 and "key --remove" in done.out and "fake-" not in done.out
    assert box.guard.exists()
    assert box.terminal("key", "--remove", answer=None).status == 0
    assert not left.exists()
    assert box.terminal("guard", "--remove").status == 0


@pytest.mark.parametrize("kind", ["no-permission", "link", "folder", "closed-folder", "fifo"])
def test_remove_is_refused_when_the_key_file_cannot_be_judged(box, kind):
    box.planted()
    box.save_key(TEST_KEY)
    if kind == "no-permission":
        box.key.chmod(0)
    elif kind == "closed-folder":
        box.key.parent.chmod(0)
    else:
        box.key.unlink()
        if kind == "link":
            box.key.symlink_to("/nonexistent/key")
        elif kind == "folder":
            box.key.mkdir()
        else:
            os.mkfifo(box.key)
    try:
        done = box.terminal("guard", "--remove", answer=None)
    finally:
        box.key.parent.chmod(0o700)
    assert done.status == 1 and "key --remove" in done.out, done.out
    assert box.guard.exists()


# --- the installed guard, the proof, the script -------------------------------------------------


def test_the_installed_guard_works_without_the_key_folder(box):
    box.installed()
    assert box.note.stat().st_mode & 0o777 == 0o600
    assert box.key.parent.stat().st_mode & 0o777 == 0o700
    shutil.rmtree(box.home / ".config")

    def judged(path):
        call = {"tool_name": "Read", "tool_input": {"file_path": str(path)}, "cwd": str(box.root)}
        return hosted_guard_harness.run_raw(box.home, json.dumps(call).encode(), box.guard)

    hosted_guard_harness.assert_refused(judged(box.key), "private folder")
    hosted_guard_harness.assert_allowed(judged(box.source))
    assert box.run("check").status == 0


def test_the_installed_entry_is_the_one_the_broken_guard_proof_ran(box, monkeypatch):
    """The proof's own code writes its settings file here; only the session start is replaced."""
    monkeypatch.setattr(sys, "path", [str(COMPONENT / "tests" / "proof"), *sys.path])
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    import broken_guard_proof as proof

    started = []

    def no_session(argv, **_):
        started.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(proof.subprocess, "run", no_session)
    proof.run_session("crash", box.root / "proof")
    monkeypatch.undo()
    given = pathlib.Path(started[0][started[0].index("--settings") + 1])
    proven = json.loads(given.read_text())
    box.installed()
    installed = box.read_settings()

    swapped = json.dumps(proven["hooks"]).replace(str(given.parent / "hook.py"), str(box.guard))
    assert json.loads(swapped) == installed["hooks"]
    assert proven["permissions"]["deny"] == installed["permissions"]["deny"]


def test_the_script_runs_from_anywhere_and_through_a_link(box, tmp_path):
    assert os.access(COMPONENT / "bin" / "simple-key", os.X_OK)
    (tmp_path / "json.py").write_text("raise SystemExit('planted module')\n")
    (tmp_path / "link").symlink_to(box.script)
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(tmp_path)}
    for script in (box.script, tmp_path / "link"):
        done = subprocess.run([script], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert done.returncode == 2 and "usage: simple-key" in done.stderr, done.stderr
    assert not list(box.component.rglob("*.pyc"))


def test_the_script_refuses_an_interpreter_that_is_not_isolated(box):
    done = subprocess.run(
        ["/usr/bin/python3", box.script, "check"], capture_output=True, text=True, env={}
    )
    assert done.returncode != 0 and "python3 -I" in done.stderr and done.stdout == ""


@pytest.mark.parametrize("args", [("guard", "--rem"), ("gua",), ("check", "--remove"), ("x",)])
def test_no_abbreviated_or_unknown_command(box, args):
    done = box.terminal(*args, answer=None)
    assert done.status == 2 and "usage" in done.out, done.out
