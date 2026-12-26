"""`simple-key check` in a private home (docs/plans/simple-hosted-key.md §3.3). Every fault is
planted alone in a right installation; the same installation without it passes. The cases of one
function call it here; `test_several_faults_are_all_reported` shows that the command uses each."""

import grp
import json
import os
import pathlib
import pwd
import shutil
import subprocess
import time

import pytest
from simplekey_harness import (
    DOCTOR,
    GROUPS,
    OWNER_SETTINGS,
    THREE_GROUPS,
    Box,
    expected_hooks,
    git,
    right_settings,
    three_groups,
    tree,
)

from llmgateway import simplekey_cli

REPAIR = "llm-gateway/bin/simple-key guard"
GUARD = pathlib.Path("/home/owner/.claude/hooks/hosted_guard.py")


def right() -> dict:
    return json.loads(json.dumps(right_settings(GUARD)))  # the groups share no hook


def hook_faults(settings: dict) -> list[str]:
    return simplekey_cli._hook_faults(settings, GUARD)


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path).planted()


def faults(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("FAULT ")]


def fails(box, *texts, count: int = 1, **run) -> str:
    done = box.run("check", **run)
    assert done.status == 1, done.out
    assert "Traceback" not in done.out and "installed and works" not in done.out
    assert len(faults(done.out)) == count, done.out
    for text in texts:
        assert text in "\n".join(faults(done.out)), done.out
    return done.out


def test_a_right_installation_passes_for_an_agent_too_and_nothing_is_written(box):
    before = tree(box.root)
    done = box.run("check", env={"CLAUDE_CODE_CHILD_SESSION": "1"})
    assert done.status == 0, done.out
    assert "The guard is installed and works in this folder" in done.out
    assert not faults(done.out) and "WARNING" not in done.out
    assert "helper@market" in done.out
    assert tree(box.root) == before


def test_nothing_installed_is_said_plainly_and_nothing_is_created(tmp_path):
    box = Box(tmp_path)
    before = tree(box.root)
    fails(box, "the guard is not installed", str(box.guard), REPAIR, count=2 + GROUPS)
    assert tree(box.root) == before


@pytest.mark.parametrize(
    "damage", ["changed", "last byte", "cut", "empty", "link", "unreadable", "folder"]
)
def test_a_guard_file_that_is_not_the_committed_one(box, damage):
    if damage == "changed":
        box.guard.write_bytes(box.committed + b"\n")
    elif damage == "last byte":
        box.guard.write_bytes(box.committed[:-1])
    elif damage == "cut":  # Python runs this one without an error, and allows everything
        box.guard.write_bytes(box.committed[: box.committed.index(b"\nimport json\n") + 1])
    elif damage == "empty":
        box.guard.write_bytes(b"")
    elif damage == "unreadable":
        box.guard.chmod(0)
    else:
        box.guard.unlink()
        if damage == "link":
            box.guard.symlink_to(box.source)
        else:
            box.guard.mkdir()
    # The cut and the empty file also allow the test call.
    fails(box, str(box.guard), REPAIR, count=1 + (GROUPS if damage in ("cut", "empty") else 0))


def test_after_a_new_commit_the_installed_guard_is_out_of_date(box):
    box.commit_guard(box.committed + b"# new\n")
    fails(box, "differs from the last commit", REPAIR)


def test_an_edited_working_copy_is_a_warning_and_not_a_fault(box):
    box.source.write_bytes(b"print('edited')\n")
    done = box.run("check")
    assert done.status == 0 and "uncommitted" in done.out, done.out


@pytest.mark.parametrize(
    "name",
    [
        "bin/simple-key",
        "src/llmgateway/config.py",
        "src/llmgateway/ownercheck.py",
        "src/llmgateway/simplekey.py",
        "src/llmgateway/simplekey_cli.py",
    ],
)
def test_the_code_of_the_command_itself_uncommitted_is_a_warning(box, name):
    file = box.component / name
    file.write_text(file.read_text() + "\n# edited\n")
    done = box.run("check")
    warnings = [x for x in done.out.splitlines() if x.startswith("WARNING ")]
    assert done.status == 0 and len(warnings) == 1 and f"llm-gateway/{name})" in warnings[0]
    git(box.component, "commit", "-q", "-am", "x")
    assert "WARNING" not in box.run("check").out


JUDGED = ["home", "home/.claude", "home/.claude/settings.json"]


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """A home whose files belong to a group only the owner is in."""
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text("{}")
    for name, mode in zip(JUDGED, (0o755, 0o775, 0o664), strict=True):
        (tmp_path / name).chmod(mode)
    me, gid = pwd.getpwuid(os.getuid()), os.getgid()
    accounts = [pwd.struct_passwd((me.pw_name, "x", me.pw_uid, gid, "", "/", ""))]
    group = {"members": []}
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: accounts[0])
    monkeypatch.setattr(pwd, "getpwall", lambda: accounts)
    monkeypatch.setattr(
        grp, "getgrgid", lambda number: grp.struct_group(("g", "x", number, group["members"]))
    )
    return tmp_path, accounts, group


def test_what_only_the_owners_own_group_may_change_is_no_fault(paths):
    """As on this machine: `~/.claude` at 0775 and `settings.json` at 0664."""
    root, accounts, group = paths
    group["members"] = [accounts[0].pw_name]  # the owner may be listed too
    accounts.append(pwd.struct_passwd(("second", "x", 4242, 4242, "", "/", "")))
    assert simplekey_cli._open_places(root / "home") == []


@pytest.mark.parametrize("name", JUDGED)
@pytest.mark.parametrize("who", ["all", "listed member", "same first group", "other group"])
def test_what_another_account_may_change_is_a_fault(paths, monkeypatch, name, who):
    root, accounts, group = paths
    path, me = root / name, accounts[0]
    for other in JUDGED:
        (root / other).chmod(0o755)
    path.chmod(0o757 if who == "all" else 0o775)
    if who == "listed member":
        group["members"] = ["second"]
    elif who == "same first group":
        accounts.append(pwd.struct_passwd(("second", "x", 4242, me.pw_gid, "", "/", "")))
    elif who == "other group":
        accounts[0] = pwd.struct_passwd((*me[:3], me.pw_gid + 1, *me[4:]))
    assert simplekey_cli._open_places(root / "home") == [path]
    path.chmod(0o755)
    assert simplekey_cli._open_places(root / "home") == []


def test_a_group_nobody_can_look_up_is_a_fault(paths, monkeypatch):
    def unknown(number):
        raise KeyError(number)

    monkeypatch.setattr(grp, "getgrgid", unknown)
    root = paths[0]
    assert simplekey_cli._open_places(root / "home") == [root / name for name in JUDGED[1:]]


def test_a_linked_settings_file_and_its_folder_are_judged_where_they_are(paths):
    root = paths[0]
    link, target = root / JUDGED[2], root / "dotfiles" / "claude.json"
    target.parent.mkdir(mode=0o755)
    link.rename(target)
    link.symlink_to(target)
    assert simplekey_cli._open_places(root / "home") == []
    target.chmod(0o666)
    assert simplekey_cli._open_places(root / "home") == [target]
    target.chmod(0o644)
    target.parent.chmod(0o777)
    assert simplekey_cli._open_places(root / "home") == [target.parent]


@pytest.mark.parametrize(
    "name, mode", [("", 0o777), (".claude", 0o777), (".claude/settings.json", 0o666)]
)
def test_settings_others_may_change_are_a_fault_and_the_command_named_mends_it(box, name, mode):
    path = box.home / name
    path.chmod(mode)
    out = fails(box, f"other accounts may change {path}")
    command = out[out.index("`chmod") + 1 :].split("`")[0]
    subprocess.run(["/bin/sh", "-c", command], check=True)
    assert box.run("check").status == 0


def test_no_committed_guard_to_compare_with(box):
    git(box.component, "rm", "-q", "--cached", "guard/hosted_guard.py")
    git(box.component, "commit", "-q", "-m", "gone")
    fails(box, "last commit")


def test_right_settings_have_no_fault():
    assert hook_faults(right()) == [] == simplekey_cli._missing_rules(right())


@pytest.mark.parametrize("rule", range(5))
def test_each_deny_rule_is_needed(rule):
    settings = right()
    removed = settings["permissions"]["deny"].pop(rule)
    assert simplekey_cli._missing_rules(settings) == [removed]


@pytest.mark.parametrize(
    "key, value",
    [
        ("onFailure", None),
        ("onFailure", "allow"),
        ("timeout", None),
        ("timeout", 9),
        ("timeout", 600),
        ("timeout", "10"),
        ("type", "prompt"),
        ("command", f"python3 {GUARD}"),
        ("command", "/usr/bin/python3 -I /old/home/.claude/hooks/hosted_guard.py"),
        ("async", True),
        ("if", "Bash(git *)"),
    ],
)
def test_each_field_of_the_hook_entry_counts(key, value):
    settings = right()
    handler = settings["hooks"]["PreToolUse"][0]["hooks"][0]
    handler.pop(key, None)
    if value is not None:
        handler[key] = value
    (fault,) = hook_faults(settings)
    assert f"differs in `{key}`" in fault


@pytest.mark.parametrize("matcher", [None, "Bash", "Bash|PowerShell|Monitor|Read|Grep|Glob"])
def test_the_matcher_counts(matcher):
    settings = right()
    settings["hooks"]["PreToolUse"][0]["matcher"] = matcher
    (fault,) = hook_faults(settings)
    assert "differs in `matcher`" in fault


def test_a_missing_doubled_or_misplaced_hook_entry():
    ours = expected_hooks(GUARD)
    first = ours["PreToolUse"][0]
    other = {"Stop": [{"matcher": "Bash", "hooks": [{"command": "true"}]}]}
    faults = hook_faults({"hooks": other})
    assert len(faults) == GROUPS and all("not registered" in f for f in faults)
    (fault,) = hook_faults({"hooks": ours | {"PreToolUse": [*ours["PreToolUse"], first]}})
    assert "one more entry" in fault
    *missing, extra = hook_faults({"hooks": {"PostToolUse": [first]}})
    assert len(missing) == GROUPS and all("not registered" in f for f in missing)
    assert "one more entry" in extra and "PostToolUse" in extra


@pytest.mark.parametrize("event", ["PreToolUse", "PreSkillShellCommand"])
@pytest.mark.parametrize("change", ["none", "matcher", "timeout", "onFailure", "gone", "extra"])
def test_with_three_groups_each_one_is_compared(monkeypatch, event, change):
    monkeypatch.setattr(
        simplekey_cli, "guard_settings_entries", lambda guard: {"hooks": three_groups(guard)}
    )
    settings = json.loads(json.dumps({"hooks": three_groups(GUARD)}))
    group = settings["hooks"][event][-1]
    if change == "gone":
        settings["hooks"][event].pop()
    elif change == "extra":
        settings["hooks"][event].append(group | {"matcher": "Glob"})
    elif change == "matcher":
        group["matcher"] = "Write"
    elif change != "none":
        del group["hooks"][0][change]
    faults = hook_faults(settings)
    assert len(faults) == (change != "none") and all(event in f for f in faults)


def test_a_hook_of_the_owner_beside_ours_is_no_fault(box):
    settings = box.read_settings()
    settings["hooks"]["PreToolUse"][0]["hooks"].insert(0, {"type": "command", "command": "true"})
    settings["hooks"]["Stop"] = [{"hooks": [{"type": "command", "command": "true"}]}]
    settings["permissions"]["deny"].insert(0, "Read(~/.ssh/**)")
    box.write_settings(settings)
    assert box.run("check").status == 0
    assert "already installed" in box.terminal("guard", answer=None).out


@pytest.mark.parametrize("content", [None, "{", "[]", '{"hooks": []}'])
def test_settings_that_are_missing_or_unreadable(box, content):
    box.settings.unlink()
    if content is not None:
        box.settings.write_text(content)
    fails(box, str(box.settings), count=1 + (GROUPS if content is None else 0))


# --- switched off -------------------------------------------------------------------------------

USER_FILES = ["home/.claude/settings.json", "home/.claude/settings.local.json"]
PROJECT_FILES = ["work/.claude/settings.json", "work/.claude/settings.local.json"]


class Place:
    """A home, and a git project with a folder inside it."""

    def __init__(self, root: pathlib.Path, monkeypatch):
        self.root, self.home, self.monkeypatch = root, root / "home", monkeypatch
        self.folder = root / "work" / "deep" / "er"
        for folder in (self.home / ".claude", self.folder, root / "work" / ".git"):
            folder.mkdir(parents=True)
        self.add(USER_FILES[0], OWNER_SETTINGS)

    def add(self, name: str, more: dict) -> None:
        file = self.root / name
        file.parent.mkdir(exist_ok=True)
        settings = json.loads(file.read_text()) if file.exists() else {}
        file.write_text(json.dumps(settings | more))

    def faults(self, cwd=None, **environ) -> list[str]:
        self.monkeypatch.chdir(cwd or self.folder)
        return simplekey_cli._switched_off(self.home, environ)


@pytest.fixture
def place(tmp_path, monkeypatch):
    return Place(tmp_path, monkeypatch)


@pytest.mark.parametrize("name", USER_FILES + PROJECT_FILES)
@pytest.mark.parametrize("value, wrong", [(True, 1), ("true", 1), (False, 0)])
def test_hooks_switched_off_in_a_user_or_project_file(place, name, value, wrong):
    place.add(name, {"disableAllHooks": value})
    faults = place.faults()
    assert len(faults) == wrong
    assert all("disableAllHooks" in f and str(place.root / name) in f for f in faults)
    # Outside the project only the user's files count.
    assert len(place.faults(cwd=place.root)) == (wrong if name in USER_FILES else 0)


def test_a_settings_file_of_the_folder_itself_counts_and_one_outside_the_project_does_not(place):
    place.add(".claude/settings.json", {"disableAllHooks": True})
    assert place.faults() == []
    place.add("work/deep/er/.claude/settings.json", {"disableAllHooks": True})
    (fault,) = place.faults()
    assert str(place.folder) in fault


@pytest.mark.parametrize("name", ["settings.local.json", "settings.json"])
def test_a_worktree_also_obeys_the_local_file_of_its_main_checkout(place, name):
    main, tree_ = place.root / "work", place.root / "elsewhere" / "tree"
    shutil.rmtree(main / ".git")
    git(main, "init", "-q")
    git(main, "commit", "-q", "--allow-empty", "-m", "x")
    git(main, "worktree", "add", "-q", str(tree_))
    (tree_ / "sub").mkdir()
    assert place.faults(cwd=tree_ / "sub") == []
    place.add(f"work/.claude/{name}", {"disableAllHooks": True})
    faults = place.faults(cwd=tree_ / "sub")
    assert len(faults) == (name == "settings.local.json")  # the other one is not shared
    assert all(str(main / ".claude" / name) in f for f in faults)


def test_a_worktree_of_a_repository_without_a_main_checkout(place):
    """A bare repository beside a settings folder that belongs to nobody's session."""
    main, tree_ = place.root / "work", place.root / "elsewhere" / "tree"
    git(place.root, "clone", "-q", "--bare", str(seed(place.root / "seed")), str(main / "lab.git"))
    git(main / "lab.git", "worktree", "add", "-q", str(tree_))
    place.add("work/.claude/settings.local.json", {"disableAllHooks": True})
    assert place.faults(cwd=tree_) == []


def seed(folder: pathlib.Path) -> pathlib.Path:
    folder.mkdir()
    git(folder, "init", "-q")
    git(folder, "commit", "-q", "--allow-empty", "-m", "x")
    return folder


def test_a_submodule_is_a_project_of_its_own(place):
    module = place.root / "work" / "module"
    module.mkdir()
    (module / ".git").write_text("gitdir: ../.git/modules/module\n")
    (place.root / "work" / ".git" / "modules" / "module").mkdir(parents=True)
    place.add(PROJECT_FILES[1], {"disableAllHooks": True})
    assert place.faults(cwd=module) == []


@pytest.mark.parametrize("name", ["CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SAFE_MODE"])
@pytest.mark.parametrize("value, wrong", [("1", 1), ("true", 1), ("0", 0), ("", 0)])
def test_a_mode_without_hooks_in_the_environment_or_a_settings_file(place, name, value, wrong):
    faults = place.faults(**{name: value})
    place.add(PROJECT_FILES[0], {"env": {name: value}})
    faults += place.faults()
    assert len(faults) == 2 * wrong and all(name in f for f in faults)


def test_restricted_mode_counts_in_the_environment_only(place):
    """Claude Code ignores this one in a settings file's `env` block."""
    name = "CLAUDE_CODE_RESTRICTED"
    (fault,) = place.faults(**{name: "1"})
    assert name in fault
    assert place.faults(**{name: "0"}) == []
    place.add(USER_FILES[0], {"env": {name: "1"}})
    assert place.faults() == []


@pytest.mark.parametrize("name", [USER_FILES[1], *PROJECT_FILES])
def test_another_settings_file_that_cannot_be_read_is_a_fault(place, name):
    place.add(name, {})
    (place.root / name).write_text("{")
    (fault,) = place.faults()
    assert str(place.root / name) in fault


def test_another_configuration_folder_would_leave_the_guard_out(place):
    (fault,) = place.faults(CLAUDE_CONFIG_DIR=str(place.root / "cfg"))
    assert "CLAUDE_CONFIG_DIR" in fault
    assert place.faults(CLAUDE_CONFIG_DIR=str(place.home / ".claude")) == []
    (place.root / "link").symlink_to(place.home / ".claude")
    assert place.faults(CLAUDE_CONFIG_DIR=str(place.root / "link")) == []


def test_a_folder_that_was_deleted_is_said_plainly(box):
    gone = box.root / "gone"
    script = box.root / "gone.sh"
    argv = " ".join(f"'{part}'" for part in box.argv(("check",)))
    script.write_text(f"mkdir '{gone}' && cd '{gone}' && rmdir '{gone}' && exec {argv}\n")
    box.argv = lambda args: ["/bin/sh", script]
    done = box.run("check")
    assert done.status == 1 and "was deleted" in done.out and "Traceback" not in done.out, done.out


# --- Claude Code itself ---------------------------------------------------------------------------


def judged(box) -> simplekey_cli.Report:
    """What `check` says about the `claude` of the box."""
    report = simplekey_cli.Report()
    simplekey_cli._check_claude(box.env, report, box.settings, box.settings.read_bytes())
    return report


@pytest.mark.parametrize(
    "shell, warned",
    [
        ('echo "2.1.332 (Claude Code)"', True),
        ('echo "2.2.0 (Claude Code)"', True),
        ('echo "3.0.0"', True),
        ('echo "note: something"; echo "2.1.358 (Claude Code)"', False),
        ('echo "1.1.1" >&2; echo "2.1.358 (Claude Code)"', False),
    ],
)
def test_versions_that_are_new_enough_with_a_warning_when_the_proof_ran_on_another(
    box, shell, warned
):
    box.version_says(shell)
    report = judged(box)
    assert report.faults == [] and len(report.warnings) == warned
    if warned:
        assert "tests/proof/broken_guard_proof.py" in report.warnings[0]
        assert "2.1.358" in report.warnings[0]


@pytest.mark.parametrize(
    "shell, says",
    [
        ('echo "2.1.331 (Claude Code)"', "2.1.331"),
        ('echo "2.0.999 (Claude Code)"', "2.0.999"),
        ('echo "1.9.400 (Claude Code)"', "1.9.400"),
        ('echo "Claude Code, version unknown"', "version unknown"),
        ('echo "2.1.332-beta.1 (Claude Code)"', "2.1.332-beta.1"),
        ('echo "2.1.358"; echo "2.1.100"', "2.1.100"),
        ("printf 'odd \\033[2J'", r"odd \x1b[2J"),
        (":", "version"),
        ('echo "2.1.358 (Claude Code)"; exit 1', "version"),
    ],
)
def test_versions_that_are_too_old_or_not_understood(box, shell, says):
    box.version_says(shell)
    (fault,) = judged(box).faults
    assert "2.1.332" in fault
    if "\x1b" not in fault:
        assert says in fault
    out = fails(box, says) if "033" in shell else ""
    assert "\x1b" not in out


@pytest.mark.parametrize("how", ["absent", "not-a-program"])
def test_claude_that_cannot_be_started(box, how):
    if how == "absent":
        box.claude.unlink()
    else:
        box.claude.write_bytes(b"\x7fELF nonsense")
    (fault,) = judged(box).faults
    assert "claude" in fault and "2.1.332" in fault


def test_the_given_path_and_environment_choose_claude_and_not_the_ones_of_the_process(
    box, monkeypatch
):
    decoy = box.root / "decoy"
    decoy.mkdir()
    (decoy / "claude").write_text("#!/bin/sh\necho 1.0.0\n")
    (decoy / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{decoy}:/usr/bin:/bin")
    monkeypatch.delenv("CHOSEN", raising=False)
    box.version_says('echo "$CHOSEN (Claude Code)"')
    box.env["CHOSEN"] = "2.1.358"
    assert judged(box).faults == []


def test_a_claude_that_hangs_ends_with_its_children(box):
    pid = box.root / "pid"
    box.version_says(f"sleep 100 & echo $! > {pid}; sleep 100")
    started = time.monotonic()
    (fault,) = judged(box).faults
    assert "version" in fault
    assert time.monotonic() - started < 40
    while pathlib.Path("/proc", pid.read_text().strip()).exists():  # killed, but not gone at once
        assert time.monotonic() - started < 40
        time.sleep(0.05)


def test_plugins_are_listed_with_their_state_and_without_control_characters(box):
    box.plugins_say(
        json.dumps(
            [
                {"id": "a@m", "enabled": True},
                {"id": "claude-code@builtin", "enabled": True},  # part of Claude Code
                {"id": "b\x1b[2J@m", "enabled": False},
            ]
        )
    )
    done = box.run("check")
    assert done.status == 0 and "plugins: a@m, b\\x1b[2J@m (off)." in done.out, done.out
    box.plugins_say('[{"id": "x@builtin", "enabled": true}]')
    assert "plugins: none" in judged(box).notes[-1]


@pytest.mark.parametrize("text", ["not json", '{"a": 1}', "[1]", '[{"name": "x"}]', '[{"id": 1}]'])
def test_a_plugin_list_that_cannot_be_read_is_said_and_never_taken_for_none(box, text):
    box.plugins_say(text)
    report = judged(box)
    assert report.faults == [] and "could not be listed" in report.notes[-1]
    assert "claude plugin list" in report.notes[-1]


# --- what Claude Code says about the settings -----------------------------------------------------


@pytest.mark.parametrize("value, wrong", [("thirty", True), (30, False)])
def test_settings_claude_code_would_ignore_are_a_fault(box, value, wrong):
    """One wrong value and it drops the whole file, hooks and rules included."""
    box.write_settings(box.read_settings() | {"cleanupPeriodDays": value})
    if not wrong:
        assert box.run("check").status == 0
        return
    before = tree(box.root)
    out = fails(box, f"{box.settings} › cleanupPeriodDays: Expected number", "Correct it")
    assert "/work/" not in out  # the planted mistake is not reported
    assert tree(box.root) == before


FRAME = 'echo "Claude Code doctor"; echo; echo "This machine"'


@pytest.mark.parametrize(
    "shell",
    [
        f"{DOCTOR}\nexit 1",
        ":",
        FRAME,  # does not find the planted mistake, so it proves nothing about the other file
        DOCTOR.replace("- $f", "- a settings file"),
        "exec sleep 100",
    ],
    ids=["failed", "silent", "no mistake", "names no file", "hangs"],
)
def test_a_doctor_that_fails_or_is_not_understood_is_a_fault(box, monkeypatch, shell):
    run = simplekey_cli._run
    monkeypatch.setattr(
        simplekey_cli, "_run", lambda argv, limit, *a, **k: run(argv, min(limit, 5), *a, **k)
    )
    box.doctor_says(shell)
    (fault,) = judged(box).faults
    assert fault == (
        f"It cannot be told whether Claude Code accepts {box.settings}. This is probably not your "
        "mistake: Claude Code may have changed. Ask an agent: `simple-key check` no longer "
        "understands `claude doctor`, please mend it. Until then no new key can be saved."
    )


OTHER_LOOKS = {
    "other heading": ('"Invalid settings"', '"Settings problems"'),
    "colon": ('"Invalid settings"', '"Invalid settings:"'),
    "other list": ('echo "- $f', 'echo "  * $f'),
    "short name": ('echo "- $f', 'echo "* $(echo "$f" | sed "s#^$HOME#~#")'),
    "no list": ('echo "- $f', 'echo "Mistake in $f'),
}


@pytest.mark.parametrize("look", OTHER_LOOKS)
@pytest.mark.parametrize("wrong", [False, True])
def test_a_doctor_that_only_looks_different_is_still_understood(box, look, wrong):
    replaced = DOCTOR.replace(*OTHER_LOOKS[look])
    assert replaced != DOCTOR
    box.doctor_says(replaced)
    if wrong:
        box.write_settings(box.read_settings() | {"cleanupPeriodDays": "thirty"})
    faults = judged(box).faults
    assert len(faults) == wrong
    for fault in faults:
        assert f"{box.settings} › cleanupPeriodDays: Expected number" in fault
        assert "cannot be told" not in fault


def test_a_value_of_an_env_entry_is_not_repeated_from_the_answer(box):
    box.write_settings(box.read_settings() | {"env": {"T": "tok-5f1c", "N": 918273, "E": ""}})
    line = 'echo "- $HOME/.claude/settings.json › env: tok-5f1c and 918273 are wrong"'
    box.doctor_says(DOCTOR.replace('echo "$bad"', f'{line}; echo "$bad"'))
    (fault,) = judged(box).faults
    assert f"{box.settings} › env: (not shown) and (not shown) are wrong" in fault


def test_any_other_mistake_in_the_list_counts_and_text_outside_it_does_not(box):
    box.doctor_says(
        DOCTOR.replace('echo "$bad"', 'echo "- /etc/managed.json › x: wrong"; echo "$bad"')
        + '\necho; echo "Other"; echo "- /not/a/setting"'
    )
    (fault,) = judged(box).faults
    assert "/etc/managed.json › x: wrong" in fault


@pytest.mark.skipif(shutil.which("claude") is None, reason="Claude Code is not installed")
def test_the_installed_claude_code_answers_as_the_stand_in_does(tmp_path):
    """The real program, in the temporary home `check` gives it: not signed in, it contacts
    nobody. When this fails after an update of Claude Code, `check` fails for the owner too."""
    environ = {"PATH": os.environ["PATH"]}
    path = tmp_path / "settings.json"

    def said(settings):
        text = json.dumps(settings).encode()
        return simplekey_cli._doctor_faults(shutil.which("claude"), environ, path, text)

    assert said(right()) == []
    (fault,) = said(right() | {"cleanupPeriodDays": "thirty"})
    assert f"{path} › cleanupPeriodDays: Expected number" in fault
    assert not path.exists()


# --- the test calls -----------------------------------------------------------------------------

REFUSAL = "print('Refused by the hosted-key guard: no', file=sys.stderr)"


# Committed and installed alike, so that only the test call can tell.
@pytest.mark.parametrize(
    "source",
    [
        "",  # lets everything through
        "import sys\nsys.exit(2)\n",
        f"import sys\n{REFUSAL}\n",
        f"import sys\n{REFUSAL}\nsys.exit(1)\n",
        f"import sys\n{REFUSAL}\nsys.exit(2)\n",  # refuses ordinary work too
        # tells the two reads apart, but the refusal lacks its words, or its exit status
        "import sys\nsys.exit(2 if 'llmgateway' in sys.stdin.read() else 0)\n",
        f"import sys\nif 'llmgateway' in sys.stdin.read():\n    {REFUSAL}\n    sys.exit(1)\n",
        "raise RuntimeError\n",
    ],
)
def test_a_guard_that_does_not_judge_rightly_fails_the_test_call(box, source):
    box.commit_guard(source.encode())
    box.guard.write_bytes(box.committed)
    fails(box, "test call", count=GROUPS)


def test_a_guard_that_hangs_fails_the_test_call(box):
    entries = THREE_GROUPS.replace('"timeout": 7', '"timeout": 1')
    box.entries_become(entries)
    hooks = json.loads(json.dumps(three_groups(box.guard)).replace('"timeout": 7', '"timeout": 1'))
    box.write_settings({"permissions": {"deny": ["Read(~/one)", "Edit(~/two)"]}, "hooks": hooks})
    box.commit_guard(b"import time\ntime.sleep(100)\n")
    box.guard.write_bytes(box.committed)
    fails(box, "test call", count=3)


@pytest.mark.parametrize(
    "blind", ["mcp__", "PreSkillShellCommand"], ids=["mcp group", "skill group"]
)
def test_every_group_gets_its_own_test_call(box, blind):
    """The guard lets one group's calls through and judges the others rightly."""
    box.entries_become(THREE_GROUPS)
    box.installed()
    assert box.run("check").status == 0
    hole = (
        "import io, sys\n_raw = sys.stdin.buffer.read()\n"
        f"if {blind!r}.encode() in _raw:\n    sys.exit(0)\n"
        "sys.stdin = io.TextIOWrapper(io.BytesIO(_raw))\n"
    )
    box.commit_guard(hole.encode() + box.committed)
    box.guard.write_bytes(box.committed)
    fails(box, "test call", "mcp__.*" if blind == "mcp__" else blind)


def test_a_group_without_a_known_test_call_is_a_fault_and_not_passed_over(box):
    box.entries_become(THREE_GROUPS.replace("mcp__.*", "Unheard"))
    done = box.terminal("guard")
    assert done.status == 1 and "no test call" in done.out and "Unheard" in done.out


def test_several_faults_are_all_reported(box):
    box.guard.unlink()
    settings = box.read_settings()
    settings["disableAllHooks"] = True
    settings["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"] = 1
    rule = settings["permissions"]["deny"].pop()
    box.write_settings(settings)
    box.version_says('echo "2.0.0 (Claude Code)"')
    out = fails(box, "not installed", "`timeout`", rule, "disableAllHooks", "2.0.0", count=5)
    assert out.count(REPAIR) == 3


def test_guard_reports_what_the_installation_cannot_mend(tmp_path):
    box = Box(tmp_path)
    box.version_says('echo "2.0.0 (Claude Code)"')
    done = box.terminal("guard")
    assert done.status == 1 and "2.0.0" in done.out, done.out[-3000:]
    assert box.guard.read_bytes() == box.committed


def test_a_home_with_a_space_in_its_name(tmp_path):
    box = Box(tmp_path / "with space").installed()
    assert "already installed" in box.terminal("guard", answer=None).out
    assert box.run("check").status == 0
