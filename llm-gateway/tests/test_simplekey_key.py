"""`simple-key key`, `key --remove` and `setup` (docs/plans/simple-hosted-key.md §3.1, §3.3). The
flows run here in a private home, with the terminal and the check of the guard replaced; the last
part runs the real commands in a real pseudo-terminal."""

import contextlib
import functools
import json
import os
import select
import shutil
import signal
import stat
import termios

import pytest
from simple_key_env import OWNER, chain, home, random_key, save_limits  # noqa: F401
from simplekey_harness import (
    CCG_FILES,
    CPG,
    Box,
    FakeBroker,
    Shell,
    expected_deny,
    expected_hooks,
    tree,
)

from llmgateway import simplekey, simplekey_cli

PREFIX = "simple-mode-test-key-"
KEY_PROMPT = "Paste the key"


class Desk:
    """The owner at the terminal: what is typed, and what was asked."""

    def __init__(self, home, monkeypatch, capsys):  # noqa: F811
        self.home, self.capsys = home, capsys
        home.chmod(0o755)
        self.cpg = home.parent / "cpg"
        for name in CCG_FILES:
            (self.cpg / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CPG / name, self.cpg / name)
        self.broker = FakeBroker(self.cpg)
        monkeypatch.setattr(simplekey_cli, "_CPG", self.cpg)
        owner_check = functools.partial(simplekey_cli.read_owner_file, anchor=home)
        monkeypatch.setattr(simplekey_cli, "read_owner_file", owner_check)
        self.folder = home / ".config" / "llmgateway" / "simple"
        self.key = self.folder / "simple-mode.key"
        self.guard = home / ".claude" / "hooks" / "hosted_guard.py"
        self.report = simplekey_cli.Report()
        self.typed: list[bytes | type[BaseException]] = []
        self.asked: list[str] = []
        self.hidden = False
        self.meanwhile = None  # done while a question waits
        self.hidden_at_the_check = None
        monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION", raising=False)
        for name, stand_in in {
            "require_terminal": lambda: None,
            "require_working_guard": lambda *_: None,
            "check_guard": self._check,
            "committed_guard": lambda: (b"the guard\n", "commit 1, branch b"),
            "_uncommitted": lambda committed: [],
            "_own_uncommitted": lambda: [],
            "_ccg_uncommitted": lambda read: [],
            "_hidden_input": self._hide,
            "_read_line": self._read_line,
        }.items():
            monkeypatch.setattr(simplekey_cli, name, stand_in)

    def _check(self, *_):
        self.hidden_at_the_check = self.hidden
        return self.report

    @contextlib.contextmanager
    def _hide(self):
        self.hidden = True
        try:
            yield
        finally:
            self.hidden = False

    def _read_line(self, prompt):
        self.asked.append(prompt)
        assert self.hidden is (KEY_PROMPT in prompt)
        if self.meanwhile:
            self.meanwhile()
        assert self.typed, f"a question was asked: {prompt}"
        if isinstance(answer := self.typed.pop(0), bytes):
            return answer
        raise answer

    def run(self, *args, typed=()) -> tuple[int, str]:
        self.typed, self.asked = list(typed), []
        status = simplekey_cli.main(args, environ=OWNER)
        assert self.typed == []
        shown = self.capsys.readouterr()
        return status, shown.out + shown.err

    def save(self, key: str, mode=0o600) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.key.write_text(key + "\n")
        self.key.chmod(mode)


@pytest.fixture
def desk(home, monkeypatch, capsys):  # noqa: F811
    return Desk(home, monkeypatch, capsys)


@contextlib.contextmanager
def umask(value):
    before = os.umask(value)
    try:
        yield
    finally:
        os.umask(before)


def mode(path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


# --- key ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mask", [0o000, 0o022, 0o077, 0o277, 0o777], ids=oct)
def test_the_key_is_saved_private_whatever_the_umask(desk, mask):
    key = random_key()
    with umask(mask):
        status, out = desk.run("key", typed=[f"  {key} \n".encode()])
    assert status == 0, out
    assert simplekey.read_key(environ=OWNER) == key
    assert mode(desk.key) == 0o600
    for folder in (desk.folder, desk.folder.parent, desk.folder.parent.parent):
        assert mode(folder) == 0o700
    assert os.listdir(desk.folder) == ["simple-mode.key"]
    assert key not in out and "saved" in out


CONFIRM = "model-bench/run.sh confirm-content"
HOSTED_RUN = "model-bench/run.sh run --pack <id> --hosted-model claude-haiku-5-5"


@pytest.mark.parametrize("command", ["key", "setup"])
@pytest.mark.parametrize("confirmed", [False, True])
def test_with_a_real_key_the_end_names_the_step_that_comes_next(desk, command, confirmed):
    """Plan §5, steps 5 and 6: a hosted run is refused until the packs are confirmed."""
    desk.run("setup", typed=[b"y\n"])
    if command == "setup":
        desk.save(random_key())
    if confirmed:
        (desk.folder / "confirmed.json").write_text("{}")
    status, out = desk.run(command, typed=[random_key().encode()] if command == "key" else [])
    last = out.strip().splitlines()[-1]
    assert status == 0 and "nothing left" not in out
    assert (CONFIRM in last) is not confirmed and (HOSTED_RUN in last) is confirmed


def test_the_file_is_never_open_to_others_not_even_for_a_moment(desk, monkeypatch):
    """Looked at when the content is there and nothing has been tightened yet."""
    seen = []
    sync = os.fsync

    def look(handle):
        seen.extend(mode(path) for path in desk.folder.iterdir())
        sync(handle)

    monkeypatch.setattr(os, "fsync", look)
    with umask(0):
        assert desk.run("key", typed=[random_key().encode()])[0] == 0
    assert seen and set(seen) == {0o600}


def test_a_folder_open_to_others_is_closed(desk):
    desk.folder.mkdir(parents=True)
    desk.folder.chmod(0o755)
    assert desk.run("key", typed=[random_key().encode()])[0] == 0
    assert mode(desk.folder) == 0o700


@pytest.mark.parametrize(
    "typed, says",
    [
        (b"", "Nothing was entered"),
        (PREFIX.encode() + b"KEY\n", "test key"),
        (b"KEY second\n", "not one key"),
        (b"KEY\x1b[A\n", "not one key"),
        ("KEYé\n".encode(), "not one key"),
        (b"KEY\xff\n", "not one key"),
        (b"KEY" + b"a" * 4055, "not one key"),  # the terminal cut the rest off
    ],
    ids=["end", "test key", "two", "escape", "accent", "no text", "long"],
)
def test_what_is_no_key_is_refused_without_repeating_it(desk, typed, says):
    desk.save("old-" + random_key())
    before = tree(desk.home)
    key = random_key()
    status, out = desk.run("key", typed=[typed.replace(b"KEY", key.encode())])
    assert status == 1 and says in out and "What was saved before is unchanged" in out
    assert key not in out and key[:20] not in out
    assert tree(desk.home) == before


def test_an_empty_line_asks_again_and_the_end_of_the_input_stops(desk):
    """A paste that comes after it would otherwise go to the owner's shell and its history."""
    key = random_key()
    status, out = desk.run("key", typed=[b"\n", b" \t\n", key.encode() + b"\n"])
    assert status == 0 and desk.key.read_text() == key + "\n"
    assert "Nothing was entered" not in desk.asked[0]
    assert all("Nothing was entered" in ask and "Ctrl-C" in ask for ask in desk.asked[1:])
    before = tree(desk.home)
    status, out = desk.run("key", typed=[b"\n", b""])
    assert status == 1 and "What was saved before is unchanged" in out
    assert tree(desk.home) == before


def test_the_input_is_hidden_before_the_check_which_takes_seconds(desk):
    assert desk.run("key", typed=[random_key().encode()])[0] == 0
    assert desk.hidden_at_the_check is True


def test_no_key_is_asked_for_when_the_check_fails(desk):
    desk.report.faults.append("a planted fault")
    status, out = desk.run("key")  # a question would fail: nothing is typed
    assert status == 1 and desk.asked == [] and not desk.key.exists()
    assert "a planted fault" in out and "No key was asked for" in out


def test_a_warning_of_the_check_does_not_stop_it(desk):
    desk.report.warnings.append("a planted warning")
    status, out = desk.run("key", typed=[random_key().encode()])
    assert status == 0 and "a planted warning" in out and desk.key.exists()


@pytest.mark.parametrize(
    "old, real",
    [(None, False), (PREFIX + "abc", False), ("REAL", True)],
    ids=["none", "test key", "older key"],
)
def test_it_replaces_what_was_saved_and_names_a_real_key_that_still_works(desk, old, real):
    if old:
        old = old.replace("REAL", random_key())
        desk.save(old, mode=0o644)
    key = random_key()
    status, out = desk.run("key", typed=[key.encode() + b"\n"])
    assert status == 0 and simplekey.read_key(environ=OWNER) == key
    assert ("still works at Anthropic" in out) is real
    assert not old or old not in out


def test_a_link_is_replaced_and_its_target_left_alone(desk):
    desk.folder.mkdir(parents=True)
    target = desk.home / "elsewhere"
    target.write_text("theirs")
    desk.key.symlink_to(target)
    key = random_key()
    assert desk.run("key", typed=[key.encode()])[0] == 0
    assert simplekey.read_key(environ=OWNER) == key and target.read_text() == "theirs"


@pytest.mark.parametrize("command", ["key", "setup"])
def test_nothing_is_saved_inside_a_git_work_tree(desk, command):
    (desk.home / ".config" / ".git").mkdir(parents=True)
    status, out = desk.run(command)
    assert status == 1 and "git" in out and desk.asked == [] and not desk.folder.exists()


@pytest.mark.parametrize("failing", ["replace", "fsync", "makedirs"])
def test_a_failed_save_names_no_key_and_leaves_the_old_one(desk, monkeypatch, failing):
    old, key = "old-" + random_key(), random_key()
    desk.save(old)
    before = tree(desk.home)[str(desk.key)]
    errors = []

    def fail(*_, **__):
        raise OSError(28, "No space left on device")

    save = simplekey_cli._save_key

    def watched(*args):
        try:
            save(*args)
        except simplekey_cli.SimpleKeyError as exc:
            errors.append(chain(exc))
            raise

    with monkeypatch.context() as patch:
        patch.setattr(os, failing, fail)
        patch.setattr(simplekey_cli, "_save_key", watched)
        status, out = desk.run("key", typed=[key.encode()])
    assert status == 1 and "could not be saved" in out and "No space left" in out
    assert errors and key not in out + errors[0]
    assert tree(desk.home)[str(desk.key)] == before
    assert os.listdir(desk.folder) == ["simple-mode.key"]


def test_ctrl_c_at_the_prompt_saves_nothing(desk):
    status, out = desk.run("key", typed=[KeyboardInterrupt])
    assert status == 130 and "stopped" in out and not desk.key.exists()


# --- key --remove ---------------------------------------------------------------------------------


@pytest.mark.parametrize("real", [True, False])
def test_remove_takes_the_key_and_says_that_it_still_works_there(desk, real):
    key = random_key() if real else PREFIX + "abc"
    desk.save(key)
    status, out = desk.run("key", "--remove")
    assert status == 0 and not desk.key.exists() and key not in out and "removed" in out
    assert ("still works at Anthropic until you revoke it there" in out) is real
    status, out = desk.run("key", "--remove")
    assert status == 0 and "No key is saved" in out


def test_what_a_killed_save_left_goes_too(desk):
    left = desk.folder / ".simple-mode.key.x1y2.tmp"
    desk.save(PREFIX + "abc")
    (desk.folder / "confirmed.json").write_text("{}")
    left.write_text(random_key())
    status, out = desk.run("key", "--remove")
    assert status == 0 and os.listdir(desk.folder) == ["confirmed.json"]
    assert "still works at Anthropic" in out  # it may be a real key

    left.write_text(random_key())
    assert desk.run("key", typed=[random_key().encode()])[0] == 0
    assert sorted(os.listdir(desk.folder)) == ["confirmed.json", "simple-mode.key"]


def test_a_key_left_by_a_killed_save_is_not_called_the_key_saved_before(desk):
    """It may be the very key that is entered again now, which must not be revoked."""
    desk.save(PREFIX + "abc")
    key = random_key()
    (desk.folder / ".simple-mode.key.x1y2.tmp").write_text(key)
    status, out = desk.run("key", typed=[key.encode()])
    assert status == 0 and "revoke" not in out


def test_remove_that_fails_says_so(desk):
    desk.key.mkdir(parents=True)
    status, out = desk.run("key", "--remove")
    assert status == 1 and "could not be removed" in out


# --- setup ----------------------------------------------------------------------------------------


def test_setup_asks_once_and_does_everything_that_is_missing(desk):
    status, out = desk.run("setup", typed=[b"y\n"])
    assert status == 0 and len(desk.asked) == 1, out
    assert desk.guard.read_bytes() == b"the guard\n"
    settings = simplekey_cli._read_settings(desk.home / ".claude/settings.json")[1]
    assert settings["permissions"]["deny"] == expected_deny()
    assert settings["hooks"] == expected_hooks(desk.guard)
    key = simplekey.read_key(environ=OWNER)
    assert key.startswith(PREFIX) and len(key) > len(PREFIX) + 20 and key not in out
    assert mode(desk.key) == 0o600
    summary = out[out.index("In short") : out.index("Backup") if "Backup" in out else None]
    assert "test key" in summary and "guard --remove" in summary

    end = out[out.index("What you do next") :]
    new, own = end.index("new Claude Code session"), end.index("simple-key key")
    assert new < own and "proof" in end[new:own]
    assert "little credit" in end and "top-up" in end


def test_setup_twice_changes_and_asks_nothing_and_says_so(desk):
    desk.run("setup", typed=[b"y\n"])
    before = tree(desk.home)
    status, out = desk.run("setup")
    assert status == 0 and desk.asked == [] and tree(desk.home) == before
    assert "already set up; nothing was changed" in out and "What you do next" in out


@pytest.mark.parametrize("installed", [True, False])
def test_setup_never_touches_a_real_key(desk, installed):
    if installed:
        desk.run("setup", typed=[b"y\n"])
    key = random_key()
    desk.save(key)
    before = tree(desk.home)[str(desk.key)]
    status, out = desk.run("setup", typed=[] if installed else [b"y\n"])
    assert status == 0 and tree(desk.home)[str(desk.key)] == before
    assert "test key" not in out and key not in out
    assert "What you do next" not in out


def test_a_key_saved_while_setup_waits_is_not_overwritten(desk):
    key = random_key()
    desk.meanwhile = lambda: desk.save(key)
    status, out = desk.run("setup", typed=[b"y\n"])
    assert status == 1 and simplekey.read_key(environ=OWNER) == key
    assert "changed" in out and "again" in out and key not in out


@pytest.mark.parametrize("left", ["removed", "empty"])
def test_setup_makes_a_new_test_key_when_only_that_is_missing(desk, left):
    desk.run("setup", typed=[b"y\n"])
    first = simplekey.read_key(environ=OWNER)
    if left == "removed":
        desk.run("key", "--remove")
    else:
        desk.save("")
    status, out = desk.run("setup", typed=[b"y\n"])
    second = simplekey.read_key(environ=OWNER)
    assert status == 0 and second.startswith(PREFIX) and second != first
    assert "guard program" not in out and "full text" not in out


def test_setup_names_uncommitted_code_before_the_question(desk, monkeypatch):
    monkeypatch.setattr(simplekey_cli, "_uncommitted", lambda committed: ["a planted warning"])
    out = desk.run("setup", typed=[b"n\n"])[1]
    assert "WARNING a planted warning" in out[out.index("In short") :]


def test_setup_declined_changes_nothing(desk):
    before = tree(desk.home)
    status, out = desk.run("setup", typed=[b"n\n"])
    assert status == 1 and tree(desk.home) == before and "What you do next" not in out


def test_setup_saves_no_test_key_when_the_check_fails(desk):
    desk.report.faults.append("a planted fault")
    status, out = desk.run("setup", typed=[b"y\n"])
    assert status == 1 and "a planted fault" in out and not desk.key.exists()
    assert "What you do next" not in out and "setup` again" in out


def test_setup_installs_no_guard_that_does_not_work(desk, monkeypatch):
    def refuse(*_):
        raise simplekey_cli.SimpleKeyError("planted refusal")

    monkeypatch.setattr(simplekey_cli, "require_working_guard", refuse)
    status, out = desk.run("setup")
    assert status == 1 and "planted refusal" in out and not desk.guard.exists()


def test_setup_leaves_a_key_file_it_cannot_use_and_says_what_to_do(desk):
    key = random_key()
    desk.save(key, mode=0o644)
    before = tree(desk.home)[str(desk.key)]
    status, out = desk.run("setup", typed=[b"y\n"])
    assert status == 1 and tree(desk.home)[str(desk.key)] == before
    assert "chmod 600" in out and "simple-key key" in out and key not in out
    assert desk.guard.exists()  # it matters most now
    assert "test key" not in out


# --- limit -------------------------------------------------------------------------------------

BOTH = "llm-gateway/bin/simple-key limit --run <US$> --month <US$>"


def limits_file(desk):
    return desk.folder / "limits.json"


def stored(desk) -> dict:
    return json.loads(limits_file(desk).read_text())


def test_limit_writes_both_amounts_in_a_private_file(desk):
    status, out = desk.run("limit", "--run", "0.5", "--month", "12")
    assert status == 0, out
    assert stored(desk) == {"run_nanousd": 500_000_000, "month_nanousd": 12 * 10**9}
    assert mode(limits_file(desk)) == 0o600 and mode(desk.folder) == 0o700
    assert simplekey.read_limits() == simplekey.Limits(500_000_000, 12 * 10**9)
    assert "US$0.5" in out and "US$12" in out


@pytest.mark.parametrize(
    "option, wanted", [("--run", (3 * 10**9, 2000)), ("--month", (1000, 3 * 10**9))]
)
def test_limit_keeps_the_amount_not_given(desk, option, wanted):
    save_limits(desk.home, run=1000, month=2000)
    assert desk.run("limit", option, "3")[0] == 0
    assert stored(desk) == {"run_nanousd": wanted[0], "month_nanousd": wanted[1]}


@pytest.mark.parametrize(
    "content",
    [None, "{}", '{"run_nanousd": 5}', "not JSON", '{"run_nanousd": -1, "month_nanousd": 5}'],
)
def test_limit_with_one_amount_and_none_to_take_writes_nothing(desk, content):
    if content is not None:
        save_limits(desk.home).write_text(content)
    before = tree(desk.home)
    status, out = desk.run("limit", "--run", "3")
    assert status == 1 and tree(desk.home) == before, out
    assert BOTH in out and "nothing was written" in out


@pytest.mark.parametrize("content, kept", [("not JSON", 0o600), ("{}", 0o644)])
def test_limit_with_both_amounts_replaces_a_file_it_cannot_use(desk, content, kept):
    path = save_limits(desk.home, mode=kept)
    path.write_text(content)
    status, out = desk.run("limit", "--run", "1", "--month", "0")
    assert status == 0, out
    assert stored(desk) == {"run_nanousd": 10**9, "month_nanousd": 0} and mode(path) == 0o600


def test_limit_writes_nothing_inside_a_git_tree(desk):
    (desk.home / ".git").mkdir()
    before = tree(desk.home)
    status, out = desk.run("limit", "--run", "1", "--month", "2")
    assert status == 1 and tree(desk.home) == before and "git work tree" in out


def test_limit_says_when_the_file_cannot_be_written(desk):
    limits_file(desk).mkdir(parents=True)
    status, out = desk.run("limit", "--run", "1", "--month", "2")
    assert status == 1 and "could not be saved" in out


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "-0.5", "true", "1e3", "", "secret-key"])
@pytest.mark.parametrize("option", ["--run", "--month"])
def test_limit_refuses_a_value_that_is_no_amount(desk, option, value):
    save_limits(desk.home, run=1000, month=2000)
    before = tree(desk.home)
    other = "--month" if option == "--run" else "--run"
    status, out = desk.run("limit", f"{option}={value}", other, "1")
    assert status == 1 and tree(desk.home) == before, out
    assert option in out and "nothing was written" in out and "secret" not in out


def test_limit_without_an_option_shows_what_is_set_and_writes_nothing(desk):
    status, out = desk.run("limit")
    assert status == 0 and "not set" in out and BOTH in out and tree(desk.home) == {}
    save_limits(desk.home, run=250_000_000, month=7 * 10**9)
    before = tree(desk.home)
    status, out = desk.run("limit")
    assert status == 0 and tree(desk.home) == before
    assert "US$0.25" in out and "US$7" in out and "not set" not in out
    limits_file(desk).write_text('{"month_nanousd": 0}')
    out = desk.run("limit")[1]
    assert "not set" in out and "US$0" in out and BOTH in out
    limits_file(desk).write_text("not JSON")
    status, out = desk.run("limit")
    assert status == 1 and str(limits_file(desk)) in out


@pytest.mark.parametrize("content", [None, "{}", '{"month_nanousd": 5}'])
def test_setup_prints_the_limit_command_while_the_limits_are_not_set(desk, content):
    if content is not None:
        save_limits(desk.home).write_text(content)
    for typed in ([b"y\n"], []):  # the first time, and with nothing left to do
        status, out = desk.run("setup", typed=typed)
        assert status == 0 and BOTH in out, out


def test_setup_names_the_limits_file_it_cannot_read_and_the_limit_command(desk):
    save_limits(desk.home).write_text("not JSON")
    status, out = desk.run("setup", typed=[b"y\n"])
    assert status == 0 and str(limits_file(desk)) in out and BOTH in out, out


def test_setup_says_nothing_of_the_limits_once_they_are_set_and_writes_none(desk):
    out = desk.run("setup", typed=[b"y\n"])[1]
    assert not limits_file(desk).exists() and BOTH in out
    save_limits(desk.home)
    before = tree(desk.home)
    status, out = desk.run("setup")
    assert status == 0 and "simple-key limit" not in out and tree(desk.home) == before


# --- the real commands ----------------------------------------------------------------------------


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def holding(root, text: str) -> list:
    """The files below that hold the text, or have it in their name."""
    return [
        path
        for path in root.rglob("*")
        if text in path.name or path.is_file() and text.encode() in path.read_bytes()
    ]


def test_the_whole_way_of_the_owner(box):
    """Setup, the real key, setup again, and the removal; the key is only ever in its own file."""
    key = random_key()
    done = box.terminal("setup")
    assert done.status == 0, done.out[-3000:]
    assert box.key.read_text().startswith(PREFIX) and "What you do next" in done.out
    before = tree(box.home)
    assert box.terminal("setup", answer=None).status == 0
    assert tree(box.home) == before

    echo = []

    def look():
        echo.append(termios.tcgetattr(box.terminal_side)[3] & termios.ECHO)

    said = box.terminal("key", answer=f"{key}\n", prompt=KEY_PROMPT, at_prompt=look)
    assert said.status == 0, said.out
    assert echo == [0] and box.key.read_text() == key + "\n" and mode(box.key) == 0o600
    again = box.terminal("setup", answer=None)
    assert again.status == 0 and box.key.read_text() == key + "\n"

    failed = box.terminal("key", answer=f"{key} x\n", prompt=KEY_PROMPT)
    assert failed.status == 1 and "not one key" in failed.out
    assert holding(box.root, key) == [box.key]
    (box.home / "planted").write_text(f"x {key} y")
    assert len(holding(box.root, key)) == 2  # the search finds a copy

    gone = box.terminal("key", "--remove", answer=None)
    assert gone.status == 0 and not box.key.exists()
    assert key not in done.out + said.out + again.out + failed.out + gone.out


def test_what_is_pasted_after_the_key_reaches_nobody_and_the_terminal_shows_text_again(box):
    """The rest of a paste of several lines would otherwise be run by the owner's shell."""
    box.planted()
    key, rest = random_key(), random_key()
    script = box.root / "shell.sh"
    argv = " ".join(f"'{part}'" for part in box.argv(("key",)))
    script.write_text(f'{argv}\nstty -a\nread -t 1 left\necho "left=<$left>"\n')
    box.argv = lambda args: ["/bin/bash", script]
    done = box.terminal("key", answer=f"{key}\n{rest}\n", prompt=KEY_PROMPT)
    assert box.key.read_text() == key + "\n", done.out
    assert "left=<>" in done.out and "echo" in done.out.split() and rest not in done.out


def test_the_commands_refuse_an_agent_a_missing_terminal_and_a_failing_check(box):
    key = random_key()
    box.planted()
    before = tree(box.home)
    limit = ("limit", "--run", "1", "--month", "2")
    for args in (("key",), ("key", "--remove"), ("setup",), limit, ("limit",)):
        agent = box.terminal(*args, answer=None, env={"CLAUDE_CODE_CHILD_SESSION": "1"})
        assert agent.status == 1 and "agent" in agent.out, agent.out
        piped = box.run(*args, stdin=f"{key}\n")
        assert piped.status == 1 and "terminal" in piped.out and key not in piped.out
    box.version_says("echo 1.0.0")
    done = box.terminal("key", answer=None, prompt=KEY_PROMPT)
    assert done.status == 1 and "FAULT" in done.out and "No key was asked for" in done.out
    assert tree(box.home) == before


def test_a_script_of_an_agent_that_calls_the_functions_is_refused_too(desk, monkeypatch):
    desk.save(random_key())
    path = desk.home / "file"
    calls = {
        "remove_key": lambda: simplekey_cli.remove_key(),
        "set_limits": lambda: simplekey_cli.set_limits("1", "2"),
        "_save_key": lambda: simplekey_cli._save_key(b"new", simplekey_cli._content(desk.key)),
        "confirm_and_apply": lambda: simplekey_cli.confirm_and_apply(
            [simplekey_cli.Change(path, None, b"new")], [], "?"
        ),
        "setup": lambda: simplekey_cli.setup({}, []),
        "save_key": lambda: simplekey_cli.save_key({}, []),
        "install_guard": lambda: simplekey_cli.install_guard({}, []),
    }
    before = tree(desk.home)
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    for call in calls.values():
        desk.typed = [b"y\n"]
        with pytest.raises(simplekey.AgentSessionRefused):
            call()
    assert tree(desk.home) == before
    monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION")
    desk.typed = [b"y\n"]
    calls["confirm_and_apply"]()
    assert path.read_bytes() == b"new"
    calls["_save_key"]()
    assert desk.key.read_bytes() == b"new\n"
    calls["remove_key"]()
    assert not desk.key.exists()


@pytest.mark.parametrize("args", [("key", "KEY"), ("KEY",), ("key", "--key=KEY"), ("setup", "KEY")])
def test_a_key_on_the_command_line_is_refused_and_not_repeated(desk, capsys, args):
    key = random_key()
    with pytest.raises(SystemExit) as end:
        simplekey_cli.main([arg.replace("KEY", key) for arg in args], environ=OWNER)
    shown = capsys.readouterr()
    assert end.value.code == 2 and key not in shown.out + shown.err
    assert "usage" in shown.err and "history" in shown.err and not desk.key.exists()


# --- hiding ---------------------------------------------------------------------------------------


@pytest.fixture
def slave():
    """A pseudo-terminal as this process's input."""
    master, side = os.openpty()
    saved = os.dup(0)
    os.dup2(side, 0)
    yield master
    os.dup2(saved, 0)
    for handle in (master, side, saved):
        os.close(handle)


def echoes() -> bool:
    return bool(termios.tcgetattr(0)[3] & termios.ECHO)


HANDLED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGTSTP,
           signal.SIGCONT)  # fmt: skip


@pytest.mark.parametrize("error", [None, KeyboardInterrupt, RuntimeError])
def test_the_input_is_hidden_and_everything_is_as_before_afterwards(slave, error):
    before = termios.tcgetattr(0), [signal.getsignal(number) for number in HANDLED]
    with pytest.raises(error) if error else contextlib.nullcontext():
        with simplekey_cli._hidden_input():
            assert not echoes()
            if error:
                raise error
    assert (termios.tcgetattr(0), [signal.getsignal(n) for n in HANDLED]) == before and echoes()


def test_a_signal_that_was_ignored_stays_ignored(slave):
    """As under `nohup`; it does not end the command, so nothing has to be put right."""
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with simplekey_cli._hidden_input():
            os.kill(os.getpid(), signal.SIGHUP)
    except KeyboardInterrupt:
        pytest.fail("it was not ignored")
    finally:
        signal.signal(signal.SIGHUP, before)


def test_what_was_typed_before_the_input_was_hidden_is_thrown_away(slave):
    os.write(slave, b"typed too early\n")
    assert select.select([0], [], [], 5)[0]  # it has arrived
    with simplekey_cli._hidden_input():
        os.write(slave, b"typed in time\n")
        assert simplekey_cli._read_line("? ") == b"typed in time\n"


def test_a_second_signal_while_the_terminal_is_put_right_does_not_stop_that(slave, monkeypatch):
    """Ctrl-C pressed twice."""
    set_modes, calls = termios.tcsetattr, []

    def interrupted(*args):
        calls.append(args)
        if len(calls) > 1:  # not when it is hidden first
            signal.raise_signal(signal.SIGINT)
        set_modes(*args)
        if len(calls) > 1:
            signal.raise_signal(signal.SIGCONT)

    monkeypatch.setattr(simplekey_cli.termios, "tcsetattr", interrupted)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # it may be ignored here
    try:
        with pytest.raises(KeyboardInterrupt), simplekey_cli._hidden_input():
            signal.raise_signal(signal.SIGINT)
        assert echoes() and len(calls) == 2
        calls.clear()
        with pytest.raises(KeyboardInterrupt), simplekey_cli._hidden_input():
            pass  # a Ctrl-C after the key was read is not lost
        assert echoes()
    finally:
        signal.signal(signal.SIGINT, before)


def test_a_terminal_that_no_longer_hides_after_a_stop_ends_the_command(slave, monkeypatch):
    with pytest.raises(KeyboardInterrupt), simplekey_cli._hidden_input():
        set_modes = termios.tcsetattr
        shown = termios.tcgetattr(0)
        shown[3] |= termios.ECHO
        set_modes(0, termios.TCSANOW, shown)
        monkeypatch.setattr(simplekey_cli.termios, "tcsetattr", lambda *_: None)
        signal.raise_signal(signal.SIGCONT)


@pytest.mark.parametrize("how", ["refuses", "ignores", "no terminal"])
def test_a_terminal_that_cannot_hide_input_is_refused(slave, monkeypatch, how):
    if how == "no terminal":
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    else:

        def set_modes(*_):
            if how == "refuses":
                raise termios.error(25, "Inappropriate ioctl for device")

        monkeypatch.setattr(simplekey_cli.termios, "tcsetattr", set_modes)
    entered = False
    with pytest.raises(simplekey_cli.SimpleKeyError, match="cannot hide"):
        with simplekey_cli._hidden_input():
            entered = True
    assert not entered


# --- in the owner's shell, with job control -------------------------------------------------------

SHELLS = pytest.mark.parametrize("shell_name", ["bash", "dash"])


@pytest.fixture
def shell(box, shell_name):
    with Shell(box.planted(), shell_name) as shell:
        yield shell


def pause_the_check(box):
    """The check waits until the returned function is called."""
    go = box.root / "go"
    box.version_says(f'while [ ! -e {go} ]; do sleep 0.05; done; echo "2.1.358 (Claude Code)"')
    return go.touch


def ends_well(shell, *secrets) -> None:
    """The shell got nothing of what was typed, its terminal shows text, and no secret was ever on
    the screen or in the history."""
    said = shell.run("stty -a")
    assert " echo " in said and "not found" not in said, said
    out = shell.everything()
    for secret in secrets:
        assert secret not in out and secret[-12:] not in out, out
    assert "Traceback" not in out


@SHELLS
def test_a_key_pasted_while_the_check_still_runs_is_saved_and_never_shown(box, shell):
    key, rest = random_key(), random_key()
    go_on = pause_the_check(box)
    shell.type("simple-key key\n")
    shell.until("wait for the question")
    shell.type(f"{key}\n{rest}\n")
    shell.look(0.3)
    go_on()
    shell.until("The key is saved")
    assert box.key.read_text() == key + "\n"
    ends_well(shell, key, rest)


@SHELLS
def test_a_key_pasted_too_early_for_a_check_that_fails_reaches_nobody(box, shell):
    key = random_key()
    box.guard.unlink()
    go_on = pause_the_check(box)
    shell.type("simple-key key\n")
    shell.until("wait for the question")
    shell.type(f"{key}\n{key}")
    shell.look(0.3)
    go_on()
    shell.until("No key was asked for")
    assert not box.key.exists()
    ends_well(shell, key)


@SHELLS
@pytest.mark.parametrize("moment", ["at the question", "during the check"])
@pytest.mark.parametrize("way", [["fg"], ["bg", "fg"]], ids="-".join)
def test_stopped_and_resumed_it_hides_the_key_again(box, shell, moment, way):
    key, before = random_key(), random_key()
    go_on = pause_the_check(box)
    shell.type("simple-key key\n")
    shell.until("wait for the question")
    if moment == "at the question":
        go_on()
        shell.until(KEY_PROMPT)
    shell.type(before)
    shell.look(0.2)
    job = shell.job()
    shell.type("\x1a")
    shell.until("READY> ")
    assert " echo " in shell.run("stty -a")  # the shell can be used meanwhile
    for command in way:
        shell.type(f"{command}\n")
        if command == "bg":
            shell.look(0.5)
            assert shell.job() != job
    shell.hidden(True)
    shell.look(0.2)
    assert shell.job() == job
    go_on()
    if moment == "during the check":
        shell.until(KEY_PROMPT)
    shell.type(f"{key}\n")
    shell.until("The key is saved")
    assert box.key.read_text() == key + "\n"
    ends_well(shell, key, before)


def test_a_stop_that_cannot_be_caught_hides_the_key_again_too(box):
    """bash then shows typed text; the command learns of it only as it goes on."""
    key = random_key()
    with Shell(box.planted(), "bash") as shell:
        shell.type("simple-key key\n")
        shell.until(KEY_PROMPT)
        shell.signal_job(signal.SIGSTOP)
        shell.until("READY> ")
        shell.type("fg\n")
        shell.until("simple-key key\r\n")
        shell.hidden(True)
        shell.look(0.2)
        assert not termios.tcgetattr(shell.terminal)[3] & termios.ECHO
        shell.type(f"{key}\n")
        shell.until("The key is saved")
        ends_well(shell, key)


@pytest.mark.parametrize("shell_name", ["bash"])  # dash's `kill` ends no stopped program
def test_a_stopped_command_can_be_ended_from_the_shell(box, shell):
    shell.type("simple-key key\n")
    shell.until(KEY_PROMPT)
    job = shell.job()
    assert job > 1
    shell.type("\x1a")
    shell.until("READY> ")
    shell.type("kill %1\n")
    shell.look(1)
    with pytest.raises(ProcessLookupError):
        os.killpg(job, 0)
    ends_well(shell)


@pytest.mark.parametrize(
    "shell_name, number, moment",
    [
        *(("bash", number, "at the question") for number in (signal.SIGTERM, signal.SIGHUP)),
        *(("dash", number, moment) for number in (signal.SIGTERM, "Ctrl-C")
          for moment in ("at the question", "during the check")),
        *(("dash", number, "at the question") for number in (signal.SIGHUP, signal.SIGQUIT)),
    ],
)  # fmt: skip
def test_ended_with_text_waiting_it_throws_the_text_away(box, shell, moment, number):
    key = random_key()
    go_on = pause_the_check(box)
    shell.type("simple-key key\n")
    shell.until("wait for the question")
    if moment == "at the question":
        go_on()
        shell.until(KEY_PROMPT)
    shell.type(key)
    shell.look(0.3)
    if number == "Ctrl-C":
        shell.type("\x03")
    else:
        shell.signal_job(number)
    shell.until("stopped. You can run the same command again")
    assert not box.key.exists()
    ends_well(shell, key)


@SHELLS
def test_enter_first_and_the_key_a_little_later(box, shell):
    key = random_key()
    shell.type("simple-key key\n")
    shell.until(KEY_PROMPT)
    shell.type("\n")
    shell.until("Nothing was entered")
    shell.look(0.5)
    shell.type(f"{key}\n")
    shell.until("The key is saved")
    assert box.key.read_text() == key + "\n"
    ends_well(shell, key)


@pytest.mark.parametrize("shell_name", ["dash"])
def test_a_crash_leaves_no_terminal_that_hides_and_no_text_for_the_shell(box, shell):
    key = random_key()
    source = box.component / "src" / "llmgateway" / "simplekey_cli.py"
    source.write_text(
        source.read_text() + "\n\n_read_before = _read_line\ndef _read_line(prompt):\n"
        "    _read_before(prompt)\n    raise RuntimeError('planted')\n"
    )
    shell.type("simple-key key\n")
    shell.until(KEY_PROMPT)
    shell.type(f"first\n{key}\n{key}")
    shell.until("RuntimeError: planted")
    said = shell.run("stty -a")
    assert " echo " in said and "not found" not in said
    assert key not in shell.everything()
