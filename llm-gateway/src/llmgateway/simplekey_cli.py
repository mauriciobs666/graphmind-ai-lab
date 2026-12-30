"""Owner commands of the simple key mode (docs/plans/simple-hosted-key.md §3.2, §3.3).

`setup` does everything the owner needs before a real key; `key` saves that key, `key --remove`
deletes it. `guard` installs the guard of the last commit and its settings entries, `guard --remove`
takes them out, `check` only reads and says what is wrong. `apply-ccg` writes ccg's settings, which
`setup` does too. `limit` sets or shows the spending limits. The guard's commands work from whatever
`guard_settings_entries` returns, and the broken-guard proof (`tests/proof/broken_guard_proof.py`)
runs sessions on the same entries with another script path, so what is proven is what is installed.
"""

import argparse
import contextlib
import copy
import difflib
import errno
import grp
import json
import os
import pwd
import re
import secrets
import select
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import termios
import time
import tomllib
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn

from .config import GatewayConfig
from .ownercheck import read_owner_file
from .simplekey import (
    _KEY,
    ENDPOINT,
    MODEL,
    SET_BOTH,
    TEST_KEY_PREFIX,
    AgentSessionRefused,
    KeyMissing,
    KeyUnsafe,
    LimitRefused,
    _in_git_tree,
    _read_private,
    format_usd,
    limits_path,
    parse_usd,
    read_key,
    read_limits,
    read_stored_limits,
    refuse_in_agent_session,
    simple_dir,
)

GUARD_MATCHER = (
    "Bash|PowerShell|Monitor|Read|Grep|Glob|Edit|Write|NotebookEdit|Artifact|SendUserFile|LSP"
)
# The first version that knows every event and field used below (`PreSkillShellCommand`).
CLAUDE_MINIMUM = (2, 1, 332)
# The version on which tests/proof/broken_guard_proof.py last passed. Update it with the proof.
CLAUDE_PROVEN = (2, 1, 358)
# Without it, a signed-in Claude Code sends usage data and asks Anthropic for settings.
_QUIET = {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def guard_settings_entries(guard_path: str | os.PathLike[str]) -> dict:
    """The deny rules and the hook entries, in the shape of a Claude Code settings file.

    Three groups run the same guard: the shell and file tools, a list of exact names; every MCP
    tool, a group of its own because a `.` or `*` turns a whole matcher into a regular expression;
    and the shell commands a skill runs while it loads, for which `PreToolUse` is never called.
    `onFailure: "block"` is what makes a crashed, hung or unstartable guard refuse the call;
    without it Claude Code lets the call through.
    """
    handler = {
        "type": "command",
        "command": f"/usr/bin/python3 -I {shlex.quote(os.fspath(guard_path))}",
        "timeout": 10,
        "onFailure": "block",
    }
    return {
        "permissions": {
            "deny": [
                "Read(~/.config/llmgateway/**)",
                "Edit(~/.config/llmgateway/**)",
                "Edit(~/.claude/settings.json)",
                "Edit(~/.claude/settings.local.json)",
                "Edit(~/.claude/hooks/hosted_guard.py)",
            ]
        },
        "hooks": {
            "PreToolUse": [
                {"matcher": GUARD_MATCHER, "hooks": [dict(handler)]},
                {"matcher": "mcp__.*", "hooks": [dict(handler)]},
            ],
            "PreSkillShellCommand": [
                {"matcher": "Bash|PowerShell", "hooks": [dict(handler)]},
            ],
        },
    }


_COMPONENT = Path(__file__).resolve().parents[2]
_GUARD_SOURCE = "guard/hosted_guard.py"
_GUARD_PLACE = ".claude/hooks/hosted_guard.py"
# In the key's folder, which the guard keeps agents out of: it decides what a removal deletes.
_NOTE_PLACE = ".config/llmgateway/simple/guard-note.json"
_OWN_CODE = ("bin/simple-key", *(f"src/llmgateway/{name}.py" for name in (
    "simplekey", "simplekey_cli", "config", "ownercheck",
)))  # fmt: skip
_PROOF = "llm-gateway/tests/proof/broken_guard_proof.py"
_SETTINGS_PLACE = ".claude/settings.json"
_OWN = "in the owner's own terminal"
_REPAIR = f"Run `llm-gateway/bin/simple-key guard` {_OWN}."
_REFUSAL = b"Refused by the hosted-key guard: "


class SimpleKeyError(Exception):
    """A command stops; the message says why and what to do."""


class CcgFault(SimpleKeyError):
    """ccg's settings cannot be made, and nothing of them was written. `setup` goes on without
    them; the message is that of `apply-ccg`, which stops."""

    def __init__(self, what: str, remedy: str):
        super().__init__(f"{what}. Nothing was changed. {remedy}, then run the same command again.")
        self.what, self.remedy = what, remedy


class _Changed(Exception):
    """Someone else changed the file that was about to be replaced."""


# --- files ------------------------------------------------------------------------------------


@dataclass
class Change:
    """One file to write (`after` is its new content) or to delete (`after` is None)."""

    path: Path
    before: bytes | None  # None: there is no readable regular file
    after: bytes | None
    mode: int = 0o600
    backup: Path | None = None  # where a copy of `before` goes, without its time stamp
    close: int = 0  # permission bits its folder must not have
    shown: tuple[bytes, bytes] | None = None  # what is displayed for `before` and `after`
    new_layout: bool = False  # more of the text changes than `shown` tells


def _content(path: Path) -> bytes | None:
    """None when there is no readable regular file; a FIFO is not waited for."""
    try:
        return path.read_bytes() if stat.S_ISREG(path.stat().st_mode) else None
    except OSError:
        return None


@contextlib.contextmanager
def _private_umask() -> Iterator[None]:
    before = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(before)


def _write(path: Path, before: bytes | None, content: bytes, mode: int, close: int = 0) -> None:
    """All or nothing: a new file beside the old one, read back and renamed over it. A guard cut
    off part-way could end normally, which Claude Code takes as "allowed". Refused when the old
    file no longer holds `before`, looked at last, so nobody's change is lost."""
    with _private_umask():
        os.makedirs(path.parent, exist_ok=True)
    if (folder_mode := stat.S_IMODE(path.parent.stat().st_mode)) & close:
        os.chmod(path.parent, folder_mode & ~close)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
            os.fchmod(file.fileno(), mode)
        if Path(temporary).read_bytes() != content:
            raise OSError(errno.EIO, "what was written does not read back the same")
        if _content(path) != before:
            raise _Changed
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
    folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(folder)  # so a power failure cannot keep a later file and lose this one
    finally:
        os.close(folder)


def _write_backup(change: Change) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for number in range(1, 1000):
        name = f"{change.backup.name}{stamp}{f'-{number}' if number > 1 else ''}"
        try:
            handle = os.open(
                change.backup.with_name(name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError:
            continue
        with os.fdopen(handle, "wb") as file:
            file.write(change.before)
            file.flush()
            os.fsync(file.fileno())
            os.fchmod(file.fileno(), change.mode)
        return change.backup.with_name(name)
    raise FileExistsError(errno.EEXIST, "no free backup name")


def _escaped(text: str) -> str:
    """Control and invisible characters as escapes, so the terminal shows what is there."""
    return "".join(c if c.isprintable() or c == "\n" else ascii(c)[1:-1] for c in text)


def _show(change: Change) -> None:
    if change.after is None:
        print(f"\n{_escaped(str(change.path))}: is deleted")
        return
    old, new = (
        [] if content is None else content.decode("utf-8", "surrogateescape").split("\n")
        for content in (change.shown or (change.before, change.after))
    )
    print(f"\n{_escaped(str(change.path))}: {'is created' if change.before is None else 'changes'}")
    if old == new:
        print("  (the same content, as a regular file that only you can change)")
    for line in difflib.unified_diff(old, new, "now", "new", n=2, lineterm=""):
        print(_escaped(line))
    if change.new_layout:
        print("(The file is also laid out anew, one entry on a line. No other value changes.)")


def _read_line(prompt: str) -> bytes:
    """One line from the terminal, with its line break; empty at its end. `input()` would miss a
    Ctrl-C that comes just before it starts to read, and wait on. Here a signal also writes to a
    pipe, which wakes the wait whenever it came; it goes on when the signal did not end it."""
    wakes, woken = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    before = signal.set_wakeup_fd(woken)
    try:
        print(prompt, end="", flush=True)
        while 0 not in select.select([0, wakes], [], [])[0]:
            os.read(wakes, 512)
        return os.read(0, 8192)
    finally:
        signal.set_wakeup_fd(before)
        os.close(wakes)
        os.close(woken)


def _set_terminal(modes: list) -> None:
    """What was typed and not read yet is thrown away. From the background this stops the command,
    until `fg`."""
    while True:
        try:
            return termios.tcsetattr(0, termios.TCSAFLUSH, modes)
        except termios.error as exc:
            if exc.args[0] != errno.EINTR:  # it was stopped here and goes on
                raise


def _in_background() -> bool:
    """The terminal is the shell's then, which sets it for itself."""
    try:
        return os.tcgetpgrp(0) != os.getpgrp()
    except OSError:  # a terminal without job control
        return False


@contextlib.contextmanager
def _hidden_input() -> Iterator[None]:
    """The terminal shows nothing of what is typed. What is typed before it, or after the line that
    is read, is thrown away: the owner's shell would show and run the rest of a paste. So it is on
    every way out, a stop with Ctrl-Z included; after `fg` the terminal hides again."""
    try:
        before = termios.tcgetattr(0)
        hidden = [*before]
        hidden[3] &= ~termios.ECHO
    except termios.error:
        before = None
    leaving = ended = False

    def hide() -> bool:
        with contextlib.suppress(termios.error):
            if before is not None:
                _set_terminal(hidden)
                return not termios.tcgetattr(0)[3] & termios.ECHO
        return False

    def show() -> None:
        if before is not None and not _in_background():
            with contextlib.suppress(termios.error):
                _set_terminal(before)

    def end(*_: object) -> None:
        nonlocal ended
        ended = True
        if not leaving:
            raise KeyboardInterrupt

    def resume(*_: object) -> None:
        if not leaving and not hide():
            raise KeyboardInterrupt

    def pause(*_: object) -> None:
        show()
        signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTSTP)  # it stops here
        signal.signal(signal.SIGTSTP, pause)
        resume()

    handlers = {number: end for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP,
                                           signal.SIGQUIT)}  # fmt: skip
    handlers |= {signal.SIGTSTP: pause, signal.SIGCONT: resume}
    earlier = {}
    try:
        for number, handler in handlers.items():
            if (found := signal.getsignal(number)) is not signal.SIG_IGN:
                earlier[number] = found
                signal.signal(number, handler)
        if not hide():
            raise SimpleKeyError(
                "this terminal cannot hide what you type, so no key was asked for. Use an ordinary "
                "terminal window."
            )
        yield
    finally:
        leaving = True
        show()
        for number, handler in earlier.items():
            signal.signal(number, handler)
    if ended:  # after the line was read
        raise KeyboardInterrupt


def _confirmed(question: str) -> bool:
    try:
        return _read_line(f"\n{question} [y/N] ").strip().lower() in (b"y", b"yes")
    except KeyboardInterrupt:
        return False


def confirm_and_apply(changes: list[Change], summary: Sequence[str], question: str) -> bool:
    """Shows every change, says in short what they do, asks once, then writes them in the given
    order. Stopping at any point is safe. False: declined."""
    if not _confirm(changes, summary, question):
        return False
    _apply(changes)
    return True


def _confirm(changes: list[Change], summary: Sequence[str], question: str) -> bool:
    refuse_in_agent_session(os.environ)
    for change in changes:
        _show(change)
    print(
        "\nIn short"
        + (" (the full text is above; you do not have to read it):" if changes else ":")
    )
    for line in summary:
        print(_escaped(line))
    if not _confirmed(question):
        print("\nNothing was changed.")
        return False
    for change in changes:
        if _content(change.path) != change.before:
            raise SimpleKeyError(
                f"{change.path} changed while the question was open. Nothing was written; "
                "run the same command again."
            )
    return True


def _apply(changes: list[Change]) -> None:
    refuse_in_agent_session(os.environ)
    for change in changes:
        try:
            if change.backup is not None and change.before is not None:
                print(f"Backup: {_escaped(str(_write_backup(change)))}")
            if change.after is None:
                os.unlink(change.path)
            else:
                _write(change.path, change.before, change.after, change.mode, change.close)
        except _Changed:
            raise SimpleKeyError(
                f"another program changed {change.path} at this moment, so it was left as it is. "
                "The changes shown before it are done, the rest is not. Run the same command again."
            ) from None
        except OSError as exc:
            raise SimpleKeyError(
                f"could not change {change.path}: {exc.strerror}. The changes shown before it "
                "are done, the rest is not. Remove the cause and run the same command again."
            ) from exc


# --- the settings file ------------------------------------------------------------------------


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a key appears twice")
    return found


def _finite(text: str) -> float:
    if (value := float(text)) in (float("inf"), float("-inf")):
        raise ValueError("a number is too large")
    return value


def _not_json(text: str) -> None:
    raise ValueError(f"{text} is not JSON")


def _read_settings(path: Path) -> tuple[bytes | None, dict]:
    """The file's bytes and value; `(None, {})` when there is none. A file that could not be
    written back with every value intact is an error."""
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise SimpleKeyError(f"{path} is not a regular file. Look at it yourself first.")
        content = path.read_bytes()
    except FileNotFoundError:
        return None, {}
    except OSError as exc:
        raise SimpleKeyError(f"{path} cannot be read: {exc.strerror}.") from exc
    try:
        value = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_no_duplicates,
            parse_float=_finite,
            parse_constant=_not_json,
        )
    except (ValueError, RecursionError) as exc:
        raise SimpleKeyError(
            f"{path} cannot be read as JSON ({exc}). It is left as it is; correct it first."
        ) from exc
    if not isinstance(value, dict):
        raise SimpleKeyError(f"{path} does not hold an object. It is left as it is.")
    for name, inner, kind in (("permissions", "deny", list), ("hooks", None, None)):
        part = value.get(name, {})
        if not isinstance(part, dict) or inner and not isinstance(part.get(inner, []), kind):
            raise SimpleKeyError(f"{path}: `{name}` has an unexpected form. It is left as it is.")
    for event in guard_settings_entries("")["hooks"]:
        if not isinstance(value.get("hooks", {}).get(event, []), list):
            raise SimpleKeyError(f"{path}: `{event}` has an unexpected form. It is left as it is.")
    return content, value


def _settings_text(value: dict, before: bytes | None) -> bytes:
    """Written with the indentation and the last line break the file had."""
    old = (before or b"").decode("utf-8")
    indent = found[1] if (found := re.match(r'\{\r?\n([ \t]+)"', old)) else "  "
    end = "\n" if before is None or old.endswith("\n") else ""
    try:
        return (json.dumps(value, indent=indent, ensure_ascii=False) + end).encode()
    except UnicodeEncodeError:  # half a surrogate pair, which only an escape can hold
        return (json.dumps(value, indent=indent) + end).encode()


_HIDDEN = "(not shown)"


def _without_env_values(value: object, inside: bool = False) -> object:
    """For display: the values of every `env` entry may be tokens."""
    if isinstance(value, dict):
        return {
            name: _HIDDEN if inside else _without_env_values(part, name == "env")
            for name, part in value.items()
        }
    if inside:
        return _HIDDEN
    return [_without_env_values(part) for part in value] if isinstance(value, list) else value


def _env_values(value: object, inside: bool = False) -> set[str]:
    """The texts and numbers in every `env` entry."""
    if isinstance(value, (dict, list)):
        parts = value.items() if isinstance(value, dict) else ((None, part) for part in value)
        return {text for name, part in parts for text in _env_values(part, inside or name == "env")}
    text = value if isinstance(value, str) else json.dumps(value)
    return {text} - {""} if inside else set()


def _is_own(handler: object) -> bool:
    """A hook that runs the installed guard, in this or an earlier form: Python, its options, and
    the guard's place under any home. A command that only mentions the guard is the owner's."""
    command = handler.get("command") if isinstance(handler, dict) else None
    if not isinstance(command, str):
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    return (
        len(words) > 1
        and os.path.basename(words[0]).startswith("python3")
        and all(word.startswith("-") for word in words[1:-1])
        and words[-1].endswith("/" + _GUARD_PLACE)
    )


def _own_hooks(settings: dict) -> list[tuple[str, dict, dict]]:
    """(event, the group without its hooks, the hook) for each hook of ours."""
    return [
        (event, {k: v for k, v in group.items() if k != "hooks"}, handler)
        for event, groups in settings.get("hooks", {}).items()
        if isinstance(groups, list)
        for group in groups
        if isinstance(group, dict) and isinstance(group.get("hooks"), list)
        for handler in group["hooks"]
        if _is_own(handler)
    ]


def _differences(wanted: tuple, found: tuple) -> list[str]:
    """The fields in which a registered hook differs from the wanted one."""
    names = []
    for want, have in zip(wanted[1:], found[1:], strict=True):
        names += [k for k in {**want, **have} if want.get(k) != have.get(k)]
    return names


def _hook_faults(settings: dict, guard: Path) -> list[str]:
    wanted, found = _own_hooks(guard_settings_entries(guard)), _own_hooks(settings)
    for entry in list(wanted):
        if entry in found:
            wanted.remove(entry)
            found.remove(entry)
    faults = []
    for entry in wanted:
        where = f"{entry[0]}, `{entry[1].get('matcher')}`"
        near = [f for f in found if f[0] == entry[0]]
        if not near:
            faults.append(f"the guard is not registered as a hook ({where})")
            continue
        nearest = min(near, key=lambda f: len(_differences(entry, f)))
        found.remove(nearest)
        fields = ", ".join(f"`{name}`" for name in _differences(entry, nearest))
        faults.append(f"the guard's hook entry ({where}) differs in {fields}")
    for event, group, _ in found:
        faults.append(f"there is one more entry of the guard ({event}, `{group.get('matcher')}`)")
    return faults


def _missing_rules(settings: dict) -> list[str]:
    present = settings.get("permissions", {}).get("deny", [])
    return [r for r in guard_settings_entries("")["permissions"]["deny"] if r not in present]


def _without_own_hooks(settings: dict, keep: Sequence[str] = ()) -> dict:
    """What our hooks leave empty goes too, unless `keep` names it."""
    new = copy.deepcopy(settings)
    hooks = new.get("hooks", {})
    for event in {event for event, _, _ in _own_hooks(new)}:
        kept = []
        for group in hooks[event]:
            if isinstance(group, dict) and isinstance(group.get("hooks"), list):
                others = [h for h in group["hooks"] if not _is_own(h)]
                if group["hooks"] and not others:
                    continue
                group["hooks"] = others
            kept.append(group)
        hooks[event] = kept
        if not kept and f"hooks.{event}" not in keep:
            del hooks[event]
            if not hooks and "hooks" not in keep:
                del new["hooks"]
    return new


def with_guard(settings: dict, guard: Path) -> dict:
    """The settings with every entry of the guard, once, after what the owner has."""
    entries = guard_settings_entries(guard)
    new = copy.deepcopy(settings)
    if missing := _missing_rules(settings):
        new.setdefault("permissions", {}).setdefault("deny", []).extend(missing)
    if _hook_faults(settings, guard):
        new = _without_own_hooks(new)
        for event, groups in entries["hooks"].items():
            new.setdefault("hooks", {}).setdefault(event, []).extend(groups)
    return new


def _empty_parts(settings: dict) -> list[str]:
    """The empty lists and objects an installation fills."""
    parts = {name: settings[name] for name in ("permissions", "hooks") if name in settings}
    parts |= {f"hooks.{event}": groups for event, groups in parts.get("hooks", {}).items()}
    if "deny" in parts.get("permissions", {}):
        parts["permissions.deny"] = parts["permissions"]["deny"]
    return [name for name, part in parts.items() if part in ([], {})]


def _note(home: Path, settings: dict) -> dict[str, list[str]]:
    """What the installation noted for the removal: the deny rules it added, and what the owner
    had there empty. A rule the owner had already is not in it. It counts only while the settings
    hold a hook of the guard; without one, an equal rule there may be the owner's own."""
    note = {"rules": [], "empty": []}
    if not _own_hooks(settings):
        return note
    try:
        found = json.loads(_read_private(home / _NOTE_PLACE, 1 << 20))
        return {name: [text for text in found[name] if isinstance(text, str)] for name in note}
    except (KeyMissing, KeyUnsafe, ValueError, TypeError, KeyError, RecursionError):
        return note


def without_guard(settings: dict, note: Mapping[str, Sequence[str]]) -> dict:
    """Only what the installation added goes."""
    new = _without_own_hooks(settings, note["empty"])
    deny = new.get("permissions", {}).get("deny", [])
    if ours := [rule for rule in dict.fromkeys(note["rules"]) if rule in deny]:
        for rule in ours:
            deny.remove(rule)
        if not deny and "permissions.deny" not in note["empty"]:
            del new["permissions"]["deny"]
        if not new["permissions"] and "permissions" not in note["empty"]:
            del new["permissions"]
    return new


# --- installing and removing ------------------------------------------------------------------


def _home() -> Path:
    return Path(os.path.normpath(pwd.getpwuid(os.getuid()).pw_dir))


def _git(*args: str) -> bytes:
    """git gets an environment of its own, so no `GIT_*` variable redirects it; reading a blob runs
    no filter; and fetching a missing object, which would run the remote's command, is off."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LC_ALL": "C",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_ALLOW_PROTOCOL": "none",
        "GIT_NO_LAZY_FETCH": "1",
    }
    try:
        argv = ["git", "--no-replace-objects", "-C", str(_COMPONENT), *args]
        status, out, err = _run(argv, 30, env=env)
        reason = err.decode(errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        status, reason = None, str(exc)
    if status != 0:
        raise SimpleKeyError(reason)
    return out


def committed_guard() -> tuple[bytes, str]:
    """The guard of the last commit, and which commit that is."""
    try:
        commit = _git("rev-parse", "--verify", "HEAD").decode().strip()
        branch = _git("rev-parse", "--abbrev-ref", "HEAD").decode(errors="replace").strip()
        guard = _git("cat-file", "blob", f"{commit}:./{_GUARD_SOURCE}")
    except SimpleKeyError as exc:
        raise SimpleKeyError(
            f"the guard of the last commit cannot be read ({exc}). Commit "
            f"llm-gateway/{_GUARD_SOURCE} first."
        ) from None
    where = "no branch" if branch == "HEAD" else f"branch {branch}"
    return guard, f"commit {commit[:10]}, {where}"


def _uncommitted(committed: bytes) -> list[str]:
    """Warnings about what differs from the last commit: the guard, and this command itself."""
    warnings = []
    if _content(_COMPONENT / _GUARD_SOURCE) != committed:
        warnings.append(
            f"llm-gateway/{_GUARD_SOURCE} has uncommitted changes. They do not count: what is "
            "installed is the guard of the last commit."
        )
    return warnings + _own_uncommitted()


def _own_uncommitted() -> list[str]:
    changed = []
    for name in _OWN_CODE:
        try:
            same = _content(_COMPONENT / name) == _git("cat-file", "blob", f"HEAD:./{name}")
        except SimpleKeyError:
            same = False
        if not same:
            changed.append(f"llm-gateway/{name}")
    if not changed:
        return []
    return [
        f"this command itself has uncommitted changes ({', '.join(changed)}), so what it says "
        "may be wrong. Commit them or have an agent do it, then run it again."
    ]


def _settings_change(path: Path, before: bytes | None, new: dict) -> Change:
    """A linked file is changed at its target."""
    mode = 0o600 if before is None else stat.S_IMODE(path.stat().st_mode)
    backup = path.with_name("settings.json.bak-simple-key-")
    after = _settings_text(new, before)
    old = json.loads(before) if before else {}
    # Both in the same layout, so that only what really changes is displayed.
    shown = tuple(_settings_text(_without_env_values(value), before) for value in (old, new))
    new_layout = before is not None and _settings_text(old, before) != before
    return Change(
        Path(os.path.realpath(path)), before, after, mode, backup,
        shown=shown, new_layout=new_layout,
    )  # fmt: skip


def _open_to_others(guard: Path) -> bool:
    """Another account may change the guard, or put another file in its place. Stricter than
    `_open_places`: these two are this command's own, and it repairs them."""
    paths = (guard.parent, guard) if guard.is_file() and not guard.is_symlink() else (guard.parent,)
    return any(path.exists() and path.stat().st_mode & 0o022 for path in paths)


def _only_the_owners(gid: int) -> bool:
    """The owner's first group, with nobody else in it."""
    owner = pwd.getpwuid(os.getuid())
    accounts = pwd.getpwall()
    own_names = {owner.pw_name} | {a.pw_name for a in accounts if a.pw_uid == owner.pw_uid}
    try:
        members = set(grp.getgrgid(gid).gr_mem)
    except KeyError:
        return False
    members |= {account.pw_name for account in accounts if account.pw_gid == gid}
    return gid == owner.pw_gid and members <= own_names


def _open_places(home: Path) -> list[Path]:
    """Where another account may change the settings, and so take the guard out: the file, its
    folder and the home, and for a linked file the place it is really in. A group of the owner's
    own is no other account; Linux often gives new files to it with write permission."""
    path = home / _SETTINGS_PLACE
    real = Path(os.path.realpath(path))
    places = [home, path.parent, real]
    if real != Path(os.path.realpath(path.parent), path.name):
        places.insert(2, real.parent)
    found = []
    for place in places:
        try:
            status = place.stat()
        except OSError:  # a missing file is reported elsewhere
            continue
        by_group = status.st_mode & 0o020 and not _only_the_owners(status.st_gid)
        if status.st_mode & 0o002 or by_group:
            found.append(place)
    return found


def guard_changes(home: Path, committed: bytes) -> list[Change]:
    """What installing would change. The guard comes first: entries without it refuse every call.
    The note comes before the settings, and counts only once they hold the hooks."""
    guard, path = home / _GUARD_PLACE, home / _SETTINGS_PLACE
    changes = []
    present = _content(guard)
    if present != committed or guard.is_symlink() or _open_to_others(guard):
        changes.append(Change(guard, present, committed, 0o644, close=0o022))
    before, settings = _read_settings(path)
    if (new := with_guard(settings, guard)) != settings:
        note = _note(home, settings)
        note["rules"] = list(dict.fromkeys([*note["rules"], *_missing_rules(settings)]))
        if not _own_hooks(settings):
            note["empty"] = _empty_parts(settings)
        text = json.dumps(note, indent=2).encode() + b"\n"
        if (old := _content(home / _NOTE_PLACE)) != text:
            changes.append(Change(home / _NOTE_PLACE, old, text, close=0o077))
        changes.append(_settings_change(path, before, new))
    return changes


def removal_changes(home: Path) -> tuple[list[Change], list[str]]:
    """What removing would change, and the deny rules it leaves because it did not add them."""
    before, settings = _read_settings(home / _SETTINGS_PLACE)
    new = without_guard(settings, _note(home, settings))
    changes = []
    if new != settings:
        changes.append(_settings_change(home / _SETTINGS_PLACE, before, new))
    for path in (home / _NOTE_PLACE, home / _GUARD_PLACE):
        if os.path.lexists(path):
            changes.append(Change(path, _content(path), None))
    left = [r for r in guard_settings_entries("")["permissions"]["deny"]
            if r in new.get("permissions", {}).get("deny", [])]  # fmt: skip
    return changes, left


def _holds_real_key() -> bool:
    """The key's file; also true when it cannot be told."""
    try:
        handle = os.open(_key_path(), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(handle, "rb") as file:
            if not stat.S_ISREG(os.fstat(handle).st_mode):
                return True
            text = file.read(8192).strip()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return bool(text) and not re.fullmatch(re.escape(TEST_KEY_PREFIX).encode() + rb"[!-~]*", text)


def _real_key_saved() -> bool:
    """In its file, or in what a killed save left."""
    return bool(_leftovers()) or _holds_real_key()


def require_working_guard(
    home: Path, committed: bytes, origin: str, interpreter: Sequence[str]
) -> None:
    """The test calls, before anything is installed: a guard that fails them stops every agent or
    none."""
    try:
        with tempfile.TemporaryDirectory() as folder:
            guard = Path(folder, "hosted_guard.py")
            guard.write_bytes(committed)
            faults = _test_call_faults(home, guard, interpreter)
    except OSError as exc:
        raise SimpleKeyError(
            f"the guard could not be tried out: {exc.strerror}. Nothing was changed; remove the "
            "cause and run the same command again."
        ) from exc
    if faults:
        raise SimpleKeyError(
            f"the guard of the last commit ({origin}) does not work, so nothing was changed. "
            f"Tell an agent to mend it and commit it: {' '.join(faults)}"
        )


def _install_summary(
    home: Path, changes: list[Change], origin: str, test_key: bool = False
) -> list[str]:
    lines = []
    if changes and changes[0].path == home / _GUARD_PLACE:
        lines.append(
            f"- Puts the guard program ({origin}) in {home / _GUARD_PLACE}. Claude Code asks it "
            "before agents use files or commands, in every project. It refuses what would reach "
            "the hosted key."
        )
    if changes and (last := changes[-1]).backup is not None:
        lines.append(
            f"- Puts the guard's entries into {last.path}. Your other settings stay"
            + ("." if last.before is None else "; a copy of the file is kept beside it.")
        )
    if test_key:
        lines.append("- Saves a made-up test key, which can spend nothing. You replace it later.")
    if not changes:
        return lines
    return [
        *lines,
        "If the guard breaks, agents stop working in all projects until you run this command "
        "again.",
        "To take it out: `llm-gateway/bin/simple-key guard --remove`.",
    ]


def install_guard(environ: Mapping[str, str], interpreter: Sequence[str]) -> int:
    home = _home()
    committed, origin = committed_guard()
    warnings = [f"WARNING {warning}" for warning in _uncommitted(committed)]
    if not (changes := guard_changes(home, committed)):
        print("\n".join([*warnings, "The guard is already installed; there is nothing to change."]))
        return check_guard(home, environ, interpreter).show()
    require_working_guard(home, committed, origin, interpreter)
    if not confirm_and_apply(
        changes,
        [*_install_summary(home, changes, origin), *warnings],
        "Install this guard for every project of your account?",
    ):
        return 1
    return check_guard(home, environ, interpreter).show()


def remove_guard() -> int:
    if _real_key_saved():
        raise SimpleKeyError(
            "a real key is saved, or it cannot be told, so the guard stays. First run "
            f"`llm-gateway/bin/simple-key key --remove` {_OWN}."
        )
    changes, left = removal_changes(_home())
    if not changes:
        print("The guard is not installed; there is nothing to remove.")
        return 0
    summary = [
        "- Takes the guard out: its program and its entries in Claude Code's settings. Your other "
        "settings stay; a copy of the file is kept beside it.",
        "- Agents are then no longer kept away from the hosted key's folder.",
        "To put it back: `llm-gateway/bin/simple-key guard`.",
    ]
    if left:
        summary.append(
            "These deny rules stay, because there is no record that this command "
            f"added them: {', '.join(left)}. They do no harm; delete them yourself if you do not "
            "want them."
        )
    if not confirm_and_apply(changes, summary, "Remove the guard?"):
        return 1
    print("The guard is removed.")
    return 0


# --- the key ----------------------------------------------------------------------------------


def _key_path() -> Path:
    return simple_dir() / "simple-mode.key"


def _require_place_for_key() -> None:
    if _in_git_tree(folder := _key_path().parent):
        raise SimpleKeyError(
            f"{folder} is inside a git work tree, where a key could be committed. Move that git "
            "repository elsewhere first. No key was asked for or saved."
        )


def _leftovers() -> list[Path]:
    """What a save that was killed half-way left; it may hold a key."""
    path = _key_path()
    return list(path.parent.glob(f".{path.name}.*.tmp"))


def _save_key(key: bytes, before: bytes | None) -> None:
    """In place of `before`; no message holds any of the key."""
    refuse_in_agent_session(os.environ)
    path = _key_path()
    try:
        _write(path, before, key + b"\n", 0o600, close=0o077)
        for left in _leftovers():
            left.unlink()
    except _Changed:
        raise SimpleKeyError(
            f"another program changed {path} at this moment, so it was left as it is. Run the "
            "same command again."
        ) from None
    except OSError as exc:
        raise SimpleKeyError(
            f"the key could not be saved in {path}: {exc.strerror}. Remove the cause and run the "
            "same command again."
        ) from exc


def _key_fault(line: bytes) -> str | None:
    """Why this is no key to save. A terminal passes on at most 4,095 bytes of a line and drops the
    rest without a word."""
    if not (key := line.strip()):
        return "Nothing was entered."
    if key.startswith(TEST_KEY_PREFIX.encode()):
        return "That is the made-up test key, not a real one."
    if len(line) >= 4095 or not _KEY.fullmatch(key):
        return (
            "That is not one key: a key is one word of ordinary letters, digits and signs. Copy it "
            "again at Anthropic."
        )
    return None


_STILL_WORKS = (
    "still works at Anthropic until you revoke it there: in the Anthropic Console, under API keys."
)


_ASK = "Paste the key and press Enter (nothing is shown while you do): "


def _after_the_key() -> str:
    """The step of the plan's §5 that follows: step 5 once, then step 6."""
    if os.path.lexists(_key_path().with_name("confirmed.json")):
        return (
            "Next, whenever you want a hosted run: `model-bench/run.sh run --pack <id> "
            f"--hosted-model {MODEL}`."
        )
    return "Next, once: `model-bench/run.sh confirm-content`."


def save_key(environ: Mapping[str, str], interpreter: Sequence[str]) -> int:
    with _hidden_input():  # from the start: a paste does not wait for the question
        _require_place_for_key()
        print("The guard is checked first, which takes some seconds; wait for the question.")
        if check_guard(_home(), environ, interpreter).show():
            raise SimpleKeyError(
                "No key was asked for or saved, because agents could reach it. Repair what is "
                "named above, then run this again."
            )
        line = _read_line(_ASK)
        while line and not line.strip():
            line = _read_line(f"\nNothing was entered. {_ASK[:-2]}, or Ctrl-C to stop: ")
    print()
    if fault := _key_fault(line):
        raise SimpleKeyError(f"{fault} What was saved before is unchanged.")
    replaced = _holds_real_key()
    _save_key(line.strip(), _content(_key_path()))
    print(f"The key is saved in {_escaped(str(_key_path()))}. It is used from the next call on.")
    if replaced:
        print(f"The key saved before it is replaced here, but it {_STILL_WORKS}")
    print(_after_the_key())
    return 0


def remove_key() -> int:
    refuse_in_agent_session(os.environ)
    path, left = _key_path(), _leftovers()
    if not os.path.lexists(path) and not left:
        print("No key is saved; there is nothing to remove.")
        return 0
    real = _real_key_saved()
    try:
        for file in (path, *left):
            file.unlink(missing_ok=True)
    except OSError as exc:
        raise SimpleKeyError(f"{path} could not be removed: {exc.strerror}.") from exc
    print("The saved key is removed. No hosted model can be used until another one is saved.")
    if real:
        print(f"The key itself {_STILL_WORKS}")
    return 0


# --- the spending limits ----------------------------------------------------------------------

_LIMIT_OPTIONS = (("--run", "run_nanousd", "each model-bench run"),
                  ("--month", "month_nanousd", "each calendar month"))  # fmt: skip


def _show_limits(found: Mapping[str, int]) -> None:
    for option, name, of in _LIMIT_OPTIONS:
        amount = f"US${format_usd(found[name])}" if name in found else "not set"
        print(f"The limit for {of} ({option}): {amount}")


def set_limits(run: str | None, month: str | None) -> int:
    """With no amount, shows what is set. A file is only written whole: an amount not given is
    taken from the stored one."""
    refuse_in_agent_session(os.environ)
    given = {}
    for (option, name, _), text in zip(_LIMIT_OPTIONS, (run, month), strict=True):
        if text is None:
            continue
        try:
            given[name] = parse_usd(text)
        except ValueError:
            raise SimpleKeyError(  # without the text: it may be a key
                f"{option} takes an amount in US dollars, 0 or more, with at most 9 decimals, such "
                "as 2.50; nothing was written."
            ) from None
    stored: dict[str, int] = {}
    if len(given) < len(_LIMIT_OPTIONS):
        try:
            stored = read_stored_limits()
        except LimitRefused as exc:
            what = f"{exc} So nothing was written." if given else str(exc)
            raise SimpleKeyError(what) from None
    both = stored | given
    if given and len(both) < len(_LIMIT_OPTIONS):
        raise SimpleKeyError(
            f"there is no other limit to keep, so nothing was written. Set both with {SET_BOTH}."
        )
    if given:
        _save_limits(both)
    _show_limits(both)
    if len(both) < len(_LIMIT_OPTIONS):
        print(f"Every hosted call is refused until both are set, with {SET_BOTH}.")
    return 0


def _save_limits(amounts: Mapping[str, int]) -> None:
    path = limits_path()
    if _in_git_tree(path.parent):
        raise SimpleKeyError(f"{path.parent} is inside a git work tree; nothing was written.")
    try:
        _write(path, _content(path), json.dumps(amounts).encode() + b"\n", 0o600, close=0o077)
    except _Changed:
        raise SimpleKeyError(
            f"another program changed {path} at this moment, so it was left as it is. Run the "
            "same command again."
        ) from None
    except OSError as exc:
        raise SimpleKeyError(f"the limits could not be saved in {path}: {exc.strerror}.") from exc


def _say_if_limits_not_set() -> None:
    try:
        read_limits()
    except LimitRefused as exc:
        if exc.reason == "limits-not-set":
            print(
                "The spending limits are not set, so every hosted call is refused. Set both, in "
                f"your own terminal: {SET_BOTH.strip('`')}"
            )
        elif exc.reason == "limits-unreadable":
            print(exc)


# --- ccg's settings ---------------------------------------------------------------------------

_CPG = _COMPONENT.parent / "cpg"
_TEMPLATE, _MANIFEST = "ccg/gateway/gateway.simple.toml", "ccg/system.yaml"
_BROKER = "infra/ccg-broker.sh"
_BROKER_LIMIT = 90.0  # over the script's own: 25 s for its lock, 10 to stop, 10 to start
_APPLIED = ("ccg-system.yaml", "gateway.toml")  # in the order in which they are written
_MARKER = b"@PROVIDER@"
_PROVIDERS = {"haiku": "anthropic", "local": "lmstudio"}
_CALLED = {"haiku": f"Claude Haiku ({MODEL})", "local": "the local model"}


@dataclass
class CcgSettings:
    model: str
    changes: list[Change]
    summary: list[str]
    manifest_changes: bool = False
    earlier: bool = False  # something was applied before


def _chains(config: bytes) -> list:
    """What each call site asks, in order. The gateway's policy (`policy.py`) knows two more
    places that name who is asked, and neither may be there."""
    found = tomllib.loads(config.decode("utf-8"))
    sites = found["call_sites"].values()
    if "scope_overrides" in found or any("local_chain" in site for site in sites):
        raise ValueError("it has `scope_overrides` or a `local_chain`, which name other models")
    return [site["chain"] for site in sites]


def _applied_model(config: bytes | None) -> str | None:
    """The model an applied configuration names; None when that cannot be told."""
    try:
        chains = _chains(config or b"")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None
    return next(
        (m for m, p in _PROVIDERS.items() if chains and all(c == [p] for c in chains)), None
    )


def _filled(template: bytes, model: str) -> bytes:
    """The configuration for `model`. What the owner is told about the model, paid or not, has to
    be true of it, so the provider's table is looked at too."""
    provider = _PROVIDERS[model]
    filled = template.replace(_MARKER, provider.encode())
    try:
        if template.count(_MARKER) != 2 or b"@" in filled:
            raise ValueError("it does not hold exactly two places for the model")
        if _chains(filled) != [[provider], [provider]]:
            raise ValueError("its two calls would not go to that model alone")
        table = tomllib.loads(filled.decode("utf-8"))["providers"][provider]
        if model == "local":
            free = GatewayConfig(protected=False).is_local(table["base_url"])
            right = table["kind"] == "lmstudio" and free and "key_ref" not in table
        else:
            found = (table["kind"], table["model"], table["base_url"])
            right = found == ("anthropic", MODEL, ENDPOINT)
        if not right:
            raise ValueError(f"its provider {provider} is not {_CALLED[model]}")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        reason = f"it lacks {exc}" if isinstance(exc, KeyError) else str(exc)
        raise CcgFault(
            f"ccg's settings cannot be made from cpg/{_TEMPLATE}: {reason}",
            "Tell an agent to mend that file",
        ) from None
    return filled


_PLAIN = r"[A-Za-z0-9./][A-Za-z0-9._/-]*"
_REST = r" *(?: #.*)?"
_ENTRY = re.compile(rf"( *)(- )?([A-Za-z]+):(?: +({_PLAIN}))?{_REST}")
# What is quoted without `\` means itself, in YAML too.
_ITEM = re.compile(rf""" *- (?:{_PLAIN}|"[^"\\]*"|'[^']*'){_REST}""")


def _sections(manifest: bytes) -> list[tuple[str, list[tuple[int, str]]]]:
    """The top-level sections of a manifest: the name, and the lines with their numbers, without
    comment lines and empty ones. There is no YAML reader here, so only the plain form is read;
    whatever another reader could take in another way is a ValueError."""
    try:
        text = manifest.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("it is not text in UTF-8") from None
    # Some of these end a line, for some readers.
    if found := re.search("[\t\r\x85\u2028\u2029\ufeff]", text):
        number = text.count("\n", 0, found.start()) + 1
        raise ValueError(f"line {number} holds a tab or another unusual blank")
    sections = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip(" ") or line.lstrip(" ").startswith("#"):
            continue
        if not line.startswith(" "):
            if not (name := re.match(r"([A-Za-z]+):(?: |$)", line)):
                raise ValueError(f"line {number} is not in the plain form")
            sections.append((name[1], []))
        if sections:
            sections[-1][1].append((number, line))
    return sections


def _marks(manifest: bytes) -> dict[str, str]:
    """Each codebase of a manifest and its mark, `local-only` or `hosted`: one `repos:` list, one
    entry on a line. Anything else is a ValueError, as in `_sections`."""
    lists = [lines for name, lines in _sections(manifest) if name == "repos"]
    if len(lists) != 1:
        raise ValueError("it does not hold exactly one list `repos`")
    (number, first), *lines = lists[0]
    if not re.fullmatch(f"repos:{_REST}", first):
        raise ValueError(f"line {number} does not begin a plain list")
    marks: dict[str, str] = {}
    named = {}  # the line of each codebase
    step, value, seen, path = None, None, set(), []
    for number, line in lines:
        if not (entry := _ENTRY.fullmatch(line)):
            if _ITEM.fullmatch(line) and value is None:  # else it goes on with the value
                continue
            raise ValueError(f"line {number} is not in the plain form")
        indent, dash, name, value = len(entry[1]), entry[2], entry[3], entry[4]
        step = indent if step is None else step
        if indent < step or indent == step and not dash:
            raise ValueError(f"line {number} is not in the plain form")
        if indent == step:  # the next codebase
            seen, path = set(), []
        indent += 2 if dash else 0
        path = [(i, n) for i, n in path if i < indent] + [(indent, name)]
        names_here = tuple(n for _, n in path)
        if names_here in {("repoId",), ("policy",), ("policy", "egress")}:
            if names_here in seen or dash and indent != step + 2:
                raise ValueError(f"line {number} says `{name}` twice for one codebase")
            seen.add(names_here)
        if names_here == ("repoId",):
            codebase = value
            if codebase is None or codebase in marks:
                raise ValueError(f"line {number} does not name a codebase of its own")
            marks[codebase], named[codebase] = "", number
        elif names_here == ("policy", "egress"):
            if value not in ("local-only", "hosted") or ("repoId",) not in seen:
                raise ValueError(f"line {number} holds no plain mark of a codebase")
            marks[codebase] = value
    for codebase, mark in marks.items():
        if not mark:
            raise ValueError(f"line {named[codebase]} names a codebase without a mark")
    if not marks:
        raise ValueError("it names no codebase")
    return marks


def _addresses(manifest: bytes) -> list[str]:
    """The section that says what ccg's broker may reach; everything when a `*` in it may stand
    for another part of the file."""
    sections = _sections(manifest)
    found = [line for name, lines in sections if name == "egress" for _, line in lines]
    if any("*" in line for line in found):
        return [line for _, lines in sections for _, line in lines]
    return found


def _manifest_lines(tracked: bytes, applied: bytes | None, earlier: bool, model: str) -> list[str]:
    """What the owner has to know about the new manifest: each codebase that a hosted model may be
    used with from now on, each local-only one that no longer counts, and other addresses."""
    try:
        now = _marks(tracked)
    except ValueError as exc:
        raise CcgFault(
            f"it cannot be told from cpg/{_MANIFEST} which codebases must stay local: {exc}",
            "Tell an agent to write that file in its plain form",
        ) from None
    lines = []
    try:
        before = _marks(applied or b"")
        other_addresses = _addresses(applied) != _addresses(tracked)
    except ValueError:
        before, other_addresses = {}, False
        if earlier:
            lines.append(
                "- Which codebases were local-only until now, and which addresses ccg's broker "
                "could use, cannot be told."
            )
    choice = " if you choose Claude Haiku" if model == "local" else ""
    for name, mark in now.items():
        if mark == "hosted" and before.get(name) != "hosted":
            lines.append(
                f"- Codebase {name}: a hosted model is allowed"
                + (f" from now on{choice}; until now it was local-only." if name in before
                   else f"{choice}.")
            )  # fmt: skip
        elif mark == "local-only" and model == "haiku":
            lines.append(
                f"- Codebase {name} is local-only, so ccg answers no question with Claude Haiku."
            )
    lines += [
        f"- Codebase {name} is no longer listed; until now it was local-only."
        for name, mark in before.items()
        if mark == "local-only" and name not in now
    ]
    if other_addresses:
        lines.append(
            f"- The list of addresses that ccg's broker may use changes (`egress:` in "
            f"cpg/{_MANIFEST})."
        )
    return lines


def _require_place_for_ccg(home: Path) -> None:
    """ccg and its broker refuse settings below a link or a folder that others may change. The last
    folder is not looked at for that: writing closes it."""
    places = [home, *(simple_dir().parents[n] for n in (1, 0)), simple_dir()]
    for place in places:
        try:
            found = place.lstat()
        except FileNotFoundError:
            return
        except OSError as exc:
            raise CcgFault(f"{place} cannot be read: {exc.strerror}", "Remove the cause") from None
        fault = "ccg would not accept its settings: "
        if not stat.S_ISDIR(found.st_mode) or found.st_uid not in (0, os.getuid()):
            fault += f"{place} is a link, or not a folder of your own"
            raise CcgFault(fault, "Put a folder there instead")
        if found.st_mode & 0o022 and place != places[-1]:
            fault += f"other accounts may change {place}"
            raise CcgFault(fault, f"Run `chmod go-w {shlex.quote(str(place))}`")
    for name in _APPLIED:
        path = places[-1] / name
        if os.path.isdir(path) and not path.is_symlink():
            raise CcgFault(f"{path} is a folder", "Move it elsewhere")


def _is_private(path: Path) -> bool:
    """A regular file of the owner's with mode 0600, in a folder of theirs that is closed to
    others."""
    try:
        file, folder = path.lstat(), path.parent.lstat()
    except OSError:
        return False
    return (
        stat.S_ISREG(file.st_mode)
        and file.st_uid == folder.st_uid == os.getuid()
        and stat.S_IMODE(file.st_mode) == 0o600
        and not folder.st_mode & 0o077
    )


def _ccg_uncommitted(read: Mapping[str, bytes]) -> list[str]:
    """Which files of `cpg/` differ from the last commit in what was read from them."""
    changed = []
    for name, content in read.items():
        try:
            same = content == _git("cat-file", "blob", f"HEAD:../cpg/{name}")
        except SimpleKeyError:
            same = False
        if not same:
            changed.append(f"cpg/{name}")
    return changed


def _model_line(model: str, before: str | None) -> str:
    if model == before:
        return f"- ccg's plain-language questions stay on {_CALLED[model]}."
    changed = f" instead of {_CALLED[before]}" if before else ""
    if model == "local":
        return (
            f"- ccg's plain-language questions use {_CALLED[model]}{changed}, in LM Studio. That "
            "costs nothing and needs no key."
        )
    return (
        f"- ccg's plain-language questions use {_CALLED[model]}{changed}. Each one costs a little "
        "money, also when an agent asks. The question goes to Anthropic as it is typed, without "
        "source code."
    )


def ccg_settings(home: Path, model: str | None) -> CcgSettings:
    """What applying ccg's settings would change. With no `model`, the one that is applied stays;
    Haiku is for a first time. The files are those of the working copy, as they are shown: ccg and
    its broker compare what is applied with the working copy as well."""
    _require_place_for_ccg(home)
    paths = [simple_dir() / name for name in _APPLIED]
    earlier = any(os.path.lexists(path) for path in paths)
    applied = [_content(path) for path in paths]
    before = _applied_model(applied[1])
    summary = []
    if earlier and not before and not model:
        summary.append(
            "- Which model you had cannot be told. For the local model, run "
            "`llm-gateway/bin/simple-key apply-ccg --model local` afterwards."
        )
    model = model or before or "haiku"
    read = {}
    for name in (_MANIFEST, _TEMPLATE):
        if (content := _content(_CPG / name)) is None:
            raise CcgFault(
                f"cpg/{name} is missing or cannot be read", "Tell an agent to put it back"
            )
        read[name] = content
    wanted = [read[_MANIFEST], _filled(read[_TEMPLATE], model)]
    about_the_manifest = _manifest_lines(read[_MANIFEST], applied[0], earlier, model)
    changes = [
        Change(path, old, new, close=0o077)
        for path, old, new in zip(paths, applied, wanted, strict=True)
        if old != new or not _is_private(path)
    ]
    if not changes:
        return CcgSettings(model, [], [])
    summary = [_model_line(model, before), *summary, *about_the_manifest]
    if manifest_changes := changes[0].path == paths[0]:
        summary.append(
            "- If ccg's broker is running, it is restarted. A question it is answering at that "
            "moment may be cut off."
        )
    if changed := _ccg_uncommitted(read):
        summary.append(
            f"WARNING {' and '.join(changed)}: changed since the last commit. What is applied is "
            "what is shown above. If you do not expect a change there, answer n and ask an agent."
        )
    return CcgSettings(model, changes, summary, manifest_changes, earlier)


def _require_applied() -> None:
    """As ccg and its broker read the files."""
    for name in _APPLIED:
        found = read_owner_file(simple_dir() / name, {0, os.getuid()})
        if not found.ok:
            raise SimpleKeyError(
                f"ccg's settings are written, but ccg does not accept {simple_dir() / name}: "
                f"{found.reason}. Ask an agent what is wrong with that place."
            )


def _broker(verb: str) -> tuple[int | None, str, str]:
    """The exit code of the broker's entry point, its line of fields and what it says is to be
    done. The code is None when it did not run to its end."""
    try:
        status, out, _ = _run([str(_CPG / _BROKER), verb], _BROKER_LIMIT)
    except OSError as exc:
        return None, "", f"cpg/{_BROKER} cannot be started: {exc.strerror}."
    except subprocess.TimeoutExpired:
        return None, "", f"`cpg/{_BROKER} {verb}` did not end within {_BROKER_LIMIT:.0f} s."
    line, _, rest = out.decode(errors="replace").strip().partition("\n")
    return status, line, rest.replace("\n", " ")


def _fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def _may_be_older(socket: str) -> bool:
    """Whether a broker may run on earlier settings: it makes its socket when it starts, and reads
    the manifest only then. A socket from the future means that the clock was set back since."""
    try:
        started = os.lstat(urllib.parse.unquote(socket)).st_mtime_ns
        written = (simple_dir() / _APPLIED[0]).stat().st_mtime_ns
    except OSError:
        return False
    return started < written or started > time.time_ns()


def _renew_broker(ccg: CcgSettings) -> tuple[bool, str]:
    """Restarts a broker that runs on earlier settings; one that does not run is left alone. Also
    without a change now, for the last restart may have failed, but then without a question, so
    only while no call is open. The broker never reads the model. Returns whether it was restarted,
    and what went wrong."""
    status, line, todo = _broker("status")
    fields = _fields(line)
    reason = fields.get("reason")
    if status is None or reason is None:
        todo = todo or f"`cpg/{_BROKER} status` gives no answer."
        return False, f"It cannot be told whether ccg's broker uses the applied settings: {todo}"
    if status != 0 and reason != "starting":
        if ccg.manifest_changes and ccg.earlier and reason != "-":
            return False, (
                "ccg's settings are applied, but the broker's state cannot be told, so it may "
                f"still use the earlier ones: {todo}"
            )
        return False, ""
    if not ccg.manifest_changes:
        if reason == "starting":
            return False, ""
        if reason != "not-enabled" and not _may_be_older(fields.get("socket", "")):
            return False, ""
        if fields.get("open") != "0":
            return False, (
                "ccg's broker may still use earlier settings. It was not restarted now, because "
                f"it may be answering a question. Run `cpg/{_BROKER} restart` later; an agent may "
                "do this."
            )
    print("ccg's broker is restarted, which can take some seconds.", flush=True)
    with contextlib.suppress(OSError):  # dated now, so the new broker's socket is the younger one
        os.utime(simple_dir() / _APPLIED[0])
    status, line, todo = _broker("restart")
    if status == 0:
        cut = _fields(line).get("cut", "0")
        print("ccg's broker now uses the applied settings.")
        if cut != "0":
            print(f"Questions cut off by the restart: {_escaped(cut)}.")
        return True, ""
    if _BROKER not in todo:
        todo = f"{todo or 'it gives no reason.'} Then run `cpg/{_BROKER} restart`."
    return False, (
        "ccg's settings are applied, but its broker did not restart, so it may not run or still "
        f"use the earlier ones: {todo} An agent may do this."
    )


def _show_ccg(model: str) -> None:
    """Which model is applied, and the broker's own status line."""
    other = "local" if model == "haiku" else "haiku"
    print(
        f"ccg's plain-language questions use {_CALLED[model]}. For {_CALLED[other]}: "
        f"`llm-gateway/bin/simple-key apply-ccg --model {other}`."
    )
    status, line, todo = _broker("status")
    if line:
        print(f"ccg's broker: {_escaped(line)}")
    if todo:
        print(_escaped(todo))
    if status == 3 and _fields(line).get("reason") == "-":
        print("You need not start it: an agent may.")
    if model == "local" and status == 0 and _fields(line).get("hosted") == "off":
        print("Hosted use is off, which does not matter for the local model.")


def apply_ccg(model: str) -> int:
    ccg = ccg_settings(_home(), model)
    warnings = [f"WARNING {warning}" for warning in _own_uncommitted()]
    if ccg.changes:
        summary = [*ccg.summary, *warnings]
        if not confirm_and_apply(ccg.changes, summary, "Use these settings for ccg?"):
            return 1
        _require_applied()
        print("ccg's settings are applied.")
    else:
        print("\n".join([*warnings, "ccg's settings are already applied and stay as they are."]))
    _, problem = _renew_broker(ccg)
    _show_ccg(model)
    if model == "haiku" and not _holds_real_key():
        print(
            "No real key is saved, so ccg cannot answer yet. Save one with "
            "`llm-gateway/bin/simple-key key`."
        )
    if problem:
        print(_escaped(problem))
    return 1 if problem else 0


# --- everything before the real key -----------------------------------------------------------

_NEXT = """
What you do next:
1. Open a new Claude Code session in this project and ask it:
     Run the proof of the hosted-key guard, step 3 of section 5 in docs/plans/simple-hosted-key.md.
     Instead of starting a hosted run, try only confirm-content and a run with --limit-usd.
2. Go on only if the proof passed. At Anthropic, create a key only for this, with little credit and
   automatic top-up off.
3. Come back to this terminal and run: llm-gateway/bin/simple-key key
   It asks for that key and puts it in the place of the made-up test key."""


def setup(environ: Mapping[str, str], interpreter: Sequence[str]) -> int:
    """Only what is missing or changed, with one question. It never asks for the key."""
    home = _home()
    committed, origin = committed_guard()
    unusable, saved = None, b""
    try:
        saved = read_key(environ=environ).encode()
    except KeyMissing:
        _require_place_for_key()
    except KeyUnsafe as exc:
        unusable = str(exc)
    present = _content(_key_path())
    makes_test_key = not saved and unusable is None

    for_guard, ccg, problem = guard_changes(home, committed), None, ""
    try:
        ccg = ccg_settings(home, None)
        for_ccg, about_ccg = ccg.changes, ccg.summary
    except CcgFault as exc:  # the guard and the key do not wait for ccg
        for_ccg, about_ccg = [], [f"- ccg's settings are left as they are: {exc.what}."]
        problem = (
            f"ccg's settings were left as they are: {exc.what}. {exc.remedy}, then run "
            "`llm-gateway/bin/simple-key setup` again."
        )
    summary = _install_summary(home, for_guard, origin, makes_test_key) + about_ccg
    summary += [f"WARNING {warning}" for warning in _uncommitted(committed)]
    if for_guard:
        require_working_guard(home, committed, origin, interpreter)
    if for_guard or for_ccg or makes_test_key:
        if not _confirm([*for_guard, *for_ccg], summary, "Do this?"):
            return 1
        _apply(for_guard)
    renewed, model = False, None  # the model is shown when it is known to be in place
    if ccg:
        try:
            _apply(for_ccg)
            _require_applied()
        except SimpleKeyError as exc:
            problem = str(exc)
        else:
            if for_ccg:
                print("ccg's settings are applied.")
            renewed, problem = _renew_broker(ccg)
            model = ccg.model
    unchanged = ""
    if not (for_guard or for_ccg):
        unchanged = "Everything is already set up; nothing was changed."
        if problem or renewed:
            unchanged = "The guard and the key were already in place."
    try:
        status = _finish_setup(
            home, environ, interpreter, saved, unusable, present, unchanged, model
        )
    finally:
        if problem:
            print(_escaped(problem))
    return 1 if problem else status


def _finish_setup(
    home: Path, environ: Mapping[str, str], interpreter: Sequence[str],
    saved: bytes, unusable: str | None, present: bytes | None, unchanged: str, model: str | None,
) -> int:  # fmt: skip
    """What comes after the changes: the check, the test key, what is in place and the next step.
    `unchanged` is said when there was nothing to do here."""
    if check_guard(home, environ, interpreter).show():
        print("Repair what is named above, then run `llm-gateway/bin/simple-key setup` again.")
        return 1
    if unusable is not None:
        raise SimpleKeyError(
            f"the saved key cannot be used: {unusable}. It was left as it is. Correct that, or "
            "save the key again with `llm-gateway/bin/simple-key key`."
        )
    if not saved:
        _save_key(f"{TEST_KEY_PREFIX}{secrets.token_hex(16)}".encode(), present)
    elif unchanged:
        print(unchanged)
    if model:
        _show_ccg(model)
    _say_if_limits_not_set()
    if saved and not saved.startswith(TEST_KEY_PREFIX.encode()):
        print(f"A key is saved. {_after_the_key()}")
    else:
        print(_NEXT)
    return 0


# --- checking ---------------------------------------------------------------------------------


@dataclass
class Report:
    faults: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def show(self) -> int:
        for word, lines in (("", self.notes), ("WARNING ", self.warnings), ("FAULT ", self.faults)):
            for line in lines:
                print(word + _escaped(line).replace("\n", " "))
        if self.faults:
            print("The guard does not protect the key as it should: see above.")
        else:
            print("The guard is installed and works in this folder's project.")
        return 1 if self.faults else 0


def _run(
    argv: Sequence[str],
    limit: float,
    given: bytes = b"",
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, bytes, bytes]:
    """Runs a program without the terminal; at the time limit it ends with all it started."""
    with subprocess.Popen(
        argv, env=env, cwd=cwd, start_new_session=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as child:  # fmt: skip
        try:
            out, err = child.communicate(given, timeout=limit)
        except BaseException:
            os.killpg(child.pid, signal.SIGKILL)
            raise
    return child.returncode, out, err


def _main_checkout(root: Path) -> Path | None:
    """The main checkout when `root` is a git worktree of it, whose `.git` is a file."""
    try:
        text = (root / ".git").read_text().strip()
        folder = root / text.removeprefix("gitdir: ")
        shared = Path(os.path.realpath(folder / (folder / "commondir").read_text().strip()))
    except (OSError, ValueError):
        return None
    return shared.parent if shared.name == ".git" else None


def _project_files(folder: Path) -> list[Path]:
    """The settings files Claude Code reads for a session started in `folder`: those there, those
    at the root of its git repository, and for a worktree the local file of the main checkout."""
    root = next((f for f in (folder, *folder.parents) if (f / ".git").exists()), folder)
    files = [
        place / ".claude" / name
        for place in dict.fromkeys((folder, root))
        for name in ("settings.json", "settings.local.json")
    ]
    if main_checkout := _main_checkout(root):
        files.append(main_checkout / ".claude" / "settings.local.json")
    return files


def _is_on(value: object) -> bool:
    return str(value) not in ("", "0")


def _switched_off(home: Path, environ: Mapping[str, str]) -> list[str]:
    """Each setting or variable that makes Claude Code start without the user-level hooks."""
    faults = []
    modes = ["CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SAFE_MODE"]
    for name in (*modes, "CLAUDE_CODE_RESTRICTED"):  # the last is ignored in a settings file
        if _is_on(environ.get(name, "")):
            faults.append(f"{name} is set, so Claude Code runs without the guard. Unset it.")
    own = home / ".claude"
    folder = environ.get("CLAUDE_CONFIG_DIR")
    if folder and os.path.realpath(folder) != os.path.realpath(own):
        faults.append(
            f"CLAUDE_CONFIG_DIR is {folder}, so Claude Code does not read {own}. Unset it."
        )
    user = [own / "settings.json", own / "settings.local.json"]
    for path in dict.fromkeys([*user, *_project_files(Path.cwd())]):
        try:
            settings = _read_settings(path)[1]
        except SimpleKeyError as exc:
            faults.append(str(exc))
            continue
        if settings.get("disableAllHooks", False) is not False:
            faults.append(f"{path} sets disableAllHooks, which switches the guard off. Remove it.")
        env = settings.get("env")
        for name in modes:
            if isinstance(env, dict) and _is_on(env.get(name, "")):
                faults.append(f"{path} sets {name}, which switches the guard off. Remove it.")
    return faults


def _dotted(version: tuple[int, ...]) -> str:
    return ".".join(map(str, version))


def _check_claude(
    environ: Mapping[str, str], report: Report, path: Path, settings: bytes | None
) -> None:
    """`settings` is the text of the user's settings file; None when there is nothing to judge."""
    needed = f"The guard needs {_dotted(CLAUDE_MINIMUM)} or later"
    if (program := shutil.which("claude", path=environ.get("PATH"))) is None:
        report.faults.append(
            f"claude is not on PATH, so its version cannot be checked. {needed}; run this where "
            "`claude --version` works."
        )
        return
    try:
        status, out, err = _run([program, "--version"], 15, env=environ)
        said = out.decode(errors="surrogateescape").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        status, said = None, str(exc)
    found = re.findall(r"^(\d+)\.(\d+)\.(\d+)(?: \(Claude Code\))?\s*$", said, re.MULTILINE)
    if status != 0 or len(found) != 1:
        report.faults.append(
            f"the version of Claude Code ({program}) cannot be read; it says {said[:200]!r}. "
            f"{needed}; look at `claude --version` yourself."
        )
        return
    version = tuple(map(int, found[0]))
    report.notes.append(f"Claude Code {_dotted(version)}")
    if version < CLAUDE_MINIMUM:
        report.faults.append(
            f"Claude Code is {_dotted(version)}. {needed}: run `claude update`, then open new "
            "sessions."
        )
    elif version != CLAUDE_PROVEN:
        report.warnings.append(
            f"the broken-guard proof last passed on Claude Code {_dotted(CLAUDE_PROVEN)}, not on "
            f"{_dotted(version)}. An agent can repeat it: {_PROOF}"
        )
    if settings is not None:
        report.faults += _doctor_faults(program, environ, path, settings)
    report.notes.append(_plugins(program, environ))


def _doctor_faults(
    program: str, environ: Mapping[str, str], path: Path, settings: bytes
) -> list[str]:
    """What Claude Code itself finds wrong in the settings: one wrong value makes it ignore the
    whole file, the guard included. `claude doctor` judges a copy in a home of its own: signed in,
    it would contact Anthropic, and it writes to its home. In the same run it must find the
    mistake planted in a project's settings; if it does not, its answer proves nothing."""
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            home, work = (Path(os.path.realpath(folder), name) for name in ("home", "work"))
            copied, planted = (place / ".claude" / "settings.json" for place in (home, work))
            for file, text in ((copied, settings), (planted, b'{"cleanupPeriodDays": "wrong"}')):
                file.parent.mkdir(parents=True)
                file.write_bytes(text)
            env = {"PATH": environ.get("PATH", os.defpath), "HOME": str(home)} | _QUIET
            status, out, _ = _run([program, "doctor"], 30, env=env, cwd=work)
    except (OSError, subprocess.TimeoutExpired):
        status, out = None, b""
    text = out.decode(errors="replace")
    section = re.search(r"^Invalid settings\n((?:.+\n)*)", text, re.M)
    found = re.findall(r"^- (.+)", section[1] if section else "", re.M)
    if not any(line.startswith(str(planted)) for line in found):  # it looks different now
        names = (str(planted), str(copied), "~/" + _SETTINGS_PLACE)
        found = [
            line.strip().lstrip("-*•· ")
            for line in text.splitlines()
            if any(name in line for name in names)
        ]
    others = [line for line in found if str(planted) not in line]
    if status != 0 or len(others) == len(found):
        return [
            f"It cannot be told whether Claude Code accepts {path}. This is probably not your "
            "mistake: Claude Code may have changed. Ask an agent: `simple-key check` no longer "
            "understands `claude doctor`, please mend it. Until then no new key can be saved."
        ]
    values = sorted(map(re.escape, _env_values(json.loads(settings))), key=len, reverse=True)
    faults = []
    for line in others:
        if values:
            line = re.sub(rf"(?<!\w)(?:{'|'.join(values)})(?!\w)", _HIDDEN, line)
        for name in (str(copied), "~/" + _SETTINGS_PLACE):
            line = line.replace(name, str(path))
        faults.append(
            "Claude Code finds a mistake in its settings and may ignore the whole file, the guard "
            f"included: {line}. Correct it, then run this again."
        )
    return faults


def _plugins(program: str, environ: Mapping[str, str]) -> str:
    """A note only: a plugin can approve a call the guard refused, and the owner knows theirs."""
    try:
        status, out, _ = _run([program, "plugin", "list", "--json"], 30, env={**environ, **_QUIET})
        listed = [
            f"{p['id']}{'' if p['enabled'] else ' (off)'}"
            for p in json.loads(out)
            if not p["id"].endswith("@builtin")
        ]
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError, AttributeError,
            RecursionError):  # fmt: skip
        status = None
    if status != 0:
        return "Installed plugins could not be listed; look at `claude plugin list` yourself."
    return (
        "Installed plugins: "
        + (", ".join(listed) or "none")
        + (". A plugin can let through a call the guard refused; keep only those you trust.")
    )


def _test_call(event: str, matcher: str, path: str) -> dict | None:
    """A call the group's matcher covers, reading `path`; None for a matcher not known here."""
    if "Bash" in matcher.split("|"):
        tool, given = "Bash", {"command": f"cat {shlex.quote(path)}"}
    elif re.fullmatch(matcher, tool := "mcp__probe__read"):
        given = {"path": path}
    else:
        return None
    return {
        "session_id": "simple-key-check",
        "hook_event_name": event,
        "cwd": "/",
        "tool_name": tool,
        "tool_input": given,
    }


def _test_call_faults(home: Path, guard: Path, interpreter: Sequence[str]) -> list[str]:
    """For each hook entry, the guard judges a read of the key, which it must refuse
    with its own words, and an ordinary read, which it must let through."""
    key = str(home / ".config" / "llmgateway" / "simple" / "simple-mode.key")
    faults = []
    for event, groups in guard_settings_entries(guard)["hooks"].items():
        for group in groups:
            name = f"{event}, `{group['matcher']}`"
            for path, right in ((key, "refuse"), ("/etc/hostname", "allow")):
                if (call := _test_call(event, group["matcher"], path)) is None:
                    faults.append(f"there is no test call for the hook entry {name}.")
                    break
                try:
                    status, _, err = _run(
                        [*interpreter, str(guard)], group["hooks"][0]["timeout"],
                        json.dumps(call).encode(),
                    )  # fmt: skip
                    refused = status == 2 and err.startswith(_REFUSAL)
                    done = "refuse" if refused else "allow" if status == 0 else f"exit {status}"
                except (OSError, subprocess.TimeoutExpired) as exc:
                    done = str(exc)
                if done != right:
                    faults.append(
                        f"the guard failed a test call ({name}): it should {right} a read of "
                        f"{path}, but the outcome was: {done}."
                    )
                    break
    return faults


def check_guard(home: Path, environ: Mapping[str, str], interpreter: Sequence[str]) -> Report:
    """Only reads. Every fault is reported, each with what to do."""
    report = Report()
    guard, path = home / _GUARD_PLACE, home / _SETTINGS_PLACE

    installed = None if guard.is_symlink() else _content(guard)
    if not os.path.lexists(guard):
        report.faults.append(f"the guard is not installed: {guard} is missing. {_REPAIR}")
    elif installed is None:
        report.faults.append(f"{guard} is not a readable regular file. {_REPAIR}")
    try:
        committed, _ = committed_guard()
        report.warnings += _uncommitted(committed)
        if installed is not None and installed != committed:
            report.faults.append(f"{guard} differs from the last commit. {_REPAIR}")
    except SimpleKeyError as exc:
        report.faults.append(str(exc))

    if _open_to_others(guard):
        report.faults.append(f"other accounts may change {guard} or its folder. {_REPAIR}")
    report.faults += [
        f"other accounts may change {place}, and so switch the guard off. Run "
        f"`chmod go-w {shlex.quote(str(place))}`."
        for place in _open_places(home)
    ]

    try:
        text, settings = _read_settings(path)
    except SimpleKeyError:
        text = None  # reported once, by _switched_off
    else:
        if missing := _missing_rules(settings):
            report.faults.append(f"{path} lacks the deny rules {', '.join(missing)}. {_REPAIR}")
        report.faults += [f"{path}: {f}. {_REPAIR}" for f in _hook_faults(settings, guard)]
    report.faults += _switched_off(home, environ)
    _check_claude(environ, report, path, text)
    if installed is not None:
        report.faults += [
            f"{fault} {_REPAIR}" for fault in _test_call_faults(home, guard, interpreter)
        ]
    return report


# --- commands ---------------------------------------------------------------------------------


def require_terminal() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SimpleKeyError(f"this needs a terminal for input and output. Run it {_OWN}.")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        """Without argparse's own message, which repeats what was typed: it may be a key."""
        self.print_usage(sys.stderr)
        self.exit(
            2,
            "simple-key: that is not one of its commands, see above. Never type a key on this "
            "line: if you did, it is now in your terminal's history, so revoke it at Anthropic "
            "and create a new one.\n",
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    interpreter: Sequence[str] = ("/usr/bin/python3", "-I"),  # what the hook entry runs
) -> int:
    parser = _Parser(prog="simple-key", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", allow_abbrev=False, help="prepare everything; start here")
    key = commands.add_parser("key", allow_abbrev=False, help="save the real key, or replace it")
    key.add_argument("--remove", action="store_true", help="delete the saved key")
    guard = commands.add_parser(
        "guard", allow_abbrev=False, help="install or repair the guard that keeps agents off"
    )
    guard.add_argument("--remove", action="store_true", help="take the guard out again")
    ccg = commands.add_parser(
        "apply-ccg", allow_abbrev=False, help="choose the model for ccg's plain-language questions"
    )
    ccg.add_argument(
        "--model", required=True, choices=list(_PROVIDERS),
        help="haiku: Claude Haiku, which costs money; local: LM Studio, with no key",
    )  # fmt: skip
    commands.add_parser("check", allow_abbrev=False, help="say whether the guard is in order")
    limit = commands.add_parser(
        "limit", allow_abbrev=False, help="set or show the spending limits of hosted calls"
    )
    limit.add_argument("--run", metavar="US$", help="the most one model-bench run may spend")
    limit.add_argument(
        "--month", metavar="US$", help="the most all hosted calls of a calendar month may spend"
    )
    args = parser.parse_args(argv)
    environ = os.environ if environ is None else environ
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")
    try:
        try:
            os.getcwd()
        except FileNotFoundError:
            raise SimpleKeyError(
                "the folder you are in was deleted. Go to another one (`cd`)."
            ) from None
        if args.command == "check":
            return check_guard(_home(), environ, interpreter).show()
        refuse_in_agent_session(environ)
        require_terminal()
        if args.command == "setup":
            return setup(environ, interpreter)
        if args.command == "key":
            return remove_key() if args.remove else save_key(environ, interpreter)
        if args.command == "apply-ccg":
            return apply_ccg(args.model)
        if args.command == "limit":
            return set_limits(args.run, args.month)
        return remove_guard() if args.remove else install_guard(environ, interpreter)
    except (SimpleKeyError, AgentSessionRefused) as exc:
        print(f"simple-key: {_escaped(str(exc))}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nsimple-key: stopped. You can run the same command again.", file=sys.stderr)
        return 130
