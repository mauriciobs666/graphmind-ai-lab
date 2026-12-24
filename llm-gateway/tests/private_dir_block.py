"""Keeps tests away from the account's real private folder, `~/.config/llmgateway`
(docs/plans/simple-hosted-key.md §4). `conftest.py` installs it in the pytest process; a block there
does not reach child processes, so every launcher that starts the guard, a command or the broker
calls `install_in_child()` itself.

An audit hook sees every open, listing and change made from Python in the process, whichever module
makes it, and cannot be removed again.
"""

import os
import pwd
import sys

CHILD_EXIT = 97
_EVENTS = {
    "open",
    "os.listdir",
    "os.scandir",
    "os.mkdir",
    "os.remove",
    "os.rename",
    "os.rmdir",
    "os.link",
    "os.symlink",
    "os.chmod",
    "os.chown",
    "os.utime",
    "os.truncate",
    "sqlite3.connect",
}
violations: list[str] = []
_real_home = pwd.getpwuid(os.getuid()).pw_dir
_FOLDERS = {
    os.path.join(_real_home, ".config", "llmgateway"),
    os.path.realpath(os.path.join(_real_home, ".config", "llmgateway")),
}


def _inside(value: object) -> bool:
    try:
        path = os.fsdecode(value).removeprefix("file:")  # how SQLite may be given a path
        found = {os.path.abspath(path), os.path.realpath(path)}
    except (TypeError, ValueError, OSError):  # a file descriptor, a mode, an impossible path
        return False
    return any(p == folder or p.startswith(folder + "/") for p in found for folder in _FOLDERS)


def _install(on_violation) -> None:
    def hook(event: str, args: tuple) -> None:
        if event in _EVENTS:
            # What a new link points to is only text.
            for value in args[1:2] if event == "os.symlink" else args[:2]:
                if isinstance(value, (str, bytes, os.PathLike)) and _inside(value):
                    on_violation(f"{event} in the real private folder: {os.fsdecode(value)}")

    sys.addaudithook(hook)


def install_in_tests() -> None:
    def record(text: str) -> None:
        violations.append(text)  # code under test may swallow the exception
        raise PermissionError(text)

    _install(record)


def install_in_child() -> None:
    def die(text: str) -> None:
        os.write(2, f"{text}\n".encode())
        os._exit(CHILD_EXIT)  # a guard that swallowed an exception would look like a refusal

    _install(die)
