"""Helpers of the simple key mode's tests: the shared case table, a private home, random keys."""

import json
import os
import pathlib
import pwd
import secrets
import string

import pytest

CASES = json.loads((pathlib.Path(__file__).parent / "simple_key_cases.json").read_text("utf-8"))
OWNER = {}  # an environment that is not an agent's


def cases(section):
    return [pytest.param(c, id=str(c.get("name", i))) for i, c in enumerate(CASES[section])]


def build_place(root, place):
    """The folders, files and links of a case of the table."""
    for name in place.get("folders", ()):
        (root / name).mkdir(parents=True)
    for name, text in place.get("files", {}).items():
        (root / name).write_text(text)
    for name, target in place.get("links", {}).items():
        (root / name).symlink_to(root / target)


def random_key(length=40):
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(length))


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The account's home, by the password database, is a private folder."""
    folder = tmp_path / "home"
    folder.mkdir()
    use_home(monkeypatch, folder)
    return folder


def save_key(home, key, *, mode=0o600):
    path = home / CASES["paths"]["key"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n")
    path.chmod(mode)
    return path


ROOMY = 10**15  # a limit no test of something else comes near


def save_limits(home, *, run=ROOMY, month=ROOMY, mode=0o600):
    """The limits file of a home, without which no hosted call is sent."""
    path = home / CASES["paths"]["limits"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_nanousd": run, "month_nanousd": month}))
    path.chmod(mode)
    return path


def use_home(monkeypatch, folder):
    """The password database gives `folder` as the account's home."""
    real = pwd.getpwuid(os.getuid())
    entry = pwd.struct_passwd((*real[:5], str(folder), real[6]))
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: entry)


@pytest.fixture
def limited(tmp_path_factory, monkeypatch):
    """A home of its own, outside `tmp_path`, whose limits let a call through."""
    folder = tmp_path_factory.mktemp("account")
    save_limits(folder)
    use_home(monkeypatch, folder)
    return folder


def chain(error):
    """Every text an exception and what it was raised from can show."""
    seen, texts = set(), []
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        texts += [str(error), repr(error), repr(vars(error))]
        error = error.__cause__ or error.__context__
    return "\n".join(texts)
