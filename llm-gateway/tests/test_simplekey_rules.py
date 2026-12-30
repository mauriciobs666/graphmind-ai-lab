"""`llmgateway.simplekey`: the key file, prices and confirmed content
(docs/plans/simple-hosted-key.md §3.1, §3.3). The rules ccg's
broker repeats come from `simple_key_cases.json`."""

import json
import os
import stat

import pytest
from simple_key_env import (  # noqa: F401
    CASES,
    OWNER,
    build_place,
    cases,
    chain,
    home,
    random_key,
    save_key,
)

from llmgateway import simplekey

HASH = "ab" * 32
OTHER_HASH = "cd" * 32


def test_the_fixed_values():
    assert simplekey.MODEL == CASES["model"]
    assert simplekey.ENDPOINT == CASES["endpoint"]
    assert simplekey.PRICE_VERSION == CASES["price_version"]
    assert simplekey.TEST_KEY_PREFIX == CASES["test_key"]["prefix"]


# --- the key file ---


def build_key_file(root, case, content):
    """The case's file; returns the path to read."""
    place = CASES["places"][case.get("place", "plain")]
    build_place(root, place)
    path, kind = root / place["key"], case.get("kind", "file")
    if kind in ("file", "symlink"):
        target = root / "target" if kind == "symlink" else path
        target.write_bytes(content.encode("latin-1"))
        target.chmod(int(case.get("mode", "0600"), 8))
        if kind == "symlink":
            path.symlink_to(target)
    elif kind == "dangling":
        path.symlink_to(root / "nothing")
    elif kind == "folder":
        path.mkdir(mode=0o700)
    elif kind == "fifo":
        os.mkfifo(path, 0o600)
    return path


def owned_by(monkeypatch, uid):
    """Every file's stat reports this owner."""
    real = os.fstat
    monkeypatch.setattr(os, "fstat", lambda fd: os.stat_result((*real(fd)[:4], uid, *real(fd)[5:])))


@pytest.mark.parametrize("case", cases("key_files"))
def test_key_file(case, tmp_path, monkeypatch):
    key = random_key(case.get("key_length", 40))
    pad = " " * case.get("pad_length", 0)
    content = case.get("content", "").replace("{key}", key).replace("{pad}", pad)
    path = build_key_file(tmp_path, case, content)
    if "owner" in case:
        owned_by(monkeypatch, {"other": os.getuid() + 1, "root": 0}[case["owner"]])
    if case["outcome"] == "ok":
        assert simplekey.read_key(path, environ=OWNER) == content.strip(" \t\r\n\v\f")
        return
    wanted = {"missing": simplekey.KeyMissing, "unsafe": simplekey.KeyUnsafe}[case["outcome"]]
    with pytest.raises(wanted) as error:
        simplekey.read_key(path, environ=OWNER)
    assert key not in chain(error.value) and str(error.value)


def test_the_key_and_the_record_are_where_the_table_says(home, monkeypatch):  # noqa: F811
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, str(home / "decoy"))
    assert simplekey.simple_dir() / "simple-mode.key" == home / CASES["paths"]["key"]
    assert simplekey.spend_path() == home / CASES["paths"]["record"]


def test_the_saved_key_is_the_default_and_is_read_again_each_time(home):  # noqa: F811
    first, second = random_key(), random_key()
    path = save_key(home, first)
    assert simplekey.read_key(environ=OWNER) == first
    save_key(home, second)
    assert simplekey.read_key(environ=OWNER) == second
    path.unlink()
    with pytest.raises(simplekey.KeyMissing, match="simple-key key"):
        simplekey.read_key(environ=OWNER)


@pytest.mark.parametrize("bad", [" b", "\n\u00e9", "x" * 5000])
def test_a_refused_file_leaves_none_of_its_text_in_the_local_variables(home, bad):  # noqa: F811
    key = random_key()
    save_key(home, key + bad)
    with pytest.raises(simplekey.KeyUnsafe) as error:
        simplekey.read_key(environ=OWNER)
    found = error.value.__traceback__
    while found := found.tb_next:
        assert key[:20] not in repr(found.tb_frame.f_locals)


def test_the_key_is_text_that_does_not_show_itself(home):  # noqa: F811
    key = random_key()
    save_key(home, key)
    got = simplekey.read_key(environ=OWNER)
    assert got == key and isinstance(got, str) and got.encode() == key.encode()
    for shown in (repr(got), repr(got[:30]), repr({"a": [got]}), f"{got!r}"):  # some cut it first
        assert key[:20] not in shown


def test_an_agent_session_cannot_read_the_key(home, monkeypatch):  # noqa: F811
    path = save_key(home, random_key())
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    with pytest.raises(simplekey.AgentSessionRefused):
        simplekey.read_key()
    with pytest.raises(simplekey.AgentSessionRefused):
        simplekey.read_key(path, environ={"CLAUDE_CODE_CHILD_SESSION": "1"})
    monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION")
    assert simplekey.read_key()


def test_a_run_that_an_agent_may_start_reads_the_key(home, monkeypatch):  # noqa: F811
    key = random_key()
    path = save_key(home, key)
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    assert simplekey.read_key(agent_may_run=True) == key
    assert simplekey.read_key(path, environ=dict(os.environ), agent_may_run=True) == key


# --- prices ---


@pytest.mark.parametrize("case", cases("prices"))
def test_cost(case):
    got = simplekey.cost_nanousd(case["input_tokens"], case["output_tokens"])
    assert got == case["cost_nanousd"] and type(got) is type(case["cost_nanousd"])


# --- confirmed content ---


def confirm(*args):
    simplekey.confirm_content(*args, environ=OWNER)


def confirmed_file(home):  # noqa: F811
    return home / ".config" / "llmgateway" / "simple" / "confirmed.json"


def test_only_the_confirmed_component_id_and_hash_are_confirmed(home):  # noqa: F811
    assert not simplekey.is_confirmed("model-bench", "pack-a", HASH)
    confirm("model-bench", "pack-a", HASH)
    confirm("model-bench", "pack-b", OTHER_HASH)
    confirm("other", "pack-c", HASH)
    assert simplekey.is_confirmed("model-bench", "pack-a", HASH)
    assert simplekey.is_confirmed("model-bench", "pack-b", OTHER_HASH)
    assert not simplekey.is_confirmed("model-bench", "pack-a", OTHER_HASH)
    assert not simplekey.is_confirmed("model-bench", "pack-c", HASH)
    assert not simplekey.is_confirmed("other", "pack-a", HASH)
    assert not simplekey.is_confirmed("model-bench", "pack-z", None)


def test_a_changed_pack_replaces_its_old_confirmation(home):  # noqa: F811
    confirm("model-bench", "pack-a", HASH)
    confirm("model-bench", "pack-a", OTHER_HASH)
    assert simplekey.is_confirmed("model-bench", "pack-a", OTHER_HASH)
    assert not simplekey.is_confirmed("model-bench", "pack-a", HASH)


def test_the_confirmations_are_private(home):  # noqa: F811
    confirm("model-bench", "pack-a", HASH)
    path = confirmed_file(home)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert os.listdir(path.parent) == ["confirmed.json"]


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", '"x"', '{"model-bench": []}', '{"model-bench": {"pack-a": null}}', "\xff"],
)
def test_an_unreadable_confirmation_confirms_nothing_and_can_be_replaced(home, text):  # noqa: F811
    path = confirmed_file(home)
    path.parent.mkdir(parents=True)
    path.write_bytes(text.encode("latin-1"))
    path.chmod(0o600)
    assert not simplekey.is_confirmed("model-bench", "pack-a", HASH)
    confirm("model-bench", "pack-a", HASH)
    assert simplekey.is_confirmed("model-bench", "pack-a", HASH)


def test_confirmations_others_can_write_or_that_are_a_link_do_not_count(home):  # noqa: F811
    confirm("model-bench", "pack-a", HASH)
    path = confirmed_file(home)
    path.chmod(0o620)
    assert not simplekey.is_confirmed("model-bench", "pack-a", HASH)
    path.chmod(0o600)
    moved = path.rename(home / "elsewhere.json")
    path.symlink_to(moved)
    assert not simplekey.is_confirmed("model-bench", "pack-a", HASH)
    confirm("model-bench", "pack-b", HASH)  # replaces the link, not what it points to
    assert not path.is_symlink() and "pack-b" not in moved.read_text()


def test_an_agent_cannot_confirm(home):  # noqa: F811
    with pytest.raises(simplekey.AgentSessionRefused):
        simplekey.confirm_content(
            "model-bench", "a", HASH, environ={"CLAUDE_CODE_CHILD_SESSION": "1"}
        )
    assert not confirmed_file(home).exists()


@pytest.mark.parametrize(
    "bad", [("", "a", HASH), ("m b", "a", HASH), ("m", "a\n", HASH), ("m", "a", HASH[:-1]),
            ("m", "a", HASH.upper()), ("m", "a", None)],
)  # fmt: skip
def test_a_malformed_confirmation_is_refused(home, bad):  # noqa: F811
    with pytest.raises(ValueError):
        confirm(*bad)
    assert not confirmed_file(home).exists()


def test_a_save_that_fails_leaves_no_copy_behind(home):  # noqa: F811
    confirmed_file(home).mkdir(parents=True)
    with pytest.raises(OSError):
        confirm("model-bench", "pack-a", HASH)
    assert os.listdir(confirmed_file(home).parent) == ["confirmed.json"]


def test_the_confirmation_file_shape(home):  # noqa: F811
    confirm("model-bench", "pack-a", HASH)
    assert json.loads(confirmed_file(home).read_text()) == {"model-bench": {"pack-a": HASH}}
