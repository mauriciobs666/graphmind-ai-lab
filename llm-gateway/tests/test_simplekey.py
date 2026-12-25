"""`llmgateway.simplekey`: where the private folder is, and the refusal inside agent sessions."""

import os
import pathlib
import pwd

import pytest

from llmgateway import simplekey


def test_the_folder_comes_from_the_password_database_and_not_from_home(monkeypatch):
    entry = pwd.struct_passwd(("o", "x", 1, 1, "", "/somewhere/owner", "/bin/sh"))
    asked = []
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: asked.append(uid) or entry)
    monkeypatch.setenv("HOME", "/decoy")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/decoy")
    assert simplekey.simple_dir() == pathlib.Path("/somewhere/owner/.config/llmgateway/simple")
    assert asked == [os.getuid()]


@pytest.mark.parametrize("value", ["1", "0", ""])
def test_an_agent_session_is_refused_whatever_the_value(value):
    with pytest.raises(simplekey.AgentSessionRefused, match="own terminal"):
        simplekey.refuse_in_agent_session({"PATH": "/bin", "CLAUDE_CODE_CHILD_SESSION": value})


def test_any_other_environment_passes_and_the_given_one_is_what_counts(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    assert simplekey.refuse_in_agent_session({"CLAUDECODE": "1"}) is None
