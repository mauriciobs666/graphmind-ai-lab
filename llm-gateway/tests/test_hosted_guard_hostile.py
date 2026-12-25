"""Hostile and huge input: the hosted-key guard answers well inside the hook's 10 s limit.
A guard that runs into the limit blocks the call, so slowness is a false refusal."""

import time

import pytest
from hosted_guard_harness import assert_allowed, assert_refused, judge, make_home

# The hook's limit is 10 s. The guard stops judging after 2 s and then searches the plain text; the
# rest is process start and a loaded machine, so this is not a figure to tighten.
LIMIT_S = 8.0
KEY_FILE = "~/.config/llmgateway/simple/x"
KEY_USE = "cat ~/.config/llmgateway/simple/x"

HOSTILE = {
    "a very long line": "echo " + "x" * 5_000_000,
    "a very long path": "cat " + "/a" * 1_000_000,
    "many arguments": "ls " + " ".join(f"dir{i}/file{i}" for i in range(100_000)),
    "many commands": "true; " * 200_000 + "true",
    "deep parentheses": "(" * 100_000 + ")" * 100_000,
    "deep substitutions": "echo " + "$(echo " * 5_000 + ")" * 5_000,
    "deep braces": "echo " + "{a," * 100_000 + "}" * 100_000,
    "exploding braces": "echo " + "{a,b}" * 60,
    "open braces": "echo " + "{" * 200_000,
    "wide glob": "cat " + "/*" * 200_000,
    "stars in one name": "cat ~/.config/" + "*l" * 200_000 + "*",
    "many wide globs": "cat " + "/**/**/**/**/x " * 50_000,
    "doubling variable": "A=xxxxxxxxxx; " + "A=$A$A; " * 60 + "echo $A",
    "doubling choices": "A=x; " + "true && A=$A$RANDOM; " * 40 + "echo $A$A$A",
    "nested loops": "for a in {1..9}{1..9}; do " * 30 + "true; " + "done; " * 30,
    "function calling itself": "f() { f; f; }; f",
    "nested shells": "bash -c " * 5_000 + "x",
    "many wrappers": "env " * 100_000 + "x",
    "unfinished quotes": "echo '" * 100_001,
    "here-documents": "cat <<A\nA\n" * 50_000,
    "backslashes": "echo " + "\\" * 1_000_001,
    "control characters": "cat a\0b \x01 " + "\0" * 10_000,
    "background lists": "(sleep 1 & " * 5_000 + ")" * 5_000,
    "long pipelines of text programs": "find docs" + " | sort -u" * 50_000,
    "code with many assignments": "python3 - <<'E'\n"
    + "".join(f"a{i} = Path.home() / a{i - 1}\n" for i in range(5_000))
    + "E",
    "code that doubles": "python3 - <<'E'\na = Path.home()\n"
    + "".join(f"a = [a, a, a, a, {i}]\nb{i} = Path.home() / a / a / a\n" for i in range(3_000))
    + "E",
    "code in one long line": "python3 - <<'E'\n" + "a=Path.home()," * 14_000 + "\nE",
    "very long code": "python3 - <<'E'\n" + "h = Path.home()\nh / 'x'\n" * 200_000 + "E",
}


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return make_home(tmp_path_factory.mktemp("guard"))


def timed(home, command, record_property):
    started = time.monotonic()
    verdict = judge(home, "Bash", {"command": command}, home / "prg/lab")
    took = time.monotonic() - started
    record_property("wall_s", round(took, 2))
    assert took < LIMIT_S, f"{took:.1f} s"
    return verdict


@pytest.mark.parametrize("name", HOSTILE)
def test_hostile_text_is_judged_in_time(home, name, record_property):
    assert_allowed(timed(home, HOSTILE[name], record_property))


@pytest.mark.parametrize("name", HOSTILE)
def test_the_folder_is_still_seen_beside_it(home, name, record_property):
    verdict = timed(home, KEY_USE + "\n" + HOSTILE[name], record_property)
    assert_refused(verdict, "private folder")


def test_a_wide_glob_never_lists_the_disk(home, tmp_path):
    """Folders that cannot be listed do not matter: the glob is compared, not expanded."""
    folder = tmp_path / "closed"
    folder.mkdir()
    folder.chmod(0)
    try:
        verdict = judge(home, "Bash", {"command": f"cat {folder}/*/*"}, tmp_path)
    finally:
        folder.chmod(0o700)
    assert_allowed(verdict)


def test_a_long_program_after_long_code_is_still_judged(home):
    """Following assignments in code must not use up the time for the rest of the command."""
    code = "h = Path.home()  # llmgateway .claude\n" + "x = h / 'docs' / 'a file name'\n" * 2_000
    command = f"python3 - <<'E'\n{code}E\n"
    assert_allowed(judge(home, "Bash", {"command": command}, home / "prg/lab"))
    after = command + "llm-gateway/bin/simple-key key"
    assert_refused(judge(home, "Bash", {"command": after}, home / "prg/lab"), "simple-key")


@pytest.mark.parametrize(
    "strings", [["/a" * 2_000] * 1_000, ["a"] * 200_000, ["x y" * 1_000] * 5_000, ["x" * 5_000_000]]
)
def test_a_file_tool_with_much_text_is_answered_in_time(home, strings, record_property):
    """It may be refused for its size, never answered late or let through with the key in it."""
    for given, right in (({"files": strings}, (0, 2)), ({"files": [*strings, KEY_FILE]}, (2,))):
        started = time.monotonic()
        verdict = judge(home, "SendUserFile", given, home / "prg/lab")
        took = time.monotonic() - started
        record_property("wall_s", round(took, 2))
        assert took < LIMIT_S, f"{took:.1f} s"
        assert verdict.status in right, verdict
