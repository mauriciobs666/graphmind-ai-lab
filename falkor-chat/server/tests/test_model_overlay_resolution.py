"""GAL-F0077: how the bring-up scripts pick `FALKORCHAT_MODEL_CONFIG` when the caller left
it unset, and what they refuse — `scripts/shlib/model_overlay.sh` (resolution) and
`scripts/check_model_overlay.py` (the check, over the real `falkorchat.modelconfig`), then
the entry scripts that call both, in the stub trees of the sibling script tests.

  1. explicit env var -> used as-is, never checked;
  2. else `$HOME/.config/graphmind-ai-lab/models.json` if anything is there -> checked, and
     refused when broken, never skipped;
  3. else the variable is unset, so `config.py`'s shipped default applies.

`HOME` always points at a tmp dir and the providers file is synthetic, so this machine's
own files are never read. No FalkorDB, no network. Expected messages are written out here
rather than read from the modules under test.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from test_opencode_config_resolution import Tree
from test_start_demo_script import _run_demo

_REPO_ROOT = Path(__file__).resolve().parents[2]  # .../falkor-chat
_HELPER = _REPO_ROOT / "scripts" / "shlib" / "model_overlay.sh"
_CHECK = _REPO_ROOT / "scripts" / "check_model_overlay.py"
_SHIPPED_PATH = _REPO_ROOT / "config" / "models.json"
_SHIPPED = json.loads(_SHIPPED_PATH.read_text())

EMBEDDER = "lmstudio/text-embedding-qwen3-embedding-0.6b"
MINISTRAL = "lmstudio/mistralai/ministral-3-3b"
REMEDY = "Fix it, remove it, or set FALKORCHAT_MODEL_CONFIG."
DUMMY_KEY = "sk-dummy-never-printed"

needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores permission bits")


@pytest.fixture()
def home(tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    return h


def _local(home: Path) -> Path:
    return home / ".config" / "graphmind-ai-lab" / "models.json"


def _add_local(home: Path, text: str = "{}") -> Path:
    path = _local(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ── the helper: resolution (T1-T3) ──────────────────────────────────────────────────

# What the caller is left with, then what a child process sees.
_REPORT = (
    'printf "%s|%s|" "$MODEL_OVERLAY_SOURCE" "${FALKORCHAT_MODEL_CONFIG-<unset>}"; '
    'bash -c \'printf "%s|%s" "${FALKORCHAT_MODEL_CONFIG-<unset>}" '
    '"${MODEL_OVERLAY_SOURCE-<unset>}"\''
)


def _bash(script: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; . "{_HELPER}"; {script}'],
        env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True, timeout=60)


def _resolve(home: Path | None, env_value: str | None = None,
             **env: str) -> subprocess.CompletedProcess:
    if home is not None:
        env["HOME"] = str(home)
    if env_value is not None:
        env["FALKORCHAT_MODEL_CONFIG"] = env_value
    return _bash(f"resolve_model_overlay; {_REPORT}", **env)


def _assert_env(out: subprocess.CompletedProcess, path: str) -> None:
    assert out.returncode == 0, out.stderr
    assert out.stdout == f"env|{path}|{path}|<unset>"
    assert out.stderr == f"INFO: model overlay: {path} (set by FALKORCHAT_MODEL_CONFIG)\n"


def _assert_local(out: subprocess.CompletedProcess, home: Path) -> None:
    path = _local(home)
    assert out.returncode == 0, out.stderr
    assert out.stdout == f"local|{path}|{path}|<unset>"
    assert out.stderr == f"INFO: model overlay: {path} (per-machine file)\n"


def _assert_shared(out: subprocess.CompletedProcess) -> None:
    assert out.returncode == 0, out.stderr
    assert out.stdout == "shared|<unset>|<unset>|<unset>"
    assert out.stderr == f"INFO: model overlay: {_SHIPPED_PATH} (shared default)\n"


def test_explicit_variable_wins_over_the_local_file(home):
    _add_local(home)
    _assert_env(_resolve(home, "/somewhere/explicit.json"), "/somewhere/explicit.json")


def test_explicit_variable_is_used_even_when_the_local_file_is_broken(home):
    _local(home).mkdir(parents=True)
    _assert_env(_resolve(home, "/somewhere/explicit.json"), "/somewhere/explicit.json")


def test_local_file_wins_over_the_shared_default(home):
    _add_local(home)
    _assert_local(_resolve(home), home)


def test_local_file_may_be_a_symlink(home, tmp_path):
    target = tmp_path / "dotfiles.json"
    target.write_text("{}")
    _local(home).parent.mkdir(parents=True)
    _local(home).symlink_to(target)
    _assert_local(_resolve(home), home)


@pytest.mark.parametrize("directory_exists", [False, True])
def test_no_local_file_leaves_the_variable_unset(home, directory_exists):
    if directory_exists:
        _local(home).parent.mkdir(parents=True)
    _assert_shared(_resolve(home))


def test_empty_variable_counts_as_unset(home):
    _assert_shared(_resolve(home, ""))
    _add_local(home)
    _assert_local(_resolve(home, ""), home)


def test_unexported_variable_reaches_children(home):
    script = ("FALKORCHAT_MODEL_CONFIG=/explicit.json; export -n FALKORCHAT_MODEL_CONFIG; "
              f"resolve_model_overlay; {_REPORT}")
    _assert_env(_bash(script, HOME=str(home)), "/explicit.json")


def test_inherited_source_is_replaced_and_not_passed_on(home):
    _assert_shared(_resolve(home, MODEL_OVERLAY_SOURCE="local"))


def test_xdg_config_home_is_ignored(home, tmp_path):
    decoy = tmp_path / "xdg" / "graphmind-ai-lab" / "models.json"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("{}")
    _assert_shared(_resolve(home, XDG_CONFIG_HOME=str(tmp_path / "xdg")))
    _add_local(home)
    _assert_local(_resolve(home, XDG_CONFIG_HOME=str(tmp_path / "xdg")), home)


def test_home_unset():
    _assert_env(_resolve(None, "/explicit.json"), "/explicit.json")
    _assert_shared(_resolve(None))


# ── the helper: a file that is there but unusable (T4) ──────────────────────────────

def _assert_helper_refuses(out: subprocess.CompletedProcess, home: Path, message: str) -> None:
    assert out.returncode == 1
    assert out.stdout == ""  # set -e stopped the caller
    assert out.stderr == (
        f"ERROR: per-machine model overlay {_local(home)}: {message}. {REMEDY}\n")


def _make_directory(path: Path) -> None:
    path.mkdir()


def _make_dangling_symlink(path: Path) -> None:
    path.symlink_to(path.parent / "gone.json")


@pytest.mark.parametrize(("make", "message"), [
    (_make_directory, "is not a regular file"),
    (_make_dangling_symlink, "is not a regular file"),
    (os.mkfifo, "is not a regular file"),
    (Path.touch, "is empty"),
], ids=["directory", "dangling-symlink", "special-file", "empty"])
def test_unusable_local_file_is_refused(home, make, message):
    _local(home).parent.mkdir(parents=True)
    make(_local(home))
    _assert_helper_refuses(_resolve(home), home, message)


@needs_permissions
def test_unreadable_local_file_is_refused(home):
    _add_local(home).chmod(0)
    _assert_helper_refuses(_resolve(home), home, "is not readable")


_ABOVE = pytest.mark.parametrize("above", [".config", ".config/graphmind-ai-lab"])


@_ABOVE
@pytest.mark.parametrize("make", [Path.touch, _make_dangling_symlink],
                         ids=["file", "dangling-symlink"])
def test_local_directory_that_is_not_a_directory_is_refused(home, make, above):
    directory = home / above
    directory.parent.mkdir(exist_ok=True)
    make(directory)
    _assert_helper_refuses(_resolve(home), home, f"{directory} is not a searchable directory")


@_ABOVE
@needs_permissions
def test_unsearchable_local_directory_is_refused(home, above):
    _add_local(home)
    directory = home / above
    directory.chmod(0o600)
    try:
        out = _resolve(home)
    finally:
        directory.chmod(0o700)
    _assert_helper_refuses(out, home, f"{directory} is not a searchable directory")


# ── the check (T5) ──────────────────────────────────────────────────────────────────

# Runs the real script with another shipped file in effect.
_WITH_SHIPPED = (
    "import runpy, sys; from pathlib import Path; from falkorchat import modelconfig; "
    "modelconfig.DEFAULT_MODEL_CONFIG_PATH = Path(sys.argv[1]); "
    "runpy.run_path(sys.argv[2], run_name='__main__')"
)


def _provider(**extra) -> dict:
    return {"npm": "@ai-sdk/openai-compatible",
            "options": {"baseURL": "http://127.0.0.1:1", "apiKey": DUMMY_KEY}, **extra}


class Machine:
    """A tmp `HOME` with a per-machine overlay and a synthetic providers file."""

    def __init__(self, home: Path):
        self.home = home
        self.overlay = _add_local(home, _SHIPPED_PATH.read_text())
        self.providers = home / "providers.json"
        self.write_providers({"lmstudio": _provider(), "hosted": _provider()})

    def write_providers(self, providers: dict) -> None:
        self.providers.write_text(json.dumps({"provider": providers}))

    def edit(self, change: Callable[[dict], object]) -> None:
        doc = copy.deepcopy(_SHIPPED)
        change(doc)
        self.overlay.write_text(json.dumps(doc))

    def check(self, *, shipped: Path | None = None, **env: str) -> subprocess.CompletedProcess:
        argv = [str(_CHECK)] if shipped is None else [
            "-c", _WITH_SHIPPED, str(shipped), str(_CHECK)]
        out = subprocess.run(
            [sys.executable, *argv], capture_output=True, text=True, timeout=60,
            env={"PATH": "/usr/bin:/bin", "HOME": str(self.home),
                 "FALKORCHAT_MODEL_CONFIG": str(self.overlay),
                 "FALKORCHAT_OPENCODE_CONFIG": str(self.providers), **env})
        assert out.stdout == ""
        assert DUMMY_KEY not in out.stderr
        assert "Traceback" not in out.stderr
        return out

    def assert_refused(self, message: str, **kwargs) -> str:
        """Exactly one ERROR line, about the overlay, starting with `message`."""
        out = self.check(**kwargs)
        assert out.returncode == 1, out.stderr
        assert out.stderr.startswith(
            f"ERROR: per-machine model overlay {self.overlay}: {message}"), out.stderr
        assert out.stderr.endswith(f". {REMEDY}\n")
        assert out.stderr.count("\n") == 1
        return out.stderr

    def assert_silent(self, **kwargs) -> None:
        out = self.check(**kwargs)
        assert (out.returncode, out.stderr) == (0, "")


@pytest.fixture()
def machine(home):
    return Machine(home)


def test_a_copy_of_the_shipped_file_passes_silently(machine):
    machine.assert_silent()


# rule 1

@pytest.mark.parametrize("content", [
    b"{", b'{"defaults": "\xff"}', b"[]", b'{"roles": {"r": {"models": []}}}',
], ids=["bad-json", "non-utf8", "not-an-object", "bad-role"])
def test_rule_1_overlay_cannot_be_loaded(machine, content):
    machine.overlay.write_bytes(content)
    machine.assert_refused("cannot be loaded: ")


# rule 2

@pytest.mark.parametrize("kind", sorted(_SHIPPED["defaults"]))
def test_rule_2_missing_kind(machine, kind):
    machine.edit(lambda d: d["defaults"].pop(kind))
    machine.assert_refused(
        f"missing defaults: {kind} (shipped: {_SHIPPED['defaults'][kind]}).")


def test_rule_2_lists_every_missing_kind(machine):
    def change(doc):
        del doc["defaults"]["guard"]
        doc["defaults"]["step"] = ""
    machine.edit(change)
    qwen = "lmstudio/qwen/qwen3-4b-2507"
    machine.assert_refused(
        f"missing defaults: step (shipped: {qwen}), guard (shipped: {qwen}).")


# rule 3

def test_rule_3_another_embedding_model(machine):
    machine.edit(lambda d: d["defaults"].update(embedding="lmstudio/other-embedder"))
    machine.assert_refused(f"embedding model must stay {EMBEDDER}")


def test_rule_3_a_role_does_not_stand_in_for_the_shipped_model(machine):
    def change(doc):
        doc["defaults"]["embedding"] = "emb"
        doc["roles"] = {"emb": {"models": [EMBEDDER]}}
    machine.edit(change)
    machine.assert_refused(f"embedding model must stay {EMBEDDER}")


def test_rule_3_shipped_role_must_keep_its_first_model(machine, tmp_path):
    def as_role(first: str) -> Callable[[dict], None]:
        def change(doc):
            doc["defaults"]["embedding"] = "emb"
            doc["roles"] = {"emb": {"models": [first]}}
        return change

    shipped = tmp_path / "shipped.json"
    doc = copy.deepcopy(_SHIPPED)
    as_role(EMBEDDER)(doc)
    shipped.write_text(json.dumps(doc))

    machine.edit(as_role(EMBEDDER))
    machine.assert_silent(shipped=shipped)
    machine.edit(as_role("lmstudio/other-embedder"))
    machine.assert_refused("embedding model must stay role emb", shipped=shipped)


# rule 4

@pytest.mark.parametrize("change", [
    lambda d: d["models"][EMBEDDER].update(dim=2560),
    lambda d: d["models"][EMBEDDER].update(dim=1024.0),  # the gateway drops a non-int dim
    lambda d: d["models"][EMBEDDER].update(dimensions=512),
    lambda d: d["models"].pop(EMBEDDER),
], ids=["dim", "dim-as-float", "extra-parameter", "entry-missing"])
def test_rule_4_embedding_settings_changed(machine, change):
    machine.edit(change)
    machine.assert_refused(f"embedding settings of {EMBEDDER} must stay")


@pytest.mark.parametrize(("key", "value"), [
    ("baseURL", "http://127.0.0.1:2/v1"), ("protocol", "anthropic")])
def test_rule_4_embedding_provider_overridden(machine, key, value):
    machine.edit(lambda d: d.update(providers={"lmstudio": {key: value}}))
    machine.assert_refused(f"embedding provider lmstudio: providers.lmstudio.{key} must stay")


def test_rule_4_covers_every_shipped_embedder(machine, tmp_path):
    # A workspace may be pinned to a shipped embedder that is not the default.
    def with_second(doc):
        doc["models"]["hosted/embedder-4b"] = {"dim": 2560}

    shipped = tmp_path / "shipped.json"
    doc = copy.deepcopy(_SHIPPED)
    with_second(doc)
    shipped.write_text(json.dumps(doc))

    machine.assert_refused("embedding settings of hosted/embedder-4b", shipped=shipped)

    def moved(doc):
        with_second(doc)
        doc["providers"] = {"hosted": {"baseURL": "http://127.0.0.1:2/v1"}}
    machine.edit(moved)
    machine.assert_refused("embedding provider hosted", shipped=shipped)


def test_rule_4_covers_the_default_embedder_without_a_shipped_dim(machine, tmp_path):
    shipped = tmp_path / "shipped.json"
    doc = copy.deepcopy(_SHIPPED)
    del doc["models"][EMBEDDER]["dim"]
    shipped.write_text(json.dumps(doc))

    machine.edit(lambda d: d.update(providers={"lmstudio": {"baseURL": "http://127.0.0.1:2/v1"}}))
    machine.assert_refused("embedding provider lmstudio", shipped=shipped)


# rule 5

def _undeclared_default(doc):
    doc["defaults"]["agent"] = "nowhere/chat"


def _undeclared_in_unused_role(doc):
    doc["roles"] = {"unused": {"models": ["hosted/chat", "nowhere/chat"]}}


def _unknown_role(doc):
    doc["defaults"]["agent"] = "no-such-role"


def _provider_without_base_url(doc):
    doc["providers"] = {"mine": {}}


def _unhashable_protocol(doc):
    doc["providers"] = {"mine": {"baseURL": "http://127.0.0.1:2", "protocol": ["x"]}}


@pytest.mark.parametrize(("change", "names"), [
    (_undeclared_default, "'nowhere'"),
    (_undeclared_in_unused_role, "'nowhere'"),
    (_unknown_role, "'no-such-role'"),
    (_provider_without_base_url, "'mine'"),
    (_unhashable_protocol, "TypeError"),
])
def test_rule_5_unusable_reference(machine, change, names):
    machine.edit(change)
    assert names in machine.assert_refused("unusable provider or reference: ")


def test_rule_5_blames_the_overlay_that_repairs_one_provider_and_breaks_another(machine):
    machine.write_providers({"lmstudio": _provider(), "hosted": {}})

    def change(doc):
        doc["providers"] = {"hosted": {"baseURL": "http://127.0.0.1:2"}, "mine": {}}
    machine.edit(change)
    assert "'mine'" in machine.assert_refused("unusable provider or reference: ")


# what a machine may change

def _chat_only(doc):
    doc["defaults"].update(agent="hosted/chat", extraction="hosted/chat")
    doc["models"]["hosted/chat"] = {"temperature": 1}


def _second_provider(doc):
    doc["providers"] = {"elsewhere": {"baseURL": "http://127.0.0.1:2/v1", "protocol": "openai"}}
    doc["defaults"]["agent"] = "elsewhere/chat"


def _embedding_timeout(doc):
    doc["models"][EMBEDDER]["timeout"] = 5


@pytest.mark.parametrize("change", [_chat_only, _second_provider, _embedding_timeout])
def test_allowed_change_passes_silently(machine, change):
    machine.edit(change)
    machine.assert_silent()


# the providers file's own faults

def _drop_ministral(doc):
    del doc["models"][MINISTRAL]


def _warning(machine: Machine) -> str:
    return (f"WARNING: per-machine model overlay {machine.overlay}: lacks shipped "
            f"models.{MINISTRAL}; those settings no longer apply")


def _env_key_unset(machine):
    machine.write_providers({"lmstudio": _provider(), "hosted": {
        "options": {"baseURL": "http://127.0.0.1:1", "apiKey": "{env:NO_SUCH_KEY}"}}})


def _key_file_not_utf8(machine):
    key_file = machine.home / "key"
    key_file.write_bytes(b"\xff")
    machine.write_providers({"lmstudio": _provider(), "hosted": {
        "options": {"baseURL": "http://127.0.0.1:1", "apiKey": f"{{file:{key_file}}}"}}})


@pytest.mark.parametrize(("break_it", "names"), [
    (lambda m: m.providers.unlink(), "could not be read"),
    (lambda m: m.providers.write_text("{"), "is not valid JSON"),
    (lambda m: m.providers.write_bytes(b'{"provider": "\xff"}'), "UnicodeDecodeError"),
    (_env_key_unset, "'NO_SUCH_KEY'"),
    (_key_file_not_utf8, "UnicodeDecodeError"),
], ids=["missing", "malformed", "non-utf8", "unset-env", "non-utf8-key-file"])
def test_broken_providers_file_is_a_note_and_the_warning_survives(machine, break_it, names):
    machine.edit(_drop_ministral)
    break_it(machine)
    out = machine.check()
    assert out.returncode == 0, out.stderr
    note, warning = out.stderr.splitlines()
    assert note.startswith(f"NOTE: providers file {machine.providers}: ")
    assert names in note
    assert warning == _warning(machine)


def test_providers_variable_unset_is_a_note(machine):
    out = machine.check(FALKORCHAT_OPENCODE_CONFIG="")
    assert (out.returncode, out.stderr) == (
        0, "NOTE: providers file (none): FALKORCHAT_OPENCODE_CONFIG is not set\n")


def test_providers_file_without_the_embedding_provider_is_refused(machine):
    machine.write_providers({"hosted": _provider()})
    out = machine.check()
    assert out.returncode == 1
    assert out.stderr.startswith(
        f"ERROR: providers file {machine.providers}: does not declare lmstudio")
    assert out.stderr.count("\n") == 1


def test_keys_from_the_environment_are_never_printed(machine):
    machine.write_providers({
        "lmstudio": {"options": {"baseURL": "http://127.0.0.1:1", "apiKey": "{env:THE_KEY}"}},
        "hosted": {"options": {"baseURL": "not-a-url", "apiKey": "{env:THE_KEY}"}}})
    out = machine.check(THE_KEY=DUMMY_KEY)  # check() asserts the key is absent
    assert out.returncode == 0, out.stderr
    assert out.stderr.startswith("NOTE: providers file ") and "not-a-url" in out.stderr


# shipped entries the overlay lacks

def test_missing_shipped_model_settings_warn(machine):
    machine.edit(_drop_ministral)
    out = machine.check()
    assert (out.returncode, out.stderr) == (0, _warning(machine) + "\n")


def test_missing_shipped_roles_and_providers_warn(machine, tmp_path):
    shipped = tmp_path / "shipped.json"
    shipped.write_text(json.dumps({
        **_SHIPPED, "roles": {"judge": {"models": ["hosted/chat"]}},
        "providers": {"hosted": {"baseURL": "http://127.0.0.1:2"}}}))
    out = machine.check(shipped=shipped)
    assert out.returncode == 0, out.stderr
    assert "lacks shipped roles.judge, providers.hosted;" in out.stderr


@pytest.mark.parametrize("content", ["{", "{}"], ids=["bad-json", "no-embedding-default"])
def test_unloadable_shipped_file_is_named(machine, tmp_path, content):
    shipped = tmp_path / "shipped.json"
    shipped.write_text(content)
    out = machine.check(shipped=shipped)
    assert out.returncode == 1
    assert out.stderr.startswith(f"ERROR: shipped model overlay {shipped}: ")
    assert out.stderr.count("\n") == 1


# ── the two halves together ─────────────────────────────────────────────────────────

def _resolve_and_check(machine: Machine, **env: str) -> subprocess.CompletedProcess:
    return _bash(
        f'resolve_model_overlay; cd /; check_model_overlay "{sys.executable}"; echo reached',
        HOME=str(machine.home), FALKORCHAT_OPENCODE_CONFIG=str(machine.providers), **env)


def test_a_good_local_file_lets_the_caller_continue(machine):
    out = _resolve_and_check(machine)
    assert (out.returncode, out.stdout) == (0, "reached\n"), out.stderr


def test_a_refused_local_file_stops_the_caller(machine):
    machine.overlay.write_text("{")
    out = _resolve_and_check(machine)
    assert (out.returncode, out.stdout) == (1, "")
    assert f"ERROR: per-machine model overlay {machine.overlay}: cannot be loaded" in out.stderr


def test_an_explicit_overlay_is_not_checked(machine, tmp_path):
    broken = tmp_path / "explicit.json"
    broken.write_text("{")
    out = _resolve_and_check(machine, FALKORCHAT_MODEL_CONFIG=str(broken))
    assert (out.returncode, out.stdout) == (0, "reached\n"), out.stderr


def test_the_shared_default_is_not_checked(machine):
    machine.overlay.unlink()
    script = 'resolve_model_overlay; check_model_overlay /no/such/python; echo reached'
    out = _bash(script, HOME=str(machine.home))
    assert (out.returncode, out.stdout) == (0, "reached\n"), out.stderr


# ── the entry scripts, in a stubbed tree copy (T6-T7) ───────────────────────────────

# The last process each script starts.
_LAST_CALL = {
    "ensure_demo_models.sh": "python ensure_demo_models.py",
    "start_agent_team.sh": "uvicorn",
    "start_demo.sh": "uvicorn",
    "start_server.sh": "uvicorn",
}
_every_script = pytest.mark.parametrize("script", sorted(_LAST_CALL))
_CHECK_CALL = "python check_model_overlay.py"


def _launch(script: str, home: Path, **env: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """Run `script` with every callee stubbed; the recorded calls, in order."""
    if script == "start_demo.sh":
        return _run_demo(home, **env)
    tree = Tree(home, script)
    return tree.run(home, "/explicit/opencode.json", **env), tree.calls()


def _names(calls: list[dict]) -> list[str]:
    """`<stub>`, or `python <script>` when the venv's python was given one."""
    return [" ".join([c["argv0"], *(Path(a).name for a in c["args"][:1] if a.endswith(".py"))])
            for c in calls]


@_every_script
def test_every_child_sees_the_local_file(script, home):
    path = _add_local(home)
    out, calls = _launch(script, home)
    assert out.returncode == 0, out.stdout + out.stderr
    assert _names(calls)[-1] == _LAST_CALL[script]
    assert {c["overlay"] for c in calls} == {str(path)}
    assert _names(calls).count(_CHECK_CALL) == 1
    assert f"INFO: model overlay: {path} (per-machine file)" in out.stderr


@_every_script
def test_every_child_sees_an_explicit_overlay_instead(script, home):
    _add_local(home)
    out, calls = _launch(script, home, FALKORCHAT_MODEL_CONFIG="/explicit/models.json")
    assert out.returncode == 0, out.stdout + out.stderr
    assert _names(calls)[-1] == _LAST_CALL[script]
    assert {c["overlay"] for c in calls} == {"/explicit/models.json"}
    assert _CHECK_CALL not in _names(calls)


@_every_script
def test_no_child_sees_an_overlay_without_a_local_file(script, home):
    out, calls = _launch(script, home, FALKORCHAT_MODEL_CONFIG="")
    assert out.returncode == 0, out.stdout + out.stderr
    assert _names(calls)[-1] == _LAST_CALL[script]
    assert {c["overlay"] for c in calls} == {None}


@_every_script
def test_a_failed_check_stops_before_anything_pins_seeds_or_loads(script, home):
    _add_local(home)
    out, calls = _launch(script, home, STUB_RC_python="1")
    assert out.returncode != 0
    # Only the venv steps ran, and the check was the last of them.
    assert _names(calls)[-1] == _CHECK_CALL, out.stdout + out.stderr
    assert set(_names(calls)) <= {"pip", "python", _CHECK_CALL}


@_every_script
def test_an_unusable_local_file_stops_before_anything_runs(script, home):
    _local(home).mkdir(parents=True)
    out, calls = _launch(script, home)
    assert (out.returncode, calls) == (1, [])
    assert "is not a regular file" in out.stderr


@pytest.mark.parametrize(("env", "warned"), [
    ({}, False), ({"FALKORCHAT_MODEL_CONFIG": "/explicit/models.json"}, True)])
def test_agent_team_warns_only_about_an_unchecked_overlay(home, env, warned):
    _add_local(home)
    out, _ = _launch("start_agent_team.sh", home, **env)
    assert ("WARNING: FALKORCHAT_MODEL_CONFIG is set" in out.stderr) is warned
