"""`start_falkordb.sh`'s module-arg composition (K-098, `falkor-chat/docs/plans/graph-config-defaults-graph.md`
§5 Steps 1-3): the script builds the image's `FALKORDB_ARGS` from `config/falkordb.env`, which
REPLACES the image's own string, and `compose.yaml` must render the same string. Also the
published addresses of both: loopback, plus the Docker bridge gateway for 6379 (compose: only with
the opt-in overlay), never all interfaces.

The real script runs in a throwaway copy of the `falkor-chat/` tree with `docker` stubbed on
`PATH` (the stub records its `run` argv and answers `network inspect`), and `ip` stubbed too, so
no container starts and no FalkorDB is needed. With a log folder (GAL-F0080, plan
`docs/plans/dev-environment-switch.md` §3.2) the stub also keeps a list of containers; the
`real_image` tests at the end run throwaway containers with names, a volume and ports of their own. The compose tests call the real
`docker compose ... config`, which only renders the file (no daemon call); they skip when the `docker` CLI is absent.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]  # .../falkor-chat
_SCRIPT = _REPO_ROOT / "scripts" / "start_falkordb.sh"
_ENV_FILE = _REPO_ROOT / "config" / "falkordb.env"
_COMPOSE = _REPO_ROOT / "compose.yaml"
_COMPOSE_BRIDGE = _REPO_ROOT / "compose.bridge.yaml"

# The note's falkordb-dev values (§3, §4.1, §5 Step 1), as the image receives them.
_EXPECTED_ARGS = ("THREAD_COUNT 8 OMP_THREAD_COUNT 1 CACHE_SIZE 25 MAX_QUEUED_QUERIES 320 "
                  "QUERY_MEM_CAPACITY 67108864 ASYNC_DELETE yes TIMEOUT 1000 RESULTSET_SIZE 10000")
_IMAGE_ARGS = "MAX_QUEUED_QUERIES 25 TIMEOUT 1000 RESULTSET_SIZE 10000"
_DATA_DIR = "/var/lib/falkordb/data"

_DOCKER_STUB = f'''#!{sys.executable}
import json, os, sys
if sys.argv[1:4] == ["network", "inspect", "bridge"]:
    gateway = os.environ["STUB_GATEWAY"]
    if gateway == "<error>":
        sys.exit("Cannot connect to the Docker daemon")
    print(gateway + "\\n")
    sys.exit(0)
with open(os.environ["STUB_RECORD"], "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
if "STUB_CONTAINERS" in os.environ:  # id -> state, name, volume, port, started, ended, code, log
    path, verb, last = os.environ["STUB_CONTAINERS"], sys.argv[1], sys.argv[-1]
    have = json.load(open(path))
    if verb == "ps":
        if os.environ.get("STUB_PS_FAILS"):
            sys.exit("Cannot connect to the Docker daemon")
        for i, c in have.items():
            if c["volume"] == sys.argv[sys.argv.index("--filter") + 1].partition("=")[2]:
                print(i, c["state"], c["name"])
    elif verb == "create":
        have["n" * 64] = dict(state="created", name="new", volume="new")
        print("n" * 64)
    elif verb != "run" and last not in have:
        sys.exit("Error response from daemon: No such container: " + last)
    elif verb == "inspect":
        c = have[last]
        print(c.get("started", "0001-01-01T00:00:00Z"), c.get("ended", "0001-01-01T00:00:00Z"), c.get("code", 0),
              c["volume"] + ":/var/lib/falkordb/data", "127.0.0.1:" + c.get("port", "6379"))
    elif verb == "logs":
        print(have[last]["log"], flush=True)
        sys.exit(int(os.environ.get("STUB_LOGS_RC", "0")))
    elif verb == "rm":
        if have.pop(last)["state"] == "running":
            sys.exit("cannot remove: container is running")
    elif verb == "start":
        if os.environ.get("STUB_START_FAILS"):
            sys.exit("Error response from daemon: port is already allocated")
        print(last)
    json.dump(have, open(path, "w"))
'''

_SLEEP_STUB = "#!/bin/sh\nexit 0\n"

_IP_STUB = '''#!/bin/sh
[ "$STUB_HOST_ADDRS" = "<no ip>" ] && exit 127
n=0
for a in $STUB_HOST_ADDRS; do n=$((n+1)); echo "$n: if$n    inet $a scope global if$n"; done
'''


def _tree(tmp: Path, env_text: str | None = None) -> Path:
    root = tmp / "falkor-chat"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(_SCRIPT, root / "scripts" / "start_falkordb.sh")
    (root / "config").mkdir()
    if env_text is None:
        shutil.copy2(_ENV_FILE, root / "config" / "falkordb.env")
    elif env_text != "<absent>":
        (root / "config" / "falkordb.env").write_text(env_text)
    stub = tmp / "stubbin" / "docker"
    stub.parent.mkdir()
    stub.write_text(_DOCKER_STUB)
    ip = stub.parent / "ip"
    ip.write_text(_IP_STUB)
    sleep = stub.parent / "sleep"
    sleep.write_text(_SLEEP_STUB)
    for f in (stub, ip, sleep):
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    return root


def _run(tmp: Path, *args: str, env_text: str | None = None,
         **extra: str | None) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
    root = _tree(tmp, env_text)
    record = tmp / "record.jsonl"
    env = {"HOME": str(tmp), "PATH": f"{tmp / 'stubbin'}:/usr/bin:/bin",
           "STUB_RECORD": str(record), "STUB_GATEWAY": "172.17.0.1",
           "STUB_HOST_ADDRS": "127.0.0.1/8 192.168.0.25/24 172.17.0.1/16",
           "FALKORDB_LOG_DIR": "", **extra}
    env = {k: v for k, v in env.items() if v is not None}
    out = subprocess.run(["bash", str(root / "scripts" / "start_falkordb.sh"), *args],
                         env=env, capture_output=True, text=True, timeout=180)
    calls = ([json.loads(line) for line in record.read_text().splitlines()]
             if record.exists() else [])
    return out, calls


def _docker_run(out, calls) -> list[str]:
    assert out.returncode == 0, out.stdout + out.stderr
    assert len(calls) == 1 and calls[0][0] == "run", calls
    return calls[0]


def _flag(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


@pytest.mark.parametrize("mode", [("-d",), ()], ids=["detached", "foreground"])
def test_default_passes_the_env_file_string_in_both_branches(tmp_path, mode):
    argv = _docker_run(*_run(tmp_path, *mode))
    assert _flag(argv, "-e") == [f"FALKORDB_ARGS={_EXPECTED_ARGS}"]
    assert _flag(argv, "-v") == [f"falkordb-data:{_DATA_DIR}"]
    assert ("-d" in argv) == bool(mode)


_LOOPBACK = ["127.0.0.1:6379:6379", "127.0.0.1:3000:3000"]


@pytest.mark.parametrize("mode", [("-d",), ()], ids=["detached", "foreground"])
def test_publishes_loopback_and_bridge_gateway_only(tmp_path, mode):
    out, calls = _run(tmp_path, *mode)
    argv = _docker_run(out, calls)
    assert _flag(argv, "-p") == [*_LOOPBACK, "172.17.0.1:6379:6379"]
    assert "NOTE" not in out.stderr


def test_ipv4_gateway_is_used_when_the_bridge_lists_an_ipv6_one_first(tmp_path):
    argv = _docker_run(*_run(tmp_path, "-d", STUB_GATEWAY="fd00::1\n172.17.0.1"))
    assert _flag(argv, "-p") == [*_LOOPBACK, "172.17.0.1:6379:6379"]


def test_gateway_and_port_overrides_are_followed(tmp_path):
    argv = _docker_run(*_run(tmp_path, "-d", STUB_GATEWAY="10.9.0.1", STUB_HOST_ADDRS="10.9.0.1/24",
                             FALKORDB_PORT="6380", FALKORDB_WEB_PORT="3001"))
    assert _flag(argv, "-p") == ["127.0.0.1:6380:6379", "127.0.0.1:3001:3000",
                                 "10.9.0.1:6380:6379"]


@pytest.mark.parametrize("gateway, addrs", [
    ("172.17.0.1", "127.0.0.1/8 192.168.65.3/24"),
    ("172.17.0.1", "127.0.0.1/8 172.17.0.10/16"),
    ("172.17.0.1", "<no ip>"),
    ("", "127.0.0.1/8 172.17.0.1/16"),
    ("0.0.0.0", "127.0.0.1/8 172.17.0.1/16"),
    ("fd00::1", "127.0.0.1/8 172.17.0.1/16"),
    ("<error>", "127.0.0.1/8 172.17.0.1/16"),
], ids=["desktop-or-rootless", "prefix-of-another-address", "no-ip-command", "no-gateway",
        "wildcard-gateway", "ipv6-gateway", "inspect-fails"])
def test_unusable_gateway_falls_back_to_loopback_never_all_interfaces(tmp_path, gateway, addrs):
    out, calls = _run(tmp_path, "-d", STUB_GATEWAY=gateway, STUB_HOST_ADDRS=addrs)
    assert _flag(_docker_run(out, calls), "-p") == _LOOPBACK
    assert "publishing on 127.0.0.1 only" in out.stderr


def test_banner_echoes_module_args(tmp_path):
    out, _ = _run(tmp_path, "-d")
    assert f"Module args:             {_EXPECTED_ARGS}" in out.stdout


def test_thread_count_override_changes_only_that_token(tmp_path):
    argv = _docker_run(*_run(tmp_path, "-d", FALKORDB_THREAD_COUNT="4"))
    assert _flag(argv, "-e") == [
        "FALKORDB_ARGS=" + _EXPECTED_ARGS.replace("THREAD_COUNT 8", "THREAD_COUNT 4", 1)]


def test_module_args_override_wins_over_file(tmp_path):
    argv = _docker_run(*_run(tmp_path, "-d", FALKORDB_MODULE_ARGS="TIMEOUT 2000"))
    assert _flag(argv, "-e") == ["FALKORDB_ARGS=THREAD_COUNT 8 TIMEOUT 2000"]


def test_full_falkordb_args_used_as_is_without_env_file(tmp_path):
    argv = _docker_run(*_run(tmp_path, "-d", env_text="<absent>", FALKORDB_ARGS=_IMAGE_ARGS))
    assert _flag(argv, "-e") == [f"FALKORDB_ARGS={_IMAGE_ARGS}"]


def test_volume_override(tmp_path):
    argv = _docker_run(*_run(tmp_path, "-d", FALKORDB_VOLUME="/scratch/dir"))
    assert _flag(argv, "-v") == [f"/scratch/dir:{_DATA_DIR}"]


def test_env_file_override_path(tmp_path):
    other = tmp_path / "prod.env"
    other.write_text("FALKORDB_THREAD_COUNT=2\nFALKORDB_MODULE_ARGS=MAX_QUEUED_QUERIES 128\n")
    argv = _docker_run(*_run(tmp_path, "-d", FALKORDB_ENV_FILE=str(other)))
    assert _flag(argv, "-e") == ["FALKORDB_ARGS=THREAD_COUNT 2 MAX_QUEUED_QUERIES 128"]


@pytest.mark.parametrize("env_text, needle", [
    ("<absent>", "not found"),
    ("FALKORDB_THREAD_COUNT=8\n", "FALKORDB_MODULE_ARGS"),
    ("FALKORDB_MODULE_ARGS=TIMEOUT 1000\n", "FALKORDB_THREAD_COUNT"),
    ("FALKORDB_THREAD_COUNT=8\nFALKORDB_MODULE_ARGS=TIMEOUT 1000\nFALKORDB_PORT=6380\n",
     "unknown key 'FALKORDB_PORT'"),
], ids=["missing-file", "missing-module-args", "missing-thread-count", "unknown-key"])
def test_bad_env_file_fails_before_docker_run(tmp_path, env_text, needle):
    out, calls = _run(tmp_path, "-d", env_text=env_text)
    assert out.returncode != 0
    assert needle in out.stderr
    assert calls == []


def test_env_file_is_parsed_not_sourced(tmp_path):
    """`$(…)` is outside the env-file grammar: refused before `docker run`, and never executed."""
    marker = tmp_path / "pwned"
    text = f"FALKORDB_THREAD_COUNT=8\nFALKORDB_MODULE_ARGS=TIMEOUT 1000 $(touch {marker})"
    out, calls = _run(tmp_path, "-d", env_text=text)
    assert out.returncode != 0 and calls == [], out.stdout + out.stderr
    assert not marker.exists()


def test_subscript_injection_key_is_refused_unevaluated(tmp_path):
    marker = tmp_path / "pwned"
    text = f"a[$(touch {marker})]=1\nFALKORDB_THREAD_COUNT=8\nFALKORDB_MODULE_ARGS=TIMEOUT 1000\n"
    out, calls = _run(tmp_path, "-d", env_text=text)
    assert out.returncode != 0 and calls == [] and "unknown key" in out.stderr
    assert not marker.exists()


def test_crlf_env_file_is_tolerated(tmp_path):
    text = "# c\r\n\r\nFALKORDB_THREAD_COUNT=8\r\nFALKORDB_MODULE_ARGS=TIMEOUT 1000\r\n"
    argv = _docker_run(*_run(tmp_path, "-d", env_text=text))
    assert _flag(argv, "-e") == ["FALKORDB_ARGS=THREAD_COUNT 8 TIMEOUT 1000"]


def test_unreadable_env_file_says_not_readable(tmp_path):
    out, calls = _run(tmp_path, "-d", FALKORDB_ENV_FILE=str(tmp_path))  # a directory
    assert out.returncode != 0 and calls == []
    assert "not found or not readable" in out.stderr


def test_shipped_env_file_booleans_are_yes_no():
    """`ASYNC_DELETE 1` / `CMD_INFO 1` abort the server start (note §3.6): booleans are yes/no."""
    values = dict(line.split("=", 1) for line in _ENV_FILE.read_text().splitlines()
                  if line and not line.startswith("#"))
    tokens = values["FALKORDB_MODULE_ARGS"].split()
    pairs = dict(zip(tokens[::2], tokens[1::2]))
    for key in ("ASYNC_DELETE", "CMD_INFO"):
        if key in pairs:
            assert pairs[key] in ("yes", "no"), (key, pairs[key])


_docker = shutil.which("docker")
needs_compose = pytest.mark.skipif(_docker is None, reason="docker CLI not installed")


def _compose(*args: str, **extra: str) -> subprocess.CompletedProcess:
    env = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin:" + str(Path(_docker).parent),
           **extra}
    return subprocess.run([_docker, "compose", "-f", str(_COMPOSE), *args, "config",
                           "--format", "json"], cwd=_REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=60)


@needs_compose
def test_compose_renders_the_same_string_as_the_script(tmp_path):
    out = _compose("--env-file", str(_ENV_FILE))
    assert out.returncode == 0, out.stderr
    rendered = json.loads(out.stdout)["services"]["falkordb"]["environment"]["FALKORDB_ARGS"]
    script_argv = _docker_run(*_run(tmp_path, "-d"))
    assert f"FALKORDB_ARGS={rendered}" == _flag(script_argv, "-e")[0]
    assert rendered == _EXPECTED_ARGS


@needs_compose
@pytest.mark.parametrize("present, missing", [
    ({}, "FALKORDB_THREAD_COUNT"),
    ({"FALKORDB_MODULE_ARGS": "TIMEOUT 1000"}, "FALKORDB_THREAD_COUNT"),
    ({"FALKORDB_THREAD_COUNT": "8"}, "FALKORDB_MODULE_ARGS"),
], ids=["neither", "no-thread-count", "no-module-args"])
def test_compose_refuses_without_each_var(present, missing):
    """Each of the two variables is required on its own: no default ever lets compose start
    FalkorDB on a partial string."""
    out = _compose(**present)
    assert out.returncode != 0
    assert f"required variable {missing} is missing" in out.stderr
    assert "--env-file config/falkordb.env" in out.stderr


def _published(*args: str, **extra: str) -> list[tuple[str, str, str, int]]:
    out = _compose("--env-file", str(_ENV_FILE), *args, **extra)
    assert out.returncode == 0, out.stderr
    return sorted((name, p.get("host_ip", "<all>"), p["published"], p["target"])
                  for name, svc in json.loads(out.stdout)["services"].items()
                  for p in svc.get("ports", []))


@needs_compose
@pytest.mark.parametrize("ports", [("6379", "3000", "8000"), ("6380", "3001", "8001")],
                         ids=["defaults", "overrides"])
def test_compose_publishes_on_loopback_only(ports):
    db, web, server = ports
    env = {} if db == "6379" else {"FALKORDB_PORT": db, "FALKORDB_WEB_PORT": web,
                                   "FALKORCHAT_SERVER_PORT": server}
    assert _published(**env) == [("falkordb", "127.0.0.1", web, 3000),
                                 ("falkordb", "127.0.0.1", db, 6379),
                                 ("server", "127.0.0.1", server, 8000)]


@needs_compose
def test_compose_bridge_overlay_adds_only_the_given_address_for_6379():
    base = _published()
    with_bridge = _published("-f", str(_COMPOSE_BRIDGE), FALKORDB_BRIDGE_IP="172.17.0.1")
    assert sorted(set(with_bridge) - set(base)) == [("falkordb", "172.17.0.1", "6379", 6379)]
    assert set(base) < set(with_bridge)


@needs_compose
@pytest.mark.parametrize("env", [{}, {"FALKORDB_BRIDGE_IP": ""}], ids=["unset", "empty"])
def test_compose_bridge_overlay_refuses_without_an_address(env):
    out = _compose("--env-file", str(_ENV_FILE), "-f", str(_COMPOSE_BRIDGE), **env)
    assert out.returncode != 0
    assert "FALKORDB_BRIDGE_IP" in out.stderr


# Every grammar axis on which compose's dotenv reader and the script's reader could differ
# (review m2, `falkor-chat/docs/reviews/graph-config-defaults-impl.md`). Each shape must be either
# refused by the script before `docker run`, or rendered identically by both. "same" rows also
# guard against a reader so strict that it refuses legitimate files.
_T, _M = "FALKORDB_THREAD_COUNT", "FALKORDB_MODULE_ARGS"
_GRAMMAR_AXES = [
    ("plain", f"{_T}=8\n{_M}=TIMEOUT 1000 ASYNC_DELETE yes\n", "same"),
    ("comments-and-blank-lines", f"# a\n\n{_T}=8\n# b\n{_M}=TIMEOUT 1000\n", "same"),
    ("crlf-with-blank-and-comment", f"# a\r\n\r\n{_T}=8\r\n{_M}=TIMEOUT 1000\r\n", "same"),
    ("no-final-newline", f"{_T}=8\n{_M}=TIMEOUT 1000", "same"),
    ("dotted-and-dashed-words", f"{_T}=8\n{_M}=X 1.5 Y -1\n", "same"),
    ("repeated-key", f"{_T}=8\n{_M}=TIMEOUT 1000\n{_T}=4\n", "refuse"),
    ("double-quotes", f'{_T}=8\n{_M}="TIMEOUT 1000"\n', "refuse"),
    ("single-quotes", f"{_T}=8\n{_M}='TIMEOUT 1000'\n", "refuse"),
    ("inline-comment", f"{_T}=8 # cores\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("hash-in-word", f"{_T}=8\n{_M}=TIMEOUT 1000#x\n", "refuse"),
    ("dollar-var", f"{_T}=8\n{_M}=TIMEOUT $HOME\n", "refuse"),
    ("dollar-brace", f"{_T}=8\n{_M}=TIMEOUT ${{HOME}}\n", "refuse"),
    ("trailing-equals", f"{_T}=8\n{_M}=TIMEOUT 1000=\n", "refuse"),
    ("export-prefix", f"export {_T}=8\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("leading-whitespace-line", f"  {_T}=8\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("indented-comment", f"  # c\n{_T}=8\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("space-before-equals", f"{_T} =8\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("leading-space-in-value", f"{_T}= 8\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("trailing-space-in-value", f"{_T}=8 \n{_M}=TIMEOUT 1000\n", "refuse"),
    ("double-space-in-value", f"{_T}=8\n{_M}=TIMEOUT  1000\n", "refuse"),
    ("tab-in-value", f"{_T}=8\n{_M}=TIMEOUT\t1000\n", "refuse"),
    ("backslash", f"{_T}=8\n{_M}=TIMEOUT 1000\\\n", "refuse"),
    ("yaml-colon-form", f"{_T}: 8\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("no-equals", f"{_T}\n{_M}=TIMEOUT 1000\n", "refuse"),
    ("empty-value", f"{_T}=\n{_M}=TIMEOUT 1000\n", "refuse"),
]


@pytest.mark.parametrize("text, expect", [a[1:] for a in _GRAMMAR_AXES],
                         ids=[a[0] for a in _GRAMMAR_AXES])
def test_env_file_grammar_axis_refused_or_identical_to_compose(tmp_path, text, expect):
    out, calls = _run(tmp_path, "-d", env_text=text)
    if expect == "refuse":
        assert out.returncode != 0, f"accepted: {calls}"
        assert calls == []
        return
    argv = _docker_run(out, calls)
    if _docker is None:
        pytest.skip("docker CLI not installed: compose side of the parity check not run")
    env_file = tmp_path / "falkor-chat" / "config" / "falkordb.env"
    rendered = _compose("--env-file", str(env_file))
    assert rendered.returncode == 0, rendered.stderr
    value = json.loads(rendered.stdout)["services"]["falkordb"]["environment"]["FALKORDB_ARGS"]
    assert _flag(argv, "-e") == [f"FALKORDB_ARGS={value}"]


# With a log folder: the main database's own settings (GAL-F0080, FR-12).

_SAVE = "REDIS_ARGS=--save 300 1 60 10000"
_OLD, _NEW = "a" * 64, "n" * 64
_ENDED = dict(state="exited", name="falkordb-dev", volume="falkordb-data", code=139, log="crash report",
              started="2026-12-25T10:00:00.5Z", ended="2026-12-25T11:22:33.25Z")
_DEFAULT_DIR = ".local/state/graphmind-ai-lab/db-logs"


def _run_kept(tmp: Path, *args: str, have: dict | None = None, **extra: str):
    """HOME is the test's own folder, and the script sees only the stub: the live names stay words."""
    listing = tmp / "containers.json"
    listing.write_text(json.dumps(have or {}))
    out, calls = _run(tmp, *args, STUB_CONTAINERS=str(listing), **{"FALKORDB_LOG_DIR": None, **extra})
    return out, calls, json.loads(listing.read_text())


def _verbs(calls) -> list[str]:
    return [c[0] for c in calls]


@pytest.mark.parametrize("mode", [("-d",), ()], ids=["detached", "foreground"])
def test_with_a_log_folder_the_save_rule_is_set_and_the_container_is_kept(tmp_path, mode):
    out, calls, _ = _run_kept(tmp_path, *mode)
    assert out.returncode == 0, out.stderr
    argv = next(c for c in calls if c[0] == "create")
    assert _flag(argv, "-e") == [f"FALKORDB_ARGS={_EXPECTED_ARGS}", _SAVE]
    assert _flag(argv, "--log-opt") == ["max-size=5m", "max-file=2"]
    assert _flag(argv, "-v") == [f"falkordb-data:{_DATA_DIR}"]
    assert _flag(argv, "-p") == [*_LOOPBACK, "172.17.0.1:6379:6379"]
    assert "--rm" not in argv and ("-it" in argv) == (not mode)
    assert [c for c in calls if c[0] == "start"] == [["start", *([] if mode else ["-ai"]), _NEW]]
    if mode:
        assert out.stdout.splitlines()[-2:] == [
            _NEW, "Started in the background. Stop with the whole environment, saved first: "
                  "dev-env/dev-env stop (repo root)"]


@pytest.mark.parametrize("env", [
    {"FALKORDB_CONTAINER_NAME": "other"}, {"FALKORDB_VOLUME": "other"}, {"FALKORDB_LOG_DIR": ""},
], ids=["other-name", "other-volume", "switched-off"])
@pytest.mark.parametrize("mode", [("-d",), ()], ids=["detached", "foreground"])
def test_without_a_log_folder_the_command_is_the_plain_one(tmp_path, env, mode):
    out, calls, _ = _run_kept(tmp_path, *mode, **env)
    name, volume = env.get("FALKORDB_CONTAINER_NAME", "falkordb-dev"), env.get("FALKORDB_VOLUME", "falkordb-data")
    image = next(line for line in _SCRIPT.read_text().splitlines() if line.startswith("FALKORDB_IMAGE="))
    assert _docker_run(out, calls) == [
        "run", "--name", name, "-p", _LOOPBACK[0], "-p", _LOOPBACK[1], "-p", "172.17.0.1:6379:6379",
        "-e", f"FALKORDB_ARGS={_EXPECTED_ARGS}", "-v", f"{volume}:{_DATA_DIR}",
        "--rm", "-d" if mode else "-it", image.partition(":-")[2].rstrip('}"')]


def test_log_of_an_ended_run_is_kept_and_its_container_removed_by_id(tmp_path):
    out, calls, have = _run_kept(tmp_path, "-d", have={_OLD: _ENDED})
    assert out.returncode == 0, out.stderr
    kept = tmp_path / _DEFAULT_DIR / "2026-12-25T112233.25Z-aaaaaaaaaaaa-139.log"
    assert kept.read_text() == "crash report\n"
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert stat.S_IMODE(kept.parent.stat().st_mode) == 0o700
    assert os.listdir(kept.parent) == [kept.name]
    assert [c for c in calls if c[0] == "rm"] == [["rm", _OLD]]
    assert list(have) == [_NEW]
    assert str(kept) in out.stderr and "may be missing" in out.stderr


def test_the_log_is_private_before_its_first_byte(tmp_path):
    """The stub's `logs` looks at the file it writes to."""
    logs = tmp_path / "logs"
    spy = _DOCKER_STUB.replace('print(have[last]["log"], flush=True)',
                               'print(oct(os.fstat(1).st_mode & 0o777), flush=True)')
    assert spy != _DOCKER_STUB
    root = _tree(tmp_path)
    (tmp_path / "stubbin" / "docker").write_text(spy)
    (tmp_path / "containers.json").write_text(json.dumps({_OLD: _ENDED}))
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path / 'stubbin'}:/usr/bin:/bin", "STUB_GATEWAY": "",
           "STUB_HOST_ADDRS": "", "STUB_RECORD": str(tmp_path / "record"), "FALKORDB_LOG_DIR": str(logs),
           "STUB_CONTAINERS": str(tmp_path / "containers.json")}
    subprocess.run(["bash", "-c", 'umask 000; exec bash "$0" -d', str(root / "scripts/start_falkordb.sh")],
                   env=env, check=True, capture_output=True, timeout=30)
    (kept,) = logs.iterdir()
    assert kept.read_text() == "0o600\n"


def test_an_ordinary_stop_gives_no_notice(tmp_path):
    out, _, _ = _run_kept(tmp_path, "-d", have={_OLD: _ENDED | {"code": 0}})
    assert os.listdir(tmp_path / _DEFAULT_DIR) == ["2026-12-25T112233.25Z-aaaaaaaaaaaa-0.log"]
    assert out.returncode == 0 and "missing" not in out.stderr


def test_only_the_newest_logs_are_kept_and_other_files_stay(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    old = [f"2026-12-{d:02}T000000Z-bbbbbbbbbbbb-139.log" for d in range(1, 8)]
    for name in [*old, "2026-12-01T000000Z-cccccccccccc-0.log", "notes-139.log"]:
        (logs / name).write_text("x")
    out, _, _ = _run_kept(tmp_path, "-d", have={_OLD: _ENDED}, FALKORDB_LOG_DIR=str(logs))
    assert out.returncode == 0, out.stderr
    assert sorted(os.listdir(logs)) == sorted([
        *old[3:], "2026-12-25T112233.25Z-aaaaaaaaaaaa-139.log",
        "2026-12-01T000000Z-cccccccccccc-0.log", "notes-139.log"])


@pytest.mark.parametrize("why", ["folder", "docker-logs"])
def test_a_log_that_cannot_be_kept_never_stops_the_start(tmp_path, why):
    logs = tmp_path / "logs"
    if why == "folder":
        logs.write_text("a file in its place")
    out, calls, have = _run_kept(tmp_path, "-d", have={_OLD: _ENDED}, FALKORDB_LOG_DIR=str(logs),
                                 STUB_LOGS_RC="1" if why == "docker-logs" else "0")
    assert out.returncode == 0 and list(have) == [_NEW], out.stderr
    assert "could not be kept" in out.stderr
    assert why == "folder" or os.listdir(logs) == []


@pytest.mark.parametrize("change, needle", [
    ({}, "already running or starting"),
    ({"name": "stranger"}, f"docker stop -t 120 {_OLD}"),
    ({"port": "7777"}, f"docker stop -t 120 {_OLD}"),
    ({"state": "paused"}, f"docker unpause {_OLD}"),
], ids=["ours", "another-name", "another-port", "paused"])
def test_refuses_while_a_container_runs_on_the_volume(tmp_path, change, needle):
    have = {_OLD: _ENDED | {"state": "running"} | change}
    out, calls, after = _run_kept(tmp_path, "-d", have=have)
    assert out.returncode == 125 and needle in out.stderr, out.stderr
    assert after == have and not {"create", "start", "rm"} & set(_verbs(calls))


def test_refuses_when_docker_cannot_say(tmp_path):
    out, calls, _ = _run_kept(tmp_path, "-d", STUB_PS_FAILS="1")
    assert out.returncode == 125 and _verbs(calls) == ["ps"]


def test_a_never_started_container_is_waited_for_then_removed_by_id(tmp_path):
    have = {_OLD: {"state": "created", "name": "falkordb-dev", "volume": "falkordb-data"}}
    out, calls, after = _run_kept(tmp_path, "-d", have=have)
    assert out.returncode == 0 and list(after) == [_NEW], out.stderr
    assert _verbs(calls).index("rm") >= 15 and ["rm", _OLD] in calls
    assert not (tmp_path / _DEFAULT_DIR).exists()


def test_a_failed_start_leaves_no_container(tmp_path):
    out, calls, after = _run_kept(tmp_path, "-d", STUB_START_FAILS="1")
    assert out.returncode == 125 and "already allocated" in out.stderr
    assert after == {} and calls[-1] == ["rm", _NEW]


# On the real image, with throwaway containers.

_LIVE = {"falkordb-dev", "falkordb-data", "6379", "6390", "8200", "8000", "8300", "3000"}
_LIVE_STATE = Path.home() / ".local/state/graphmind-ai-lab"


def _free_port() -> str:
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            if str(s.getsockname()[1]) not in _LIVE:
                return str(s.getsockname()[1])


def _refuse_live(env: dict) -> None:
    for key in ("FALKORDB_CONTAINER_NAME", "FALKORDB_VOLUME", "FALKORDB_PORT", "FALKORDB_WEB_PORT"):
        if env.get(key, "") in _LIVE | {""}:
            raise RuntimeError(f"{key}={env.get(key)!r} is live, or would fall back to a live one")
    logs = Path(env.get("FALKORDB_LOG_DIR") or _LIVE_STATE).resolve()
    if logs.is_relative_to(_LIVE_STATE.resolve()):
        raise RuntimeError(f"{logs} is in the live state folder")


@pytest.mark.parametrize("change", [
    {"FALKORDB_CONTAINER_NAME": "falkordb-dev"}, {"FALKORDB_VOLUME": "falkordb-data"}, {"FALKORDB_PORT": "6379"},
    {"FALKORDB_WEB_PORT": ""}, {"FALKORDB_LOG_DIR": ""}, {"FALKORDB_LOG_DIR": str(_LIVE_STATE / "db-logs")}])
def test_the_real_image_tests_refuse_live_values(change):
    fine = {"FALKORDB_CONTAINER_NAME": "t", "FALKORDB_VOLUME": "t", "FALKORDB_PORT": "1", "FALKORDB_WEB_PORT": "2",
            "FALKORDB_LOG_DIR": "/nowhere"}
    _refuse_live(fine)
    with pytest.raises(RuntimeError):
        _refuse_live(fine | change)


def _image_is_here() -> bool:
    named = next(line for line in _SCRIPT.read_text().splitlines() if line.startswith("FALKORDB_IMAGE="))
    return _docker is not None and subprocess.run(
        [_docker, "image", "inspect", named.partition(":-")[2].rstrip('}"')], capture_output=True).returncode == 0


class _Throwaway:
    def __init__(self, tmp: Path):
        self.name, self.logs = f"start-falkordb-test-{uuid.uuid4().hex[:10]}", tmp / "db-logs"
        self.env = {**os.environ, "HOME": str(tmp), "FALKORDB_CONTAINER_NAME": self.name,
                    "FALKORDB_VOLUME": self.name, "FALKORDB_PORT": _free_port(),
                    "FALKORDB_WEB_PORT": _free_port(), "FALKORDB_LOG_DIR": str(self.logs)}

    def popen(self) -> subprocess.Popen:
        _refuse_live(self.env)
        return subprocess.Popen(["bash", str(_SCRIPT), "-d"], env=self.env, text=True, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def start(self) -> subprocess.CompletedProcess:
        p = self.popen()
        out, err = p.communicate(timeout=120)
        return subprocess.CompletedProcess(p.args, p.returncode, out, err)

    def docker(self, *args: str) -> str:
        return subprocess.run([_docker, *args], capture_output=True, text=True, timeout=120).stdout.strip()

    def cli(self, *args: str) -> str:
        return self.docker("exec", self.name, "redis-cli", *args)

    def ready(self) -> None:
        until = time.monotonic() + 90
        while self.cli("PING") != "PONG":
            assert time.monotonic() < until, "the database does not answer"
            time.sleep(0.3)

    def state(self) -> str:
        return self.docker("inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", self.name)

    def ended(self) -> str:
        until = time.monotonic() + 60
        while self.state().startswith("running") and time.monotonic() < until:
            time.sleep(0.3)
        return self.state()

    def crash(self) -> None:
        self.cli("GRAPH.QUERY", "g", "CREATE INDEX FOR (u:U) ON (u.key)")
        self.cli("GRAPH.CONSTRAINT", "CREATE", "g", "UNIQUE", "NODE", "U", "PROPERTIES", "1", "key")
        time.sleep(1)
        self.cli("GRAPH.QUERY", "g", "CREATE (:U {key:'set '})")
        assert self.ended() == "exited 139"


@pytest.fixture
def throwaway(tmp_path):
    if not _image_is_here():
        pytest.skip("Docker or the pinned FalkorDB image is not here")
    box = _Throwaway(tmp_path)
    yield box
    for found in box.docker("ps", "-aq", "--filter", f"volume={box.name}").split():
        box.docker("rm", "-f", found)
    box.docker("volume", "rm", box.name)


def test_real_image_a_crash_keeps_the_log_and_what_was_saved(throwaway):
    t = throwaway
    assert t.start().returncode == 0
    t.ready()
    assert t.cli("CONFIG", "GET", "save").splitlines()[1] == "300 1 60 10000"
    t.cli("CONFIG", "SET", "save", "2 1")  # the 5 minutes, shortened
    t.cli("SET", "saved", "1")
    until = time.monotonic() + 60
    while "rdb_changes_since_last_save:0" not in t.cli("INFO", "persistence"):
        assert time.monotonic() < until
        time.sleep(0.5)
    t.cli("CONFIG", "SET", "save", "300 1")
    assert t.cli("SET", "unsaved", "1") == "OK"
    t.crash()
    again = t.start()
    assert again.returncode == 0, again.stderr
    t.ready()
    assert (t.cli("GET", "saved"), t.cli("GET", "unsaved")) == ("1", "")
    (kept,) = t.logs.iterdir()
    assert kept.name.endswith("-139.log") and str(kept) in again.stderr
    assert "REDIS BUG REPORT START" in kept.read_text(errors="replace")
    # An ordinary stop, and two starts at once after it: one database, nothing lost, no notice.
    t.cli("SET", "late", "1")
    t.docker("stop", "-t", "60", t.name)
    pair = [t.popen(), t.popen()]
    said = [p.communicate(timeout=120)[1] for p in pair]
    assert 0 in [p.returncode for p in pair], said
    assert len(t.docker("ps", "-q", "--filter", f"volume={t.name}").split()) == 1
    t.ready()
    assert t.cli("GET", "late") == "1"
    assert not any("may be missing" in s for s in said)


def test_real_image_a_taken_port_blocks_no_later_start(throwaway):
    t = throwaway
    with socket.socket() as held:
        held.bind(("127.0.0.1", int(t.env["FALKORDB_PORT"])))
        held.listen()
        assert t.start().returncode == 125
        assert t.docker("ps", "-aq", "--filter", f"volume={t.name}") == ""
    assert t.start().returncode == 0


def test_real_image_only_the_save_rule_differs_from_the_plain_command(throwaway):
    t, found = throwaway, []
    for logs in (str(t.logs), ""):
        t.env["FALKORDB_LOG_DIR"] = logs
        if logs:
            started = t.start()
        else:  # switched off: the guard wants a folder, so the names are checked with one
            _refuse_live(t.env | {"FALKORDB_LOG_DIR": str(t.logs)})
            started = subprocess.run(["bash", str(_SCRIPT), "-d"], env=t.env, capture_output=True, text=True, timeout=120)
        assert started.returncode == 0, started.stderr
        t.ready()
        lines = t.cli("CONFIG", "GET", "*").split("\n")
        found.append(dict(zip(lines[::2], lines[1::2])))
        t.docker("rm", "-f", t.name)
    assert len(found[0]) > 100
    assert {k for k in found[0] | found[1] if found[0].get(k, "") != found[1].get(k, "")} == {"save"}
