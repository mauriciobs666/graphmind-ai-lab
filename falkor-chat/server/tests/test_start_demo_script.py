"""`start_demo.sh`: the shop's model must be chosen and is shown, and the number of concurrent
turns follows from it (K-078 RCA DEF-1; cyber-storefront plan §3.8). A caller's own number wins.

The real script runs end-to-end in a throwaway copy of the `falkor-chat/` tree, the same
way `test_opencode_config_resolution.py` drives it: every callee (sibling scripts, the
venv's `pip`/`python`/`uvicorn`, `redis-cli`, `salesperson/build.sh`) is a stub, and the uvicorn
stub records the env it was exec'd with. No FalkorDB, no LM Studio, no network, no real
venv; never touches `reference`.
"""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from falkorchat.proof_defs import SALESPERSON_DEF

_REPO_ROOT = Path(__file__).resolve().parents[2]  # .../falkor-chat
_SCRIPTS = _REPO_ROOT / "scripts"

_RECORD_ENV = f'''#!{sys.executable}
import json, os, sys
with open(os.environ["STUB_RECORD"], "a") as fh:
    fh.write(json.dumps({{"argv0": os.path.basename(sys.argv[0]),
                         "turn_workers": os.environ.get("FALKORCHAT_STOREFRONT_TURN_WORKERS"),
                         "agent_name": os.environ.get("FALKORCHAT_AGENT_NAME"),
                         "overlay": os.environ.get("FALKORCHAT_MODEL_CONFIG"),
                         "trigger": os.environ.get("FALKORCHAT_TRIGGER_DEF_VERSION"),
                         "ws": os.environ.get("FALKORCHAT_WS_ID"),
                         "db": [os.environ.get("FALKORDB_HOST"), os.environ.get("FALKORDB_PORT")],
                         "opencode": os.environ.get("FALKORCHAT_OPENCODE_CONFIG"),
                         "args": sys.argv[1:]}}) + "\\n")
if sys.argv[0].endswith("set_shop_model.sh"):
    print(os.environ.get("STUB_SHOP_MODEL", "model=lmstudio/m\\nturn_workers=2"))
sys.exit(int(os.environ.get("STUB_RC_" + os.path.basename(sys.argv[0]).replace(".", "_"), "0")))
'''

# PONG for the readiness pings; echoing the args back satisfies step 5's Agent check,
# which greps the query output for the agent id (present in the CYPHER parameter).
_REDIS_CLI = '#!/bin/sh\necho PONG\necho "$*"\n'

_CALLEES = ("start_falkordb.sh", "ensure_demo_models.sh", "create_workspace.sh",
            "seed_demo.sh", "seed_catalog.sh", "verify_catalog.sh",
            "seed_salesperson.sh", "verify_salesperson.sh", "set_shop_model.sh")


def _exe(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _run_demo(tmp: Path, **extra: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
    root = tmp / "falkor-chat"
    shutil.copytree(_SCRIPTS / "shlib", root / "scripts" / "shlib")
    shutil.copy2(_SCRIPTS / "start_demo.sh", root / "scripts" / "start_demo.sh")
    (root / "config").mkdir()
    (root / "config" / "logging.json").write_text("{}")
    for callee in _CALLEES:
        _exe(root / "scripts" / callee, _RECORD_ENV)
    venv = root / "server" / ".venv" / "bin"
    for tool in ("pip", "python", "uvicorn"):
        _exe(venv / tool, _RECORD_ENV)
    spa = tmp / "salesperson"  # the script's default SALESPERSON_DIR (<repo-root>/salesperson)
    _exe(spa / "build.sh", "#!/bin/sh\nexit 0\n")
    (spa / "dist").mkdir()
    (spa / "dist" / "index.html").write_text("<html></html>")
    stubbin = tmp / "stubbin"
    _exe(stubbin / "redis-cli", _REDIS_CLI)
    record = tmp / "record.jsonl"
    env = {"HOME": str(tmp), "PATH": f"{stubbin}:/usr/bin:/bin",
           "STUB_RECORD": str(record),
           "FALKORCHAT_OPENCODE_CONFIG": "/explicit/opencode.json", **extra}
    out = subprocess.run(["bash", str(root / "scripts" / "start_demo.sh")], env=env,
                         capture_output=True, text=True, timeout=60)
    calls = ([json.loads(line) for line in record.read_text().splitlines()]
             if record.exists() else [])
    return out, calls


def _uvicorn_turn_workers(out, calls) -> str | None:
    seen = [c["turn_workers"] for c in calls if c["argv0"] == "uvicorn"]
    assert seen, f"uvicorn never ran: {calls}\n{out.stdout}\n{out.stderr}"
    return seen[-1]


def test_start_demo_asks_which_model_answers_in_its_own_workspace(tmp_path):
    out, calls = _run_demo(tmp_path, FALKORCHAT_WS_ID="shop2", FALKORDB_PORT="7000")
    names = [c["argv0"] for c in calls]
    [asked] = [c for c in calls if c["argv0"] == "set_shop_model.sh"]
    assert asked["args"] == ["--check"]
    assert (asked["ws"], asked["db"]) == ("shop2", ["127.0.0.1", "7000"])
    assert asked["opencode"] == "/explicit/opencode.json"
    ensured = calls[names.index("ensure_demo_models.sh")]
    assert (ensured["ws"], ensured["db"]) == (asked["ws"], asked["db"])
    assert names.index("set_shop_model.sh") < names.index("ensure_demo_models.sh")


@pytest.mark.parametrize("workers", ["2", "4"])
def test_the_model_is_shown_and_decides_the_turn_workers(tmp_path, workers):
    out, calls = _run_demo(tmp_path, STUB_SHOP_MODEL=f"model=some/x\nturn_workers={workers}")
    assert out.returncode == 0, out.stdout + out.stderr
    assert _uvicorn_turn_workers(out, calls) == workers
    assert out.stdout.count("some/x") == 2          # at its step, and in the summary
    assert f"Turn workers: {workers} " in out.stdout


@pytest.mark.parametrize("ensure", ["1", "0"])
@pytest.mark.parametrize("refusal", [
    {"STUB_RC_set_shop_model_sh": "1"},
    {"STUB_SHOP_MODEL": ""}, {"STUB_SHOP_MODEL": "model=\nturn_workers=2"},
    {"STUB_SHOP_MODEL": "model=some/x"},
])
def test_start_demo_stops_without_a_usable_model(tmp_path, refusal, ensure):
    out, calls = _run_demo(tmp_path, DEMO_ENSURE_MODELS=ensure, **refusal)
    assert out.returncode == 1, out.stdout
    assert "the shop's model" in out.stderr
    assert {c["argv0"] for c in calls} <= {"pip", "python", "set_shop_model.sh"}


def test_start_demo_turn_workers_override_wins(tmp_path):
    out, calls = _run_demo(tmp_path, FALKORCHAT_STOREFRONT_TURN_WORKERS="3")
    assert out.returncode == 0, out.stdout + out.stderr
    assert _uvicorn_turn_workers(out, calls) == "3"


def test_start_demo_runs_the_version_the_package_ships(tmp_path):
    """The seed scripts take their default from the same place: three defaults, one def."""
    out, calls = _run_demo(tmp_path)
    assert [c["trigger"] for c in calls if c["argv0"] == "uvicorn"] == [SALESPERSON_DEF["version"]]
    for script in ("seed_salesperson.sh", "verify_salesperson.sh"):
        text = (_SCRIPTS / script).read_text("utf-8")
        assert f"_SALESPERSON_DEF_VERSION:-{SALESPERSON_DEF['version']}}}" in text


def test_start_demo_stops_when_the_def_is_not_seeded(tmp_path):
    out, calls = _run_demo(tmp_path, STUB_RC_seed_salesperson_sh="1")
    assert out.returncode != 0
    assert "uvicorn" not in [c["argv0"] for c in calls]


def test_without_a_presenter_key_start_demo_says_where_the_cost_notices_are(tmp_path):
    out, _ = _run_demo(tmp_path)
    assert "FALKORCHAT_STOREFRONT_PRESENTER_KEY" in out.stdout
    assert "scripts/shop_spend.sh --dismiss 10" in out.stdout


def test_with_a_presenter_key_start_demo_does_not_print_it_or_the_hint(tmp_path):
    out, _ = _run_demo(tmp_path, FALKORCHAT_STOREFRONT_PRESENTER_KEY="hush-hush")
    assert out.returncode == 0
    assert "presenter page" not in out.stdout and "hush-hush" not in out.stdout + out.stderr
