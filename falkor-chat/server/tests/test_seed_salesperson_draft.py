"""`seed_salesperson.sh` keeps a draft out of the live graphs `reference` and `ws:demo`
(cyber-storefront plan §4): a published def cannot be changed, and v10's prompt is
final only after the paid trials.

DELETE THIS FILE together with the block marked DRAFT in `scripts/seed_salesperson.sh`.

The real script runs in a throwaway tree. `redis-cli` is a stub and the services are a fake that
keeps what is published, so no database is reached whatever the script does.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest
from test_start_demo_script import _SCRIPTS, _exe

from falkorchat.proof_defs import SALESPERSON_DEF

_PYTHON = f'''#!{sys.executable}
import json, os, sys
from falkorchat import db, services

class Fake:
    def __init__(self, _repo): self.written = []
    def get_workflow_def(self, _ctx, *, key, version):
        return {{}} if f"{{key}}@{{version}}" == os.environ.get("STUB_PRESENT") else None
    def get_snapshot(self, _ctx, *, key, version):
        name = f"{{key}}@{{version}}"
        return {{}} if name in (os.environ.get("STUB_SNAPSHOT"), *self.written) else None
    def publish_workflow_def(self, _ctx, *, key, version, **_k):
        with open(os.environ["STUB_RECORD"], "a") as out:
            out.write(json.dumps(f"{{key}}@{{version}}") + "\\n")
        return self.materialize_def(_ctx, key=key, version=version)
    def materialize_def(self, _ctx, *, key, version):
        self.written.append(f"{{key}}@{{version}}")
        return {{"key": key, "version": version, "stepCount": 2, "transitionCount": 1}}

db.connect = lambda *a, **k: None
services.Services = Fake
exec(compile(sys.stdin.read(), "seed", "exec"))
'''
DRAFT = f"salesperson@{SALESPERSON_DEF['version']}"
BOTH = [DRAFT, "order-fulfillment@v1"]


TRY = {"FALKORCHAT_REFERENCE_GRAPH": "reference-try"}


def _seed(tmp_path, ws="shop", **env):
    root, record = tmp_path / "falkor-chat", tmp_path / "published.jsonl"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(_SCRIPTS / "seed_salesperson.sh", root / "scripts")
    _exe(root / "server" / ".venv" / "bin" / "python", _PYTHON)
    # one line only: the script's `grep -q` closes the pipe after it, and a second write fails
    _exe(tmp_path / "bin" / "redis-cli", "#!/bin/sh\necho PONG\n")
    done = subprocess.run(
        ["bash", str(root / "scripts" / "seed_salesperson.sh"), ws], timeout=60,
        env={"HOME": str(tmp_path), "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
             "FALKORDB_PORT": "1", "STUB_RECORD": str(record), **env},
        capture_output=True, text=True)
    return done, [json.loads(x) for x in record.read_text().splitlines()] if record.exists() else []


@pytest.mark.parametrize("env", [
    {}, {"FALKORCHAT_REFERENCE_GRAPH": "reference"}, {"FALKORCHAT_PUBLISH_DRAFT": "0"},
    {"FALKORCHAT_SALESPERSON_DEF_VERSION": "v11"}])
def test_a_draft_is_not_published_into_the_live_graph(tmp_path, env):
    done, published = _seed(tmp_path, **env)
    assert done.returncode == 1 and published == []
    assert "not published" in done.stderr and "FALKORCHAT_PUBLISH_DRAFT=1" in done.stderr
    assert "Traceback" not in done.stderr and "seeded" not in done.stdout


@pytest.mark.parametrize("env", [TRY, {"STUB_PRESENT": DRAFT}])
def test_a_draft_is_not_written_into_the_live_workspace(tmp_path, env):
    """Its copy of the def cannot be replaced either (V-12)."""
    done, published = _seed(tmp_path, ws="demo", **env)
    assert done.returncode == 1 and published == []
    assert "`ws:demo`" in done.stderr and "`reference`" not in done.stderr
    assert "FALKORCHAT_WS_ID=" in done.stderr and "FALKORCHAT_REFERENCE_GRAPH=" in done.stderr


@pytest.mark.parametrize(("ws", "env"), [
    ("shop", TRY), ("demo", {"FALKORCHAT_PUBLISH_DRAFT": "1"}), ("shop", {"STUB_PRESENT": DRAFT}),
    ("demo", {"STUB_PRESENT": DRAFT, "STUB_SNAPSHOT": DRAFT}),
    ("demo", {**TRY, "STUB_SNAPSHOT": DRAFT})])
def test_test_graphs_the_switch_and_a_def_that_is_there_pass(tmp_path, ws, env):
    """With the def there already, nothing new is published: the shop can be started again."""
    done, published = _seed(tmp_path, ws=ws, **env)
    assert done.returncode == 0, done.stderr
    assert published == BOTH
