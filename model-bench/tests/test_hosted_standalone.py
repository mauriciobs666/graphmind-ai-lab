"""What hosted runs must not change (docs/plans/simple-hosted-key.md §3.4): model-bench stays
standalone, and only `modelbench/hosted.py` needs the gateway. These tests run with and without the
`llm-gateway/` checkout.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAT = "chat-responder-grounded-answers"


def test_only_the_hosted_module_imports_the_gateway():
    importers, of_hosted = set(), {}
    for path in (ROOT / "modelbench").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(f"{node.module}.{a.name}" for a in node.names)]
            if any(n.split(".")[0] == "llmgateway" for n in names):
                importers.add(path.name)
            if "modelbench.hosted" in names:
                of_hosted.setdefault(path.name, []).append(node in tree.body)
    assert importers == {"hosted.py"}
    assert of_hosted == {"cli.py": [False]}  # once, and not when `cli` is imported


#: Runs the command line and prints, last, what the process imported and which addresses it tried.
CHILD = """
import json, socket, sys
sys.path[0:0] = [{root!r}]
if {without}:
    sys.modules["llmgateway"] = None
tried = []
def refuse(self, address):
    tried.append(address)
    raise ConnectionRefusedError("closed in this test")
socket.socket.connect = refuse
from modelbench import cli
code = cli.main(sys.argv[1:])
loaded = sorted(m for m in sys.modules if m.split(".")[0] == "llmgateway" and sys.modules[m])
print(json.dumps([code, loaded, "modelbench.hosted" in sys.modules, tried]))
"""


def in_a_child(*argv, without=False, cwd=ROOT):
    environ = {k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_CHILD_SESSION"}
    done = subprocess.run(
        [sys.executable, "-c", CHILD.format(root=str(ROOT), without=without), *argv],
        env=environ, cwd=cwd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    code, loaded, hosted, tried = json.loads(done.stdout.splitlines()[-1])
    return code, loaded, hosted, tried, done.stderr


@pytest.fixture
def root(tmp_path):
    (tmp_path / "packs").symlink_to(ROOT / "packs")
    host = {
        "schemaVersion": 1,
        "apiBaseUrl": "http://127.0.0.1:1",
        "attested": {
            "lmStudioAppVersion": "0.3.31",
            "kvCacheSetting": "f16",
            "hostRamGb": 16,
            "otherResidentWorkloads": [],
        },
        "attestedAt": "2026-09-10T00:00:00Z",
        "observedAtAttestation": {
            "residencySource": "lmstudio-api-v0",
            "runtimeName": "llama.cpp",
            "runtimeVersion": "1.52.0",
            "runtimeObservedAt": "2026-09-10T00:00:00Z",
        },
    }
    (tmp_path / "host.json").write_text(json.dumps(host))
    return tmp_path


@pytest.mark.parametrize("model", ["qwen/qwen3-4b-2507", "claude-haiku-5-5"])
@pytest.mark.parametrize("without", [False, True])
def test_a_local_run_contacts_lm_studio_only_and_never_loads_the_gateway(root, model, without):
    """`--model` always means LM Studio, whatever the name; LM Studio is closed here."""
    argv = ("run", "--pack", CHAT, "--model", model, "--root", str(root))
    code, loaded, hosted, tried, err = in_a_child(*argv, without=without)
    assert code == 3 and "LM Studio is not reachable" in err
    assert (loaded, hosted) == ([], False)
    assert tried and {tuple(address) for address in tried} == {("127.0.0.1", 1)}


#: A whole local run in its own process, LM Studio replaced by a stub. Prints as `CHILD` does.
LOCAL = """
import json, socket, sys
sys.path[0:0] = [{root!r}, {root!r} + "/tests"]
tried = []
socket.socket.connect = lambda self, address: tried.append(address)
import test_cli
from modelbench import cli
from modelbench.lmstudio import ChatResult

class Stub(test_cli._StubLMStudioForRun):
    def __init__(self, base_url):
        super().__init__(base_url, catalog_result=[test_cli._model_info()])
    def chat(self, messages, *, model, tools=None, temperature, max_tokens, timeout_s):
        return ChatResult(
            message={{"content": "I cannot find that."}}, tool_calls=(), toolCallForm="prose",
            stats=None, model_info=None, runtime=None, usage=None, wallClockMs=5.0,
        )

cli.LMStudio = Stub
code = cli.main(sys.argv[1:])
loaded = [m for m in sys.modules if m.split(".")[0] == "llmgateway" or m == "modelbench.hosted"]
print(json.dumps([code, loaded, tried]))
"""


def test_a_whole_local_run_never_loads_the_gateway_and_stores_what_it_did(root):
    argv = ("run", "--pack", CHAT, "--model", "qwen/qwen3-4b-2507", "--root", str(root))
    done = subprocess.run(
        [sys.executable, "-c", LOCAL.format(root=str(ROOT)), *argv],
        cwd=ROOT, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == [0, [], []], done.stderr
    [stored] = (root / "results" / "runs").glob("*.json")
    data = json.loads(stored.read_text())
    assert data["fingerprint"]["callSurface"] == "chat"
    assert data["latency"] is not None and all(i["timing"] for i in data["items"])
    assert not [name for name in data["fingerprint"] if name.startswith("hosted")]
    assert "replies" not in data and "I cannot find that" not in stored.read_text()


@pytest.mark.parametrize(
    "argv", [("run", "--pack", CHAT, "--hosted-model", "claude-haiku-5-5"), ("confirm-content",)]
)
def test_without_the_gateway_hosted_use_says_what_to_run(root, argv):
    code, loaded, _, tried, err = in_a_child(*argv, "--root", str(root), without=True)
    assert code == 4 and "model-bench/setup.sh --with-gateway" in err
    assert "Traceback" not in err and err.count("\n") == 1
    assert loaded == tried == [] and not (root / "results").exists()


def test_the_owners_commands_find_the_packs_from_the_repository_root(tmp_path, root):
    """The documented form, `model-bench/run.sh run --pack ...`, without `--root`."""
    argv = ("run", "--pack", CHAT, "--hosted-model", "claude-haiku-5-5")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    *_, err = in_a_child(*argv, without=True, cwd=elsewhere)
    assert "--with-gateway" in err  # past the pack, which was found
    empty = tmp_path / "empty"
    (empty / "packs").mkdir(parents=True)
    code, *_, err = in_a_child(*argv, without=True, cwd=empty)
    assert code == 4 and "--with-gateway" not in err  # a root of its own is used, not replaced


def test_the_three_kinds_of_arm_exclude_each_other(root):
    argv = [sys.executable, "-m", "modelbench", "run", "--pack", CHAT]
    both = ["--model", "a", "--hosted-model", "claude-haiku-5-5"]
    done = subprocess.run([*argv, *both], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "not allowed with" in done.stderr


def test_the_gateway_is_no_dependency_and_its_installation_an_option():
    assert "dependencies = []" in (ROOT / "pyproject.toml").read_text()
    shown = subprocess.run(
        [str(ROOT / "setup.sh"), "--help"], capture_output=True, text=True, timeout=60
    )
    assert "--with-gateway" in shown.stdout


def test_setup_names_a_missing_gateway_checkout_before_it_changes_anything(tmp_path):
    copy = tmp_path / "model-bench" / "setup.sh"
    copy.parent.mkdir()
    shutil.copy(ROOT / "setup.sh", copy)
    done = subprocess.run(
        [str(copy), "--with-gateway"], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 1 and "needs the llm-gateway checkout" in done.stderr
    assert list(copy.parent.iterdir()) == [copy]
