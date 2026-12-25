"""Static and wire guards for the read-only promise (plan 3.4 layers 2 and 4, AC-6).

Each guard is a function over a source directory, so a planted violation in a scratch tree
proves it can fail; the real tree is then required to pass. The recording server proves the
same promise on the wire: every command a read cycle sends is on the allowlist.
"""

from __future__ import annotations

import ast
import socketserver
import threading
from pathlib import Path

import pytest
from graphfakes import build

from dashboard.checks.waiting import collect_waiting
from dashboard.readonly import connect_readonly

SRC = Path(__file__).resolve().parents[1] / "dashboard"

# module -> the one set of files (relative to the package) that may import it
IMPORT_ALLOWLIST: dict[str, set[str]] = {
    "subprocess": {"checks/probe_mcp.py", "checks/gitdates.py"},
    "falkordb": {"checks/coordination.py", "readonly.py"},
    "wilib": {"identity_ro.py"},
    "sqlite3": {"checks/shop_spend.py"},
}
# coordgraph internals are confined to the checks and the identity read (plan 10)
COORDGRAPH_HOMES = ("checks/", "identity_ro.py")
# coordgraph modules that write the graph or the repo: never imported by the dashboard
BANNED_COORDGRAPH = {
    "store",
    "commands_store",
    "commands_hook",
    "commands_kb",
    "commands_propose",
    "kbsync",
}
WRITE_ATTRS = {"write_text", "write_bytes", "unlink", "rmdir", "touch", "mkdir", "symlink_to"}
WRITE_OS = {
    "remove",
    "unlink",
    "rename",
    "replace",
    "makedirs",
    "mkdir",
    "rmdir",
    "symlink",
    "rmtree",
    "copy",
    "copyfile",
    "copytree",
    "move",
}
BANNED_NAMES = {"eval", "exec", "execute_command", "send_command"}
BANNED_ATTRS = {"execute_command", "send_command", "system"}  # `system` only on `os`
TOKENS = (
    ".query(",
    "GRAPH.QUERY",
    "GRAPH.DELETE",
    "replace_source",
    "delete_source",
    "bootstrap",
    "sync_",
    "docker stop",
    "docker rm",
    "read_state",
    "flock",
)


def _py_files(root: Path):
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _imports(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Name, ast.Attribute))
            and getattr(node.func, "id", getattr(node.func, "attr", ""))
            in {"import_module", "__import__"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.args[0].value.split(".")[0]


def _coordgraph_modules(tree: ast.AST):
    """`coordgraph.<sub>` names imported, including `from coordgraph import <sub>`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("coordgraph."):
                    yield a.name.split(".")[1]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "coordgraph":
                yield from (a.name for a in node.names)
            elif node.module.startswith("coordgraph."):
                yield node.module.split(".")[1]


def _write_mode(call: ast.Call) -> bool:
    """`open(..., mode)` / `.open(mode)` with a write, append, create or update mode."""
    modes = [a for a in call.args[1:2]] + [k.value for k in call.keywords if k.arg == "mode"]
    if isinstance(call.func, ast.Attribute):  # Path.open(mode): the mode is the first argument
        modes = call.args[:1] + [k.value for k in call.keywords if k.arg == "mode"]
    return any(
        isinstance(m, ast.Constant) and isinstance(m.value, str) and set(m.value) & set("wax+")
        for m in modes
    )


def write_violations(root: Path) -> list[str]:
    """File writes: a write-mode `open`, `Path.write_text` and kin, `os.remove` and kin."""
    out = []
    for path in _py_files(root):
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "open" and _write_mode(node):
                out.append(f"{rel}:{node.lineno}: open in a write mode")
            elif isinstance(func, ast.Attribute):
                if func.attr == "open" and _write_mode(node):
                    out.append(f"{rel}:{node.lineno}: .open in a write mode")
                elif func.attr in WRITE_ATTRS:
                    out.append(f"{rel}:{node.lineno}: calls .{func.attr}")
                elif (
                    func.attr in WRITE_OS
                    and isinstance(func.value, ast.Name)
                    and func.value.id in {"os", "shutil"}
                ):
                    out.append(f"{rel}:{node.lineno}: calls {func.value.id}.{func.attr}")
    return out


def import_violations(root: Path) -> list[str]:
    out = []
    for path in _py_files(root):
        rel = path.relative_to(root).as_posix()
        for sub in set(_coordgraph_modules(ast.parse(path.read_text(encoding="utf-8")))):
            if sub in BANNED_COORDGRAPH:
                out.append(f"{rel}: imports coordgraph.{sub}")
        for mod in set(_imports(ast.parse(path.read_text(encoding="utf-8")))):
            if mod in IMPORT_ALLOWLIST and rel not in IMPORT_ALLOWLIST[mod]:
                out.append(f"{rel}: imports {mod}")
            if mod == "coordgraph" and not rel.startswith(COORDGRAPH_HOMES):
                out.append(f"{rel}: imports coordgraph")
    return out


def call_violations(root: Path) -> list[str]:
    out = []
    for path in _py_files(root):
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
                out.append(f"{rel}:{node.lineno}: uses {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
                is_os_system = (
                    node.attr == "system"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "os"
                )
                if node.attr != "system" or is_os_system:
                    out.append(f"{rel}:{node.lineno}: uses .{node.attr}")
    return out


def token_violations(root: Path) -> list[str]:
    out = []
    for path in _py_files(root):
        text = path.read_text(encoding="utf-8")
        out += [
            f"{path.relative_to(root).as_posix()}: contains {tok!r}"
            for tok in TOKENS
            if tok in text
        ]
    return out


# --- every guard goes red on a planted violation -----------------------------------------------

PLANTED_IMPORTS = {
    "subprocess outside the probe": ("checks/waiting.py", "import subprocess\n"),
    "subprocess in the efforts check": ("checks/efforts.py", "import subprocess\n"),
    "falkordb outside its homes": ("scheduler.py", "from falkordb import FalkorDB\n"),
    "wilib outside identity_ro": ("checks/waiting.py", "import wilib\n"),
    "wilib by import_module": (
        "checks/waiting.py",
        "import importlib\nimportlib.import_module('wilib.store')\n",
    ),
    "sqlite3 outside the spending check": ("checks/efforts.py", "import sqlite3\n"),
    "sqlite3 by from-import": ("config.py", "from sqlite3 import connect\n"),
    "coordgraph outside checks": ("server.py", "from coordgraph import views\n"),
    "coordgraph.store in the efforts check": (
        "checks/efforts.py",
        "from coordgraph.store import Store\n",
    ),
    "coordgraph store by from-import": ("checks/efforts.py", "from coordgraph import store\n"),
    "coordgraph commands module": ("checks/efforts.py", "import coordgraph.commands_store\n"),
}
PLANTED_WRITES = {
    "open w": "open('/tmp/x', 'w')\n",
    "open append by keyword": "open('/tmp/x', mode='a')\n",
    "open exclusive create": "open('/tmp/x', 'x')\n",
    "open read-write": "open('/tmp/x', 'r+')\n",
    "Path.open w": "from pathlib import Path\nPath('x').open('w')\n",
    "write_text": "from pathlib import Path\nPath('x').write_text('y')\n",
    "write_bytes": "from pathlib import Path\nPath('x').write_bytes(b'y')\n",
    "unlink": "from pathlib import Path\nPath('x').unlink()\n",
    "os.remove": "import os\nos.remove('x')\n",
    "os.replace": "import os\nos.replace('a', 'b')\n",
    "shutil.rmtree": "import shutil\nshutil.rmtree('x')\n",
}
NEAR_MISSES = (
    "open('/tmp/x', 'rb')\n",
    "open('/tmp/x')\n",
    "open('/tmp/x', mode='r')\n",
    "write_text = 1\nprint(write_text)\n",
    "'a-b'.replace('a', 'b')\n",
    "from pathlib import Path\nPath('x').open('rb')\n",
)
PLANTED_CALLS = {
    "execute_command": "g.execute_command('GRAPH.QUERY', 'k', 'q')\n",
    "send_command": "conn.send_command('FLUSHALL')\n",
    "os.system": "import os\nos.system('docker stop x')\n",
    "eval": "eval('1')\n",
    "exec": "exec('x = 1')\n",
}


@pytest.mark.parametrize("name", PLANTED_IMPORTS)
def test_import_guard_catches_a_planted_import(tmp_path, name):
    rel, code = PLANTED_IMPORTS[name]
    build(tmp_path, {rel: code})
    assert import_violations(tmp_path), name


def test_import_guard_accepts_the_allowed_homes(tmp_path):
    build(
        tmp_path,
        {
            "checks/probe_mcp.py": "import subprocess\n",
            "checks/gitdates.py": "import subprocess\n",
            "checks/coordination.py": "import falkordb\nfrom coordgraph import drift\n",
            "checks/shop_spend.py": "import sqlite3\n",
            "readonly.py": "from falkordb import FalkorDB\n",
            "identity_ro.py": (
                "import importlib\nimportlib.import_module('wilib')\nfrom coordgraph import x\n"
            ),
        },
    )
    assert import_violations(tmp_path) == []


@pytest.mark.parametrize("name", PLANTED_WRITES)
@pytest.mark.parametrize("home", ["checks/efforts.py", "checks/gitdates.py"])
def test_write_guard_catches_each_planted_file_write(tmp_path, name, home):
    build(tmp_path, {home: PLANTED_WRITES[name]})
    assert write_violations(tmp_path), name


@pytest.mark.parametrize("code", NEAR_MISSES)
def test_write_guard_accepts_reads_and_look_alikes(tmp_path, code):
    build(tmp_path, {"checks/efforts.py": code})
    assert write_violations(tmp_path) == []


@pytest.mark.parametrize("name", PLANTED_CALLS)
def test_call_guard_catches_each_banned_call(tmp_path, name):
    build(tmp_path, {"x.py": PLANTED_CALLS[name]})
    assert call_violations(tmp_path), name


def test_call_guard_ignores_an_unrelated_system_attribute(tmp_path):
    build(tmp_path, {"x.py": "import platform\nplatform.system()\n"})
    assert call_violations(tmp_path) == []


@pytest.mark.parametrize("token", TOKENS)
def test_token_guard_catches_each_listed_token(tmp_path, token):
    build(tmp_path, {"x.py": f"# {token}\n"})
    assert token_violations(tmp_path), token


def test_the_real_sources_pass_every_guard():
    assert import_violations(SRC) == []
    assert call_violations(SRC) == []
    assert write_violations(SRC) == []
    assert token_violations(SRC) == []
    assert _py_files(SRC), "the guards must be looking at real sources"


# --- the wire: a recording RESP server ---------------------------------------------------------

# The plan's list plus INFO: falkordb's client sends `INFO server` on every connect (it checks for
# a sentinel). INFO is a read; the plan's list omitted it.
ALLOWED = {
    "GRAPH.RO_QUERY",
    "GRAPH.LIST",
    "PING",
    "HELLO",
    "INFO",
    "CLIENT SETINFO",
    "CLIENT SETNAME",
}


def command_name(argv: list[bytes]) -> str:
    name = argv[0].decode().upper()
    if name == "CLIENT" and len(argv) > 1:
        name += " " + argv[1].decode().upper()
    return name


def disallowed(commands: list[str]) -> list[str]:
    return [c for c in commands if c not in ALLOWED]


class RecordingServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.commands: list[str] = []
        self.raw: list[bytes] = []

    @property
    def port(self) -> int:
        return self.server_address[1]


def _read_command(rfile) -> list[bytes] | None:
    line = rfile.readline()
    if not line:
        return None
    assert line.startswith(b"*"), line
    argv = []
    for _ in range(int(line[1:])):
        size = int(rfile.readline()[1:])
        argv.append(rfile.read(size))
        rfile.read(2)
    return argv


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        while (argv := _read_command(self.rfile)) is not None:
            name = command_name(argv)
            self.server.commands.append(name)  # type: ignore[attr-defined]
            self.server.raw.append(b" ".join(argv))  # type: ignore[attr-defined]
            if name == "PING":
                self.wfile.write(b"+PONG\r\n")
            elif name == "INFO":
                body = b"redis_version:7.0.0\r\nredis_mode:standalone\r\n"
                self.wfile.write(b"$%d\r\n%s\r\n" % (len(body), body))
            elif name.startswith("CLIENT"):
                self.wfile.write(b"+OK\r\n")
            elif name == "GRAPH.RO_QUERY":
                self.wfile.write(b"*1\r\n*1\r\n$19\r\nCached execution: 0\r\n")
            else:
                self.wfile.write(b"-ERR unknown command\r\n")


@pytest.fixture
def recorder():
    server = RecordingServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def test_a_full_waiting_cycle_sends_only_allowlisted_commands(recorder, tmp_path):
    graph = connect_readonly("127.0.0.1", recorder.port, "coordination")
    assert collect_waiting(graph, tmp_path) == []
    assert recorder.commands.count("GRAPH.RO_QUERY") == 3
    assert disallowed(recorder.commands) == []
    assert "AUTH" not in recorder.commands
    assert not any(b"AUTH" in raw for raw in recorder.raw)


def test_the_wire_guard_goes_red_on_a_write_or_an_auth(recorder):
    """Positive control: the same recorder sees a write and an AUTH sent around the wrapper."""
    from falkordb import FalkorDB

    db = FalkorDB(host="127.0.0.1", port=recorder.port)
    try:
        db.select_graph("g").query("CREATE (:X)")  # what a mutant `query` call would do
    except Exception:  # noqa: BLE001 - the fake answers -ERR; only what was sent matters
        pass
    try:
        db.connection.execute_command("AUTH", "secret")
    except Exception:  # noqa: BLE001 - the fake answers -ERR; only what was sent matters
        pass
    assert "GRAPH.QUERY" in disallowed(recorder.commands)
    assert "AUTH" in disallowed(recorder.commands)
