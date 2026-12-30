"""A repository of its own for the tests of the broker's entry point (docs/plans/simple-hosted-key.md §3.6): a copy of the broker's code, its own
``cpg/.venv`` and its own git history, with a private home beside it. The shipped script and the shipped programs run in it unchanged; only the limits of
``control.py`` are raised, because the test machine is slow (`test_the_limits_are_the_plans` pins the real ones).

The private home and every block are put in place by the ``.pth`` file of that ``.venv``, the same one that makes ``ccg`` importable: a Python process of the
tree without them finds no broker to run. A process in which that fails ends at once, so none can reach the account's real home, socket, key folder or a network address."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jsonschema
import yaml

from ccg.broker import framing

CPG = Path(__file__).resolve().parents[1]
GATEWAY = CPG.parent / "llm-gateway"
#: everything of cpg/ that the broker and its entry point need, written here by hand
FILES = ("ccg/__init__.py", "ccg/gitsafe.py", "ccg/globs.py", "ccg/manifest.py", "ccg/sysname.py", "ccg/system.yaml", "infra/ccg-broker.sh")
ENV = {"PATH": "/usr/bin:/bin"}
BLOCKED = 98

SITE = '''
import os, sys
try:
    import json, pwd, socket, traceback
    sys.path.insert(0, GATEWAY_TESTS)
    import private_dir_block
    private_dir_block.install_in_child()
    sys.path.remove(GATEWAY_TESTS)
    real = pwd.getpwuid(os.getuid())
    entry = pwd.struct_passwd((*real[:5], HOME, real[6]))
    pwd.getpwuid = lambda uid: entry
    real_places = tuple(os.path.join(real.pw_dir, *p) for p in ((".local", "state", "ccg"), (".local", "state", "llmgateway"), (".claude",)))

    def blocked(event, args):
        for value in args[:2]:
            if isinstance(value, (str, bytes, os.PathLike)):
                text = os.fsdecode(value)
                bad = text.startswith(real_places)
            elif event in ("socket.connect", "socket.bind") and isinstance(value, (tuple, str, bytes)):
                bad = value[0] != "127.0.0.1" if isinstance(value, tuple) else os.fsdecode(value).startswith(real_places)
                text = repr(value)
            else:
                continue
            if bad:
                os.write(2, ("blocked: %s %s\\n" % (event, text)).encode())
                os._exit(BLOCKED)

    trace = open(TRACE, "a", buffering=1)
    trace.write(json.dumps([os.getpid(), "begin", sys.flags.isolated]) + "\\n")

    def hook(event, args):
        if event == "import" and args[0].split(".")[0] in ("ccg", "llmgateway"):
            trace.write(json.dumps([os.getpid(), "import", args[0]]) + "\\n")
        elif event == "subprocess.Popen":
            trace.write(json.dumps([os.getpid(), "run", [str(a) for a in args[1]]]) + "\\n")
        elif event in ("open", "socket.connect", "socket.bind", "os.listdir", "os.mkdir"):
            blocked(event, args)

    sys.addaudithook(hook)
    import atexit
    atexit.register(lambda: trace.write(json.dumps([os.getpid(), "loaded", sorted(m.__file__ for n, m in list(sys.modules.items())
                                                    if n.split(".")[0] == "ccg" and getattr(m, "__file__", None))]) + "\\n"))
    if "ccg.broker.server" in sys.orig_argv and os.path.exists(GATE):  # the shipped broker, held before it loads anything
        import time
        trace.write(json.dumps([os.getpid(), "held", True]) + "\\n")
        while os.path.exists(GATE):
            time.sleep(0.05)
    standin = json.load(open(STANDIN))
    if standin:
        import ssl
        PUBLIC = "93.184.216.34"
        lookup, connect, context = socket.getaddrinfo, socket.create_connection, ssl.create_default_context
        socket.getaddrinfo = lambda name, *a, **k: [(2, 1, 6, "", (PUBLIC, 0))] if name.rstrip(".") == "api.anthropic.com" else lookup(name, *a, **k)
        socket.create_connection = lambda address, *a, **k: connect(("127.0.0.1", standin["port"]) if address == (PUBLIC, 443) else address, *a, **k)
        ssl.create_default_context = lambda *a, **k: context(cafile=standin["ca"])
except BaseException as exc:
    os.write(2, ("the private home could not be set: %r\\n" % exc).encode())
    os._exit(BLOCKED)
'''

STUB_HEAD = '''"""A stand-in for the broker that a test controls. It is no broker: it opens nothing but its own socket."""
import json, os, pwd, signal, socket, struct, sys, time
state = os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".local", "state", "ccg", "broker")
print("stub", os.getpid(), sys.argv[1:], flush=True)
def listen():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    if os.path.exists(os.path.join(state, "broker.sock")):
        os.unlink(os.path.join(state, "broker.sock"))
    s.bind(os.path.join(state, "broker.sock"))
    s.listen(16)
    return s
def serve(s, reply):
    while True:
        c, _ = s.accept()
        with c:
            try:
                if c.recv(65536) and reply is not None:
                    data = json.dumps(reply).encode()
                    c.sendall(struct.pack(">I", len(data)) + data)
            except OSError:  # a test only looked who listens
                pass
OK = {"ok": True, "hosted": False, "reason": "not-enabled", "detail": "x", "openCalls": 0}
'''


def wait_for(what, seconds=120):
    deadline = time.monotonic() + seconds
    while not (got := what()):
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.05)
    return got


def fields(line: str) -> dict[str, str]:
    """The first output line. The names and their order are the contract, so they are written here."""
    found = [part.partition("=")[::2] for part in line.split(" ")]
    assert [name for name, _ in found] == ["state", "socket", "hosted", "reason", "open", "cut", "settings", "guard"], line
    return dict(found)


class Done:
    def __init__(self, done: subprocess.CompletedProcess):
        self.code, self.out, self.err = done.returncode, done.stdout, done.stderr
        lines = self.out.splitlines()
        self.fields = fields(lines[0]) if lines else {}
        self.todo = lines[1] if len(lines) > 1 else ""
        assert len(lines) <= 2 and BLOCKED != self.code and "blocked:" not in self.err, (self.out, self.err)

    def __getitem__(self, name):
        return self.fields[name]

    def __repr__(self):
        return f"exit {self.code}\n{self.out}{self.err}"


class Tree:
    def __init__(self, root: Path, *, limits: "dict[str, float] | None" = None):
        self.root, self.repo, self.home = root, root / "r", root / "h"
        self.cpg, self.state = self.repo / "cpg", self.home / ".local/state/ccg/broker"
        self.sock, self.log = self.state / "broker.sock", self.state / "broker.log"
        self.script = self.cpg / "infra" / "ccg-broker.sh"
        self.applied = self.home / ".config/llmgateway/simple/ccg-system.yaml"
        self.key = self.home / ".config/llmgateway/simple/simple-mode.key"
        self.trace, self.standin = root / "trace", root / "standin.json"
        self.gate = root / "gate"  # while it exists, a broker does not come further than its launch
        self._copy()
        self._limits({"START_LIMIT_S": 120, "ANSWER_LIMIT_S": 60, "GIT_LIMIT_S": 60, **(limits or {})})
        self._environment()
        self.git("init", "-q")
        self.commit()

    def _copy(self):
        self.home.mkdir(parents=True)
        self.root.chmod(0o700), self.home.chmod(0o755)  # whatever the umask: nothing above the settings may be writable by others
        for name in FILES:
            (self.cpg / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(CPG / name, self.cpg / name)
        for folder in ("ccg/broker", "ccg/schemas"):
            shutil.copytree(CPG / folder, self.cpg / folder, ignore=shutil.ignore_patterns("__pycache__"))
        (self.repo / "llm-gateway/guard").mkdir(parents=True)
        shutil.copy2(GATEWAY / "guard/hosted_guard.py", self.repo / "llm-gateway/guard")
        (self.repo / ".gitignore").write_text(".venv/\n__pycache__/\n.audit/\n")

    def _limits(self, limits):
        check = self.cpg / "ccg/broker/codecheck.py"
        check.write_text(check.read_text().replace("GIT_LIMIT_S = 3.0", "GIT_LIMIT_S = 60.0"))
        control = self.cpg / "ccg/broker/control.py"
        text = control.read_text()
        for name, value in limits.items():
            text, count = re.subn(rf"(?m)^{name} = [0-9.]+", f"{name} = {value}", text)
            assert count == 1, name
        control.write_text(text)

    def _environment(self):
        packages = self.cpg / f".venv/lib/python{sys.version_info[0]}.{sys.version_info[1]}/site-packages"
        packages.mkdir(parents=True)
        (self.cpg / ".venv/bin").mkdir()
        (self.cpg / ".venv/bin/python").symlink_to(os.path.realpath(sys.executable))
        (self.cpg / ".venv/pyvenv.cfg").write_text(f"home = {os.path.dirname(os.path.realpath(sys.executable))}\ninclude-system-site-packages = false\n")
        others = {str(Path(module.__file__).resolve().parents[1]) for module in (yaml, jsonschema)}
        (packages / "tree.pth").write_text("\n".join(["import broker_tree_site", str(self.cpg), *sorted(others)]) + "\n")
        self.standin.write_text("null")
        names = {"GATEWAY_TESTS": GATEWAY / "tests", "HOME": self.home, "TRACE": self.trace, "STANDIN": self.standin, "GATE": self.gate}
        head = "".join(f"{name} = {str(value)!r}\n" for name, value in names.items()) + f"BLOCKED = {BLOCKED}\n"
        (packages / "broker_tree_site.py").write_text(head + SITE)
        probe = subprocess.run([self.cpg / ".venv/bin/python", "-I", "-c", "import os, pwd, ccg; print(pwd.getpwuid(os.getuid()).pw_dir, ccg.__file__)"],
                               capture_output=True, text=True, env=ENV, check=True, timeout=120)
        assert probe.stdout.split() == [str(self.home), str(self.cpg / "ccg/__init__.py")], probe

    # ---- the repository

    def git(self, *args):
        env = {**ENV, "HOME": str(self.home), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
        return subprocess.run(["git", *who, "-C", str(self.repo), *args], env=env, check=True, capture_output=True, text=True, timeout=120).stdout

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")

    def stub(self, body: str):
        """Another program in place of the broker, started by the shipped entry point under the broker's command line."""
        (self.cpg / "ccg/broker/server.py").write_text(STUB_HEAD + body)

    # ---- the owner's files

    def _own(self, folder):
        """Whatever the umask: the broker reads nothing that lies in a folder which others may write to."""
        folder.mkdir(parents=True, exist_ok=True)
        while folder != self.home:
            folder.chmod(0o700)
            folder = folder.parent

    def set_up(self, text: "str | None" = None, mode=0o600):
        self._own(self.applied.parent)
        self.applied.write_text((self.cpg / "ccg/system.yaml").read_text() if text is None else text)
        self.applied.chmod(mode)

    def save_key(self, key: str, mode=0o600):
        self._own(self.key.parent)
        self.key.write_text(key + "\n")
        self.key.chmod(mode)
        from simple_key_helpers import save_limits
        save_limits(self.home)  # without them no hosted call is sent

    def install_guard(self, change=lambda settings: settings):
        from llmgateway.simplekey_cli import guard_settings_entries
        guard = self.home / ".claude/hooks/hosted_guard.py"
        guard.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.repo / "llm-gateway/guard/hosted_guard.py", guard)
        settings = json.loads(json.dumps(guard_settings_entries(guard)))
        (self.home / ".claude/settings.json").write_text(json.dumps(change(settings) or settings))
        return guard

    # ---- running it

    def popen(self, *args, script=None, env=(), **kw):
        kw = {"cwd": "/", "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, **kw}
        return subprocess.Popen([str(script or self.script), *args], env={**ENV, **dict(env)}, **kw)

    def run(self, *args, timeout=400, **kw) -> Done:
        process = self.popen(*args, text=True, **kw)
        out, err = process.communicate(timeout=timeout)
        return Done(subprocess.CompletedProcess(args, process.returncode, out, err))

    def call(self, message: dict, timeout=60) -> dict:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(self.sock))
            s.sendall(framing.encode(message))
            return framing.read_frame(s.recv, framing.max_reply_frame())

    def listener(self) -> "int | None":
        """The process behind the socket, or None."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            try:
                s.connect(str(self.sock))
            except OSError:
                return None
            return struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]

    def processes(self) -> list[int]:
        """Every process that runs with this tree's Python. The path is this test's alone."""
        found, mine = [], str(self.cpg / ".venv/bin/python").encode()
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                try:
                    if (entry / "cmdline").read_bytes().split(b"\0")[0] == mine and (entry / "stat").read_text().rpartition(")")[2].split()[0] != "Z":
                        found.append(int(entry.name))
                except OSError:
                    pass
        return sorted(found)

    def traced(self, kind: str, pid: "int | None" = None) -> list:
        events = [json.loads(line) for line in self.trace.read_text().splitlines()]
        return [value for who, what, value in events if what == kind and pid in (None, who)]

    def close(self):
        """Asked first, because a broker that ends by itself also removes git's empty home in ``/tmp``."""
        for number, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 60)):
            deadline = time.monotonic() + seconds
            for pid in self.processes():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, number)
            while self.processes() and time.monotonic() < deadline:
                time.sleep(0.1)
        assert not self.processes()
        shutil.rmtree(self.root, ignore_errors=True)


def new_tree(**kw) -> Tree:
    """Not in ``/tmp``: the broker accepts no folder that others may write to. The path is short, for the socket."""
    base = Path.home() / ".cache" / "ccg-broker-tests"
    base.mkdir(parents=True, exist_ok=True)
    base.chmod(0o700)
    return Tree(Path(tempfile.mkdtemp(dir=base, prefix="t")), **kw)
