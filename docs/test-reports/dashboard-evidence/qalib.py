"""QA helpers for the dashboard acceptance pass (docs/test-plans/dashboard.md). Stdlib + the dashboard venv.

Run with: dashboard/.venv/bin/python <script>. Everything it starts is named `qa-dash-*` (containers) or is a
child process it records; it only ever stops those. Never touches falkordb-dev, ccg-falkordb, 8200, 8300.
"""
from __future__ import annotations
import base64, contextlib, json, os, random, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request, hashlib
from pathlib import Path

REPO = Path("/home/mauricio/prg/graphmind-ai-lab")
DASH = REPO / "dashboard"
sys.path.insert(0, str(DASH))
EVID = REPO / "docs/test-reports/dashboard-evidence"
OUT = Path(os.environ.get("QA_OUT", str(EVID)))  # where results/screenshots are written (restyle round: dashboard-restyle-evidence/qa-runs)
(OUT / "shots").mkdir(parents=True, exist_ok=True)
QA = Path(os.environ.get("QA_DIR", "/tmp/claude-1000/s/633203830962/scratchpad/qa"))
QA.mkdir(parents=True, exist_ok=True)
IMG = "falkordb/falkordb:v4.18.11"
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome")
FORBIDDEN = {6379, 6390, 3000, 8200, 8300}
HEAD = "| Unit | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|\n"


def pick_port() -> int:
    for _ in range(200):
        p = random.randint(21000, 39000)
        if p in FORBIDDEN:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
        return p
    raise RuntimeError("no port")


def sh(*a, check=True, **kw):
    return subprocess.run(list(a), check=check, capture_output=True, text=True, **kw)


def ping(port, timeout=1):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
            s.settimeout(timeout); s.sendall(b"*1\r\n$4\r\nPING\r\n")
            return s.recv(32)
    except OSError:
        return None


def start_fdb(name: str, port: int, bridge=False):
    assert name.startswith("qa-dash-") and port not in FORBIDDEN
    pub = ["-p", f"127.0.0.1:{port}:6379"] + (["-p", f"172.17.0.1:{port}:6379"] if bridge else [])  # bridge: so the cypher container reaches it via host-gateway, no LAN bind
    sh("docker", "run", "-d", "--rm", "--name", name, "--label", "qa-dashboard=1", *pub, IMG)
    end = time.time() + 60
    while time.time() < end:
        r = ping(port)
        if r and r.startswith(b"+PONG"):
            return
        time.sleep(0.3)
    raise TimeoutError(name)


def stop_c(name: str):
    assert name.startswith("qa-dash-")
    sh("docker", "stop", "-t", "1", name, check=False)


def seed_dev(port: int):
    sh("redis-cli", "-p", str(port), "GRAPH.QUERY", "qa", "CREATE (:T)")


def ledger(status: str, rows: str, name="x") -> str:
    return f"# L\n\n> **Status:** {status} · **Owner:** `teco` · **Tracks:** —\n\n{HEAD}{rows}"


def doc(status="active", body="text") -> str:
    return f"# Title\n\n> **Status:** {status} · **Owner:** `analyst` · **Tracks:** —\n\n{body}\n"


def build(root: Path, files: dict):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def make_repo(base: Path, files: dict | None = None) -> Path:
    from dashboard.identity_ro import WILIB_REL, import_pinned_wilib
    root = base / "repo"
    root.mkdir(parents=True)
    sh("git", "init", "-q", cwd=root)
    for d in ("skills", "cypher-mcp"):
        (root / d).symlink_to(REPO / d, target_is_directory=True)
    import_pinned_wilib(REPO / WILIB_REL)
    from wilib import alloc, project
    project.init(root, "GAL", ["a", "d", "repo"])
    alloc.new(root, "I", title="one")
    pj = root / ".work-items" / "project.json"
    cfg = json.loads(pj.read_text()); cfg["legacy_paths"] = {"*/docs/BACKLOG.md": "$1"}; pj.write_text(json.dumps(cfg))
    (root / ".gitignore").write_text("skills\ncypher-mcp\n")
    if files:
        build(root, files)
    return root


@contextlib.contextmanager
def scoped_env(values):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def coord_sync(root: Path, port: int, key: str, state: Path, *args):
    """Real coordgraph CLI in-process, scoped env pointing ONLY at the scratch coord container."""
    from coordgraph.cli import main
    env = {"COORDGRAPH_REPO_ROOT": str(root), "COORDGRAPH_FALKORDB_HOST": "127.0.0.1",
           "COORDGRAPH_FALKORDB_PORT": str(port), "COORDGRAPH_EPHEMERAL_PORT": str(port),
           "COORDGRAPH_KEY": key, "COORDGRAPH_STATE_DIR": str(state)}
    assert port not in FORBIDDEN
    with scoped_env(env):
        rc = main(list(args))
    if rc != 0:
        raise RuntimeError(f"coordgraph {args} rc={rc}")


def api(port: int, path="/api/state", timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.load(r)


def area(state, aid):
    return next(a for a in state["areas"] if a["id"] == aid)


def findings(state, aid=None):
    return [f for a in state["areas"] if aid in (None, a["id"]) for f in a["findings"]]


class Stack:
    """Scratch stack E2: dev, coord, ccg throwaway, stub chat, mcp.json, repo, dashboard process."""

    def __init__(self, tag="s", files=None, dash_port=None, extra_env=None, with_ccg=True, with_chat=True):
        self.tag = f"{tag}{os.getpid() % 1000}{random.randint(0,99)}"
        self.dir = QA / self.tag
        self.dir.mkdir(parents=True)
        self.p_dev, self.p_coord, self.p_chat = pick_port(), pick_port(), pick_port()
        self.p_ccg = pick_port(); self.dash_port = dash_port or pick_port()
        self.n_dev, self.n_coord = f"qa-dash-dev-{self.tag}", f"qa-dash-coord-{self.tag}"
        self.key = "coordination"; self.files = files; self.extra_env = extra_env or {}
        self.with_ccg, self.with_chat = with_ccg, with_chat
        self.proc = None; self.chat = None; self.ccg_name = None

    def up(self, dashboard=True):
        start_fdb(self.n_dev, self.p_dev, bridge=True); seed_dev(self.p_dev)
        start_fdb(self.n_coord, self.p_coord)
        if self.with_ccg:
            self.ccg_up()
        self.repo = make_repo(self.dir, self.files)
        self.state_dir = self.dir / "state"
        coord_sync(self.repo, self.p_coord, self.key, self.state_dir, "bootstrap")
        self.sync()
        if self.with_chat:
            self.chat_start()
        mcp = json.loads((REPO / ".mcp.json").read_text())
        mcp["mcpServers"]["cypher"]["env"]["FALKORDB_PORT"] = str(self.p_dev)
        self.mcp = self.dir / "mcp.json"; self.mcp.write_text(json.dumps(mcp))
        if dashboard:
            self.start_dash()
        return self

    def sync(self):
        coord_sync(self.repo, self.p_coord, self.key, self.state_dir, "sync", "--all")

    def ccg_up(self):
        env = dict(os.environ, CCG_FALKORDB_PORT=str(self.p_ccg))
        r = subprocess.run([str(REPO / "cpg/infra/ccg-falkordb.sh"), "--throwaway", "up"], env=env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("ccg up: " + r.stderr[-400:])
        self.ccg_name = f"ccg-falkordb-tw-{self.p_ccg}"

    def ccg_down(self):
        env = dict(os.environ, CCG_FALKORDB_PORT=str(self.p_ccg))
        return subprocess.run([str(REPO / "cpg/infra/ccg-falkordb.sh"), "--throwaway", "down"], env=env, capture_output=True, text=True)

    def chat_start(self, mode="200"):
        self.chat_ctl = self.dir / "chat.mode"; self.chat_ctl.write_text(mode)
        self.chat = subprocess.Popen([sys.executable, str(EVID / "stub_chat.py"), str(self.p_chat), str(self.chat_ctl)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.time() + 10
        while time.time() < end:
            if ping(self.p_chat): return
            time.sleep(0.2)

    def chat_mode(self, mode):
        self.chat_ctl.write_text(mode)

    def env(self, **over):
        e = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.environ["HOME"],
             "DASHBOARD_PORT": str(self.dash_port), "DASHBOARD_REPO_ROOT": str(self.repo),
             "DASHBOARD_FALKORDB_DEV_PORT": str(self.p_dev), "DASHBOARD_COORD_PORT": str(self.p_coord),
             "DASHBOARD_CCG_PORT": str(self.p_ccg), "DASHBOARD_FALKOR_CHAT_URL": f"http://127.0.0.1:{self.p_chat}",
             "DASHBOARD_MCP_CONFIG": str(self.mcp)}
        e.update(self.extra_env); e.update(over)
        return e

    def start_dash(self, **over):
        self.log = open(self.dir / "dashboard.log", "ab")
        self.proc = subprocess.Popen([str(DASH / "run.sh")], env=self.env(**over), stdout=self.log, stderr=self.log, cwd="/")
        return self.proc

    def wait_ready(self, pred=None, limit=90):
        end = time.time() + limit
        while time.time() < end:
            try:
                s = api(self.dash_port)
                if (pred or complete)(s):
                    return s
            except Exception:
                pass
            time.sleep(1)
        raise TimeoutError("dashboard not ready")

    def stop_dash(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try: self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait()

    def down(self):
        self.stop_dash()
        if self.chat and self.chat.poll() is None:
            self.chat.terminate()
            try: self.chat.wait(5)
            except subprocess.TimeoutExpired: self.chat.kill()
        for n in (self.n_dev, self.n_coord):
            stop_c(n)
        if self.with_ccg:
            self.ccg_down()

    def __enter__(self): return self.up()
    def __exit__(self, *a): self.down()


def complete(s):
    return not any(a["notices"] for a in s["areas"])


# ---- minimal CDP client (stdlib websocket) ----
class WS:
    def __init__(self, url):
        assert url.startswith("ws://")
        hostport, _, path = url[5:].partition("/")
        host, _, port = hostport.partition(":")
        self.s = socket.create_connection((host, int(port)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(4096)
        assert b" 101 " in buf.split(b"\r\n")[0], buf
        self.rest = buf.split(b"\r\n\r\n", 1)[1]

    def _read(self, n):
        while len(self.rest) < n:
            c = self.s.recv(65536)
            if not c: raise EOFError
            self.rest += c
        out, self.rest = self.rest[:n], self.rest[n:]
        return out

    def send(self, text):
        data = text.encode(); hdr = bytearray([0x81]); n = len(data)
        if n < 126: hdr.append(0x80 | n)
        elif n < 65536: hdr.append(0x80 | 126); hdr += struct.pack(">H", n)
        else: hdr.append(0x80 | 127); hdr += struct.pack(">Q", n)
        mask = os.urandom(4); hdr += mask
        self.s.sendall(bytes(hdr) + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def recv(self):
        msg = b""
        while True:
            b1, b2 = self._read(2); op = b1 & 0x0F; n = b2 & 0x7F
            if n == 126: n = struct.unpack(">H", self._read(2))[0]
            elif n == 127: n = struct.unpack(">Q", self._read(8))[0]
            payload = self._read(n)
            if op == 8: raise EOFError
            if op in (1, 0, 2): msg += payload
            if b1 & 0x80 and op in (1, 0, 2): return msg.decode()


class Chrome:
    def __init__(self, width=1366, height=768):
        self.port = pick_port(); self.udd = tempfile.mkdtemp(prefix="qa-dash-chrome-", dir=QA)
        self.proc = subprocess.Popen([CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={self.port}",
                                      f"--user-data-dir={self.udd}", f"--window-size={width},{height}", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.time() + 30
        while time.time() < end:
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=2))
                page = next(t for t in tabs if t["type"] == "page"); break
            except Exception:
                time.sleep(0.3)
        else:
            raise TimeoutError("chrome")
        self.ws = WS(page["webSocketDebuggerUrl"]); self.id = 0; self.events = []
        self.cmd("Page.enable"); self.cmd("Runtime.enable"); self.cmd("Log.enable")
        self.set_viewport(width, height)

    def cmd(self, method, **params):
        self.id += 1; mid = self.id
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == mid:
                if "error" in m: raise RuntimeError(m["error"])
                return m.get("result", {})
            self.events.append(m)

    def set_viewport(self, w, h):
        self.cmd("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)

    def goto(self, url, wait=3.0):
        self.cmd("Page.navigate", url=url); time.sleep(wait)

    def js(self, expr):
        r = self.cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r: raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def shot(self, path):
        d = self.cmd("Page.captureScreenshot", format="png")["data"]
        Path(path).write_bytes(base64.b64decode(d))

    def close(self):
        with contextlib.suppress(Exception): self.cmd("Browser.close")
        with contextlib.suppress(Exception): self.proc.wait(5)
        if self.proc.poll() is None:
            self.proc.kill()
        shutil.rmtree(self.udd, ignore_errors=True)
