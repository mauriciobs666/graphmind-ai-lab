#!/usr/bin/env python3
"""Test of claude/scripts/wait-for-mcp-server.sh against throwaway servers on free local ports.

    claude/scripts/test-wait-for-mcp-server.py              # about 10 s
    claude/scripts/test-wait-for-mcp-server.py --mutants    # also: each planted defect must turn it red
"""

import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "wait-for-mcp-server.sh"


class Server:
    """Answers `status(seconds since its start)`; None: accepts and never answers."""

    def __init__(self, status):
        self.status, self.began, self.requests, self.open = status, time.monotonic(), [], []
        self.socket = socket.create_server(("127.0.0.1", 0), backlog=64)
        self.port = self.socket.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.socket.accept()
            except OSError:
                return
            status = self.status(time.monotonic() - self.began)
            self.open.append(conn)
            if status is None:
                self.requests.append("")
                continue
            self.requests.append(conn.recv(4096).decode().split("\r\n")[0])
            conn.sendall(f"HTTP/1.1 {status} x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
            conn.close()


def run(script, url, **more):
    env = {"PATH": os.environ["PATH"]} | more | ({"CLAUDE_CODE_MCP_SERVER_URL": url} if url else {})
    began = time.monotonic()
    p = subprocess.Popen([script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        p.communicate()
        return 99, ["did not end"]
    took, wrong = time.monotonic() - began, []
    if (p.returncode, out, err) != (0, "{}\n", ""):
        wrong.append(f"exit {p.returncode}, out {out!r}, err {err!r}")
    try:
        os.killpg(p.pid, 0)
        wrong.append("left a process")
    except ProcessLookupError:
        pass
    return took, wrong


def between(low, high, found):
    took, wrong = found
    return wrong + ([] if low <= took <= high else [f"took {took:.1f} s, not {low} to {high}"])


def url(port):
    return f"http://localhost:{port}/mcp"


def closed_port(script):
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    return between(7.5, 9.5, run(script, url(port)))


def never_answers(script):
    s = Server(lambda t: None)
    wrong = between(7.5, 9.5, run(script, url(s.port)))
    return wrong + ([] if len(s.requests) > 3 else [f"{len(s.requests)} requests: one of them took it all"])


def answers_503(script):
    return between(7.5, 9.5, run(script, url(Server(lambda t: 503).port)))


def ready_after_3_s(script):
    s = Server(lambda t: 200 if t > 3 else 503)
    wrong = between(2.5, 5, run(script, url(s.port)))
    return wrong + ([] if set(s.requests) == {"GET /health HTTP/1.1"} else [f"asked {set(s.requests)}"])


def ready(script):
    return between(0, 1.5, run(script, url(Server(lambda t: 200).port)))


def no_address(script):
    return between(0, 1, run(script, None))


def no_curl(script):
    with tempfile.TemporaryDirectory() as d:
        os.symlink(shutil.which("sleep"), f"{d}/sleep")
        copy = Path(d) / "script"
        text, n = re.subn(r"^PATH=.*", f"PATH={d}", Path(script).read_text(), flags=re.M)
        copy.write_text(text)
        copy.chmod(0o755)
        return between(0, 1, run(copy, url(9))) + ([] if n == 1 else ["the script sets no PATH"])


def nothing_of_the_project_runs(script):
    """S23: neither a `curl` on the caller's PATH nor its BASH_ENV."""
    s = Server(lambda t: 200)
    with tempfile.TemporaryDirectory() as d:
        for name in ("curl", "env.sh"):
            (Path(d) / name).write_text(f"#!/bin/sh\n: >{d}/ran-{name}\n")
            (Path(d) / name).chmod(0o755)
        took, wrong = run(script, url(s.port), PATH=f"{d}:{os.environ['PATH']}", BASH_ENV=f"{d}/env.sh")
        return wrong + [f"{f.name}" for f in Path(d).glob("ran-*")] + ([] if s.requests else ["the server was not asked"])


def proxy_not_used(script):
    proxy, s = Server(lambda t: 200), Server(lambda t: 200)
    p = f"http://127.0.0.1:{proxy.port}"
    took, wrong = run(script, url(s.port), http_proxy=p, HTTP_PROXY=p, ALL_PROXY=p, all_proxy=p)
    return wrong + (["the proxy was asked"] if proxy.requests else []) + ([] if s.requests else ["the server was not asked"])


CASES = [closed_port, never_answers, answers_503, ready_after_3_s, ready, no_address, no_curl, proxy_not_used,
         nothing_of_the_project_runs]
MUTANTS = [
    ("no limit on a request", " --max-time 1", ""),
    ("no limit on the wait", '[ "$((10#$REPLY))" -le "$last" ] || break', "true"),
    ("a wait of 12 s", "+ 800", "+ 1200"),
    ("any answer will do", " -f", ""),
    ("the proxy is used", " --noproxy '*'", ""),
    ("asks /mcp", "${url%/mcp}/health", "$url"),
    ("no answer without curl", " && command -v curl >/dev/null 2>&1", ""),
    ("the caller's PATH", "PATH=/usr/local/bin:/usr/bin:/bin\n", ""),
    ("the caller's BASH_ENV", "#!/bin/bash -p", "#!/bin/bash"),
    ("prints nothing", "echo '{}'", ":"),
]


def run_cases(script):
    with ThreadPoolExecutor(len(CASES)) as pool:
        return {c.__name__: w for c, w in zip(CASES, pool.map(lambda c: c(str(script)), CASES)) if w}


def main():
    failures = run_cases(SCRIPT)
    for name, wrong in failures.items():
        print(f"FAIL {name}: {'; '.join(wrong)}")
    survivors = 0
    if "--mutants" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            for what, old, new in MUTANTS:
                text = SCRIPT.read_text()
                assert old in text, what
                copy = Path(d) / what.replace(" ", "-").replace("/", "")
                copy.write_text(text.replace(old, new))
                copy.chmod(0o755)
                red = run_cases(copy)
                print(f"mutant {what}: " + (f"killed by {', '.join(red)}" if red else "SURVIVED"), flush=True)
                survivors += not red
    print(f"passed={len(CASES) - len(failures)} failed={len(failures)}" + (f" survivors={survivors}" if "--mutants" in sys.argv else ""))
    return 1 if failures or survivors else 0


if __name__ == "__main__":
    sys.exit(main())
