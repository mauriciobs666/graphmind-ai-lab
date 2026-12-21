"""The `cypher` MCP probe (plan 3.3, "The cypher probe in detail").

Execs `<repo_root>/cypher-mcp/docker-run.sh` directly (no shell, so no `BASH_ENV`) with an
environment built from scratch, speaks newline-delimited JSON-RPC over its stdio (`GRAPHS`, then
`RETURN 1`), then closes stdin and escalates TERM then KILL on the whole process group.

Only a closed `ReasonClass` leaves this module: the wrapper's stderr is classified here and
logged, never returned. One of two modules that import `subprocess` (the other is
`checks/gitdates.py`).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from dashboard.checks.probe_resp import healthy_result, unhealthy_result
from dashboard.config import DEFAULT_PATH, Config
from dashboard.model import CheckResult, ReasonClass

LOG = logging.getLogger("dashboard.probe.mcp")

SOURCE = "cypher-mcp"
PROTOCOL_VERSION = "2024-11-05"
PREFERRED_GRAPH = "coordination"
# The whole of .mcp.json `cypher` launch shape; anything else is a tripwire, never an exec source.
EXPECTED_COMMAND = "bash"
EXPECTED_ARGS = ["-c", 'exec "$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"']
_HOST_RE = re.compile(r"^[A-Za-z0-9.-]{1,253}$")
_PORT_RE = re.compile(r"^[0-9]{1,5}$")
_STDERR_KEEP = 16_384
_MAX_LINE = 1_048_576  # a longer newline-free run is a bad reply, never buffered whole
_MAX_TOTAL = 8_388_608  # stdout bytes read in one probe
_OVERFLOW = "\0overflow"


class ProbeFailure(Exception):
    """Carries a closed reason class; `raw` is for the log only."""

    def __init__(self, reason: ReasonClass, raw: str = "") -> None:
        super().__init__(reason)
        self.reason: ReasonClass = reason
        self.raw = raw


def classify_stderr(text: str) -> ReasonClass:
    """Map the wrapper's stderr to a class: `docker-run.sh` exits 1 for all of these alike."""
    low = text.lower()
    if (
        "docker not on path" in low
        or "daemon not reachable" in low
        or ("cannot connect to the docker daemon" in low)
    ):
        return "docker-unreachable"
    if (
        "not present locally" in low
        or "not built" in low
        or "no such image" in low
        or "build of" in low
        and "failed" in low
    ):
        return "image-not-built"
    return "bad-reply"


def classify_tool_error(text: str) -> ReasonClass:
    low = text.lower()
    if "refused" in low or "unreachable" in low or "connect" in low:
        return "refused"
    return "bad-reply"


def read_mcp_env(path: Path) -> dict[str, str]:
    """Validated `FALKORDB_HOST`/`FALKORDB_PORT` from `.mcp.json`'s `cypher` entry; nothing else."""
    try:
        entry = json.loads(path.read_text())["mcpServers"]["cypher"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProbeFailure("invalid-config", f"cannot read cypher entry of {path}: {exc!r}")
    if not isinstance(entry, dict):
        raise ProbeFailure("invalid-config", "cypher entry is not an object")
    if entry.get("command") != EXPECTED_COMMAND or entry.get("args") != EXPECTED_ARGS:
        raise ProbeFailure(
            "command-changed", f"command={entry.get('command')!r} args={entry.get('args')!r}"
        )
    env = entry.get("env", {})
    if not isinstance(env, dict):
        raise ProbeFailure("invalid-config", "env is not an object")
    out: dict[str, str] = {}
    if "FALKORDB_HOST" in env:
        host = env["FALKORDB_HOST"]
        if not isinstance(host, str) or not _HOST_RE.fullmatch(host):
            raise ProbeFailure("invalid-config", f"FALKORDB_HOST={host!r}")
        out["FALKORDB_HOST"] = host
    if "FALKORDB_PORT" in env:
        port = env["FALKORDB_PORT"]
        if isinstance(port, int) and not isinstance(port, bool):
            port = str(port)
        if not isinstance(port, str) or not _PORT_RE.fullmatch(port) or not 1 <= int(port) <= 65535:
            raise ProbeFailure("invalid-config", f"FALKORDB_PORT={port!r}")
        out["FALKORDB_PORT"] = str(int(port))
    return out


class _Session:
    """One child process: a reader thread per pipe so no read ever blocks the deadline.

    Pipes are read in binary chunks and decoded with `errors="replace"`; a line is capped at
    `_MAX_LINE` and the stdout total at `_MAX_TOTAL`, so a newline-free flood costs bounded memory.
    """

    def __init__(self, proc: subprocess.Popen[bytes], limit: float) -> None:
        self.proc = proc
        self.limit = limit  # monotonic time after which no wait here may extend the probe
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._err = b""
        self._threads = [
            threading.Thread(target=self._pump_out, args=(proc.stdout,), daemon=True),
            threading.Thread(target=self._pump_err, args=(proc.stderr,), daemon=True),
        ]
        for t in self._threads:
            t.start()

    def _pump_out(self, pipe: IO[bytes]) -> None:
        buf, total = b"", 0
        try:
            while chunk := pipe.read1(65536):
                total += len(chunk)
                buf += chunk
                while (nl := buf.find(b"\n")) >= 0:
                    line, buf = buf[: nl + 1], buf[nl + 1 :]
                    self._lines.put(line.decode("utf-8", errors="replace"))
                if len(buf) > _MAX_LINE or total > _MAX_TOTAL:
                    self._lines.put(_OVERFLOW)
                    return
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(None)

    def _pump_err(self, pipe: IO[bytes]) -> None:
        try:
            while chunk := pipe.read1(65536):
                self._err = (self._err + chunk)[-_STDERR_KEEP:]
        except (OSError, ValueError):
            pass

    def _left(self) -> float:
        return max(0.0, self.limit - time.monotonic())

    def stderr_text(self, settle_s: float = 0.0) -> str:
        if settle_s:
            self._threads[1].join(min(settle_s, self._left()))
        return self._err.decode("utf-8", errors="replace")

    def send(self, message: dict[str, Any]) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write((json.dumps(message) + "\n").encode())
            self.proc.stdin.flush()
        except (OSError, ValueError):
            raise ProbeFailure(self._exit_reason(), "child closed its stdin") from None

    def _exit_reason(self) -> ReasonClass:
        """Never waits past `limit`: the verdict must beat the scheduler's own timeout."""
        try:
            self.proc.wait(min(1.0, self._left()))
        except subprocess.TimeoutExpired:
            pass
        return classify_stderr(self.stderr_text(settle_s=0.5))

    def await_result(self, request_id: int, deadline: float) -> dict[str, Any]:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProbeFailure("timeout", f"no reply to request {request_id}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise ProbeFailure("timeout", f"no reply to request {request_id}") from None
            if line is None:
                raise ProbeFailure(self._exit_reason(), "child exited before replying")
            if line == _OVERFLOW:
                raise ProbeFailure("bad-reply", "child output exceeded the line or total cap")
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                raise ProbeFailure("bad-reply", f"non-JSON line: {line[:200]!r}") from None
            if not isinstance(msg, dict):
                raise ProbeFailure("bad-reply", f"non-object line: {line[:200]!r}")
            if "method" in msg and "id" not in msg:
                continue  # a server notification
            if msg.get("id") != request_id:
                continue
            if "error" in msg or not isinstance(msg.get("result"), dict):
                raise ProbeFailure("bad-reply", f"error reply: {line[:200]!r}")
            return msg["result"]


def _tool_text(result: dict[str, Any]) -> tuple[bool, str]:
    content = result.get("content")
    text = ""
    if isinstance(content, list) and content and isinstance(content[0], dict):
        text = str(content[0].get("text", ""))
    return result.get("isError") is True, text


def _pick_graph(graphs_text: str) -> str:
    """`GRAPHS` answers `graphs=N` then one name per line: `coordination` if listed, else first."""
    lines = [ln.strip() for ln in graphs_text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("graphs="):
        # The real server answers a dead FalkorDB with a plain (isError false) text such as
        # "FalkorDB unreachable at host:port ...": classify it, never call it healthy.
        raise ProbeFailure(classify_tool_error(graphs_text), f"GRAPHS reply: {graphs_text[:300]}")
    names = lines[1:]
    if lines[0] == "graphs=0" or not names:
        # the server is up but lists nothing (it cannot reach FalkorDB, or it is empty)
        raise ProbeFailure("refused", "GRAPHS listed no graph")
    return PREFERRED_GRAPH if PREFERRED_GRAPH in names else names[0]


class CypherMcpProbe:
    source = SOURCE
    areas = ("health",)

    def __init__(
        self,
        repo_root: Path,
        mcp_config: Path,
        *,
        depends_on: tuple[str, ...] = ("falkordb-dev",),
        timeout_s: float = 12.0,
        path: str = DEFAULT_PATH,
        home: str | None = None,
        docker_host: str | None = None,
        docker_context: str | None = None,
        command: Sequence[str] | None = None,
        extra_env: Mapping[str, str] | None = None,
        check_docker: bool = True,
        protocol_timeout_s: float = 6.0,
        grace_s: float = 3.0,
        term_s: float = 2.0,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.mcp_config = Path(mcp_config)
        self.depends_on = depends_on
        self.timeout_s = timeout_s
        self.path = path
        self.home = home if home is not None else os.path.expanduser("~")
        self.docker_host = docker_host
        self.docker_context = docker_context
        self.command = tuple(command) if command else None  # test seam only (config-guarded)
        self.extra_env = dict(extra_env) if extra_env else {}  # test seam only
        self.check_docker = check_docker
        self.protocol_timeout_s = protocol_timeout_s
        self.grace_s = grace_s
        self.term_s = term_s
        self._popen = popen
        self._clock = clock
        self._docker_warned = False

    @classmethod
    def from_config(cls, cfg: Config) -> CypherMcpProbe:
        return cls(
            cfg.repo_root,
            cfg.mcp_config,
            timeout_s=cfg.check_timeout_s,
            path=cfg.path,
            docker_host=cfg.docker_host,
            docker_context=cfg.docker_context,
            command=cfg.cypher_command,
            extra_env=cfg.cypher_env,
        )

    # -- construction of what the child sees -------------------------------------------------

    def argv(self) -> list[str]:
        if self.command:
            return list(self.command)
        return [str(self.repo_root / "cypher-mcp" / "docker-run.sh")]

    def child_env(self, from_mcp_json: Mapping[str, str]) -> dict[str, str]:
        """Built from scratch: never `os.environ`, never anything `.mcp.json` adds."""
        env = {"PATH": self.path, "HOME": self.home, "CYPHER_MCP_NO_AUTOBUILD": "1"}
        env.update(from_mcp_json)
        if self.docker_host:
            env["DOCKER_HOST"] = self.docker_host
        if self.docker_context:
            env["DOCKER_CONTEXT"] = self.docker_context
        env.update(self.extra_env)
        return env

    # -- the check ---------------------------------------------------------------------------

    def run(self) -> CheckResult:
        try:
            self._probe()
        except ProbeFailure as failure:
            LOG.warning("cypher-mcp probe failed (%s): %s", failure.reason, failure.raw[-2000:])
            return unhealthy_result(SOURCE, failure.reason, self._clock)
        except Exception:  # noqa: BLE001 - a probe never raises
            LOG.exception("cypher-mcp probe crashed")
            return unhealthy_result(SOURCE, "unexpected", self._clock)
        return healthy_result(SOURCE, self._clock)

    def _probe(self) -> None:
        start = time.monotonic()
        env = self.child_env(read_mcp_env(self.mcp_config))
        needs_docker = self.command is None and self.check_docker
        if needs_docker and not shutil.which("docker", path=self.path):
            if not self._docker_warned:
                self._docker_warned = True
                LOG.warning("docker not found on DASHBOARD_PATH=%s", self.path)
            raise ProbeFailure("docker-unreachable", f"docker not on PATH={self.path}")
        try:
            proc = self._popen(
                self.argv(),
                env=env,
                cwd="/",
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProbeFailure("unexpected", f"cannot start {self.argv()[0]}: {exc!r}") from None
        # One budget: the whole probe, shutdown included, ends 1 s before `timeout_s`.
        end = start + self.timeout_s - 1.0
        limit = max(
            start + 0.1, min(start + self.protocol_timeout_s, end - self.grace_s - self.term_s)
        )
        session = _Session(proc, limit)
        try:
            try:
                self._converse(session, limit)
            except ProbeFailure as failure:
                tail = session.stderr_text()
                if tail:
                    failure.raw = f"{failure.raw}\nchild stderr:\n{tail}"
                raise
        finally:
            self._shutdown(proc)

    def _converse(self, session: _Session, deadline: float) -> None:
        session.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "dashboard-probe", "version": "0"},
                },
            }
        )
        session.await_result(1, deadline)
        session.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        graph = self._query(session, 2, "x", "GRAPHS", deadline)
        answer = self._query(session, 3, _pick_graph(graph), "RETURN 1", deadline)
        if not answer.startswith("graph="):  # a query result, not an error text
            raise ProbeFailure(classify_tool_error(answer), f"RETURN 1 reply: {answer[:300]}")

    @staticmethod
    def _query(session: _Session, request_id: int, graph: str, cypher: str, deadline: float) -> str:
        session.send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": "query", "arguments": {"graph": graph, "cypher": cypher}},
            }
        )
        is_error, text = _tool_text(session.await_result(request_id, deadline))
        if is_error:
            raise ProbeFailure(classify_tool_error(text), f"tool error: {text[:500]}")
        return text

    def _shutdown(self, proc: subprocess.Popen[bytes]) -> None:
        """Close stdin, wait `grace_s`, TERM the group, wait `term_s`, KILL the group."""
        try:
            assert proc.stdin is not None
            proc.stdin.close()
        except (OSError, ValueError, AssertionError):
            pass
        pgid = proc.pid  # start_new_session: the child leads its own group
        try:
            proc.wait(self.grace_s)
        except subprocess.TimeoutExpired:
            self._signal_group(pgid, signal.SIGTERM)
            try:
                proc.wait(self.term_s)
            except subprocess.TimeoutExpired:
                pass
        self._signal_group(pgid, signal.SIGKILL)  # descendants that outlived the leader
        proc.wait()

    @staticmethod
    def _signal_group(pgid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
