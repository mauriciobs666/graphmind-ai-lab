"""An ephemeral FalkorDB for the read-plumbing live tests: its own container, its own port.

Never touches `falkordb-dev` or any other running instance: the container is named by this
process, bound to a free loopback port outside the shared ones, started with `--rm` and no
volume, and stopped by that name only. Test code may write to it (building a scratch mirror);
the dashboard's own code under test only ever reads.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
import uuid

IMAGE = "falkordb/falkordb:v4.18.11"
SHARED_PORTS = {6379, 6390, 3000, 8200}


def free_port() -> int:
    for _ in range(50):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in SHARED_PORTS:
            return port
    raise RuntimeError("no free port")


def _ping(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1) as s:
            s.settimeout(1)
            s.sendall(b"*1\r\n$4\r\nPING\r\n")
            return s.recv(16).startswith(b"+PONG")
    except OSError:
        return False


class EphemeralFalkorDB:
    host = "127.0.0.1"

    def __init__(self) -> None:
        self.port = free_port()
        self.name = f"dashboard-test-{os.getpid()}-{uuid.uuid4().hex[:6]}"

    def start(self) -> EphemeralFalkorDB:
        assert self.port not in SHARED_PORTS
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self.name,
                "-p",
                f"127.0.0.1:{self.port}:6379",
                IMAGE,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        end = time.time() + 60
        while time.time() < end:
            if _ping(self.port):
                return self
            time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"{self.name} did not answer PING")

    def stop(self) -> None:
        # our own container, by its unique name
        subprocess.run(["docker", "stop", "-t", "2", self.name], capture_output=True)

    def __enter__(self) -> EphemeralFalkorDB:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
