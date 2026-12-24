"""Guards and Docker helpers shared by the U0b proofs (docs/plans/dev-environment-switch.md 4.2).

Everything here acts on throwaways only. A name is refused when it is a live one or when Docker
already has it, before any command that changes something. Containers are addressed by the id that
`docker run` returned in this process, volumes only after their label was read back.
"""

import atexit
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

LABEL = "dev-env-u0b"
IMAGE_TAG = "falkordb/falkordb:v4.18.11"
IMAGE_DIGEST = "sha256:2496643cabd67e87fd82458383400c049324daec1fe674ba0db4c5bdaca5d25f"
IMAGE = f"falkordb/falkordb@{IMAGE_DIGEST}"
DATA = "/var/lib/falkordb/data"
# config/falkordb.env of the live database, composed as start_falkordb.sh composes it
MODULE_ARGS = (
    "THREAD_COUNT 8 OMP_THREAD_COUNT 1 CACHE_SIZE 25 MAX_QUEUED_QUERIES 320 "
    "QUERY_MEM_CAPACITY 67108864 ASYNC_DELETE yes TIMEOUT 1000 RESULTSET_SIZE 10000"
)

LIVE_NAMES = {"falkordb-dev", "ccg-falkordb", "falkordb-data"}
LIVE_PORTS = {3000, 6379, 6390, 8000, 8200, 8300}
LIVE_UNIT_PREFIX = "graphmind-"

EXIT_REFUSED = 64
EXIT_CLEANUP_CUT = 70
CLEANUP_LIMIT = 90  # seconds


class Refused(SystemExit):
    def __init__(self, why):
        print(f"REFUSED: {why}", file=sys.stderr, flush=True)
        super().__init__(EXIT_REFUSED)


def check_name(kind, name):
    if name in LIVE_NAMES or name.startswith(LIVE_UNIT_PREFIX):
        raise Refused(f"{kind} name {name!r} is a live name")
    if not re.fullmatch(r"devenv-u0b-[a-z0-9-]+", name):
        raise Refused(f"{kind} name {name!r} does not start with devenv-u0b-")


def check_port(port):
    if port in LIVE_PORTS:
        raise Refused(f"port {port} is a live port")


def script_id(path):
    """First line of a recorded run: which code produced it."""
    h = hashlib.sha256()
    for p in (path, os.path.realpath(__file__)):
        h.update(open(p, "rb").read())
    return {"script": os.path.basename(path), "sha256_with_throwaway_py": h.hexdigest(),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


# Signals. The first SIGTERM, SIGHUP or SIGINT ends the script through its cleanup; further ones are
# ignored, so they cannot cut the cleanup short. Inside `shielded()` the first one waits for the end
# of the block. The script stays killable: CLEANUP_LIMIT seconds after a signal, or after a cleanup
# began, it ends in any case (exit 70), and what it leaves carries its label.
_first = None  # the first signal received
_raised = False
_shields = 0


def _on_signal(sig, _frame):
    global _first
    if _first is None:
        _first = sig
        if not _shields:
            _leave()


def _leave():
    global _raised
    _raised = True
    signal.alarm(CLEANUP_LIMIT)
    sys.exit(128 + _first)


def _cut(*_):
    print("CLEANUP NOT FINISHED in time; look for what is left by label or unit name",
          file=sys.stderr, flush=True)
    os._exit(EXIT_CLEANUP_CUT)


def exit_on_signals():
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, _on_signal)
    signal.signal(signal.SIGALRM, _cut)


@contextlib.contextmanager
def shielded(limit=None):
    global _shields
    _shields += 1
    if limit:
        signal.alarm(limit)
    try:
        yield
    finally:
        _shields -= 1
        if limit and not _raised:
            signal.alarm(0)
    if _first is not None and not _raised and not _shields:
        _leave()


def at_exit(cleanup):
    """`cleanup` once more when the interpreter ends, for a signal that arrives just before the
    caller's own cleanup begins. It must be harmless to repeat."""
    def again():
        with contextlib.suppress(SystemExit), shielded(CLEANUP_LIMIT):
            cleanup()
    atexit.register(again)


def sh(*argv, timeout=120, check=True, stdin=None):
    # In a shield the child gets its own session, or Ctrl-C would reach it through the terminal.
    p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, input=stdin,
                       start_new_session=_shields > 0)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(argv[:4])}... exit {p.returncode}: {p.stderr.strip()}")
    return p


class Docker:
    """The only way the proofs reach Docker. Holds what this process created."""

    def __init__(self, container, volume, token):
        # both checks run before the first Docker command that changes anything
        check_name("container", container)
        check_name("volume", volume)
        for kind, name in (("container", container), ("volume", volume)):
            if sh("docker", kind, "inspect", name, check=False).returncode == 0:
                raise Refused(f"{kind} {name!r} already exists")
        self.name, self.volume, self.token = container, volume, token
        self.ids = []
        self.have_volume = False
        exit_on_signals()
        at_exit(self.cleanup)

    def create_volume(self):
        self.have_volume = True  # before the call: a signal may arrive while it runs
        sh("docker", "volume", "create", "--label", f"{LABEL}={self.token}", self.volume)

    def start(self, redis_args=""):
        with shielded():  # a signal waits until the id is stored
            cid = sh(
                "docker", "run", "-d", "--rm", "--pull=never", "--network=none", "--memory=1g",
                "--label", f"{LABEL}={self.token}", "--name", self.name,
                "-e", f"FALKORDB_ARGS={MODULE_ARGS}", "-e", f"REDIS_ARGS={redis_args}",
                "-v", f"{self.volume}:{DATA}", IMAGE, timeout=60,
            ).stdout.strip()
            assert re.fullmatch(r"[0-9a-f]{64}", cid), cid
            self.ids.append(cid)
        self.assert_mine(cid)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.cli(cid, "PING", check=False).stdout.strip() == "PONG":
                return cid
            time.sleep(0.1)
        raise RuntimeError("throwaway database did not answer PING within 60 s")

    def assert_mine(self, cid):
        if cid not in self.ids:
            raise Refused(f"container id {cid[:12]} was not started by this process")
        i = json.loads(sh("docker", "inspect", cid).stdout)[0]
        mounts = {m["Destination"]: m.get("Name") for m in i["Mounts"]}
        ok = (
            i["Config"]["Labels"].get(LABEL) == self.token
            and i["Image"] == IMAGE_DIGEST
            and mounts.get(DATA) == self.volume
            and not i["HostConfig"]["PortBindings"]
            and i["Name"].lstrip("/") not in LIVE_NAMES
        )
        if not ok:
            raise Refused(f"container {cid[:12]} does not carry this run's signs")
        return i

    def cli(self, cid, *args, check=True, timeout=60):
        assert cid in self.ids
        return sh("docker", "exec", cid, "redis-cli", *args, check=check, timeout=timeout)

    def exec(self, cid, *args, check=True):
        assert cid in self.ids
        return sh("docker", "exec", cid, *args, check=check)

    def running(self, cid):
        p = sh("docker", "inspect", "-f", "{{.State.Running}}", cid, check=False)
        return p.returncode == 0 and p.stdout.strip() == "true"

    def wait_gone(self, cid, limit=30):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            if sh("docker", "inspect", cid, check=False).returncode != 0:
                return
            time.sleep(0.05)
        raise RuntimeError(f"container {cid[:12]} is still there")

    def cleanup(self):
        with shielded(CLEANUP_LIMIT):
            self._cleanup()

    def _cleanup(self):
        # Ids stored by start(), plus any container with this run's own label: a `docker run` that
        # failed half way can leave one that was created and never started.
        for cid in sh("docker", "ps", "-aq", "--no-trunc", "--filter",
                      f"label={LABEL}={self.token}", check=False).stdout.split():
            if cid not in self.ids:
                self.ids.append(cid)
        for cid in self.ids:
            if sh("docker", "inspect", cid, check=False).returncode != 0:
                continue
            self.assert_mine(cid)
            sh("docker", "kill" if self.running(cid) else "rm", cid, check=False)
            self.wait_gone(cid)
        if self.have_volume:
            p = sh("docker", "volume", "inspect", "-f", "{{json .Labels}}", self.volume, check=False)
            if p.returncode == 0:
                labels = json.loads(p.stdout) or {}
                if labels.get(LABEL) != self.token or self.volume in LIVE_NAMES:
                    raise Refused(f"volume {self.volume!r} does not carry this run's label")
                sh("docker", "volume", "rm", self.volume)
            self.have_volume = False


def new_token():
    return f"{os.getpid()}-{os.urandom(3).hex()}"
