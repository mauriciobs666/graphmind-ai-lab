#!/usr/bin/python3
"""The data-critical steps of the activation (docs/plans/dev-environment-switch.md 4.5), one command each.

    activation.py begin        --live                    step 1: the database's run, settings and log
    activation.py copy         --live --folder F before  steps 2 and 3: SAVE, copy, check, inventory
    activation.py same         --live --folder F         before every later step up to the stop
    activation.py stopped      --live --folder F --exit N --output FILE   step 5: what `dev-env stop --yes` gave
    activation.py copy         --live --folder F after-stop               step 6: second copy, compared with the first
    activation.py compare      --live --folder F [--with before]          step 7: SAVE, then live against a copy
    activation.py restore      --live --folder F --sha256 S               after the owner has chosen the copy
    activation.py rehearse     --commit C --scratch DIR [--case good|missing|crash] [--out FILE]

The last line is YES (exit 0) or NO (exit 1); 64: refused, nothing was done. It merges, starts and stops
nothing. On the live volume it writes only through `SAVE` and `restore`. Without `--live` the target is a
throwaway described by `--target FILE`, and every live name, port and path is refused.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import pwd
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import throwaway as t  # noqa: E402

HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)
LIVE_STATE = HOME / ".local/state/graphmind-ai-lab"
LIVE_BACKUP = LIVE_STATE / "backup"
LIVE = {"db_container": "falkordb-dev", "db_volume": "falkordb-data", "db_port": 6379, "state_dir": str(LIVE_STATE)}
LIVE_DIRS = (LIVE_STATE, HOME / "prg/graphmind-ai-lab", HOME / ".config", HOME / ".claude")
NOT_COMPARED = "ws:test"
SAVED_LINE = "Main database: stopped; every write that it had confirmed is saved"
BUSY = "ERR Background save already in progress"
DUMP = f"{t.DATA}/dump.rdb"


class No(Exception):
    """The step's answer is no."""


def yes(text):
    print(f"YES: {text}", flush=True)


# The target and the folder of one activation

def target(args):
    if args.live:
        if args.target:
            raise t.Refused("--live and --target exclude each other")
        return LIVE
    if not args.target:
        raise t.Refused("neither --live nor --target")
    cfg = json.loads(Path(args.target).read_text())
    for key in ("db_container", "db_volume"):
        if cfg[key] in t.LIVE_NAMES or not re.fullmatch(r"devenv-test-[a-z0-9-]+", cfg[key]):
            raise t.Refused(f"{key} {cfg[key]!r} is no throwaway's name")
    t.check_port(int(cfg["db_port"]))
    not_live(cfg["state_dir"])
    return {key: cfg[key] for key in LIVE}


def not_live(path):
    real = Path(os.path.realpath(path))
    if any(real == d or d in real.parents for d in map(Path, map(os.path.realpath, LIVE_DIRS))):
        raise t.Refused(f"{path} is a live path")


class Folder:
    """The copies, the log and `state.json` of one activation."""

    def __init__(self, args, tgt, new=False):
        self.path = Path(args.folder) if args.folder else None
        if args.live:
            if new:
                self.path = LIVE_BACKUP / time.strftime("%Y%m%dT%H%M%S")
            if not self.path or Path(os.path.realpath(self.path)).parent != LIVE_BACKUP:
                raise t.Refused(f"--folder is not in {LIVE_BACKUP}")
        elif not self.path:
            raise t.Refused("--folder is missing")
        else:
            not_live(self.path)
        self.file = self.path / "state.json"
        if new:
            self.path.mkdir(mode=0o700, parents=True)
            self.state = {"target": tgt}
        else:
            self.state = json.loads(self.file.read_text())
            if self.state["target"] != tgt:
                raise t.Refused("this folder belongs to another target")

    def put(self, **values):
        self.state |= values
        new = self.path / "state.new"
        new.write_text(json.dumps(self.state, indent=1))
        new.replace(self.file)


# Reading Docker and the database

def inspect(name):
    p = t.sh("docker", "container", "inspect", name, check=False)
    if p.returncode:
        if "No such container" in p.stderr:
            return None
        raise No(f"Docker cannot say: {p.stderr.strip()}")
    return json.loads(p.stdout)[0]


def database(tgt):
    """The running container of the target, or No."""
    c = inspect(tgt["db_container"])
    if not c or not c["State"]["Running"]:
        raise No(f"the database {tgt['db_container']} is not running. Start, stop and restore nothing: keep the log, "
                 "tell the owner that writes since the last save may be missing (plan 4.5, One run)")
    if [m.get("Name") for m in c["Mounts"] if m["Destination"] == t.DATA] != [tgt["db_volume"]]:
        raise No(f"{tgt['db_container']} does not have the volume {tgt['db_volume']} at {t.DATA}")
    return c


def run_of(c):
    return [c["Id"], c["State"]["StartedAt"]]


def same_run(folder, tgt):
    c = database(tgt)
    if run_of(c) != folder.state["run"]:
        raise No(f"this is another run of the database: {run_of(c)}, not {folder.state['run']}. Keep the log "
                 f"{folder.path / 'database.log'}, tell the owner, and begin again at step 1")
    return c["Id"]


def redis(cid, *words, timeout=60):
    """The reply as data. Anything that is not a reply is an error, never an empty result."""
    p = t.sh("docker", "exec", cid, "redis-cli", "-e", "--json", *words, check=False, timeout=timeout)
    try:
        if p.returncode == 0:
            return json.loads(p.stdout)
    except ValueError:
        pass
    raise No(f"{' '.join(words)[:120]}: {(p.stdout + p.stderr).strip()[:300]}")


def save(cid):
    end = time.monotonic() + 120
    while True:
        said = t.sh("docker", "exec", cid, "redis-cli", "SAVE", check=False, timeout=130).stdout.strip()
        if said == "OK":
            return
        if said != BUSY or time.monotonic() > end:
            raise No(f"SAVE failed: {said!r}")
        time.sleep(1)


def settings(cid):
    graph = redis(cid, "GRAPH.CONFIG", "GET", "*")  # pairs
    return {"redis": redis(cid, "CONFIG", "GET", "*"), "graph": dict(graph)}


COUNTS = {"nodes": "MATCH (n) RETURN count(n)", "relationships": "MATCH ()-[r]->() RETURN count(r)",
          "indexes": "CALL db.indexes() YIELD label RETURN count(label)",
          "constraints": "CALL db.constraints() YIELD label RETURN count(label)"}


def graphs(cid):
    return sorted(g for g in redis(cid, "GRAPH.LIST") if g != NOT_COMPARED)


def inventory(cid):
    found = {}
    for g in graphs(cid):
        found[g] = {}
        for what, query in COUNTS.items():
            value = redis(cid, "GRAPH.RO_QUERY", g, query, "TIMEOUT", "30000")[1][0][0]
            if type(value) is not int:
                raise No(f"{g}: {what} is {value!r}")
            found[g][what] = value
    return found


def less(now, before):
    """What is missing or lower. More is expected."""
    out = [f"graph {g} is missing" for g in before if g not in now]
    return out + [f"{g}: {what} {now[g][what]}, was {n}" for g in before if g in now
                  for what, n in before[g].items() if now[g][what] < n]


def show(found):
    for g, n in found.items():
        print(f"  {g}: " + ", ".join(f"{v} {k}" for k, v in n.items()))


# Copies

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def helper(volume, mode, shell, *words, stdin=None, stdout=subprocess.PIPE):
    """A short-lived container on a volume. `mode` ro or rw. The volume has to exist: Docker would make it."""
    t.sh("docker", "volume", "inspect", volume)
    with t.shielded():
        p = subprocess.run(
            ["docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--label", f"{t.LABEL}=helper",
             "-v", f"{volume}:/volume:{mode}", "--entrypoint", "sh", t.IMAGE, "-euc", shell, "sh", *words],
            stdin=stdin or subprocess.DEVNULL, stdout=stdout, stderr=subprocess.PIPE, timeout=300, start_new_session=True)
    if p.returncode:
        raise No(f"the helper container failed: {p.stderr.decode().strip()}")
    return (p.stdout or b"").decode().strip()


def copy_out(folder, name, argv=None, volume=None):
    path = folder.path / f"{name}.rdb"
    if path.exists() and name not in folder.state["copies"]:  # of an earlier try that got no YES
        path.rename(f"{path}.unchecked-{time.strftime('%Y%m%dT%H%M%S')}")
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        if argv:
            p = subprocess.run(argv, stdout=f, stderr=subprocess.PIPE, timeout=300)
            if p.returncode:
                raise No(f"the copy failed: {p.stderr.decode().strip()}")
        else:
            helper(volume, "ro", "cat /volume/dump.rdb", stdout=f)
        f.flush()
        os.fsync(f.fileno())
    return path, sha(path)


def checked(path, digest):
    """The inventory of a copy, from a throwaway that loads a second copy of it. The backup is never mounted."""
    token = t.new_token()
    d = t.Docker(f"devenv-u0b-act-{token}", f"devenv-u0b-act-{token}", token)
    try:
        d.create_volume()
        with open(path, "rb") as f:
            got = helper(d.volume, "rw", "cat >/volume/dump.rdb; sha256sum </volume/dump.rdb", stdin=f)
        if got.split()[0] != digest:
            raise No("the throwaway's copy differs from the backup")
        cid = d.start()
        d.cli(cid, "CONFIG", "SET", "save", "")
        found = inventory(cid)
    except RuntimeError as exc:
        raise No(f"the copy {path.name} does not load: {exc}") from None
    finally:
        d.cleanup()
    if sha(path) != digest:
        raise No(f"{path.name} changed during its check")
    return found


@contextlib.contextmanager
def locked(tgt):
    """`dev-env.lock`, so that no start or stop runs meanwhile, and nobody on the volume."""
    with open(os.open(Path(tgt["state_dir"], "dev-env.lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise No("a dev-env start or stop is running") from None
        nobody_mounts(tgt)
        yield


def nobody_mounts(tgt):
    ids = t.sh("docker", "ps", "-q", "--no-trunc").stdout.split()
    for c in json.loads(t.sh("docker", "inspect", *ids).stdout) if ids else []:
        if any(m.get("Name") == tgt["db_volume"] or f"/{tgt['db_volume']}/" in m.get("Source", "") for m in c["Mounts"]):
            raise No(f"the running container {c['Name'].lstrip('/')} ({c['Id'][:12]}) mounts {tgt['db_volume']}")


# The steps

def begin(args, tgt):
    c = database(tgt)
    folder = Folder(args, tgt, new=True)
    found = settings(c["Id"])
    if found["redis"]["appendonly"] != "no" or found["redis"]["dbfilename"] != "dump.rdb" or \
            os.path.realpath(found["redis"]["dir"]) != t.DATA:
        raise No("the database does not keep its data in dump.rdb alone: these copies would not be the whole")
    log = os.open(folder.path / "database.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    follower = subprocess.Popen(["docker", "logs", "-f", c["Id"]], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True)
    folder.put(run=run_of(c), settings=found, follower=follower.pid, copies={})
    time.sleep(1)
    same(args, tgt, quiet=True, folder=folder)
    print(f"container {c['Id']}\nstarted   {c['State']['StartedAt']}\nlog       {folder.path / 'database.log'}")
    yes(f"noted. For all later steps: --folder {folder.path}")


def same(args, tgt, quiet=False, folder=None):
    folder = folder or Folder(args, tgt)
    cid = same_run(folder, tgt)
    try:
        words = Path(f"/proc/{folder.state['follower']}/cmdline").read_bytes()
    except OSError:
        words = b""
    if cid.encode() not in words:
        raise No("the same run, but its log is no longer being kept: begin again at step 1")
    if not quiet:
        yes("the same run as in step 1, and its log is being kept")


def copy(args, tgt):
    folder = Folder(args, tgt)
    if args.which == "before":
        same(args, tgt, quiet=True, folder=folder)
        cid = folder.state["run"][0]
        save(cid)
        path, digest = copy_out(folder, "before", ["docker", "exec", cid, "cat", DUMP])
        listed = graphs(cid)
        found = checked(path, digest)
        if sorted(found) != listed:
            raise No(f"the copy holds {sorted(found)}, the database lists {listed}")
        same(args, tgt, quiet=True, folder=folder)
    else:
        if not folder.state.get("stopped"):
            raise No("step 5 has no YES: nothing is copied, started or restored until that is understood")
        with locked(tgt):
            path, digest = copy_out(folder, "after-stop", volume=tgt["db_volume"])
            found = checked(path, digest)
            nobody_mounts(tgt)
            if helper(tgt["db_volume"], "ro", "sha256sum </volume/dump.rdb").split()[0] != digest:
                raise No("the volume's dump.rdb changed during the check")
    folder.put(copies=folder.state["copies"] | {args.which: {"sha256": digest, "inventory": found}})
    show(found)
    print(f"{path}\nsha256 {digest}")
    if args.which == "after-stop":
        gone = less(found, folder.state["copies"]["before"]["inventory"])
        if gone:
            raise No("less than in the first copy; the owner decides before anything starts:\n  " + "\n  ".join(gone))
    yes(f"{path.name} loads and holds {len(found)} graphs")


def stopped(args, tgt):
    folder = Folder(args, tgt)
    said = Path(args.output).read_text()
    if args.exit != 0 or SAVED_LINE not in said:
        line = "\n".join(re.findall("^ *Main database: .*", said, re.M))
        raise No(f"`dev-env stop` ended with exit {args.exit} {'with' if SAVED_LINE in said else 'without'} the line "
                 f"{SAVED_LINE!r}; it said: {line.strip()!r}. Nothing further is "
                 "stopped, started or restored until the reason is understood")
    c = inspect(folder.state["run"][0])
    if c and (c["State"]["Running"] or c["State"]["ExitCode"] != 0):
        raise No(f"the container of step 1 is {c['State']['Status']}, exit code {c['State']['ExitCode']}")
    nobody_mounts(tgt)
    # A stop that ended another run of the database would say the same: the noted run's own log has to show it.
    log, end = folder.path / "database.log", time.monotonic() + 10
    while not re.search(r"User requested shutdown[\s\S]*DB saved on disk[\s\S]*bye bye", text := log.read_text(errors="replace")):
        if time.monotonic() > end:
            raise No("the log of the run noted in step 1 does not end with a save and a shutdown. Its last lines:\n  "
                     + "\n  ".join(text.splitlines()[-8:]))
        time.sleep(0.5)
    folder.put(stopped=True)
    yes("the run of step 1 saved and ended, and nobody has the volume")


def compare(args, tgt):
    folder = Folder(args, tgt)
    c = database(tgt)
    save(c["Id"])
    found = inventory(c["Id"])
    now = settings(c["Id"])
    if run_of(database(tgt)) != run_of(c):
        raise No("the database went down during this step: tell the owner, and repeat it once")
    show(found)
    host = c["HostConfig"]
    print(f"container: --rm {host['AutoRemove']}, restart {host['RestartPolicy']['Name']}, log {host['LogConfig']}")
    for part, was in folder.state["settings"].items():
        for key in sorted(was.keys() | now[part].keys()):
            if was.get(key) != now[part].get(key):
                print(f"{'expected' if key == 'save' else 'TELL THE OWNER'}: setting {key} was {was.get(key)!r}, "
                      f"is {now[part].get(key)!r}")
    gone = less(found, folder.state["copies"][args.with_]["inventory"])
    if gone:
        raise No(f"less than in {args.with_}.rdb; nothing is restored until the owner has seen this and chosen the copy:\n  "
                 + "\n  ".join(gone))
    yes(f"every graph of {args.with_}.rdb is there, no count is lower")


# The new file is complete and checked under another name first, and takes the old one's place in one step:
# with no dump.rdb, even for a moment, a database that starts would be empty and save that.
RESTORE = """
cd /volume; new="restore-$2.tmp"; trap 'rm -f "$new"' EXIT
cat >"$new"; [ "$(sha256sum <"$new" | cut -d' ' -f1)" = "$1" ]; chmod 644 "$new"; sync
if [ -e dump.rdb ]; then ln dump.rdb "dump.rdb.replaced-$2"; fi
mv -f "$new" dump.rdb; sync; sha256sum <dump.rdb
"""


def restore(args, tgt):
    folder = Folder(args, tgt)
    names = [n for n, c in folder.state["copies"].items() if c["sha256"] == args.sha256]
    if not names or sha(path := folder.path / f"{names[0]}.rdb") != args.sha256:
        raise t.Refused("no copy in this folder has that SHA-256")
    when = time.strftime("%Y%m%dT%H%M%S")
    with locked(tgt), open(path, "rb") as f:
        got = helper(tgt["db_volume"], "rw", RESTORE, args.sha256, when, stdin=f)
    if got.split()[0] != args.sha256:
        raise No(f"the volume's dump.rdb has {got}")
    yes(f"{path.name} is the volume's dump.rdb now; the old one is dump.rdb.replaced-{when} beside it. Next: "
        f"start, then compare --with {names[0]}")


# The rehearsal

def rehearse(args):
    import shutil
    import tempfile
    here = Path(__file__).resolve()
    repo = here.parents[3]
    not_live(args.scratch)
    root = Path(tempfile.mkdtemp(prefix="devenv-test-rehearsal-", dir=args.scratch))
    t.exit_on_signals()
    t.at_exit(lambda: shutil.rmtree(root, ignore_errors=True))

    def git(*words):
        return subprocess.run(["git", "-C", repo, *words], check=True, capture_output=True).stdout
    commit = git("rev-parse", args.commit).decode().strip()
    # A repository for the sandbox: these parts of the commit, all else this checkout's. The servers need
    # Python environments at a path of their own: `stop` finds this repository's servers by it, and another
    # build's test server would hold back the stop, as ours would hold back theirs.
    tree = root / "tree"
    tree.mkdir()
    subprocess.run(["tar", "-x", "-C", tree], input=git("archive", commit, "dev-env", "falkor-chat", "dashboard"),
                   check=True)
    for part in repo.iterdir():
        if part.name != ".git" and not (tree / part.name).exists():
            (tree / part.name).symlink_to(part)
    for part in ("falkor-chat/server", "dashboard"):
        shutil.copytree(repo / part / ".venv", tree / part / ".venv", symlinks=True)
        for file in (*(tree / part / ".venv/bin").iterdir(),
                     *(tree / part).glob(".venv/lib/python*/site-packages/__editable__*")):
            if file.is_file() and not file.is_symlink() and file.stat().st_size < 100_000:
                file.write_bytes(file.read_bytes().replace(str(repo).encode(), str(tree).encode()))
    server = tree / "falkor-chat/server"
    version = subprocess.run([server / ".venv/bin/python", "-V"], check=True, capture_output=True).stdout
    (server / ".venv/.install-stamp").write_text(hashlib.sha256(  # as server_venv.sh makes it: nothing to install
        (server / "pyproject.toml").read_bytes() + f"{server}\n".encode() + version).hexdigest() + "\n")
    old = root / "start_falkordb.sh"  # the live database was started by main's script, not by the new one
    old.write_bytes(git("show", "main:falkor-chat/scripts/start_falkordb.sh"))
    parts = ["cpg/infra", "cypher-mcp"]
    changed = git("diff", "--name-only", commit, "--", *parts).decode().split()

    os.environ |= {"DEVENV_TEST_REPO": str(tree), "DEVENV_TEST_TMP": str(root)}
    sys.path.insert(0, str(tree / "dev-env"))
    from tests.sandbox.test_real import RealSandbox, live_containers
    t.exit_on_signals()  # tests.support has put its own in place

    out = open(args.out, "a") if args.out else sys.stdout
    failed = []

    def write(**line):
        print(json.dumps(line), file=out, flush=True)
        if line.get("as_expected") is False:
            failed.append(line)
            if "step" in line:
                raise No("this case ends at its first unexpected answer")

    class Pass:
        """One activation of a sandbox of its own."""

        def __init__(self, case):
            self.case, self.box, self.n = case, RealSandbox(), 0
            self.box.claude("echo '[]'")
            self.new_folder()

        def new_folder(self):
            self.n += 1
            self.folder = self.box.tmp / f"backup{self.n}"

        def step(self, what, *words, expect=0, says="", target=None):
            began = time.monotonic()
            argv = [sys.executable, str(here), what, "--target", str(target or self.box.write_config()), "--folder",
                    str(self.folder), *map(str, words)]
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            try:
                text = p.communicate(timeout=600)[0]
            except BaseException:
                p.terminate()  # it removes its own throwaway
                p.wait(100)
                raise
            write(case=self.case, step=" ".join([what, *(str(w) for w in words[:1])]), exit=p.returncode,
                  seconds=round(time.monotonic() - began, 1), as_expected=p.returncode == expect and says in text,
                  said=text.replace(str(self.box.tmp), "<sandbox>").strip()[-900:])
            return text

        def dev_env(self, *words, expect=0):
            began = time.monotonic()
            p = self.box.dev_env(*words)
            write(case=self.case, step=f"dev-env {' '.join(words)}", exit=p.returncode,
                  seconds=round(time.monotonic() - began, 1), as_expected=expect in (None, p.returncode),
                  said=(p.stdout + p.stderr).replace(str(self.box.tmp), "<sandbox>").strip()[-1500:])
            self.output = self.box.tmp / "stop.out"
            self.output.write_text(p.stdout + p.stderr)
            self.exit = p.returncode
            return p

        def ask(self, *words):
            return redis(self.box.cfg.db_container, *words)

        def query(self, graph, text):
            return self.ask("GRAPH.QUERY", graph, text)[1:2]

        def old_database(self):
            cfg = self.box.cfg
            subprocess.run(["bash", old, "-d"], check=True, capture_output=True, env=self.box.environ(
                FALKORDB_CONTAINER_NAME=cfg.db_container, FALKORDB_VOLUME=cfg.db_volume, FALKORDB_PORT=str(cfg.db_port),
                FALKORDB_WEB_PORT=str(cfg.db_web_port), FALKORDB_ENV_FILE=str(tree / "falkor-chat/config/falkordb.env")))
            end = time.monotonic() + 60
            while t.sh("docker", "exec", cfg.db_container, "redis-cli", "PING", check=False).stdout.strip() != "PONG":
                assert time.monotonic() < end, "no PONG"
                time.sleep(0.2)
            for start in range(0, 80000, 5000):
                self.query("big", f"UNWIND range({start}, {start + 4999}) AS i CREATE (:N {{i: i, text: 'node number ' "
                                  "+ toString(i) + ' with some text'})-[:NEXT]->(:M {i: i})")
            self.query("vectors", "CREATE VECTOR INDEX FOR (d:Doc) ON (d.v) OPTIONS {dimension: 256, similarityFunction: 'cosine'}")
            for start in range(1, 4001, 500):
                self.query("vectors", f"UNWIND range({start}, {start + 499}) AS i CREATE (:Doc {{id: i, "
                                      "v: vecf32([x IN range(1, 256) | sin(i * x)])})")
            self.query("unique", "CREATE INDEX FOR (u:U) ON (u.key)")
            self.ask("GRAPH.CONSTRAINT", "CREATE", "unique", "UNIQUE", "NODE", "U", "PROPERTIES", "1", "key")
            self.query("unique", "CREATE (:U {key: 'a'})")
            self.query(NOT_COMPARED, "CREATE (:T)")

        def vectors(self):
            rows = self.query("vectors", "MATCH (d:Doc {id: 7}) CALL db.idx.vector.queryNodes('Doc', 'v', 5, d.v) "
                                         "YIELD node, score RETURN node.id, score ORDER BY score")[0]
            write(case=self.case, check="vector search finds its own node", rows=len(rows),
                  as_expected=len(rows) == 5 and rows[0][0] == 7)

        def expect(self, what, ok):
            write(case=self.case, check=what, as_expected=bool(ok))

        def down(self):
            c = inspect(self.box.cfg.db_container)
            return not c or not c["State"]["Running"]

    def good(p):
        p.old_database()
        p.dev_env("start")
        p.vectors()
        for key, value in (("db_container", "falkordb-dev"), ("db_volume", "falkordb-data"), ("db_port", 6379),
                           ("state_dir", str(LIVE_STATE))):
            planted = p.box.tmp / "planted.json"
            planted.write_text(json.dumps(p.box.cfg.to_dict() | {key: value}))
            p.step("same", expect=64, says="REFUSED", target=planted)
        p.step("begin")
        p.step("copy", "before")
        p.step("same")
        p.dev_env("status")
        client = p.box.spawn(["redis-cli", "-p", str(p.box.cfg.db_port), "SUBSCRIBE", "nothing"])  # a reason to ask
        time.sleep(1)
        p.dev_env("stop", expect=3)
        p.step("same")
        client.kill()
        down = time.monotonic()
        p.dev_env("stop", "--yes")
        p.step("stopped", "--exit", p.exit, "--output", p.output)
        digest = re.search(r"sha256 (\w{64})", p.step("copy", "after-stop"))[1]
        p.dev_env("start")
        up = time.monotonic()
        p.step("compare")
        write(case=p.case, without_services_s=round(up - down, 1), until_compared_s=round(time.monotonic() - down, 1),
              load1=round(os.getloadavg()[0], 1))
        # A difference: one graph is lost, and one node is written, after the start.
        p.ask("GRAPH.DELETE", "vectors")
        p.query("unique", "CREATE (:U {key: 'late'})")
        p.step("compare", expect=1, says="graph vectors is missing")
        p.step("restore", "--sha256", digest, expect=1, says="mounts")
        down = time.monotonic()
        p.dev_env("stop", "--yes")
        p.step("restore", "--sha256", "0" * 64, expect=64, says="REFUSED")
        p.step("restore", "--sha256", digest)
        p.dev_env("start")
        p.step("compare")
        write(case=p.case, restore_without_services_s=round(time.monotonic() - down, 1))
        p.vectors()
        keys = {k: p.query("unique", f"MATCH (u:U {{key: '{k}'}}) RETURN count(u)")[0][0][0] for k in ("a", "late")}
        write(case=p.case, check="the write after the copy is gone, as the plan says", found=keys,
              as_expected=keys == {"a": 1, "late": 0})

    def missing(p):
        p.old_database()
        p.step("begin")
        p.step("copy", "before")
        p.ask("GRAPH.DELETE", "vectors")
        p.dev_env("stop", "--yes")
        p.step("stopped", "--exit", p.exit, "--output", p.output)
        p.step("copy", "after-stop", expect=1, says="graph vectors is missing")

    def crash(p):
        p.old_database()
        p.step("begin")
        p.step("copy", "before")
        cid = inspect(p.box.cfg.db_container)["Id"]
        waiter = subprocess.Popen(["docker", "wait", cid], stdout=subprocess.PIPE, text=True)
        t.sh("docker", "exec", cid, "redis-cli", "GRAPH.QUERY", "unique", "CREATE (:U {key: 'set '})", check=False)
        code = waiter.communicate(timeout=60)[0].strip()
        write(case=p.case, check="a real crash", exit_code=code, as_expected=code == "139" and p.down())
        p.step("same", expect=1, says="not running")
        p.dev_env("stop", "--yes", expect=None)  # without the line in any case; its exit code is dev-env's own matter
        p.step("stopped", "--exit", p.exit, "--output", p.output, expect=1, says="without the line")
        p.step("copy", "after-stop", expect=1, says="step 5 has no YES")
        log = (p.folder / "database.log").read_text(errors="replace")
        p.expect("the crash is in the kept log", "crashed by signal" in log or "REDIS BUG REPORT" in log)
        # Somebody starts it again meanwhile, and the stop of that other run is a good one.
        p.dev_env("start", "--only", "database")
        p.step("same", expect=1, says="another run")
        p.dev_env("stop", "--yes")
        p.step("stopped", "--exit", p.exit, "--output", p.output, expect=1, says="does not end with a save")
        # As the plan says: start it, and begin again at step 1.
        p.dev_env("start", "--only", "database")
        p.new_folder()
        p.step("begin")
        p.step("copy", "before")
        p.dev_env("stop", "--yes")
        p.step("stopped", "--exit", p.exit, "--output", p.output)
        p.step("copy", "after-stop")

    write(**t.script_id(str(here)), commit=commit, load1=round(os.getloadavg()[0], 1), differs_from_commit=changed)
    live = live_containers()
    for name, body in (("good", good), ("missing", missing), ("crash", crash)):
        if args.case in (None, name):
            p = Pass(name)
            try:
                body(p)
            except No as exc:
                write(case=name, check="ran to its end", said=str(exc), as_expected=False)
            finally:
                p.box.close()
    write(check="live containers unchanged", as_expected=live_containers() == live)
    write(summary="as expected" if not failed else "NOT AS EXPECTED", failed=len(failed))
    if failed:
        raise No(f"{len(failed)} results were not as expected")
    yes("every step answered as expected")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    steps = {"begin": begin, "same": same, "copy": copy, "stopped": stopped, "compare": compare, "restore": restore}
    for name in steps:
        s = commands.add_parser(name, allow_abbrev=False)
        s.add_argument("--live", action="store_true")
        s.add_argument("--target")
        s.add_argument("--folder")
        if name == "copy":
            s.add_argument("which", choices=("before", "after-stop"))
        if name == "stopped":
            s.add_argument("--exit", type=int, required=True)
            s.add_argument("--output", required=True)
        if name == "compare":
            s.add_argument("--with", dest="with_", choices=("before", "after-stop"), default="after-stop")
        if name == "restore":
            s.add_argument("--sha256", required=True)
    r = commands.add_parser("rehearse", allow_abbrev=False)
    r.add_argument("--commit", required=True)
    r.add_argument("--scratch", required=True)
    r.add_argument("--case", choices=("good", "missing", "crash"))
    r.add_argument("--out")
    args = parser.parse_args()
    try:
        if args.command == "rehearse":
            rehearse(args)
        else:
            steps[args.command](args, target(args))
    except (No, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"NO: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
