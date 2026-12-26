#!/usr/bin/python3
"""What a crash of the main database means for dev-env start | status | stop (GAL-F0080, U5c).

  crash_proof.py CASE...        one JSON line per result goes to runs/<case>.jsonl

Throwaways only: the sandbox of dev-env/tests (own names, ports, volume, home), driven through
tests/run-dev-env. The crash is a real fault in falkordb.so (a value with an outer blank on a UNIQUE
constraint, the known engine bug), or SIGSEGV from outside where the case says so.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TOP = Path(__file__).resolve().parent
REPO = TOP / "repo"
os.environ["DEVENV_TEST_REPO"] = str(REPO)
os.environ["DEVENV_TEST_TMP"] = str(TOP / "tmp")
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "dev-env"))

from tests.sandbox import test_real as real  # noqa: E402
from tests.support import until  # noqa: E402

DATA = "/var/lib/falkordb/data"
LIVE = ("falkordb-dev", "ccg-falkordb")
ARGS = ("THREAD_COUNT 8 OMP_THREAD_COUNT 1 CACHE_SIZE 25 MAX_QUEUED_QUERIES 320 "
        "QUERY_MEM_CAPACITY 67108864 ASYNC_DELETE yes TIMEOUT 1000 RESULTSET_SIZE 10000")
OUT = None
BAD = []


def docker(*args, check=True, timeout=90):
    p = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(f"docker {args[:3]}: {p.stderr.strip()}")
    return p.stdout.strip()


def emit(case, **kv):
    line = json.dumps({"case": case, "at": time.strftime("%H:%M:%S"), **kv})
    print(line, flush=True)
    with open(OUT, "a") as f:
        f.write(line + "\n")


def expect(case, what, ok, **kv):
    """`ok`: whether the proof itself is sound (a control held), not whether dev-env is good."""
    if not ok:
        BAD.append(f"{case}: {what}")
    emit(case, check=what, ok=bool(ok), **kv)


class Box(real.RealSandbox):
    """Its own cleanup: only containers and volumes with exactly the names this sandbox made."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.claude("echo '[]'")
        self.names = {self.cfg.db_container}
        self.volumes = {self.cfg.db_volume}

    def remove_containers(self):
        for name in self.names:
            assert name.startswith(self.prefix)
            cid = docker("ps", "-a", "-q", "--no-trunc", "--filter", f"name=^/{name}$")
            if cid:
                docker("rm", "-f", cid, check=False)
                until(lambda cid=cid: not docker("ps", "-aq", "--no-trunc", "--filter", f"id={cid}"), 30)
        for v in self.volumes:
            assert v.startswith(self.prefix)
            if docker("volume", "ls", "-q", "--filter", f"name=^{v}$"):
                docker("volume", "rm", v)

    # The database

    def redis(self, *words, timeout=60):
        return subprocess.run(["redis-cli", "-p", str(self.cfg.db_port), *map(str, words)], capture_output=True,
                              text=True, timeout=timeout).stdout.strip()

    def query(self, graph, q):
        return self.redis("GRAPH.QUERY", graph, q)

    def write(self, value):
        said = self.query("data", f"CREATE (:W {{v:'{value}'}})")
        assert "Nodes created: 1" in said, said

    def stored(self):
        said = self.query("data", "MATCH (w:W) RETURN w.v ORDER BY w.v").splitlines()
        return [ln for ln in said[1:] if not ln.startswith(("Cached", "Query"))]

    def info(self, *keys):
        got = dict(ln.split(":", 1) for ln in self.redis("INFO").splitlines() if ":" in ln)
        return {k: got.get(k) for k in keys}

    def id(self):
        return docker("ps", "-a", "-q", "--no-trunc", "--filter", f"name=^/{self.cfg.db_container}$")

    def by_hand(self, *more, volume=None, args=ARGS):
        """What somebody types; --rm only when it is among `more`."""
        return docker("run", "-d", "--pull=never", "--name", self.cfg.db_container,
                      "-p", f"127.0.0.1:{self.cfg.db_port}:6379", "-p", f"127.0.0.1:{self.cfg.db_web_port}:3000",
                      *(["-e", f"FALKORDB_ARGS={args}"] if args else []),
                      "-v", f"{volume or self.cfg.db_volume}:{DATA}", *more, real.IMAGE)

    def answers(self):
        assert until(lambda: self.redis("PING") == "PONG", 60), "no PONG"

    def arm(self):
        """What the crash needs."""
        self.query("crash", "CREATE INDEX FOR (u:U) ON (u.key)")
        self.redis("GRAPH.CONSTRAINT", "CREATE", "crash", "UNIQUE", "NODE", "U", "PROPERTIES", "1", "key")
        self.query("crash", "CREATE (:U {key:'fine'})")

    def crash(self, gone=True):
        """Its exit code, as `docker wait` prints it."""
        cid = self.id()
        w = subprocess.Popen(["docker", "wait", cid], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        time.sleep(0.5)
        self.query("crash", "CREATE (:U {key:'set '})")
        code = w.communicate(timeout=60)[0].strip()
        if gone:
            assert until(lambda: not docker("ps", "-aq", "--no-trunc", "--filter", f"id={cid}"), 30), "still there"
        return code

    # dev-env

    def said(self, *words, **kw):
        done = self.dev_env(*words, **kw)
        text = (done.stdout + done.stderr).replace(str(self.tmp), "$TMP").replace(self.prefix, "")
        keep = [ln for ln in text.splitlines() if re.search("atabase|server|crash|lost|save", ln)
                and not re.search("ccg|cypher|model server|knowledge", ln)]
        return {"exit": done.returncode, "text": keep}

    def up(self, *only):
        for name in only or ("database",):
            code, result = self.start("--only", name)
            assert code == 0, json.dumps(result)
        return result

    def wrapper(self, shell):
        """In docker's place for dev-env; $what is wait, SAVE, SHUTDOWN, CONFIG or another."""
        path = self.tmp / "docker"
        path.write_text('#!/bin/bash\nwhat="$1"; id="$2"; [ "$what" = exec ] && what="$4"\n'
                        "boom() { /usr/bin/docker exec \"$id\" redis-cli GRAPH.QUERY crash \"CREATE (:U {key:'set '})\" "
                        ">/dev/null 2>&1; }\n" f'{shell}\nexec /usr/bin/docker "$@"\n')
        path.chmod(0o755)
        self.change(docker=str(path))


def main_line(said):
    return [ln.strip() for ln in said["text"] if "ain database" in ln]


# 1, 2: forms of the crash

def never(b):
    emit("never", what="status, never started", **b.said("status"))


def gone(b):
    """--rm, as our start script makes it; beside it the control: the same writes and a stop."""
    b.up()
    b.arm()
    b.write("control-saved")
    b.write("control-late")
    emit("gone", what="control: stop", **b.said("stop", "--yes"))
    emit("gone", what="control: status after a clean stop", **b.said("status"))
    b.up()
    expect("gone", "control: a stop loses nothing", b.stored() == ["control-late", "control-saved"], stored=b.stored())
    b.write("saved")
    assert b.redis("SAVE") == "OK"
    b.write("unsaved")
    code = b.crash()
    emit("gone", what="crash", docker_wait=code)
    emit("gone", what="status after the crash", **b.said("status"))
    emit("gone", what="start after the crash", **b.said("start", "--only", "database"))
    left = b.stored()
    expect("gone", "the saved write is back, the unsaved is not", "saved" in left and "unsaved" not in left, stored=left)
    log = docker("logs", b.id()).splitlines()
    emit("gone", what="what the database itself says of the file it loaded",
         log=[re.sub(r"^\S+ ", "", ln) for ln in log if re.search("RDB|loaded from", ln)][:8])


def signal(b):
    """SIGSEGV from outside, and whether it is a crash at all."""
    b.up()
    b.arm()
    b.write("saved")
    b.redis("SAVE")
    for run in range(8):
        cid = b.id()
        b.write(f"late-{run}")
        w = subprocess.Popen(["docker", "wait", cid], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        time.sleep(0.5)
        docker("kill", "--signal", "SEGV", cid)
        try:
            printed = w.communicate(timeout=6)[0].strip()
        except subprocess.TimeoutExpired:
            printed = None
            w.kill()
            w.communicate()
        if printed is None:
            emit("signal", run=run, died=False, ping=b.redis("PING", timeout=20), late=f"late-{run}" in b.stored())
            continue
        until(lambda cid=cid: b.id() != cid, 20)
        s = b.said("start", "--only", "database")
        emit("signal", run=run, died=True, printed=printed, start=s["exit"], line=main_line(s), stored=b.stored())


def exited(b):
    """Made by hand without --rm. The crash; and, as the control, a clean stop."""
    for how in ("crash", "stop"):
        b.by_hand()
        b.answers()
        b.arm()
        b.write(f"{how}-saved")
        b.redis("SAVE")
        b.write(f"{how}-unsaved")
        if how == "crash":
            emit("exited", how=how, docker_wait=b.crash(gone=False))
        else:
            emit("exited", how=how, **b.said("stop", "--yes"))
        emit("exited", how=how, container=docker("inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", b.id()))
        emit("exited", how=how, what="status", **b.said("status"))
        emit("exited", how=how, what="start", **b.said("start", "--only", "database"))
        emit("exited", how=how, what="start, a second time", **b.said("start", "--only", "database"))
        docker("rm", b.id())  # by its id, and without --force: the hand step
        s = b.said("start", "--only", "database")
        emit("exited", how=how, what="start after the container was removed by hand", **s, stored=b.stored())
        b.said("stop", "--yes")


def options(b):
    """Started again by hand after a crash, with something different."""
    b.up()
    b.arm()
    b.write("saved")
    b.redis("SAVE")
    b.crash()
    b.by_hand("--rm", args=None)
    b.answers()
    emit("options", what="no module settings: start", **b.said("start", "--only", "database"),
         config=b.redis("GRAPH.CONFIG", "GET", "QUERY_MEM_CAPACITY").split(), stored=b.stored())
    emit("options", what="no module settings: status", **b.said("status"))
    b.said("stop", "--yes")
    other = b.cfg.db_volume + "-other"
    b.volumes.add(other)
    b.by_hand("--rm", volume=other)
    b.answers()
    emit("options", what="another volume: start", **b.said("start", "--only", "database"), stored=b.stored())
    emit("options", what="another volume: stop", **b.said("stop", "--yes"))
    docker("kill", b.id())


def policy(b):
    """A restart policy: crash, status; then a stop."""
    b.by_hand("--restart", "unless-stopped")
    b.answers()
    b.arm()
    b.write("saved")
    b.redis("SAVE")
    b.write("unsaved")
    cid = b.id()
    b.crash(gone=False)
    b.answers()
    emit("policy", what="after the crash", same_container=b.id() == cid, stored=b.stored(),
         restarts=docker("inspect", "-f", "{{.RestartCount}}", cid))
    emit("policy", what="status", **b.said("status"))
    emit("policy", what="stop", **b.said("stop", "--yes"))
    time.sleep(5)
    emit("policy", what="5 s after the stop", container=docker("inspect", "-f", "{{.State.Status}}", cid),
         ping=b.redis("PING"))


def halfsaved(b):
    """The crash comes during a background save: is the file that is there still whole?"""
    b.up()
    b.arm()
    b.write("saved")
    b.redis("SAVE")
    sha = docker("exec", b.id(), "sha256sum", f"{DATA}/dump.rdb").split()[0]
    b.redis("EVAL", "for i = 1, 200 do redis.call('SET', 'k' .. i, i) end", "0")
    b.write("unsaved")
    b.redis("CONFIG", "SET", "rdb-key-save-delay", "200000")
    b.redis("BGSAVE")
    time.sleep(2)
    during = b.info("rdb_bgsave_in_progress")
    b.crash()
    s = b.said("start", "--only", "database")
    files = docker("exec", b.id(), "ls", "-la", DATA).splitlines()
    now = docker("exec", b.id(), "sha256sum", f"{DATA}/dump.rdb").split()[0]
    expect("halfsaved", "it was saving, and the last whole file is what was loaded",
           during["rdb_bgsave_in_progress"] == "1" and now == sha, stored=b.stored(), start=s["exit"],
           files=[f.split(None, 8)[-1] for f in files if "rdb" in f])


# 3: stop

def stop_at(b):
    """The real crash at each moment; the control has none."""
    moments = {
        "control": "",
        "CONFIG": '[ "$what" = CONFIG ] && boom',
        "SAVE": '[ "$what" = SAVE ] && boom',
        "after SAVE": 'if [ "$what" = SAVE ]; then /usr/bin/docker "$@"; boom; exit; fi',
        "before wait": '[ "$what" = wait ] && boom',
        "before SHUTDOWN": '[ "$what" = SHUTDOWN ] && boom',
    }
    for moment, shell in moments.items():
        b.wrapper("")
        b.up()
        b.arm()
        b.write(moment)
        b.wrapper(shell)
        s = b.said("stop", "--yes")
        b.wrapper("")
        b.up()
        emit("stop_at", moment=moment, exit=s["exit"], line=main_line(s), kept=moment in b.stored())


def before_stop(b):
    """An agent's `stop` shows the list (exit 3), the owner reads it, the database crashes, `stop --yes`."""
    for crashes in (False, True):
        b.up()
        b.arm()
        b.redis("SAVE")
        b.write(f"late-{crashes}")
        listed = b.said("stop")
        if crashes:
            b.crash()
        s = b.said("stop", "--yes")
        b.up()
        emit("before_stop", crashed=crashes, first_exit=listed["exit"], first=[ln for ln in listed["text"] if "would be" in ln],
             exit=s["exit"], text=s["text"], kept=f"late-{crashes}" in b.stored())


def same_container(b):
    """While the question is open: the crash, and `docker start` of the same container. With a new container
    in its place, as the control."""
    for same in (True, False):
        for old in [b.id()]:
            if old:
                docker("rm", old, check=False)
        b.by_hand(*([] if same else ["--rm"]))
        b.answers()
        b.arm()
        b.redis("SAVE")
        b.write(f"late-{same}")
        t = b.terminal("stop")
        t.until("[y/N]")
        cid = b.id()
        b.crash(gone=not same)
        if same:
            docker("start", cid)
        else:
            b.by_hand("--rm")
        b.answers()
        t.type("y\n")
        until(lambda t=t: t._read(1) and False or t.process.poll() is not None or t.text.count("[y/N]") > 1, 60)
        if t.process.poll() is None:
            t.type("y\n")
        code, text = t.ended()
        lines = [ln.strip() for ln in text.splitlines() if "ain database" in ln]
        if b.id():
            docker("rm", b.id(), check=False)
        until(lambda: not b.id(), 20)
        b.up()
        emit("same_container", same=same, exit=code, lines=lines, kept=f"late-{same}" in b.stored())
        b.said("stop", "--yes")


# 4: servers

def http(port, path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if body is not None else "GET",
                               data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=30) as a:
            return a.status, json.loads(a.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]
    except OSError as e:
        return None, str(e)[:200]


def works(b):
    """Of the main server: a new channel and thread, a mention, and whether a run began for it."""
    p = b.cfg.main_port
    code, ch = http(p, "/channels", {"name": f"c{time.time_ns()}"})
    if code != 201:
        return {"channel": code, "said": ch}
    cid = ch.get("channelId") or ch.get("id")
    code, th = http(p, f"/channels/{cid}/threads", {"title": "t"})
    tid = th.get("threadId") or th.get("id") if isinstance(th, dict) else None
    code_m, m = http(p, f"/threads/{tid}/messages", {"text": "@assistant hello", "mentions": ["assistant"]})
    runs = until(lambda: http(p, f"/threads/{tid}/workflow-runs")[1] or None, 12)
    n = len(runs if isinstance(runs, list) else (runs or {}).get("runs", [])) if runs else 0
    return {"channel": 201, "thread": code, "message": code_m, "said": m if code_m != 201 else None, "runs": n}


def health(b):
    return {n: http(p, "/health")[0] for n, p in (("agents", b.cfg.agents_port), ("main", b.cfg.main_port))}


def servers(b):
    for saved in (True, False):
        b.up("database", "agents-server", "main-server")
        b.arm()
        expect("servers", "control: the main server works before the crash", (w := works(b)).get("runs"), saved=saved, works=w)
        mcp = subprocess.Popen([str(REPO / "falkor-chat/server/.venv/bin/python"), str(TOP / "mcp_client.py"),
                                f"http://127.0.0.1:{b.cfg.agents_port}/mcp"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

        def call():
            mcp.stdin.write("call\n")
            return mcp.stdout.readline().strip()[:220]
        try:
            emit("servers", saved=saved, what="MCP before", said=call())
            if saved:
                b.redis("SAVE")
            else:
                b.redis("INFO")
                emit("servers", saved=saved, info=b.info("rdb_changes_since_last_save", "rdb_saves"))
            pids = {n: s["pid"] for n, s in b.status()[1]["services"].items() if n.endswith("server")}
            b.crash()
            emit("servers", saved=saved, what="database gone", health=health(b), mcp=call(), works=works(b))
            emit("servers", saved=saved, what="database gone: status", **b.said("status"))
            began = time.time()
            s = b.said("start")
            emit("servers", saved=saved, what="start", seconds=round(time.time() - began, 1), **s)
            now = {n: s["pid"] for n, s in b.status()[1]["services"].items() if n.endswith("server")}
            emit("servers", saved=saved, what="after the start", same_processes=now == pids, health=health(b), mcp=call(),
                 works=works(b), graphs=b.redis("GRAPH.LIST").split())
        finally:
            mcp.stdin.close()
            mcp.wait(20)
        emit("servers", saved=saved, what="stop", **b.said("stop", "--yes"))
        b.up("database", "agents-server", "main-server")
        emit("servers", saved=saved, what="control: servers started afresh", works=works(b), health=health(b))
        b.said("stop", "--yes")
        docker("volume", "rm", b.cfg.db_volume)


# 5: the activation

def inventory(b, path):
    """Of a copy, in a second throwaway without a network, as plan 4.5 step 2 says."""
    name, vol = b.cfg.db_container + "-check", b.cfg.db_volume + "-check"
    b.names.add(name)
    b.volumes.add(vol)
    docker("create", "--name", name, "--network=none", "-v", f"{vol}:{DATA}", "-e", f"FALKORDB_ARGS={ARGS}",
           "-e", "BROWSER=0", real.IMAGE)
    docker("cp", str(path), f"{name}:{DATA}/dump.rdb")
    docker("start", name)
    ask = lambda *w: docker("exec", name, "redis-cli", *w, check=False)  # noqa: E731
    assert until(lambda: ask("PING") == "PONG", 60)
    ask("CONFIG", "SET", "save", "")
    found = {g: int(ask("GRAPH.QUERY", g, "MATCH (n) RETURN count(n)").splitlines()[1])
             for g in ask("GRAPH.LIST").splitlines()}
    docker("rm", "-f", docker("ps", "-aq", "--no-trunc", "--filter", f"name=^/{name}$"))
    docker("volume", "rm", vol)
    return found


def copy_from_volume(b, to):
    name = b.cfg.db_container + "-copy"
    b.names.add(name)
    docker("create", "--name", name, "--network=none", "-v", f"{b.cfg.db_volume}:{DATA}:ro", "--entrypoint", "true",
           real.IMAGE)
    docker("cp", f"{name}:{DATA}/dump.rdb", str(to))
    docker("rm", docker("ps", "-aq", "--no-trunc", "--filter", f"name=^/{name}$"))


def activation(b):
    """Steps 2, 3, 5, 6 with a write between 3 and 5, and the crash after it."""
    for how in ("no crash", "crash, seen by nobody", "crash, and somebody started it again"):
        b.up()
        b.arm()
        b.write("before step 2")
        assert b.redis("SAVE") == "OK"
        first = b.tmp / "before.rdb"
        docker("cp", f"{b.id()}:{DATA}/dump.rdb", str(first))
        three = inventory(b, first)
        b.write("between 3 and 5")
        if how != "no crash":
            b.crash()
        if "again" in how:
            b.up()
        status = b.said("status")
        listed = b.said("stop")
        s = b.said("stop", "--yes")
        last = b.tmp / "after-stop.rdb"
        copy_from_volume(b, last)
        six = inventory(b, last)
        lower = {g: (n, six.get(g)) for g, n in three.items() if six.get(g, -1) < n}
        b.up()
        emit("activation", how=how, step3=three, step5_status=main_line(status), step5_list_exit=listed["exit"],
             step5_exit=s["exit"], step5=main_line(s), step6=six, step6_missing_or_lower=lower,
             write_kept="between 3 and 5" in b.stored())
        b.said("stop", "--yes")
        docker("volume", "rm", b.cfg.db_volume)


# 6: the loss window

def window(b):
    """One query is how many changes; then 99 and 100 writes, 330 s after a save, with the default rule."""
    b.up()
    b.arm()
    b.redis("SAVE")
    emit("window", save_rule=b.redis("CONFIG", "GET", "save").split("\n")[-1])
    for q in ("CREATE (:X)", "UNWIND range(1,50) AS i CREATE (:X)", "MATCH (x:X) SET x.a=1"):
        before = int(b.info("rdb_changes_since_last_save")["rdb_changes_since_last_save"])
        b.query("size", q)
        emit("window", query=q, changes=int(b.info("rdb_changes_since_last_save")["rdb_changes_since_last_save"]) - before)
    second = Box()
    try:
        second.up()
        second.arm()
        for box, count in ((b, 99), (second, 100)):
            box.redis("SAVE")
            for i in range(count):
                box.write(f"n{i:03}")
        saves = [x.info("rdb_saves")["rdb_saves"] for x in (b, second)]
        time.sleep(330)
        for box, count, was in ((b, 99, saves[0]), (second, 100, saves[1])):
            i = box.info("rdb_changes_since_last_save", "rdb_saves")
            box.crash()
            box.up()
            left = [v for v in box.stored() if v.startswith("n")]
            emit("window", writes=count, seconds=330, saved_by_itself=int(i["rdb_saves"]) - int(was),
                 changes=i["rdb_changes_since_last_save"], left_after_a_crash=len(left))
    finally:
        second.close()


CASES = {f.__name__: f for f in (never, gone, signal, exited, options, policy, halfsaved, stop_at, before_stop,
                                 same_container, servers, activation, window)}


def live():
    return docker("inspect", "-f", "{{.Id}} {{.State.StartedAt}}", *LIVE, check=False)


def run(names):
    global OUT
    was = live()
    for name in names:
        OUT = TOP / "runs" / f"{name}.jsonl"
        OUT.unlink(missing_ok=True)
        emit(name, script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
             devenv=(TOP / "runs/devenv.sha256").read_text().split()[0][:16], load=os.getloadavg()[0])
        b = Box()
        try:
            CASES[name](b)
        except Exception as exc:  # noqa: BLE001 - the next case still runs
            BAD.append(f"{name}: {type(exc).__name__}: {exc}")
            emit(name, error=f"{type(exc).__name__}: {str(exc)[-1500:]}")
        finally:
            b.close()
    if live() != was:
        BAD.append("a live container changed during this run")
    print("BAD:", BAD)
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:] or list(CASES)))
