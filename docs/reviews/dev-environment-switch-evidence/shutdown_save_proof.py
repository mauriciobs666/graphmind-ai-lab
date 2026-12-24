#!/usr/bin/python3 -I
"""The SHUTDOWN SAVE proof (docs/plans/dev-environment-switch.md 3.5 step 8 and 4.2, cases 1 to 4).

  shutdown_save_proof.py [--case 1|2|3|4|bgsave|crash|wait|limit]... [--reps1 N] [--reps2 N] [--crash-by fault|signal]
                         [--out FILE]
                         [--container NAME] [--volume NAME]     (names exist to prove the refusal)

One throwaway container at a time, no published port and no network, reached by `docker exec <id>`.
Exit: 0 every expectation held, 1 one did not, 64 refused to run.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import throwaway as t  # noqa: E402

CONNECTIONS = 6
PRELOAD = 100_000
OUT = None
FAILED = []


def emit(case, **kv):
    line = json.dumps({"case": case, **kv})
    print(line, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(line + "\n")


def expect(case, what, ok):
    if not ok:
        FAILED.append(f"{case}: {what}")
    return bool(ok)


class Load:
    """CONNECTIONS redis-cli processes, each sending one CREATE at a time and recording a write only
    after FalkorDB's own closing statistics line for it came back."""

    def __init__(self, d, cid, run):
        self.run, self.acked, self.sent, self.errors = run, [], 0, []
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.procs = [
            subprocess.Popen(
                ["docker", "exec", "-i", cid, "redis-cli"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
            for _ in range(CONNECTIONS)
        ]
        self.threads = [
            threading.Thread(target=self._drive, args=(c, p), daemon=True)
            for c, p in enumerate(self.procs)
        ]
        for th in self.threads:
            th.start()

    def _drive(self, c, p):
        n = 0
        try:
            while not self.stop.is_set():
                n += 1
                with self.lock:
                    self.sent += 1
                p.stdin.write(f'GRAPH.QUERY g "CREATE (:W {{r:{self.run},c:{c},n:{n}}})"\n')
                p.stdin.flush()
                while True:
                    line = p.stdout.readline()
                    if not line:
                        return
                    if line.startswith("Query internal execution time"):
                        with self.lock:
                            self.acked.append((c, n, time.monotonic()))
                        break
                    if "ERR" in line or line.startswith(("Error", "Could not")):
                        with self.lock:
                            self.errors.append(line.strip())
                        return
        except (BrokenPipeError, ValueError):
            return

    def count(self):
        with self.lock:
            return len(self.acked)

    def end(self):
        self.stop.set()
        for th in self.threads:
            th.join(20)
        assert not any(th.is_alive() for th in self.threads), "a load connection hangs"
        for p in self.procs:
            if p.stdin and not p.stdin.closed:
                try:
                    p.stdin.close()
                except BrokenPipeError:
                    pass
            p.wait(20)
        return {(c, n) for c, n, _ in self.acked}

    def acked_after(self, when):
        return sum(1 for *_, ts in self.acked if ts > when)


def preload(d, cid):
    step = 10_000
    text = "'+toString(x*7919)+'-abcdefghijklmnopqrstuvwxyz-" * 3
    for a in range(0, PRELOAD, step):
        d.cli(cid, "GRAPH.QUERY", "g",
              f"UNWIND range({a + 1},{a + step}) AS x CREATE (:P {{x:x, t:'{text}'}})")
    d.cli(cid, "GRAPH.QUERY", "other", "CREATE (:Marker {ok:1})")


def scalar(d, cid, query):
    return int(d.cli(cid, "GRAPH.RO_QUERY", "g", query).stdout.splitlines()[1])


def stored(d, cid, run):
    out = d.cli(cid, "GRAPH.RO_QUERY", "g",
                f"MATCH (w:W {{r:{run}}}) RETURN w.c, collect(w.n)").stdout.splitlines()
    got, rows = set(), [ln for ln in out[2:] if not ln.startswith(("Cached", "Query"))]
    for c, ns in zip(rows[::2], rows[1::2]):
        got |= {(int(c), int(n)) for n in ns.strip("[] ").split(",") if n.strip()}
    return got


def base_intact(d, cid):
    return (scalar(d, cid, "MATCH (p:P) RETURN count(p)") == PRELOAD
            and "other" in d.cli(cid, "GRAPH.LIST").stdout.split())


def save_ok(d, cid, limit=120):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if d.cli(cid, "SAVE", check=False).stdout.strip() == "OK":
            return time.monotonic()
        time.sleep(0.2)
    raise RuntimeError("no good SAVE")


def docker_wait(cid):
    return subprocess.Popen(["docker", "wait", cid], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def step8(d, cid, last, before=None):
    """3.5 step 8 by container id. `last` is the final action: 'shutdown' (the design) or 'kill'
    (the same sequence and timing with the design's last command replaced: the control)."""
    mounted = {m["Destination"] for m in d.assert_mine(cid)["Mounts"]}
    assert d.cli(cid, "CONFIG", "GET", "dir").stdout.split()[1] in mounted
    saved = save_ok(d, cid)
    waiter = docker_wait(cid)
    if before:
        before()
    t0 = time.monotonic()
    if last == "shutdown":
        p = d.cli(cid, "SHUTDOWN", "SAVE", check=False)
    else:
        p = t.sh("docker", "kill", cid, check=False)
    return {
        "saved_at": saved, "last_rc": p.returncode, "last_out": (p.stdout + p.stderr).strip()[:200],
        **ended(waiter), "seconds": round(time.monotonic() - t0, 2),
    }


def ended(waiter, limit=60):
    """What `docker wait` printed (stdout only) and its own exit status."""
    out, err = waiter.communicate(timeout=limit)
    r = {"wait_reply": out.strip(), "wait_rc": waiter.returncode}
    return {**r, "wait_error": err.strip()} if err.strip() else r


def ended_load(d, cid, run, how, seconds):
    """Runs the load, ends the database under it, restarts it on the same volume, compares."""
    load = Load(d, cid, run)
    time.sleep(seconds)
    if how == "plain-kill":
        waiter = docker_wait(cid)
        r = {"saved_at": None}
        t.sh("docker", "kill", cid)
        r |= ended(waiter)
    elif how == "bgsave-shutdown":
        r = step8(d, cid, "shutdown", before=lambda: d.cli(cid, "BGSAVE"))
    else:
        r = step8(d, cid, "shutdown" if how == "step8" else "kill")
    acked = load.end()
    saved = r.pop("saved_at")
    late = load.acked_after(saved) if saved else None
    d.wait_gone(cid)
    cid = d.start()
    got = stored(d, cid, run)
    res = dict(how=how, acked=len(acked), acked_after_good_save=late, sent=load.sent,
               missing_acked=len(acked - got), stored_unacked=len(got - acked),
               base_intact=base_intact(d, cid), **r)
    return cid, res


def with_db(args, fn):
    token = t.new_token()
    d = t.Docker(args.container or f"devenv-u0b-db-{token}",
                 args.volume or f"devenv-u0b-vol-{token}", token)
    try:
        d.create_volume()
        cid = d.start()
        assert d.exec(cid, "cat", "/proc/1/comm").stdout.strip() == "redis-server"
        preload(d, cid)
        fn(d, cid)
    finally:
        d.cleanup()


def case1(args):
    def body(d, cid):
        save_ok(d, cid)
        for run in range(args.reps1 * 2):
            how = "plain-kill" if run % 2 == 0 else "step8-but-kill"
            cid, r = ended_load(d, cid, run, how, 1.5)
            r["as_expected"] = expect(
                "1", f"control run {run} lost nothing: the proof proves nothing",
                r["missing_acked"] > 0 and r["wait_reply"] == "137")
            emit("1-control", run=run, **r)
    with_db(args, body)


def case2(args):
    def body(d, cid):
        for run in range(args.reps2):
            cid, r = ended_load(d, cid, run, "step8", 0.6 + (run % 7) * 0.13)
            r["as_expected"] = expect(
                "2", f"run {run}: {r}",
                r["missing_acked"] == 0 and r["wait_reply"] == "0" and r["base_intact"]
                and r["acked_after_good_save"] > 0)
            emit("2-normal", run=run, **r)
    with_db(args, body)


def refuse_saves(d, cid):
    d.exec(cid, "mkdir", f"{t.DATA}/temp-1.rdb")


def case3and4(args):
    def body(d, cid):
        uid = d.exec(cid, "awk", "/^Uid/{print $2}", "/proc/1/status").stdout.strip()
        save_ok(d, cid)
        last_good = d.cli(cid, "LASTSAVE").stdout.strip()
        refuse_saves(d, cid)
        load = Load(d, cid, 300)
        time.sleep(1)
        s = d.cli(cid, "SAVE", check=False)
        save_reply = (s.stdout + s.stderr).strip()
        before = load.count()
        waiter = docker_wait(cid)
        p = d.cli(cid, "SHUTDOWN", "SAVE", check=False)
        time.sleep(1)
        during = load.count()
        acked = load.end()
        ping = d.cli(cid, "PING").stdout.strip()
        got = stored(d, cid, 300)
        still = d.running(cid) and waiter.poll() is None
        r = dict(redis_uid=uid, save_reply=save_reply, save_exit=s.returncode,
                 shutdown_reply=(p.stdout + p.stderr).strip(), shutdown_exit=p.returncode,
                 ping=ping, still_running=still, acked_before_shutdown=before,
                 acked_after_refusal=during - before, load_errors=load.errors,
                 late_missing=len(acked - got),
                 last_save_unchanged=d.cli(cid, "LASTSAVE").stdout.strip() == last_good)
        # the waiter outlives a refusal; ending it must leave the container alone
        waiter.terminate()
        waiter.wait(10)
        r["running_after_waiter_ended"] = d.running(cid)
        r["as_expected"] = expect(
            "3", str(r),
            r["running_after_waiter_ended"] and uid == "0" and save_reply != "OK" and still and ping == "PONG" and before > 0
            and during > before and not load.errors and r["late_missing"] == 0
            and r["last_save_unchanged"])
        emit("3-refused", **r)

        # case 4: docker stop in exactly that state
        waiter = docker_wait(cid)
        t0 = time.monotonic()
        t.sh("docker", "stop", cid)
        secs = round(time.monotonic() - t0, 1)
        reply = ended(waiter)["wait_reply"]
        d.wait_gone(cid)
        cid = d.start()
        got = stored(d, cid, 300)
        r = dict(seconds=secs, wait_reply=reply, late_acked=len(acked), late_missing=len(acked - got),
                 base_intact=base_intact(d, cid))
        r["as_expected"] = expect("4", str(r), reply == "137" and r["late_missing"] > 0
                                  and r["base_intact"])
        emit("4-docker-stop", **r)

        # control for 3 and 4: the directory is what refuses. Without it both ways keep the write.
        d.exec(cid, "rmdir", f"{t.DATA}/temp-1.rdb")
        cid, r = ended_load(d, cid, 301, "step8", 1)
        r["as_expected"] = expect("3", f"directory removed: {r}",
                                  r["missing_acked"] == 0 and r["wait_reply"] == "0")
        emit("3-control-directory-removed", **r)
        load = Load(d, cid, 302)
        time.sleep(1)
        waiter = docker_wait(cid)
        t.sh("docker", "stop", cid)
        reply = ended(waiter)["wait_reply"]
        acked = load.end()
        d.wait_gone(cid)
        cid = d.start()
        r = dict(wait_reply=reply, acked=len(acked), missing_acked=len(acked - stored(d, cid, 302)))
        r["as_expected"] = expect("4", f"healthy docker stop: {r}",
                                  reply == "0" and r["missing_acked"] == 0 and len(acked) > 0)
        emit("4-control-healthy-stop", **r)
    with_db(args, body)


def case_bgsave(args):
    """Not in 4.2: how a background save meets SAVE, SHUTDOWN SAVE and the planted directory."""
    def body(d, cid):
        both = subprocess.run(["docker", "exec", "-i", cid, "redis-cli"], input="BGSAVE\nSAVE\n",
                              capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        emit("bgsave", save_while_bgsave_runs=both, as_expected=expect(
            "bgsave", str(both), both[-1] == "ERR Background save already in progress"))
        for run in range(400, 405):
            cid, r = ended_load(d, cid, run, "bgsave-shutdown", 0.8)
            r["as_expected"] = expect("bgsave", str(r),
                                      r["missing_acked"] == 0 and r["wait_reply"] == "0")
            emit("bgsave", run=run, **r)
        refuse_saves(d, cid)
        first = d.cli(cid, "LASTSAVE").stdout.strip()
        time.sleep(1.1)
        d.cli(cid, "GRAPH.QUERY", "g", "CREATE (:W {r:500,c:0,n:1})")
        d.cli(cid, "BGSAVE")
        for _ in range(100):
            info = d.cli(cid, "INFO", "persistence").stdout
            if "rdb_bgsave_in_progress:0" in info:
                break
            time.sleep(0.1)
        s = d.cli(cid, "SAVE", check=False)
        moved = d.cli(cid, "LASTSAVE").stdout.strip() != first
        reply = (s.stdout + s.stderr).strip()
        emit("bgsave", with_directory=True, last_save_moved=moved, save_reply=reply,
             as_expected=expect("bgsave", f"with directory: {moved} {reply}",
                                moved and "rdb_last_bgsave_status:ok" in info and reply == "ERR"))
    with_db(args, body)


def case_crash(args):
    """Not in 4.2: what `docker wait` says after a real crash. DEBUG SEGFAULT makes the server fault by
    itself; it needs a setting that only this throwaway gets. `--crash-by signal` sends SIGSEGV from
    outside instead: that is no crash (Redis catches it, and the kernel does not let process 1 end
    itself by a signal), and it makes this check fail."""
    def body(d, cid):
        t.sh("docker", "kill", cid)
        d.wait_gone(cid)
        for run in range(args.reps_crash):
            cid = d.start("--enable-debug-command yes")
            waiter = docker_wait(cid)
            if args.crash_by == "fault":
                d.cli(cid, "DEBUG", "SEGFAULT", check=False)
            else:
                t.sh("docker", "kill", "-s", "SEGV", cid, check=False)
            try:
                r = ended(waiter, 15)
            except subprocess.TimeoutExpired:
                waiter.terminate()
                waiter.wait(10)
                r = {"wait_reply": None, "still_running": d.running(cid),
                     "ping": d.cli(cid, "PING", check=False, timeout=10).stdout.strip()}
                t.sh("docker", "kill", cid)
            d.wait_gone(cid)
            r["as_expected"] = expect("crash", f"run {run}: {r}",
                                      r["wait_reply"] == "139" and r.get("wait_rc") == 0)
            emit("crash", by=args.crash_by, run=run, **r)
    with_db(args, body)


def case_wait(args):
    """Not in 4.2: `docker wait` started when the container is already gone (--rm)."""
    def body(d, cid):
        save_ok(d, cid)
        d.cli(cid, "SHUTDOWN", "SAVE", check=False)  # a good stop, but nobody was waiting
        d.wait_gone(cid)
        r = ended(docker_wait(cid))
        r["wait_error"] = r.get("wait_error", "").replace(cid, "<id>")
        r["as_expected"] = expect("wait", str(r), r["wait_reply"] == "" and r["wait_rc"] == 1
                                  and "No such container" in r["wait_error"])
        emit("wait-already-gone", **r)
    with_db(args, body)


def case_limit(args):
    """Not in 4.2: the limit passes while the server is busy, and the shutdown completes later."""
    def body(d, cid):
        t.sh("docker", "kill", cid)
        d.wait_gone(cid)
        cid = d.start("--enable-debug-command yes")
        save_ok(d, cid)
        d.cli(cid, "GRAPH.QUERY", "g", "CREATE (:W {r:600,c:0,n:1})")
        waiter = docker_wait(cid)
        clients = [subprocess.Popen(["docker", "exec", cid, "redis-cli", *a],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                   for a in (["DEBUG", "SLEEP", "8"], ["SHUTDOWN", "SAVE"])
                   if not time.sleep(0.5)]  # in this order
        time.sleep(3)  # the shortened limit
        answered = clients[1].poll() is not None
        waiter.terminate()
        printed = waiter.communicate(timeout=10)[0].strip()
        for c in clients:
            c.terminate()
            c.wait(10)
        r = dict(shutdown_answered=answered, waiter_printed=printed,
                 running_at_the_second_look=d.running(cid))
        t0 = time.monotonic()
        d.wait_gone(cid)
        r["stopped_later_by_itself_s"] = round(time.monotonic() - t0, 1)
        cid = d.start()
        r["last_write_saved"] = stored(d, cid, 600) == {(0, 1)}
        r["as_expected"] = expect("limit", str(r), not answered and printed == ""
                                  and r["running_at_the_second_look"] and r["last_write_saved"])
        emit("limit-passed", **r)
    with_db(args, body)


CASES = {"1": case1, "2": case2, "3": case3and4, "4": case3and4, "bgsave": case_bgsave,
         "crash": case_crash, "wait": case_wait,
         "limit": case_limit}


def main():
    global OUT
    a = argparse.ArgumentParser()
    a.add_argument("--case", action="append", choices=list(CASES))
    a.add_argument("--reps1", type=int, default=5)
    a.add_argument("--reps2", type=int, default=30)
    a.add_argument("--reps-crash", type=int, default=5)
    a.add_argument("--crash-by", choices=["fault", "signal"], default="fault")
    a.add_argument("--out")
    a.add_argument("--container")
    a.add_argument("--volume")
    args = a.parse_args()
    OUT = args.out
    t.exit_on_signals()
    emit("header", **t.script_id(os.path.realpath(__file__)))
    for fn in dict.fromkeys(CASES[c] for c in args.case or ["1", "2", "3", "bgsave", "crash", "wait",
                                                         "limit"]):
        fn(args)  # case 1 first: it shows that this harness can see a loss
        if FAILED and fn is case1:
            break
    print("RESULT:", "all expectations held" if not FAILED else f"FAILED {FAILED}", flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
