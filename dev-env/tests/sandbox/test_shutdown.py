"""The end of a real main database: what is saved, what is said, and a `start` right after it.

`self.docker(shell)` puts a script in Docker's place that can do something just before one of the two
commands of the shutdown, and then runs the real one."""

import re
import subprocess
import threading
import unittest
from itertools import zip_longest
from pathlib import Path

from tests.sandbox.test_real import RealCase, docker
from tests.support import until

DIR = "/var/lib/falkordb/data/temp-1.rdb"  # a directory of this name makes `SAVE` fail, also for root


class Database(RealCase):
    def setUp(self):
        super().setUp()
        self.box.claude("echo '[]'")
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 0, result)
        self.id = result["services"]["database"]["container"]

    def docker(self, shell):
        """`$id` is the container's id and `$what` the command: wait, SAVE, SHUTDOWN, or another."""
        path = self.box.tmp / "docker"
        path.write_text('#!/bin/bash\nwhat="$1"; id="$2"; [ "$what" = exec ] && what="$4"\n'
                        f'{shell}\nexec /usr/bin/docker "$@"\n')
        path.chmod(0o755)
        self.box.change(docker=str(path))

    def redis(self, *words):
        return subprocess.run(["redis-cli", "-p", str(self.cfg.db_port), *words], capture_output=True, text=True,
                              timeout=60).stdout.strip()

    def stop(self):
        """With a yes: sessions' own `cypher` containers on this machine would be a reason to ask."""
        done = self.box.dev_env("stop", "--yes")
        text = done.stdout + done.stderr
        (line,) = re.findall(r"^  Main database: (.*)$", text[text.index("Stopping the dashboard"):], re.MULTILINE)
        self.assertEqual(subprocess.run(["pgrep", "-f", f"docker (wait|exec) {self.id}"], capture_output=True,
                                        text=True).stdout, "", "a docker command of the shutdown is left")
        self.assertFalse(self.cfg.drain_file.exists())
        return done.returncode, line, text

    def runs(self):
        return docker("ps", "--no-trunc", "--filter", f"id={self.id}", "--format", "{{.ID}}") == self.id

    def start(self):
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 0, result)
        found = result["services"]["database"]
        self.assertNotEqual(found["container"], self.id)
        self.assertEqual(found["outcome"], "launched now")

    def test_no_acknowledged_write_is_lost(self):
        acknowledged = [0]

        def write():
            p = subprocess.Popen(["redis-cli", "-p", str(self.cfg.db_port)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, text=True, bufsize=1)
            with p:
                try:
                    while True:
                        p.stdin.write("INCR written\n")
                        got = p.stdout.readline()
                        if not got.strip().isdigit():
                            break
                        acknowledged[0] = int(got)
                except (OSError, ValueError):
                    pass
                p.kill()
        self.redis("SET", "before", "kept")
        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        self.assertTrue(until(lambda: acknowledged[0] > 100, 30))
        code, said, text = self.stop()
        writer.join(20)
        self.assertEqual((code, said), (0, "stopped; every write that it had confirmed is saved"), text)
        self.assertFalse(self.runs())
        self.assertFalse(self.cfg.shutdown_mark_file.exists())
        self.start()
        self.assertEqual(self.redis("GET", "before"), "kept")
        self.assertGreaterEqual(int(self.redis("GET", "written")), acknowledged[0])

    def test_a_refused_save_keeps_it_running(self):
        """The first save, and the second one after a good first: the directory appears in between."""
        for when, words in (("SAVE", "left running, because its save failed: ERR"),
                            ("wait", "left running, because it refused to shut down: ERR")):
            with self.subTest(when):
                self.docker(f'[ "$what" = {when} ] && /usr/bin/docker exec "$id" mkdir -p {DIR}')
                self.redis("SET", "late", when)
                code, said, text = self.stop()
                self.assertEqual((code, said.startswith(words)), (1, True), text)
                self.assertIn("`dev-env start` brings everything back", text)
                self.assertTrue(self.runs())
                self.assertEqual(self.redis("GET", "late"), when)
                self.assertFalse(self.cfg.shutdown_mark_file.exists())
                docker("exec", self.id, "rmdir", DIR)
        self.docker("")
        self.assertEqual(self.stop()[:2], (0, "stopped; every write that it had confirmed is saved"))
        self.start()
        self.assertEqual(self.redis("GET", "late"), "wait")

    def test_a_background_save_is_waited_for(self):
        """Its delay per key is set back while it runs, so only the background save is slow."""
        self.redis("EVAL", "for i = 1, 160 do redis.call('SET', 'k' .. i, i) end", "0")
        self.redis("CONFIG", "SET", "rdb-key-save-delay", "500000")
        self.assertIn("started", self.redis("BGSAVE"))
        self.redis("CONFIG", "SET", "rdb-key-save-delay", "0")
        log = self.box.tmp / "saves"
        self.docker(f'[ "$what" = SAVE ] && {{ /usr/bin/docker "$@" | tee -a {log}; exit; }}')
        code, said, text = self.stop()
        self.assertEqual((code, said), (0, "stopped; every write that it had confirmed is saved"), text)
        replies = log.read_text().split("\n")
        self.assertIn("ERR Background save already in progress", replies)
        self.assertIn("OK", replies)

    def test_killed_during_the_shutdown(self):
        self.docker('[ "$what" = SHUTDOWN ] && /usr/bin/docker kill "$id" >/dev/null')
        code, said, text = self.stop()
        self.assertEqual(code, 1, text)
        self.assertRegex(said, r"^stopped \(exit code 137\), but its last save is not confirmed\. It was last saved at")

    def test_the_waiter_comes_too_late(self):
        """Its container stays, so its exit code is still there; one with --rm has gone."""
        late = ('if [ "$what" = wait ]; then while [ "$(/usr/bin/docker inspect -f "{{.State.Running}}" "$id" '
                '2>/dev/null)" = true ]; do sleep 0.1; done; sleep 2; fi')
        self.docker(late)
        code, said, text = self.stop()
        self.assertEqual((code, said), (0, "stopped; every write that it had confirmed is saved"), text)
        self.docker("")
        self.start()
        self.id = docker("ps", "-q", "--no-trunc", "--filter", f"name=^/{self.cfg.db_container}$")
        self.with_rm()
        self.docker(late)
        code, said, text = self.stop()
        self.assertEqual(code, 1, text)
        self.assertRegex(said, r"^stopped, but its last save is not confirmed\. It was last saved at")

    def with_rm(self):
        """As the main database was started before its settings changed."""
        self.assertEqual(self.stop()[0], 0)
        for cid in docker("ps", "-a", "-q", "--no-trunc", "--filter", f"name=^/{self.cfg.db_container}$").split():
            docker("rm", cid)
        self.id = self.box.run_database(self.cfg.db_container, "-v", f"{self.cfg.db_volume}:/var/lib/falkordb/data",
                                        port=self.cfg.db_port)
        self.assertTrue(until(lambda: self.redis("PING") == "PONG", 60))

    def test_one_with_rm(self):
        self.with_rm()
        self.assertIn("(--rm)", " ".join(self.box.status()[1]["services"]["database"]["notes"]))
        code, said, text = self.stop()
        self.assertEqual((code, said), (0, "stopped; every write that it had confirmed is saved"), text)
        code, said, text = self.stop()
        self.assertEqual((code, said), (1, "not running; how it last ended is not known"), text)
        self.start()

    def constraint(self):
        """What the crash needs: `CREATE (:U {key:'set '})` then ends this image with code 139."""
        self.redis("GRAPH.QUERY", "g", "CREATE (:U {key:'set'})")
        self.redis("GRAPH.QUERY", "g", "CREATE INDEX FOR (u:U) ON (u.key)")
        self.redis("GRAPH.CONSTRAINT", "CREATE", "g", "UNIQUE", "NODE", "U", "PROPERTIES", "1", "key")
        self.assertTrue(until(lambda: "OPERATIONAL" in self.redis("GRAPH.RO_QUERY", "g", "CALL db.constraints()"), 30))

    def crash(self):
        self.redis("GRAPH.QUERY", "g", "CREATE (:U {key:'set '})")
        self.assertTrue(until(lambda: not self.runs(), 60))
        self.assertEqual(docker("inspect", "-f", "{{.State.ExitCode}}", self.id), "139")

    def note(self):
        """What the next start says of the last run."""
        code, result = self.box.start("--only", "database")
        found = result["services"]["database"]
        self.assertEqual((code, found["outcome"]), (0, "launched now"), result)
        self.id = found["container"]
        return found["notes"][0]

    def test_a_crash(self):
        """AC-12: what it had saved by itself is there again after an ordinary start, which names the log."""
        self.constraint()
        self.redis("CONFIG", "SET", "save", "2 1")
        self.redis("SET", "late", "kept")
        self.assertTrue(until(lambda: "rdb_changes_since_last_save:0" in self.redis("INFO", "persistence"), 60))
        old = self.id
        self.crash()
        self.assertIn("exit code 139", self.box.status()[1]["services"]["database"]["reason"])
        code, said, text = self.stop()
        self.assertEqual(code, 1, text)
        self.assertRegex(said, r"^was not running; ended without `dev-env stop`; writes since its last save may be missing "
                               rf"\(exit code 139, at [^)]*\); its log: docker logs {old[:12]}$")
        note = self.note()
        self.assertRegex(note, "^its last run ended without `dev-env stop`; writes since its last save may be missing")
        log = Path(note.rpartition("; its log: ")[2])
        self.assertEqual((log.parent, log.stat().st_mode & 0o777), (self.cfg.db_log_dir, 0o600))
        self.assertIn("REDIS BUG REPORT START", log.read_text(errors="replace"))
        self.assertEqual(self.redis("GET", "late"), "kept")
        self.assertEqual(self.stop()[0], 0)
        self.assertRegex(self.note(), r"^its last run was saved when it ended, at [-0-9]+ [:0-9]+$")

    def test_a_crash_between_the_save_and_the_shutdown(self):
        self.constraint()
        self.docker('if [ "$what" = wait ]; then /usr/bin/docker exec "$id" redis-cli GRAPH.QUERY g '
                    '"CREATE (:U {key:\'set \'})" >/dev/null; while [ "$(/usr/bin/docker inspect -f '
                    '"{{.State.Running}}" "$id")" = true ]; do sleep 0.1; done; fi')
        code, said, text = self.stop()
        self.assertEqual(code, 1, text)
        self.assertIn("its last save is not confirmed", said)
        self.assertIn(f"its log: docker logs {self.id[:12]}", said)
        self.assertNotIn("every write", text)

    def test_other_ends(self):
        """One run after another of the same container: the log of an earlier one, saved, proves nothing."""
        docker("stop", "-t", "120", self.id)
        code, said, text = self.stop()
        self.assertEqual(code, 0, text)
        self.assertRegex(said, "^was not running; saved when it ended, at ")
        docker("start", self.id)
        self.assertTrue(until(lambda: self.redis("PING") == "PONG", 60))
        self.redis("SET", "a", "b")
        self.assertIn("started", self.redis("BGSAVE"))
        self.assertTrue(until(lambda: "rdb_bgsave_in_progress:0" in self.redis("INFO", "persistence"), 60))
        self.redis("SHUTDOWN", "NOSAVE")
        self.assertTrue(until(lambda: not self.runs(), 60))
        code, said, text = self.stop()
        self.assertEqual(code, 1, text)
        self.assertIn("writes since its last save may be missing (exit code 0", said)

    def test_only_the_save_rule_differs_from_redis(self):
        plain = f"{self.box.prefix}plain"
        self.box.run_database(plain)
        self.assertTrue(until(lambda: docker("exec", plain, "redis-cli", "PING", check=False) == "PONG", 60))

        def settings(name):
            words = docker("exec", name, "redis-cli", "CONFIG", "GET", "*").splitlines()
            return dict(zip_longest(words[::2], words[1::2], fillvalue=""))  # the last value can be empty
        ours, theirs = settings(self.cfg.db_container), settings(plain)
        self.assertEqual({k: v for k, v in ours.items() if theirs.get(k) != v}, {"save": "300 1 60 10000"})

    def test_no_answer_at_the_limit_and_a_start_at_once(self):
        """The database is busy for longer than the limit, and carries the shutdown out afterwards."""
        self.redis("CONFIG", "SET", "busy-reply-threshold", "600000")
        busy = "local t = os.clock() + 20; while os.clock() < t do end"  # TIME stands still in a script
        self.docker(f'if [ "$what" = wait ]; then (redis-cli -p {self.cfg.db_port} EVAL "{busy}" 0 &) '
                    '>/dev/null 2>&1 </dev/null; sleep 0.5; fi')
        self.box.change(shutdown_wait_s=4)
        self.redis("SET", "last", "there")
        code, said, text = self.stop()
        self.assertEqual(code, 1, text)
        self.assertIn("it had not stopped after 4 s", said)
        self.assertIn("may still stop by itself", said)
        self.assertNotIn("left running", text)
        self.assertEqual(self.cfg.shutdown_mark_file.read_text(), self.id)
        self.assertTrue(self.runs(), "the shutdown was not late, so this shows nothing")
        self.docker("")
        self.start()  # after the first one has gone
        self.assertEqual(self.redis("GET", "last"), "there")
        self.assertFalse(self.cfg.shutdown_mark_file.exists())
        self.assertFalse(self.runs())


class Foreign(RealCase):
    def test_a_foreign_database_hears_nothing(self):
        self.box.claude("echo '[]'")
        name = f"{self.box.prefix}foreign"
        self.box.run_database(name, port=self.cfg.db_port)
        self.assertTrue(until(lambda: docker("exec", name, "redis-cli", "PING", check=False) == "PONG", 60))
        log = self.box.tmp / "monitor"
        with open(log, "w") as f:
            self.box.spawn(["docker", "exec", name, "redis-cli", "MONITOR"], stdout=f)
        self.assertTrue(until(lambda: "OK" in log.read_text(), 30))
        done = self.box.dev_env("stop", "--yes")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, rf"Main database: not running; how it last ended is not known; container ‹{name}› holds port \d+: left alone")
        docker("exec", name, "redis-cli", "ECHO", "end")
        self.assertTrue(until(lambda: "end" in log.read_text(), 10))
        heard = [ln for ln in log.read_text().splitlines() if '"' in ln]
        self.assertEqual(len(heard), 1, heard)


if __name__ == "__main__":
    unittest.main()
