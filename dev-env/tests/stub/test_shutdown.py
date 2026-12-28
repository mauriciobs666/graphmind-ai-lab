"""What `stop` does after a yes: the servers, ccg, the main database and the report, and a `start` while
the shutdown may still complete. Stub services in real units; Docker is a stand-in, so only
tests/sandbox/test_shutdown.py shows what a real database does."""

import json
import os
import re
import shutil
import signal
import subprocess
import time
import unittest
from pathlib import Path

from tests.stub.test_stop import STOP, StopCase
from tests.support import CLEAN, RUNNER, alive, containers, sandbox_processes, until

from devenv import launch, units

IGNORES_TERM = "exec /usr/bin/python3 -I -c 'import signal, os, sys; signal.signal(signal.SIGTERM, signal.SIG_IGN); " \
               "os.execv(sys.argv[1], sys.argv[1:])' "


class ShutdownCase(StopCase):
    def setUp(self):
        super().setUp()
        self.change(drain_wait_s=6, shutdown_wait_s=10, save_wait_s=10, unit_stop_wait_s=20)
        self.own_only()
        self.box.ended_database()  # exit 0 needs a proven end, also when the database is already down

    def redis(self, **replies):
        (self.box.tree / "bin/docker.redis.json").write_text(json.dumps(replies))

    def execs(self):
        return [c.split(" ", 2)[2] for c in self.box.docker_calls() if c.startswith("exec ")]

    def stub(self, name, when, real, answer="exit 1", first=""):
        path = self.box.tree / f"bin/failing-{name}"
        path.write_text(f'#!/bin/bash\n{first}\nif {when}; then {answer}; fi\nexec {real} "$@"\n')
        path.chmod(0o755)
        self.change(**{name: str(path)})

    def one_call_fails(self, tool, real, kth, pattern="*", answer="exit 1"):
        """Exactly the k-th call of the tool that fits has no answer. Returns how many there were."""
        path, log = self.box.tree / f"bin/once-{tool}", self.box.tmp / f"calls-{tool}"
        log.write_text("")
        path.write_text(f'#!/bin/bash\ncase " $* " in {pattern})\n  exec 9>>"{log}"; /usr/bin/flock 9\n'
                        f'  echo "$*" >&9; n=$(/usr/bin/wc -l <"{log}"); exec 9>&-\n'
                        f'  if [ "$n" = {kth} ]; then {answer}; fi ;;\nesac\nexec "{real}" "$@"\n')
        path.chmod(0o755)
        self.change(**{tool: str(path)})
        return lambda: len(log.read_text().splitlines())

    def names(self):
        return [c["Name"].lstrip("/") for c in json.loads((self.box.tree / "bin/containers.json").read_text())]

    def line(self, text, title):
        """The one line of the report about a service."""
        report = text[text.index("Stopping the dashboard"):]
        (line,) = [ln.strip() for ln in report.splitlines() if ln.startswith(f"  {title}: ")]
        return line

    def database_stays(self, text):
        self.assertIn(self.cfg.db_container, self.names())
        self.assertIn("`dev-env start` brings everything back", text)
        self.assertNotIn("redis-cli SHUTDOWN SAVE", self.execs())
        self.assertFalse(self.cfg.shutdown_mark_file.exists())
        self.assertFalse(self.drain.exists())


class OneQuestionFails(ShutdownCase):
    """Everything runs, a rebuild too, and one question has no answer: from the beginning, or from the
    drain on. Exit 0 needs the proof that nothing of ours is left."""

    def with_failing(self, question, codes):
        for late, code_wanted in zip((False, True), codes):
            with self.subTest(late=late):
                self.box.behave("refresh", "sleep 100")
                self.change(systemctl="/usr/bin/systemctl")
                code, result = self.box.start("--rebuild-ccg")
                self.assertEqual((code, result["rebuild"]["outcome"]), (0, "launched now"), result)
                self.assertEqual((len(self.box.units()), len(self.names())), (4, 2))
                when = f'[ -e "{self.drain}" ]' if late else "true"
                question(when)
                code, text = self.stop("--yes")
                self.change(systemctl="/usr/bin/systemctl")
                self.assertEqual(code, code_wanted, text)
                left = (self.box.units(), self.names(),
                        [p for p in sandbox_processes(self.box.tmp) if p != os.getpid()])
                if code == 0:
                    self.assertEqual(left, ([], [], []), text)
                    self.assertNotIn("not stopped", text)
                else:
                    self.assertRegex(text, "not stopped|left running|cannot be told")
                if self.box.units():
                    self.box.systemctl("stop", *self.box.units())
                for path in ("bin/docker.down-when", "behaviour/ccg-projects"):
                    (self.box.tree / path).unlink(missing_ok=True)

    def test_docker(self):
        def question(when):
            (self.box.tree / "bin/docker.down-when").write_text(str(self.drain) if "-e" in when else "/")
        self.with_failing(question, (1, 1))

    def test_systemd(self):
        self.with_failing(lambda when: self.stub("systemctl", when, "/usr/bin/systemctl"), (1, 1))

    def test_claude(self):
        real = self.cfg.claude
        self.with_failing(lambda when: self.stub("claude", when, real), (0, 0))

    def test_the_connections(self):
        real = self.cfg.ss
        self.with_failing(lambda when: self.stub("ss", when, real), (0, 0))

    def test_ccgs_systems(self):
        self.with_failing(lambda when: self.box.behave("ccg-projects", f"! {when} || exit 3"), (0, 0))

    def test_the_servers_replies(self):
        def question(when):
            for port in (self.cfg.main_port, self.cfg.agents_port):
                self.box.health(port, now=[{} if "-e" in when else {"raw": "?"}], drained=[{"raw": "?"}])
        self.with_failing(question, (0, 0))

    def test_the_broker(self):
        """Its state is only for the list; its own stop is the proof."""
        for verb, codes in (("status", (0, 0)), ("stop", (1, 1))):
            with self.subTest(verb):
                self.with_failing(lambda when: self.box.broker_says(**{verb: [
                    {"when": str(self.drain) if "-e" in when else "/", "raw": "", "code": 1}]}), codes)
                self.box.broker_says()


class DockerSilentAtFirst(ShutdownCase):
    def test_the_database_crashes_meanwhile(self):
        """Docker could not say at the first list that it ran, and at the second one it is gone."""
        self.up()
        fake = next(p for p in self.box.processes if any("fakedb.py" in str(a) for a in p.args))
        there = self.box.tree / "bin/containers.json"
        self.stub("docker", f'[ "$1" != context ] && [ ! -e "{self.drain}" ]', self.cfg.docker, "exit 1", f"""
if [ -e "{self.drain}" ]; then kill -9 {fake.pid} 2>/dev/null; echo '[]' >"{there}"; fi""")
        code, text = self.stop("--yes")
        self.assertIn("could not be told whether it did; how it last ended is not known",
                      self.line(text, "Main database"))
        self.assertEqual(code, 1, text)


class Servers(ShutdownCase):
    def test_everything_in_its_units(self):
        code, result = self.box.start()
        self.assertEqual(code, 0, result)
        self.assertEqual(len(self.box.units()), 3)
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        for title in ("Dashboard", "Main server", "Agents' server", "ccg's database"):
            self.assertTrue(self.line(text, title).endswith(": stopped"), text)
        self.assertEqual(self.line(text, "Main database"), "Main database: stopped; every write that it had confirmed is saved")
        self.assertEqual((self.box.units(), self.names()), ([], []))
        self.assertIn("ccg's graph of sandbox-system is gone; a rebuild takes about 36 minutes; "
                      "on a busy machine it can take several hours (3 h 22 min measured once): "
                      "dev-env start --rebuild-ccg sandbox-system", text)
        for port in (self.cfg.db_port, self.cfg.main_port, self.cfg.agents_port):
            self.assertIn(f"  {port}: free\n", text)
        self.assertIn("type /mcp reconnect falkor-chat-agent-team", text)
        self.assertNotIn("brings everything back", text)
        self.assertEqual(self.execs(), ["redis-cli CONFIG GET dir", "redis-cli SAVE", "redis-cli SHUTDOWN SAVE"])
        for name in ("dashboard", "main-server", "agents-server"):
            (end,) = units.read_ends(self.cfg.ends_file(self.cfg.unit(name)))
            self.assertEqual(end.result, "success")
        self.assertIn("ccg-falkordb.sh down --force", self.box.launches())
        env = (self.box.tree / "ccg.env").read_text()
        self.assertIn(f"CCG_FALKORDB_NAME={self.cfg.ccg_container}\n", env)
        code, result = self.box.start()  # and back
        self.assertEqual(code, 0, result)

    def test_the_drain_file_is_there_until_the_database_has_ended(self):
        self.up()
        self.redis(SAVE=[{"sleep": 3}])
        self.change(save_wait_s=2)
        t = self.box.terminal(STOP, env=self.env())
        t.until("ccg's database: was not running")
        self.assertTrue(self.drain.exists())
        code, text = t.ended()
        self.assertEqual(code, 1, text)
        self.database_stays(text)

    def test_ended_by_force_in_a_unit_and_outside_one(self):
        self.change(stop_wait_s=2)
        self.box.our_database()
        for script in ("start_server.sh", "run.sh"):
            self.box.behave(script, IGNORES_TERM + ('"$here/server/.venv/bin/python3" "$here/server/.venv/bin/uvicorn" '
                                                    "falkorchat.app:app $UVICORN_ARGS" if script == "start_server.sh"
                                                    else 'x; exit 1'))
        self.box.start("--only", "main-server")
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        p = self.box.spawn(["/usr/bin/python3", "-I", "-c", "import signal, os, sys; "
                            "signal.signal(signal.SIGTERM, signal.SIG_IGN); os.execv(sys.argv[1], sys.argv[1:])",
                            venv / "python3", venv / "uvicorn", "falkorchat.app:app", "--port", self.cfg.agents_port],
                           env=CLEAN | {"FALKORCHAT_WS_ID": "agent-team", "FALKORCHAT_DRAIN_FILE": str(self.drain)})
        self.box.who(self.cfg.agents_port)
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("stopped; ended by force", self.line(text, "Main server"))
        self.assertIn("stopped; ended by force", self.line(text, "Agents' server"))
        self.assertEqual(p.wait(1), -signal.SIGKILL)

    def test_a_slow_end_is_waited_for(self):
        self.up()
        slow = self.box.tree / "falkor-chat/server/.venv/bin/uvicorn"
        text = slow.read_text()
        slow.write_text(text.replace("server.serve_forever()", """import signal
signal.signal(signal.SIGTERM, lambda *_: (time.sleep(3), os._exit(0)))
server.serve_forever()"""))
        for p in self.servers:
            p.kill()
            p.wait()
        self.up(database=False)
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertNotIn("by force", text)
        self.assertEqual([p.wait(1) for p in self.servers], [0, 0])

    def test_only_a_record_of_this_stop_counts(self):
        """`systemctl stop` says 0 in each of these cases."""
        self.box.our_database()
        ends = self.cfg.ends_file(self.cfg.unit("main-server"))
        for change, words in (
                (lambda at: {"at": at, "result": "success", "code": "killed", "status": "TERM"}, None),
                (lambda at: {"at": at, "result": "oom-kill", "code": "killed", "status": "TERM"},
                 "it did not end cleanly: oom-kill (killed TERM)"),
                (lambda at: {"at": at, "result": "timeout", "code": "killed", "status": "KILL"},
                 "ended by force: it had not ended in time"),
                (lambda at: {"at": at - 3600, "result": "success", "code": "killed", "status": "TERM"},
                 "it ended, not known how"),
                (None, "it ended, not known how")):
            with self.subTest(words):
                if not self.names():
                    self.box.our_database()
                self.assertEqual(self.box.start("--only", "main-server")[0], 0)
                self.assertTrue(self.box.units())
                ends.unlink(missing_ok=True)
                # A wrapper that stops the real unit and then writes the record in place of its own.
                stub = self.box.tree / "bin/systemctl"
                record = "" if change is None else json.dumps({"invocation": "i"} | change(0)).replace(
                    '"at": 0', '"at": \'$(date +%s.%N)\'').replace('"at": -3600', '"at": \'$(($(date +%s) - 3600))\'')
                stub.write_text("#!/bin/bash\n/usr/bin/systemctl \"$@\"; code=$?\n"
                                f"case \" $* \" in *' stop '*) rm -f '{ends}'; echo '{record}' >'{ends}' ;; esac\n"
                                "exit $code\n")
                stub.chmod(0o755)
                self.change(systemctl=str(stub))
                code, text = self.stop("--yes")
                self.change(systemctl="/usr/bin/systemctl")
                self.assertEqual(code, 0, text)
                said = self.line(text, "Main server")
                self.assertEqual(said, "Main server: stopped" + (f"; {words}" if words else ""))

    def test_a_unit_that_does_not_end(self):
        self.box.our_database()
        self.box.start("--only", "main-server")
        stub = self.box.tree / "bin/systemctl"
        stub.write_text('#!/bin/bash\ncase " $* " in *" stop "*) exec sleep 60 ;; esac\nexec /usr/bin/systemctl "$@"\n')
        stub.chmod(0o755)
        self.change(systemctl=str(stub), unit_stop_wait_s=2)
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("not stopped: it has not ended", self.line(text, "Main server"))
        self.assertRegex(self.line(text, "Main database"),
                         "saved at .* and left running, because Main server was not stopped")
        self.assertIn("redis-cli SAVE", self.execs())
        self.database_stays(text)

    def test_one_that_is_still_starting_or_restarting_ends_with_its_unit(self):
        self.box.our_database()
        self.change(ready_wait_s=2)
        for shell in ("sleep 60", "exit 3"):
            with self.subTest(shell):
                self.box.behave("run.sh", shell)
                self.box.start("--only", "dashboard")
                self.assertEqual(self.box.units(), [f"{self.box.prefix}dashboard.service"])
                code, text = self.stop("--yes")
                self.assertEqual(code, 0, text)
                self.assertTrue(self.line(text, "Dashboard").startswith("Dashboard: stopped"), text)
                self.assertEqual(self.box.units(), [])
                self.box.our_database()

    def test_a_start_script_by_hand_is_left(self):
        """There at the list, or from just before the shutdown on."""
        self.box.behave("start_server.sh", "sleep 60")
        script = self.box.tree / "falkor-chat/scripts/start_server.sh"
        env = CLEAN | {"UVICORN_ARGS": f"--port {self.cfg.main_port}", "FALKORCHAT_WS_ID": "acme",
                       "HOME": str(self.box.home)}
        for late in (False, True):
            with self.subTest(late=late):
                self.box.our_database()
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                if late:
                    self.redis(SAVE=["ERR Background save already in progress"] * 8 + ["OK"])
                    self.change(save_wait_s=120)
                    t = self.box.terminal(STOP, env=self.env())
                    t.until("ccg's database: was not running")
                    p = self.box.spawn([script], env=env)
                    code, text = t.ended()
                else:
                    p = self.box.spawn([script], env=env)
                    until(lambda: "start_server.sh" in self.box.launches())
                    code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertIn(f"process {p.pid} (‹bash›) is starting it by hand, and was left alone", text)
                self.assertRegex(text, r"Main database: saved at .* left running, because Main server")
                self.database_stays(text)
                self.assertIsNone(p.poll())
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()

    def test_a_server_by_hand_that_does_not_listen_yet_is_left(self):
        """Not its start script but the server itself: there at the list, or from just before step 8 on."""
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        (venv / "uvicorn").write_text("import time\ntime.sleep(300)\n")

        def by_hand():
            return self.box.spawn([venv / "python3", venv / "uvicorn", "falkorchat.app:app", "--port",
                                   self.cfg.main_port], env=CLEAN | {"FALKORCHAT_WS_ID": "acme"})
        for late in (False, True):
            with self.subTest(late=late):
                self.box.our_database()
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                if late:
                    self.redis(SAVE=["ERR Background save already in progress"] * 8 + ["OK"])
                    self.change(save_wait_s=120)
                    t = self.box.terminal(STOP, env=self.env())
                    t.until("ccg's database: was not running")
                    p = by_hand()
                    code, text = t.ended()
                    self.assertIn("  Main server: was not running\n", text)  # so it was not there yet
                else:
                    p = by_hand()
                    self.assertTrue(until(lambda: b"uvicorn" in Path(f"/proc/{p.pid}/cmdline").read_bytes()))
                    code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertIn(f"process {p.pid} (‹python3›) is starting it by hand, and was left alone", text)
                self.assertRegex(text, r"Main database: saved at .* left running, because Main server")
                self.database_stays(text)
                self.assertIsNone(p.poll())
                p.kill()
                p.wait()

    def other_server(self, kind):
        """A falkor-chat server that is no service of ours: its start script, or itself."""
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        script = self.box.tree / "falkor-chat/scripts/start_demo.sh"
        script.write_text("#!/bin/bash\nread -t 300 <> <(:)\n")
        script.chmod(0o755)
        env = CLEAN | {"HOME": str(self.box.home), "FALKORCHAT_WS_ID": "another"}
        server = [venv / "python3", venv / "uvicorn", "falkorchat.app:app", "--port", self.box.dead_port]
        p = self.box.spawn([script] if kind == "script" else server,
                           env=env | ({"FALKORCHAT_STOREFRONT_ENABLED": "1"} if kind == "demo" else {}))
        words = b"start_demo.sh" if kind == "script" else b"falkorchat.app:app"
        self.assertTrue(until(lambda: words in Path(f"/proc/{p.pid}/cmdline").read_bytes()))
        return p

    def test_another_server_that_was_started_after_the_list(self):
        """Whatever its port and workspace: a demo replies in a thread and would lose that without a word."""
        for kind in ("script", "demo", "server"):
            with self.subTest(kind):
                self.box.our_database()
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                self.redis(SAVE=["ERR Background save already in progress"] * 8 + ["OK"])
                self.change(save_wait_s=120)
                t = self.box.terminal(STOP, env=self.env())
                t.until("ccg's database: was not running")
                p = self.other_server(kind)
                code, text = t.ended()
                self.assertEqual(code, 1, text)
                self.assertRegex(self.line(text, "Main database"),
                                 rf"saved at .* and left running, because .*process {p.pid} \(.*started after the list")
                self.database_stays(text)
                self.assertIsNone(p.poll())
                p.kill()
                p.wait()

    def test_another_server_of_the_list_does_not_hold_it_back(self):
        """A reason to ask, connected or not; a yes agrees to what it loses."""
        for kind in ("script", "demo", "server"):
            with self.subTest(kind):
                self.box.our_database()
                p = self.other_server(kind)
                self.assertIn("left alone, and loses the main database", self.asks_for(f"process {p.pid} ("))
                code, text = self.stop("--yes")
                self.assertEqual(code, 0, text)
                self.assertIsNone(p.poll())
                p.kill()
                p.wait()

    def test_a_server_whose_start_script_was_in_the_list(self):
        self.box.our_database()
        script = self.box.tree / "falkor-chat/scripts/start_demo.sh"
        venv, go = self.box.tree / "falkor-chat/server/.venv/bin", self.box.tmp / "go"
        for run in ("", "exec "):  # a child of the script, and the script itself
            with self.subTest(run):
                go.unlink(missing_ok=True)
                script.write_text(f"#!/bin/bash\nuntil [ -e {go} ]; do sleep 0.1; done\n{run}{venv}/python3 "
                                  f"{venv}/uvicorn falkorchat.app:app --port {self.box.dead_port}\nexit\n")
                script.chmod(0o755)
                (self.box.tree / f"{self.box.dead_port}.json").unlink(missing_ok=True)
                if not self.names():
                    self.box.our_database()
                p = self.box.spawn([script], env=CLEAN | {"FALKORCHAT_STOREFRONT_ENABLED": "1",
                                                          "HOME": str(self.box.home)})
                t = self.box.terminal(STOP, env=self.env())
                t.until("[y/N]")
                go.touch()
                self.box.who(self.box.dead_port)
                t.type("y\n")
                code, text = t.ended()
                self.assertEqual(code, 0, text)
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()

    def test_who_lost_the_database_is_looked_at_again(self):
        """For naming only: one that has connected since the list is no question and no reason to stay."""
        self.box.our_database()
        self.redis(SAVE=["ERR Background save already in progress"] * 8 + ["OK"])
        self.change(save_wait_s=120)
        t = self.box.terminal(STOP, env=self.env())
        t.until("ccg's database: was not running")
        p = self.client()
        code, text = t.ended()
        self.assertEqual(code, 0, text)
        before, after = text.split("Stopping the dashboard")
        self.assertNotIn(f"process {p.pid}", before)
        self.assertRegex(after, rf"‹python3› \(process {p.pid}, in .*\): it has lost the main database")

    def test_who_lost_it_cannot_be_read_again(self):
        """It holds nothing back, and the list stands in."""
        self.box.our_database()
        p = self.client()
        self.redis(SAVE=["ERR Background save already in progress"] * 8 + ["OK"])
        self.change(save_wait_s=120)
        t = self.box.terminal(STOP, env=self.env())
        t.until("[y/N]")
        t.type("y\n")
        t.until("ccg's database: was not running")
        (self.box.tree / "bin/ss").write_text("#!/bin/bash\necho broken >&2; exit 1\n")
        code, text = t.ended()
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"could not be read again \(.*broken\); from the list:")
        self.assertRegex(text, rf"‹python3› \(process {p.pid}, in .*\): it has lost the main database")

    def test_a_unit_in_trouble_and_one_by_hand_on_its_port(self):
        """Both are ended, the one by hand not through the unit, which does not hold it."""
        self.box.our_database()
        self.change(ready_wait_s=1)
        self.box.behave("run.sh", 'if [ "$DASHBOARD_BY_HAND" ]; then exec "$here/.venv/bin/python" -m dashboard; fi\n'
                                  "sleep 300")
        self.box.start("--only", "dashboard")
        self.assertEqual(len(self.box.units()), 1)
        p = self.box.spawn([self.box.tree / "dashboard/run.sh"], cwd=self.box.tree / "dashboard", env=CLEAN | {
            "DASHBOARD_PORT": str(self.cfg.dashboard_port), "DASHBOARD_BIND": "127.0.0.1",
            "HOME": str(self.box.home), "DASHBOARD_BY_HAND": "1"})
        self.box.who(self.cfg.dashboard_port)
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertEqual((p.wait(5), self.box.units()), (-signal.SIGTERM, []))

    def test_a_server_that_is_up_by_step_6_and_in_no_list_is_left(self):
        """It takes the port while its unit, which was still starting, takes its time to end."""
        self.box.our_database()
        self.box.behave("start_server.sh", "trap '' TERM; while :; do sleep 1; done")
        self.change(ready_wait_s=1, stop_wait_s=10)
        self.box.start("--only", "main-server")
        t = self.box.terminal(STOP, "--yes", env=self.env())
        t.until("Stopping the dashboard")
        p = self.box.server(self.cfg.main_port, "acme")
        code, text = t.ended()
        self.assertEqual(code, 1, text)
        self.assertIn(f"process {p.pid} came up by hand after the list was made, and was left alone",
                      self.line(text, "Main server"))
        self.assertIsNone(p.poll())
        self.database_stays(text)

    def test_from_inside_one_of_its_units(self):
        """It would end itself halfway, so it does not begin."""
        self.box.our_database()
        done = subprocess.run(
            ["/usr/bin/systemd-run", "--user", "--collect", "--quiet", "--pipe", "--wait",
             f"--unit={self.box.prefix}side", "/usr/bin/env", "-i", *map("=".join, self.env().items()),
             str(RUNNER), str(self.box.write_config()), "stop", "--yes"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn(f"this command runs in {self.box.prefix}side, which it would stop; nothing was done", done.stderr)
        self.assertEqual(done.stdout, "")
        self.assertFalse(self.cfg.lock_file.exists())

    def test_a_process_in_another_unit_of_ours_is_not_signalled(self):
        """Its command line says main server; the kernel says another unit."""
        self.box.our_database()
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        unit = f"{self.box.prefix}side"
        subprocess.run(["/usr/bin/systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
                        "/usr/bin/env", "-i", "FALKORCHAT_WS_ID=acme", f"FALKORCHAT_DRAIN_FILE={self.drain}",
                        venv / "python3", venv / "uvicorn", "falkorchat.app:app", "--port", str(self.cfg.main_port)],
                       check=True, timeout=30)
        who = self.box.who(self.cfg.main_port)
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn(f"process {who['pid']} runs in the unit {unit}, which is not its own",
                      self.line(text, "Main server"))
        self.assertTrue(os.path.exists(f"/proc/{who['pid']}"))
        self.database_stays(text)

    def test_a_child_that_outlives_the_reload_parent(self):
        self.box.our_database()
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        # The parent opens the port and starts a child that listens on it too, with a command line of its own.
        program = venv / "uvicorn"
        text = program.read_text()
        program.write_text(text.replace("print(\"stub server up\", flush=True)", """
import signal, subprocess
os.set_inheritable(server.fileno(), True)
stays = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"
child = subprocess.Popen([sys.executable, "-c", stays], close_fds=False)
open(f"{tree}/child", "w").write(str(child.pid))"""))
        self.change(stop_wait_s=2)
        self.box.server(self.cfg.main_port, "acme", FALKORCHAT_DRAIN_FILE=str(self.drain))
        born = self.box.tree / "child"
        self.assertTrue(until(lambda: born.exists() and born.read_text()))  # the port listens before that
        child = int(born.read_text())
        time.sleep(1)
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("stopped; ended by force", self.line(text, "Main server"))
        self.assertTrue(until(lambda: not os.path.exists(f"/proc/{child}") or
                              Path(f"/proc/{child}/stat").read_text().split()[2] == "Z", 5))
        self.assertIn(f"  {self.cfg.main_port}: free\n", text)

    def test_a_child_whose_reload_parent_was_killed(self):
        """It goes on answering on the port, and its command line has no sign of ours but the program."""
        self.box.our_database()
        program = self.box.tree / "falkor-chat/server/.venv/bin/uvicorn"
        text = program.read_text()
        program.write_text(text.replace("print(\"stub server up\", flush=True)", """
import subprocess
os.set_inheritable(server.fileno(), True)
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], close_fds=False)"""))
        parent = self.box.server(self.cfg.main_port, "acme", FALKORCHAT_DRAIN_FILE=str(self.drain))
        self.box.health(self.cfg.main_port, drained=[{"exit": True}])
        self.change(status_wait_s=2, drain_wait_s=3)
        code, text = self.stop("--yes")
        self.assertIsNotNone(parent.poll())
        self.assertEqual(code, 1, text)
        self.assertRegex(text, r"  Main server: not stopped: process \d+ .*holds its port and runs from its folder")
        self.database_stays(text)

    def test_servers_of_another_checkout_are_left(self):
        """Worktrees share the units, the state directory and the database. Listening, or not yet."""
        self.box.our_database()
        self.assertEqual(self.box.start("--only", "agents-server")[0], 0)
        self.box.behave("start_server.sh", "sleep 100")
        self.change(ready_wait_s=1)
        self.box.start("--only", "main-server")
        other = self.box.tmp / "tree2"
        shutil.copytree(self.box.tree, other, symlinks=True)
        self.change(repo=str(other))
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        for title in ("Agents' server", "Main server"):
            self.assertRegex(text, rf"  ! {title}: it runs from another checkout of this repository, ‹{self.box.tree}/"
                                   "falkor-chat›, and is left alone; it keeps the main database running")
        self.assertNotIn("still starting", text)
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        for title in ("Agents' server", "Main server"):
            self.assertIn("not stopped: it runs from another checkout", self.line(text, title))
        self.assertRegex(self.line(text, "Main database"), "saved at .* and left running, because .* was not stopped")
        self.assertEqual(len(self.box.units()), 2)
        self.database_stays(text)

    def test_work_of_a_server_that_was_already_ending(self):
        """Ended by force after the list, so whatever it still did was cut off."""
        self.box.our_database()
        self.change(stop_wait_s=60, unit_stop_wait_s=80, ready_wait_s=1)
        self.box.behave("start_server.sh", IGNORES_TERM + "/usr/bin/sleep 100")  # it listens no more
        self.box.start("--only", "main-server")
        self.box.systemctl("stop", "--no-block", self.cfg.unit("main-server"))
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("Main server: it is ending", text)
        self.assertIn("stopped; ended by force", self.line(text[:text.index("  ccg's database")], "Main server"))
        self.assertIn("  Main server: what it had not finished was cut off (it was already ending, and could not be "
                      "asked)\n", text)

    def test_cut_work_is_named_by_the_run_that_ended(self):
        """Also when somebody starts it again by hand; and not of a server that goes on."""
        self.box.our_database()
        self.assertEqual(self.box.start("--only", "main-server")[0], 0)
        self.box.health(self.cfg.main_port, now=[{"counts": {"requests": 2}}], drained=[{"counts": {"requests": 2}}])
        self.change(drain_wait_s=2)
        stub, script = self.box.tree / "bin/systemctl", self.box.tree / "falkor-chat/scripts/start_server.sh"
        held = '#!/bin/bash\ncase " $* " in *" stop "*) exit 0 ;; esac\nexec /usr/bin/systemctl "$@"\n'
        stub.write_text(held)
        stub.chmod(0o755)
        self.change(systemctl=str(stub))
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertNotIn("was cut off", text)
        self.box.behave("start_server.sh", "sleep 100")
        stub.write_text(f'#!/bin/bash\n/usr/bin/systemctl "$@"; code=$?\ncase " $* " in *" stop "*)\n'
                        f'  FALKORCHAT_WS_ID=acme UVICORN_ARGS="--port {self.cfg.main_port}" setsid {script} '
                        '>/dev/null 2>&1 </dev/null & sleep 1 ;; esac\nexit $code\n')
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("is starting it by hand", text)
        self.assertIn("Main server: what it had not finished was cut off (still unfinished: 2 requests", text)

    def test_systemd_falls_silent(self):
        """Before the unit would be stopped, and after: nothing is known of the server, so the database stays."""
        stub, stopped = self.box.tree / "bin/systemctl", self.box.tree / "stopped"
        for quiet, words in ((self.drain, "systemd does not answer, so it was left as it is"),
                             (stopped, "systemd does not answer, so it may still run")):
            with self.subTest(words):
                self.box.our_database()
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                self.change(systemctl="/usr/bin/systemctl")
                self.assertEqual(self.box.start("--only", "main-server")[0], 0)
                stub.write_text(f'#!/bin/bash\n[ ! -e "{quiet}" ] || exit 1\n'
                                f'case " $* " in *" stop "*) touch "{stopped}"; exit 0 ;; esac\n'
                                'exec /usr/bin/systemctl "$@"\n')
                stub.chmod(0o755)
                self.change(systemctl=str(stub))
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertIn(words, self.line(text, "Main server"))
                self.database_stays(text)

    def test_look_alikes_survive_and_are_named(self):
        db = self.box.our_database()
        demo = self.box.server(self.cfg.main_port, "acme", FALKORCHAT_STOREFRONT_ENABLED="1")
        tank = self.container("falkor-chat-falkordb-1", {"com.docker.compose.project": "falkor-chat"})
        cypher = self.container("cy", {"cypher-mcp": "1"})
        wrong = containers()["falkordb-dev"]
        wrong["Name"], wrong["Id"] = f"/{self.cfg.db_container}-2", os.urandom(32).hex()
        wrong["Mounts"][0]["Name"], wrong["NetworkSettings"]["Ports"] = "another", {}
        ccg = self.container(self.cfg.ccg_container, {})  # our name without ccg's label
        self.box.set_containers([db, tank, cypher, wrong, ccg])
        client = self.client()
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(self.names()), sorted(["falkor-chat-falkordb-1", "cy", f"{self.cfg.db_container}-2",
                                                       self.cfg.ccg_container]))
        self.assertIsNone(demo.poll())
        still = text[text.index("Still running"):]
        self.assertIn(f"a storefront demo of this repository, process {demo.pid}", still)
        self.assertIn("the tank agent's stack: ‹falkor-chat-falkordb-1›", still)
        self.assertIn("cypher MCP servers of agent sessions: ‹cy›", still)
        self.assertRegex(still, rf"‹python3› \(process {client.pid}, in .*\): it has lost the main database")
        self.assertIn("not ccg's label: left alone", self.line(text, "ccg's database"))
        self.assertIn(f"  {self.cfg.main_port}: taken by process {demo.pid}", text)
        self.assertNotIn("graph of sandbox-system is gone", text)

    def test_databases_of_other_builds_are_not_touched(self):
        """Neither beside ours nor in its place: only the whole name with its volume and port is ours."""
        others = []
        for name in ("cyber-dev-falkordb", "cyber-rev-falkordb", "u3b-falkordb", f"cyber-{self.cfg.db_container}",
                     f"cyber-{self.cfg.ccg_container}"):
            c = containers()["ccg-falkordb" if "ccg" in name else "falkordb-dev"]
            c["Name"], c["Id"] = f"/{name}", os.urandom(32).hex()
            for mount in c["Mounts"]:
                mount["Name"] = f"{name}-data"
            c["NetworkSettings"]["Ports"] = {"6379/tcp": [{"HostIp": "127.0.0.1", "HostPort": "1"}]}
            others.append(c)
        for ours in (True, False):
            with self.subTest(ours=ours):
                db = [self.box.our_database() if ours else self.box.ended_database()]
                self.box.set_containers(others + db)
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                code, text = self.stop("--yes")
                self.assertEqual(code, 0, text)
                self.assertIn("stopped; every" if ours else "was not running", self.line(text, "Main database"))
                self.assertEqual(self.line(text, "ccg's database"), "ccg's database: was not running")
                self.assertEqual(self.names(), [c["Name"].lstrip("/") for c in (others if ours else others + db)])
                acted = [c for c in self.box.docker_calls() if c.split()[0] not in ("ps", "inspect", "context", "logs")]
                self.assertEqual({c.split()[1] for c in acted}, {c["Id"] for c in db if ours})
                self.assertNotIn("ccg-falkordb.sh down", " ".join(self.box.launches()))

    def test_a_program_that_only_looks_like_a_server(self):
        self.box.our_database()
        venv = self.box.tmp / "copy/falkor-chat/server/.venv/bin"
        venv.mkdir(parents=True)
        (venv / "python3").symlink_to("/usr/bin/python3")
        (venv / "uvicorn").write_text((self.box.tree / "falkor-chat/server/.venv/bin/uvicorn").read_text())
        p = self.box.server(self.cfg.main_port, "acme", venv=venv.parent)
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        self.assertIsNone(p.poll())
        self.assertIn("was not running; process", self.line(text, "Main server"))

    def test_what_was_cut_off_is_named(self):
        self.up(acme={"FALKORCHAT_DRAIN_FILE": None})
        self.box.health(self.cfg.agents_port, drained=[{"counts": {"mcpJobs": 2}}])
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("  Agents' server: what it had not finished was cut off "
                      "(still unfinished: 2 background jobs)\n", text)
        self.assertIn("  Main server: what it had not finished was cut off (it was started with no drain file)\n", text)


class Ccg(ShutdownCase):
    def test_a_rebuild_although_ccg_cannot_say_which_systems_it_serves(self):
        """In its unit, or by hand; from the first list on, or only from the second."""
        for late in (False, True):
            for by_hand in (False, True):
                with self.subTest(late=late, by_hand=by_hand):
                    (self.box.tree / "behaviour/ccg-projects").unlink(missing_ok=True)
                    self.box.our_database()
                    if by_hand:  # only its lock file tells of it
                        for record in Path(self.cfg.state_dir).glob("*.launched"):
                            record.unlink()
                        p = self.holder("-m", "clients.cli.main", "refresh")
                    else:
                        self.box.behave("refresh", "sleep 100")
                        self.assertEqual(self.box.start("--rebuild-ccg")[1]["rebuild"]["outcome"], "launched now")
                    self.box.behave("ccg-projects", f"[ ! -e {self.drain} ] || exit 3" if late else "exit 3")
                    code, text = self.stop("--yes")
                    self.assertEqual(self.box.units(), [], text)
                    if by_hand:
                        self.assertIsNotNone(p.poll())
                    self.assertIn("stopped", self.line(text, "Rebuild of ccg's graph of sandbox-system"))
                    self.assertIn("a rebuild of ccg's graph of sandbox-system", text[:text.index("Stopping the")])
                    if not by_hand:
                        self.assertIn("graph of sandbox-system is gone" if late else "ccg's graph is gone", text)
                    self.assertEqual(code, 0, text)

    def test_a_rebuild_that_no_file_tells_of(self):
        """Another system's, whose lock is somewhere else: the processes themselves are looked at."""
        self.box.our_database()
        p = self.holder("-m", "clients.cli.main", "refresh")
        self.cfg.ccg_lock_file("sandbox-system").unlink()
        self.box.behave("ccg-projects", "exit 3")
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIsNotNone(p.poll())
        self.assertIn(f"Another rebuild of ccg's graph (process {p.pid}): stopped", text)
        self.assertRegex(text[:text.index("Stopping the")], rf"  ! a rebuild of ccg's graph, process {p.pid} \(")

    def test_a_rebuild_that_does_not_end(self):
        """It counts for the exit code, in its unit, with a silent systemd, and from another checkout."""
        for how, words in (("stays", "it has not ended"), ("silent", "systemd does not answer"),
                           ("elsewhere", "it runs from another checkout")):
            with self.subTest(how):
                self.box.our_database()
                self.box.behave("refresh", "sleep 100")
                self.box.start("--rebuild-ccg")
                stub = self.box.tree / "bin/systemctl"
                stub.write_text("#!/bin/bash\n" + {
                    "stays": 'case " $* " in *" stop "*ccg-rebuild*) exit 0 ;; esac',
                    "silent": f'[ ! -e {self.drain} ] || case " $* " in *ccg-rebuild*) exit 1 ;; esac',
                    "elsewhere": ""}[how] + '\nexec /usr/bin/systemctl "$@"\n')
                stub.chmod(0o755)
                self.change(systemctl=str(stub))
                repo = self.cfg.repo
                if how == "elsewhere":
                    other = self.box.tmp / "tree3"
                    shutil.copytree(self.box.tree, other, symlinks=True)
                    self.change(repo=str(other))
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertIn(f"not stopped: {words}", self.line(text, "Rebuild of ccg's graph of sandbox-system"))
                self.assertIn(f"{self.box.prefix}ccg-rebuild-sandbox-system.service", self.box.units())
                self.change(repo=repo, systemctl="/usr/bin/systemctl")
                self.box.systemctl("stop", *self.box.units())

    def test_one_silent_answer_about_another_checkouts_rebuild(self):
        """Exactly one question about its unit has no answer, each in turn: it is ended by none of them."""
        self.box.our_database()
        self.box.behave("refresh", "sleep 3000")
        self.box.start("--rebuild-ccg")
        other = self.box.tmp / "tree3"
        shutil.copytree(self.box.tree, other, symlinks=True)
        self.change(repo=str(other))
        kth, before = 0, self.box.units()
        self.assertIn(f"{self.box.prefix}ccg-rebuild-sandbox-system.service", before)
        while True:
            kth += 1
            self.box.our_database()
            count = self.one_call_fails("systemctl", "/usr/bin/systemctl", kth, '*" show "*ccg-rebuild*')
            code, text = self.stop("--yes")
            self.assertEqual(self.box.units(), before, (kth, text))
            self.assertEqual(code, 1, text)
            if count() < kth:
                break
        self.assertGreater(kth, 3)

    def test_what_a_rebuild_leaves_behind(self):
        """Its child ends with it. A sandbox that Docker goes on with is named, and is not "everything"."""
        self.box.our_database()
        p = self.holder("-m", "clients.cli.main", "refresh")
        child = self.box.tree / "child"
        script = self.box.tmp / "child.sh"
        script.write_text(f"#!/bin/bash\necho $$ >{child}.new; mv {child}.new {child}; exec sleep 300\n")
        p.kill()
        p.wait()
        path = self.cfg.ccg_lock_file("sandbox-system")
        p = self.box.spawn([self.box.tree / "cpg/.venv/bin/python3", "-I", "-c", "import fcntl, subprocess, sys, time; "
                            "f = open(sys.argv[1], 'w'); fcntl.flock(f, fcntl.LOCK_EX); "
                            f"subprocess.Popen(['/bin/bash', {str(script)!r}], start_new_session=True, "
                            f"env={{'TEST': {str(script)!r}}}); time.sleep(300)",
                            path, "-m", "clients.cli.main", "refresh"])
        self.assertTrue(until(child.exists))
        found = json.loads((self.box.tree / "bin/containers.json").read_text())
        self.box.set_containers([*found, self.container("sandboxed", {"ccg.sandbox": "1"})])
        self.change(sandbox_wait_s=1)
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIsNotNone(p.poll())
        self.assertFalse(alive(int(child.read_text())))
        self.assertIn("ccg's sandbox ‹sandboxed›", text[text.index("Still running"):])

    def test_a_log_that_cannot_be_written(self):
        """As on a full disk: all is ended without it, but for the main database, which is saved."""
        self.assertEqual(self.box.start()[0], 0)
        log = self.cfg.log_file("ccg-database")
        log.unlink()
        log.mkdir()
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.line(text, "ccg's database"), "stopped; its log .* cannot be written: Is a directory")
        self.assertRegex(self.line(text, "Main database"), "saved at .* and left running, because .*cannot be written")
        self.database_stays(text)

    def test_a_paused_one(self):
        self.box.start("--only", "ccg-database")
        found = json.loads((self.box.tree / "bin/containers.json").read_text())
        (ccg,) = [c for c in found if c["Name"] == f"/{self.cfg.ccg_container}"]
        ccg["State"]["Status"] = "paused"
        self.box.set_containers(found)
        self.asks_for("is paused")
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("is paused", self.line(text, "ccg's database"))

    def holder(self, *words):
        """A process of ccg's own Python that holds the lock of a refresh."""
        venv = self.box.tree / "cpg/.venv/bin"
        path = self.cfg.ccg_lock_file("sandbox-system")
        path.parent.mkdir(parents=True, exist_ok=True)
        p = self.box.spawn([venv / "python3", "-I", "-c", "import fcntl, sys, time; f = open(sys.argv[1], 'w'); "
                            "fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); time.sleep(300)", path, *words],
                           stdout=subprocess.PIPE)
        p.stdout.readline()
        return p

    def test_a_refresh_is_ended_and_a_sessions_server_is_left(self):
        for words, ends in ((("-m", "clients.cli.main", "refresh"), True), (("-m", "clients.mcp.server"), False),
                            (("-m", "clients.cli.main", "ask"), False)):
            with self.subTest(words):
                self.box.our_database()
                p = self.holder(*words)
                self.list_sessions({"sessionId": "x", "cwd": "/p/rebuilder", "pid": p.pid})
                code, text = self.stop("--yes")
                self.assertEqual(code, 0, text)
                said = self.line(text, "Rebuild of ccg's graph of sandbox-system")
                if ends:
                    self.assertEqual(p.wait(1), -signal.SIGTERM)
                    self.assertIn("stopped; ended before it had finished", said)
                else:
                    self.assertIsNone(p.poll())
                    self.assertIn(f"in the agent session of ‹/p/rebuilder› (process {p.pid}) and was left alone. "
                                  "It is lost with the graph; closing that session frees its memory", said)
                    p.kill()
                    p.wait()



    def test_a_rebuild_in_its_unit(self):
        self.box.our_database()
        self.box.behave("refresh", "sleep 100")
        self.box.start("--rebuild-ccg")
        unit = f"{self.box.prefix}ccg-rebuild-sandbox-system.service"
        self.assertIn(unit, self.box.units())
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("stopped", self.line(text, "Rebuild of ccg's graph of sandbox-system"))
        self.assertEqual(self.box.units(), [])

    def test_a_down_that_fails_does_not_hold_back_the_database(self):
        self.box.start()
        self.box.behave("ccg-falkordb.sh", "exit 4")
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("not stopped: its script failed (exit status 4)", self.line(text, "ccg's database"))
        self.assertEqual(self.line(text, "Main database"), "Main database: stopped; every write that it had confirmed is saved")
        self.assertNotIn("is gone", text)


class Database(ShutdownCase):
    def setUp(self):
        super().setUp()
        self.box.our_database()

    def no_docker_process(self):
        """Neither the waiter nor the sender is left."""
        docker = str(self.box.tree / "bin/docker")
        found = subprocess.run(["pgrep", "-f", docker], capture_output=True, text=True).stdout.split()
        self.assertEqual(found, [])

    def test_a_save_that_does_not_prove_itself(self):
        for replies, why, saves in (
                ({"SAVE": ["ERR"]}, "its save failed: ERR", 1),
                ({"SAVE": ["(error) OK"]}, "its save failed", 1),
                ({"SAVE": [""]}, "its save failed: no reply", 1),
                ({"SAVE": [{"sleep": 30}]}, "no reply within 2 s", 1),
                ({"SAVE": ["ERR Background save already in progress"]}, "its save failed: ERR Background", None),
                ({"CONFIG": ["dir\n/tmp"]}, "it does not say that it saves to its volume: dir /tmp", 0)):
            with self.subTest(why):
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                self.change(save_wait_s=20 if saves is None else 2)
                self.redis(**replies)
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertRegex(re.sub(r"\s+", " ", text), re.escape("Main database: left running, because ") + ".*"
                                 + re.escape(why))
                if saves is not None:
                    self.assertEqual(self.execs().count("redis-cli SAVE"), saves)
                else:
                    self.assertGreater(self.execs().count("redis-cli SAVE"), 1)
                self.database_stays(text)
                self.no_docker_process()

    def test_a_background_save_is_waited_for(self):
        self.redis(SAVE=["ERR Background save already in progress"] * 2 + ["OK"])
        code, text = self.stop("--yes")
        self.assertEqual((code, self.execs().count("redis-cli SAVE")), (0, 3), text)

    def test_refused(self):
        self.redis(SHUTDOWN=["ERR Errors trying to SHUTDOWN. Check logs."])
        began = time.monotonic()
        self.change(shutdown_wait_s=60)
        code, text = self.stop("--yes")
        self.assertLess(time.monotonic() - began, 55)  # not at the limit
        self.assertEqual(code, 1, text)
        self.assertIn("left running, because it refused to shut down: ERR Errors trying",
                      self.line(text, "Main database"))
        self.assertIn("brings everything back", text)
        self.assertIn(self.cfg.db_container, self.names())
        self.assertFalse(self.cfg.shutdown_mark_file.exists())
        self.no_docker_process()

    def test_an_end_whose_save_is_not_confirmed(self):
        for how, words in (("137", r"stopped \(exit code 137\), but its last save is not confirmed"),
                           ("gone", "stopped, but its last save is not confirmed")):
            with self.subTest(how):
                if not self.names():
                    self.box.our_database()
                self.redis(SHUTDOWN=[how])
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertRegex(self.line(text, "Main database"), rf"{words}\. It was last saved at 20\d\d-")
                self.assertFalse(self.cfg.shutdown_mark_file.exists())
                self.assertNotIn("left running", text)

    def test_no_answer_at_the_limit(self):
        for how in ("stays", {"sleep": 300}):  # the limit covers `docker exec` too
            with self.subTest(how):
                self.redis(SHUTDOWN=[how])
                self.change(shutdown_wait_s=3)
                began = time.monotonic()
                code, text = self.stop("--yes")
                self.assertLess(time.monotonic() - began, 200)
                self.assertEqual(code, 1, text)
                said = self.line(text, "Main database")
                self.assertIn("it had not stopped after 3 s; the shutdown was sent and cannot be withdrawn, so it may "
                              "still stop by itself, saving first. It was last saved at", said)
                self.assertNotIn("left running", text)
                self.assertIn("`dev-env start` brings everything back", text)
                (c,) = json.loads((self.box.tree / "bin/containers.json").read_text())
                self.assertEqual(self.cfg.shutdown_mark_file.read_text(), c["Id"])
                self.assertFalse(self.drain.exists())
                self.no_docker_process()

    def test_a_signal_after_the_shutdown_was_sent(self):
        self.redis(SHUTDOWN=["stays"])
        self.change(shutdown_wait_s=60)
        t = self.box.terminal(STOP, env=self.env())
        self.assertTrue(until(lambda: "redis-cli SHUTDOWN SAVE" in self.execs(), 60))
        t.type("\x03")
        code, text = t.ended()
        self.assertEqual(code, 130, text)
        self.assertIn("it may still stop by itself, saving first", text)
        self.assertNotIn("after 60 s", text)
        self.assertIn("ended before everything was stopped", text)
        self.assertTrue(self.cfg.shutdown_mark_file.exists())
        self.assertFalse(self.drain.exists())
        self.no_docker_process()

    def test_another_container_at_the_second_list(self):
        """It is told, and after a yes it is the one that is ended, by its own id."""
        self.list_sessions({})
        t = self.box.terminal(STOP, env=self.env())
        t.until("[y/N]")
        (c,) = json.loads((self.box.tree / "bin/containers.json").read_text())
        self.box.set_containers([c | {"Id": "f" * 64}])
        t.type("y\n")
        t.until("Stop now and cut that off?")
        t.type("y\n")
        code, text = t.ended()
        self.assertEqual(code, 1, text)
        self.assertIn("  ! Main database: it has come up since the list", text)
        self.assertIn("stopped; every write that it had confirmed is saved", self.line(text, "Main database"))
        self.assertIn("  The main database of the first list ended without `dev-env stop`; writes since its last save may "
                      "be missing; another run had taken its place\n", text)
        self.assertEqual({c.split()[1] for c in self.box.docker_calls() if c.startswith("exec ")}, {"f" * 64})

    def test_it_has_ended_by_itself(self):
        self.list_sessions({})
        t = self.box.terminal(STOP, env=self.env())
        t.until("[y/N]")
        self.box.set_containers([])
        self.box.processes[0].kill()
        t.type("y\n")
        code, text = t.ended()
        self.assertEqual(code, 1, text)
        self.assertIn("it ended before it was told to; how it last ended is not known", text)

    def test_one_with_our_data_that_cannot_be_saved(self):
        """Paused, or under another name: it is asked about, and is never "was not running"."""
        (c,) = json.loads((self.box.tree / "bin/containers.json").read_text())
        paused, other = json.loads(json.dumps(c)), json.loads(json.dumps(c))
        paused["State"]["Status"] = "paused"
        other["Name"] = "/somebody"
        for container, words in ((paused, "it is paused"), (other, "is using the volume")):
            with self.subTest(words):
                self.box.set_containers([container])
                code, text = self.stop()
                self.assertEqual(code, 3, text)
                self.assertRegex(text, f"  ! Main database: .*{words}.*: left as it is, and not saved")
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertRegex(self.line(text, "Main database"), f"left as it is, and not saved: .*{words}")
                self.assertNotIn("brings everything back", text)

    def test_docker_is_silent_for_one_list(self):
        """The first or the second: the databases are still the ones of the other list."""
        for first in (True, False):
            with self.subTest(first=first):
                self.box.start()
                down = self.box.tree / "bin/docker.down"
                if first:
                    down.touch()
                t = self.box.terminal(STOP, env=self.env())
                if first:
                    t.until("[y/N]")
                    down.unlink()
                    t.type("y\n")
                else:
                    t.until("Waiting until nothing is unfinished")
                    down.touch()
                t.until("Stop now and cut that off?")
                down.unlink(missing_ok=True)
                t.type("y\n")
                code, text = t.ended()
                self.assertNotIn("another container", text)
                self.assertEqual(code, 0, text)
                self.assertEqual(self.names(), [])

    def test_the_mark_cannot_be_written(self):
        self.cfg.shutdown_mark_file.parent.mkdir(exist_ok=True)
        self.cfg.shutdown_mark_file.mkdir()
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.line(text, "Main database"),
                         "saved at .* and left running, because .*db-shutdown-sent.* cannot be written")
        self.assertIn("Ports:", text)
        self.assertNotIn("redis-cli SHUTDOWN SAVE", self.execs())

    def test_docker_refuses_to_send_the_shutdown(self):
        """Nothing was sent, so nothing "may still stop"."""
        self.redis(SHUTDOWN=[{"refused": "Error response from daemon: Container x is paused, unpause it first"}])
        self.change(shutdown_wait_s=60)
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.line(text, "Main database"), "saved at .* and left running, because Docker did not send it "
                                                           "the shutdown: Error response from daemon")
        self.assertFalse(self.cfg.shutdown_mark_file.exists())
        self.no_docker_process()

    def test_a_container_that_cannot_be_read(self):
        """A foreign one is named; one that could be ours makes the whole answer unknown, as before."""
        db = json.loads((self.box.tree / "bin/containers.json").read_text())
        ranged = self.container("ranged")
        ranged["HostConfig"]["PortBindings"] = {"80/tcp": [{"HostIp": "", "HostPort": "31990-31995"}]}
        broken = self.container("broken")
        del broken["NetworkSettings"]
        self.box.set_containers([ranged, broken, *db])
        self.assertIn("container ‹broken› cannot be read", self.asks_for("cannot be read"))
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertEqual(self.names(), ["ranged", "broken"])

    def test_a_crash_during_the_drain(self):
        self.up(database=False)
        self.box.health(self.cfg.main_port, drained=[{"counts": {"requests": 1}}] * 8 + [{}])
        self.change(drain_wait_s=20)
        t = self.box.terminal(STOP, "--yes", env=self.env())
        t.until("Waiting until nothing is unfinished")
        self.box.set_containers([])
        self.box.processes[0].kill()
        code, text = t.ended()
        self.assertEqual(code, 1, text)
        self.assertIn("it ended before it was told to; how it last ended is not known",
                      self.line(text, "Main database"))
        self.assertNotIn("is saved", text)

    def test_a_crash_during_and_after_the_save(self):
        ended = "it ended by itself, so its last save is not confirmed"
        for replies, words in (
                ({"CONFIG": [{"crash": "Error: Server closed the connection"}]}, ended),
                ({"SAVE": [{"crash": "Error: Server closed the connection"}]}, ended),
                ({"SAVE": [{"crash": "OK"}]}, rf"{ended}\. It was last saved at 20"),
                ({"SHUTDOWN": [{"crash": "Error: Server closed the connection"}]},
                 r"stopped, but its last save is not confirmed\. It was last saved at 20")):
            with self.subTest(replies):
                if not self.names():
                    self.box.our_database()
                (self.box.tree / "bin/docker.calls").unlink(missing_ok=True)
                self.redis(**replies)
                code, text = self.stop("--yes")
                self.assertEqual(code, 1, text)
                self.assertRegex(self.line(text, "Main database"), words)
                self.assertNotIn("left running", text)
                self.assertNotIn("is saved", text)
                self.assertFalse(self.cfg.shutdown_mark_file.exists())
                self.no_docker_process()

    def test_docker_goes_silent_after_a_bad_save(self):
        """No answer is no proof that the database has ended."""
        self.redis(SAVE=["ERR"])
        fake = self.box.tree / "bin/docker"
        text = fake.read_text()
        fake.write_text(text.replace("        print(reply)\n", "        print(reply)\n        if reply == 'ERR':\n"
                                     "            open(f'{here}/docker.down', 'w').close()\n"))
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("left running, because its save failed: ERR", self.line(text, "Main database"))

    def test_a_crash_while_a_server_keeps_it(self):
        """The save is good and the shutdown is not sent, but it is not "left running" either."""
        self.box.start("--only", "main-server")
        stub = self.box.tree / "bin/systemctl"
        stub.write_text('#!/bin/bash\ncase " $* " in *" stop "*) exec sleep 60 ;; esac\nexec /usr/bin/systemctl "$@"\n')
        stub.chmod(0o755)
        self.change(systemctl=str(stub), unit_stop_wait_s=2)
        self.redis(SAVE=[{"crash": "OK"}])
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertRegex(self.line(text, "Main database"),
                         r"it ended by itself, so its last save is not confirmed\. It was last saved at 20")

    def test_a_download_of_the_image_goes_on_and_is_named(self):
        self.box.docker_says("pull", "100")
        what = launch.image_pull(self.cfg, self.box.environ(), "some/image:v1")
        os.makedirs(self.cfg.state_dir, mode=0o700, exist_ok=True)
        launch.open_log(what.log, "a test downloads")
        self.assertEqual(launch.in_unit(self.cfg, what).returncode, 0)
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        still = text[text.index("Still running, and not touched:"):]
        self.assertIn(f"  the download of the databases' image, in {what.unit}\n", still)
        self.assertEqual(self.box.units(), [f"{what.unit}.service"])
        before = text[:text.index("Still running")]
        self.assertNotIn(what.unit, before)

    def test_docker_stop_and_kill_are_never_used(self):
        self.assertEqual(self.stop("--yes")[0], 0)
        self.assertEqual({c.split()[0] for c in self.box.docker_calls()} & {"stop", "kill", "rm"}, set())


class StartAfter(ShutdownCase):
    def setUp(self):
        super().setUp()
        self.db = self.box.our_database()
        self.log = self.box.tree / f"db-{self.cfg.db_port}.bytes"
        os.makedirs(self.cfg.state_dir, mode=0o700, exist_ok=True)

    def mark(self, id_):
        self.cfg.shutdown_mark_file.write_text(id_)

    def pings(self):
        return self.log.read_text().count("PING") if self.log.exists() else 0

    def test_three_answers_of_the_same_container(self):
        self.mark(self.db["Id"])
        began = time.monotonic()
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 0, result)
        self.assertEqual((result["services"]["database"]["outcome"], result["services"]["database"]["container"]),
                         ("already running", self.db["Id"]))
        self.assertGreater(time.monotonic() - began, 2)
        self.assertEqual(self.pings(), 4)  # three for the mark, and the usual one
        self.assertFalse(self.cfg.shutdown_mark_file.exists())

    def test_a_mark_for_another_container(self):
        self.mark("a" * 64)
        self.assertEqual(self.box.start("--only", "database")[0], 0)
        self.assertEqual(self.pings(), 1)
        self.assertFalse(self.cfg.shutdown_mark_file.exists())

    def test_it_answers_once_and_then_goes(self):
        """The first PONG is not believed: the database is started as new, and then the server."""
        self.mark(self.db["Id"])
        start = self.box.dev_env("start", "--json", wait=False)
        self.assertTrue(until(lambda: self.pings() == 1, 60))
        self.box.processes[0].kill()
        self.box.processes[0].wait()
        self.box.docker_says("ends", self.db["Id"])
        out, err = start.communicate(timeout=200)
        self.assertEqual(start.returncode, 0, out + err)
        found = {s["name"]: s for s in json.loads(out)["services"]}
        self.assertEqual(found["database"]["outcome"], "launched now")
        self.assertNotEqual(found["database"]["container"], self.db["Id"])
        self.assertEqual(self.box.launches()[0].split()[0], "start_falkordb.sh")
        self.assertFalse(self.cfg.shutdown_mark_file.exists())

    def test_neither_in_time(self):
        (self.log.parent / f"{self.log.name}.mute").write_text("PING")
        self.mark(self.db["Id"])
        self.change(ready_wait_s=4)
        for only in ((), ("--only", "main-server")):
            with self.subTest(only):
                code, result = self.box.start(*only)
                self.assertEqual(code, 1, result)
                if not only:
                    self.assertIn("an earlier stop may still complete", result["services"]["database"]["reason"])
                self.assertIn("the main database is not ready", result["services"]["main-server"]["reason"])
                (note,) = [n for n in result["notes"] if n["kind"] == "start-again"]
                self.assertEqual(sorted(note["services"]),
                                 ["main-server"] if only else ["agents-server", "database", "main-server"])
                self.assertEqual(self.cfg.shutdown_mark_file.read_text(), self.db["Id"])
                self.assertNotIn("start_server.sh", self.box.launches())
                self.assertNotIn("start_agent_team.sh", self.box.launches())

    def test_a_stop_that_was_killed_halfway(self):
        """SIGKILL leaves the drain file and the mark; `start` clears both, once the database is sound."""
        self.redis(SHUTDOWN=["stays"])
        self.change(shutdown_wait_s=60)
        stop = self.box.dev_env(STOP, "--yes", env=self.env(), wait=False)
        self.assertTrue(until(lambda: "redis-cli SHUTDOWN SAVE" in self.execs(), 60))
        self.assertEqual(self.cfg.shutdown_mark_file.read_text(), self.db["Id"])
        stop.kill()
        stop.communicate()
        self.assertTrue(self.drain.exists())
        code, result = self.box.start("--only", "database")
        self.assertEqual((code, result["services"]["database"]["container"]), (0, self.db["Id"]), result)
        self.assertFalse(self.cfg.shutdown_mark_file.exists())
        self.assertFalse(self.drain.exists())

    def test_docker_does_not_answer(self):
        self.mark(self.db["Id"])
        self.box.docker_says("down", "")
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 1, result)
        self.assertNotIn("start-again", [n["kind"] for n in result["notes"]])  # that would not help
        self.assertTrue(self.cfg.shutdown_mark_file.exists())


if __name__ == "__main__":
    unittest.main()
