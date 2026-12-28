"""`stop` up to its first act: the list, the question, the drain. What it then does: test_shutdown.py.

Real processes against a stand-in repository; the questions are answered through a pseudo-terminal."""

import fcntl
import json
import os
import re
import signal
import subprocess
import unittest
from pathlib import Path

from tests.support import CLEAN, RUNNER, StubTree, Terminal, containers, until

STOP, FIRST, SECOND = "stop", "Stop all the same?", "Stop now and cut that off?"
GOES_ON = "Stopping the dashboard, the two servers and ccg's broker."
OWN = "own-session"


class StopCase(unittest.TestCase):
    def setUp(self):
        self.box = StubTree(drain_wait_s=25, drain_pause_s=0.2, answer_wait_s=60)
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg
        self.drain = self.cfg.drain_file

    def change(self, **values):
        self.box.change(**values)
        self.cfg = self.box.cfg

    def env(self):
        return self.box.environ(CLAUDE_CODE_SESSION_ID=OWN)

    def up(self, database=True, **servers):
        """The database and both servers, as `start` leaves them but outside units."""
        if database:
            self.db = self.box.our_database()
            self.log = self.box.tree / f"db-{self.cfg.db_port}.bytes"
        self.servers = []
        for port, workspace in ((self.cfg.agents_port, "agent-team"), (self.cfg.main_port, "acme")):
            env = {"FALKORCHAT_DRAIN_FILE": str(self.drain)} | servers.get(workspace.replace("-", "_"), {})
            self.servers.append(self.box.server(port, workspace, **{k: v for k, v in env.items() if v is not None}))

    def list_sessions(self, *entries):
        self.box.claude("cat <<'E'\n" + json.dumps([
            {"pid": 99000001, "cwd": "/p/own", "kind": "interactive", "startedAt": 1798131127569, "sessionId": "s",
             "status": "busy"} | e for e in entries]) + "\nE")
        self.cfg = self.box.cfg

    def own_only(self):
        self.list_sessions({"sessionId": OWN})

    def ps(self, *extra):
        self.box.set_containers([self.db, *extra])

    def container(self, name, labels=None, address=None, network="bridge", id_=None):
        c = containers()["ccg-falkordb"]
        c["Name"], c["Id"] = f"/{name}", id_ or os.urandom(32).hex()
        c["Config"]["Labels"] = labels or {}
        c["NetworkSettings"]["Ports"] = {}
        c["NetworkSettings"]["Networks"] = {network: {"IPAddress": address or ""}}
        return c

    def client(self):
        """A program connected to the database, and nothing else."""
        p = self.box.spawn(["/usr/bin/python3", "-I", "-c",
                            f"import socket, time; s = socket.create_connection(('127.0.0.1', {self.cfg.db_port})); "
                            "s.sendall(b'PING'); s.recv(9); print('up', flush=True); time.sleep(300)"],
                           stdout=subprocess.PIPE)
        p.stdout.readline()
        return p

    def stop(self, *args):
        """Without a terminal: exit code and all output."""
        done = self.box.dev_env(STOP, *args, env=self.env())
        return done.returncode, done.stdout + done.stderr

    def unasked(self):
        """In a terminal, where a question would wait for its answer: exit code and all output."""
        code, text = self.box.terminal(STOP, env=self.env()).ended()
        self.assertNotIn("[y/N]", text)
        return code, text

    def loses_its_terminal(self):
        """In the foreground of its terminal until the drain, and in the background from then on."""
        takes = ("import os, signal; signal.signal(signal.SIGTTOU, signal.SIG_IGN); os.setpgid(0, 0); "
                 "os.tcsetpgrp(0, os.getpgrp())")
        shell = Terminal(["/bin/bash", "-mc", f"(until [ -e '{self.drain}' ]; do sleep 0.05; done; "
                          f"exec /usr/bin/python3 -I -c '{takes}') & "
                          f'"{RUNNER}" "{self.box.write_config()}" stop; echo "exit $?"'], self.env())
        self.box.processes.append(shell.process)
        self.addCleanup(shell.close)
        return shell

    def keeps_running(self):
        self.assertFalse(os.path.lexists(self.drain))
        for p in self.servers:
            self.assertIsNone(p.poll())

    def have_ended(self):
        """Without the help of the test: this command's own end of them."""
        self.assertFalse(os.path.lexists(self.drain))
        for p in self.servers:
            self.assertIsNotNone(p.poll())
        found = json.loads((self.box.tree / "bin/containers.json").read_text())
        self.assertNotIn(f"/{self.cfg.db_container}", [c["Name"] for c in found])

    def lines(self, text, words):
        return [ln for ln in text.splitlines() if words in ln]

    def asks_for(self, words, text=None):
        """The line is there and is a reason to ask."""
        code, text = (3, text) if text else self.stop()
        self.assertEqual(code, 3, text)
        (line,) = self.lines(text, words)
        self.assertTrue(line.startswith("  ! "), line)
        return line


class Question(StopCase):
    def test_a_list_without_the_callers_own_session(self):
        """It is proved to be incomplete."""
        self.up()
        self.list_sessions()
        self.assertIn("others may be missing", self.asks_for("the session that runs this command is not in the list"))

    def test_only_the_own_session_no_question(self):
        self.up()
        self.own_only()
        t = self.box.terminal(STOP, env=self.env())
        code, text = t.ended()
        self.assertEqual(code, 0, text)
        self.assertNotIn("[y/N]", text)
        self.assertIn("‹/p/own›: ‹busy›, open since 2026-", text)
        self.assertIn("(the one that runs this command)", text)
        self.assertIn("other tools may not be seen", text)
        self.assertIn("would be stopped: Main server, Agents' server, Main database", text)
        self.assertNotIn("  ! ", text)
        self.assertIn(GOES_ON, text)
        self.have_ended()

    def test_another_session_is_asked_about_and_no_keeps_everything(self):
        self.up()
        self.list_sessions({"sessionId": OWN}, {"cwd": "/p/other", "status": "idle"})
        for answer, why in (("n\n", "declined"), ("\n", "declined"), ("yikes\n", "declined"), ("\x04", "declined")):
            with self.subTest(answer):
                t = self.box.terminal(STOP, env=self.env())
                self.asks_for("‹/p/other›: ‹idle›", t.until("[y/N]"))
                self.assertFalse(self.drain.exists())
                t.type(answer)
                code, text = t.ended()
                self.assertEqual(code, 3, text)
                self.assertIn(f"nothing was stopped: {why}", text)
                self.assertNotIn("refused new", text)  # they never did
                self.keeps_running()
        self.assertEqual([w for p in (self.cfg.agents_port, self.cfg.main_port)
                          for w, _ in self.box.health_log(p)].count("asked"), 8)  # one look each, no drain

    def test_yes_goes_on(self):
        self.list_sessions({})
        for answer in ("y\n", "YES\n"):
            self.up()
            t = self.box.terminal(STOP, env=self.env())
            t.until("[y/N]")
            t.type(answer)
            code, text = t.ended()
            self.assertEqual((code, GOES_ON in text), (0, True), text)
            self.have_ended()

    def test_the_option_skips_both_questions(self):
        self.up()
        self.list_sessions({})
        self.change(drain_wait_s=5)
        self.box.health(self.cfg.agents_port, now=[{"counts": {"requests": 1}}], drained=[{"counts": {"requests": 1}}])
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertNotIn("[y/N]", text)
        self.assertIn(GOES_ON, text)
        self.assertIn("did not confirm that nothing is unfinished: still unfinished: 1 request", text)
        self.have_ended()

    def test_no_terminal(self):
        """What an agent sees. With the answer waiting on standard input it is still no terminal."""
        self.up()
        self.list_sessions({"cwd": "/p/other"})
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        self.assertIn("  ! ‹/p/other›: ‹busy›", text)
        self.assertIn(f"only after the owner agrees, runs: {self.cfg.repo}/dev-env/dev-env stop --yes", text)
        self.assertNotIn(GOES_ON, text)
        self.keeps_running()
        t = self.box.terminal(STOP, env=self.env(), output_elsewhere=True)  # nobody would see the list
        code, text = t.ended()
        self.assertEqual((code, "no terminal" in text), (3, True), text)

    def test_no_terminal_and_no_reason_to_ask(self):
        """Without a terminal it never goes on by itself: only the owner's yes does that."""
        self.up()
        self.own_only()
        os.makedirs(self.cfg.state_dir, exist_ok=True)
        self.cfg.lock_file.touch()
        before = os.stat(self.cfg.state_dir).st_mtime_ns
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        self.assertEqual(os.stat(self.cfg.state_dir).st_mtime_ns, before)  # no drain file, not for a moment either
        self.assertIn("would be stopped: Main server, Agents' server, Main database", text)
        self.assertNotIn("  ! ", text)
        self.assertIn(f"only after the owner agrees, runs: {self.cfg.repo}/dev-env/dev-env stop --yes", text)
        self.assertNotIn("refused new", text)  # they never did
        self.keeps_running()
        for port in (self.cfg.agents_port, self.cfg.main_port):
            self.assertEqual([what for what, _ in self.box.health_log(port)].count("asked"), 1)  # the list, no drain

    def test_no_terminal_and_nothing_runs(self):
        self.servers = []
        self.own_only()
        self.box.ended_database()  # with a terminal this is exit 0
        code, text = self.stop()
        self.assertEqual((code, "would be stopped: none" in text, "stop --yes" in text), (3, True, True), text)
        self.assertNotIn(GOES_ON, text)

    def test_in_the_background_it_does_not_ask(self):
        """Reading there would suspend it, with the lock held."""
        self.up()
        self.list_sessions({})
        path = self.box.write_config()
        shell = Terminal(["/bin/bash", "-mc", f'"{RUNNER}" "{path}" stop & wait $!; echo "exit $?"'], self.env())
        self.box.processes.append(shell.process)
        self.addCleanup(shell.close)
        self.assertIn("no terminal", shell.until("exit 3"))

    def test_no_answer_is_a_no(self):
        self.up()
        self.list_sessions({})
        self.change(answer_wait_s=1.5)
        t = self.box.terminal(STOP, env=self.env())
        code, text = t.ended()
        self.assertEqual(code, 3, text)
        self.assertIn("nothing was stopped: no answer within 2 s", text)
        self.keeps_running()

    def test_what_was_typed_before_the_question_is_no_answer(self):
        self.up()
        self.list_sessions({})
        text = (self.box.tree / "bin/claude").read_text()
        self.box.claude(text.split("\n", 2)[2] + "\ntouch \"$here/claude.asked\"; sleep 3")
        self.change(answer_wait_s=3)
        t = self.box.terminal(STOP, env=self.env())
        self.assertTrue(until((self.box.tree / "bin/claude.asked").exists))
        t.type("y\n")
        code, text = t.ended()
        self.assertEqual((code, "no answer" in text), (3, True), text)

    def test_the_session_list_cannot_be_read(self):
        self.up()
        self.box.claude("echo planted trouble >&2; exit 1")
        self.assertIn("planted trouble", self.asks_for("cannot be listed"))

    def test_wrong_use_and_the_lock(self):
        self.assertEqual(self.stop("--now")[0], 64)
        self.up()
        self.own_only()
        self.change(lock_wait_s=1)
        os.makedirs(self.cfg.state_dir, exist_ok=True)
        with open(self.cfg.lock_file, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.drain.touch()  # of the one that holds the lock
            code, text = self.stop("--yes")
            self.assertEqual((code, "nothing was done" in text), (2, True), text)
            self.assertTrue(self.drain.exists())

    def test_docker_elsewhere_is_refused_before_anything(self):
        self.up()
        self.list_sessions({})
        self.box.docker_says("endpoint", "tcp://elsewhere:2375")
        code, text = self.stop("--yes")
        self.assertEqual((code, "not to this machine; nothing was done" in text), (1, True), text)
        self.assertEqual(self.box.health_log(self.cfg.agents_port), [])


class Work(StopCase):
    def test_unfinished_work_is_listed_with_its_names(self):
        self.up()
        self.own_only()
        self.box.health(self.cfg.agents_port, now=[{"counts": {"requests": 2, "mcpJobs": 1}}])
        (self.log.parent / f"{self.log.name}.rows").write_text(json.dumps({
            "ws:agent-team": {"Document": [[f"Title {n}", f"doc-{n}"] for n in range(6)]},
            "ws:acme": {"WorkflowRun": [["triage", "run-7"]]}}))
        code, text = self.stop()
        line = self.asks_for("2 requests, 1 background job", text)
        self.assertIn("Agents' server", line)
        self.assertIn("‹Title 0› (‹doc-0›)", line)
        self.assertIn("‹Title 4› (‹doc-4›) and more", line)
        self.assertNotIn("Title 5", line)
        asked = self.log.read_text()
        for query in ("MATCH (d:Document) WHERE d.status = 'processing' RETURN d.title, d.documentId LIMIT 6",
                      "MATCH (r:WorkflowRun) WHERE r.status = 'running' RETURN r.defKey, r.runId LIMIT 6"):
            self.assertEqual(asked.count(query), 2, asked)  # the stand-in answers whatever the condition is
        # in the other workspace nothing is unfinished: that run is stuck, and no reason to ask
        (stuck,) = self.lines(text, "run-7")
        self.assertTrue(stuck.startswith("    Main server: left from an earlier cut"), stuck)

    def test_stuck_work_alone_is_no_question(self):
        self.up()
        self.own_only()
        (self.log.parent / f"{self.log.name}.rows").write_text(json.dumps({
            "ws:agent-team": {"Document": [[None, "doc-1"]]}}))
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        self.assertIn("documents being processed: ‹untitled› (‹doc-1›)", text)

    def test_a_server_that_does_not_answer(self):
        self.up()
        self.own_only()
        self.change(status_wait_s=1)
        self.box.health(self.cfg.main_port, now=[{"delay": 20}])
        self.assertIn("Main server", self.asks_for("busy or stuck"))

    def test_the_work_of_a_server_that_nobody_could_ask_is_not_called_dead(self):
        self.db = self.box.our_database()
        self.log = self.box.tree / f"db-{self.cfg.db_port}.bytes"
        self.own_only()
        (self.log.parent / f"{self.log.name}.rows").write_text(json.dumps({
            "ws:agent-team": {"Document": [["One", "doc-1"]]}}))
        code, text = self.unasked()
        self.assertEqual(code, 0, text)  # it causes no question by itself
        (line,) = self.lines(text, "doc-1")
        self.assertIn("no server could be asked", line)
        self.assertNotIn("nothing works on it", line)

    def test_one_odd_reply_at_the_list(self):
        """That proves nothing: it is asked about, and drained all the same."""
        self.up()
        self.own_only()
        for odd in ({"status": 500, "raw": '{"detail": "x"}'}, {"raw": "<html>"}):
            with self.subTest(odd):
                self.box.health(self.cfg.main_port, now=[odd], drained=[{"counts": {"requests": 1}}, {}])
                self.assertIn("does not say what is unfinished", self.asks_for("Main server: "))
        before = len(self.box.health_log(self.cfg.main_port))
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertNotIn("was cut off", text)
        self.assertGreater(len(self.box.health_log(self.cfg.main_port)) - before, 5)  # one look, two in the drain

    def test_the_first_look_waits_for_a_slow_server(self):
        self.up()
        self.own_only()
        self.box.health(self.cfg.main_port, now=[{"delay": 3}])
        code, text = self.unasked()
        self.assertEqual(code, 0, text)

    def test_a_server_that_cannot_drain(self):
        """Asked about once, never read in the drain, and no reason for a second question."""
        elsewhere = self.box.tmp / "another-drain"
        self.box.ended_database()  # which proves its last save
        for env, why in (({"FALKORCHAT_DRAIN_FILE": None}, "no drain file"),
                         ({"FALKORCHAT_DRAIN_FILE": str(elsewhere)}, "another drain file"),
                         ({"WEB_CONCURRENCY": "2"}, "2 workers"),
                         ({"STUB_OLD": "1"}, "before it could count")):
            with self.subTest(why):
                self.up(database=False, acme=env)
                self.own_only()
                self.box.health(self.cfg.main_port, drained=[{"counts": {"requests": 5}}])
                line = self.asks_for("cannot stop accepting work or say what is unfinished")
                self.assertIn(why, line)
                before = len(self.box.health_log(self.cfg.main_port))
                t = self.box.terminal(STOP, env=self.env())
                t.until(FIRST)
                t.until("[y/N]")
                t.type("y\n")
                code, text = t.ended()
                self.assertEqual((code, SECOND in text), (0, False), text)
                self.assertEqual(len(self.box.health_log(self.cfg.main_port)) - before, 2)
                for p in self.servers:
                    p.kill()
                    p.wait()

    def test_a_reply_without_sound_counts(self):
        self.up()
        self.own_only()
        self.box.health(self.cfg.agents_port, now=[{"counts": {"requests": None}}])
        self.asks_for("its reply does not say what is unfinished")

    def test_a_ccg_rebuild(self):
        self.up()
        self.own_only()
        path = self.cfg.ccg_lock_file("sandbox-system")
        path.parent.mkdir(parents=True)
        holder = self.box.spawn(["/usr/bin/flock", path, "sleep", "300"])
        self.assertTrue(until(lambda: subprocess.run(["flock", "-n", path, "true"]).returncode))
        self.assertNotIn("in the agent session", self.asks_for("a rebuild of ccg's graph of sandbox-system"))
        self.list_sessions({"sessionId": OWN}, {"pid": holder.pid, "cwd": "/p/rebuilder"})
        code, text = self.stop()
        line = self.asks_for("a rebuild of ccg's graph of sandbox-system", text)
        self.assertIn(f"in the agent session of ‹/p/rebuilder› (process {holder.pid})", line)

    def test_whether_a_rebuild_runs_cannot_be_told(self):
        self.up()
        self.own_only()
        self.box.behave("ccg-projects", "echo planted; exit 1")
        self.asks_for("cannot be told whether a ccg rebuild runs")


class Services(StopCase):
    def test_one_that_is_still_starting(self):
        self.up()
        self.own_only()
        self.box.behave("run.sh", "sleep 300")
        self.change(ready_wait_s=1)
        self.box.start("--only", "dashboard")
        self.asks_for("Dashboard: it is still starting")

    def test_one_that_waits_for_its_restart(self):
        self.up()
        self.own_only()
        self.box.behave("run.sh", "exit 1")
        self.change(ready_wait_s=1)
        self.box.start("--only", "dashboard")
        unit = f"{self.box.prefix}dashboard"
        self.assertTrue(until(lambda: "auto-restart" in self.box.systemctl("show", unit, "-pSubState"), 30, 0.02))
        # its next attempt fails at once too; between the two the unit is always in one of these states
        code, text = self.stop()
        self.assertRegex(self.asks_for("Dashboard: ", text), "automatic restart|still starting")

    def test_one_that_is_ending(self):
        """Its last command has not finished: neither starting nor gone, and it may have work left."""
        self.up()
        self.own_only()
        stub = self.box.tree / "bin/systemctl"
        stub.write_text(f"""#!/bin/bash
case " $* " in
*" show {self.cfg.unit('dashboard')}.service "*) printf '%s\\n' LoadState=loaded ActiveState=deactivating \\
    SubState=stop-post MainPID=0 InvocationID=x ActiveEnterTimestamp= ;;
*) exec /usr/bin/systemctl "$@" ;;
esac
""")
        stub.chmod(0o755)
        self.change(systemctl=str(stub))
        self.assertIn("it is ending", self.asks_for("Dashboard: "))

    def test_one_that_is_started_by_hand(self):
        self.up(database=False)
        self.own_only()
        self.box.behave("run.sh", "sleep 300")
        self.box.spawn([self.box.tree / "dashboard/run.sh"], env=CLEAN | {
            "DASHBOARD_PORT": str(self.cfg.dashboard_port), "DASHBOARD_BIND": "127.0.0.1", "HOME": str(self.box.home)})
        self.assertTrue(until(lambda: "run.sh" in self.box.launches()))
        self.assertIn("left alone; it keeps the main database running", self.asks_for("started by hand"))

    def test_a_rebuild_that_nobody_can_tell_of(self):
        self.db = self.box.our_database()
        self.own_only()
        stub = self.box.tree / "bin/systemctl"
        stub.write_text('#!/bin/bash\ncase "$*" in *rebuild*) exit 1 ;; esac\nexec /usr/bin/systemctl "$@"\n')
        stub.chmod(0o755)
        self.change(systemctl=str(stub))
        self.asks_for("it cannot be told whether a rebuild of ccg's graph of sandbox-system runs")

    def test_systemd_does_not_answer(self):
        self.up()
        self.own_only()
        self.change(systemctl="/usr/bin/false")
        self.asks_for("Dashboard: systemd does not answer")

    def test_docker_does_not_answer(self):
        """Nothing can be said of the databases, and that is never "nobody uses them"."""
        self.up()
        self.own_only()
        self.box.docker_says("fail", "ps", "inspect")
        code, text = self.stop()
        self.asks_for("Main database: Docker does not answer", text)
        self.asks_for("the containers cannot be listed", text)

    def test_look_alikes_are_named(self):
        """Another program on a server's port, and the storefront demo: left alone."""
        self.db = self.box.our_database()
        self.servers = [self.box.server(self.cfg.main_port, "acme", FALKORCHAT_STOREFRONT_ENABLED="1")]
        self.box.fake_database(self.cfg.agents_port)
        self.own_only()
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        (demo,) = self.lines(text, "storefront demo")
        self.assertRegex(demo, r"^  ! Main server: .*: left alone, and loses the main database$")
        self.assertEqual(len(self.lines(text, "  ! ")), 1, text)
        self.assertRegex(self.lines(text, "Agents' server:")[0], "python3.*left alone")
        self.assertIn("would be stopped: Main database\n", text)
        self.assertEqual((self.box.tree / f"db-{self.cfg.agents_port}.bytes").exists(), False)

    def test_nothing_runs(self):
        self.servers = []
        self.own_only()
        self.box.ended_database()  # which proves its last save
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        self.assertIn("would be stopped: none", text)
        self.assertIn("Work in progress: none", text)


class Since(StopCase):
    """What begins after the first list, during the question and the drain."""

    def second(self, begin, *words, answer="y"):
        """`begin` runs at the first question; each of `words` is in one line of the second one."""
        self.list_sessions({"sessionId": OWN}, {"cwd": "/p/other", "startedAt": 1798131127000})
        t = self.box.terminal(STOP, env=self.env())
        t.until("[y/N]")
        begin()
        t.type("y\n")
        t.until(SECOND)
        part = t.text[t.text.index("Since the list:"):]
        for w in words:
            self.assertRegex(part, rf"(?m)^  ! .*{w}")
        self.assertEqual(len([ln for ln in part.splitlines() if ln.startswith("  ! ")]), len(words), part)
        t.type(f"{answer}\n")
        return t.ended()

    def test_a_session_a_program_a_container_and_a_rebuild(self):
        self.up()
        path = self.cfg.ccg_lock_file("sandbox-system")
        path.parent.mkdir(parents=True, exist_ok=True)
        address = "172.17.0.77"

        def begin():
            self.list_sessions({"sessionId": OWN}, {"cwd": "/p/other", "status": "idle", "startedAt": 1798131127000},
                               {"cwd": "/p/new", "startedAt": 1798131999000})
            self.client()
            self.box.spawn(["/usr/bin/flock", path, "sleep", "300"])
            self.assertTrue(until(lambda: subprocess.run(["flock", "-n", path, "true"]).returncode))
            self.ps(self.container("newcomer", address=address))
            (self.log.parent / f"{self.log.name}.clients").write_text(f"id=901 addr={address}:4 flags=N\n")
        code, text = self.second(begin, "‹/p/new›: ‹busy›", "‹python3› .process", "container ‹newcomer›",
                                 "a rebuild of ccg's graph")
        self.assertEqual(code, 0, text)
        self.assertRegex(text[text.rindex("Still running"):], "container ‹newcomer›: it has lost the main database")

    def test_a_server_that_came_up(self):
        """Idle or not: it was not listening at the first list, and is stopped like the others after a yes."""
        for counts, words in (({}, ()), ({"requests": 3}, ("Main server: 3 requests",))):
            with self.subTest(counts):
                self.up(database=not counts)
                main = self.servers.pop()
                main.kill()
                main.wait()
                self.box.health(self.cfg.main_port, now=[{"counts": counts}], drained=[{"counts": counts}])

                def begin():
                    self.servers.append(self.box.server(self.cfg.main_port, "acme",
                                                        FALKORCHAT_DRAIN_FILE=str(self.drain)))
                code, text = self.second(begin, "Main server: it has come up since the list", *words,
                                         answer="y" if counts else "n")
                self.assertEqual(code, 0 if counts else 3, text)
                self.assertFalse(os.path.lexists(self.drain))
                if counts:
                    self.have_ended()
                    self.assertIn("Main server: what it had not finished was cut off (3 requests)", text)
                else:
                    for p in self.servers:
                        p.kill()
                        p.wait()

    def test_nothing_new_is_no_second_question(self):
        """A session that went from busy to idle is the same one; a drained server is not read again."""
        self.up()
        self.list_sessions({"sessionId": OWN}, {"cwd": "/p/other", "startedAt": 1798131127000})
        self.client()
        t = self.box.terminal(STOP, env=self.env())
        t.until("[y/N]")
        self.list_sessions({"sessionId": OWN}, {"cwd": "/p/other", "status": "idle", "startedAt": 1798131127000})
        t.type("y\n")
        code, text = t.ended()
        self.assertEqual((code, "Since the list" in text), (0, False), text)
        for port in (self.cfg.agents_port, self.cfg.main_port):
            self.assertEqual(len([w for w, _ in self.box.health_log(port) if w == "asked"]), 2)

    def test_after_a_list_with_no_reason_to_ask(self):
        """With no terminal by then it ends there, and with the option it goes on and has shown it."""
        for option in ((), ("--yes",)):
            with self.subTest(option):
                if not option:
                    self.up()
                self.own_only()
                self.box.health(self.cfg.agents_port, drained=[{"counts": {"requests": 1}}] * 20 + [{}])
                stop = self.box.dev_env(STOP, *option, env=self.env(), wait=False) if option else self.loses_its_terminal()
                self.assertTrue(until(self.drain.exists, 60))
                p = self.client()
                if option:
                    out, err = stop.communicate(timeout=150)
                    self.assertEqual(stop.returncode, 0, out + err)
                else:
                    out = stop.until("exit 3")
                    self.assertIn("no terminal to ask in", out)
                    self.keeps_running()
                self.assertRegex(out, r"Since the list:\n  ! ‹python3› \(process")
                p.kill()
                p.wait()

    def test_what_the_drain_saw_is_still_reported(self):
        self.up()
        self.own_only()
        self.change(drain_wait_s=3)
        self.box.health(self.cfg.agents_port, drained=[{"counts": {"mcpJobs": 2}}])
        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("Agents' server: what it had not finished was cut off (still unfinished: 2 background jobs)", text)


class Connected(StopCase):
    def test_a_foreign_program(self):
        self.up()
        self.own_only()
        p = self.client()
        line = self.asks_for(f"‹python3› (process {p.pid}, in ")
        self.assertNotIn("import socket", line)  # its arguments may hold a password

    def test_our_own_services_are_no_foreign_programs(self):
        """A connection of a managed server, and one of a child of it."""
        self.up()
        self.own_only()
        connect = f"exec 3<>/dev/tcp/127.0.0.1/{self.cfg.db_port}; "
        child = f"/bin/bash -c '{connect}exec sleep 200' & sleep 0.3; "
        self.box.behave("run.sh", child + connect)
        code, _ = self.box.start("--only", "dashboard")
        self.assertEqual(code, 0)
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        self.assertIn("would be stopped: Dashboard", text)
        self.assertIn("Connected to the main database: none", text)

    def test_a_process_in_one_of_our_units(self):
        """Also one that is no child of the process on a service's port."""
        self.up()
        self.own_only()
        connect = f"exec 3<>/dev/tcp/127.0.0.1/{self.cfg.db_port}; exec sleep 200"
        for unit, code in ((f"devenv-test-other-{self.box.token}", 3), (f"{self.box.prefix}side", 0)):
            subprocess.run(["/usr/bin/systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
                            "/usr/bin/env", "-i", "/bin/bash", "-c", connect], check=True, timeout=30)
            self.addCleanup(self.box.systemctl, "stop", unit)
            pid = self.box.systemctl("show", "-p", "MainPID", "--value", unit).strip()
            self.assertTrue(until(lambda: f"pid={pid}," in subprocess.run(  # noqa: B023
                ["ss", "-Htnp", "state", "established", f"( dport = :{self.cfg.db_port} )"], capture_output=True,
                text=True).stdout))
            if code:
                self.asks_for(f"process {pid}, in ")
            else:
                self.assertEqual(self.unasked()[0], 0)
            self.box.systemctl("stop", unit)

    def test_a_program_of_a_session(self):
        self.up()
        p = self.client()
        self.list_sessions({"sessionId": OWN, "pid": p.pid})
        self.assertIn("started by the agent session of ‹/p/own›", self.asks_for(f"process {p.pid}, in "))

    def test_containers_by_each_route(self):
        self.up()
        self.own_only()
        published = self.container("foreign-published", address="172.17.0.31")
        direct = self.container("foreign-direct", {"com.docker.compose.project": "shop"}, address="172.17.0.32")
        host = self.container("foreign-host", network="host")
        away = self.container("foreign-net", address="172.30.0.2", network="shop_default")
        quiet = self.container("not-connected", address="172.17.0.33")
        self.ps(published, direct, host, away, quiet)
        port = self.cfg.db_port
        (self.box.tree / "bin/ss.more").write_text(
            f"0 0 127.0.0.1:{port} 172.17.0.31:40001 cgroup:/system.slice/docker.service <->\n"
            f"0 0 127.0.0.1:40002 127.0.0.1:{port} cgroup:/system.slice/docker-{host['Id']}.scope <->\n")
        (self.log.parent / f"{self.log.name}.clients").write_text(
            "id=901 addr=172.17.0.32:40003 flags=N\nid=902 addr=172.17.0.1:40004 flags=N\n")
        code, text = self.stop()
        self.asks_for("container ‹foreign-published›", text)
        self.asks_for("container ‹foreign-host›", text)
        self.assertIn("of the Compose project ‹shop›", self.asks_for("container ‹foreign-direct›", text))
        self.assertIn("foreign-net", self.asks_for("another Docker network", text))
        self.assertNotIn("not-connected", text)

    def test_the_connections_cannot_be_read(self):
        self.up()
        self.own_only()
        (self.box.tree / "bin/ss.fail").write_text("1")
        self.assertIn("planted trouble of ss", self.asks_for("cannot be told which programs use it"))
        (self.box.tree / "bin/ss.fail").unlink()
        (self.box.tree / "bin/ss.hang").touch()
        self.change(command_limit_s=3)
        self.assertIn("did not answer within 3 s", self.asks_for("cannot be told which programs use it"))
        self.change(command_limit_s=20)
        (self.box.tree / "bin/ss.hang").unlink()
        (self.log.parent / f"{self.log.name}.clients").write_text("nonsense\n")
        self.asks_for("cannot be told which programs use it")

    def cypher(self, name, client_pid=None):
        labels = {"cypher-mcp": "1"} | ({"cypher-mcp.client-pid": str(client_pid)} if client_pid else {})
        return self.container(name, labels, address=f"172.17.0.{len(name) + 40}")

    def docker_run(self, label=None):
        """A process with the command line of `docker run` that cypher-mcp/docker-run.sh leaves."""
        fake = self.box.tree / "bin/sleeper"
        fake.write_text("#!/bin/bash\nsleep 300\n")
        fake.chmod(0o755)
        p = self.box.spawn(["/bin/bash", "-c", f'exec {fake} run --label "cypher-mcp.client-pid={label or "$$"}" x'])
        self.assertTrue(until(lambda: b"sleeper" in Path(f"/proc/{p.pid}/cmdline").read_bytes()))
        return p

    def test_cypher_containers_of_listed_sessions_are_no_question(self):
        self.up()
        mine = self.docker_run()
        self.list_sessions({"sessionId": OWN, "pid": mine.pid})  # the look walks up from the process itself
        self.ps(self.cypher("mine", mine.pid))
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        (line,) = self.lines(text, "container ‹mine› (cypher MCP server)")
        self.assertEqual(line, f"    container ‹mine› (cypher MCP server) of the agent session of ‹/p/own› (process {mine.pid})")
        # connected or not makes no difference
        (self.log.parent / f"{self.log.name}.clients").write_text(f"id=901 addr=172.17.0.{len('mine') + 40}:4 flags=N\n")
        self.up()
        self.ps(self.cypher("mine", mine.pid))
        self.assertEqual(self.unasked()[0], 0)

    def test_two_of_the_callers_session(self):
        self.up()
        fake = self.box.tree / "bin/sleeper"
        fake.write_text("#!/bin/bash\necho $$ >>\"$(dirname \"$0\")/clients\"\nsleep 300\n")
        fake.chmod(0o755)
        one = f'(exec /bin/bash -c \'exec {fake} run --label "cypher-mcp.client-pid=$$" x\') &'
        shell = self.box.spawn(["/bin/bash", "-c", f"{one}\n{one}\nwait"])
        clients = self.box.tree / "bin/clients"
        self.assertTrue(until(lambda: clients.exists() and len(clients.read_text().split()) == 2))
        self.list_sessions({"sessionId": OWN, "pid": shell.pid})
        self.ps(*(self.cypher(f"mine-{'x' * n}", pid) for n, pid in enumerate(clients.read_text().split())))
        t = self.box.terminal(STOP, env=self.env())
        code, text = t.ended()
        self.assertEqual((code, "[y/N]" in text), (0, False), text)
        self.assertEqual(len(self.lines(text, "of the agent session of ‹/p/own›")), 2, text)

    def test_other_cypher_containers_are(self):
        self.up()
        self.own_only()
        stray, liar = self.docker_run(), self.docker_run(label="12345")
        gone = self.box.spawn(["/bin/true"])
        gone.wait()
        for name, pid, why in (("stray", stray.pid, "of no listed agent session"), ("unlabelled", None, "whose it is cannot be told"),
                               ("ended", gone.pid, "has ended"), ("reused", liar.pid, "has ended"),
                               ("nonsense", "4x", "has ended")):
            with self.subTest(name):
                self.ps(self.cypher(name, pid))
                self.assertIn(why, self.asks_for(f"container ‹{name}› (cypher MCP server)"))
        # a session that is not listed cannot be named: the list was not read
        self.box.claude("exit 1")
        self.ps(self.cypher("stray", stray.pid))
        self.asks_for("container ‹stray›")

    def test_the_dashboards_cypher_container_is_no_question(self):
        self.up()
        self.own_only()
        self.box.behave("run.sh", """(exec -a docker /bin/bash -c 'echo $$ >"$0/client"; exec "$0/sleeper" run """
                        """--label "cypher-mcp.client-pid=$$" x' "$here/../bin") &""")
        fake = self.box.tree / "bin/sleeper"
        fake.write_text("#!/bin/bash\nsleep 300\n")
        fake.chmod(0o755)
        self.assertEqual(self.box.start("--only", "dashboard")[0], 0)
        self.ps(self.cypher("probe", (self.box.tree / "bin/client").read_text().strip()))
        code, text = self.unasked()
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"\n    container ‹probe› \(cypher MCP server\) of the dashboard\n")


class Drain(StopCase):
    def second_question(self):
        self.up()
        self.change(drain_wait_s=5)
        self.own_only()
        self.box.health(self.cfg.agents_port, drained=[{"counts": {"mcpJobs": 1}}])
        t = self.box.terminal(STOP, env=self.env())
        t.until(SECOND)
        return t

    def test_the_file_is_there_while_it_waits_and_gone_after(self):
        self.up()
        self.own_only()
        self.box.health(self.cfg.agents_port, drained=[{"counts": {"requests": 1}}])
        self.change(drain_wait_s=6)
        t = self.box.terminal(STOP, env=self.env())
        t.until("The servers refuse new work now")
        self.assertTrue(until(self.drain.exists, 2))
        t.until(SECOND)
        self.assertTrue(self.drain.exists())  # also while it asks
        t.type("n\n")
        code, text = t.ended()
        self.assertEqual(code, 3, text)
        self.keeps_running()

    def test_unfinished_work_is_asked_about_again(self):
        t = self.second_question()
        self.asks_for("Agents' server: it did not confirm that nothing is unfinished: still unfinished: 1 background job",
                      t.text)
        self.assertNotIn(FIRST, t.text)
        self.assertNotIn("Main server: it did not", t.text)
        t.type("n\n")
        code, text = t.ended()
        self.assertEqual(code, 3, text)
        self.assertIn("nothing was stopped: declined", text)
        self.assertRegex(text, r"everything keeps running. For \d+ s both servers refused new work with an error")
        self.assertIn("type /mcp reconnect falkor-chat-agent-team", text)
        self.keeps_running()

    def test_yes_to_the_second_question(self):
        t = self.second_question()
        t.type("yes\n")
        code, text = t.ended()
        self.assertEqual((code, GOES_ON in text), (0, True), text)
        self.have_ended()

    def test_no_terminal_for_the_second_question(self):
        self.up()
        self.own_only()
        self.box.health(self.cfg.agents_port, drained=[{"counts": {"mcpJobs": 1}}])
        (self.log.parent / f"{self.log.name}.rows").write_text(json.dumps({
            "ws:agent-team": {"Document": [["Held", "doc-9"]]}}))
        self.change(drain_wait_s=5)
        text = self.loses_its_terminal().until("exit 3")
        self.assertNotIn("[y/N]", text)
        self.assertIn("‹Held› (‹doc-9›)", self.asks_for("did not confirm", text))
        self.assertIn("stop --yes", text)
        self.assertIn("everything keeps running", text)
        self.keeps_running()

    def test_a_signal_during_the_wait_and_during_a_question(self):
        self.up()
        self.own_only()
        self.box.health(self.cfg.agents_port, drained=[{"counts": {"mcpJobs": 1}}])
        self.change(drain_wait_s=30)
        for name, words, signals, expected in (
                ("Ctrl-C while it waits", "The servers refuse new work now", "\x03", 130),
                ("Ctrl-C twice", "The servers refuse new work now", "\x03\x03", 130),
                ("SIGTERM", "The servers refuse new work now", signal.SIGTERM, 143),
                ("SIGHUP", "The servers refuse new work now", signal.SIGHUP, 129),
                ("SIGQUIT", "The servers refuse new work now", signal.SIGQUIT, 131),
                ("Ctrl-C at the question", SECOND, "\x03", 130)):
            with self.subTest(name):
                if words == SECOND:
                    self.change(drain_wait_s=5)
                t = self.box.terminal(STOP, env=self.env())
                t.until(words)
                self.assertTrue(until(self.drain.exists, 5))
                if isinstance(signals, str):
                    t.type(signals)
                else:
                    t.process.send_signal(signals)
                code, text = t.ended()
                self.assertEqual(code, expected, text)
                self.assertIn("everything keeps running", text)
                self.keeps_running()

    def test_it_cannot_be_suspended(self):
        t = self.second_question()
        ignored = re.search(r"SigIgn:\s*(\w+)", Path(f"/proc/{t.process.pid}/status").read_text())[1]
        for number in (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):  # no shell here: it would not stop anyway
            self.assertTrue(int(ignored, 16) >> (number - 1) & 1, number)
        t.process.send_signal(signal.SIGTSTP)
        t.type("n\n")
        self.assertEqual(t.ended(20)[0], 3)

    def test_the_terminal_goes_away(self):
        t = self.second_question()
        t.close()
        self.assertIn(t.process.wait(30), (3, 129))
        self.keeps_running()

    def test_a_leftover_file_goes_also_when_nothing_was_drained(self):
        self.up()
        self.list_sessions({})
        os.makedirs(self.cfg.state_dir, exist_ok=True)
        self.drain.touch()
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        self.assertIn("interrupted stop left behind", text)
        self.keeps_running()

    def test_after_a_killed_stop_the_next_start_removes_it(self):
        t = self.second_question()
        os.kill(t.process.pid, signal.SIGKILL)
        t.process.wait()
        self.assertTrue(self.drain.exists())
        _, result = self.box.status()
        self.assertTrue(result["drain"]["leftover"])
        _, result = self.box.start("--only", "agents-server")
        self.assertIn("leftover-drain", [n["kind"] for n in result["notes"]])
        self.assertFalse(self.drain.exists())

    def test_a_start_waits_for_it(self):
        t = self.second_question()
        start = self.box.dev_env("start", "--only", "agents-server", wait=False, env=self.env())
        self.assertIn("waiting for a stop", start.stderr.readline())
        self.assertTrue(self.drain.exists())  # the waiting start does not take it away
        t.type("n\n")
        t.ended()
        out, err = start.communicate(timeout=120)
        self.assertEqual(start.returncode, 0, out + err)


if __name__ == "__main__":
    unittest.main()
