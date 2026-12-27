"""`stop` against real servers, containers and networks.

Containers of open agent sessions run on this machine and are listed too; what is checked are the lines
about this test's own programs."""

import contextlib
import json
import re
import socket
import threading
import unittest
import urllib.request

from tests.sandbox.test_real import IMAGE, RealCase, docker
from tests.support import sandbox_processes, until

import guard

ELSEWHERE = "/p/another-session"  # listed, so that every `stop` without --yes asks, and stops nothing
LOOK_ALIKES = "(cypher MCP server)"


class Stop(RealCase):
    def setUp(self):
        super().setUp()
        self.box.claude(f"""echo '[{{"cwd": "{ELSEWHERE}", "kind": "interactive", "startedAt": 1,
                                     "status": "idle"}}]'""")
        self.addCleanup(self.remove_networks)

    def remove_networks(self):
        self.box.remove_containers()
        for name in docker("network", "ls", "--format", "{{.Name}}").split():
            if name.startswith(self.box.prefix):
                docker("network", "rm", name)

    def stop(self, *args):
        done = self.box.dev_env("stop", *args)
        return done.returncode, done.stdout + done.stderr

    def subscriber(self, name, host, port, *more):
        """A container that stays connected to our throwaway database."""
        guard._port("port", self.cfg.db_port)
        full = f"{self.box.prefix}{name}"
        docker("run", "-d", "--rm", "--pull=never", "--memory=64m", "--name", full, *more, "--entrypoint",
               "redis-cli", IMAGE, "-h", host, "-p", str(port), "SUBSCRIBE", "x")
        return full

    def reasons(self, text):
        """What else it asks about, without the sessions' own containers, and without the servers that
        another test run has started from this same checkout at this moment."""
        ours = sandbox_processes(self.box.tmp)

        def foreign(ln):
            server = re.search(r"of this repository, process (\d+)", ln)
            return server and int(server[1]) not in ours
        return [ln for ln in text.splitlines()
                if ln.startswith("  ! ") and LOOK_ALIKES not in ln and ELSEWHERE not in ln and not foreign(ln)]

    def test_who_is_connected_and_a_stop_of_all_real_services(self):
        code, result = self.box.start()
        self.assertEqual(code, 0, json.dumps(result, indent=1))
        dashboards = f"http://127.0.0.1:{self.cfg.dashboard_port}/api/state"
        self.assertEqual(self.get(dashboards)[0], 200)

        # The five services themselves are nobody's reason to ask; a few looks, because the
        # dashboard's checks and the servers' sweeps connect and go.
        for _ in range(3):
            code, text = self.stop()
            self.assertEqual(code, 3, text)
            self.assertEqual(self.reasons(text), [], text)

        info = json.loads(docker("inspect", self.cfg.db_container))[0]["NetworkSettings"]["Networks"]["bridge"]
        inside, gateway, port = info["IPAddress"], info["Gateway"], self.cfg.db_port
        docker("network", "create", f"{self.box.prefix}net")
        published = self.subscriber("published", gateway, port)
        direct = self.subscriber("direct", inside, 6379, "--label", "com.docker.compose.project=shop")
        host = self.subscriber("host", "127.0.0.1", port, "--network=host")
        away = self.subscriber("away", gateway, port, f"--network={self.box.prefix}net")
        programs = [self.box.spawn(["redis-cli", "-h", h, "-p", str(p), "SUBSCRIBE", "x"])
                    for h, p in (("127.0.0.1", port), (gateway, port), (inside, 6379))]
        listed = lambda: docker("exec", self.cfg.db_container, "redis-cli", "CLIENT", "LIST").count("cmd=subscribe")  # noqa: E731
        self.assertTrue(until(lambda: listed() == 7, 30), listed())
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        reasons = "\n".join(self.reasons(text)) + "\n"
        for name in (published, host):
            self.assertIn(f"container ‹{name}›\n", reasons)
        self.assertIn(f"container ‹{direct}› of the Compose project ‹shop›\n", reasons)
        self.assertRegex(reasons, f"another Docker network .*{away}")
        for p in programs:
            self.assertIn(f"‹redis-cli› (process {p.pid}, in ", reasons)
        self.assertEqual(len(reasons.splitlines()), 7, reasons)

        for name in ("published", "direct", "host", "away"):
            docker("rm", "-f", f"{self.box.prefix}{name}")
        for p in programs:
            p.kill()
        self.held_document()

    def held_document(self):
        """AC-2: a document still being processed when the wait ends. Then a yes: what was cut off is named,
        and what had been written is there after the next start."""
        model = socket.create_server(("127.0.0.1", self.box.dead_port))  # connects, never answers
        self.addCleanup(model.close)
        base = f"http://127.0.0.1:{self.cfg.agents_port}"

        def post():
            request = urllib.request.Request(f"{base}/documents", json.dumps(
                {"text": "held by a silent model", "title": "Held one"}).encode(), {"Content-Type": "application/json"})
            with contextlib.suppress(OSError):  # the stop ends it
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=120).read()
        threading.Thread(target=post, daemon=True).start()

        def health():
            return json.loads(self.get(f"{base}/health")[1])
        self.assertTrue(until(lambda: health()["inFlight"]["requests"] == 1, 30))
        self.box.change(drain_wait_s=4)
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        (line,) = [ln for ln in text.splitlines() if "Held one" in ln]
        self.assertRegex(line, r"^  ! Agents' server: 1 request; documents being processed: ‹Held one› \(‹")
        self.assertFalse(self.cfg.drain_file.exists())
        self.assertEqual((health()["draining"], health()["inFlight"]["requests"]), (False, 1))

        code, text = self.stop("--yes")
        self.assertEqual(code, 0, text)
        self.assertIn("The servers refuse new work now", text)
        self.assertRegex(text, r"  ! Agents' server: it did not confirm .*still unfinished: 1 request; .*Held one")
        self.assertIn("\n  Agents' server: what it had not finished was cut off (still unfinished: 1 request", text)
        self.assertIn("\n  Main database: stopped; every write that it had confirmed is saved\n", text)
        self.assertEqual(self.box.units(), [])
        self.assertFalse(self.cfg.drain_file.exists())
        left = docker("ps", "-a", "--filter", f"name={self.box.prefix}", "--format", "{{.Names}} {{.State}}")
        self.assertEqual(left, f"{self.cfg.db_container} exited")  # it proves its last save until the next start
        model.close()
        code, result = self.box.start()
        self.assertEqual(code, 0, json.dumps(result, indent=1))
        self.assertIn("Held one", self.get(f"{base}/documents")[1].decode())


if __name__ == "__main__":
    unittest.main()
