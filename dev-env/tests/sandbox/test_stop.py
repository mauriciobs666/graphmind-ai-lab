"""`stop` against real servers, containers and networks, up to the point where it would stop something.

Containers of open agent sessions run on this machine and are listed too, so whether it asks at all is
not decided here; the lines about this test's own programs are."""

import json
import socket
import threading
import unittest
import urllib.request

from tests.sandbox.test_real import IMAGE, RealCase, docker
from tests.support import until

import guard

LOOK_ALIKES = "(cypher MCP server)"


class Stop(RealCase):
    def setUp(self):
        super().setUp()
        self.box.claude("echo '[]'")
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
        """What it asks about, without the sessions' own containers."""
        return [ln for ln in text.splitlines() if ln.startswith("  ! ") and LOOK_ALIKES not in ln]

    def test_who_is_connected_and_a_drain_of_real_servers(self):
        code, result = self.box.start()
        self.assertEqual(code, 0, json.dumps(result, indent=1))
        services = result["services"]
        dashboards = f"http://127.0.0.1:{self.cfg.dashboard_port}/api/state"
        self.assertEqual(self.get(dashboards)[0], 200)

        # The five services themselves are nobody's reason to ask; a few looks, because the
        # dashboard's checks and the servers' sweeps connect and go.
        for _ in range(3):
            code, text = self.stop()
            self.assertIn(code, (1, 3), text)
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
            self.assertIn(f"container {name}\n", reasons)
        self.assertIn(f"container {direct} of the Compose project shop\n", reasons)
        self.assertRegex(reasons, f"another Docker network .*{away}")
        for p in programs:
            self.assertIn(f"redis-cli (process {p.pid}, in ", reasons)
        self.assertEqual(len(reasons.splitlines()), 7, reasons)

        # The drain: real servers confirm it, the file goes, and nothing has been stopped.
        code, text = self.stop("--yes")
        self.assertEqual(code, 1, text)
        self.assertIn("The servers refuse new work now", text)
        self.assertNotIn("did not confirm", text)
        self.assertIn("not built yet", text)
        self.assertIn("everything keeps running", text)
        self.assertFalse(self.cfg.drain_file.exists())
        code, now = self.box.status()
        self.assertEqual(code, 0, json.dumps(now, indent=1))
        for name in ("agents-server", "main-server", "dashboard", "database", "ccg-database"):
            self.assertEqual((now["services"][name]["pid"], now["services"][name]["container"]),
                             (services[name]["pid"], services[name]["container"]))

        self.held_document()

    def held_document(self):
        """AC-2: a document still being processed when the wait ends."""
        model = socket.create_server(("127.0.0.1", self.box.dead_port))  # connects, never answers
        self.addCleanup(model.close)
        base = f"http://127.0.0.1:{self.cfg.agents_port}"

        def post():
            request = urllib.request.Request(f"{base}/documents", json.dumps(
                {"text": "held by a silent model", "title": "Held one"}).encode(), {"Content-Type": "application/json"})
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=120).read()
        threading.Thread(target=post, daemon=True).start()

        def counted():
            return json.loads(self.get(f"{base}/health")[1])["inFlight"]["requests"]
        self.assertTrue(until(lambda: counted() == 1, 30))
        self.box.change(drain_wait_s=4)
        code, text = self.stop()
        self.assertEqual(code, 3, text)
        (line,) = [ln for ln in text.splitlines() if "Held one" in ln]
        self.assertRegex(line, r"^  ! Agents' server: 1 request; documents being processed: Held one \(")
        if counted() == 1:  # its model may have been given up on by now
            code, text = self.stop("--yes")
            self.assertRegex(text, r"  ! Agents' server: it did not confirm .*still unfinished: 1 request; .*Held one")
        else:
            self.fail("the work was not held long enough to be seen in the drain")
        self.assertFalse(self.cfg.drain_file.exists())
        self.assertEqual(json.loads(self.get(f"{base}/health")[1])["draining"], False)


if __name__ == "__main__":
    unittest.main()
