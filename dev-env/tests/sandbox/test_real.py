"""`start` with this repository's real scripts, real containers and real user units.

Its own containers, volume, ports, home and state directory; the models are a closed local port.
Needs Docker, a user manager and the three Python environments of this checkout.
"""

import contextlib
import json
import os
import re
import sqlite3
import subprocess
import time
import unittest
import urllib.request
from pathlib import Path

from tests.support import HERE, Sandbox, until

import guard
from devenv import launch
from devenv.config import DATABASE, Config

REPO = os.environ.get("DEVENV_TEST_REPO") or str(HERE.parents[1])
IMAGE = launch.image(Config.live(REPO), DATABASE)
FIVE = ["database", "agents-server", "main-server", "ccg-database", "dashboard"]


def docker(*args, check=True, timeout=90):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check,
                          timeout=timeout).stdout.strip()


class RealSandbox(Sandbox):
    def __init__(self, **overrides):
        super().__init__(repo=REPO, ready_wait_s=100, stop_wait_s=15, **overrides)
        mcp = self.tmp / "mcp.json"  # the dashboard's cypher check reads our own database
        text = Path(REPO, ".mcp.json").read_text()
        mcp.write_text(text.replace('"6379"', f'"{self.cfg.db_port}"'))
        self.change(broker_script=str(self.tmp / "none/cpg/infra/ccg-broker.sh"),  # never the real one
                    broker_socket=str(self.tmp / "none/sock"))
        self.settings = {"dashboard": {"DASHBOARD_MCP_CONFIG": str(mcp)}}
        self.change(extra_env=self.settings)

    def run_database(self, name, *more, port=None):
        """A throwaway of our own that plays another project's database; its full id."""
        guard._name("container", name)
        publish = ["-p", f"127.0.0.1:{port}:6379"] if port else ["--network=none"]
        return docker("run", "-d", "--rm", "--pull=never", "--memory=512m", "--name", name,
                      "-e", "BROWSER=0", *publish, *more, IMAGE)

    def close(self):
        try:
            for unit in self.units():
                self.systemctl("stop", unit)
        finally:
            try:
                super().close()
            finally:
                self.remove_containers()

    def remove_containers(self):
        """Only what carries this run's unique prefix, containers by their full id."""
        def mine(kind, *form):
            names = docker(kind, "ls", *form).splitlines()
            return [n.split() for n in names if n.split()[-1].startswith(self.prefix)]
        for cid, name in mine("container", "-a", "--no-trunc", "--format", "{{.ID}} {{.Names}}"):
            docker("rm", "-f", cid, check=False)
        until(lambda: not mine("container", "-a", "--no-trunc", "--format", "{{.ID}} {{.Names}}"), 20)
        for (name,) in mine("volume", "--format", "{{.Name}}"):
            docker("volume", "rm", name)
        left = mine("container", "-a", "--format", "{{.ID}} {{.Names}}") + mine("volume", "--format", "{{.Name}}")
        assert not left, f"left behind: {left}"


def live_containers():
    """Id and start time of the live ones: no test may change them."""
    return docker("inspect", "-f", "{{.Id}} {{.State.StartedAt}}", "falkordb-dev", "ccg-falkordb", check=False)


class RealCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = live_containers()

    @classmethod
    def tearDownClass(cls):
        assert live_containers() == cls.live, "a live container changed during this suite"

    def setUp(self):
        self.box = RealSandbox()
        self.addCleanup(self.box.close)

    @property
    def cfg(self):
        return self.box.cfg

    def ready(self, result):
        return {n: result["services"][n]["ready"] for n in FIVE}

    def get(self, url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=10) as r:
            return r.status, r.read()


class FiveServices(RealCase):
    def test_they_come_up_answer_and_stay_the_same_ones(self):
        code, result = self.box.start()
        self.assertEqual(code, 0, json.dumps(result, indent=1))
        s = result["services"]
        self.assertEqual({n: s[n]["outcome"] for n in FIVE}, dict.fromkeys(FIVE, "launched now"))

        # each answers at the address that was reported
        db = s["database"]["address"].split(":")
        self.assertEqual(subprocess.run(["redis-cli", "-h", db[0], "-p", db[1], "PING"],
                                        capture_output=True, text=True).stdout.strip(), "PONG")
        ccg = s["ccg-database"]["address"].split(":")
        self.assertIn("NOAUTH", subprocess.run(["redis-cli", "-h", ccg[0], "-p", ccg[1], "PING"],
                                               capture_output=True, text=True).stdout)
        self.assertEqual(s["ccg-database"]["graphs"], {"graphmind-ai-lab": "empty"})
        for name in ("agents-server", "main-server"):
            status, body = self.get(s[name]["address"] + "health")
            self.assertEqual((status, json.loads(body)["draining"]), (200, False))
        for path in ("healthz", "", "static/app.js", "api/state"):
            self.assertEqual(self.get(s["dashboard"]["address"] + path)[0], 200, path)

        # each server in a control group of its own, its main process the one that listens
        groups = set()
        for name in ("agents-server", "main-server", "dashboard"):
            with open(f"/proc/{s[name]['pid']}/cgroup") as f:
                group = f.read().strip()
            self.assertTrue(group.endswith(f"/{self.box.prefix}{name}.service"), group)
            self.assertIn(f"MainPID={s[name]['pid']}\n",
                          self.box.systemctl("show", f"{self.box.prefix}{name}", "-pMainPID"))
            groups.add(group)
        self.assertEqual(len(groups), 3)
        for name in ("agents-server", "main-server"):
            with open(f"/proc/{s[name]['pid']}/cmdline") as f:
                argv = f.read().split("\0")
            self.assertEqual(argv[argv.index("--workers") + 1], "1")
            self.assertNotIn("--reload", argv)
            with open(f"/proc/{s[name]['pid']}/environ") as f:
                self.assertIn(f"FALKORCHAT_DRAIN_FILE={self.box.tmp}/state/drain", f.read().split("\0"))

        # status agrees, and measures the same processes
        code, now = self.box.status()
        self.assertEqual(code, 0, json.dumps(now, indent=1))
        self.assertEqual({n: (now["services"][n]["state"], now["services"][n]["pid"]) for n in FIVE},
                         {n: ("running", s[n]["pid"]) for n in FIVE})
        self.assertEqual(now["services"]["ccg-database"]["graphs"], {"graphmind-ai-lab": "empty"})
        self.assertEqual([(r["system"], r["state"]) for r in now["rebuilds"]], [("graphmind-ai-lab", "never")])
        self.assertNotIn("no-drain", [n["kind"] for n in now["notes"]])

        # a changed source file and two more starts at once: the same processes and containers
        source = os.path.join(REPO, "falkor-chat/server/falkorchat/app.py")
        os.utime(source)
        time.sleep(2)
        again = [self.box.dev_env("start", "--json", wait=False) for _ in range(2)]
        for p in again:
            out, err = p.communicate(timeout=100)
            self.assertEqual(p.returncode, 0, out + err)
            for entry in json.loads(out)["services"][:5]:
                name = entry["name"]
                self.assertEqual((entry["outcome"], entry["pid"], entry["container"]),
                                 ("already running", s[name]["pid"], s[name]["container"]))


class OneFails(RealCase):
    def check(self, name, expected, **wrong):
        self.box.change(**wrong)
        code, result = self.box.start()
        self.assertEqual(code, 1)
        dependents = {"agents-server", "main-server"} if name == "database" else set()
        self.assertEqual(self.ready(result), {n: n != name and n not in dependents for n in FIVE},
                         json.dumps(result, indent=1))
        failed = result["services"][name]
        self.assertRegex(failed["reason"] + "\n" + "\n".join(failed["logTail"]), expected)
        for d in dependents:
            self.assertIn("main database is not ready", result["services"][d]["reason"])
        return result

    def extra(self, name, **env):
        return {"extra_env": self.box.settings | {name: self.box.settings.get(name, {}) | env}}

    def test_the_database(self):
        self.check("database", r"exit status 1[\s\S]*/nonexistent/falkordb.env' not found",
                   **self.extra("database", FALKORDB_ENV_FILE="/nonexistent/falkordb.env"))
        self.assertEqual([u for u in self.box.units() if "server" in u], [])

    def test_the_agents_server(self):
        self.check("agents-server", r"exit status 1[\s\S]*FALKORCHAT_ENABLE_AGENT must be 1",
                   **self.extra("agents-server", FALKORCHAT_ENABLE_AGENT="0"))

    def test_the_main_server(self):
        self.check("main-server", r"exit status 1[\s\S]*/nonexistent/log.json does not exist",
                   **self.extra("main-server", UVICORN_LOG_CONFIG="/nonexistent/log.json"))

    def test_ccgs_database(self):
        self.check("ccg-database", r"exit status 1[\s\S]*docker run failed",
                   **self.extra("ccg-database", CCG_FALKORDB_IMAGE="devenv-test-no-such-image:0"))

    def test_the_dashboard(self):
        self.check("dashboard", r"exit status 2[\s\S]*refusing to start",
                   **self.extra("dashboard", DASHBOARD_CYCLE_S="never"))


class Ccg(RealCase):
    def test_status_does_not_make_new_passwords_and_start_does(self):
        code, result = self.box.start("--only", "ccg-database")
        self.assertEqual(code, 0, result)
        (keys,) = [p for p in (self.box.tmp / "ccg/keys").iterdir() if p.suffix == ".acl"]
        keys.unlink()

        def files():
            return sorted((str(p), p.stat().st_mtime_ns) for p in (self.box.tmp / "ccg").rglob("*"))
        before = files()
        _, now = self.box.status()
        ccg = now["services"]["ccg-database"]
        self.assertEqual((ccg["state"], ccg["ready"], ccg["graphs"]),
                         ("running", False, {"graphmind-ai-lab": "unknown"}))
        self.assertIn("store-auth", ccg["reason"])
        self.assertEqual(files(), before)
        self.assertEqual(self.box.start("--only", "ccg-database")[0], 0)
        self.assertTrue(keys.exists())

    def test_ccgs_own_parser_takes_the_rebuilds_command(self):
        """The refresh itself is never run by a test: half an hour and 2 GB."""
        from devenv import ccg
        os.mkdir(self.cfg.ccg_work_root, 0o700)  # ccg takes no other kind of folder
        (system,) = ccg.systems(self.cfg, self.box.environ())
        what = launch.ccg_rebuild(self.cfg, self.box.environ(), system.name, system.manifest, system.root, 1)
        self.assertEqual(what.argv[1:4], ("-I", "-m", "clients.cli.main"))
        out = subprocess.run(
            [what.argv[0], "-I", "-B", "-c", "import sys; from clients.cli import main as m; "
             "a = m._parser().parse_args(sys.argv[1:]); print(a.command, a.system, a.trigger, a.scope); "
             "print(m.Client(a.system, env=m._overrides_env(a)).system)", *what.argv[4:]],
            env=dict(what.env), cwd=what.cwd, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.split("\n")[:2],
                         ["refresh graphmind-ai-lab None None", "graphmind-ai-lab"], out.stderr)


class LookAlikes(RealCase):
    def monitored(self, cid):
        """MONITOR in the foreign database, running before the start is asked for."""
        log = open(self.box.tmp / "monitor.log", "w+")
        self.addCleanup(log.close)
        self.assertTrue(until(lambda: docker("exec", cid, "redis-cli", "PING", check=False) == "PONG", 60))
        self.box.spawn(["docker", "exec", cid, "redis-cli", "MONITOR"], stdout=log)

        def lines():
            log.seek(0)
            return log.read().splitlines()
        self.assertTrue(until(lambda: lines()[:1] == ["OK"], 20))
        return lines

    def test_a_foreign_database_on_the_port_gets_no_command_at_all(self):
        cid = self.box.run_database(f"{self.box.prefix}foreign", port=self.cfg.db_port)
        lines = self.monitored(cid)
        # The dashboard's own checks PING its database port, whoever is there. They are pointed at a
        # closed port, so that every command seen would be one of `start`.
        dead = str(self.box.dead_port)
        mcp = self.box.tmp / "mcp.json"
        mcp.write_text(mcp.read_text().replace(f'"{self.cfg.db_port}"', f'"{dead}"'))
        self.box.change(extra_env={"dashboard": self.box.settings["dashboard"] | {
            "DASHBOARD_FALKORDB_DEV_PORT": dead, "DASHBOARD_COORD_PORT": dead}})
        code, result = self.box.start()
        self.assertEqual(code, 1)
        self.assertEqual(self.ready(result), {
            "database": False, "agents-server": False, "main-server": False, "ccg-database": True,
            "dashboard": True})
        self.assertIn(f"{self.box.prefix}foreign", result["services"]["database"]["reason"])
        for name in ("database", "agents-server", "main-server"):
            self.assertEqual(self.box.start("--only", name)[0], 1)
        self.assertEqual(self.box.status()[1]["services"]["database"]["state"], "something else")
        self.assertEqual(lines(), ["OK"])
        # Control: one PING through the port is seen.
        subprocess.run(["redis-cli", "-p", str(self.cfg.db_port), "ECHO", "control"], capture_output=True)
        self.assertTrue(until(lambda: any('"control"' in ln for ln in lines()), 10))
        self.assertTrue(docker("inspect", "-f", "{{.State.Running}}", cid) == "true")

    def test_our_volume_in_another_container_and_our_name_on_another_volume(self):
        cid = self.box.run_database(f"{self.box.prefix}helper", "-v",
                                    f"{self.cfg.db_volume}:/var/lib/falkordb/data")
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 1)
        self.assertIn(self.cfg.db_volume, result["services"]["database"]["reason"])
        docker("rm", "-f", cid)
        cid = self.box.run_database(self.cfg.db_container, "-v",
                                    f"{self.box.prefix}other:/var/lib/falkordb/data", port=self.cfg.db_port)
        lines = self.monitored(cid)
        code, result = self.box.start("--only", "database")
        self.assertEqual(code, 1)
        self.assertIn("volume", result["services"]["database"]["reason"])
        self.assertEqual(lines(), ["OK"])

    def test_a_ccg_look_alike_gets_nothing(self):
        cid = self.box.run_database(self.cfg.ccg_container, port=self.cfg.ccg_port)
        lines = self.monitored(cid)
        code, result = self.box.start("--only", "ccg-database")
        self.assertEqual(code, 1)
        self.assertIn("label", result["services"]["ccg-database"]["reason"])
        self.assertEqual(self.box.status()[1]["services"]["ccg-database"]["state"], "something else")
        self.assertEqual(lines(), ["OK"])
        self.assertEqual(docker("inspect", "-f", "{{.State.Running}}", cid), "true")

    def test_a_dead_database_with_docker_out_of_reach_starts_nothing(self):
        stub = self.box.tmp / "docker"
        stub.write_text('#!/bin/sh\nDOCKER_HOST=unix:///nonexistent/docker.sock exec /usr/bin/docker "$@"\n')
        stub.chmod(0o755)
        self.box.change(docker=str(stub))
        code, result = self.box.start("--only", "main-server")
        self.assertEqual(code, 1)
        self.assertIn("main database is not ready", result["services"]["main-server"]["reason"])
        self.assertEqual(self.box.units(), [])


class DashboardUnit(RealCase):
    """The settings through the real systemd-run: a stub accepts everything."""

    def test_it_reads_the_shops_spending_record(self):
        """At its default place without any setting of ours, and elsewhere when the owner names the place
        in `Config.extra_env`."""
        schema = Path(REPO, "falkor-chat/server/falkorchat/spend_schema.sql").read_text()
        default = self.box.home / ".local/state/graphmind-ai-lab/spend.sqlite3"
        for path, step, extra in ((default, 10, {}), (self.box.tmp / "moved/spend.sqlite3", 25, {
                "DASHBOARD_SHOP_SPEND_DB": str(self.box.tmp / "moved/spend.sqlite3")})):
            with self.subTest(path.name, moved=bool(extra)):
                path.parent.mkdir(parents=True, exist_ok=True)
                with contextlib.closing(sqlite3.connect(path)) as db:
                    db.executescript(schema)
                    db.execute("INSERT INTO warnings (step, total, at) VALUES (?, ?, 1)", (step * 10**9, step * 10**9))
                    db.commit()
                self.box.change(extra_env={"dashboard": self.box.settings["dashboard"] | extra})
                code, result = self.box.start("--only", "dashboard")
                dash = result["services"]["dashboard"]
                self.assertEqual((code, dash["outcome"]), (0, "launched now"), dash)
                url, body = dash["address"] + "api/state", ""

                def told():
                    nonlocal body
                    body = self.get(url)[1]
                    return f"Shop spending passed US${step}," in str(body)
                self.assertTrue(until(told, 90), body)
                self.box.systemctl("stop", f"{self.box.prefix}dashboard")

    def test_it_runs_with_its_settings_and_not_with_either_refused_one(self):
        code, result = self.box.start("--only", "dashboard")
        dash = result["services"]["dashboard"]
        self.assertEqual((code, dash["ready"]), (0, True), dash)
        with open(f"/proc/{dash['pid']}/status") as f:
            status = f.read()
        self.assertRegex(status, r"NoNewPrivs:\s+1\n")
        self.assertRegex(status, r"Seccomp:\s+2\n")
        shown = self.box.systemctl("show", f"{self.box.prefix}dashboard", "-pMemoryMax", "-pTasksMax", "-pRestart",
                                   "-pKillMode", "-pStartLimitBurst", "-pRestrictSUIDSGID", "-pMemoryDenyWriteExecute")
        self.assertEqual(sorted(shown.split()), [
            "KillMode=control-group", "MemoryDenyWriteExecute=yes", f"MemoryMax={512 * 1024 ** 2}",
            "Restart=on-failure", "RestrictSUIDSGID=yes", "StartLimitBurst=5", "TasksMax=512"])
        self.box.systemctl("stop", f"{self.box.prefix}dashboard")

        env = self.box.environ()
        for n, refused in enumerate(("ProtectKernelModules=yes", "CapabilityBoundingSet=")):
            with self.subTest(refused):
                what = launch.server(self.cfg, "dashboard", env)
                unit = f"{self.box.prefix}refused{n}"
                argv = [a.replace(what.unit, unit) for a in launch.unit_command(self.cfg, what)]
                argv.insert(argv.index("/usr/bin/env"), f"--property={refused}")
                launch.open_log(what.log, "control")
                subprocess.run(argv, env=env, check=True, capture_output=True, timeout=30)
                status = until(lambda: re.search(
                    r"ExecMainStatus=([1-9]\d*)", self.box.systemctl("show", unit, "-pExecMainStatus")), 15)
                self.box.systemctl("stop", unit)
                self.assertEqual(status and status[1], "218", "it started: update plan 3.2")
                # The same settings hold for ExecStopPost=, so such an end leaves no record.
                self.assertFalse((self.box.tmp / f"state/{unit}.ends").exists())


if __name__ == "__main__":
    unittest.main()
