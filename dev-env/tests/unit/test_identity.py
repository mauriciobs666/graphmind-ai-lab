"""Which service is ours (plan 3.3): each sign alone decides, and the name or port never does."""

import copy
import os
import socket
import time
import unittest
from pathlib import Path

from tests.support import CLEAN, StubTree, containers, until, listening

from devenv import identity
from devenv.config import AGENTS, CCG, DASHBOARD, DATABASE, MAIN


class Containers(unittest.TestCase):
    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg
        self.db = containers()["falkordb-dev"]
        self.db["Name"] = f"/{self.cfg.db_container}"
        self.db["Mounts"][0]["Name"] = self.cfg.db_volume
        self.db["NetworkSettings"]["Ports"]["6379/tcp"][0]["HostPort"] = str(self.cfg.db_port)
        self.ccg = containers()["ccg-falkordb"]
        self.ccg["Name"] = f"/{self.cfg.ccg_container}"
        self.ccg["NetworkSettings"]["Ports"]["6379/tcp"][0]["HostPort"] = str(self.cfg.ccg_port)

    def find(self, service, *found):
        self.box.set_containers(list(found))
        return identity.find(self.cfg, service, self.box.environ())

    def test_the_main_database_with_all_its_signs_is_ours(self):
        got = self.find(DATABASE, self.db)
        self.assertEqual((got.kind, got.container.id), ("ours", self.db["Id"]))
        self.assertEqual(got.notes, ())

    def test_no_container_and_a_free_port_is_absent(self):
        self.assertEqual(self.find(DATABASE).kind, "absent")
        self.assertEqual(self.find(CCG).kind, "absent")

    def test_one_published_on_all_interfaces_is_ours_and_said(self):
        self.db["NetworkSettings"]["Ports"]["6379/tcp"] = [
            {"HostIp": "0.0.0.0", "HostPort": str(self.cfg.db_port)}]
        got = self.find(DATABASE, self.db)
        self.assertEqual(got.kind, "ours")
        self.assertIn("all interfaces", " ".join(got.notes))

    def test_our_name_with_another_volume_is_something_else(self):
        self.db["Mounts"][0]["Name"] = "devenv-test-other-volume"
        got = self.find(DATABASE, self.db)
        self.assertEqual(got.kind, "other")
        self.assertIn("volume", got.what)

    def test_our_volume_mounted_somewhere_else_is_something_else(self):
        self.db["Mounts"][0]["Destination"] = "/backup"
        self.assertEqual(self.find(DATABASE, self.db).kind, "other")

    def test_our_name_and_volume_without_the_port_is_something_else(self):
        for bindings in (None, [{"HostIp": "127.0.0.1", "HostPort": "1"}],
                         [{"HostIp": "172.17.0.1", "HostPort": str(self.cfg.db_port)}]):
            with self.subTest(bindings):
                self.db["NetworkSettings"]["Ports"]["6379/tcp"] = bindings
                self.assertEqual(self.find(DATABASE, self.db).kind, "other")

    def test_a_similar_name_is_something_else(self):
        self.db["Name"] += "-2"
        got = self.find(DATABASE, self.db)
        self.assertEqual(got.kind, "other")
        self.assertIn(self.cfg.db_container + "-2", got.what)

    def test_another_container_on_our_volume_blocks_a_start_even_with_a_free_port(self):
        self.db["Name"] = "/someone"
        self.db["NetworkSettings"]["Ports"] = {}
        got = self.find(DATABASE, self.db)
        self.assertEqual(got.kind, "other")
        self.assertIn(self.cfg.db_volume, got.what)
        self.db["State"] |= {"Status": "exited", "Running": False}
        self.assertEqual(self.find(DATABASE, self.db).kind, "absent")

    def test_a_second_container_on_the_volume_beside_ours_is_said(self):
        second = copy.deepcopy(self.db) | {"Name": "/someone", "Id": "b" * 64}
        second["NetworkSettings"] = {"Ports": {}}
        got = self.find(DATABASE, self.db, second)
        self.assertEqual(got.kind, "ours")
        self.assertIn("someone", " ".join(got.notes))

    def test_the_tank_stack_is_named_and_is_something_else(self):
        self.db["Config"]["Labels"] = {"com.docker.compose.project": "falkor-chat"}
        for name in ("falkor-chat-falkordb-1", self.cfg.db_container):
            with self.subTest(name):
                self.db["Name"] = "/" + name
                got = self.find(DATABASE, self.db)
                self.assertEqual(got.kind, "other")
                self.assertIn("tank", got.what)

    def test_an_ended_container_of_ours_blocks_no_start(self):
        """Its log says how the database ended; the start script then replaces it."""
        self.db["State"] |= {"Status": "exited", "Running": False}
        got = self.find(DATABASE, self.db)
        self.assertEqual((got.kind, got.container, got.ended.id), ("absent", None, self.db["Id"]))

    def test_ccg_needs_its_label_and_no_throwaway_label(self):
        self.assertEqual(self.find(CCG, self.ccg).kind, "ours")
        for labels in ({}, {"ccg-falkordb": "0"},
                       {"ccg-falkordb": "1", "ccg-falkordb.throwaway": "1"}):
            with self.subTest(labels):
                self.ccg["Config"]["Labels"] = labels
                self.assertEqual(self.find(CCG, self.ccg).kind, "other")

    def test_ccg_needs_its_name(self):
        self.ccg["Name"] += "-tw"
        self.assertEqual(self.find(CCG, self.ccg).kind, "other")

    def test_ccg_on_another_port_is_not_the_one_we_send_a_password_to(self):
        self.ccg["NetworkSettings"]["Ports"]["6379/tcp"][0]["HostPort"] = "1"
        self.assertEqual(self.find(CCG, self.ccg).kind, "other")

    def test_a_stopped_ccg_container_of_ours_is_absent_its_script_replaces_it(self):
        self.ccg["State"] |= {"Status": "exited", "Running": False}
        self.assertEqual(self.find(CCG, self.ccg).kind, "absent")
        self.ccg["Config"]["Labels"] = {}
        self.assertEqual(self.find(CCG, self.ccg).kind, "other")

    def test_a_process_on_the_port_is_something_else_and_named(self):
        self.box.fake_database(self.cfg.db_port)
        got = self.find(DATABASE)
        self.assertEqual(got.kind, "other")
        self.assertIn("python3", got.what)

    def test_docker_out_of_reach_is_unknown_never_absent(self):
        (self.box.tree / "bin/docker.down").touch()
        for service in (DATABASE, CCG):
            got = self.find(service)
            self.assertEqual(got.kind, "unknown")
            self.assertIn("Docker", got.what)


    def planted(self, name, *lines):
        (self.box.tree / f"bin/docker.{name}").write_text("\n".join(lines))

    def test_each_docker_call_that_fails_alone_makes_the_answer_unknown(self):
        """`docker inspect` prints [] and exits 1 without a daemon, which is not "no containers"."""
        self.db["Name"] = "/someone"  # on our volume: "absent" would start a second database on it
        for call in ("ps", "inspect"):
            with self.subTest(call):
                self.planted("fail", call)
                for service in (DATABASE, CCG):
                    got = self.find(service, self.db, self.ccg)
                    self.assertEqual(got.kind, "unknown", got)
                    self.assertIn("Docker does not answer", got.what)

    def test_a_container_that_is_listed_and_not_described_makes_the_answer_unknown(self):
        self.planted("omit", self.db["Id"])
        got = self.find(DATABASE, self.db, self.ccg)
        self.assertEqual(got.kind, "unknown", got)

    def test_one_that_ends_between_the_two_calls_is_no_trouble(self):
        self.planted("ends", self.db["Id"])
        self.assertEqual(self.find(DATABASE, self.db, self.ccg).kind, "absent")
        self.assertEqual(self.find(CCG, self.db, self.ccg).kind, "ours")

    def test_a_docker_that_hangs_is_unknown_at_the_limit(self):
        self.box.change(command_limit_s=0.5)
        self.cfg = self.box.cfg
        self.planted("hang")
        began = time.monotonic()
        self.assertEqual(self.find(DATABASE).kind, "unknown")
        self.assertLess(time.monotonic() - began, 20)

    def test_a_port_range_and_a_container_that_cannot_be_read(self):
        """Only what could be ours makes the answer unknown."""
        def unread(c):
            del c["NetworkSettings"]
            return c
        ranged = copy.deepcopy(self.ccg) | {"Name": "/ranged", "Id": "a" * 64}
        ranged["HostConfig"]["PortBindings"] = {"80/tcp": [{"HostIp": "", "HostPort": "31990-31995"}]}
        ranged["NetworkSettings"]["Ports"] = {}
        foreign = unread(copy.deepcopy(self.ccg) | {"Name": "/foreign", "Id": "c" * 64, "Config": {}})
        got = self.find(DATABASE, ranged, foreign, self.db)
        self.assertEqual(got.kind, "ours", got)
        self.assertEqual([c.name for c in identity.containers(self.cfg, self.box.environ()) if c.unreadable],
                         ["foreign"])
        on_volume = unread(copy.deepcopy(self.db) | {"Name": "/someone", "Id": "d" * 64})
        nameless = {"Id": "e" * 64}
        for ours in (unread(copy.deepcopy(self.db)), unread(copy.deepcopy(self.ccg)), on_volume, nameless):
            with self.subTest(ours.get("Name")):
                self.assertEqual(self.find(CCG, ours, ranged).kind, "unknown")

    def test_a_paused_ccg_is_still_there(self):
        self.ccg["State"] |= {"Status": "paused"}
        got = self.find(CCG, self.ccg)
        self.assertEqual(got.kind, "other")
        self.assertIn("is paused", got.what)
        self.assertTrue(identity.left_running(self.cfg, got))

    def created(self):
        self.db["State"] |= {"Status": "created", "Running": False}
        self.db["NetworkSettings"]["Ports"] = {}  # as Docker shows one that never ran
        self.db["HostConfig"]["PortBindings"] = {
            "6379/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.cfg.db_port)}]}

    def test_one_of_ours_that_never_ran_is_a_leftover(self):
        self.created()
        got = self.find(DATABASE, self.db)
        self.assertEqual((got.kind, got.container.id), ("leftover", self.db["Id"]))

    def test_one_that_never_ran_and_lacks_a_sign_is_something_else(self):
        def port():
            self.db["HostConfig"]["PortBindings"]["6379/tcp"][0]["HostPort"] = "1"

        def volume():
            self.db["Mounts"][0]["Name"] = "devenv-test-other"

        def place():
            self.db["Mounts"][0]["Destination"] = "/backup"

        def tank():
            self.db["Config"]["Labels"]["com.docker.compose.project"] = "falkor-chat"

        whole = copy.deepcopy(self.db)
        for change in (port, volume, place, tank):
            with self.subTest(change.__name__):
                self.db = copy.deepcopy(whole)
                self.created()
                change()
                self.assertEqual(self.find(DATABASE, self.db).kind, "other")

    def test_a_docker_that_is_not_on_this_machine_is_refused_by_name(self):
        env = self.box.environ()
        self.assertIsNone(identity.docker_refusal(self.cfg, env))
        self.assertEqual(env["DEVENV_DOCKER_HOST"], "unix:///var/run/docker.sock")
        for endpoint in ("ssh://prod.example", "tcp://127.0.0.1:2375", "npipe:////./pipe/docker"):
            self.planted("endpoint", endpoint)
            self.assertIn(endpoint, identity.docker_refusal(self.cfg, env))
            self.assertNotIn("DEVENV_DOCKER_HOST", env)

    def test_a_docker_that_does_not_say_where_it_is_is_refused_and_a_missing_one_is_not(self):
        env = self.box.environ()
        self.planted("fail", "context")
        self.assertIn("planted failure", identity.docker_refusal(self.cfg, env))
        self.box.change(docker=str(self.box.tmp / "no-docker"))
        self.assertIsNone(identity.docker_refusal(self.box.cfg, env))  # it can act nowhere


class ByHand(unittest.TestCase):
    """Services that somebody started by hand and that do not listen yet (plan 3.3)."""

    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg

    def script(self, name, cwd="/", shell="bash", **env):
        """The start script by hand, before it executes its server."""
        path = self.box.tree / name
        self.box.behave(path.name, "sleep 60")
        words = [shell] if shell else []
        p = self.box.spawn([*words, path if cwd == "/" else f"./{path.name}"], cwd=cwd, env=CLEAN | env)
        self.addCleanup(lambda: None)
        self.assertTrue(until(lambda: path.name in self.box.launches()))
        return p

    def pid(self, service):
        found = identity.coming_up_by_hand(self.cfg, service)
        return found and found.pid

    def stop(self, p):
        os.killpg(p.pid, 9)
        p.wait()

    def test_the_start_scripts(self):
        scripts = "falkor-chat/scripts"
        for service, name, env in (
                (MAIN, f"{scripts}/start_server.sh", {"UVICORN_ARGS": f"--reload --port {self.cfg.main_port}"}),
                (AGENTS, f"{scripts}/start_agent_team.sh", {"AGENT_TEAM_PORT": str(self.cfg.agents_port)}),
                (DASHBOARD, "dashboard/run.sh", {"DASHBOARD_PORT": str(self.cfg.dashboard_port)})):
            with self.subTest(name):
                self.assertIsNone(self.pid(service))
                p = self.script(name, **env)
                self.assertEqual(self.pid(service), p.pid)
                self.assertEqual([self.pid(s) for s in (MAIN, AGENTS, DASHBOARD) if s != service], [None] * 2)
                self.stop(p)
                p = self.script(name, cwd=(self.box.tree / name).parent, **env)  # ./start_server.sh
                self.assertEqual(self.pid(service), p.pid)
                self.stop(p)

    def test_a_script_for_another_port_or_workspace_or_a_demo_is_no_reason_to_wait(self):
        name, port = "falkor-chat/scripts/start_server.sh", {"UVICORN_ARGS": f"--port {self.cfg.main_port}"}
        for env in ({}, {"UVICORN_ARGS": "--port 1"}, port | {"FALKORCHAT_WS_ID": "other"},
                    port | {"FALKORCHAT_STOREFRONT_ENABLED": "1"}):
            with self.subTest(env):
                p = self.script(name, **env)
                self.assertIsNone(self.pid(MAIN))
                self.stop(p)

    def test_the_same_script_of_another_checkout_is_not_ours(self):
        other = StubTree()
        self.addCleanup(other.close)
        other.behave("start_server.sh", "sleep 60")
        other.spawn(["bash", other.tree / "falkor-chat/scripts/start_server.sh"],
                    env=CLEAN | {"UVICORN_ARGS": f"--port {self.cfg.main_port}"})
        self.assertTrue(until(other.launches))
        self.assertIsNone(self.pid(MAIN))

    def server(self, service, port, **env):
        """The server's own process, before it listens."""
        venv = self.box.tree / "falkor-chat/server/.venv/bin"
        slow = venv / "uvicorn"
        slow.write_text("import time\ntime.sleep(60)\n")
        p = self.box.spawn([venv / "python3", slow, "falkorchat.app:app", "--port", port], env=CLEAN | env)
        time.sleep(0.5)
        return p

    def test_a_server_process_that_does_not_listen_yet(self):
        p = self.server(MAIN, self.cfg.main_port, FALKORCHAT_WS_ID="acme")
        self.assertEqual((self.pid(MAIN), self.pid(AGENTS)), (p.pid, None))
        self.stop(p)
        for port, workspace in ((1, "acme"), (self.cfg.main_port, "other")):
            p = self.server(MAIN, port, FALKORCHAT_WS_ID=workspace)
            self.assertIsNone(self.pid(MAIN))
            self.stop(p)

    def test_one_in_a_unit_of_ours_was_not_started_by_hand(self):
        self.box.behave("start_server.sh", "sleep 60")
        script = self.box.tree / "falkor-chat/scripts/start_server.sh"
        self.box.spawn(["/usr/bin/systemd-run", "--user", "--collect", "--quiet",
                        f"--unit={self.box.prefix}main-server", "/usr/bin/env", "-i", *map("=".join, CLEAN.items()),
                        f"UVICORN_ARGS=--port {self.cfg.main_port}", script],
                       env=self.box.environ())
        self.assertTrue(until(self.box.launches))
        self.assertIsNone(self.pid(MAIN))


class Processes(unittest.TestCase):
    """Real listeners, looked up through the kernel's tables."""

    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        self.cfg = self.box.cfg

    def find(self, service):
        return identity.find(self.cfg, service, self.box.environ())

    def test_our_server_is_ours_and_its_process_is_given(self):
        p = self.box.server(self.cfg.main_port, "acme")
        got = self.find(MAIN)
        self.assertEqual((got.kind, got.process.pid), ("ours", p.pid))

    def test_a_listener_on_all_addresses_and_one_on_a_mapped_address_are_seen(self):
        for family, address, bind in ((socket.AF_INET, "0.0.0.0", "127.0.0.1"),
                                      (socket.AF_INET, "127.0.0.1", "0.0.0.0"),
                                      (socket.AF_INET, "127.0.0.2", "0.0.0.0"),
                                      (socket.AF_INET6, "::ffff:127.0.0.1", "127.0.0.1")):
            with self.subTest(address, bind=bind), socket.socket(family) as s:
                s.bind((address, 0))
                s.listen()
                found = identity.listeners(s.getsockname()[1], bind)
                self.assertEqual([ln.pids for ln in found], [(os.getpid(),)])

    def test_the_dashboards_port_is_looked_at_on_the_address_it_binds(self):
        self.box.change(dashboard_bind="0.0.0.0")
        with socket.socket() as s:
            s.bind(("127.0.0.2", self.cfg.dashboard_port))
            s.listen()
            self.assertEqual(self.find(DASHBOARD).kind, "absent")  # its bind is 127.0.0.1
            self.cfg = self.box.cfg
            self.assertEqual(self.find(DASHBOARD).kind, "other")

    def test_another_workspace_is_ours_not_managed(self):
        self.box.server(self.cfg.main_port, "demo")
        got = self.find(MAIN)
        self.assertEqual(got.kind, "unmanaged")
        self.assertIn("demo", got.what)

    def test_the_agents_server_and_the_main_server_are_told_apart(self):
        self.box.server(self.cfg.agents_port, "acme")
        self.assertEqual(self.find(AGENTS).kind, "unmanaged")

    def test_a_storefront_demo_is_not_managed(self):
        self.box.server(self.cfg.main_port, "acme", FALKORCHAT_STOREFRONT_ENABLED="1")
        got = self.find(MAIN)
        self.assertEqual(got.kind, "unmanaged")
        self.assertIn("storefront", got.what)

    def test_the_same_command_line_from_another_path_is_something_else(self):
        other = self.box.tmp / "other/falkor-chat/server/.venv"
        (other / "bin").mkdir(parents=True)
        (other / "bin/python3").symlink_to("/usr/bin/python3")
        (other / "bin/uvicorn").write_bytes(
            (self.box.tree / "falkor-chat/server/.venv/bin/uvicorn").read_bytes())
        self.box.server(self.cfg.main_port, "acme", venv=other)
        self.assertEqual(self.find(MAIN).kind, "other")

    def test_our_paths_as_arguments_of_another_program_are_something_else(self):
        venv = self.cfg.server_venv
        self.box.spawn(["/usr/bin/python3", self.box.tree / "falkor-chat/server/.venv/bin/uvicorn",
                        "falkorchat.app:app", "--port", self.cfg.main_port, f"{venv}/bin/python3"],
                       env=CLEAN | {"FALKORCHAT_WS_ID": "acme"})
        self.assertTrue(until(lambda: listening(self.cfg.main_port)))
        self.assertEqual(self.find(MAIN).kind, "other")

    def test_another_app_of_our_venv_is_something_else(self):
        self.box.spawn([self.cfg.server_venv / "bin/python3", "-m", "http.server", "--bind",
                        "127.0.0.1", self.cfg.main_port],
                       env=CLEAN | {"FALKORCHAT_WS_ID": "acme"}, cwd=self.box.tmp)
        self.assertTrue(until(lambda: listening(self.cfg.main_port)))
        self.assertEqual(self.find(MAIN).kind, "other")

    def test_a_path_through_a_link_is_still_ours(self):
        link = self.box.tmp / "link"
        link.symlink_to(self.box.tree)
        self.box.server(self.cfg.main_port, "acme", venv=link / "falkor-chat/server/.venv")
        self.assertEqual(self.find(MAIN).kind, "ours")

    def test_with_a_reload_child_the_parent_is_the_one(self):
        """Parent and child both hold the listening socket, as under `uvicorn --reload`."""
        fork = self.box.tree / "falkor-chat/server/.venv/bin/uvicorn"
        fork.write_text("import os, socket, sys, time\n"
                        "s = socket.socket(); s.bind(('127.0.0.1', int(sys.argv[-1]))); s.listen()\n"
                        "s.set_inheritable(True)\n"
                        "os.posix_spawn('/usr/bin/python3', ['python3', '-c', "
                        "'import time; time.sleep(60)'], os.environ)\n"
                        "time.sleep(60)\n")
        p = self.box.server(self.cfg.main_port, "acme")
        until(lambda: len(identity.listeners(self.cfg.main_port)[0].pids) == 2)
        got = self.find(MAIN)
        self.assertEqual((got.kind, got.process.pid), ("ours", p.pid))

    def test_a_listener_that_cannot_be_looked_into_is_something_else(self):
        """cupsd and the like: another user's process, whose files are not readable."""
        table = Path("/proc/net/tcp").read_text().splitlines()[1:]
        ports = [int(row.split()[1].split(":")[1], 16) for row in table
                 if row.split()[3] == "0A" and row.split()[1][:8] in ("0100007F", "00000000")
                 and row.split()[7] != str(os.getuid())]
        if not ports:
            self.skipTest("no listener of another user on this machine")
        got = identity.port_holder(ports[0])
        self.assertIn("another user", got)

    def test_a_listener_on_another_address_does_not_hold_ours(self):
        self.box.spawn(["/usr/bin/python3", "-m", "http.server", "--bind", "::1",
                        self.cfg.main_port], cwd=self.box.tmp)
        self.assertTrue(until(lambda: listening(self.cfg.main_port)))
        self.assertEqual(self.find(MAIN).kind, "absent")

    def test_the_dashboard(self):
        venv, port = self.cfg.dashboard_venv, self.cfg.dashboard_port
        env = CLEAN | {"DASHBOARD_PORT": str(port), "DASHBOARD_BIND": "127.0.0.1"}
        self.assertEqual(self.find(DASHBOARD).kind, "absent")
        p = self.box.spawn([venv / "bin/python", "-m", "dashboard"], env=env,
                           cwd=self.box.tree / "dashboard")
        self.assertTrue(until(lambda: listening(port)))
        got = self.find(DASHBOARD)
        self.assertEqual((got.kind, got.process.pid), ("ours", p.pid))


class Signs(unittest.TestCase):
    """One sign wrong at a time, on the plain facts of a process."""

    def setUp(self):
        self.box = StubTree()
        self.addCleanup(self.box.close)
        venv = f"{self.box.tree}/falkor-chat/server/.venv"
        self.server = dict(pid=1, uid=os.getuid(), cwd="/", argv=(
            f"{venv}/bin/python3", f"{venv}/bin/uvicorn", "falkorchat.app:app", "--port", "1"),
            environ={"FALKORCHAT_WS_ID": "acme"})
        dash = f"{self.box.tree}/dashboard/.venv/bin/python"
        self.dash = dict(pid=1, uid=os.getuid(), cwd="/", argv=(dash, "-I", "-m", "dashboard"),
                         environ={})

    def kind(self, service, facts, **wrong):
        return identity.classify(self.box.cfg, service, identity.Process(**(facts | wrong)))[0]

    def test_all_signs(self):
        self.assertEqual(self.kind(MAIN, self.server), "ours")
        self.assertEqual(self.kind(DASHBOARD, self.dash), "ours")

    def test_another_user(self):
        for service, facts in ((MAIN, self.server), (DASHBOARD, self.dash)):
            self.assertEqual(self.kind(service, facts, uid=os.getuid() + 1), "other")

    def test_no_workspace_in_the_environment(self):
        self.assertEqual(self.kind(MAIN, self.server, environ={}), "unmanaged")

    def test_the_storefront_variable_counts_whatever_its_value(self):
        env = {"FALKORCHAT_WS_ID": "acme", "FALKORCHAT_STOREFRONT_ENABLED": "0"}
        self.assertEqual(self.kind(MAIN, self.server, environ=env), "unmanaged")

    def test_the_dashboard_module_and_venv(self):
        argv = self.dash["argv"]
        self.assertEqual(self.kind(DASHBOARD, self.dash, argv=(argv[0], "-I", "-m", "other")), "other")
        self.assertEqual(self.kind(DASHBOARD, self.dash, argv=(argv[0], "dashboard")), "other")
        self.assertEqual(self.kind(DASHBOARD, self.dash, argv=(
            "/elsewhere/dashboard/.venv/bin/python", *argv[1:])), "other")

    def test_the_servers_argv_is_compared_word_by_word(self):
        argv = self.server["argv"]
        self.assertEqual(self.kind(MAIN, self.server, argv=(argv[0], "-m", "uvicorn", argv[2])), "ours")
        self.assertEqual(self.kind(MAIN, self.server, argv=(argv[0], argv[1], "falkorchat.app:app2")),
                         "other")


if __name__ == "__main__":
    unittest.main()
