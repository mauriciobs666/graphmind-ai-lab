"""Which service is ours (plan 3.3): each sign alone decides, and the name or port never does."""

import copy
import os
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

    def test_a_stopped_container_of_our_name_is_named_not_launched_over(self):
        self.db["State"] |= {"Status": "exited", "Running": False}
        got = self.find(DATABASE, self.db)
        self.assertEqual(got.kind, "other")
        self.assertIn("exited", got.what)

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
