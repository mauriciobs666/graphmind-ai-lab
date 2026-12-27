"""Who is connected to the main database.

The two texts were recorded on a throwaway database with one client by each route: three programs on
this machine (127.0.0.1, the bridge's gateway, the container's own address) and four containers
(through the published port, directly, with the host's network, and on another Docker network)."""

import contextlib
import socket
import threading
import unittest

from tests.support import HERE

from devenv import connections, tools
from devenv.identity import Container

SS = (HERE / "fixtures/ss.txt").read_text()
CLIENTS = (HERE / "fixtures/client-list.txt").read_text()
HOST_NETWORK = "fd67773c378ebcaeefbb189643fd568cf1a77b9e3d96435a514e77f1b0272d5e"
PORT = 24587


def container(name, id_=None, ports=(), status="running", **networks):
    return Container(id_ or name, name, status, {}, {}, ports, networks=networks)


DB = container("db", ports=(("6379/tcp", "127.0.0.1", PORT), ("6379/tcp", "172.17.0.1", PORT)), bridge="172.17.0.7")
PUB = container("pub", bridge="172.17.0.10")
DIRECT = container("direct", bridge="172.17.0.11")
OTHER = container("other-net", project_default="172.18.0.2")
HOST = container("host-net", HOST_NETWORK, host="")
ALL = [DB, PUB, DIRECT, OTHER, HOST]


def look(ss=SS, first=CLIENTS, second=None, containers=ALL, db=DB, port=PORT):
    return connections.connected(port, db, containers, ss, first, first if second is None else second)


def only(*words):
    return "".join(ln + "\n" for ln in SS.splitlines() if any(w in ln for w in words))


class WhoIsConnected(unittest.TestCase):
    def test_every_route_is_seen_once(self):
        found = look()
        self.assertEqual(found.pids, {2161991: "redis-cli", 2161997: "redis-cli", 2161998: "redis-cli"})
        self.assertEqual([c.name for c in found.containers], ["direct", "host-net", "pub"])
        (hidden,) = found.others
        self.assertIn("other Docker network", hidden)
        self.assertIn("other-net", hidden)
        self.assertNotIn("host-net", hidden)

    def test_each_source_alone_would_miss_some(self):
        self.assertEqual([c.name for c in look(first="").containers], ["host-net", "pub"])
        self.assertEqual(look(first="").others, [])
        self.assertEqual([c.name for c in look(ss="").containers], ["direct"])

    def test_a_connection_without_a_socket_must_be_there_before_and_after(self):
        """One that ended while `ss` was asked has no socket either, and is none of those."""
        gone = "".join(ln for ln in CLIENTS.splitlines(True) if "54782" not in ln)
        self.assertEqual(look(second=gone).others, [])
        self.assertEqual(look(first=gone, second=CLIENTS).others, [])
        self.assertEqual(look(first=CLIENTS.replace("id=13", "id=99"), second=CLIENTS).others, [])
        # but a container at its own address counts when either list has it
        without = "".join(ln for ln in CLIENTS.splitlines(True) if "172.17.0.11" not in ln)
        for first, second in ((without, CLIENTS), (CLIENTS, without)):
            self.assertIn("direct", [c.name for c in look(first=first, second=second).containers])

    def test_unknown_addresses_and_the_databases_own_container(self):
        found = look(containers=[DB])
        text = " ".join(found.others)
        for address in ("172.17.0.10", "172.17.0.11", "container fd67773c378e"):
            self.assertIn(address, text)
        for address in ("127.0.0.1:54782", "[::1]:54782", "/tmp/redis.sock:0"):
            listed = CLIENTS.replace("172.17.0.1:54782", address)
            (own,) = look(first=listed).others
            self.assertIn("inside the database's own container", own)
            self.assertEqual(look(first=listed, second=only_clients("id=8 ")).others, [])

    def test_a_program_of_another_user(self):
        row = only("2161991").replace('users:(("redis-cli",pid=2161991,fd=3))', "").replace("uid:1000", "uid:33")
        (text,) = look(ss=row, first="").others
        self.assertRegex(text, "a program of another user.*vte-spawn")
        direct = only("2161998").replace('users:(("redis-cli",pid=2161998,fd=3))', "").replace("uid:1000", "")
        self.assertEqual(len(look(ss=direct, first="").others), 1)

    def test_dockers_own_proxy_is_nobody(self):
        found = look(ss=only("36740"), first=only_clients("36740"))
        self.assertEqual((found.pids, found.containers, found.others), ({}, [], []))

    def test_another_machine_and_another_database_on_the_same_port(self):
        remote = "0 0 192.168.0.5:40000 10.1.1.1:24587 users:((\"psql\",pid=5,fd=3)) cgroup:/x <->\n"
        elsewhere = "0 0 192.168.0.5:24587 10.1.1.1:40000 cgroup:/x <->\n"
        found = look(ss=remote + elsewhere, first="")
        self.assertEqual((found.pids, found.others), ({}, []))
        # published on every interface, both are ours
        wide = container("db", ports=(("6379/tcp", "0.0.0.0", PORT),), bridge="172.17.0.7")
        found = look(ss=elsewhere, first="", db=wide)
        self.assertEqual(found.others, ["a program at 10.1.1.1"])
        own = "0 0 192.168.0.5:40000 192.168.0.5:24587 users:((\"psql\",pid=5,fd=3)) cgroup:/x <->\n"
        self.assertEqual(look(ss=own, first="", db=wide).pids, {5: "psql"})

    def test_addresses_of_the_other_kind(self):
        row = only("2161991").replace("127.0.0.1:52912", "[::ffff:127.0.0.1]:52912").replace(
            "127.0.0.1:24587", "[::ffff:127.0.0.1]:24587")
        self.assertEqual(look(ss=row, first="").pids, {2161991: "redis-cli"})

    def test_text_that_is_not_in_the_known_form(self):
        for bad in ({"ss": "nonsense\n"}, {"first": "nonsense\n"}, {"ss": "0 0 a b users\n"}, {"second": "id=3\n"}):
            with self.subTest(bad), self.assertRaises(tools.NoAnswer):
                look(**bad)

    def test_the_question_to_ss(self):
        two = container("db", bridge="172.17.0.7", project_default="172.18.0.9", none="")
        self.assertEqual(connections.question("/usr/bin/ss", PORT, two), [
            "/usr/bin/ss", "-Htnpe", "state", "established",
            "( sport = :24587 or dport = :24587 or dst 172.17.0.7:6379 or dst 172.18.0.9:6379 )"])


def only_clients(*words):
    return "".join(ln + "\n" for ln in CLIENTS.splitlines() if any(w in ln for w in words))


class Talking(unittest.TestCase):
    """The replies of the database, whole and within one limit."""

    def serve(self, *replies, pause=0.0):
        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)
        self.got = []

        def run():
            peer, _ = server.accept()
            with peer, contextlib.suppress(OSError):  # the other end may stop listening
                for reply in replies:
                    self.got.append(peer.recv(4096))
                    for at in range(0, len(reply), 7):
                        peer.sendall(reply[at:at + 7])
                        threading.Event().wait(pause)
        threading.Thread(target=run, daemon=True).start()
        return connections.Database(server.getsockname()[1], 3)

    def test_each_kind_of_reply(self):
        with self.serve(b"$12\r\nab\r\ncd\r\nefgh\r\n", b"*2\r\n:3\r\n*2\r\n$-1\r\n$3\r\n\xc3\xa9x\r\n", b"+OK\r\n") as db:
            self.assertEqual(db.ask("CLIENT", "LIST"), "ab\r\ncd\r\nefgh")
            self.assertEqual(db.ask("GRAPH.RO_QUERY", "ws:é"), [3, [None, "éx"]])
            self.assertEqual(db.ask("SAVE"), "OK")
        self.assertEqual(self.got[0], b"*2\r\n$6\r\nCLIENT\r\n$4\r\nLIST\r\n")
        self.assertIn(b"$5\r\nws:\xc3\xa9\r\n", self.got[1])

    def test_an_error_and_an_end_are_no_answer(self):
        for reply, why in ((b"-ERR planted\r\n", "ERR planted"), (b"", "ended"), (b"$9\r\nab\r\n", "ended"),
                           (b"?\r\n", "unknown"), (b"*1\r\n-ERR inner\r\n", "ERR inner"), (b"$x\r\n", "unknown")):
            with self.subTest(reply), self.serve(reply) as db, self.assertRaisesRegex(tools.NoAnswer, why):
                db.ask("PING")

    def test_the_limit_covers_the_whole_reply(self):
        with self.serve(b"$70\r\n" + b"x" * 70 + b"\r\n", pause=0.5) as db:
            with self.assertRaisesRegex(tools.NoAnswer, "in time"):
                db.ask("PING")

    def test_nobody_there(self):
        with socket.create_server(("127.0.0.1", 0)) as s:
            port = s.getsockname()[1]
        with self.assertRaises(tools.NoAnswer):
            connections.Database(port, 1).__enter__()


if __name__ == "__main__":
    unittest.main()
