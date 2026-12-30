"""Offline tests for shop_client.py: the shop's HTTP routes and the graph, each against a small
server in this process.

    python3 -m unittest salesperson/scripts/test_shop_client.py -v
"""

from __future__ import annotations

import json
import os
import socket
import socketserver
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paid_run import Stop  # noqa: E402
from shop_agent_scripts import Scripts  # noqa: E402
from shop_client import Graph, GraphError, Shop, http_request  # noqa: E402

SCRIPTS = Scripts.load()


def bulk(value) -> bytes:
    if value is None:
        return b"$-1\r\n"
    if isinstance(value, int):
        return b":%d\r\n" % value
    if isinstance(value, list):
        return b"*%d\r\n" % len(value) + b"".join(map(bulk, value))
    data = str(value).encode()
    return b"$%d\r\n%s\r\n" % (len(data), data)


class FakeRedis(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True

    def __init__(self, answer):
        outer = self
        self.commands = []

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                while count := self.rfile.readline():
                    parts = []
                    for _ in range(int(count[1:])):
                        size = int(self.rfile.readline()[1:])
                        parts.append(self.rfile.read(size + 2)[:-2].decode())
                    outer.commands.append(parts)
                    self.wfile.write(answer(parts))

        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()


class GraphTests(unittest.TestCase):
    def graph(self, rows_for) -> Graph:
        def answer(parts):
            for words, rows in rows_for.items():
                if words in parts[2]:
                    return rows if isinstance(rows, bytes) else bulk([["h"], rows, ["stats"]])
            return bulk([["h"], [], ["stats"]])
        self.redis = FakeRedis(answer)
        self.addCleanup(self.redis.server_close)
        self.addCleanup(self.redis.shutdown)
        graph = Graph("127.0.0.1", self.redis.server_address[1], "ws-x")
        self.addCleanup(graph.close)
        return graph

    def test_the_state_is_the_shops_with_every_order_the_visitor_has(self):
        ids = {name: p["productId"] for name, p in SCRIPTS.products.items()}
        graph = self.graph({
            "CartItem": [[ids["Wireless Mouse Pro"], 2], [ids["Portable SSD 1TB"], 1]],
            "OrderLine": [["o2", "placed", "0", "Portable SSD 1TB", "109.99", 2, "219.98"],
                          ["o1", "cancelled", "15", "Wireless Mouse Pro", "29.99", 1, "29.99"],
                          ["o1", "cancelled", "15", "Gaming Mouse Pad XL", "19.99", 1, "19.99"]],
            "deliveryAddress": [["12 Elm Street é"]]})
        state = graph.state("p1", SCRIPTS)
        self.assertEqual(state["cart"], SCRIPTS.cart({"Wireless Mouse Pro": 2, "Portable SSD 1TB": 1}))
        self.assertEqual([o["total"] for o in state["orders"]], [219.98, 64.98])
        self.assertEqual([o["shipping"] for o in state["orders"]], [0, 15])
        self.assertEqual([o["status"] for o in state["orders"]], ["placed", "cancelled"])
        self.assertEqual([i["quantity"] for i in state["orders"][1]["items"]], [1, 1])
        self.assertEqual(state["address"], "12 Elm Street é")

    def test_it_only_reads(self):
        graph = self.graph({})
        self.assertEqual(graph.state("p1", SCRIPTS), {"cart": SCRIPTS.cart({}), "orders": [], "address": None})
        graph.op_ids("p1"), graph.thread("p1"), graph.model(), graph.step_models("t")
        self.assertEqual({c[0] for c in self.redis.commands}, {"GRAPH.RO_QUERY"})
        self.assertEqual({c[1] for c in self.redis.commands}, {"ws:ws-x"})

    def test_an_unknown_product_in_the_cart_is_an_error_and_not_left_out(self):
        with self.assertRaises(GraphError):
            self.graph({"CartItem": [["gone", 1]]}).state("p1", SCRIPTS)

    def test_an_id_that_could_break_the_engine_is_not_sent(self):
        graph = self.graph({})
        for bad in (" p1", "p1\n", "p'1", ""):
            with self.assertRaises(GraphError):
                graph.state(bad, SCRIPTS)
        self.assertEqual(self.redis.commands, [])

    def test_an_error_of_the_engine_is_raised(self):
        with self.assertRaisesRegex(GraphError, "no such"):
            self.graph({"MATCH": b"-ERR no such graph\r\n"}).model()

    def test_no_server_stops_the_run(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            graph = Graph("127.0.0.1", free.getsockname()[1], "x")
            with self.assertRaises(GraphError):
                graph.model()


class HttpTests(unittest.TestCase):
    def test_method_path_token_and_body_arrive_and_errors_are_answers(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"] or 0))
                seen.append((self.command, self.path, self.headers.get("Authorization"), json.loads(body)))
                self.send_response(409)
                self.end_headers()
                self.wfile.write(b'{"error": "turn_in_progress"}')

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        self.assertEqual(http_request(base)("POST", "/messages", "p.t", {"text": "é"}),
                         (409, {"error": "turn_in_progress"}))
        self.assertEqual(seen, [("POST", "/shop/api/messages", "Bearer p.t", {"text": "é"})])

    def test_no_answer_is_status_zero(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            status, _ = http_request(f"http://127.0.0.1:{free.getsockname()[1]}")("GET", "/state", None, None)
        self.assertEqual(status, 0)


class PresenterTests(unittest.TestCase):
    def test_a_lost_presenter_session_is_opened_again(self):
        calls, tokens = [], iter(["one", "two"])

        def request(method, path, token, body):
            calls.append((method, path, token, body))
            if path == "/presenter/session":
                return 200, {"token": next(tokens)}
            return (401, {}) if token == "presenter.one" else (200, {"counting": True})
        self.assertEqual(Shop(request, presenter_key="k").spend(), {"counting": True})
        self.assertEqual([c[2] for c in calls if c[1] == "/presenter/spend"], ["presenter.one", "presenter.two"])

    def test_a_wrong_or_missing_key_is_refused(self):
        with self.assertRaises(Stop) as caught:
            Shop(lambda *_: (401, {}), presenter_key="wrong").spend()
        self.assertEqual(caught.exception.kind, "refused")
        self.assertNotIn("wrong", str(caught.exception))
        with self.assertRaises(Stop):
            Shop(lambda *_: (200, {}), presenter_key="").spend()


if __name__ == "__main__":
    unittest.main()
