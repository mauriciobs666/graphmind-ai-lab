"""A probe's limit covers its whole reply (plan 3.2, "Time")."""

import socket
import threading
import time
import unittest

import tests.support  # noqa: F401 - puts dev-env/ on the path

from devenv import probe


class Drip:
    """A peer that sends `text` one byte at a time, one every `every` seconds."""

    def __init__(self, test, text: bytes, every: float):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.text, self.every = text, every
        test.addCleanup(self.server.close)
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        try:
            peer, _ = self.server.accept()
        except OSError:
            return
        try:
            peer.recv(4096)
            for byte in self.text:
                peer.sendall(bytes([byte]))
                time.sleep(self.every)
        except OSError:
            pass
        finally:
            peer.close()


HTTP = b"HTTP/1.1 200 OK\r\nContent-Length: 40\r\n\r\n" + b"x" * 40


class Limits(unittest.TestCase):
    def took(self, ask, text, every):
        began = time.monotonic()
        answer = ask(Drip(self, text, every).port)
        return answer, time.monotonic() - began

    def test_a_peer_that_sends_one_byte_at_a_time_does_not_outlast_it(self):
        for name, ask, text, every in (
                ("redis", lambda p: probe.redis(p, "PING", timeout_s=1), b"+PONG" * 20, 0.1),
                ("http", lambda p: probe.http_get(p, "/health", 1), HTTP, 0.1),
                ("http body without a length", lambda p: probe.http_get(p, "/health", 1),
                 b"HTTP/1.0 200 OK\r\n\r\n" + b"y" * 400, 0.02),  # its end is the end of the connection
                ("speaks", lambda p: probe.speaks_http("127.0.0.1", p, "/", 1), HTTP, 0.1)):
            with self.subTest(name):
                answer, seconds = self.took(ask, text, every)
                self.assertFalse(answer)
                self.assertLess(seconds, 2.5)

    def test_a_slow_answer_within_it_is_an_answer(self):
        self.assertEqual(self.took(lambda p: probe.redis(p, "PING", timeout_s=30), b"+PONG\r\n", 0.05)[0], "+PONG")
        self.assertEqual(self.took(lambda p: probe.http_get(p, "/", 30), HTTP, 0.005)[0], (200, b"x" * 40))


if __name__ == "__main__":
    unittest.main()
