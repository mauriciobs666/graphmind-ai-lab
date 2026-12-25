"""A stand-in database on 127.0.0.1:<port>: PONG and GRAPH.LIST; logs every byte it is sent.

fakedb.py <port> <log> [silent|loading|plain]
"""
import socketserver
import sys

LOG, MODE = sys.argv[2], (sys.argv[3:] or ["ok"])[0]


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        while True:
            data = self.request.recv(4096)
            with open(LOG, "ab") as f:
                f.write(data or b"<connection>\n")
            if not data:
                return
            if MODE == "silent":
                continue
            if MODE == "loading":
                self.request.sendall(b"-LOADING Redis is loading the dataset in memory\r\n")
            elif b"PING" in data:
                self.request.sendall(b"+PONG\r\n")
            elif b"GRAPH.LIST" in data and MODE != "plain":
                self.request.sendall(b"*1\r\n$4\r\ng:ra\r\n")
            else:
                self.request.sendall(b"-ERR unknown command\r\n")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


Server(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
