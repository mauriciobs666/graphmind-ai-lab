"""A stand-in database on 127.0.0.1:<port>: PONG, GRAPH.LIST, its real clients on CLIENT LIST, and
GRAPH.RO_QUERY from <log>.rows ({graph: {label: rows}}); logs every byte it is sent. <log>.clients has
more lines for CLIENT LIST; <log>.mute has words, and a command with one of them gets no reply.

fakedb.py <port> <log> [silent|loading|plain|misconf]
"""
import json
import os
import socketserver
import sys

LOG, MODE = sys.argv[2], (sys.argv[3:] or ["ok"])[0]
clients = {}


def beside(name, otherwise=""):
    path = f"{LOG}.{name}"
    if not os.path.exists(path):
        return otherwise
    with open(path) as f:
        return f.read()


def bulk(text):
    data = text.encode()
    return b"$%d\r\n%s\r\n" % (len(data), data)


def reply(value):
    if isinstance(value, list):
        return b"*%d\r\n" % len(value) + b"".join(map(reply, value))
    return b"$-1\r\n" if value is None else bulk(value)


def client_list():
    own = "".join(f"id={n} addr={a} laddr=x fd=1 name= flags=N cmd=x\n" for n, a in list(clients.items()))
    return bulk(own + beside("clients"))


def query(data):
    graphs = json.loads(beside("rows", "{}"))
    words = data.decode().split("\r\n")
    if words[4] not in graphs:
        return b"-ERR Invalid graph operation on empty key\r\n"
    label = "Document" if ":Document" in words[6] else "WorkflowRun"
    return reply([["a", "b"], graphs[words[4]].get(label, []), ["Cached execution: 0"]])


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        clients[id(self)] = "%s:%d" % self.client_address
        try:
            self.talk()
        finally:
            del clients[id(self)]

    def talk(self):
        while True:
            data = self.request.recv(4096)
            with open(LOG, "ab") as f:
                f.write(data or b"<connection>\n")
            if not data:
                return
            if data == b"SHUTDOWN":  # from the stand-in for Docker
                os._exit(0)
            if MODE == "silent" or any(w in data.decode(errors="replace") for w in beside("mute").split()):
                continue
            if MODE == "loading":
                self.request.sendall(b"-LOADING Redis is loading the dataset in memory\r\n")
            elif b"PING" in data and MODE == "misconf":
                self.request.sendall(b"-MISCONF Redis is configured to save RDB snapshots, but ...\r\n")
            elif b"PING" in data:
                self.request.sendall(b"+PONG\r\n")
            elif b"GRAPH.LIST" in data and MODE != "plain":
                self.request.sendall(b"*1\r\n$4\r\ng:ra\r\n")
            elif b"LIST" in data and b"CLIENT" in data:
                self.request.sendall(client_list())
            elif b"GRAPH.RO_QUERY" in data:
                self.request.sendall(query(data))
            else:
                self.request.sendall(b"-ERR unknown command\r\n")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


Server(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
