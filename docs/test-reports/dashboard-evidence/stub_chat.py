"""Stub falkor-chat: GET /health -> 200 / 503 / hang by the mode in a control file."""
import sys, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, ctl = int(sys.argv[1]), sys.argv[2]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        mode = open(ctl).read().strip()
        if mode.startswith("follow:"):  # healthy iff the named port answers (like the real server depending on falkordb-dev)
            import socket
            try:
                socket.create_connection(("127.0.0.1", int(mode[7:])), timeout=1).close(); mode = "200"
            except OSError:
                mode = "503"
        if mode == "hang":
            time.sleep(300); return
        code = 503 if mode == "503" else 200
        self.send_response(code); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
