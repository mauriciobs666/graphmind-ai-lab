"""Stand-in for `python -I -m dashboard`."""
import http.server
import json
import os

tree = os.path.abspath(__file__).split("/dashboard/")[0]
port = int(os.environ["DASHBOARD_PORT"])


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/healthz" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer((os.environ["DASHBOARD_BIND"], port), Handler)
with open(f"{tree}/{port}.json", "w") as f:
    json.dump({"pid": os.getpid(), "env": dict(os.environ), "cwd": os.getcwd(),
               "cgroup": open("/proc/self/cgroup").read().strip()}, f)
server.serve_forever()
