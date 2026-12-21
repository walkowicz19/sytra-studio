"""Authenticated desktop worker for an agent's isolated container."""
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from desktop_control import Desktop

desktop = Desktop()
token = os.environ["SYTRA_DESKTOP_TOKEN"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
            return self.reply(401, {"error": "Unauthorized"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 65536:
                raise ValueError("Invalid request size")
            data = json.loads(self.rfile.read(size))
            if self.path == "/health":
                result = {"ok": True}
            elif self.path == "/observe":
                result = desktop.observe()
            elif self.path == "/act":
                result = desktop.act(data["frame_id"], data["actions"])
            else:
                return self.reply(404, {"error": "Unknown operation"})
            self.reply(200, result)
        except Exception as error:
            self.reply(400, {"error": str(error)})


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8765), Handler).serve_forever()
