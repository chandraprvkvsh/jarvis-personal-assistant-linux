"""Reference plug-in for the Jarvis Console (protocol 1). Standard library only.

stdio (default): one JSON request per line on stdin, one JSON reply per line on stdout.
`--http`: the same requests as `POST /v1/rpc` on 127.0.0.1:$PA_PLUGIN_PORT, each carrying
`Authorization: Bearer <token>`, where the token is read from the file named by $PA_PLUGIN_TOKEN_FILE.
The token value never appears in argv or the environment.
"""

from __future__ import annotations

import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

TOOLS = {
    "greet": "Return a short greeting for a name.",
    "shout": "Return the given word in capital letters.",
    "ping": "Record a ping in the plug-in's own folder.",
}


def handle(req: dict[str, Any]) -> dict[str, Any]:
    rid = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    if method == "hello":
        tools = [{"name": k, "description": v} for k, v in TOOLS.items()]
        return {"v": 1, "id": rid, "ok": True, "result": {"protocol": 1, "id": "hello", "tools": tools}}
    if method == "call":
        tool, args = params.get("tool"), params.get("args") or {}
        if tool == "greet":
            return {"v": 1, "id": rid, "ok": True, "result": {"text": f"Hello, {args.get('name', 'there')}!"}}
        if tool == "shout":
            return {"v": 1, "id": rid, "ok": True, "result": {"text": str(args.get("word", "")).upper()}}
        if tool == "ping":
            data = Path(os.environ.get("PA_PLUGIN_DATA_DIR", "."))
            with open(data / "pings.log", "a", encoding="utf-8") as f:
                f.write("ping\n" * int(args.get("times", 1)))
            return {"v": 1, "id": rid, "ok": True, "result": {"text": "pinged"}}
        return {"v": 1, "id": rid, "ok": False, "error": "unknown tool"}
    if method == "summary":
        items = [{"id": "alive", "text": "The hello plug-in is running."}]
        return {"v": 1, "id": rid, "ok": True, "result": {"items": items}}
    return {"v": 1, "id": rid, "ok": False, "error": "unknown method"}


def stdio() -> None:
    for line in sys.stdin:
        try:
            req = json.loads(line)
            out = handle(req if isinstance(req, dict) else {})
        except ValueError:
            out = {"v": 1, "id": None, "ok": False, "error": "bad json"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


def http() -> None:
    token = Path(os.environ["PA_PLUGIN_TOKEN_FILE"]).read_text(encoding="utf-8").strip()
    port = int(os.environ["PA_PLUGIN_PORT"])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # never log requests (they carry the bearer token)
            pass

        def do_POST(self) -> None:  # noqa: N802
            sent = self.headers.get("Authorization", "")
            if self.path != "/v1/rpc" or not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
                self.send_response(401)
                self.end_headers()
                return
            n = min(int(self.headers.get("Content-Length", "0") or 0), 65536)
            try:
                out = handle(json.loads(self.rfile.read(n)))
            except ValueError:
                out = {"v": 1, "id": None, "ok": False, "error": "bad json"}
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    http() if "--http" in sys.argv else stdio()
