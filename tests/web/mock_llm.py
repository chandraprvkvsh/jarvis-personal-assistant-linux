"""A tiny OpenAI-compatible model for the real-backend UI test. Streams a canned reply; emits one tool call
(memory.forget) for a known phrase so an approval card appears; answers 500 to anything that is not streamed so the
daily briefing falls back to its template summary."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _sse(obj: Any) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # silence
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._send(200, json.dumps({"data": [{"id": "mock"}]}).encode())

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        if not body.get("stream"):
            self._send(500, b'{"error":"mock model offline"}')
            return
        msgs = body.get("messages", [])
        last = msgs[-1] if msgs else {}
        user: dict[str, Any] = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        text = str(user.get("content", ""))
        chunks: list[dict[str, Any]]
        if last.get("role") == "tool":
            chunks = [{"choices": [{"delta": {"content": "Done (mock model)."}}]}]
        elif body.get("tools") and "forget the test fact" in text.lower():
            call = {
                "index": 0,
                "id": "call_1",
                "function": {"name": "memory.forget", "arguments": '{"memory_id": 1}'},
            }
            chunks = [{"choices": [{"delta": {"tool_calls": [call]}}]}]
        else:
            chunks = [{"choices": [{"delta": {"content": "Mock reply: **" + text[:60] + "**"}}]}]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for c in chunks:
            self.wfile.write(_sse(c))
        self.wfile.write(b"data: [DONE]\n\n")


def start() -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, int(server.server_address[1])
