"""A fake, slow Project Wellbeing on a loopback port: `GET /api/health` and `POST /api/chat` (server-sent events).

The answer comes after `delay` seconds; `mode` picks what comes: "answer", "error" (an error event in the stream), or
"http500". The server notes every chat request body and whether the client closed the connection before the answer
(`closed_early`): that is how the tests prove that Stop, "never mind" and a budget really end the HTTP call.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
from collections.abc import Iterator
from typing import Any

ANSWER = (
    "Start with ten slow breaths before you open your laptop [W1]. Then write down the one task that matters most "
    "today. Take a short walk after lunch, even five minutes. Keep your phone out of the bedroom tonight. "
    "If the week still feels heavy on Friday, talk it through with someone you trust."
)


class SlowWellbeing:
    def __init__(
        self,
        delay: float = 0.0,
        mode: str = "answer",
        features: list[str] | None = None,
        answer: str = ANSWER,
    ) -> None:
        self.delay, self.mode, self.features, self.answer = delay, mode, features, answer
        self.chats: list[dict[str, Any]] = []
        self.health_calls = 0
        self.closed_early = 0
        self.finished = 0
        self._server: asyncio.Server | None = None
        self.url = ""

    async def __aenter__(self) -> SlowWellbeing:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # the adapter only connects to configured sibling ports: this is Project Wellbeing's port while the server runs
        self._old_port = os.environ.get("PA_PORT_WELLBEING")
        os.environ["PA_PORT_WELLBEING"] = str(port)
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        if self._old_port is None:
            os.environ.pop("PA_PORT_WELLBEING", None)
        else:
            os.environ["PA_PORT_WELLBEING"] = self._old_port
        self._server.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._server.wait_closed(), 1.0)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, path = lines[0].split(" ")[:2]
            length = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1])
            body = await reader.readexactly(length) if length else b""
            if method == "GET" and path == "/api/health":
                self.health_calls += 1
                payload: dict[str, Any] = {
                    "status": "ok",
                    "db": True,
                    "openaiConfigured": True,
                    "version": "t",
                }
                if self.features is not None:
                    payload["features"] = self.features
                await self._json(writer, 200, payload)
            elif method == "POST" and path == "/api/chat":
                self.chats.append(json.loads(body))
                await self._chat(reader, writer)
            else:
                await self._json(writer, 404, {"error": "not found"})
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            with contextlib.suppress(Exception):
                writer.close()

    @staticmethod
    async def _json(writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode()
        writer.write(
            f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
            "Connection: close\r\n\r\n".encode()
            + raw
        )
        await writer.drain()

    async def _chat(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.mode == "http500":
            await self._json(writer, 500, {"error": "boom"})
            return
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        writer.write(b'data: {"type": "meta", "conversationId": "c"}\n\n')
        await writer.drain()
        gone = asyncio.ensure_future(reader.read(1))  # returns b"" when the client closes the connection
        try:
            done, _ = await asyncio.wait({gone}, timeout=self.delay)
        finally:
            if not gone.done():
                gone.cancel()
        if done:
            self.closed_early += 1
            return
        if self.mode in ("error", "quick_budget"):
            # "quick_budget": Wellbeing's own quick-mode limit ran out (what the live app sends at budget.timeMs)
            code = "model_error" if self.mode == "error" else "quick_budget_exceeded"
            ev: dict[str, Any] = {"type": "error", "code": code, "message": "x"}
        else:
            ev = {"type": "done", "message": {"content": self.answer, "status": "complete", "metadata": {}}}
        writer.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
        await writer.drain()
        self.finished += 1


@contextlib.contextmanager
def in_thread(**kw: Any) -> Iterator[SlowWellbeing]:
    """The same server on its own thread and event loop, for tests whose app runs in another loop (TestClient)."""
    srv = SlowWellbeing(**kw)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    asyncio.run_coroutine_threadsafe(srv.__aenter__(), loop).result(5)
    try:
        yield srv
    finally:
        asyncio.run_coroutine_threadsafe(srv.__aexit__(None, None, None), loop).result(5)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()
