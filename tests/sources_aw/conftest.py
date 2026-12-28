"""A fake ActivityWatch server on loopback ports 29300-29399 only. Records every request path."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from tests import _ports

CANARY = "CANARY-WINDOW-TITLE-s3cret"
HOST_CANARY = "canary-hostname-box"
AFK_ID = f"aw-watcher-afk_{HOST_CANARY}"
WIN_ID = f"aw-watcher-window_{HOST_CANARY}"
PORT_RANGE = range(29300, 29400)


def afk_event(start: str, secs: float, status: str = "not-afk", **extra: Any) -> dict[str, Any]:
    return {"id": 1, "timestamp": start, "duration": secs, "data": {"status": status, **extra}}


class Fake:
    def __init__(self) -> None:
        self.paths: list[str] = []
        self.buckets: Any = {
            AFK_ID: {
                "id": AFK_ID,
                "type": "afkstatus",
                "client": "aw-watcher-afk",
                "hostname": HOST_CANARY,
                "created": "2026-01-01T00:00:00+00:00",
                "data": {},
                "metadata": {},
                "events": None,
                "last_updated": None,
            },
            WIN_ID: {
                "id": WIN_ID,
                "type": "currentwindow",
                "client": "aw-watcher-window",
                "hostname": HOST_CANARY,
                "created": "2026-01-01T00:00:00+00:00",
                "data": {},
                "metadata": {},
                "events": None,
                "last_updated": None,
            },
        }
        self.info: Any = {
            "hostname": HOST_CANARY,
            "version": "v0.14.3 (rust)",
            "testing": False,
            "device_id": "x",
        }
        self.afk_events: Any = []
        self.window_events: Any = [
            {
                "id": 9,
                "timestamp": "2026-03-01T10:00:00+00:00",
                "duration": 60,
                "data": {"app": CANARY, "title": CANARY},
            }
        ]
        self.raw: dict[str, Callable[[], tuple[int, dict[str, str], bytes]]] = {}
        self.delay = 0.0
        self.port = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def window_requests(self) -> list[str]:
        return [p for p in self.paths if "window" in p.lower()]


def _handler(fake: Fake) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            fake.paths.append(self.path)
            if fake.delay:
                time.sleep(fake.delay)
            route = self.path.split("?")[0]
            if route in fake.raw:
                code, headers, body = fake.raw[route]()
            elif route == "/api/0/info":
                code, headers, body = 200, {}, json.dumps(fake.info).encode()
            elif route == "/api/0/buckets/":
                code, headers, body = 200, {}, json.dumps(fake.buckets).encode()
            elif route.startswith("/api/0/buckets/") and route.endswith("/events"):
                bid = route[len("/api/0/buckets/") : -len("/events")]
                ev = fake.window_events if "window" in bid else fake.afk_events
                code, headers, body = 200, {}, json.dumps(ev).encode()
            else:
                code, headers, body = 404, {}, b"{}"
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return H


def _serve(fake: Fake) -> ThreadingHTTPServer:
    for port in PORT_RANGE:
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), _handler(fake))
        except OSError:
            continue
        fake.port = port
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return srv
    raise RuntimeError("no free port in 29300-29399")


@pytest.fixture
def fake() -> Iterator[Fake]:
    f = Fake()
    srv = _serve(f)
    yield f
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def second() -> Iterator[Fake]:
    f = Fake()
    srv = _serve(f)
    yield f
    srv.shutdown()
    srv.server_close()


def closed_port() -> int:
    """A port nothing listens on, claimed so no other test process starts a server there meanwhile."""
    return _ports.free_port()
