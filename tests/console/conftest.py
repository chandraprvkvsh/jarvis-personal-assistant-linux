# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Console tests: every port is shifted by 20000 (so >= 28000), HOME/XDG point at a temp folder, and a tiny
loopback server script stands in for a real app. Nothing here touches the user's live ports or data.

No test binds a fixed port number (other checkouts run this suite at the same time, and the user's own install is
live). `lport(label)` is a real port that is free right now and `mport(label)` the manifest port that lands on it
(real - offset), so `fake_service(script, port=mport(8801))` listens on `lport(8801)`. The label is only a name (often
the number the test used to hard-code); the same label gives the same port for the whole test. A port passed to
`fake_service` as a plain number is used as written (the tests that check a protected or a bad port need that)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from tests import _ports

from personal_assistant.console.registry import Registry, Service
from personal_assistant.console.supervisor import Supervisor

SERVER = r"""
import http.server, json, os, subprocess, sys, time

port, mode = int(sys.argv[1]), sys.argv[2]
extra = sys.argv[3] if len(sys.argv) > 3 else None
PORTS = {}
if mode == "exit":
    sys.exit(3)
if mode == "hang":
    time.sleep(120)
if mode == "exit0":
    sys.exit(0)
if mode == "flood":  # ~10.5 MB on stdout in well under 2 s, then serve
    chunk = b"x" * 65535 + b"\n"
    for _ in range(160):
        sys.stdout.buffer.write(chunk)
    sys.stdout.flush()
if mode in ("daemon", "daemon1"):  # classic double fork + setsid ("daemon1": single fork + setsid)
    if os.fork():
        os._exit(0)
    os.setsid()
    if mode == "daemon" and os.fork():
        os._exit(0)
if mode == "ports":
    from personal_assistant import ports
    PORTS = {n: ports.port(n) for n in ports.DEFAULT_PORTS}
if mode == "group":
    child = subprocess.Popen(["sleep", "120"])
    open(extra, "w").write(str(child.pid))

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(PORTS).encode() if self.path == "/ports" else json.dumps(sorted(os.environ)).encode() if self.path == "/env" else (
            json.dumps(dict(os.environ)).encode() if self.path == "/envfull" else b"ok")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass

host = "0.0.0.0" if mode == "expose" else "127.0.0.1"
http.server.HTTPServer((host, port), H).serve_forever()
"""


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / "state"))
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    monkeypatch.delenv("PA_CONSOLE_ALLOW_LIVE_PORTS", raising=False)
    monkeypatch.delenv("PA_CONSOLE_PROJECTS_ROOT", raising=False)
    return home


_LIVE: dict[object, int] = {}


def lport(label: object, lo: int | None = None, hi: int | None = None) -> int:
    """The real (shifted) free port that stands for `label` in this test (inside lo..hi when given)."""
    if label not in _LIVE:
        _LIVE[label] = _ports.free_port(lo, hi)
    return _LIVE[label]


def mport(label: object) -> int:
    """The manifest port for `label`: lport(label) minus the PA_CONSOLE_PORT_OFFSET in force right now."""
    raw = os.environ.get("PA_CONSOLE_PORT_OFFSET", "").strip()
    return lport(label) - (int(raw) if raw.isascii() and raw.isdigit() else 0)


@pytest.fixture(autouse=True)
def _free_console_ports():
    yield
    _ports.release(*_LIVE.values())
    _LIVE.clear()


@pytest.fixture
def server_script(tmp_path: Path) -> Path:
    p = tmp_path / "fake_server.py"
    p.write_text(SERVER)
    return p


def fake_service(
    script: Path, sid: str = "fake", port: int | None = None, mode: str = "ok", *extra: str, **kw
) -> Service:
    argv = (sys.executable, str(script), "{port}", mode, *extra)
    kw.setdefault("health", "/")
    return Service(sid, f"Fake {sid}", "core", argv, None, mport(sid) if port is None else port, **kw)


@pytest.fixture
def make_sup(tmp_path):
    made: list[Supervisor] = []

    def make(*services: Service, kill: bool = False, health_timeout: float = 8.0, **kw) -> Supervisor:
        sup = Supervisor(
            Registry({s.id: s for s in services}),
            root=tmp_path / "console",
            kill_switch=lambda: kill,
            health_timeout=health_timeout,
            stop_timeout=5.0,
            **kw,
        )
        made.append(sup)
        return sup

    yield make
    for sup in made:
        for s in sup.registry.all():
            try:
                sup.stop(s.id)
            except Exception:  # noqa: S110 - cleanup only
                pass
