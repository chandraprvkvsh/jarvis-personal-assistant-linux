# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Quick-action tests: fake sibling apps are real HTTP servers on free loopback ports the OS picks (never the live ports);
HOME and the XDG folders point at a temp folder, so no real data, token or database is touched."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from tests import _ports

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.security import auth

TESTS = Path(__file__).resolve().parent.parent
FIX = TESTS / "fixtures" / "schemas"
ORIGIN = "http://127.0.0.1:8780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
VERSIONS = {"momentum": 2, "vitalis": 3, "business_hub": 3, "focus_shield": 2}
FOLDERS = {
    "momentum": "momentum",
    "vitalis": "vitalis",
    "business_hub": "business-hub",
    "focus_shield": "focus-shield",
}
CANARY = "CANARY-HEALTH-7f3a91"


def _load_helpers():
    spec = importlib.util.spec_from_file_location("quick_core_helpers", TESTS / "core" / "helpers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


helpers = _load_helpers()


def free_port() -> int:
    """A port the OS says is free (tests/_ports.py): never a fixed number, never a live port. Counting up from 28300
    made two checkouts running this suite at once pick the same ports."""
    return _ports.free_port()


def build_db(app: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    for f in sorted((FIX / app).glob("*.sql")):
        conn.executescript(f.read_text())
    conn.execute(f"PRAGMA user_version={VERSIONS[app]}")
    conn.close()


class Fake:
    """One fake sibling. `handler(fake, method, path, query, headers, body)` -> (status, headers, body bytes)."""

    def __init__(self, name: str, port: int, handler, db: Path | None = None) -> None:
        self.name, self.port, self.handler, self.db = name, port, handler, db
        self.calls: list[dict[str, Any]] = []
        self.state: dict[str, Any] = {}
        self.server: ThreadingHTTPServer | None = None

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        fake = self

        class H(BaseHTTPRequestHandler):
            def _do(self) -> None:
                n = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(n) if n else b""
                u = urlsplit(self.path)
                fake.calls.append(
                    {"method": self.command, "path": u.path, "headers": dict(self.headers), "body": body}
                )
                try:
                    status, hdrs, out = fake.handler(
                        fake, self.command, u.path, parse_qs(u.query), self.headers, body
                    )
                except Exception:  # noqa: BLE001
                    status, hdrs, out = 500, {}, b"{}"
                self.send_response(status)
                for k, v in hdrs.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = _do

            def log_message(self, *a) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def posts(self, path: str | None = None):
        return [c for c in self.calls if c["method"] == "POST" and (path is None or c["path"] == path)]


def j(obj: Any, status: int = 200) -> tuple[int, dict[str, str], bytes]:
    return status, {"content-type": "application/json"}, json.dumps(obj).encode()


def form_ok(fake: Fake, cookie: str, headers, body: bytes):
    form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
    good = form.get("csrf_token") == "tok123" and headers.get("origin") == fake.origin
    return form, good


def momentum_handler(fake: Fake, method, path, query, headers, body):
    if method == "GET" and path == "/":
        return 200, {"set-cookie": "momentum_csrf=tok123; HttpOnly"}, b"ok"
    if method == "GET" and path == "/api/balance":
        return j({
            "schema_version": 1, "days_left": 3, "early_warning": None,
            "rows": [
                {"metric": "deep_work", "target": 4, "done": 3, "planned": 1, "met": False, "available": True},
                {"metric": "exercise", "target": 3, "done": 1, "planned": 0, "met": False, "available": True},
                {"metric": "quality_time", "target": 2, "done": 1, "planned": 0, "met": False, "available": True},
            ],
        })  # fmt: skip
    if method == "POST":
        form, good = form_ok(fake, "momentum_csrf", headers, body)
        if not good:
            return 403, {}, b""
        assert fake.db is not None
        c = sqlite3.connect(fake.db, isolation_level=None)
        t = int(time.time())
        if path == "/capture/manual":
            c.execute("INSERT INTO tasks(title,next_action,created_utc,updated_utc,due_date) VALUES(?,?,?,?,?)",
                      (form["title"], "do", t, t, form.get("due_date") or None))  # fmt: skip
            return 303, {"location": "/"}, b""
        if path == "/capture":
            c.execute("INSERT INTO captures(source,raw_text,tz,status,created_utc) VALUES('text',?,?,?,?)",
                      (form["text"], "UTC", "proposed", t))  # fmt: skip
            return 303, {"location": "/capture?batch=" + "a" * 32}, b""
    return 404, {}, b""


def vitalis_handler(fake: Fake, method, path, query, headers, body):
    if method == "GET" and path == "/":
        return 200, {"set-cookie": "hl_csrf=tok123; HttpOnly"}, b"ok"
    if method == "POST" and path == "/log/capture":
        form, good = form_ok(fake, "hl_csrf", headers, body)
        if not good:
            return 403, {}, b""
        fake.state.setdefault("received", []).append(form["text"])
        if "HOLDME" in form["text"]:
            return 200, {}, b"held"
        return 303, {"location": "/log/batch/" + "ab12" * 8}, b""
    return 404, {}, b""


def _bearer(fake: Fake, headers) -> bool:
    return bool(headers.get("authorization") == f"Bearer {fake.state['token']}")


def hub_handler(fake: Fake, method, path, query, headers, body):
    if not _bearer(fake, headers):
        return j({"error": "unauthorised"}, 401)
    p = path.removeprefix("/api/assistant/v1")
    if method == "GET" and p == "/deals":
        return j({"schema_version": 1, "deals": fake.state.get("deals", [])})
    if method == "GET" and p == "/pipeline":
        return j({"schema_version": 1, "stages": {"lead": 2, "won": 1}, "open_deals": 2, "outreach": {"done": 1},
                  "followups_due": 1, "stale_deals": 0, "deadlines_14d": 0})  # fmt: skip
    if method == "POST" and p in ("/tasks", "/interactions"):
        key = headers.get("idempotency-key")
        seen = fake.state.setdefault("seen", {})
        if key in seen:
            return j(seen[key], 201)
        fake.state["n"] = fake.state.get("n", 0) + 1
        out = {"id": 100 + fake.state["n"], "write_id": fake.state["n"], "undo_until_utc": 0}
        seen[key] = out
        return j(out, 201)
    return j({"error": "nope"}, 404)


def focus_handler(fake: Fake, method, path, query, headers, body):
    if not _bearer(fake, headers):
        return j({"error": "unauthorised"}, 401)
    p = path.removeprefix("/api/assistant/v1")
    if method == "GET" and p == "/categories":
        return j({"schema_version": 1, "categories": fake.state.get("cats", [])})
    if method == "POST" and p == "/distraction-logs":
        key = headers.get("idempotency-key")
        seen = fake.state.setdefault("seen", {})
        if key not in seen:
            fake.state["n"] = fake.state.get("n", 0) + 1
            seen[key] = {"id": 50 + fake.state["n"], "write_id": fake.state["n"], "today_min": 5, "over": False,
                         "undo_until_utc": 0}  # fmt: skip
        return j(seen[key], 201)
    return j({"error": "nope"}, 404)


class Siblings:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.ports = {n: free_port() for n in VERSIONS}
        d = lambda n: paths.sibling_data_dir(FOLDERS[n])  # noqa: E731 - where the assistant reads them (XDG_DATA_HOME)
        for n in ("momentum", "vitalis"):
            build_db(n, d(n) / "app.db")
        self.fakes = {
            "momentum": Fake("momentum", self.ports["momentum"], momentum_handler, d("momentum") / "app.db"),
            "vitalis": Fake("vitalis", self.ports["vitalis"], vitalis_handler, d("vitalis") / "app.db"),
            "business_hub": Fake("business_hub", self.ports["business_hub"], hub_handler),
            "focus_shield": Fake("focus_shield", self.ports["focus_shield"], focus_handler),
        }
        for n in ("business_hub", "focus_shield"):
            tok = uuid.uuid4().hex
            self.fakes[n].state["token"] = tok
            (d(n)).mkdir(parents=True, exist_ok=True)
            f = d(n) / "assistant_token"
            f.write_text(tok)
            f.chmod(0o600)
        self.fakes["focus_shield"].state["cats"] = [
            {"id": 3, "name": "Social", "daily_limit_min": 30, "today_min": 40, "over": True}
        ]
        self.fakes["business_hub"].state["deals"] = [
            {"id": 1, "title": "Acme deal", "org_id": 7, "org_name": "Acme", "stage": "lead",
             "stage_changed_utc": 1, "next_task": None}
        ]  # fmt: skip
        self.started: list[str] = []

    def start(self, *names: str) -> None:
        for n in names or tuple(self.fakes):
            self.fakes[n].start()
            self.started.append(n)

    def stop_all(self) -> None:
        for f in self.fakes.values():
            f.stop()

    def momentum_db(self) -> sqlite3.Connection:
        db = self.fakes["momentum"].db
        assert db is not None
        return sqlite3.connect(db, isolation_level=None)


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for k, v in {"XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data", "XDG_STATE_HOME": "state"}.items():
        monkeypatch.setenv(k, str(home / v))
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    # the in-process app is the one at ORIGIN: the offset also moves the assistant's default port
    monkeypatch.setenv("PA_PORT", "8780")
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    return home


@pytest.fixture
def sibs(sandbox, monkeypatch):
    s = Siblings(sandbox)
    for n, p in s.ports.items():
        monkeypatch.setenv(f"PA_PORT_{n.upper()}", str(p))
    yield s
    s.stop_all()


class Env:
    def __init__(self, client, rt, sibs, model, tmp_path):
        self.c, self.rt, self.sibs, self.model, self.tmp_path = client, rt, sibs, model, tmp_path

    def post(self, kind: str, body: dict[str, Any] | None = None, *, headers=None, **kw):
        data = {"request_id": uuid.uuid4().hex, "confirm": True, **(body or {})}
        return self.c.post(f"/api/v1/console/quick/{kind}", json=data, headers=headers or GOOD, **kw)


@pytest.fixture
def env(sibs, tmp_path):
    model = helpers.FakeModel()
    rt = helpers.make_runtime(tmp_path, model)
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    return Env(c, rt, sibs, model, tmp_path)
