# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""API behaviour copied from tests/core/test_api_auth.py: session, Origin and CSRF rules of /api/v1."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import auth

from .conftest import fake_service, lport, mport

pytestmark = pytest.mark.enable_socket
ORIGIN = "http://127.0.0.1:8780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}


@pytest.fixture(autouse=True)
def _app_under_test_is_the_one_at_origin(monkeypatch):
    """These tests send Origin http://127.0.0.1:8780 to an in-process app while a port offset is set. Since the
    offset also moves the assistant's default port, so the port is named here. Nothing listens or connects."""
    monkeypatch.setenv("PA_PORT", "8780")


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")


@pytest.fixture
def client(make_sup, server_script):
    sup = make_sup(
        fake_service(server_script, port=mport(8831)),
        fake_service(server_script, sid="other", port=mport(8832)),
    )
    app = create_app(fake_services(), auth=True)
    app.state.console = sup
    c = TestClient(app, base_url=ORIGIN)
    return c, sup


def login(c):
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")


def test_requires_session(client):
    c, _ = client
    assert c.get("/api/v1/console/services").status_code == 401
    assert c.post("/api/v1/console/services/fake/start", headers=GOOD).status_code == 401


def test_origin_and_csrf_on_post(client):
    c, sup = client
    login(c)
    url = "/api/v1/console/services/fake/start"
    assert c.post(url).status_code == 403  # no origin
    assert (
        c.post(url, headers={"Origin": "http://evil.example", "X-CSRF-Token": "csrfval"}).status_code == 403
    )
    assert c.post(url, headers={"Origin": ORIGIN, "X-CSRF-Token": "nope"}).status_code == 403
    assert c.post(url, headers={"Origin": ORIGIN}).status_code == 403
    assert not sup.pid_path("fake").exists()  # nothing started by a refused request


def test_list_start_stop(client):
    c, sup = client
    login(c)
    rows = c.get("/api/v1/console/services").json()
    assert {r["id"] for r in rows} == {"fake", "other"} and all(r["state"] == "stopped" for r in rows)
    assert "argv" not in json.dumps(rows) and "/tmp" not in json.dumps(rows)
    r = c.post("/api/v1/console/services/fake/start", headers=GOOD)
    assert r.status_code == 200 and r.json()["service"]["state"] == "running"
    assert c.get("/api/v1/console/services").json()[0]["url"] == f"http://127.0.0.1:{lport(8831)}/"
    r = c.post("/api/v1/console/services/fake/stop", headers=GOOD)
    assert r.status_code == 200 and r.json()["service"]["state"] == "stopped"


def test_kill_switch_blocks_start(client):
    c, sup = client
    login(c)
    assert c.post("/api/v1/kill", json={"on": True}, headers=GOOD).status_code == 200
    r = c.post("/api/v1/console/services/fake/start", headers=GOOD)
    assert r.status_code == 409 and "kill switch" in r.json()["detail"]
    assert not sup.pid_path("fake").exists()
    assert c.post("/api/v1/kill", json={"on": False}, headers=GOOD).status_code == 200
    assert c.post("/api/v1/console/services/fake/start", headers=GOOD).status_code == 200


@pytest.mark.parametrize("bad", ["nope", "a;b", "x" * 500, "%24%28id%29", "A", "..%2Fx", "a%20b"])
def test_hostile_ids(client, bad):
    c, sup = client
    login(c)
    for verb in ("start", "stop"):
        r = c.post(f"/api/v1/console/services/{bad}/{verb}", headers=GOOD)
        assert r.status_code in (404, 400), (bad, r.status_code)
    assert not any(sup.run_dir.glob("*")) if sup.run_dir.exists() else True


@pytest.mark.parametrize("verb", ["start", "stop"])
@pytest.mark.parametrize(
    "bad",
    [
        "[console.services.planner]\nport = 28831\n[console.services.planner]\nport = 28832\n",  # duplicate table
        "[console]\nautostart = 5\n",  # valid TOML, invalid console config
        "[console.services.planner]\nport = [\n",  # broken TOML
    ],
)
@pytest.mark.parametrize("broken_after_start", [False, True])
def test_write_routes_answer_4xx_not_500_on_an_invalid_config(tmp_path, verb, bad, broken_after_start):
    """Regression (local-CI soak): an invalid config.toml made start/stop answer 500. It is the user's file, not a
    server fault: a clean 409 with the one-line reason, and nothing is started. Also when the file is broken while
    the app runs (the supervisor already exists and re-reads the config on start)."""
    cfg = paths.config_dir() / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("" if broken_after_start else bad)
    cfg.chmod(0o600)
    app = create_app(fake_services(), auth=True)  # no app.state.console: the supervisor reads the config
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as c:
        login(c)
        if broken_after_start:
            assert c.get("/api/v1/console/services").status_code == 200  # supervisor built from a good config
            cfg.write_text(bad)
        r = c.post(f"/api/v1/console/services/planner/{verb}", headers=GOOD)
        # the running supervisor keeps the registry it loaded: any clean answer, never 5xx
        if broken_after_start:
            assert r.status_code < 500, r.text
            return
        assert r.status_code == 409, r.text
        assert r.json()["detail"].startswith("console configuration error: ")
        rows = c.get("/api/v1/console/services")
        assert rows.status_code == 200 and rows.json()[0]["id"] == "config"
