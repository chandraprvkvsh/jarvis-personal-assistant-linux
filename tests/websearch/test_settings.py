# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Web search stays off on upgrade; the user turns it on with `pa sources web on` or the settings API
(session + CSRF), and can test the SearXNG connection."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from personal_assistant import cli, paths
from personal_assistant.agent import websearch as ws
from personal_assistant.app import create_app
from personal_assistant.data import db as dbmod
from personal_assistant.security import auth

from .helpers import Model, Searx, make_rt, result

ORIGIN = "http://127.0.0.1:8780"


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")


def _client(tmp_path, searx):
    rt = make_rt(tmp_path, Model("x"), searx, web_on=False)
    app = create_app(rt.services, runtime=rt, auth=True)
    return TestClient(app, base_url=ORIGIN), rt


def _login(c):
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")


def _post(c, path, body=None):
    return c.post(path, json=body or {}, headers={"origin": ORIGIN, "x-csrf-token": "csrfval"})


def test_default_is_off(tmp_path):
    conn = dbmod.connect(tmp_path / "x.db")
    assert not ws.enabled(conn)


def test_api_get_and_toggle(tmp_path):
    c, rt = _client(tmp_path, Searx())
    assert c.get("/api/v1/settings/web_search").status_code == 401
    _login(c)
    r = c.get("/api/v1/settings/web_search").json()
    assert r["enabled"] is False and r["toggle_text"] == ws.TOGGLE_TEXT
    assert r["rate_limit_per_hour"] == ws.RATE_PER_HOUR and r["leaves_machine"]
    assert c.post("/api/v1/settings/web_search", json={"enabled": True}).status_code in {
        401,
        403,
    }  # no CSRF header
    r = _post(c, "/api/v1/settings/web_search", {"enabled": True})
    assert r.status_code == 200 and r.json()["enabled"] is True and ws.enabled(rt.conn)
    ev = rt.conn.execute("SELECT outcome FROM audit_log WHERE event='web_search.setting'").fetchall()
    assert [e[0] for e in ev] == ["on"]
    assert _post(c, "/api/v1/settings/web_search", {"enabled": "maybe"}).status_code == 422
    assert _post(c, "/api/v1/settings/web_search", {"enabled": False}).json()["enabled"] is False


def test_api_connection_test(tmp_path):
    searx = Searx({"results": [result(1), result(2)]})
    c, _rt = _client(tmp_path, searx)
    _login(c)
    r = _post(c, "/api/v1/settings/web_search/test", {"pressed": True})
    body = r.json()
    assert r.status_code == 200 and body["ok"] is True and body["result_count"] == 2
    assert isinstance(body["latency_ms"], int) and searx.queries == [ws.TEST_QUERY]


def test_api_connection_test_down(tmp_path):
    c, _rt = _client(tmp_path, Searx(502))
    _login(c)
    body = _post(c, "/api/v1/settings/web_search/test", {"pressed": True}).json()
    assert body["ok"] is False and body["result_count"] == 0 and body["error"]


def test_api_connection_test_needs_the_button_while_off(tmp_path):
    searx = Searx({"results": [result(1)]})
    c, rt = _client(tmp_path, searx)
    _login(c)
    r = _post(c, "/api/v1/settings/web_search/test")
    assert r.status_code == 409 and ws.TEST_BUTTON in r.json()["detail"] and searx.requests == []
    assert c.get("/api/v1/settings/web_search").json()["test_button"] == ws.TEST_BUTTON
    ws.set_enabled(rt.conn, True)
    assert _post(c, "/api/v1/settings/web_search/test").json()["ok"] is True  # on: no press needed
    assert searx.queries == [ws.TEST_QUERY]


def test_api_connection_test_never_under_kill_switch(tmp_path):
    from personal_assistant.memory.store import SettingsStore

    searx = Searx({"results": [result(1)]})
    c, rt = _client(tmp_path, searx)
    _login(c)
    ws.set_enabled(rt.conn, True)
    SettingsStore(rt.conn).set_kill_switch(True)
    r = _post(c, "/api/v1/settings/web_search/test", {"pressed": True})
    assert r.status_code == 409 and r.json()["detail"] == ws.KILL_LINE and searx.requests == []
    assert c.get("/api/v1/settings/web_search").json()["kill_switch"] is True


def test_cli_test_refused_under_kill_switch(tmp_path, monkeypatch, capsys):
    from personal_assistant.memory.store import SettingsStore

    db = tmp_path / "cli.db"
    monkeypatch.setattr(paths, "db_path", lambda: db)
    assert cli.main(["sources"]) == 0
    SettingsStore(dbmod.connect(db)).set_kill_switch(True)
    capsys.readouterr()
    assert cli.main(["sources", "web", "test"]) == 1
    assert ws.KILL_LINE in capsys.readouterr().out


def test_cli_sources(tmp_path, monkeypatch, capsys):
    db = tmp_path / "cli.db"
    monkeypatch.setattr(paths, "db_path", lambda: db)
    assert cli.main(["sources"]) == 0
    out = capsys.readouterr().out
    assert "web" in out and "off" in out
    assert cli.main(["sources", "web", "on"]) == 0
    out = capsys.readouterr().out
    assert ws.TOGGLE_TEXT in out
    assert ws.enabled(dbmod.connect(db))
    assert cli.main(["sources", "web", "off"]) == 0
    assert not ws.enabled(dbmod.connect(db))


def test_cli_home_city(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PA_HOME_CITY", raising=False)
    db = tmp_path / "cli.db"
    monkeypatch.setattr(paths, "db_path", lambda: db)
    assert cli.main(["sources", "web", "home-city"]) == 0
    assert "not set" in capsys.readouterr().out
    assert cli.main(["sources", "web", "home-city", "New", "Delhi"]) == 0
    assert ws.home_city(dbmod.connect(db)) == "New Delhi"
    assert cli.main(["sources", "web", "home-city", "http://x.example"]) == 2
    assert ws.home_city(dbmod.connect(db)) == "New Delhi"
