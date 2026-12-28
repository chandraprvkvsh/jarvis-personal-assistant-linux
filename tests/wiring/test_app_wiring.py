# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The whole app, wired: the migration chain (from scratch and from a database), `create_app` with a real runtime,
every registered HTTP route answering under an authenticated client without a 500, and `pa --help` for every
subcommand."""

from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from personal_assistant.data import db

ORIGIN = "http://127.0.0.1:8780"
SRC = Path(__file__).resolve().parents[2] / "src"


# ------------------------------------------------------------------------------------------------ migrations
def test_migration_numbers_are_unique_and_contiguous():
    db.check_migrations(db.MIGRATIONS)
    assert [m.number for m in db.MIGRATIONS] == list(range(1, db.LATEST + 1))


def test_migrate_from_scratch(tmp_path):
    conn = db.connect(tmp_path / "new.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == db.LATEST
    nums = [r[0] for r in conn.execute("SELECT number FROM schema_migrations ORDER BY number")]
    assert nums == list(range(1, db.LATEST + 1))
    for t in ("message_context", "rit_decisions", "rel_people", "announcements"):
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone(), t


def test_migrate_from_a_v11_database_keeps_data(tmp_path, monkeypatch):
    p = tmp_path / "old.db"
    monkeypatch.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m.number <= 11])
    monkeypatch.setattr(db, "LATEST", 11)
    old = db.connect(p)
    assert old.execute("PRAGMA user_version").fetchone()[0] == 11
    old.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('keepme','{\"a\":1}',1)")
    assert not old.execute("SELECT 1 FROM sqlite_master WHERE name='rit_decisions'").fetchone()
    old.close()
    monkeypatch.undo()
    new = db.connect(p)
    assert new.execute("PRAGMA user_version").fetchone()[0] == db.LATEST
    assert new.execute("SELECT value_json FROM settings WHERE key='keepme'").fetchone()[0] == '{"a":1}'
    assert new.execute("SELECT 1 FROM sqlite_master WHERE name='rit_decisions'").fetchone()
    assert db.migrate(new) == db.LATEST  # idempotent


def test_a_newer_database_is_refused(tmp_path):
    p = tmp_path / "future.db"
    raw = sqlite3.connect(p)
    raw.execute(f"PRAGMA user_version={db.LATEST + 1}")
    raw.close()
    with pytest.raises(db.SchemaTooNew):
        db.connect(p)


# ------------------------------------------------------------------------------------------------ the app
@pytest.fixture
def site(tmp_path):
    from personal_assistant.agent.services import build_runtime
    from personal_assistant.app import create_app
    from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
    from personal_assistant.security import auth
    from personal_assistant.tools.base import ToolEnv

    rt = build_runtime(db_path=tmp_path / "a.db", env=ToolEnv(), llm=None, ops=FakeOpsService(),
                       ingest=FakeIngestService())  # fmt: skip
    app = create_app(rt.services, runtime=rt, auth=True)

    async def no_doctor():
        return [
            {"name": "x", "status": "ok", "detail": "stub"}
        ]  # the real doctor probes the user's sibling apps

    app.state.doctor_results = no_doctor
    cl = TestClient(app, base_url=ORIGIN, follow_redirects=False)
    tok = auth.create_login_token()
    assert cl.get(f"/auth?t={tok}").status_code == 303
    cl.cookies.set("pa_csrf", "csrfval")
    return app, cl, rt


def test_create_app_wires_every_shared_service(site):
    import personal_assistant.rituals as rituals_pkg
    from personal_assistant.tools.plugins import shared_host

    app, _cl, rt = site
    assert app.state.rituals is rituals_pkg.bound() is rt.env.rituals
    assert app.state.plugin_host is shared_host()
    paths = {p for p, _m in _routes(app)}
    for prefix in (
        "/api/v1/plugins",
        "/api/v1/rituals",
        "/api/v1/proactive",
        "/api/v1/console",
        "/api/v1/advice",
    ):
        assert any(p.startswith(prefix) for p in paths), prefix


def _routes(app) -> list[tuple[str, set[str]]]:
    """(path, methods) of every HTTP route, including routers that newer FastAPI keeps as included-router objects."""
    out: list[tuple[str, set[str]]] = []
    for r in app.routes:
        if isinstance(r, APIRoute):
            out.append((r.path, set(r.methods)))
        elif hasattr(r, "effective_route_contexts"):
            for c in r.effective_route_contexts():
                if getattr(c, "methods", None):
                    out.append((c.path, set(c.methods)))
    return out


def _fill(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "1", path)


def test_every_route_answers_without_a_500(site):
    app, cl, _rt = site
    seen: dict[str, int] = {}
    for path, methods in _routes(app):
        if path in ("/auth",):
            continue
        url = _fill(path)
        for method in sorted(methods - {"HEAD", "OPTIONS"}):
            if method == "GET":
                res = cl.get(url)
            else:
                res = cl.request(method, url, json={}, headers={"Origin": ORIGIN, "X-CSRF-Token": "csrfval"})
            seen[f"{method} {path}"] = res.status_code
            assert res.status_code < 500 or res.status_code in (501, 503), (
                method,
                path,
                res.status_code,
                res.text[:200],
            )
            ctype = res.headers.get("content-type", "")
            if ctype.startswith("application/json") and res.content:
                assert isinstance(res.json(), dict | list), (method, path)
    print("ROUTES", len(seen), sorted({v for v in seen.values()}), [k for k, v in seen.items() if v >= 500])
    assert len(seen) > 40, len(seen)
    # the routers this wave wired answer for real (not 404)
    for key in ("GET /api/v1/plugins", "GET /api/v1/proactive/status", "GET /api/v1/console/overview"):
        assert seen.get(key, 404) == 200, (key, seen.get(key))


def test_proactive_status_reports_the_bound_rituals_service(site):
    _app, cl, _rt = site
    body = cl.get("/api/v1/proactive/status").json()
    assert body["rituals_bound"] is True and body["digest"]["enabled"] in (True, False)


# ------------------------------------------------------------------------------------------------ the CLI
def _subcommands() -> list[str]:
    from personal_assistant.cli import build_parser

    p = build_parser()
    sub = next(a for a in p._actions if a.__class__.__name__ == "_SubParsersAction")
    return sorted(sub.choices)


def test_pa_help_lists_the_wired_commands():
    names = _subcommands()
    for want in ("plugins", "rituals", "proactive", "setup", "doctor", "advice", "console"):
        assert want in names, want


@pytest.mark.parametrize("name", _subcommands())
def test_every_pa_subcommand_has_help(name, tmp_path):
    env = {"PYTHONPATH": str(SRC), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "XDG_CONFIG_HOME": str(tmp_path / "c"),
           "XDG_DATA_HOME": str(tmp_path / "d"), "XDG_STATE_HOME": str(tmp_path / "s")}  # fmt: skip
    res = subprocess.run([sys.executable, "-m", "personal_assistant.cli", name, "--help"], capture_output=True,
                         text=True, timeout=60, env=env, check=False)  # fmt: skip
    assert res.returncode == 0, (name, res.stderr[-400:])
    assert "usage:" in res.stdout
