# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""`pa proactive ...` and /api/v1/proactive, plus the user-only tools."""

from __future__ import annotations

import types
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.cli import main
from personal_assistant.data.db import connect
from personal_assistant.proactive.settings import load_settings
from personal_assistant.security.auth import CSRF_COOKIE, CSRF_HEADER, ORIGINS

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(paths, "config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    from personal_assistant.proactive import cli

    monkeypatch.setattr(
        cli,
        "_env",
        lambda: types.SimpleNamespace(
            momentum=types.SimpleNamespace(reminders=_reminders), business_hub=None, balance=None
        ),
    )


async def _reminders():
    # ten minutes ahead, but never past today's local midnight: the digest lists today's reminders only, so "+600 s"
    # after 23:50 IST was a time bomb
    now = datetime.now(IST)
    end_of_day = now.replace(hour=23, minute=59, second=0, microsecond=0)
    due = min(int(now.timestamp()) + 600, int(end_of_day.timestamp()))
    return [
        {
            "id": 1,
            "title": "Call the bank",
            "due_utc": due,
            "status": "pending",
        }
    ]


def test_status_defaults(capsys):
    assert main(["proactive", "status"]) == 0
    out = capsys.readouterr().out
    assert (
        "budget: 5 per day" in out
        and "digest: off" in out
        and "08:30" in out
        and "quiet hours: 22:00-07:00" in out
    )


def test_budget_digest_time_and_on_off_persist(capsys):
    assert main(["proactive", "budget", "3"]) == 0
    assert main(["proactive", "digest-time", "07:45"]) == 0
    assert main(["proactive", "digest", "on"]) == 0
    s = load_settings(connect(paths.db_path()))
    assert (s.budget_per_day, s.digest_time, s.digest_enabled) == (3, "07:45", True)
    assert main(["proactive", "digest", "off"]) == 0
    assert load_settings(connect(paths.db_path())).digest_enabled is False


@pytest.mark.parametrize(
    "argv",
    [["budget", "-1"], ["budget", "abc"], ["budget", "999"], ["digest-time", "25:61"], ["digest-time", "8"]],
)
def test_bad_values_are_rejected_with_a_plain_error(argv, capsys):
    try:
        code = main(["proactive", *argv])
    except SystemExit as e:  # argparse rejects a non-number
        code = e.code
    assert code not in (0, None)
    assert load_settings(connect(paths.db_path())).budget_per_day == 5


def test_preview_prints_the_digest_and_changes_nothing(capsys):
    assert main(["proactive", "preview"]) == 0
    out = capsys.readouterr().out
    assert "Call the bank" in out
    c = connect(paths.db_path())
    assert c.execute("SELECT COUNT(*) FROM announcements").fetchone()[0] == 0
    assert load_settings(c).digest_enabled is False


# ---- API
def _client(tmp_path):
    from personal_assistant.proactive.api import router

    conn = connect(tmp_path / "api.db")
    app = FastAPI()
    app.state.runtime = types.SimpleNamespace(
        conn=conn,
        env=types.SimpleNamespace(
            momentum=types.SimpleNamespace(reminders=_reminders), business_hub=None, balance=None
        ),
    )
    app.include_router(router)
    c = TestClient(app)
    c.cookies.set(CSRF_COOKIE, "tok")
    return c, conn


def test_api_status_and_preview(tmp_path):
    c, conn = _client(tmp_path)
    st = c.get("/api/v1/proactive/status").json()
    assert st["settings"]["budget_per_day"] == 5 and st["settings"]["digest_enabled"] is False
    assert st["used_today"] == 0 and st["quiet_hours"] == {"start": "22:00", "end": "07:00"}
    hdr = {"Origin": sorted(ORIGINS)[0], CSRF_HEADER: "tok"}
    r = c.post("/api/v1/proactive/preview", headers=hdr)
    assert r.status_code == 200 and "Call the bank" in r.json()["text"] and r.json()["word_count"] <= 120
    assert conn.execute("SELECT COUNT(*) FROM announcements").fetchone()[0] == 0  # read-only


def test_api_preview_needs_origin_and_csrf(tmp_path):
    c, _ = _client(tmp_path)
    assert c.post("/api/v1/proactive/preview").status_code == 403


def test_api_has_no_write_routes_for_settings(tmp_path):
    c, _ = _client(tmp_path)
    hdr = {"Origin": sorted(ORIGINS)[0], CSRF_HEADER: "tok"}
    for method in ("put", "patch", "post", "delete"):
        assert getattr(c, method)("/api/v1/proactive/status", headers=hdr).status_code in (404, 405)
    assert c.post("/api/v1/proactive/budget", headers=hdr, json={"budget": 1}).status_code == 404


# ---- tools
def test_tools_registered_with_the_right_visibility():
    from personal_assistant.tools.definitions import build_registry

    reg = build_registry()
    dig, bud = reg.get("proactive.digest"), reg.get("proactive.set_budget")
    assert dig is not None and bud is not None
    assert (
        dig.spec.tier.value == "read" and dig.spec.model_callable is False
    )  # the text is never sent to a model
    assert bud.spec.model_callable is False
    offered = {t.spec.name for t in reg.model_tools("linux")}
    assert "proactive.digest" not in offered and "proactive.set_budget" not in offered
