# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The read path the announcer and the console use to see what FIRED (Planner schema fixture, read-only)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter

pytestmark = pytest.mark.anyio
TZ = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 23, 10, 0, tzinfo=TZ)
FIX = Path(__file__).parent.parent / "fixtures" / "schemas"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    p = tmp_path / "momentum.db"
    c = sqlite3.connect(p, isolation_level=None)
    for f in sorted((FIX / "momentum").glob("*.sql")):
        c.executescript(f.read_text())
    c.execute("PRAGMA user_version=2")
    t = int(NOW.timestamp())
    for rid, title in [
        (1, "claimed one"),
        (2, "delivered one"),
        (3, "acked one"),
        (4, "yesterday"),
        (5, "old"),
    ]:
        c.execute(
            "INSERT INTO reminders(id,title,fire_local,tz,class,active,created_utc) VALUES(?,?,?,?,?,?,?)",
            (rid, title, "2026-12-23T09:00", "Asia/Kolkata", "explicit", 1, t - 86400 * 3),
        )
    rows = [(1, t - 60, "claimed"), (2, t - 600, "delivered"), (3, t - 300, "acknowledged"),
            (4, t - 14 * 3600, "delivered"), (5, t - 30 * 3600, "missed")]  # fmt: skip
    for rid, due, status in rows:
        c.execute(
            "INSERT INTO reminder_instances(reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(?,?,?,?,?,?)",
            (rid, "once", "x", "Asia/Kolkata", due, status),
        )
    c.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES('daemon_heartbeat_utc',?,?)",
        (json.dumps(t - 20), t),
    )
    c.close()
    return MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:28913", p), tz="Asia/Kolkata")


async def test_claimed_instances_are_in_the_read_path(db):
    titles = [r["title"] for r in await db.reminders(now=NOW)]
    assert "claimed one" in titles and "delivered one" in titles and "acked one" not in titles


async def test_due_since_reaches_back_past_midnight_and_skips_handled(db):
    rows = await db.due_since(int(NOW.timestamp()) - 24 * 3600, now=NOW)
    assert [r["title"] for r in rows] == ["yesterday", "delivered one", "claimed one"]
    assert all(r["reminder_id"] for r in rows) and all("due_local" in r for r in rows)


async def test_reminder_clock_age_reads_the_daemon_heartbeat(db):
    age = await db.reminder_clock_age(now=NOW)
    assert age == pytest.approx(20.0)


async def test_reminder_clock_age_is_none_without_a_heartbeat(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    p = tmp_path / "m.db"
    c = sqlite3.connect(p, isolation_level=None)
    for f in sorted((FIX / "momentum").glob("*.sql")):
        c.executescript(f.read_text())
    c.close()
    assert (
        await MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:28913", p)).reminder_clock_age() is None
    )
