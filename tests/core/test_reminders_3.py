# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "What reminders do I have tomorrow?" answered "No reminders" although three existed.

`MomentumAdapter.reminders` read only `reminder_instances`, which the Planner's reminder service (`momentum daemon`)
fills. Reminders added through the direct route live in `reminders` until that service materialises them, and
a console-started Planner runs no such service. The read path now returns what WILL fire: materialised instances plus
active one-off reminders that have no instance yet, each with its due time in the user's time zone, from an hour ago
through the end of tomorrow. The digest, the briefing and the evening counts read the same path.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.agent import router
from personal_assistant.proactive.digest import DigestSources, build_digest

pytestmark = pytest.mark.anyio
TZ = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 23, 10, 0, tzinfo=TZ)
FIX = Path(__file__).parent.parent / "fixtures" / "schemas"


@pytest.fixture
def planner(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "momentum.db"
    c = sqlite3.connect(db, isolation_level=None)
    for f in sorted((FIX / "momentum").glob("*.sql")):
        c.executescript(f.read_text())
    c.execute("PRAGMA user_version=2")
    t = int(NOW.timestamp()) - 86400

    def rem(rid, title, fire, *, active=1, tz="Asia/Kolkata", rec=None):
        if rec is not None:
            c.execute(
                "INSERT INTO recurrences(id, rrule, dtstart_local, tz) VALUES(?,?,?,?)",
                (rec, "FREQ=DAILY", fire, tz),
            )
        c.execute(
            "INSERT INTO reminders(id,title,fire_local,tz,class,active,recurrence_id,created_utc) VALUES(?,?,?,?,?,?,?,?)",
            (rid, title, fire, tz, "explicit", active, rec, t),
        )

    rem(1, "call the investor", "2026-12-23T18:00")
    rem(2, "send the deck to Ravi", "2026-12-24T10:30")
    rem(3, "dentist ko call karna hai", "2026-12-24T09:00")
    rem(4, "too far", "2026-12-26T09:00")
    rem(5, "switched off", "2026-12-24T09:00", active=0)
    rem(6, "long gone", "2026-12-22T09:00")
    rem(7, "bad time", "not-a-time")
    rem(8, "materialised", "2026-12-23T12:00")
    c.execute(
        "INSERT INTO reminder_instances(id,reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(40,8,'k',?,?,?,?)",
        (
            "2026-12-23T12:00",
            "Asia/Kolkata",
            int(datetime(2026, 12, 23, 12, 0, tzinfo=TZ).timestamp()),
            "pending",
        ),
    )
    return MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:28913", db), tz="Asia/Kolkata")


async def test_reminders_without_an_instance_are_listed_with_local_times(planner):
    rows = await planner.reminders(now=NOW)
    got = [(r["title"], r["due_local"], r["id"]) for r in rows]
    assert got == [
        ("materialised", "2026-12-23 12:00", 40),
        ("call the investor", "2026-12-23 18:00", None),
        ("dentist ko call karna hai", "2026-12-24 09:00", None),
        ("send the deck to Ravi", "2026-12-24 10:30", None),
    ]
    by = {r["title"]: r for r in rows}
    assert by["call the investor"]["due_utc"] == int(datetime(2026, 12, 23, 18, 0, tzinfo=TZ).timestamp())
    assert by["call the investor"]["reminder_id"] == 1 and by["call the investor"]["status"] == "scheduled"
    assert by["materialised"]["reminder_id"] == 8 and by["materialised"]["status"] == "pending"


async def test_a_materialised_reminder_is_not_listed_twice(planner):
    rows = await planner.reminders(now=NOW)
    assert [r["title"] for r in rows].count("materialised") == 1


async def test_tomorrow_late_evening_is_inside_the_window(planner):
    rows = await planner.reminders(now=NOW.replace(hour=23, minute=50))
    assert "send the deck to Ravi" in [r["title"] for r in rows]


async def test_snoozing_a_reminder_the_service_has_not_picked_up_names_the_reminder(planner):
    class Env:
        momentum = planner

    m = router.route("snooze the dentist reminder for 1h", today=NOW.date(), now=NOW)
    planner_rows = await planner.reminders(now=NOW)
    assert any(r["id"] is None for r in planner_rows)

    class Mom:
        async def reminders(self):
            return [r for r in planner_rows if r["id"] is None]

    class Env2:
        momentum = Mom()

    res = await router.resolve(m, Env2())
    # no longer refused ("... cannot be snoozed"): the snooze tool gets the reminder itself and has the Planner
    # create its occurrence first (tests/core/test_reminder_unpicked.py)
    assert isinstance(res, router.Match) and res.tool == "momentum.snooze_reminder"
    assert (
        res.args == {"option": "1h", "reminder_id": 3} and res.extra["title"] == "dentist ko call karna hai"
    )


async def test_the_digest_counts_todays_reminders(planner):
    rows = await planner.reminders(now=NOW)
    d = build_digest(NOW.timestamp(), DigestSources(tz=TZ, tasks=[], reminders=rows, blocks=[]))
    assert "looks clear" not in d.text
    assert "call the investor" in d.text


async def test_earlier_today_counts_for_the_day_but_is_not_the_next_one(planner):
    rows = await planner.reminders(now=NOW.replace(hour=19))
    assert [r["title"] for r in rows][:2] == ["materialised", "call the investor"]
    assert {r["title"]: r["status"] for r in rows}["call the investor"] == "not_delivered"
