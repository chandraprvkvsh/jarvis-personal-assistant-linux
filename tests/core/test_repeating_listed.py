# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A repeating reminder that the Planner's service has not picked up yet is listed.

Seen live: "remind me every day at 21:36 to take a short walk" (approved), and a second later "snooze the short walk
reminder for 10 minutes" answered "I found no reminder like 'short walk reminder' today or tomorrow." The reminder
existed; the service makes its first occurrence within its 30 s tick, and until then `reminders` listed only one-off
reminders. Now a repeating reminder with no occurrence yet is listed at its first time (the recurrence's start), with
`id` None like a one-off, so the answer is the honest "has not been picked up ... yet".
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
    t = int(NOW.timestamp()) - 60

    def repeating(rid, title, start, *, active=1, rrule="FREQ=DAILY"):
        c.execute(
            "INSERT INTO recurrences(id, rrule, dtstart_local, tz, time_mode, created_utc) VALUES(?,?,?,?,?,?)",
            (rid, rrule, start, None, "floating", t),
        )
        c.execute(
            "INSERT INTO reminders(id,title,fire_local,tz,class,active,recurrence_id,created_utc) VALUES(?,?,?,?,?,?,?,?)",
            (rid, title, None, None, "explicit", active, rid, t),
        )

    repeating(1, "take a short walk", "2026-12-23T21:36")
    repeating(
        2, "weekly report", "2026-12-28T09:00", rrule="FREQ=WEEKLY;BYDAY=MO"
    )  # first time outside the window
    repeating(3, "switched off", "2026-12-23T20:00", active=0)
    repeating(4, "already running", "2026-12-20T08:00")
    c.execute(
        "INSERT INTO reminder_instances(id,reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(40,4,'k',?,?,?,?)",
        (
            "2026-12-24T08:00",
            "Asia/Kolkata",
            int(datetime(2026, 12, 24, 8, 0, tzinfo=TZ).timestamp()),
            "pending",
        ),
    )
    return MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:28663", db), tz="Asia/Kolkata")


async def test_a_new_repeating_reminder_is_listed_at_its_first_time(planner):
    rows = await planner.reminders(now=NOW)
    assert [(r["title"], r["due_local"], r["id"], r["status"]) for r in rows] == [
        ("take a short walk", "2026-12-23 21:36", None, "scheduled"),
        ("already running", "2026-12-24 08:00", 40, "pending"),
    ]


async def test_snoozing_it_before_the_service_picked_it_up_names_the_reminder(planner):
    class Mom:  # the adapter at the test's fixed time (resolve() asks for "now")
        async def reminders(self):
            return await planner.reminders(now=NOW)

    class Env:
        momentum = Mom()

    m = router.route("snooze the short walk reminder for 10 minutes", today=NOW.date(), now=NOW)
    res = await router.resolve(m, Env())
    # it is no longer refused: the snooze tool is given the reminder itself and the Planner creates its next
    # occurrence the way its clock would, then snoozes that
    assert isinstance(res, router.Match) and res.tool == "momentum.snooze_reminder", res
    assert res.args == {"option": "10m", "reminder_id": 1} and res.extra["title"] == "take a short walk"


async def test_a_listed_occurrence_says_whether_its_reminder_repeats(planner):
    """A cancel must know (one card would only dismiss the next occurrence of a repeating reminder)."""
    rows = await planner.reminders(now=NOW)
    assert [(r["title"], r.get("repeats")) for r in rows if r["id"] is not None] == [
        ("already running", True)
    ]
