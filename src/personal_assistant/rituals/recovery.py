"""Recovery-gap nudge. OFF until the user enables it AND sets both thresholds; counts only, no titles.

Input is one number pair per day (`record_activity(day, last_hour, count)`): the hour of the last activity and how many
items were active, taken from the planner and focus counts that already exist locally. A day is "late" when its last
activity is at or after the user's hour. A streak is the unbroken run of late days ending today or yesterday; a day
with no activity, an early finish, or no data at all is a day off and ends it.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from personal_assistant.rituals.decisions import parse_date
from personal_assistant.rituals.models import MEDICAL_NOTE, RitualError, RitualSettings


class Recovery:
    def __init__(
        self, conn: sqlite3.Connection, settings: Callable[[], RitualSettings], today: Callable[[], date]
    ) -> None:
        self.conn, self.settings, self.today = conn, settings, today

    def record_activity(self, day: str, last_hour: int, count: int) -> None:
        d = parse_date(day, "day").isoformat()
        for v, name in ((last_hour, "hour"), (count, "count")):
            if isinstance(v, bool) or not isinstance(v, int):
                raise RitualError(f"{name} must be a whole number")
        if not 0 <= last_hour <= 23:
            raise RitualError("hour must be 0 to 23")
        if not 0 <= count <= 99_999:
            raise RitualError("count must be 0 or more")
        self.conn.execute(
            "INSERT INTO rit_activity(day,last_hour,count) VALUES(?,?,?) "
            "ON CONFLICT(day) DO UPDATE SET last_hour=excluded.last_hour, count=excluded.count",
            (d, last_hour, count),
        )

    def state(self, now: Any = None) -> dict[str, Any]:
        s = self.settings()
        configured = s.recovery_after_hour is not None and s.recovery_max_days is not None
        today = self.today()
        streak, start = 0, None
        if configured:
            assert s.recovery_after_hour is not None
            rows = {
                r["day"]: r
                for r in self.conn.execute(
                    "SELECT * FROM rit_activity WHERE day>=? AND day<=?",
                    ((today - timedelta(days=60)).isoformat(), today.isoformat()),
                )
            }

            def late(d: date) -> bool:
                r = rows.get(d.isoformat())
                return r is not None and r["count"] > 0 and r["last_hour"] >= s.recovery_after_hour

            end = (
                today
                if late(today)
                else today - timedelta(days=1)
                if late(today - timedelta(days=1))
                else None
            )
            if end is not None:
                d = end
                while late(d):
                    streak += 1
                    start = d.isoformat()
                    d -= timedelta(days=1)
        due = bool(
            s.recovery_enabled
            and configured
            and s.recovery_max_days is not None
            and streak >= s.recovery_max_days
        )
        return {
            "enabled": s.recovery_enabled,
            "configured": configured,
            "streak": streak,
            "streak_start": start,
            "due": due,
        }

    def text(self, streak: int, after_hour: int) -> str:
        return (
            f"You have worked past {after_hour:02d}:00 on {streak} days in a row. "
            "A day with nothing planned might be worth thinking about, if it suits you. " + MEDICAL_NOTE
        )
