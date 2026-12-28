"""ActivityWatch -> the recovery-gap nudge. Everything is opt-in (`PA_ACTIVITYWATCH=1` or `PA_ACTIVITYWATCH_URL`).

`sync_recovery` feeds `to_recovery_inputs(days)` into `Recovery.record_activity`, which upserts one row per day, so a day
synced twice is still one record. Only the user's AFK numbers come in (minutes and the hour of the last activity): the
window watcher is never read. A server that is off or odd is a state in the result, never an error.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from typing import Any

from personal_assistant.rituals.models import RitualError
from personal_assistant.sources.activitywatch import (
    ActivityWatchError,
    ActivityWatchSource,
    RecoveryRow,
    to_recovery_inputs,
)

DAYS = 14
NOT_CONFIGURED = "ActivityWatch is not turned on (set PA_ACTIVITYWATCH=1 or PA_ACTIVITYWATCH_URL)."


def _result(state: str, recorded: int = 0, message: str = "") -> dict[str, Any]:
    return {"state": state, "recorded": recorded, "message": message}


def sync_recovery(
    svc: Any, source: ActivityWatchSource | None, now: datetime, days: int = DAYS
) -> dict[str, Any]:
    """Record the last `days` local days of activity for the recovery nudge. Idempotent. Never raises for a down server."""
    src = source if source is not None else ActivityWatchSource.from_env()
    if src is None:
        return _result("not_configured", 0, NOT_CONFIGURED)
    return _record(svc, _fetch(src, now, days))


def _fetch(
    src: ActivityWatchSource, now: datetime, days: int = DAYS
) -> list[RecoveryRow] | ActivityWatchError:
    try:
        return to_recovery_inputs(src.client.activity_days(now, days))
    except ActivityWatchError as e:
        return e


def _record(svc: Any, rows: list[RecoveryRow] | ActivityWatchError) -> dict[str, Any]:
    if isinstance(rows, ActivityWatchError):
        return _result(rows.state or "down", 0, rows.message)
    try:
        for row in rows:
            svc.recovery.record_activity(row["day"], row["last_hour"], row["count"])
    except RitualError as e:
        return _result("bad_data", 0, str(e))
    return _result("ok" if rows else "empty", len(rows), f"{len(rows)} day(s) recorded")


async def refresh_daily(svc: Any, now: datetime) -> dict[str, Any]:
    """At most one successful refresh per local day (a failure is retried at the next call). Off unless opted in."""
    src = ActivityWatchSource.from_env()
    if src is None:
        return _result("not_configured", 0, NOT_CONFIGURED)
    day: date = now.astimezone(svc.tz).date()
    key = f"aw:{day.isoformat()}"
    if svc._sent(key):
        return _result("done_today")
    # only the HTTP read leaves the event loop: the database connection is shared, so its writes stay on the loop
    res = _record(svc, await asyncio.to_thread(_fetch, src, now))
    if res["state"] == "ok":
        svc._mark(key, day)
    return res


def doctor_row() -> dict[str, str]:
    """A `pa doctor` row: state and counts only (no URL, host or app name)."""
    src = ActivityWatchSource.from_env()
    if src is None:
        return {
            "name": "ActivityWatch",
            "status": "ok",
            "detail": "not configured (optional: PA_ACTIVITYWATCH=1)",
        }
    st = src.status()
    state = str(st.get("state", "down"))
    if state == "ok":
        return {
            "name": "ActivityWatch",
            "status": "ok",
            "detail": f"reachable, {st.get('days_with_data', 0)} day(s) with data",
        }
    return {"name": "ActivityWatch", "status": "warn", "detail": f"enabled but {state.replace('_', ' ')}"}
