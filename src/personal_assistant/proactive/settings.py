"""Proactive-policy settings and the small per-day state, kept in the existing `settings` table (no migration).

`proactive`        the user's switches: daily budget, digest on/off, digest time. Owner-only (CLI and API), never a model tool.
`proactive_state`  today's budget use: {"day": "YYYY-MM-DD" (local), "keys": [announcement keys that spent a slot]}.

Quiet hours are NOT a setting here. The one existing setting (the `briefing` key: quiet_start / quiet_end) is read through
`quiet_hours`, so there is exactly one place to change them.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from pydantic import BaseModel, Field, field_validator

SETTINGS_KEY = "proactive"
STATE_KEY = "proactive_state"
DEFAULT_QUIET = ("22:00", "07:00")  # same defaults as the `briefing` setting (a test keeps them equal)
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class ProactiveSettings(BaseModel):
    budget_per_day: int = Field(
        default=5, ge=0, le=50
    )  # unsolicited announcements per local day; P0 is exempt
    digest_enabled: bool = False  # off until the user turns it on
    digest_time: str = "08:30"  # local

    @field_validator("digest_time")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        if not _HHMM.match(v):
            raise ValueError("digest_time must be HH:MM (24 hour)")
        return v


def _get(conn: sqlite3.Connection, key: str) -> dict[str, Any]:
    r = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    if not r:
        return {}
    try:
        v = json.loads(r["value_json"])
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def _put(conn: sqlite3.Connection, key: str, value: dict[str, Any], now: int) -> None:
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (key, json.dumps(value), now),
    )


def load_settings(conn: sqlite3.Connection) -> ProactiveSettings:
    try:
        return ProactiveSettings.model_validate(_get(conn, SETTINGS_KEY))
    except ValueError:
        return ProactiveSettings()  # a damaged row never breaks the announcer: defaults (digest off)


def save_settings(conn: sqlite3.Connection, s: ProactiveSettings, now: int) -> None:
    _put(conn, SETTINGS_KEY, s.model_dump(mode="json"), now)


def update_settings(conn: sqlite3.Connection, now: int, **patch: Any) -> ProactiveSettings:
    """Validate and store a change; raises ValueError on a bad value (nothing is written then)."""
    cur = load_settings(conn).model_dump()
    cur.update({k: v for k, v in patch.items() if v is not None})
    new = ProactiveSettings.model_validate(cur)
    save_settings(conn, new, now)
    return new


def load_state(conn: sqlite3.Connection) -> dict[str, Any]:
    d = _get(conn, STATE_KEY)
    keys = d.get("keys")
    return {"day": str(d.get("day", "")), "keys": [str(k) for k in keys] if isinstance(keys, list) else []}


def save_state(conn: sqlite3.Connection, state: dict[str, Any], now: int) -> None:
    _put(conn, STATE_KEY, state, now)


def quiet_hours(conn: sqlite3.Connection) -> tuple[str, str]:
    """The user's quiet hours: the existing `briefing` setting, with its defaults."""
    b = _get(conn, "briefing")
    return str(b.get("quiet_start", DEFAULT_QUIET[0])), str(b.get("quiet_end", DEFAULT_QUIET[1]))
