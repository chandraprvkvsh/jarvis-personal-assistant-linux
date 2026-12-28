"""The user's planning preferences: one `settings` row (`assist`, no migration), with the profile as a fallback.

Work hours come from the row when set, else from the Planner profile's routines/constraints text ("I work 10 to 7",
"work hours 9:30-18:00"), else 09:00-18:00. The first name comes from the row, else the profile identity ("My name is
Asha", "I'm Asha"). Humour is off by default. `nudges_off` lists the proactive kinds the user turned off by voice.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

KEY = "assist"
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_NAME = re.compile(r"^[A-Za-z][A-Za-z'\-]{0,29}$")


class AssistPrefs(BaseModel):
    first_name: str | None = None
    work_start: str = "09:00"
    work_end: str = "18:00"
    lunch: str | None = "13:00"
    lunch_min: int = Field(default=45, ge=0, le=120)
    focus_min: int = Field(default=90, ge=30, le=240)
    humour: bool = False
    nudges_off: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("work_start", "work_end")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        if not _HHMM.match(v):
            raise ValueError("HH:MM")
        return v

    @field_validator("first_name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v if _NAME.match(v) else None


def _get(conn: sqlite3.Connection) -> dict[str, Any]:
    try:
        r = conn.execute("SELECT value_json FROM settings WHERE key=?", (KEY,)).fetchone()
        v = json.loads(r[0]) if r else {}
    except (sqlite3.Error, ValueError, TypeError):
        return {}
    return v if isinstance(v, dict) else {}


def save(conn: sqlite3.Connection, patch: dict[str, Any], now: int) -> AssistPrefs:
    cur = {**_get(conn), **patch}
    new = AssistPrefs.model_validate(cur)  # raises on a bad value: nothing written
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET "
        "value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (KEY, json.dumps(new.model_dump(mode="json", exclude_unset=False)), now),
    )
    return new


# "work 10 to 7", "work hours 9:30-18:00", "working hours are 10am to 7pm"
_WORK = re.compile(
    r"\bwork(?:ing)?(?: hours)?(?: are| is)?(?: from)? (\d{1,2})(?:[:.](\d{2}))? ?(am|pm)? ?(?:to|-|until|till) ?"
    r"(\d{1,2})(?:[:.](\d{2}))? ?(am|pm)?\b",
    re.I,
)
_IDENT = re.compile(r"\b(?i:my name is|i am|i'm|call me) ([A-Z][a-z'\-]{1,29})\b")
_NOT_NAMES = frozenset({"A", "Building", "Working", "Founder", "The", "Not", "Trying", "Based", "Currently"})


def _hm(h: str, m: str | None, ap: str | None, *, end: bool) -> str | None:
    hh = int(h)
    if ap:
        hh = hh % 12 + (12 if ap.lower() == "pm" else 0)
    elif end and hh <= 9:
        hh += 12  # "10 to 7": seven in the evening
    if not 0 <= hh <= 23:
        return None
    return f"{hh:02d}:{int(m or 0):02d}"


def from_profile(sections: list[tuple[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, body in sections:
        if name in {"routines", "constraints", "identity", "commitments"} and "work_start" not in out:
            m = _WORK.search(body)
            if m:
                s = _hm(m.group(1), m.group(2), m.group(3), end=False)
                e = _hm(m.group(4), m.group(5), m.group(6), end=True)
                if s and e and s < e:
                    out["work_start"], out["work_end"] = s, e
        if name == "identity" and "first_name" not in out:
            n = _IDENT.search(body)
            if n and n.group(1) not in _NOT_NAMES:
                out["first_name"] = n.group(1)
    return out


async def load(assistant: Any) -> AssistPrefs:
    base: dict[str, Any] = {}
    prof = getattr(assistant, "profile", None)
    if prof is not None:
        try:
            base = from_profile(await prof.sections())
        except Exception:  # noqa: BLE001 - the profile is optional
            base = {}
    stored = _get(assistant.conn)
    try:
        return AssistPrefs.model_validate({**base, **stored})
    except ValidationError:
        try:
            return AssistPrefs.model_validate(base)
        except ValidationError:
            return AssistPrefs()
