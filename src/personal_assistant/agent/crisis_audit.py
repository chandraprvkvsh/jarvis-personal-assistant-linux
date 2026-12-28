"""Crisis audit trail: one ids-only `crisis.shown` row in the append-only audit log for every crisis card shown.

The row holds the surface (chat|voice|quick|digest), the pattern FAMILY id (agent/crisis.py `FAMILIES`), the writing
system (latin|devanagari|mixed|other) and the timestamp. Never the text, a phrase, a length or a hash of it. `pa audit
crisis` shows counts per day and surface so the user can see how often the card fires.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from datetime import UTC, datetime

from personal_assistant.agent import crisis

EVENT = "crisis.shown"
REPEAT_EVENT = (
    "crisis.repeated"  # the gentle check again for a sign-off: not a new card, never extends the window
)
SURFACES = ("chat", "voice", "quick", "digest")


def record(
    conn: sqlite3.Connection, surface: str, text: str, *, family: str | None = None, repeat: bool = False
) -> None:
    """Best effort: an audit failure never stops the card. `family` overrides the pattern family (one of FAMILIES).
    `repeat`: the check shown again for a sign-off, kept out of `counts` and `recent`."""
    from personal_assistant.data.db import audit

    try:
        audit(
            conn,
            "system",
            REPEAT_EVENT if repeat else EVENT,
            outcome="shown",
            detail={
                "surface": surface if surface in SURFACES else "chat",
                "family": family if family in crisis.FAMILIES else crisis.crisis_family(text),
                "script": crisis.text_script(text),
            },
        )
    except Exception:  # noqa: BLE001, S110 - the card matters more than its audit row
        pass


def counts(conn: sqlite3.Connection, since_ts: int) -> list[tuple[str, str, int]]:
    """(UTC day, surface, count), oldest day first."""
    c: Counter[tuple[str, str]] = Counter()
    for r in conn.execute(
        "SELECT ts, detail_json FROM audit_log WHERE event=? AND ts>=? ORDER BY ts", (EVENT, since_ts)
    ):
        try:
            surface = str(json.loads(r[1] or "{}").get("surface", "chat"))
        except ValueError:
            surface = "chat"
        day = datetime.fromtimestamp(int(r[0]), UTC).strftime("%Y-%m-%d")
        c[(day, surface if surface in SURFACES else "chat")] += 1
    return [(d, s, n) for (d, s), n in sorted(c.items())]


def recent(conn: sqlite3.Connection) -> bool:
    """A crisis card or gentle check was shown to the user within `crisis.STAY_WINDOW_S`, in ANY conversation and on any
    surface (chat, voice, quick). Fails closed: when that cannot be read, the answer is yes. A digest row is not the
    user's own words and does not count. Nor does a repeat for a sign-off: the window runs from the last real card."""
    since = int(time.time()) - crisis.STAY_WINDOW_S
    try:
        if conn.execute(
            "SELECT 1 FROM messages WHERE role='system_note' AND content=? AND created_utc>=? LIMIT 1",
            (crisis.CARD_NOTE, since),
        ).fetchone():
            return True
        rows = conn.execute(
            "SELECT detail_json FROM audit_log WHERE event=? AND ts>=?", (EVENT, since)
        ).fetchall()
        return any(json.loads(r[0] or "{}").get("surface") != "digest" for r in rows)
    except Exception:  # noqa: BLE001 - unknown means recent: a cheerful reply is the worse mistake
        return True


def format_counts(rows: list[tuple[str, str, int]]) -> str:
    if not rows:
        return "No crisis cards shown in this period."
    out = ["day         " + "  ".join(f"{s:>6}" for s in SURFACES) + "   total"]
    days: dict[str, dict[str, int]] = {}
    for d, s, n in rows:
        days.setdefault(d, {})[s] = n
    for d, per in days.items():
        out.append(
            f"{d}  " + "  ".join(f"{per.get(s, 0):>6}" for s in SURFACES) + f"   {sum(per.values()):>5}"
        )
    return "\n".join(out)


def since_days(days: int, now: float | None = None) -> int:
    return int((time.time() if now is None else now) - days * 86400)
