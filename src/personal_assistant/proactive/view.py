"""Read-only views shared by the CLI, the API and the tools: status and a digest preview. Nothing here writes."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

from personal_assistant.announce.store import load_settings as load_announce_settings
from personal_assistant.config import user_tz
from personal_assistant.proactive import delivery
from personal_assistant.proactive.digest import Digest, build_digest
from personal_assistant.proactive.gate import ProactiveGate
from personal_assistant.proactive.policy import HELD_REASON
from personal_assistant.proactive.settings import load_settings, quiet_hours
from personal_assistant.proactive.sources import gather


def status(conn: sqlite3.Connection, now: float | None = None) -> dict[str, Any]:
    t = time.time() if now is None else now
    tz = user_tz()
    s = load_settings(conn)
    used = ProactiveGate(conn, lambda: t, tz).used_today(t)
    row = conn.execute("SELECT state FROM announcements WHERE key=?", (delivery.key_for(t, tz),)).fetchone()
    held = conn.execute(
        "SELECT COUNT(*) FROM announcements WHERE state='suppressed' AND reason LIKE ? AND first_seen_utc>=?",
        (HELD_REASON + "%", int(t - 36 * 3600)),
    ).fetchone()[0]
    qs, qe = quiet_hours(conn)
    return {
        "settings": s.model_dump(mode="json"),
        "quiet_hours": {"start": qs, "end": qe},  # the existing briefing setting; change it there
        "used_today": used,
        "budget_remaining": max(0, s.budget_per_day - used),
        "digest": {
            "enabled": s.digest_enabled,
            "time": s.digest_time,
            "today_state": row["state"] if row else None,
        },
        "held_for_digest": int(held),
        "rituals_bound": rituals_bound(),
    }


def rituals_bound() -> bool:
    from personal_assistant import rituals

    return rituals.bound() is not None


async def preview(conn: sqlite3.Connection, env: Any, now: float | None = None) -> Digest:
    """Compose a digest without storing, speaking or sending anything."""
    t = time.time() if now is None else now
    a = load_announce_settings(conn)
    src = await gather(
        env, t, user_tz(), conn=conn, speak_balance=a.speak_balance,
        speak_private=a.speak_balance and a.speak_balance_private, mark=False,
    )  # fmt: skip
    d = build_digest(t, src)
    if d.guard is not None:  # shown on the user's screen: the ids-only audit row
        from personal_assistant.proactive import guard

        guard.record(conn, guard.Hit(d.guard, d.guard_family or "unknown", d.guard_script or "other"))  # type: ignore[arg-type]
    return d


def digest_json(d: Digest) -> dict[str, Any]:
    return {
        "day": d.day, "text": d.text, "generic_text": d.generic_text, "word_count": d.word_count,
        "sections": [name for name, _ in d.sections], "empty": d.empty, "skipped": dict(d.skipped),
    }  # fmt: skip
