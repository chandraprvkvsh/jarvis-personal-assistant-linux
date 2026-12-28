"""Proactive but quiet: two extra announcer candidates and the voice switch for every proactive kind.

- `assist.overdue`: ONE gentle check-in per task when a HIGH-priority task has been overdue two days or more, inside work
  hours (not before 10:00, not after the user's work end). Keyed by task and due date, so it is said once, not daily.
- `assist.focus_soon`: "your 3 pm focus block starts in 5 minutes", for Planner time blocks that are focus / deep work,
  between 4 and 6 minutes before the start. Keyed by block and day.

Both are ordinary announcer candidates: the announcer's budget, quiet hours, DND, meeting and stale rules decide whether
and how they are delivered (proactive/policy.py: assist.focus_soon is P1, assist.overdue P2). Lines are templates built
from a sanitised title (announce/text.speakable); no model writes them.

`set_topic` turns a topic's kinds off or on in the announcer settings ("stop nudging me about overdue tasks").
Owner-set reminders are deliberately not a topic: they are the user's own, cancelled in the Planner.
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta
from typing import Any

from personal_assistant.agent.assist.intents import TOPICS

OVERDUE_KIND = "assist.overdue"
FOCUS_KIND = "assist.focus_soon"
OVERDUE_DAYS = 2
FOCUS_LEAD_S = (4 * 60, 6 * 60)
_FOCUS_WORDS = ("focus", "deep work", "deep-work", "deepwork")
_TOPIC_WORDS = {
    "overdue": "check-ins about overdue tasks", "focus": "focus block alerts", "briefing": "morning briefings",
    "gym": "gym nudges", "outreach": "outreach nudges", "followups": "follow-up nudges", "tomorrow": "tomorrow suggestions",
}  # fmt: skip


def set_topic(conn: sqlite3.Connection, topic: str, *, on: bool, now: int) -> str:
    if topic not in TOPICS:
        names = ", ".join(_TOPIC_WORDS[t] for t in TOPICS)
        return f"Which nudges? I can turn these on or off: {names}."
    from personal_assistant.announce.store import load_settings, save_settings

    s = load_settings(conn)
    for kind in TOPICS[topic][0]:
        s.kinds[kind] = on
    save_settings(conn, s, now)
    what = _TOPIC_WORDS[topic]
    if on:
        return f"Okay, {what} are back on."
    return f"Okay, no more {what}. Say 'turn on {what}' to bring them back."


def _hm(s: str) -> int:
    h, _, m = s.partition(":")
    return int(h) * 60 + int(m or 0)


async def overdue(
    env: Any, conn: sqlite3.Connection, now: float, local: datetime, work: tuple[str, str]
) -> list[Any]:
    from personal_assistant.announce import text
    from personal_assistant.announce.models import Candidate

    minute = local.hour * 60 + local.minute
    if not max(_hm(work[0]), 10 * 60) <= minute < _hm(work[1]):
        return []
    out = []
    today = local.date()
    for t in await env.momentum.tasks(50):
        try:
            due = date.fromisoformat(str(t.get("due_date") or "")[:10])
        except ValueError:
            continue
        if int(t.get("priority") or 2) != 1 or (today - due).days < OVERDUE_DAYS:
            continue
        name = text.public_title(str(t.get("title", "")), 6)
        line = (f"Gentle check-in: {name} has waited a couple of days. Move it, or give it twenty minutes?"
                if name else "Gentle check-in: a high-priority task has waited a couple of days.")  # fmt: skip
        end = datetime.combine(today, datetime.min.time(), local.tzinfo) + timedelta(minutes=_hm(work[1]))
        out.append(
            Candidate(
                key=f"{OVERDUE_KIND}:{int(t['id'])}:{due.isoformat()}", kind=OVERDUE_KIND, importance=2, line=line,
                generic_line="Gentle check-in: a high-priority task has waited a couple of days.", due_utc=now,
                expires_utc=end.timestamp(), names=True, detail=line,
            )
        )  # fmt: skip
        if len(out) >= 1:  # one at a time; the next one only after this one is done or expired
            break
    return out


async def focus_soon(env: Any, now: float, local: datetime) -> list[Any]:
    from personal_assistant.announce import text
    from personal_assistant.announce.models import Candidate

    out = []
    day = local.date()
    for b in await env.momentum.time_blocks_today():
        title = str(b.get("title") or "")
        kind = str(b.get("kind") or "")
        if not any(w in f"{kind} {title}".lower() for w in _FOCUS_WORDS):
            continue
        try:
            st = datetime.combine(
                day, datetime.strptime(str(b.get("start_local", ""))[-5:], "%H:%M").time(), local.tzinfo
            )
        except ValueError:
            continue
        lead = st.timestamp() - now
        if not FOCUS_LEAD_S[0] <= lead <= FOCUS_LEAD_S[1]:
            continue
        h = st.hour % 12 or 12
        clock = f"{h}{'' if st.minute == 0 else f':{st.minute:02d}'} {'am' if st.hour < 12 else 'pm'}"
        name = text.public_title(title, 6)
        line = f"Your {clock} focus block starts in 5 minutes" + (f": {name}." if name else ".")
        out.append(
            Candidate(
                key=f"{FOCUS_KIND}:{b.get('id')}:{day.isoformat()}", kind=FOCUS_KIND, importance=2, line=line,
                generic_line=f"Your {clock} focus block starts in 5 minutes.", due_utc=now, expires_utc=st.timestamp(),
                names=True, detail=line,
            )
        )  # fmt: skip
    return out
