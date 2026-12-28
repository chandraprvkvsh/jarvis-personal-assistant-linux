"""Proactive speech etiquette. The assistant may speak first only for reminders and briefings (and the two P0
emergency kinds), always through the announcer's interruption budget (announce/service.py, proactive/). Everything else
it used to say aloud goes to the desktop notification instead. It waits while another app holds the microphone (the
owner is dictating), and after speaking it opens the follow-up window ("Snooze or done?") for a reply.
"""

from __future__ import annotations

from typing import Any

SPEAK_FIRST_KINDS = frozenset(
    {
        "reminder.due",
        "plan.checkin",  # a scheduled time block starting: a reminder from the user's own plan
        "deadline.application",
        "briefing.daily",
        "briefing.spoken",
        "proactive.digest",
        "digest",
        "system.error",  # P0
        "safety.alert",  # P0
        "test",  # `pa announce test`
    }
)
REPLY_PROMPT = {
    "reminder.due": "Snooze or done?",
    "plan.checkin": "Start now, or snooze?",
    "deadline.application": "Snooze or done?",
}


def may_speak_first(kind: str) -> bool:
    return kind in SPEAK_FIRST_KINDS


def reply_prompt(kind: str) -> str | None:
    return REPLY_PROMPT.get(kind)


def dictating(session: Any) -> bool:
    """The voice client reported that another app holds the microphone (Vocalinux dictation and friends)."""
    caps = getattr(session, "client_caps", None) or {}
    return caps.get("dictating") is True


def with_prompt(line: str, kind: str) -> str:
    """Append the short reply prompt unless the line already ends with one (the announcer's own footer)."""
    p = reply_prompt(kind)
    if not p:
        return line
    low = line.lower()
    if "snooze" in low and ("done" in low or "start" in low):
        return line
    return f"{line.rstrip()} {p}"
