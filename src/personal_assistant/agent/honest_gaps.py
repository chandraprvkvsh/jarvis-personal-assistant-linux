"""Fixed honest answers for questions nothing here can answer or do.

Left to the other paths these got a money total for "time on distractions this week", a made-up offer to hold reminders
(only the spoken "quiet for an hour" does that) and a promise to queue a deal stage change (no such tool). No model, no data, nothing written.
Whole sentences only, so a log, a second request or anything else said with them stays with the path that owned it.
It runs after the crisis card and the gentle check (agent/loop.py).
"""

from __future__ import annotations

import re

from personal_assistant.agent.app_reads import MAX_CHARS, norm

DISTRACTION_PERIOD = (
    "I don't have a distraction total for that period: from here I can't add up more than today. "
    "Focus Shield's own pages are the place to check."
)
NO_DND = 'Nothing was changed: typed chat can\'t hold reminders. To do that, say "quiet for an hour" to Jarvis by voice.'
NO_COMPUTER_USE = (
    "I can't use the mouse, keyboard or screen, so nothing was done. Freefall does that: open it from its icon and tell "
    "it the task. That turns me off until you turn Jarvis on again."
)
NO_STAGE_CHANGE = "I can't change a deal's stage from here. Nothing was changed: move it in Business Hub."

_PERIOD = (
    r"(?:(?:this|last|past) (?:week|month|year)|(?:in |over )?the (?:last|past) (?:week|month|\d{1,3} days))"
)
_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^how (?:much time|long|many (?:minutes|hours)) (?:did|have) i (?:spend|spent|lose|lost|waste|wasted) "
            rf"(?:on |to )?distractions? {_PERIOD}$"
        ),
        DISTRACTION_PERIOD,
    ),
    (
        re.compile(
            r"^(?:do not disturb(?: me)?|(?:turn|switch|put) (?:on )?do not disturb(?: mode)?(?: on)?)"
            r"(?: for (?:an?|one|two|three|\d{1,3}) (?:hours?|minutes?|mins?))?$"
        ),
        NO_DND,
    ),
    (
        # Freefall is a separate app and gets no tasks from here
        re.compile(
            r"^(?:(?:hey|ok|okay|please|can you|could you|jarvis) ){0,4}(?:use|control|take over) (?:the|my|this) "
            r"(?:computer|laptop|desktop|pc|screen|mouse)(?: (?:to|and) .+)?$"
        ),
        NO_COMPUTER_USE,
    ),
    (
        re.compile(
            r"^(?:move|shift|push|advance) (?!(?:my|this|that|it) )[\w' ]{2,40}? (?:deal )?to (?:the )?"
            r"(?:lead|contacted|qualified|demo|pilot|proposal|negotiation|won|lost) stage$"
        ),
        NO_STAGE_CHANGE,
    ),
)


def answer(text: str) -> str | None:
    """The fixed words for one of these sentences, or None."""
    if not text or len(text) > MAX_CHARS:
        return None
    t = norm(text)
    return next((reply for rx, reply in _RULES if rx.match(t)), None)
