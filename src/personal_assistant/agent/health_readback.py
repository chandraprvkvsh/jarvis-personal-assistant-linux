"""Questions that ask Jarvis to read logged health entries back ("how many runs did I do this
week?", "what did I eat today?") get one fixed, honest answer, with no model call and no tool call.

Why fixed: health entries (activity, food, sleep, mood) live in Vitalis, and Jarvis never reads them back out in chat
(agent/prompt.py, the health rule). Before this, the model had no tool for it, answered anyway, and the invented-items
guard replaced that with "I could not look that up just now", which reads like an outage. Gym time (the Work app's life
log) and deep work (Planner Balance) are not health entries and are not matched here.

Patterns are anchored, single-spaced (the caller collapses whitespace) and bounded: linear on any input (tests/redos).
"""

from __future__ import annotations

import re

READBACK = (
    "I don't read health entries back out in chat, and runs, walks, workouts, steps and meals are logged in Vitalis as "
    "health entries. You can see them on the Vitalis page."
)

_F = re.IGNORECASE
_THING = (
    r"(?:runs?|jogs?|walks?|workouts?|swims?|rides?|cycling rides?|yoga sessions?|exercise sessions?|km|kms|"
    r"kilomet(?:er|re)s?|miles|steps|calories|meals)"
)
_DID = (
    r"(?:did|have) i (?:do|done|go on|gone on|go for|gone for|run|ran|walk|walked|log|logged|have|had|eat|eaten|burn|"
    r"burned|burnt|take|taken|complete|completed|swim|swam|cycle|cycled)"
)
_WHEN = r"(?: (?:today|yesterday|this week|last week|this month|last month|so far|in total))?"
_ASKS = (
    re.compile(rf"^(?:how many|how much|count of|total|number of) {_THING} {_DID}{_WHEN}$", _F),
    re.compile(rf"^what (?:did i eat|have i eaten|did i have to eat){_WHEN}$", _F),
    re.compile(rf"^(?:show|list|tell me|read out|read) (?:me )?(?:all )?my {_THING}{_WHEN}$", _F),
    re.compile(
        r"^(?:is hafte|iss hafte|aaj|kal|is mahine) kitn[ae] (?:runs?|walks?|workouts?|km) (?:kiye|kiya|kari|kare)$",
        _F,
    ),
)


# "how's my sleep trend", "meri neend kaisi chal rahi hai". Vitalis has Trends and
# Summaries pages; Jarvis has no tool that reads logged health entries (the rule above), so the model answered these
# from nothing, and the Hinglish form was taken for a sleep LOG. One fixed pointer instead: no model, no tool, no number.
# Only questions that name a trend, pattern, history or stats of the user's own record are matched. "How did I sleep
# this week" stays with the Vitalis route (its gate, consent and counts), "how can I improve my sleep" is advice, and
# "I slept badly" is a log or a wish to talk.
TRENDS = (
    "I don't read health entries or trends back out in chat. Your sleep, mood, activity and food trends are on the "
    "Trends and Summaries pages in Vitalis."
)
_HT = r"(?:sleep|sleeping|mood|weight|steps?|activity|exercise|workout|food|diet|nutrition|health|energy)"
_HT_HI = r"(?:neend|sleep|mood|health|sehat|weight|vajan|wajan)"
_TR = r"(?:trends?|trending|patterns?|history|stats|statistics|numbers|average|graph|chart|report|summary)"
_SPAN = (
    r"(?: lately| recently| these days| this week| last week| this month| for (?:this|the) (?:week|month))?"
)
_LEAD = re.compile(r"^(?:(?:hey|hi|ok|okay|so|jarvis|please|can you|could you),? )+", _F)
_TREND_ASKS = (
    re.compile(rf"^how(?:'s| is| are) my {_HT} {_TR}(?: looking| going| doing)?{_SPAN}$", _F),
    re.compile(
        rf"^(?:what(?:'s| is|s)|what are|what're|show(?: me)?|tell me|give me) (?:my |the )?{_HT} {_TR}"
        rf"(?: like| look like| looking like)?{_SPAN}$",
        _F,
    ),
    re.compile(rf"^(?:my )?{_HT} {_TR}{_SPAN}$", _F),
    re.compile(
        rf"^mer[iae] {_HT_HI} (?:kaisi|kaisa|kaise) (?:chal rah[ieao] hai|ja rah[ieao] hai|rah[ieao] hai|hai aajkal|"
        r"rah[ieao] is hafte|hai is hafte)(?: aajkal| is hafte)?$",
        _F,
    ),
    re.compile(
        rf"^mer[iae] {_HT_HI} (?:ka|ki|ke) (?:trend|pattern|haal|graph|report|stats)"
        r"(?: kya hai| kaisa hai| dikhao| batao| bata do)?$",
        _F,
    ),
)


def reply(text: str) -> str | None:
    """READBACK when `text` asks to read logged health entries back, TRENDS when it asks for a health trend, else None."""
    t = " ".join(text[:500].split()).rstrip("?.! ")
    if any(rx.match(t) for rx in _ASKS):
        return READBACK
    t = _LEAD.sub("", t.replace("\u2019", "'"))
    return TRENDS if any(rx.match(t) for rx in _TREND_ASKS) else None
