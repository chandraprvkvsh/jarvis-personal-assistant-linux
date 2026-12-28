"""Fixed-grammar parser for the response window that follows an announcement. No model is involved.

Whole-utterance matches only, so a normal sentence that happens to contain "later" is never swallowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from personal_assistant.agent.router import _snooze_option, parse_duration

LATER_S = 30 * 60
MAX_QUIET_MIN = 240

ACK = frozenset(
    {"stop", "okay", "ok", "got it", "done", "thanks", "thank you", "dismiss", "alright", "all right"}
)
MORE = frozenset({"more", "say more", "tell me more", "read it", "read it out", "details", "go on"})
LATER = frozenset({"later", "remind me later", "ask me later", "not now"})
NOT_TODAY = frozenset({"not today", "mute this", "mute that", "mute this today", "mute that today"})
YES = frozenset({"yes", "yeah", "yep", "sure", "do it", "go ahead", "please do", "add it", "yes please"})
NO = frozenset(
    {
        "no",
        "nope",
        "no thanks",
        "no thank you",
        "skip",
        "dont",
        "do not",
        "never mind",
        "not now",
        "not tonight",
        "not right now",
    }
)  # "not now" is a plain no inside a suggestion; elsewhere it stays LATER
# "brief me" is not here: it is the day plan (agent/assist/daybrief.py)
BRIEFING = frozenset(
    {
        "briefing",
        "morning briefing",
        "daily briefing",
        "my briefing",
        "give me my briefing",
        "give me the briefing",
        "read my briefing",
        "good morning briefing",
        "digest now",
        "daily digest",
        "my digest",
        "give me my digest",
    }
)
_PRIV_ON = re.compile(r"^(?:enable |turn on |start )?privacy mode(?: on)?$|^guests are here$")
_PRIV_OFF = re.compile(r"^(?:disable |turn off |stop )privacy mode$|^privacy mode off$|^guests have gone$")
_SNOOZE = re.compile(r"^snooze(?: it| this| that)?(?: for| by| until| till)?(?: (.+))?$")
_QUIET = re.compile(r"^(?:be )?quiet for (.+)$")


@dataclass(frozen=True)
class Intent:
    name: str  # ack snooze later more not_today quiet yes no privacy_on privacy_off briefing
    option: str | None = None  # snooze option (10m|1h|evening|tomorrow); quiet: minutes as text

    @property
    def is_global(self) -> bool:
        """Usable at any time, not only inside a response window."""
        return self.name in {"privacy_on", "privacy_off", "quiet"}


_NUMS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty five": 45,
    "sixty": 60,
}


def _digits(t: str) -> str:
    """Speech recognisers write 'ten minutes' as often as '10 minutes'."""
    for w, n in sorted(_NUMS.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"\b{w}\b(?= (?:minutes?|mins?|hours?|hrs?)\b)", str(n), t)
    return t


def normalise(utterance: str) -> str:
    t = utterance.lower().replace("'", "").replace("’", "")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    t = _digits(re.sub(r"\s+", " ", t).strip())
    return re.sub(r"( please| thanks)$", "", t) if t not in {"yes please", "thanks"} else t


def parse(utterance: str, *, suggestion: bool = False, window: bool = True) -> Intent | None:
    t = normalise(utterance)
    if not t or len(t) > 60:
        return None
    if _PRIV_ON.match(t):
        return Intent("privacy_on")
    if _PRIV_OFF.match(t):
        return Intent("privacy_off")  # refused by the service: only the app or the hotkey can turn it off
    m = _QUIET.match(t)
    if m:
        mins = parse_duration(m.group(1))
        if mins is not None and 1 <= mins <= MAX_QUIET_MIN:
            return Intent("quiet", str(mins))
        return None
    if t in BRIEFING:
        return Intent("briefing")  # on request, any time; the caller still requires a wake phrase or a press
    if not window:
        return None
    if suggestion:
        if t in YES:
            return Intent("yes")
        if t in NO:
            return Intent("no")
    if t in ACK:
        return Intent("ack")
    if t in MORE:
        return Intent("more")
    if t in LATER:
        return Intent("later")
    if t in NOT_TODAY:
        return Intent("not_today")
    m = _SNOOZE.match(t)
    if m:
        opt = _snooze_option(m.group(1) or "")
        return Intent("snooze", opt) if opt else None
    return None
