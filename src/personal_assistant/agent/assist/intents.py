"""What the user wants, in English and Hinglish: a fast regex pass, then (only for planning-flavoured words the regexes
missed) ONE Qwen native tool call that picks an intent from a closed list. The model never picks a tool or a write.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Intent:
    kind: str  # plan_day | next | week | overwhelm | capabilities | nudge_off | nudge_on | change | followup
    day: int = 0  # plan_day: 0 today, 1 tomorrow
    topic: str = ""  # nudge_off/on: what; followup: why|shorter|again|more|tomorrow|pick
    n: int = (
        0  # followup pick: 1-based item number; next: the minutes the user has ("I have 20 minutes free")
    )


def _norm(text: str) -> str:
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"[^\w' ]+", " ", t)
    return " ".join(t.split())


_PLAN_TODAY = re.compile(
    r"^(?:(?:can you |could you |please |help me |let'?s |jarvis )*)"
    r"(?:plan (?:out )?(?:my|the|for)? ?(?:day|today)(?: for me)?|plan today|make (?:me )?a plan for (?:the day|today)|"
    r"what should i (?:do|work on) today|what do i do today|how should i (?:spend|plan) (?:my day|today)|"
    r"what'?s the plan(?: for today)?|day plan|daily plan|organi[sz]e my day|schedule my day|"
    r"(?:figure out )?(?:how to )?(?:structure|organi[sz]e|plan|figure out) (?:my day|today|the day)|"
    r"how (?:should|do|can) i (?:structure|organi[sz]e|plan) (?:my day|today|the day)|"
    r"aaj ka plan(?: banao| bana do| batao| kya hai)?|aaj (?:kya|kya kya) (?:karu|karun|karna hai|karna chahiye)|"
    r"aaj ka din plan karo|mera din plan karo)(?: please| for me| jarvis)?$"
)
_PLAN_TOMORROW = re.compile(
    r"^(?:(?:can you |could you |please |help me |let'?s )*)"
    r"(?:plan (?:my |the )?(?:day )?tomorrow|plan tomorrow|plan for tomorrow|make (?:me )?a plan for tomorrow|"
    r"what should i do tomorrow|kal ka plan(?: banao| bana do| batao)?|kal (?:kya|kya kya) (?:karu|karun|karna hai))(?: please)?$"
)
_NEXT = re.compile(
    r"^(?:(?:so |ok |okay |jarvis )*)"
    r"(?:what (?:should|do|can) i (?:do|tackle|work on|focus on|start with|pick up)(?: (?:first|next|now|right now)){1,2}|"
    r"what (?:should|do|can) i do (?:next|now)|what'?s next|what next|what now|next task|"
    r"what should i (?:work on|focus on|start with|tackle)(?: next| now| first)?|where (?:do|should) i start|"
    r"what'?s (?:my|the) (?:next|most important|top|biggest) (?:thing|task|priority)(?: (?:right now|now|today))?|"
    r"which (?:one )?(?:of my tasks|task) (?:matters most|is (?:the )?most (?:important|urgent))(?: (?:right now|now|today))?|ab kya karu|ab kya karun|ab kya karna hai|next kya hai)$"
)
_FREE = re.compile(
    r"^(?:(?:so |ok |okay |jarvis )*)i(?:'ve| have)(?: got)?(?: about)? (\d{1,3} (?:minutes?|mins?)|half an hour|an hour|one hour)"
    r"(?: free| spare| to spare| left)?(?: right now| now| today)? what (?:should|can|could) i (?:do|finish|get done|work on)(?: now| next)?$"
)
_WEEK = re.compile(
    r"^(?:(?:can you |please |help me |let'?s )*)"
    r"(?:plan (?:my|the|this) week|plan the week ahead|weekly plan(?:ning)?|week plan|plan my week|"
    r"review (?:and plan )?my week|weekly review and plan|is hafte ka plan(?: banao)?|hafte ka plan(?: banao)?)(?: please)?$"
)
_OVERWHELM = re.compile(
    r"\b(?:i'?m|i am|feeling|feel|so|totally|completely)\s+(?:so\s+|really\s+|very\s+|a bit\s+|completely\s+)?"
    r"(?:overwhelmed|swamped|drowning|buried)\b"
    r"|\btoo much (?:to do|on my plate|work)\b|\bcan'?t keep up\b|\bso much to do\b|\btoo many tasks\b"
    r"|\bbahut (?:zyada|jyada) kaam\b|\bkaam bahut (?:zyada|jyada)\b"
)
_CAPS = re.compile(
    r"^(?:jarvis )?(?:help|(?:show|list)(?: me)? (?:the |your )?commands|what (?:can|else can) you do(?: for me)?|"
    r"what are you able to do|what do you do|what are your (?:skills|abilities|features)|"
    r"how can you help(?: me)?|what can i ask you|help me understand what you do|tum kya kar sakte ho|aap kya kar sakte ho)$"
)
_NUDGE_OFF = re.compile(
    r"^(?:please )?(?:stop|quit|no more|don'?t keep|do not keep|stop sending|turn off|switch off|mute|disable|no)\s+"
    r"(?:nudging|reminding|pinging|bugging|nagging|bothering)?\s*(?:me\s+)?(?:about\s+|with\s+|for\s+)?(?:the\s+|my\s+)?(.{0,60})$"
)
_NUDGE_ON = re.compile(
    r"^(?:you can |please )?(?:start|resume|turn on|switch on|enable|unmute)\s+(?:nudging|reminding|pinging)?\s*(?:me\s+)?"
    r"(?:about\s+|for\s+)?(?:the\s+|my\s+)?(.{1,60}?)(?: again)?$"
)
# what a muted topic means: (kinds, words that name it)
TOPICS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "overdue": (
        ("assist.overdue",),
        ("overdue", "late tasks", "check in", "check ins", "check-ins", "checkins", "old tasks"),
    ),
    "focus": (
        ("assist.focus_soon", "plan.checkin"),
        ("focus", "focus block", "focus blocks", "time block", "time blocks", "blocks", "deep work"),
    ),
    "briefing": (
        ("briefing.spoken", "briefing.daily", "proactive.digest"),
        ("morning briefing", "briefing", "briefings", "morning", "digest", "morning digest"),
    ),
    "gym": (("pace.gym",), ("gym", "exercise", "workout")),
    "outreach": (("pace.outreach",), ("outreach",)),
    "followups": (("followup.overdue",), ("follow ups", "follow-ups", "followups", "follow up")),
    "tomorrow": (("suggest.tomorrow",), ("tomorrow", "tomorrow suggestions")),
}
_FOLLOW = {
    "why": re.compile(
        r"^(?:why|why that|why that one|why this|why so|how come|kyun|kyu|kyon|why\s+(?:that|this|it|first))$"
    ),
    "shorter": re.compile(
        r"^(?:shorter|short version|make it shorter|tl ?dr|in short|summari[sz]e|too long|chhota karo|short mein)(?: please)?$"
    ),
    "again": re.compile(
        r"^(?:read it again|say (?:it|that) again|repeat(?: that| it)?|again|come again|what did you say|phir se bolo|dobara)(?: please)?$"
    ),
    "tomorrow": re.compile(r"^(?:and|what about|how about|and for)?\s*(?:tomorrow|kal)\s*$"),
    "more": re.compile(r"^(?:more|tell me more|and then|what else|then what|aur|aur kya)$"),
}
_PICK = re.compile(
    r"^(?:the )?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|number [1-5]|[1-5])(?: one)?$"
)
_ORD = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "1st": 1,
    "2nd": 2,
    "3rd": 3,
    "4th": 4,
    "5th": 5,
}


def topic_of(words: str) -> str | None:
    w = words.strip()
    w = re.sub(
        r"\b(?:nudges?|alerts?|reminders?|notifications?|messages?|pings?|announcements?)\b", "", w
    ).strip()
    if not w:
        return None
    for key, (_kinds, names) in TOPICS.items():
        if any(w == n or w.startswith(n + " ") or w.endswith(" " + n) or n in w.split(" ") for n in names):
            return key
    return None


def pick_number(t: str) -> int:
    m = _PICK.match(t)
    if not m:
        return 0
    g = m.group(1)
    if g.isdigit():
        return int(g)
    if g.startswith("number "):
        return int(g[-1])
    return _ORD.get(g, 0)


def detect(text: str, *, followups: bool) -> Intent | None:
    t = _norm(text)
    if not t:
        return None
    if followups:
        for name, rx in _FOLLOW.items():
            if rx.match(t):
                return Intent("followup", topic=name)
        n = pick_number(t)
        if n:
            return Intent("followup", topic="pick", n=n)
    if _PLAN_TODAY.match(t):
        return Intent("plan_day", 0)
    if _PLAN_TOMORROW.match(t):
        return Intent("plan_day", 1)
    if _NEXT.match(t):
        return Intent("next")
    m = _FREE.match(t)
    if m:
        return Intent(
            "next",
            n={"half an hour": 30, "an hour": 60, "one hour": 60}.get(m.group(1))
            or int(m.group(1).split()[0]),
        )
    if _WEEK.match(t):
        return Intent("week")
    if _CAPS.match(t):
        return Intent("capabilities")
    m = _NUDGE_OFF.match(t)
    if m and re.search(
        r"\b(?:nudg|remind|ping|bug|nag|bother|alert|briefing|check ?ins?|digest|notif|block)", t
    ):
        topic = topic_of(m.group(1))
        if topic is not None:
            return Intent("nudge_off", topic=topic)
    m = _NUDGE_ON.match(t)
    if m and re.search(r"\b(?:nudg|remind|ping|alert|briefing|check ?ins?|digest|notif|block)", t):
        topic = topic_of(m.group(1))
        if topic is not None:
            return Intent("nudge_on", topic=topic)
    if _OVERWHELM.search(t):
        return Intent("overwhelm")
    return None
