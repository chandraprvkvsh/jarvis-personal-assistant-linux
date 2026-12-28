"""Repeating reminders said in plain words: "remind me every Monday at 9 am to send the weekly report",
"har somvar subah 10 baje team sync yaad dilana", "... on the 5th of every month at 10 am".

Rules only, no model. The sentence must carry a reminder cue AND a repeat phrase; then the repeat becomes one value of
the closed vocabulary in tools/repeating.py, the clock time is read, and the rest is the title. The result is the same
`momentum.add_reminder` proposal a one-off makes (same approval), with `repeat` set and `when` = the first time it
fires. A repeat outside the vocabulary ("every 2 hours") is refused in plain words; a missing time or day is asked for.
Nothing here writes anything.

Regexes are linear (bounded repeats, no nested quantifiers); input is capped at MAX_CHARS.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import TYPE_CHECKING

from personal_assistant.config import user_tz
from personal_assistant.tools import repeating

if TYPE_CHECKING:
    from personal_assistant.agent.router import Match, Reply

MAX_CHARS = 300

_CUE = re.compile(
    r"\bremind\s{1,3}(?:me|us)\b|\b(?:set|add|create|put|make|need|want|schedule)\b.{0,40}?\b(?:reminders?|alarms?)\b"
    r"|^(?:(?:a|an|my)\s{1,3})?(?:\w{1,12}\s{1,3})?(?:reminder|alarm)\b"
    r"|\byaad\s{1,3}dila\w{0,8}|\byaad\s{1,3}kara\w{0,8}|\b(?:wake|ping|nudge)\s{1,3}me\b|\breminders?$",
    re.I,
)
_STATEMENT = re.compile(
    r"^(?:my|the|our|his|her|their|this|that)\s{1,3}(?:\w{1,20}\s{1,3}){0,2}(?:alarm|reminder)s?\b", re.I
)
_EDIT = re.compile(
    r"^(?:please\s{1,3})?(?:(?:make|change|turn|switch|update|convert|move|edit)\s{1,3}(?:off\s{1,3})?(?:the|my|that|this|our)"
    r"|stop|cancel|delete|remove|disable|pause|drop|dismiss|kill|turn\s{1,3}off)\b.{0,60}?\b(?:reminders?|alarms?)\b",
    re.I,
)
_QUESTION = re.compile(
    r"^(?:what|which|when|who|why|how|do i|did i|have i|show|list|is|are|any|kya|kab|kaun)\b", re.I
)

_DAY_CODES = {
    "mon": "MO", "tue": "TU", "wed": "WE", "thu": "TH", "fri": "FR", "sat": "SA", "sun": "SU",
    "som": "MO", "mangal": "TU", "budh": "WE", "guru": "TH", "brihaspati": "TH", "shukra": "FR", "shani": "SA",
    "ravi": "SU", "itva": "SU", "itwa": "SU",
}  # fmt: skip
_EN_DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?|mon|tues?|wed|thurs?|fri|sat|sun"
_HI_DAY = r"(?:som|mangal|budh|guru|brihaspati|shukra|shani|ravi)(?:var|war|bar|vaar|waar)|itvaar|itvar|itwaar|itwar"
_DAYNAME = rf"(?:{_EN_DAY}|{_HI_DAY})"
_DAYLIST = rf"{_DAYNAME}(?:\s{{0,2}}(?:,|and|&|aur|or)\s{{0,2}}{_DAYNAME}){{0,6}}"
_PLURAL = r"(?:mon|tues|wednes|thurs|fri|satur|sun)days"
_PLURALS = rf"{_PLURAL}(?:\s{{0,2}}(?:,|and|&)\s{{0,2}}{_PLURAL}){{0,6}}"
_ORD = r"(\d{1,2})(?:st|nd|rd|th)?"

# what the Planner cannot repeat: said plainly, never rounded to something else
_UNSUPPORTED = re.compile(
    r"\b(?:every|each|har)\s{1,3}(?:other|alternate|second|third|\d{1,3}|two|three|four|five|six|few|couple of|do|teen)\s{1,3}"
    r"(?:day|days|week|weeks|month|months|hour|hours|hr|hrs|minute|minutes|min|mins|year|years|din|hafte|mahine|ghante)\b"
    r"|\b(?:every hour|each hour|every minute|every half hour|every year|each year|every quarter|every weekend|each weekend"
    r"|every fortnight|each fortnight|har ghante|har saal)\b"
    r"|\b(?:once|twice|thrice|\d{1,2}\s{1,3}times|two times|three times|four times)\s{1,3}(?:a|an|per|every|each)\s{1,3}"
    r"(?:day|week|month|year|hour)\b"
    rf"|\b(?:every|each)\s{{1,3}}(?:\d{{1,2}}(?:st|nd|rd|th)|first|second|third|fourth|last)\s{{1,3}}(?:{_EN_DAY})\b",
    re.I,
)
# one word that may be a repeat ("remind me quarterly to ...") or only describe a thing ("the quarterly report")
_UNSUPPORTED_WORD = re.compile(
    r"\b(?:hourly|yearly|annually|fortnightly|biweekly|bi-weekly|quarterly)\b", re.I
)
_MONTHLY = (
    re.compile(
        rf"\b(?:on\s{{1,3}})?(?:the\s{{1,3}})?{_ORD}(?:\s{{1,3}}day)?\s{{1,3}}of\s{{1,3}}(?:every|each)\s{{1,3}}month\b",
        re.I,
    ),
    re.compile(rf"\b(?:every|each)\s{{1,3}}month\s{{1,3}}on\s{{1,3}}(?:the\s{{1,3}})?{_ORD}\b", re.I),
    re.compile(rf"\bmonthly\s{{1,3}}on\s{{1,3}}(?:the\s{{1,3}})?{_ORD}\b", re.I),
    re.compile(rf"\b(?:on\s{{1,3}})?(?:the\s{{1,3}})?{_ORD}\s{{1,3}}(?:every|each)\s{{1,3}}month\b", re.I),
    re.compile(
        r"\b(?:every|each)\s{1,3}(\d{1,2})(?:st|nd|rd|th)(?=\s{0,3}(?:$|,|at\b|to\b|of\s{1,3}the\s{1,3}month\b))",
        re.I,
    ),
    re.compile(
        r"\bhar\s{1,3}mahine(?:\s{1,3}(?:ki|ke|ko))?\s{1,3}(\d{1,2})(?:\s{1,3}(?:tarikh|taarikh|tareekh))?(?:\s{1,3}ko)?\b",
        re.I,
    ),
)
_MONTH_LAST = re.compile(
    r"\b(?:on\s{1,3})?(?:the\s{1,3})?last\s{1,3}day\s{1,3}of\s{1,3}(?:every|each|the)\s{1,3}month\b"
    r"|\b(?:every|each)\s{1,3}month\s{1,3}on\s{1,3}the\s{1,3}last\s{1,3}day\b"
    r"|\bhar\s{1,3}mahine(?:\s{1,3}(?:ke|ki|ka))?\s{1,3}(?:aakhri|akhri|aakhiri|akhiri|last)\s{1,3}(?:din|tarikh|taarikh)(?:\s{1,3}ko)?\b",
    re.I,
)
_WEEKDAYS = re.compile(
    r"\b(?:every|each|har)\s{1,3}(?:weekday|week day|working day|weeknight|week night)s?\b"
    r"|\bon\s{1,3}(?:weekdays|week days|working days|weeknights|week nights)\b",
    re.I,
)
_WEEKLY = (
    re.compile(
        rf"\b(?:every\s{{1,3}}week\s{{1,3}}on|weekly\s{{1,3}}on|har\s{{1,3}}hafte|every|each|har)\s{{1,3}}({_DAYLIST})\b",
        re.I,
    ),
    re.compile(rf"\b(?:on\s{{1,3}})?({_PLURALS})\b", re.I),
)
_DAILY = re.compile(
    r"\b(?:every\s{1,3}day|each\s{1,3}day|every single day|daily|nightly|har\s{1,3}din|har\s{1,3}roz|rozana|roz"
    r"|(?:every|each)\s{1,3}(?P<dp>morning|afternoon|evening|night)|har\s{1,3}(?P<hdp>subah|savere|shaam|sham|raat|dopahar))\b"
    r"|\beveryday(?=\s{0,3}(?:$|,|at\b|to\b|by\b|in\b|around\b|about\b|that\b|\d))",
    re.I,
)
_HINGLISH = re.compile(
    r"\b(?:baje|yaad|subah|savere|shaam|sham|raat|dopahar|mujhe|mujhko|karna|lena|dena|hai|ko|ki|ka)\b", re.I
)
_BARE_WEEK = re.compile(r"\b(?:every\s{1,3}week|each\s{1,3}week|weekly|har\s{1,3}hafte)\b", re.I)
_BARE_MONTH = re.compile(r"\b(?:every\s{1,3}month|each\s{1,3}month|monthly|har\s{1,3}mahine)\b", re.I)

_DP_CLOCK = {"morning": "09:00", "afternoon": "15:00", "evening": "18:00", "night": "21:00"}
_HI_DP = {
    "subah": "morning",
    "savere": "morning",
    "dopahar": "afternoon",
    "shaam": "evening",
    "sham": "evening",
    "raat": "night",
}
_CLOCKS = (
    re.compile(r"\b(?:at|by|@)\s{0,3}(\d{1,2})(?::(\d{2}))?\s{0,2}(am|pm|a\.m\.|p\.m\.)?(?![\w:])", re.I),
    re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s{0,2}(am|pm|a\.m\.|p\.m\.)(?!\w)", re.I),
    re.compile(r"\b(\d{1,2}):(\d{2})()(?![\w:])"),
)
_CLOCK_WORD = re.compile(r"\b(?:at\s{1,3})?(noon|midnight)\b", re.I)
_DAYPART = re.compile(r"\b(?:in\s{1,3}the\s{1,3}|at\s{1,3})?(morning|afternoon|evening|night)\b", re.I)
_DP_WORD = r"(morning|afternoon|evening|night)"
_DP_AFTER = re.compile(rf"\s{{0,3}}(?:in\s{{1,3}}the\s{{1,3}}|at\s{{1,3}})?{_DP_WORD}\b", re.I)
_DP_BEFORE = re.compile(rf"\b(?:in\s{{1,3}}the\s{{1,3}})?{_DP_WORD}\s{{1,3}}$", re.I)
_DP_ALONE = re.compile(rf"\b(?:in\s{{1,3}}the|at|every|each)\s{{1,3}}{_DP_WORD}\b", re.I)
_WAKE = re.compile(r"^(?:please\s{1,3})?wake\s{1,3}me(?:\s{1,3}up)?\b", re.I)
_PRONOUN = re.compile(r"^(?:about |of )?(?:it|that|this|them|those|ye|yeh|isko|usko|woh|vo)$", re.I)
NOT_A_TIME = "That isn't a time on the clock. What time should it repeat at?"
VOCAB = (
    "I can repeat a reminder every day, on weekdays, on chosen days of the week, or on a day of the month."
)


def _codes(daylist: str) -> list[str]:
    out: list[str] = []
    for word in re.findall(r"[a-z]+", daylist.lower()):
        for stem, code in _DAY_CODES.items():
            if word.startswith(stem) and code not in out:
                out.append(code)
                break
    return [d for d in repeating.DAYS if d in out]


def find_repeat(text: str) -> tuple[str, tuple[int, int], str | None] | None:
    """(repeat value or "week?"/"month?" when the day is missing, span of the phrase, day part said in the phrase)."""
    if m := _MONTH_LAST.search(text):
        return "monthly:-1", m.span(), None
    for rx in _MONTHLY:
        if m := rx.search(text):
            day = int(m.group(1))
            return (f"monthly:{day}" if 1 <= day <= 31 else "month?"), m.span(), None
    if m := _WEEKDAYS.search(text):
        return "weekdays", m.span(), ("night" if "night" in m.group(0).lower() else None)
    for rx in _WEEKLY:
        if (m := rx.search(text)) and (codes := _codes(m.group(1))):
            return "weekly:" + ",".join(codes), m.span(), None
    for m in _DAILY.finditer(text):
        if m.group(0).lower() == "roz" and not _HINGLISH.search(text):
            continue  # "call Roz at 5": a name
        dp = (m.group("dp") or "").lower() or _HI_DP.get((m.group("hdp") or "").lower())
        return "daily", m.span(), dp or None
    if m := _BARE_WEEK.search(text):
        return "week?", m.span(), None
    if m := _BARE_MONTH.search(text):
        return "month?", m.span(), None
    return None


_DETERMINERS = frozenset({"the", "my", "our", "a", "an", "this", "that", "his", "her", "their", "your"})
_ONE_WORD = frozenset(
    {"daily", "nightly", "weekly", "monthly", "everyday", "hourly", "yearly", "annually", "fortnightly", "biweekly",
     "bi-weekly", "quarterly"}
)  # fmt: skip
_REMINDER_NOUNS = frozenset({"reminder", "reminders", "alarm", "alarms", "nudge", "alert"})
_AFTER_ADVERB = frozenset(
    {"at", "to", "on", "by", "in", "around", "about", "that", "for", "and", "please", "morning", "afternoon", "evening",
     "night", "noon", "midnight", "subah", "shaam", "raat", "ko"}
)  # fmt: skip


def _is_adjective(text: str, span: tuple[int, int]) -> bool:
    """ "the daily standup", "my weekly report", "send quarterly reports": the word describes a thing, it does not ask for
    a repeat. "a daily reminder", "remind me daily at 8", "... to take vitamins daily" do ask for one."""
    said = " ".join(text[span[0] : span[1]].lower().split())
    before = text[: span[0]].split()
    after = [w.lower().strip(",.:;") for w in text[span[1] :].split()]
    if after and after[0] in _REMINDER_NOUNS:
        return False
    if before and before[-1].lower() in _DETERMINERS and (said in _ONE_WORD or said == "every day"):
        return True
    if said not in _ONE_WORD:
        return False
    return bool(after) and after[0] not in _AFTER_ADVERB and not after[0][:1].isdigit()


def _cut(text: str, span: tuple[int, int]) -> str:
    return " ".join((text[: span[0]] + " " + text[span[1] :]).split())


def read_clock(rest: str, daypart: str | None, today: date, now: datetime) -> tuple[str | None, str, bool]:
    """("HH:MM" or None, the sentence without the time words, True when a time was said but cannot exist)."""
    from personal_assistant.agent.router import parse_clock, split_reminder_when

    if re.search(r"\bbaje\b", rest, re.I):  # "subah 10 baje", "raat 9 baje": the Hinglish reader knows these
        title, _due, clock = split_reminder_when(rest, today, now)
        if clock:
            return clock, title, False
    for rx in _CLOCKS:
        m = rx.search(rest)
        if m is None:
            continue
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower().replace(".", "")
        if mi > 59 or h > 23 or (ap and not 1 <= h <= 12):
            return None, rest, True
        # a day part counts only next to the clock ("at 7 in the evening", "morning at 8"), never from the title
        # ("at 9 to review the night shift roster")
        near_after = _DP_AFTER.match(rest[m.end() :])
        near_before = _DP_BEFORE.search(rest[: m.start()])
        near = near_after or near_before
        dp = daypart or (near.group(1).lower() if near else None)
        if ap:
            h = h % 12 + (12 if ap == "pm" else 0)
        elif h <= 12 and dp in {"afternoon", "evening", "night"}:
            h = h % 12 + 12 if not (dp == "night" and h == 12) else 0
        elif h <= 12 and dp == "morning":
            h = h % 12
        elif m.group(2) is None:  # a bare hour and no day part: the house rule (1-6 pm, 7-11 am, 12 noon)
            read = parse_clock(f"at {h}")
            if read is None:
                return None, rest, True
            h = int(read[:2])
        lo, hi = m.start(), m.end()
        if near_after:
            hi += near_after.end()
        elif near_before:
            lo = near_before.start()
        return f"{h:02d}:{mi:02d}", _cut(rest, (lo, hi)), False
    dp_m = _DP_ALONE.search(rest)
    dp = daypart or (dp_m.group(1).lower() if dp_m else None)
    if m := _CLOCK_WORD.search(rest):
        return ("12:00" if m.group(1).lower() == "noon" else "00:00"), _cut(rest, m.span()), False
    if dp is not None:
        return _DP_CLOCK[dp], (_cut(rest, dp_m.span()) if dp_m else rest), False
    return None, rest, False


def _title(rest: str, today: date, now: datetime) -> str:
    from personal_assistant.agent.intent import _remind_intent

    words = str(_remind_intent(rest, today, now).args.get("title", "")).strip(" ,.:;-").split()
    for i, word in enumerate(words[:7]):  # "i need a reminder to X", "set an alarm for X": keep what follows
        if word.lower() in {"reminder", "alarm"} and i + 1 < len(words):
            words = words[i + 1 :]
            break
    while words and words[0].lower() in _LEAD_WORDS:  # plain word lists, no regex: linear on any input
        words.pop(0)
    while words and words[-1].lower() in _TAIL_WORDS:
        words.pop()
    return " ".join(words).strip(" ,.:;-")


_LEAD_WORDS = frozenset(
    {"to", "too", "about", "that", "for", "and", "please", "a", "an", "reminder", "alarm", "set"}
)
# "ka / ki / ke": what is left of "team meeting ka reminder" once the cue word is gone
_TAIL_WORDS = frozenset(
    {"at", "on", "by", "in", "every", "each", "reminder", "reminders", "ko", "ka", "ki", "ke", "wala", "wali"}
)


def match(text: str, today: date | None = None, now: datetime | None = None) -> Match | Reply | None:
    """A router Match (momentum.add_reminder with `repeat`), a router Reply (a question or a plain refusal), or None
    when the sentence is not a repeating reminder."""
    from personal_assistant.agent.router import Match, Reply

    t = " ".join(text.split()).strip(" .!?")
    if not t or len(t) > MAX_CHARS or not _CUE.search(t) or _QUESTION.match(t) or _STATEMENT.match(t):
        return None
    if _EDIT.match(t):
        return (
            None  # "make the gym reminder weekly", "turn off the daily reminder": a change to one that exists
        )
    bad = _UNSUPPORTED.search(t)
    if bad is None:
        bad = next((w for w in _UNSUPPORTED_WORD.finditer(t) if not _is_adjective(t, w.span())), None)
    if bad:
        return Reply(
            f"I can't set a reminder that repeats '{bad.group(0).lower()}'. {VOCAB} Nothing was set.",
            "clarify",
        )
    found = find_repeat(t)
    if found is None:
        return None
    repeat, span, daypart = found
    if _is_adjective(t, span):
        return None
    now = now or datetime.now(user_tz())
    day0 = today or now.date()
    rest = _cut(t, span)
    wake = _WAKE.match(rest)
    if wake and daypart is None:
        daypart = "morning"  # "wake me up every day at 6" is 6 am; "at 9 pm" still wins
    clock, rest, impossible = read_clock(rest, daypart, day0, now)
    title = _title(rest, day0, now)
    if wake:
        title = ("wake up " + " ".join(_WAKE.sub("", rest, count=1).split()).strip(" ,.:;-")).strip()
    if _PRONOUN.match(title):
        return None  # "remind me about it every day": "it" is in the conversation; the planner reads it there
    if repeat in {"week?", "month?"}:
        which = "day of the week" if repeat == "week?" else "day of the month"
        return Reply(
            f"Which {which} should it repeat on? Say it in one go, for example: remind me "
            + ("every Monday" if repeat == "week?" else "on the 5th of every month")
            + f" at 9 am to {title or 'send the report'}.",
            "clarify",
        )
    said = repeating.words(repeat)
    if impossible:
        return Reply(NOT_A_TIME, "clarify")
    if not title:
        return Reply(f"What should I remind you about {said}? Say it in one go, with the time.", "clarify")
    if clock is None:
        return Reply(
            f"At what time should I remind you {said}? Say it in one go, for example: remind me {said} at 9 am to {title}.",
            "clarify",
        )
    first = repeating.first_occurrence(repeat, clock, now)
    return Match(
        "momentum.add_reminder",
        {"title": title[:200], "when": first.strftime("%Y-%m-%dT%H:%M"), "repeat": repeat},
        "reminder",
    )
