"""Times as people say them in a reminder, rewritten into the forms `nl_when` reads.

"in an hour and a half" -> "in 90 minutes", "at half past six" -> "at half past 6", "at seven" / "at like 7ish" ->
"at 7", "at 1630" -> "at 16:30", "at 4.30 pm" -> "at 4:30 pm", "5 minutes before 4 pm" -> "at 15:55", "end of day" ->
"by eod", "first thing tomorrow" -> "tomorrow morning", "on Christmas" -> "", "after 20 minutes" and a bare
"in 45" -> "in ... minutes", "an hour before my 3 pm meeting" -> "at 14:00 my 3 pm meeting", "on the first" -> "on the 1st",
"this weekend" -> "on saturday". Only the reminder body is
rewritten, and only next to a time word ("at", "in", "by"), so a title ("buy a seven seater", "the 2030 plan",
"version 4.30", "study for an hour and a half") stays as it was said.

Every pattern is a fixed alternation over single spaces (the text is squeezed first): one linear search each.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta

_I = re.I
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "eleven": 11, "twelve": 12}  # fmt: skip
_W = "|".join(_WORDS)
_MIN_WORDS = {"thirty": 30, "fifteen": 15, "forty five": 45, "forty-five": 45, "ten": 10, "twenty": 20, "o'clock": 0,
              "oclock": 0}  # fmt: skip
_MW = "|".join(sorted(map(re.escape, _MIN_WORDS), key=len, reverse=True))
_N = rf"(?:\d{{1,3}}|an?|{_W})"
_HR = r"(?:hours?|hrs?)"
_MN = r"(?:minutes?|mins?)"

_FILLER = re.compile(r"(?<![\w'])(?:um+|uh+|erm+|hmm+)(?![\w'])[,.]? ?", _I)
# "at like seven ish", "around 7-ish": the hedges go, the hour stays
_HEDGE = re.compile(r"\b(at|by|around|about) (?:like |about |around |roughly )", _I)
_ISH = re.compile(r"(?<![\w:.])(\d{1,2}(?::\d{2})?|" + _W + r")[ -]?ish\b", _I)
# what can follow a clock that was said
_AFTER_CLOCK = (
    r" (?:am|pm|to|tonight|today|tomorrow|in the|this (?:morning|afternoon|evening)|on|sharp)\b|[,.]|$"
)
# a spoken hour after a time word, when what follows can follow a clock ("at seven to call", "at seven thirty pm")
_AT_WORD = re.compile(
    rf"\b(at|by|around|till|until) ({_W})(?: ({_MW}))?(?={_AFTER_CLOCK})",
    _I,
)
# "at ten to five", "at twenty past four": the minutes come first ("at ten to call Ravi" is ten o'clock)
_MIN_PAST = re.compile(
    rf"\b(at|by|around) (five|ten|twenty|twenty[ -]five|5|10|20|25)(?: minutes?)? (past|to) ({_W}|1[0-2]|[1-9])"
    rf"( ?(?:am|pm))?(?={_AFTER_CLOCK})",
    _I,
)
_PAST_WORD = re.compile(rf"\b(half past|quarter past|quarter to) ({_W})\b", _I)
# "at half past 6 in the evening" -> "at 6:30 in the evening" (one clock for the part of the day to work on)
_PAST_NUM = re.compile(
    r"\b(?:(?:at|by|around) )?(half past|quarter past|quarter to) (\d{1,2})\b(?![:.]\d)( ?(?:am|pm)\b)?", _I
)
_DOT_CLOCK = re.compile(r"(?<![\w.:])(\d{1,2})\.([0-5]\d) ?(am|pm)\b", _I)
_MILITARY = re.compile(r"\b(at|by) ([01]\d|2[0-3])([0-5]\d)\b(?! ?(?:am|pm|[:./-]))", _I)
_HALF_A = re.compile(rf"\bin ({_N}) {_HR} and a half\b", _I)  # in an hour and a half
_HALF_B = re.compile(rf"\bin ({_N}) and a half {_HR}\b", _I)  # in two and a half hours
_H_M = re.compile(
    rf"\bin ({_N}) ?{_HR}(?: and|,)? (\d{{1,2}}|{_W}|{_MW}) ?{_MN}\b", _I
)  # in 1 hour 30 minutes
_COUPLE = re.compile(rf"\bin a couple of ({_HR}|{_MN})\b", _I)
_SECONDS = re.compile(r"\bin (\d{1,4}) ?(?:seconds?|secs?)\b", _I)
_FROM_NOW = re.compile(
    rf"\b(?:for |in )?({_N}) ?({_HR}|{_MN}) from now\b:?", _I
)  # for 10 minutes from now: ...
_BEFORE = re.compile(
    rf"(?<![\w:.])(\d{{1,3}}) ?({_HR}|{_MN}) before (\d{{1,2}})(?::([0-5]\d))? ?(am|pm)?(?![\w:])", _I
)
# "10 minutes before my 3 pm meeting": the reminder was set for 3 pm, the start of the meeting
_BEFORE_EVENT = re.compile(rf"\b({_N}) ?({_HR}|{_MN}) before (?=(?:my|the|our) )", _I)
_EVENT_CLOCK = re.compile(
    r"(?<![\w:.])(?:(?:at )?(\d{1,2})(?::([0-5]\d))? ?(am|pm)|at (\d{1,2})(?::([0-5]\d))?)(?![\w:.])", _I
)
# "after 20 minutes to check the oven" became a task with those words in its title. "after 2 hours of work" is no delay.
_AFTER_N = re.compile(rf"\bafter ({_N}) ?({_HR}|{_MN})\b(?! (?:of|with|in|on|at)\b)", _I)
# "in 45 to check the build": a bare number that is no clock hour counts minutes
_IN_BARE = re.compile(r"\bin ([1-9]\d)(?= (?:to|that|about)\b|$)", _I)
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
_ON_ORDINAL = re.compile(rf"\bon the ({'|'.join(_ORDINALS)})(?= (?:to|at|of)\b|,|$)", _I)
_WEEKEND = re.compile(
    r"(?<!\bplan )(?<!\bfor )(?<!\babout )\b(?:this|on the|over the|at the) weekend(?= (?:to|about|that)\b|,|$)",
    _I,
)
_EOD = re.compile(
    r"^(?:at |by )?(?:the )?end of (?:the )?day\b|\b(?:at |by )?(?:the )?end of (?:the )?day$", _I
)
_FIRST_THING = re.compile(r"\bfirst thing tomorrow(?: morning)?\b|\btomorrow first thing\b", _I)
_HOLIDAY = re.compile(
    r"\bon (christmas eve|christmas day|christmas|new year'?s eve|new year'?s day)(?= (?:at|to|by)\b|,|$)", _I
)
_HOLIDAY_DAY = {"christmas eve": "December 24", "christmas day": "December 25", "christmas": "December 25",
                "new years eve": "December 31", "new years day": "January 1"}  # fmt: skip

_WEEKDAY = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
# a day that is over: said first ("yesterday at 5 ..."), with a clock, or last after a word that is not a past verb
_OVER_HEAD = re.compile(rf"^(?:on )?(?:yesterday|last (?:night|week|month|{_WEEKDAY}))\b", _I)
_OVER_CLOCK = re.compile(r"\byesterday (?:at|by|around) \d", _I)
_OVER_TAIL = re.compile(r"(?:^| )([\w']+) yesterday$", _I)
_PAST_VERB = re.compile(
    r"(?:ed|sent|met|did|got|said|made|had|was|were|from|since|of|about|saw|gave|took)$", _I
)

_MORNING_SAID = re.compile(r"\b(?:am|a\.m|morning|subah|savere)\b|(?<![\d:])0\d:[0-5]\d", _I)


def _n(tok: str) -> int:
    t = tok.lower()
    return (
        1 if t in {"a", "an"} else _WORDS[t] if t in _WORDS else _MIN_WORDS[t] if t in _MIN_WORDS else int(t)
    )


def _ord(n: int) -> str:
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n, 'th') }"


def _before(m: re.Match[str]) -> str:
    h, mi, ap = int(m.group(3)), int(m.group(4) or 0), (m.group(5) or "").lower()
    if h > 23 or (ap and not 1 <= h <= 12):
        return m.group(0)
    if ap:
        h = h % 12 + (12 if ap == "pm" else 0)
    elif 1 <= h <= 6:  # the working-hours rule of router.parse_clock
        h += 12
    back = int(m.group(1)) * (60 if m.group(2).lower().startswith("h") else 1)
    total = h * 60 + mi - back
    if not 0 <= total < 24 * 60:
        return m.group(0)
    return f"at {total // 60:02d}:{total % 60:02d}"


def _before_event(t: str) -> str:
    """'10 minutes before my 3 pm meeting' -> 'at 14:50 my 3 pm meeting'. No clock said: unchanged, so it is asked for."""
    m = _BEFORE_EVENT.search(t)
    c = _EVENT_CLOCK.search(t, m.end()) if m is not None else None
    if m is None or c is None:
        return t
    clock = " ".join(
        x for x in (f"{c.group(1) or c.group(4)}:{c.group(2) or c.group(5) or '00'}", c.group(3)) if x
    )
    said = f"{_n(m.group(1))} {m.group(2)} before {clock}"
    at = _BEFORE.sub(_before, said)
    return t if at == said else f"{t[: m.start()]}{at} {t[m.end() :]}"


def _weekend(now: datetime | None) -> str:
    return "today" if now is not None and now.weekday() >= 5 else "on saturday"


def _past(m: re.Match[str]) -> str:
    h, kind, ap = int(m.group(2)), m.group(1).lower(), (m.group(3) or "").lower()
    if not 1 <= h <= 12:
        return m.group(0)
    if kind == "quarter to":
        if ap and h == 12:  # quarter to 12 pm is 11:45 am
            ap = " am" if "pm" in ap else " pm"
        return f"at {12 if h == 1 else h - 1}:45{ap}"
    return f"at {h}:{'30' if kind == 'half past' else '15'}{ap}"


def _min_past(m: re.Match[str]) -> str:
    said = m.group(2).lower().replace("-", " ")
    mins = 25 if said in ("twenty five", "25") else _n(said)
    h, ap = _n(m.group(4)), (m.group(5) or "").strip().lower()
    if m.group(3).lower() == "to":
        if ap and h == 12:  # ten to 12 pm is 11:50 am
            ap = "am" if ap == "pm" else "pm"
        h, mins = 12 if h == 1 else h - 1, 60 - mins
    return f"{m.group(1)} {h}:{mins:02d}" + (f" {ap}" if ap else "")


def tidy(body: str, now: datetime | None = None) -> str:
    """The reminder body with spoken times rewritten; the same string when there is nothing to rewrite."""
    t = " ".join(body.split())
    t = _FILLER.sub("", t)
    t = _HEDGE.sub(lambda m: m.group(1) + " ", t)
    t = _ISH.sub(lambda m: str(_WORDS.get(m.group(1).lower(), m.group(1))), t)
    t = _PAST_WORD.sub(lambda m: f"{m.group(1)} {_WORDS[m.group(2).lower()]}", t)
    t = _PAST_NUM.sub(_past, t)
    t = _MIN_PAST.sub(_min_past, t)
    t = _AT_WORD.sub(
        lambda m: (
            f"{m.group(1)} {_WORDS[m.group(2).lower()]}"
            + (f":{_MIN_WORDS[m.group(3).lower()]:02d}" if m.group(3) else "")
        ),
        t,
    )
    t = _DOT_CLOCK.sub(r"\1:\2 \3", t)
    t = _MILITARY.sub(r"\1 \2:\3", t)
    t = _HALF_A.sub(lambda m: f"in {_n(m.group(1)) * 60 + 30} minutes", t)
    t = _HALF_B.sub(lambda m: f"in {_n(m.group(1)) * 60 + 30} minutes", t)
    t = _H_M.sub(lambda m: f"in {_n(m.group(1)) * 60 + _n(m.group(2))} minutes", t)
    t = _COUPLE.sub(lambda m: f"in 2 {m.group(1)}", t)
    t = _SECONDS.sub(lambda m: f"in {max(1, math.ceil(int(m.group(1)) / 60))} minutes", t)
    t = _FROM_NOW.sub(lambda m: f"in {_n(m.group(1))} {m.group(2)}", t)
    t = _AFTER_N.sub(lambda m: f"in {_n(m.group(1))} {m.group(2)}", t)
    t = _IN_BARE.sub(r"in \1 minutes", t)
    t = _BEFORE.sub(_before, t)
    t = _before_event(t)
    t = _ON_ORDINAL.sub(lambda m: f"on the {_ord(_ORDINALS.index(m.group(1).lower()) + 1)}", t)
    t = _WEEKEND.sub(_weekend(now), t)
    t = _EOD.sub("by eod", t)
    t = _FIRST_THING.sub("tomorrow morning", t)
    t = _HOLIDAY.sub(lambda m: "on " + _HOLIDAY_DAY[m.group(1).lower().replace("'", "")], t)
    t = " ".join(t.split())
    return body if t == " ".join(body.split()) else t


def day_is_over(body: str) -> bool:
    """True when the reminder names a day that has gone ("yesterday at 5", "last Monday"): it is asked about, never
    set for today. "the report I promised yesterday" is a title."""
    t = " ".join(body.split()).strip(" .,!?")
    if _OVER_HEAD.search(t) or _OVER_CLOCK.search(t):
        return True
    m = _OVER_TAIL.search(t)
    return m is not None and _PAST_VERB.search(m.group(1)) is None


DAY_OVER = "That day has already passed. Which day should I remind you?"


def later_today(body: str, due: str, clock: str, now: datetime) -> str | None:
    """A clock that is already over today, read again: a bare "at 8" said at 2 pm is 8 this evening, and "midnight"
    is the one coming. The new "YYYY-MM-DDTHH:MM", or None when the morning was said ("8 am", "08:00") or nothing
    later fits."""
    if due != now.date().isoformat():
        return None
    h, mi = int(clock[:2]), int(clock[3:5])
    if clock == "00:00" and re.search(r"\bmidnight\b", body, _I):
        return f"{(now.date() + timedelta(days=1)).isoformat()}T00:00"
    if not 7 <= h <= 11 or _MORNING_SAID.search(body):
        return None
    later = now.replace(hour=h + 12, minute=mi, second=0, microsecond=0)
    return later.strftime("%Y-%m-%dT%H:%M") if later > now else None
