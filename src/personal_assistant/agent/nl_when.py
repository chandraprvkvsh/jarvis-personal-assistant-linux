"""When, which day, how urgent: the deterministic reading of a task or reminder sentence.

`parse(body, now, mode)` takes the words after "remind me" / "add a task" and returns the user's own title with the
time, day and priority words taken out, plus the ISO day, the "HH:MM" clock and the Planner priority (1 high, 2 normal,
3 low). Times and days may come first, last or in the middle ("at 6 pm today to call the CA", "call Ravi at 4 pm
tomorrow", "on the 5th of January at 11 am to pay the GST"), in English or Hinglish ("kal subah 8 baje"), with the
usual speech-to-text noise ("at for pm", "tomorow", "2day"). A time or date that cannot exist ("25:00", "13 pm",
"31 February") is never guessed: `problem` holds the question to ask, and the caller writes nothing.

Rules for the title (ing is kept otherwise):
- today/tonight/tomorrow/aaj/kal and a clock ("at 6 pm", "9:30") are taken from anywhere;
- a weekday or a date is taken when a preposition says it is the due day ("by Thu", "due Friday", "on the 28th",
  "Friday tak"), or when it stands at the start or the end; "prepare Monday standup notes" keeps its Monday;
- priority words are taken from the edges or with "priority" ("high priority", "p1", "urgent", "zaroori hai"); "email the
  important client" keeps its word.
Regexes are linear (no nested quantifiers on overlapping text); input is capped at MAX_CHARS.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from personal_assistant.config import user_tz

MAX_CHARS = 400
_I = re.I

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WD_ABBR = {"mon": 0, "tue": 1, "tues": 1, "wed": 2, "weds": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4, "sat": 5,
            "sun": 6}  # fmt: skip
_WD_HI = {"somvar": 0, "somwar": 0, "mangalvar": 1, "mangalwar": 1, "budhvar": 2, "budhwar": 2, "guruvar": 3,
          "guruwar": 3, "brihaspativar": 3, "shukravar": 4, "shukrawar": 4, "shanivar": 5, "shaniwar": 5,
          "ravivar": 6, "raviwar": 6, "itvaar": 6, "itwar": 6}  # fmt: skip
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MONTH_NAME = {v: k.capitalize() for k, v in _MONTHS.items() if len(k) > 3 or k == "may"}
_WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "for": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}  # fmt: skip
_WORD_MIN = {"fifteen": 15, "thirty": 30, "forty five": 45, "forty-five": 45, "o'clock": 0, "oclock": 0}

# speech-to-text and typing noise, whole words only
_TYPOS = {
    "tomorow": "tomorrow", "tommorow": "tomorrow", "tommorrow": "tomorrow", "tomorro": "tomorrow",
    "tmrw": "tomorrow", "tmw": "tomorrow", "tmr": "tomorrow", "2morrow": "tomorrow", "2moro": "tomorrow",
    "2day": "today", "tdy": "today", "tday": "today", "todya": "today", "tonite": "tonight", "2nite": "tonight",
    "firday": "friday", "fridya": "friday", "thrusday": "thursday", "thursay": "thursday", "wenesday": "wednesday",
    "wednsday": "wednesday", "wensday": "wednesday", "tuesay": "tuesday", "teusday": "tuesday", "mondya": "monday",
    "saturaday": "saturday", "sunady": "sunday",
}  # fmt: skip
_TYPO_RE = re.compile(r"\b(" + "|".join(map(re.escape, _TYPOS)) + r")\b", _I)

PRIORITY_WORDS = {"high": 1, "top": 1, "urgent": 1, "medium": 2, "normal": 2, "low": 3}


@dataclass(frozen=True)
class When:
    title: str
    due: str | None = None  # ISO day
    clock: str | None = None  # "HH:MM"
    priority: int | None = None  # 1 high, 2 normal, 3 low (the Planner's scale)
    problem: str | None = None  # the question to ask instead of writing anything
    clock_phrase: str | None = None  # the words the clock came from ("by 5 pm"), for a task's next action


# ---------------------------------------------------------------------------------------------------- noise
def canon(text: str) -> str:
    """Repair common noise in a task or reminder sentence: typo'd day words, 'at for pm', '7 30 pm', 'p.m.'."""
    t = " ".join(text.split())[:MAX_CHARS]
    t = _TYPO_RE.sub(lambda m: _TYPOS[m.group(1).lower()], t)
    # "remind me day after at noon" is the day after tomorrow ("the day after ..." points at something
    # else, and so do, "a day after", "one day after", "every day after")
    t = re.sub(r"(?<!\bthe )(?<!\ba )(?<!\bone )(?<!\d )(?<!\bevery )(?<!\beach )(?<!\bnext )\bday after\b"
               r"(?=\s+(?:at (?:\d|noon\b)|morning\b|afternoon\b|evening\b|night\b|to\b|about\b)|$)",
               "day after tomorrow", t, flags=_I)  # fmt: skip
    t = re.sub(r"\b([ap])\.\s?m\.?(?=\s|$|[,;!?])", r"\1m", t, flags=_I)
    t = re.sub(
        r"\b(at|by|around|before)\s+(" + "|".join(_WORD_NUM) + r")(?:\s+(fifteen|thirty|forty[ -]five))?"
        r"(?=\s*(?:am|pm|o'?clock)\b)",
        lambda m: (
            f"{m.group(1)} {_WORD_NUM[m.group(2).lower()]}"
            + (f":{_WORD_MIN[m.group(3).lower()]:02d}" if m.group(3) else "")
        ),
        t,
        flags=_I,
    )
    t = re.sub(r"\b(\d{1,2})\s*o'?clock\b", r"\1", t, flags=_I)
    t = re.sub(r"\b(\d{1,2}) ([0-5]\d)\s*(am|pm)\b", r"\1:\2 \3", t, flags=_I)  # "7 30 pm"
    return t


# "whats on my plat today", "wat r my tasks": plain data questions with noise, put in the words the read rules know
_Q_FIX = (
    (re.compile(r"\b(?:wat|wht|whta)\b", _I), "what"),
    (re.compile(r"\bwhats\b", _I), "what's"),
    (re.compile(r"^what r\b", _I), "what are"),
    (re.compile(r"\bplat\b", _I), "plate"),
    (re.compile(r"\b(?:2day|tdy|tday|todya)\b", _I), "today"),
    (re.compile(r"\b(?:tmrw|tmr|tomorow|tommorow)\b", _I), "tomorrow"),
)
_HI_LIST = re.compile(
    r"^(?:mere|meri|mera) (?:tasks?|kaam|to-?dos?)(?: (?:dikhao|dikha do|batao|bata do|list karo))$", _I
)


def canon_question(text: str) -> str:
    """Typo'd or Hinglish data questions put in canonical words; anything that is not a short question is returned as is."""
    t = " ".join(text.split())
    if len(t) > 120 or not re.match(r"^(?:wh|wat|wht|any|show|list|mere|meri|mera|aaj|kal|is|are|do)", t, _I):
        return text
    if _HI_LIST.match(t.rstrip("?.! ")):
        return "show my tasks"
    out = t
    for rx, rep in _Q_FIX:
        out = rx.sub(rep, out)
    out = re.sub(
        r"^what (?:do i have|have i got)(?: on| due)? (this week|tomorrow)\s*\??$",
        r"what's due \1",
        out,
        flags=_I,
    )
    return out if out != t else text


# ---------------------------------------------------------------------------------------------------- impossible
def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


_BAD_HM = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")
_AMPM = re.compile(r"(?<![\d:])(\d{1,3})(?::(\d{2}))?\s*(am|pm)\b", _I)
_BARE_AT = re.compile(  # "by 30 June" is a date, not an hour
    r"\b(?:at|by|@)\s+(\d{2,3})(?![\w:])(?!\s+(?:of\s+)?(?:" + _MONTH_RE + r")\b)", _I
)
_BAJE = re.compile(r"(?<![\d:])(\d{2,3})\s*baje\b", _I)
_YEAR = r"(?:,?\s+(\d{4})\b)?"
_DAY_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MONTH_RE + r")\b" + _YEAR, _I)
_MONTH_DAY = re.compile(r"\b(" + _MONTH_RE + r")\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b" + _YEAR, _I)
# "the 50th anniversary cake" counts something; "on the 32nd" and "the 32nd" before a time or at the end are dates
_BAD_ORD = re.compile(
    r"\b(?:(?:on|by|due|before|until)\s+(?:the\s+)?(\d{1,3})(?:st|nd|rd|th)\b"
    r"(?!\s+(?:anniversary|birthday|floor|street|customer|user|order|episode|edition|percentile)\b)"
    r"|the\s+(\d{1,3})(?:st|nd|rd|th)\b(?=\s*(?:$|[,.!?]|(?:at|by)\b)))",
    _I,
)
# "tomorrow midnight" is the start of that day to some and its end to others: asked, never guessed
_DAY_MIDNIGHT = re.compile(r"\b(?P<day>tomorrow|today|kal|aaj|" + "|".join(_WEEKDAYS) + r")\s+midnight\b", _I)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _year_for(month: int, day: int, today: date) -> int:
    """The year of the next (month, day) on or after today; 29 February may not exist in it (`_bad_date`)."""
    y = today.year
    if (month, day) < (today.month, today.day):
        y += 1
    return y


def impossible(text: str, today: date) -> str | None:
    """The question to ask when the sentence names a time or a date that cannot exist; None when all is well."""
    for m in _BAD_HM.finditer(text):
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            return f"{m.group(0)} isn't a time on the clock. What time should I use?"
    for m in _AMPM.finditer(text):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        ap = m.group(3).lower()
        if h == 0 or h > 12 or mi > 59:
            hint = f" Did you mean {h - 12} pm, or {h:02d}:00?" if 13 <= h <= 23 and ap == "pm" else ""
            return (
                f"'{m.group(0)}' isn't a time.{hint} What time should I use?"
                if not hint
                else f"'{m.group(0)}' isn't a time.{hint}"
            )
    for rx in (_BARE_AT, _BAJE):
        for m in rx.finditer(text):
            if int(m.group(1)) > 23:
                return f"'{m.group(0)}' isn't a time on the clock. What time should I use?"
    for m in _DAY_MONTH.finditer(text):
        q = _bad_date(int(m.group(1)), _MONTHS[m.group(2).lower()], today, m.group(3))
        if q:
            return q
    for m in _MONTH_DAY.finditer(text):
        q = _bad_date(int(m.group(2)), _MONTHS[m.group(1).lower()], today, m.group(3))
        if q:
            return q
    for m in _BAD_ORD.finditer(text):
        n = int(m.group(1) or m.group(2))
        if n == 0 or n > 31:
            return f"No month has a {_ord(n)}. Which date did you mean?"
    for m in _ISO.finditer(text):
        try:
            date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return f"{m.group(0)} isn't a date on the calendar. Which day did you mean?"
    return None


def impossible_stripped(text: str) -> str:
    """`text` without its time and date words, valid or not: the title kept while the user is asked for a real time."""
    t = canon(text)
    for rx in (_BAD_HM, _AMPM, _BARE_AT, _BAJE, _DAY_MONTH, _MONTH_DAY, _BAD_ORD, _ISO, _DAY_MIDNIGHT):
        t = rx.sub(" ", t)
    t = re.sub(r"\b(?:at|on|by|due)\s+(?=\s|$|to\b)", " ", t, flags=_I)
    return " ".join(t.split())


def _bad_date(day: int, month: int, today: date, year: str | None = None) -> str | None:
    y = int(year) if year else _year_for(month, day, today)
    if (month, day) == (2, 29) and not year and not calendar.isleap(y):
        leap = next(n for n in range(y, y + 9) if calendar.isleap(n))
        return f"The next 29 February is in {leap}. Do you mean 29 February {leap}, or 28 February {y}?"
    if day < 1 or day > calendar.monthrange(y, month)[1]:
        return f"{_MONTH_NAME[month]} has no {_ord(day)}. Which day did you mean?"
    return None


# ---------------------------------------------------------------------------------------------------- clocks
_PREP_T = r"(?:at|by|@|around|before|for)"
_CLOCK_EN = re.compile(
    r"(?:\b"
    + _PREP_T
    + r"\s+)?(?<![\d:])(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)\b"  # "6 pm", "at 6:30pm"
    r"|\b"
    + _PREP_T
    + r"\s+(?P<h2>\d{1,2})(?::(?P<m2>\d{2}))?(?![\w:])(?!\s*(?:of\b|"
    + r"(?:"
    + _MONTH_RE
    + r")\b))"  # "at 4", also "at 5 decorate the hall"
    r"|(?<![\d:])(?P<h3>\d{1,2}):(?P<m3>\d{2})(?![\d:])",  # "16:30"
    _I,
)
_CLOCK_PAST = re.compile(
    r"(?:\b"
    + _PREP_T
    + r"\s+)?\b(?P<kind>half past|quarter past|quarter to)\s+(?P<h>\d{1,2})(?:\s*(?P<ap>am|pm))?\b",
    _I,
)
_CLOCK_WORD = re.compile(r"\b(?:at|by|around)\s+(?P<w>noon|midday|midnight|eod|end of (?:the )?day)\b", _I)
# reminders only: "tomorrow noon", "noon tomorrow"; "the noon meeting" stays in the title
_DAY_NOON = re.compile(
    r"\b(?:tomorrow|today|kal|aaj|" + "|".join(_WEEKDAYS) + r")\s+(?P<w>noon|midday)\b"
    r"|\b(?P<w2>noon|midday)(?=\s+(?:tomorrow|today)\b)",
    _I,
)
# "at 4 in the morning", "at 9 at night"; without "at" only when the hour starts the text ("7 in the evening")
_CLOCK_PART = re.compile(
    r"(?:^|\b(?P<prep>at|by|around|before)\s+)(?P<h>\d{1,2})(?::(?P<m>[0-5]\d))?\s+"
    r"(?:in the (?P<dp>morning|afternoon|evening)|at (?P<night>night))\b",
    _I,
)


def _clock_part(m: re.Match[str]) -> str:
    """'at 4 in the morning' -> 'at 4 am'. An hour that does not fit its part of the day is left as said."""
    h, part = int(m.group("h")), (m.group("dp") or m.group("night")).lower()
    if part == "morning":
        ap = "am" if 1 <= h <= 11 else ""
    elif part == "night":
        ap = "am" if h == 12 or 1 <= h <= 4 else "pm" if 6 <= h <= 11 else ""
    else:
        ap = "pm" if 1 <= h <= 11 or (h == 12 and part == "afternoon") else ""
    if not ap:
        return m.group(0)
    return f"{m.group('prep') or 'at'} {h}" + (f":{m.group('m')}" if m.group("m") else "") + f" {ap}"


_DAYPART = re.compile(
    r"\b(?:(?P<pre>this|in the)\s+(?P<dp>morning|afternoon|evening)|(?P<dp2>tonight))\b"
    r"|\b(?P<lead>tomorrow|today|kal|aaj)\s+(?P<dp3>morning|afternoon|evening|night)\b",
    _I,
)
_CLOCK_NEXT = re.compile(
    r"(?:\s{0,9},\s{0,9}|\s{0,18})(?:(?:at|by|@|around|before)\s{1,9})?(?:\d|half past|quarter (?:past|to))", _I
)
_CLOCK_LAST = re.compile(r"(?:^|\s)\d{1,2}(?::\d{2})?\s*$")
_ABOUT_PART = re.compile(r"\b(?:from|since|of)\s*$", _I)


def _morning_clock(text: str, m: re.Match[str]) -> bool:
    """Whether a `_DAYPART` match is the morning of the clock: "tomorrow morning ... at 5", "this morning at 5", "at 5 this
    morning". In "the notes from this morning at 4" the morning describes the notes."""
    if (m.group("dp") or m.group("dp3") or "").lower() != "morning" or _ABOUT_PART.search(text[: m.start()]):
        return False
    return bool(m.group("lead") or _CLOCK_NEXT.match(text, m.end()) or _CLOCK_LAST.search(text[: m.start()]))


_DP_CLOCK = {
    "morning": "09:00",
    "afternoon": "15:00",
    "evening": "18:00",
    "night": "21:00",
    "tonight": "21:00",
}
_WORD_CLOCK = {"noon": "12:00", "midday": "12:00", "midnight": "00:00", "eod": "17:00"}


def _hm(h: int, mi: int, ap: str | None, pm_hint: bool, literal: bool = False) -> str | None:
    """`literal`: written the 24-hour way ("02:15", a leading zero), so the hour is taken as written."""
    if mi > 59:
        return None
    if literal and not ap:
        return f"{h:02d}:{mi:02d}" if h <= 23 else None
    if ap:
        if not 1 <= h <= 12:
            return None
        h = (h % 12) + (12 if ap.lower() == "pm" else 0)
    elif h > 23:
        return None
    elif pm_hint and 1 <= h <= 11:
        h += 12
    elif 1 <= h <= 6:  # a bare hour is a working hour: 1-6 pm, 7-11 am (as router.parse_clock)
        h += 12
    return f"{h:02d}:{mi:02d}"


def _cut(text: str, m: re.Match[str]) -> str:
    return (text[: m.start()] + " " + text[m.end() :]).strip()


# ---------------------------------------------------------------------------------------------------- days
_PREP_D = r"(?:due on|due by|due date|due|on|by|before|until|till|for|from|this|coming)"
_POST_D = r"(?:\s+(?:tak|ko|ke liye))?"
_WD_FULL = "|".join(_WEEKDAYS)
_WD_ABBR_RE = "|".join(sorted(_WD_ABBR, key=len, reverse=True))
_WD_HI_RE = "|".join(sorted(_WD_HI, key=len, reverse=True))

_NUMS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
}  # fmt: skip
# "cream for sun damage", "prep for SAT maths": only these phrases are not days; "for Sat dinner" is Saturday
_WD_NOT_DAY = re.compile(
    r"(?:for|from|before|until|till)\s+(?:sun\s+(?:damage|cream|protection|exposure|hats?|burn|screen|block|safety)"
    r"|sat\s+(?:maths?|prep|exams?|scores?))\b",
    _I,
)
# "Sunday school prep": a name, not a due day (with a clock beside it the weekday is still the day)
_WD_NAME = re.compile(
    r"^\s+(?:school|roast|stand-?up|newsletter|notes|times|paper|league|sync|retro|agenda|market|mass|report)\b",
    _I,
)

_DAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso", re.compile(r"(?:\b" + _PREP_D + r"\s+)?\b(\d{4}-\d{2}-\d{2})\b" + _POST_D, _I)),
    ("dat", re.compile(r"(?:\b" + _PREP_D + r"\s+)?\b(?:the\s+)?day after tomorrow\b" + _POST_D, _I)),
    (
        "dm",
        re.compile(
            r"(?:\b"
            + _PREP_D
            + r"\s+)?\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?("
            + _MONTH_RE
            + r")\b"
            + _YEAR
            + _POST_D,
            _I,
        ),
    ),
    (
        "md",
        re.compile(
            r"(?:\b"
            + _PREP_D
            + r"\s+)?\b("
            + _MONTH_RE
            + r")\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b"
            + _YEAR
            + _POST_D,
            _I,
        ),
    ),
    (
        "eow",
        re.compile(
            r"(?:\b(?:by|before|until|till|at)\s+)?\b(?:the\s+)?(?:end of (?:the |this )?week|eow)\b", _I
        ),
    ),
    (
        "eom",
        re.compile(r"(?:\b(?:by|before|until|till|at)\s+)?\b(?:the\s+)?end of (?:the |this )?month\b", _I),
    ),
    (
        "rel",
        re.compile(
            r"(?:\b(?:by|due|within)\s+)?\bin\s+(\d{1,2}|" + "|".join(_NUMS) + r")\s+(days?|weeks?)\b",
            _I,
        ),
    ),
    ("nextweek", re.compile(r"(?:\b(?:by|due)\s+)?\bnext week\b", _I)),
    (
        "word",
        re.compile(
            r"(?:\b(?:" + _PREP_D + r")\s+)?\b(today|tonight|tomorrow|aaj|kal|parso|parson)\b(?!')" + _POST_D,
            _I,
        ),
    ),
    (
        "wd_prep",
        re.compile(
            r"\b(?:"
            + _PREP_D
            + r"|next)\s+(?:(?:next|this|coming)\s+)?("
            + _WD_FULL
            + r"|"
            + _WD_ABBR_RE
            + r")\b(?!')"
            + _POST_D,
            _I,
        ),
    ),
    ("wd_post", re.compile(r"\b(" + _WD_FULL + r"|" + _WD_HI_RE + r")\s+(?:tak|ko|ke liye)\b", _I)),
    (
        "ord",
        re.compile(
            r"\b(?:on|by|due|before|until|till|for)\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b" + _POST_D, _I
        ),
    ),
    ("ord_the", re.compile(r"\bthe\s+(\d{1,2})(?:st|nd|rd|th)\b", _I)),
)
_WD_EDGE = re.compile(
    r"^(?:(?:on|next|this)\s+)?(" + _WD_FULL + r")\b(?!')|\b(?:(?:on|next|this)\s+)?(" + _WD_FULL + r")$", _I
)


def _weekday(i: int, today: date) -> str:
    delta = (i - today.weekday()) % 7 or 7
    return (today + timedelta(days=delta)).isoformat()


def _next_md(month: int, day: int, today: date, year: str | None = None) -> str | None:
    y = int(year) if year else _year_for(month, day, today)
    try:
        return date(y, month, day).isoformat()
    except ValueError:
        return None


def _next_ord(n: int, today: date) -> str | None:
    y, mo = today.year, today.month
    for _ in range(14):
        if 1 <= n <= calendar.monthrange(y, mo)[1] and date(y, mo, n) >= today:
            return date(y, mo, n).isoformat()
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return None


def _day_of(kind: str, m: re.Match[str], today: date) -> str | None:
    if kind == "iso":
        try:
            return date.fromisoformat(m.group(1)).isoformat()
        except ValueError:
            return None
    if kind == "dat":
        return (today + timedelta(days=2)).isoformat()
    if kind == "dm":
        return _next_md(_MONTHS[m.group(2).lower()], int(m.group(1)), today, m.group(3))
    if kind == "md":
        return _next_md(_MONTHS[m.group(1).lower()], int(m.group(2)), today, m.group(3))
    if kind == "eow":
        return (today + timedelta(days=(4 - today.weekday()) % 7)).isoformat()
    if kind == "eom":
        return date(today.year, today.month, calendar.monthrange(today.year, today.month)[1]).isoformat()
    if kind == "rel":
        g = m.group(1).lower()
        n = int(g) if g.isdigit() else _NUMS[g]
        return (today + timedelta(days=n * (7 if m.group(2).lower().startswith("week") else 1))).isoformat()
    if kind == "nextweek":
        return (today + timedelta(days=7)).isoformat()
    if kind == "word":
        w = m.group(1).lower()
        if w in ("today", "tonight", "aaj"):
            return today.isoformat()
        if w in ("tomorrow", "kal"):
            return (today + timedelta(days=1)).isoformat()
        return (today + timedelta(days=2)).isoformat()  # parso: a task due date (reminders ask first: router)
    if kind in ("wd_prep", "wd_post"):
        w = m.group(1).lower()
        i = _WEEKDAYS.index(w) if w in _WEEKDAYS else _WD_ABBR.get(w, _WD_HI.get(w))
        return _weekday(int(i), today) if i is not None else None
    if kind in ("ord", "ord_the"):
        return _next_ord(int(m.group(1)), today)
    return None


def _take_day(text: str, today: date, clocked: bool = False) -> tuple[str, str | None, str]:
    """(text without the day phrase, ISO day or None, the day word) for the first day phrase found."""
    for kind, rx in _DAY_PATTERNS:
        m = next((x for x in rx.finditer(text) if not _WD_NOT_DAY.match(text, x.start())), None)
        if m is None:
            continue
        if kind == "ord_the" and not re.match(r"^\s*(?:,|at|by|$)", text[m.end() :], _I):
            continue  # "the 28th" alone only before a time or at the end ("on the 28th at 10 am" is caught above)
        d = _day_of(kind, m, today)
        if d is not None:
            if m.group(0).lower().startswith("due") and re.search(
                r"\b(?:is|are|was|were|be)\s*$", text[: m.start()], _I
            ):
                return (
                    (text[: m.start()] + " due " + text[m.end() :]).strip(),
                    d,
                    m.group(0).lower(),
                )  # "rent is due"
            return _cut(text, m), d, m.group(0).lower()
    e = _WD_EDGE.search(text.strip(" ,.;:-"))
    if (
        e is not None
    ):  # a bare weekday at the start or the end is the due day; in the middle it is part of the title
        s = text.strip(" ,.;:-")
        w = (e.group(1) or e.group(2)).lower()
        if e.group(1) and not clocked and _WD_NAME.match(s[e.end() :]):
            return text, None, ""
        return _cut(s, e), _weekday(_WEEKDAYS.index(w), today), w
    return text, None, ""


# ---------------------------------------------------------------------------------------------------- priority
_PRI_PHRASE = re.compile(
    r"(?:\b(?:it'?s|its|it is|this is|that'?s|make it|mark it(?: as)?|set it(?: as| to)?)\s+)?(?:\ba\s+)?"
    r"\b(high|top|low|medium|normal)[- ]priority\b"
    r"|\bpriority\s*[:=-]?\s*(high|top|low|medium|normal|[123])\b",
    _I,
)
_PRI_P = re.compile(r"(?:^|[\s,(\[-])\(?\b[pP]([123])\b\)?(?=$|[\s,.;:)\]!])")
# one word at the very end; the filler before it ("it's", "very") is trimmed in code, so the pattern stays linear
_PRI_TAIL = re.compile(
    r"(?:^|(?<=[\s,;(-]))(urgent|urgently|asap|important|critical|zaroori|zaruri|jaruri|jaroori)"
    r"(?:[ ](?:hai|he|h))?[!.)]*$",
    _I,
)
_PRI_FILLER = ("it's", "its", "it is", "this is", "very", "super", "bahut")
_PRI_HEAD = re.compile(r"^(urgent|asap|important|critical)\b\s*[:,-]?\s*", _I)


def _take_priority(text: str) -> tuple[str, int | None]:
    m = _PRI_PHRASE.search(text)
    if m:
        w = (m.group(1) or m.group(2)).lower()
        return _cut(text, m), int(w) if w.isdigit() else PRIORITY_WORDS[w]
    s = text.strip(" ,.;:-!")
    for m2 in _PRI_P.finditer(s):  # "p1" only at an edge: "the P1 incident" is a title
        before, after = s[: m2.start()].strip(" ,(-"), s[m2.end() :].strip(" ,)-.!")
        if not before or not after:
            return _cut(s, m2), int(m2.group(1))
    m3 = _PRI_TAIL.search(s)
    if m3:
        head = s[: m3.start()].rstrip(" ,;(-")
        for _ in range(4):  # "it's very urgent": drop the filler words just before the word
            low = head.lower()
            w = next((f for f in _PRI_FILLER if low == f or low.endswith(" " + f)), None)
            if w is None:
                break
            head = head[: len(head) - len(w)].rstrip(" ,;(-")
        return head, 1
    m4 = _PRI_HEAD.match(s)
    if m4:
        return _cut(s, m4), 1
    return text, None


# ---------------------------------------------------------------------------------------------------- the parse
_LEAD = re.compile(r"^(?:(?:to|too|2|that|about|ki|ko|ke|-|:|,)\s+|[-:,]\s*)+", _I)
_TRAIL_WORDS = ("and", "at", "on", "by", "for", "to", "ko", "ki", "due date")


def _strip_trail(t: str) -> str:
    """Drop dangling connectors and punctuation at the end ("call the CA and", "send it by"); a loop, not a regex."""
    for _ in range(8):
        t = t.rstrip(" ,;:-!")
        low = t.lower()
        w = next((x for x in _TRAIL_WORDS if low.endswith(" " + x)), None)
        if w is None:
            return t
        t = t[: len(t) - len(w)]
    return t


def _tidy(t: str) -> str:
    t = re.sub(r"\(\s*\)", " ", t)
    t = re.sub(r"(?<!\s)\s+([,;:.!])", r"\1", " ".join(t.split()))
    t = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t)
    for _ in range(3):
        t = _strip_trail(_LEAD.sub("", t.strip())).strip(" ,.;:-!")
    return t


def parse(body: str, now: datetime | None = None, mode: str = "reminder", today: date | None = None) -> When:
    """Read the time, the day and (tasks) the priority out of `body`. `mode` is "reminder" or "task".

    Tasks take a clock only with a preposition ("by 5 pm") and keep daypart words; reminders take any clock and
    "this evening" / "tomorrow morning". A clock with no day means today (the caller handles a time already past)."""
    now = now or datetime.now(user_tz())
    base = today or now.date()
    text = canon(body)
    q = impossible(text, base)
    if q is not None:
        return When(title="", problem=q)
    clock: str | None = None
    phrase: str | None = None
    due: str | None = None
    pm_hint = am_hint = False
    if mode == "reminder":
        text = _CLOCK_PART.sub(_clock_part, text)
    morning_first = (
        False  # a bare "at 2" / "at 2:15" (read as the afternoon) whose morning may still be ahead
    )
    from personal_assistant.agent import (
        router,
    )  # the Hinglish and relative readers live there (imported late: no cycle)

    if mode == "reminder":
        for m in router._REL.finditer(text):
            n = router._num_word(m.group("n"))
            if n is None:
                continue
            if not (
                m.group(0).lower().startswith("in ")
                or re.search(r"\b(?:baad|later|mein|me)$", m.group(0), _I)
            ):
                continue  # "study for 2 hours": a duration, not a delay
            delta = timedelta(minutes=n) if m.group("u").lower().startswith("min") else timedelta(hours=n)
            if timedelta(0) < delta <= timedelta(hours=72):
                at = datetime.combine(base, now.timetz()) + delta
                text, due, clock = _cut(text, m), at.date().isoformat(), at.strftime("%H:%M")
                break
        if clock is None:
            for m in router._HI_CLOCK_RE.finditer(text):
                dp = m.group("dp1") or m.group("dp2")
                if not (m.group("n") or dp):
                    continue
                c = (
                    router._hi_clock(m.group("n"), bool(m.group("half")), dp)
                    if m.group("n")
                    else router._DP_DEFAULT[dp.lower()]
                )
                if c is None:
                    continue
                if m.group("day"):
                    due = router.parse_date(m.group("day"), base)
                if (
                    due is None
                    and (dp or "").lower() in {"subah", "savere"}
                    and not re.search(r"\b(?:kal|aaj|tomorrow|today)\b", text, _I)
                ):
                    if datetime.fromisoformat(f"{base.isoformat()}T{c}").replace(tzinfo=now.tzinfo) <= now:
                        due = (
                            base + timedelta(days=1)
                        ).isoformat()  # a morning already gone means the next one
                text, clock = _cut(text, m), c
                break
        if clock is None:
            dp_m = _DAYPART.search(text)
            if dp_m is not None:
                said = (dp_m.group("dp") or dp_m.group("dp2") or dp_m.group("dp3") or "").lower()
                pm_hint, am_hint = (
                    said in ("evening", "tonight", "night", "afternoon"),
                    _morning_clock(text, dp_m),
                )
    if clock is None:
        mp = _CLOCK_PAST.search(text)
        if mp is not None:
            m = mp
            h = int(m.group("h"))
            k = m.group("kind").lower()
            mi = {"half past": 30, "quarter past": 15, "quarter to": 45}[k]
            ap = (m.group("ap") or "").lower() or None
            if k == "quarter to":
                if ap and h == 12:  # quarter to 12 pm is 11:45 am
                    ap = "am" if ap == "pm" else "pm"
                h = 12 if h == 1 else h - 1
            c = _hm(h, mi, ap or ("am" if am_hint and 1 <= h <= 11 else None), pm_hint) if h >= 0 else None
            if c:
                text, clock, phrase = _cut(text, m), c, m.group(0).strip()
    if clock is None:
        found = list(_CLOCK_EN.finditer(text))
        # "remind me to prep for the 2 pm call at 1 pm": a clock after at/by is the reminder time, others are title
        found.sort(key=lambda x: not re.match(r"(?i)(?:at|by|@|around|before)\b", x.group(0)))
        for m in found:
            early = False
            if m.group("h") is not None:
                c = _hm(int(m.group("h")), int(m.group("m") or 0), m.group("ap"), pm_hint)
            elif m.group("h2") is not None:
                if mode == "task" and not re.match(r"(?i)(?:at|by|before)\b", m.group(0)):
                    continue
                if re.match(r"(?i)for\b", m.group(0)):
                    continue  # "for 2" is a duration or a count, never a time
                h2 = m.group("h2")
                lit = m.group("m2") is not None and len(h2) == 2 and h2.startswith("0")  # "at 02:15": 24-hour
                ap = "am" if am_hint and not lit and 1 <= int(h2) <= 11 else None
                c = _hm(int(h2), int(m.group("m2") or 0), ap, pm_hint, lit)
                early = (
                    c is not None and not lit and not pm_hint and not am_hint and 1 <= int(h2) <= 6
                )  # read as 1-6 pm above
            else:
                if mode == "task":
                    continue
                h3 = int(m.group("h3"))
                lit3 = (
                    m.group("h3").startswith("0") and len(m.group("h3")) == 2
                )  # "02:15": as written, even at night
                c = (
                    f"{h3 + (12 if pm_hint and not lit3 and h3 < 12 else 0):02d}:{m.group('m3')}"
                    if h3 <= 23
                    else None
                )
            if c is None:
                continue
            if mode == "task" and not m.group(0).lower().startswith(("at", "by", "before")):
                continue
            text, clock, phrase = _cut(text, m), c, m.group(0).strip()
            morning_first = early and mode == "reminder"
            break
    if clock is None:
        mw = _CLOCK_WORD.search(text)
        if mw is not None:
            m = mw
            w = m.group("w").lower()
            c = _WORD_CLOCK.get(w, "17:00")
            text, clock, phrase = _cut(text, m), c, m.group(0).strip()
    if (
        clock is None and mode == "reminder"
    ):  # after the clock readers: "the Friday midnight show at 5 pm" is clear
        md0 = _DAY_MIDNIGHT.search(text)
        if md0 is not None:
            day = md0.group("day")
            return When(
                title="",
                problem=f"Is that 12 am at the start of {day}, or at the end of it? Please say the date and time.",
            )
    if clock is None and mode == "reminder":
        mn = _DAY_NOON.search(text)
        if mn is not None:
            g = "w" if mn.group("w") else "w2"
            text, clock, phrase = f"{text[: mn.start(g)]} {text[mn.end(g) :]}", "12:00", mn.group(g)
    if clock is None and mode == "reminder":
        md = _DAYPART.search(text)
        if md is not None:
            m = md
            dp = (m.group("dp") or m.group("dp2") or m.group("dp3")).lower()
            clock = _DP_CLOCK[dp]
            if m.group("lead"):
                due = due or router.parse_date(m.group("lead"), base)
            elif m.group("dp2") or m.group("pre"):
                due = due or base.isoformat()
            text = _cut(text, m)
    priority: int | None = None
    for _ in range(3):
        changed = False
        if due is None:
            t2, d, _w = _take_day(text, base, clock is not None)
            if d is not None:
                text, due, changed = t2, d, True
        if mode == "task" and priority is None:
            t2, p = _take_priority(text)
            if p is not None:
                text, priority, changed = t2, p, True
        if not changed:
            break
    if clock and due is None:
        due = base.isoformat()
    if morning_first and clock and due == now.date().isoformat() and base == now.date():
        # at 02:12, "at 2:15" is the one in three minutes, not this afternoon: the nearest one still coming
        am = f"{int(clock[:2]) - 12:02d}{clock[2:]}"
        if datetime.fromisoformat(f"{due}T{am}").replace(tzinfo=now.tzinfo) > now:
            clock = am
    return When(title=_tidy(text)[:200], due=due, clock=clock, priority=priority, clock_phrase=phrase)
