"""Fast path: regex intents that skip the model. Builds typed calls for the same registry,
which run under the same policy. Router matches answer at once, with no model call (the "(instant)" label was dropped).

Some intents name an item ("mark the invoice task done", "snooze my next reminder"): `lookup` says what to resolve
through the read adapters (fuzzy title match) before the call is built. An ambiguous or missing match turns into a
short question (`Reply`) instead of a guess.
"""

from __future__ import annotations

import calendar
import functools
import json
import math
import re
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

from personal_assistant.agent import fuzzy
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import ToolResult

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_P = re.compile


@dataclass(frozen=True)
class Match:
    tool: str
    args: dict[str, Any]
    kind: str  # used by render()
    lookup: str | None = None  # "task" | "reminder": resolve an id before running
    query: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    then: tuple[
        Match, ...
    ] = ()  # further steps of a multi-step request ("start planner and vitalis"); each is dispatched separately


@dataclass(frozen=True)
class Reply:
    """The router answers directly (a question or a refusal) without running any tool.
    `kind` says why: reply (default) | clarify | no_action | refuse | info."""

    text: str
    kind: str = "reply"
    # a reminder whose time was impossible or past; the next turn may answer with just a time
    pending_title: str = ""


_NUMWORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_NUMW = "|".join(_NUMWORDS) + r"|\d{1,2}"
# Hinglish: kal = tomorrow (in a task context), aaj = today, parso = the day after tomorrow
_DAYWORD = (
    r"(?:day after tomorrow|tomorrow|tmrw|tmw|tonight|today|aaj|kal|parso|parson|\d{4}-\d{2}-\d{2}|"
    r"(?:next |on |this )?(?:" + "|".join(_WEEKDAYS) + r")|"
    r"in (?:" + _NUMW + r") (?:day|days|week|weeks)|next week)"
)


def parse_date(word: str, today: date | None = None) -> str | None:
    today = today or datetime.now(user_tz()).date()
    w = re.sub(r"\s+", " ", word.strip().lower())
    if w in {"today", "tonight", "aaj"}:
        return today.isoformat()
    if w in {"tomorrow", "tmrw", "tmw", "kal"}:
        return (today + timedelta(days=1)).isoformat()
    if w in {"day after tomorrow", "parso", "parson"}:
        return (today + timedelta(days=2)).isoformat()
    if w == "next week":
        return (today + timedelta(days=7)).isoformat()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", w):
        try:
            return date.fromisoformat(w).isoformat()
        except ValueError:
            return None
    m = re.fullmatch(r"in (" + _NUMW + r") (day|days|week|weeks)", w)
    if m:
        n = _NUMWORDS.get(m.group(1)) or int(m.group(1))
        return (today + timedelta(days=n * (7 if m.group(2).startswith("week") else 1))).isoformat()
    m = re.fullmatch(r"(?:the )?(\d{1,2})(?:st|nd|rd|th)", w)
    if m:  # "the 15th": the next time that day of the month comes round (today counts)
        n = int(m.group(1))
        y, mo = today.year, today.month
        for _ in range(14):
            if 1 <= n <= calendar.monthrange(y, mo)[1] and date(y, mo, n) >= today:
                return date(y, mo, n).isoformat()
            y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
        return None
    m = re.fullmatch(r"(?:next |on |this )?(" + "|".join(_WEEKDAYS) + ")", w)
    if m:
        delta = (_WEEKDAYS.index(m.group(1)) - today.weekday()) % 7 or 7
        return (today + timedelta(days=delta)).isoformat()
    return None


_CLOCK_TIME = r"\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?"
_TIME = r"(?:by|at|before|until)\s+(?:\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?|noon|midnight|evening|morning|afternoon|eod|end of day)"
# `(?<!\s)`: a tail is tried once from the start of a whitespace run, not from every space in it (quadratic before).
# The leftmost (and, with `$`, only) match always began at a run's start, so the results are the same.
_DAY_TAIL = re.compile(
    r"(?<!\s)(?:\s+(?:for|by|due|on|before|until|ko|tak|ke liye))?\s+("
    + _DAYWORD
    + r")(?:\s+(?:ko|tak))?\s*$",
    re.I,
)
_TIME_TAIL = re.compile(r"(?<!\s)\s+(" + _TIME + r")\s*$", re.I)
_ORD_TAIL = re.compile(
    r"(?<!\s)\s+(?:for|by|due|on|before|until)\s+((?:the\s+)?\d{1,2}(?:st|nd|rd|th))\s*$", re.I
)
_DAY_HEAD = re.compile(r"^(" + _DAYWORD + r")(?:\s+(?:ke liye|ko|tak))?\s+", re.I)
_DATE_TAIL = _DAY_TAIL  # kept for importers
_BARE_TAIL = _DAY_TAIL


def split_when(body: str, today: date | None = None) -> tuple[str, str | None, str | None]:
    """(title without the date phrase, ISO due date or None, time phrase or None), in the user's timezone.

    Handles a trailing or leading day phrase ("tomorrow", "on Friday", "next Monday", "in two days", "kal") and a trailing
    time phrase ("by 5 pm"). A time without a day means today."""
    text, due, when = body.strip(), None, None
    for _ in range(3):
        t = _TIME_TAIL.search(text)
        if t and when is None:
            when, text = t.group(1).strip(), text[: t.start()].strip()
            continue
        o = _ORD_TAIL.search(text)
        if o and due is None and text[: o.start()].strip():
            parsed = parse_date(o.group(1), today)
            if parsed:
                due, text = parsed, text[: o.start()].strip()
                continue
        d = _DAY_TAIL.search(text)
        if d and due is None and text[: d.start()].strip():
            due, text = parse_date(d.group(1), today), text[: d.start()].strip()
            continue
        h = _DAY_HEAD.match(text)
        if h and due is None and text[h.end() :].strip():
            due, text = parse_date(h.group(1), today), text[h.end() :].strip()
            continue
        break
    if when and due is None:
        due = (today or datetime.now(user_tz()).date()).isoformat()
    return text, due, when


# ---- reminder times: Hinglish ("6 baje", "shaam ko 7 baje", "kal subah", "do ghante baad") and relative ("in 2 hours")
_HI_NUM = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "chhah": 6, "cheh": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12,
}  # fmt: skip
_HI_NUM_RE = "|".join(sorted(_HI_NUM, key=len, reverse=True))
_DAYPART = r"(?:subah|savere|dopahar|shaam|sham|raat)"
_HI_CLOCK = (
    r"\b(?:(?P<day>aaj|kal|parso|parson)\s+)?"
    r"(?:(?P<dp1>" + _DAYPART + r")(?:\s+(?:ko|mein|me))?(?:\s+|$))?"
    r"(?:(?P<half>(?:sade|saade|sadhe)\s+)?(?P<n>\d{1,2}(?::\d{2})?|" + _HI_NUM_RE + r"|dedh|dhai)\s*baje"
    r"(?:\s+(?P<dp2>" + _DAYPART + r"))?)?\b"
)
_HI_CLOCK_RE = re.compile(_HI_CLOCK, re.I)
_DP_DEFAULT = {
    "subah": "09:00",
    "savere": "09:00",
    "dopahar": "13:00",
    "shaam": "18:00",
    "sham": "18:00",
    "raat": "21:00",
}
_REL = re.compile(
    r"\b(?:in\s+)?(?P<n>\d+(?:\.\d+)?|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    + _HI_NUM_RE
    + r"|aadha|aadhe|adha|half(?: an?)?|dedh|dhai)\s*(?P<u>hours?|hrs?|ghant[ea]|ghanta|minutes?|mins?|min)\b(?:\s+(?:baad|later|mein|me))?",
    re.I,
)


def _num_word(tok: str) -> float | None:
    t = tok.lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        return float(t)
    if t in {"a", "an"}:
        return 1.0
    if t in {"aadha", "aadhe", "adha"} or t.startswith("half"):
        return 0.5
    if t == "dedh":
        return 1.5
    if t == "dhai":
        return 2.5
    if t in _NUMWORDS:
        return float(_NUMWORDS[t])
    if t in _HI_NUM:
        return float(_HI_NUM[t])
    return None


def _hi_clock(n: str, half: bool, dp: str | None) -> str | None:
    """ "7" + shaam -> 19:00. A bare hour keeps the working-hours rule of parse_clock (1-6 pm, 7-11 am)."""
    n = n.lower()
    if n == "dedh":
        return "13:30"
    if n == "dhai":
        return "14:30"
    mi = 0
    if ":" in n:
        hs, ms = n.split(":", 1)
        h, mi = int(hs), int(ms)
    else:
        v = _num_word(n)
        if v is None:
            return None
        h = int(v)
    if half:
        mi = 30
    if h > 23 or mi > 59:
        return None
    dp = (dp or "").lower()
    if dp in {"subah", "savere"}:
        h = 0 if h == 12 else h
    elif dp == "dopahar":
        h = h if h == 12 else h + 12 if 1 <= h <= 6 else h
    elif dp in {"shaam", "sham"}:
        h = h + 12 if 1 <= h <= 11 else h
    elif dp == "raat":
        h = h + 12 if 6 <= h <= 11 else 0 if h == 12 else h
    elif 1 <= h <= 6:
        h += 12
    return f"{h:02d}:{mi:02d}"


# "parso" is both the day after tomorrow and the day before yesterday ("narso": three days either way).
# A reminder with one of them is never guessed: both readings are listed and the user says which day.
_AMBIG_DAY = re.compile(r"\b(parso|parson|parsoon|parsun|narso|narson|narsoon|narsun)\b", re.I)


def ambiguous_day_question(text: str, today: date | None = None) -> str | None:
    """The question to ask when a reminder names "parso"/"narso", else None."""
    m = _AMBIG_DAY.search(text)
    if m is None:
        return None
    base = today or datetime.now(user_tz()).date()
    word = m.group(1).lower()
    n = 3 if word.startswith("nars") else 2
    later, earlier = (base + timedelta(days=n)), (base - timedelta(days=n))
    a, b = (
        ("the day after tomorrow", "the day before yesterday")
        if n == 2
        else ("three days from now", "three days ago")
    )

    def day(d: date) -> str:
        return f"{d.strftime('%A')} {d.day} {d.strftime('%B')}"

    return (
        f"'{m.group(1)}' can mean {a} ({day(later)}) or {b} ({day(earlier)}). "
        "Which day should I remind you, and at what time?"
    )


def _after(start: datetime, delta: timedelta) -> datetime:
    """The local wall time `delta` of real time after `start`, across a clock change. A reminder stores a wall time with
    no offset, and the Planner reads a repeated one (the autumn hour that happens twice) as the first of the two, which
    may be past already: a target in the second pass moves on to the first minute that happens once."""
    if start.tzinfo is None:
        return start + delta
    at = (start.astimezone(UTC) + delta).astimezone(start.tzinfo)
    while at.fold:
        at = (at.astimezone(UTC) + timedelta(minutes=1)).astimezone(start.tzinfo)
    return at


def split_reminder_when(
    body: str, today: date | None = None, now: datetime | None = None
) -> tuple[str, str | None, str | None]:
    """(title, ISO date or None, "HH:MM" or None) for a reminder sentence. Adds Hinglish ("6 baje", "shaam ko 7 baje",
    "kal subah 8 baje", "sade teen baje") and relative times ("do ghante baad", "in 2 hours") to what `split_when` reads.
    No time found means no clock: the caller asks one question. A morning time that has already passed today
    means the next morning."""
    now = now or datetime.now(user_tz())
    base_day = today or now.date()
    text = " ".join(body.split())
    for m in _REL.finditer(text):  # relative to now
        n = _num_word(m.group("n"))
        if n is None:
            continue
        if not (
            m.group(0).lower().startswith("in ") or re.search(r"\b(?:baad|later|mein|me)$", m.group(0), re.I)
        ):
            continue  # "study for 2 hours tomorrow at 4": a duration, not a delay
        unit = m.group("u").lower()
        delta = timedelta(minutes=n) if unit.startswith("min") else timedelta(hours=n)
        if delta > timedelta(hours=72) or delta <= timedelta(0):
            continue
        at = _after(datetime.combine(base_day, now.timetz()), delta)
        rest = " ".join((text[: m.start()] + " " + text[m.end() :]).split()).strip(" ,.:;-")
        return rest, at.date().isoformat(), at.strftime("%H:%M")
    for m in _HI_CLOCK_RE.finditer(text):
        dp = m.group("dp1") or m.group("dp2")
        if not (m.group("n") or dp):
            continue
        clock = (
            _hi_clock(m.group("n"), bool(m.group("half")), dp) if m.group("n") else _DP_DEFAULT[dp.lower()]
        )
        if clock is None:
            continue
        rest = " ".join((text[: m.start()] + " " + text[m.end() :]).split()).strip(" ,.:;-")
        day = m.group("day")
        due = parse_date(day, base_day) if day else None
        if due is None:
            rest, due2, _ = split_when(rest, base_day)  # "call Mum kal" with the time said elsewhere
            due = due2
        if due is None:
            due = base_day.isoformat()
            if datetime.fromisoformat(f"{due}T{clock}").replace(tzinfo=now.tzinfo) <= now and (
                dp or ""
            ).lower() in {
                "subah",
                "savere",
            }:
                due = (base_day + timedelta(days=1)).isoformat()
        return rest, due, clock
    title, due, when = split_when(text, today)
    clock = parse_clock(when) if when else None
    return title, due, clock


_POLITE = _P(
    r"^(?:(?:please|hey|ok|okay|yo|jarvis|assistant|can you|could you|would you|i want you to|go ahead and)[, ]+)+",
    re.I,
)

_TODAY = {
    "today", "my day", "agenda", "what's due", "what is due", "what's due today", "what is due today",
    "what do i have today", "what do i have", "what's on", "what's up today", "what's on my plate",
}  # fmt: skip
_NUM = r"(\d+(?:\.\d+)?)"
_UNIT_M = r"(?:m|min|mins|minute|minutes)"
_UNIT_H = r"(?:h|hr|hrs|hour|hours)"


_NUM_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS_WORDS = {
    w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())
}


def _words_to_digits(t: str) -> str:
    """'forty five minutes' -> '45 minutes', 'ten minutes' -> '10 minutes' (the recogniser sometimes spells numbers out)."""

    def one(m: re.Match[str]) -> str:
        a, b = m.group(1), m.group(2)
        return str(_TENS_WORDS[a] + (_NUM_WORDS[b] if b else 0)) if a in _TENS_WORDS else str(_NUM_WORDS[a])

    return re.sub(
        r"\b("
        + "|".join([*_TENS_WORDS, *_NUM_WORDS])
        + r")(?:[ -](one|two|three|four|five|six|seven|eight|nine))?\b(?= ?(?:m|min|mins|minutes?|h|hr|hrs|hours?)\b)",
        one,
        t,
    )


def parse_duration(text: str) -> int | None:
    """'45 min', '1h', '1.5 hours', 'an hour', 'half an hour', '1 hour 30 minutes' -> minutes."""
    t = _words_to_digits(text.lower().strip())
    if _P(r"^half (?:an |a )?hour$").match(t):
        return 30
    if _P(r"^(?:an?|one) hour$").match(t):
        return 60
    m = _P(rf"^{_NUM} ?{_UNIT_H}(?: (?:and )?{_NUM} ?{_UNIT_M}?)?$").match(t)
    if m:
        return round(float(m.group(1)) * 60 + (float(m.group(2)) if m.group(2) else 0))
    m = _P(rf"^{_NUM} ?{_UNIT_M}$").match(t)
    if m:
        return round(float(m.group(1)))
    return None


_DUR = rf"(\d+(?:\.\d+)? ?{_UNIT_H}(?: (?:and )?\d+ ?{_UNIT_M}?)?|\d+(?:\.\d+)? ?{_UNIT_M}|an? hour|half an? hour|one hour)"
_DISTRACTIONS = (
    "twitter|x|youtube|instagram|reddit|social media|socials|news|netflix|tiktok|facebook|linkedin|hacker news|"
    "hn|doomscrolling|scrolling|shorts|reels|gaming|games"
)


def _split_date(body: str, today: date | None, bare: bool = False) -> tuple[str, str | None]:
    title, due, when = split_when(body, today)
    if when:  # a time of day with no place to go: keep it in the title
        title = f"{title} {when}"
    return title, due


# ---- "add a task to call the bank and then tell me what time it is" (two requests in one breath)
# The second part is split off only when it is a question to the assistant that the fast path answers with one of these
# read-only tools. A write ("... and then mark it done") is never split off: it stays in the title, as before.
_SECOND_READS = frozenset({"time.now", "ops.snapshot", "momentum.reminders", "momentum.goals"})
_SECOND_SPLIT = _P(
    r"(?:,|;| and)(?: then| also)? (?:(?:please )?tell me (?=what|when|how|my |the )|(?=what(?:'s| is| are| time) |when(?:'s| is) |how many ))",
    re.I,
)
_INDIRECT = (
    (_P(r"^what time it is$", re.I), "what time is it"),
    (_P(r"^(?:what )?(my|the) (.{2,60}?)(?: (?:is|are))?$", re.I), r"what is \1 \2"),
    (_P(r"^(what|when) (my|the) (.{2,60}) (is|are)$", re.I), r"\1 \4 \2 \3"),
)


def _second_request(
    body: str, today: date | None = None, now: datetime | None = None
) -> tuple[str, Match | None]:
    """(task text, the read-only question said after it) or (body, None). Linear: one search for the joint, then a few
    anchored matches on the short tail."""
    m = _SECOND_SPLIT.search(body)
    if m is None or m.start() < 3:
        return body, None
    tail = body[m.end() :].strip().rstrip(".?!")
    if not 3 <= len(tail) <= 120:
        return body, None
    forms = [tail] + [rx.sub(to, tail) for rx, to in _INDIRECT if rx.match(tail)]
    forms += [f.replace("what is my goals", "what are my goals") for f in forms]
    for form in forms:
        got = route(form, today, now)
        if (
            isinstance(got, Match)
            and got.tool in _SECOND_READS
            and not got.args
            and got.lookup is None
            and not got.then
            and not got.extra.get("soft")
        ):
            return body[: m.start()].strip(), got
    return body, None


# "to like book flights": a filler before a plain action verb, never "like the launch post"
_FILLER_LIKE = re.compile(
    r"^(?:to )?like (?=(?:book|call|send|buy|email|pay|write|finish|check|fix|review|schedule|renew|file|order)\b)",
    re.I,
)


def _task_match(
    body: str, today: date | None, kind: str = "mom_task", priority: int | None = None
) -> Match | Reply | None:
    """A task: the due day and priority words become fields and leave the title (agent/nl_when.py); an
    impossible date ("31 February") is asked about, never written."""
    from personal_assistant.agent import nl_when

    body = re.sub(r"^(?:you know[, ]+)?(?:to |that i (?:need|have) to )", "", body.strip(), flags=re.I)
    body = _FILLER_LIKE.sub("", body)
    w = nl_when.parse(body, mode="task", today=today)
    if w.problem:
        return Reply(w.problem, "clarify")
    if not w.title:
        return None
    a: dict[str, Any] = {"title": w.title[:200]}
    if w.due:
        a["due_date"] = w.due
    if w.clock_phrase:
        a["next_action"] = w.clock_phrase[:200]
    if (w.priority or priority) is not None:
        a["priority"] = w.priority or priority
    from personal_assistant.agent import recur

    found = recur.find_repeat(body)
    repeats = bool(found and not recur._is_adjective(body, found[1])) or bool(recur._UNSUPPORTED.search(body))
    # a task has no repeat: the words stay in the title as said, and render() says that it will not repeat
    return Match("momentum.add_task", a, kind, extra={"no_repeat": True} if repeats else {})


NO_TASK_REPEAT = (
    "Tasks can't repeat, so this is a single task. For a repeat, ask for a reminder with the day and time, for example: "
    "remind me on the 5th of every month at 9 am to send the report."
)


# "remind me the day after at noon" set a reminder named "the day after" for today. After what was said earlier.
DAY_AFTER_THAT = _P(
    r"\b(?:the|a|one|1) day after(?: (?:that|it))?(?= (?:at (?:\d|noon\b)|in the |morning\b|afternoon\b|evening\b|night\b|to\b|about\b)|$)",
    re.I,
)


# a voice transcript spells the wait out: "remind me in twenty minutes to check the oven" was asked "when?"
_SPELLED_WAIT = _P(r"\b(?:in|after) (?:[a-z]{3,9}[ -]){1,2}(?:minutes?|mins?|hours?|hrs?)\b", re.I)


def _remind_any(body: str, today: date | None, now: datetime | None) -> Match | Reply | None:
    """Everything after "remind me": the time and day may come first, last or in the middle. A full time
    makes a reminder; a day alone a task with that due day; nothing a "reminder_task" the loop asks "when?" about."""
    from personal_assistant.agent import nl_when

    now = now or datetime.now(user_tz())
    from personal_assistant.agent import spoken_when

    if DAY_AFTER_THAT.search(body):
        return None  # the day after WHAT is in the conversation; the planner reads it there
    # "in an hour and a half", "at half past six", "at 7ish"; before the lead is cut, so the "2" of
    # "2 hours from now" is not taken for a misheard "to"
    body = _SPELLED_WAIT.sub(lambda m: _words_to_digits(m.group(0).lower()), body)
    body = spoken_when.tidy(nl_when.canon(body).strip(" ,:-"), now)
    body = re.sub(r"^(?:to|too|2|that i (?:need|have) to)\s+", "", body, flags=re.I)
    body = spoken_when.tidy(body, now)
    if spoken_when.day_is_over(body):
        return Reply(spoken_when.DAY_OVER, "clarify")
    q = ambiguous_day_question(body, today or now.date())
    if q is not None:
        return Reply(q, "clarify")
    w = nl_when.parse(body, now, "reminder", today=today)
    if not w.problem:  # "tomorrow morning at 7:15", "at 7 in the evening" -> one day and one clock
        w = nl_when.parse(_dayparts(body), now, "reminder", today=today)
    if w.problem:
        title = nl_when.parse(nl_when.impossible_stripped(body), now, "reminder", today=today).title
        return Reply(w.problem, "clarify", pending_title=title)
    if not w.title:
        return Reply("What should I remind you about?", "clarify")
    if re.fullmatch(
        r"(?:about |of )?(?:it|that|this|them|those|this one|that one|ye|yeh|isko|usko|woh|vo)", w.title, re.I
    ) or _PRONOUN_THEN_WHEN.match(w.title):
        return None  # "remind me about it tomorrow": "it" is in the conversation; the planner reads it there
    if w.due and w.clock:
        live = today is None or today == now.date()  # a fixed `today` (tests) says nothing about the clock
        if (
            live
            and w.due == now.date().isoformat()
            and datetime.fromisoformat(f"{w.due}T{w.clock}").replace(tzinfo=user_tz()) <= now
        ):
            later = spoken_when.later_today(body, w.due, w.clock, now)
            if later is not None and later[11:] == "00:00":  # "at midnight" is the one coming
                return Match("momentum.add_reminder", {"title": w.title[:200], "when": later}, "reminder")
            if later is not None:  # a bare "at 8" said at 2 pm: 8 this evening is offered, never assumed
                hint = f"Do you mean {int(later[11:13]) - 12} pm today, or another day?"
                return Reply(f"{w.clock} has already passed today. {hint}", "clarify", w.title)
            return Reply(
                f"{w.clock} has already passed today. Which day should I remind you?", "clarify", w.title
            )
        return Match(
            "momentum.add_reminder", {"title": w.title[:200], "when": f"{w.due}T{w.clock}"}, "reminder"
        )
    a: dict[str, Any] = {"title": w.title[:200]}
    if w.due:
        a["due_date"] = w.due
    return Match("momentum.add_task", a, "reminder_task")


# "remind me about it the evening before" made a task called "it the evening before"
_PRONOUN_THEN_WHEN = _P(
    r"^(?:(?:about|of) )?(?:(?:it|that|this) )?(?:the |an? )?(?:hour|day|night|morning|evening|week) (?:before|after)(?: that)?$",
    re.I,
)

_CLOCK = _P(
    r"^(?:by|at|before|until)\s+(?:(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?|(noon|midnight|evening|morning|afternoon|eod|end of day))$",
    re.I,
)
_CLOCK_WORDS = {
    "noon": "12:00",
    "evening": "18:00",
    "morning": "09:00",
    "afternoon": "15:00",
    "eod": "17:00",
    "end of day": "17:00",
}


def parse_clock(phrase: str) -> str | None:
    """'at 4' -> '16:00'. Bare hours are read as working hours: 1-6 pm, 7-11 am, 12 noon. 'midnight' is left to the model."""
    m = _CLOCK.match(phrase.strip())
    if not m:
        return None
    if m.group(4):
        return _CLOCK_WORDS.get(m.group(4).lower())
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower().replace(".", "")
    if mi > 59 or h > 23 or (ap and not 1 <= h <= 12):
        return None
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    elif not ap and 1 <= h <= 6 and not (m.group(2) and m.group(1).startswith("0")):  # "02:15" is 24-hour
        h += 12
    return f"{h:02d}:{mi:02d}"


# ---- a part of the day in a spoken reminder ("tomorrow morning at 7:15", "at 7 in the evening", "tonight at 9").
# Before: the part stayed in the title, the day was lost ("07:15 has already passed today") and an evening 7 was 07:00.
# The part is read only next to a day word, or as "in the <part>" / "at night" / "tonight", so "the morning report" and
# "night cream" stay in the title. Linear: every piece is a fixed alternation, one search each.
_PARTS = r"(?:morning|afternoon|evening|night)"
_PART_DEFAULT = {"morning": "9 am", "afternoon": "3 pm", "evening": "6 pm", "night": "9 pm"}
_PART_RE = _P(
    rf"(?<![\w-])(?:(?P<day>{_DAYWORD}|this)\s+(?P<p1>{_PARTS})|(?:in the|at)\s+(?P<p2>{_PARTS})|(?P<tonight>tonight))(?![\w-])",
    re.I,
)
_PART_CLK = _P(r"(?<![\w-])(?:at|by)\s+(\d{1,2})(?:[:.](\d{2}))?(?:\s*(am|pm))?(?![\w:])", re.I)
_CLOCK_THEN_DAY = _P(rf"(?<![\w-])((?:at|by)\s+{_CLOCK_TIME})\s+({_DAYWORD})$", re.I)


def _dayparts(body: str) -> str:
    """'call Priya tomorrow evening at 7' -> 'call Priya tomorrow at 7:00 pm'; 'x tonight' -> 'x today at 9 pm';
    'x at 7:15 tomorrow' -> 'x tomorrow at 7:15'. Text without such a clause is returned unchanged."""
    text = " ".join(body.split())
    m = _PART_RE.search(text)
    if m is None:
        return _CLOCK_THEN_DAY.sub(lambda c: f"{c.group(2)} {c.group(1).strip()}", text)
    part = (m.group("p1") or m.group("p2") or "night").lower()
    day = m.group("day") or ""
    day = "today" if m.group("tonight") or day.lower() == "this" else day
    rest = f"{text[: m.start()]} {day} {text[m.end() :]}"
    c = _PART_CLK.search(rest)
    if c is None:
        clock = "at " + _PART_DEFAULT[part]
    else:
        h, ap = int(c.group(1)), (c.group(3) or "").lower()
        if not ap and 1 <= h <= 11:
            ap = "am" if part == "morning" else "pm"
        clock = f"at {h}:{c.group(2) or '00'}" + (f" {ap}" if ap else "")
        rest = f"{rest[: c.start()]} {rest[c.end() :]}"
    return " ".join(f"{rest} {clock}".split())


def _reminder_match(body: str, today: date | None, now: datetime | None = None) -> Match | Reply | None:
    """'remind me to call X tomorrow at 4' is a timed reminder (momentum.add_reminder), not a task. None when no time was given."""
    body = re.sub(r"^(?:to |that i (?:need|have) to )", "", body.strip(), flags=re.I)
    now = now or datetime.now(user_tz())
    q = ambiguous_day_question(body, today or now.date())
    if q is not None:
        return Reply(q)
    title, due, clock = split_reminder_when(_dayparts(body), today, now)
    if not title or not due or not clock:
        return None
    live = today is None or today == now.date()  # a fixed `today` (tests) says nothing about the wall clock
    if (
        live
        and due == now.date().isoformat()
        and datetime.fromisoformat(f"{due}T{clock}").replace(tzinfo=user_tz()) <= now
    ):
        return Reply(f"{clock} has already passed today. Which day should I remind you?")
    return Match("momentum.add_reminder", {"title": title[:200], "when": f"{due}T{clock}"}, "reminder")


_CORRECTION = _P(
    r"^(?:(?:no|nope|nah|sorry|wait|actually|oops)\b[,.!]?\s*(?:(?:i )?(?:meant|mean)\s+|make (?:it|that)\s+|change (?:it |that )?to\s+|it(?:'s| is| should be)\s+|i said\s+)?"
    r"|(?:i )?(?:meant|mean)\s+|make (?:it|that)\s+|change (?:it |that )?to\s+)(.+)$",
    re.I,
)


def correct_reminder(text: str, title: str, pending_when: str, today: date | None = None) -> Match | None:
    """'no I meant Thursday' / 'make it 5pm' right after a queued reminder: the same reminder with the new day and/or time.
    None unless the sentence is a correction that says only a day and/or a time (anything else goes to the model)."""
    m = _CORRECTION.match(_ampm(text.strip().rstrip("?.!").strip()))
    if not m:
        return None
    phrase = re.sub(r"^(\d{1,2}(?::\d{2})?(?:\s*(?:am|pm))?)$", r"at \1", m.group(1).strip(), flags=re.I)
    probe, when = "x " + phrase, None
    tm = _TIME_TAIL.search(probe)
    if tm:
        when, probe = tm.group(1), probe[: tm.start()]
    due = None
    dm = _DAY_TAIL.search(probe)
    if dm and probe[: dm.start()].strip() == "x":
        due, probe = parse_date(dm.group(1), today), "x"
    clock = parse_clock(when) if when else None
    if (
        probe.strip() != "x"
        or (when and not clock)
        or (due is None and clock is None)
        or "T" not in pending_when
    ):
        return None
    old_day, old_clock = pending_when.split("T", 1)
    return Match(
        "momentum.add_reminder",
        {"title": title, "when": f"{due or old_day}T{clock or old_clock}"},
        "reminder",
    )


# Linear: anchored, fixed verbs, one lazy bounded name (the text is at most 400 chars).
_REMINDER_CANCEL = re.compile(
    r"^(?:cancel|delete|remove|dismiss|drop|stop|clear|scrap|turn off) (?:the |my |that )?"
    r"(?:reminder[,:]? (?:(?:to|about|for|of|on) )?(.{2,100})|(.{2,100}?) reminder)$",
    re.I,
)


def _named_reminder(t: str) -> Match | None:
    """ "cancel the reminder to call the CA": one named reminder, dismissed through the usual card."""
    m = _REMINDER_CANCEL.match(t)
    if m is None:
        return None
    q = re.sub(r"^(?:the|my) ", "", (m.group(1) or m.group(2) or "").strip(" ,.'\""), flags=re.I)
    if not q or _CANCEL_MANY.search(q):
        return None
    return Match("momentum.ack_reminder", {}, "reminder_cancel", lookup="reminder", query=q)


_AND_REMIND = re.compile(
    r"^(?:add|new|create|note|take a note|jot|log)\b.{3,300}?(?:,| and| then|;)(?: then| also)? remind me (?:at|on|in|to|tomorrow|tonight|next)\b",
    re.I,
)
_CANCEL_ALL_REMINDERS = re.compile(
    r"^(?:cancel|delete|remove|dismiss|clear|scrap|turn off) (?:all )(?:of )?(?:my |the )?reminders$", re.I
)
CANCEL_ONE_BY_ONE = (
    "I cancel reminders one at a time, each after your yes, so nothing is wiped at once. "
    "Which one? For example: cancel the oven reminder."
)
_CANCEL_MANY = re.compile(
    r"^(?:all|every|each|any|both|that|this|these|those|last|next|it)\b|\b(?:today|tomorrow|tonight)(?:'s)?$"
    r"|^(?:the|my|a|an|one)$",
    re.I,
)
_REMINDER_DONE = re.compile(
    r"^(?:i(?:'m| am) )?(?:done|finished) with (?:that|the|this|my last) reminder$"
    r"|^(?:mark|set) (?:that|the|this) reminder (?:as )?(?:done|complete|completed)$"
    r"|^(?:that |the |this )?reminder(?: is)? (?:done|handled|complete|completed)$"
    r"|^(?:dismiss|clear|close) (?:that|the|this)(?: last)? reminder$",
    re.I,
)
FIRED_WINDOW_S = 6 * 3600  # "that reminder" = one that fired in the last few hours and is not handled


def last_fired(rems: list[dict[str, Any]], now: float | None = None) -> dict[str, Any] | None:
    """The most recently fired reminder that is still open (due in the last FIRED_WINDOW_S, not acknowledged)."""
    t = time.time() if now is None else now
    fired = [
        r for r in rems
        if r.get("status") in ("pending", "claimed", "delivered", "not_delivered")
        and t - FIRED_WINDOW_S <= int(r.get("due_utc") or 0) <= t
    ]  # fmt: skip
    return max(fired, key=lambda r: int(r["due_utc"])) if fired else None


# "done, I drank the water" right after "take a water break" fired. Soft: only when a reminder that fired is
# about the same thing (resolve checks the title); anything else falls through to the other paths, as before.
_DONE_AND = re.compile(
    r"^done[,.!;:]*\s+(?:and |so |yes |already |just )*(?:i|i've|i have|we)\s+(.{3,80})$", re.I
)
_DONE_STOP = frozenset(
    "that this with have just done reminder already took take taken did made make from into your mine some then them"
    " it's about been being going will would".split()
)


def _about(said: str, title: str) -> bool:
    """One content word (four letters or more) of what was said is in the reminder's title."""
    words = {w for w in re.findall(r"[a-z]{4,}", title.lower()) if w not in _DONE_STOP}
    return any(w in words for w in re.findall(r"[a-z]{4,}", said.lower()) if w not in _DONE_STOP)


def _ref(row: dict[str, Any]) -> dict[str, int]:
    """Tool arguments naming a reminder row: its occurrence, or (not picked up by the Planner's clock) the reminder."""
    if row.get("id") is not None:
        return {"instance_id": int(row["id"])}
    return {"reminder_id": int(row["reminder_id"])}


def fired_now(env: Any, rems: list[dict[str, Any]]) -> dict[str, Any] | None:
    """ "That reminder": the open reminder that fired last. Either its time has passed (`last_fired`), or Jarvis itself
       announced it (`env.announced_reminders`, filled by the announcer from what it spoke or notified, on the
    announcer's own clock) and it is still open at that same time in the Planner. The later due time wins."""
    best = last_fired(rems)
    said = getattr(env, "announced_reminders", None)
    if said is None:
        return best
    try:
        announced = list(said())
    except Exception:  # noqa: BLE001 - the announcer's list is a hint; the Planner's own times still answer
        return best
    for a in announced:
        for r in rems:
            same = r.get("id") == a.get("instance_id") if r.get("id") is not None else (
                a.get("instance_id") is None and r.get("reminder_id") == a.get("reminder_id")
            )  # fmt: skip
            if same and int(r.get("due_utc") or 0) == int(a.get("due_utc") or -1):
                if best is None or int(r["due_utc"]) > int(best["due_utc"]):
                    best = r
    return best


async def _fired_done_and(text: str, env: Any) -> Match | None:
    """ "done, I drank the water" when the reminder that just fired is about that ("take a water break"): the
    resolved momentum.ack_reminder call, else None. Asked before the logging and domain paths, which would otherwise
    take the sentence as a new entry ("How much water?") and leave the reminder open."""
    t = text.strip().rstrip("?.!").strip()
    if len(t) > 120 or not _DONE_AND.match(t):
        return None
    m = route(t)
    if not isinstance(m, Match) or m.kind != "reminder_done" or not m.extra.get("soft"):
        return None
    res = await resolve(m, env)
    return res if isinstance(res, Match) else None


_BARE_DONE = re.compile(r"^done[.!]?$", re.I)


async def bare_done(text: str, env: Any, last_reply: str = "") -> Match | None:
    """REM-28: "done" on its own right after a reminder fired acknowledges that reminder ("Which task is done?" was
    the answer). The caller first rules out a review or an approval card that is waiting. When the last reply asked
    something anywhere in it ("Shall I mark it done? Nothing is changed yet."), "done" may answer that (an
    acknowledgement has no undo), so it is left alone."""
    if not _BARE_DONE.match(text.strip()) or "?" in last_reply:
        return None
    row = await _just_fired(env)
    if row is None:
        return None
    return Match("momentum.ack_reminder", _ref(row), "reminder_done", extra={"title": row["title"]})


async def fired_done(text: str, env: Any) -> Match | None:
    """The answer to a reminder that just fired, resolved to its snooze or done call, else None: "done, I drank the
    water" (any reminder of the last hours that is about it), then the looser forms."""
    return await _fired_done_and(text, env) or await _fired_followup(text, env)


# ---- answers to a reminder Jarvis just announced that do not use the words "snooze" or "done"
# ("give me 10 more minutes", "remind me after 10 minutes", "10 minute baad phir se yaad dilana"; "bottles are done",
# "I have taken it", "ho gaya, gas band kar di"). Only when a reminder fired in the last FOLLOWUP_WINDOW_S; with none,
# every sentence goes where it went before. Same tools and tiers as "snooze it" / "done with that reminder".
FOLLOWUP_WINDOW_S = 30 * 60
_FU_LEAD = (
    r"(?:(?:no|nope|not now|not yet|later|wait|ok|okay|hmm|uh|abhi nahi|abhi nahin|ruko|thoda ruko|please)[,.! ]{1,3})"
    r"{0,3}"
)
_FU_DUR = (
    r"(?P<dur>(?:\d{1,3}|[a-z]{2,10})(?: more)?(?: and a half)? ?(?:m|min|mins|minutes?|minat|h|hr|hrs|hours?|ghant[ae])"
    r"|an? hour|half an? hour)"
)
_FU_AGAIN = (
    _P(
        rf"^{_FU_LEAD}(?:remind|tell|ping|nudge|ask|buzz) me (?:again |once more )?(?:in|after) {_FU_DUR}"
        r"(?: again| more)?(?: please)?$"
    ),
    _P(rf"^{_FU_LEAD}(?:give me |i need )(?:another |a further )?{_FU_DUR}(?: more)?(?: please)?$"),
    _P(rf"^{_FU_LEAD}(?:another|one more) {_FU_DUR}(?: please)?$"),
    _P(rf"^{_FU_LEAD}{_FU_DUR} more(?: please)?$"),
    _P(
        rf"^{_FU_LEAD}{_FU_DUR} (?:baad|bad|mein|me) (?:phir|fir|dobara|wapas)(?: se)? (?:yaad dila\w{{0,6}}|bata\w{{0,6}}"
        r"|bol\w{0,6})(?: (?:dena|do|na|dijiye))?$"
    ),
    _P(
        rf"^{_FU_LEAD}(?:phir|fir|dobara|wapas)(?: se)? {_FU_DUR} (?:baad|bad|mein|me) (?:yaad dila\w{{0,6}}"
        r"|bata\w{0,6})(?: (?:dena|do|na|dijiye))?$"
    ),
)
_FU_OK = r"(?:(?:ok|okay|yes|yep|yeah|haan|ji|alright|so)[,.! ]{1,3}){0,2}"
_FU_DID = r"(?:done|did it|did that|finished|ho gaya|ho gya|ho gayi|kar diya|kar di|kar liya|kar li|le li|le liya|took it|taken)"
_FU_DONE_LEAD = _P(rf"^{_FU_OK}(?P<lead>{_FU_DID})\b[,.!;: ]{{0,3}}(?P<rest>.{{0,60}})$")
_FU_PRONOUN = _P(
    r"^(?:(?:i|i've|i have|we|maine) )?(?:just |already )?(?:started|did|done|finished|took|taken|had|completed)?"
    r" ?(?:it|that|this|them)?(?: now| already| just now)?$"
)
_FU_I_DID_IT = _P(
    rf"^{_FU_OK}(?:i|i've|i have|we|we've|we have|maine) (?:just |already )?(?:taken|took|done|did|finished|had|completed)"
    r" (?:it|that|this|them)(?: now| already| just now)?$"
)
_FU_CUE = _P(
    r"\b(?:done|finished|off|over|sorted|completed?|taken|took|closed|sent|paid|kar di|kar diya|kar liya|ho gaya|ho gayi"
    r"|le li|le liya|kha li|kha liya)\b"
)
# Not a plain "it is done": a negation, something that ran out, a second request, or a mistake that needs an answer
# ("I took the tablet twice by mistake" must reach the health path, never be closed as done).
_FU_NOT_DONE = _P(
    r"\b(?:not|no|never|yet|without|cannot|cant|forgot|forget|missed|skip|skipped|nahi|nahin|nahee|mat|bhool|bhul"
    r"|but|order|buy|need|please|remind|add|ask|again|more|twice|double|extra|two|three|wrong|mistake|galti|care of"
    r"|(?:is|are|was|were|got|hai|hain) (?:all |almost |nearly )?(?:finished|over)|khatam)\b|n't\b|n’t\b"
)
_FU_NOT_FIRST = frozenset(
    """turn switch add set remind cancel delete remove snooze mark show list what when why how who where which is are
    do does did can could should would will tell give open start stop please if""".split()
)
_FU_STOP = _DONE_STOP | frozenset(
    "done finished off over sorted complete completed taken took closed sent paid diya liya gaya gayi now the and are was".split()
)


def _about_stem(said: str, title: str) -> bool:
    """A content word of what was said is in the reminder's title: the same word, or the same first four letters
    ("taken" / "take", "bottles" / "bottle")."""
    tw = [w for w in re.findall(r"[a-z]{3,}", title.lower()) if w not in _FU_STOP]
    for w in re.findall(r"[a-z]{3,}", said.lower()):
        if w in _FU_STOP:
            continue
        if any(w == x or (len(w) >= 4 and len(x) >= 4 and w[:4] == x[:4]) for x in tw):
            return True
    return False


def _fu_minutes(dur: str) -> int | None:
    d = re.sub(r"\bghant[ae]\b", "hours", re.sub(r"\bminat\b", "minutes", dur.lower().replace(" more", "")))
    d = re.sub(r"^(" + _HI_NUM_RE + r")\b", lambda m: str(_HI_NUM[m.group(1)]), d)
    d = re.sub(r"^(\d+) minute$", r"\1 minutes", d)
    return parse_duration(d)


async def _just_fired(env: Any) -> dict[str, Any] | None:
    """The open reminder that fired in the last FOLLOWUP_WINDOW_S (its due time, or Jarvis's own announcement)."""
    mom = getattr(env, "momentum", None)
    if mom is None:
        return None
    try:
        rems = await mom.reminders()
    except Exception:  # noqa: BLE001 - no reminders to read: the other paths answer
        return None
    row = fired_now(env, rems)
    if row is None or abs(time.time() - int(row.get("due_utc") or 0)) > FOLLOWUP_WINDOW_S:
        return None
    return row


async def _fired_followup(text: str, env: Any) -> Match | None:
    t = " ".join(text.lower().split()).rstrip(".!").strip()
    if not t or len(t) > 90 or "?" in t:
        return None
    for rx in _FU_AGAIN:
        m = rx.match(t)
        if m:
            mins = _fu_minutes(m.group("dur"))
            if mins is None:
                return None
            row = await _just_fired(env)
            if row is None:
                return None
            extra: dict[str, Any] = {"title": row["title"]}
            if mins not in (10, 60):
                extra["asked_min"] = mins
            return Match(
                "momentum.snooze_reminder",
                {"option": "1h" if mins >= 45 else "10m", **_ref(row)},
                "snooze",
                extra=extra,
            )
    if _FU_NOT_DONE.search(t):
        return None
    lead = _FU_DONE_LEAD.match(t)
    plain = bool(_FU_I_DID_IT.match(t))
    words = t.split()
    stated = len(words) <= 8 and words[0] not in _FU_NOT_FIRST and bool(_FU_CUE.search(t))
    if not (lead or plain or stated):
        return None
    if lead and lead.group("lead") == "done" and not lead.group("rest"):
        return None  # the bare word has its own paths
    row = await _just_fired(env)
    if row is None:
        return None
    title = str(row["title"])
    ok = plain
    if lead and not ok:
        rest = lead.group("rest").strip()
        # "done with the invoice task" names a task: the task paths keep it
        ok = not rest.startswith("with ") and (
            not rest or bool(_FU_PRONOUN.match(rest)) or _about_stem(rest, title)
        )
    if not ok and stated:
        ok = _about_stem(t, title)
    if not ok:
        return None
    return Match("momentum.ack_reminder", _ref(row), "reminder_done", extra={"title": title})


def _snooze_option(text: str) -> str | None:
    t = text.lower().strip()
    if not t:
        return "10m"
    if "tomorrow" in t:
        return "tomorrow"
    if _P(r"\b(tonight|evening)\b").search(t):
        return "evening"
    mins = parse_duration(re.sub(r"^(?:for|by|until|till)\s+", "", t))
    if mins is None:
        return None
    return "1h" if mins >= 35 else "10m"  # the nearer of the two the Planner offers


# Words a speech recogniser commonly produces for a command verb. The verb is only repaired when the sentence ends the way
# the command does ("... done"), so ordinary sentences are left alone.
_STT_MARK = {"market", "marks", "marked", "marking", "mart", "mock", "mac", "mach", "mar"}
_DONE_END = _P(r"^(\S+)\s+(.*?)\s*\b(done|complete|completed|finished)$", re.I)
_VERBS = ("mark", "snooze", "remind", "remember")


def _edit1(a: str, b: str) -> bool:
    """Edit distance <= 1 (insert, delete or substitute one letter)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1 :] == b[i + 1 :] or a[i:] == b[i + 1 :] or a[i + 1 :] == b[i:]


_STT_ADD = re.compile(r"^(?:i'?m so|um so|so) (?:at|add) a task\b(?= to\b)", re.I)


def stt_repair(text: str) -> tuple[str, bool]:
    """Repair a mis-heard leading command verb: 'Market done' -> 'mark it done', 'Marks and deck done' -> 'mark and deck done'.
    Returns (text, repaired)."""
    heard = _STT_ADD.sub("add a task", text.strip(), count=1)
    if heard != text.strip():  # "um so uh add a task" heard as "I'm so at a task"
        return heard, True
    m = _DONE_END.match(text.strip())
    if not m:
        return text, False
    verb, body, end = m.group(1).lower(), m.group(2).strip(), m.group(3)
    if verb == "mark" or not (verb in _STT_MARK or (len(verb) >= 4 and _edit1(verb, "mark"))):
        return text, False
    return f"mark {body or 'it'} {end}", True


_UMS = _P(r"(?:^|(?<=[\s,]))(?:um+|uh+|erm?|hmm+|ah+)(?=[\s,.]|$)[,.]?", re.I)
# Each filler word is atomic (`(?>...)`, the first alternative followed by a separator wins) and the separators are
# possessive, so "and then" can no longer also be read as "and" + "then": that ambiguity made a failing match
# exponential. The `^`-anchored sub always took the first (longest-listed) reading anyway, so it strips the same text.
_LEAD_FILL = _P(
    r"^(?:(?>(?:so|like|well|okay so|ok so|okay then|ok then|alright then|alright|all right|right|and then|and|then|now|also|great|cool|"
    r"thanks|thank you|basically|actually)(?=[, ]))[, ]++)+",
    re.I,
)
_COMMA_RUN = _P(r"(?<!\s)\s*+,(?:\s*+,)+")  # ", , ," -> ","; `(?<!\s)`: each whitespace run is entered once
_SPACE_COMMA = _P(r"(?<!\s)\s++,")


def _disfluent(t: str) -> str:
    """Drop spoken fillers ('um', 'uh', a leading 'so like') so a dictated command still matches the fast path."""
    t = _UMS.sub(" ", t)
    t = _COMMA_RUN.sub(",", re.sub(r"\s+", " ", t)).strip(" ,")
    t = _LEAD_FILL.sub("", t).strip()
    return _SPACE_COMMA.sub(",", t)


# ---- rituals: the evening review's trigger phrases live in data/ritual_phrases.json (one list for the router, the docs and
# the phrase test). Matching is exact after normalising case, punctuation, a leading "start/do/open my/the" and a trailing
# "please/now/karo": "shutdown the planner" or "review the deck" never match.
_RIT_CHARS = re.compile(r"[^\w' ]+")
_RIT_LEAD = (
    frozenset({"let's", "lets", "please", "ok", "okay", "hey"}),
    frozenset({"start", "do", "begin", "open", "run", "show"}),
    frozenset({"my", "the", "a", "an", "today's", "todays"}),
)
_RIT_TAIL = frozenset({"please", "now", "karo", "kar", "do", "shuru", "start"})


def _rit_norm(text: str) -> str:
    """Lower case, punctuation to spaces, then leading filler/verb/determiner words and trailing "please/now/karo" words
    dropped (plain word lists, no regex: linear on any input)."""
    words = _RIT_CHARS.sub(" ", text[:200].lower()).split()
    for group in _RIT_LEAD:
        while words and words[0] in group:
            words.pop(0)
    while len(words) > 1 and words[-1] in _RIT_TAIL:
        words.pop()
    return " ".join(words)


@functools.lru_cache(maxsize=1)
def _ritual_phrases() -> tuple[frozenset[str], frozenset[str]]:
    from importlib import resources

    try:
        data = json.loads(
            resources.files("personal_assistant.data").joinpath("ritual_phrases.json").read_text()
        )
        ev = data["evening"]
        return (
            frozenset(_rit_norm(p) for p in ev["phrases"]),
            frozenset(_rit_norm(p) for p in ev["history_phrases"]),
        )
    except (OSError, ValueError, KeyError, TypeError):  # a broken phrase file must never break the router
        return frozenset(), frozenset()


def ritual_match(text: str) -> Match | None:
    """`rituals.evening` (READ) for an evening-review phrase, kind "evening" (summary + first question) or
    "evening_history" (which of the last evenings have answers; counts and dates only)."""
    if len(text) > 80:
        return None
    t = _rit_norm(text)
    start, history = _ritual_phrases()
    if t in start:
        return Match("rituals.evening", {}, "evening")
    if t in history:
        return Match("rituals.evening", {}, "evening_history")
    return None


_FORGET = _P(
    r"^(?:forget|unremember)\s{1,3}(?:about\s{1,3})?(?:everything\s{1,3}about\s{1,3}|all\s{1,3}about\s{1,3}|what i (?:told|said to) you about\s{1,3}|what you (?:remember|know) about\s{1,3}|"
    r"the (?:thing|stuff|bit|part|fact) (?:about|that)\s{1,3}|that\s{1,3}|the memory (?:about|that|of)\s{1,3}|my memory (?:about|of)\s{1,3})?(.{2,120})$"
    r"|^(?:delete|remove|erase|clear|drop)\s{1,3}(?:the |my |that )?(?:memory|memories|fact|note you (?:have|kept)) "
    r"(?:about|that|of|saying|on)\s{1,3}(.{2,120})$"
    r"|^(.{2,80}?)\s{1,3}(?:wali |wala |vali |vala |ki |ka )?(?:memory |baat |yaad )?bhool ja(?:o|ao|na|iye)$",
    re.I,
)
_FORGET_NOT = frozenset({"it", "that", "this", "them", "those", "about it", "about that", "everything", "all", "all of it",
                         "it all", "what i said", "i said that", "my last message", "the last one"})  # fmt: skip


def forget_query(t: str) -> str | None:
    """The words naming a memory in "forget my cofounder's name" (None for "forget it", "don't forget ...")."""
    if len(t) > 300:
        return None
    m = _FORGET.match(" ".join(t.split()))
    if not m:
        return None
    q = next(g for g in m.groups() if g).strip(" .,!?")
    return None if q.lower() in _FORGET_NOT or not q else q


_MEM_STOP = frozenset({"my", "the", "a", "an", "i", "i'm", "im", "am", "is", "are", "was", "that", "about", "of", "to", "me",
                       "you", "your", "what", "told", "said", "thing", "stuff", "memory", "wali", "wala", "ki", "ka", "and"})  # fmt: skip


def _mem_words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9\u0900-\u097f]+", re.sub(r"['\u2019]s\b", "", text.lower()))
    return [w for w in words if w not in _MEM_STOP]


def memory_score(query: str, text: str) -> float:
    """Share of the query's content words found in the memory (a word counts when one starts the other, 4+ letters)."""
    q, t = _mem_words(query), set(_mem_words(text))
    if not q:
        return 0.0
    hit = sum(
        1
        for a in q
        if any(a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a))) for b in t)
    )
    return hit / len(q)


_DECISION = _P(
    r"^(?:log|record|note|save|add|write down|journal|track)\s{1,3}(?:a |the |this |my |new |one )?decision(?:\s{1,3}log)?"
    r"(?:\s{0,3}[:\-\u2013,]\s{0,3}|\s{1,3}that\s{1,3}|\s{1,3})(.{3,300})$"
    r"|^(?:decision|decision log|new decision)\s{0,3}[:\-\u2013]\s{0,3}(.{3,300})$"
    r"|^add (?:this )?to (?:my |the )?decision (?:log|journal)\s{0,3}[:\-\u2013,]?\s{0,3}(.{3,300})$"
    r"|^(?:faisla|decision) (?:log|note|save|likh) kar(?:o|do|na|dijiye)\s{0,3}[:\-\u2013,]?\s{0,3}(.{3,300})$",
    re.I,
)
_CONF = _P(
    r"(?:\b(?:confidence|confident|sure)\s*(?:of|is|at|:)?\s*(\d{1,2})\s*%?|\b(\d{1,2})\s*%\s*(?:confident|sure|confidence)\b)",
    re.I,
)
_CHECK = _P(r"\bcheck(?:[- ]?back| in| again)?\s{1,3}(?:on\s{1,3}|in\s{1,3}|by\s{1,3})?(.{2,40})$", re.I)
_REL_SPAN = _P(r"^(?:in\s+)?(\d{1,3}|a|one|two|three|four|six)\s+(day|week|month)s?$", re.I)
_SPAN_N = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "six": 6}


def check_back_date(phrase: str, today: date | None) -> str | None:
    """'in 4 weeks' / '2 weeks' / 'March 1' / 'friday' / '2027-01-15' -> ISO date (None if not a day)."""
    today = today or datetime.now(user_tz()).date()
    p = phrase.strip().rstrip(".!").lower()
    m = _REL_SPAN.match(p)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _SPAN_N[m.group(1).lower()]
        days = {"day": 1, "week": 7, "month": 30}[m.group(2).lower()] * n
        return (today + timedelta(days=days)).isoformat() if days <= 5 * 365 else None
    return parse_date(re.sub(r"^(?:on|by)\s+", "", p), today)


def decision_details(text: str, today: date | None) -> tuple[int | None, str | None]:
    """A confidence percent and/or a check-back date said in words ("70% confident, check back in 2 weeks")."""
    conf = None
    m = _CONF.search(text)
    if m:
        v = int(m.group(1) or m.group(2))
        conf = v if 1 <= v <= 99 else None
    cb = None
    m = _CHECK.search(text.strip().rstrip(".!"))
    if m:
        cb = check_back_date(m.group(1), today)
    return conf, cb


def decision_match(t: str, today: date | None) -> Match | None:
    """'log a decision: X' -> rituals.log_decision with X; a confidence / check-back said in the same breath is kept."""
    m = _DECISION.match(t.strip())
    if not m:
        return None
    body = next(g for g in m.groups() if g).strip()
    conf, cb = decision_details(body, today)
    parts = [x.strip() for x in body.split(",")]
    keep = [x for x in parts if decision_details(x, today) == (None, None)] if (conf or cb) else parts
    words = ", ".join(x for x in keep if x).strip(" .,")
    if len(words) < 3:
        return None
    args: dict[str, Any] = {"decision": words[:300]}
    if conf is not None:
        args["confidence"] = conf
    if cb is not None:
        args["check_back_date"] = cb
    return Match("rituals.log_decision", args, "decision")


_DETAILS_ONLY = _P(
    r"^(?:(?:and |also )?(?:set |add |make it |with )?(?:a |the )?(?:confidence|confident)\s{0,3}(?:of|is|at|to|:)?\s{0,3}\d{1,2}\s{0,3}%?|"
    r"\d{1,2}\s{0,3}%(?:\s{0,3}(?:confident|sure|confidence))?)(?:[, ]+(?:and\s{1,3})?check[- ]?back\s{1,3}.{2,40})?$"
    r"|^(?:and |also )?(?:set |add )?(?:a |the )?check[- ]?back(?: date)?\s{1,3}(?:to\s{1,3})?.{2,40}$",
    re.I,
)


def details_followup(text: str, today: date | None) -> tuple[int | None, str | None] | None:
    """The user's follow-up after a decision was logged: 'confidence 60, check back in 4 weeks'. None if it is not one."""
    t = text.strip().rstrip(".!")
    if len(t) > 90 or not _DETAILS_ONLY.match(t):
        return None
    conf, cb = decision_details(t, today)
    bare = re.match(r"^(?:\D{0,40}?)(\d{1,2})\s*%", t)  # "60%" alone is a confidence here
    if conf is None and bare and 1 <= int(bare.group(1)) <= 99 and "check" not in t[: bare.start(1)].lower():
        conf = int(bare.group(1))
    return (conf, cb) if conf is not None or cb is not None else None


_DIGEST = _P(
    r"^(?:(?:can i (?:get|have|see)|could i (?:get|have|see)|give me|show me|show|read me|read out|read|tell me|send me|"
    r"get me|open|what'?s in|what is in|what'?s|what is|where'?s)\s+)?(?:my |the |today'?s |this morning'?s )?"
    r"(?:daily |morning |today'?s )?(?:digest|briefing)(?: for today| today| please| now)?$",
    re.I,
)


# a recogniser writes a spoken "six p m" as "6 p.m." / "6 P.M." / "6 p. m."; the time rules know "6 pm".
# Only after a clock number, so "the p.m. office" keeps its words. Linear: fixed-width pieces, no nested repeats.
_AMPM = _P(r"(?<=\d)(\s?)([ap])\.\s?m\b\.?", re.I)


_LOG_LEAD = _P(
    r"^(?:log|logged|track|i (?:did|had|spent|wasted|lost|burned|burnt|blew|got|put in|completed|doomscrolled|scrolled))\b",
    re.I,
)
_AS_DISTRACTION = _P(r",? (?:as|that was|it was|which was) (?:a )?distraction$", re.I)


def _ampm(text: str) -> str:
    return _AMPM.sub(lambda m: f"{m.group(1)}{m.group(2).lower()}m", text)


# ---- reminders as they are said
_HOUR_WORDS = {
    w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)
}
_HOUR_WORDS["for"] = 4  # "half past for tomorrow": what the recogniser writes for "four" after "half past"
_SPOKEN_CLOCK = re.compile(
    r"\b(?:a )?(half past|quarter past|quarter to|quarter of) (\d{1,2}|" + "|".join(_HOUR_WORDS) + r")\b",
    re.I,
)
_SET_REMINDER = re.compile(
    r"^(?:set|create|make|add)(?: me)?(?: a| up a)? reminder (?=(?:for|to|at|on|in)\b)", re.I
)
_BARE_HOUR_DAY = re.compile(r"^(?:for|at) (\d{1,2}(?::\d{2})?(?: ?[ap]m)?) (today|tomorrow|tonight)\b", re.I)
_REMIND_LEAD = re.compile(r"^remind me\b", re.I)
# "set a timer for 1 minute" took the model 15 s to say it has no timer. A reminder does the job.
# "start the timer" stays the focus question (routing/ambiguous.py); seconds are not offered (reminders run by the minute)
_COUNT = (
    r"(?:\d{1,3}(?:\.\d{1,2})?|an?|(?:" + "|".join([*_TENS_WORDS, *_NUM_WORDS]) + r")"
    r"(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_AMOUNT = (
    r"((?:(?:an? )?half(?: an?)?[ -](?:hour|hr)|"
    + _COUNT
    + r"(?: and a half)?[ -](?:min(?:ute)?s?|hours?|hrs?)"
    r"(?: and a half|(?:,? and|,)? " + _COUNT + r"[ -]min(?:ute)?s?)?))"
)
_AMOUNT_PARTS = re.compile(
    r"^("
    + _COUNT
    + r")( and a half)? (min|h)[a-z]*(?:( and a half)|(?:,? and|,)? ("
    + _COUNT
    + r") min[a-z]*)?$"
)
_SET_TIMER = re.compile(
    r"^(?:please )?set (?:me )?(?:a |the )?(?:timer (?:for|to|of) " + _AMOUNT + r"|"
    + _AMOUNT + r" timer)(?: (?:for|to) (?:the |my )?([a-z][a-z ]{1,40}))?[.!]?$"
    r"|^(?:timer(?: for| of)? " + _AMOUNT + r"|" + _AMOUNT + r" timer)(?: please)?[.!]?$",
    re.I,
)  # fmt: skip
_TODO_LIST = re.compile(
    r"^(?:put|add) (?!(?:it|this|that|them|these|those)\b)(.{3,200}?) (?:on|to|in|onto|into) my (?:to[- ]?do|task) ?list$",
    re.I,
)


def _timer_minutes(said: str) -> int | None:
    """ "four minutes", "half an hour", "1 hour and 30 minutes" in minutes; None when that is not a whole number."""
    t = re.sub(r"[ -]+", " ", said.lower())
    if "half" in t and _AMOUNT_PARTS.match(t) is None:
        return 30
    m = _AMOUNT_PARTS.match(t)
    if m is None:
        return None

    def count(word: str) -> float:
        return 1.0 if word in {"a", "an"} else float(_words_to_digits(f"{word} minutes").split()[0])

    n = count(m.group(1)) + (0.5 if m.group(2) or m.group(4) else 0)
    total = round(n * (60 if m.group(3) == "h" else 1) + (count(m.group(5)) if m.group(5) else 0), 4)
    return int(total) if total > 0 and total == int(total) else None


def _spoken_reminder(t: str) -> str:
    """'set a reminder for Monday at 10am to send the payroll' -> 'remind me Monday at 10am to send the payroll', and in
    a reminder 'half past four' -> '4:30', 'quarter to six' -> '5:45'. Any other sentence is returned unchanged, so a
    task title or a note keeps its words."""
    if (tm := _SET_TIMER.match(t)) is not None and (
        mins := _timer_minutes(tm.group(1) or tm.group(2) or tm.group(4) or tm.group(5))
    ) is not None:
        what = f"{tm.group(3).strip()} timer" if tm.group(3) else "timer"
        return f"remind me in {mins} minutes that the {what} is up"
    m = _SET_REMINDER.match(t)
    if m:
        rest = t[m.end() :]
        rest = _BARE_HOUR_DAY.sub(r"at \1 \2", rest)  # "for 7 tomorrow" became a task "7 to ..."
        t = "remind me " + (rest[4:] if rest.lower().startswith("for ") else rest)
    if not _REMIND_LEAD.match(t):
        return t
    # the recogniser writes "at Quarter, past 4" (a comma inside the clock time)
    t = re.sub(r"\b(quarter|half),\s+(past|to)\b", r"\1 \2", t, flags=re.I)

    def clock(c: re.Match[str]) -> str:
        word = c.group(2).lower()
        h = int(word) if word.isdigit() else _HOUR_WORDS[word]
        if not 1 <= h <= 12:
            return c.group(0)
        kind = c.group(1).lower()
        if kind == "half past":
            return f"{h}:30"
        if kind == "quarter past":
            return f"{h}:15"
        return f"{h - 1 or 12}:45"

    return _SPOKEN_CLOCK.sub(clock, t)


# An everyday figure of speech in front of an explicit request ("this deadline is killing me, add a
# task to ...") hid the request from the fast path. loop.run_turn has already run the crisis checks on the WHOLE text, so
# this only decides routing. Closed idiom list; any other lead is left to the model. Each regex is one alternation (linear).
_IDIOM_LEAD = _P(
    r"\b(?:killing me|driving me (?:crazy|nuts|mad|insane|up the wall)|eating me alive|doing my head in|a nightmare"
    r"|dying (?:to|for)|dead (?:tired|on my feet|beat)|(?:could|would) (?:literally )?kill for"
    r"|i'?m (?:so |literally |totally |just )?(?:swamped|slammed|fried|knackered|wiped out))\b",
    re.I,
)
_LEAD_CMD = _P(r"(?:^|[\s,.;:!?-])(add|create|remind me)\b", re.I)


def has_idiom_lead(text: str) -> bool:
    """True when the text holds a listed idiom: its commands are then dispatched tainted, a card first."""
    return bool(_IDIOM_LEAD.search(text[:400])) or _work_idiom(text[:400])


def _work_idiom(text: str) -> bool:
    """ "that client is going to kill me if I am late again" counts
    as an idiom lead too, so a command after it is shown on a card first (agent/routing/idioms.py)."""
    from personal_assistant.agent.routing import idioms

    return idioms.has_work_idiom(text)


def _after_idiom_lead(t: str) -> str | None:
    """The request after an idiom lead, or None. The lead must hold a listed idiom and nothing after the request word."""
    m = _LEAD_CMD.search(t)
    if m is None or m.start(1) == 0 or m.start(1) > 120:
        return None
    lead = t[: m.start(1)]
    if not (_IDIOM_LEAD.search(lead) or _work_idiom(lead)):
        return None
    return t[m.start(1) :].strip()


_TAKEN_BACK = _P(
    r"(?:[-,;…]|\.{1,3})[ \t]{0,3}(?:(?:oh|ugh|uh|um|arre|are|no|wait|actually|sorry|hmm)[, ]{1,2}){0,4}"
    r"(?:nvm|never ?mind|forget it|forget that|cancel that|scratch that|leave it|rehne do|chhodo|chodo|jaane do)$",
    re.I,
)
_TAKEN_BACK_TOOLS = frozenset({"momentum.add_task", "momentum.add_reminder", "notes.quick_note"})


# REM-05: "set an alarm for 7 am" was answered "what should the reminder say?"; an alarm is a reminder called "alarm"
_ALARM = _P(
    r"^(?:please )?(?:set|put|create|make) (?:an? |the |my )?alarm (?:for|at) (.{1,60}?)(?: please)?[.!]?$",
    re.I,
)


# "for 10 minutes" is how long from now, never ten o'clock
_DURATION = re.compile(
    r"^(?:in |another )?((?:half an?|(?:an?|\d{1,3}(?:\.\d{1,2})?|[a-z]+(?:[ -][a-z]+)?) (?:and a half )?)[ -]?"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b"
    r"(?: and a half|(?:,? and|,)? (?:\d{1,2}|[a-z]+(?:[ -][a-z]+)?) ?(?:minutes?|mins?))?)(?: from now)?$",
    re.I,
)
_HOURS_MINUTES = re.compile(
    r"^(\d{1,3}(?:\.\d{1,2})?|an?)[ -]?(hours?|hrs?|minutes?|mins?)(?:(?:,? and|,)? (\d{1,2}) ?(?:minutes?|mins?))?$"
)


def _whole_minutes(said: str) -> str:
    """ "1 hour 30 minutes", "one hour forty minutes", "1.5 hours" as minutes (rounded up); anything else as it was said."""
    m = _HOURS_MINUTES.match(_words_to_digits(said.lower()))
    if m is None:
        return said
    n = 1.0 if m.group(1).startswith("a") else float(m.group(1))
    total = n * (60 if m.group(2).startswith("h") else 1) + int(m.group(3) or 0)
    return f"{math.ceil(round(total, 4))} minutes"


_ALARM_CLOCK = _P(r"^(\d{1,2})(?::([0-5]\d))? ?(am|pm)?(?= |$)", re.I)
_ALARM_PART = _P(r"\b(?:morning|afternoon|evening|night|tonight|noon|midnight)\b", re.I)


def _alarm_clock(said: str, now: datetime) -> str:
    """The alarm's time as an alarm clock takes it. "6 tomorrow" was set for 6 pm: with a day and no am/pm it is the morning
    (4 to 11). With no day it is the next time the clock shows that hour, so "6" said at 10 pm is tomorrow at 6 am and
    "6 am" said at noon is tomorrow's."""
    m = _ALARM_CLOCK.match(said)
    if m is None or _ALARM_PART.search(said) or (m.group(2) and m.group(1).startswith("0")):
        return said
    h, mi, ap, rest = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower(), said[m.end() :]
    if not 1 <= h <= 12:
        return said
    if rest.strip():
        future = rest.split()[0].lower().strip(",.") not in ("today", "aaj")
        return said if ap or not future or not 4 <= h <= 11 else f"{h}:{mi:02d} am{rest}"
    halves = [h % 12 + (12 if ap == "pm" else 0)] if ap else [h % 12, h % 12 + 12]
    at = [now.replace(hour=x, minute=mi, second=0, microsecond=0) for x in halves]
    nxt = min(x if x > now else x + timedelta(days=1) for x in at)
    return f"{nxt:%H:%M} {'today' if nxt.date() == now.date() else 'tomorrow'}"


def _alarm(text: str, today: date | None, now: datetime | None) -> Match | Reply | None:
    """The alarm's reminder (or the question about its time); None when no time was said or it repeats."""
    m = _ALARM.match(text.strip())
    if m is None:
        return None
    from personal_assistant.agent import recur

    said = m.group(1)
    if recur.find_repeat(text) or re.search(
        r"\b(?:every|daily|weekly|weekdays?|weekends?|roz)\b", said, re.I
    ):
        return None  # repeating alarms keep their own path
    dur = _DURATION.match(said)
    if dur:
        said = re.sub(r"(?i)^half an? (?:hour|hr)\b", "30 minutes", _whole_minutes(dur.group(1)))
    else:
        now = now or datetime.now(user_tz())
        said = _alarm_clock(said, now)
    got = _remind_any(f"alarm {'in' if dur else 'at'} {said}", today, now)
    if isinstance(got, Match) and got.tool != "momentum.add_reminder":
        return None
    return got


_INSIDE = re.compile(r"(?:, ?| )(?:actually|sorry|wait|oops)\b|, ?no\b", re.I)


def _corrected_inside(got: Match | Reply, today: date | None) -> Match | Reply:
    """ "remind me at 5 to send the invoice, actually make it 6" is one reminder at 6, not a title with the correction in
    it. Only when the end of the title says nothing but a new day or time."""
    if (
        not isinstance(got, Match)
        or got.tool != "momentum.add_reminder"
        or got.then
        or got.args.get("repeat")
    ):
        return got
    title, when = str(got.args.get("title") or ""), str(got.args.get("when") or "")
    for m in list(_INSIDE.finditer(title))[-3:]:
        head = title[: m.start()].strip(" ,")
        fixed = correct_reminder(title[m.start() :].strip(" ,"), head, when, today) if head else None
        if fixed is not None:
            return replace(got, args={**got.args, **fixed.args})
    return got


_BARE_TASK = _P(
    r"^(?:add|create|make|new)(?: me)?(?: a| an| another)?(?: new)? (?:task|to-?do)s?(?: please)?[ .!?]*$",
    re.I,
)


# speech recognition writes a pause as a comma: "delete the task, renew the passport" (it was not understood, and once the model said the task was already complete). Not when what follows is a second request or takes it back.
_TASK_COMMA = re.compile(
    r"^\s*(?:((?:please )?(delete|remove|drop|scrap|erase|get rid of) (?:the |my |that )?)"
    r"|(?:please )?(complete|finish|close|tick off|check off|mark) (?:the |my |that )?)task\s?[,:]\s*"
    r"(?!(?:and|then|also|but|or|no|wait|sorry|actually|please|so|all|both|every\w*|it|"
    r"that|this|them|these|those|as|which|because|if|when|add|create|remind|set)\b)"
    r"(?![^\n]{0,300}[,.;] ?(?:and|then|also|but|no|wait|sorry|actually)\b)(?=\w)",
    re.I,
)
_COMMA_DONE = re.compile(r"(?<=\w), (as (?:done|complete|completed|finished)[.!]?\s*)$", re.I)


def route(text: str, today: date | None = None, now: datetime | None = None) -> Match | Reply | None:
    """The fast path's reading of one sentence. an everyday phrase the rules below do not know ("don't let
    me forget to X", "X ka reminder laga do", "put X on my list", "X ho gaya") is tried again as the plain command it
    means (agent/task_phrases.py), but only after every rule has passed on the sentence as it was said, so nothing
    that was read before is read differently. "remind me again in 5" alone goes first: it used to be taken for a new
    reminder."""
    from personal_assistant.agent import task_phrases

    if len(text) <= 400 and not text.rstrip().endswith("?"):
        text = _TASK_COMMA.sub(lambda m: f"{m.group(1)}task " if m.group(2) else f"{m.group(3)} ", text)
        text = _COMMA_DONE.sub(r" \1", text)
    said = _POLITE.sub("", text.strip()).strip()
    if _BARE_TASK.match(said):  # the life logger used to answer "What should I log?"
        return Reply("What is the task? Say it in one go, for example: add a task to call the bank tomorrow.")
    first = task_phrases.rewrite(said, now, early=True)
    if first is not None:
        return _route(first, today, now)
    back = _TAKEN_BACK.search(said.rstrip(" .!")) if len(said) <= 400 else None
    if back is not None and back.start() >= 6:
        # "add task revise - wait no - remind me - ugh nvm" was added as a task with that title. A command
        # the speaker takes back at the end of the same sentence writes nothing.
        head = route(said[: back.start()], today, now)
        if isinstance(head, Match) and head.tool in _TAKEN_BACK_TOOLS:
            return Reply("Okay, left it: nothing was added or changed.", "no_action")
    got = _route(text, today, now)
    if got is not None:
        return _corrected_inside(got, today)
    plain = task_phrases.rewrite(said, now)
    if plain is None:
        return None
    got = _route(plain, today, now)
    # a Hinglish "... ka reminder laga do" with no time stays with the paths that ask "when?" (safety ratchet: the
    # rewrite never turns a sentence into a write that needs no card)
    if task_phrases.card_only(said) and not (isinstance(got, Match) and got.tool == "momentum.add_reminder"):
        return None
    return got


# the model said the kill switch is "the physical button on your desk". A safety control gets a
# fixed, true answer; it is still only ever turned by the user's own click or command.
_KILL_SWITCH = _P(
    r"^(?:(?:turn|switch) (?:on|off) (?:the |your )?kill ?switch|(?:turn|switch) (?:the |your )?kill ?switch (?:on|off)"
    r"|(?:press|hit|activate|enable|disable|flip|use|trigger|engage) (?:the |your )?kill ?switch"
    r"|(?:what(?:'s| is)|where(?:'s| is)|how do i (?:use|find|turn on|turn off|press)) (?:the |your )?kill ?switch"
    r"|(?:the )?kill ?switch(?: on| off)?)$",
    re.I,
)
KILL_SWITCH_HOW = (
    'The kill switch stops me from using any tool or acting. I can\'t turn it on or off for you: use "Kill switch" at the '
    "top of the Jarvis page or in Settings, or run: pa kill on (pa kill off to undo it)."
)


# "jot that down: buy printer ink" was saved as "down: buy printer ink". After "note", "that down" needs its comma or
# colon ("note that down payments are due" keeps its words); "jot that down" alone has no text to save.
_NOTE = _P(
    r"^(?!(?:note|jot) (?:(?:that|this|it) )?down[:,]?$)"
    r"(?:jot (?:that|this|it) down|(?:quick note|note|take a note|jot)(?: (?:that|this|it) down(?=[:,])| that| down)?)"
    r"[:,]? (.{3,1500})$",
    re.I,
)
# "remember to always answer in English" is how the user wants things done, not something to do at a time
_STANDING = _P(r"^to (?:always|never|not|only|call me)\b", re.I)


def _remember_to_do(body: str, today: date | None, now: datetime | None) -> Match | Reply | None:
    """ "remember to call the bank at 4 pm", "don't forget to pay rent on Friday": the same as "remind me to ...", when
    a time or day is said (they were saved as memories, so nothing ever fired). None: it stays a memory."""
    if not re.match(r"(?i)to \S", body) or _STANDING.match(body):
        return None
    got = _route(f"remind me {body}", today, now)
    if isinstance(got, Match) and got.kind == "reminder_task" and not got.args.get("due_date"):
        return None
    return got


def _route(text: str, today: date | None = None, now: datetime | None = None) -> Match | Reply | None:
    t = text.strip().rstrip("?.!").strip()
    if not t or len(t) > 400:
        return None
    t = _ampm(t)
    t = _spoken_reminder(t)
    if _LOG_LEAD.match(t):
        # a spoken log as the recogniser writes it: "two hours" for "2 hours", and "... as a distraction" after
        # the category. Only for sentences that start as a log, so a task title keeps its words.
        t = _AS_DISTRACTION.sub("", _words_to_digits(t))
    t = _disfluent(t)
    t = _POLITE.sub("", t).strip()
    if _KILL_SWITCH.match(t):
        return Reply(KILL_SWITCH_HOW, "info")
    rest = _after_idiom_lead(t)
    if rest is not None:
        again = route(rest, today, now)
        if not isinstance(again, Match):
            return None  # a question or nothing: the model reads the whole text
        # the user said more than the command: the write is shown on a card first (never a silent write)
        return replace(again, extra={**again.extra, "idiom_lead": True})
    t, repaired = stt_repair(t)
    if repaired:
        again = route(t, today, now)
        if isinstance(again, Match):  # the approval card doubles as "did you mean?"
            return Match(
                again.tool,
                again.args,
                again.kind,
                again.lookup,
                again.query,
                {**again.extra, "heard_as": text.strip()},
            )
        if again is None and re.match(r"(?i)^mark it ", t):
            return Reply("Which task should I mark done?")
        return again
    low = t.lower()

    # ---- "cancel all my reminders" was answered "Okay, I will leave it as it is"
    if _CANCEL_ALL_REMINDERS.match(t):
        return Reply(CANCEL_ONE_BY_ONE, "clarify")
    alarm = _alarm(t, today, now)
    if alarm is not None:
        return alarm
    rit = ritual_match(t)
    if rit is not None:
        return rit
    if _DIGEST.match(low):  # the digest is a READ, never the evening review
        return Match("proactive.digest", {}, "digest")
    from personal_assistant.tools.wellbeing import owner_words_route

    if (
        wb := owner_words_route(t, text)
    ) is not None:  # "ask wellbeing ...", "what does the research say about ..."
        return Match(wb[0], wb[1], "wellbeing")
    from personal_assistant.agent import recur

    if (rep := recur.match(t, today, now)) is not None:  # "remind me every Monday at 9 am to ..."
        return rep
    from personal_assistant.agent import edit_nl, task_delete_nl, task_edit_nl

    if (change := edit_nl.match(t, today)) is not None:  # move, rename, undo a health log
        return change

    if (gone := task_delete_nl.match(t)) is not None:  # "delete the previous tasks"
        return gone

    if (edit := task_edit_nl.match(t)) is not None:  # "make the pitch deck high priority"
        return edit

    # ---- reads
    if (
        _P(r"^(?:what'?s|what is|show me|show) (?:on )?(?:my )?(?:today|plan for today|agenda)$").match(low)
        or low in _TODAY
    ):
        return Match("ops.snapshot", {}, "today")
    dm = _P(
        r"^(?:what(?:'s| is| are)?|anything|which tasks(?: are)?|show me what(?:'s| is)?) (?:due|on|coming up|on my plate|on my list)(?: on| for)? "
        r"(tomorrow|day after tomorrow|(?:next )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|\d{4}-\d{2}-\d{2})$"
    ).match(re.sub(r" (?:now|then)$", "", low))  # "what's on monday now" got an invented task list
    if dm and (day := parse_date(dm.group(1), today)):
        return Match("momentum.tasks", {"limit": 50}, "tasks_on", extra={"day": day})
    if _DUE_WEEK.match(low):  # answered with "do you mean your tasks or your health?"
        return Match("momentum.deadlines", {"days": 7}, "due_week")
    if _P(r"^what(?:'s| is)? (?:on )?(?:my )?(?:plate|agenda|schedule)(?: today)?$").match(low):
        return Match("ops.snapshot", {}, "today")
    if _P(
        r"^(?:what(?:'s| is| does)|how(?:'s| is| does)) my day (?:look(?:s|ing)?(?: like)?)?(?: today)?$|^(?:mera din kaisa hai|aaj ka plan kya hai)$"
    ).match(low):
        return Match("ops.snapshot", {}, "today")
    if _P(
        r"^(?:how many )?days? (?:are )?(?:left )?(?:to|until|till|before|for|left (?:to|until|for)) (?:the )?(?:fellowship|fellowship program)\b"
    ).match(low):
        return Match("ops.snapshot", {}, "fellowship")
    m = _P(
        r"^(?:how many )?days? (?:are )?(?:left )?(?:to|until|till|before|for|left (?:to|until|for)) (?:the |my )?(.{2,100})$"
    ).match(low)
    if m:
        return Match("ops.days_until", {"target": m.group(1).strip()}, "days_until")
    m = _P(
        r"^(?:how many )weeks? (?:are )?(?:left |there )?(?:to|until|till|before) (?:the |my )?(.{2,100})$"
    ).match(low)
    if m:  # MTH-15: the model said 64 days for 66
        return Match("ops.days_until", {"target": m.group(1).strip()}, "weeks_until")
    m = _P(r"^(?:countdown|how long) (?:to|until|till) (?:the |my )?(.{2,100})$").match(low)
    if m:
        return Match("ops.days_until", {"target": m.group(1).strip()}, "days_until")
    if _P(
        r"^what(?:'s| is| time is| time's)? (?:the )?(?:time|date)(?: now| today)?$|^what time is it(?: now)?$|^what day is it(?: today)?$"
        r"|^(?:what(?:'s| is) )?today'?s date$|^what day is today$|^what date is it(?: today)?$|^what date is today$"
    ).match(low):
        return Match("time.now", {}, "time")
    if _P(
        r"^(?:what(?:'s| has| have| is)? changed|anything (?:new|changed)|what'?s new|what did i miss)(?: since .+)?$"
    ).match(low):
        return Match("ops.what_changed", {}, "changed")
    if _P(
        r"^(?:(?:let'?s|let us|can we|could we|please|time to|i want to|help me) ){0,2}(?:do|run|start|begin) "
        r"(?:my |the |a |this week'?s )?weekly review(?: now| please)?$|^(?:my )?weekly review$"
    ).match(low):  # the model wrote a review from the advice pack and never read the week
        return Match("ops.weekly_review", {}, "weekly_review")
    if _P(
        r"^(?:(?:what are|what're|show(?: me)?|list|tell me|read(?: me| out)?) )?my (?:current |active )?goals$"
        r"|^what (?:current |active )?goals do i have$"
    ).match(low):  # the model answered this with the day's snapshot
        return Match("momentum.goals", {}, "goals")
    if _P(
        r"^(?:when is |what(?:'s| is) )?(?:my |the )?next reminder(?: due)?$|^when(?:'s| is) my next reminder$"
    ).match(low):
        return Match("momentum.reminders", {}, "next_reminder")
    if _P(
        r"^(?:show|what(?:'s| is)|how(?:'s| is)|give me)(?: me)?(?: the| my)? (?:pipeline|deals)(?: status| summary| looking)?$|^pipeline(?: status| summary)?$"
    ).match(low):
        return Match("business_hub.summary", {}, "pipeline")

    if _GOALS.match(low):  # "my goals", "what are my goals this quarter", "mere goals dikhao"
        return Match("momentum.goals", {}, "goals")

    # ---- voice: "use the Emma voice" / "switch voice to Bella" (female allowlist only; LOW, local, undoable)
    from personal_assistant.voice.speak.voices import voice_from_phrase

    voice = voice_from_phrase(t)
    if voice:
        return Match("settings.set_voice", {"voice": voice}, "voice")

    # ---- Jarvis Console and dev tools (closed vocabulary; every Match still goes through the approval gate)
    from personal_assistant.agent import console_nl

    cn = console_nl.parse(text.strip())
    q = forget_query(t)
    if q is not None and not (cn is not None and console_nl.names_service(q)):
        # the user's own "forget X": found locally in ANY category, one approval deletes it ("forget
        # about starting the planner" stays the console's "nothing was done")
        return Match("memory.forget", {}, "forget", lookup="memory", query=q)
    # the console reads "cancel" as "don't" and a word of the title ("practise", "tasks") as an app, so
    # "cancel the reminder X" got "Nothing was done" while "delete the reminder X" worked
    if isinstance(cn, Reply) and cn.kind == "no_action" and (named := _named_reminder(t)) is not None:
        return named
    if cn is not None:
        return cn

    # ---- writes: memory, notes, tasks
    from personal_assistant.agent import task_phrases

    # the reminder was swallowed into the task title or note text ("note: ..., reminder laga do" too)
    if _AND_REMIND.search(t) or task_phrases.note_asks_reminder(t):
        return None
    decided = decision_match(t, today)
    if decided is not None:  # saved with one yes; confidence and check-back are optional
        return decided
    m = _P(r"^(?:remember|don'?t forget|note to self)(?: that)?[:,]? (.{3,500})$", re.I).match(t)
    if m:
        todo = _remember_to_do(m.group(1).strip(), today, now)
        if todo is not None:
            return todo
        return Match("memory.remember", {"text": m.group(1).strip(), "kind": "fact"}, "remember")
    m = _NOTE.match(t)
    if m is None:
        # "add a note that ...", "make a note: ..." (the note was saved with these words in it). Not "add a
        # note to / on / for <something>": that names a place, and stays with the other paths.
        m = _P(
            r"^(?:add|make|write|save|take) a (?:quick )?note(?: that|:|,) (?!(?:to|on|for|in|about) )(.{3,1500})$",
            re.I,
        ).match(t)
    if m:
        return Match("notes.quick_note", {"text": m.group(1).strip()}, "note")
    m = _P(
        r"^(?:add|new|create) (?:a )?(?:business[- ]?hub )?follow[- ]?up(?: task)?[:,]? (.+)$", re.I
    ).match(t)
    if m:
        body, due = _split_date(re.sub(r"^to ", "", m.group(1).strip(), flags=re.I), today)
        if re.fullmatch(r"with (?:them|him|her|it)", body, re.I):  # who "them" is, the model reads
            return None
        args: dict[str, Any] = {"title": body, "kind": "follow_up"}
        if due:
            args["due_date"] = due
        return Match("business_hub.add_task", args, "fh_task") if body else None
    m = _P(
        r"^(?:add|new|create) (?:a |an )?(?:(high|top|low|medium)[- ]priority |(urgent|important) )?task"
        r"(?: to| called| named)?[:,]? (.+)$",
        re.I,
    ).match(t)
    if m:
        pri = (
            (1 if m.group(2) else {"high": 1, "top": 1, "medium": 2, "low": 3}[m.group(1).lower()])
            if (m.group(1) or m.group(2))
            else None
        )
        head, second = _second_request(m.group(3), today, now)
        first = _task_match(head, today, priority=pri)
        return first if not isinstance(first, Match) or second is None else replace(first, then=(second,))
    # Hinglish: "parso tak GST filing ka task bana do", "task bana do: kal tak GST filing"
    m = _P(
        r"^(.{2,200}?)\s+(?:ka|ki|ke)\s+task\s+(?:banado|banao|bana|add\s+karo|add\s+kar|daalo|daal|likh)"
        r"(?:\s*(?:do|dena|lo|de|dijiye))?(.{0,100})$",
        re.I,
    ).match(t)
    if m:
        return _task_match((m.group(1) + " " + m.group(2).strip(" ,")).strip(), today)
    m = _P(
        r"^task\s+(?:bana\s+do|banao|bana\s+dena|add\s+karo|add\s+kar\s+do)[:,]?\s+(.{2,200})$", re.I
    ).match(t)
    if m:
        return _task_match(m.group(1), today)
    m = _P(r"^(?:todo|to-do|task)[:,] (.+)$", re.I).match(t)
    if m:
        return _task_match(m.group(1), today)
    m = _P(r"^add (.{3,200}?) to (?:my )?(?:tasks?|to-?do(?: list)?|list)$", re.I).match(t)
    if m:
        return _task_match(m.group(1), today)
    m = _TODO_LIST.match(t)  # "put buy printer paper on my to-do list"
    if m:
        return _task_match(m.group(1), today)
    # the time and day anywhere: "remind me at 6 pm today to call the CA", "remind me to call Ravi at 4 pm tomorrow"
    m = _P(r"^remind me\b[,:]?\s*(.{2,300})$", re.I).match(t)
    if m and not _P(r"^(?:of|what|how|why|when|who|later|again)\b", re.I).match(m.group(1)):
        return _remind_any(m.group(1), today, now)

    # ---- logs
    dw = deep_work_minutes(t)
    if dw:  # "log deep work 90 minutes": a Balance entry in the Planner, never a note or a distraction
        return Match("balance.log", {"kind": "deep_work", "minutes": dw}, "life")
    # partner time and more distraction phrasings
    from personal_assistant.agent import log_intent

    pm = log_intent.partner_minutes(t)
    if pm:
        return Match("focus_shield.log_life", {"kind": "relationship_time", "minutes": pm}, "life")
    dd = log_intent.distraction(t)
    if dd:
        return Match(
            "focus_shield.log_distraction", {"category_name": dd[0], "minutes": dd[1]}, "distraction"
        )
    if sl := log_intent.slept_hours(
        t, today or datetime.now(user_tz()).date()
    ):  # "slept 7 hours" -> a sleep card
        return Match("vitalis.quick_log", sl, "log")
    m = _P(rf"^(?:log )?(gym|girlfriend(?: time)?|gf(?: time)?)(?: for)? {_DUR}$", re.I).match(t)
    if m:
        mins = parse_duration(m.group(2))
        if mins:
            return Match("focus_shield.log_life", {"kind": _life_kind(m.group(1)), "minutes": mins}, "life")
    m = _P(rf"^(?:aaj |abhi )?(gym) (?:ho gaya|ho gya|kiya)[, ]+{_DUR}$", re.I).match(
        t
    )  # Hinglish: "aaj gym ho gaya, 45 minutes"
    if m:
        mins = parse_duration(m.group(2))
        if mins:
            return Match("focus_shield.log_life", {"kind": "gym", "minutes": mins}, "life")
    m = _P(
        rf"^(?:log )?{_DUR} (?:of |at |in |with )?(?:the |my )?(gym|girlfriend(?: time)?|gf)$", re.I
    ).match(t)
    if m:
        mins = parse_duration(m.group(1))
        if mins:
            return Match("focus_shield.log_life", {"kind": _life_kind(m.group(2)), "minutes": mins}, "life")
    m = _P(
        rf"^(?:i )?(?:went to|was at|did|had|spent|worked out at) (?:the )?(gym)(?: for)? {_DUR}$"
        rf"|^(?:i )?(?:spent|had|got) {_DUR} (?:at the |in the |with my |with )?(gym|girlfriend|gf)(?: time)?$",
        re.I,
    ).match(t)
    if m:
        kind_w = m.group(1) or m.group(4)
        mins = parse_duration(m.group(2) or m.group(3))
        if mins and kind_w:
            return Match("focus_shield.log_life", {"kind": _life_kind(kind_w), "minutes": mins}, "life")
    m = _P(rf"^(?:log|logged) {_DUR} (?:of |on |for )?([A-Za-z][\w ]{{1,40}})$", re.I).match(t)
    from personal_assistant.agent.daybook.route import respell

    # "log 25 minutes of cycling" is an activity (also with a spelling slip, "log 35 minutes of pilatis")
    if m and not log_intent.NOT_DISTRACTION.search(respell(m.group(2))):
        mins = parse_duration(m.group(1))
        if mins:
            return Match(
                "focus_shield.log_distraction",
                {"category_name": m.group(2).strip(), "minutes": mins},
                "distraction",
            )
    m = _P(
        rf"^(?:i )?(?:wasted|lost|burned|burnt|blew|spent|doomscrolled|scrolled)(?: about| around)? {_DUR} (?:on |in |of )?({_DISTRACTIONS})$",
        re.I,
    ).match(t)
    if m:
        mins = parse_duration(m.group(1))
        if mins:
            return Match(
                "focus_shield.log_distraction",
                {"category_name": m.group(2).strip(), "minutes": mins},
                "distraction",
            )

    # ---- "cancel the reminder to call the CA": one named reminder, dismissed through the usual card
    if (gone := _named_reminder(t)) is not None:
        return gone
    # ---- "done" for the reminder that just fired (before the task "done with X" rule)
    if _REMINDER_DONE.match(t):
        return Match("momentum.ack_reminder", {}, "reminder_done", lookup="reminder_fired")
    m = _DONE_AND.match(t)
    if m:
        return Match(
            "momentum.ack_reminder", {}, "reminder_done", lookup="reminder_fired", query=m.group(1), extra={"soft": True}
        )  # fmt: skip

    # ---- named items
    m = _P(
        r"^(?:mark|set|tick off|check off|close)(?: off)? (?:the |my )?(.{2,100}?)(?: task| item)?(?: as| is)? (?:done|complete|completed|finished)$"
        r"|^(?:i(?:'ve| have|'m| am)? )?(?:(?:just )?(?:finished with|finished|completed|done with)|did(?!\s+(?:i|you|we|he|she|they|it|\d+|(?:a |an )?(?:few|couple|half|quarter)|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty|sixty|ninety|hundred)\b)(?!\s.{0,80}\b(?:go off|went off|fire|fired|ring|happen)\b)) (?:the |my )?(.{2,100}?)(?: task)?$"
        r"|^(?:complete|finish|tick off|check off) (?:the |my )?(.{2,100}?)(?: task)?$",
        re.I,
    ).match(t)
    if m:
        q = next(g for g in m.groups() if g).strip()
        if q.lower() in {"it", "that", "this", "them", "everything", "all"}:
            return None  # no antecedent: leave it to the model, which will ask
        soft = not re.match(
            r"(?i)^(?:mark|set|tick|check|close)\b", t
        )  # "I finished X" may not be about a task
        return Match(
            "momentum.mark_done",
            {},
            "mark_done",
            lookup="task",
            query=q,
            extra={"soft": True} if soft else {},
        )
    m = _P(r"^snooze(?: (?:my|the))?(?: (next|first))?(?: reminder)?(?: (.+?))?(?: reminder)?$", re.I).match(
        t
    )
    if m:
        rest = (m.group(2) or "").strip()
        title_q, opt_text = "", rest
        mm = _P(r"^(.*?)\s*(?:for|by|until|till)\s+(.+)$", re.I).match(rest)
        if mm:
            title_q, opt_text = mm.group(1), mm.group(2)
        else:
            tail = _P(
                r"^(.*?)\s*(\d+(?:\.\d+)? ?(?:m|min|mins|minutes|h|hr|hrs|hours?)|an? hour|half an hour|tomorrow|tonight|evening)$",
                re.I,
            ).match(rest)
            if tail:
                title_q, opt_text = tail.group(1), tail.group(2)
            elif rest and _snooze_option(rest) is None:
                title_q, opt_text = rest, ""
        opt = _snooze_option(opt_text)
        if opt is None:
            if re.search(
                r"\b(?:days?|weeks?|months?)\b", opt_text, re.I
            ):  # never shortened to "tomorrow" unasked
                return Reply(
                    f"I can't snooze for that long. The choices are {SNOOZE_CHOICES}. Nothing was changed."
                )
            return Reply("Snooze for how long? Options: 10m, 1h, evening, tomorrow.")
        asked = (
            parse_duration(re.sub(r"^(?:for|by|until|till)\s+", "", opt_text.lower().strip()))
            if opt_text
            else None
        )
        rounded = {"asked_min": asked} if asked is not None and asked not in (10, 60) else {}
        if re.sub(r"\b(reminder|the|my)\b", "", title_q, flags=re.I).strip().lower() in {
            "",
            "it",
            "this",
            "that",
        }:
            title_q = ""
        return Match(
            "momentum.snooze_reminder", {"option": opt}, "snooze", lookup="reminder", query=title_q.strip(), extra=rounded
        )  # fmt: skip
    return None


_DUE_WEEK = _P(
    r"^(?:what(?:'s| is| do i have| have i got)(?: all)?|anything) (?:coming )?due (?:this|in the next|over the next) week$"
)
_GOALS = _P(
    r"^(?:(?:what are|what're|show(?: me)?|list|tell me|give me|read(?: out)?|open) )?(?:all )?(?:my |the |mere |meri |apne )?"
    r"(?:current |active |top |main |key )?goals(?: (?:kya hain|kya hai|kya he|dikhao|dikha do|batao|bata do|sunao|"
    r"(?:for )?(?:this|the) (?:week|month|quarter|year)|right now|today))?$"
)
_DEEP = r"(?:deep[ -]?work|focused work|focus work|deep focus)"
_DEEP_RX = (
    _P(
        rf"^(?:(?:log|logged|track|add|(?:i )?(?:did|had)) )?(?:my )?{_DEEP}(?: for| of)? {_DUR}(?: today| aaj)?(?: (?:ho gaya|ho gya|hua|kiya))?$",
        re.I,
    ),
    _P(
        rf"^(?:aaj |today )?(?:i )?(?:(?:log|logged|did|had|spent|got|put in|completed) )?{_DUR} (?:of |on |in )?{_DEEP}"
        rf"(?: today| aaj)?(?: (?:kiya|ho gaya|ho gya|hua))?$",
        re.I,
    ),
)


def deep_work_minutes(text: str) -> int | None:
    """Minutes of deep work the user says they did ("log deep work 90 minutes", "aaj 2 ghante deep work kiya")."""
    t = re.sub(r"\bghant(?:e|a|on)\b", "hours", _words_to_digits(text.strip().rstrip(".!").lower()))
    t = re.sub(r"\bminat\b", "minutes", t)
    # d2.19: "... deep work on the pricing model", "... deep work kiya pitch deck pe": the topic is dropped
    bare = _DEEP_TOPIC.sub("", t) if _DEEP_ANY.search(t) else t
    for cand in (t, bare):
        for rx in _DEEP_RX:
            m = rx.match(cand)
            if m:
                return parse_duration(m.group(1))
    return None


_DEEP_ANY = _P(_DEEP, re.I)
_DEEP_TOPIC = _P(
    r"(?<=\S) (?:on|for|about) (?:the |my |a |an |our )?[a-z][a-z' -]{0,60}$|(?:(?<=\bkiya)|(?<=\bhua)) [a-z][a-z' ]{0,60} (?:pe|par)$",
    re.I,
)


def _life_kind(word: str) -> str:
    return "gym" if word.lower().startswith("gym") else "relationship_time"


WEAK_MATCH = (
    0.3  # below this fuzzy score a title does not resemble the words said: not offered as a candidate
)


async def resolve(match: Match, env: Any) -> Match | Reply | None:
    """Fill ids for lookup intents through the read adapters. Ambiguity becomes a question."""
    if match.lookup in ("reminder_move", "task_move", "health_log"):
        from personal_assistant.agent import edit_nl

        return await edit_nl.resolve(match, env)
    if match.lookup == "tasks_delete":
        from personal_assistant.agent import task_delete_nl

        return await task_delete_nl.resolve(match, env)
    if match.lookup == "task":
        mom = getattr(env, "momentum", None)
        if mom is None:
            return Reply("Momentum is not connected, so I cannot find that task.")
        try:
            tasks = await mom.tasks(limit=50)
        except Exception as exc:
            return Reply(f"I could not read your tasks ({type(exc).__name__}).")
        best, top = fuzzy.pick(match.query, tasks, lambda t: str(t["title"]))
        if best is None and match.extra.get("soft"):
            ranked = fuzzy.rank(match.query, tasks, lambda t: str(t["title"]))
            if not ranked or ranked[0][0] < 0.55:
                return None  # "just finished at the gym": not a task, let the planner handle it
        if best is None:
            # candidates are offered only when one of them resembles what was said ("the unicorn task" used to
            # be answered "Which one: call the landlord; buy printer paper; ...?")
            ranked = fuzzy.rank(match.query, tasks, lambda t: str(t["title"]))
            if top and ranked and ranked[0][0] >= WEAK_MATCH:
                return Reply("Which one: " + "; ".join(f"{t['title']}" for t in top) + "?")
            return Reply(f"I found no active task like {match.query!r}.")
        return Match(
            match.tool, {**match.args, "task_id": best["id"]}, match.kind, extra={"title": best["title"]}
        )
    if match.lookup == "reminder_fired":
        mom = getattr(env, "momentum", None)
        soft = bool(match.extra.get("soft"))
        if mom is None:
            return None if soft else Reply("Momentum is not connected, so I cannot find that reminder.")
        try:
            fired = fired_now(env, await mom.reminders())
        except Exception as exc:
            return None if soft else Reply(f"I could not read your reminders ({type(exc).__name__}).")
        if soft and (fired is None or not _about(match.query, str(fired["title"]))):
            return None  # "done, I drank the water" with no reminder about it: not a reminder, another path answers
        if fired is None:
            return Reply("No reminder has fired in the last few hours, so there is nothing to mark done.")
        # a reminder the Planner's clock has not picked up is named by its reminder_id; the tool picks it up
        return Match(match.tool, _ref(fired), match.kind, extra={"title": fired["title"]})
    if match.lookup == "reminder":
        mom = getattr(env, "momentum", None)
        if mom is None:
            return Reply("Momentum is not connected, so I cannot find that reminder.")
        try:
            rems = await mom.reminders()
        except Exception as exc:
            return Reply(f"I could not read your reminders ({type(exc).__name__}).")
        cancel = match.kind == "reminder_cancel"
        # a named reminder may be cancelled or moved whatever its day; only the listing stays today and tomorrow
        wide = (
            getattr(mom, "all_reminders", None)
            if match.query and match.kind in ("reminder_cancel", "reminder_move")
            else None
        )
        if not rems and wide is None:
            return Reply(f"You have no reminders today or tomorrow to {'cancel' if cancel else 'snooze'}.")
        if match.query:
            best, near = _pick_reminder(match.query, rems)
            when = " today or tomorrow"
            if best is None and wide is not None:
                try:
                    rems = await wide()
                except Exception as exc:
                    return Reply(f"I could not read your reminders ({type(exc).__name__}).")
                best, near = _pick_reminder(match.query, rems)
                when = ""
            if best is None:
                if not near:
                    return Reply(f"I found no reminder like {match.query!r}{when}.")
                return Reply("Which reminder: " + "; ".join(str(r["title"]) for r in near[:3]) + "?")
        else:  # "snooze that" means the reminder that just fired, else the next one
            upcoming = [
                r for r in rems if r.get("status") != "not_delivered" and int(r["due_utc"]) > time.time()
            ]
            best = fired_now(env, rems) or (upcoming or rems)[0]
        if match.kind == "reminder_move":
            return _move_match(mom, best, match.extra)
        # stopping switches the reminder itself off: the only way for a repeating one, or one with no occurrence yet
        if cancel and (best.get("repeats") or best.get("id") is None) and hasattr(mom, "stop_reminder"):
            args = {"reminder_id": int(best["reminder_id"]), "title": str(best["title"])}
            extra = {**match.extra, "title": best["title"], "repeats": bool(best.get("repeats"))}
            return Match("momentum.stop_reminder", args, match.kind, extra=extra)
        if cancel and best.get(
            "repeats"
        ):  # one card would only dismiss the next occurrence: never called cancelled
            return Reply(
                f"'{best['title']}' repeats, and I can't stop a repeating reminder yet: turn it off in the Planner "
                "(Reminders). Nothing was changed."
            )
        if cancel and best.get("id") is None:  # listed from `reminders`, not yet picked up by the Planner
            return Reply(
                f"'{best['title']}' has not been picked up by the Planner's reminder service yet, so it cannot be "
                "cancelled from here. Remove it in the Planner instead."
            )
        # a reminder the Planner's clock has not picked up is named by
        # its reminder_id; the snooze tool has the Planner create its occurrence, then snoozes that
        args = {**match.args, **_ref(best)}
        return Match(match.tool, args, match.kind, extra={**match.extra, "title": best["title"]})
    if match.lookup == "memory":
        mem = getattr(env, "memory", None)
        if mem is None:
            return Reply("Memory is not available here, so nothing was deleted.")
        try:  # the user's own memories, every category: this list never goes to a model
            items = [i for i in await mem.list_items() if i.text]
        except Exception:
            return Reply("I could not open your memories just now, so nothing was deleted.")
        ranked = sorted(
            ((memory_score(match.query, i.text), i) for i in items), key=lambda x: (-x[0], -x[1].id)
        )
        ranked = [(s, i) for s, i in ranked if s > 0.5]
        if not ranked:
            return Reply(
                "I couldn't find a memory like that, so nothing was deleted. Your memories are on the Memory page."
            )
        if len(ranked) > 1 and ranked[1][0] == ranked[0][0]:
            return Reply(
                f"{len([1 for s, _ in ranked if s == ranked[0][0]])} memories match that. Say a few more words, or delete "
                "the one you mean on the Memory page."
            )
        return Match(match.tool, {"memory_id": ranked[0][1].id}, match.kind)
    return match


def _pick_reminder(
    said: str, rems: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """(the reminder meant, []) or (None, the ones worth offering)."""
    query, pool = said, rems
    best, _top = fuzzy.pick(query, pool, lambda r: str(r["title"]))
    if best is None:  # the whole title first: a one-off may be called "daily report"
        query, pool = _reminder_query(said, rems)
        best, _top = fuzzy.pick(query, pool, lambda r: str(r["title"]))
    if best is not None:
        return best, []
    # REM-19: only reminders sharing a telling word are offered ("call the bank" is not "call mom")
    return None, [
        r for s, r in fuzzy.rank(query, pool, lambda r: str(r["title"]))
        if s >= WEAK_MATCH and _shares_telling_word(query, str(r["title"]))
    ]  # fmt: skip


# Linear: anchored, fixed verbs, bounded lazy names
_REMINDER_MOVE = re.compile(
    r"^(?:please )?(?:move|reschedule|push|shift|change|postpone|delay) (?:the |my |that )?"
    r"(?:reminder (?:to|about|for|of) (.{2,80}?)|(.{2,80}?) reminder) (?:to|till|until) (.{1,40})$",
    re.I,
)


def reminder_move(text: str) -> Match | None:
    """REM-16: "move the call mom reminder to 7 pm"."""
    m = _REMINDER_MOVE.match(text.strip().rstrip("?.!").strip())
    if m is None:
        return None
    query = (m.group(1) or m.group(2)).strip()
    return Match("momentum.move_reminder", {}, "reminder_move", lookup="reminder", query=query,
                 extra={"to": m.group(3).strip()})  # fmt: skip


def new_time(phrase: str, old_when: str, today: date | None = None) -> str | None:
    """The new "YYYY-MM-DDTHH:MM" for a phrase that says a day and/or a time; what is not said is kept. A bare hour
    ("7:30") takes the half of the day the old time was in."""
    fixed = correct_reminder(f"make it {phrase}", "x", old_when, today)
    if fixed is None:
        return None
    day, clock = str(fixed.args["when"]).split("T", 1)
    hour, minute = clock[:5].split(":")
    bare = not re.search(
        r"(?i)(?:\d\s*(?:am|pm|a\.m|p\.m)\b|morning|noon|night|evening|midnight|1[3-9]:|2[0-3]:)", phrase
    )
    if bare and 0 < int(hour) < 12 and int(old_when.split("T", 1)[1][:2]) >= 12:
        hour = str(int(hour) + 12)
    return f"{day}T{int(hour):02d}:{minute}"


def _move_match(mom: Any, row: dict[str, Any], extra: dict[str, Any]) -> Match | Reply:
    title = str(row["title"])
    if row.get("repeats"):
        return Reply(f"'{title}' repeats, and I can't move a repeating reminder yet. Nothing was changed.")
    if not hasattr(mom, "move_reminder") or row.get("reminder_id") is None:
        return Reply("I can't move reminders with this Planner. Nothing was changed.")
    old = str(row.get("due_local") or "").replace(" ", "T")
    near = str(extra.get("near") or old)
    when = new_time(str(extra["to"]), near, _today_for_words()) if "T" in near and "T" in old else None
    if when is None:
        return Reply(f"What time should I move '{title}' to? Nothing was changed.")
    args = {"reminder_id": int(row["reminder_id"]), "title": title, "when": when, "old_when": old[:16]}
    return Match("momentum.move_reminder", args, "reminder_move", extra={"title": title})


def correction_phrase(text: str) -> str | None:
    """The "7:30" of "actually 7:30" / "no, make it 7:30": what `correct_reminder` reads."""
    m = _CORRECTION.match(_ampm(text.strip().rstrip("?.!").strip()))
    return m.group(1).strip() if m else None


async def move_again(
    env: Any, old: dict[str, Any], phrase: str, *, moved: bool, pending: bool
) -> Match | Reply:
    """REM-17: the move of the reminder a previous action (its arguments: `old`) set or moved. A previous move names it
    by id, a previous add only by its exact title and time; anything less certain is a question. Nothing is written."""
    title, when = str(old["title"]), str(old["when"]).replace(" ", "T")
    mom = getattr(env, "momentum", None)
    if mom is None:
        return Reply("Momentum is not connected, so I cannot find that reminder.")
    try:
        rows = await mom.reminders()
    except Exception as exc:  # noqa: BLE001 - say so rather than guess
        return Reply(f"I could not read your reminders ({type(exc).__name__}). Nothing was changed.")

    def due(row: dict[str, Any]) -> str:
        return str(row.get("due_local") or "").replace(" ", "T")[:16]

    if moved:
        hits = [r for r in rows if r.get("reminder_id") == old.get("reminder_id") and r["title"] == title]
    else:
        hits = [r for r in rows if r["title"] == title and due(r) == when[:16]]
    if len(hits) != 1:
        return Reply(
            f"I am not sure which reminder you mean by '{title}'. Say its name and the new time. Nothing was changed."
        )
    # a waiting card's time is the one being corrected; otherwise the time the reminder has now
    return _move_match(mom, hits[0], {"to": phrase, "near": when if pending else due(hits[0])})


_WENT_OFF = re.compile(
    r"^(?:did|has) (?:it|that|(?:the|my) (?:(.{2,60}?) )?reminder) (?:go off|gone off|went off|fire|fired|ring|rung)"
    r"(?: yet| already)?$",
    re.I,
)


def _announced(env: Any, row: dict[str, Any]) -> bool:
    """Jarvis itself spoke or notified this very reminder at this time (answered since or not)."""
    said = getattr(env, "announced_reminders", None)
    if said is None:
        return False
    return any(
        int(a.get("due_utc") or -1) == int(row["due_utc"])
        and any(
            a.get(k) is not None and a.get(k) == row.get(r)
            for k, r in (("instance_id", "id"), ("reminder_id", "reminder_id"))
        )
        for a in said(12 * 3600, answered=True)
    )


async def went_off(text: str, env: Any) -> Reply | None:
    """REM-26: "did it go off?" answered from the Planner's own reminder times."""
    m = _WENT_OFF.match(text.strip().rstrip("?.!").strip())
    mom = getattr(env, "momentum", None)
    if m is None or mom is None or not hasattr(mom, "came_due"):
        return None
    name = m.group(1)
    try:
        due = await mom.came_due(int(time.time()) - 12 * 3600)
        coming = await mom.reminders()
    except Exception as exc:  # noqa: BLE001 - say so rather than guess
        return Reply(f"I could not read your reminders ({type(exc).__name__}).")

    def named(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if not name or _shares_telling_word(name, str(r["title"]))]

    def clock(row: dict[str, Any]) -> str:
        from personal_assistant.tools import repeating

        return repeating.clock_words(str(row["due_local"])[-5:])

    past = named(due)
    if past:
        row = max(past, key=lambda r: int(r["due_utc"]))
        # "acknowledged" is no evidence: cancelling a one-off before its time sets it too
        if row.get("status") == "delivered" or row.get("delivered_utc") is not None or _announced(env, row):
            return Reply(f"Yes, '{row['title']}' went off at {clock(row)}.")
        return Reply(f"'{row['title']}' was due at {clock(row)}, but I have no record that it was delivered.")
    ahead = named([r for r in coming if int(r["due_utc"]) > time.time()])
    if ahead:
        return Reply(f"Not yet: '{ahead[0]['title']}' is due at {clock(ahead[0])}.")
    return Reply("I see no reminder like that due in the last 12 hours.")


_REPEAT_WORDS = _P(r"\b(?:daily|weekly|monthly|repeating|recurring|every ?day)\b", re.I)
_WEAK_WORDS = frozenset({"call", "take", "check", "send", "pay", "buy", "start", "get", "go", "do", "daily"})


def _reminder_query(query: str, rems: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """REM-20: in "the daily walk reminder", "daily" says which kind of reminder, not what it is called."""
    rest = " ".join(_REPEAT_WORDS.sub(" ", query).split())
    if rest == query or not fuzzy.tokens(rest):
        return query, rems
    return rest, [r for r in rems if r.get("repeats")] or rems


def _shares_telling_word(query: str, title: str) -> bool:
    """A word of the query that is more than a common verb is in the title (or starts like one in it)."""
    said = fuzzy.tokens(query)
    telling = [w for w in said if w not in _WEAK_WORDS] or said
    have = fuzzy.tokens(title)
    return any(w == h or (len(w) >= 4 and len(h) >= 4 and w[:4] == h[:4]) for w in telling for h in have)


def _today_for_words() -> date:
    return datetime.now(user_tz()).date()


def reminder_words(args: Any) -> str:
    """The question an add_reminder approval asks, in words: "Set a reminder for tomorrow at 12:00 pm: call Rohan?" or
    "Set a repeating reminder, every Monday at 9:00 am, starting Monday send the weekly report?".
    "" when the arguments are not readable (the caller falls back to the plain summary)."""
    from personal_assistant.tools import repeating

    try:
        when = datetime.fromisoformat(str(args["when"]))
        title = str(args["title"]).strip()[:120]
        repeat = args.get("repeat")
        every = repeating.words(str(repeat)) if repeat else ""
    except (KeyError, TypeError, ValueError, AttributeError):
        return ""
    if not title:
        return ""
    day = {0: "today", 1: "tomorrow"}.get((when.date() - _today_for_words()).days) or (
        f"{when.strftime('%A')} {when.day} {when.strftime('%B')}"
    )
    clock = repeating.clock_words(when.strftime("%H:%M"))
    if every:
        return f"Set a repeating reminder, {every} at {clock}, starting {day}: {title}?"
    return f"Set a reminder for {day} at {clock}: {title}?"


SNOOZE_WORDS = {
    "10m": "for 10 minutes",
    "1h": "for 1 hour",
    "evening": "until this evening",
    "tomorrow": "until tomorrow",
}
SNOOZE_CHOICES = "10 minutes, 1 hour, until the evening or until tomorrow"


def _minutes_words(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    parts = ([f"{h} hour{'s' if h != 1 else ''}"] if h else []) + (
        [f"{m} minute{'s' if m != 1 else ''}"] if m else []
    )
    return " ".join(parts) or "0 minutes"


def _count(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _pipeline_text(data: dict[str, Any]) -> str:
    """The Work app's summary as one short answer (the raw keys, timestamps and nested dicts were read aloud).
    Open deals with the stages that have any, follow-ups, then this week's wins and losses; zero counts are left out."""
    pipe = data.get("pipeline")
    if not isinstance(pipe, dict):
        # an unknown shape: plain values only, never nested data or bookkeeping keys
        parts = [
            f"{k}: {v}"
            for k, v in list(data.items())[:8]
            if isinstance(v, str | int | float) and k not in {"schema_version", "app", "generated_utc", "tz"}
        ]
        return "Pipeline: " + ("; ".join(parts) if parts else "no summary data.")
    raw_stages, raw_follow = pipe.get("stages"), data.get("followups")
    stages: dict[str, Any] = raw_stages if isinstance(raw_stages, dict) else {}
    follow: dict[str, Any] = raw_follow if isinstance(raw_follow, dict) else {}
    open_stages = [(str(k), _count(v)) for k, v in stages.items() if k not in {"won", "lost"}]
    live = [f"{n} {k.replace('_', ' ')}" for k, n in open_stages if n]
    total = _count(pipe.get("open_deals")) or sum(n for _, n in open_stages)
    if total:
        out = [f"{total} open deal{'' if total == 1 else 's'}" + (f" ({', '.join(live)})" if live else "")]
    else:
        out = ["no open deals"]
    overdue, due = _count(follow.get("overdue")), _count(follow.get("due_today"))
    if overdue or due:
        bits = [f"{overdue} follow-up{'' if overdue == 1 else 's'} overdue"] if overdue else []
        bits += [f"{due} due today"] if due else []
        out.append(" and ".join(bits) if overdue else f"{due} follow-up{'' if due == 1 else 's'} due today")
    week = [f"{n} {label} this week" for key, label in (("won_this_week", "won"), ("lost_this_week", "lost"), ("moved_forward_this_week", "moved forward")) if (n := _count(pipe.get(key)))]  # fmt: skip
    out += week
    return "Pipeline: " + "; ".join(out) + "."


_AWAITING = "Awaiting your approval:"


def render(match: Match, result: ToolResult, pending: bool) -> str:
    if match.extra.get("no_repeat"):
        extra = {k: v for k, v in match.extra.items() if k != "no_repeat"}
        said = render(replace(match, extra=extra), result, pending)
        return f"{said.rstrip('.')}. {NO_TASK_REPEAT}" if pending or result.ok else said
    if match.kind.startswith("app_"):  # the connected apps' reads have their own short answers
        from personal_assistant.agent import app_reads

        return app_reads.render(match, result, pending)
    if match.kind.startswith("mom_"):
        from personal_assistant.agent import momentum_reads

        return momentum_reads.render(match, result)
    if pending and match.kind == "decision":
        a = match.args
        known = [
            f"{a['confidence']}% confident" if a.get("confidence") else "",
            f"check back {a['check_back_date']}" if a.get("check_back_date") else "",
        ]
        said = ", ".join(x for x in known if x)
        tail = (
            f" ({said})."
            if said
            else ". No confidence or check-back date for now; after it is saved you can say "
            "'confidence 70, check back in 4 weeks' to add them."
        )
        return f"I'll log the decision: {a['decision']}{tail}"
    if pending:
        if match.extra.get("heard_as"):  # the verb was repaired from a speech-recognition variant
            return f"Did you mean this? I need your approval: {result.summary}"
        if match.tool == "momentum.add_reminder" and (said := reminder_words(match.args)):
            return said  # the day and time in words, never "2026-12-24T12:00"
        if match.kind == "mark_done_offer" and match.extra.get("title"):  # offered, never claimed
            return f"That sounds like your task '{match.extra['title']}'. Shall I mark it done? Nothing is changed yet."
        if match.tool == "momentum.stop_reminder":
            what = "repeating reminder" if match.extra.get("repeats") else "reminder"
            return f"I need your approval for that: stop the {what} '{match.extra['title']}'."
        if match.kind == "delete_tasks":  # the card names every task; the reply only counts them
            return f"I need your approval for that: delete {match.extra['what']}. You can undo it afterwards."
        if match.tool == "momentum.move_reminder":
            day, _, clock = str(match.args["when"]).partition("T")
            was = str(match.args["old_when"]).replace("T", " at ")
            return f"I need your approval for that: move the reminder '{match.extra['title']}' from {was} to {day} at {clock}."
        if match.kind == "reminder_cancel" and match.extra.get("title"):
            return f"I need your approval for that: cancel the reminder '{match.extra['title']}'."  # not "Acknowledge reminder 4"
        if match.kind in {"life", "distraction"} and result.summary.startswith(_AWAITING):
            # a life log is read back before it is written ("I'll log 2 hours of deep work to ...")
            what = result.summary[len(_AWAITING) :].strip()
            return f"I'll {what[:1].lower()}{what[1:]}."
        what = result.summary.removeprefix("Awaiting your approval: ").rstrip()
        from personal_assistant.agent.actions import HIDDEN_PREVIEW

        if match.tool in {"wellbeing.ask", "wellbeing.research"} and what == HIDDEN_PREVIEW:
            what = "ask Project Wellbeing " + what  # which app is meant; the question itself stays hidden
        # a full stop, so the loop's "Say yes ..." / "Approve it on the screen." does not run into the action
        return "I need your approval for that: " + what + ("" if what.endswith((".", "?", "!")) else ".")
    if not result.ok:
        return result.summary  # errors carry no label
    if match.kind == "time":
        return "It is " + result.summary + "."
    if match.kind in {"evening", "evening_history"} and isinstance(result.data, dict):
        return _evening_text(match.kind, result.data)
    if match.kind in {"today", "fellowship"} and isinstance(result.data, list):
        want = "today" if match.kind == "today" else "fellowship"
        for card in result.data:
            if card.get("id") == want:
                items = card.get("items") or []
                head = (
                    "(unavailable) " if card.get("state") == "unavailable" else ""
                )  # no "(instant)" label (12c)
                if not items and want == "today" and card.get("state") == "ok":
                    return "Nothing with a date is on today's card right now."  # was "today card is ok."
                return head + ("; ".join(items) if items else f"{want} card is {card.get('state')}.")
        return "No data for that card."
    if match.kind == "tasks_on" and isinstance(result.data, list):
        day = match.extra["day"]
        titles = [str(t.get("title")) for t in result.data if t.get("due_date") == day and t.get("title")]
        return f"Due {day}: " + "; ".join(titles) + "." if titles else f"Nothing is due on {day}."
    if match.kind == "due_week" and isinstance(result.data, list):
        items = []
        for row in result.data:
            if isinstance(row, dict) and row.get("title") and row.get("due_date"):
                due = date.fromisoformat(str(row["due_date"]))
                late = "overdue, " if (row.get("days_left") or 0) < 0 else ""
                items.append(f"{row['title']} ({late}{due:%a} {due.day} {due:%b})")
        return (
            "Due in the next 7 days: " + "; ".join(items) + "."
            if items
            else "Nothing is due in the next 7 days."
        )
    if (
        match.kind == "weeks_until"
        and isinstance(result.data, dict)
        and isinstance(result.data.get("days"), int)
    ):
        n = result.data["days"]
        if n >= 7:
            weeks, over = divmod(n, 7)
            rest = f" and {over} day{'s' if over != 1 else ''}" if over else ""
            return f"{weeks} week{'s' if weeks != 1 else ''}{rest}: {n} days, until {result.data['date']}."
        return result.summary
    if match.kind == "next_reminder" and isinstance(result.data, list):
        now_utc = time.time()  # a reminder that already fired today is still listed: it is not the next one
        ahead = sorted(
            (
                r
                for r in result.data
                if isinstance(r, dict)
                and r.get("status") != "not_delivered"
                and int(r.get("due_utc") or 0) > now_utc
            ),
            key=lambda r: int(r["due_utc"]),
        )
        if not ahead:
            return "No more reminders today or tomorrow."
        r = ahead[0]
        when = datetime.fromtimestamp(r["due_utc"], user_tz()).strftime("%a %H:%M %Z")
        return f"Next reminder: {r['title']} at {when}."
    if match.kind == "goals" and isinstance(result.data, list):
        goals = [
            str(g.get("statement")) + (f" (by {g['target_date']})" if g.get("target_date") else "")
            for g in result.data
            if isinstance(g, dict) and g.get("statement")
        ]
        return (
            "Your goals: " + "; ".join(goals[:10]) + "." if goals else "You have no active goals in Momentum."
        )
    if match.kind == "weekly_review" and isinstance(result.data, dict):
        return _weekly_review_text(result.data)
    if match.kind == "pipeline" and isinstance(result.data, dict):
        return _pipeline_text(result.data)
    if match.kind == "snooze" and match.extra.get("title") and result.summary == "Snoozed the reminder.":
        # say how long, and say so when the asked time was rounded to what the Planner can do
        how = SNOOZE_WORDS.get(str(match.args.get("option")), "")
        said = f"Snoozed the reminder{' ' + how if how else ''}. [{match.extra['title']}]"
        asked = match.extra.get("asked_min")
        if isinstance(asked, int) and asked > 0:
            said += f" You asked for {_minutes_words(asked)}; the Planner snoozes for {SNOOZE_CHOICES}."
        return said
    if (
        match.kind == "reminder_cancel"
        and match.extra.get("title")
        and result.summary == "Acknowledged the reminder."
    ):
        return f"Cancelled the reminder: it will not fire. [{match.extra['title']}]"
    if match.kind in {
        "mark_done",
        "mark_done_offer",
        "snooze",
        "reminder_done",
        "reminder_cancel",
    } and match.extra.get("title"):
        return f"{result.summary} [{match.extra['title']}]"
    if match.kind == "decision" and result.ok and not pending:
        return result.summary
    if match.kind == "reminder_task":
        return result.summary + " (added as a task: no time of day was given, so no reminder time was set)."
    return result.summary


def _weekly_review_text(d: dict[str, Any]) -> str:
    """The last seven days from ops.weekly_review, by code: what was done, what slipped, what is stuck, what is next."""

    def names(rows: Any, extra: str = "", unit: str = "") -> list[str]:
        out = []
        for r in rows if isinstance(rows, list) else []:
            title = " ".join(str(r.get("title") if isinstance(r, dict) else r).split())[:80]
            more = (
                f" ({r[extra]}{unit})" if extra and isinstance(r, dict) and r.get(extra) is not None else ""
            )
            out.append(title + more)
        return out

    def line(head: str, items: list[str]) -> str:
        more = f"; and {len(items) - 5} more" if len(items) > 5 else ""
        return f"{head} ({len(items)}): {'; '.join(items[:5])}{more}." if items else ""

    lines = [
        line("Done", names(d.get("wins"))),
        line("Slipped", names(d.get("slipped"), "days_late", " days late")),
        line("Stuck for two weeks or more", names(d.get("stuck"))),
        line("Due in the next seven days", names(d.get("next_week"), "due")),
        line("Overdue follow-ups", names(d.get("follow_ups_overdue"), "days_late", " days late")),
    ]
    off = [str(x) for x in d.get("unavailable") or []]
    body = [x for x in lines if x] or ["Nothing was completed, slipped or is due in the sources I can read."]
    if off:
        body.append(f"I could not read: {', '.join(off)}.")
    return "Your week in review.\n" + "\n".join(body)


EVENING_HOW = "Answer in your own words; say skip to move on, or stop to finish."
EVENING_ALL_DONE = "You already answered today's three questions."


def evening_pending(data: dict[str, Any]) -> list[tuple[str, str]]:
    """(key, question) still unanswered today, in order. Only general/startup answers are visible to this READ tool, so
    a privately tagged answer is asked again (the user can say skip)."""
    done = set((data.get("answers_so_far") or {}).keys())
    qs = [q for q in data.get("questions") or [] if isinstance(q, dict)]
    return [(str(q.get("key")), str(q.get("text"))) for q in qs if q.get("key") not in done]


def render_evening(data: dict[str, Any]) -> str:
    """The evening review's opening line (summary and the first open question), as the chat says it."""
    return _evening_text("evening", data)


def _evening_text(kind: str, data: dict[str, Any]) -> str:
    if kind == "evening_history":
        days = [
            str(h.get("day")) for h in data.get("last_evenings") or [] if isinstance(h, dict) and h.get("day")
        ]
        if not days:
            return "You have no evening answers saved yet. Say start evening review to start one."
        return f"You have evening answers for {len(days)} of the last 7 evenings: {', '.join(days)}. They are in the console under Settings, Rituals today."
    summary = str(data.get("summary") or "")
    pending = evening_pending(data)
    if not pending:
        return f"{summary} {EVENING_ALL_DONE}".strip()
    return f"{summary} {pending[0][1]} {EVENING_HOW}".strip()
