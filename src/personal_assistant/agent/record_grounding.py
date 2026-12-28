"""Record guard: a reply never states a fact about the user's records that nothing in the turn supports.

Examples of what it stops: a deal count, a task with a due time, an application deadline or a name in a greeting that no
record holds. The prompt forbids this; this module checks it.

A sentence is looked at only when it reads as a statement about the user's own records ("your pipeline shows ...", "you
have a task ...", "you're a week out from ..."). Its figures, names and quoted titles must then be in the evidence: what
the user said, the background given to the model, and tool results. After a lookup figures are not compared (a count of
listed items is worked out, not copied); names and titles still are. Anything unsupported is removed, never reworded.

Never touched: a reply with crisis or emergency text (a helpline, a number to call) or approval wording comes back whole,
and a sentence about health is kept. Clock times are compared in 12 and 24 hour form, and a count is accepted when the
background lists that many items. In doubt the reply stays as it is.

Known limits: a claim with no figure, name or title is not caught, nor one phrased in a way `_CLAIM` does not know.
Linear: bounded repeats, at most MAX_CHARS characters of a reply.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date, datetime

from personal_assistant.agent import crisis, health_gate
from personal_assistant.agent.grounding import grounded_numbers, stated_numbers
from personal_assistant.security.injection import SYSTEM_RULE

__all__ = ["NO_RECORD", "clean", "evidence", "protected", "right_clock", "suspect"]

MAX_CHARS = 8000
NO_RECORD = "I have no record in front of me that shows that, so I will not guess."

_THING = (
    r"(?:tasks?|deals?|reminders?|meetings?|calls?|deadlines?|follow[- ]?ups?|applications?|goals?|appointments?|"
    r"events?|investors?|customers?|to-?dos?)"
)
_CLAIM = re.compile(
    r"\byour (?:pipeline|planner|calendar|schedule|task list|to-?do list|crm|business hub|records?|notes?|week|day)"
    r" (?:shows?|has|had|lists?|says?|includes?|included)\b"
    rf"|\byou(?:'ve got|’ve got| have| had| completed| finished| closed)\b[^.!?\n]{{0,60}}?\b{_THING}\b"
    rf"|\byour (?:next |first |only |top )?{_THING}\b[^.!?\n]{{0,60}}?\b(?:is|are|was|were) (?:due|overdue|at|on|in|with)\b"
    r"|\byou(?:'re|’re| are) (?:about |only |just )?(?:an?|\d{1,3}|two|three|four|five|six) (?:days?|weeks?|months?)"
    r" (?:out|away) from\b"
    r"|\bno activity (?:for|in|since)\b",
    re.I,
)
# an app reported as down is a status only a lookup can give
_APP_DOWN = re.compile(
    r"\b(?:business hub|planner|vitalis|focus shield)\b[^.!?\n]{0,20}? (?:is|was) (?:down|offline|unreachable|not running)\b",
    re.I,
)
# not a statement of fact: a condition or an example
_NOT_FACT = re.compile(
    r"\b(?:if|suppose|imagine|for example|e\.g\.|say you|whenever|unless|might|could)\b", re.I
)
# the sentence after a removed one that only makes sense with it ("Start with that", "Two slipped: ...")
_FOLLOWER = re.compile(
    r"^\W{0,3}(?:that(?:'s|’s| is) (?:the one|a lot)\b|start with (?:that|it|those|them)\b"
    r"|(?:both|one|two|three|four|five|\d{1,3}|the rest|the other) (?:slipped|(?:is|are|was|were) (?:due|overdue|late|done|stuck))\b)",
    re.I,
)
_GREETING = re.compile(
    r"^(\W{0,3}(?i:good (?:morning|afternoon|evening|night)|hi|hello|hey|namaste|welcome back)),? ([A-Z][a-z]{1,20})(?=[.,!?\n]|$)"
)
# text the user asked to have written may hold made-up names and figures
_WRITING = re.compile(
    r"^\W{0,3}(?:please |can you |could you |help me )?(?:write|draft|compose|translate|rewrite|proofread)\b",
    re.I,
)
# not after "Dr." and the like, nor after "6 p.m." when the sentence goes on
_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\b[DM]r\.)(?<!\bMs\.)(?<!\bMrs\.)(?:(?<![ap]\.m\.)(?=\s)|(?=\s+[A-Z]))|(?<=\n)"
)
# safety text: whom to call, and words that only come up in an emergency
_SAFETY = re.compile(
    r"\b(?:112|108|911|999|988|14416|emergency|ambulance|help\s?lines?|hot\s?lines?|suicid\w*|self[- ]harm\w*|hospital)\b"
    r"|(?<!\ba )\b(?:call|dial|ring|phone|text|sms|contact|reach)\b[^\n]{0,60}?(?!\d{4}-\d{2}-\d{2})(?<!\d)\d(?:[ -]?\d){2,}"
    r"|आपात|हेल्पलाइन|एम्बुलेंस|आत्महत्या",
    re.I,
)
_APPROVAL = re.compile(
    r"\bapprov\w*|\bawaiting\b|\bqueued\b|\bwaiting (?:for|on) (?:you|a yes)\b|\bsay (?:yes|no)\b|\bone tap\b|\bconfirm\b"
    r"|\bman[jz]oo?ri\b|मं(?:ज़|ज|ज़)ूरी",
    re.I,
)
_HOURS = {
    w: i
    for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), start=1)
}
_H = rf"(\d{{1,2}}|{'|'.join(_HOURS)})"
_AT = r"(?:(?<![\w.:])|(?<=\dT))"  # the start of a time, also inside 2026-12-26T18:00
_CLOCK = re.compile(
    rf"{_AT}{_H}(?:[:.](\d{{2}}))?\s?([ap])\.?m\b\.?"
    rf"|{_AT}(\d{{1,2}}):(\d{{2}})(?!\d)"
    rf"|\bat {_H}(?:\.(\d{{2}}))?\b(?![:.]\d|\s?[ap]\.?m\b)",
    re.I,
)
# a time with a zone in the background may be shown in local time: then clock times cannot be compared
_ZONED = re.compile(r"\dT\d{2}:\d{2}(?::\d{2})?(?:\.\d{1,9})?(?:Z|[+-]\d{2}:?\d{2})")
_WORKED_OUT = re.compile(r"\b(?:half|quarter) (?:past|to) \w+|\b\w{1,10} (?:hours?|minutes?|mins?)\b", re.I)
_COUNT = re.compile(
    rf"\b(\d{{1,3}}|{'|'.join(_HOURS)})\b(?!\s?[ap]\.?m\b)(?= (?:[\w'-]{{1,20}} ){{0,3}}({_THING})\b)", re.I
)
_CARD = re.compile(r"\(action_id ")
_LISTED = (re.compile(r'"title"\s*:'), re.compile(r"^[^\S\n]*(?:[-*•]|\d{1,2}[.)])\s", re.M))
_QUOTED = re.compile(r'["“]([^"“”\n]{2,80})["”]')
_NAMES = re.compile(r"\b[A-Z][A-Za-z0-9]+(?: [A-Z][A-Za-z0-9]+)*")
_DATA_TAG = re.compile(r"</?data\b[^>\n]{0,200}>")
_WORD = re.compile(r"[a-z0-9]+")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DAY_COUNT = re.compile(r"\b\w{1,10} (?:days?|weeks?|months?)\b", re.I)
_PAST_DUE = re.compile(r"\b(?:overdue|past due|slipped|missed|(?:was|were) due|days? late)\b", re.I)
_LATE_WORDS = re.compile(r"\b(?:overdue|past due|late|slipped|missed|yesterday|today)\b", re.I)
_NEAR = 160  # characters each side of a title that count as its own record
_COMMON = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august "
    "september october november december am pm ist planner momentum business hub vitalis focus shield life log jarvis "
    "memory notes project wellbeing dr mr mrs ms i you your the ok there everyone all sir boss friend".split()
)


_NOW_LINES = re.compile(r"\A\s*Current date and time:[^\n]*\n[^\n]*(?:\n|\Z)")  # prompt.system_prompt


def evidence(messages: Iterable[dict[str, object]]) -> str:
    """What the model was given that can support a fact. The fixed system prompt cannot (its examples hold names and
    numbers), nor can the clock and calendar right after it, so a system message counts only from there on; data tags hold
    random ids and are removed."""
    out = []
    for m in messages:
        text = str(m.get("content") or "")
        if m.get("role") == "system" and SYSTEM_RULE in text:
            text = _NOW_LINES.sub("", text.split(SYSTEM_RULE, 1)[1])
        out.append(_DATA_TAG.sub(" ", text))
    return "\n".join(out)


def _names(sentence: str) -> list[list[str]]:
    """Runs of capitalised words, without the first word of a clause (capitalised for grammar) and everyday ones."""
    out = []
    for m in _NAMES.finditer(sentence):
        words = m.group(0).split()
        before = sentence[: m.start()].rstrip()
        if (not before or before[-1] in ".!?:;—") and not words[0].isupper():
            words = words[1:]
        words = [w.lower() for w in words if w.lower() not in _COMMON]
        if words:
            out.append(words)
    return out


def _safety_text(text: str) -> bool:
    return (
        _SAFETY.search(text) is not None
        or crisis._REPLY_HELPLINE.search(text) is not None
        or crisis.reply_reads_as_crisis(text)
    )


def protected(text: str) -> bool:
    """Crisis, emergency or approval wording: such a reply is never changed here (other guards judge a false claim)."""
    return _APPROVAL.search(text) is not None or _safety_text(text)


# ---- the time now. "good morning" at 17:33 was answered "It's 8:31 AM Sunday" although the prompt held the right time.
_DAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_DATE = (
    rf"{_DAYS}|the \d{{1,2}}(?:st|nd|rd|th)|\d{{1,2}}(?:st|nd|rd|th)? (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{{0,6}}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6} \d{1,2}(?:st|nd|rd|th)?"
)
_NOW_SAID = re.compile(
    r"(?P<lead>(?:\A|(?<=[.!?\n]))\W{0,3}(?:(?:right now|currently|and|so|well),? )?"
    r"(?:it(?:'s|’s| is)|the (?:current )?time is|the time now is)"
    r"(?P<how>(?: (?:now|right now|currently|already|just|only|about|around|almost|nearly|exactly)){0,2}) )"
    r"(?P<clock>\d{1,2}[:.]\d{2}(?:\s?[ap](?:\.m\.|m\b))?|\d{1,2}\s?[ap](?:\.m\.|m\b))"
    r"(?: in the (?:morning|afternoon|evening)| at night)?"
    rf"(?=\s*(?:\Z|[,.!?;—–-]|\n)|\s+(?:and|so|but|now|right now|here|ist|today|already|on (?:{_DATE})|{_DATE})\b)",
    re.I,
)
_DAY_AFTER = re.compile(rf"[\s,]{{0,4}}(?:on )?({_DATE})\b", re.I)
_ROUGHLY = re.compile(r"about|around|almost|nearly", re.I)
_ASKS_WHEN = re.compile(
    r"\b(?:when|what time|which time|what hour|how (?:late|early|soon)|kab|kitne baje)\b", re.I
)


def _today_named(day: str, now: datetime) -> bool:
    """`day` ("Sunday", "the 27th") can mean today."""
    low, number = day.lower(), re.search(r"\d{1,2}", day)
    if number is None:
        return low == f"{now:%A}".lower()
    month = re.search(r"\b(?!the\b)[a-z]{3,}", re.sub(r"\d{1,2}(?:st|nd|rd|th)?", " ", low))
    return int(number.group()) == now.day and (month is None or month.group().startswith(f"{now:%b}".lower()))


def right_clock(text: str, now: datetime) -> tuple[str, int]:
    """(`text` with every wrong statement of the time now put right, how many). Only a sentence that opens with the time
    ("It's 8:31 AM Sunday"): a time in another place, on another day or of an event is left alone."""
    here, fixed = now.hour * 60 + now.minute, 0

    def right(m: re.Match[str]) -> str:
        nonlocal fixed
        clock, rest = _CLOCK.search(re.sub(r"(?<=\d)\.(?=\d)", ":", m.group("clock"))), text[m.end() :]
        day = _DAY_AFTER.match(rest)
        if clock is None or (day is not None and not _today_named(day.group(1), now)):
            return m.group(0)
        slack = 20 if _ROUGHLY.search(m.group("how")) else 5
        said = _minutes(clock)
        if not said or any(min((t - here) % 1440, (here - t) % 1440) <= slack for t in said):
            return m.group(0)
        fixed += 1
        stop = "." if m.group("clock").endswith(".") and not rest.strip() else ""
        return f"{m.group('lead')}{now.strftime('%I:%M %p').lstrip('0')}{stop}"

    return _NOW_SAID.sub(right, text), fixed


def _clock_wrong(text: str, known: str, said: str, now: datetime | None) -> tuple[str, int]:
    """`right_clock`, unless the time may be an answer about something else: the user asked when, or a record has it."""
    if now is None or _ASKS_WHEN.search(said[:2000]) or _WRITING.search(said[:200]) or _safety_text(text):
        return text, 0
    out, n = right_clock(text, now)
    if n and _without_known_times(text, known) != text:
        return text, 0
    return out, n


def _minutes(m: re.Match[str]) -> set[int]:
    """The minutes of the day a time can mean: one with am/pm, both halves of the day without."""
    raw = (m.group(1) or m.group(4) or m.group(6)).lower()
    hour = _HOURS.get(raw) or int(raw)
    minute = int(m.group(2) or m.group(5) or m.group(7) or 0)
    if hour > 23 or minute > 59:
        return set()
    if m.group(3) and hour <= 12:
        return {(hour % 12 + (12 if m.group(3).lower() == "p" else 0)) * 60 + minute}
    if hour > 12:
        return {hour * 60 + minute}
    return {hour % 12 * 60 + minute, (hour % 12 + 12) * 60 + minute}


def _without_known_times(s: str, source: str) -> str:
    """`s` without the clock times `source` holds, so 6 pm matches 18:00; any other time stays and is compared."""
    times: set[int] = set()
    for m in _CLOCK.finditer(source):
        times |= _minutes(m)
    if not times:
        return s
    zoned = _ZONED.search(source) is not None
    s = _WORKED_OUT.sub(" ", s)
    return _CLOCK.sub(lambda m: " " if zoned or _minutes(m) & times else m.group(0), s)


def _without_listed_counts(s: str, source: str) -> str:
    """`s` without the counts of things ("2 reminders") that `source` lists at least that many of."""
    low = source.lower()

    def drop(m: re.Match[str]) -> str:
        raw, thing = m.group(1).lower(), m.group(2).lower().rstrip("s")
        listed = len(_CARD.findall(source))
        if thing in low:
            listed = max(listed, *(len(p.findall(source)) for p in _LISTED))
            for row in re.findall(rf"\b{re.escape(thing)}s?\b[^:\n]{{0,30}}:([^\n]{{1,300}})", low):
                listed = max(listed, len([x for x in re.split(r"[,;]| and ", row) if x.strip()]))
        return " " if (_HOURS.get(raw) or int(raw)) <= listed else m.group(0)

    return _COUNT.sub(drop, s)


def _wrongly_late(s: str, known: str, said: str, today: date) -> bool:
    """The sentence calls a quoted record late, and every place that holds its title gives a later day or no day at all.
    A reminder for tomorrow, seen only in an earlier reply, was called overdue ("Meet the intern", PLN-09)."""
    if _PAST_DUE.search(s) is None:
        return False
    for q in _QUOTED.findall(s):
        title = q.lower().strip(" .,")
        near = [
            low[max(0, m.start() - _NEAR) : m.end() + _NEAR]
            for low in (known.lower(), said.lower())
            for m in re.finditer(re.escape(title), low)
        ][:20]
        if near and not any(_LATE_WORDS.search(n) or _has_past_date(n, today) for n in near):
            return True
    return False


def _has_past_date(text: str, today: date) -> bool:
    return any(d <= today.isoformat() for d in _ISO_DATE.findall(text))


def _unsupported(sentence: str, known: str, said: str, looked_up: bool, today: date | None = None) -> bool:
    s = sentence.strip()
    if not s or s.endswith("?") or _NOT_FACT.search(s) is not None:
        return False
    if today is not None and _wrongly_late(s, known, said, today):
        return True
    if not looked_up and _APP_DOWN.search(s) is not None and _APP_DOWN.search(f"{known}\n{said}") is None:
        return True
    if _CLAIM.search(s) is None or health_gate.health_flavoured(s):
        return False
    low = known.lower()
    words = set(_WORD.findall(low))
    if any(" ".join(q.lower().split()).rstrip(".,") not in " ".join(low.split()) for q in _QUOTED.findall(s)):
        return True
    # a name may be written in another script in the source (रवि / Ravi): then it cannot be compared
    if not re.search(r"[\u0900-\u097f]", known) and any(
        not any(w in words for w in run) for run in _names(_QUOTED.sub(" ", s))
    ):
        return True
    if looked_up:
        return False
    if _ISO_DATE.search(known):  # "12 days" may be worked out from a date in the background
        s = _DAY_COUNT.sub(" ", s)
    s = _without_listed_counts(_without_known_times(s, f"{known}\n{said}"), known)
    return bool(stated_numbers(s) - stated_numbers(known) - grounded_numbers([said]))


def _greets_a_stranger(text: str, known: str) -> re.Match[str] | None:
    m = _GREETING.match(text)
    if m is None or m.group(2).lower() in _COMMON or re.search(r"[\u0900-\u097f]", known):
        return None
    return None if m.group(2).lower() in set(_WORD.findall(known.lower())) else m


def suspect(piece: str, known: str, said: str, now: datetime | None = None) -> bool:
    """For the sentence stream, before any lookup: this piece must wait for the check of the whole reply."""
    if _clock_wrong(piece[:MAX_CHARS], known, said, now)[1]:
        return True
    if _WRITING.search(said[:200]) or protected(piece):
        return False
    piece = piece[:MAX_CHARS]
    return _unsupported(piece, known, said, False) or _greets_a_stranger(piece.lstrip(), known) is not None


def clean(
    text: str, known: str, said: str, *, looked_up: bool, context: str = "", today: date | None = None,
    now: datetime | None = None,
) -> tuple[str, int]:  # fmt: skip
    """(`text` without what `known` does not support, how many places changed). Unchanged text comes back as it was;
    when nothing is left the text is empty and the caller decides what to say. `context` is what the turn already showed:
    protected wording there protects this text too. With `today`, a record called late must have a past day. With `now`,
    a wrong time of day said as the time now is put right (`right_clock`)."""
    if _WRITING.search(said[:200]):
        return text, 0
    head, tail = text[:MAX_CHARS], text[MAX_CHARS:]
    changed = 0
    if not _safety_text(context):
        head, changed = _clock_wrong(head, known, said, now)
        text = head + tail
    if protected(f"{context}\n{text}"):
        return text, changed
    if (m := _greets_a_stranger(head, known)) is not None:
        head, changed = m.group(1) + head[m.end() :], changed + 1
    kept: list[str] = []
    dropped = False  # the sentence just before was removed
    for s in _SPLIT.split(head):
        if s.strip() and (
            _unsupported(s, known, said, looked_up, today)
            or (dropped and _FOLLOWER.match(s.strip()) is not None)
        ):
            changed, dropped = changed + 1, True
            continue
        dropped = dropped and not s.strip()
        kept.append(s)
    if not changed:
        return text, 0
    out = "".join(kept) + tail
    return (out if out.strip() else ""), changed
