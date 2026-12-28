"""Ages are worked out from the clock, never by the model.

Seen live: a web answer said "born on July 12, 1972, making him 53 years old" (54). When a reply names
exactly one full birth date (or the search results it was read from do) and states an age that is off by a few years,
the age is replaced by the one the date gives today. Anything less certain is left alone: a year with no day, two birth
dates, someone who has died, a number that is not an age.

Pure and linear: bounded patterns on at most MAX_CHARS characters.
"""

from __future__ import annotations

import re
from datetime import date

__all__ = ["age_on", "asks_age", "birth_dates", "fix"]

MAX_CHARS = 8000
MAX_SLIP = 3  # a wrong age further off than this is probably not about the same person: left alone
_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        ("jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july", "aug august",
         "sep sept september", "oct october", "nov november", "dec december")
    )
    for m in names.split()
}  # fmt: skip
_MONTH = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DATE = (
    rf"(?:(?P<m1>{_MONTH}) (?P<d1>\d{{1,2}})(?:st|nd|rd|th)?,? (?P<y1>\d{{4}})"
    rf"|(?P<d2>\d{{1,2}})(?:st|nd|rd|th)? (?P<m2>{_MONTH}),? (?P<y2>\d{{4}})"
    r"|(?P<y3>\d{4})-(?P<m3>\d{2})-(?P<d3>\d{2}))"
)
_ANY_DATE = re.compile(_DATE.replace("?P<", "?P<x"), re.I)
_BORN = re.compile(
    rf"\b(?:born|b\.|date of birth|birth ?date|dob)(?: is| was)?[ :]{{0,2}}(?:on )?{_DATE}", re.I
)
_DEAD = re.compile(
    r"\b(?:died|dies|death|passed away|deceased|was killed|assassinated)\b|\d{4}\s?[–-]\s?\d{4}", re.I
)
_AGE = re.compile(
    r"\b(?P<n1>\d{1,3})(?=[ -]years?[ -]old\b)"
    r"|\b(?:aged|age of|age is|is aged|making (?:him|her|them)|makes (?:him|her|them)|(?:he|she|they) (?:is|are) now|"
    r"(?:he|she) is|turned|turns) (?P<n2>\d{1,3})\b(?! (?:years? (?!old)|months?|days?|%|percent|kg|cm|km|crore|lakh|million|billion))",
    re.I,
)
_ASKS = re.compile(
    r"\bhow old\b|\bage\b|\baged\b|\bumar\b|\bumr\b|\bkitne saal\b|\bborn\b|\bbirthday\b|\bdate of birth\b",
    re.I,
)


def asks_age(text: str) -> bool:
    return bool(_ASKS.search(text[:600]))


def birth_dates(text: str) -> list[date]:
    """The distinct full birth dates named in the text, in order."""
    out: list[date] = []
    for m in _BORN.finditer(text[:MAX_CHARS]):
        g = m.groupdict()
        try:
            if g["y1"]:
                d = date(int(g["y1"]), _MONTHS[g["m1"].lower().rstrip(".")], int(g["d1"]))
            elif g["y2"]:
                d = date(int(g["y2"]), _MONTHS[g["m2"].lower().rstrip(".")], int(g["d2"]))
            else:
                d = date(int(g["y3"]), int(g["m3"]), int(g["d3"]))
        except (ValueError, KeyError):
            continue
        if d not in out:
            out.append(d)
    return out


def age_on(born: date, today: date) -> int:
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def fix(reply: str, today: date, context: str = "") -> tuple[str, bool]:
    """(reply with a wrong age corrected, was anything changed). `context`: the text the reply was read from, used
    only when the reply itself names no birth date."""
    if len(reply) > MAX_CHARS or _DEAD.search(reply):
        return reply, False
    own = birth_dates(reply)
    if own and len({m.group(0).lower() for m in _ANY_DATE.finditer(reply)}) > 1:
        return reply, False  # another full date is in play (a second person, an event): nothing is certain
    dates = own or (birth_dates(context) if context and not _DEAD.search(context[:MAX_CHARS]) else [])
    if len(dates) != 1 or dates[0] > today:
        return reply, False
    claims = list(_AGE.finditer(reply))
    said = {int(m.group("n1") or m.group("n2")) for m in claims}
    if (
        len(said) != 1
    ):  # one person, one age (said once or repeated): with two different numbers nothing is certain
        return reply, False
    if own:  # the age must sit with the date it belongs to ("born ... Her son is 12" is someone else's age)
        b = _BORN.search(reply)
        if b is None or _sentence_between(reply, b.end(), claims[0].start()):
            return reply, False
    was, real = said.pop(), age_on(dates[0], today)
    if was == real or not 0 < real < 125 or abs(was - real) > MAX_SLIP:
        return reply, False
    out, at = [], 0
    for m in claims:
        grp = "n1" if m.group("n1") else "n2"
        out += [reply[at : m.start(grp)], str(real)]
        at = m.end(grp)
    return "".join(out) + reply[at:], True


_SENT_END = re.compile(r"[.!?]\s+[A-Z]")


def _sentence_between(text: str, a: int, b: int) -> bool:
    lo, hi = min(a, b), max(a, b)
    return bool(_SENT_END.search(text[lo:hi]))
