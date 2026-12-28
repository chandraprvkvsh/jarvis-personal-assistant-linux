"""The closed vocabulary of repeating reminders  and what it means in words and on the calendar.

    daily | weekdays | weekly:MO[,TU...] | monthly:<1-31> | monthly:-1 (the last day of the month)

The Planner owns the rule itself (planner: services/repeating.py); this module only validates the value the assistant
sends, says it in plain words for the approval, and finds the first time it fires. Pure functions, no I/O.
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta

DAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
DAY_WORDS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PATTERN = r"^(?:daily|weekdays|weekly:(?:MO|TU|WE|TH|FR|SA|SU)(?:,(?:MO|TU|WE|TH|FR|SA|SU)){0,6}|monthly:(?:-1|[1-9]|[12]\d|3[01]))$"
_RX = re.compile(PATTERN)
DESCRIPTION = (
    "only for a reminder that repeats ('every Monday', 'daily'): daily | weekdays | weekly:MO,TH (two-letter days) | "
    "monthly:5 (day of the month, -1 = last day). `when` is then the FIRST time it fires. Leave out for a one-off."
)
MAX_SEARCH_DAYS = 800  # monthly:31 skips short months; two years always holds one


def valid(repeat: str) -> bool:
    return bool(_RX.match(repeat)) and (
        not repeat.startswith("weekly:") or len(set(repeat[7:].split(","))) == len(repeat[7:].split(","))
    )


def _ordinal(n: int) -> str:
    tail = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{tail}"


def words(repeat: str) -> str:
    """'weekly:MO,TH' -> 'every Monday and Thursday'. ValueError outside the vocabulary."""
    if not valid(repeat):
        raise ValueError("unknown repeat")
    if repeat == "daily":
        return "every day"
    if repeat == "weekdays":
        return "every weekday"
    kind, _, rest = repeat.partition(":")
    if kind == "weekly":
        codes = rest.split(",")
        names = [DAY_WORDS[i] for i, d in enumerate(DAYS) if d in codes]
        return "every " + (", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0])
    day = int(rest)
    return "on the last day of every month" if day == -1 else f"on the {_ordinal(day)} of every month"


def _on(repeat: str, d: datetime) -> bool:
    if repeat == "daily":
        return True
    if repeat == "weekdays":
        return d.weekday() < 5
    kind, _, rest = repeat.partition(":")
    if kind == "weekly":
        return DAYS[d.weekday()] in rest.split(",")
    day = int(rest)
    last = calendar.monthrange(d.year, d.month)[1]
    return d.day == (last if day == -1 else day)


def first_occurrence(repeat: str, clock: str, now: datetime) -> datetime:
    """The first moment strictly after `now` that the repeat fires at `clock` ("HH:MM"), in `now`'s zone."""
    if not valid(repeat):
        raise ValueError("unknown repeat")
    h, mi = (int(x) for x in clock.split(":"))
    day = now.replace(hour=h, minute=mi, second=0, microsecond=0)
    for _ in range(MAX_SEARCH_DAYS):
        if day > now and _on(repeat, day):
            return day
        day = day + timedelta(days=1)
    raise ValueError("no occurrence found")


def clock_words(clock: str) -> str:
    """'09:00' -> '9:00 am'."""
    return datetime.strptime(clock, "%H:%M").strftime("%I:%M %p").lstrip("0").lower()
