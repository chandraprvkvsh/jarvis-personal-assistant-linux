"""Unit conversions, the time in another city and dates counted from today, computed by code.

Catalogue MTH-09, MTH-11, MTH-14: the model withheld "ml in 2 cups", could not give San Francisco's time and refused a
date 45 days ahead. Every pattern is matched against the WHOLE message, so a longer request ("... and add a task") is
never cut short; anything not recognised returns None and keeps its old path. Nothing here leaves the machine.
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta
from functools import cache
from zoneinfo import ZoneInfo, available_timezones

MAX_CHARS = 120

# name -> (dimension, size in the dimension's base unit, label, spellings)
_UNITS: tuple[tuple[str, float, str, str], ...] = (
    ("volume", 1.0, "ml", "ml|millilitres?|milliliters?"),
    ("volume", 1000.0, "litres", "l|litres?|liters?"),
    ("volume", 236.5882365, "US cups", "cups?"),
    ("volume", 14.78676478, "tablespoons", "tbsp|tablespoons?"),
    ("volume", 4.928921594, "teaspoons", "tsp|teaspoons?"),
    ("volume", 29.5735295625, "US fluid ounces", "fl oz|fluid ounces?"),
    ("volume", 473.176473, "US pints", "pints?"),
    ("volume", 3785.411784, "US gallons", "gallons?"),
    ("length", 0.001, "mm", "mm|millimet(?:re|er)s?"),
    ("length", 0.01, "cm", "cm|centimet(?:re|er)s?"),
    ("length", 1.0, "metres", "m|met(?:re|er)s?"),
    ("length", 1000.0, "km", "km|kms|kilomet(?:re|er)s?"),
    ("length", 0.0254, "inches", "inch|inches"),
    ("length", 0.3048, "feet", "ft|foot|feet"),
    ("length", 0.9144, "yards", "yards?"),
    ("length", 1609.344, "miles", "miles?"),
    ("mass", 1.0, "grams", "g|grams?|gms?"),
    ("mass", 1000.0, "kg", "kg|kgs|kilos?|kilograms?"),
    ("mass", 28.349523125, "ounces", "oz|ounces?"),
    ("mass", 453.59237, "pounds", "lb|lbs|pounds?"),
    ("temp", 0.0, "°C", "c|celsius|centigrade|degrees? c(?:elsius)?"),
    ("temp", 0.0, "°F", "f|fahrenheit|degrees? f(?:ahrenheit)?"),
)
_UNIT_RX = tuple((re.compile(rf"(?:{u[3]})"), u) for u in _UNITS)
_U = r"(?:[a-z]+(?: [a-z]+)?)"
_N = r"(?P<n>-?\d{1,9}(?:\.\d{1,6})?|half an?|an?|one|two|three|four|five|six|seven|eight|nine|ten)"
_WORDS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten".split(), 1)}
_LEAD = r"(?:(?:can you |please )?(?:convert |what is |what's |whats )?)"
_HOW_MANY = re.compile(rf"how (?:many|much) (?P<to>{_U}) (?:(?:are|is) )?(?:there )?in {_N} ?(?P<frm>{_U})")
_TO = re.compile(rf"^{_LEAD}{_N} ?(?P<frm>{_U}) (?:to|in|into) (?P<to>{_U})")


def _number(word: str) -> float:
    if word.startswith("half"):
        return 0.5
    return 1.0 if word in ("a", "an") else float(_WORDS.get(word, word))


def _unit(word: str) -> tuple[str, float, str, str] | None:
    return next((u for rx, u in _UNIT_RX if rx.fullmatch(word)), None)


def _fmt(x: float) -> str:
    s = f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}" if 0 < abs(x) < 1 else f"{x:,.2f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _convert(t: str) -> str | None:
    m = _HOW_MANY.fullmatch(t) or _TO.fullmatch(t)
    if m is None:
        return None
    frm, to = _unit(m.group("frm")), _unit(m.group("to"))
    if frm is None or to is None or frm[0] != to[0] or frm[2] == to[2]:
        return None
    n = _number(m.group("n"))
    if frm[0] == "temp":
        out = round(n * 9 / 5 + 32 if frm[2] == "°C" else (n - 32) * 5 / 9, 1)
    else:
        out = n * frm[1] / to[1]
    line = f"{_fmt(n)} {frm[2]} is about {_fmt(out)} {to[2]}."
    if frm[2] == "US cups" and to[2] == "ml":
        line += f" With 250 ml metric cups it is {_fmt(n * 250)} ml."
    return line


# ------------------------------------------------------------------------------------------------ time elsewhere
_CITIES = {
    "san francisco": "America/Los_Angeles",
    "sf": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "california": "America/Los_Angeles",
    "boston": "America/New_York",
    "washington": "America/New_York",
    "nyc": "America/New_York",
    "austin": "America/Chicago",
    "india": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "beijing": "Asia/Shanghai",
    "uk": "Europe/London",
    "japan": "Asia/Tokyo",
}
_TIME_IN = re.compile(
    r"(?:(?:what time is it|what(?: is|'s|s)? the (?:current )?time|(?:current )?time) (?:now )?in )"
    r"(?P<place>[a-z][a-z .'-]{1,40}?)(?: (?:right )?now)?"
)


@cache
def _zones() -> dict[str, str]:
    """City name -> zone, from the zone database itself ("america/new_york" -> "new york")."""
    named = {z.rsplit("/", 1)[-1].replace("_", " ").lower(): z for z in available_timezones() if "/" in z}
    return {**named, **_CITIES}


def _time_in(t: str, now: datetime) -> str | None:
    m = _TIME_IN.fullmatch(t)
    zone = _zones().get(m.group("place")) if m else None
    if m is None or zone is None:
        return None
    there = now.astimezone(ZoneInfo(zone))
    here_off, there_off = now.utcoffset(), there.utcoffset()
    diff = int(((there_off or timedelta()) - (here_off or timedelta())).total_seconds() // 60)
    hours, mins = divmod(abs(diff), 60)
    gap = " ".join(p for p in (f"{hours} h" if hours else "", f"{mins} min" if mins else "") if p)
    rel = f"{gap} {'ahead of' if diff > 0 else 'behind'} you" if diff else "the same as yours"
    place = m.group("place")
    name = place.upper() if len(place) <= 2 else place.title()
    return f"It is {there.strftime('%I:%M %p').lstrip('0')} on {there:%A} {there.day} {there:%B} in {name} ({rel})."


# ------------------------------------------------------------------------------------------------ dates from today
_ASK = r"(?:(?:what(?: is|'s|s)? the date|what date|what day|which date|which day|date)(?: is it| will it be| was it| is)? )"
_SPAN = r"(?P<n>\d{1,5}) (?P<unit>day|week|month|year)s?"
_DATE_RX = (
    re.compile(rf"{_ASK}{_SPAN} (?P<dir>from (?:today|now)|after today|later|ago|before today)"),
    re.compile(
        rf"(?:what(?: is|'s|s)? the date|what date|what day|which date|date)(?: is it| will it be)? in {_SPAN}"
    ),
)


def _shift(now: datetime, n: int, unit: str) -> datetime:
    if unit in ("day", "week"):
        return now + timedelta(days=n * (7 if unit == "week" else 1))
    months = now.year * 12 + now.month - 1 + n * (12 if unit == "year" else 1)
    year, month = divmod(months, 12)
    return now.replace(year=year, month=month + 1, day=min(now.day, calendar.monthrange(year, month + 1)[1]))


def _date_from(t: str, now: datetime) -> str | None:
    m = _DATE_RX[0].fullmatch(t) or _DATE_RX[1].fullmatch(t)
    if m is None:
        return None
    n, unit = int(m.group("n")), m.group("unit")
    way = m.groupdict().get("dir") or "from today"
    back = way in ("ago", "before today")
    try:
        d = _shift(now, -n if back else n, unit)
    except (ValueError, OverflowError):
        return None
    span = f"{n} {unit}{'' if n == 1 else 's'} {'ago' if back else 'from today'}"
    return f"{d:%A} {d.day} {d:%B %Y} ({span})."


# "18 percent GST on 2.4 lakh rupees": searched on the web, nothing found
_SCALE = {
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "k": 1e3,
    "thousand": 1e3,
    "million": 1e6,
}
_ADDED, _TAKEN = ("gst", "tax", "vat", "tip", "service charge", "interest"), ("discount", "tds")
_AMOUNT = (
    r"(?P<rs>₹|rs\.? ?|inr )?(?P<amount>\d{1,12}(?:,\d{2,3}){0,5}(?:\.\d{1,4})?) ?(?P<scale>lakhs?|lac|crores?|k|thousand|million)?"
    r"(?P<rupees> (?:rupees|rs|inr))?"
)
_PERCENT = re.compile(
    r"(?:(?:what is|what's|whats|how much is|calculate) )?(?:an? |the )?(?P<pc>\d{1,3}(?:\.\d{1,3})?) ?(?:%|percent|per cent)"
    rf"(?: (?P<what>{'|'.join(_ADDED + _TAKEN)}))? (?:of|on) {_AMOUNT}"
)


def indian(x: float) -> str:
    """12345678.5 -> "1,23,45,678.50"; whole amounts without decimals."""
    whole, cents = divmod(round(x * 100), 100)
    s = str(whole)
    head, tail = s[:-3], s[-3:]
    groups = []
    while head:
        groups.append(head[-2:])
        head = head[:-2]
    return ",".join([*reversed(groups), tail]) + (f".{cents:02d}" if cents else "")


def _percent(t: str) -> str | None:
    m = _PERCENT.fullmatch(t)
    if m is None:
        return None
    pc, what = float(m.group("pc")), m.group("what")
    base = float(m.group("amount").replace(",", "")) * _SCALE.get(m.group("scale") or "", 1.0)
    part, sign = base * pc / 100, "₹" if m.group("rs") or m.group("rupees") else ""
    shown = f"{_fmt_pc(pc)}% {(what.upper() if what in ('gst', 'vat', 'tds') else what) + ' on' if what else 'of'}"
    out = f"{shown} {sign}{indian(base)} is {sign}{indian(part)}"
    if what in _ADDED:
        return f"{out}, so {sign}{indian(base + part)} in all."
    return f"{out}, so {sign}{indian(base - part)} to pay." if what in _TAKEN else f"{out}."


def _fmt_pc(x: float) -> str:
    return f"{x:g}"


def reply(text: str, now: datetime) -> str | None:
    """The answer to a whole message that is a conversion, a time elsewhere or a date from today; else None."""
    if len(text) > MAX_CHARS:
        return None
    t = " ".join(text.lower().replace("’", "'").split()).rstrip("?.! ")
    return _percent(t) or _convert(t) or _time_in(t, now) or _date_from(t, now)
