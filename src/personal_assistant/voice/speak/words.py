"""Numbers to English words, Indian grouping (lakh, crore) from one lakh up."""

from __future__ import annotations

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD_IRREGULAR = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip
MONTHS = ("January February March April May June July August September October November December").split()
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MAX_CARDINAL = 10**13


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return _TENS[t] + (f"-{_ONES[o]}" if o else "")


def _below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = []
    if h:
        parts.append(f"{_ONES[h]} hundred")
    if r:
        parts.append(_below_100(r))
    return " ".join(parts)


def cardinal(n: int) -> str:
    """12 -> 'twelve', 250000 -> 'two lakh fifty thousand'. Beyond 10**13, digit by digit."""
    if n < 0:
        return "minus " + cardinal(-n)
    if n >= MAX_CARDINAL:
        return digits(str(n))
    if n < 1000:
        return _below_1000(n) if n else "zero"
    parts: list[str] = []
    crore, n = divmod(n, 10**7)
    lakh, n = divmod(n, 10**5)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(f"{cardinal(crore)} crore")
    if lakh:
        parts.append(f"{_below_100(lakh)} lakh")
    if thousand:
        parts.append(f"{_below_100(thousand)} thousand")
    if n:
        parts.append(_below_1000(n))
    return " ".join(parts)


def digits(s: str) -> str:
    return " ".join(_ONES[int(c)] for c in s if "0" <= c <= "9")


def ordinal(n: int) -> str:
    """1 -> 'first', 12 -> 'twelfth', 21 -> 'twenty-first'."""
    words = cardinal(n)
    if n == 0:
        return "zeroth"
    head, sep, last = words.rpartition(" ")
    pre, dash, tail = last.rpartition("-")
    if tail in _ORD_IRREGULAR:
        tail = _ORD_IRREGULAR[tail]
    elif tail.endswith("y"):
        tail = tail[:-1] + "ieth"
    elif tail in ("hundred", "thousand", "lakh", "crore"):
        tail += "th"
    else:
        tail += "th"
    return head + sep + pre + dash + tail


def year(y: int) -> str:
    """2026 -> 'twenty twenty-six', 2007 -> 'two thousand seven', 1999 -> 'nineteen ninety-nine'."""
    if 2000 <= y <= 2009:
        return "two thousand" + (f" {_ONES[y - 2000]}" if y > 2000 else "")
    if 1100 <= y <= 2099 and y % 100:
        return f"{_below_100(y // 100)} {_below_100(y % 100)}"
    return cardinal(y)


def decimal(int_part: str, frac: str) -> str:
    return f"{cardinal(int(int_part or '0'))} point {digits(frac)}"
