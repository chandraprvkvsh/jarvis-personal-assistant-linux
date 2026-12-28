"""Where a sentence ends: one rule for the spoken cap, the approval read-back and the answer checks.

A "." followed by whitespace ends a sentence unless the word before it is an abbreviation, an initial or a list number:
"Aug. 23", "Dr. Rao", "e.g. Python", "the U.S. market", "No. 5", "Rs. 500", "J. K. Rowling", "1. Buy milk". Decimals,
versions, URLs and Indian number formats ("3.14", "26.15.1", "rbi.org.in", "Rs.2,500", "12,34,567.50") have no space
after the dot and were never boundaries. Some abbreviations also end sentences ("at 5 p.m. I will call", "etc. Then"):
the word after decides. Pure functions, no imports from the rest of the package, linear in the text.
"""

from __future__ import annotations

import re

__all__ = ["SPLITTER", "Splitter", "not_an_end", "split_sentences"]

_MAX_TOKEN = 24  # longer "words" are not abbreviations (and the look-back stays bounded)
_OPENERS = "\"'(*_[`“‘"
_CLOSERS = "\"')]}”’,;:*_`"

# kinds
_TITLE, _ETC, _TIME, _DIGIT, _ABBR, _INITIAL = range(6)

# a title is followed by a name: never an end
_TITLES = frozenset("dr mr mrs ms mx prof smt shri sri kum messrs".split())
_TITLES_CAP = frozenset("Er Adv Hon Rev Fr Gen Col Lt Capt Maj Sgt Cmdr".split())  # words too in lower case
# an abbreviation only before a number ("No. 5", "fig. 3", "pp. 12"); otherwise the word it looks like ("I said no.")
_DIGIT_ONLY = frozenset(
    "no nos fig figs vol vols pp pg p ch sec art ref eq para cl nr max min ext tel ph mob sl".split()
)
_ABBREVS = frozenset(
    "e.g i.e eg ie vs viz cf approx est ca incl excl inc ltd pvt co corp bros jr sr st mt dept govt univ ph.d rs inr "
    "usd hrs mins yrs".split()
)
_MONTHS_DAYS = frozenset(
    "Jan Feb Mar Apr Jun Jul Aug Sep Sept Oct Nov Dec Mon Tue Tues Wed Thu Thur Thurs Fri Sat Sun".split()
)
_ACRONYM = re.compile(
    r"(?:[A-Za-z]\.)+[A-Za-z]{1,4}"
)  # U.S, a.m, B.Tech (the last dot is the one being judged)
# after "5 p.m." a capitalised word starts a new sentence unless it belongs to the time
_AFTER_TIME = frozenset(
    "ist utc gmt est edt pst pdt cet bst monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu "
    "thur thurs fri sat sun january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
# after any other abbreviation a capitalised word starts a new sentence only when it is one of these
_STARTERS = frozenset(
    "the this that these those he she it they we you i there here but and so then however also if when while after "
    "before once since because although though in on at for from with by as to a an my your his her its our their "
    "what who how why where which please yes no not next now today tomorrow yesterday later meanwhile finally first "
    "second third lastly overall still thanks thank ok okay sure let do does did is are was were will would can could "
    "should have has had according another each every all some most many both either neither one two three want note "
    "remember keep try use add call say check sources source searched pay plan".split()
)
_WORD = re.compile(r"[A-Za-z]+")


def _kind(stem: str) -> int | None:
    low = stem.lower()
    if low in _TITLES or stem in _TITLES_CAP:
        return _TITLE
    if low == "etc":
        return _ETC
    if low in ("a.m", "p.m"):
        return _TIME
    if len(stem) == 1 and stem.isalpha() and stem.isupper():
        return _INITIAL
    if low in _DIGIT_ONLY:
        return _DIGIT
    if low in _ABBREVS or stem in _MONTHS_DAYS or _ACRONYM.fullmatch(stem):
        return _ABBR
    return None


def _line_start(text: str, j: int) -> bool:
    k = j
    while k > 0 and j - k < 8 and text[k - 1] in " \t":
        k -= 1
    return k == 0 or text[k - 1] == "\n"


def not_an_end(text: str, dot: int, nxt: int, *, final: bool = True) -> bool:
    """True when the "." at `text[dot]` does not end a sentence. `nxt` is where the next sentence would start (after the
    whitespace). `final=False` is for streamed text: when the word after an abbreviation has not fully arrived yet the
    answer is True (wait); a "." after an ordinary word is decided at once."""
    j = dot
    lo = max(0, dot - _MAX_TOKEN)
    while j > lo and not text[j - 1].isspace():
        j -= 1
    if j > 0 and not text[j - 1].isspace():
        return False
    stem = text[j:dot].lstrip(_OPENERS).rstrip(".")
    if not stem:
        return False
    kind = _kind(stem)
    if kind is None:  # "1." at the start of a line is a list number
        return stem.isdigit() and len(stem) <= 3 and _line_start(text, j)
    n = len(text)
    e = nxt
    while e < n and e - nxt < _MAX_TOKEN and not text[e].isspace():
        e += 1
    if e >= n and not final:
        return True
    tok = text[nxt:e].lstrip(_OPENERS)
    if not tok:
        return False
    c = tok[0]
    if kind == _DIGIT:
        return c.isdigit()
    core = tok.rstrip(_CLOSERS)
    chained = core.endswith(".") and _kind(core.rstrip(".")) is not None  # "Pvt. Ltd.", "Sr. No.", "J. K."
    if stem == "I":
        return chained
    if c.isdigit() or not c.isalpha():
        return kind != _INITIAL
    if c.islower() or chained or kind == _TITLE:
        return True
    if kind == _ETC:
        return False
    m = _WORD.match(tok)
    word = m.group(0).lower() if m else ""
    if kind == _TIME:
        return word in _AFTER_TIME
    return word not in _STARTERS


_GAP = re.compile(r"\s+")


def split_sentences(text: str, *, ahead: re.Pattern[str] | None = None) -> list[str]:
    """The text cut at sentence ends: after [.!?] and whitespace (the whitespace is dropped), except where `not_an_end`.
    `ahead`: a boundary also needs this pattern to match at the start of the next sentence. Empty pieces are left out."""
    out: list[str] = []
    start = 0
    for m in _GAP.finditer(text):
        i = m.start()
        if i == 0 or text[i - 1] not in ".!?" or m.end() >= len(text):
            continue
        if ahead is not None and ahead.match(text, m.end()) is None:
            continue
        if text[i - 1] == "." and not_an_end(text, i - 1, m.end()):
            continue
        if text[start:i]:
            out.append(text[start:i])
        start = m.end()
    if text[start:]:
        out.append(text[start:])
    return out


class Splitter:
    """Stands in for a compiled `(?<=[.!?])\\s+(?=...)` pattern where only `.split(text)` is used."""

    def __init__(self, ahead: re.Pattern[str] | None = None) -> None:
        self.ahead = ahead

    def split(self, text: str) -> list[str]:
        return split_sentences(text, ahead=self.ahead)


SPLITTER = Splitter()
