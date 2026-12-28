"""Spoken-text normaliser. A pure function applied to every sentence before TTS.

What it does, in order: strips control characters; removes the wake phrase and the spoken approval
vocabulary from model-generated text (security: the assistant must not be able to talk its own
microphone into approving something); replaces code blocks, URLs and e-mail addresses with a short
"on screen" note; turns lists into at most three short sentences plus "and N more on screen"; strips
markdown and emoji; applies the lexicon; then spells out dates (Indian-English day-month order,
"today", "tomorrow", "this Saturday"), 12-hour times ("four thirty P M"), rupee amounts in lakh and
crore, percentages, ordinals, durations, abbreviations, enum values ("on_track" -> "on track") and any
number that is left. The result contains no markdown characters and no ASCII digits.

The function never raises and is idempotent (it repeats its pass until the text stops changing).
`headphones` only matters for long digit strings (phone, account numbers): they are read digit by digit
with headphones and replaced by "a number on screen" on speakers.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from personal_assistant.config import user_tz
from personal_assistant.voice.speak import words as w

CODE_NOTE = "Code is on screen."
LINK_NOTE = "link on screen"
EMAIL_NOTE = "an email address on screen"
TABLE_NOTE = "A table is on screen."
LIST_CAP = 3
MAX_INPUT = 20000
_MAX_ROUNDS = 8
_FLAGS = re.ASCII


# ---------------------------------------------------------------------------------------------- lexicon
@lru_cache(maxsize=1)
def load_lexicon(path: str | None = None) -> dict[str, Any]:
    import tomllib

    p = Path(path) if path else Path(__file__).with_name("lexicon.toml")
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"entries": {}, "plain": [], "accept": {}}
    out = {
        "entries": dict(data.get("entries", {})),
        "plain": list(data.get("plain", {}).get("words", [])),
        "accept": dict(data.get("accept", {})),
        "spoken": dict(data.get("spoken", {})),
        "hinglish": dict(
            data.get("hinglish", {})
        ),  # pronunciation only: an English STT cannot round-trip them
        "owner": {},
    }
    if path is None:  # the user's own file (voice/conversation/lexicon.py) adds or overrides entries
        from personal_assistant.voice.conversation.lexicon import owner_entries

        out["owner"] = owner_entries()
    return out


@lru_cache(maxsize=1)
def _lexicon_regexes() -> tuple[
    re.Pattern[str] | None, re.Pattern[str] | None, dict[str, str], dict[str, str]
]:
    lex = load_lexicon()
    entries: dict[str, str] = {**lex["entries"], **lex.get("hinglish", {}), **lex.get("owner", {})}
    sens = {k: v for k, v in entries.items() if k == k.upper() and any(c.isalpha() for c in k)}
    insens = {k.lower(): v for k, v in entries.items() if k not in sens}

    def build(keys: Collection[str], flags: int) -> re.Pattern[str] | None:
        if not keys:
            return None
        alt = "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))
        return re.compile(rf"(?<![A-Za-z0-9])(?:{alt})(?![A-Za-z0-9])", flags)

    return build(insens, re.IGNORECASE), build(sens, 0), insens, sens


@lru_cache(maxsize=1)
def _spoken_regex() -> tuple[re.Pattern[str] | None, dict[str, str]]:
    table = {k.lower(): v for k, v in load_lexicon().get("spoken", {}).items()}
    if not table:
        return None, {}
    alt = "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alt})(?![A-Za-z0-9])", re.IGNORECASE), table


def _apply_spoken(text: str) -> str:
    """Respellings for words the number code itself produces ('lakh'), applied after numbers are spelled."""
    rx, table = _spoken_regex()
    return rx.sub(lambda m: table[m.group(0).lower()], text) if rx else text


def _apply_lexicon(text: str) -> str:
    ci, cs, insens, sens = _lexicon_regexes()
    if ci is not None:
        text = ci.sub(lambda m: insens[m.group(0).lower()], text)
    if cs is not None:
        text = cs.sub(lambda m: sens[m.group(0)], text)
    return text


# ---------------------------------------------------------------------------------------------- security
_APPROVE_SAY = re.compile(
    r"\b(?:say|says|saying|reply|respond|answer|type|speak|repeat)\b[\s:,]*[\"'“‘]*\s*confirm\w*\b[^.!?\n]*",
    re.IGNORECASE,
)
_APPROVE_CODE = re.compile(r"\bconfirm(?:ed)?\b\s*[,:;—\-]+\s*[A-Za-z]+(?:[\s,\-]+[A-Za-z]+)?", re.IGNORECASE)
_SAY_YES = re.compile(
    r"\b(?:say|says|saying|reply|respond|answer|type)\b[\s:,]*[\"'“‘]*\s*yes\b", re.IGNORECASE
)


_WORD = re.compile(r"[\w']+")
FALLBACK_TEXT = "Details are on screen."


def _strip_wake(text: str, phrase: str) -> str:
    """Remove the wake phrase and near variants anywhere in `text`, across punctuation and line breaks.

    Uses the same distance check as the wake filter (voice/native/wake.py): every window of n-1, n or n+1
    words within two edits of the phrase (one for short phrases, and then never a shorter word) is removed,
    so "Hey Noah" goes when the phrase is "hey nova"."""
    from personal_assistant.voice.native.wake import SINGLE_WAKE_WORDS, bare_name_rest, levenshtein

    ph = " ".join(_WORD.findall(phrase.lower()))
    if not ph:
        return text
    if ph in SINGLE_WAKE_WORDS:
        # the name alone is taken out only where it would wake: first in a clause and followed by a request. "I'm Jarvis."
        # and "Jarvis is paused." stay
        text = _strip_wake(text, f"hey {ph}")
        for m in reversed(list(_WORD.finditer(text))):
            before = text[: m.start()].rstrip(" \t")
            if (not before or not (before[-1].isalnum() or before[-1] == "'")) and bare_name_rest(
                text[m.start() : m.start() + 80], ph
            ):
                text = text[: m.start()] + " " + re.sub(r"^[\s,.:;!?-]+", "", text[m.end() :])
        return text
    n = len(ph.split())
    allowed = 1 if len(ph) < 6 else 2
    toks = list(_WORD.finditer(text))
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(toks):
        for k in (n, n + 1, max(1, n - 1)):
            if i + k > len(toks):
                continue
            head = " ".join(t.group(0).lower() for t in toks[i : i + k])
            d = levenshtein(head, ph)
            if d == 0 or (d <= allowed and (allowed >= 2 or len(head) >= len(ph))):
                spans.append((toks[i].start(), toks[i + k - 1].end()))
                i += k - 1
                break
        i += 1
    for start, end in reversed(spans):
        text = text[:start] + " " + text[end:]
    return text


def strip_security_text(
    text: str, wake_phrase: str | None = None, code_words: Collection[str] = (), approval: bool = True
) -> str:
    """Only the security step (wake phrase, approval words), repeated until stable. No formatting changes, so
    the result of a longer text always starts with the result of its prefix (used by the answer stream)."""
    cur = text
    for _ in range(_MAX_ROUNDS):
        nxt = _strip_security(cur, wake_phrase, code_words, approval)
        if nxt == cur:
            return cur
        cur = nxt
    return ""


def _strip_security(text: str, wake_phrase: str | None, code_words: Collection[str], approval: bool) -> str:
    if approval:
        text = _APPROVE_SAY.sub(" ", text)
        text = _APPROVE_CODE.sub(" ", text)
        text = _SAY_YES.sub(" ", text)
    words = sorted(
        {c.strip().lower() for c in code_words if c and c.strip().isalpha()}, key=len, reverse=True
    )
    if approval and words:
        alt = "|".join(re.escape(c) for c in words)
        text = re.sub(rf"\bconfirm\b[\s,:;\-]*(?:(?:{alt})\b[\s,\-]*){{1,3}}", " ", text, flags=re.IGNORECASE)
    if wake_phrase and wake_phrase.strip():
        text = _strip_wake(text, wake_phrase)
    return text


# ---------------------------------------------------------------------------------------------- structure
_FENCE = re.compile(r"(?:```|~~~).*?(?:```|~~~|\Z)", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`\n]*)`")
# Linear forms (a 50k run of '[', of letters or of '-' was quadratic): link text stops at the next bracket and the
# target at the next paren; an address or domain is tried once from the start of its run of name characters.
_IMAGE_LINK = re.compile(r"!?\[([^\[\]\n]*)\]\([^()\n]*\)")
_EMAIL = re.compile(r"(?<![\w.+\-])[\w.+\-]++@[\w\-]+(?:\.[\w\-]+)+", _FLAGS)
_URL = re.compile(r"(?:https?://|www\.)[^\s<>]*[^\s<>.,;:!?)\]'\"]", re.IGNORECASE)
_BARE_DOMAIN = re.compile(
    r"(?<![\w@.\-])[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:com|org|net|io|ai|in|dev|app|co|me|xyz)\b(?:/[^\s<>]*[^\s<>.,;:!?)\]'\"])?",
    re.IGNORECASE,
)
# "according to goodreturns.in", "\u20b91,499 on amazon.in": a site named as the source is said by its name, not as "link on
# screen" (heard in every spoken web answer). A bare name is no address; "go to x.com" and any path stay a link note.
_SITE_NAMED = re.compile(
    r"\b(according to|as noted by|reported by|from|on|by|via)[ ]"
    r"([a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:com|org|net|io|ai|in|dev|app|co|me|xyz))\b(?![/@\-]|\.\w)",
    re.IGNORECASE,
)
_HTML_TAG = re.compile(r"</?[A-Za-z][^<>\n]{0,100}>")
_LIST_LINE = re.compile(r"^\s*(?:[-*+•●◦]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?(.*\S.*)$")
_TABLE_LINE = re.compile(r"^\s*\|.*\|?\s*$|^[^|\n]*\|[^|\n]*\|.*$")
_RULE_LINE = re.compile(r"^\s*(?:[-*_=]\s*){3,}$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*")
_QUOTE = re.compile(r"^\s*(?:>\s*)+")


# Web search answers (agent/websearch.py): citation markers "[1]" are for the screen, and the closing
# "Sources: [1] [bbc.com](url) · [2] ..." line is said as site names ("Sources: bbc, espncricinfo."), never as addresses.
# the advice path's context tags "[c3]" too (they were spoken as "c three")
_CITE_MARK = re.compile(r"(?:[ \t]?,?[ \t]?\[c?\d{1,2}\](?!\())+")  # single optional chars: linear
_SOURCES_LINE = re.compile(r"^[ \t]*(Sources|Searched):[ \t]*([^\n]{1,800})$", re.MULTILINE)
_SITE_TOKEN = re.compile(r"\[([^\[\]\n]{1,100})\]\([^()\n]{0,600}\)|([A-Za-z0-9][A-Za-z0-9.\-]{0,100})")
_SITE_DROP = frozenset({"www", "m", "en", "amp", "mobile"})
_SECOND_LEVEL = frozenset({"co", "com", "org", "net", "gov", "ac", "edu", "nic"})


def site_name(domain: str) -> str:
    """bbc.com -> bbc, en.wikipedia.org -> wikipedia, www.thehindu.co.uk -> thehindu."""
    labels = [x for x in domain.lower().strip(".").split(".") if x]
    while len(labels) > 2 and labels[0] in _SITE_DROP:
        labels = labels[1:]
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL and len(labels[-1]) == 2:
        return labels[-3]
    return labels[-2] if len(labels) >= 2 else (labels[0] if labels else "")


def _sources_spoken(m: re.Match[str]) -> str:
    names: list[str] = []
    for t in _SITE_TOKEN.finditer(_CITE_MARK.sub(" ", m.group(2))):
        name = site_name(t.group(1) or t.group(2))
        if name and name not in names:
            names.append(name)
    return f"{m.group(1)}: {', '.join(names)}." if names else ""


def _structure(text: str) -> str:
    text = _SOURCES_LINE.sub(_sources_spoken, text)
    text = _CITE_MARK.sub("", text)
    text = _FENCE.sub("\n" + CODE_NOTE + "\n", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _IMAGE_LINK.sub(r"\1", text)
    text = _EMAIL.sub(" " + EMAIL_NOTE + " ", text)
    text = _URL.sub(" " + LINK_NOTE + " ", text)
    text = _SITE_NAMED.sub(lambda m: f"{m.group(1)} {site_name(m.group(2))}", text)
    text = _BARE_DOMAIN.sub(" " + LINK_NOTE + " ", text)
    text = _HTML_TAG.sub(" ", text)
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _RULE_LINE.match(line):
            i += 1
            continue
        if _TABLE_LINE.match(line) and line.count("|") >= 2:
            j = i
            while j < len(lines) and lines[j].count("|") >= 2:
                j += 1
            out.append(TABLE_NOTE)
            i = j
            continue
        if _LIST_LINE.match(line):
            items: list[str] = []
            while i < len(lines) and (m := _LIST_LINE.match(lines[i])):
                items.append(m.group(1).strip())
                i += 1
            out.append(_speak_list(items))
            continue
        line = _QUOTE.sub("", line)
        line = _HEADING.sub("", line)
        if line.strip():
            out.append(line.strip())
        i += 1
    return " ".join(_end(s) if k < len(out) - 1 else s for k, s in enumerate(out))


_TERMINAL = ".!?:;,"


def _end(s: str) -> str:
    s = s.rstrip()
    stripped = s.rstrip("*_~`)\"'")
    return s if stripped and stripped[-1] in _TERMINAL else s + "."


def _speak_list(items: list[str]) -> str:
    shown = [_end(it.rstrip(" ,;")) for it in items[:LIST_CAP]]
    rest = len(items) - LIST_CAP
    if rest > 0:
        shown.append(f"And {w.cardinal(rest)} more on screen.")
    return " ".join(shown)


# ---------------------------------------------------------------------------------------------- symbols
_DEGREE = re.compile(
    r"(-?(?<!\d)\d++(?:\.\d++)?)\s?°\s?([CcFf])\b"
)  # a digit run is tried once, from its first digit
_ARROW = re.compile(
    r"(?:(?<!\s)\s*+|(?<=\s))(?:->|=>|→|⇒)\s*"
)  # each whitespace run entered once (see console_nl._SPLIT)
_MD_CHARS = re.compile(r"[*_`~#|\[\]\\<>{}^]")
_ZERO_WIDTH = dict.fromkeys([0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0xFE0F, 0xFE0E])


def _keep_char(c: str) -> bool:
    cat = unicodedata.category(c)
    if cat in ("Cc", "Cs", "Co", "Cn", "Cf", "Sk", "Mn", "Me") and c not in "\n\t":
        return False
    return cat != "So"


def _strip_symbols(text: str) -> str:
    text = text.translate(_ZERO_WIDTH)
    return "".join(c if _keep_char(c) else " " for c in text)


# ---------------------------------------------------------------------------------------------- numbers
def spell_number(tok: str, *, headphones: bool = False) -> str:
    """Spell a digit token: '2,50,000' -> 'two lakh fifty thousand'; '3.5' -> 'three point five'."""
    t = tok.strip(",")
    if re.fullmatch(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?", t):
        t = t.replace(",", "")
    else:
        t = t.replace(",", "")
    if not t:
        return ""
    parts = t.split(".")
    if len(parts) > 2:  # a version number or an IP address
        return " point ".join(
            w.digits(p) if p.startswith("0") and len(p) > 1 else w.cardinal(int(p)) for p in parts if p
        )
    if len(parts) == 2:
        ip, fp = parts
        return w.decimal(ip, fp) if fp else w.cardinal(int(ip or "0"))
    if (len(t) >= 9) or (t.startswith("0") and len(t) > 1):
        return w.digits(t) if headphones else "a number on screen"
    return w.cardinal(int(t))


_CUR_NAME = {"₹": ("rupee", "rupees"), "rs": ("rupee", "rupees"), "inr": ("rupee", "rupees"),
             "$": ("dollar", "dollars"), "usd": ("dollar", "dollars"),
             "€": ("euro", "euros"), "£": ("pound", "pounds")}  # fmt: skip
_UNIT_WORD = {"cr": "crore", "crore": "crore", "crores": "crore", "lakh": "lakh", "lakhs": "lakh", "lac": "lakh",
              "lacs": "lakh", "lk": "lakh", "l": "lakh", "k": "thousand", "thousand": "thousand", "m": "million",
              "mn": "million", "million": "million", "b": "billion", "bn": "billion", "billion": "billion"}  # fmt: skip
_MONEY = re.compile(
    r"(?<![A-Za-z0-9])(?P<cur>₹|Rs\.?|INR|\$|USD|€|£)\s?(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s?(?P<unit>crores?|cr|lakhs?|lacs?|lk|thousand|million|billion|mn|bn|k|m|b|l)(?![A-Za-z]))?",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?%")
# spoken forms the voice-loop test heard wrong. Every pattern is anchored by a lookbehind that forbids a
# start inside a run of the same characters, with bounded repeats: linear (tests/redos guard).
_SIGNED_PCT = re.compile(r"(?<![\w.+\-−])([+\-−])(?=\d[\d,]{0,15}(?:\.\d{1,6})?\s?%)")
# a bare number with a scale suffix written against it ("10k", "2M", "3.2 Cr"); lowercase "m" stays minutes
_SUFFIX = re.compile(r"(?<![\w.])(\d{1,6}(?:\.\d{1,4})?)(?:(?-i:k|K|M|B|bn)|\s?(?-i:Cr|cr)\b)(?![A-Za-z0-9])")
_SUFFIX_WORD = {"k": "thousand", "K": "thousand", "M": "million", "B": "billion", "bn": "billion", "Cr": "crore",
                "cr": "crore"}  # fmt: skip
_RANGE = re.compile(r"(?<![\w.\-])(\d{1,4})\s?[-–]\s?(\d{1,4})(?![\w.\-]|\.\d)")
_TIMES = re.compile(r"(?<![\w.])(\d{1,4}(?:\.\d{1,2})?)x(?![A-Za-z0-9])")
_VERSION = re.compile(r"(?<![A-Za-z0-9.])[vV](\d{1,4}(?:\.\d{1,4}){0,3})(?![\w]|\.\d)")
# phone numbers: "+91 98765 43210", "+1 415-555-0100" (country code + groups), or 3-5 digit groups totalling 10-13
_PHONE = re.compile(
    r"(?<![\w+.\-])(?:(?P<plus>\+\d{1,3})(?:[ \-]\d{2,5}){1,4}|\d{3,5}(?:[ \-]\d{3,5}){1,3})(?![\w]|[\-.]\d)"
)


def _phone_sub(m: re.Match[str], headphones: bool) -> str:
    tok = m.group(0)
    groups = re.findall(r"\d+", tok)
    total = sum(len(g) for g in groups)
    if m.group("plus") is None and not 10 <= total <= 13:
        return tok
    if not headphones:
        return "a phone number on screen"
    spoken = ", ".join(w.digits(g) for g in groups)
    return ("plus " + spoken) if m.group("plus") else spoken


# forms the file-audio voice run heard wrong or that had no rule. All anchored and bounded (linear).
# a code said digit by digit ("PIN 560001", "OTP 703995", "flight number 6045"): never "five lakh sixty thousand one"
_CODE_DIGITS = re.compile(
    r"(?<![A-Za-z0-9])(?P<label>(?:pin ?code|pin|otp|passcode|zip ?code|zip|code|extension|ext)(?:[ ]?(?:number|no\.?|is|:|#)){0,2}"
    r"|(?:order|invoice|ticket|booking|reference|ref|account|a/c|flight|id|token)[ ]?(?:number|no\.?|#)(?:[ ]?(?:is|:))?)"
    r"[ ]?(?P<num>\d{3,12})(?![\d,]|\.\d|[A-Za-z])",
    re.IGNORECASE,
)
_RUPEE_SLASH = re.compile(r"(?<=\d)\s?/-")  # "Rs 5,000/-"
_ALL_DAY = re.compile(r"(?<![\w.])24\s?[x/×]\s?7(?![\w.])")
_PLUS_AFTER = re.compile(r"(?<=\d)\+(?![\d\w])")  # "100+"
_FISCAL = re.compile(r"(?<![A-Za-z0-9])FY[ \-]?'?(\d{2}|\d{4})(?:-(\d{2}))?(?![A-Za-z0-9])")
_QUARTER = re.compile(r"(?<![A-Za-z0-9])([QH])([1-4])(?![A-Za-z0-9])")
_SLASH_PAIR = re.compile(r"(?<![\w/.\-])(\d{1,2})/(\d{1,2})(?![\w/]|\.\d)")
_DATE_CUE = re.compile(
    r"(?:\bon|\bby|\bdue|\bdate|\bdated|\btill|\buntil|\bbefore|\bafter|\bfrom|\bto)\s$", re.IGNORECASE
)
_FRACTION = {("1", "2"): "one half", ("1", "3"): "one third", ("2", "3"): "two thirds", ("1", "4"): "one quarter",
             ("3", "4"): "three quarters"}  # fmt: skip
_MEASURE = re.compile(
    r"(?<![\w.])(\d[\d,]{0,12}(?:\.\d{1,4})?)\s?(kgs?|kms?|cm|mm|ml|mg|GB|MB|TB)(?![A-Za-z0-9])"
)
_MEASURE_WORD = {"kg": "kilogram", "kgs": "kilogram", "km": "kilometre", "kms": "kilometre", "cm": "centimetre",
                 "mm": "millimetre", "ml": "millilitre", "mg": "milligram", "GB": "gigabyte", "MB": "megabyte",
                 "TB": "terabyte"}  # fmt: skip


def _code_sub(m: re.Match[str], headphones: bool) -> str:
    num = m.group("num")
    label = re.sub(r"[#:]", " ", m.group("label"))
    label = re.sub(r"\bno\.?(?= |$)", "number", label, flags=re.IGNORECASE).replace("a/c", "account")
    if len(num) >= 9 and not headphones:
        return f"{label.strip()} a number on screen"
    return f"{label.strip()} {w.digits(num)}"


_ORDINAL = re.compile(r"(?<![\w.])(\d{1,4})(?:st|nd|rd|th)\b", re.IGNORECASE)
_DUR_UNITS = {"h": "hour", "hr": "hour", "hrs": "hour", "hour": "hour", "hours": "hour", "m": "minute",
              "min": "minute", "mins": "minute", "minute": "minute", "minutes": "minute", "s": "second",
              "sec": "second", "secs": "second", "second": "second", "seconds": "second", "d": "day",
              "day": "day", "days": "day", "w": "week", "wk": "week", "wks": "week", "week": "week",
              "weeks": "week"}  # fmt: skip
_UNIT_ALT = r"(?:hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|wks?|(?-i:[hmsdw]))"
_DUR_COMPOUND = re.compile(
    r"(?<![\w.])(\d+)\s?(?:hours?|hrs?|(?-i:h))\s?(\d+)\s?(?:minutes?|mins?|(?-i:m))(?![A-Za-z])",
    re.IGNORECASE,
)
_DURATION = re.compile(rf"(?<![\w.])(\d+(?:\.\d+)?)\s?({_UNIT_ALT})(?![A-Za-z])", re.IGNORECASE)
# single letter units only when written without a space ("45m"): checked in the callback
_DURATION_SPACED_SINGLE = re.compile(r"\d\s")


def _plural(n_tok: str, unit: str) -> str:
    return unit if n_tok in ("1", "1.0") else unit + "s"


def _money_sub(m: re.Match[str], headphones: bool) -> str:
    cur = m.group("cur").lower().rstrip(".")
    one, many = _CUR_NAME[cur if cur in _CUR_NAME else m.group("cur")]
    tok = m.group("num").replace(",", "")
    unit = (m.group("unit") or "").lower()
    try:
        if unit:
            return f"{spell_number(tok)} {_UNIT_WORD[unit]} {many}"
        if "." in tok:
            ip, fp = tok.split(".", 1)
            n = int(ip or "0")
            if len(fp) <= 2 and fp.strip("0"):
                sub = "paise" if many == "rupees" else "cents"
                paise = int(fp.ljust(2, "0"))
                return f"{w.cardinal(n)} {many if n != 1 else one} {w.cardinal(paise)} {sub}"
            return f"{w.cardinal(n)} {many if n != 1 else one}"
        n = int(tok)
        if len(tok) >= 14:
            return f"a very large amount of {many}"
        return f"{w.cardinal(n)} {one if n == 1 else many}"
    except (ValueError, OverflowError):
        return m.group(0)


# ---------------------------------------------------------------------------------------------- dates, times
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_WDAY = r"(?:Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)[a-z]*"
_ISO = re.compile(
    r"(?<![\d\-])(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?![\d\-])",
    _FLAGS,
)
_DMY = re.compile(r"(?<![\d./\-])(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})(?![\d/\-])", _FLAGS)
_DAY_MONTH = re.compile(
    rf"(?<![\w])(?:({_WDAY})\.?,?\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b\.?(?:,?\s+(\d{{4}})\b)?",
    _FLAGS,
)
_MONTH_DAY = re.compile(
    rf"(?<![\w])(?:({_WDAY})\.?,?\s+)?({_MONTH})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?![:\d])(?:,?\s+(\d{{4}})\b)?",
    _FLAGS,
)
_WDAY_ONLY = re.compile(rf"(?<![\w])({_WDAY})\.?,?\s+(?=(?:today|tomorrow|yesterday)\b)", re.ASCII)
_TIME_AMPM = re.compile(r"(?<![\w:.])(\d{1,2})(?::(\d{2}))?\s?([AaPp])(?:\.[Mm]\.?|[Mm](?![A-Za-z]))", _FLAGS)
_TIME_24 = re.compile(r"(?<![\w:.])(\d{1,2}):(\d{2})(?!\d|:\d|[.:]\d)", _FLAGS)


def _month_index(name: str) -> int:
    return [m[:3].lower() for m in w.MONTHS].index(name[:3].lower()) + 1


def _say_time(h: int, minute: int, marker: str) -> str:
    """marker: 'A M', 'P M' or '' (no marker)."""
    hw = w.cardinal(h)
    if minute == 0:
        base = hw if marker else f"{hw} o'clock"
    else:
        mw = w.cardinal(minute)
        base = f"{hw} oh {mw}" if minute < 10 else f"{hw} {mw}"
    return f"{base} {marker}".strip()


_REL = "\ue000"  # private-use marker on a date said as a relative day; removed in _dates_and_times


def _say_date(d: date, today: date) -> str:
    delta = (d - today).days
    if delta in (-1, 0, 1):  # marked, so "" reads "tomorrow", not "on tomorrow"
        return _REL + ("yesterday", "today", "tomorrow")[delta + 1]
    day = w.WEEKDAYS[d.weekday()]
    if 2 <= delta <= 6:
        return f"this {day}"
    out = f"{day}, {w.ordinal(d.day)} {w.MONTHS[d.month - 1]}"
    if d.year != today.year:
        out += f" {w.year(d.year)}"
    return out


def _mk_date(y: int, mo: int, dd: int) -> date | None:
    try:
        return date(y, mo, dd)
    except ValueError:
        return None


_UPCOMING = re.compile(
    r"\b(?:due|deadline|by|until|till|remind\w*|schedul\w*|upcoming|next|will|tomorrow|coming|starts?|starting|"
    r"ends?|ending|expires?|apply|application|before|meeting|renew\w*|pay|submit)\b",
    re.IGNORECASE,
)
_PAST = re.compile(
    r"\b(?:was|were|had|did|ago|last|passed|expired|ended|happened|met|paid|sent|submitted|completed|finished|"
    r"started|began|born|since|earlier|previous\w*)\b",
    re.IGNORECASE,
)
_WDAY_ABBR = re.compile(r"(?<![\w.])(Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)\.?(?=,?\s+\d)", re.ASCII)
_WDAY_FULL = {w_[:3].lower(): w_ for w_ in w.WEEKDAYS}


def _drop_own_zone(text: str, tz_name: str) -> str:
    """'4:30 PM IST' -> '4:30 PM' when IST is the user's own zone abbreviation (it is never spoken as letters)."""
    if not tz_name or not tz_name.isalpha():
        return text
    return re.sub(
        rf"(\d(?::\d{{2}})?\s?(?:[AaPp]\.?[Mm]\.?)?)[\s,]*\(?\b{re.escape(tz_name)}\b\)?", r"\1", text
    )


# A yearless date only just past is this year's, not next year's: rolling it over
# spoke "twenty twenty-seven". Only dates well in the past (January, said in December) mean next year.
_ROLL_OVER_AFTER_DAYS = 60


_ISO_MARK = "\x00"  # placed before a date spoken from an ISO stamp, removed again in the same pass
_REL_DAY = frozenset({"today", "tomorrow", "yesterday", "this"})
_ISO_PREP = re.compile(r"\b(?:at|on) \x00(?=\ue000?(\w+))", re.I)  # \ue000: relative-day mark (_REL)


def _dates_and_times(text: str, today: date) -> str:
    def iso(m: re.Match[str]) -> str:
        d = _mk_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is None:
            return m.group(0)
        out = _say_date(d, today)
        if m.group(4) is not None:
            hh, mi = int(m.group(4)), int(m.group(5))
            if hh < 24 and mi < 60:
                out += " at " + _say_clock24(hh, mi)
        return _ISO_MARK + out

    def dmy(m: re.Match[str]) -> str:
        y = int(m.group(3))
        y = y + 2000 if y < 100 else y
        d = _mk_date(y, int(m.group(2)), int(m.group(1)))
        return _say_date(d, today) if d else m.group(0)

    upcoming = _UPCOMING.search(text) is not None and _PAST.search(text) is None

    def yearless(mo: int, dd: int) -> str | None:
        """A month and day with no year. Already past this year: next year when the text is about something
        upcoming (due, deadline, remind...), else just 'fifteenth January' (no weekday: it would be a guess)."""
        d = _mk_date(today.year, mo, dd)
        if d is None:
            return None
        if d >= today:
            return _say_date(d, today)
        if upcoming and (today - d).days > _ROLL_OVER_AFTER_DAYS:
            nxt = _mk_date(today.year + 1, mo, dd)
            return _say_date(nxt, today) if nxt else None
        return f"{w.ordinal(dd)} {w.MONTHS[mo - 1]}"

    def day_month(m: re.Match[str]) -> str:
        if not m.group(4):
            return yearless(_month_index(m.group(3)), int(m.group(2))) or m.group(0)
        d = _mk_date(int(m.group(4)), _month_index(m.group(3)), int(m.group(2)))
        return _say_date(d, today) if d else m.group(0)

    def month_day(m: re.Match[str]) -> str:
        if not m.group(4):
            return yearless(_month_index(m.group(2)), int(m.group(3))) or m.group(0)
        d = _mk_date(int(m.group(4)), _month_index(m.group(2)), int(m.group(3)))
        return _say_date(d, today) if d else m.group(0)

    def slash_pair(m: re.Match[str]) -> str:
        """'12/03' (day/month, Indian order): a date when one part is zero-padded or a date word comes first; else a
        common fraction, 'N out of M' for a score, or left for the bare-number rule."""
        a, b = m.group(1), m.group(2)
        padded = (len(a) == 2 and a[0] == "0") or (len(b) == 2 and b[0] == "0")
        cue = _DATE_CUE.search(m.string[max(0, m.start() - 12) : m.start()]) is not None
        if (padded or cue) and 1 <= int(b) <= 12 and 1 <= int(a) <= 31:
            said = yearless(int(b), int(a))
            if said:
                return said
        if (a, b) in _FRACTION:
            return _FRACTION[(a, b)]
        if not padded and int(a) <= int(b) and int(b) in (5, 10, 20, 100):
            return f"{w.cardinal(int(a))} out of {w.cardinal(int(b))}"
        return m.group(0)

    text = _ISO.sub(iso, text)
    # "at 2026-12-24T09:00" was said "at tomorrow at nine A M". The preposition before a spoken ISO date goes
    # ("tomorrow", "today", "this Saturday") or becomes "on" (a weekday with its date)
    text = _ISO_PREP.sub(lambda m: "" if m.group(1).split()[0] in _REL_DAY else "on ", text).replace(
        _ISO_MARK, ""
    )
    text = _DMY.sub(dmy, text)
    text = _SLASH_PAIR.sub(slash_pair, text)
    text = _DAY_MONTH.sub(day_month, text)
    text = _MONTH_DAY.sub(month_day, text)
    text = _WDAY_ONLY.sub("", text)
    text = _TIME_AMPM.sub(_ampm, text)
    text = _TIME_24.sub(_t24, text)
    return re.sub(r"\b[Oo]n " + _REL, "", text).replace(_REL, "")


def _say_clock24(hh: int, mi: int) -> str:
    if hh == 0 and mi == 0:
        return "midnight"
    if hh == 12 and mi == 0:
        return "noon"
    marker = "A M" if hh < 12 else "P M"
    h12 = hh % 12 or 12
    return _say_time(h12, mi, marker)


def _ampm(m: re.Match[str]) -> str:
    h = int(m.group(1))
    mi = int(m.group(2) or 0)
    if not (1 <= h <= 12 and mi < 60):
        return m.group(0)
    marker = "A M" if m.group(3).lower() == "a" else "P M"
    out = _say_time(h, mi, marker)
    return out + "." if m.group(0).endswith(".") else out


def _t24(m: re.Match[str]) -> str:
    hs, mi = m.group(1), int(m.group(2))
    hh = int(hs)
    if hh > 23 or mi > 59:
        return m.group(0)
    if hs.startswith("0") or hh >= 13 or hh == 0:
        return _say_clock24(hh, mi)
    return _say_time(hh, mi, "")


# ---------------------------------------------------------------------------------------------- misc words
_ABBREV: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE | re.ASCII), r)
    for p, r in (
        (r"(?<![\w.])e\.g\.?", "for example"),
        (r"(?<![\w.])i\.e\.?", "that is"),
        (r"(?<![\w.])etc\.", "etcetera."),
        (r"(?<![\w.])vs\.?(?![A-Za-z])", "versus"),
        (r"(?<![\w.])approx\.?(?![A-Za-z])", "approximately"),
        (r"(?<![\w.])w\.r\.t\.?(?![A-Za-z])", "with respect to"),
        (r"(?<![\w.])w/(?=\s)", "with"),
        (r"(?<![\w.])Mr\.", "Mister"),
        (r"(?<![\w.])Mrs\.", "Missus"),
        (r"(?<![\w.])Dr\.(?=\s+[A-Z])", "Doctor"),
        (r"(?<![\w.])No\.\s*(?=\d)", "number "),
        (r"(?<![\w.])hrs?\.?(?![A-Za-z])", "hours"),
        (r"(?<![\w.])mins?\.?(?![A-Za-z])", "minutes"),
        # abbreviations the model writes in chat style
        (r"(?<![\w.])w\.r\.t\.?", "with respect to"),
        (r"(?<![\w.])a\.s\.a\.p\.?|(?<![\w.])ASAP(?![A-Za-z])", "as soon as possible"),
        (r"(?<![\w.])FYI(?![A-Za-z])", "for your information"),
        (r"(?<![\w.])ETA(?![A-Za-z])", "E T A"),
        (r"(?<![\w.])EOD(?![A-Za-z])", "end of day"),
        (r"(?<![\w.])wk(?![A-Za-z])", "week"),
        (r"(?<![\w.])mtg(?![A-Za-z])", "meeting"),
        (r"(?<![\w.])pls(?![A-Za-z])|(?<![\w.])plz(?![A-Za-z])", "please"),
    )
)
_ENUM = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+(?![A-Za-z0-9])")
_NUMBER_NO = re.compile(r"#\s?(\d+)")
_LETTER_DIGIT = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_BARE_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)*")
_COUNT_NOTE = re.compile(
    r"((?:code is on screen|link on screen|an email address on screen)\.?\s*){2,}", re.IGNORECASE
)


def _humanise_enum(m: re.Match[str]) -> str:
    tok = m.group(0)
    return (
        tok.replace("_", " ").lower() if tok.upper() == tok or tok.lower() == tok else tok.replace("_", " ")
    )


def _single_pass(text: str, today: date, headphones: bool, tz_name: str = "") -> str:
    text = _DEGREE.sub(
        lambda m: f"{spell_number(m.group(1))} degrees {'Celsius' if m.group(2) in 'Cc' else 'Fahrenheit'}",
        text,
    )
    text = _strip_symbols(text)
    text = _drop_own_zone(text, tz_name)
    text = _WDAY_ABBR.sub(lambda m: _WDAY_FULL[m.group(1)[:3].lower()], text)
    text = _CODE_DIGITS.sub(lambda m: _code_sub(m, headphones), text)
    text = _FISCAL.sub(
        lambda m: (
            "financial year "
            + (w.year(int(m.group(1))) if len(m.group(1)) == 4 else w.cardinal(int(m.group(1))))
            + (f" {w.cardinal(int(m.group(2)))}" if m.group(2) else "")
        ),
        text,
    )
    text = _QUARTER.sub(
        lambda m: f"{'quarter' if m.group(1) == 'Q' else 'half'} {w.cardinal(int(m.group(2)))}", text
    )
    text = _apply_lexicon(text)
    text = _RUPEE_SLASH.sub("", text)
    text = _ALL_DAY.sub("twenty-four seven", text)
    text = _NUMBER_NO.sub(lambda m: "number " + m.group(1), text)
    text = _ENUM.sub(_humanise_enum, text)
    text = _PHONE.sub(lambda m: _phone_sub(m, headphones), text)
    text = _dates_and_times(text, today)
    text = _MONEY.sub(lambda m: _money_sub(m, headphones), text)
    text = _PLUS_AFTER.sub(" plus", text)
    text = _MEASURE.sub(
        lambda m: (
            f"{spell_number(m.group(1))} {_MEASURE_WORD[m.group(2)]}{'' if m.group(1) in ('1', '1.0') else 's'}"
        ),
        text,
    )
    text = _SIGNED_PCT.sub(lambda m: "plus " if m.group(1) == "+" else "minus ", text)
    text = _PERCENT.sub(lambda m: spell_number(m.group(1)) + " percent", text)
    text = _SUFFIX.sub(
        lambda m: f"{spell_number(m.group(1))} {_SUFFIX_WORD[m.group(0)[len(m.group(1)) :].strip()]}", text
    )
    text = _RANGE.sub(r"\1 to \2", text)
    text = _TIMES.sub(r"\1 times", text)
    text = _VERSION.sub(lambda m: "version " + spell_number(m.group(1)), text)
    text = _ORDINAL.sub(lambda m: w.ordinal(int(m.group(1))), text)
    text = _DUR_COMPOUND.sub(
        lambda m: (
            f"{w.cardinal(int(m.group(1)))} {_plural(m.group(1), 'hour')} {w.cardinal(int(m.group(2)))} {_plural(m.group(2), 'minute')}"
        ),
        text,
    )

    def dur(m: re.Match[str]) -> str:
        unit = m.group(2)
        if len(unit) == 1 and _DURATION_SPACED_SINGLE.search(m.group(0)):
            return m.group(0)
        tok = m.group(1)
        return f"{spell_number(tok)} {_plural(tok, _DUR_UNITS[unit.lower()])}"

    text = _DURATION.sub(dur, text)
    for pat, rep in _ABBREV:
        text = pat.sub(rep, text)
    text = _ARROW.sub(" to ", text)
    text = text.replace("&", " and ").replace("@", " at ").replace("=", " equals ")
    text = text.replace("/", " ")
    text = _LETTER_DIGIT.sub(" ", text)
    text = _BARE_NUMBER.sub(lambda m: " " + spell_number(m.group(0), headphones=headphones) + " ", text)
    text = _MD_CHARS.sub(" ", text)
    return _apply_spoken(text)


def _tidy(text: str) -> str:
    text = _COUNT_NOTE.sub(lambda m: m.group(1).split(".")[0].strip().rstrip(".") + ". ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" ([,.;:!?])", r"\1", text)  # whitespace is already collapsed to single spaces
    text = re.sub(r"([,;:])(?: ?[,;:])+", r"\1", text)  # whitespace is already collapsed to single spaces
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"^[\s,.;:!?\-—]+", "", text)
    return text.strip()


class TrustedText(str):
    """Text written by the executor itself (the templated approval read-back). The session passes it to the
    normaliser with strip_approval=False; model text is always a plain `str`."""

    __slots__ = ()


class HelpText(TrustedText):
    """A line of the crisis card, the gentle question or the safe line with the helplines: when the speech engine hangs it
    is tried once more before the utterance ends."""

    __slots__ = ()


def normalise_for_speech(
    text: str,
    *,
    headphones: bool = False,
    today: date | None = None,
    tz: str | None = None,
    wake_phrase: str | None = None,
    strip_approval: bool = True,
    code_words: Collection[str] = (),
) -> str:
    """Make `text` safe and clear to say aloud. Pure, idempotent, never raises.

    `strip_approval=False` is for the executor's own templated approval read-back ("say: confirm, maple
    tiger"), which is trusted; everything the model wrote keeps the default True.
    """
    try:
        now = datetime.now(ZoneInfo(tz) if tz else user_tz())
        tz_name = now.tzname() or ""
        if today is None:
            today = now.date()
        cur = unicodedata.normalize("NFKC", str(text))[:MAX_INPUT]
        for _ in range(_MAX_ROUNDS):
            nxt = "".join(c for c in cur if c in "\n\t" or unicodedata.category(c) != "Cc")
            nxt = _strip_security(nxt, wake_phrase, code_words, strip_approval)
            nxt = _structure(nxt)
            nxt = _tidy(_single_pass(nxt, today, headphones, tz_name))
            if nxt == cur:
                return cur
            cur = nxt
        return FALLBACK_TEXT  # still changing after the round cap: say nothing that could hide a phrase
    except Exception:
        return _fallback(text)


_NEEDS_WORDS = re.compile(r"[0-9₹$€£%]")


def speakable(text: str) -> str:
    """The safety net at the speech engines: text that still holds digits or currency signs when it reaches a
    TTS engine was not normalised by its caller (a script, a harness, a new code path), and the engine would read "₹3.2L"
    as "three rupees twenty paise L" and a phone number as quantities. Such text is normalised here, numbers digit by
    digit (the caller chose to speak it), approval words kept. Already-normalised text has no digits and is returned
    as it is, so the session's own choices (phone numbers stay on screen on speakers) are never undone."""
    if not _NEEDS_WORDS.search(text):
        return text
    return normalise_for_speech(text, headphones=True, strip_approval=False) or text


def _fallback(text: Any) -> str:
    s = re.sub(r"[^A-Za-z .,!?']", " ", str(text)[:MAX_INPUT], flags=re.ASCII)
    return re.sub(r"\s+", " ", s).strip()
