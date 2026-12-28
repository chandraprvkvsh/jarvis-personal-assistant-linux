"""The user's own names as speech vocabulary, and a light repair of mis-heard names.

The file-audio voice run got the command right and the title wrong: "Rahul" was written "RARHUL", "Series A" became
"series, an". The words the user says most are already on this computer: the people in the rituals list, and the names
in their own tasks, goals, reminders and pipeline (the dashboard cache, `ops_cache`). Two uses, both local:

1. `auto_terms`: those names join the vocabulary prompt of the local speech model (voice/vocab.py), so it expects them.
2. `correct_names`: a word in the transcript that is nearly one of those names (same sound, or one or two letters off)
   is written as the name. Only words that look like a name are touched (capitalised inside a sentence, ALL CAPS, or
   right after "call", "email", "with"...), only when exactly one known name fits, never a common word. A write still
   goes through its approval read-back, which says the corrected title aloud.

Privacy: the automatic list is OFF by default (names are relationship information; the standing rule is that rituals
people and task titles are not used for speech until the user says so). `pa speech vocab auto on` turns it on (setting
`speech.auto_vocab`, audited). The repair always works with the names the user added by hand (`pa speech names`, `pa
speech vocab`). Either way the list is built from the local database at call time, used only by the local
speech-to-text and this repair, kept in memory for a few seconds, never stored anywhere else, never logged and never put
into a model prompt. Health and wellbeing cards are never read.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterable
from difflib import SequenceMatcher

from personal_assistant.voice.translit import phonetic_key

SETTINGS_KEY = "speech.auto_vocab"
CARDS = ("today", "goals", "reminders", "pipeline", "fellowship")  # never health, wellbeing or focus
MAX_TERMS = 40
MAX_LABEL_CHARS = 200
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
# capitalised words that open a task title or are not names
_NOT_NAMES = frozenset(
    """add ask book buy call cancel check clean clear close complete confirm create do draft email file finish fix follow
    get launch make meet message order pay ping plan prepare read remind renew reply review schedule send set share ship
    start submit sync text update write monday tuesday wednesday thursday friday saturday sunday january february march
    april may june july august september october november december today tomorrow tonight the a an and or for with to
    from about my our your this that next last due overdue new old no not yes i it is are was be on in at of by""".split()
)
# words right before a name in a spoken request
_TRIGGERS = frozenset(
    "call email text message ping meet with tell ask remind invite for from to about".split()
)
_COMMON = frozenset(
    """the a an my me you it this that these those them him her his our their and or but so then now today tomorrow
    tonight about more some all any every each task tasks reminder reminders meeting meetings call email note notes list
    time work plan day week month morning evening night lunch dinner home office team client clients customer review
    report update check send make take give have has had will would could should can do does did done need want like
    know think look find tell ask say said see going get got new next last first one two three four five six seven eight
    nine ten back out over into from with what when where which who how why not just also very much many good great""".split()
)


def enabled(conn: sqlite3.Connection | None) -> bool:
    """Off until the user turns it on (`pa speech vocab auto on`): names are relationship information, and the standing
    rule is that rituals people and task titles are used for speech only after the user says so. Unreadable: off."""
    if conn is None:
        return False
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        return bool(row) and json.loads(row[0]) is True
    except (sqlite3.Error, ValueError, TypeError):
        return False


def set_enabled(conn: sqlite3.Connection, on: bool) -> None:
    from personal_assistant.data.db import audit, now

    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (SETTINGS_KEY, json.dumps(bool(on)), now()),
    )
    audit(conn, "user", SETTINGS_KEY, detail={"change": "on" if on else "off"})
    conn.commit()
    reset_cache()


def names_in(label: str) -> list[str]:
    """Name-like words of one title: runs of capitalised words ("Priya Sharma", "Series A") and short acronyms ("GST"),
    without the verb that opens the title ("Call Rahul" -> "Rahul")."""
    words = [re.sub(r"['\u2019]s$", "", w) for w in _WORD.findall(label[:MAX_LABEL_CHARS])]
    out: list[str] = []
    run: list[str] = []

    def close() -> None:
        while run and run[0].lower() in _NOT_NAMES:
            run.pop(0)
        while run and (run[-1].lower() in _NOT_NAMES and len(run[-1]) > 1):
            run.pop()
        if run and not (len(run) == 1 and len(run[0]) < 3):
            out.append(" ".join(run))
        run.clear()

    for w in words:
        cap = w[0].isupper()
        single_letter = len(w) == 1 and cap and bool(run)  # "Series A"
        if (cap and len(w) >= 2 and not w.isupper()) or (w.isupper() and 2 <= len(w) <= 5) or single_letter:
            run.append(w)
            if len(run) == 3:
                close()
        else:
            close()
    close()
    return out


def auto_terms(conn: sqlite3.Connection | None) -> list[str]:
    """Names from the user's own local data: the rituals people, then name-like words of their task, goal, reminder and
    pipeline titles. [] when turned off or unreadable. Local use only (see the module docstring)."""
    if conn is None or not enabled(conn):
        return []
    out: list[str] = []
    try:
        out += [str(r[0]) for r in conn.execute("SELECT name FROM rel_people ORDER BY id") if r[0]]
    except sqlite3.Error:
        pass
    try:
        marks = ",".join("?" * len(CARDS))
        rows = conn.execute(
            f"SELECT payload_json FROM ops_cache WHERE ok=1 AND source IN ({marks})",  # noqa: S608 - fixed placeholders
            CARDS,
        ).fetchall()
    except sqlite3.Error:
        rows = []
    for (payload,) in rows:
        try:
            items = json.loads(payload or "[]")
        except (ValueError, TypeError):
            continue
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict):
                for field in ("label", "detail"):
                    out += names_in(str(it.get(field) or ""))
    seen: set[str] = set()
    uniq: list[str] = []
    for t in out:
        t = " ".join(t.split())
        if 2 <= len(t) <= 40 and t.lower() not in seen and t.lower() not in _NOT_NAMES:
            seen.add(t.lower())
            uniq.append(t)
    return uniq[:MAX_TERMS]


_TTL_S = 30.0
_cached: tuple[float, list[str]] | None = None


def reset_cache() -> None:
    global _cached
    _cached = None


def stored_terms() -> list[str]:
    """Every name the local speech path may expect: the user's `pa speech names`, the vocabulary list, the automatic
    names. Read from the saved database (cached 30 s); [] when there is none or it cannot be read."""
    global _cached
    if _cached is not None and time.monotonic() - _cached[0] < _TTL_S:
        return list(_cached[1])
    val: list[str] = []
    try:
        from personal_assistant import paths
        from personal_assistant.data.db import connect
        from personal_assistant.voice import name_hints, vocab

        if paths.db_path().exists():
            conn = connect(paths.db_path())
            try:
                val = [*name_hints.allowed_names(conn), *vocab.load_vocab(conn), *auto_terms(conn)]
            finally:
                conn.close()
    except Exception:  # noqa: BLE001 - an unreadable database means no names, never a failed turn
        val = []
    seen: set[str] = set()
    val = [t for t in val if not (t.lower() in seen or seen.add(t.lower()))]  # type: ignore[func-returns-value]
    _cached = (time.monotonic(), val)
    return list(val)


def _close(heard: str, name: str) -> bool:
    a, b = heard.lower(), name.lower()
    if a == b or len(a) < 3 or len(b) < 3:
        return False
    if phonetic_key(a) == phonetic_key(b):
        return True
    return a[0] == b[0] and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8


_TOKEN = re.compile(r"[A-Za-z][A-Za-z']*")
_CALL_HEARD = frozenset(
    {"cool", "coal", "cole", "col", "cal", "cull", "kol", "caul"}
)  # "call" as the file-audio run heard it


def correct_names(text: str, terms: Iterable[str]) -> str:
    """`text` with words that are nearly one known name written as that name (see the module docstring). Unchanged when
    there are no names, nothing is close, or more than one name fits."""
    names = [t for t in dict.fromkeys(" ".join(str(x).split()) for x in terms) if t]
    if not text or not names:
        return text
    multi = [n for n in names if " " in n]
    single = [n for n in names if " " not in n and len(n) >= 3]
    toks = list(_TOKEN.finditer(text[:4000]))
    edits: list[tuple[int, int, str]] = []
    used: set[int] = set()
    for n in multi:  # "series, an" -> "Series A": the first word right, the whole within one or two letters
        want = n.lower().split()
        k = len(want)
        for i in range(len(toks) - k + 1):
            if any(j in used for j in range(i, i + k)):
                continue
            got = [t.group(0).lower() for t in toks[i : i + k]]
            if got == want:
                if text[toks[i].start() : toks[i + k - 1].end()] != n:
                    edits.append(
                        (toks[i].start(), toks[i + k - 1].end(), n)
                    )  # casing and stray punctuation only
                used.update(range(i, i + k))
                continue
            if not any(g == w_ for g, w_ in zip(got, want, strict=True)):
                continue  # one word must be heard right, in its place
            if not all(g[0] == w_[0] for g, w_ in zip(got, want, strict=True)):
                continue
            a, b = " ".join(got), " ".join(want)
            slack = 1 if len(b) < 10 else 2
            if abs(len(a) - len(b)) <= slack and _edit(a, b) <= slack:
                edits.append((toks[i].start(), toks[i + k - 1].end(), n))
                used.update(range(i, i + k))
    for i, t in enumerate(toks):
        if i in used:
            continue
        w = t.group(0)
        tail = "'s" if w.lower().endswith("'s") else ""  # "Aarav's" keeps its ending
        w = w[: len(w) - len(tail)].rstrip("'")
        if not w:
            continue
        low = w.lower()
        if low in _COMMON or low in _NOT_NAMES or any(low == s.lower() for s in single):
            continue
        prev = toks[i - 1].group(0).lower() if i else ""
        sentence_start = i == 0 or text[toks[i - 1].end() : t.start()].strip()[-1:] in (".", "!", "?")
        looks_like_name = (
            (w[0].isupper() and not sentence_start)
            or (w.isupper() and len(w) >= 4)
            or (prev in _TRIGGERS and len(w) >= 4)
        )
        if not looks_like_name:
            continue
        fits = [s for s in single if _close(w, s)]
        if len(fits) == 1:
            edits.append((t.start(), t.start() + len(w), fits[0]))
            used.add(i)
    known = {x.lower() for n in names for x in n.split()}
    for i, t in enumerate(toks[:-1]):  # "cool Rahul" -> "call Rahul": the verb before a known name
        if t.group(0).lower() in _CALL_HEARD and (
            i + 1 in used or toks[i + 1].group(0).lower().removesuffix("'s") in known
        ):
            edits.append((t.start(), t.end(), "Call" if i == 0 else "call"))
    out = text
    for start, end, rep in sorted(edits, reverse=True):
        out = out[:start] + rep + out[end:]
    return out


def _edit(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


# ---- digit strings (item 8) -----------------------------------------------------------------------------------
# A code said digit by digit comes back grouped: "seven zero three nine five" -> "703-95" or "7 0 3 9 5". After a word
# that announces a code the groups are joined; nothing else is touched (dates, ranges and phone numbers keep their shape).
_CODE_GROUPS = re.compile(
    r"\b((?:pin ?code|pin|otp|passcode|zip ?code|zip|code|password)(?: number)?(?: is|:)?\s+)(\d{1,4}(?:[\s\-]\d{1,4}){1,5})"
    r"(?![\d/:]|\s?(?:am|pm|a\.m|p\.m|percent|%|minutes?|hours?|days?|rupees?|lakh|crore|thousand)\b)",
    re.IGNORECASE,
)
_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9"}  # fmt: skip
_SPOKEN_DIGITS = re.compile(
    r"\b((?:pin ?code|pin|otp|passcode|zip ?code|zip|code|password)(?: number)?(?: is|:)?\s+)"
    r"((?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)[\s,\-]+){2,11}(?:zero|oh|one|two|three|four|five|six|"
    r"seven|eight|nine))\b",
    re.IGNORECASE,
)


def join_code_digits(text: str) -> str:
    """ "pin 703-95" -> "pin 70395"; "OTP is four eight two one" -> "OTP is 4821". Only right after a code word."""
    if not text:
        return text

    def groups(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(2))
        return m.group(1) + digits if 3 <= len(digits) <= 12 else m.group(0)

    def words(m: re.Match[str]) -> str:
        return m.group(1) + "".join(_DIGIT_WORDS[w.lower()] for w in re.findall(r"[A-Za-z]+", m.group(2)))

    return _SPOKEN_DIGITS.sub(words, _CODE_GROUPS.sub(groups, text))
