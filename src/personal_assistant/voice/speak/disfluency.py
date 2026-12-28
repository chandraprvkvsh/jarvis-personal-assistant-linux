"""Spoken-language repair applied to a transcript before it reaches the router and the planner.

Real speech has fillers ("um", "uh"), stutters ("a, a task"), self-corrections ("call Rahul, no wait, call Priya",
"30 minutes, I mean 45") and times said as words ("half past four", "quarter to six pm"). The recogniser keeps all of it,
the fast-path router (anchored regexes) then fails to match, and the planner sometimes saves the whole mess as a fact.
Everything here is rule based and local; each repair bails out (leaves the text alone) when it is not sure.
"""

from __future__ import annotations

import re

# The leading "(?:\s*,)?\s*" is entered once per whitespace run: from the run's start (`(?<!\s)`) or, right after the
# previous filler ate the run, with no leading space (`(?<=\s)`). Restarting at every space was quadratic.
_FILLER = re.compile(
    r"(?:(?<!\s)(?:\s*+,)?\s*+|(?<=\s)(?:,\s*+)?)(?<![\w'])(?:u+m+|u+h+|ug+h+|e+r+m*|hm+|mm+h?m*|a+h+|e+h+)(?![\w'])[,.…]*\s*",
    re.IGNORECASE,
)
# words after which a full stop or comma is a pause, not the end of the request ("remind me to. call Priya")
_DANGLING = r"(?:to|a|an|the|and|or|of|for|with|my|me|that|at|on|in|by|about|than|so|but|if|is|are|was|i|we)"
_PAUSE = re.compile(rf"(?<![\w'])({_DANGLING})\s*(?:\.{{2,}}|…|[.,;])\s+(?=[A-Za-z0-9])", re.IGNORECASE)
_STUTTER = re.compile(
    r"(?<![\w'])([A-Za-z][A-Za-z']{0,6})(?:\s*(?:\.{2,}|…|[,;—–-])\s*|\s+)\1(?![\w'])", re.IGNORECASE
)

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMWORD = rf"(?:{'|'.join(_TENS)})(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|{'|'.join(reversed(_ONES))}"
_NUM = rf"(?:\d+(?:\.\d+)?|{_NUMWORD})"
_UNIT = r"(?:minutes?|mins?|hours?|hrs?)"
_DUR = rf"(?:{_NUM}\s*{_UNIT}\b|(?:an?|one)\s+hour\b|half an hour\b)"
_WD = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_DAY = rf"(?:day after tomorrow|tomorrow|today|tonight|(?:next |this )?(?:{_WD})|in {_NUM} (?:days?|weeks?)|next week)"
_MARK = re.compile(
    # never start inside a run of spaces or of punctuation (the run's first char starts the same match earlier), so each run
    # is scanned once; the prefix is possessive (it can only ever end at a word). Restarting at every space was quadratic.
    r"(?!(?<=\s)\s|(?<=[,.;…-])[,.;…-])\s*+[,.;…-]*+\s*+\b(?:no,? wait|wait,? no|no no|scratch that|never ?mind that|i mean|sorry|actually,? make that|make that|actually|rather|no)\b[,.;…-]*\s+",
    re.IGNORECASE,
)


_SPACE_PUNCT = re.compile(r"(?<!\s)\s++([,.!?])")  # `(?<!\s)`: each whitespace run is entered once


def _destutter(t: str) -> str:
    prev = None
    while prev != t:  # "a, a, a task", "tomorrow at at 4:30"
        prev = t
        t = _STUTTER.sub(r"\1", t)
    return t


def strip_fillers(text: str) -> str:
    """Remove um/uh/erm/hmm, stutters, and the stray full stops a pause leaves behind."""
    t = _FILLER.sub(" ", text).strip()
    t = _PAUSE.sub(r"\1 ", t)
    prev = None
    while prev != t:  # "a, a, a task"
        prev = t
        t = _STUTTER.sub(r"\1", t)
    t = re.sub(
        r"(?<![\w'])(?:a|an)\s+(?=\d+(?:\.\d+)?\s*(?:minutes|mins|hours|hrs)\b)", "", t, flags=re.IGNORECASE
    )  # "log a 30 minutes of ..."
    t = re.sub(r"\s{2,}", " ", t)
    t = _SPACE_PUNCT.sub(r"\1", t).strip()
    t = re.sub(r"^[,.;\s]+", "", t)
    return (t[0].upper() + t[1:]) if t and t[0].islower() and text[:1].isupper() else t


def _last(pattern: str, text: str) -> re.Match[str] | None:
    found = list(re.finditer(pattern, text, re.IGNORECASE))
    return found[-1] if found else None


def _fix_one(x: str, y: str) -> str | None:
    """X ... marker Y -> the corrected sentence, or None when the repair is not clear."""
    if len(x.split()) < 2 or not y.strip():
        return None
    ys = y.strip()
    ym = re.match(rf"^(?:{_DUR}|{_NUM})", ys, re.IGNORECASE)
    if ym:  # a quantity: replace the last quantity of the same kind
        new = ym.group(0)
        if re.fullmatch(_NUM, new, re.IGNORECASE):  # bare number: keep the unit already said
            old = _last(rf"(?<![\w.]){_NUM}(?=\s*{_UNIT}\b|\b)", x)
            if old is None:
                return None
            return x[: old.start()] + new + x[old.end() :] + ys[len(new) :]
        old = _last(rf"(?:{_DUR})", x)
        if old is None:
            return None
        return x[: old.start()] + new + x[old.end() :] + ys[len(new) :]
    dm = re.match(rf"^{_DAY}", ys, re.IGNORECASE)
    if dm:
        old = _last(_DAY, x)
        if old is None:
            return None
        return x[: old.start()] + dm.group(0) + x[old.end() :] + ys[len(dm.group(0)) :]
    first = re.match(r"[A-Za-z']+", ys)
    if first and len(ys.split()) >= 2:  # a restated phrase: "call Rahul, no wait, call Priya" -> "call Priya"
        at = _last(rf"(?<![\w']){re.escape(first.group(0))}(?![\w'])", x)
        if at is not None:
            return x[: at.start()] + ys
    return None


def apply_corrections(text: str) -> str:
    """Resolve explicit self-corrections ("... no wait ...", "I mean ...", "sorry ...", "scratch that ...", "actually make that ...")."""
    t = text.strip()
    for _ in range(3):
        t = _destutter(t)
        m = _MARK.search(t)
        while m is not None:
            fixed = _fix_one(t[: m.start()].rstrip(" ,.;…-"), t[m.end() :])
            if fixed is not None:
                t = fixed
                break
            m = _MARK.search(t, m.end())
        else:
            break
    return _destutter(t)


_HOURS = {w: i for i, w in enumerate(_ONES)}
_HOUR = rf"(?:\d{{1,2}}|{'|'.join(reversed(_ONES[1:13]))})"
_MIN = rf"(?:\d{{2}}|{'|'.join(_TENS[:4])}(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|oh (?:one|two|three|four|five|six|seven|eight|nine)|fifteen|ten|eleven|twelve|thirteen|fourteen|sixteen|seventeen|eighteen|nineteen)"
_PART = r"(?:\s*(?:a\.?m\.?|p\.?m\.?)(?![\w])|\s+in the (?:morning|afternoon|evening)|\s+at night)"
_TENS_VAL = {w: (i + 2) * 10 for i, w in enumerate(_TENS)}


def _hour(s: str) -> int:
    return int(s) if s.isdigit() else _HOURS[s.lower()]


def _minutes(s: str) -> int:
    s = s.lower().replace("-", " ")
    if s.isdigit():
        return int(s)
    if s.startswith("oh "):
        return _HOURS[s[3:]]
    parts = s.split()
    return _TENS_VAL.get(parts[0], _HOURS.get(parts[0], 0)) + (_HOURS[parts[1]] if len(parts) > 1 else 0)


def _suffix(part: str | None) -> str:
    p = (part or "").strip().lower().replace(".", "")
    if p in ("am", "pm"):
        return f" {p}"
    if "morning" in p:
        return " am"
    if p:
        return " pm"
    return ""


def normalise_clock(text: str) -> str:
    """Times said as words become digits: "half past four" -> "4:30", "quarter to six pm" -> "5:45 pm", "nine o'clock" -> "9:00",
    "seven fifteen in the morning" -> "7:15 am", "4.30 pm" -> "4:30 pm". Plain numbers ("45 minutes", "after 2 pm") are left alone."""
    flags = re.IGNORECASE
    t = re.sub(
        rf"(?<![\w:])half past\s+({_HOUR})(?![\d:])({_PART})?",
        lambda m: f"{_hour(m.group(1))}:30{_suffix(m.group(2))}",
        text,
        flags=flags,
    )

    def quarter(m: re.Match[str]) -> str:
        h = _hour(m.group(2))
        if m.group(1).lower() == "past":
            return f"{h}:15{_suffix(m.group(3))}"
        return f"{(h - 2) % 12 + 1}:45{_suffix(m.group(3))}"

    t = re.sub(
        rf"(?<![\w:])(?:a |the )?quarter (past|to)\s+({_HOUR})(?![\d:])({_PART})?", quarter, t, flags=flags
    )
    t = re.sub(
        rf"(?<![\w:.])({_HOUR})\s+o'?\s?clock({_PART})?",
        lambda m: f"{_hour(m.group(1))}:00{_suffix(m.group(2))}",
        t,
        flags=flags,
    )

    def hm(m: re.Match[str]) -> str:
        mins = _minutes(m.group(2))
        return f"{_hour(m.group(1))}:{mins:02d}{_suffix(m.group(3))}" if mins < 60 else m.group(0)

    # "four thirty pm", "7.15 in the morning": the am/pm part is required so that "10 30" and "5 minutes" stay what they are
    t = re.sub(rf"(?<![\w:.])({_HOUR})[ .:]({_MIN})({_PART})", hm, t, flags=flags)
    return t


def clean_transcript(text: str) -> str:
    """The whole post-recognition clean-up, in order: fillers and stutters, the known-mishearing table (Hinglish "kal", "Jim" for gym),
    self-corrections, clock times, then a mis-heard leading command verb (voice/speak/command_fuzz.py). Idempotent."""
    from personal_assistant.voice.speak.command_fuzz import repair_command
    from personal_assistant.voice.speak.hinglish import fix_hinglish
    from personal_assistant.voice.speak.hotwords import correct_transcript

    if not text:
        return text
    return repair_command(
        normalise_clock(apply_corrections(correct_transcript(fix_hinglish(strip_fillers(text)))))
    )
