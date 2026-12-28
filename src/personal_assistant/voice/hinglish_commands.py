"""Spoken Hinglish commands as the English request the router already knows.

The multilingual recogniser, given one line of Roman Hinglish as its prompt, writes Hindi speech as Roman Hinglish with a
sound error of 0.19: "aaj mera kya plan hai", "kal subah nau baje gym jaane ka reminder
laga do". Nothing downstream understood those words, so they went to "I didn't catch that" or to the model as fragments.
`to_english` maps the few command shapes a user says every day to the English sentence the fast router answers:

    aaj mera kya plan hai                              -> what is on my plate today
    abhi kitne baje hain                               -> what time is it
    ek task add karo, investor ko email bhejna hai     -> add a task to investor ko email bhejna hai
    kal subah nau baje gym jaane ka reminder laga do   -> remind me to gym jaane tomorrow at 9 am
    kal shaam paanch baje yaad dilana ki ...           -> remind me to ... tomorrow at 5 pm
    mere reminders batao / mera agla reminder kya hai  -> what reminders do I have / what's my next reminder
    mere saare tasks dikhao / kya kya pending hai      -> show my tasks
    aaj kya tarikh hai / aaj kaun sa din hai           -> what's the date today
    doodh lana hai, task mein daal do                  -> add a task to doodh lana hai
    note kar lo ki ... / yaad rakhna ki ...            -> note that ... / remember that ...
    woh mummy wala reminder cancel kar do              -> cancel the mummy reminder
    bijli wala task done kar do                        -> mark the bijli task done
    do glass paani log karo                            -> log 2 glasses of water
    saat ghante ki neend log karo                      -> slept 7 hours

The user's own words stay as the title. Only whole-sentence shapes match: anything else returns None and is handled as
before. The result is a request like any other: the session runs it tainted, so a write still needs its approval card,
and every crisis check has already run on the readings themselves. No approval word is mapped here.

typed Hinglish and Hindi in Devanagari take the same way in (agent/hinglish_route.py transliterates and calls
`to_english`); `shown` lets the user's words stay in their own script in a title.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?::\d\d)?")
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")

# spelling a recogniser varies on: long vowels doubled or not, c for k, w for v, doubled letters
_FOLD = (
    (re.compile(r"aa"), "a"),
    (re.compile(r"ee"), "i"),
    (re.compile(r"oo"), "u"),
    (re.compile(r"^c(?=[aou])"), "k"),
    (re.compile(r"w"), "v"),
    (re.compile(r"(.)\1"), r"\1"),
)
_SAME = {
    "patao": "batao", "shyam": "sham", "dalana": "dilana", "kaya": "kya",  # probe: as the Roman reading wrote them
    "aj": "aj", "kya": "kya", "kia": "kya", "he": "hai", "hei": "hai", "hey": "hai", "hain": "hai", "hai": "hai",
    "h": "hai", "subha": "subah", "suba": "subah", "savere": "subah", "sham": "sham", "dophar": "dopahar",
    "dopehar": "dopahar", "dopahar": "dopahar", "rat": "rat", "bje": "baje", "baj": "baje", "bajey": "baje",
    "dikhav": "dikhao", "dikha": "dikhao", "dekhav": "dikhao", "dekhao": "dikhao", "batav": "batao", "bata": "batao", "yad": "yad", "yaad": "yad",
    "kro": "karo", "kijiye": "karo", "kardo": "kar do", "lagado": "laga do", "lagao": "laga do", "lagana": "laga do",
    "ed": "add", "ad": "add", "aid": "add", "mujhe": "mujhe", "muje": "mujhe", "me": "me", "mein": "me",
    "minat": "minute", "minutes": "minute", "ghanta": "ghante", "ghante": "ghante", "bad": "bad",
    "tasks": "task", "reminders": "reminder", "goals": "goal",
    "nahin": "nahi", "nahee": "nahi", "haan": "han", "han": "han", "haa": "han", "ha": "han",
    # The transcript cleaner writes a spoken "kal" as "tomorrow" before this module sees it (h04, h09: the
    # Roman reading was right and nothing matched); "reminder spatao" is a fused plural ("reminders batao", h05)
    "tomorrow": "kal", "today": "aj", "spatao": "batao", "spathao": "batao", "sbatao": "batao", "pathao": "batao",
    "banao": "bana do", "banado": "bana do", "daldo": "dal do", "dalo": "dal do",
    "likho": "likh do", "sunao": "batao", "dikhana": "dikhao", "batana": "batao",
    "tarik": "tarikh", "tareekh": "tarikh", "taarikh": "tarikh", "date": "tarikh", "baaki": "baki",
    "bache": "baki", "bacha": "baki", "kon": "kaun", "kaunsa": "kaun sa", "konsa": "kaun sa", "kaunsi": "kaun si",
    "agli": "agla", "next": "agla", "saare": "sare", "sab": "sare",
    # loan words as the Devanagari transliteration writes them (agent/hindi_norm.py `translit`)
    "rimaindar": "reminder", "rimaindars": "reminder", "rimainder": "reminder", "rimainders": "reminder",
    "gol": "goal", "gols": "goal", "paiplain": "pipeline", "taim": "time",
}  # fmt: skip
_NUM = {
    "ek": 1, "do": 2, "tin": 3, "char": 4, "panch": 5, "che": 6, "chhe": 6, "chah": 6, "chhah": 6, "sat": 7, "ath": 8,
    "nau": 9, "no": 9, "nao": 9, "das": 10, "gyarah": 11, "gyara": 11, "barah": 12, "bara": 12,
    "adha": 0, "pandrah": 15, "bis": 20, "tis": 30, "pachas": 50,
}  # fmt: skip


_DILANA_RUN = re.compile(r"^d[ai]lan[a-z]{1,6}$")


def _fold(word: str) -> str:
    w = word
    if w in _SAME:
        return _SAME[w]
    for pat, rep in _FOLD:
        w = pat.sub(rep, w)
    return _SAME.get(w, w)


class _Words:
    """The text as folded words, with a way back from a span of the folded string to the words as written."""

    def __init__(self, text: str, shown: Sequence[str] | None = None) -> None:
        raw = _TOKEN.findall(text.lower())
        # `shown`: the word to put in a title for each token (Devanagari as typed); ignored unless it lines up
        show = list(shown) if shown is not None and len(shown) == len(raw) else raw
        # "reminder s", "goal s": a plural the recogniser split off
        keep = [i for i, w in enumerate(raw) if w != "s"]
        self.raw = [raw[i] for i in keep]
        self.show = [show[i] or raw[i] for i in keep]
        self.folded = [_fold(w) for w in self.raw]
        for i in range(1, len(self.folded)):
            # "yaad dilana ki" run together by the recogniser ("Yad Dalanikaya accountant", h09)
            if self.folded[i - 1] == "yad" and _DILANA_RUN.match(self.folded[i]):
                self.folded[i] = "dilana"
        self.text = " ".join(self.folded)
        self._starts: list[int] = []
        pos = 0
        for w in self.folded:
            self._starts.append(pos)
            pos += len(w) + 1

    def written(self, start: int, end: int) -> str:
        return " ".join(
            self.show[i] for i, s in enumerate(self._starts) if s >= start and s + len(self.folded[i]) <= end
        )


_N = r"(?:\d{1,2}(?::\d\d)?|" + "|".join(sorted(_NUM, key=len, reverse=True)) + ")"
_CLOCK = (
    r"(?:(?P<day{i}>aj|kal) )?(?:(?P<part{i}>subah|dopahar|sham|rat) (?:ko |ke )?)?"
    r"(?:(?P<frac{i}>sadhe|sade|sava|paune) )?(?P<h{i}>" + _N + r") baje"
)
_IN = r"(?P<n{i}>" + _N + r") (?P<unit{i}>ghante|minute) (?:me|bad)"
_WHEN = "(?:" + _CLOCK + "|" + _IN + ")"


def _when(i: int) -> str:
    return _WHEN.replace("{i}", str(i))


_DO = r"(?:laga do|laga dena|set karo|set kar do|kar do|bana do|daal do|dal do)"
_REMIND = r"yad (?:dilana|dila do|dila dena|dilao|dilva dena|karana|kara dena)"
_HAI = r"(?: hai)?"

_QUERIES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^(?:aj (?:mera |ka |ke liye )?(?:kya )?plan(?: kya)?" + _HAI + r"|aj ka plan (?:batao|dikhao)"
            r"|aj (?:mujhe )?(?:kya ){1,2}karna"
            + _HAI
            + r"|aj (?:ke|ka) (?:task|kam) (?:batao|dikhao|kya(?: kya)? hai)"
            r"|mer[aei] task (?:batao|dikhao)(?: do)?)$"
        ),
        "what is on my plate today",
    ),
    (  # the whole list, not the day
        re.compile(
            r"^(?:(?:mujhe )?(?:mer[aei] |apne )?sare task (?:batao|dikhao)(?: do)?"
            r"|(?:mujhe (?:mer[aei] )?|apne )?task (?:batao|dikhao)(?: do)?"
            r"|(?:mer[aei] )?(?:kya(?: kya)? |kaun se |kitne )?(?:task |kam )?(?:pending|baki)(?: task| kam)?(?: hai)?"
            r"|(?:mer[aei] )?(?:pending|baki) (?:task|kam) (?:batao|dikhao|kya(?: kya)? hai)"
            r"|(?:mer[aei] )?task list (?:batao|dikhao))$"
        ),
        "show my tasks",
    ),
    (
        re.compile(
            r"^aj (?:kya |ki |kaun si )?tarikh (?:kya )?hai$|^aj kaun sa din hai$|^aj kya din hai$"
            r"|^(?:aj ki )?tarikh (?:batao|kya hai)$"
        ),
        "what's the date today",
    ),
    (
        re.compile(
            r"^(?:mer[aei] )?agla reminder (?:kya|kab|kab ka|kitne baje)(?: hai)?$|^(?:mer[aei] )?agla reminder batao$"
        ),
        "what's my next reminder",
    ),
    (
        re.compile(
            r"^(?:abhi )?(?:kitne baje(?: hai| hue hai| ho rahe hai)?|(?:kya )?time (?:kya )?(?:hua|ho raha|ho gaya)"
            + _HAI
            + r"|time (?:batao|kya hai))$"
        ),
        "what time is it",
    ),
    (
        re.compile(
            r"^(?:mujhe )?(?:(?:mer[aei] |apne )?(?:sare )?)reminder (?:batao|dikhao|kya(?: kya)? hai)(?: do)?$"
        ),
        "what reminders do I have",
    ),
    (
        re.compile(
            r"^(?:mujhe )?(?:(?:mer[aei] |apne )(?:sare )?goal (?:batao|dikhao|kya(?: kya)? hai)"
            r"|(?:sare )?goal (?:batao|dikhao))(?: do)?$"
        ),
        "what are my goals",
    ),
    (
        re.compile(
            r"^(?:mer[aei] )?pipeline (?:kaisi|kaise|kesi|kaisa|kya si)"
            + _HAI
            + r"$|^(?:mer[aei] )?pipeline (?:batao|dikhao)$"
        ),
        "how is my pipeline",
    ),
)

_TASK = (
    re.compile(
        r"^(?:mer[aei] )?(?:ek )?(?:naya |nayi )?task (?:add|bana|likh) ?(?:karo|kar do|do|lo|dena)?(?: ki| ke)? (?P<x>.{3,})$"
    ),
    re.compile(r"^(?P<x>.{3,}?) (?:ka|ki|ke) (?:ek )?task (?:add|bana) ?(?:karo|kar do|do|dena)$"),
    # "doodh lana hai, task mein daal do", "rent bharna hai meri list mein add karo"
    re.compile(
        r"^(?P<x>.{3,}?) (?:ko )?(?:mer[aei] )?(?:task|task list|to do list|todo list|list) me "
        r"(?:dal do|dal dena|add karo|add kar do|add kar dena|likh do|likh lo|rakh do)$"
    ),
)
_NOTES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^(?:ek )?note (?:kar lo|karo|kar do|kar lena|likh do|likh lo|bana do|bana lo)(?: ki| ke)? (?P<x>.{3,})$"
        ),
        "note that",
    ),
    (
        re.compile(r"^(?:ye |yeh )?yad (?:rakhna|rakho|rakh lo|rakh lena)(?: ki| ke)? (?P<x>.{3,})$"),
        "remember that",
    ),
)
_REMINDERS = (
    re.compile(r"^(?:mujhe )?" + _when(1) + r" (?P<x>.{3,}?) (?:ka|ki|ke) reminder " + _DO + "$"),
    re.compile(r"^(?P<x>.{3,}?) (?:ka|ki|ke) reminder (?:" + _when(1) + " )?" + _DO + "$"),
    re.compile(
        r"^(?:mujhe )?(?:"
        + _when(1)
        + r" )?"
        + _REMIND
        + r" (?:ki |ke |kya )?(?:"
        + _when(2)
        + r" )?(?P<x>.{3,})$"
    ),
    re.compile(r"^(?:mujhe )?" + _when(1) + r" (?P<x>.{3,}?)(?: ki| ka| ke)? " + _REMIND + "$"),
)
# a named reminder or task, and a glass count or hours of sleep said with "log karo". `x` is only looked up, so
# it is given in Latin letters. "ho gaya" alone, "haan kar do" and other approval words never match: a name and the word
# "task" or "reminder" are required.
_KARO = r"(?:karo|kar do|kar dena|kar lo|kar lena)"
_LEAD = r"^(?:(?:voh|vo|yeh|ye|mer[aei]) )?"
_CANCEL = re.compile(
    _LEAD + r"(?P<x>.{3,60}?) (?:vala|vali|vale|ka|ki|ke) reminder (?:ko )?"
    r"(?:(?:kancel|delete|remove|band) " + _KARO + r"|hata do|hata dena|hatao)$"
)
_DONE = re.compile(
    _LEAD + r"(?P<x>.{3,60}?) (?:vala|vali|vale|ka|ki|ke) task (?:ko )?"
    r"(?:(?:(?:khatam|komplete|done|pura) )?ho (?:gaya|gya|chuka)(?: hai)?|(?:mark )?(?:done|komplete) (?:mark )?"
    + _KARO
    + r")$"
)
_STATED = re.compile(r"\bho (?:gaya|gya|chuka)\b")
# not one named thing: every one, a day, a question, a condition, a negation, two requests
_NOT_A_NAME = frozenset(
    "sare al all har roz aj kal parso parson agla pichla pehla dusra last ye yeh vo voh kya kyun kab kaun kaise agar jab "
    "nahi mat na abhi aur task reminder yad hai mera mere meri".split()
)
_WATER = re.compile(
    r"^(?:maine )?(?:aj )?(?:(?P<n>"
    + _N
    + r") (?P<u>glas|botle|kup)(?:es|s)? pani log "
    + _KARO
    + r"|pani log "
    + _KARO
    + r" (?P<n2>"
    + _N
    + r") (?P<u2>glas|botle|kup)(?:es|s)?)$"
)
_UNIT = {"glas": ("glass", "glasses"), "botle": ("bottle", "bottles"), "kup": ("cup", "cups")}
_SLEEP = re.compile(
    r"^(?:mer[aei] |maine )?(?P<day>(?:kal|aj)(?: rat)? |rat )?(?:ko |ki )?(?:(?P<half>sadhe|sade) )?(?P<n>" + _N
    + r") ghante (?:ki |ka )?nind log " + _KARO + "$"
)  # fmt: skip
_UNREAD_TIME = re.compile(r"\bbaje\b|\b(?:ghante|minute) (?:me|bad)\b")
_TRAIL = re.compile(r"(?: (?:hai|he|hain|h|\u0939\u0948|\u0939\u0948\u0902))$")  # and "है", "हैं"


def is_read(english: str) -> bool:
    """The request is one of the fixed questions of `_QUERIES`: it only reads, so a wrong guess changes nothing."""
    return any(english == e for _, e in _QUERIES)


def _number(word: str) -> tuple[int, int] | None:
    if word[0].isdigit():
        h, _, m = word.partition(":")
        return int(h), int(m or 0)
    n = _NUM.get(word)
    return (n, 0) if n is not None else None


def _english_when(m: re.Match[str], i: int) -> str | None:
    """ "tomorrow at 9 am" / "in 30 minutes" from the groups of `_when(i)`; "" when that alternative did not match."""
    g = m.groupdict()
    if g.get(f"n{i}"):
        n = _number(g[f"n{i}"])
        if n is None or n[0] < 1:
            return None
        unit = "hour" if g[f"unit{i}"] == "ghante" else "minute"
        return f"in {n[0]} {unit}{'' if n[0] == 1 else 's'}"
    if not g.get(f"h{i}"):
        return ""
    hm = _number(g[f"h{i}"])
    if hm is None or not 1 <= hm[0] <= 12:
        return None
    h, minute = hm
    frac = g.get(f"frac{i}")
    if frac in ("sadhe", "sade"):
        minute = 30
    elif frac == "sava":
        minute = 15
    elif frac == "paune":
        h, minute = (h - 1 or 12), 45
    part = g.get(f"part{i}")
    half = {"subah": "am", "dopahar": "pm", "sham": "pm", "rat": "pm"}.get(part or "")
    if part == "rat" and h == 12:
        half = "am"
    clock = f"{h}:{minute:02d}" if minute else str(h)
    day = {"aj": "today ", "kal": "tomorrow "}.get(g.get(f"day{i}") or "", "")
    return f"{day}at {clock}{' ' + half if half else ''}"


def _named_or_logged(w: _Words, asked: bool) -> str | None:
    """The English request for `_CANCEL`, `_DONE`, `_WATER` and `_SLEEP`, or None. `asked`: the text has a "?"."""
    for pat, english in ((_CANCEL, "cancel the {} reminder"), (_DONE, "mark the {} task done")):
        m = pat.match(w.text)
        if m:
            if _NOT_A_NAME.intersection(m.group("x").split()):
                return None
            if asked and pat is _DONE and _STATED.search(w.text):
                return None  # "bijli wala task ho gaya?" asks whether it is done
            start, end = m.span("x")
            name = " ".join(
                w.raw[i] for i, s in enumerate(w._starts) if s >= start and s + len(w.folded[i]) <= end
            )
            return english.format(name) if len(name) >= 3 else None
    m = _WATER.match(w.text)
    if m:
        n = _number(m.group("n") or m.group("n2"))
        if n is None or n[1] or not 1 <= n[0] <= 20:
            return None
        one, many = _UNIT[m.group("u") or m.group("u2")]
        return f"log {n[0]} {one if n[0] == 1 else many} of water"
    m = _SLEEP.match(w.text)
    if m:
        n = _number(m.group("n"))
        if n is None or n[1] or not 1 <= n[0] <= 16:
            return None
        night = " last night" if (m.group("day") or "").startswith("kal") else ""
        return f"slept {n[0]}{'.5' if m.group('half') else ''} hours{night}"
    return None


def _title(w: _Words, m: re.Match[str]) -> str:
    x = w.written(m.start("x"), m.end("x"))
    return _TRAIL.sub("", x).strip() or x


def to_english(text: str, shown: Sequence[str] | None = None) -> str | None:
    """The English request for a whole Roman Hinglish command, or None when the words are anything else. `shown`: one
    word per word of `text` to use in a title instead (agent/hinglish_route.py: Devanagari as it was typed)."""
    if not text or _DEVANAGARI.search(text) or len(text) > 240:
        return None
    w = _Words(text, shown)
    if not 2 <= len(w.folded) <= 30:
        return None
    for pat, english in _QUERIES:
        if pat.match(w.text):
            return english
    for pat in _TASK:
        m = pat.match(w.text)
        if m:
            x = w.written(m.start("x"), m.end("x")).strip()
            return f"add a task to {x}" if len(x) >= 3 else None
    for pat, lead in _NOTES:
        m = pat.match(w.text)
        if m:
            x = w.written(m.start("x"), m.end("x")).strip()
            return f"{lead} {x}" if len(x) >= 3 else None
    named = _named_or_logged(w, "?" in text)
    if named is not None:
        return named
    for pat in _REMINDERS:
        m = pat.match(w.text)
        if not m:
            continue
        whens = [_english_when(m, i) for i in (1, 2) if f"h{i}" in m.groupdict()]
        if None in whens:
            return None
        when = next((x for x in whens if x), "")
        title = _title(w, m)
        if len(title) < 3 or _UNREAD_TIME.search(" ".join(_fold(t) for t in title.split())):
            return None  # a time this module could not read ("pachees baje") must not end up in the title
        return f"remind me to {title} {when}".strip()
    return None
