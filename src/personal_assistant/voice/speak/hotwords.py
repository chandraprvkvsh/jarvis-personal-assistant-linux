"""STT hotwords and the post-STT correction table.

faster-whisper biases its decoder towards the `hotwords` string. It is ignored when an initial prefix is
set, and voice/stt.py never sets one. The correction table then fixes the few names the model still
mishears. Everything here is local; organisation names from business-hub can be passed in `extra` (at most
20, refreshed daily by the caller) and are never written anywhere.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

BASE_HOTWORDS = (
    "Momentum",
    "Vitalis",
    "business hub",
    "focus shield",
    "Jarvis",
)
# command words the router listens for: "mark it done" was heard as "Market done" without them
COMMAND_HOTWORDS = ("mark", "done", "snooze", "remind", "gym", "buy")
MAX_EXTRA = 20
MAX_WORD_LEN = 40


def _clean(w: str) -> str:
    return re.sub(r"[^\w .&'-]", "", w, flags=re.ASCII).strip()[:MAX_WORD_LEN]


def hotword_list(wake_phrase: str | None = None, extra: Iterable[str] = ()) -> list[str]:
    """Base names, the wake phrase, then up to 20 extra names; de-duplicated, order kept."""
    out: list[str] = []
    seen: set[str] = set()
    cands = [
        *BASE_HOTWORDS,
        *COMMAND_HOTWORDS,
        *([wake_phrase] if wake_phrase else []),
        *list(extra)[:MAX_EXTRA],
    ]
    for c in cands:
        w = _clean(c or "")
        if w and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


def hotword_string(wake_phrase: str | None = None, extra: Iterable[str] = ()) -> str:
    return ", ".join(hotword_list(wake_phrase, extra))


_SIMPLE: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), r)
    for p, r in (
        (r"\bbusiness[ -]?hub\b", "business hub"),
        (r"\bfocus[ -]?shields?\b", "focus shield"),
        (r"^market done\b", "mark it done"),
        (r"^marks and (\w+) done\b", r"mark send \1 done"),
        (r"\bmarks? it done\b", "mark it done"),
        (r"\bby milk\b", "buy milk"),
        (r"^mark['\u2019]?s\s+(?:e|s)?end\s+(\w+)\s+done\b", r"mark send \1 done"),
        (
            r"^mark['\u2019]?s\s+(?!(?:is|was|has|had|done|report|email|message|call)\b)((?:\w+\s+){1,3}?)done\b",
            r"mark \1done",
        ),
        (r"\b(go(?:ing)? to|at|after|before|to) the jim\b", r"\1 the gym"),
        (
            r"\b(log|start|finish|skip|did|done)\s+(?:my\s+)?jim\b(?=\s+(?:session|workout|class|today|tonight|at\b|\.|$))",
            r"\1 gym",
        ),
        (r"^jim\s+(?=(?:session|workout|class|today|tonight|tomorrow|at \d))", "gym "),
        (r"\bjim\b(?=\s+(?:ho gaya|ho gya|kiya)\b)", "gym"),  # Hinglish "aaj gym ho gaya"
        (r"^tasks? in[.!]?$", "tasks"),  # the one-word command "tasks" (measured: "Task in.")
        # "Jim" for gym in a log: at the start or after log/did/had, then a duration ("Jim for an hour", "Jim 45 minutes", "Jim, an hour and a half")
        (
            r"(^|\blog(?: on)?[ .,]+|\b(?:did|had|done)\s+)jim\b(?=,?\s+(?:for\s+)?(?:\d|an? hour|half an? hour|one hour))",
            r"\1gym",
        ),
        # Hinglish "kal ke liye ..." (kal = tomorrow). The English-only model hears it as "Kalkili AI", "Calkelei", "Kalki Lei",
        # "Calcili", "keelyi", "kee, lei" (measured on the STT suite; a "kal" hotword did not help and cost accuracy elsewhere).
        (r"^(?:kal|cal)\s?[kc][ie]\s?l(?:e[iy]?|i[eya]*|ai)[a-z]*(?:\s+(?:ai|i|et))?(?![a-z])", "tomorrow"),
        (r"^(?:kee|kea)[,\s]*l(?:y|ei|i)[a-z]*(?![a-z])", "tomorrow"),
        # "kal ke liye" at the END of the sentence ("... Kalki liye"), and "tomorrow ke liye" said with a garbled "ke liye"
        (r"\bkalk[ie]\s+l(?:i|ie|iye|iy|ei)\b", "tomorrow"),
        (r"\b(tomorrow|today|parso),?\s+(?:ke\s+liye|k[ie]l[ie]+[ay]+|kaliye|keliye)\b", r"\1"),
        (
            r"\bkal\b",
            "tomorrow",
        ),  # (kal also means yesterday in Hindi: the model asks when the sentence is unclear)
        (r"\bjarvis\b", "Jarvis"),
        (r"\bvitalis\b", "Vitalis"),
        # "lawyer" heard as "liar" after a contact verb, "dal" as "Del" before a dish word
        (r"\b(email|e-mail|call|ping|message|text|meet|ask|pay|brief) the liar\b", r"\1 the lawyer"),
        (r"\bdel(?=\s+(?:rice|chawal|makhani|tadka|fry|roti|khichdi|and rice)\b)", "dal"),
    )
)


def correct_transcript(text: str) -> str:
    """Fix known mishearings (the table above)."""
    if not text:
        return text
    for pat, rep in _SIMPLE:
        text = pat.sub(rep, text)
    return text
