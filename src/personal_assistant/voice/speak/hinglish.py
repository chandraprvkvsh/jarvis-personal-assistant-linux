"""Hinglish command words as the English-only Whisper writes them, mapped back (no extra model, no added latency).

Measured on synthetic speech (Kokoro Hindi voices reading Devanagari Hinglish, English voices reading the romanised
text): base.en writes "karo" as Caro / Caroe / Carole /
Careau / Karrow / Karu, "band karo" as Bandkaro / Bandh Karo, "planner" as Planar, "vitalis" as Why Talis /
Vaitalis, "voicelog kholo" as Marmar colloe / Mermer Colo, and "sab chal raha hai kya" as Subchal rahahekya.

Every rule needs Hinglish context (a command verb next to the karo family, a service name next to kholo, the
whole utterance for "sab chal ..."), so English such as "Call Carol", "the planar graph" or "the colo facility"
is left alone. Rules were derived from three of the six test voices; the other three are the held-out check.
"""

from __future__ import annotations

import re

_KARO = r"(?:[ck]a+r+(?:o|oe|ow|rrow|row|eau|ole|u|ot)|karo)"
_VERB = r"(?:start|band|bandh|bund|chalu|chalo|chaloo|on|off|add|ad|air|done|mark|stop)"
_SERVICE = (
    r"(?:planner|planar|vitalis|why talis|vaitalis|voicelog|marmar|mermer|work app|work ab|search|wellbeing)"
)
_KHOLO = r"(?:kholo|kolo|colo|colloe|colleau|cholo|khulo)"

_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), r)
    for p, r in (
        # the whole "is everything running" in Hinglish, heard as one or two made-up words
        (r"^\s*s[au]b[- ]?[cj]h?al[- ]?r[eao]h?a\S*(?:[- ]\S+)?\s*[?.!]?\s*$", "sab chal raha hai kya"),
        # merged verb + karo: Bandkaro, Chalucaro, Adcaro, aircaro
        (rf"\b(band|bandh|chalu|chalo|ad|add|air)[- ]?{_KARO}(?=[\s?.!,]*$)", r"\1 karo"),
        # verb, then the karo family at the end of the utterance
        (rf"\b({_VERB})\s+{_KARO}(?=[\s?.!,]*$)", r"\1 karo"),
        (r"\b(?:bandh|bund)\s+karo\b", "band karo"),
        (r"\b(?:chalo|chaloo)\s+karo\b", "chalu karo"),
        (r"\b(?:ad|air)\s+karo\b", "add karo"),
        # service names, only before a Hinglish verb
        (r"\bplanar(?=\s+(?:start|chalu|band|stop|kholo)\b)", "planner"),
        (r"\b(?:why talis|vaitalis)(?=\s+(?:start|chalu|band|stop|kholo)\b)", "Vitalis"),
        (r"\b(?:marmar|mermer)(?=\s+(?:kholo|start|band|chalu))", "voicelog"),
        (r"\bwork ab(?=\s+(?:band|start|chalu|kholo)\b)", "work app"),
        (r"\bmermecolo\b", "voicelog kholo"),
        # kholo after a service name, at the end
        (rf"\b({_SERVICE})\s+{_KHOLO}(?=[\s?.!,]*$)", r"\1 kholo"),
    )
)


def fix_hinglish(text: str) -> str:
    """Map the measured mishearings of Hinglish command words back; anything else is returned unchanged."""
    if not text:
        return text
    out = text
    for pat, rep in _RULES:
        out = pat.sub(rep, out)
    if out != text:
        # a rule may leave the service spelled as heard before kholo ("Marmar kholo"): one more pass settles it
        for pat, rep in _RULES:
            out = pat.sub(rep, out)
    return out


# Hindi function words the English model writes out as heard ("karo", "hai", "kal", "mera"). Two different ones in a
# transcript mean the speaker probably spoke Hinglish: the multilingual reading is then asked for even when the
# English model sounded sure ("Kalkili task air karo invois bijna hai." at avg_logprob -0.67).
_HINGLISH_WORDS = frozenset(
    {
        "hai", "hain", "karo", "kardo", "karna", "karni", "kal", "liye", "mera", "meri", "mere", "mujhe", "kya", "aaj",
        "baje", "subah", "shaam", "yaad", "dilana", "dilao", "bhejna", "bharna", "jaana", "jana", "hona", "chahiye",
        "nahi", "nahin", "abhi", "wala", "wali", "kaise", "kitne", "kitna", "batao", "dikhao", "raha", "rahi",
    }
)  # fmt: skip


def looks_hinglish(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return len(words & _HINGLISH_WORDS) >= 2
