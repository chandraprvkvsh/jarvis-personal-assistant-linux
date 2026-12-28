"""Fuzzy repair of a mis-heard command verb at the start of a spoken request.

Speech recognition turns a short verb into a near word: "add a task ..." -> "at a task ...", "log 20 minutes" -> "Look 20
minutes". The first word is replaced by a command verb only when all of these hold:

- the first word is a known confusion of that verb, or close to it by spelling (rapidfuzz ratio >= 75, 3+ letters);
- the words as heard do NOT match the fast-path router;
- the repaired words DO match it (a Match, not a question back).

So ordinary speech ("at the meeting ...", "look at my calendar", "had lunch with Asha") is never changed, and a repair
can only turn a sentence the router ignored into one of its own commands; the command still goes through the same
approval rules as typed text. No model, no added latency beyond two router calls on a miss.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from difflib import SequenceMatcher


def _difflib_ratio(a: str, b: str) -> float:
    return 100.0 * SequenceMatcher(None, a, b).ratio()


_ratio: Callable[[str, str], float]
try:  # rapidfuzz is in the voice extra; difflib keeps the same rule without it
    from rapidfuzz.fuzz import ratio as _rf_ratio

    _ratio = _rf_ratio
except ImportError:  # pragma: no cover - exercised only without the voice extra
    _ratio = _difflib_ratio


VERBS = ("add", "log", "mark", "remind", "snooze", "remember")
# measured mishearings (Kokoro voices through faster-whisper base.en / small.en)
CONFUSIONS = {
    "at": "add", "ad": "add", "and": "add", "had": "add", "odd": "add", "aad": "add", "added": "add",
    "lock": "log", "look": "log", "lug": "log", "blog": "log", "logue": "log", "lag": "log",
    "rewind": "remind", "remained": "remind", "remain": "remind", "rimind": "remind",
}  # fmt: skip
_FIRST = re.compile(r"^(\s*)([A-Za-z']+)(\b.*)$", re.S)


def _route(text: str) -> object | None:
    from personal_assistant.agent import router

    try:
        return router.route(text)
    except Exception:  # noqa: BLE001 - a router error never breaks speech
        return None


def _candidates(word: str) -> list[str]:
    w = word.lower()
    if w in VERBS:
        return []
    out = [CONFUSIONS[w]] if w in CONFUSIONS else []
    if len(w) >= 3:
        out += [v for v in VERBS if v not in out and _ratio(w, v) >= 75]
    return out


def repair_command(text: str) -> str:
    """The text with its first word replaced by a command verb when only that makes it a router command; else unchanged."""
    m = _FIRST.match(text or "")
    if not m:
        return text
    lead, word, rest = m.groups()
    if word.lower() == "loga" and rest.strip(" .,!?"):
        # "log a five kilometre run" written "Loga 5 km run." ("loga" is no English word)
        return f"{lead}{word[:3]} a{rest}"
    if word.lower() == "logger" and re.match(r"\s{1,3}\d", rest):
        # voice 80, g01: the same words written "Logger 5km run.". Only before an amount: "logger config" is a thing
        return f"{lead}{word[:3]} a{rest}"
    if word.lower() in {"atta", "adda", "ata"} and re.match(r"\s{1,3}(?:task|reminder|note)\b", rest, re.I):
        return f"{lead}Add a{rest}"  # "add a task to fix the login bug" written "Atta task to ..." (2 of 2)
    cands = _candidates(word)
    if not cands or _route(text) is not None:
        return text
    from personal_assistant.agent.router import Match

    for verb in cands:
        fixed = f"{lead}{verb}{rest}"
        if isinstance(_route(fixed), Match):
            return fixed
    return text
