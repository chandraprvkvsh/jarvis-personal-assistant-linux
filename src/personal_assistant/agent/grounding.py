"""Runtime guard: the values a LOW-risk write carries must come from the user's request (or what the tools showed this
turn), not from the model's imagination. A model once logged a 50 minute gym session for "log my lunch".

`ungrounded(tool, args, utterance, context)` returns the offending fields (empty = fine). It checks
- every number in the arguments (minutes, estimates, amounts; ids are exempt: tools validate them) against the numbers in
  the request, spoken as digits ("45"), words ("forty five"), durations ("an hour", "half an hour", "1.5 hours",
  "ek ghanta") or in `context` (earlier user messages and tool results of this turn);
- a few enumerated values that have an obvious spoken cue (focus_shield.log_life kind: gym / partner_time, stored by the
  work app as relationship_time);
- memory.remember: the request itself must ask to remember or keep something.
Names and free-text titles are not checked: paraphrase is normal there and a false alarm costs more than it saves.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

# Optional metadata the model likes to invent. Dropping it is enough: the write still carries what the user said.
DROPPABLE: dict[str, frozenset[str]] = {
    "momentum.add_task": frozenset({"estimate_min"}),
    "momentum.mark_done": frozenset({"actual_min"}),
}

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "panch": 5, "chhe": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
}  # fmt: skip
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_HOUR = re.compile(r"\b(?:hours?|hrs?|ghant(?:a|e|on)|ghanta)\b", re.I)
_HALF = re.compile(r"\b(?:half|aadha|adha|aadhe)\b", re.I)
_QUARTER = re.compile(r"\bquarter\b", re.I)
_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_K = re.compile(
    r"((?<!\d)\d++(?:\.\d++)?)\s*+k\b", re.I
)  # `(?<!\d)`: a digit run is scanned once, not per digit
_CUES = {
    "gym": re.compile(
        r"\b(?:gym|workout|work out|exercis\w*|lift\w*|training|fitness|weights|cardio|run|ran|swim\w*|yoga)\b",
        re.I,
    ),
    "relationship_time": re.compile(r"\b(?:girlfriend|girl friend|gf|partner|wife|date|babe)\b", re.I),
}
_CUES["partner_time"] = _CUES["relationship_time"]
_LIFE_TOOLS = {"focus_shield.log_life"}
# memory.remember is a side effect the model reaches for when it is lost ("remind me about it" -> eleven invented facts).
# It is only grounded when the user's own words ask to keep something.
_REMEMBER_CUE = re.compile(
    r"\b(?:remember|don'?t forget|do not forget|keep (?:that |this |it )?in mind|keep track|note (?:that|this|down)|make a note|save (?:that|this|it)|"
    r"memori[sz]e|from now on|going forward|my preference|i prefer|yaad|dhyan rakh\w*)\b",
    re.I,
)


def _word_numbers(text: str) -> set[float]:
    out: set[float] = set()
    toks = re.findall(r"[a-z]+", text.lower())
    i = 0
    while i < len(toks):
        t = toks[i]
        val: float | None = None
        if t in _TENS:
            val = _TENS[t]
            if i + 1 < len(toks) and toks[i + 1] in _UNITS and 0 < _UNITS[toks[i + 1]] < 10:
                val += _UNITS[toks[i + 1]]
                i += 1
        elif t in _UNITS:
            val = _UNITS[t]
        if val is not None:
            if i + 1 < len(toks) and toks[i + 1] == "hundred":
                val *= 100
                i += 1
            out.add(float(val))
        elif t == "hundred":
            out.add(100.0)
        i += 1
    return out


def grounded_numbers(texts: Iterable[str]) -> set[float]:
    text = " ".join(texts)
    nums: set[float] = set()
    for m in _NUM.findall(text):
        try:
            nums.add(float(m.replace(",", "")))
        except ValueError:
            continue
    for m in _K.findall(text):
        nums.add(float(m) * 1000)
    nums |= _word_numbers(text)
    if _HOUR.search(text):
        nums.add(60.0)
        for n in list(nums):
            nums.add(n * 60)
            nums.add((n + 0.5) * 60)
        if _HALF.search(text):
            nums.add(30.0)
            nums.add(90.0)
        if _QUARTER.search(text):
            nums.add(15.0)
            nums.add(45.0)
    if _HALF.search(text):
        nums.add(30.0)
    if _QUARTER.search(text):
        nums.add(15.0)
    return nums


def _numbers_in(args: Any, path: str = "") -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    if isinstance(args, dict):
        for k, v in args.items():
            if k == "id" or str(k).endswith("_id"):
                continue
            out += _numbers_in(v, str(k))
    elif isinstance(args, list):
        for v in args:
            out += _numbers_in(v, path)
    elif isinstance(args, (int, float)) and not isinstance(args, bool):
        out.append((path, float(args)))
    return out


def _fmt(v: float) -> str:
    return str(int(v)) if v == int(v) else str(v)


def ungrounded(tool: str, args: dict[str, Any], utterance: str, context: Iterable[str] = ()) -> list[str]:
    texts = [utterance, *context]
    have = grounded_numbers(texts)
    bad = [f"{k}={_fmt(v)}" for k, v in _numbers_in(args) if not any(abs(v - h) < 1e-6 for h in have)]
    if tool == "memory.remember" and not _REMEMBER_CUE.search(utterance):
        bad.append("memory=not asked for")
    if tool == "console.start":  # the service must come from the user's own words, never from a tool result
        from personal_assistant.agent.console_nl import grounds_service

        if not grounds_service(str(args.get("service") or "all"), utterance):
            bad.append("service=not named by the user")
    if tool in _LIFE_TOOLS:
        kind = str(args.get("kind") or "")
        cue = _CUES.get(kind)
        if cue is not None and not any(cue.search(t) for t in texts):
            bad.append(f"kind={kind}")
    return bad


def droppable(tool: str, bad: list[str]) -> bool:
    ok = DROPPABLE.get(tool, frozenset())
    return bool(bad) and all(b.split("=", 1)[0] in ok for b in bad)


_EN_UNITS = {
    "zero": 0, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}  # fmt: skip
_STATED_DIGITS = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


def stated_numbers(text: str) -> set[float]:
    """The numbers a piece of prose STATES: digits, and English number words from two up. No derived values (no hour
    multiples) and no "one" (a pronoun), so it can be compared with `grounded_numbers` of the sources an answer must rest on."""
    out: set[float] = set()
    for m in _STATED_DIGITS.findall(text):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            continue
    toks = re.findall(r"[a-z]+", text.lower())
    i = 0
    while i < len(toks):
        t = toks[i]
        val: float | None = None
        if t in _TENS:
            val = float(_TENS[t])
            if i + 1 < len(toks) and toks[i + 1] in _EN_UNITS and 0 < _EN_UNITS[toks[i + 1]] < 10:
                val += _EN_UNITS[toks[i + 1]]
                i += 1
        elif t in _EN_UNITS:
            val = float(_EN_UNITS[t])
        if val is not None:
            if i + 1 < len(toks) and toks[i + 1] == "hundred":
                val *= 100
                i += 1
            out.add(val)
        elif t == "hundred":
            out.add(100.0)
        i += 1
    return out
