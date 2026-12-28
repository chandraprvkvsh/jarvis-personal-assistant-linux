"""When an advice answer is worth the thinking model.

Everything uses the model of the settings, a "-nothink" one. Its "-think" twin on the same server reasons first (5 s and
some 350 tokens on a quiet server, more on a busy one), so it is asked only for the advice answer itself, and only when
1. the user asks to think it through ("think this through", "think carefully", "take your time"),
2. the question is a choice with several things weighed in it: a decision form, 30 words or more, three factors, or
3. an answer failed its checks, or was advice for anybody, so agent/advise.py asks once more.
Never for routing, quick answers, the planner or a safety check. No twin, or a failed call: the usual model answers.
Rules on the user's words only; this decides no safety question and every answer passes the same gates."""

from __future__ import annotations

import re

FAST, THINK = "-nothink", "-think"
MAX_TOKENS = 6000  # reasoning counts against it: with the usual few hundred the answer never starts
TIMEOUT_S = 60.0
MIN_WORDS, MIN_FACTORS = 30, 3

_ASKED = re.compile(
    r"\bthink (?:(?:it|this|that|things?|my options|the options) )?(?:through|over)\b(?! (?:the|my) (?:notes?|list)\b)"
    r"|\bthink (?:(?:about (?:it|this|that)|it|this) )?(?:hard|harder|deeply|carefully|longer|step by step)\b"
    r"|\btake your time\b|\b(?:deep|careful|proper) think\b|\breason (?:it|this|that) (?:out|through)\b",
    re.I,
)
# "I need to think it through", "I can't think it through": the user's own thinking, not a request
_OWN = re.compile(
    r"\b(?:i|we|he|she|they)(?:'ll|'d|'ve)?(?: \w+(?:'t)?){0,3} (?:to )?(?:think|take)\b[^.?!]{0,20}"
    r"\b(?:through|over|hard|harder|deeply|carefully|longer)\b",
    re.I,
)
_CHOICE = re.compile(
    r"\bshould (?:i|we)\b|\bhelp me (?:decide|choose|weigh)\b|\btrade-?offs?\b|\bpros and cons\b|\btorn between\b"
    r"|\bcan'?t decide\b|\bwould it be (?:smarter|better|wiser)\b|\b(?:better|smarter|wiser) to\b",
    re.I,
)
_FACTOR = re.compile(
    r"\b(?:but|because|although|though|however|while|whereas|unless|if|since|also|plus|on the other hand|and (?:i|my|we|our|the))\b|\d+",
    re.I,
)


def twin(model: str) -> str | None:
    """The thinking model beside `model`, or None when it has none."""
    return model[: -len(FAST)] + THINK if model.endswith(FAST) else None


def asked_for(text: str) -> bool:
    t = text[:2000].replace("\u2019", "'")
    return _ASKED.search(_OWN.sub(" ", t)) is not None


def many_sided(text: str) -> bool:
    t = text[:2000].replace("\u2019", "'")
    return (
        len(t.split()) >= MIN_WORDS
        and _CHOICE.search(t) is not None
        and len(_FACTOR.findall(t)) >= MIN_FACTORS
    )


def wanted(text: str) -> bool:
    return asked_for(text) or many_sided(text)
