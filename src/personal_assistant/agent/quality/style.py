"""Answer style rules applied after the model: no privacy noise on unrelated questions, and one
concrete next step taken from the user's own data when the model gave none.

The re-test ended 9 of 15 advice answers with "I left out N private items because of your privacy settings." on
questions that had nothing to do with health or relationships ("how do I balance fundraising and product work?").
The line now appears only when the question touches a withheld category (or the answer has almost nothing to go on),
still once per conversation and category; "What I used" under every answer keeps listing what was withheld.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from personal_assistant.security.injection import TITLE_NOTE, reads_as_instruction

__all__ = [
    "TITLE_NOTE",
    "reads_as_instruction",
    "privacy_line_wanted",
    "has_next_step",
    "first_task",
    "ensure_next_step",
    "flatten",
]

_TOUCHES = {
    "health": re.compile(
        r"\b(?:health|sleep|slept|tired|energy|exercise|gym|workout|weight|diet|food|eat|mood|stress|anxious|sick|ill|"
        r"pain|doctor|medic\w*|symptom\w*|body|run|running|wellbeing|well-being|burn ?out|exhaust\w*)\b",
        re.I,
    ),
    "relationship": re.compile(
        r"\b(?:partner|wife|husband|girlfriend|boyfriend|relationship|date night|anniversary|family|friends?|"
        r"together|personal life|mum|mom|mother|dad|father|parents?|sister|brother|kids?|son|daughter)\b",
        re.I,
    ),
}
_NEXT = re.compile(
    r"\?\s*$|\bnext step\b|^(?:start|send|finish|block|book|call|draft|move|push|skip|take|begin|tackle|rest|sleep|"
    r"reply|renew|prepare|fix|cut|drop|clear|go|keep|protect|say|schedule|plan|focus|pick|spend|use|write|ask|"
    r"try|put|set|open|do|get|make|aim|leave|wrap|close)\b|\b(?:i'?d|i would|i suggest|i recommend)\b",
    re.I,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_THEN = re.compile(r"^(?:then|first|after that|so)\b", re.I)
_TASK = re.compile(r"^Open task: (.{2,200}?)(?: \(due [^)]*\))?$")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_CITE = re.compile(r"[\[(]\s*c\d+(?:\s*[,;/]\s*c\d+)*\s*[\])]", re.I)


def privacy_line_wanted(question: str, withheld: Iterable[str], *, health_q: bool, thin: bool) -> bool:
    """Say "I left out N private items" only when it can matter for this question."""
    cats = set(withheld)
    if thin:
        return True
    if health_q and "health" in cats:
        return True
    return any(c in cats and rx.search(question) for c, rx in _TOUCHES.items())


def has_next_step(answer: str) -> bool:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", _CITE.sub("", answer)) if s.strip()]
    return any(_NEXT.search(s) or _THEN.search(s) for s in sents)


def first_task(items: Sequence[Any]) -> tuple[str, str] | None:
    """(title, cid) of the open task in the pack with the earliest due date (undated last). A title that is worded as
    an order to the assistant is never picked: it is the user's data, not a step the assistant suggests."""
    best: tuple[str, str, str] | None = None
    for it in items:
        if getattr(it, "source", "") != "momentum":
            continue
        text = str(getattr(it, "text", ""))
        m = _TASK.match(text)
        if not m or reads_as_instruction(m.group(1)):
            continue
        d = _ISO.search(text)
        key = d.group(0) if d else "9999-99-99"
        if best is None or key < best[0]:
            best = (key, m.group(1).strip(), str(getattr(it, "cid", "")))
    return (best[1], best[2]) if best else None


def ensure_next_step(answer: str, items: Sequence[Any], max_sentences: int = 0) -> str:
    """Append one concrete step from the user's own tasks when the answer has no step or question. When the answer is
    already at the sentence cap (`max_sentences`), the step replaces its last sentence, so the cap still holds."""
    if not answer.strip() or has_next_step(answer):
        return answer
    t = first_task(items)
    if t is None:
        return answer
    title, cid = t
    base = answer.rstrip()
    sents = [x for x in _SENT_SPLIT.split(base) if x]
    if max_sentences and len(sents) >= max_sentences:
        base = " ".join(sents[: max_sentences - 1])
    # the title is the user's own label, shown as a quotation, never as the assistant's instruction
    shown = title.replace('"', "'")
    return f'{base} Next step: start your task "{shown}"' + (f" [{cid}]." if cid else ".")


_MD_EMPH = re.compile(r"(\*\*|__)(.+?)\1")
_MD_BULLET = re.compile(r"^[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]+")
_MD_HEAD = re.compile(r"^[ \t]*#{1,6}[ \t]*")


def flatten(text: str) -> str:
    """Planner answers as plain sentences (re-test, 7 of 40 answers were markdown lists). Bold markers and
    headings go; list items become sentences on one line. Text without markdown is returned unchanged."""
    if not re.search(r"\*\*|__|^[ \t]*(?:[-*•]|\d{1,2}[.)]|#{1,6})[ \t]", text, re.M):
        return text
    out: list[str] = []
    for line in text.splitlines():
        s = _MD_EMPH.sub(r"\2", _MD_HEAD.sub("", _MD_BULLET.sub("", line))).strip()
        if not s:
            continue
        if not re.search(r"[.!?:;]$", s):
            s += "."
        out.append(s)
    return " ".join(out).replace("**", "")
