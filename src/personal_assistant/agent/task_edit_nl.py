"""Changing a task's priority, said in plain words: "make the pitch deck high priority", "mark the login bug
as urgent", "lower the priority of clean the garage", "pitch deck ko high priority kar do".

Rules only, no model. A match is a `momentum.set_task_priority` proposal whose task is looked up in the user's own
list by the router (`lookup="task"`); an unknown or ambiguous name is asked about and nothing is queued. The word
"priority" (or urgent / important / critical) has to be said: "set the volume to low" is not a task edit.

Regexes are linear (anchored, bounded repeats); the router caps the input length.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from personal_assistant.agent.router import Match

MAX_CHARS = 300
_LEVELS = {
    "high": 1, "higher": 1, "top": 1, "highest": 1, "urgent": 1, "important": 1, "critical": 1,
    "medium": 2, "normal": 2, "regular": 2,
    "low": 3, "lower": 3, "lowest": 3,
    "1": 1, "2": 2, "3": 3,
}  # fmt: skip
_LEVEL = r"(high|higher|top|highest|medium|normal|regular|low|lower|lowest)"
_FLAG = r"(urgent|important|critical)"
_NAME = r"(.{2,120}?)"
_RULES: tuple[tuple[re.Pattern[str], int | None], ...] = (
    # "make / mark / set / flag X [as|to|a] high priority"
    (re.compile(rf"^(?:make|mark|set|flag|tag|bump|move|raise|put)\s{{1,3}}{_NAME}\s{{1,3}}(?:(?:up\s{{1,3}})?(?:as|to|at|a|an)\s{{1,3}})?(?:the\s{{1,3}})?{_LEVEL}[- ]priority$", re.I), None),
    # "mark X as urgent"
    (re.compile(rf"^(?:make|mark|flag|tag)\s{{1,3}}{_NAME}\s{{1,3}}(?:as\s{{1,3}})?{_FLAG}$", re.I), None),
    # "set / change the priority of X to high"
    (re.compile(rf"^(?:set|change|update|make|raise|lower|bump)\s{{1,3}}(?:the\s{{1,3}})?priority\s{{1,3}}(?:of|for|on)\s{{1,3}}{_NAME}\s{{1,3}}(?:to|as)\s{{1,3}}(?:{_LEVEL}|{_FLAG})$", re.I), None),
    # "set priority of X to 1", "... to p3"
    (re.compile(rf"^(?:set|change|update|make)\s{{1,3}}(?:the\s{{1,3}})?priority\s{{1,3}}(?:of|for|on)\s{{1,3}}{_NAME}\s{{1,3}}(?:to|as)\s{{1,3}}p?([123])$", re.I), None),
    # "bump X to p1", "make X a P2", "set X to priority 3"
    (re.compile(rf"^(?:make|mark|set|flag|tag|bump|move|raise|lower|drop|put)\s{{1,3}}{_NAME}\s{{1,3}}(?:to|as|at|a)\s{{1,3}}(?:p|priority\s{{1,3}})([123])$", re.I), None),
    # "raise / lower the priority of X"
    (re.compile(rf"^(?:raise|bump|increase|up)\s{{1,3}}(?:the\s{{1,3}})?priority\s{{1,3}}(?:of|for|on)\s{{1,3}}{_NAME}$", re.I), 1),
    (re.compile(rf"^(?:lower|drop|reduce|decrease)\s{{1,3}}(?:the\s{{1,3}})?priority\s{{1,3}}(?:of|for|on)\s{{1,3}}{_NAME}$", re.I), 3),
    # "prioritise X", "deprioritize X"
    (re.compile(rf"^prioriti[sz]e\s{{1,3}}{_NAME}$", re.I), 1),
    (re.compile(rf"^de-?prioriti[sz]e\s{{1,3}}{_NAME}$", re.I), 3),
    # Hinglish: "X ko high priority kar do", "X ki priority high kar do"
    (re.compile(rf"^{_NAME}\s{{1,3}}ko\s{{1,3}}{_LEVEL}\s{{1,3}}priority\s{{1,3}}(?:karo|kar\s{{1,3}}do|kardo|kar\s{{1,3}}dena|bana\s{{1,3}}do|banado|rakho|rakh\s{{1,3}}do)$", re.I), None),
    (re.compile(rf"^{_NAME}\s{{1,3}}ki\s{{1,3}}priority\s{{1,3}}{_LEVEL}\s{{1,3}}(?:karo|kar\s{{1,3}}do|kardo|kar\s{{1,3}}dena|bana\s{{1,3}}do|banado|rakho|rakh\s{{1,3}}do)$", re.I), None),
)  # fmt: skip
_PRONOUN = frozenset(
    {
        "it",
        "that",
        "this",
        "them",
        "those",
        "this one",
        "that one",
        "everything",
        "all",
        "ye",
        "yeh",
        "isko",
        "usko",
    }
)
_NOT_A_TASK = re.compile(r"^(?:a|an|me|us|some|any|all|every|each|both|sure|my day|today|tomorrow)\b", re.I)
_LEAD = frozenset({"the", "my", "our"})
_TAIL = frozenset({"task", "todo", "to-do", "item", "one"})


def _query(name: str) -> str:
    words = name.strip(" ,.:;-'\"").split()
    while words and words[0].lower() in _LEAD:
        words.pop(0)
    while words and words[-1].lower() in _TAIL:
        words.pop()
    return " ".join(words)


def match(text: str) -> Match | None:
    """A `momentum.set_task_priority` Match (task still to be looked up), or None when this is not a priority change."""
    from personal_assistant.agent.router import Match

    t = " ".join(text.split()).strip(" .!")
    if not t or len(t) > MAX_CHARS or t.endswith("?"):
        return None
    for rx, fixed in _RULES:
        m = rx.match(t)
        if m is None:
            continue
        level = fixed
        if level is None:
            word = next((g for g in m.groups()[1:] if g), "")
            level = _LEVELS.get(word.lower(), 1 if word else None)
        q = _query(m.group(1))
        if level is None or not q or q.lower() in _PRONOUN or _NOT_A_TASK.match(q):
            return None
        return Match(
            "momentum.set_task_priority", {"priority": level}, "set_priority", lookup="task", query=q
        )
    return None
