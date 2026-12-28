"""No generic advice (the user's requirement): code that checks an answer stands on the user's own
facts, and the one question asked instead when nothing stored bears on the subject. Rules only, no model.

The prompt (agent/prompt.py `RULE_PERSONAL`) asks for this; agent/advise.py calls `stands` on what came back, asks once
more when it does not hold, and shows `ask_instead` when the second answer does not either. Safety, consent and the
output gates are elsewhere and unchanged."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from personal_assistant.agent.manner import BODY, LIFE, LISTEN
from personal_assistant.agent.relevance import key_words, pick

__all__ = [
    "about_the_owner",
    "ask_instead",
    "asks_for_context",
    "nothing_about",
    "nothing_line",
    "only_the_ask",
    "retry_line",
    "stands",
    "tells_enough",
]

TOLD_WORDS = 25  # a question this long brings its own facts
TOLD_STATEMENT = 8  # so does a statement of this many words before it
SHARED_WORDS = 3  # an uncited answer that has this many telling words of one item was built on it
ASK_WORDS = 70  # one sentence on what is missing and one question; longer has tips in it
_ME = re.compile(r"\b(?:i|i'm|i've|i'd|me|my|mine|myself|we|our|us|mujhe|main|mera|meri|mere)\b", re.I)
_CITE = re.compile(r"[\[(]\s*c\d+(?:\s*[,;/]\s*c\d+)*\s*[\])]", re.I)
# a general fact about a habit, the same for everybody: answered as one
_NORM = re.compile(
    r"\bhow (?:much|many|often|long)\b|\b(?:enough|too (?:much|little|many|few)|kaafi|kafi|good for (?:me|you|health)|bad for (?:me|you|health))\b",
    re.I,
)
_LACK = re.compile(
    r"\b(?:i (?:don'?t|do not|can'?t|cannot) (?:have|know|see|find)|i(?:'ve| have) (?:no|nothing|not)|"
    r"nothing (?:is |has been )?(?:saved|stored|logged|recorded|on|about|in)|there(?:'s| is) nothing|no (?:record|note|entry|entries|log)\w*)\b",
    re.I,
)
_FOLLOWS = re.compile(
    r"^\s*+(?:and|so|but|then|ok(?:ay)?|which (?:ones?|of (?:those|these|them)))\b", re.I
)  # goes on with the talk before it
# the people a question may name, by every word for them: "dad" is answered by a memory about "Father"
_PEOPLE: tuple[tuple[str, ...], ...] = (
    ("wife", "husband", "spouse", "partner", "girlfriend", "boyfriend", "fiance", "fiancee", "biwi", "pati", "marriage"),
    ("father", "dad", "papa", "parents", "parent"),
    ("mother", "mom", "mum", "maa", "parents", "parent"),
    ("sister",), ("brother",), ("son", "kids", "children", "child"), ("daughter", "kids", "children", "child"),
    ("cofounder", "co-founder"), ("boss", "manager"), ("mentor",), ("neighbour", "neighbor"), ("roommate", "flatmate"),
)  # fmt: skip
_PERSON = re.compile(
    r"\b(?:my|our) (?:\w+ )?("
    + "|".join(sorted({w for g in _PEOPLE for w in g}, key=len, reverse=True))
    + r")\b",
    re.I,
)
# a name after a word that only goes with a person: "a friend to Karan", "with Karan", not "in Pune" or "about GST"
_NAME = re.compile(r"\b(?:to|with|and|for|from|tell|ask|help|at) ([A-Z][a-z]{2,20})\b(?! ?[A-Z\d])")
_NOT_A_NAME = frozenset(
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September "
    "October November December Christmas Diwali Holi Eid Jarvis Momentum Vitalis Wellbeing Google Slack Python English Hindi India".split()
)  # fmt: skip


def about_the_owner(text: str, how: str, *, habit: bool = False) -> bool:
    """The question is about the user's own work, body or life, so a tip for everybody is no answer. Not when they only
    want to be heard, and not for a general fact about a habit ("is thirty minutes of walking enough")."""
    t = text[:2000].replace("\u2019", "'")
    if how == LISTEN:
        return False
    me = _ME.search(t) is not None
    return me and not _NORM.search(t) if habit else me or how in (LIFE, BODY)


def nothing_about(text: str, items: Iterable[str]) -> list[str]:
    """The people the question names that no item (and so no answer) knows anything of."""
    t = text[:2000]
    known = " ".join(items).lower()
    out: list[str] = []
    for m in _PERSON.finditer(t):
        word = m.group(1).lower()
        names = {w for g in _PEOPLE if word in g for w in g}
        if not any(re.search(rf"\b{re.escape(w)}\b", known) for w in names):
            out.append(f"your {word}")
    for m in _NAME.finditer(t):
        name = m.group(1)
        if name not in _NOT_A_NAME and not re.search(rf"\b{name.lower()}\b", known):
            out.append(name)
    return list(dict.fromkeys(out))[:3]


def tells_enough(text: str) -> bool:
    """The question brings its own facts ("My sister Anu is upset because I missed her exam on Friday and ...")."""
    if len(text.split()) >= TOLD_WORDS:
        return True
    # "The pilot reply will take an hour, not fifteen minutes. What should I drop?"
    return any(
        len(s.split()) >= TOLD_STATEMENT for s in re.findall(r"(?<![^.!?])[^.!?]++[.!](?=\s)", text[:2000])
    )


def nothing_line(unknown: Sequence[str]) -> str:
    """For the prompt: what code already knows is missing."""
    if not unknown:
        return ""
    who = " and ".join(unknown).replace("your ", "the owner's ")
    return f"\n\n(Checked by code: no item mentions {who}.)"


def asks_for_context(answer: str) -> bool:
    """It says what is missing, asks one question, and gives no tips."""
    a = answer.replace("\u2019", "'")
    return _LACK.search(a) is not None and a.count("?") == 1 and len(a.split()) <= ASK_WORDS


def only_the_ask(sentences: Sequence[str]) -> str:
    """What is missing and the question, without a "pattern" borrowed from somebody else that the model put between."""
    return " ".join(s for s in sentences if "?" in s or _LACK.search(s.replace("\u2019", "'")))


def stands(
    answer: str, items: Iterable[str], text: str, *, unknown: Sequence[str] = (), told: Sequence[str] = ()
) -> bool:
    """The answer is built on something the user stored or said, or says what is missing and asks for it."""
    if asks_for_context(answer):
        return True
    if tells_enough(text) or (told and (_FOLLOWS.match(text) or not key_words(text))):
        return True  # the facts are in the user's own words, which the model has in full
    if unknown:
        return False
    if _CITE.search(answer):
        return True
    asked, said = key_words(text), key_words(answer)
    return any(len((key_words(i) - asked) & said) >= SHARED_WORDS for i in [*items, *told])


def retry_line(unknown: Sequence[str]) -> str:
    if unknown:
        who = " and ".join(unknown).replace("your ", "my ")
        return (
            f"Nothing I stored mentions {who}, so those were tips for anybody. Answer again in two sentences only: what "
            "exactly you have nothing on, naming it, then one pointed question. No advice."
        )
    return (
        "That would read the same for a stranger. Answer again from the items that bear on my question: name at least two "
        "facts with their [cN] and tie every step to one of them. If no item bears on it, answer in two sentences only: "
        "what exactly you have nothing on, naming it, then one pointed question. No tips."
    )


def ask_instead(text: str, how: str, unknown: Sequence[str], items: Sequence[str] = ()) -> str:
    """Shown when the model twice gave nothing of the user's own."""
    if unknown:
        who = " or ".join(unknown)
        return f"I can't see anything saved about {who}, so any advice would be a guess. What happened between you most recently?"
    if known := pick(text, items, str, limit=2):
        said = " ".join(k if k.endswith((".", "!", "?")) else f"{k}." for k in known)
        return f"What you have stored on this: {said} What is getting in the way of it right now?"
    if how == BODY:
        return (
            "I can't see anything logged that bears on this, so I would only be giving you tips for anybody. When did it start, and "
            "what were you doing on the days it was worst?"
        )
    if how == LIFE:
        return "I can't see anything saved that bears on this, so I would only be guessing. What happened most recently that made you ask?"
    return (
        "I can't see anything saved that bears on this, so I would only be giving you tips for anybody. What is the last time this "
        "came up, and what got in the way?"
    )
