"""Which stored records belong to a question: words in common, or the subject the question is about. Pure code, no model.

The three apps can hold thousands of records and an answer has room for a few. A record that shares neither a word nor
a subject with the question is left out, so nothing private reaches a model only because it exists."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import TypeVar

__all__ = ["key_words", "pick", "search_query", "subjects"]

T = TypeVar("T")
MAX_QUESTION = 2000
MAX_SEARCH = 300
_STOP = frozenset(
    """a about advice after again all also always am an and any anything are as ask at away be because been before being best
    but by can could did do does doing done don else ever every feel feeling find for from get give go going good got had
    has have having he help her here him his how i if im in into is it its jarvis just keep know last let life like made
    make many may maybe me might more most much must my need never new no not now of ok on one only or other our out over
    people please put really right said same say see she should show so some something still such take tell than thanks that the
    their them then there these they thing things think this those through time to today tomorrow tonight too try up us
    use very want was way we week well were what when where which while who why will with without work would yes
    yesterday yet you your
    """.split()
)
_WORD = re.compile(r"[^\W_]{2,}")
# subject -> how a question names it; the names are Project Wellbeing's own domains (its Life Context documents)
_SUBJECTS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(rf"\b(?:{words})\b", re.I))
    for name, words in (
        ("relationships", r"wife|husband|partner|girlfriend|boyfriend|spouse|fianc[eé]e?|marriage|married|relationships?|dating|"
                          r"anniversary|friends?|friendships?|lonely|loneliness|breakup|biwi|pati|dost"),
        ("family", r"family|mother|mom|mum|father|dad|parents?|sister|brother|son|daughter|kids?|children|in-laws|maa|papa"),
        ("career", r"careers?|jobs?|promotion|boss|manager|resign\w*|salary|senior role"),
        ("business", r"business|startup|company|co-?founder|founder"),
        ("goals", r"goals?|ambitions?|ambitious|resolutions?"),
        ("aspirations", r"aspirations?|dreams?|legacy|purpose|potential|calling"),
        ("health", r"health|healthy|sleep\w*|slept|tired|energy|stress\w*|anxi\w+|mood|burn(?:ed|t)? ?out|burnout"),
        ("fitness", r"fitness|gym|exercis\w+|workouts?|runs?|running|yoga|training"),
        ("finances", r"finances?|financial|money|savings?|debts?|loans?|invest(?:ing|ments?)?|budget"),
        ("habits", r"habits?|routines?|smoking|scrolling|phone"),
        ("productivity", r"productiv\w+|procrastinat\w+|distract\w+|focus"),
        ("learning", r"learn(?:ing)?|study(?:ing)?|courses?|books?|reading"),
        ("values", r"values?|integrity|principles?"),
        ("decision-principles", r"decid(?:e|ing)|decisions?|principles?"),
        ("personality", r"personality|introvert\w*|extrovert\w*|temper"),
        ("current-challenges", r"challenges?|struggl\w+|stuck|problems?|worried|overwhelmed"),
        ("spirituality", r"spiritual\w*|religio\w+|pray\w*|meditat\w+|faith"),
        ("philosophy", r"philosoph\w+|meaning"),
        ("preferences", r"preferences?|prefer"),
        ("about-me", r"about me|who am i|myself"),
    )
)  # fmt: skip


def _stem(w: str) -> str:
    for end, keep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(end) and len(w) - len(end) >= 4 and not w.endswith("ss"):
            return w[: -len(end)] + keep
    return w


def key_words(text: str) -> set[str]:
    """The words of `text` that say what it is about, with plain endings taken off."""
    low = text.lower().replace("\u2019", "'").replace("'s", " ")
    return {_stem(w) for w in _WORD.findall(low) if w not in _STOP and not w.isdigit()}


def subjects(question: str) -> frozenset[str]:
    q = question[:MAX_QUESTION]
    return frozenset(name for name, rx in _SUBJECTS if rx.search(q))


def search_query(question: str, most: int = 12) -> str:
    """The question's own words joined with "or" (PostgreSQL's web search syntax); "" when there are none."""
    seen = dict.fromkeys(
        w
        for w in _WORD.findall(question[:MAX_QUESTION].lower())
        if len(w) > 2 and w not in _STOP and not w.isdigit()
    )
    out = ""
    for w in list(seen)[:most]:
        longer = f"{out} or {w}" if out else w
        if (
            len(longer) > MAX_SEARCH
        ):  # Wellbeing refuses a longer search, and with it everything else that was asked
            break
        out = longer
    return out


def pick(
    question: str,
    rows: Iterable[T],
    text: Callable[[T], str],
    *,
    subject: Callable[[T], str | None] = lambda _r: None,
    limit: int,
) -> list[T]:
    """The rows that share a word (or a subject) with the question, best first. The order given breaks ties, so callers
    pass the most important or the newest first."""
    words, about = key_words(question[:MAX_QUESTION]), subjects(question)
    scored: list[tuple[int, int, T]] = []
    for i, r in enumerate(rows):
        n = 2 * len(words & key_words(text(r))) + (1 if about and subject(r) in about else 0)
        if n:
            scored.append((-n, i, r))
    scored.sort(key=lambda x: x[:2])
    return [r for _n, _i, r in scored[:limit]]
