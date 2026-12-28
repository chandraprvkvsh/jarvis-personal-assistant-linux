"""Fuzzy title matching for the fast path ("mark the invoice task done")."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from typing import Any, TypeVar

T = TypeVar("T")
STOP = {
    "the", "my", "a", "an", "task", "reminder", "to", "for", "on", "of", "and", "that", "this", "item", "todo", "up",
}  # fmt: skip


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def _tok_match(q: str, cand: set[str]) -> bool:
    if q in cand:
        return True
    return len(q) >= 4 and any(c.startswith(q) or q.startswith(c) for c in cand if len(c) >= 4)


def score(query: str, title: str) -> float:
    q, t = tokens(query), tokens(title)
    if not q or not t:
        return 0.0
    ts = set(t)
    cover = sum(_tok_match(w, ts) for w in q) / len(q)
    ratio = SequenceMatcher(None, " ".join(q), " ".join(t)).ratio()
    return round(0.65 * cover + 0.35 * ratio, 3)


def rank(query: str, items: Sequence[T], key: Callable[[T], str]) -> list[tuple[float, T]]:
    scored = [(score(query, key(i)), i) for i in items]
    return sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])


def pick(
    query: str, items: Sequence[T], key: Callable[[T], str], *, min_score: float = 0.55
) -> tuple[T | None, list[T]]:
    """Return (unique best match or None, top candidates). Ambiguous or weak matches return None."""
    ranked = rank(query, items, key)
    top: list[Any] = [i for _, i in ranked[:3]]
    if not ranked or ranked[0][0] < min_score:
        return None, top
    if len(ranked) > 1 and ranked[1][0] >= ranked[0][0] - 0.12:
        return None, top
    return ranked[0][1], top
