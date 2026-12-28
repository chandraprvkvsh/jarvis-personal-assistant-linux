"""How stored memories may appear in front of a model on the planner path (the advice path uses agent/context_pack.py).

One rule for both paths (context pack): health and relationship items are ALWAYS summaries or
counts, never their text, even when consent for the category is granted. Consent still decides first: a withheld item is
the placeholder, as before. General, startup and finance items keep their raw text (unchanged).

`planner_view(items, categories, consent)` returns the items to show (private ones removed) and one count line per private
category, in the same words the context pack uses ("2 saved health notes on file; the details stay private"). The text of
a private item is never read here.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from personal_assistant.security import model_audit

PRIVATE = frozenset({"health", "relationship"})  # parity: agent/context_pack.PRIVATE (a test pins them equal)
PRIVATE_REASON = "private_summary"


def count_line(category: str, n: int) -> str:
    return f"{n} saved {category} note{'' if n == 1 else 's'} on file; the details stay private"


def planner_view(
    items: Iterable[Any], categories: dict[int, str], consent: Any
) -> tuple[list[Any], list[str]]:
    """(items to pass on, count lines). `consent` is a ConsentStore. Denied items become the placeholder (audited by
    `gate_memories`); allowed private-category items are only counted (audited as withheld, reason private_summary)."""
    items = list(items)
    allowed = consent.get_all()
    counts: dict[str, int] = {}
    rest: list[Any] = []
    for m in items:
        cat = categories.get(m.id, "general")
        if cat in PRIVATE and allowed.get(cat, False):
            counts[cat] = counts.get(cat, 0) + 1
            model_audit.record("memory", str(m.id), cat, included=False, reason=PRIVATE_REASON)
        else:
            rest.append(m)
    shown = consent.gate_memories(rest, categories)
    return shown, [count_line(c, n) for c, n in sorted(counts.items())]
