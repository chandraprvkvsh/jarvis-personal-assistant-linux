"""A precomputed "state of the week" line and ranking nudges for the advice pack.

The model was asked to weigh "am I overcommitted?" from five task titles and had to count and date them itself; it
invented weekdays ("due Sunday" for a Monday task) and counts. The line below gives the counts, the oldest overdue
item and the next three with their weekdays, computed here from the Planner's rows, so the model only phrases them.

Ranking: the week line is listed last, so existing citation ids do not move; a plug-in row about money (a runway or cash
figure) is left out of a question that is not about money and shares no word with it, so "should I skip
the gym?" is not answered with the runway.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEK_LAST = -5.0
_MONEY = re.compile(
    r"\b(?:money|cash|runway|burn|fund\w*|raise|raising|invest\w*|seed|round|hire|hiring|salary|salaries|cost|costs|"
    r"spend\w*|budget|afford|revenue|price|pricing|risk|lakh|crore|payroll|bank)\b",
    re.I,
)


def _due(t: Mapping[str, Any]) -> date | None:
    try:
        return date.fromisoformat(str(t.get("due_date") or "")[:10])
    except ValueError:
        return None


def _title(t: Mapping[str, Any]) -> str:
    return " ".join(str(t.get("title") or "").split())[:120]


def _when(d: date, today: date) -> str:
    n = (d - today).days
    rel = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(n) or (
        f"in {n} days" if n > 0 else f"{-n} days ago"
    )
    return f"{WEEKDAYS[d.weekday()]} {d.isoformat()}, {rel}"


def summary_line(tasks: Sequence[Mapping[str, Any]], today: date) -> str:
    """Counts and the next items, or '' when there are no open tasks."""
    rows = [(d, t) for t in tasks if isinstance(t, Mapping) and _title(t) for d in [_due(t)]]
    if not rows:
        return ""
    dated = sorted(((d, t) for d, t in rows if d is not None), key=lambda p: p[0])
    late = [(d, t) for d, t in dated if d < today]
    week = [(d, t) for d, t in dated if 0 <= (d - today).days <= 7]
    today_n = sum(1 for d, _ in dated if d == today)
    undated = sum(1 for d, _ in rows if d is None)
    bits = [
        f"{len(rows)} open tasks",
        f"{len(late)} overdue",
        f"{today_n} due today",
        f"{len(week)} due in the next 7 days",
    ]
    if undated:
        bits.append(f"{undated} with no date")
    out = "Week at a glance (planner): " + ", ".join(bits) + "."
    if late:
        d, t = late[0]
        out += f" Oldest overdue: {_title(t)} (due {_when(d, today)})."
    nxt = [f"{_title(t)} (due {_when(d, today)})" for d, t in week[:3]]
    if nxt:
        out += " Next due: " + "; ".join(nxt) + "."
    return out


def bonus(source: str, ref: str) -> float:
    """Score adjustment: the week line goes after every other item (it summarises the tasks above it), so the other
    items keep the citation ids and the order they had earlier."""
    return WEEK_LAST if source == "momentum" and ref == "week" else 0.0


def off_topic(
    source: str, text: str, question_words: set[str], question: str, item_sources: Sequence[str]
) -> bool:
    """A money row from an item source (a runway plug-in) on a question that is not about money and shares no word."""
    if source not in item_sources or not _MONEY.search(text) or _MONEY.search(question):
        return False
    words = {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}
    return not (words & question_words)
