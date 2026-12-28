"""Citation-bound dates on the planner path.

A model reading a task list invented dates ("overdue since Monday" for a task due tomorrow). Two guards:

- `annotate(data, today)`: the tool result the model sees carries today's local date and weekday, and every item with a
  `due_date` also gets its weekday and its distance from today, so the model has nothing to work out itself.
- `ground_reply(text, sources, today)`: every sentence of the reply that names a date (an ISO date, "today"/"tomorrow"/"yesterday", a weekday, "overdue") must name only dates that are in this turn's tool results
  (for "overdue": some returned due date before today). Ungrounded sentences are dropped and the grounded list of what
  the tools returned is appended. Sentences with no date are left alone.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

from personal_assistant import sentences

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DAY_MON = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b", re.I)
_MON_DAY = re.compile(rf"\b({_MON})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I)
_REL = re.compile(r"\b(today|tomorrow|yesterday|tonight|overdue|aaj|kal)\b", re.I)
_WD = re.compile(r"\b(" + "|".join(WEEKDAYS) + r")\b", re.I)
_SENT = sentences.SPLITTER  # "Dec. 24" stays in one sentence
DUE_KEYS = ("due_date", "date", "target_date")
HEADER = "From the Planner:"


def _month(tok: str) -> int:
    t = tok.lower()[:3]
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(t))


def _nearest(today: date, month: int, day: int) -> date | None:
    """A written date without a year: the one nearest to today (last year, this year or next)."""
    best: date | None = None
    for y in (today.year - 1, today.year, today.year + 1):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if best is None or abs((d - today).days) < abs((best - today).days):
            best = d
    return best


def claims(sentence: str, today: date) -> tuple[set[date], set[str], bool]:
    """(dates named, weekday names, overdue named). 'kal' is either yesterday or tomorrow: both are accepted."""
    out: set[date] = set()
    for y, mo, d in _ISO.findall(sentence):
        try:
            out.add(date(int(y), int(mo), int(d)))
        except ValueError:
            out.add(date.min)  # an impossible date is never grounded
    for d, mo in _DAY_MON.findall(sentence):
        x = _nearest(today, _month(mo), int(d))
        out.add(x or date.min)
    for mo, d in _MON_DAY.findall(sentence):
        x = _nearest(today, _month(mo), int(d))
        out.add(x or date.min)
    overdue = False
    for w in _REL.findall(sentence):
        w = w.lower()
        if w in ("today", "tonight", "aaj"):
            out.add(today)
        elif w == "tomorrow":
            out.add(today + timedelta(days=1))
        elif w == "yesterday":
            out.add(today - timedelta(days=1))
        elif w == "overdue":
            overdue = True
    wds = {w.lower() for w in _WD.findall(sentence)}
    return out, wds, overdue


def _items(obj: Any, acc: list[dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        if any(isinstance(obj.get(k), str) and _ISO.fullmatch(obj[k][:10] or "") for k in DUE_KEYS):
            acc.append(obj)
        for v in obj.values():
            _items(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _items(v, acc)


def _due(item: dict[str, Any]) -> date | None:
    for k in DUE_KEYS:
        v = item.get(k)
        if isinstance(v, str):
            try:
                return date.fromisoformat(v[:10])
            except ValueError:
                continue
    return None


def source_items(sources: list[str]) -> list[dict[str, Any]]:
    acc: list[dict[str, Any]] = []
    for s in sources:
        try:
            _items(json.loads(s), acc)
        except ValueError:
            continue
    seen: set[tuple[str, str]] = set()
    out = []
    for it in acc:
        key = (str(it.get("title", "")), str(_due(it)))
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _words(d: date, today: date) -> str:
    n = (d - today).days
    rel = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(n)
    if rel is None:
        rel = f"{-n} days overdue" if n < 0 else f"in {n} days"
    elif n < 0:
        rel += ", overdue"
    return f"{WEEKDAYS[d.weekday()].capitalize()} {d.isoformat()} ({rel})"


def grounded_list(items: list[dict[str, Any]], today: date, limit: int = 10) -> str:
    parts = []
    for it in sorted(items, key=lambda i: _due(i) or date.max)[:limit]:
        d = _due(it)
        if d is not None:
            parts.append(f"{str(it.get('title', 'item'))[:120]}: due {_words(d, today)}")
    return f"{HEADER} " + "; ".join(parts) + "." if parts else ""


def ground_reply(text: str, sources: list[str], today: date) -> tuple[str, bool]:
    items = source_items(sources)
    if not items:
        return text, False
    dates = {d for d in (_due(i) for i in items) if d is not None}
    weekdays = {WEEKDAYS[d.weekday()] for d in dates}
    any_overdue = any(d < today for d in dates)
    kept: list[str] = []
    dropped = 0
    for s in _SENT.split(text.strip()):
        named, wds, overdue = claims(s, today)
        kal = re.search(r"\bkal\b", s, re.I) is not None
        bad = {d for d in named if d not in dates}
        if kal and ({today + timedelta(days=1), today - timedelta(days=1)} & dates):
            bad = set()
        ok = not bad and wds <= weekdays and (not overdue or any_overdue)
        if ok:
            kept.append(s)
        else:
            dropped += 1
    if not dropped:
        return text, False
    lst = grounded_list(items, today)
    return " ".join([*kept, lst]).strip(), True


def annotate(data: Any, today: date) -> dict[str, Any]:
    """Wrap a Planner tool result's data with today's date; each item with a due date gets its weekday and offset."""

    def walk(obj: Any) -> Any:
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        if isinstance(obj, dict):
            new = {k: walk(v) for k, v in obj.items()}
            d = _due(obj)
            if d is not None:
                new["due_weekday"] = WEEKDAYS[d.weekday()].capitalize()
                new["days_from_today"] = (d - today).days
            return new
        return obj

    return {
        "today": today.isoformat(),
        "today_weekday": WEEKDAYS[today.weekday()].capitalize(),
        "items": walk(data),
        "note": "Use only these exact dates. days_from_today < 0 means overdue.",
    }
