"""Tracker data for the /ops dashboard: turns the ops cards (label/value strings) into numbers the charts need.

Parsing is defensive: every field is optional and a card that is not ok contributes nothing. Series that no
adapter provides yet (14-day distraction minutes, habit streaks) are None, and the page says so instead of
inventing data. In `pa serve --fake` the same shape comes from `fixtures.fake_tracker`.
"""

from __future__ import annotations

import ast
import json
import re
from datetime import date, datetime
from typing import Any

from personal_assistant.config import user_tz

_RATIO = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
_DAYS = re.compile(r"^\s*(-?\d+)\s+days?(?:\s+ago)?\s*$")
_BLOCK = re.compile(r"^\s*(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})\s*$")


def _items(card: dict[str, Any] | None) -> list[Any]:
    if not card or card.get("state") == "unavailable":
        return []
    return list(card.get("rows") or [])


def _num(text: Any) -> float | None:
    try:
        return float(str(text).strip().split()[0])
    except (ValueError, IndexError):
        return None


def parse_stages(items: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Pipeline stages (name, count) and the other facts. Accepts numeric rows or a dict written as text."""
    stages: list[dict[str, Any]] = []
    facts: list[dict[str, str]] = []
    for it in items:
        label, value = str(it.label), it.value
        parsed: Any = None
        if isinstance(value, str) and value.strip().startswith("{"):
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(value)
                    break
                except (ValueError, SyntaxError):
                    continue
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                n = _num(v)
                if n is not None:
                    stages.append({"name": str(k).replace("_", " "), "count": int(n)})
            continue
        n = _num(value) if value is not None else None
        if n is not None and label.lower() not in {"follow-ups", "followups", "leads", "overdue follow-ups"}:
            stages.append({"name": label.replace("_", " "), "count": int(n)})
        elif value is not None:
            facts.append({"label": label, "value": str(value)})
    return stages, facts


def parse_pace(items: list[Any]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        m = _RATIO.match(str(it.value or ""))
        if m:
            done, target = float(m.group(1)), float(m.group(2))
            out.append(
                {"key": str(it.label).replace("_", " "), "done": done, "target": target, "pace": it.detail}
            )
    return out


def parse_timeline(today: list[Any], reminders: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for it in today:
        label = str(it.label)
        if label.startswith("Block: "):
            m = _BLOCK.match(str(it.value or ""))
            rows.append(
                {
                    "kind": "block",
                    "title": label[7:],
                    "start": m.group(1) if m else None,
                    "end": m.group(2) if m else None,
                    "link": it.link,
                }
            )
        elif label.lower().startswith("pending proposals"):
            rows.append(
                {"kind": "proposal", "title": label, "start": None, "detail": it.value, "link": it.link}
            )
        else:
            rows.append(
                {
                    "kind": "task",
                    "title": label,
                    "start": None,
                    "due": it.value,
                    "detail": it.detail,
                    "link": it.link,
                }
            )
    for it in reminders:
        when = str(it.value or "")
        m = re.search(r"(\d{1,2}:\d{2})", when)
        rows.append(
            {
                "kind": "reminder",
                "title": str(it.label),
                "start": m.group(1) if m else None,
                "when": when,
                "detail": it.detail,
                "link": it.link,
            }
        )
    rows.sort(key=lambda r: (r["start"] is None, r["start"] or "", r["kind"]))
    return rows


def parse_goals(items: list[Any], today: date) -> list[dict[str, Any]]:
    goals = []
    for it in items:
        left = None
        if it.value:
            try:
                left = (date.fromisoformat(str(it.value)[:10]) - today).days
            except ValueError:
                left = None
        goals.append(
            {"statement": str(it.label), "target_date": it.value, "days_left": left, "progress": None}
        )
    return goals


def parse_fellowship(items: list[Any]) -> dict[str, Any] | None:
    for it in items:
        m = _DAYS.match(str(it.value or ""))
        text = str(it.value or "")
        if m:
            days = int(m.group(1)) * (-1 if "ago" in text else 1)
        elif text.strip() == "today":
            days = 0
        elif text.strip() == "1 day":
            days = 1
        else:
            continue
        return {"label": str(it.label), "days": days, "date": (it.detail or "").split(" ")[0] or None}
    return None


def build_tracker(cards: list[dict[str, Any]], now: int) -> dict[str, Any]:
    by_id = {c["id"]: c for c in cards}
    today = datetime.fromtimestamp(now, user_tz()).date()
    stages, facts = parse_stages(_items(by_id.get("pipeline")))
    return {
        "source": "live",
        "generated_utc": now,
        "today": today.isoformat(),
        "timeline": parse_timeline(_items(by_id.get("today")), _items(by_id.get("reminders"))),
        "pipeline": {"stages": stages, "facts": facts},
        "pace": parse_pace(_items(by_id.get("focus"))),
        "goals": parse_goals(_items(by_id.get("goals")), today),
        "fellowship": parse_fellowship(_items(by_id.get("fellowship"))),
        "distraction": None,
        "habits": None,
        "states": {c["id"]: {"state": c["state"], "reason": c.get("reason")} for c in cards},
        "links": {c["id"]: c.get("link") for c in cards},
    }
