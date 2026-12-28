"""What the Planner (Momentum) holds beyond the open lists: the whole standing context, projects, why a goal matters, paused
and finished goals and tasks, blocks of other days, captures, reviews and reminders.

Read-only fixed SELECTs on the tables and columns of `ALLOWED`; only rows that share a word with the question are
returned. Each row keeps its own category: a captured note about health or a person is private like any other."""

from __future__ import annotations

import re
from typing import Any

from personal_assistant.adapters.sqlite_ro import SourceDb, Unavailable
from personal_assistant.agent.relevance import pick

__all__ = ["ALLOWED", "find", "read_all", "recent_reviews"]

MOST = 2000
CHARS = 400
# table -> (columns, order, label, day column, the rows the open lists already give)
_READ: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("context_sections", "id,section,body", "id", "Standing context", "", ""),
    ("goals", "id,statement,why,target_date,status", "id DESC", "Goal", "target_date", "status='active' AND why IS NULL"),
    ("projects", "id,title,outcome,done_definition,status", "id DESC", "Project", "", ""),
    ("tasks", "id,title,next_action,due_date,status,completed_utc", "id DESC", "Task", "due_date", "status='active'"),
    ("time_blocks", "id,title,start_local,status", "start_local DESC", "Time block", "start_local", ""),
    ("reminders", "id,title,fire_local,active", "id DESC", "Reminder", "fire_local", ""),
    ("captures", "id,raw_text", "id DESC", "Captured note", "", ""),
    ("reviews", "id,type,period_start,reflection,summary", "period_start DESC", "Review", "period_start", ""),
)  # fmt: skip
ALLOWED: dict[str, frozenset[str]] = {t: frozenset(c.split(",")) for t, c, *_ in _READ}
_TEXT = (
    "statement",
    "title",
    "why",
    "outcome",
    "done_definition",
    "next_action",
    "raw_text",
    "reflection",
    "summary",
)


def _t(v: Any, n: int = CHARS) -> str:
    return " ".join(str(v or "").split())[:n]


def _row_text(label: str, day: str, r: dict[str, Any]) -> str:
    said = "; ".join(dict.fromkeys(x for c in _TEXT if (x := _t(r.get(c)))))
    state = str(r.get("status") or "")
    if r.get("active") == 0:
        state = "over"
    notes = [state] if state and state != "active" else []
    if day and r.get(day):
        notes.append(_t(r[day], 16).replace("T", " "))
    return f"{label}: {said}" + (f" ({', '.join(notes)})" if notes else "")


def _passages(body: str) -> list[str]:
    return [p for x in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", body) if (p := _t(x))]


def read_all(db: SourceDb) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for table, cols, order, label, day, skip in _READ:
        try:
            db.require(table, ALLOWED[table])
        except Unavailable:
            continue  # this Planner does not have the table or the column
        where = f" WHERE NOT ({skip})" if skip else ""
        for raw in db.rows(f"SELECT {cols} FROM {table}{where} ORDER BY {order} LIMIT {MOST}"):  # noqa: S608 - fixed names
            r = dict(raw)
            if table == "context_sections":
                sec = _t(r["section"], 20)
                out += [
                    {"id": f"{table}:{r['id']}:{i}", "text": f"{label}, {sec}: {p}", "section": sec}
                    for i, p in enumerate(_passages(str(r["body"] or "")))
                ]
                continue
            out.append({"id": f"{table}:{r['id']}", "text": _row_text(label, day, r), "section": ""})
    return out


def recent_reviews(rows: list[dict[str, Any]], most: int = 2) -> list[dict[str, Any]]:
    """The newest reviews that say something: how the user's weeks went bears on most questions about their work, though
    it rarely shares a word with them. Ids start with "recent:" so that other questions can leave them out."""
    got = [r for r in rows if str(r["id"]).startswith("reviews:") and len(str(r["text"]).split()) > 5]
    return [{**r, "id": f"recent:{r['id']}"} for r in got[:most]]


def find(rows: list[dict[str, Any]], question: str, limit: int) -> list[dict[str, Any]]:
    """The rows that share a word with the question; a row's own label ("Task") does not count."""

    def words(r: dict[str, Any]) -> str:
        return str(r["text"]).split(":", 1)[-1]

    seen: dict[str, dict[str, Any]] = {}
    for r in pick(question, rows, words, limit=limit * 4):
        seen.setdefault(
            words(r).split(" (")[0].strip().lower(), r
        )  # a repeated reminder or block is one thing
    return list(seen.values())[:limit]
