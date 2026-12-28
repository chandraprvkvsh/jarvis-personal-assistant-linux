"""Weekly review: a short plain-words summary of the week from COUNTS, three questions, the user's own answers.

Sources are injected like the context pack's (`source id -> async callable(query) -> raw`); anything that is not a small
whole number is ignored, so titles, window names and notes never reach the summary. No model is involved.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, time, timedelta
from typing import Any

from personal_assistant.data.db import now as now_utc
from personal_assistant.rituals.models import RitualError, clean_category, clean_text

Source = Callable[[str], Awaitable[Any]]
QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("worked", "What worked this week?", "general"),
    ("drained", "What drained you this week?", "general"),
    ("commitment", "What is the one commitment you make for next week?", "startup"),
)
KEYS = tuple(q[0] for q in QUESTIONS)
SAFE = ("general", "startup")
TIMEOUT_S = 4.0
_LABEL = re.compile(r"^[a-z][a-z0-9_ ]{0,30}$")
LABELS = {"momentum": "planner", "focus_shield": "focus shield", "balance": "balance"}


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 99_999 else None


def _count(raw: Mapping[str, Any], *keys: str) -> int | None:
    for k in keys:
        v = raw.get(k)
        if isinstance(v, list):
            return min(len(v), 99_999)
        n = _int(v)
        if n is not None:
            return n
    return None


def _momentum(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out = {
        "finished": _count(raw, "completed_count", "completed"),
        "open": _count(raw, "open_count", "tasks"),
        "stale": _count(raw, "stale_count"),
    }
    return {k: v for k, v in out.items() if v is not None}


# The status body's bookkeeping is not a fact about the user's day ("Focus shield: schema version 1, inbox
# unread 1" was read out at the start of the evening review).
FOCUS_SKIP = frozenset({"schema version", "inbox unread", "generated utc", "date", "days left"})


def _focus(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    flat = {k: v for k, v in raw.items() if not isinstance(v, Mapping)}
    nested = raw.get("counts")
    if isinstance(nested, Mapping):
        flat.update(nested)
    out: dict[str, int] = {}
    for k, v in flat.items():
        label = str(k).replace("_", " ").lower()
        n = _int(v)
        if n and _LABEL.match(label) and label not in FOCUS_SKIP:
            out[label] = n
    return dict(list(out.items())[:6])


def _balance(raw: Any) -> dict[str, int]:
    """Planner Balance rows for the startup and general areas only; body and relationship rows stay private."""
    week = getattr(raw, "week", raw)
    out: dict[str, int] = {}
    for r in list(getattr(week, "rows", None) or [])[:12]:
        if getattr(r, "category", None) in SAFE and getattr(r, "available", True):
            done, target = _int(getattr(r, "done", None)), _int(getattr(r, "target", None))
            label = str(getattr(r, "metric", "")).replace("_", " ").lower()
            if done is not None and _LABEL.match(label):
                out[label] = done
                if target:
                    out[f"{label} target"] = target
    return out


_NORMALISE: dict[str, Callable[[Any], dict[str, int]]] = {
    "momentum": _momentum,
    "focus_shield": _focus,
    "balance": _balance,
}


def week_start_of(d: date) -> str:
    return (d - timedelta(days=d.weekday())).isoformat()


class WeekReviews:
    def __init__(
        self, conn: sqlite3.Connection, clock: Callable[[], datetime], today: Callable[[], date]
    ) -> None:
        self.conn, self.clock, self.today = conn, clock, today

    def current_start(self) -> str:
        return week_start_of(self.today())

    # ---- facts and summary
    async def _fetch(self, sid: str, fn: Source) -> tuple[str, dict[str, int] | None]:
        try:
            raw = await asyncio.wait_for(fn("weekly review"), TIMEOUT_S)
            return sid, _NORMALISE[sid](raw)
        except Exception:  # a source must never take the review down
            return sid, None

    def _last_commitment(self, week_start: str) -> str | None:
        r = self.conn.execute(
            "SELECT a.text FROM rit_week_answers a JOIN rit_week_reviews v ON v.id=a.review_id "
            "WHERE a.question='commitment' AND a.category IN ('general','startup') AND v.week_start<? "
            "ORDER BY v.week_start DESC LIMIT 1",
            (week_start,),
        ).fetchone()
        return str(r["text"]) if r else None

    def _decisions_logged(self, week_start: str) -> int:
        start = datetime.combine(date.fromisoformat(week_start), time(), tzinfo=self.clock().tzinfo)
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM rit_decisions WHERE created_utc>=?", (int(start.timestamp()),)
            ).fetchone()[0]
        )

    def _summary(self, facts: dict[str, Any], down: list[str], last: str | None) -> str:
        parts: list[str] = []
        m = facts.get("momentum") or {}
        if m:
            bits = []
            if "finished" in m:
                bits.append(f"{m['finished']} task{'' if m['finished'] == 1 else 's'} finished")
            if "open" in m:
                bits.append(f"{m['open']} still open")
            if "stale" in m:
                bits.append(f"{m['stale']} waiting over 14 days")
            parts.append("Planner: " + ", ".join(bits) + ".")
        for sid, label in (("focus_shield", "Focus shield"), ("balance", "Balance")):
            f = facts.get(sid) or {}
            if f:
                parts.append(f"{label}: " + ", ".join(f"{k} {v}" for k, v in f.items()) + ".")
        n = facts.get("decisions_logged") or 0
        if n:
            parts.append(f"You logged {n} decision{'' if n == 1 else 's'} in your journal.")
        if not parts:
            parts.append("I have little data for this week from my sources.")
        if down:
            parts.append(
                "These sources could not be reached: " + ", ".join(LABELS.get(d, d) for d in down) + "."
            )
        if last:
            parts.append(f"Last week you committed to: {last}")
        return " ".join(parts)

    def _answers(self, review_id: int) -> dict[str, Any]:
        return {
            a["question"]: {"text": a["text"], "category": a["category"]}
            for a in self.conn.execute("SELECT * FROM rit_week_answers WHERE review_id=?", (review_id,))
        }

    def _view(self, r: sqlite3.Row) -> dict[str, Any]:
        facts = json.loads(r["facts_json"])
        answers = self._answers(r["id"])
        return {
            "id": r["id"], "week_start": r["week_start"], "summary": r["summary"], "facts": facts,
            "down": facts.get("down", []), "answers": answers,
            "questions": [{"key": k, "text": t} for k, t, _ in QUESTIONS],
        }  # fmt: skip

    async def start(self, sources: Mapping[str, Source] | None, *, persist: bool = True) -> dict[str, Any]:
        """Today's review for this week. With `persist=False` nothing is written (read-only callers)."""
        ws = self.current_start()
        row = self.conn.execute("SELECT * FROM rit_week_reviews WHERE week_start=?", (ws,)).fetchone()
        if row is not None and row["summary"]:
            return self._view(row)
        wanted = [(s, f) for s, f in (sources or {}).items() if s in _NORMALISE]
        fetched = await asyncio.gather(*(self._fetch(s, f) for s, f in wanted))
        facts: dict[str, Any] = {}
        down: list[str] = []
        for sid, data in fetched:
            if data is None:
                down.append(sid)
            elif data:
                facts[sid] = data
        facts["decisions_logged"] = self._decisions_logged(ws)
        facts["down"] = down
        summary = self._summary(facts, down, self._last_commitment(ws))
        if not persist:
            return {
                "id": None, "week_start": ws, "summary": summary, "facts": facts, "down": down, "answers": self._answers(row["id"]) if row else {},
                "questions": [{"key": k, "text": t} for k, t, _ in QUESTIONS],
            }  # fmt: skip
        if row is None:
            self.conn.execute(
                "INSERT INTO rit_week_reviews(week_start,facts_json,summary,created_utc) VALUES(?,?,?,?)",
                (ws, json.dumps(facts), summary, now_utc()),
            )
        else:
            self.conn.execute(
                "UPDATE rit_week_reviews SET facts_json=?, summary=? WHERE id=?",
                (json.dumps(facts), summary, row["id"]),
            )
        return self._view(
            self.conn.execute("SELECT * FROM rit_week_reviews WHERE week_start=?", (ws,)).fetchone()
        )

    # ---- answers
    def _ensure(self) -> int:
        ws = self.current_start()
        self.conn.execute(
            "INSERT OR IGNORE INTO rit_week_reviews(week_start,facts_json,summary,created_utc) VALUES(?,?,?,?)",
            (ws, "{}", "", now_utc()),
        )
        return int(
            self.conn.execute("SELECT id FROM rit_week_reviews WHERE week_start=?", (ws,)).fetchone()["id"]
        )

    def answer(self, question: str, text: str, category: str | None = None) -> dict[str, Any]:
        if question not in KEYS:
            raise RitualError("question must be one of: " + ", ".join(KEYS))
        body = clean_text(text, 1000, "answer")
        default = next(c for k, _, c in QUESTIONS if k == question)
        cat = clean_category(category, default)  # relationship / health only when the user tags it
        rid = self._ensure()
        self.conn.execute(
            "INSERT INTO rit_week_answers(review_id,question,text,category,created_utc) VALUES(?,?,?,?,?) "
            "ON CONFLICT(review_id,question) DO UPDATE SET text=excluded.text, category=excluded.category, created_utc=excluded.created_utc",
            (rid, question, body, cat, now_utc()),
        )
        return self._view(self.conn.execute("SELECT * FROM rit_week_reviews WHERE id=?", (rid,)).fetchone())

    def has_commitment(self) -> bool:
        return (
            self.conn.execute(
                "SELECT 1 FROM rit_week_answers a JOIN rit_week_reviews v ON v.id=a.review_id "
                "WHERE v.week_start=? AND a.question='commitment'",
                (self.current_start(),),
            ).fetchone()
            is not None
        )

    def history(self, weeks: int = 4, *, model_safe: bool = False) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT v.* FROM rit_week_reviews v WHERE EXISTS(SELECT 1 FROM rit_week_answers a WHERE a.review_id=v.id) "
            "ORDER BY v.week_start DESC LIMIT ?",
            (max(1, min(int(weeks), 12)),),
        ).fetchall()
        out = []
        for r in rows:
            v = self._view(r)
            hidden = 0
            if model_safe:
                kept = {q: a for q, a in v["answers"].items() if a["category"] in SAFE}
                hidden = len(v["answers"]) - len(kept)
                v["answers"] = kept
            v["withheld"] = hidden
            v.pop("facts", None)
            out.append(v)
        return out
