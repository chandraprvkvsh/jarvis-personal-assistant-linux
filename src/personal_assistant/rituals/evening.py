"""Evening review: a short summary of the day from COUNTS, three open questions, the user's own answers.

Sources are injected like the weekly review's (`source id -> async callable(query) -> raw`); only small whole numbers
are read, so titles, notes and window names never reach the summary. Nothing here calls a model, creates a task or counts
days: the optional "tomorrow top 3" only PROPOSES tasks (the user confirms each one through the quick-action path).

Table `rit_evenings` is migration 15 (data/db.py `SCHEMA_V15`); the same DDL still runs before a write
(idempotent) for a connection that was never migrated, and reads on a database without it return nothing. Private-tagged
answers (health, relationship) are stored but never spoken, put in the digest or shown to a model. Coverage: `pa rituals
forget NAME` deletes answers that name the person, the per-person export lists them, `purge(days)` /
`pa rituals evening purge --days N` deletes old evenings, and whole-database backups carry the table.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, time, timedelta
from typing import Any

from personal_assistant.data.db import now as now_utc
from personal_assistant.proactive import templates
from personal_assistant.proactive.wording import is_calm
from personal_assistant.rituals.models import RitualError, clean_category, clean_text
from personal_assistant.rituals.week import FOCUS_SKIP, SAFE, _focus, _int, _momentum

Source = Callable[[str], Awaitable[Any]]
QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("well", templates.EVENING_Q_WELL, "general"),
    ("open", templates.EVENING_Q_OPEN, "startup"),
    ("letgo", templates.EVENING_Q_LETGO, "general"),
)
KEYS = tuple(q[0] for q in QUESTIONS)
ALL_KEYS = (*KEYS, "top3")
CARRY_MAX = 120
TIMEOUT_S = 4.0
TOP3 = 3
QUICK_TASK = "POST /api/v1/console/quick/task"

_DDL = """
CREATE TABLE IF NOT EXISTS rit_evenings(day TEXT NOT NULL, question TEXT NOT NULL, text TEXT NOT NULL CHECK(length(text)<=1000),
  category TEXT NOT NULL CHECK(category IN('health','relationship','startup','finance','general')),
  created_utc INTEGER NOT NULL, PRIMARY KEY(day, question));
"""


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _reminders(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out = {k: v for k in ("handled", "total") if (v := _int(raw.get(k))) is not None}
    return out


def _activity(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    m = _int(raw.get("active_minutes"))
    return {"active_minutes": m} if m else {}


_NORMALISE: dict[str, Callable[[Any], dict[str, int]]] = {
    "momentum": _momentum, "focus_shield": _focus, "reminders": _reminders, "activitywatch": _activity,
}  # fmt: skip


class Evenings:
    def __init__(
        self, conn: sqlite3.Connection, clock: Callable[[], datetime], today: Callable[[], date]
    ) -> None:
        self.conn, self.clock, self.today = conn, clock, today

    # ---- storage
    def _ensure(self) -> None:
        self.conn.execute(_DDL.strip().rstrip(";"))

    def _q(self, sql: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        try:
            return self.conn.execute(sql, args).fetchall()
        except sqlite3.OperationalError:  # table not created yet, or a read-only database without it
            return []

    # ---- facts and summary
    async def _fetch(self, sid: str, fn: Source) -> tuple[str, dict[str, int] | None]:
        try:
            return sid, _NORMALISE[sid](await asyncio.wait_for(fn("evening review"), TIMEOUT_S))
        except Exception:  # a source must never take the review down
            return sid, None

    def _count_today(self, sql: str) -> int:
        start = datetime.combine(self.today(), time(), tzinfo=self.clock().tzinfo)
        rows = self._q(sql, (int(start.timestamp()), int((start + timedelta(days=1)).timestamp())))
        return int(rows[0][0]) if rows else 0

    def _summary(self, facts: dict[str, Any], down: list[str]) -> str:
        parts: list[str] = []
        m = facts.get("momentum") or {}
        if m:
            bits = []
            if "finished" in m:
                bits.append(f"{_plural(m['finished'], 'task')} finished")
            if "open" in m:
                bits.append(f"{m['open']} still open")
            parts.append("Planner: " + ", ".join(bits) + ".")
        r = facts.get("reminders") or {}
        if "handled" in r:
            parts.append(
                f"Reminders: {r['handled']} of {r['total']} handled."
                if "total" in r
                else f"Reminders: {r['handled']} handled."
            )
        a = facts.get("activitywatch") or {}
        if a.get("active_minutes"):
            h, mm = divmod(a["active_minutes"], 60)
            parts.append(f"Time at the computer today: {h} h {mm:02d} min.")
        f = {k: v for k, v in (facts.get("focus_shield") or {}).items() if k not in FOCUS_SKIP}
        if f:
            parts.append("Focus shield: " + ", ".join(f"{k} {v}" for k, v in f.items()) + ".")
        logged = []
        if facts.get("decisions_logged"):
            logged.append(_plural(facts["decisions_logged"], "decision") + " logged")
        if facts.get("notes_added"):
            logged.append(_plural(facts["notes_added"], "note") + " added")
        if logged:
            parts.append("You " + " and ".join(logged) + " today.")
        if not parts:
            parts.append(templates.EVENING_LITTLE_DATA)
        if down:
            parts.append(
                "These sources could not be reached: " + ", ".join(d.replace("_", " ") for d in down) + "."
            )
        return " ".join(parts)

    async def start(self, sources: Mapping[str, Source] | None = None) -> dict[str, Any]:
        """Today's summary and questions. Read-only: nothing is written; answers are given with `answer`."""
        wanted = [(s, f) for s, f in (sources or {}).items() if s in _NORMALISE]
        fetched = await asyncio.gather(*(self._fetch(s, f) for s, f in wanted))
        facts: dict[str, Any] = {}
        down: list[str] = []
        for sid, data in fetched:
            if data is None:
                down.append(sid)
            elif data:
                facts[sid] = data
        facts["decisions_logged"] = self._count_today(
            "SELECT COUNT(*) FROM rit_decisions WHERE created_utc>=? AND created_utc<?"
        )
        facts["notes_added"] = self._count_today(
            "SELECT COUNT(*) FROM memories WHERE origin='user' AND deleted_utc IS NULL AND created_utc>=? AND created_utc<?"
        )
        day = self.today().isoformat()
        return {
            "day": day, "summary": self._summary(facts, down), "facts": facts, "down": down,
            "questions": [{"key": k, "text": t} for k, t, _ in QUESTIONS],
            "answers": self._answers(day), "top3_hint": templates.EVENING_TOP3,
        }  # fmt: skip

    # ---- answers
    def _answers(self, day: str) -> dict[str, dict[str, str]]:
        return {
            r["question"]: {"text": r["text"], "category": r["category"]}
            for r in self._q("SELECT question,text,category FROM rit_evenings WHERE day=?", (day,))
        }

    def _put(self, question: str, body: str, cat: str) -> None:
        self._ensure()
        self.conn.execute(
            "INSERT INTO rit_evenings(day,question,text,category,created_utc) VALUES(?,?,?,?,?) "
            "ON CONFLICT(day,question) DO UPDATE SET text=excluded.text, category=excluded.category, created_utc=excluded.created_utc",
            (self.today().isoformat(), question, body, cat, now_utc()),
        )

    def answer(self, question: str, text: str, category: str | None = None) -> dict[str, Any]:
        if question not in KEYS:
            raise RitualError("question must be one of: " + ", ".join(KEYS))
        body = clean_text(text, 1000, "answer")
        default = next(c for k, _, c in QUESTIONS if k == question)
        self._put(question, body, clean_category(category, default))  # private only when the user tags it
        return self.last()

    def top3(self, titles: list[str]) -> dict[str, Any]:
        """Keep the user's tomorrow list and PROPOSE one task per line. Never creates a task: each proposal must be
        confirmed by the user through the quick-action route."""
        if not isinstance(titles, list) or not titles:
            raise RitualError("give at least one thing for tomorrow")
        clean = [clean_text(t, 200, "item") for t in titles[:TOP3]]
        self._put("top3", "; ".join(clean), "general")
        due = (self.today() + timedelta(days=1)).isoformat()
        return {
            "proposals": [{"title": t, "due": due, "needs_confirm": True, "via": QUICK_TASK} for t in clean],
            "saved": self.last(),
        }

    def last(self) -> dict[str, Any]:
        rows = self._q("SELECT MAX(day) d FROM rit_evenings")
        day = rows[0]["d"] if rows and rows[0]["d"] else None
        if day is None:
            return {"day": None, "answers": {}}
        return {"day": day, "answers": self._answers(day)}

    def purge(self, days: int) -> int:
        """Delete evenings older than `days` days (by the evening's own date). 0 keeps everything. Returns rows deleted."""
        n = int(days)
        if n <= 0:
            return 0
        cutoff = (self.today() - timedelta(days=n)).isoformat()
        try:
            return int(self.conn.execute("DELETE FROM rit_evenings WHERE day<?", (cutoff,)).rowcount or 0)
        except sqlite3.OperationalError:  # no table (a database that was never migrated)
            return 0

    def answered_today(self) -> bool:
        return bool(self._q("SELECT 1 FROM rit_evenings WHERE day=? LIMIT 1", (self.today().isoformat(),)))

    def history(self, days: int = 7, *, model_safe: bool = False) -> list[dict[str, Any]]:
        n = max(1, min(int(days), 30))
        out = []
        for r in self._q("SELECT DISTINCT day FROM rit_evenings ORDER BY day DESC LIMIT ?", (n,)):
            ans = self._answers(r["day"])
            hidden = 0
            if model_safe:
                kept = {q: a for q, a in ans.items() if a["category"] in SAFE}
                hidden, ans = len(ans) - len(kept), kept
            out.append({"day": r["day"], "answers": ans, "withheld": hidden})
        return out

    def carry_over(self, on: date | None = None) -> str | None:
        """Yesterday's 'still open' line in the user's own words: general/startup only, calm, at most 120 characters."""
        y = ((on or self.today()) - timedelta(days=1)).isoformat()
        a = self._answers(y).get("open")
        if not a or a["category"] not in SAFE:
            return None
        text = " ".join(a["text"].split())
        if len(text) > CARRY_MAX:
            text = text[: CARRY_MAX - 1].rstrip() + "…"
        return text if is_calm(text) else None

    def due_prompt_key(self, now: datetime, enabled: bool, hhmm: str) -> str | None:
        if not enabled or self.answered_today():
            return None
        h, _, m = hhmm.partition(":")
        if now.hour * 60 + now.minute < int(h) * 60 + int(m):
            return None
        return f"evening:{now.date().isoformat()}"
