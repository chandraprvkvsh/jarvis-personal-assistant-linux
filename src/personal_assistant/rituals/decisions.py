"""Pre-mortem prompts and the decision journal with outcome review (calibration).

A pre-mortem stores the decision, the failure reasons the OWNER gives and a check-back date. A decision stores the
options, the user's confidence (1..99 %) and a check-back date; on review the user records whether it worked.
Calibration is plain counts per confidence bucket: no model, no scoring of anyone but the user's own forecasts.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from personal_assistant.data.db import audit
from personal_assistant.rituals.models import RitualError, RitualNotFound, clean_category, clean_text

BUCKETS = ((1, 20), (21, 40), (41, 60), (61, 80), (81, 99))
MIN_REVIEWED = 5
OUTCOMES = ("worked", "did_not_work")
MAX_OPTIONS = 6
MAX_REASONS = 10


def parse_date(value: Any, field: str = "date") -> date:
    if not isinstance(value, str) or len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise RitualError(f"{field} must be a date like 2027-01-31")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise RitualError(f"{field} must be a real date like 2027-01-31") from None


def _future(value: Any, today: date, field: str) -> str:
    d = parse_date(value, field)
    if d < today:
        raise RitualError(f"{field} must be today or later")
    if (d - today).days > 5 * 366:
        raise RitualError(f"{field} is too far away (at most five years)")
    return d.isoformat()


def _confidence(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 99:
        raise RitualError("confidence must be a whole number from 1 to 99")
    return v


def _list(values: Any, field: str, limit: int, maxn: int, minn: int) -> list[str]:
    if not isinstance(values, list | tuple) or not minn <= len(values) <= maxn:
        raise RitualError(f"{field} needs between {minn} and {maxn} entries")
    return [clean_text(v, limit, field) for v in values]


class Decisions:
    def __init__(
        self, conn: sqlite3.Connection, clock: Callable[[], datetime], today: Callable[[], date]
    ) -> None:
        self.conn, self.clock, self.today = conn, clock, today

    def _ts(self) -> int:
        """Unix seconds from the injected clock (the evening review counts today's decisions with the same clock)."""
        return int(self.clock().timestamp())

    # ---- pre-mortem
    def add_premortem(
        self, decision: str, reasons: list[str], check_back: str, category: str | None = None
    ) -> int:
        text = clean_text(decision, 500, "decision")
        rs = _list(reasons, "reasons", 300, MAX_REASONS, 1)
        cb = _future(check_back, self.today(), "check-back date")
        cat = clean_category(category, "general")
        cur = self.conn.execute(
            "INSERT INTO rit_premortems(decision,reasons_json,check_back,category,created_utc) VALUES(?,?,?,?,?)",
            (text, json.dumps(rs, ensure_ascii=False), cb, cat, self._ts()),
        )
        audit(self.conn, "user", "rituals.premortem", detail={"count": len(rs), "category": cat})
        return int(cur.lastrowid or 0)

    def get_premortem(self, pid: int) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM rit_premortems WHERE id=?", (pid,)).fetchone()
        if r is None:
            return None
        return {
            "id": r["id"], "decision": r["decision"], "reasons": json.loads(r["reasons_json"]),
            "check_back": r["check_back"], "category": r["category"], "status": r["status"],
        }  # fmt: skip

    def close_premortem(self, pid: int) -> None:
        cur = self.conn.execute(
            "UPDATE rit_premortems SET status='closed', closed_utc=? WHERE id=? AND status='open'",
            (self._ts(), pid),
        )
        if cur.rowcount == 0:
            raise RitualNotFound("no open pre-mortem with that id")

    def premortems(self, *, status: str | None = None) -> list[dict[str, Any]]:
        q = (
            "SELECT id FROM rit_premortems"
            + (" WHERE status=?" if status else "")
            + " ORDER BY check_back, id"
        )
        ids = [r["id"] for r in self.conn.execute(q, (status,) if status else ())]
        return [p for i in ids if (p := self.get_premortem(i))]

    # ---- decisions
    def add_decision(
        self,
        decision: str,
        options: list[str],
        confidence: int | None,
        check_back: str | None,
        category: str | None = None,
        premortem_id: int | None = None,
        origin: str = "owner",
    ) -> int:
        """`confidence` and `check_back` may be None ("log a decision, X" is saved at once, details later)."""
        text = clean_text(decision, 500, "decision")
        opts = _list(options, "options", 200, MAX_OPTIONS, 0)
        if confidence is not None:
            _confidence(confidence)
        cb = _future(check_back, self.today(), "check-back date") if check_back is not None else None
        cat = clean_category(category, "general")
        if origin not in ("owner", "model"):
            raise RitualError("unknown origin")
        if premortem_id is not None and self.get_premortem(premortem_id) is None:
            raise RitualError("no pre-mortem with that id")
        cur = self.conn.execute(
            "INSERT INTO rit_decisions(decision,options_json,confidence,check_back,category,premortem_id,origin,created_utc) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                text,
                json.dumps(opts, ensure_ascii=False),
                confidence,
                cb,
                cat,
                premortem_id,
                origin,
                self._ts(),
            ),
        )
        audit(
            self.conn,
            "assistant" if origin == "model" else "user",
            "rituals.decision",
            detail={"category": cat},
        )
        return int(cur.lastrowid or 0)

    def set_details(self, did: int, *, confidence: int | None = None, check_back: str | None = None) -> None:
        """Add (or change) a decision's confidence and/or check-back date. Only the user's own call; nothing else changes."""
        if confidence is not None:
            _confidence(confidence)
        cb = _future(check_back, self.today(), "check-back date") if check_back is not None else None
        if confidence is None and cb is None:
            raise RitualError("give a confidence or a check-back date")
        cur = self.conn.execute(
            "UPDATE rit_decisions SET confidence=COALESCE(?, confidence), check_back=COALESCE(?, check_back) WHERE id=?",
            (confidence, cb, did),
        )
        if cur.rowcount == 0:
            raise RitualNotFound("no decision with that id")
        audit(
            self.conn,
            "user",
            "rituals.decision_details",
            detail={"count": int(confidence is not None) + int(cb is not None)},
        )

    def _row(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"], "decision": r["decision"], "options": json.loads(r["options_json"]),
            "confidence": r["confidence"], "check_back": r["check_back"], "category": r["category"],
            "created_utc": r["created_utc"], "origin": r["origin"], "outcome": r["outcome"], "outcome_note": r["outcome_note"],
            "premortem": self.get_premortem(r["premortem_id"]) if r["premortem_id"] else None,
        }  # fmt: skip

    def get(self, did: int) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM rit_decisions WHERE id=?", (did,)).fetchone()
        return self._row(r) if r else None

    def items(
        self, *, open_only: bool = False, limit: int = 50, categories: tuple[str, ...] | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM rit_decisions WHERE 1=1"
        args: list[Any] = []
        if open_only:
            sql += " AND outcome IS NULL"
        if categories is not None:
            sql += f" AND category IN ({','.join('?' * len(categories))})"
            args += list(categories)
        rows = self.conn.execute(
            sql + " ORDER BY check_back, id LIMIT ?", (*args, max(1, min(limit, 200)))
        ).fetchall()
        return [self._row(r) for r in rows]

    def logged(self, limit: int = 50) -> list[dict[str, Any]]:
        """What was logged and when, newest first ("what decisions have I logged")."""
        rows = self.conn.execute(
            "SELECT decision,confidence,check_back,category,created_utc FROM rit_decisions "
            "ORDER BY created_utc DESC, id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        return [dict(r) for r in rows]

    def review(self, did: int, outcome: str, note: str = "") -> None:
        if outcome not in OUTCOMES:
            raise RitualError("outcome must be 'worked' or 'did_not_work'")
        text = clean_text(note, 500, "note") if note and note.strip() else None
        cur = self.conn.execute(
            "UPDATE rit_decisions SET outcome=?, outcome_note=?, reviewed_utc=? WHERE id=?",
            (outcome, text, self._ts(), did),
        )
        if cur.rowcount == 0:
            raise RitualNotFound("no decision with that id")
        pm = self.conn.execute("SELECT premortem_id FROM rit_decisions WHERE id=?", (did,)).fetchone()[
            "premortem_id"
        ]
        if pm:
            self.conn.execute(
                "UPDATE rit_premortems SET status='closed', closed_utc=? WHERE id=? AND status='open'",
                (self._ts(), pm),
            )
        audit(self.conn, "user", "rituals.decision_review", detail={"result": outcome})

    def overdue(self, today: date) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM rit_decisions WHERE outcome IS NULL AND check_back<=? ORDER BY check_back, id",
            (today.isoformat(),),
        ).fetchall()
        return [self._row(r) for r in rows]

    # ---- calibration
    def calibration(self) -> dict[str, Any]:
        rows = self.conn.execute(
            "SELECT confidence, outcome FROM rit_decisions WHERE outcome IS NOT NULL AND confidence IS NOT NULL"
        ).fetchall()
        buckets: list[dict[str, Any]] = []
        for lo, hi in BUCKETS:
            mine = [r for r in rows if lo <= r["confidence"] <= hi]
            worked = sum(1 for r in mine if r["outcome"] == "worked")
            buckets.append(
                {
                    "range": f"{lo}-{hi}",
                    "n": len(mine),
                    "worked": worked,
                    "rate": round(worked / len(mine), 2) if mine else None,
                }  # fmt: skip
            )
        reviewed = len(rows)
        if reviewed < MIN_REVIEWED:
            msg = f"Calibration: too few decisions yet ({reviewed} reviewed, {MIN_REVIEWED} needed before I show anything)."
            return {"enough": False, "reviewed": reviewed, "buckets": buckets, "message": msg}
        lines = [
            f"When you said {b['range']}%, it worked {b['worked']} of {b['n']} times."
            for b in buckets
            if b["n"]
        ]
        return {"enough": True, "reviewed": reviewed, "buckets": buckets, "message": " ".join(lines)}
