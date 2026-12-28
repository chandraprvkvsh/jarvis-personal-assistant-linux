"""Model-visibility audit: per model call, which categories and item ids were put in the prompt and which were withheld.

Stores ids, categories and counts only. Never prompt text, never item contents. Append-only (triggers in migration 8).
"""

from __future__ import annotations

import contextvars
import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

__all__ = ["ModelVisibility", "CURRENT", "record", "write", "read_since", "parse_since", "format_rows"]


@dataclass
class ModelVisibility:
    turn_id: str = ""
    step: int = 0
    included: list[dict[str, str]] = field(default_factory=list)
    withheld: list[dict[str, str]] = field(default_factory=list)

    def add(self, kind: str, ref: str, category: str, *, included: bool, reason: str = "") -> None:
        entry = {"kind": kind, "id": str(ref)[:64], "category": category}
        if included:
            self.included.append(entry)
        else:
            self.withheld.append({**entry, "reason": reason or "policy"})


CURRENT: contextvars.ContextVar[ModelVisibility | None] = contextvars.ContextVar(
    "pa_model_visibility", default=None
)


def record(kind: str, ref: str, category: str, *, included: bool, reason: str = "") -> None:
    vis = CURRENT.get()
    if vis is not None:
        vis.add(kind, ref, category, included=included, reason=reason)


def write(conn: sqlite3.Connection, vis: ModelVisibility) -> None:
    """One row per model call, cumulative for the turn so far."""
    vis.step += 1
    conn.execute(
        "INSERT INTO model_audit(ts,turn_id,step,included_json,withheld_json) VALUES(?,?,?,?,?)",
        (
            int(time.time()),
            vis.turn_id,
            vis.step,
            json.dumps(vis.included, sort_keys=True),
            json.dumps(vis.withheld, sort_keys=True),
        ),
    )


def parse_since(text: str, now: int | None = None) -> int:
    """'90m', '12h', '7d' or an ISO date/time (UTC) -> unix seconds."""
    from datetime import UTC, datetime

    now = int(time.time()) if now is None else now
    t = text.strip()
    if t and t[-1] in "mhd" and t[:-1].isdigit():
        return now - int(t[:-1]) * {"m": 60, "h": 3600, "d": 86400}[t[-1]]
    dt = datetime.fromisoformat(t)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def read_since(conn: sqlite3.Connection, since_ts: int) -> list[dict[str, Any]]:
    return [
        {
            "ts": r["ts"],
            "turn_id": r["turn_id"],
            "step": r["step"],
            "included": json.loads(r["included_json"]),
            "withheld": json.loads(r["withheld_json"]),
        }
        for r in conn.execute("SELECT * FROM model_audit WHERE ts>=? ORDER BY id", (since_ts,))
    ]


def _ids(entries: list[dict[str, str]], with_reason: bool = False) -> str:
    if not entries:
        return "none"
    by_cat: dict[str, list[str]] = {}
    for e in entries:
        label = f"{e['kind']}:{e['id']}" + (f"({e['reason']})" if with_reason else "")
        by_cat.setdefault(e["category"], []).append(label)
    return "; ".join(f"{c}=[{', '.join(v)}]" for c, v in sorted(by_cat.items()))


def format_rows(rows: list[dict[str, Any]]) -> str:
    from datetime import UTC, datetime

    if not rows:
        return "no model calls recorded in that period"
    lines = []
    for r in rows:
        ts = datetime.fromtimestamp(r["ts"], UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        lines.append(
            f"{ts} turn {r['turn_id'][:8]} call {r['step']}: included {_ids(r['included'])} | "
            f"withheld {_ids(r['withheld'], True)}"
        )
    return "\n".join(lines)
