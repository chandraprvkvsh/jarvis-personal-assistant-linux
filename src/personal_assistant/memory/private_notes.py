"""Private quick notes and the user's "it is not health".

A quick note whose text classifies as health or relationship (security/content_category.py) is stored under its own
document source, `assistant://quick-notes/private-<category>`, with share_with_llm=0. Every model-facing notes read
(planner passages, notes.search / notes.read / notes.cite, the advice context pack) asks for shared sources only, so
such a note never reaches a model, with or without the category's consent; the user still finds it in their own
search. `data/ingest.py` refuses to share these sources.

Each private filing writes one ids-only audit row (`content.private`: item kind, item id, category). The user's
"it is not health" (agent/loop.py) takes the newest such row of the last RECLASSIFY_WINDOW_S and files the item as
general: the note moves to the general quick-notes source, a memory gets category general. That is the user's explicit
choice and is audited (`content.reclassify`, actor user). Nothing here ever downgrades on its own.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from personal_assistant.data.db import audit

GENERAL_SOURCE = "assistant://quick-notes"  # parity: tools/extra.QUICK_SOURCE (a test pins them equal)
PRIVATE_PREFIX = "assistant://quick-notes/private-"
PRIVATE_EVENT = "content.private"
RECLASSIFY_EVENT = "content.reclassify"
RECLASSIFY_WINDOW_S = 30 * 60


def source_path(category: str | None) -> str:
    return PRIVATE_PREFIX + category if category else GENERAL_SOURCE


def is_private_source(path: str) -> bool:
    return path.startswith(PRIVATE_PREFIX)


def source_id(conn: sqlite3.Connection, path: str) -> int:
    row = conn.execute("SELECT id FROM doc_sources WHERE path=?", (path,)).fetchone()
    if row is not None:
        return int(row[0])
    shared = 0 if is_private_source(path) else 1
    cur = conn.execute(
        "INSERT INTO doc_sources(path,globs,enabled,share_with_llm) VALUES(?,?,1,?)", (path, "*.md", shared)
    )
    return int(cur.lastrowid or 0)


def record_private(
    conn: sqlite3.Connection, kind: str, item_id: int, category: str, actor: str = "system"
) -> None:
    """Ids only: which item was filed private by its content. Read by `reclassify_latest`."""
    audit(
        conn,
        actor,
        PRIVATE_EVENT,
        outcome="ok",
        detail={"item_kind": kind, "item_id": item_id, "category": category},
    )


def note_category(conn: sqlite3.Connection, document_id: int) -> str | None:
    row = conn.execute(
        "SELECT s.path FROM documents d JOIN doc_sources s ON s.id=d.source_id WHERE d.id=?", (document_id,)
    ).fetchone()
    if row is None or not is_private_source(str(row[0])):
        return None
    return str(row[0])[len(PRIVATE_PREFIX) :]


def _latest(conn: sqlite3.Connection, now: float) -> dict[str, Any] | None:
    since = int(now - RECLASSIFY_WINDOW_S)
    done = set()
    for r in conn.execute(
        "SELECT event, detail_json FROM audit_log WHERE event IN (?,?) AND ts>=? ORDER BY id DESC",
        (PRIVATE_EVENT, RECLASSIFY_EVENT, since),
    ):
        try:
            d = json.loads(r[1] or "{}")
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        key = (str(d.get("item_kind")), int(d.get("item_id", 0) or 0))
        if r[0] == RECLASSIFY_EVENT:
            done.add(key)
        elif key not in done:
            return d
    return None


def reclassify_latest(
    conn: sqlite3.Connection, category: str | None = None, *, now: float | None = None
) -> str | None:
    """The user said "it is not <category>": file the newest item filed private by its content (of that category,
    when given) as general. Returns the category it had, or None when there was nothing to move."""
    d = _latest(conn, now if now is not None else time.time())
    if d is None or (category is not None and d.get("category") != category):
        return None
    kind, item_id, had = str(d.get("item_kind")), int(d.get("item_id", 0) or 0), str(d.get("category"))
    if kind == "note":
        cur = conn.execute(
            "UPDATE documents SET source_id=? WHERE id=?", (source_id(conn, GENERAL_SOURCE), item_id)
        )
    elif kind == "memory":
        cur = conn.execute(
            "UPDATE memories SET category='general' WHERE id=? AND deleted_utc IS NULL", (item_id,)
        )
    else:
        return None
    if cur.rowcount == 0:
        return None
    audit(
        conn,
        "user",
        RECLASSIFY_EVENT,
        outcome="ok",
        detail={"item_kind": kind, "item_id": item_id, "category": "general", "reason": f"owner: not {had}"},
    )
    return had


__all__ = [
    "GENERAL_SOURCE",
    "PRIVATE_PREFIX",
    "RECLASSIFY_WINDOW_S",
    "is_private_source",
    "note_category",
    "reclassify_latest",
    "record_private",
    "source_id",
    "source_path",
]
