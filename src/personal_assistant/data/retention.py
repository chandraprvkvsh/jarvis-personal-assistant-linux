"""Retention for what was said aloud: voice-source messages (and summaries that may hold them) older than N days are deleted.

Text conversations are never touched. `voice_retention_days` in AppSettings (default 30; 0 keeps everything).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from dataclasses import dataclass

from personal_assistant.data.db import audit
from personal_assistant.memory import suggest
from personal_assistant.memory.store import SettingsStore

log = logging.getLogger(__name__)
DAY_S = 86400


@dataclass
class PurgeReport:
    messages: int = 0
    summaries: int = 0
    conversations: int = 0
    suggestions: int = 0


def purge_voice(
    conn: sqlite3.Connection, days: int, *, now: float | None = None, dry_run: bool = False
) -> PurgeReport:
    rep = PurgeReport()
    if days <= 0:
        return rep
    cutoff = int((now if now is not None else time.time()) - days * DAY_S)
    ids = [
        r[0]
        for r in conn.execute("SELECT id FROM messages WHERE source='voice' AND created_utc<?", (cutoff,))
    ]
    rep.messages = len(ids)
    if not ids or dry_run:
        return rep
    convs = sorted(
        {
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT conversation_id FROM messages WHERE id IN ({','.join('?' * len(ids))})", ids
            )
        }
    )
    conn.execute("BEGIN IMMEDIATE")
    try:
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            q = ",".join("?" * len(chunk))
            conn.execute(f"DELETE FROM message_citations WHERE message_id IN ({q})", chunk)
            rep.suggestions += conn.execute(
                f"DELETE FROM memory_suggestions WHERE status='proposed' AND source_message_id IN ({q})",
                chunk,
            ).rowcount
            # a decided suggestion stays (so it is not made again) but without the spoken sentence
            suggest.redact(conn, f"source_message_id IN ({q})", tuple(chunk))
            conn.execute(f"DELETE FROM messages WHERE id IN ({q})", chunk)
        for cid in convs:
            left = conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id=?", (cid,)).fetchone()[0]
            if left == 0:
                conn.execute("DELETE FROM conversations WHERE id=?", (cid,))
                rep.conversations += 1
            else:  # the summary may quote what was just deleted: drop it, it is rebuilt from the remaining turns
                rep.summaries += conn.execute(
                    "UPDATE conversations SET summary=NULL, summary_upto=NULL WHERE id=? AND summary IS NOT NULL",
                    (cid,),
                ).rowcount
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    audit(conn, "system", "retention.purge_voice", outcome="ok", detail={"count": rep.messages})
    return rep


async def run(stop: asyncio.Event, conn: sqlite3.Connection, interval_s: float = DAY_S) -> None:
    """Purge once at start and then daily. Never raises."""
    settings = SettingsStore(conn)
    while not stop.is_set():
        try:
            purge_voice(conn, settings.get_sync().voice_retention_days)
        except Exception as exc:  # the loop must survive anything
            log.warning("voice purge failed: %s", type(exc).__name__)
        try:
            from personal_assistant.memory.store import MemoryStore

            mem = MemoryStore(conn)
            if mem.purge_days() > 0:  # 0 = automatic purge off; `pa memory purge-deleted` still works
                mem.purge_deleted()
        except Exception as exc:
            log.warning("memory purge failed: %s", type(exc).__name__)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), interval_s)
