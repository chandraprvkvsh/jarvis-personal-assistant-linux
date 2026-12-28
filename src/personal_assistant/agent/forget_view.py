"""What a waiting memory.forget card will delete, for the user's screen only.

The card's stored preview can reach the model (a pending-approval result), a notification or the voice, so for a private or
held-back memory it names only a number. This text is made when the user's page asks for it. It is never put in an
ActionRecord, an event, the audit log or speech. A password in it is masked; in doubt the whole text is."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from typing import Any

from personal_assistant.agent.crisis_history import held_secrets
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import ActionRecord
from personal_assistant.security.credentials import HIDDEN, hide_secrets
from personal_assistant.security.vault import UNAVAILABLE_TEXT

UNREADABLE = "This memory cannot be read now. Check the Memory page before you approve."


def _origin(conn: sqlite3.Connection, action_id: str) -> str | None:
    row = conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='propose' AND actor='assistant' AND action_id=? ORDER BY id DESC LIMIT 1",
        (action_id,),
    ).fetchone()
    try:
        origin = json.loads(row[0] or "{}").get("origin") if row is not None else None
    except (ValueError, AttributeError):
        return None
    return origin if isinstance(origin, str) else None


def _masked(conn: sqlite3.Connection, action_id: str, text: str) -> str:
    held = held_secrets(
        conn.execute("SELECT content, categories FROM messages WHERE role='user' AND categories IS NOT NULL")
    )
    shown = hide_secrets(text, held)
    if _origin(conn, action_id) in (None, "secret"):  # it holds a password: find it, or show nothing
        whole = re.compile(r"(?<!\w)" + re.escape(text.strip().lower()) + r"(?!\w)")
        if shown == text or any(whole.search(h.lower()) for h in held):
            return HIDDEN
    return shown


async def forget_text(conn: sqlite3.Connection, memory: Any, rec: ActionRecord) -> str | None:
    """The line for the card, or None when there is nothing to add (another tool, decided, or the preview quotes it)."""
    if rec.tool != "memory.forget" or rec.status != "proposed":
        return None
    item = next((m for m in await memory.list_items_safe() if m.id == rec.args.get("memory_id")), None)
    if item is None or not item.text.strip() or item.text == UNAVAILABLE_TEXT:
        return UNREADABLE
    if rec.preview == f"Forget the memory: {item.text}":
        return None
    day = datetime.fromtimestamp(item.created_utc, user_tz())
    words = len(item.text.split())
    shown = _masked(conn, str(rec.id), item.text)
    size = f", {words} word{'' if words == 1 else 's'}" if shown == HIDDEN else ""
    return f"Will be forgotten: {shown} (saved {day.day} {day:%b %Y, %H:%M}{size})"
