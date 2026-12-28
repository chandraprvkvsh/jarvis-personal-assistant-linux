"""`message_context`: which context items an advice answer was built from. Ids and categories only, never item text.

The user's "what I used" panel, `pa audit used <message_id>` and `GET /api/v1/messages/<id>/context` read this. It has
no import from `agent.context_pack` (and none from any model-facing module): the user-view wording lives here so that
the API and the CLI can show it without touching the module that builds model prompts.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

__all__ = [
    "record_context",
    "used_for",
    "withheld_for",
    "withheld_categories",
    "context_for",
    "owner_view",
    "private_counts",
    "replay_line",
    "without_replay_line",
]

PRIVATE = ("health", "relationship")
SOURCE_NAMES = {
    "momentum": "planner",
    "business_hub": "work pipeline",
    "focus_shield": "focus shield",
    "vitalis": "health log",
    "balance": "balance",
    "memory": "memories",
    "notes": "notes",
    "profile": "profile",
    "calendar": "calendar",
    "vault": "notes vault",
    "plugins": "plug-ins",
    "rituals": "weekly review",
    "activitywatch": "computer activity",
    "wellbeing": "Project Wellbeing",
    "wellbeing_records": "Project Wellbeing's records",
}
# (source, ref prefix) -> (singular, plural). First match wins; the fallback is the source's own name.
_NOUNS: tuple[tuple[str, str, str, str], ...] = (
    ("momentum", "task:", "task", "tasks"),
    ("momentum", "goal:", "goal", "goals"),
    ("momentum", "block:", "time block today", "time blocks today"),
    ("momentum", "stale", "stale-task count", "stale-task counts"),
    ("business_hub", "pipeline:", "pipeline line", "pipeline lines"),
    ("business_hub", "deadline:", "deadline", "deadlines"),
    ("focus_shield", "", "focus status", "focus statuses"),
    ("vitalis", "week:", "health log line", "health log lines"),
    ("wellbeing", "", "answer from Project Wellbeing", "answers from Project Wellbeing"),
    ("vitalis", "", "health nudge count", "health nudge counts"),
    ("memory", "", "saved note", "saved notes"),
    ("notes", "", "note passage", "note passages"),
    ("profile", "", "profile section", "profile sections"),
    ("balance", "", "balance measure", "balance measures"),
    ("calendar", "", "calendar event", "calendar events"),
    ("vault", "", "vault note passage", "vault note passages"),
    ("plugins", "", "plug-in item", "plug-in items"),
    ("rituals", "", "weekly review item", "weekly review items"),
    ("activitywatch", "", "computer-activity summary", "computer-activity summaries"),
)
_BALANCE_PRIVATE = {
    "exercise": "your exercise summary",
    "sleep": "your sleep summary",
    "quality_time": "your relationship-time summary",
    "early_warning": "your early-warning summary",
}


class _Item(Protocol):
    cid: str
    source: str
    ref: str
    category: str


class _Pack(Protocol):
    @property
    def items(self) -> Sequence[_Item]: ...
    @property
    def withheld(self) -> Sequence[tuple[str, str, str]]: ...


def record_context(conn: sqlite3.Connection, message_id: int, pack: _Pack) -> int:
    """Store the ids of what `pack` used and withheld for this message. First write wins (a second call is a no-op).
    Returns the number of rows written."""
    if conn.execute("SELECT 1 FROM message_context WHERE message_id=? LIMIT 1", (message_id,)).fetchone():
        return 0
    rows = [(message_id, i.cid, i.source, i.ref, i.category, 1) for i in pack.items]
    rows += [(message_id, "", s, r, c, 0) for s, r, c in pack.withheld]
    conn.executemany(
        "INSERT INTO message_context(message_id,cid,source,ref,category,included) VALUES(?,?,?,?,?,?)", rows
    )
    return len(rows)


def private_counts(conn: sqlite3.Connection, message_ids: Iterable[int]) -> dict[int, dict[str, int]]:
    """message id -> {private category: count of INCLUDED items} for the messages that were built from health or
    relationship context (history replay redaction). Messages with none are absent.
    When the lookup fails, every message asked about is present with no counts: unknown is replayed as private."""
    ids = [int(i) for i in message_ids]
    out: dict[int, dict[str, int]] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        q = ",".join("?" * len(chunk))
        try:
            rows = conn.execute(
                f"SELECT message_id, category, COUNT(*) AS n FROM message_context WHERE included=1 AND message_id IN ({q}) "
                f"AND category IN ({','.join('?' * len(PRIVATE))}) GROUP BY message_id, category",
                (*chunk, *PRIVATE),
            ).fetchall()
        except sqlite3.Error:
            out.update({i: {} for i in chunk})
            continue
        for r in rows:
            out.setdefault(int(r[0]), {})[str(r[1])] = int(r[2])
    return out


def replay_line(counts: dict[str, int]) -> str:
    """What the model sees instead of an earlier answer built from private items: counts only, the context pack's own
    wording (memory/model_view.count_line)."""
    from personal_assistant.memory.model_view import count_line

    if not counts:  # the lookup failed (private_counts)
        return "[An earlier answer is withheld: what it was built from could not be checked.]"
    parts = "; ".join(count_line(c, n) for c, n in sorted(counts.items()))
    return f"[An earlier answer used private context: {parts}. Its text is not repeated here.]"


_REPLAY_LINE = re.compile(
    r"\s{0,8}\[An earlier answer (?:used private context|is withheld): [^\[\]]{0,600}\]"
)


def without_replay_line(text: str) -> str:
    """An answer without that stand-in: the model copied it as its whole reply."""
    return _REPLAY_LINE.sub("", text).strip() if "[An earlier answer " in text else text


def used_for(conn: sqlite3.Connection, message_id: int) -> list[dict[str, str]]:
    """The included items, in citation order: [{cid, source, ref, category}]."""
    return [
        {k: str(r[k]) for k in ("cid", "source", "ref", "category")}
        for r in conn.execute(
            "SELECT cid,source,ref,category FROM message_context WHERE message_id=? AND included=1 ORDER BY id",
            (message_id,),
        )
    ]


def withheld_for(conn: sqlite3.Connection, message_id: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in conn.execute(
        "SELECT category, COUNT(*) AS n FROM message_context WHERE message_id=? AND included=0 GROUP BY category",
        (message_id,),
    ):
        out[str(r["category"])] = int(r["n"])
    return out


def withheld_categories(conn: sqlite3.Connection, conversation_id: str) -> set[str]:
    """The categories withheld from any earlier answer of this conversation. The advice answer says "I left out N private
    items" once per conversation and category; "What I used" lists them under every answer."""
    try:
        rows = conn.execute(
            "SELECT DISTINCT c.category FROM message_context c JOIN messages m ON m.id=c.message_id "
            "WHERE m.conversation_id=? AND c.included=0",
            (conversation_id,),
        ).fetchall()
    except sqlite3.Error:
        return set()
    return {str(r[0]) for r in rows}


def context_for(conn: sqlite3.Connection, message_id: int) -> dict[str, Any] | None:
    """What the API returns: ids and the user view, no text. None when nothing was recorded for this message."""
    used, withheld = used_for(conn, message_id), withheld_for(conn, message_id)
    if not used and not withheld:
        return None
    return {
        "message_id": message_id,
        "used": used,
        "withheld": withheld,
        "owner_view": owner_view(used, withheld),
    }


def _noun(source: str, ref: str, category: str) -> tuple[str, str, str]:
    """(group key, singular, plural). Health and relationship summaries are named one by one ("your sleep summary")."""
    if source == "balance" and category in PRIVATE:
        label = _BALANCE_PRIVATE.get(ref, f"your {category} summary")
        return f"balance:{ref}", label, label
    if (
        source in ("memory", "profile", "notes", "vault", "calendar", "plugins", "rituals")
        and category in PRIVATE
    ):
        label = f"your {category} note summary"
        return f"{source}:{category}", label, label
    for src, prefix, one, many in _NOUNS:
        if src == source and ref.startswith(prefix):
            return f"{src}:{prefix}", one, many
    return source, source, source


def _plural(n: int, one: str, many: str) -> str:
    if one == many:  # a fixed phrase ("your sleep summary"), not a countable noun
        return one
    return f"{n} {one if n == 1 else many}"


def owner_view(
    used: Iterable[dict[str, str]],
    withheld: dict[str, int],
    *,
    down: Sequence[str] = (),
    stale: int = 0,
) -> str:
    """Plain words for the user: "I used: 3 tasks, 2 goals, your sleep summary; withheld: 4 health items"."""
    groups: dict[str, list[Any]] = {}
    for it in used:
        key, one, many = _noun(it["source"], it["ref"], it["category"])
        groups.setdefault(key, [0, one, many])[0] += 1
    parts = [_plural(n, one, many) for n, one, many in groups.values()]
    out = "I used: " + ", ".join(parts) if parts else "I used nothing from your data"
    held = {c: n for c, n in withheld.items() if n > 0}
    if held:
        out += "; withheld: " + ", ".join(
            f"{n} {c} item{'' if n == 1 else 's'}" for c, n in sorted(held.items())
        )
    if down:
        out += "; not reachable right now: " + ", ".join(SOURCE_NAMES.get(s, s) for s in down)
    if stale:
        out += f"; {stale} item{'' if stale == 1 else 's'} older than a week"
    return out + "."
